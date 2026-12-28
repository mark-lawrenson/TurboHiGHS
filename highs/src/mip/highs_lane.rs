//! Port of `highs/mip/HighsLane.h`.
//!
//! Left out: `ColumnsAhead`, which only asks for the cache lines of the columns
//! that `fix_columns` takes next. It draws from a copy of the random numbers, so
//! it changes nothing.

use crate::util::highs_integers::QuickRound;
use std::sync::Arc;

use crate::lp_data::h_const::kHighsInf;
use crate::mip::highs_box::{HighsBox, HighsBoxModel};
use crate::mip::highs_box_search::{HighsBoxSearch, HighsBranchingCosts, Status};
use crate::mip::highs_node_lp::{OutOfTime, smax, smin};
use crate::mip::highs_work_clock::{Cost, HighsWorkClock};
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;
use crate::util::std_algo::partition;

#[derive(Clone, Debug, Default)]
pub struct Inputs {
    /// the best known one
    pub point: Vec<f64>,
    /// what better ones cost at most
    pub limit: f64,
    /// bounds that hold for all of them
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub costs: HighsBranchingCosts,
    /// of the relaxation
    pub lp_points: Vec<Vec<f64>>,
}

// `HighsLane::Kind`: which columns a box leaves free: any, some that are close to
// each other in the graph of rows and columns, first those that differ between the
// point and one of the relaxation, or first those that are fractional in one of the
// relaxation. A box of the last kind fixes the others where the relaxation has
// them, not at the point, which can be far from every better one.
pub const kRandom: usize = 0;
pub const kBall: usize = 1;
pub const kDifferent: usize = 2;
pub const kFractional: usize = 3;
pub const kNumKinds: usize = 4;

/// The share of the integer columns that boxes of a kind leave free, and
/// whether one was too large to be searched
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    pub share: [f64; kNumKinds],
    pub stopped: [bool; kNumKinds],
}

impl Default for Sizes {
    fn default() -> Self {
        Sizes { share: [0.15; kNumKinds], stopped: [false; kNumKinds] }
    }
}

const kGrow: f64 = 1.25; // while all boxes are searched
const kGrowLater: f64 = 1.05; // after one that was too large
const kShrink: f64 = 0.8;
const kMinShare: f64 = 0.02;
const kMaxShare: f64 = 0.9;
const kMaxQuiet: i32 = 100; // boxes without a better point
const kAskWork: i64 = 1000000000;

/// The best point, and what a better one costs at most
#[derive(Default)]
struct Best {
    point: Vec<f64>,
    limit: f64,
    gained: bool,
}

impl Best {
    fn offer(
        &mut self,
        model: &HighsBoxModel,
        bx: &HighsBox,
        full: &mut Vec<f64>,
        obj: f64,
        found: &mut impl FnMut(&[f64], f64) -> f64,
    ) {
        if obj > self.limit {
            return;
        }
        for c in 0..model.lp.num_col_ {
            if bx.is_integer(model, c) {
                let x = &mut full[c as usize];
                *x = x.quick_round();
            }
        }
        let limit = found(full, obj);
        if limit > obj {
            return;
        }
        self.limit = limit;
        self.point.clone_from(full);
        self.gained = true;
    }
}

/// Searches boxes around the best known point, one after another. Until the time
/// is up, what it does follows from what begin() gets and from its own work
/// alone, never from time or from when it is paused, so points can be judged by
/// the clock at which they were found.
pub struct HighsLane {
    model_: Arc<HighsBoxModel>,
    box_: HighsBox,
    search_: HighsBoxSearch,
    box_cap_: i64,
    inputs_: Arc<Inputs>,
    sizes_: Sizes,
    random_: HighsRandom,
    best_: Best,
    full_: Vec<f64>, // a point of the full model
    /// The point at whose values the box that is drawn fixes columns: the one of
    /// the relaxation with this number, or the best one
    center_: Option<usize>,
    done_: bool,
    drawing_: bool,
    searching_: bool,
    kind_: usize,
    // The box that is drawn: columns it may leave free, columns that are fixed
    // first, and the next one in the order
    num_wanted_: HighsInt,
    num_first_: HighsInt,
    next_: HighsInt,
    num_quiet_: i32,
    box_end_: i64,
    paused_at_: i64,
    // Free integer columns, the order in which a box fixes them, the columns that
    // stay free in it, and those met while a ball grows
    free_: Vec<HighsInt>,
    order_: Vec<HighsInt>,
    cols_: Vec<HighsInt>,
    queue_: Vec<HighsInt>,
    // Stamps, so that nothing has to be cleared
    col_mark_: Vec<i64>,
    col_visit_: Vec<i64>,
    row_visit_: Vec<i64>,
    mark_: i64,
    visit_: i64,
}

impl HighsLane {
    /// A box may take as much work as boxCap, in picoseconds, and fails once
    /// outOfTime() returns true
    pub fn new(model: Arc<HighsBoxModel>, boxCap: i64, outOfTime: Option<OutOfTime>) -> Self {
        let (num_col, num_row) = (model.lp.num_col_ as usize, model.lp.num_row_ as usize);
        HighsLane {
            box_: HighsBox::new(&model),
            search_: HighsBoxSearch::new(model.feastol, outOfTime),
            model_: model,
            box_cap_: boxCap,
            inputs_: Arc::default(),
            sizes_: Sizes::default(),
            random_: HighsRandom::new(0),
            best_: Best { limit: kHighsInf, ..Default::default() },
            full_: Vec::new(),
            center_: None,
            done_: true,
            drawing_: false,
            searching_: false,
            kind_: kRandom,
            num_wanted_: 0,
            num_first_: 0,
            next_: 0,
            num_quiet_: 0,
            box_end_: 0,
            paused_at_: 0,
            free_: Vec::new(),
            order_: Vec::new(),
            cols_: Vec::new(),
            queue_: Vec::new(),
            col_mark_: vec![0; num_col],
            col_visit_: vec![0; num_col],
            row_visit_: vec![0; num_row],
            mark_: 0,
            visit_: 0,
        }
    }

    /// Turns to other inputs. Nothing of what the lane did before matters then.
    pub fn begin(&mut self, inputs: Arc<Inputs>, seed: HighsUInt, sizes: &Sizes) {
        self.inputs_ = inputs;
        self.sizes_ = *sizes;
        self.random_.initialise(seed);
        self.best_.point.clone_from(&self.inputs_.point);
        self.best_.limit = self.inputs_.limit;
        self.drawing_ = false;
        self.searching_ = false;
        self.best_.gained = false;
        self.num_quiet_ = 0;
        let inputs = &self.inputs_;
        let open = self.box_.reset(&self.model_, &inputs.lower, &inputs.upper, self.best_.limit);
        self.collect_free(open);
    }

    /// Whether nothing is left to do
    pub fn done(&self) -> bool {
        self.done_
    }

    pub fn sizes(&self) -> &Sizes {
        &self.sizes_
    }

    /// Works until pause() returns true or nothing is left to do. found(point,
    /// objective) is told of every better point and returns the new limit, or
    /// anything above the objective if it refuses the point. boxEnd(sizes) is
    /// called after every box, with what sizes() has then.
    pub fn run(
        &mut self,
        mut pause: impl FnMut() -> bool,
        mut found: impl FnMut(&[f64], f64) -> f64,
        mut boxEnd: impl FnMut(&Sizes),
    ) {
        while !self.done_ {
            if !self.searching_ {
                if !self.drawing_ {
                    if pause() {
                        return;
                    }
                    self.choose_columns();
                    self.drawing_ = true;
                }
                if !self.fix_columns(&mut pause) {
                    return;
                }
                self.drawing_ = false;
                self.box_.settle(&self.model_);
                let next = self.search_.model();
                self.box_.extract(&self.model_, &mut next.lp, &mut next.basis, &mut self.cols_);
                if self.cols_.is_empty() {
                    // Propagation has fixed all columns: the box is one point
                    self.box_.complete(&self.cols_, &[], &mut self.full_);
                    let obj = self.objective(&self.full_);
                    self.best_.offer(&self.model_, &self.box_, &mut self.full_, obj, &mut found);
                    self.end_box(true);
                    boxEnd(&self.sizes_);
                    continue;
                }
                self.search_.start(&self.cols_, &self.inputs_.costs, self.best_.limit);
                self.searching_ = true;
                self.paused_at_ = HighsWorkClock::read();
                self.box_end_ = self.paused_at_ + self.box_cap_;
            }
            // The clock of the thread may be another one after a pause
            self.box_end_ += HighsWorkClock::read() - self.paused_at_;
            let mut capped = false;
            let status = {
                let HighsLane { search_, box_, best_, full_, cols_, model_, box_end_, .. } = self;
                search_.advance(
                    || {
                        capped = HighsWorkClock::read() >= *box_end_;
                        capped || pause()
                    },
                    |part, obj| {
                        box_.complete(cols_, part, full_);
                        best_.offer(model_, box_, full_, obj, &mut found);
                        best_.limit
                    },
                )
            };
            if status == Status::kPaused && !capped {
                self.paused_at_ = HighsWorkClock::read();
                return;
            }
            self.searching_ = false;
            self.end_box(status == Status::kFinished);
            boxEnd(&self.sizes_);
        }
    }

    fn collect_free(&mut self, open: bool) {
        self.free_.clear();
        for c in 0..self.model_.lp.num_col_ {
            if self.box_.is_integer(&self.model_, c) && !self.box_.is_fixed(c) {
                self.free_.push(c);
            }
        }
        self.done_ = !open || self.free_.is_empty();
    }

    fn objective(&self, x: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (cost, x) in self.model_.lp.col_cost_.iter().zip(x) {
            sum += cost * x;
        }
        sum
    }

    fn end_box(&mut self, finished: bool) {
        if self.best_.gained {
            self.best_.gained = false;
            self.num_quiet_ = 0;
            let open = self.box_.lower_obj_limit(&self.model_, self.best_.limit);
            self.collect_free(open);
            return;
        }
        self.num_quiet_ += 1;
        if self.num_quiet_ >= kMaxQuiet {
            self.done_ = true;
        }
        let share = &mut self.sizes_.share[self.kind_];
        let stopped = &mut self.sizes_.stopped[self.kind_];
        if !finished {
            *stopped = true;
        }
        *share *= if !finished {
            kShrink
        } else if *stopped {
            kGrowLater
        } else {
            kGrow
        };
        *share = smin(kMaxShare, smax(kMinShare, *share));
    }

    /// Begins the next box: how many columns it leaves free, and which of them are
    /// fixed last
    fn choose_columns(&mut self) {
        let num_points = self.inputs_.lp_points.len();
        let kinds = if num_points == 0 { kDifferent } else { kNumKinds };
        self.kind_ = self.random_.integer_sup(kinds as HighsInt) as usize;
        self.box_.clear();
        self.box_.set_obj_limit(self.best_.limit);
        let size = self.free_.len() as HighsInt;
        self.num_wanted_ = 1.max((self.sizes_.share[self.kind_] * size as f64) as HighsInt);
        self.order_.clone_from(&self.free_);
        self.next_ = 0;
        self.num_first_ = size;
        self.center_ = None;
        if self.kind_ != kRandom {
            self.mark_ += 1;
            if self.kind_ == kBall {
                self.mark_ball(self.num_wanted_);
            } else {
                let point = self.random_.integer_sup(num_points as HighsInt) as usize;
                self.mark_by_relaxation(point);
            }
            let (marks, mark) = (&self.col_mark_, self.mark_);
            self.num_first_ =
                partition(&mut self.order_, |&c| marks[c as usize] != mark) as HighsInt;
        }
        HighsWorkClock::add(Cost::kBoxEntry, (size / 2) as i64);
    }

    /// Fixes columns at the center until few enough are free: those that come
    /// first in random order, then the others. pause() is asked every millisecond
    /// of work. Returns false if it wants to stop; the next call goes on from
    /// there.
    fn fix_columns(&mut self, pause: &mut impl FnMut() -> bool) -> bool {
        let size = self.order_.len() as HighsInt;
        let mut ask = HighsWorkClock::read() + kAskWork;
        let center = match self.center_ {
            Some(k) => &self.inputs_.lp_points[k],
            None => &self.best_.point,
        };
        while self.next_ != size && self.box_.num_free() > self.num_wanted_ {
            if HighsWorkClock::read() >= ask {
                if pause() {
                    return false;
                }
                ask = HighsWorkClock::read() + kAskWork;
            }
            let next = self.next_;
            let end = if next < self.num_first_ { self.num_first_ } else { size };
            let other = next + self.random_.integer_sup(end - next);
            self.order_.swap(next as usize, other as usize);
            let c = self.order_[next as usize];
            if !self.box_.is_fixed(c) {
                self.box_.fix(&self.model_, c, center[c as usize].quick_round());
            }
            self.next_ += 1;
        }
        true
    }

    /// Marks the columns that a point of the relaxation wants to leave free, and
    /// makes it the center of the box if they are its fractional ones
    fn mark_by_relaxation(&mut self, point: usize) {
        let fractional = self.kind_ == kFractional;
        if fractional {
            self.center_ = Some(point);
        }
        let relaxed = &self.inputs_.lp_points[point];
        let room = if fractional { self.model_.feastol } else { 0.1 };
        for &c in &self.free_ {
            let c = c as usize;
            let value = if fractional { relaxed[c].quick_round() } else { self.best_.point[c] };
            if (relaxed[c] - value).abs() > room {
                self.col_mark_[c] = self.mark_;
            }
        }
    }

    /// Marks integer columns that are close to a random one in the graph of rows
    /// and columns, nearest first, until there are enough. Dense rows connect
    /// nothing.
    fn mark_ball(&mut self, numWanted: HighsInt) {
        self.visit_ += 1;
        let model = &*self.model_;
        let dense = 20.max(model.lp.num_col_ / 5);
        self.queue_.clear();
        let mut work = 0;
        let mut num_found = 0;
        let mut q = 0;
        while num_found != numWanted {
            if q == self.queue_.len() {
                // Another component
                let mut tries = 0;
                let c = loop {
                    let c = self.free_[self.random_.integer_sup(self.free_.len() as HighsInt) as usize];
                    if self.col_visit_[c as usize] != self.visit_ {
                        break c;
                    }
                    tries += 1;
                    if tries == 50 {
                        break c;
                    }
                };
                if self.col_visit_[c as usize] == self.visit_ {
                    break;
                }
                self.col_visit_[c as usize] = self.visit_;
                self.queue_.push(c);
            }
            let c = self.queue_[q];
            q += 1;
            if self.box_.is_integer(model, c) && !self.box_.is_fixed(c) {
                self.col_mark_[c as usize] = self.mark_;
                num_found += 1;
            }
            let first = self.queue_.len();
            for &r in model.column(c as usize).0 {
                let r = r as usize;
                let (start, end) = (model.ARstart[r], model.ARstart[r + 1]);
                if self.row_visit_[r] == self.visit_ || end - start > dense {
                    continue;
                }
                self.row_visit_[r] = self.visit_;
                work += (end - start) as i64;
                for &k in &model.ARindex[start as usize..end as usize] {
                    if self.col_visit_[k as usize] == self.visit_ {
                        continue;
                    }
                    self.col_visit_[k as usize] = self.visit_;
                    self.queue_.push(k);
                }
            }
            let new = &mut self.queue_[first..];
            let num = new.len() as HighsInt;
            self.random_.shuffle(new, num);
        }
        HighsWorkClock::add(Cost::kBallEntry, work);
    }
}
