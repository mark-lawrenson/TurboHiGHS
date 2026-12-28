//! Port of `highs/mip/HighsBoxSearch.h`.

use crate::util::highs_integers::QuickRound;
use crate::lp_data::h_const::{HighsBasisStatus, kHighsInf};
use crate::mip::highs_box::{HighsBox, HighsBoxModel};
use crate::mip::highs_node_index::Col;
use crate::mip::highs_node_lp::{HighsNodeLp, OutOfTime, kFail, kIter, kOpt, smax, smin};
use crate::mip::highs_work_clock::{Cost as Work, HighsWorkClock};
use crate::util::highs_int::HighsInt;

/// What branching has cost so far, for each column of the full model: the mean
/// gain of the LP objective for a unit step, and how often it was seen
#[derive(Clone, Debug, Default)]
pub struct HighsBranchingCosts {
    pub up: Vec<f64>,
    pub down: Vec<f64>,
    pub numUp: Vec<f64>,
    pub numDown: Vec<f64>,
    pub average: f64,
}

/// `HighsBoxSearch::Status`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    kPaused,
    kFinished,
    kFailed,
}

enum Step {
    kGoOn,
    kFailed,
    kPoint,
    kPruned,
    kBranch,
}

#[derive(Clone, Copy, Debug)]
struct Cost {
    mean: f64,
    count: f64,
}

#[derive(Clone, Copy, Debug)]
struct Level {
    mark: usize,
    col: HighsInt,
    value: f64,     // of the column in the LP of the parent
    objective: f64, // of the parent
    up: bool,       // the child that is searched now
    last: bool,     // both children have been taken
}

const kSlice: i32 = 100; // LP iterations
const kMaxSlices: i32 = 50; // of one LP before a new start
const kMaxStarts: i32 = 20; // of the kernel for one box
const kMaxRounds: i32 = 5; // of reduced cost fixing at a node

/// Searches a box for better points: depth first, with propagation and the node
/// LP kernel. It is no sub-MIP. There is no presolve and no cut loop, so that a
/// box costs little more than its LPs, and the search can stop after any of them
/// and go on later, in another round and on another thread.
///
/// Nothing here is certified. A wrong LP result loses a box or yields a point
/// that the caller has to refuse, so the caller checks every point.
pub struct HighsBoxSearch {
    model_: HighsBoxModel,
    box_: HighsBox,
    out_of_time_: Option<OutOfTime>,
    kernel_: Box<HighsNodeLp>,
    status_: Vec<u8>,
    up_: Vec<Cost>,
    down_: Vec<Cost>,
    average_cost_: f64,
    num_gains_: f64,
    levels_: Vec<Level>,
    open_: bool,
    solving_: bool,
    num_starts_: i32,
    num_slices_: i32,
    num_rounds_: i32,
    limit_: f64,
    objective_: f64,
    parent_: f64,
    column_: HighsInt,
    value_: f64,
    up_first_: bool,
}

impl HighsBoxSearch {
    /// outOfTime() is asked before a start of the kernel, all through it and at
    /// every INVERT. The search fails once it returns true
    pub fn new(feastol: f64, outOfTime: Option<OutOfTime>) -> Self {
        let model_ = HighsBoxModel::empty(feastol);
        HighsBoxSearch {
            box_: HighsBox::new(&model_),
            model_,
            out_of_time_: outOfTime,
            kernel_: Box::default(),
            status_: Vec::new(),
            up_: Vec::new(),
            down_: Vec::new(),
            average_cost_: 0.0,
            num_gains_: 0.0,
            levels_: Vec::new(),
            open_: false,
            solving_: false,
            num_starts_: 0,
            num_slices_: 0,
            num_rounds_: 0,
            limit_: kHighsInf,
            objective_: 0.0,
            parent_: -kHighsInf,
            column_: -1,
            value_: 0.0,
            up_first_: false,
        }
    }

    /// The caller writes the next box here with `HighsBox::extract` and calls start
    pub fn model(&mut self) -> &mut HighsBoxModel {
        &mut self.model_
    }

    /// Begins with the box in model(), whose columns are `cols` in the full model.
    /// Points of interest cost at most limit, the offset of the box included.
    pub fn start(&mut self, cols: &[HighsInt], costs: &HighsBranchingCosts, limit: f64) {
        let lp = &mut self.model_.lp;
        if lp.num_row_ == 0 {
            // No row can bind, but the kernel needs one
            lp.num_row_ = 1;
            lp.a_matrix_.num_row_ = 1;
            lp.row_lower_ = vec![-kHighsInf];
            lp.row_upper_ = vec![kHighsInf];
            self.model_.basis.row_status = vec![HighsBasisStatus::kBasic];
        }
        self.model_.add_rowwise();
        let lp = &self.model_.lp;
        let cols = &cols[..lp.num_col_ as usize];
        let cost = |mean: &[f64], count: &[f64], c: HighsInt| Cost {
            mean: mean[c as usize],
            count: count[c as usize],
        };
        self.up_.clear();
        self.up_.extend(cols.iter().map(|&c| cost(&costs.up, &costs.numUp, c)));
        self.down_.clear();
        self.down_.extend(cols.iter().map(|&c| cost(&costs.down, &costs.numDown, c)));
        self.average_cost_ = costs.average;
        self.num_gains_ = 0.0;
        self.limit_ = limit - lp.offset_;
        self.levels_.clear();
        self.parent_ = -kHighsInf;
        self.solving_ = false;
        self.num_starts_ = 0;
        self.num_rounds_ = 0;
        self.open_ = self.box_.reset(&self.model_, &lp.col_lower_, &lp.col_upper_, self.limit_);
        if !self.open_ {
            return;
        }
        // A kernel that has solved other LPs remembers random numbers and densities
        // from them, and the search has to depend on the box alone
        self.kernel_ = Box::default();
        self.kernel_.maxSnaps = 1;
        self.kernel_.outOfTime = self.out_of_time_.clone();
        let a = &lp.a_matrix_;
        self.kernel_.load(
            lp.num_col_ as usize,
            lp.num_row_ as usize,
            &a.start_,
            &a.index_,
            &a.value_,
            &lp.col_cost_,
            self.box_.lower(),
            self.box_.upper(),
            &lp.row_lower_,
            &lp.row_upper_,
            0.0,
        );
        HighsWorkClock::add(
            Work::kNodeLpLoadEntry,
            lp.num_col_ as i64 + lp.num_row_ as i64 + a.num_nz() as i64,
        );
    }

    /// Goes on until the box is searched, pause() returns true or the LPs fail.
    /// pause() is asked before every node and every kSlice LP iterations. Where a
    /// search was paused doesn't show in what it does afterwards. found(point,
    /// objective) is told every better point, in the columns of the box and with
    /// its offset, and returns the limit from then on.
    pub fn advance(
        &mut self,
        mut pause: impl FnMut() -> bool,
        mut found: impl FnMut(&[f64], f64) -> f64,
    ) -> Status {
        while self.open_ {
            if pause() {
                return Status::kPaused;
            }
            match self.step() {
                Step::kGoOn => {}
                Step::kFailed => {
                    self.open_ = false;
                    return Status::kFailed;
                }
                Step::kPoint => {
                    let lp = &self.model_.lp;
                    let point = &self.kernel_.ox.raw()[..lp.num_col_ as usize];
                    self.limit_ = found(point, self.objective_ + lp.offset_) - lp.offset_;
                    self.box_.set_obj_limit(self.limit_);
                    self.open_ = self.backtrack();
                }
                Step::kPruned => self.open_ = self.backtrack(),
                Step::kBranch => {
                    let level = Level {
                        mark: self.box_.mark(),
                        col: self.column_,
                        value: self.value_,
                        objective: self.objective_,
                        up: self.up_first_,
                        last: false,
                    };
                    self.levels_.push(level);
                    self.open_ = self.enter(&level) || self.backtrack();
                }
            }
        }
        Status::kFinished
    }

    /// Starts the kernel from the basis of the box, and from the slacks if there
    /// is none or it was tried before
    fn start_kernel(&mut self) -> bool {
        const kColdIterations: i32 = 100000; // the default of cold() in the C++
        let n = self.model_.lp.num_col_ as usize;
        let m = self.model_.lp.num_row_ as usize;
        let status = &mut self.status_;
        status.clear();
        status.resize(n + m, 0);
        let first = self.num_starts_ == 0;
        self.num_starts_ += 1;
        let basis = &self.model_.basis;
        if first && basis.valid {
            for (s, &b) in status[..n].iter_mut().zip(&basis.col_status) {
                *s = b as u8;
            }
            for (s, &b) in status[n..].iter_mut().zip(&basis.row_status) {
                *s = b as u8;
            }
            // A part of a larger basis can have too few or too many basic variables
            let mut basic = status.iter().filter(|&&s| s == 1).count();
            for s in &mut status[n..] {
                if basic >= m {
                    break;
                }
                if *s != 1 {
                    *s = 1;
                    basic += 1;
                }
            }
            for s in status[..n].iter_mut().rev() {
                if basic <= m {
                    break;
                }
                if *s == 1 {
                    *s = 0;
                    basic -= 1;
                }
            }
            if self.kernel_.cold(status, self.box_.lower(), self.box_.upper(), kColdIterations) {
                return true;
            }
            status.fill(0);
        }
        status[n..].fill(1);
        self.kernel_.cold(status, self.box_.lower(), self.box_.upper(), kColdIterations)
    }

    /// At most kSlice LP iterations of the current node, and what follows from the
    /// LP once it is solved
    fn step(&mut self) -> Step {
        if !self.solving_ {
            let lp = &self.model_.lp;
            HighsWorkClock::add(Work::kBoxLpSize, lp.num_col_ as i64 + lp.num_row_ as i64);
            self.num_slices_ = 0;
            self.solving_ = true;
            if self.num_starts_ != 0 {
                self.kernel_.set_bounds(self.box_.lower(), self.box_.upper());
            } else if !self.start_kernel() {
                return Step::kFailed;
            }
        }
        self.kernel_.cutoff = self.limit_;
        let status = self.kernel_.solve(kSlice);
        if status == kIter {
            self.num_slices_ += 1;
            if self.num_slices_ != kMaxSlices {
                return Step::kGoOn;
            }
        }
        if status == kIter || status == kFail {
            self.num_slices_ = 0;
            return if self.num_starts_ != kMaxStarts && self.start_kernel() {
                Step::kGoOn
            } else {
                Step::kFailed
            };
        }
        self.solving_ = false;
        if status != kOpt {
            // The cutoff is a lower bound on what the child costs
            self.learn(self.limit_);
            self.num_rounds_ = 0;
            return Step::kPruned;
        }
        self.objective_ = 0.0;
        for (c, x) in self.model_.lp.col_cost_.iter().zip(self.kernel_.ox.raw()) {
            self.objective_ += c * x;
        }
        // Finite values can have products with the costs that are not
        if !self.objective_.is_finite() {
            return Step::kFailed;
        }
        self.learn(self.objective_);
        if self.objective_ > self.limit_ || !self.tighten_by_reduced_cost() {
            self.num_rounds_ = 0;
            return Step::kPruned;
        }
        if self.num_rounds_ != kMaxRounds && !self.point_in_bounds() {
            self.num_rounds_ += 1;
            return Step::kGoOn;
        }
        self.num_rounds_ = 0;
        if self.choose_column() { Step::kBranch } else { Step::kPoint }
    }

    fn point_in_bounds(&self) -> bool {
        let feastol = self.model_.feastol;
        let bounds = self.box_.lower().iter().zip(self.box_.upper());
        !self.kernel_.ox.raw().iter().zip(bounds).any(|(x, (l, u))| *x < l - feastol || *x > u + feastol)
    }

    /// A nonbasic integer column can't move further than the gap allows
    fn tighten_by_reduced_cost(&mut self) -> bool {
        let HighsBoxSearch { model_: model, box_, kernel_: kernel, .. } = self;
        let gap = self.limit_ - self.objective_;
        let off_cost = kernel.off_cost();
        for j in 0..model.lp.num_col_ as usize {
            let c = j as HighsInt;
            let v = Col::new(j).var();
            if !box_.is_integer(model, c) || box_.is_fixed(c) || kernel.pos[v] != kernel.Z {
                continue;
            }
            // The kernel's output has no reduced costs of columns
            let shift = if off_cost { kernel.c[v] - kernel.lp.c0[v] } else { 0.0 };
            let d = (kernel.d[v] - shift) / kernel.lp.scol[v];
            if d.abs() < 1e-7 {
                continue;
            }
            let room = (gap / d.abs() + model.feastol).quick_floor();
            let (lower, upper) = (box_.lower()[j], box_.upper()[j]);
            if room >= upper - lower {
                continue;
            }
            let at_lower = d > 0.0;
            if (kernel.ox[v] - if at_lower { lower } else { upper }).abs() > model.feastol {
                continue;
            }
            let open = if at_lower {
                box_.restrict(model, c, -kHighsInf, lower + room)
            } else {
                box_.restrict(model, c, upper - room, kHighsInf)
            };
            if !open {
                return false;
            }
        }
        true
    }

    /// The column with the largest product of expected gains, and the side that is
    /// expected to cost less. False if the LP solution is integral.
    fn choose_column(&mut self) -> bool {
        let feastol = self.model_.feastol;
        let mut best_score = -1.0;
        for j in 0..self.model_.lp.num_col_ as usize {
            let c = j as HighsInt;
            if !self.box_.is_integer(&self.model_, c) || self.box_.is_fixed(c) {
                continue;
            }
            let x = self.kernel_.ox[Col::new(j).var()];
            let part = x - x.quick_floor();
            if part <= feastol || part >= 1.0 - feastol {
                continue;
            }
            let down = self.expected(self.down_[j]) * part;
            let up = self.expected(self.up_[j]) * (1.0 - part);
            let score =
                smax(down, 1e-6) * smax(up, 1e-6) * (1.0 + 1e-3 * smin(part, 1.0 - part));
            if score > best_score {
                best_score = score;
                self.column_ = c;
                self.value_ = x;
                self.up_first_ =
                    if (up - down).abs() > 0.05 * smax(up, down) { up < down } else { part > 0.5 };
            }
        }
        best_score >= 0.0
    }

    fn expected(&self, cost: Cost) -> f64 {
        // The average of all columns counts as one observation
        (cost.mean * cost.count + self.average_cost_) / (cost.count + 1.0)
    }

    /// The LP of a child that was just entered costs this much, or more
    fn learn(&mut self, objective: f64) {
        if self.parent_ == -kHighsInf {
            return;
        }
        let Some(level) = self.levels_.last() else { return };
        let part = level.value - level.value.quick_floor();
        let distance = if level.up { 1.0 - part } else { part };
        let gain = smax(0.0, objective - level.objective) / distance;
        let costs = if level.up { &mut self.up_ } else { &mut self.down_ };
        let cost = &mut costs[level.col as usize];
        cost.count += 1.0;
        cost.mean += (gain - cost.mean) / cost.count;
        self.num_gains_ += 1.0;
        self.average_cost_ += (gain - self.average_cost_) / smin(self.num_gains_ + 100.0, 1e4);
        self.parent_ = -kHighsInf;
    }

    fn enter(&mut self, level: &Level) -> bool {
        self.parent_ = level.objective;
        let (lower, upper) = if level.up {
            (level.value.quick_ceil(), kHighsInf)
        } else {
            (-kHighsInf, level.value.quick_floor())
        };
        self.box_.restrict(&self.model_, level.col, lower, upper)
    }

    /// Goes to the next child that is open. False if there is none.
    fn backtrack(&mut self) -> bool {
        while let Some(level) = self.levels_.last_mut() {
            self.box_.undo(&self.model_, level.mark);
            if level.last || level.objective > self.limit_ {
                self.levels_.pop();
                continue;
            }
            level.up = !level.up;
            level.last = true;
            let level = *level;
            if self.enter(&level) {
                return true;
            }
        }
        false
    }
}
