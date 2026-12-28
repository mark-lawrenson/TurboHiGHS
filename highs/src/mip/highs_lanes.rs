//! Port of `highs/mip/HighsLanes.h`.
//!
//! In C++ a lane reads the data of the MIP solver while the main thread works on
//! them. Here the lanes own copies of the little they need of it: the model,
//! the limits and the clock.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_box::HighsBoxModel;
use crate::mip::highs_box_search::HighsBranchingCosts;
use crate::mip::highs_lane::{HighsLane, Inputs, Sizes};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::{HighsMipSolverData, UpperLimit, kSolutionSourceSubMip, search_inputs, solution_feasible};
use crate::mip::highs_mip_worker::{HighsMipWorker, MipView};
use crate::mip::highs_node_lp::OutOfTime;
use crate::mip::highs_pseudocost::HighsPseudocostInitialization;
use crate::mip::highs_round_end::{HighsRoundEnd, Participation};
use crate::mip::highs_work_clock::{HighsWorkClock, Scope};
use crate::parallel::highs_parallel::{TaskGroup, yield_to_any};
use crate::util::highs_int::{HighsInt, HighsUInt};

/// The work that a box may take, in picoseconds: this in the first lane, and
/// twice, four and eight times as much in the next ones, since some models
/// need small boxes and others large ones
const kSmallestCap: i64 = 5000000000;

/// A lane that is this far ahead of what the round can hold it to so far rests
/// until it no longer is, and leaves the cache and the processor's power to
/// the workers. When a lane works depends on time, but never what it does.
const kLead: i64 = 10000000000;

/// The share of a window that a lane is held to. Work is not counted equally
/// well everywhere: for the same counted work a lane can take 1.4 times as
/// long as the longest worker of a round, and 2.3 times as long as the main
/// thread at the root. With these shares it still arrives in time.
pub(super) const kShareOfRound: f64 = 0.5;
const kShareOfRoot: f64 = 0.35;

struct Point {
    clock: i64, // of the lane when it was found
    objective: f64,
    x: Vec<f64>,
}

struct BoxEnd {
    clock: i64,
    sizes: Sizes,
}

struct Lane {
    search: Option<HighsLane>,
    begin: bool,          // with the inputs, before anything else
    clock: i64,           // how far the lane has come
    due: i64,             // how far it counts
    start: i64,           // in the current round, or -1
    best: Point,          // of those that count, or where it began
    sizes: Sizes,         // after the last box that counts
    points: Vec<Point>,   // beyond the due, or not looked at yet
    box_ends: Vec<BoxEnd>,
}

/// What all lanes read
struct Shared {
    /// What the model is made from. The first lane does it
    source: Mutex<Option<(HighsLp, HighsBasis)>>,
    model: OnceLock<Arc<HighsBoxModel>>,
    feastol: f64,
    random_seed: HighsUInt,
    limit: UpperLimit,
    out_of_time: OutOfTime,
    /// `worker_clock_stop`
    stop: Arc<AtomicI64>,
}

/// What the threads of a parallel round do while they have no worker: each has a
/// lane, which searches small boxes around the incumbent. The cut rounds of the
/// root have lanes too, on the threads that it leaves idle.
///
/// Counted work alone decides which points count. A lane has a clock that runs
/// on its own work. A round offers it the time from the finish of its worker, or
/// from the start if it has none, to the finish of the longest one. The offers
/// add up to the lane's due, and a point counts once the due has passed the
/// clock at which it was found. So a lane has to come as far as its due before
/// the round can end. It runs a little ahead, which makes it rare that anyone
/// waits for it, and rests when it is further ahead than that.
///
/// Some windows are too short to offer a lane anything. In a small model all of
/// them can be, and waking the threads each time would take longer than its own
/// work does. So lanes stay closed while windows are that short on average.
///
/// When the best known point is better than the best one of a lane that counts,
/// the lane goes back to its due and begins again there. What it did beyond its
/// due is dropped.
pub struct HighsLanes {
    /// A round locks each lane once, on the thread that runs it
    lanes_: Vec<Mutex<Lane>>,
    /// The last LP point of each worker
    lp_points_: Vec<Mutex<Vec<f64>>>,
    shared_: Option<Shared>,
    /// What lanes begin with
    inputs_: Arc<Inputs>,
    num_inputs_: HighsUInt,
    share_: f64, // in the current round
    // Counted work: of the main thread when the root began, and of all windows
    // so far
    root_began_: i64,
    work_in_windows_: i64,
    num_windows_: i64,
}

/// Where the longest worker would finish if the round ended now, or later: as
/// far as the workers have published, and as much as they can have done since
struct Forecast<'a> {
    round_end: &'a HighsRoundEnd,
    published: i64,
    since: Instant,
}

impl Forecast<'_> {
    fn longest(&mut self) -> i64 {
        let published = self.round_end.furthest();
        let now = Instant::now();
        if published != self.published {
            self.since = now;
        }
        self.published = published;
        // No machine is expected to do more than four counted seconds in one
        published + 4000 * (now - self.since).as_nanos() as i64
    }
}

impl Shared {
    fn new(ms: &HighsMipSolver, md: &HighsMipSolverData) -> Self {
        let mut lp = ms.model().clone();
        lp.offset_ = 0.0;
        // The due is counted work, which can take a lane minutes in a large model.
        // So can a single start of the kernel
        let (timer, limit) = (ms.timer_.clone(), ms.options().time_limit);
        Shared {
            source: Mutex::new(Some((lp, md.firstrootbasis.clone()))),
            model: OnceLock::new(),
            feastol: md.progress.feastol,
            random_seed: ms.options().random_seed as HighsUInt,
            limit: md.progress.upper_limit_rule(),
            out_of_time: Arc::new(move || limit < kHighsInf && timer.read(0) >= limit),
            stop: md.worker_clock_stop.clone(),
        }
    }

    fn model(&self) -> &Arc<HighsBoxModel> {
        self.model.get_or_init(|| {
            let _apart = Scope::new(false); // no lane is charged for it
            let source = self.source.lock().unwrap().take();
            let (lp, basis) = source.expect("the model is made once");
            Arc::new(HighsBoxModel::new(lp, basis, self.feastol))
        })
    }

    fn search_ends(&self) -> bool {
        self.stop.load(Ordering::Relaxed) != i64::MAX
    }

    fn limit_for(&self, objective: f64) -> f64 {
        limit_for(&self.limit, objective)
    }
}

/// A smaller gain than this can be one within the tolerances
fn least_gain(objective: f64) -> f64 {
    1e-5 * objective.abs().max(1.0)
}

fn limit_for(rule: &UpperLimit, objective: f64) -> f64 {
    let least = objective - least_gain(objective);
    let limit = rule.new_limit(0.0, objective, 0.0, 0.0);
    if least < limit { least } else { limit }
}

/// Whether an objective is better than the best known one
fn gains(known: f64, objective: f64) -> bool {
    known == kHighsInf || objective <= known - 0.99 * least_gain(known)
}

/// How much further a lane is held to after a window of counted time
fn offer(share: f64, window: i64) -> i64 {
    0.max((share * window as f64 - 2e8) as i64)
}

fn get<T>(lane: &mut Mutex<T>) -> &mut T {
    lane.get_mut().unwrap_or_else(PoisonError::into_inner)
}

impl HighsLanes {
    pub fn new(num_lanes: HighsInt) -> Self {
        let lane = |_| {
            Mutex::new(Lane {
                search: None,
                begin: false,
                clock: 0,
                due: 0,
                start: -1,
                best: Point { clock: 0, objective: kHighsInf, x: Vec::new() },
                sizes: Sizes::default(),
                points: Vec::new(),
                box_ends: Vec::new(),
            })
        };
        HighsLanes {
            lanes_: (0..num_lanes).map(lane).collect(),
            lp_points_: (0..num_lanes).map(|_| Mutex::default()).collect(),
            shared_: None,
            inputs_: Arc::default(),
            num_inputs_: 0,
            share_: 0.0,
            root_began_: HighsWorkClock::read(),
            work_in_windows_: 0,
            num_windows_: 0,
        }
    }

    /// Before a round, on the main thread. Returns whether a window of average
    /// length offers lanes work, and any of those from first to end - 1, which can
    /// run in it, has something to do.
    pub fn open(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData, first: usize, end: usize, share: f64) -> bool {
        self.share_ = share;
        // What the root did before its first window counts as one
        if self.num_windows_ == 0 {
            self.count(HighsWorkClock::read() - self.root_began_);
        }
        if offer(share, self.work_in_windows_ / self.num_windows_) == 0 || !self.turn(ms, md) {
            return false;
        }
        for lane in &mut self.lanes_ {
            get(lane).start = -1;
        }
        // A lane that has nothing left to do can have found that out ahead of its
        // due, in some runs only. So it is asleep once its due has come as far.
        self.lanes_[first..end].iter_mut().any(|lane| {
            let lane = get(lane);
            lane.begin || lane.search.as_ref().is_none_or(|search| !search.done()) || lane.clock > lane.due
        })
    }

    /// The LP point of a worker at its first node in the round, or of the root
    /// before one of its cut rounds
    pub fn note_point(&self, i: usize, point: &[f64], num_col: usize) {
        // An LP that was solved again without success can have lost its point
        if let Some(point) = point.get(..num_col) {
            let mut last = self.lp_points_[i].lock().unwrap();
            last.clear();
            last.extend_from_slice(point);
        }
    }

    /// Runs a lane on this thread, whose worker, if it had one, has finished. It
    /// returns once the round is over and the lane has reached its due, or when it
    /// has nothing left to do, or after the time limit, when a new box would only
    /// hold up the end of the solve.
    pub fn run(&self, i: usize, round_end: &HighsRoundEnd) {
        let mut lane = self.lanes_[i].lock().unwrap();
        let Lane { search, begin, clock: lane_clock, due, start, sizes, points, box_ends, .. } = &mut *lane;
        *start = round_end.finish_of(i);
        if !*begin && search.as_ref().is_some_and(HighsLane::done) {
            return;
        }
        let _clock = Scope::new(true);
        let shared = self.shared_.as_ref().expect("the round has lanes");
        let model = shared.model();
        let search = search.get_or_insert_with(|| {
            HighsLane::new(model.clone(), kSmallestCap << (i % 4), Some(shared.out_of_time.clone()))
        });
        let before = *lane_clock;
        if *begin {
            *begin = false;
            let seed = shared.random_seed.wrapping_add(self.num_inputs_.wrapping_mul(1009)).wrapping_add(i as HighsUInt);
            search.begin(self.inputs_.clone(), seed, sizes);
        }
        let clock = || before + HighsWorkClock::read();
        // How far the lane has to come if the longest worker finishes at this clock
        let target = |longest: i64| *due + offer(self.share_, longest - *start);
        let mut forecast = Forecast { round_end, published: -1, since: Instant::now() };
        search.run(
            || {
                if (shared.out_of_time)() {
                    return true;
                }
                let longest = round_end.longest();
                if longest >= 0 {
                    return clock() >= target(longest) || shared.search_ends();
                }
                let now = clock();
                // An idle thread takes tasks that workers have spawned
                let _apart = Scope::new(false);
                while yield_to_any() {}
                if now >= target(forecast.longest()) + kLead {
                    while round_end.longest() < 0 && now >= target(forecast.longest()) {
                        if !yield_to_any() {
                            round_end.rest(Duration::from_millis(1));
                        }
                    }
                }
                false
            },
            |point, objective| {
                let rows = (&model.ARstart[..], &model.ARindex[..], &model.ARvalue[..]);
                if !solution_feasible(&model.lp, rows, shared.feastol, point) {
                    return kHighsInf;
                }
                points.push(Point { clock: clock(), objective, x: point.to_vec() });
                shared.limit_for(objective)
            },
            |sizes| box_ends.push(BoxEnd { clock: clock(), sizes: *sizes }),
        );
        *lane_clock = clock();
    }

    /// After every window, with lanes or without: the clock at which its longest
    /// worker finished
    pub fn count(&mut self, longest: i64) {
        self.work_in_windows_ += longest;
        self.num_windows_ += 1;
    }

    /// After a round whose longest worker finished at this clock, on the main
    /// thread. The best point that counts and that the original model accepts
    /// becomes the incumbent.
    pub fn close(&mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, longest: i64) {
        let share = self.share_;
        let mut found: Vec<&Point> = Vec::new();
        for lane in &mut self.lanes_ {
            let lane = get(lane);
            if lane.start >= 0 {
                lane.due += offer(share, longest - lane.start);
            }
            let due = lane.due;
            let k = lane.box_ends.iter().take_while(|end| end.clock <= due).count();
            if let Some(last) = lane.box_ends.drain(..k).last() {
                lane.sizes = last.sizes;
            }
            let k = lane.points.iter().take_while(|point| point.clock <= due).count();
            let Some(best) = lane.points.drain(..k).last() else { continue };
            lane.best = best;
            found.push(&lane.best);
        }
        found.sort_by(|a, b| a.objective.partial_cmp(&b.objective).unwrap());
        for point in found {
            if !gains(md.progress.upper_bound, point.objective) {
                return;
            }
            // Checked first, because try_solution would solve LPs to repair the point
            let inputs = search_inputs!(md, false);
            let (feasible, objective) = HighsMipWorker::transform_new_integer_feasible_solution(
                MipView::Serial(ms, &inputs), &md.progress, &point.x);
            if !feasible || !gains(md.progress.upper_bound, objective) {
                continue;
            }
            md.try_solution(ms, &point.x, kSolutionSourceSubMip);
            return;
        }
    }

    /// Does work() on the main thread, outside of the rounds of the tree search,
    /// with lanes on `num` other threads, if there are any, which have to be free.
    /// Returns whether they have brought a better incumbent.
    pub fn beside(
        &mut self, ms: &mut HighsMipSolver, md: &mut HighsMipSolverData, num: HighsInt,
        work: impl FnOnce(&mut HighsMipSolver, &mut HighsMipSolverData),
    ) -> bool {
        let num = num.max(0) as usize;
        if !self.open(ms, md, 1, 1 + num, kShareOfRoot) {
            let before = HighsWorkClock::read();
            work(ms, md);
            self.count(HighsWorkClock::read() - before);
            return false;
        }
        let round_end = Arc::new(HighsRoundEnd::new(1, 1, 1 + num as HighsInt));
        TaskGroup::scope(|tasks| {
            for i in 1..=num {
                let (lanes, round_end) = (&*self, &round_end);
                tasks.spawn_on_worker(move || {
                    round_end.start();
                    lanes.run(i, round_end);
                });
            }
            let _participation = Participation::new(&round_end, 0);
            work(ms, md);
        });
        let longest = round_end.longest();
        self.count(longest);
        md.telemetry.add_to_path(longest);
        let old = md.progress.upper_bound;
        self.close(ms, md, longest);
        md.progress.upper_bound < old
    }

    /// Turns the lanes whose best point is worse than the incumbent to it. False
    /// if there is none.
    fn turn(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData) -> bool {
        let progress = &md.progress;
        if progress.incumbent.is_empty() || progress.upper_limit == kHighsInf {
            return false;
        }
        let mut objective = 0.0;
        for (cost, x) in ms.model().col_cost_[..ms.num_col() as usize].iter().zip(&progress.incumbent) {
            objective += cost * x;
        }
        let tol = 1e-9 * objective.abs().max(1.0);
        let mut copied = false;
        for i in 0..self.lanes_.len() {
            if get(&mut self.lanes_[i]).best.objective <= objective + tol {
                continue;
            }
            if !copied {
                self.copy_inputs(ms, md, objective);
            }
            copied = true;
            let lane = get(&mut self.lanes_[i]);
            lane.begin = true;
            lane.clock = lane.due;
            lane.best.objective = objective;
            lane.points.clear();
            lane.box_ends.clear();
        }
        true
    }

    fn copy_inputs(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData, objective: f64) {
        let shared = self.shared_.get_or_insert_with(|| Shared::new(ms, md));
        let limit = shared.limit_for(objective);
        let costs = HighsPseudocostInitialization::new(md.get_pseudo_cost(), 1);
        let to_f64 = |samples: Vec<HighsInt>| samples.into_iter().map(f64::from).collect();
        self.inputs_ = Arc::new(Inputs {
            point: md.progress.incumbent.clone(),
            limit: if limit < md.progress.upper_limit { limit } else { md.progress.upper_limit },
            lower: md.get_domain().col_lower_.clone(),
            upper: md.get_domain().col_upper_.clone(),
            costs: HighsBranchingCosts {
                up: costs.pseudocostup,
                down: costs.pseudocostdown,
                numUp: to_f64(costs.nsamplesup),
                numDown: to_f64(costs.nsamplesdown),
                average: costs.cost_total,
            },
            lp_points: self.lp_points_.iter_mut().map(|point| get(point).clone()).filter(|point| !point.is_empty()).collect(),
        });
        self.num_inputs_ = self.num_inputs_.wrapping_add(1);
    }
}

/// `mip-lanes-time-limit` of `check/TestMipSolver.cpp`
#[test]
fn mip_lanes_time_limit() {
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::h_struct::HighsSolution;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::lp_data::highs_options::HighsOptions;
    use crate::mip::highs_work_clock::Cost;
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    // The LP of any box leaves room for a better point than the incumbent, but
    // there is none, so a lane has work for long
    let num_col = 2001;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col as HighsInt;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0; num_col];
    lp.col_lower_ = vec![0.0; num_col];
    lp.col_upper_ = vec![1.0; num_col];
    lp.integrality_ = vec![HighsVarType::kInteger; num_col];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![num_col as f64];
    lp.a_matrix_.start_ = (0..=num_col as HighsInt).collect();
    lp.a_matrix_.index_ = vec![0; num_col];
    lp.a_matrix_.value_ = vec![2.0; num_col];
    lp.set_matrix_dimensions();

    let time_limit = 0.1;
    let mut options = HighsOptions::default();
    options.output_flag = false;
    options.set_log_options();
    options.time_limit = time_limit;
    let mut ms = HighsMipSolver::new(&HighsCallback::default(), &options, &lp, &HighsSolution::default(), false, 0);
    ms.mipdata = Some(HighsMipSolverData::new(&ms));
    ms.mipdata.as_mut().unwrap().progress.feastol = 1e-6;
    ms.setup_domain_propagation();
    let mut md = ms.mipdata.take().unwrap();
    md.progress.incumbent = vec![0.0; num_col];
    md.progress.incumbent[..num_col / 2].fill(1.0);
    md.progress.upper_bound = -((num_col / 2) as f64);
    md.progress.upper_limit = md.progress.upper_bound;

    // The main thread counts hours of work at once, and then the lanes are due to
    // do a share of it
    HighsTaskExecutor::initialize(4);
    let mut lanes = HighsLanes::new(4);
    let hours = 10000000000000000;
    lanes.count(hours);
    ms.timer_.start(0);
    let start = Instant::now();
    lanes.beside(&mut ms, &mut md, 3, |_, _| HighsWorkClock::add(Cost::kLpEntry, hours / 10000));
    let time = start.elapsed().as_secs_f64();
    assert!(time >= time_limit);
    assert!(time < 10.0 * time_limit);
    HighsTaskExecutor::shutdown(true);
}
