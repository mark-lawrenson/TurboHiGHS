//! Port of `highs/mip/HighsEarlySearch.h` and `highs/mip/HighsEarlySearch.cpp`.
//!
//! The tasks own what they read: `Shared` holds the original model behind an `Arc`
//! that the MIP solver has too, and copies of the four options. The C++ tasks hold a
//! reference to the MIP solver instead. The task group stays with the main thread, in
//! `HighsEarlySearch`, which stops the search and waits for it when it is dropped.
#![forbid(unsafe_code)]

use crate::util::highs_integers::QuickRound;
use std::cell::RefCell;
use std::cmp::Ordering as Order3;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{
    HighsModelStatus, HighsVarType, ObjSense, kCallbackSimplexInterrupt, kHighsInf, kHighsOffString,
};
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_utils::calculate_row_values_quad;
use crate::lp_data::highs_options::{HighsOptions, kSimplexString};
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_box::{HighsBox, HighsBoxModel};
use crate::mip::highs_mip_solver::{HighsMipSolver, MipViolation};
use crate::mip::highs_mip_solver_data::{
    kSolutionSourceFeasibilityJump, kSolutionSourceHeuristic, kSolutionSourceTrivialL, kSolutionSourceTrivialP,
    kSolutionSourceTrivialU, kSolutionSourceTrivialZ,
};
use crate::mip::highs_node_lp::{smax, smin};
use crate::mip::highs_work_clock::Scope;
use crate::parallel::highs_parallel::{self, TaskGroup};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;

/// A solution of the model as the user gave it
#[derive(Clone, Debug)]
pub struct HighsEarlySolution {
    pub x: Vec<f64>,
    /// in the sense of the model
    pub objective: f64,
    pub bound_violation: f64,
    pub integrality_violation: f64,
    pub row_violation: f64,
    pub source: i32,
    /// Of the best solution that needs no tolerance: only that one can show that
    /// a result is wrong. One that misses a row by the tolerance can be much
    /// better than an optimal solution that does not
    pub strict_objective: f64,
}

impl Default for HighsEarlySolution {
    fn default() -> Self {
        HighsEarlySolution {
            x: Vec::new(),
            objective: kHighsInf,
            bound_violation: 0.0,
            integrality_violation: 0.0,
            row_violation: 0.0,
            source: -1,
            strict_objective: kHighsInf,
        }
    }
}

impl HighsEarlySolution {
    pub fn exists(&self) -> bool {
        self.objective != kHighsInf
    }
}

/// Looks for solutions of the model as the user gave it, on the threads that
/// wait while the main thread presolves it. One runs Feasibility Jump, others
/// dive: they fix the integer columns one by one and propagate, without
/// an LP until only continuous columns are left. Once there is a solution they
/// look for a better one: by dives, or by repair chains with the option
/// mip_heuristic_run_repair_chains, whichever gains more on this model. The
/// search goes on beside the first LP of the root node.
///
/// The MIP search never sees what is found here, as it comes at another moment
/// in each run: a bound or a node that depended on it could not be repeated.
/// The main thread reports the solutions to the user, and returns the best one
/// if a limit stops the search before it has a better one. If one shows that the
/// result is wrong, solveMip solves the MIP again.
pub struct HighsEarlySearch {
    shared: Arc<Shared>,
    // Only while the search runs: `own_threads` needs a thread without open tasks
    tasks_: RefCell<Option<TaskGroup<'static>>>,
}

/// Ends the search beside the root LP when that is done, also when it panics
#[must_use]
pub(super) struct Beside(Rc<HighsEarlySearch>);

impl Drop for Beside {
    fn drop(&mut self) {
        self.0.end();
    }
}

impl HighsEarlySearch {
    /// On a smaller model presolve ends before a search beside it can help, and
    /// starting and stopping the search takes time from the main thread
    pub const kMinNonzeros: HighsInt = 5000;
    /// The jump and each lane have a copy of the model. On a larger one that can
    /// take the memory that the solve needs, and a copy takes long to end
    pub const kMaxNonzeros: HighsInt = 10000000;

    /// Starts the search
    pub fn new(original: Arc<HighsLp>, options: &HighsOptions) -> Self {
        let shared = Arc::new(Shared {
            original,
            feastol: options.mip_feasibility_tolerance,
            random_seed: options.random_seed as HighsUInt,
            run_repair_chains: options.mip_heuristic_run_repair_chains,
            run_feasibility_jump: options.mip_heuristic_run_feasibility_jump,
            model: OnceLock::new(),
            stop: Arc::default(),
            news: AtomicBool::new(false),
            best: Mutex::default(),
            best_cost: AtomicU64::new(kHighsInf.to_bits()),
        });
        let tasks = TaskGroup::new();
        let search = shared.clone();
        tasks.spawn(move || search.run());
        HighsEarlySearch { shared, tasks_: RefCell::new(Some(tasks)) }
    }

    /// The model that it searches
    pub(super) fn original(&self) -> &Arc<HighsLp> {
        &self.shared.original
    }

    /// Asks the search to end, without waiting for it
    pub fn request_stop(&self) {
        self.shared.stop.store(true, Ordering::Relaxed);
    }

    /// Ends the search and waits for it. For the thread that started it, when it
    /// has no younger task
    pub fn stop(&self) {
        self.end();
    }

    fn end(&self) {
        self.request_stop();
        let Some(tasks) = self.tasks_.take() else { return };
        if std::thread::panicking() {
            // cancels what has not started and waits for the rest, without a
            // second panic
            drop(tasks);
        } else {
            tasks.task_wait();
        }
    }

    /// Goes on with the search until the result is dropped, on threads of which
    /// num_free have to be free: until there is a solution, and for at most a second
    /// to improve it. For a search that has been stopped.
    ///
    /// The C++ function gets the work to do on the main thread
    pub(super) fn beside(self: &Rc<Self>, num_free: HighsInt) -> Beside {
        debug_assert!(self.tasks_.borrow().is_none());
        // A short presolve can end before there is a model
        if self.shared.model.get().is_some() && num_free > 0 {
            self.shared.stop.store(false, Ordering::Relaxed);
            let tasks = TaskGroup::new();
            // A first solution is worth more lanes than a better one
            let num_lanes =
                if self.shared.best_cost() != kHighsInf { 1 } else { num_free.min(self.shared.num_lanes()) };
            for lane in 0..num_lanes {
                let search = self.shared.clone();
                tasks.spawn(move || search.run_lane(lane, num_lanes, true));
            }
            *self.tasks_.borrow_mut() = Some(tasks);
        }
        Beside(self.clone())
    }

    /// Whether there is something better than what was taken last
    pub fn has_news(&self) -> bool {
        self.shared.news.load(Ordering::Relaxed)
    }

    pub fn take(&self) -> HighsEarlySolution {
        let best = self.shared.lock();
        self.shared.news.store(false, Ordering::Relaxed);
        best.solution.clone()
    }
}

impl Drop for HighsEarlySearch {
    fn drop(&mut self) {
        self.end();
    }
}

/// What a lane can do for a better solution. Which of them pays depends on the
/// model, so the lanes keep a record of it
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Dives,
    Chains,
}

#[derive(Clone, Copy, Default)]
struct Payoff {
    gain: f64, // relative to the cost
    seconds: f64,
}

/// What `best_mutex_` guards
struct Best {
    solution: HighsEarlySolution,
    strict_cost: f64,     // of its strict objective
    payoffs: [Payoff; 2], // of late
}

impl Default for Best {
    fn default() -> Self {
        Best { solution: HighsEarlySolution::default(), strict_cost: kHighsInf, payoffs: Default::default() }
    }
}

struct Shared {
    original: Arc<HighsLp>,
    feastol: f64,
    random_seed: HighsUInt,
    run_repair_chains: bool,
    run_feasibility_jump: bool,
    /// The original model as a minimisation without offset, with the bounds of
    /// integer columns rounded
    model: OnceLock<Arc<HighsBoxModel>>,
    stop: Arc<AtomicBool>,
    news: AtomicBool,
    best: Mutex<Best>,
    best_cost: AtomicU64, // of the best solution, in the model above
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    fn best_cost(&self) -> f64 {
        f64::from_bits(self.best_cost.load(Ordering::Relaxed))
    }

    fn lock(&self) -> MutexGuard<'_, Best> {
        self.best.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The best solution so far, if there is one
    fn best_point(&self) -> Vec<f64> {
        self.lock().solution.x.clone()
    }

    fn next_kind(&self, lane: HighsInt, random: &mut HighsRandom) -> Kind {
        let best = self.lock();
        let [dives, chains] = best.payoffs;
        // Half of the lanes each until both have been tried
        if dives.seconds == 0.0 || chains.seconds == 0.0 {
            return if lane % 2 == 0 { Kind::Chains } else { Kind::Dives };
        }
        let chains_lead = chains.gain * dives.seconds - dives.gain * chains.seconds;
        if chains_lead == 0.0 {
            return if random.integer_sup(2) == 0 { Kind::Chains } else { Kind::Dives };
        }
        // The other kind now and then, since what pays changes
        if (chains_lead > 0.0) == (random.integer_sup(8) != 0) { Kind::Chains } else { Kind::Dives }
    }

    fn count(&self, kind: Kind, gain: f64, duration: Duration) {
        let mut best = self.lock();
        let payoff = &mut best.payoffs[kind as usize];
        payoff.gain = 0.7 * payoff.gain + gain;
        payoff.seconds = 0.7 * payoff.seconds + smax(1e-6, duration.as_secs_f64());
    }

    fn num_lanes(&self) -> HighsInt {
        // With the main thread and the first jump that is half of eight threads, so
        // that none has to share a core where a core has two. More lanes find little
        // more, and slow presolve down. A lane has a copy of the model for its jumps,
        // so a large model gets fewer of them
        let num_nz = self.original.a_matrix_.num_nz().max(1);
        (highs_parallel::num_threads() / 4).min(20000000 / num_nz).max(1)
    }

    /// An error here says nothing about the solve beside it, which goes on. The C++
    /// catches what derives from std::exception
    fn run_lane(self: &Arc<Self>, lane: HighsInt, num_lanes: HighsInt, at_root: bool) {
        if self.stopped() {
            return;
        }
        let _apart = Scope::new(false);
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if let Some(model) = self.model.get() {
                Diver::new(self.clone(), model.clone(), lane, num_lanes, at_root).run();
            }
        }));
    }

    fn run(self: &Arc<Self>) {
        if self.stopped() {
            return;
        }
        // No worker of the search is charged for what runs here. An error here says
        // nothing about the solve beside it: it may still have enough memory
        let _apart = Scope::new(false);
        let _ = catch_unwind(AssertUnwindSafe(|| {
            self.trivial_points();
            if self.stopped() {
                return;
            }
            let model = self.make_model();
            let num_lanes = self.num_lanes();
            let divers = TaskGroup::new();
            for lane in 0..num_lanes {
                let search = self.clone();
                divers.spawn(move || search.run_lane(lane, num_lanes, false));
            }
            let _ = catch_unwind(AssertUnwindSafe(|| {
                if self.run_feasibility_jump {
                    let lp = &model.lp;
                    let mut x: Vec<f64> = lp
                        .col_lower_
                        .iter()
                        .zip(&lp.col_upper_)
                        .map(|(&lower, &upper)| start_value(lower, upper))
                        .collect();
                    // The efforts are those of HighsMipSolverData::feasibilityJump
                    self.feasibility_jump(&mut x, kHighsInf, 1024, 256, self.random_seed, None);
                }
            }));
            divers.task_wait();
        }));
    }

    fn make_model(&self) -> Arc<HighsBoxModel> {
        let mut lp: HighsLp = (*self.original).clone();
        if lp.sense_ == ObjSense::kMaximize {
            lp.sense_ = ObjSense::kMinimize;
            for cost in &mut lp.col_cost_ {
                *cost = -*cost;
            }
        }
        lp.offset_ = 0.0;
        for col in 0..lp.num_col_ as usize {
            if lp.integrality_[col] == HighsVarType::kContinuous {
                continue;
            }
            lp.integrality_[col] = HighsVarType::kInteger;
            lp.col_lower_[col] = (lp.col_lower_[col] - self.feastol).quick_ceil();
            lp.col_upper_[col] = (lp.col_upper_[col] + self.feastol).quick_floor();
        }
        let model = Arc::new(HighsBoxModel::new(lp, HighsBasis::default(), self.feastol));
        self.model.get_or_init(|| model).clone()
    }

    /// Whether the point keeps to the model without any tolerance
    fn is_strict(&self, x: &[f64], row_value: &[f64]) -> bool {
        let lp = &*self.original;
        (0..lp.num_col_ as usize).all(|col| {
            x[col] >= lp.col_lower_[col]
                && x[col] <= lp.col_upper_[col]
                && (lp.integrality_[col] == HighsVarType::kContinuous || x[col] == x[col].quick_round())
        }) && (0..lp.num_row_ as usize)
            .all(|row| row_value[row] >= lp.row_lower_[row] && row_value[row] <= lp.row_upper_[row])
    }

    /// Keeps the point if it is feasible and better than the best one, and its
    /// objective if that is the best without the tolerance. Returns whether it is
    /// feasible, and adds to gain what it improves the best one by
    fn offer(&self, x: &[f64], source: i32, gain: Option<&mut f64>) -> bool {
        let lp = &*self.original;
        let mut violation = MipViolation::default();
        let mut objective = HighsCDouble::from(0.0);
        let mut row_value = Vec::new();
        calculate_row_values_quad(lp, x, &mut row_value, -1);
        if !HighsMipSolver::solution_feasible_with_tolerance(
            self.feastol,
            lp,
            x,
            Some(&row_value),
            &mut violation,
            &mut objective,
        ) {
            return false;
        }
        let strict = self.is_strict(x, &row_value);
        let value = f64::from(objective);
        let cost = f64::from((objective - lp.offset_) * (lp.sense_ as i32 as f64));
        let mut best = self.lock();
        if strict && cost < best.strict_cost {
            best.strict_cost = cost;
            best.solution.strict_objective = value;
            self.news.store(true, Ordering::Relaxed);
        }
        let last_cost = self.best_cost();
        if cost >= last_cost {
            return true;
        }
        if let Some(gain) = gain
            && last_cost != kHighsInf
        {
            *gain += (last_cost - cost) / smax(smax(1.0, last_cost.abs()), cost.abs());
        }
        let solution = &mut best.solution;
        solution.x.clear();
        solution.x.extend_from_slice(x);
        solution.objective = value;
        solution.bound_violation = violation.bound_violation;
        solution.row_violation = violation.row_violation;
        solution.integrality_violation = violation.integrality_violation;
        solution.source = source;
        self.best_cost.store(cost.to_bits(), Ordering::Relaxed);
        self.news.store(true, Ordering::Relaxed);
        true
    }

    /// The points that HighsMipSolverData::trivialHeuristics tries after presolve
    fn trivial_points(&self) {
        let lp = &*self.original;
        let num_col = lp.num_col_ as usize;
        let matrix = &lp.a_matrix_;
        let mut lower = vec![0.0; num_col];
        let mut upper = vec![0.0; num_col];
        let mut lock_point = vec![0.0; num_col];
        let mut finite_lower = true;
        let mut finite_upper = true;
        let mut zero_in_bounds = true;
        for col in 0..num_col {
            if lp.integrality_[col] == HighsVarType::kContinuous {
                return;
            }
            lower[col] = lp.col_lower_[col].quick_ceil();
            upper[col] = lp.col_upper_[col].quick_floor();
            if !(lower[col] <= upper[col]) {
                return;
            }
            finite_lower = finite_lower && lower[col] > -kHighsInf;
            finite_upper = finite_upper && upper[col] < kHighsInf;
            zero_in_bounds = zero_in_bounds && lower[col] <= 0.0 && upper[col] >= 0.0;
            let values = &matrix.value_[matrix.start_[col] as usize..matrix.start_[col + 1] as usize];
            let num_positive = values.iter().filter(|&&value| value > 0.0).count();
            lock_point[col] = if num_positive > values.len() - num_positive { lower[col] } else { upper[col] };
        }
        if zero_in_bounds {
            self.offer(&vec![0.0; num_col], kSolutionSourceTrivialZ, None);
        }
        if finite_lower {
            self.offer(&lower, kSolutionSourceTrivialL, None);
        }
        if finite_upper {
            self.offer(&upper, kSolutionSourceTrivialU, None);
        }
        if finite_lower && finite_upper {
            self.offer(&lock_point, kSolutionSourceTrivialP, None);
        }
    }

    #[cfg(feature = "highsint64")]
    fn feasibility_jump(
        &self, _x: &mut Vec<f64>, _limit: f64, _max_effort: usize, _max_effort_without_gain: usize, _seed: HighsUInt,
        _gain: Option<&mut f64>,
    ) -> bool {
        false
    }

    /// Feasibility Jump from the given point, for a solution that costs at most
    /// limit. The efforts are for each nonzero. Returns whether it finds one, and
    /// leaves the last one in x
    #[cfg(not(feature = "highsint64"))]
    fn feasibility_jump(
        &self, x: &mut Vec<f64>, limit: f64, max_effort: usize, max_effort_without_gain: usize, seed: HighsUInt,
        mut gain: Option<&mut f64>,
    ) -> bool {
        use crate::mip::feasibilityjump::{CallbackControlFlow, FJStatus, FeasibilityJumpSolver, RowType, VarType};

        let model = self.model.get().expect("the model of the early search");
        let lp = &model.lp;
        let mut solver = FeasibilityJumpSolver::new(seed as i32, 1e-9, model.feastol, 1.0);
        // The main thread waits for the end once presolve is over
        solver.callback_effort = 10000;
        for col in 0..lp.num_col_ as usize {
            let (lower, upper) = (lp.col_lower_[col], lp.col_upper_[col]);
            // Presolve tells the user about illegal bounds
            if !(lower <= upper) || lower == kHighsInf || upper == -kHighsInf {
                return false;
            }
            let kind = if lp.integrality_[col] == HighsVarType::kContinuous {
                VarType::Continuous
            } else {
                VarType::Integer
            };
            solver.add_var(kind, lower, upper, lp.col_cost_[col]);
        }
        for row in 0..lp.num_row_ as usize {
            if row & 1023 == 0 && self.stopped() {
                return false;
            }
            let entries = model.ARstart[row] as usize..model.ARstart[row + 1] as usize;
            let (index, value) = (&model.ARindex[entries.clone()], &model.ARvalue[entries]);
            let length = index.len() as i32;
            if lp.row_lower_[row] != -kHighsInf {
                solver.add_constraint(RowType::Gte, lp.row_lower_[row], length, index, value, 0);
            }
            if lp.row_upper_[row] != kHighsInf {
                solver.add_constraint(RowType::Lte, lp.row_upper_[row], length, index, value, 0);
            }
        }
        if limit != kHighsInf && !model.costIndex.is_empty() {
            let length = model.costIndex.len() as i32;
            solver.add_constraint(RowType::Lte, limit, length, &model.costIndex, &model.costValue, 0);
        }

        let num_nz = model.ARvalue.len().max(1);
        let start = x.clone();
        let mut found = false;
        solver.solve(Some(&start), &mut |status: FJStatus| {
            if let Some(solution) = status.solution {
                let point = solution[..status.num_vars as usize].to_vec();
                if self.offer(&point, kSolutionSourceFeasibilityJump, gain.as_deref_mut()) {
                    found = true;
                    *x = point;
                }
            }
            if self.stopped()
                || status.total_effort > max_effort * num_nz
                || status.effort_since_last_improvement > max_effort_without_gain * num_nz
            {
                CallbackControlFlow::Terminate
            } else {
                CallbackControlFlow::Continue
            }
        });
        found
    }
}

/// The lower bound, or the upper one if that is infinite, or zero
fn start_value(lower: f64, upper: f64) -> f64 {
    if lower != -kHighsInf {
        lower
    } else if upper != kHighsInf {
        upper
    } else {
        0.0
    }
}

/// `operator<` on pairs of a double and an index
fn by_key(a: (f64, HighsInt), b: (f64, HighsInt)) -> Order3 {
    a.0.partial_cmp(&b.0).unwrap_or(Order3::Equal).then(a.1.cmp(&b.1))
}

/// How a chain begins
const K_STEP_DOWN: usize = 0; // a column moves by one unit to its cheaper side
const K_FAR_DOWN: usize = 1; // the same as far as its bound
const K_ANY_STEP: usize = 2; // an integer column moves by one unit to any side
const K_STEP_UP: usize = 3; // a column moves by one unit to its dearer side
const K_NUM_KINDS: usize = 4;

/// About 0.1 s
const K_PATIENCE: i64 = 25000000;
const K_FIRST_CYCLE: i64 = 5 * K_PATIENCE;
const K_LONGEST_CYCLE: i64 = 40 * K_PATIENCE;
/// A chain ends without a repair when it has moved so many columns, or has
/// broken so many rows
const K_MAX_MOVED: usize = 200;
const K_MAX_BROKEN: usize = 1000;

/// What a lane lends its chains: its random numbers, and the sum of what their
/// solutions gain
struct Lent<'a> {
    random: &'a mut HighsRandom,
    gain: &'a mut f64,
}

/// Repair chains: improve a solution without an LP. A chain moves one column,
/// mends each row that this breaks by moving another column, and never turns a
/// column back (Blaise, Artigues and Benoist, 2020, there for rows of two and
/// three columns). Then columns nearby move to their cheaper side as far as the
/// rows allow. A chain that leaves no better solution is taken back.
///
/// Its clock is the number of matrix entries that it reads, so that its limits
/// do not depend on the machine.
struct Chains {
    search: Arc<Shared>,
    model: Arc<HighsBoxModel>,
    // columns that are not fixed
    costed_: Vec<HighsInt>,
    integers_: Vec<HighsInt>,
    has_continuous_: bool,
    x_: Vec<f64>,
    row_value_: Vec<f64>,
    cost_: f64,
    work_: i64,
    // The chain that runs: the side to which a column has moved, and its value
    // before
    direction_: Vec<i8>,
    moved_: Vec<(HighsInt, f64)>,
    queued_: Vec<bool>,
    broken_: Vec<HighsInt>,
    nearby_: Vec<HighsInt>,
    gained_: [f64; K_NUM_KINDS],
    spent_: [f64; K_NUM_KINDS],
    is_new_: bool,   // the solution, to these chains
    last_gain_: i64, // the work before it
    best_x_: Vec<f64>,
    best_cost_: f64,
    offered_cost_: f64,
    next_offer_: i64,
    // What chains would have cost that made the solution worse
    losses_: Vec<f64>,
    heat_: f64,
    first_heat_: f64,
    cycle_: i64,
    num_cycles_: HighsInt,
}

fn is_less(cost: f64, than: f64) -> bool {
    cost < than - 1e-9 * smax(1.0, than.abs())
}

impl Chains {
    fn new(search: Arc<Shared>, model: Arc<HighsBoxModel>) -> Self {
        let lp = &model.lp;
        let mut costed_ = Vec::new();
        let mut integers_ = Vec::new();
        let mut has_continuous_ = false;
        for col in 0..lp.num_col_ {
            let c = col as usize;
            if lp.col_lower_[c] == lp.col_upper_[c] {
                continue;
            }
            if lp.col_cost_[c] != 0.0 {
                costed_.push(col);
            }
            if lp.integrality_[c] == HighsVarType::kInteger {
                integers_.push(col);
            } else {
                has_continuous_ = true;
            }
        }
        let (num_col, num_row) = (lp.num_col_ as usize, lp.num_row_ as usize);
        Chains {
            search,
            model,
            costed_,
            integers_,
            has_continuous_,
            x_: Vec::new(),
            row_value_: Vec::new(),
            cost_: 0.0,
            work_: 0,
            direction_: vec![0; num_col],
            moved_: Vec::new(),
            queued_: vec![false; num_row],
            broken_: Vec::new(),
            nearby_: Vec::new(),
            gained_: [1.0; K_NUM_KINDS],
            spent_: [1.0; K_NUM_KINDS],
            is_new_: true,
            last_gain_: 0,
            best_x_: Vec::new(),
            best_cost_: kHighsInf,
            offered_cost_: kHighsInf,
            next_offer_: 0,
            losses_: Vec::new(),
            heat_: 0.0,
            first_heat_: 0.0,
            cycle_: K_FIRST_CYCLE,
            num_cycles_: 0,
        }
    }

    /// Without a cost no solution is better than another
    fn can_improve(&self) -> bool {
        !self.costed_.is_empty()
    }

    fn start(&mut self, x: Vec<f64>) {
        self.x_ = x;
        self.sum_rows();
        self.best_x_.clone_from(&self.x_);
        self.best_cost_ = self.cost_;
        self.offered_cost_ = self.cost_;
        self.is_new_ = true;
        self.last_gain_ = self.work_;
    }

    fn is_better(&self, cost: f64) -> bool {
        self.best_x_.is_empty() || is_less(cost, self.best_cost_)
    }

    /// Whether many chains in a row have not improved the solution
    fn is_quiet(&self) -> bool {
        self.work_ - self.last_gain_ > K_PATIENCE
    }

    /// Runs chains until enough() or is_quiet(). Returns whether the best solution
    /// got better
    fn descend(&mut self, lent: &mut Lent<'_>, enough: impl Fn() -> bool) -> bool {
        let before = self.best_cost_;
        self.heat_ = 0.0;
        if self.is_new_ {
            self.is_new_ = false;
            self.move_all();
            self.keep(lent);
            self.last_gain_ = self.work_;
        }
        let mut num: HighsInt = 1;
        while !self.search.stopped() {
            if self.chain(lent) {
                self.last_gain_ = self.work_;
            }
            if num & 15 == 0 {
                if enough() || self.is_quiet() {
                    break;
                }
                if num & 4095 == 0 || (self.work_ >= self.next_offer_ && is_less(self.cost_, self.best_cost_)) {
                    self.keep(lent);
                }
            }
            num += 1;
        }
        self.keep(lent);
        self.offer(true, lent);
        is_less(self.best_cost_, before)
    }

    /// One cycle of simulated annealing from the best solution: chains that make
    /// it worse are kept too, fewer and fewer of them. Returns whether it found a
    /// better one
    fn anneal(&mut self, lent: &mut Lent<'_>, enough: impl Fn() -> bool) -> bool {
        if self.losses_.len() < 20 {
            return false;
        }
        if self.first_heat_ == 0.0 {
            let mut losses = self.losses_.clone();
            let quarter = losses.len() / 4;
            self.first_heat_ = *losses.select_nth_unstable_by(quarter, f64::total_cmp).1;
        }
        let before = self.best_cost_;
        let began = self.work_;
        let mut num: HighsInt = 0;
        while !self.search.stopped() {
            if num & 15 == 0 {
                let part = (self.work_ - began) as f64 / self.cycle_ as f64;
                if part >= 1.0 || enough() {
                    break;
                }
                self.heat_ = self.first_heat_ * 0.01f64.powf(part);
            }
            self.chain(lent);
            // The next chain can lose a better solution
            if is_less(self.cost_, self.best_cost_) {
                self.keep(lent);
            } else if num & 65535 == 65535 {
                self.sum_rows();
            }
            num += 1;
        }
        self.heat_ = 0.0;
        self.offer(true, lent);
        let better = is_less(self.best_cost_, before);
        self.num_cycles_ += 1;
        if !better {
            self.first_heat_ *= if self.num_cycles_ % 3 == 0 { 8.0 } else { 0.35 };
        }
        self.cycle_ = K_LONGEST_CYCLE.min(self.cycle_ + self.cycle_ / 2);
        self.x_.clone_from(&self.best_x_);
        self.sum_rows();
        if better {
            self.last_gain_ = self.work_;
        }
        better
    }

    fn is_integer(&self, col: usize) -> bool {
        self.model.lp.integrality_[col] == HighsVarType::kInteger
    }

    /// Whether a column can take a step of this size
    fn is_step(&self, col: usize, size: f64) -> bool {
        size > if self.is_integer(col) { 0.5 } else { 1e-9 }
    }

    /// The distance to the bound on the side of dir, 1 or -1
    fn space(&self, col: usize, dir: HighsInt) -> f64 {
        if dir > 0 { self.model.lp.col_upper_[col] - self.x_[col] } else { self.x_[col] - self.model.lp.col_lower_[col] }
    }

    /// By how much an activity breaks the row: above 0 over its upper side, below
    /// 0 under its lower side. Half of the tolerance is left for rounding errors
    fn excess(&self, row: usize, activity: f64) -> f64 {
        let lp = &self.model.lp;
        let tolerance = 0.5 * self.model.feastol;
        if activity > lp.row_upper_[row] + tolerance {
            return activity - lp.row_upper_[row];
        }
        if activity < lp.row_lower_[row] - tolerance {
            return activity - lp.row_lower_[row];
        }
        0.0
    }

    fn sum_rows(&mut self) {
        let lp = &self.model.lp;
        self.row_value_.clear();
        self.row_value_.resize(lp.num_row_ as usize, 0.0);
        self.cost_ = 0.0;
        for col in 0..lp.num_col_ as usize {
            if lp.integrality_[col] == HighsVarType::kInteger {
                self.x_[col] = self.x_[col].quick_round();
            }
            let value = self.x_[col];
            if value == 0.0 {
                continue;
            }
            self.cost_ += lp.col_cost_[col] * value;
            let (index, values) = self.model.column(col);
            for (&row, &a) in index.iter().zip(values) {
                self.row_value_[row as usize] += a * value;
            }
        }
        self.work_ += lp.a_matrix_.num_nz() as i64;
    }

    fn shift(&mut self, col: usize, step: f64) {
        self.x_[col] += step;
        self.cost_ += self.model.lp.col_cost_[col] * step;
        let (index, values) = self.model.column(col);
        for (&row, &a) in index.iter().zip(values) {
            self.row_value_[row as usize] += a * step;
        }
        self.work_ += index.len() as i64;
    }

    /// The longest step to the side of dir that breaks no row
    fn room(&mut self, col: usize, dir: HighsInt) -> f64 {
        let mut most = self.space(col, dir);
        let lp = &self.model.lp;
        let (index, values) = self.model.column(col);
        for (&row, &a) in index.iter().zip(values) {
            if !(most > 0.0) {
                break;
            }
            let row = row as usize;
            let value = a * dir as f64;
            let side = if value > 0.0 { lp.row_upper_[row] } else { lp.row_lower_[row] };
            if side.abs() != kHighsInf {
                most = smin(most, smax(0.0, (side - self.row_value_[row]) / value));
            }
        }
        self.work_ += index.len() as i64;
        if self.is_integer(col) && most != kHighsInf { (most + 1e-9).quick_floor() } else { most }
    }

    fn remember(&mut self, col: usize, dir: HighsInt) {
        if self.direction_[col] != 0 {
            return;
        }
        self.direction_[col] = dir as i8;
        self.moved_.push((col as HighsInt, self.x_[col]));
    }

    /// Moves a column of the chain, and queues the rows that this breaks
    fn move_col(&mut self, col: usize, step: f64) {
        self.remember(col, if step > 0.0 { 1 } else { -1 });
        self.shift(col, step);
        for &row in self.model.column(col).0 {
            let r = row as usize;
            if self.queued_[r] || self.excess(r, self.row_value_[r]) == 0.0 {
                continue;
            }
            self.queued_[r] = true;
            self.broken_.push(row);
        }
    }

    /// The rows that a step breaks, less those that it mends
    fn harm(&mut self, col: usize, step: f64) -> HighsInt {
        let mut num = 0;
        let (index, values) = self.model.column(col);
        for (&row, &a) in index.iter().zip(values) {
            let row = row as usize;
            num += (self.excess(row, self.row_value_[row] + a * step) != 0.0) as HighsInt;
            num -= (self.excess(row, self.row_value_[row]) != 0.0) as HighsInt;
        }
        self.work_ += index.len() as i64;
        num
    }

    /// Mends a row, with one column after the other if one is not enough. Looks
    /// at some columns and takes the one that breaks the fewest other rows. The
    /// cost decides between equals, and matters more once the chain costs more
    /// than limit
    fn mend(&mut self, row: usize, limit: f64, random: &mut HighsRandom) -> bool {
        let from = self.model.ARstart[row];
        let length = self.model.ARstart[row + 1] - from;
        for _ in 0..50 {
            if self.search.stopped() {
                break;
            }
            let over = self.excess(row, self.row_value_[row]);
            if over == 0.0 {
                return true;
            }
            let mut best = None;
            let mut best_score = kHighsInf;
            let first = if length > 1 { random.integer_sup(length) } else { 0 };
            let most = length.min(2000);
            let mut num_seen = 0;
            let mut num_read = 0;
            while num_read != most && num_seen != 12 {
                let place = first + num_read;
                num_read += 1;
                let el = (from + if place < length { place } else { place - length }) as usize;
                let col = self.model.ARindex[el] as usize;
                let value = self.model.ARvalue[el];
                let dir: HighsInt = if (over > 0.0) == (value > 0.0) { -1 } else { 1 };
                if self.direction_[col] as HighsInt == -dir {
                    continue;
                }
                let free = self.space(col, dir);
                if !self.is_step(col, free) {
                    continue;
                }
                let mut size = (over / value).abs();
                if self.is_integer(col) {
                    size = (size - 1e-9).quick_ceil();
                }
                let enough = size <= free;
                size = smin(size, free);
                let step = dir as f64 * size;
                let cost = self.model.lp.col_cost_[col] * dir as f64 * size;
                let mut score = 3.0 * self.harm(col, step) as f64
                    + if enough { 0.0 } else { 2.0 }
                    + 0.5 * random.fraction();
                if cost > 0.0 {
                    score += if self.cost_ + cost < limit { 1.0 } else { 4.0 };
                }
                if cost < 0.0 {
                    score -= 1.0;
                }
                if score < best_score {
                    best_score = score;
                    best = Some((col, step));
                }
                num_seen += 1;
            }
            self.work_ += num_read as i64;
            let Some((col, step)) = best else { return false };
            self.move_col(col, step);
        }
        false
    }

    /// Moves the column to its cheaper side as far as the rows allow
    fn move_down(&mut self, col: usize, in_chain: bool) {
        let dir: HighsInt = if self.model.lp.col_cost_[col] > 0.0 { -1 } else { 1 };
        if in_chain && self.direction_[col] as HighsInt == -dir {
            return;
        }
        let most = self.room(col, dir);
        if !self.is_step(col, most) || most == kHighsInf {
            return;
        }
        if in_chain {
            self.remember(col, dir);
        }
        self.shift(col, dir as f64 * most);
    }

    fn move_all(&mut self) {
        for i in 0..self.costed_.len() {
            if i & 1023 == 0 && self.search.stopped() {
                return;
            }
            self.move_down(self.costed_[i] as usize, false);
        }
    }

    /// The rows of a chain may have more room than before. Columns in them move
    /// to their cheaper side, the ones with the largest cost first
    fn move_nearby(&mut self, random: &mut HighsRandom) {
        let mut nearby = std::mem::take(&mut self.nearby_);
        nearby.clear();
        let model = self.model.clone();
        let costs = &model.lp.col_cost_;
        let mut num_read: HighsInt = 0;
        'read: for &(col, _) in &self.moved_ {
            for &row in model.column(col as usize).0 {
                if num_read >= 2000 {
                    break 'read;
                }
                let from = model.ARstart[row as usize];
                let length = model.ARstart[row as usize + 1] - from;
                let most = length.min(50);
                let first = if length > most { random.integer_sup(length) } else { 0 };
                for i_row in 0..most {
                    let place = first + i_row;
                    let other = model.ARindex[(from + if place < length { place } else { place - length }) as usize];
                    if costs[other as usize] != 0.0 {
                        nearby.push(other);
                    }
                }
                num_read += most;
            }
        }
        self.work_ += num_read as i64;
        nearby.sort_unstable_by(|&a, &b| by_key((-costs[a as usize].abs(), a), (-costs[b as usize].abs(), b)));
        nearby.dedup();
        for &col in &nearby {
            self.move_down(col as usize, true);
        }
        self.nearby_ = nearby;
    }

    /// The first step of a chain. Returns no column if none is found
    fn first_step(&mut self, kind: usize, random: &mut HighsRandom) -> Option<(usize, f64)> {
        let from = if kind == K_ANY_STEP { &self.integers_ } else { &self.costed_ };
        self.work_ += 30;
        for _ in 0..30 {
            let col = from[random.integer_sup(from.len() as HighsInt) as usize] as usize;
            let mut dir: HighsInt = if self.model.lp.col_cost_[col] > 0.0 { -1 } else { 1 };
            if kind == K_STEP_UP {
                dir = -dir;
            }
            if kind == K_ANY_STEP {
                dir = if random.integer_sup(2) == 0 { 1 } else { -1 };
                if !self.is_step(col, self.space(col, dir)) {
                    dir = -dir;
                }
            }
            let free = self.space(col, dir);
            if !self.is_step(col, free) {
                continue;
            }
            let far = kind == K_FAR_DOWN && free != kHighsInf;
            let mut size = 1.0;
            if far {
                size = free;
            } else if !self.is_integer(col) {
                size = random.fraction() * if free != kHighsInf { free } else { smax(1.0, self.x_[col].abs()) };
            }
            return Some((col, dir as f64 * size));
        }
        None
    }

    /// Returns whether the solution got better
    fn chain(&mut self, lent: &mut Lent<'_>) -> bool {
        // A kind is drawn by what it gained for its work of late
        let mut share = [0.0; K_NUM_KINDS];
        let mut total = 0.0;
        for i in 0..K_NUM_KINDS {
            share[i] = if i == K_ANY_STEP && self.integers_.is_empty() {
                0.0
            } else {
                smax(0.02, self.gained_[i] / self.spent_[i])
            };
            total += share[i];
        }
        let random = &mut *lent.random;
        let mut draw = random.fraction() * total;
        let mut kind = K_STEP_DOWN;
        while kind != K_NUM_KINDS - 1 {
            draw -= share[kind];
            if !(draw > 0.0) {
                break;
            }
            kind += 1;
        }

        let began = self.work_;
        let old_cost = self.cost_;
        let mut better = false;
        if let Some((col, step)) = self.first_step(kind, random) {
            let limit = if self.heat_ > 0.0 { old_cost - self.heat_ * random.fraction().ln() } else { old_cost };
            self.move_col(col, step);
            let mut whole = true;
            // A row that is mended can be broken again by a later repair. Then it is
            // in the list once more
            let mut i = 0;
            while i != self.broken_.len() && whole {
                let row = self.broken_[i] as usize;
                self.queued_[row] = false;
                whole = self.mend(row, limit, random)
                    && self.moved_.len() <= K_MAX_MOVED
                    && self.broken_.len() < K_MAX_BROKEN;
                i += 1;
            }
            if whole {
                self.move_nearby(random);
            }
            better = whole && is_less(self.cost_, old_cost);
            let worse = whole && is_less(old_cost, self.cost_);
            if worse && self.losses_.len() < 1000 {
                self.losses_.push(self.cost_ - old_cost);
            }
            // One of the same cost is taken too: it may lead to a better one
            if !whole || (worse && self.cost_ > limit) {
                for i in (0..self.moved_.len()).rev() {
                    let (col, value) = self.moved_[i];
                    let col = col as usize;
                    self.shift(col, value - self.x_[col]);
                    self.x_[col] = value;
                }
                self.cost_ = old_cost;
            }
            for (col, _) in self.moved_.drain(..) {
                self.direction_[col as usize] = 0;
            }
            for row in self.broken_.drain(..) {
                self.queued_[row as usize] = false;
            }
        }
        self.spent_[kind] = 0.999 * self.spent_[kind] + 1e-3 * (self.work_ - began) as f64;
        self.gained_[kind] = 0.999 * self.gained_[kind] + if better { 1.0 } else { 0.0 };
        better
    }

    /// Sums the rows again, since many steps have added up rounding errors. Keeps
    /// the solution if it is still one and is the best, and goes back to the best
    /// one if not
    fn keep(&mut self, lent: &mut Lent<'_>) {
        self.sum_rows();
        let feasible = (0..self.row_value_.len()).all(|row| self.excess(row, self.row_value_[row]) == 0.0);
        if !feasible {
            self.x_.clone_from(&self.best_x_);
            self.sum_rows();
            return;
        }
        if !is_less(self.cost_, self.best_cost_) {
            return;
        }
        self.best_x_.clone_from(&self.x_);
        self.best_cost_ = self.cost_;
        self.offer(false, lent);
    }

    /// Offers the best solution, not too often since that reads the model with
    /// more digits. The main thread waits for the end, so then only a model that
    /// is read at once is worth it
    fn offer(&mut self, last: bool, lent: &mut Lent<'_>) {
        if !is_less(self.best_cost_, self.offered_cost_) {
            return;
        }
        let num_nz = self.model.lp.a_matrix_.num_nz() as i64;
        if if last { self.search.stopped() && num_nz > 200000 } else { self.work_ < self.next_offer_ } {
            return;
        }
        self.search.offer(&self.best_x_, kSolutionSourceHeuristic, Some(&mut *lent.gain));
        self.offered_cost_ = self.best_cost_;
        self.next_offer_ = self.work_ + K_PATIENCE / 10 + 20 * num_nz;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Locks,
    Input,
    Random,
    Equalities,
    Conflicts,
}

#[derive(Clone, Copy)]
enum Value {
    FewLocks,
    Up,
    Cheap,
    RandomLocks,
}

/// The first four together find solutions as early as all of them
const PLANS: [(Order, Value); 14] = [
    (Order::Equalities, Value::Up),
    (Order::Locks, Value::FewLocks),
    (Order::Input, Value::Up),
    (Order::Locks, Value::Up),
    (Order::Locks, Value::Cheap),
    (Order::Random, Value::RandomLocks),
    (Order::Conflicts, Value::Up),
    (Order::Conflicts, Value::FewLocks),
    (Order::Equalities, Value::FewLocks),
    (Order::Random, Value::Cheap),
    (Order::Conflicts, Value::Cheap),
    (Order::Input, Value::FewLocks),
    (Order::Conflicts, Value::RandomLocks),
    (Order::Equalities, Value::RandomLocks),
];

/// The time of a lane, which the callback of its LP solver reads too
struct LaneClock {
    stop: Arc<AtomicBool>,
    began: Instant,
    hunts: AtomicBool,         // there was no solution yet
    limit_seconds: AtomicU64, // as the bits of a double
}

impl LaneClock {
    /// While there is no solution, only the main thread ends the lane
    fn time_up(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || (!self.hunts.load(Ordering::Relaxed) && self.began.elapsed().as_secs_f64() > self.limit())
    }

    fn limit(&self) -> f64 {
        f64::from_bits(self.limit_seconds.load(Ordering::Relaxed))
    }
}

/// A lane of dives. Each dive fixes the integer columns one by one, in one of
/// several orders and at one of several values, and propagates. If both values
/// of a column fail it stays free. An LP finds the best continuous columns, and
/// a short Feasibility Jump tries to repair a dive that failed. Once there is a
/// solution, dives have to beat it by a part of the way to the bound that
/// propagation gives. That part gets smaller when dives fail.
struct Diver {
    search: Arc<Shared>,
    model: Arc<HighsBoxModel>,
    lane_: HighsInt,
    num_lanes_: HighsInt,
    at_root_: bool,   // beside its first LP, and not beside presolve
    dives_end_: bool, // propagation shows that they find nothing better
    solves_lp_: bool, // for the solution that chains have found
    gain_: f64,       // of what the lane does now
    last_cost_: f64,
    part_: f64,
    clock: Arc<LaneClock>,
    box_: HighsBox,
    random_: HighsRandom,
    up_locks_: Vec<HighsInt>,
    down_locks_: Vec<HighsInt>,
    // How often propagation of the row has refuted a fixing
    conflicts_: Vec<HighsInt>,
    order_: Vec<HighsInt>,
    key_: Vec<f64>,
    cost_key_: Vec<f64>,
    least_cost_: f64,
    limit_: f64, // on the cost of what the dive looks for
    highs_: Option<Box<Highs>>,
    // Of the LPs for solutions that chains have improved
    lp_time_: Duration,
}

impl Diver {
    fn new(
        search: Arc<Shared>, model: Arc<HighsBoxModel>, lane: HighsInt, num_lanes: HighsInt, at_root: bool,
    ) -> Self {
        let clock = Arc::new(LaneClock {
            stop: search.stop.clone(),
            began: Instant::now(),
            hunts: AtomicBool::new(true),
            limit_seconds: AtomicU64::new(if at_root { 1.0f64 } else { 3.0 }.to_bits()),
        });
        let mut box_ = HighsBox::new(&model);
        box_.set_stop(Some(search.stop.clone()));
        let mut random_ = HighsRandom::default();
        random_.initialise(
            search
                .random_seed
                .wrapping_mul(1000)
                .wrapping_add(lane as HighsUInt)
                .wrapping_add(if at_root { 500 } else { 0 }),
        );
        Diver {
            search,
            model,
            lane_: lane,
            num_lanes_: num_lanes,
            at_root_: at_root,
            dives_end_: false,
            solves_lp_: lane == 0,
            gain_: 0.0,
            last_cost_: kHighsInf,
            part_: 0.2,
            clock,
            box_,
            random_,
            up_locks_: Vec::new(),
            down_locks_: Vec::new(),
            conflicts_: Vec::new(),
            order_: Vec::new(),
            key_: Vec::new(),
            cost_key_: Vec::new(),
            least_cost_: 0.0,
            limit_: kHighsInf,
            highs_: None,
            lp_time_: Duration::ZERO,
        }
    }

    fn time_up(&self) -> bool {
        self.clock.time_up()
    }

    fn run(&mut self) {
        let model = self.model.clone();
        if !self.box_.reset(&model, &model.lp.col_lower_, &model.lp.col_upper_, kHighsInf) {
            return;
        }
        self.collect();
        let mut chains: Option<Chains> = None;
        // Beside the root LP begin with other dives than beside presolve
        let mut round = self.at_root_ as HighsInt;
        while !self.time_up() {
            self.gain_ = 0.0;
            let start = Instant::now();
            let has_solution = self.search.best_cost() != kHighsInf;
            let mut kind = Kind::Dives;
            if has_solution {
                if self.clock.hunts.load(Ordering::Relaxed) {
                    // One lane beside the root LP is enough to improve the solution
                    if self.at_root_ && self.lane_ != 0 {
                        return;
                    }
                    let limit = smax(self.clock.limit(), (start - self.clock.began).as_secs_f64() + 1.0);
                    self.clock.limit_seconds.store(limit.to_bits(), Ordering::Relaxed);
                    self.clock.hunts.store(false, Ordering::Relaxed);
                }
                if self.search.run_repair_chains {
                    let chains = chains.get_or_insert_with(|| Chains::new(self.search.clone(), model.clone()));
                    if chains.can_improve() {
                        kind = if self.dives_end_ {
                            Kind::Chains
                        } else {
                            self.search.next_kind(self.lane_, &mut self.random_)
                        };
                    }
                }
            }
            if let (Kind::Chains, Some(chains)) = (kind, &mut chains) {
                let is_last = self.dives_end_ && chains.is_quiet();
                if !self.improve(chains) && is_last {
                    return;
                }
            } else {
                self.box_.clear();
                if !self.set_limit() {
                    if !chains.as_ref().is_some_and(Chains::can_improve) {
                        return;
                    }
                    self.dives_end_ = true;
                    continue;
                }
                self.dive(round);
                round += 1;
            }
            if has_solution {
                self.search.count(kind, self.gain_, start.elapsed());
            }
        }
    }

    /// Dives have to beat the best solution by a part of the way to the bound that
    /// propagation gives, and by a smaller one when they fail. Returns whether
    /// such a solution is possible
    fn set_limit(&mut self) -> bool {
        self.limit_ = kHighsInf;
        let cost = self.search.best_cost();
        if cost == kHighsInf {
            return true;
        }
        if self.last_cost_ != kHighsInf && cost >= self.last_cost_ {
            self.part_ /= 2.0;
        }
        self.last_cost_ = cost;
        let size = smax(1.0, cost.abs());
        let way = if self.least_cost_ != -kHighsInf { cost - self.least_cost_ } else { size };
        if way <= 1e-9 * size {
            return false;
        }
        // Propagation alone can show that a limit is too low
        loop {
            if self.part_ < 0.002 || self.time_up() {
                return false;
            }
            self.limit_ = cost - self.part_ * way;
            self.box_.set_obj_limit(self.limit_);
            if self.box_.settle(&self.model) {
                return true;
            }
            self.box_.clear();
            self.part_ /= 2.0;
        }
    }

    /// What all dives of the lane need
    fn collect(&mut self) {
        let lp = &self.model.lp;
        let num_col = lp.num_col_ as usize;
        self.up_locks_ = vec![0; num_col];
        self.down_locks_ = vec![0; num_col];
        self.least_cost_ = 0.0;
        for col in 0..num_col {
            let (index, values) = self.model.column(col);
            for (&row, &value) in index.iter().zip(values) {
                let row = row as usize;
                let (up, down) = if value > 0.0 {
                    (&mut self.up_locks_, &mut self.down_locks_)
                } else {
                    (&mut self.down_locks_, &mut self.up_locks_)
                };
                if lp.row_upper_[row] != kHighsInf {
                    up[col] += 1;
                }
                if lp.row_lower_[row] != -kHighsInf {
                    down[col] += 1;
                }
            }
            let cost = lp.col_cost_[col];
            if cost != 0.0 {
                self.least_cost_ += cost * if cost > 0.0 { self.box_.lower()[col] } else { self.box_.upper()[col] };
            }
        }
        self.conflicts_ = vec![0; lp.num_row_ as usize + 1];
    }

    /// The integer columns that are not fixed, in the order of the dive
    fn sort_columns(&mut self, order: Order) {
        let model = self.model.clone();
        let lp = &model.lp;
        self.key_.clear();
        self.key_.resize(lp.num_col_ as usize, 0.0);
        if order == Order::Equalities {
            // Column by column of the rows that need some, the shortest ones first
            let mut rows: Vec<(f64, HighsInt)> = Vec::new();
            for row in 0..lp.num_row_ {
                let r = row as usize;
                let length = model.ARstart[r + 1] - model.ARstart[r];
                if lp.row_lower_[r] == lp.row_upper_[r] || self.needs_more(r) {
                    let key = length as f64 * (0.5 + self.random_.fraction()) / (1 + self.conflicts_[r]) as f64;
                    rows.push((key, row));
                }
            }
            rows.sort_unstable_by(|&a, &b| by_key(a, b));
            // The place of the row, and within it cheap columns first
            for (i, &(_, row)) in rows.iter().enumerate().rev() {
                let r = row as usize;
                for &col in &model.ARindex[model.ARstart[r] as usize..model.ARstart[r + 1] as usize] {
                    self.key_[col as usize] = -((i + 1) as f64);
                }
            }
            for key in &mut self.key_ {
                if *key == 0.0 {
                    *key = -kHighsInf;
                }
            }
        }
        self.order_.clear();
        for col in 0..lp.num_col_ {
            if !self.box_.is_integer(&model, col) || self.box_.is_fixed(col) {
                continue;
            }
            self.order_.push(col);
            let c = col as usize;
            let num_locks = (self.up_locks_[c] + self.down_locks_[c]) as f64;
            match order {
                Order::Locks => self.key_[c] = num_locks + 0.5 * self.random_.fraction(),
                Order::Input => self.key_[c] = -(col as f64),
                Order::Random => self.key_[c] = self.random_.fraction(),
                Order::Equalities => {}
                Order::Conflicts => {
                    let mut key = 1e-3 * (num_locks + self.random_.fraction());
                    for &row in model.column(c).0 {
                        key += self.conflicts_[row as usize] as f64;
                    }
                    self.key_[c] = key;
                }
            }
        }
        let key = &self.key_;
        if order == Order::Equalities {
            self.cost_key_.resize(lp.num_col_ as usize, 0.0);
            for &col in &self.order_ {
                self.cost_key_[col as usize] = lp.col_cost_[col as usize] * (0.8 + 0.4 * self.random_.fraction());
            }
            let cost_key = &self.cost_key_;
            self.order_.sort_unstable_by(|&a, &b| {
                let (i, j) = (a as usize, b as usize);
                (-key[i])
                    .partial_cmp(&-key[j])
                    .unwrap_or(Order3::Equal)
                    .then_with(|| by_key((cost_key[i], a), (cost_key[j], b)))
            });
        } else {
            self.order_.sort_unstable_by(|&a, &b| by_key((-key[a as usize], a), (-key[b as usize], b)));
        }
    }

    /// Whether the row is broken with every column at its cheap side
    fn needs_more(&self, row: usize) -> bool {
        let model = &*self.model;
        if model.lp.row_lower_[row] == -kHighsInf {
            return false;
        }
        let mut least = 0.0;
        let entries = model.ARstart[row] as usize..model.ARstart[row + 1] as usize;
        for (&col, &value) in model.ARindex[entries.clone()].iter().zip(&model.ARvalue[entries]) {
            let col = col as usize;
            least += value * if value > 0.0 { self.box_.lower()[col] } else { self.box_.upper()[col] };
        }
        least < model.lp.row_lower_[row] - model.feastol
    }

    fn value_for(&mut self, value: Value, col: usize) -> f64 {
        let cost = self.model.lp.col_cost_[col];
        let (up, down) = (self.up_locks_[col], self.down_locks_[col]);
        let raise = match value {
            Value::FewLocks => up < down || (up == down && cost < 0.0),
            Value::Up => true,
            Value::Cheap => cost < 0.0 || (cost == 0.0 && up < down),
            Value::RandomLocks => self.random_.fraction() * (up + down + 1) as f64 >= up as f64 + 0.5,
        };
        let (lower, upper) = (self.box_.lower()[col], self.box_.upper()[col]);
        if raise && upper != kHighsInf { upper } else { start_value(lower, upper) }
    }

    /// Improves the best solution of all lanes by chains, for about 0.1 s or one
    /// cycle of annealing. Returns whether it got better
    fn improve(&mut self, chains: &mut Chains) -> bool {
        let start = Instant::now();
        let search = self.search.clone();
        let follow = |chains: &mut Chains| {
            if chains.is_better(search.best_cost()) {
                chains.start(search.best_point());
            }
        };
        follow(chains);
        if self.solves_lp_ && chains.has_continuous_ {
            self.solve_continuous(&chains.best_x_);
        }
        self.solves_lp_ = false;
        follow(chains);
        let clock = &self.clock;
        let mut lent = Lent { random: &mut self.random_, gain: &mut self.gain_ };
        let better = if chains.is_quiet() {
            chains.anneal(&mut lent, || clock.time_up())
        } else {
            chains.descend(&mut lent, || clock.time_up() || start.elapsed() > Duration::from_millis(100))
        };
        self.solves_lp_ = better && self.lane_ == 0;
        better
    }

    /// Finds the best continuous columns for the integer ones of the solution, if
    /// that has taken at most a fifth of the time of the lane so far
    fn solve_continuous(&mut self, x: &[f64]) {
        let start = Instant::now();
        if 5 * self.lp_time_ > start - self.clock.began {
            return;
        }
        self.box_.clear();
        let model = self.model.clone();
        let fixed = (0..model.lp.num_col_).all(|col| {
            !self.box_.is_integer(&model, col)
                || self.box_.is_fixed(col)
                || self.box_.fix(&model, col, x[col as usize])
        });
        if fixed {
            self.solve_rest();
        }
        self.lp_time_ += start.elapsed();
    }

    fn dive(&mut self, round: HighsInt) {
        let (order, value) = PLANS[(self.lane_ + round * self.num_lanes_) as usize % PLANS.len()];
        self.sort_columns(order);
        let model = self.model.clone();
        let mut num_failed: HighsInt = 0;
        let mut num_looks: HighsInt = 0;
        for i in 0..self.order_.len() {
            let col = self.order_[i];
            if self.box_.is_fixed(col) {
                continue;
            }
            num_looks += 1;
            if num_looks & 63 == 0 && self.time_up() {
                return;
            }
            let c = col as usize;
            let value = self.value_for(value, c);
            if self.box_.fix(&model, col, value) {
                continue;
            }
            self.conflicts_[self.box_.conflict_row() as usize] += 1;
            // The other side, and there the end next to the value that failed
            let mark = self.box_.mark();
            let at_lower = value <= self.box_.lower()[c];
            let open = if at_lower {
                self.box_.restrict(&model, col, value + 1.0, kHighsInf)
            } else {
                self.box_.restrict(&model, col, -kHighsInf, value - 1.0)
            };
            if self.search.stopped() {
                return;
            }
            if open {
                let next = if at_lower { self.box_.lower()[c] } else { self.box_.upper()[c] };
                if next.abs() == kHighsInf || !self.box_.fix(&model, col, next) {
                    num_failed += 1;
                }
            } else {
                self.conflicts_[self.box_.conflict_row() as usize] += 1;
                self.box_.undo(&model, mark);
                num_failed += 1;
                if num_failed > 50 + self.order_.len() as HighsInt / 20 {
                    break;
                }
            }
        }
        if num_failed == 0 && self.solve_rest() {
            return;
        }
        if self.time_up() {
            return;
        }
        // Repair what the dive has left
        let mut x: Vec<f64> = (0..model.lp.num_col_)
            .map(|col| {
                let c = col as usize;
                let (lower, upper) = (self.box_.lower()[c], self.box_.upper()[c]);
                let raise = !self.box_.is_integer(&model, col) && model.lp.col_cost_[c] < 0.0;
                if raise && upper != kHighsInf { upper } else { start_value(lower, upper) }
            })
            .collect();
        let seed = self.random_.integer() as HighsUInt;
        if !self.search.feasibility_jump(&mut x, self.limit_, 64, 16, seed, Some(&mut self.gain_)) || self.time_up() {
            return;
        }
        // An LP can improve the continuous columns
        self.box_.clear();
        for &col in &self.order_ {
            if !self.box_.is_fixed(col) && !self.box_.fix(&model, col, x[col as usize]) {
                return;
            }
        }
        self.solve_rest();
    }

    /// Finds the best values for the columns that are not fixed, all of them
    /// continuous, and offers the point. Returns whether it is feasible
    fn solve_rest(&mut self) -> bool {
        let mut rest = HighsLp::default();
        let mut no_basis = HighsBasis::default();
        let mut cols = Vec::new();
        self.box_.extract(&self.model, &mut rest, &mut no_basis, &mut cols);
        if cols.is_empty() {
            return self.search.offer(self.box_.lower(), kSolutionSourceHeuristic, Some(&mut self.gain_));
        }
        rest.integrality_.clear();
        let highs = self.highs_.get_or_insert_with(|| {
            let mut highs = Box::new(Highs::new());
            highs.set_option_value("output_flag", false);
            highs.set_option_value("solver", kSimplexString);
            highs.set_option_value("presolve", kHighsOffString);
            // The model may miss a row by the tolerance of the MIP solver, and no
            // more
            highs.set_option_value("primal_feasibility_tolerance", smax(0.1 * self.model.feastol, 1e-10));
            let clock = self.clock.clone();
            highs.set_callback(move |_, _, _, input| input.user_interrupt = clock.time_up().into());
            highs.start_callback(kCallbackSimplexInterrupt);
            // The main thread waits for the end, so look for it in each iteration
            highs.set_option_value("simplex_callback_frequency", 1 as HighsInt);
            highs
        });
        if highs.pass_model(rest) == HighsStatus::kError
            || highs.run() == HighsStatus::kError
            || *highs.get_model_status() != HighsModelStatus::kOptimal
        {
            return false;
        }
        let mut x = Vec::new();
        self.box_.complete(&cols, &highs.get_solution().col_value, &mut x);
        let lp = &self.model.lp;
        for &col in &cols {
            let c = col as usize;
            x[c] = smin(smax(x[c], lp.col_lower_[c]), lp.col_upper_[c]);
        }
        self.search.offer(&x, kSolutionSourceHeuristic, Some(&mut self.gain_))
    }
}
