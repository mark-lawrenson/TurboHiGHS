//! Port of `mip/HighsMipSolver.h` and `mip/HighsMipSolver.cpp`.
use crate::io::highs_io::HighsLogOptions;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::lp_data::h_const::{kCallbackMipDefineLazyConstraints, kCallbackMipInterrupt, kCallbackMipUserSolution, kHighsTiny, HighsModelStatus, HighsPresolveStatus, HighsVarType, kHighsInf, kHighsOffString, kNoThreadInstance};
use crate::lp_data::h_struct::{HighsBasis, HighsObjectiveSolution, HighsProfiling};
use crate::lp_data::highs_callback::{HighsCallback, HighsCallbackInput, HighsCallbackOutput};
use crate::lp_data::highs_status::HighsStatus;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_early_search::HighsEarlySolution;
use crate::mip::highs_independent_parts::HighsIndependentParts;
use crate::mip::highs_search_control::HighsSearchPolicy;
use crate::mip::highs_clique_table::{CliqueUpdates, HighsCliqueTable};
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_mip_solver_data::{HeuristicBudget, HighsMipSolverData};
use crate::mip::highs_pseudocost::HighsPseudocostInitialization;
use crate::parallel::highs_parallel::{self, TaskGroup};
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_timer::HighsTimer;
use crate::io::highs_io::{c_format_g, highs_gap_to_string, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{kChooseRecord,
    kCallbackMipGetCutPool, kMipRecord, kPostsolveTime, kPresolveTime, kSolveTime, kSubMipRecord, HighsLogType,
    ObjSense,
};
use crate::lp_data::highs_lp_utils::{assess_lp_primal_solution, calculate_row_values_quad, kRowRoundingError, mip_row_feasible, mip_row_feasible_in_lp, row_rounding_errors};
use crate::lp_data::highs_model_utils::{highs_status_from_highs_model_status, util_model_status_to_string};
use crate::mip::highs_mip_solver_data::{kSolutionSourceCleanup, kSolutionSourceSubMip, MipProgress};
use crate::mip::highs_tree_search::{HighsTreeSearch, Outcome};
use crate::util::highs_linear_sum_bounds::{HighsLinearSumBounds, VarBounds};
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_utils::fractionality;
use crate::lp_data::h_const::{kHighsIInf, HighsBasisStatus};
use crate::lp_data::highs_callback::{kExternalMipSolutionQueryOriginAfterSetup, kExternalMipSolutionQueryOriginBeforeDive};
use crate::lp_data::highs_solution::is_basis_consistent;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_mip_solver_data::search_inputs;
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::HighsBoundType;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status as LpStatus};
use crate::mip::highs_mip_solver_data::kSolutionSourceNone;
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker};
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_separation::{RoundSolver, SeparationRound};
use crate::mip::highs_search::{HighsSearch, NodeResult};
use crate::mip::mip_timer::*;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_integers::HighsIntegers;
use std::cell::{Cell, RefCell, RefMut};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

pub type TerminationRecord = Arc<[OnceLock<HighsModelStatus>]>;

#[derive(Clone, Debug)]
pub struct HighsTerminator {
    pub(super) my_instance: HighsInt,
    record: TerminationRecord,
}

impl Default for HighsTerminator {
    fn default() -> Self {
        Self { my_instance: kNoThreadInstance, record: Arc::default() }
    }
}

impl HighsTerminator {
    pub fn my_instance(&self) -> HighsInt {
        self.my_instance
    }
    pub fn concurrency(&self) -> HighsInt {
        self.record.len() as HighsInt
    }
    pub fn terminate(&self) {
        self.record[self.my_instance as usize].get_or_init(|| HighsModelStatus::kHighsInterrupt);
    }
    pub fn terminated(&self) -> bool {
        self.termination_status() != HighsModelStatus::kNotset
    }
    pub fn termination_status(&self) -> HighsModelStatus {
        self.record.iter().find_map(OnceLock::get).copied().unwrap_or(HighsModelStatus::kNotset)
    }

    pub(super) fn check(&self, destination: &OnceLock<HighsModelStatus>) -> bool {
        let status = self.termination_status();
        if status != HighsModelStatus::kNotset {
            destination.get_or_init(|| status);
        }
        destination.get().is_some()
    }
    pub fn report(&self, log_options: &HighsLogOptions) {
        highs_log_user(log_options, HighsLogType::kInfo, "\nTerminator:        ");
        for slot in self.record.iter() {
            let status = slot.get().copied().unwrap_or(HighsModelStatus::kNotset);
            highs_log_user(log_options, HighsLogType::kInfo, &format!(" {:20}", status as i32));
        }
        highs_log_user(log_options, HighsLogType::kInfo, "\n");
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MipViolation {
    pub bound_violation: f64,
    pub integrality_violation: f64,
    pub row_violation: f64,
    pub num_bound_violations: HighsInt,
    pub num_integrality_violations: HighsInt,
    pub num_row_violations: HighsInt,
    pub col_of_max_bound_violation: HighsInt,
    pub col_of_max_integrality_violation: HighsInt,
    pub row_of_max_row_violation: HighsInt,
}

impl MipViolation {
    pub fn clear(&mut self) {
        self.bound_violation = 0.0;
        self.integrality_violation = 0.0;
        self.row_violation = 0.0;
        self.num_bound_violations = 0;
        self.num_integrality_violations = 0;
        self.num_row_violations = 0;
        self.col_of_max_bound_violation = -1;
        self.col_of_max_integrality_violation = -1;
        self.row_of_max_row_violation = -1;
    }
    pub fn log(&self, log_options: &HighsLogOptions, objective_value: f64, source: &str) {
        if log_options.log_dev_level > 0 {
            crate::highs_log_dev!(
                log_options,
                HighsLogType::kWarning,
                "{} with objective {} has untransformed violations:\n",
                source,
                c_format_g(objective_value, 6),
            );
            if self.num_bound_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   variable bound   ({}) with max of {} in column {}\n",
                    self.num_bound_violations as i32,
                    c_format_g(self.bound_violation, 4),
                    self.col_of_max_bound_violation as i32,
                );
            }
            if self.num_row_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   constraint bound ({}) with max of {} in row {}\n",
                    self.num_row_violations as i32,
                    c_format_g(self.row_violation, 4),
                    self.row_of_max_row_violation as i32,
                );
            }
            if self.num_integrality_violations != 0 {
                crate::highs_log_dev!(
                    log_options,
                    HighsLogType::kWarning,
                    "   integrality      ({}) with max of {} in column {}\n",
                    self.num_integrality_violations as i32,
                    c_format_g(self.integrality_violation, 4),
                    self.col_of_max_integrality_violation as i32,
                );
            }
        } else {
            highs_log_user(
                log_options,
                HighsLogType::kWarning,
                &format!(
                    "{} with objective {} has untransformed violations: variable bound = {}; constraint bound = {}; integrality = {}\n",
                    source,
                    c_format_g(objective_value, 6),
                    c_format_g(self.bound_violation, 4),
                    c_format_g(self.row_violation, 4),
                    c_format_g(self.integrality_violation, 4)
                ),
            );
        }
    }
}
#[derive(Default)]
pub(crate) struct OriginalSolution {
    pub values: Vec<f64>,
    pub objective: f64,
    pub violation: MipViolation,
}

impl OriginalSolution {
    pub(super) fn feasible(&self, tol: f64) -> bool {
        self.objective != kHighsInf && self.violation.bound_violation <= tol
            && self.violation.integrality_violation <= tol && self.violation.row_violation <= tol
    }
}


/// `HighsMipSolver::Whole`: where the model as a whole is, for the solve of one
/// of its independent parts.
///
/// C++ keeps a pointer to it (`whole_`). Here the solve of a part borrows it while
/// its data are set up, which is all that reads the data of the whole, and keeps
/// `part_least_gain_`.
#[derive(Clone, Copy)]
pub struct Whole<'a> {
    pub mipdata: &'a HighsMipSolverData,
    pub parts: &'a HighsIndependentParts<'a>,
    pub part: HighsInt,
    /// The rows of the part there
    pub rows: &'a [HighsInt],
}

impl Whole<'_> {
    /// The row of the part that is this row there, or -1
    pub fn row_in_part(&self, row: HighsInt) -> HighsInt {
        self.rows.binary_search(&row).map_or(-1, |i| i as HighsInt)
    }
}

pub struct HighsMipSolver {
    pub(super) callback: HighsCallback,
    options: HighsOptions,
    model: Box<HighsLp>,
    original: Option<Box<HighsLp>>,
    // Serial limit checks can set status through a shared solver borrow.
    // Parallel jobs have only their own termination records.
    pub modelstatus_: Cell<HighsModelStatus>,
    pub(crate) original_solution: RwLock<OriginalSolution>,
    // The following are only to return data to HiGHS, and are set in
    // HighsMipSolver::cleanupSolve
    pub dual_bound_: f64,
    pub primal_bound_: f64,
    pub gap_: f64,
    pub node_count_: i64,
    pub total_lp_iterations_: i64,
    pub primal_dual_integral_: f64,
    pub discarded_nodes_: i64,
    pub discarded_lp_iterations_: i64,
    pub discarded_heuristic_lp_iterations_: i64,
    pub discarded_sepa_lp_iterations_: i64,
    /// The best lower bound proven for the whole problem, with the offset of the
    /// model it was proven on. The lower bound of the data is that of the current
    /// model, and a restart shifts it while presolve changes the model
    pub global_lower_bound_: Cell<f64>,

    /// `FILE* improving_solution_file_`
    pub improving_solution_file_: Option<std::fs::File>,
    pub(crate) saved_objective_and_solution_: RwLock<Vec<HighsObjectiveSolution>>,

    pub submip: bool,
    pub submip_level: HighsInt,
    pub max_submip_level: HighsInt,
    /// Changes decisions of the search
    pub search_policy: Option<Arc<dyn HighsSearchPolicy>>,
    /// `whole_ != nullptr`: what `leastGain` is for one of the independent parts
    /// of a model, see `solve_parts`
    pub(super) part_least_gain_: Option<f64>,

    /// Once a solve has taken this many LP iterations, it stops before the next
    /// round of its tree search, and `run` or `resume` returns without a result.
    /// `resume` goes on from there as if nothing had been in between
    pub pause_at_: i64,
    pub paused_: bool,

    /// Objective of the last improving solution that was reported
    pub(super) reported_objective_: Cell<f64>,
    /// Whether the MIP is solved again without presolve
    pub solves_again_: bool,
    /// Whether presolve keeps the small matrix values that the first solve drops
    pub keeps_small_terms_: bool,
    /// The number of nodes at which a repeated solve ends without a result. The
    /// small matrix values can make the search endless
    pub node_budget_: i64,
    /// The best solution of the search beside presolve. The MIP search never sees
    /// it
    // PORT-LATER: early search. Nothing sets it, so it never exists
    pub early_solution_: HighsEarlySolution,
    /// The solution that a repeated solve has from the one before
    pub start_solution_: HighsEarlySolution,
    /// Whether this solve claims that the MIP has no solution, although it has that
    pub denies_start_solution_: bool,
    pub(super) pscostinit: Option<HighsPseudocostInitialization>,

    /// Standalone presolve, or a completed or paused solve. Search owns its data
    /// locally.
    mipdata: Option<Box<HighsMipSolverData>>,
    /// The tree search of a paused solve
    tree_search_: Option<HighsTreeSearch>,

    pub(super) termination_status_: OnceLock<HighsModelStatus>,
    pub terminator_: HighsTerminator,

    /// `mutable HighsTimer timer_`
    pub timer_: HighsTimer,
    profiling_: Option<RefCell<HighsProfiling>>,
}

impl HighsMipSolver {
    /// `HighsMipSolver(callback, options, lp, solution, submip = false, submip_level = 0)`.
    pub fn new(
        callback: &HighsCallback,
        options: &HighsOptions,
        lp: &HighsLp,
        solution: &HighsSolution,
        submip: bool,
        submip_level: HighsInt,
    ) -> Self {
        let mut timer_ = HighsTimer::default();
        timer_.set_printf_flag(options.output_flag, options.log_to_console);
        let mut s = HighsMipSolver {
            callback: callback.registration(),
            options: options.clone(),
            model: Box::new(lp.clone()),
            original: None,
            modelstatus_: Cell::new(HighsModelStatus::kNotset),
            original_solution: RwLock::new(OriginalSolution { objective: kHighsInf, ..Default::default() }),
            dual_bound_: 0.0,
            primal_bound_: 0.0,
            gap_: 0.0,
            node_count_: 0,
            total_lp_iterations_: 0,
            primal_dual_integral_: 0.0,
            discarded_nodes_: 0,
            discarded_lp_iterations_: 0,
            discarded_heuristic_lp_iterations_: 0,
            discarded_sepa_lp_iterations_: 0,
            global_lower_bound_: Cell::new(-kHighsInf),
            improving_solution_file_: None,
            saved_objective_and_solution_: RwLock::default(),
            submip,
            submip_level,
            max_submip_level: 0,
            search_policy: None,
            part_least_gain_: None,
            pause_at_: i64::MAX,
            paused_: false,
            reported_objective_: Cell::new(kHighsInf),
            solves_again_: false,
            keeps_small_terms_: false,
            node_budget_: i64::MAX,
            early_solution_: HighsEarlySolution::default(),
            start_solution_: HighsEarlySolution::default(),
            denies_start_solution_: false,
            pscostinit: None,
            mipdata: None,
            tree_search_: None,
            termination_status_: OnceLock::new(),
            terminator_: HighsTerminator::default(),
            timer_,
            profiling_: None,
        };
        debug_assert!(!submip || submip_level > 0);
        if solution.value_valid {
            if cfg!(debug_assertions) {
                // MIP solver doesn't check row residuals, but they should be
                // OK so validate using assert
                let (mut valid, mut integral, mut feasible) = (false, false, false);
                assess_lp_primal_solution(
                    "For debugging: ",
                    options,
                    lp,
                    solution,
                    &mut valid,
                    &mut integral,
                    &mut feasible,
                );
                debug_assert!(valid);
            }
            // Original comment: "Initial solution can be infeasible, but
            // need to set values for violation and objective"
            //
            // The initial solution shouldn't be infeasible in the original
            // space, since it's tested externally, but logging of
            // infeasibility has been added to
            // HighsMipSolverData::checkAddSolution()
            let mut violation = MipViolation::default();
            let mut quad_solution_objective_ = HighsCDouble::from(0.0);
            s.solution_feasible(
                lp,
                &solution.col_value,
                Some(&solution.row_value),
                &mut violation,
                &mut quad_solution_objective_,
            );
            *s.original_solution.get_mut().unwrap() = OriginalSolution {
                values: solution.col_value.clone(), objective: quad_solution_objective_.to_f64(), violation,
            };
        }
        s
    }
    /// `isTimeToPause`: whether the tree search stops before its next round, see
    /// `pause_at_`
    pub(super) fn is_time_to_pause(&self, mipdata: &HighsMipSolverData) -> bool {
        mipdata.progress.total_lp_iterations >= self.pause_at_
    }

    /// Whether there is a solution, and it does not violate the model
    pub fn have_feasible_solution(&self) -> bool {
        self.original_solution.read().unwrap().feasible(self.options.mip_feasibility_tolerance)
    }

    /// Whether tasks of the deterministic search can wait for each other, because
    /// each of them gets a thread of its own: no other task may be open in the
    /// scheduler, which holds when its first thread is here with no open task
    // PORT-LATER: trials ahead | lanes. Both need this, and nothing else does. The
    // scheduler here has no count of the open tasks, so it is never sure
    pub(super) fn own_threads(&self) -> bool {
        false
    }

    pub(super) fn solution_objective(&self) -> f64 {
        self.original_solution.read().unwrap().objective
    }

    #[inline]
    pub fn options(&self) -> &HighsOptions {
        &self.options
    }

    /// For a solve that follows one with a result in doubt
    pub(crate) fn turn_off_presolve(&mut self) {
        self.options.presolve = kHighsOffString.to_string();
    }

    #[inline]
    pub fn model(&self) -> &HighsLp {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut HighsLp {
        &mut self.model
    }

    #[inline]
    pub fn orig_model(&self) -> &HighsLp {
        self.original.as_deref().unwrap_or(&self.model)
    }

    #[inline]
    pub(super) fn profiling(&self) -> Option<RefMut<'_, HighsProfiling>> {
        self.profiling_.as_ref().map(RefCell::borrow_mut)
    }

    #[inline]
    pub fn mipdata(&self) -> &HighsMipSolverData {
        self.mipdata.as_deref().expect("initialized MIP data")
    }

    #[inline]
    pub fn mipdata_mut(&mut self) -> &mut HighsMipSolverData {
        self.model_and_data_mut().1
    }

    pub(crate) fn model_and_data_mut(&mut self) -> (&mut HighsLp, &mut HighsMipSolverData) {
        (&mut self.model, self.mipdata.as_deref_mut().expect("initialized MIP data"))
    }

    pub fn set_mipdata(&mut self, mipdata: Option<Box<HighsMipSolverData>>) {
        self.mipdata = mipdata;
    }

    /// `run(again = false)`
    pub fn run(&mut self) {
        self.run_with_start(None, None, None);
    }

    /// `run(true)`: continues the time and counts of the last run, and starts from
    /// its solution if that is feasible
    pub fn run_again(&mut self) {
        self.run_with(true, None, None, None, None);
    }

    /// `run` for one of the independent parts of a model
    fn run_part(&mut self, whole: &Whole<'_>) {
        self.run_with(false, Some(whole), None, None, None);
    }

    pub(super) fn run_with_start(
        &mut self,
        basis: Option<&HighsBasis>,
        cliques: Option<&HighsCliqueTable>,
        implications: Option<&HighsImplications>,
    ) {
        self.run_with(false, None, basis, cliques, implications);
    }

    fn run_with(
        &mut self,
        again: bool,
        whole: Option<&Whole<'_>>,
        basis: Option<&HighsBasis>,
        cliques: Option<&HighsCliqueTable>,
        implications: Option<&HighsImplications>,
    ) {
        // The MIP can also be solved again for another reason, and then takes nothing
        // from the early search: that finds other solutions in each run
        let early_denies = again && self.early_solution_denies_result(self.mipdata());
        let last_run = self.mipdata.take();
        self.modelstatus_.set(HighsModelStatus::kNotset);
        self.max_submip_level = std::cmp::max(self.submip_level, self.max_submip_level);
        // Start the timer local to HighsMipSolver - independent of the
        // timer passed from Highs as a pointer that's used in
        // HighsProfiling
        self.timer_.start(0);
        self.improving_solution_file_ = None;
        if !self.submip && !self.options().mip_improving_solution_file.is_empty() {
            let mut open = std::fs::OpenOptions::new();
            if again { open.append(true) } else { open.write(true).truncate(true) };
            self.improving_solution_file_ = open.create(true).open(&self.options().mip_improving_solution_file).ok();
        }

        let last_run = last_run.filter(|_| again);
        if let Some(last_run) = &last_run {
            if !self.solves_again_ && self.have_feasible_solution() {
                last_run.progress.give_back_tolerance(self);
            }
            if let Some(original) = self.original.take() {
                self.model = original;
            }
            let no_solution = || OriginalSolution { objective: kHighsInf, ..Default::default() };
            if !self.have_feasible_solution() {
                *self.original_solution.get_mut().unwrap() = no_solution();
            }
            if early_denies && self.is_better(&self.early_solution_) {
                self.use_solution(&self.early_solution_);
                self.reported_objective_.set(self.solution_objective());
            }
            if self.have_feasible_solution() {
                let solution = self.original_solution.get_mut().unwrap();
                let start = &mut self.start_solution_;
                start.x.clone_from(&solution.values);
                start.objective = solution.objective;
                start.bound_violation = solution.violation.bound_violation;
                start.integrality_violation = solution.violation.integrality_violation;
                start.row_violation = solution.violation.row_violation;
            }
            // The solve with the small matrix values that the first left out takes no
            // solution over. A cutoff that uses the tolerances could spoil its proof
            if !self.solves_again_ {
                *self.original_solution.get_mut().unwrap() = no_solution();
            }
            self.pscostinit = None;
        }

        let mut data = HighsMipSolverData::new(self);
        // The solve time clock shouldn't be running on entry
        debug_assert!(!self.profiling().unwrap().running(kSolveTime as HighsInt, kChooseRecord as HighsInt));
        self.profiling().unwrap().start(kPresolveTime as HighsInt, false);
        self.profiling().unwrap().start(kMipClockInit as HighsInt, false);
        data.init_with_tables(self, whole, cliques, implications);
        if let Some(last_run) = last_run {
            data.continue_counts(&last_run);
        }
        self.profiling().unwrap().stop(kMipClockInit as HighsInt);
        self.profiling().unwrap().start(kMipClockRunPresolve as HighsInt, false);
        data.merge_columns = !self.submip && self.options().mip_merge_columns;
        // PORT-LATER: early search. C++ starts it here in the first solve of the main MIP
        // if there is more than one worker, presolve is on, no solution is given and
        // the matrix has a size in its range (kMinNonzeros to kMaxNonzeros), unless
        // mip_heuristic_run_early_search is set to false. Its default is
        // true: HighsOptions.h starts the field at false, but its record sets it
        if !self.presolve_with_data(Some(&mut data), self.options().presolve_reduction_limit) {
            data = self.data_without_aggregator(&data, whole);
            self.presolve_with_data(Some(&mut data), self.options().presolve_reduction_limit);
        }
        self.profiling().unwrap().stop(kMipClockRunPresolve as HighsInt);
        self.profiling().unwrap().stop(kPresolveTime as HighsInt);
        self.solve_presolved(&mut data, basis);
        self.mipdata = Some(data);
    }

    /// The rest of `run`, from the end of presolve
    fn solve_presolved(&mut self, md: &mut HighsMipSolverData, basis: Option<&HighsBasis>) {
        self.log_timing("completed presolve");
        if self.modelstatus_.get() == HighsModelStatus::kNotset {
            // Time limit has been reached (in presolve). Presolve has no status for it,
            // and setting up the search takes long for a large model
            if self.timer_.read(0) >= self.options.time_limit {
                self.modelstatus_.set(HighsModelStatus::kTimeLimit);
            } else {
                // Handle failures in presolve
                match md.presolve_status {
                    HighsPresolveStatus::kOutOfMemory => self.modelstatus_.set(HighsModelStatus::kMemoryLimit),
                    HighsPresolveStatus::kException | HighsPresolveStatus::kMatrixValueError => {
                        self.modelstatus_.set(HighsModelStatus::kPresolveError)
                    }
                    _ => {}
                }
            }
        }
        if self.modelstatus_.get() != HighsModelStatus::kNotset {
            let mut presolve_status = self.modelstatus_.get();
            if presolve_status == HighsModelStatus::kInfeasible && self.have_feasible_solution() {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                presolve_status = HighsModelStatus::kOptimal;
            }
            highs_log_user(
                &self.options.log_options,
                HighsLogType::kInfo,
                &format!("Presolve: {}\n", util_model_status_to_string(presolve_status)),
            );
            if self.modelstatus_.get() == HighsModelStatus::kOptimal {
                // Model has been reduced to empty in presolve, so optimality
                // has been deduced
                md.progress.lower_bound = 0.0;
                md.progress.upper_bound = 0.0;
                let mut solution_objective = md.progress.transform_new_integer_feasible_solution(self, &[], &[], 0.0, true, None);
                if solution_objective == kHighsInf {
                    // Solution is not feasible (due to an error in presolve)
                    // so don't return a model status of
                    // HighsModelStatus::kOptimal!
                    self.modelstatus_.set(HighsModelStatus::kSolveError);
                } else {
                    // Set solution_objective = -kHighsInf, which ensures
                    // that the incumbent is viewed as an improving solution
                    // in saveReportMipSolution
                    solution_objective = -kHighsInf;
                }
                // Pass solution_objective as new_upper_limit
                md.progress.save_report_mip_solution(self, solution_objective);
            }
            self.cleanup_solve(md);
            return;
        }

        self.profiling().unwrap().start(kSolveTime as HighsInt, false);
        self.log_timing("starting  setup");
        self.profiling().unwrap().start(kMipClockRunSetup as HighsInt, false);
        md.run_setup(self, basis);
        self.profiling().unwrap().stop(kMipClockRunSetup as HighsInt);
        self.log_timing("completed setup");
        if md.get_domain().infeasible() {
            self.cleanup_solve(md);
            return;
        }
        if !self.submip && !self.solves_again_ && self.modelstatus_.get() == HighsModelStatus::kNotset {
            let lower_bound = md.progress.lower_bound;
            let global_lower_bound = self.global_lower_bound_.get();
            if self.solve_parts(md) {
                self.cleanup_solve(md);
                return;
            }
            // The search counts from here on, and not what the parts took. Their bounds
            // are in doubt
            md.progress.lower_bound = lower_bound;
            self.global_lower_bound_.set(global_lower_bound);
            md.num_nodes_before_run = md.progress.num_nodes;
            md.total_lp_iterations_before_run = md.progress.total_lp_iterations;
            md.heuristic_lp_iterations_before_run = md.heuristic_lp_iterations;
            md.sepa_lp_iterations_before_run = md.sepa_lp_iterations;
            md.sb_lp_iterations_before_run = md.sb_lp_iterations;
        }
        // Initialise master worker.
        let worker = HighsMipWorker::new(self, md.get_domain(), &md.progress, md.propagation());
        md.workers.push(worker);

        if self.solve_root(md) {
            self.search_tree(md);
        }
    }

    fn log_timing(&self, event: &str) {
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                &self.options.log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - {event}\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
    }

    /// Returns false if the solve ends at the root
    fn solve_root(&mut self, md: &mut HighsMipSolverData) -> bool {
        if self.modelstatus_.get() == HighsModelStatus::kNotset {
            // Check limits have not been reached before evaluating root node
            if md.check_limits(self, 0) {
                self.cleanup_solve(md);
                return false;
            }
            // Possibly query existence of an external solution
            if !self.submip {
                md.query_external_solution(self, kExternalMipSolutionQueryOriginAfterSetup);
            }

            // Apply the trivial heuristics
            self.profiling().unwrap().start(kMipClockTrivialHeuristics as HighsInt, false);
            let mut returned_model_status = md.trivial_heuristics(self);
            self.profiling().unwrap().stop(kMipClockTrivialHeuristics as HighsInt);
            // Apply the feasibility jump heuristic (if enabled)
            let closed = |solver: &Self, status| {
                solver.modelstatus_.get() == HighsModelStatus::kNotset && status == HighsModelStatus::kInfeasible
            };
            if !closed(self, returned_model_status) && self.options.mip_heuristic_run_feasibility_jump {
                self.profiling().unwrap().start(kMipClockFeasibilityJump as HighsInt, false);
                returned_model_status = md.feasibility_jump(self);
                self.profiling().unwrap().stop(kMipClockFeasibilityJump as HighsInt);
            }
            if closed(self, returned_model_status) {
                // Either heuristic can spot trivial infeasibility, so act on it
                self.modelstatus_.set(returned_model_status);
                self.cleanup_solve(md);
                return false;
            }
            // End of pre-root-node heuristics
            // PORT-LATER: early search. C++ stops it here, and also before the user is asked
            // for a solution above, and takes what it has found
            self.log_timing("starting evaluate root node");
            self.profiling().unwrap().start(kMipClockEvaluateRootNode as HighsInt, false);
            md.evaluate_root_node(self);
            self.profiling().unwrap().stop(kMipClockEvaluateRootNode as HighsInt);
            if self.terminate() {
                self.modelstatus_.set(self.termination_status());
                self.cleanup_solve(md);
                return false;
            }
            self.log_timing("completed evaluate root node");
            // age 5 times to remove stored but never violated cuts after
            // root separation
            self.profiling().unwrap().start(kMipClockPerformAging0 as HighsInt, false);
            for _ in 0..5 {
                md.get_cut_pool_mut().perform_aging();
            }
            self.profiling().unwrap().stop(kMipClockPerformAging0 as HighsInt);
        }
        if md.nodequeue.empty() || md.check_limits(self, 0) {
            self.cleanup_solve(md);
            return false;
        }

        let best = md.nodequeue.get_best_lower_bound();
        md.progress.update_lower_bound(self, best, true, true);
        md.print_display_line(self, kSolutionSourceNone);
        true
    }

    fn search_tree(&mut self, md: &mut HighsMipSolverData) {
        loop {
            let mut tree_search = self.tree_search_.take().unwrap_or_else(|| HighsTreeSearch::new(self, md));
            match tree_search.run(self, md) {
                Outcome::kPause => {
                    self.tree_search_ = Some(tree_search);
                    self.paused_ = true;
                    self.profiling().unwrap().stop(kSolveTime as HighsInt);
                    self.timer_.stop(0);
                    return;
                }
                Outcome::kFinished => {
                    self.cleanup_solve(md);
                    return;
                }
                Outcome::kRestart => {}
            }
            if !self.solve_root(md) {
                return;
            }
        }
    }

    /// Goes on from where `run` or `resume` has paused, see `pause_at_`
    pub fn resume(&mut self) {
        debug_assert!(self.paused_);
        self.paused_ = false;
        self.timer_.start(0);
        self.profiling().unwrap().start(kSolveTime as HighsInt, true);
        let mut data = self.mipdata.take().expect("a paused solve keeps its data");
        self.search_tree(&mut data);
        self.mipdata = Some(data);
    }

    /// `solveParts`: solves each of the independent parts of the reduced model
    /// alone, if none has more than half of the columns. Returns false if the
    /// search has to solve the model as a whole
    fn solve_parts(&mut self, md: &mut HighsMipSolverData) -> bool {
        let options = &self.options;
        // These limits and callbacks are about the model as a whole
        if !options.mip_solve_parts
            || options.mip_max_nodes != kHighsIInf
            || options.mip_max_stall_nodes != kHighsIInf
            || options.mip_max_leaves != kHighsIInf
            || options.mip_max_improving_sols != kHighsIInf
            || options.objective_target > -kHighsInf
            || self.callback.callback_active(kCallbackMipGetCutPool)
            || self.callback.callback_active(kCallbackMipDefineLazyConstraints)
            || self.callback.callback_active(kCallbackMipUserSolution)
        {
            return false;
        }
        let num_col = self.model.num_col_;
        let parts = HighsIndependentParts::new(&self.model);
        let num_parts = parts.num_parts();
        // Many small parts take longer alone than together
        if 2 * parts.num_cols(0) > num_col
            || num_col / num_parts < HighsIndependentParts::kMinMeanCols
            || parts.num_empty_rows() > 0
        {
            return false;
        }
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "\nThe model falls into {} independent parts, the largest with {} of the {} columns. Solving each alone\n",
                num_parts,
                parts.num_cols(0),
                num_col
            ),
        );
        // PORT-LATER: early search. C++ ends it here

        // The user sees the model as a whole: what its data were at the start of the
        // turn, and the counts of the part when its data had been added to them
        let turn = Arc::new(Mutex::new((HighsCallbackOutput::default(), self.timer_.clone(), [0i64; 5])));
        let mut callback = self.callback.registration();
        callback.active.fill(0);
        callback.active[kCallbackMipInterrupt as usize] = self.callback.active[kCallbackMipInterrupt as usize];
        if let Some(user_callback) = callback.user_callback.take() {
            let turn = turn.clone();
            callback.user_callback = Some(Arc::new(Mutex::new(
                move |kind: i32, message: &str, part: &HighsCallbackOutput, input: &mut HighsCallbackInput| {
                    let (mut data, counted) = {
                        let turn = turn.lock().unwrap_or_else(|e| e.into_inner());
                        let mut data = turn.0.clone();
                        data.running_time = turn.1.read(0);
                        (data, turn.2)
                    };
                    data.mip_node_count += part.mip_node_count - counted[0];
                    data.mip_total_lp_iterations += part.mip_total_lp_iterations - counted[1];
                    let mut user_callback = user_callback.lock().unwrap_or_else(|e| e.into_inner());
                    user_callback(kind, message, &data, input);
                },
            )));
        }
        let mut part_options = options.clone();
        part_options.output_flag = false;
        part_options.set_log_options();
        part_options.mip_improving_solution_file.clear();
        part_options.mip_heuristic_run_early_search = false;
        part_options.mip_abs_gap = options.mip_abs_gap / num_parts as f64;

        /// The solve of a part, as long as it isn't over
        struct Solve {
            rows: Vec<HighsInt>,
            solver: HighsMipSolver,
            /// What the solver of the whole has counted already
            counted: [i64; 5],
        }
        let mut solves: Vec<Option<Box<Solve>>> = (0..num_parts).map(|_| None).collect();

        let start = md.progress.incumbent.clone();
        let mut solution = vec![0.0; num_col as usize];
        let mut objective = vec![kHighsInf; num_parts as usize];
        let mut dual_bound = vec![-kHighsInf; num_parts as usize];
        let mut status = HighsModelStatus::kNotset;

        let sum = |values: &[f64]| {
            let mut total = HighsCDouble::from(0.0);
            for &value in values {
                if value.abs() == kHighsInf {
                    return value;
                }
                total += value;
            }
            total.to_f64()
        };
        // Whether the gap that is left is one that the model as a whole may keep
        let offset = self.model.offset_;
        let gap_is_closed = |objective: &[f64], dual_bound: &[f64]| {
            let total = sum(objective);
            total != kHighsInf
                && total - sum(dual_bound) <= max_f(options.mip_abs_gap, options.mip_rel_gap * (total + offset).abs())
        };

        // The parts take turns, the smallest first. In the first turn each solves its
        // root. Then all have a bound and mostly a solution, and a part that is
        // infeasible need not wait for a hard one. A turn ends after as many LP
        // iterations of the part as that of any part has taken before, and twice as
        // many each time after that
        let mut open: Vec<HighsInt> = (0..num_parts).rev().collect();
        let mut turn_end: i64 = 0;
        while !open.is_empty() && status == HighsModelStatus::kNotset {
            let mut unfinished = Vec::new();
            let mut most_iterations: i64 = 1;
            for &part in &open {
                let p = part as usize;
                if self.timer_.read(0) >= options.time_limit {
                    status = HighsModelStatus::kTimeLimit;
                    break;
                }
                let solve = solves[p].get_or_insert_with(|| {
                    let rows = parts.rows(part);
                    let lp = parts.extract(part, &rows);
                    let mut part_start = HighsSolution::default();
                    let from = if objective[p] == kHighsInf { &start } else { &solution };
                    if !from.is_empty() {
                        part_start.col_value = (0..lp.num_col_).map(|i| from[parts.col(part, i) as usize]).collect();
                        calculate_row_values_quad(&lp, &part_start.col_value, &mut part_start.row_value, -1);
                        part_start.value_valid = true;
                    }
                    let mut solver = HighsMipSolver::new(&callback, &part_options, &lp, &part_start, false, 0);
                    // `HighsMipSolverData::leastGain` with a whole. Half of it is left for
                    // the tolerances of the parts, which add up too
                    solver.part_least_gain_ =
                        Some(max_f(md.progress.least_gain() / (2 * num_parts) as f64, md.progress.epsilon));
                    solver.initialise_terminator_from(self);
                    Box::new(Solve { rows, solver, counted: [0; 5] })
                });
                let Solve { rows, solver, counted } = &mut **solve;
                {
                    let mut turn = turn.lock().unwrap_or_else(|e| e.into_inner());
                    turn.0 = HighsCallbackOutput::default();
                    md.progress.set_callback_data_out(self, &mut turn.0, self.solution_objective());
                    turn.1 = self.timer_.clone();
                    turn.2 = *counted;
                }
                solver.pause_at_ = turn_end;
                // What is left of the budget of the model as a whole
                solver.node_budget_ = self.node_budget_ - (md.progress.num_nodes - counted[0]);
                solver.options.time_limit = options.time_limit - self.timer_.read(0) + solver.timer_.read(0);
                self.profiling().unwrap().stop(kSolveTime as HighsInt);
                let whole = Whole { mipdata: md, parts: &parts, part, rows: &rows[..] };
                solver.lend_profiling(&mut self.profiling_, |solver| {
                    if solver.paused_ { solver.resume() } else { solver.run_part(&whole) }
                });
                self.profiling().unwrap().start(kSolveTime as HighsInt, true);

                let status_of_part = solver.modelstatus_.get();
                let in_doubt = !solver.paused_
                    && !solver.terminate()
                    && (solver.dropped_terms_can_count(solver.mipdata())
                        || solver.lend_profiling(&mut self.profiling_, |solver| solver.infeasible_in_doubt(Some(&whole)))
                        || solver.result_in_doubt(solver.mipdata()));

                let part_data = solver.mipdata();
                let counts = part_data.counts_of_solve();
                md.add_counts(&std::array::from_fn(|i| counts[i] - counted[i]));
                *counted = counts;
                self.max_submip_level = std::cmp::max(self.max_submip_level, solver.max_submip_level);

                let mut bound = solver.dual_bound_;
                if solver.paused_ {
                    unfinished.push(part);
                    most_iterations = most_iterations.max(counted[1]);
                    bound = if solver.bound_lacks_terms(part_data) {
                        -kHighsInf
                    } else {
                        min_f(part_data.progress.lower_bound + solver.model.offset_, part_data.progress.dropped_objective)
                    };
                } else if solver.terminate() {
                    status = solver.termination_status();
                    self.termination_status_.get_or_init(|| status);
                    break;
                } else if in_doubt {
                    return false;
                } else if status_of_part == HighsModelStatus::kInfeasible {
                    // This contradicts the incumbent
                    if !start.is_empty() {
                        return false;
                    }
                    self.modelstatus_.set(HighsModelStatus::kInfeasible);
                    md.pruned_treeweight = HighsCDouble::from(1.0);
                    md.progress.update_lower_bound(self, kHighsInf, true, true);
                    return true;
                } else if status_of_part == HighsModelStatus::kTimeLimit || status_of_part == HighsModelStatus::kInterrupt {
                    status = status_of_part;
                } else if status_of_part != HighsModelStatus::kOptimal {
                    return false;
                }

                dual_bound[p] = max_f(dual_bound[p], bound);
                if solver.have_feasible_solution() && solver.solution_objective() < objective[p] {
                    objective[p] = solver.solution_objective();
                    let values = &solver.original_solution.get_mut().unwrap().values;
                    for (i, &value) in values.iter().enumerate() {
                        solution[parts.col(part, i as HighsInt) as usize] = value;
                    }
                }
                if !solver.paused_ {
                    solves[p] = None;
                }
                let upper_bound = md.progress.upper_bound;
                md.progress.update_lower_bound(self, min_f(sum(&dual_bound), upper_bound), true, true);
                md.print_display_line(self, kSolutionSourceNone);
                if status != HighsModelStatus::kNotset || gap_is_closed(&objective, &dual_bound) {
                    break;
                }
            }
            if status != HighsModelStatus::kNotset || gap_is_closed(&objective, &dual_bound) {
                break;
            }
            if !self.join_parts(md, sum(&objective), &solution) {
                return false;
            }
            open = unfinished;
            turn_end = std::cmp::max(2 * turn_end, most_iterations);
            if open.is_empty() && part_options.mip_rel_gap != 0.0 {
                // Each part ended within a gap of its own, but their objectives cancel.
                // Solve those that left one without it
                part_options.mip_rel_gap = 0.0;
                open.extend((0..num_parts).rev().filter(|&part| {
                    objective[part as usize] - dual_bound[part as usize] > part_options.mip_abs_gap
                }));
            }
        }

        // The search starts as if there had been no solution if that of the parts
        // violates the model before presolve
        if !self.join_parts(md, sum(&objective), &solution) && status == HighsModelStatus::kNotset {
            return false;
        }
        let total_bound = sum(&dual_bound);
        if total_bound != -kHighsInf {
            // The bounds of the parts meet, but their sums need not
            let upper_bound = md.progress.upper_bound;
            if status == HighsModelStatus::kNotset && md.progress.clearly_better(self, total_bound, upper_bound) {
                return false;
            }
            md.progress.update_lower_bound(self, min_f(total_bound, upper_bound), true, true);
        }
        if status == HighsModelStatus::kNotset {
            md.pruned_treeweight = HighsCDouble::from(1.0);
        }
        self.modelstatus_.set(status);
        true
    }

    /// Makes the solutions of the parts one of the model, once each has one. False
    /// if it violates the model before presolve
    fn join_parts(&self, md: &mut HighsMipSolverData, objective: f64, solution: &[f64]) -> bool {
        if objective == kHighsInf {
            return true;
        }
        let mut total = HighsCDouble::from(0.0);
        for (&cost, &value) in self.model.col_cost_.iter().zip(solution) {
            total += HighsCDouble::from(cost) * value;
        }
        let (num_dropped, dropped_objective) = (md.progress.num_dropped_sols, md.progress.dropped_objective);
        md.add_incumbent(self, solution, total.to_f64(), kSolutionSourceSubMip, true, false);
        if md.progress.num_dropped_sols == num_dropped {
            return true;
        }
        md.progress.num_dropped_sols = num_dropped;
        md.progress.dropped_objective = dropped_objective;
        if !self.have_feasible_solution() {
            *self.original_solution.write().unwrap() = OriginalSolution { objective: kHighsInf, ..Default::default() };
        }
        false
    }

    /// The status of a model whose LP relaxation has a ray that improves the
    /// objective
    pub(super) fn status_with_ray(&self, md: &HighsMipSolverData) -> HighsModelStatus {
        // Presolve may have dropped the bound that limits the objective. The MIP is
        // solved again without presolve then
        if md.dropped_bound {
            return HighsModelStatus::kPresolveError;
        }
        // The ray leads from any feasible point to infinity, but a solution within the
        // tolerances does not show that there is one. It has to meet the rows within
        // the tolerance, without the room for large terms. Moved into its bounds and to
        // integers, it has to meet them up to the rounding errors of the solver that
        // computed it
        let mut feasible = self.have_feasible_solution();
        if feasible {
            let precision = 1e-13;
            let tolerance = self.options.mip_feasibility_tolerance;
            let lp = self.orig_model();
            let solution = self.original_solution.read().unwrap();
            let point: Vec<f64> = (0..lp.num_col_ as usize)
                .map(|i| {
                    let value = solution.values[i];
                    let value = if lp.integrality_[i] == HighsVarType::kInteger { value.round() } else { value };
                    min_f(max_f(value, lp.col_lower_[i]), lp.col_upper_[i])
                })
                .collect();
            let mut row_value = Vec::new();
            let mut point_row_value = Vec::new();
            calculate_row_values_quad(lp, &solution.values, &mut row_value, -1);
            calculate_row_values_quad(lp, &point, &mut point_row_value, -1);
            let errors = row_rounding_errors(lp, &point);
            // A small matrix value turns a rounding error of its row into a large move
            // of its column, and that can hide a miss in another row. So the point also
            // has to meet the rows without these values
            let mut large_terms: Vec<HighsCDouble> = point_row_value.iter().map(|&value| HighsCDouble::from(value)).collect();
            let matrix = &lp.a_matrix_;
            for i in 0..lp.num_col_ as usize {
                for el in matrix.start_[i] as usize..matrix.start_[i + 1] as usize {
                    if matrix.value_[el].abs() <= self.options.small_matrix_value {
                        large_terms[matrix.index_[el] as usize] -= HighsCDouble::from(matrix.value_[el]) * point[i];
                    }
                }
            }
            feasible = (0..lp.num_row_ as usize).all(|i| {
                let error = errors[i] * precision / kRowRoundingError;
                let (lower, upper) = (lp.row_lower_[i], lp.row_upper_[i]);
                mip_row_feasible(lower, row_value[i], upper, tolerance, 0.0)
                    && mip_row_feasible(lower, point_row_value[i], upper, 0.0, error)
                    && mip_row_feasible(lower, large_terms[i].to_f64(), upper, 0.0, error)
            });
        }
        if feasible { HighsModelStatus::kUnbounded } else { HighsModelStatus::kUnboundedOrInfeasible }
    }

    /// Whether a solution of the reduced model that violates the model was
    /// dropped, although it is better than the incumbent by more than the gap
    pub(crate) fn dropped_better_solution(&self, progress: &MipProgress) -> bool {
        progress.clearly_better(self, progress.dropped_objective - self.model.offset_, progress.upper_bound)
    }

    /// Whether the search has given up a node without a proof, and a solution
    /// there can be better than the incumbent by more than the gap
    fn gave_up_better_node(&self, progress: &MipProgress) -> bool {
        progress.clearly_better(self, progress.unproven_bound - self.model.offset_, progress.upper_bound)
    }

    /// Whether such a node, or such a solution, leaves the result in doubt. An
    /// error is in doubt even if the dropped solution is no better
    pub(crate) fn result_in_doubt(&self, md: &HighsMipSolverData) -> bool {
        use HighsModelStatus::*;
        if self.options.presolve == kHighsOffString {
            return false;
        }
        let status = self.modelstatus_.get();
        // Presolve has no valid result
        if status == kPresolveError {
            return true;
        }
        // A part of the search tree is left without a proof
        if status == kUnknown {
            return true;
        }
        if self.early_solution_denies_result(md) {
            return true;
        }
        if md.progress.num_dropped_sols == 0 {
            return false;
        }
        status == kSolveError
            || status == kInfeasible
            || (status == kOptimal && self.dropped_better_solution(&md.progress))
    }

    /// Whether presolve dropped small matrix values of columns without a bound.
    /// The model can have better solutions with them than the bound allows
    fn bound_lacks_terms(&self, md: &HighsMipSolverData) -> bool {
        md.num_dropped_unbounded_terms != 0
    }

    /// Whether the result must not stand because presolve dropped small matrix
    /// values of columns without a bound. However small such a term is, it can
    /// decide the value of an integer column, or move a column whose coefficient
    /// is small as well
    pub(crate) fn dropped_terms_can_count(&self, md: &HighsMipSolverData) -> bool {
        use HighsModelStatus::*;
        // A limit of the user ends the solve
        self.bound_lacks_terms(md)
            && matches!(
                self.modelstatus_.get(),
                kOptimal | kInfeasible | kUnbounded | kUnboundedOrInfeasible | kSolveError | kPresolveError | kUnknown
            )
    }

    /// `infeasibleInDoubt`: whether presolve found the model infeasible, or the
    /// search did after presolve left a side whose error moves the row or a column
    /// by more than the feasibility tolerance, but that can be a rounding error:
    /// there is a feasible solution, or presolve does not find the model infeasible
    /// with 100 times the tolerance, and at least 1e-4. `whole` is that of the run
    pub(crate) fn infeasible_in_doubt(&mut self, whole: Option<&Whole<'_>>) -> bool {
        debug_assert!(!self.submip && self.options.objective_bound == kHighsInf);
        if self.options.presolve == kHighsOffString {
            return false;
        }
        let md = self.mipdata();
        // After a restart, infeasible can mean that there is no better solution
        let presolve_infeasible = md.presolve_status == HighsPresolveStatus::kInfeasible && md.num_restarts == 0;
        if presolve_infeasible && self.have_feasible_solution() {
            return true;
        }
        let tolerance = self.options.mip_feasibility_tolerance;
        // Presolve can leave a row whose side is off by more than the tolerance, or
        // by so much that it moves the bound of a column by more. Then the search can
        // cut off every solution as well. If presolve removed every column, then its
        // rows are empty, and the row-wise matrix is that of an earlier model
        let side_in_doubt = |row: usize| {
            let mut coef = 1.0;
            if self.num_col() != 0 {
                for &value in &md.ar_value_[md.ar_start_[row] as usize..md.ar_start_[row + 1] as usize] {
                    coef = min_f(coef, value.abs());
                }
            }
            kHighsTiny * md.row_magnitude[row] > tolerance * coef
        };
        let search_in_doubt = self.modelstatus_.get() == HighsModelStatus::kInfeasible
            && !self.have_feasible_solution()
            && (0..md.row_magnitude.len()).any(side_in_doubt);
        if !presolve_infeasible && !search_in_doubt {
            return false;
        }
        // This takes much less time than presolve, and settles most infeasible models
        if propagation_proves_infeasible(self.orig_model(), tolerance) {
            return false;
        }
        // Nothing but the status of this presolve is used
        let mut options = self.options.clone();
        options.output_flag = false;
        options.set_log_options();
        options.mip_feasibility_tolerance = max_f(100.0 * tolerance, 1e-4);
        options.time_limit -= self.timer_.read(0);
        let mut solver =
            HighsMipSolver::new(&HighsCallback::default(), &options, self.orig_model(), &HighsSolution::default(), false, 0);
        solver.part_least_gain_ = self.part_least_gain_;
        self.timer_.start(0);
        solver.lend_profiling(&mut self.profiling_, |solver| {
            solver.timer_.start(0);
            solver.run_mip_presolve_of(whole, options.presolve_reduction_limit);
        });
        self.timer_.stop(0);
        // Without the time to finish it, the doubt remains
        solver.get_presolve_status() != HighsPresolveStatus::kInfeasible
    }

    /// Whether the solution is better than the incumbent
    pub(super) fn is_better(&self, solution: &HighsEarlySolution) -> bool {
        let sense = self.sense();
        solution.exists()
            && (!self.have_feasible_solution() || sense * solution.objective < sense * self.solution_objective())
    }

    /// The sense of the model as a factor
    fn sense(&self) -> f64 {
        self.orig_model().sense_ as HighsInt as f64
    }

    /// Whether the solution of the search beside presolve shows that the model
    /// status is wrong
    pub(crate) fn early_solution_denies_result(&self, md: &HighsMipSolverData) -> bool {
        let objective = self.early_solution_.strict_objective;
        if objective == kHighsInf {
            return false;
        }
        self.modelstatus_.get() == HighsModelStatus::kInfeasible
            || (self.modelstatus_.get() == HighsModelStatus::kOptimal
                && md.progress.clearly_better(self, self.sense() * objective - self.model.offset_, md.progress.upper_bound))
    }

    /// Makes the solution the incumbent in the original space
    fn use_solution(&self, solution: &HighsEarlySolution) {
        *self.original_solution.write().unwrap() = OriginalSolution {
            values: solution.x.clone(),
            objective: solution.objective,
            violation: MipViolation {
                bound_violation: solution.bound_violation,
                integrality_violation: solution.integrality_violation,
                row_violation: solution.row_violation,
                ..Default::default()
            },
        };
    }

    pub fn num_col(&self) -> HighsInt {
        self.model().num_col_
    }

    pub fn num_row(&self) -> HighsInt {
        self.model().num_row_
    }

    pub fn num_nonzero(&self) -> HighsInt {
        self.model().a_matrix_.num_nz()
    }

    /// `colCost()`: the whole vector.
    pub fn col_costs(&self) -> &[f64] {
        &self.model().col_cost_
    }

    pub fn col_cost(&self, col: HighsInt) -> f64 {
        self.model().col_cost_[col as usize]
    }

    pub fn row_lowers(&self) -> &[f64] {
        &self.model().row_lower_
    }

    pub fn row_lower(&self, row: HighsInt) -> f64 {
        self.model().row_lower_[row as usize]
    }

    pub fn row_uppers(&self) -> &[f64] {
        &self.model().row_upper_
    }

    pub fn row_upper(&self, row: HighsInt) -> f64 {
        self.model().row_upper_[row as usize]
    }

    pub fn variable_types(&self) -> &[HighsVarType] {
        &self.model().integrality_
    }

    pub fn variable_type(&self, col: HighsInt) -> HighsVarType {
        self.model().integrality_[col as usize]
    }

    pub fn is_col_integral(&self, col: HighsInt) -> bool {
        self.variable_type(col) != HighsVarType::kContinuous
    }

    pub fn is_col_integer(&self, col: HighsInt) -> bool {
        self.variable_type(col) == HighsVarType::kInteger
    }

    pub fn is_col_continuous(&self, col: HighsInt) -> bool {
        self.variable_type(col) == HighsVarType::kContinuous
    }

    pub fn set_model(&mut self, model: &HighsLp) {
        self.model_mut().clone_from(model);
        self.original = None;
        self.original_solution.get_mut().unwrap().objective = kHighsInf;
    }

    fn cleanup_solve(&mut self, mipdata: &mut HighsMipSolverData) {
        use HighsModelStatus::*;
        for worker in &mipdata.workers {
            debug_assert!(worker.solutions_.is_empty());
        }
        // PORT-LATER: early search. C++ ends it here, and reports what it found last
        if self.terminator_.concurrency() > 0 {
            if self.terminator_terminated() {
                // Indicate that this instance has been interrupted
                self.modelstatus_.set(kHighsInterrupt);
            } else if !self.submip {
                // When sub-MIPs call cleanupSolve(), they generally don't
                // have a termination criterion for the whole MIP solver
                //
                // Possibly allow sub-MIPs to terminate if the time limit is
                // reached
                //
                // No other instance has terminated, so terminate
                self.terminator_.terminate();
            }
        }

        // What the root did if there was no round after it
        if let Some(master) = mipdata.workers.first_mut() {
            mipdata.telemetry.payoffs.take(&mut master.payoffs);
        }
        mipdata.update_telemetry(self);

        // Force a final logging line
        mipdata.print_display_line(self, kSolutionSourceCleanup);
        // Stop the solve clock - which won't be running if presolve
        // determines the model status
        if self.profiling().unwrap().running(kSolveTime as HighsInt, kChooseRecord as HighsInt) {
            self.profiling().unwrap().stop(kSolveTime as HighsInt);
        }
        // Need to complete the calculation of P-D integral, checking for NO
        // gap change
        let (lb, ub) = (mipdata.progress.lower_bound, mipdata.progress.upper_bound);
        mipdata.progress.update_primal_dual_integral(self, lb, lb, ub, ub, false, true);
        self.profiling().unwrap().start(kPostsolveTime as HighsInt, false);

        if mipdata.unbounded_node_found.load(std::sync::atomic::Ordering::Relaxed)
            && matches!(self.modelstatus_.get(), kNotset | kInfeasible)
        {
            self.modelstatus_.set(self.status_with_ray(mipdata));
            mipdata.progress.lower_bound = -kHighsInf;
        }

        // A limit has stopped the search before it had a better solution. An unknown
        // result is no limit: after it the MIP is solved again, and must not start
        // from what the early search has found in its time
        let status = self.modelstatus_.get();
        if self.is_better(&self.early_solution_)
            && status != kUnknown
            && (status == kObjectiveTarget || highs_status_from_highs_model_status(status) == HighsStatus::kWarning)
        {
            self.use_solution(&self.early_solution_);
            mipdata.progress.upper_bound = mipdata.progress.reported_upper_bound(self);
        }
        // The solution of the solve before uses the tolerances, so presolve can cut
        // it off, and what is left can have a worse optimum. The bound holds for the
        // whole model, so the solution before is optimal then: below, the bound is
        // limited by its objective. If it needs the room for rounding errors, then
        // its true objective can be worse by the price of that
        let sense = self.sense();
        let offset = self.model.offset_;
        self.denies_start_solution_ = self.start_solution_.exists()
            && self.solution_objective() == kHighsInf
            && matches!(status, kNotset | kInfeasible);
        let mut passed_over_objective = kHighsInf;
        let mut passed_over_price = 0.0;
        let price_of_solution = |solver: &Self, progress: &mut MipProgress| {
            let solution = solver.original_solution.read().unwrap().values.clone();
            progress.room_price(solver, &solution)
        };
        if self.start_solution_.exists()
            && (self.solution_objective() == kHighsInf
                || sense * self.start_solution_.objective + mipdata.progress.room_price(self, &self.start_solution_.x)
                    < sense * self.solution_objective() + price_of_solution(self, &mut mipdata.progress))
        {
            // A better objective that is passed over for its price still limits the
            // bound: this solve has not proven that the model has nothing better than
            // the solution before
            if self.solution_objective() != kHighsInf && !self.is_better(&self.start_solution_) {
                passed_over_objective = sense * self.solution_objective();
                passed_over_price = price_of_solution(self, &mut mipdata.progress);
            }
            self.use_solution(&self.start_solution_);
            // The primal bound is the objective of the solution that is returned
            let progress = &mut mipdata.progress;
            if progress.upper_bound != kHighsInf {
                progress.upper_bound = max_f(progress.upper_bound, sense * self.solution_objective() - offset);
            }
        }

        let mut havesolution = self.solution_objective() != kHighsInf;
        let mut feasible = false;
        if havesolution {
            feasible = self.have_feasible_solution();
            if feasible && mipdata.progress.upper_bound == kHighsInf {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                let from_cleanup_solve = true;
                mipdata.check_add_solution(self, from_cleanup_solve);
                let progress = &mut mipdata.progress;
                if self.modelstatus_.get() == kInfeasible && progress.upper_bound != kHighsInf {
                    progress.lower_bound = min_f(progress.upper_bound, progress.unproven_bound - offset);
                }
            }
        }

        if feasible && !self.submip {
            mipdata.progress.polish_incumbent(self);
        }

        let progress = &mut mipdata.progress;
        self.dual_bound_ = progress.lower_bound;
        // After an error in the presolve of a restart, the objective function is that
        // of the model before it, and the lower bound has the offset after it
        if progress.objective_function.is_integral() && !matches!(self.modelstatus_.get(), kSolveError | kPresolveError) {
            let scale = progress.objective_function.integral_scale();
            let rounded_lower_bound = ((progress.lower_bound - progress.integral_objective_tolerance()) * scale).ceil() / scale;
            self.dual_bound_ = max_f(self.dual_bound_, rounded_lower_bound);
        }
        self.dual_bound_ += offset;
        let optimal = feasible && matches!(self.modelstatus_.get(), kNotset | kInfeasible);
        let claims_optimal = optimal || self.modelstatus_.get() == kOptimal;
        // The lower bound leaves out the part of the reduced model in which a
        // solution was dropped, but the model may have solutions there. They are no
        // better than the dropped one. If that makes it doubtful whether the
        // incumbent is optimal, then solveMip looks for a better one
        if !self.submip
            && self.options.presolve != kHighsOffString
            && !(claims_optimal && self.dropped_better_solution(progress))
        {
            self.dual_bound_ = min_f(self.dual_bound_, progress.dropped_objective);
        }
        self.primal_bound_ = progress.upper_bound + offset;
        // A solution that is repaired uses the tolerances of the model, and can be
        // better there than in the reduced model. The bounds must not contradict it
        if feasible {
            self.primal_bound_ = min_f(self.primal_bound_, sense * self.solution_objective());
        }
        self.node_count_ = progress.num_nodes;
        self.total_lp_iterations_ = progress.total_lp_iterations;
        self.discarded_nodes_ = mipdata.discarded_nodes;
        self.discarded_lp_iterations_ = mipdata.discarded_lp_iterations;
        self.discarded_heuristic_lp_iterations_ = mipdata.discarded_heuristic_lp_iterations;
        self.discarded_sepa_lp_iterations_ = mipdata.discarded_sepa_lp_iterations;
        // Every comparison with NaN is false, so it would pass for a closed gap
        if self.dual_bound_.is_nan() {
            self.dual_bound_ = -kHighsInf;
        }
        self.dual_bound_ = min_f(min_f(self.dual_bound_, self.primal_bound_), passed_over_objective);
        self.primal_dual_integral_ = progress.primal_dual_integral.value;

        // The true objective of a solution that needs the room for rounding errors
        // can be worse by its price. The incumbent is only optimal if that is within
        // the gap that counts as closed
        if feasible && !self.submip && claims_optimal {
            let price = price_of_solution(self, progress);
            self.dual_bound_ =
                min_f(min_f(self.dual_bound_, self.primal_bound_ - price), passed_over_objective - passed_over_price);
        }

        // However the search ended, the incumbent is optimal only if the bounds meet.
        // They need not if the presolve of a restart reduces the rest of the model to
        // empty, because the bound of a node given up before it stays
        let open_gap =
            claims_optimal && progress.clearly_better(self, self.dual_bound_ - offset, self.primal_bound_ - offset);

        // adjust objective sense in case of maximization problem
        if self.orig_model().sense_ == ObjSense::kMaximize {
            self.dual_bound_ = -self.dual_bound_;
            self.primal_bound_ = -self.primal_bound_;
        }

        if open_gap || (matches!(self.modelstatus_.get(), kNotset | kInfeasible) && self.gave_up_better_node(progress)) {
            // Neither the incumbent nor that there is none is proven
            self.modelstatus_.set(kUnknown);
        } else if optimal {
            self.modelstatus_.set(kOptimal);
        } else if self.modelstatus_.get() == kNotset {
            self.modelstatus_.set(kInfeasible);
        }

        // No other solve follows one without presolve, and it need not have started
        // from the early solution. If that denies the result, then nothing is proven
        if self.options.presolve == kHighsOffString && self.is_better(&self.early_solution_) {
            let denied = self.early_solution_denies_result(mipdata);
            if denied || self.modelstatus_.get() == kUnknown {
                self.use_solution(&self.early_solution_);
                havesolution = true;
                feasible = true;
                self.modelstatus_.set(kUnknown);
                self.primal_bound_ = self.solution_objective();
                self.dual_bound_ = if denied {
                    -sense * kHighsInf
                } else {
                    sense * min_f(sense * self.dual_bound_, sense * self.primal_bound_)
                };
            }
        }

        // A limit has stopped the first solve, so no other follows that has the
        // values it left out. Its bound may not hold for the model
        if !self.submip && self.bound_lacks_terms(mipdata) && !self.dropped_terms_can_count(mipdata) {
            self.dual_bound_ = -sense * kHighsInf;
        }

        self.profiling().unwrap().stop(kPostsolveTime as HighsInt);
        self.timer_.stop(0);

        self.compute_gap();

        if self.options.output_flag {
            // solutionstatus is only used in solvingReport, but depends on
            // values of havesolution and feasible that are local to
            // HighsMipSolver::cleanupSolve
            let solutionstatus = if havesolution {
                if feasible { "feasible" } else { "infeasible" }
            } else {
                "-"
            };
            self.solving_report(mipdata, solutionstatus);
            mipdata.telemetry.log(&self.options.log_options);
        }

        debug_assert!(self.modelstatus_.get() != kNotset);

        // The early search can have reported a solution that is better than this one
        // by the gap or the tolerance. The last one reported is the one returned
        if self.modelstatus_.get() == kOptimal
            && self.have_feasible_solution()
            && self.is_better(&self.early_solution_)
            && !self.result_in_doubt(mipdata)
        {
            self.reported_objective_.set(self.solution_objective());
            let solution = self.original_solution.read().unwrap().values.clone();
            mipdata.progress.report_improving_solution(self, self.solution_objective(), solution);
        }

        self.improving_solution_file_ = None;
    }

    /// Sets `gap_` from `primal_bound_` and `dual_bound_`
    fn compute_gap(&mut self) {
        self.gap_ = if self.primal_bound_ == 0.0 {
            if self.dual_bound_ == 0.0 { 0.0 } else { kHighsInf }
        } else if self.primal_bound_ != kHighsInf {
            (self.primal_bound_ - self.dual_bound_).abs() / self.primal_bound_.abs()
        } else {
            kHighsInf
        };
    }

    fn solving_report(&self, mipdata: &HighsMipSolverData, solutionstatus: &str) {
        let violation = self.original_solution.read().unwrap().violation;
        let options = self.options();
        let log = &options.log_options;
        let info = HighsLogType::kInfo;
        let gap_string = get_gap_string(self.gap_, self.primal_bound_, options);
        let timeless_log = options.timeless_log;
        highs_log_user(log, info, "\nSolving report\n");
        if !self.orig_model().model_name_.is_empty() {
            highs_log_user(log, info, &format!("  Model             {}\n", self.orig_model().model_name_));
        }
        highs_log_user(log, info, &format!("  Status            {}\n", util_model_status_to_string(self.modelstatus_.get())));
        if self.modelstatus_.get() != HighsModelStatus::kSolveError
            && self.modelstatus_.get() != HighsModelStatus::kMemoryLimit
            && self.modelstatus_.get() != HighsModelStatus::kPresolveError
        {
            highs_log_user(
                log,
                info,
                &format!(
                    "  Primal bound      {}\n  Dual bound        {}\n  Gap               {}\n",
                    c_format_g(self.primal_bound_, 12),
                    c_format_g(self.dual_bound_, 12),
                    gap_string
                ),
            );
            if !timeless_log {
                highs_log_user(log, info, &format!("  P-D integral      {:.2}\n", mipdata.progress.primal_dual_integral.value));
            }
        }
        highs_log_user(log, info, &format!("  Solution status   {}\n", solutionstatus));
        if solutionstatus != "-" {
            highs_log_user(
                log,
                info,
                &format!("                    {} (objective)\n", c_format_g(self.solution_objective(), 12)),
            );
            if violation.bound_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (variable bound violation)\n", c_format_g(violation.bound_violation, 12)),
                );
            }
            if violation.row_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!("                    {} (constraint bound violation)\n", c_format_g(violation.row_violation, 12)),
                );
            }
            if violation.integrality_violation != 0.0 {
                highs_log_user(
                    log,
                    info,
                    &format!(
                        "                    {} (integrality violation)\n",
                        c_format_g(violation.integrality_violation, 12)
                    ),
                );
            }
        }
        if !timeless_log {
            let call_record = |clock: HighsInt| {
                let mut profiling = self.profiling().unwrap();
                let mip_time = profiling.read(clock, kMipRecord as HighsInt);
                let submip_time = profiling.read(clock, kSubMipRecord as HighsInt);
                let mip_calls = profiling.num_call(clock, kMipRecord as HighsInt);
                let submip_calls = profiling.num_call(clock, kSubMipRecord as HighsInt);
                let total_time = mip_time + submip_time;
                // Only log postsolve if it's written as nonzero
                highs_log_user(
                    log,
                    info,
                    &format!("                    {:.2} ({})\n", total_time, profiling.name[clock as usize]),
                );
                if mip_calls > 1 || submip_calls > 0 {
                    highs_log_user(
                        log,
                        info,
                        &format!("                        MIP    time [calls] = {:.2} [{}]\n", mip_time, mip_calls as i32),
                    );
                    if submip_calls > 0 {
                        highs_log_user(
                            log,
                            info,
                            &format!(
                                "                        subMIP time [calls] = {:.2} [{}]\n",
                                submip_time, submip_calls as i32
                            ),
                        );
                    }
                }
            };
            let total = self.timer_.read(0);
            highs_log_user(log, info, &format!("  Timing            {:.2}\n", total));
            call_record(kPresolveTime as HighsInt);
            call_record(kSolveTime as HighsInt);
            call_record(kPostsolveTime as HighsInt);
        }
        highs_log_user(
            log,
            info,
            &format!(
                "  Max sub-MIP depth {}\n  Nodes             {}\n",
                self.max_submip_level as i32, mipdata.progress.num_nodes as u64
            ),
        );
        if mipdata.progress.total_repair_lp != 0 {
            highs_log_user(
                log,
                info,
                &format!(
                    "  Repair LPs        {} ({} feasible; {} iterations)\n",
                    mipdata.progress.total_repair_lp as u64,
                    mipdata.progress.total_repair_lp_feasible as u64,
                    mipdata.progress.total_repair_lp_iterations as u64
                ),
            );
        } else {
            highs_log_user(log, info, "  Repair LPs        0\n");
        }
        highs_log_user(log, info, &format!("  LP iterations     {}\n", mipdata.progress.total_lp_iterations as u64));
        if mipdata.progress.total_lp_iterations != 0 {
            highs_log_user(
                log,
                info,
                &format!(
                    "                    {} (strong br.)\n                    {} (separation)\n                    {} (heuristics)\n",
                    mipdata.sb_lp_iterations as u64,
                    mipdata.sepa_lp_iterations as u64,
                    mipdata.heuristic_lp_iterations as u64
                ),
            );
        }
    }

    pub fn setup_domain_propagation(&mut self) {
        PresolveMip { solver: self, active: None }.setup_domain_propagation();
    }

    /// Only called in `Highs::runPresolve`
    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        self.run_mip_presolve_of(None, presolve_reduction_limit);
    }

    fn run_mip_presolve_of(&mut self, whole: Option<&Whole<'_>>, presolve_reduction_limit: HighsInt) {
        // No second solve follows that could put the values back
        self.keeps_small_terms_ = true;
        let mut data = HighsMipSolverData::new(self);
        data.init_with_tables(self, whole, None, None);
        self.set_mipdata(Some(data));
        if !self.presolve_with_data(None, presolve_reduction_limit) {
            let old = self.mipdata.take().unwrap();
            let data = self.data_without_aggregator(&old, whole);
            self.set_mipdata(Some(data));
            self.presolve_with_data(None, presolve_reduction_limit);
        }
    }

    /// The second half of `presolveKeepingSymmetry`: new data for a presolve that
    /// starts again from the original model, with the aggregator off.
    fn data_without_aggregator(&mut self, old: &HighsMipSolverData, whole: Option<&Whole<'_>>) -> Box<HighsMipSolverData> {
        highs_log_user(
            &self.options().log_options,
            HighsLogType::kInfo,
            "Aggregator loses the symmetry of the model: presolving again without it\n",
        );
        // Presolve changes the model, clique table, implications and domain, so
        // start from the original model with new data. A sub-MIP, which has tables
        // to start from, never gets here
        debug_assert!(!self.submip);
        self.model = self.original.take().expect("presolve keeps the original model");
        let mut data = HighsMipSolverData::new(self);
        data.init_with_tables(self, whole, None, None);
        data.aggregator_loses_symmetry = true;
        data.merge_columns = old.merge_columns;
        data
    }

    /// `HighsMipSolverData::runMipPresolve`: returns false if presolve has to
    /// start again from the original model with `aggregator_loses_symmetry` set
    pub fn presolve_with_data(
        &mut self,
        active: Option<&mut HighsMipSolverData>,
        presolve_reduction_limit: HighsInt,
    ) -> bool {
        use crate::lp_data::highs_lp_utils::report_presolve_reductions;
        use crate::presolve::h_presolve::HPresolve;

        self.timer_.start(self.timer_.presolve_clock);
        let mip = PresolveMip { solver: self, active };
        let first_run = mip.mipdata().num_restarts == 0;
        let mut presolve = HPresolve::default();
        presolve.set_mip(mip, presolve_reduction_limit);
        let status = presolve.run_mip();
        let failed = presolve.failed();
        let lost_symmetry = presolve.aggregator_lost_symmetry();
        let presolve_status = presolve.get_presolve_status();
        self.modelstatus_.set(status);
        self.timer_.stop(self.timer_.presolve_clock);
        if lost_symmetry {
            return false;
        }
        if !failed && self.options().presolve != kHighsOffString && first_run {
            report_presolve_reductions(&self.options().log_options, presolve_status, self.orig_model(), self.model());
        }
        true
    }

    pub fn get_presolved_model(&self) -> &HighsLp {
        self.model()
    }

    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.mipdata().presolve_status
    }

    pub fn get_postsolve_stack(&self) -> HighsPostsolveStack {
        self.mipdata().progress.post_solve_stack.clone()
    }

    pub(super) fn callback_get_cut_pool(&self, data: &HighsMipSolverData) {
        let Some(mut callback) = self.callback.event(kCallbackMipGetCutPool) else { return };
        let data_out = &mut callback.data_out;

        let mut cut_matrix = HighsSparseMatrix::default();
        data.get_lp().get_cut_pool(self,
            &mut data_out.cutpool_num_col,
            &mut data_out.cutpool_num_cut,
            &mut data_out.cutpool_lower,
            &mut data_out.cutpool_upper,
            &mut cut_matrix,
        );

        // take ownership
        data_out.cutpool_start = std::mem::take(&mut cut_matrix.start_);
        data_out.cutpool_index = std::mem::take(&mut cut_matrix.index_);
        data_out.cutpool_value = std::mem::take(&mut cut_matrix.value_);

        let interrupt = data.progress.interrupt_from_callback_with_data(self, &mut callback,
            kCallbackMipGetCutPool,
            self.solution_objective(),
            "MIP cut pool",
        );
        debug_assert!(!interrupt);
        let _ = interrupt;
    }

    pub fn solution_feasible(
        &self,
        lp: &HighsLp,
        col_value: &[f64],
        pass_row_value: Option<&[f64]>,
        violation: &mut MipViolation,
        obj: &mut HighsCDouble,
    ) -> bool {
        Self::solution_feasible_with_tolerance(self.options().mip_feasibility_tolerance, lp, col_value, pass_row_value, violation, obj)
    }

    pub(super) fn solution_feasible_with_tolerance(
        mip_feasibility_tolerance: f64, lp: &HighsLp, col_value: &[f64], pass_row_value: Option<&[f64]>,
        violation: &mut MipViolation, obj: &mut HighsCDouble,
    ) -> bool {
        violation.clear();

        *obj = HighsCDouble::from(lp.offset_);

        // Updates a violation record: (num, max_v, max_index)
        let update_violation = |v: f64, index: HighsInt, num: &mut HighsInt, max_v: &mut f64, max_index: &mut HighsInt| {
            if v <= 0.0 {
                return;
            }
            if v > mip_feasibility_tolerance {
                *num += 1;
            }
            if v > *max_v {
                *max_v = v;
                *max_index = index;
            }
        };

        let update_primal_violation = |value: f64,
                                       lower: f64,
                                       upper: f64,
                                       index: HighsInt,
                                       num: &mut HighsInt,
                                       max_v: &mut f64,
                                       max_index: &mut HighsInt| {
            let primal_infeasibility;
            if !value.is_finite() {
                primal_infeasibility = kHighsInf;
            } else if value < lower - mip_feasibility_tolerance {
                primal_infeasibility = lower - value;
            } else if value > upper + mip_feasibility_tolerance {
                primal_infeasibility = value - upper;
            } else {
                return;
            }
            update_violation(primal_infeasibility, index, num, max_v, max_index);
        };

        // Check column integrality and feasibility
        for i in 0..lp.num_col_ as usize {
            let value = col_value[i];
            *obj += HighsCDouble::from(lp.col_cost_[i]) * value;
            if lp.integrality_[i] == HighsVarType::kInteger {
                update_violation(
                    fractionality(value, None),
                    i as HighsInt,
                    &mut violation.num_integrality_violations,
                    &mut violation.integrality_violation,
                    &mut violation.col_of_max_integrality_violation,
                );
            }
            update_primal_violation(
                value,
                lp.col_lower_[i],
                lp.col_upper_[i],
                i as HighsInt,
                &mut violation.num_bound_violations,
                &mut violation.bound_violation,
                &mut violation.col_of_max_bound_violation,
            );
        }

        // The values can be finite and the objective not. It can't be compared with
        // that of another solution or with a bound then
        if !obj.to_f64().is_finite() {
            update_violation(
                kHighsInf,
                -1,
                &mut violation.num_bound_violations,
                &mut violation.bound_violation,
                &mut violation.col_of_max_bound_violation,
            );
        }

        // Check row feasibility if there is a positive number of rows
        if lp.num_row_ > 0 {
            let mut row_value: Vec<f64> = Vec::new();
            let row_value_p: &[f64] = match pass_row_value {
                Some(r) => r,
                None => {
                    calculate_row_values_quad(lp, col_value, &mut row_value, -1);
                    &row_value
                }
            };

            let mut rounding_errors = Vec::new();
            for i in 0..lp.num_row_ as usize {
                if mip_row_feasible_in_lp(
                    lp, col_value, i as HighsInt, row_value_p[i], mip_feasibility_tolerance, &mut rounding_errors,
                ) {
                    continue;
                }
                update_primal_violation(
                    row_value_p[i],
                    lp.row_lower_[i],
                    lp.row_upper_[i],
                    i as HighsInt,
                    &mut violation.num_row_violations,
                    &mut violation.row_violation,
                    &mut violation.row_of_max_row_violation,
                );
            }
        }

        violation.bound_violation <= mip_feasibility_tolerance
            && violation.integrality_violation <= mip_feasibility_tolerance
            && violation.row_violation <= mip_feasibility_tolerance
    }

    pub fn initialise_terminator_record(&self, num_instance: HighsInt) -> TerminationRecord {
        (0..num_instance).map(|_| OnceLock::new()).collect()
    }

    pub fn initialise_terminator(&mut self, my_instance: HighsInt, record: TerminationRecord) {
        assert!((my_instance as usize) < record.len());
        self.termination_status_.take();
        self.terminator_ = HighsTerminator { my_instance, record };
    }

    pub fn initialise_terminator_from(&mut self, mip_solver: &HighsMipSolver) {
        self.termination_status_.take();
        self.terminator_ = mip_solver.terminator_.clone();
    }

    pub fn terminate(&self) -> bool {
        self.termination_status_.get().is_some()
    }

    pub fn terminator_terminated(&self) -> bool {
        self.terminator_.check(&self.termination_status_)
    }

    pub fn termination_status(&self) -> HighsModelStatus {
        self.termination_status_.get().copied().unwrap_or(HighsModelStatus::kNotset)
    }

    fn set_parallel_lock(&self, mipdata: &mut HighsMipSolverData, lock: bool) {
        if !mipdata.has_multiple_workers() {
            return;
        }
        mipdata.parallel_lock = lock;
        for conflictpool in mipdata.conflictpools.iter_mut() {
            conflictpool.set_age_lock(lock);
        }
    }

    pub fn set_profiling(&mut self, profiling: HighsProfiling) {
        self.profiling_ = Some(RefCell::new(profiling));
    }

    /// `solver.setProfiling(profiling_)` where a solver runs another one: that has
    /// the clocks of `from` until `solve` returns
    fn lend_profiling<R>(&mut self, from: &mut Option<RefCell<HighsProfiling>>, solve: impl FnOnce(&mut Self) -> R) -> R {
        let mut profile = from.take().expect("MIP profile").into_inner();
        let mut result = None;
        self.with_profiling(&mut profile, |solver| result = Some(solve(solver)));
        *from = Some(RefCell::new(profile));
        result.unwrap()
    }

    /// Transfer the running clocks, including the caller's open intervals, to
    /// this solve. Return the records even if a callback unwinds.
    pub(crate) fn with_profiling(&mut self, profile: &mut HighsProfiling, solve: impl FnOnce(&mut Self)) {
        struct Restore<'a> {
            solver: &'a mut HighsMipSolver,
            caller: &'a mut HighsProfiling,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                *self.caller = self.solver.profiling_.take().unwrap().into_inner();
            }
        }
        self.set_profiling(std::mem::take(profile));
        let restore = Restore { solver: self, caller: profile };
        solve(restore.solver);
    }

    pub fn get_max_num_workers(&self) -> HighsInt {
        if self.options().parallel == kHighsOffString || self.submip {
            return 1;
        }
        highs_parallel::num_threads()
    }
}

/// `getGapString(gap_, primal_bound_, options_mip_)`: the C++ returns a
/// `std::array<char, 128>` holding a C string.
pub fn get_gap_string(gap_: f64, primal_bound_: f64, options_mip_: &HighsOptions) -> String {
    if gap_ == kHighsInf {
        return "inf".to_string();
    }
    let gap_val_string = highs_gap_to_string(gap_);
    let mut gap_tol = options_mip_.mip_rel_gap;

    if options_mip_.mip_abs_gap > options_mip_.mip_feasibility_tolerance {
        gap_tol = if primal_bound_ == 0.0 {
            kHighsInf
        } else {
            max_f(gap_tol, options_mip_.mip_abs_gap / primal_bound_.abs())
        };
    }

    if gap_tol == 0.0 {
        format!("{}%", gap_val_string)
    } else if gap_tol != kHighsInf {
        let gap_tol_string = highs_gap_to_string(gap_tol);
        format!("{}% (tolerance: {}%)", gap_val_string, gap_tol_string)
    } else {
        format!("{}% (tolerance: inf)", gap_val_string)
    }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
/// `mip_opportunistic_search`, which `mip_search_simulate_concurrency` overrides.
fn opportunistic(options: &HighsOptions) -> bool {
    options.mip_opportunistic_search && !options.mip_search_simulate_concurrency
}

/// Workers that have used up their nodes for the current round. With
/// opportunistic search, once half of the round's workers (and at least four)
/// are done, the others stop at their next node or dive instead of being
/// waited for; their remaining prepared nodes go back to the queue. When a
/// round ends then depends on timing, so node counts are not repeatable
/// between runs with several threads.
struct RoundEnd {
    done: AtomicUsize,
    workers_to_end: usize,
}

impl RoundEnd {
    fn over(&self) -> bool {
        self.done.load(Ordering::Relaxed) >= self.workers_to_end
    }
}

fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// Standalone presolve uses the solver's installed data. A restart already
/// holds the exclusive borrow and must use it for every presolve reduction.
pub(crate) struct PresolveMip<'a> {
    pub solver: &'a mut HighsMipSolver,
    pub active: Option<&'a mut HighsMipSolverData>,
}

impl PresolveMip<'_> {
    pub fn mipdata(&self) -> &HighsMipSolverData {
        self.active.as_deref().unwrap_or_else(|| self.solver.mipdata())
    }

    pub fn mipdata_mut(&mut self) -> &mut HighsMipSolverData {
        self.model_and_data_mut().1
    }

    /// Whether this model is a part of one, and was presolved with the rest of it
    /// but not since
    pub fn is_presolved_part(&self) -> bool {
        self.solver.part_least_gain_.is_some() && self.mipdata().num_restarts == 0
    }

    /// Whether presolve has worked on the model before. Its numbers have the
    /// rounding errors above then, and its rows may have lost small terms
    pub fn presolved_before(&self) -> bool {
        self.mipdata().num_restarts != 0 || self.solver.part_least_gain_.is_some()
    }

    pub fn model_and_data_mut(&mut self) -> (&mut HighsLp, &mut HighsMipSolverData) {
        match &mut self.active {
            Some(data) => (self.solver.model_mut(), data),
            None => self.solver.model_and_data_mut(),
        }
    }

    pub fn prepare_presolve(&mut self) {
        if self.solver.original.is_none() {
            self.solver.original = Some(self.solver.model.clone());
        } else {
            let (model, data) = self.model_and_data_mut();
            model.col_lower_.clone_from(&data.get_domain().col_lower_);
            model.col_upper_.clone_from(&data.get_domain().col_upper_);
        }
        let (model, data) = self.model_and_data_mut();
        data.implications.resize(model.num_col_, model.num_row_);
    }

    pub fn setup_domain_propagation(&mut self) {
        let (model, data) = self.model_and_data_mut();
        data.setup_propagation_rows(model);
        let mut domain = HighsDomain::new(self.solver);
        let data = self.mipdata();
        domain.setup_propagation(self.solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, &data.row_side_magnitude, &data.row_coef_error, None);
        let costs = new_pseudocost(self.solver, &data.progress.post_solve_stack);
        let data = self.mipdata_mut();
        data.pseudocosts[0] = costs;
        data.domains[0] = domain;
    }
}

/// `propagationProvesInfeasible`: whether the bounds that the rows imply leave no
/// point, even if each row, each bound and each integer value may be missed by the
/// tolerance
fn propagation_proves_infeasible(lp: &HighsLp, tolerance: f64) -> bool {
    const MAX_PASSES: usize = 20;
    let matrix = &lp.a_matrix_;
    debug_assert!(matrix.is_colwise());
    let (num_col, num_row) = (lp.num_col_ as usize, lp.num_row_ as usize);
    // The tolerance, and the rounding errors of values of this size. The default
    // tolerance alone does not change a double above 2e10
    let room = |size: f64| tolerance + 1e-14 * size;
    // The bound of a column that values from `value` on allow. A value of an
    // integer column is within the tolerance of an integer
    let widest_lower = |col: usize, mut value: f64| {
        if lp.integrality_[col] == HighsVarType::kInteger {
            value = (value - room(value.abs())).ceil();
        }
        value - room(value.abs())
    };
    let widest_upper = |col: usize, mut value: f64| {
        if lp.integrality_[col] == HighsVarType::kInteger {
            value = (value + room(value.abs())).floor();
        }
        value + room(value.abs())
    };
    let mut bounds = Vec::with_capacity(num_col);
    for col in 0..num_col {
        let lower = widest_lower(col, lp.col_lower_[col] - tolerance);
        let upper = widest_upper(col, lp.col_upper_[col] + tolerance);
        if lower > upper {
            return true;
        }
        bounds.push(VarBounds {
            lower,
            upper,
            implied_lower: -kHighsInf,
            implied_upper: kHighsInf,
            lower_source: -1,
            upper_source: -1,
        });
    }
    let mut activity = HighsLinearSumBounds::default();
    activity.set_num_sums(lp.num_row_);
    for col in 0..num_col {
        for el in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
            activity.add(matrix.index_[el], bounds[col], matrix.value_[el]);
        }
    }
    // The largest activity that the upper side of a row allows, and the smallest
    // that its lower side allows, next to an activity of the given size
    let widest_row_upper = |row: HighsInt, value: f64| {
        let side = lp.row_upper_[row as usize];
        side + room(side.abs() + value.abs())
    };
    let widest_row_lower = |row: HighsInt, value: f64| {
        let side = lp.row_lower_[row as usize];
        side - room(side.abs() + value.abs())
    };
    let row_infeasible = |activity: &HighsLinearSumBounds, row: HighsInt| {
        let min_activity = activity.get_sum_lower(row, 0.0);
        let max_activity = activity.get_sum_upper(row, 0.0);
        min_activity > widest_row_upper(row, min_activity) || max_activity < widest_row_lower(row, max_activity)
    };
    if (0..num_row).any(|row| row_infeasible(&activity, row as HighsInt)) {
        return true;
    }

    for _ in 0..MAX_PASSES {
        let mut changed = false;
        for col in 0..num_col {
            let els = matrix.start_[col] as usize..matrix.start_[col + 1] as usize;
            let mut new_lower = -kHighsInf;
            let mut new_upper = kHighsInf;
            for el in els.clone() {
                let row = matrix.index_[el];
                let value = matrix.value_[el];
                let min_rest = activity.get_residual_sum_lower(row, bounds[col], value, None, -kHighsInf, -kHighsInf);
                let max_rest = activity.get_residual_sum_upper(row, bounds[col], value, None, -kHighsInf, -kHighsInf);
                let at_most = (widest_row_upper(row, min_rest) - min_rest) / value;
                let at_least = (widest_row_lower(row, max_rest) - max_rest) / value;
                new_lower = max_f(new_lower, min_f(at_least, at_most));
                new_upper = min_f(new_upper, max_f(at_least, at_most));
            }
            new_lower = widest_lower(col, new_lower);
            new_upper = widest_upper(col, new_upper);
            let VarBounds { lower: old_lower, upper: old_upper, .. } = bounds[col];
            if max_f(new_lower, old_lower) > min_f(new_upper, old_upper) {
                return true;
            }
            // Leave out small changes
            let range = old_upper - old_lower;
            let min_change = if range < kHighsInf { max_f(1e-3 * range, 10.0 * tolerance) } else { 0.0 };
            let lower_changed = new_lower > old_lower + min_change;
            let upper_changed = new_upper < old_upper - min_change;
            if lower_changed {
                bounds[col].lower = new_lower;
                for el in els.clone() {
                    activity.updated_var_lower(matrix.index_[el], bounds[col], matrix.value_[el], old_lower);
                }
            }
            if upper_changed {
                bounds[col].upper = new_upper;
                for el in els.clone() {
                    activity.updated_var_upper(matrix.index_[el], bounds[col], matrix.value_[el], old_upper);
                }
            }
            if !lower_changed && !upper_changed {
                continue;
            }
            changed = true;
            for el in els {
                if row_infeasible(&activity, matrix.index_[el]) {
                    return true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    false
}

/// `HighsPseudocost(const HighsMipSolver&)`.
pub(super) fn new_pseudocost(mipsolver: &HighsMipSolver, stack: &HighsPostsolveStack) -> Box<HighsPseudocost> {
    let mut pc = Box::new(HighsPseudocost::with_num_col(mipsolver.num_col(), mipsolver.options().mip_pscost_minreliable));
    if let Some(init) = &mipsolver.pscostinit {
        pc.apply_initialization(init, |i| stack.get_orig_col_index(i), &stack.get_orig_cols());
    }
    pc
}

fn reset_pseudo_costs(global: &HighsPseudocost, workers: &mut [Box<HighsPseudocost>], simulate: bool) {
    if simulate || workers.len() <= 1 {
        for worker in workers {
            global.sync_pseudo_cost(worker);
        }
    } else {
        TaskGroup::scope(|tasks| {
            for worker in workers {
                tasks.spawn(move || global.sync_pseudo_cost(worker));
            }
        });
    }
}

#[test]
fn worker_pseudo_costs_merge_each_observation_once() {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    HighsTaskExecutor::initialize(2);
    for simulate in [false, true] {
        let mut global = HighsPseudocost::with_num_col(2, 1);
        global.add_observation(1, 0.5, 4.);
        let mut workers = [0, 1].map(|_| Box::new(HighsPseudocost::with_num_col(2, 1)));
        reset_pseudo_costs(&global, &mut workers, simulate);
        workers[0].add_observation(0, -0.25, 3.);
        workers[1].add_observation(1, 0.5, 2.);
        for worker in &mut workers {
            global.flush_pseudo_cost(worker);
        }
        reset_pseudo_costs(&global, &mut workers, simulate);
        for worker in &mut workers {
            assert_eq!(worker.get_num_observations_down(0), 1);
            assert_eq!(worker.get_num_observations_up(1), 2);
            assert_eq!(worker.get_avg_pseudocost(), 8.);
            global.flush_pseudo_cost(worker);
        }
        assert_eq!(global.get_num_observations(0), 1);
        assert_eq!(global.get_num_observations(1), 2);
    }
    HighsTaskExecutor::shutdown(true);
}

/// Maximum node processing budget for each worker in a batch during parallel
const kMaxNodesPerWorker: HighsInt = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestartVote {
    kNoCheck,
    kNoHugeTree,
    kHugeTree,
    kWouldRestart,
}

pub(super) struct NodeBatch<'a> {
    pub options: &'a HighsOptions,
    pub basis: &'a HighsBasis,
    pub stop: &'a std::sync::atomic::AtomicI64,
    pub lower_bound: f64,
    pub heuristics: NodeHeuristics<'a>,
}

/// Parallel jobs see the incumbent and work budget at the start of the batch.
/// Serial dives can publish a new incumbent and merge iterations immediately.
pub(super) enum NodeHeuristics<'a> {
    Serial { state: &'a mut HighsPrimalHeuristics, budget: HeuristicBudget, heur_iters: &'a mut i64, sb_iters: &'a mut i64 },
    Parallel { state: &'a HighsPrimalHeuristics, allowed: bool },
}

/// Search counters live until the next restart.
struct RunState {
    num_workers: HighsInt,
    max_nodes_per_worker_lim: HighsInt,
    num_stall_nodes: i64,
    last_lb_leave: i64,
    num_queue_leaves: i64,
    num_huge_tree_estim: HighsInt,
    num_nodes_last_check: i64,
    next_check: i64,
    treeweight_last_check: f64,
    upper_lim_last_check: f64,
    lower_bound_last_check: f64,
}

impl RunState {
    fn destroy_old_workers(md: &mut HighsMipSolverData) {
        if md.workers.len() <= 1 {
            return;
        }
        md.workers.truncate(1);
        md.pseudocosts.truncate(1);
        md.domains.truncate(1);
        md.cutpools.truncate(1);
        md.conflictpools.truncate(1);
        md.lps.truncate(1);
    }

    fn create_new_workers(ms: &HighsMipSolver, md: &mut HighsMipSolverData, num_new_workers: HighsInt) -> Result<(), HighsModelStatus> {
        if num_new_workers <= 0 {
            return Ok(());
        }
        let options = ms.options();
        // Remove all cuts from non-global pool for copied LP
        let mut copy = Box::new(HighsLpRelaxation::clone_from_other(md.get_lp())?);
        copy.remove_worker_specific_rows(ms.num_row(), &md.firstrootbasis);
        if copy.get_status() == LpStatus::kError && copy.failure_status() != HighsModelStatus::kSolveError { return Err(copy.failure_status()); }
        md.lps.push(copy);
        for i in 0..num_new_workers {
            if i != 0 {
                let copy = HighsLpRelaxation::clone_from_other(md.lps.last().unwrap())?;
                md.lps.push(Box::new(copy));
            }
            md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
            let index = md.cutpools.len() as HighsInt;
            md.cutpools.push(Box::new(HighsCutPool::new(
                ms.num_col(),
                options.mip_pool_age_limit,
                options.mip_pool_soft_limit,
                index,
            )));
            md.conflictpools.push(Box::new(HighsConflictPool::new(
                5 * options.mip_pool_age_limit,
                options.mip_pool_soft_limit,
            )));
            let cp = md.cutpools.last_mut().unwrap().as_mut();
            let cf = md.conflictpools.last_mut().unwrap().as_mut();
            let dom = md.domains.last_mut().unwrap().as_mut();
            dom.add_cutpool(cp);
            debug_assert!(dom.get_domain_change_stack().is_empty());
            dom.add_conflict_pool(cf);
            md.pseudocosts.push(new_pseudocost(ms, &md.progress.post_solve_stack));
            let mut worker = HighsMipWorker::new(ms, md.domains.last().unwrap(), &md.progress, md.propagation());
            for (pool, cut) in md.lps.last().unwrap().copied_cuts(ms.num_row()) {
                md.cutpools[pool].increase_num_lps(cut, 1);
            }
            worker.randgen.initialise(options.random_seed as HighsUInt + md.workers.len() as HighsUInt);
            md.debug_solution.register_domain(worker.search().get_local_domain());
            md.workers.push(worker);
        }
        Ok(())
    }

    /// Use case: Change pointers in master worker to local copies of global
    /// info
    fn construct_additional_worker_data(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        let options = ms.options();
        debug_assert!(md.cutpools.len() == 1 && md.conflictpools.len() == 1);
        md.cutpools.push(Box::new(HighsCutPool::new(
            ms.num_col(),
            options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
            1,
        )));
        md.conflictpools.push(Box::new(HighsConflictPool::new(
            5 * options.mip_pool_age_limit,
            options.mip_pool_soft_limit,
        )));
        md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
        md.domains[1].add_cutpool(&mut md.cutpools[1]);
        debug_assert!(md.domains[1].get_domain_change_stack().is_empty());
        md.domains[1].add_conflict_pool(&mut md.conflictpools[1]);
        md.pseudocosts.push(new_pseudocost(ms, &md.progress.post_solve_stack));
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let worker = &mut md.workers[0];
        worker.reset_search(ms.submip, &md.domains[1], ctx);
        worker.reset_sepa(ms);
    }

    fn sync_solutions(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        // Note: Upper bound / limit of workers updated via addIncumbent
        for worker in 0..md.workers.len() {
            let sols = std::mem::take(&mut md.workers[worker].solutions_);
            for sol in sols {
                md.add_incumbent(ms, &sol.0, sol.1, sol.2, true, false);
            }
        }
    }

    fn sync_pools(model: &HighsLp, md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() || md.parallel_lock_active() {
            return;
        }
        let (conflicts, worker_conflicts) = md.conflictpools.split_first_mut().unwrap();
        let (cuts, worker_cuts) = md.cutpools.split_first_mut().unwrap();
        let mut updates = CliqueUpdates {
            parallel: false,
            upper_limit: md.progress.upper_limit,
            debug_solution: &md.debug_solution,
            nodequeue: &mut md.nodequeue,
            pruned_treeweight: &mut md.pruned_treeweight,
        };
        // PORT-LATER: the sync of HighsTreeSearch.cpp, which clears the workers'
        // pools in their own tasks
        cuts.begin_sync();
        for &i in indices {
            worker_conflicts[i as usize].copy_conflicts_to(conflicts);
            worker_conflicts[i as usize].clear();
            worker_cuts[i as usize].sync_cut_pool(model, &md.debug_solution, cuts, |inds, vals, rhs| {
                if inds.len() <= 100 {
                    md.cliquetable.extract_cliques_from_cut(
                        &mut updates, &mut md.implications, &mut md.domains[0], md.progress.feastol,
                        md.num_clique_entries_after_presolve, inds, vals, rhs,
                    );
                }
            });
        }
        cuts.end_sync();
        cuts.perform_aging();
        // PORT-LATER: perform_aging(true), which applies the buffered age resets
        conflicts.perform_aging(false);
    }

    fn sync_global_domain(md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() {
            return;
        }
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let (global, workers) = md.domains.split_first_mut().unwrap();
        for &i in indices {
            for domchg in workers[i as usize].get_domain_change_stack() {
                let c = domchg.column as usize;
                if (domchg.boundtype == HighsBoundType::kLower && domchg.boundval > global.col_lower_[c])
                    || (domchg.boundtype == HighsBoundType::kUpper && domchg.boundval < global.col_upper_[c])
                {
                    global.change_bound(ctx, *domchg, Reason::unspecified());
                }
            }
        }
    }

    fn do_reset_worker_domain(ms: &HighsMipSolver, md: &mut HighsMipSolverData, i: HighsInt) {
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let (global, workers) = md.domains.split_first_mut().unwrap();
        let domain = &mut workers[i as usize];
        for domchg in global.get_domain_change_stack() {
            domain.change_bound(ctx, *domchg, Reason::unspecified());
            if domain.infeasible() {
                return;
            }
        }
        debug_assert_eq!(global.col_lower_, domain.col_lower_);
        debug_assert_eq!(global.col_upper_, domain.col_upper_);
        domain.set_domain_change_stack(ctx, &[]);
        // Warning: Resetting local domain cannot be done in parallel
        // (changes propagationDomains of main pool)
        // An LP that is still to be solved has rows of the global pool alone
        md.workers[i as usize].search_mut().reset_local_domain(MipView::Serial(ms, &search_inputs!(md, false)), &md.cutpools[0], domain, &mut md.lps[i as usize]);
        domain.clear_changed_cols();
    }

    fn reset_global_domain(&self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, force: bool, reset_workers: bool) {
        // if global propagation found bound changes, we update the domain
        if !md.get_domain().get_changed_cols().is_empty() || force {
            ms.profiling().expect("serial MIP profile").start(kMipClockUpdateLocalDomain as HighsInt, false);
            crate::highs_log_dev!(
                &ms.options().log_options,
                HighsLogType::kInfo,
                "added {} global bound changes\n", md.get_domain().get_changed_cols().len() as HighsInt,
            );
            let state = md.implications.state(md.progress.upper_limit, md.parallel_lock_active());
            md.cliquetable.cleanup_fixed(state, &mut md.domains[0]);
            if md.has_multiple_workers() && reset_workers {
                // Sync worker domains here. cleanupFixed might have found
                // extra changes
                for i in 0..self.num_workers {
                    Self::do_reset_worker_domain(ms, md, i);
                }
            }
            let changed: Vec<HighsInt> = md.get_domain().get_changed_cols().clone();
            for col in changed {
                md.cleanup_varbounds(col);
            }

            let (domain, ctx) = md.domain_for_propagation();
            domain.set_domain_change_stack(ctx, &[]);
            if !md.has_multiple_workers() {
                md.workers[0].search_mut().reset_local_domain(MipView::Serial(ms, &search_inputs!(md, false)), &md.cutpools[0], &md.domains[0], &mut md.lps[0]);
            }
            md.get_domain_mut().clear_changed_cols();
            md.remove_fixed_indices();
            ms.profiling().expect("serial MIP profile").stop(kMipClockUpdateLocalDomain as HighsInt);
        }
    }

    fn sync_global_pseudo_cost(md: &mut HighsMipSolverData) {
        if !md.has_multiple_workers() {
            return;
        }
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        for worker in workers {
            global.flush_pseudo_cost(worker);
        }
    }

    fn reset_worker_pseudo_costs(options: &HighsOptions, md: &mut HighsMipSolverData, active: usize) {
        if !md.has_multiple_workers() {
            return;
        }
        // get_search_indices_with_no_nodes assigns the first `active` workers.
        // In multi-worker mode even the master has its own copy after slot 0.
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        reset_pseudo_costs(global, &mut workers[..active], options.mip_search_simulate_concurrency);
    }

    fn check_restart(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker, mut num_worker_votes: HighsInt, curr_tree_weight: HighsCDouble) -> RestartVote {
        let options = ms.options();
        let n_nodes = worker.search().nnodes + md.progress.num_nodes;
        if !ms.submip && n_nodes >= self.next_check && options.mip_allow_restart {
            let n_tree_restarts = md.num_restarts - md.num_restarts_root;
            let tree_weight = curr_tree_weight + md.pruned_treeweight;
            let curr_node_estim = (self.num_nodes_last_check - md.num_nodes_before_run) as f64
                + (n_nodes - self.num_nodes_last_check) as f64 * (HighsCDouble::from(1.0) - tree_weight).to_f64()
                    / max_f((tree_weight - self.treeweight_last_check).to_f64(), md.progress.epsilon);

            let mut do_restart = false;

            let mut active_integer_ratio = 1.0 - md.percentage_inactive_integers() / 100.0;
            active_integer_ratio *= active_integer_ratio;
            let mut huge_tree = false;

            if !do_restart {
                let mut gap_reduction = 1.0;
                if worker.upper_limit != kHighsInf {
                    let old_gap = self.upper_lim_last_check - self.lower_bound_last_check;
                    let new_gap = worker.upper_limit - md.progress.lower_bound;
                    gap_reduction = old_gap / new_gap;
                }

                if gap_reduction < 1.0 + (0.05 / active_integer_ratio)
                    && curr_node_estim >= active_integer_ratio * 20.0 * (n_nodes - md.num_nodes_before_run) as f64
                {
                    huge_tree = true;
                } else {
                    num_worker_votes = -kHighsIInf;
                }

                let min_huge_tree_offset =
                    (md.progress.num_leaves + worker.search().nleaves - md.progress.num_leaves_before_run) / 1000;
                let min_huge_tree_estim = HighsIntegers::nearest_integer(
                    active_integer_ratio * (10 + min_huge_tree_offset) as f64 * 1.5f64.powf(n_tree_restarts as f64),
                );

                do_restart = (self.num_huge_tree_estim + num_worker_votes) as i64 >= min_huge_tree_estim;
            }

            if do_restart {
                return RestartVote::kWouldRestart;
            }
            if huge_tree {
                return RestartVote::kHugeTree;
            }
            return RestartVote::kNoHugeTree;
        }
        RestartVote::kNoCheck
    }

    fn check_worker_restart_votes(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData, votes: &[RestartVote]) -> bool {
        let mut num_voters: HighsInt = 0;
        let mut num_huge_tree_votes: HighsInt = 0;
        let mut num_restart_votes: HighsInt = 0;
        for &vote in votes {
            if vote != RestartVote::kNoCheck {
                num_voters += 1;
                if vote == RestartVote::kWouldRestart {
                    num_restart_votes += 1;
                } else if vote == RestartVote::kHugeTree {
                    num_huge_tree_votes += 1;
                }
            }
        }
        // Force a restart if enough individual workers vote for it.
        if ms.options().mip_allow_restart && num_voters >= 2 && num_restart_votes as f64 / num_voters as f64 >= 0.25 {
            return true;
        }
        // Using joint information after workers are synced, query a restart
        let master = &md.workers[0];
        let vote = self.check_restart(
            ms,
            md,
            master,
            (num_restart_votes + num_huge_tree_votes + 2) / 2,
            master.search().treeweight,
        );
        if vote == RestartVote::kWouldRestart {
            return true;
        }

        // Update the appropriate values in case of no restart
        if vote == RestartVote::kHugeTree {
            self.next_check = md.progress.num_nodes + 100;
            self.num_huge_tree_estim += (num_restart_votes + num_huge_tree_votes + 2) / 2;
        } else if vote == RestartVote::kNoHugeTree {
            self.num_huge_tree_estim = 0;
            self.treeweight_last_check = md.pruned_treeweight.to_f64();
            self.num_nodes_last_check = md.progress.num_nodes;
            self.upper_lim_last_check = md.progress.upper_limit;
            self.lower_bound_last_check = md.progress.lower_bound;
        }
        false
    }

    fn get_search_indices_with_no_nodes(&self, md: &mut HighsMipSolverData, indices: &mut Vec<HighsInt>, restarts: &mut [RestartVote]) {
        indices.clear();
        restarts.fill(RestartVote::kNoCheck);
        let num_search_workers = std::cmp::min(self.num_workers, md.nodequeue.num_active_nodes() as HighsInt);

        for i in 0..num_search_workers {
            let worker = &mut md.workers[i as usize];
            debug_assert!(!worker.search().has_node());
            indices.push(i);
            worker.set_allow_heuristics(true);
        }
    }

    fn prepare_nodes(&mut self, md: &mut HighsMipSolverData, indices: &[HighsInt], opportunistic: bool) {
        // The deterministic default prepares two nodes per worker when the queue
        // holds enough. Opportunistic search, whose rounds need not wait for the
        // slowest worker, prepares up to eight, so a worker whose plunges end
        // early moves on to its next node; a node it does not reach goes back to
        // the queue.
        const MAX_NODES_PER_WORKER_PREPARED: usize = 8;
        let active_nodes = md.nodequeue.num_active_nodes() as usize;
        let num_nodes_per_worker = if indices.len() <= 1 {
            1
        } else if opportunistic {
            (active_nodes / indices.len()).min(MAX_NODES_PER_WORKER_PREPARED).max(1)
        } else if active_nodes >= 2 * indices.len() {
            2
        } else {
            1
        };
        for j in 0..num_nodes_per_worker {
            for &i in indices {
                if (indices.len() == 1 && self.num_queue_leaves - self.last_lb_leave >= 10)
                    || (indices.len() > 1 && i == 0 && j == 0)
                {
                    let node = md.nodequeue.pop_best_bound_node();
                    md.workers[i as usize].prepared_nodes.push(node);
                    self.last_lb_leave = self.num_queue_leaves;
                } else {
                    let best_bound_node_stack_size = md.nodequeue.get_best_bound_domchg_stack_size();
                    let best_bound_node_lb = md.nodequeue.get_best_lower_bound();
                    let node = md.nodequeue.pop_best_node();
                    if node.lower_bound == best_bound_node_lb
                        && node.domchgstack.len() as HighsInt == best_bound_node_stack_size
                    {
                        self.last_lb_leave = self.num_queue_leaves;
                    }
                    md.workers[i as usize].prepared_nodes.push(node);
                }
                self.num_queue_leaves += 1;
            }
        }
    }

}

impl NodeBatch<'_> {
    fn evaluate_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        if let RoundSolver::Serial(ms) = worker.context.solver {
            ms.profiling().unwrap().start(kMipClockEvaluateNode1 as HighsInt, false);
        }
        if worker.with_search(|search, worker| search.evaluate_node(worker, lp)) == NodeResult::kSubOptimal {
            worker.with_search(HighsSearch::stash_current_node);
        }
        if let RoundSolver::Serial(ms) = worker.context.solver {
            ms.profiling().unwrap().stop(kMipClockEvaluateNode1 as HighsInt);
        }
    }

    fn assign_early_termination(&self, worker: &mut ActiveWorker<'_>) {
        if worker.global.infeasible() || self.lower_bound > worker.get_optimality_limit() {
            self.stop.fetch_min(worker.state.search().lpiterations, std::sync::atomic::Ordering::Relaxed);
            worker.state.early_termination = true;
        }
    }

    fn prune_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        debug_assert!(!*infeasible);
        let serial = matches!(self.heuristics, NodeHeuristics::Serial { .. });
        if serial {
            worker.context.serial().profiling().unwrap().start(kMipClockNodePrunedLoop as HighsInt, false);
        }
        let mut pruned = false;
        if worker.state.search().current_node_pruned() {
            worker.with_search(|search, worker| search.backtrack(worker, lp, true));
            worker.global.propagate(worker.context.inputs().propagation());
            pruned = true;
            *worker.state.search_mut().get_local_nodes() += 1;
            *worker.state.search_mut().get_local_leaves() += 1;
            if worker.global.infeasible() {
                self.assign_early_termination(worker);
                *infeasible = true;
            }
        }
        if serial {
            worker.context.serial().profiling().unwrap().stop(kMipClockNodePrunedLoop as HighsInt);
        }
        pruned
    }

    fn separate_and_store_basis(&self, solver: RoundSolver<'_>, node: &mut SeparationRound<'_>, worker: &mut HighsMipWorker, stop: &mut bool) {
        if self.options.mip_allow_cut_separation_at_nodes {
            node.separate(solver, worker);
        } else {
            node.search(solver, worker).1.cutpool.perform_aging();
        }

        let (lp, mut active) = node.search(solver, worker);
        let worker = &mut active;
        let lpst = lp.get_status();
        if lpst == LpStatus::kError && lp.failure_status() != HighsModelStatus::kSolveError {
            worker.state.lp_stop = Some(lp.failure_status());
            *stop = true;
            return;
        }
        if worker.global.infeasible() {
            worker.state.search_mut().cutoff_node();
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            self.assign_early_termination(worker);
            *stop = true;
            return;
        }
        if lpst != LpStatus::kError && lpst != LpStatus::kNotSet {
            lp.store_basis();
        }

        let basis = lp.get_stored_basis();
        let consistent = match &basis {
            Some(b) => is_basis_consistent(lp.get_lp(), b),
            None => false,
        };
        if !consistent {
            let mut b = self.basis.clone();
            b.row_status.resize(lp.num_rows() as usize, HighsBasisStatus::kBasic);
            lp.set_stored_basis(Some(Arc::new(b.into())));
        }
    }

    fn backtrack_plunge(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        let serial = matches!(self.heuristics, NodeHeuristics::Serial { .. });
        if serial {
            worker.context.serial().profiling().unwrap().start(kMipClockBacktrackPlunge as HighsInt, false);
        }
        let backtrack_plunge = worker.with_search(|search, worker| search.backtrack_plunge(worker, lp));
        if serial {
            worker.context.serial().profiling().unwrap().stop(kMipClockBacktrackPlunge as HighsInt);
        }

        if !backtrack_plunge {
            return true;
        }

        debug_assert!(worker.state.search().has_node());

        if worker.conflicts.get_num_conflicts() > self.options.mip_pool_soft_limit {
            worker.conflicts.perform_aging(false);
        }
        false
    }

    fn run_heuristics(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        let options = self.options;
        let ms = worker.context.solver;
        let pla = worker.context.parallel();
        let prof = || ms.serial().profiling().unwrap();
        if !pla {
            prof().start(kMipClockDiveEvaluateNode as HighsInt, false);
        }
        let evaluate_node_result = worker.with_search(|search, worker| search.evaluate_node(worker, lp));
        if !pla {
            prof().stop(kMipClockDiveEvaluateNode as HighsInt);
        }

        if worker.state.lp_stop.is_some() || evaluate_node_result == NodeResult::kSubOptimal {
            return true;
        }

        if worker.state.search().current_node_pruned() {
            *worker.state.search_mut().get_local_leaves() += 1;
            return false;
        }

        // Parallel dives use the worker's RNG and accumulate observations
        // locally. Only serial dives update the master column order and RNG.
        let mut local;
        let heuristics = match &mut self.heuristics {
            NodeHeuristics::Parallel { state, .. } => {
                local = (**state).clone();
                &mut local
            }
            NodeHeuristics::Serial { state, .. } => &mut **state,
        };
        if !pla {
            prof().start(kMipClockDivePrimalHeuristics as HighsInt, false);
        }
        if worker.mipdata().progress.incumbent.is_empty() {
            if !pla {
                prof().start(kMipClockDiveRandomizedRounding as HighsInt, false);
            }
            let sol = lp.get_lp_solver().get_solution().col_value.clone();
            heuristics.randomized_rounding(worker, &sol);
            if !pla {
                prof().stop(kMipClockDiveRandomizedRounding as HighsInt);
            }
        }
        if worker.mipdata().progress.incumbent.is_empty() {
            if options.mip_heuristic_run_rens {
                if !pla {
                    prof().start(kMipClockDiveRens as HighsInt, false);
                }
                let sol = lp.get_lp_solver().get_solution().col_value.clone();
                heuristics.RENS(worker, lp, &sol);
                if !pla {
                    prof().stop(kMipClockDiveRens as HighsInt);
                }
            }
        } else if options.mip_heuristic_run_rins {
            if !pla {
                prof().start(kMipClockDiveRins as HighsInt, false);
            }
            let sol = lp.get_lp_solver().get_solution().col_value.clone();
            heuristics.RINS(worker, lp, &sol);
            if !pla {
                prof().stop(kMipClockDiveRins as HighsInt);
            }
        }

        if !pla {
            prof().stop(kMipClockDivePrimalHeuristics as HighsInt);
        }

        if worker.global.infeasible() {
            *infeasible = true;
        }
        false
    }

    fn dive(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node_lim: HighsInt) -> bool {
        let ms = worker.context.solver;
        let dive_node_lim =
            if node_lim == kHighsIInf { i64::MAX } else { worker.state.search().nnodes + node_lim as i64 };
        if !worker.state.search().current_node_pruned() {
            if let RoundSolver::Serial(ms) = ms {
                ms.profiling().unwrap().start(kMipClockTheDive as HighsInt, false);
            }
            let search_dive_result = worker.with_search(|search, worker| search.dive(worker, lp, dive_node_lim));
            if let RoundSolver::Serial(ms) = ms {
                ms.profiling().unwrap().stop(kMipClockTheDive as HighsInt);
            }
            if worker.state.lp_stop.is_some() || search_dive_result == NodeResult::kSubOptimal {
                return true;
            }
            *worker.state.search_mut().get_local_leaves() += 1;
        }
        node_lim != kHighsIInf && worker.state.search().nnodes >= dive_node_lim
    }

    #[allow(unused_assignments)]
    fn process_worker_nodes(
        &mut self,
        solver: RoundSolver<'_>,
        round: &mut SeparationRound<'_>,
        worker: &mut HighsMipWorker,
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        iterlimit: HighsInt,
        full_batch: bool,
        round_end: &RoundEnd,
    ) -> HighsInt {
        let mut stalls = 0;
        worker.prep_node_idx = 0;
        let mut total_nodes_explored: i64 = 0;
        let mut consider_heuristics = true;
        let mut stop = false;
        while worker.prep_node_idx != worker.prepared_nodes.len() {
            let mut nodes_explored: i64 = 0;
            let mut last_local_node_count = worker.search().nnodes;
            let node = std::mem::take(&mut worker.prepared_nodes[worker.prep_node_idx]);
            if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &self.heuristics {
                round.refresh_iterations(**heur_iters, **sb_iters);
            }
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.install_node(worker, node));
            active.state.prep_node_idx += 1;
            if active.state.search().get_current_estimate() >= active.state.upper_limit {
                stalls += 1;
            }
            if !skip_separation {
                self.evaluate_node(&mut active, lp);
                self.assign_early_termination(&mut active);
                if self.prune_node(&mut active, lp, &mut stop) {
                    total_nodes_explored += 1;
                    if worker.early_termination {
                        stop = true;
                    }
                    if stop || total_nodes_explored >= node_lim as i64 || round_end.over() {
                        break;
                    }
                    continue;
                }
                if stop || active.state.search().check_limits(&active, 0) {
                    stop = true;
                    break;
                }
                active.display(lp);
                self.separate_and_store_basis(solver, round, worker, &mut stop);
                if stop {
                    break;
                }
            }
            let (lp, mut active) = round.search(solver, worker);
            let worker = &mut active;
            worker.conflicts.perform_aging(false);
            lp.set_iteration_limit(iterlimit);
            loop {
                if consider_heuristics
                    && (skip_separation || full_batch)
                    && worker.state.get_allow_heuristics()
                    && match &self.heuristics {
                        NodeHeuristics::Parallel { allowed, .. } => *allowed,
                        NodeHeuristics::Serial { budget, heur_iters, sb_iters, .. } => {
                            let c = worker.context.cliques.as_ref().expect("serial search has live progress");
                            budget.allows(solver.serial().submip, c.progress, *c.updates.pruned_treeweight, **heur_iters, **sb_iters)
                        }
                    }
                {
                    if self.run_heuristics(worker, lp, &mut stop) {
                        break;
                    }
                    if stop {
                        break;
                    }
                }
                consider_heuristics = false;
                if worker.global.infeasible() {
                    stop = true;
                    break;
                }
                if self.dive(worker, lp, node_lim) {
                    break;
                }
                let local_nodes = worker.state.search().nnodes;
                if worker.state.search().check_limits(worker, local_nodes) {
                    stop = true;
                    break;
                }

                nodes_explored += local_nodes - last_local_node_count;
                last_local_node_count = local_nodes;
                if nodes_explored >= plunge_limit as i64 || round_end.over() {
                    break;
                }
                if self.backtrack_plunge(worker, lp) {
                    break;
                }
                if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &mut self.heuristics {
                    let stats = worker.state.search_mut().take_statistics();
                    let c = worker.context.cliques.as_mut().unwrap();
                    stats.merge(c.progress, c.updates.pruned_treeweight, heur_iters, sb_iters);
                    worker.context.heur_iters = **heur_iters;
                    worker.context.sb_iters = **sb_iters;
                    worker.display(lp);
                    last_local_node_count = 0;
                }
            }
            nodes_explored += worker.state.search().nnodes - last_local_node_count;
            total_nodes_explored += nodes_explored;
            self.assign_early_termination(worker);
            if worker.state.lp_stop.is_some() || worker.state.early_termination {
                stop = true;
            }
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            if total_nodes_explored >= node_lim as i64 || stop || round_end.over() {
                break;
            }
        }
        if worker.search().has_node() {
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.stash_open_nodes(worker, lp));
        }
        let count_tree_weight = worker.search().count_tree_weight;
        for j in worker.prep_node_idx..worker.prepared_nodes.len() {
            let node = std::mem::take(&mut worker.prepared_nodes[j]);
            worker.processed_nodes.push((node, count_tree_weight));
        }
        worker.prepared_nodes.clear();
        worker.prep_node_idx = 0;
        round_end.done.fetch_add(1, Ordering::Relaxed);
        stalls
    }
}

impl ActiveWorker<'_> {
    fn display(&mut self, lp: &HighsLpRelaxation) {
        let Some(c) = &mut self.context.cliques else { return };
        c.progress.print_display_line(self.context.solver.serial(), c.updates.nodequeue, *c.updates.pruned_treeweight,
            lp.num_rows(), self.cutpool.get_num_cuts(), self.conflicts.get_num_conflicts(), kSolutionSourceNone);
    }
}

impl RunState {
    fn worker_vote(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker, node_lim: HighsInt) -> RestartVote {
        if node_lim == self.max_nodes_per_worker_lim {
            // Need to spoof tree weight
            let mut curr_tree_weight = worker.search().treeweight;
            for node_treeweight_pair in &worker.processed_nodes {
                if node_treeweight_pair.1 && node_treeweight_pair.0.lower_bound > worker.optimality_limit {
                    curr_tree_weight += std_ldexp(1.0, (1 - node_treeweight_pair.0.depth) as i32);
                }
            }
            return self.check_restart(ms, md, worker, 1, curr_tree_weight);
        }
        RestartVote::kNoCheck
    }

    fn process_nodes(
        &self,
        ms: &HighsMipSolver,
        md: &mut HighsMipSolverData,
        active: usize,
        restarts: &mut [RestartVote],
        stall_nodes: &mut [HighsInt],
        skip_separation: bool,
        node_lim: HighsInt,
        plunge_limit: HighsInt,
        avgiter: f64,
    ) {
        // An external incumbent can prune the queue before node assignment.
        if active == 0 {
            return;
        }
        let iterlimit = ((10.0 * max_f(avgiter, md.avgrootlpiters)) as HighsInt)
            .max(10000).max(((3 * md.firstrootlpiters) / 2) as HighsInt);
        let full_batch = node_lim == self.max_nodes_per_worker_lim;
        let workers_to_end = if active > 1 && opportunistic(ms.options()) { (active / 2).max(4) } else { usize::MAX };
        let round_end = RoundEnd { done: AtomicUsize::new(0), workers_to_end };
        let round_end = &round_end;
        if !md.has_multiple_workers() {
            debug_assert_eq!(active, 1);
            let (mut round, worker, mut batch) = SeparationRound::serial(ms, md, false);
            stall_nodes[0] += batch.process_worker_nodes(RoundSolver::Serial(ms), &mut round, worker, skip_separation, node_lim, plunge_limit, iterlimit, full_batch, round_end);
            restarts[0] = self.worker_vote(ms, md, &md.workers[0], node_lim);
            return;
        }
        let mut results: Vec<_> = (0..active)
            .map(|_| (RefCell::new(ms.profiling().unwrap().for_worker(ms.submip)), None))
            .collect();
        ms.set_parallel_lock(md, true);
        // Node preparation assigns a contiguous prefix. Each job borrows one
        // worker and one result slot until the group joins.
        let jobs = SeparationRound::parallel_workers(ms, md, active).zip(&mut results)
            .map(|((worker, mut round, mut batch, inputs), (profile, result))| move || {
                let stalls = batch.process_worker_nodes(RoundSolver::Parallel(&inputs, profile), &mut round, worker, skip_separation, node_lim, plunge_limit, iterlimit, full_batch, round_end);
                *result = Some((stalls, highs_parallel::thread_num() as usize));
            });
        if active > 1 && !ms.options().mip_search_simulate_concurrency {
            TaskGroup::scope(|tasks| {
                for job in jobs {
                    tasks.spawn(job);
                }
            });
        } else {
            for mut job in jobs {
                job();
            }
        }
        ms.set_parallel_lock(md, false);
        for (i, (profile, result)) in results.into_iter().enumerate() {
            let (stalls, thread) = result.expect("worker finished before merge");
            ms.profiling().unwrap().merge_worker(&mut profile.into_inner(), thread);
            restarts[i] = self.worker_vote(ms, md, &md.workers[i], node_lim);
            stall_nodes[i] += stalls;
        }
    }
}

/// `mip-early-solution` of `check/TestMipSolver.cpp`: what a solution found beside
/// presolve does to the result of the MIP search
#[cfg(test)]
mod early_solution_tests {
    use super::*;
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    /// min x + y with x >= 1, and an integer y
    fn model() -> HighsLp {
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1., 1.];
        lp.col_lower_ = vec![0., 0.];
        lp.col_upper_ = vec![10., 10.];
        lp.row_lower_ = vec![1.];
        lp.row_upper_ = vec![kHighsInf];
        lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
        lp.a_matrix_.start_ = vec![0, 1, 1];
        lp.a_matrix_.index_ = vec![0];
        lp.a_matrix_.value_ = vec![1.];
        lp.set_matrix_dimensions();
        lp
    }

    fn quiet() -> HighsOptions {
        HighsTaskExecutor::initialize(1);
        let mut options = HighsOptions::default();
        options.output_flag = false;
        options.set_log_options();
        options
    }

    fn solver(options: &HighsOptions, start: &HighsSolution) -> HighsMipSolver {
        let mut solver = HighsMipSolver::new(&HighsCallback::default(), options, &model(), start, false, 0);
        let mut profiling = HighsProfiling::default();
        profiling.initialize(true, false);
        solver.set_profiling(profiling);
        solver
    }

    fn early(x: f64) -> HighsEarlySolution {
        HighsEarlySolution { x: vec![x, 0.], objective: x, row_violation: max_f(1. - x, 0.), ..Default::default() }
    }

    #[test]
    fn is_better_than_an_infeasible_one() {
        let infeasible =
            HighsSolution { value_valid: true, col_value: vec![0., 0.], row_value: vec![0.], ..Default::default() };
        let solver = solver(&quiet(), &infeasible);
        assert!(!solver.have_feasible_solution());
        assert!(solver.is_better(&early(2.)));
        solver.use_solution(&early(2.));
        assert!(!solver.is_better(&early(3.)));
        assert!(solver.is_better(&early(1.)));
        HighsTaskExecutor::shutdown(true);
    }

    #[test]
    fn enters_a_second_solve_only_if_it_denies_the_result_of_the_first() {
        // One that needs no tolerance denies that the model is infeasible
        for strict in [false, true] {
            let mut solver = solver(&quiet(), &HighsSolution::default());
            solver.mipdata = Some(HighsMipSolverData::new(&solver));
            solver.modelstatus_.set(HighsModelStatus::kInfeasible);
            solver.early_solution_ = early(2.);
            if strict {
                solver.early_solution_.strict_objective = 2.;
            }
            solver.solves_again_ = true;
            solver.run_again();
            assert_eq!(solver.start_solution_.exists(), strict);
            assert_eq!(solver.modelstatus_.get(), HighsModelStatus::kOptimal);
            assert_eq!(solver.solution_objective(), 1.);
        }
        HighsTaskExecutor::shutdown(true);
    }

    #[test]
    fn is_returned_at_a_limit_but_not_after_an_unknown_result() {
        // Then the MIP is solved again, and must not start from it. An objective
        // below the optimum of 1 is better than any that the search can find
        let mut options = quiet();
        options.presolve_reduction_limit = 0;
        for limit in [false, true] {
            options.mip_max_nodes = if limit { 0 } else { kHighsIInf };
            let mut solver = solver(&options, &HighsSolution::default());
            solver.early_solution_ = early(0.5);
            if !limit {
                solver.node_budget_ = 0;
            }
            solver.run();
            let status = if limit { HighsModelStatus::kSolutionLimit } else { HighsModelStatus::kUnknown };
            assert_eq!(solver.modelstatus_.get(), status);
            assert_eq!(solver.solution_objective() == 0.5, limit);
        }
        HighsTaskExecutor::shutdown(true);
    }

    #[test]
    fn leaves_the_result_open_if_it_denies_that_of_the_last_solve() {
        // A solution below the optimum of 1 stands for a solve that went wrong
        let mut options = quiet();
        options.presolve = kHighsOffString.to_string();
        for strict in [false, true] {
            let mut solver = solver(&options, &HighsSolution::default());
            solver.early_solution_ = early(0.5);
            if strict {
                solver.early_solution_.strict_objective = 0.5;
            }
            solver.run();
            let status = if strict { HighsModelStatus::kUnknown } else { HighsModelStatus::kOptimal };
            assert_eq!(solver.modelstatus_.get(), status);
            assert_eq!(solver.solution_objective(), if strict { 0.5 } else { 1. });
            assert_eq!(solver.dual_bound_, if strict { -kHighsInf } else { 1. });
        }
        HighsTaskExecutor::shutdown(true);
    }
}
