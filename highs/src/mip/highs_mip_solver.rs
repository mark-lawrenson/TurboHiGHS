//! Port of `mip/HighsMipSolver.h` and `mip/HighsMipSolver.cpp`.
use crate::io::highs_io::HighsLogOptions;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::lp_data::h_const::{HighsModelStatus, HighsPresolveStatus, HighsVarType, kHighsInf, kHighsOffString, kNoThreadInstance};
use crate::lp_data::h_struct::{HighsBasis, HighsObjectiveSolution, HighsProfiling};
use crate::lp_data::highs_callback::HighsCallback;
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
use crate::lp_data::highs_lp_utils::{assess_lp_primal_solution, calculate_row_values_quad};
use crate::lp_data::highs_model_utils::util_model_status_to_string;
use crate::mip::highs_mip_solver_data::kSolutionSourceCleanup;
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
use crate::mip::highs_tree_search::{HighsTreeSearch, Outcome};
use crate::mip::mip_timer::*;
use crate::parallel::highs_task_executor::HighsTaskExecutor;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_integers::HighsIntegers;
use std::cell::{Cell, RefCell, RefMut};
use std::sync::{Arc, OnceLock, RwLock};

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

    /// Standalone presolve or a completed solve. Search owns its data locally.
    mipdata: Option<Box<HighsMipSolverData>>,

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
    pub(super) fn own_threads(&self) -> bool {
        !self.submip
            && !self.options.mip_opportunistic_search
            && !self.options.mip_search_simulate_concurrency
            && highs_parallel::thread_num() == 0
            && HighsTaskExecutor::get_this_worker_deque().get_current_head() == 0
    }

    pub(super) fn solution_objective(&self) -> f64 {
        self.original_solution.read().unwrap().objective
    }

    #[inline]
    pub fn options(&self) -> &HighsOptions {
        &self.options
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

    pub fn run(&mut self) {
        self.run_with_start(None, None, None);
    }

    pub(super) fn run_with_start(
        &mut self,
        basis: Option<&HighsBasis>,
        cliques: Option<&HighsCliqueTable>,
        implications: Option<&HighsImplications>,
    ) {
        self.mipdata = None;
        self.modelstatus_.set(HighsModelStatus::kNotset);
        self.max_submip_level = std::cmp::max(self.submip_level, self.max_submip_level);
        // Start the timer local to HighsMipSolver - independent of the
        // timer passed from Highs as a pointer that's used in
        // HighsProfiling
        self.timer_.start(0);
        self.improving_solution_file_ = None;
        if !self.submip && !self.options().mip_improving_solution_file.is_empty() {
            self.improving_solution_file_ = std::fs::File::create(&self.options().mip_improving_solution_file).ok();
        }

        let mut data = HighsMipSolverData::new(self);
        // The solve time clock shouldn't be running on entry
        debug_assert!(!self.profiling().unwrap().running(kSolveTime as HighsInt, kChooseRecord as HighsInt));
        self.profiling().unwrap().start(kPresolveTime as HighsInt, false);
        self.profiling().unwrap().start(kMipClockInit as HighsInt, false);
        data.init_with_tables(self, cliques, implications);
        self.profiling().unwrap().stop(kMipClockInit as HighsInt);
        self.profiling().unwrap().start(kMipClockRunPresolve as HighsInt, false);
        data.merge_columns = !self.submip && self.options().mip_merge_columns;
        if !self.presolve_with_data(Some(&mut data), self.options().presolve_reduction_limit) {
            data = self.data_without_aggregator(&data);
            self.presolve_with_data(Some(&mut data), self.options().presolve_reduction_limit);
        }
        self.profiling().unwrap().stop(kMipClockRunPresolve as HighsInt);
        self.profiling().unwrap().stop(kPresolveTime as HighsInt);
        self.search(&mut data, basis);
        self.cleanup_solve(&mut data);
        self.mipdata = Some(data);
    }

    fn search(&mut self, md: &mut HighsMipSolverData, basis: Option<&HighsBasis>) {
        let options = &self.options;
        let log = &options.log_options;
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed presolve\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if self.modelstatus_.get() == HighsModelStatus::kNotset {
            // Time limit has been reached (in presolve)
            let ps = md.presolve_status;
            if ps == HighsPresolveStatus::kTimeout {
                self.modelstatus_.set(HighsModelStatus::kTimeLimit);
            } else if ps == HighsPresolveStatus::kOutOfMemory
                || ps == HighsPresolveStatus::kException
                || ps == HighsPresolveStatus::kMatrixValueError
            {
                // Handle failures in presolve
                if ps == HighsPresolveStatus::kOutOfMemory {
                    self.modelstatus_.set(HighsModelStatus::kMemoryLimit);
                } else {
                    self.modelstatus_.set(HighsModelStatus::kPresolveError);
                }
            }
        }
        if self.modelstatus_.get() != HighsModelStatus::kNotset {
            let mut presolve_status = self.modelstatus_.get();
            if presolve_status == HighsModelStatus::kInfeasible
                && self.original_solution.read().unwrap().feasible(options.mip_feasibility_tolerance)
            {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                presolve_status = HighsModelStatus::kOptimal;
            }
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("Presolve: {}\n", util_model_status_to_string(presolve_status)),
            );
            if self.modelstatus_.get() == HighsModelStatus::kOptimal {
                // Model has been reduced to empty in presolve, so optimality
                // has been deduced
                md.progress.lower_bound = 0.0;
                md.progress.upper_bound = 0.0;
                let mut solution_objective = md.progress.transform_new_integer_feasible_solution(self, &[], true);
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
            return;
        }

        self.profiling().unwrap().start(kSolveTime as HighsInt, false);
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - starting  setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        self.profiling().unwrap().start(kMipClockRunSetup as HighsInt, false);
        md.run_setup(self, basis);
        self.profiling().unwrap().stop(kMipClockRunSetup as HighsInt);
        if self.profiling().unwrap().mip_ && !self.submip {
            highs_log_user(
                &self.options.log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - completed setup\n", c_format_g(self.timer_.read(0), 2)),
            );
        }
        if md.get_domain().infeasible() {
            return;
        }
        // Initialise master worker.
        {
            let worker = HighsMipWorker::new(self, md.get_domain(), &md.progress, md.propagation());
            md.workers.push(worker);
        }

        'restart: loop {
            if self.modelstatus_.get() == HighsModelStatus::kNotset {
                let options = &self.options;
                let log = &options.log_options;
                // Check limits have not been reached before evaluating root
                // node
                if md.check_limits(self, 0) {
                    return;
                }
                // Possibly query existence of an external solution
                if !self.submip {
                    md.query_external_solution(self, kExternalMipSolutionQueryOriginAfterSetup);
                }

                // Apply the trivial heuristics
                self.profiling().unwrap().start(kMipClockTrivialHeuristics as HighsInt, false);
                let returned_model_status = md.trivial_heuristics(self);
                self.profiling().unwrap().stop(kMipClockTrivialHeuristics as HighsInt);
                if self.modelstatus_.get() == HighsModelStatus::kNotset
                    && returned_model_status == HighsModelStatus::kInfeasible
                {
                    // trivialHeuristics can spot trivial infeasibility, so
                    // act on it
                    self.modelstatus_.set(returned_model_status);
                    return;
                }
                // Apply the feasibility jump heuristic (if enabled)
                if options.mip_heuristic_run_feasibility_jump {
                    self.profiling().unwrap().start(kMipClockFeasibilityJump as HighsInt, false);
                    let returned_model_status = md.feasibility_jump(self);
                    self.profiling().unwrap().stop(kMipClockFeasibilityJump as HighsInt);
                    if self.modelstatus_.get() == HighsModelStatus::kNotset
                        && returned_model_status == HighsModelStatus::kInfeasible
                    {
                        // feasibilityJump can spot trivial infeasibility, so
                        // act on it
                        self.modelstatus_.set(returned_model_status);
                        return;
                    }
                }
                // End of pre-root-node heuristics
                if self.profiling().unwrap().mip_ && !self.submip {
                    highs_log_user(
                        log,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - starting evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                self.profiling().unwrap().start(kMipClockEvaluateRootNode as HighsInt, false);
                md.evaluate_root_node(self);
                self.profiling().unwrap().stop(kMipClockEvaluateRootNode as HighsInt);
                if self.modelstatus_.get() == HighsModelStatus::kSolveError { return; }
                if self.terminate() {
                    self.modelstatus_.set(self.termination_status());
                    return;
                }
                if self.profiling().unwrap().mip_ && !self.submip {
                    highs_log_user(
                        &self.options.log_options,
                        HighsLogType::kInfo,
                        &format!(
                            "MIP-Timing: {:>11} - completed evaluate root node\n",
                            c_format_g(self.timer_.read(0), 2)
                        ),
                    );
                }
                // age 5 times to remove stored but never violated cuts after
                // root separation
                self.profiling().unwrap().start(kMipClockPerformAging0 as HighsInt, false);
                for _ in 0..5 {
                    md.get_cut_pool_mut().perform_aging();
                }
                self.profiling().unwrap().stop(kMipClockPerformAging0 as HighsInt);
            }
            if md.nodequeue.empty() || md.check_limits(self, 0) {
                return;
            }

            let best = md.nodequeue.get_best_lower_bound();
            md.progress.update_lower_bound(self, best, true, true);
            md.print_display_line(self, kSolutionSourceNone);

            // PORT-LATER: C++ keeps the tree search after kPause, for `resume`
            if HighsTreeSearch::new(self, md).run(self, md) == Outcome::kRestart {
                continue 'restart;
            }
            return;
        }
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
        for worker in &mipdata.workers {
            debug_assert!(worker.solutions_.is_empty());
        }
        if self.modelstatus_.get() == HighsModelStatus::kSolveError {
            *self.original_solution.get_mut().unwrap() = OriginalSolution { objective: kHighsInf, ..Default::default() };
            self.saved_objective_and_solution_.get_mut().unwrap().clear();
            mipdata.progress.incumbent.clear();
            let progress = &mut mipdata.progress;
            let (lb, ub) = (progress.lower_bound, progress.upper_bound);
            progress.lower_bound = -kHighsInf;
            progress.upper_bound = kHighsInf;
            // the primal-dual integral has to know that a bound is given up
            if !self.submip && (lb != -kHighsInf || ub != kHighsInf) {
                progress.update_primal_dual_integral(self, lb, -kHighsInf, ub, kHighsInf, true, false);
            }
        } else if self.terminator_.concurrency() > 0 {
            if self.terminator_terminated() {
                // Indicate that this instance has been interrupted
                self.modelstatus_.set(HighsModelStatus::kHighsInterrupt);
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
            && (self.modelstatus_.get() == HighsModelStatus::kNotset || self.modelstatus_.get() == HighsModelStatus::kInfeasible)
        {
            self.modelstatus_.set(if self.solution_objective() != kHighsInf {
                HighsModelStatus::kUnbounded
            } else {
                HighsModelStatus::kUnboundedOrInfeasible
            });
            mipdata.progress.lower_bound = -kHighsInf;
        }

        let options = &self.options;
        let havesolution = self.solution_objective() != kHighsInf;
        let feasible;
        if havesolution {
            feasible = self.original_solution.read().unwrap().feasible(options.mip_feasibility_tolerance);
            if feasible && mipdata.progress.upper_bound == kHighsInf {
                // Fix for cases such as #3118(a) when the MIP is found
                // infeasible in presolve, but a start solution is feasible
                // within the tolerances
                let from_cleanup_solve = true;
                mipdata.check_add_solution(self, from_cleanup_solve);
                if self.modelstatus_.get() == HighsModelStatus::kInfeasible && mipdata.progress.upper_bound != kHighsInf {
                    mipdata.progress.lower_bound = mipdata.progress.upper_bound;
                }
            }
        } else {
            feasible = false;
        }

        self.dual_bound_ = mipdata.progress.lower_bound;
        if mipdata.progress.objective_function.is_integral() {
            let scale = mipdata.progress.objective_function.integral_scale();
            let rounded_lower_bound = (mipdata.progress.lower_bound * scale - mipdata.progress.feastol).ceil() / scale;
            self.dual_bound_ = max_f(self.dual_bound_, rounded_lower_bound);
        }
        self.dual_bound_ += self.model().offset_;
        self.primal_bound_ = mipdata.progress.upper_bound + self.model().offset_;
        self.node_count_ = mipdata.progress.num_nodes;
        self.total_lp_iterations_ = mipdata.progress.total_lp_iterations;
        self.dual_bound_ = min_f(self.dual_bound_, self.primal_bound_);
        self.primal_dual_integral_ = mipdata.progress.primal_dual_integral.value;

        // adjust objective sense in case of maximization problem
        if self.orig_model().sense_ == ObjSense::kMaximize {
            self.dual_bound_ = -self.dual_bound_;
            self.primal_bound_ = -self.primal_bound_;
        }

        if self.modelstatus_.get() == HighsModelStatus::kNotset || self.modelstatus_.get() == HighsModelStatus::kInfeasible {
            if feasible && havesolution {
                self.modelstatus_.set(HighsModelStatus::kOptimal);
            } else {
                self.modelstatus_.set(HighsModelStatus::kInfeasible);
            }
        }

        self.profiling().unwrap().stop(kPostsolveTime as HighsInt);
        self.timer_.stop(0);

        if self.primal_bound_ == 0.0 {
            self.gap_ = if self.dual_bound_ == 0.0 { 0.0 } else { kHighsInf };
        } else if self.primal_bound_ != kHighsInf {
            self.gap_ = (self.primal_bound_ - self.dual_bound_).abs() / self.primal_bound_.abs();
        } else {
            self.gap_ = kHighsInf;
        }

        if options.output_flag {
            // solutionstatus is only used in solvingReport, but depends on
            // values of havesolution and feasible that are local to
            // HighsMipSolver::cleanupSolve
            let solutionstatus = if havesolution {
                if feasible { "feasible" } else { "infeasible" }
            } else {
                "-"
            };
            self.solving_report(mipdata, solutionstatus);
        }

        debug_assert!(self.modelstatus_.get() != HighsModelStatus::kNotset);

        self.improving_solution_file_ = None;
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

    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        // No second solve follows that could put the values back
        self.keeps_small_terms_ = true;
        let mut data = HighsMipSolverData::new(self);
        data.init_with_tables(self, None, None);
        self.set_mipdata(Some(data));
        self.presolve_initialized_model(presolve_reduction_limit);
    }

    pub fn presolve_initialized_model(&mut self, presolve_reduction_limit: HighsInt) {
        if !self.presolve_with_data(None, presolve_reduction_limit) {
            let old = self.mipdata.take().unwrap();
            let data = self.data_without_aggregator(&old);
            self.set_mipdata(Some(data));
            self.presolve_with_data(None, presolve_reduction_limit);
        }
    }

    /// The second half of `presolveKeepingSymmetry`: new data for a presolve that
    /// starts again from the original model, with the aggregator off.
    fn data_without_aggregator(&mut self, old: &HighsMipSolverData) -> Box<HighsMipSolverData> {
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
        data.init_with_tables(self, None, None);
        data.aggregator_loses_symmetry = true;
        data.merge_columns = old.merge_columns;
        data
    }

    /// `HighsMipSolverData::runMipPresolve`: returns false if presolve has to
    /// start again from the original model with `aggregator_loses_symmetry` set
    pub(super) fn presolve_with_data(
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
            if value < lower - mip_feasibility_tolerance {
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

            for i in 0..lp.num_row_ as usize {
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

    pub(super) fn set_parallel_lock(&self, mipdata: &mut HighsMipSolverData, lock: bool) {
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

/// `HighsPseudocost(const HighsMipSolver&)`.
pub(super) fn new_pseudocost(mipsolver: &HighsMipSolver, stack: &HighsPostsolveStack) -> Box<HighsPseudocost> {
    let mut pc = Box::new(HighsPseudocost::with_num_col(mipsolver.num_col(), mipsolver.options().mip_pscost_minreliable));
    if let Some(init) = &mipsolver.pscostinit {
        pc.apply_initialization(init, |i| stack.get_orig_col_index(i), &stack.get_orig_cols());
    }
    pc
}
