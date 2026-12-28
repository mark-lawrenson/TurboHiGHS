//! Port of `highs/presolve/HPresolve.cpp`, `highs/presolve/HPresolve.h`: the
//! data, its setup and shrinking, the matrix storage, and the bounds that are
//! implied for columns and row duals. The rest of the two files is in
//! `h_presolve_errors.rs` (rounding errors), `h_presolve_scaling.rs`,
//! `h_presolve_rows.rs`, `h_presolve_integer_rows.rs`, `h_presolve_cols.rs`,
//! `h_presolve_dominated_cols.rs` (`computeColBounds`, `detectDominatedCol`)
//! and `h_presolve_run.rs` (the drivers).
use crate::util::highs_integers::QuickRound;
use super::h_presolve_analysis::HPresolveAnalysis;
use super::h_presolve_clique_table::HPresolveCliqueTable;
use super::h_presolve_errors::{error_of_sum, std_max, std_min, stored_bound_error, TermErrors, K_COEFFICIENT_ERROR};
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_model_utils::util_presolve_rule_type_to_string;
use crate::lp_data::highs_options::{may_require_basis_postsolve, may_require_dual_postsolve, use_pdlp, HighsOptions};
use crate::mip::highs_mip_solver::{HighsMipSolver, PresolveMip};
use crate::presolve::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_linear_sum_bounds::{HighsLinearSumBounds, VarBounds};
use crate::util::highs_matrix_slice::{
    HighsSliceNonzero, HighsTripletListSlice, HighsTripletTreeSliceInOrder, HighsTripletTreeSlicePreOrder,
    ListCursor, PreOrderCursor,
};
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink};
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_utils::fractionality;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
    kStopped,
    kOutOfMemory,
    kException,
    kSymmetryLost,
}

macro_rules! checked {
    ($call:expr) => {
        match $call {
            Result::kOk => (),
            other => return other,
        }
    };
}
pub(super) use checked;

/// Settings read by reductions after setup. Keep the scalar values, not the
/// solver's option registry and callback state.
#[derive(Clone, Copy, Default)]
pub(super) struct PresolveOptions {
    pub small_matrix_value: f64,
    pub dual_feasibility_tolerance: f64,
    pub mip_feasibility_tolerance: f64,
    pub time_limit: f64,
    pub random_seed: HighsInt,
    pub presolve_pivot_threshold: f64,
    pub presolve_substitution_maxfillin: HighsInt,
    pub presolve_fm_obj_reformulation: bool,
    pub infinite_cost: f64,
    pub infinite_bound: f64,
    pub large_matrix_value: f64,
    pub output_flag: bool,
    pub timeless_log: bool,
    pub presolve_off: bool,
    pub presolve_rule_test: HighsInt,
    mip_pool_age_limit: HighsInt,
    mip_pool_soft_limit: HighsInt,
    mip_warm_install: bool,
}

#[derive(Default)]
pub(super) enum Input<'a> {
    #[default]
    Unset,
    Lp(&'a mut HighsLp),
    Mip(PresolveMip<'a>),
}

impl<'a> Input<'a> {
    pub(super) fn is_mip(&self) -> bool {
        matches!(self, Self::Mip(_))
    }
    pub(super) fn solver(&self) -> &PresolveMip<'a> {
        let Self::Mip(solver) = self else { unreachable!() };
        solver
    }
    pub(super) fn solver_mut(&mut self) -> &mut PresolveMip<'a> {
        let Self::Mip(solver) = self else { unreachable!() };
        solver
    }
    pub(super) fn model_mut(&mut self) -> &mut HighsLp {
        match self {
            Self::Lp(lp) => lp,
            Self::Mip(mip) => mip.solver.model_mut(),
            Self::Unset => unreachable!(),
        }
    }
}

/// `liftingOpportunities` (row -> (col, val) -> coefficient) and
/// `numLiftOpps`.
#[derive(Default)]
pub(super) struct LiftingOpportunities {
    pub rows: crate::util::std_algo::UnorderedMap<HighsInt, crate::util::highs_hash_tree::HighsHashTree<(HighsInt, HighsInt), f64>>,
    pub num: usize,
}

#[derive(Default)]
pub struct HPresolve<'a> {
    pub(super) input: Input<'a>,
    pub(super) options: PresolveOptions,
    pub(super) log_options: HighsLogOptions,
    pub(super) timer: Option<HighsTimer>,
    pub presolve_clique_table: HPresolveCliqueTable,
    pub analysis_: HPresolveAnalysis,
    pub primal_feastol: f64,
    pub reduction_limit: usize,
    pub allow_rule_: Vec<bool>,
    pub may_require_basis_postsolve_: bool,
    pub may_require_dual_postsolve_: bool,
    pub probing_contingent: i64,
    pub(super) num_probed: i64,
    pub(super) probing_num_del_col: HighsInt,
    pub(super) probing_early_abort: bool,
    pub num_probes: Vec<u16>,
    pub num_deleted_rows: HighsInt,
    pub num_deleted_cols: HighsInt,
    pub(super) old_num_col: HighsInt,
    pub(super) old_num_row: HighsInt,
    pub row_deleted: Vec<bool>,
    pub col_deleted: Vec<bool>,
    pub changed_row_flag: Vec<bool>,
    pub changed_col_flag: Vec<bool>,
    pub changed_row_indices: Vec<HighsInt>,
    pub changed_col_indices: Vec<HighsInt>,
    pub singleton_rows: Vec<HighsInt>,
    pub singleton_columns: Vec<HighsInt>,
    pub single_equation_checked: Vec<bool>,
    /// whether a column may be in a row with that flag. A change of a column
    /// without this mark need not walk the column to clear the flags of its
    /// rows. The mark can be out of date, but is never missing: a row that gets
    /// another column is changed itself, and loses its flag
    pub(super) col_in_checked_equation: Vec<bool>,
    /// `HighsHashHelpers::sparse_monomial` of each index, computed once for the
    /// hashes of parallel row and column detection
    pub(super) sparse_monomials: Vec<u64>,
    pub a_row: Vec<HighsInt>,
    pub a_col: Vec<HighsInt>,
    pub a_value: Vec<f64>,
    /// bound on the absolute error of each value, from the rounding of the
    /// input and of the reductions that computed the value
    pub(super) a_error: Vec<f64>,
    /// largest absolute value that the sides of each row have had, in the scale
    /// of the row. A side keeps the rounding error of its former values, also
    /// when a large term has moved to it and left a small one
    pub(super) row_magnitude: Vec<f64>,
    /// whether the sides of each row can have a rounding error from presolve. a
    /// side can change without one, for example by integers
    pub(super) row_rounded: Vec<bool>,
    /// what a value of one in the row was before the row was scaled down to
    /// integers, or one. as long as the row is integral, such a scale hides
    /// nothing
    pub(super) row_unit: Vec<f64>,
    /// one, or what is left of a value of one in a row that `scale_mip` has
    /// scaled down since the start of the MIP solve, also before a restart. a
    /// clique can follow from a row before that and outlive it, see
    /// `redundancy_tolerance`
    pub(super) row_shrinkage: Vec<f64>,
    /// bound on the absolute error of the cost of each column, as in `a_error`
    pub(super) cost_error: Vec<f64>,
    /// bounds on the absolute errors of the bounds of each column. such an error
    /// counts in a row only where the bound is used there, see `term_errors`. a
    /// row takes it for good if the column is fixed at the bound
    pub(super) col_lower_error: Vec<f64>,
    pub(super) col_upper_error: Vec<f64>,
    /// the same for a bound that has room for its error. it is valid, so the
    /// other rows need no room for it, or the bounds of a chain of columns grow
    /// without end. but it is off as a value, if the column is fixed there
    pub(super) col_lower_value_error: Vec<f64>,
    pub(super) col_upper_value_error: Vec<f64>,
    pub freeslots: Vec<usize>,
    pub equations: std::collections::BTreeSet<(HighsInt, usize)>,
    /// `eqiters`: the size with which each row is stored in `equations`, or -1
    pub(super) equation_size: Vec<HighsInt>,
    pub a_next: Vec<HighsInt>,
    pub a_prev: Vec<HighsInt>,
    pub ar_left: Vec<HighsInt>,
    pub ar_right: Vec<HighsInt>,
    pub rowroot: Vec<HighsInt>,
    pub colhead: Vec<HighsInt>,
    pub rowsize: Vec<HighsInt>,
    pub(super) rowsize_integer: Vec<HighsInt>,
    pub(super) rowsize_impl_int: Vec<HighsInt>,
    /// number of singleton columns in a row
    pub(super) rowsize_singleton: Vec<HighsInt>,
    pub colsize: Vec<HighsInt>,
    pub(super) num_check_limits_: usize,
    /// whether to check that the aggregator does not lose the symmetry of the
    /// model, the work spent on that so far, and whether it did
    pub(super) check_aggregator_symmetry: bool,
    pub(super) aggregator_symmetry_work: i64,
    pub(super) aggregator_lost_symmetry_: bool,
    pub impl_col_lower: Vec<f64>,
    pub impl_col_upper: Vec<f64>,
    pub col_lower_source: Vec<HighsInt>,
    pub col_upper_source: Vec<HighsInt>,
    pub(super) col_impl_source_by_row: Vec<std::collections::BTreeSet<usize>>,
    pub(super) impl_row_dual_source_by_col: Vec<std::collections::BTreeSet<usize>>,
    pub(super) row_dual_lower: Vec<f64>,
    pub(super) row_dual_upper: Vec<f64>,
    pub(super) impl_row_dual_lower: Vec<f64>,
    pub(super) impl_row_dual_upper: Vec<f64>,
    pub(super) row_dual_lower_source: Vec<HighsInt>,
    pub(super) row_dual_upper_source: Vec<HighsInt>,
    pub implied_row_bounds: HighsLinearSumBounds,
    pub(super) implied_dual_row_bounds: HighsLinearSumBounds,
    pub(super) substitution_opportunities: Vec<(HighsInt, HighsInt)>,
    /// `liftingOpportunities` with the count `numLiftOpps` of
    /// `runProbing`, shared with the closure that probing calls. The order of
    /// the map decides the order in which lifting removes redundant rows.
    pub(super) lifting_opportunities: std::sync::Arc<std::sync::Mutex<LiftingOpportunities>>,
    pub presolve_status_: HighsPresolveStatus,
    /// `silentLog()`: a restart presolves without log
    pub(super) silent: bool,
}

impl<'a> HPresolve<'a> {
    pub fn set_input(
        &mut self,
        model: &'a mut HighsLp,
        options: &HighsOptions,
        presolve_reduction_limit: HighsInt,
        timer: Option<&HighsTimer>,
    ) {
        self.configure(model, options, presolve_reduction_limit, timer, false);
        model.integrality_ = vec![HighsVarType::kContinuous; model.num_col_ as usize];
        self.input = Input::Lp(model);
    }
    fn configure(&mut self, model: &HighsLp, options: &HighsOptions, presolve_reduction_limit: HighsInt, timer: Option<&HighsTimer>, mip: bool) {
        self.options = PresolveOptions {
            small_matrix_value: options.small_matrix_value,
            dual_feasibility_tolerance: options.dual_feasibility_tolerance,
            mip_feasibility_tolerance: options.mip_feasibility_tolerance,
            time_limit: options.time_limit,
            random_seed: options.random_seed,
            presolve_pivot_threshold: options.presolve_pivot_threshold,
            presolve_substitution_maxfillin: options.presolve_substitution_maxfillin,
            presolve_fm_obj_reformulation: options.presolve_fm_obj_reformulation,
            infinite_cost: options.infinite_cost,
            infinite_bound: options.infinite_bound,
            large_matrix_value: options.large_matrix_value,
            output_flag: options.output_flag,
            timeless_log: options.timeless_log,
            presolve_off: options.presolve == kHighsOffString,
            presolve_rule_test: options.presolve_rule_test,
            mip_pool_age_limit: options.mip_pool_age_limit,
            mip_pool_soft_limit: options.mip_pool_soft_limit,
            mip_warm_install: options.mip_warm_install,
        };
        // Clock zero runs uninterrupted during presolve. Its copy reads the
        // same monotonic clock from the same start time.
        self.timer = timer.cloned();
        self.log_options.clone_from(&options.log_options);
        self.choose_rules(options, mip);
        self.analysis_.setup(model, options);
        self.analysis_.presolve_timer_start(0);
        self.primal_feastol = if mip { options.mip_feasibility_tolerance } else { options.primal_feasibility_tolerance };
        self.reduction_limit = if presolve_reduction_limit < 0 {
            kHighsSize_tInf
        } else {
            presolve_reduction_limit as usize
        };
    }
    pub fn set_input_mip(&mut self, mipsolver: &'a mut HighsMipSolver, presolve_reduction_limit: HighsInt) {
        self.set_mip(PresolveMip { solver: mipsolver, active: None }, presolve_reduction_limit);
    }

    pub(crate) fn set_mip(&mut self, mut mip: PresolveMip<'a>, presolve_reduction_limit: HighsInt) {
        self.presolve_clique_table.rebuild(&mip.mipdata().cliquetable);
        self.probing_contingent = 1000;
        self.num_probed = 0;
        self.probing_num_del_col = 0;
        self.num_probes = vec![0; mip.solver.num_col() as usize];
        mip.prepare_presolve();
        self.silent = mip.mipdata().num_restarts > 0;
        self.configure(
            mip.solver.model(),
            mip.solver.options(),
            presolve_reduction_limit,
            Some(&mip.solver.timer_),
            true,
        );
        let data = mip.mipdata();
        if data.aggregator_loses_symmetry {
            self.allow_rule_[kPresolveRuleAggregator as usize] = false;
        }
        self.check_aggregator_symmetry = data.detect_symmetries && !mip.solver.submip && data.num_restarts == 0;
        self.input = Input::Mip(mip);
    }
    pub fn model(&self) -> &HighsLp {
        match &self.input {
            Input::Lp(lp) => lp,
            Input::Mip(mip) => mip.solver.model(),
            Input::Unset => unreachable!(),
        }
    }
    pub(super) fn var_bounds(&self, col: HighsInt) -> VarBounds {
        let c = col as usize;
        let lp = self.model();
        VarBounds {
            lower: lp.col_lower_[c],
            upper: lp.col_upper_[c],
            implied_lower: self.impl_col_lower[c],
            implied_upper: self.impl_col_upper[c],
            lower_source: self.col_lower_source[c],
            upper_source: self.col_upper_source[c],
        }
    }
    fn choose_rules(&mut self, options: &HighsOptions, mip: bool) {
        let mode = options.presolve_mode as u8;
        let rules = &mut self.allow_rule_;
        *rules = vec![true; kPresolveRuleCount as usize];
        if mode == kPresolveModeInitialSweep {
            rules.fill(false);
            for rule in [
                kPresolveRuleEmptyRow,
                kPresolveRuleSingletonRow,
                kPresolveRuleRedundantRow,
                kPresolveRuleEmptyCol,
                kPresolveRuleFixedCol,
                kPresolveRuleInitialSweep,
            ] {
                rules[rule as usize] = true;
            }
        } else if mode == kPresolveModeLight || (mode == kPresolveModeDefault && use_pdlp(&options.solver)) {
            for rule in [
                kPresolveRuleDominatedCol,
                kPresolveRuleDependentEquations,
                kPresolveRuleDependentFreeCols,
                kPresolveRuleAggregator,
                kPresolveRuleParallelRowsAndCols,
                kPresolveRuleSparsify,
                kPresolveRuleProbing,
                kPresolveRuleEnumeration,
                kPresolveRuleDualFixing,
                kPresolveRuleZeroCostSingleton,
                kPresolveRuleColStuffing,
                kPresolveRuleFourierMotzkin,
            ] {
                rules[rule as usize] = false;
            }
        }
        if options.presolve_rule_off != 0 {
            let log = |message: &str| {
                if !self.silent {
                    highs_log_user(&self.log_options, HighsLogType::kInfo, message);
                }
            };
            log("Presolve rules switched off:\n");
            // the most fundamental rules can only be switched off in initial sweep
            let mut off_in_initial_sweep = false;
            for rule in kPresolveRuleMin..kPresolveRuleCount {
                if options.presolve_rule_off & (1 << rule) == 0 {
                    continue;
                }
                let in_initial_sweep = [
                    kPresolveRuleEmptyRow,
                    kPresolveRuleSingletonRow,
                    kPresolveRuleRedundantRow,
                    kPresolveRuleEmptyCol,
                    kPresolveRuleFixedCol,
                ]
                .contains(&rule);
                off_in_initial_sweep |= in_initial_sweep;
                rules[rule as usize] = false;
                log(&format!(
                    " {} Rule {rule:2} (set bit {rule:2} = {:7}): {}\n",
                    if in_initial_sweep { "*" } else { " " },
                    1 << rule,
                    util_presolve_rule_type_to_string(rule)
                ));
            }
            if off_in_initial_sweep {
                log(" * Only in initial sweep\n");
            }
        }
        self.may_require_dual_postsolve_ = !mip && may_require_dual_postsolve(options);
        self.may_require_basis_postsolve_ = !mip && may_require_basis_postsolve(options);
        if self.may_require_dual_postsolve_ {
            rules[kPresolveRuleWeaklyDominatedCol as usize] = false;
            rules[kPresolveRuleDualFixing as usize] = false;
            rules[kPresolveRuleZeroCostSingleton as usize] = false;
        }
        if self.may_require_basis_postsolve_ {
            rules[kPresolveRuleSparsify as usize] = false;
        }
        if self.may_require_dual_postsolve_ || self.may_require_basis_postsolve_ {
            rules[kPresolveRuleDominatedCol as usize] = false;
        }
        if !rules[kPresolveRuleDominatedCol as usize] {
            rules[kPresolveRuleWeaklyDominatedCol as usize] = false;
        }
    }
    pub fn ok_setup_presolve_data_structures(&mut self) -> bool {
        let lp = self.input.model_mut();
        let (m, n) = (lp.num_row_ as usize, lp.num_col_ as usize);
        self.impl_col_lower.resize(n, -kHighsInf);
        self.impl_col_upper.resize(n, kHighsInf);
        self.col_lower_source.resize(n, -1);
        self.col_upper_source.resize(n, -1);
        self.col_impl_source_by_row.resize_with(m, Default::default);
        self.impl_row_dual_source_by_col.resize_with(n, Default::default);
        self.row_dual_lower.resize(m, -kHighsInf);
        self.row_dual_upper.resize(m, kHighsInf);
        self.impl_row_dual_lower.resize(m, -kHighsInf);
        self.impl_row_dual_upper.resize(m, kHighsInf);
        self.row_dual_upper_source.resize(m, -1);
        self.row_dual_lower_source.resize(m, -1);
        for i in 0..m {
            if lp.row_lower_[i] == -kHighsInf {
                self.row_dual_upper[i] = 0.;
            }
            if lp.row_upper_[i] == kHighsInf {
                self.row_dual_lower[i] = 0.;
            }
        }
        self.setup_errors();
        self.a_error.clear();
        if !self.ok_from_csc() {
            return false;
        }
        self.num_deleted_cols = 0;
        self.num_deleted_rows = 0;
        self.analysis_.reset_num_deleted();
        self.changed_row_flag.resize(m, true);
        self.changed_col_flag.resize(n, true);
        let opportunities = &mut self.lifting_opportunities.lock().unwrap().rows;
        if !crate::util::highs_memory_allocation::ok_reserve_map(opportunities, m as HighsInt) {
            return false;
        }
        self.single_equation_checked.resize(m, false);
        self.col_in_checked_equation.resize(n, false);
        self.row_deleted.resize(m, false);
        self.col_deleted.resize(n, false);
        true
    }

    /// The part of `okSetupPresolveDataStructures` that sets the sizes and
    /// errors of rows, costs and column bounds.
    fn setup_errors(&mut self) {
        let lp = self.model();
        let (m, n) = (lp.num_row_ as usize, lp.num_col_ as usize);
        let new_cost_errors: Vec<f64> =
            lp.col_cost_.iter().take(n).skip(self.cost_error.len()).map(|cost| K_COEFFICIENT_ERROR * cost.abs()).collect();
        // the initial sweep has set the values of the rows that it leaves
        self.row_magnitude.resize(m, 0.0);
        self.row_unit.resize(m, 1.0);
        self.row_shrinkage.resize(m, 1.0);
        self.cost_error.extend(new_cost_errors);
        self.col_lower_error.resize(n, 0.0);
        self.col_upper_error.resize(n, 0.0);
        self.col_lower_value_error.resize(n, 0.0);
        self.col_upper_value_error.resize(n, 0.0);
        // the initial sweep and the last presolve don't tell whether a side
        // that they changed was rounded
        self.row_rounded.resize(m, false);
        self.take_as_rounded(m);
        let Input::Mip(mip) = &self.input else { return };
        // one side of a row can be the other one minus or plus a range. it has
        // the rounding error of the larger side then, and a small coefficient
        // magnifies that in its column. integers have no such error, and a
        // sub-MIP can only lose a solution
        if !mip.solver.submip {
            for r in 0..m {
                let lp = self.model();
                let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
                if self.is_ranged_row(r)
                    && lower != upper
                    && (fractionality(lower, None) != 0.0 || fractionality(upper, None) != 0.0)
                {
                    self.record_side(r, lower);
                    self.record_side(r, upper);
                }
            }
        }
        // after a restart, the rows of the model come first and the cuts follow.
        // the model has fewer rows than before if the LP was refused
        let copy_previous = |previous: &[f64], values: &mut [f64]| {
            let size = previous.len().min(values.len());
            values[..size].copy_from_slice(&previous[..size]);
        };
        let data = self.input.solver().mipdata();
        copy_previous(&data.presolve_magnitude, &mut self.row_magnitude);
        copy_previous(&data.row_shrinkage, &mut self.row_shrinkage);
        copy_previous(&data.cost_error, &mut self.cost_error);
        copy_previous(&data.col_lower_error, &mut self.col_lower_error);
        copy_previous(&data.col_upper_error, &mut self.col_upper_error);
        copy_previous(&data.col_lower_value_error, &mut self.col_lower_value_error);
        copy_previous(&data.col_upper_value_error, &mut self.col_upper_value_error);
        let num_previous = data.presolve_magnitude.len();
        self.take_as_rounded(num_previous);
    }
    fn take_as_rounded(&mut self, num_row: usize) {
        for (rounded, &magnitude) in self.row_rounded.iter_mut().zip(&self.row_magnitude).take(num_row) {
            *rounded = magnitude != 0.0;
        }
    }

    /// `okFromCSC`: rebuilds the linked matrix and both activity sums from
    /// the model's matrix, keeping the implied bounds and their sources.
    pub(super) fn ok_from_csc(&mut self) -> bool {
        let lp = self.input.model_mut();
        let (m, n) = (lp.num_row_ as usize, lp.num_col_ as usize);
        self.implied_row_bounds.set_num_sums(0);
        self.implied_dual_row_bounds.set_num_sums(0);
        self.implied_row_bounds.set_num_sums(lp.num_row_);
        self.implied_dual_row_bounds.set_num_sums(lp.num_col_);
        self.rowroot = vec![-1; m];
        self.colhead = vec![-1; n];
        self.rowsize = vec![0; m];
        self.rowsize_integer = vec![0; m];
        self.rowsize_impl_int = vec![0; m];
        self.rowsize_singleton = vec![0; m];
        self.colsize = vec![0; n];
        let a = &lp.a_matrix_;
        self.a_value.clone_from(&a.value_);
        // to_csc leaves the error bounds in the order of the matrix that it
        // writes
        if self.a_error.len() != self.a_value.len() {
            self.a_error.clear();
            self.a_error.extend(self.a_value.iter().map(|val| K_COEFFICIENT_ERROR * val.abs()));
        }
        self.a_col.clear();
        self.a_row.clear();
        self.freeslots.clear();
        let nnz = self.a_value.len();
        if self.a_col.try_reserve(nnz).is_err() || self.a_row.try_reserve(nnz).is_err() {
            return false;
        }
        for i in 0..a.start_.len() - 1 {
            for p in a.start_[i]..a.start_[i + 1] {
                let j = a.index_[p as usize];
                let (r, c) = if a.is_rowwise() {
                    (i as HighsInt, j)
                } else {
                    (j, i as HighsInt)
                };
                self.a_col.push(c);
                self.a_row.push(r);
            }
        }
        self.a_next.resize(nnz, -1);
        self.a_prev.resize(nnz, -1);
        self.ar_left.resize(nnz, -1);
        self.ar_right.resize(nnz, -1);
        // matrixNonZeroChanged cannot be used here: after shrinkProblem,
        // implied bound source sets are non-empty and resets would destroy
        // preserved implied bounds
        for p in 0..nnz {
            self.link(p);
            self.implied_row_bounds
                .add(self.a_row[p], self.var_bounds(self.a_col[p]), self.a_value[p]);
            self.implied_dual_row_bounds
                .add(self.a_col[p], self.dual_bounds(self.a_row[p]), self.a_value[p]);
        }
        self.register_equations();
        true
    }

    /// Fills `equations` from the rows of the model.
    fn register_equations(&mut self) {
        let m = self.model().num_row_ as usize;
        self.equations.clear();
        self.equation_size.clear();
        self.equation_size.resize(m, -1);
        for r in 0..m {
            if self.is_equation_row(r as HighsInt) {
                self.insert_equation(r);
            }
        }
    }
    /// `eqiters[row] = equations.emplace(rowsize[row], row).first`
    pub(super) fn insert_equation(&mut self, r: usize) {
        self.equation_size[r] = self.rowsize[r];
        self.equations.insert((self.rowsize[r], r));
    }
    /// Takes the row out of the set of equations if it is there.
    pub(super) fn erase_equation(&mut self, r: usize) {
        if self.equation_size[r] != -1 {
            self.equations.remove(&(self.equation_size[r], r));
            self.equation_size[r] = -1;
        }
    }

    fn link(&mut self, p: usize) {
        let (r, c) = (self.a_row[p] as usize, self.a_col[p] as usize);
        let next = self.colhead[c];
        self.a_next[p] = next;
        self.a_prev[p] = -1;
        self.colhead[c] = p as HighsInt;
        if next != -1 {
            self.a_prev[next as usize] = p as HighsInt;
        }
        self.colsize[c] += 1;
        highs_splay_link(
            p as HighsInt,
            &mut self.rowroot[r],
            &mut self.ar_left,
            &mut self.ar_right,
            |i| self.a_col[i as usize],
        );
        self.rowsize[r] += 1;
        match self.model().integrality_[c] {
            HighsVarType::kInteger => self.rowsize_integer[r] += 1,
            HighsVarType::kImplicitInteger => self.rowsize_impl_int[r] += 1,
            _ => {}
        }
        if self.colsize[c] == 1 {
            self.rowsize_singleton[r] += 1;
        } else if self.colsize[c] == 2 {
            self.rowsize_singleton[self.a_row[next as usize] as usize] -= 1;
        }
    }

    pub(super) fn unlink(&mut self, p: usize) {
        let (r, c) = (self.a_row[p] as usize, self.a_col[p] as usize);
        let (next, prev) = (self.a_next[p], self.a_prev[p]);
        if next != -1 {
            self.a_prev[next as usize] = prev;
        }
        if prev != -1 {
            self.a_next[prev as usize] = next;
        } else {
            self.colhead[c] = next;
        }
        self.colsize[c] -= 1;
        if !self.col_deleted[c] {
            if self.colsize[c] == 1 {
                self.singleton_columns.push(c as HighsInt);
            } else {
                self.mark_changed_col(c);
            }
        }
        highs_splay_unlink(
            p as HighsInt,
            &mut self.rowroot[r],
            &mut self.ar_left,
            &mut self.ar_right,
            |i| self.a_col[i as usize],
        );
        self.rowsize[r] -= 1;
        match self.model().integrality_[c] {
            HighsVarType::kInteger => self.rowsize_integer[r] -= 1,
            HighsVarType::kImplicitInteger => self.rowsize_impl_int[r] -= 1,
            _ => {}
        }
        if self.colsize[c] == 0 {
            self.rowsize_singleton[r] -= 1;
        } else if self.colsize[c] == 1 {
            self.rowsize_singleton[self.a_row[self.colhead[c] as usize] as usize] += 1;
        }
        if !self.row_deleted[r] {
            if self.rowsize[r] == 1 {
                self.singleton_rows.push(r as HighsInt);
            } else {
                self.mark_changed_row(r);
            }
        }
        self.matrix_non_zero_changed(
            r as HighsInt,
            c as HighsInt,
            self.a_value[p],
            0.0,
            self.row_deleted[r],
            self.col_deleted[c],
        );
        self.a_value[p] = 0.0;
        self.freeslots.push(p);
    }

    pub(super) fn mark_changed_col(&mut self, c: usize) {
        if !self.changed_col_flag[c] {
            self.changed_col_indices.push(c as HighsInt);
            self.changed_col_flag[c] = true;
        }
        // Removing a lock can enable dual fixing in another equation even
        // when that equation's own coefficients did not change.
        if !std::mem::take(&mut self.col_in_checked_equation[c]) {
            return;
        }
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.single_equation_checked[nz.index() as usize] = false;
        }
    }

    pub(super) fn mark_changed_row(&mut self, r: usize) {
        if !self.changed_row_flag[r] {
            self.changed_row_indices.push(r as HighsInt);
            self.changed_row_flag[r] = true;
        }
        self.single_equation_checked[r] = false;
    }
    /// `addToMatrix(row, col, val, error)`
    pub(super) fn add_to_matrix(&mut self, row: HighsInt, col: HighsInt, val: f64, error: f64) {
        let (r, c) = (row as usize, col as usize);
        let pos = self.find_nonzero(r, col);
        self.mark_changed_row(r);
        self.mark_changed_col(c);
        if let Some(p) = pos {
            let sum = self.a_value[p] + val;
            let sum_error = error_of_sum(self.a_value[p], self.a_error[p], val, error);
            if self.is_cancelled_in_row(sum, Some(r), c, sum_error) {
                self.relax_row_for_term(r, c, sum, sum_error, false);
            }
            self.set_nonzero(p, sum, sum_error);
        } else {
            // the product of two small coefficients can be negligible as well.
            // an LP keeps it as before, unless it is zero. a stored coefficient
            // is never zero: zero marks a free position, and the sizes of rows
            // and columns count the others
            if val == 0.0 || (self.input.is_mip() && self.is_cancelled_in_row(val, Some(r), c, error)) {
                self.relax_row_for_term(r, c, val, error, false);
                return;
            }
            let p = if let Some(p) = self.freeslots.pop() {
                self.a_row[p] = row;
                self.a_col[p] = col;
                self.a_value[p] = val;
                self.a_error[p] = error;
                p
            } else {
                let p = self.a_value.len();
                self.a_row.push(row);
                self.a_col.push(col);
                self.a_value.push(val);
                self.a_error.push(error);
                self.a_next.push(-1);
                self.a_prev.push(-1);
                self.ar_left.push(-1);
                self.ar_right.push(-1);
                p
            };
            self.link(p);
            self.matrix_non_zero_changed(row, col, 0.0, val, false, false);
        }
    }
    /// The errors of the coefficients are those of stored values if `errors` is
    /// `None`.
    pub fn add_row_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: f64,
        upper: f64,
        indices: &[HighsInt],
        values: &[f64],
        errors: Option<&[f64]>,
    ) -> bool {
        let errors: Vec<_> = errors.map(<[f64]>::to_vec).into_iter().collect();
        self.add_rows_to_matrix(stack, &[lower], &[upper], &[indices.to_vec()], &[values.to_vec()], &errors)
    }
    pub fn add_rows_to_matrix(
        &mut self,
        stack: &mut HighsPostsolveStack,
        lower: &[f64],
        upper: &[f64],
        indices: &[Vec<HighsInt>],
        values: &[Vec<f64>],
        errors: &[Vec<f64>],
    ) -> bool {
        if indices.is_empty() {
            return true;
        }
        let lp = self.input.model_mut();
        let old = lp.num_row_;
        let count = indices.len() as HighsInt;
        lp.num_row_ += count;
        lp.a_matrix_.num_row_ += count;
        stack.append_rows_to_model(count);
        lp.row_lower_.extend_from_slice(lower);
        lp.row_upper_.extend_from_slice(upper);
        let m = lp.num_row_ as usize;
        self.row_magnitude.resize(m, 0.0);
        self.row_rounded.resize(m, false);
        self.row_unit.resize(m, 1.0);
        self.row_shrinkage.resize(m, 1.0);
        self.rowsize.resize(m, 0);
        self.rowsize_integer.resize(m, 0);
        self.rowsize_impl_int.resize(m, 0);
        self.rowsize_singleton.resize(m, 0);
        self.equation_size.resize(m, -1);
        self.single_equation_checked.resize(m, false);
        self.row_dual_lower.resize(m, -kHighsInf);
        self.row_dual_upper.resize(m, kHighsInf);
        for i in old as usize..m {
            if lp.row_lower_[i] == -kHighsInf {
                self.row_dual_upper[i] = 0.;
            }
            if lp.row_upper_[i] == kHighsInf {
                self.row_dual_lower[i] = 0.;
            }
        }
        self.impl_row_dual_lower.resize(m, -kHighsInf);
        self.impl_row_dual_upper.resize(m, kHighsInf);
        self.row_dual_lower_source.resize(m, -1);
        self.row_dual_upper_source.resize(m, -1);
        self.col_impl_source_by_row.resize_with(m, Default::default);
        self.rowroot.resize(m, -1);
        self.changed_row_flag.resize(m, false);
        self.row_deleted.resize(m, false);
        lp.row_names_.resize(m, String::new());
        self.implied_row_bounds.set_num_sums(lp.num_row_);
        let (cols, rows) = (lp.num_col_, lp.num_row_);
        if self.input.is_mip() {
            self.input.solver_mut()
                .mipdata_mut()
                .implications
                .resize(cols, rows);
        }
        for (i, cols) in indices.iter().enumerate() {
            let row = old + i as HighsInt;
            for (j, (&col, &val)) in cols.iter().zip(&values[i]).enumerate() {
                let error = errors.get(i).map_or(K_COEFFICIENT_ERROR * val.abs(), |errors| errors[j]);
                self.add_to_matrix(row, col, val, error);
            }
            if self.rowsize[row as usize] == 1 {
                self.singleton_rows.push(row);
            }
            if self.is_equation_row(row) {
                self.insert_equation(row as usize);
            }
        }
        true
    }
    pub fn shrink_problem(&mut self, stack: &mut HighsPostsolveStack) {
        // hasPresolveDataStructures
        if self.col_deleted.is_empty() {
            return;
        }
        let mip = self.input.is_mip();
        let lp = self.input.model_mut();
        let mut cols = vec![-1; lp.num_col_ as usize];
        let mut rows = vec![-1; lp.num_row_ as usize];
        lp.num_col_ = 0;
        lp.num_row_ = 0;
        for (i, index) in cols.iter_mut().enumerate() {
            if self.col_deleted[i] {
                continue;
            }
            *index = lp.num_col_;
            lp.num_col_ += 1;
            let j = *index as usize;
            if j < i {
                lp.col_cost_[j] = lp.col_cost_[i];
                lp.col_lower_[j] = lp.col_lower_[i];
                lp.col_upper_[j] = lp.col_upper_[i];
                lp.integrality_[j] = lp.integrality_[i];
                self.cost_error[j] = self.cost_error[i];
                self.col_lower_error[j] = self.col_lower_error[i];
                self.col_upper_error[j] = self.col_upper_error[i];
                self.col_lower_value_error[j] = self.col_lower_value_error[i];
                self.col_upper_value_error[j] = self.col_upper_value_error[i];
                self.col_in_checked_equation[j] = self.col_in_checked_equation[i];
                self.colsize[j] = self.colsize[i];
                self.colhead[j] = self.colhead[i];
                self.impl_col_lower[j] = self.impl_col_lower[i];
                self.impl_col_upper[j] = self.impl_col_upper[i];
                self.col_lower_source[j] = self.col_lower_source[i];
                self.col_upper_source[j] = self.col_upper_source[i];
                self.impl_row_dual_source_by_col[j] = std::mem::take(&mut self.impl_row_dual_source_by_col[i]);
                self.changed_col_flag[j] = self.changed_col_flag[i];
                if !lp.col_names_.is_empty() {
                    lp.col_names_.swap(i, j);
                }
                if mip {
                    self.num_probes[j] = self.num_probes[i];
                }
            }
        }
        if lp.fme_obj_col_ >= 0 {
            lp.fme_obj_col_ = cols[lp.fme_obj_col_ as usize];
        }
        let n = lp.num_col_ as usize;
        lp.col_cost_.truncate(n);
        lp.col_lower_.truncate(n);
        lp.col_upper_.truncate(n);
        lp.integrality_.truncate(n);
        lp.col_names_.truncate(n);
        self.cost_error.truncate(n);
        self.col_lower_error.truncate(n);
        self.col_upper_error.truncate(n);
        self.col_lower_value_error.truncate(n);
        self.col_upper_value_error.truncate(n);
        self.col_in_checked_equation.truncate(n);
        self.colsize.truncate(n);
        self.colhead.truncate(n);
        self.impl_col_lower.truncate(n);
        self.impl_col_upper.truncate(n);
        self.col_lower_source.truncate(n);
        self.col_upper_source.truncate(n);
        self.impl_row_dual_source_by_col.truncate(n);
        self.changed_col_flag.truncate(n);
        self.num_probes.truncate(n);
        for (i, index) in rows.iter_mut().enumerate() {
            if self.row_deleted[i] {
                continue;
            }
            *index = lp.num_row_;
            lp.num_row_ += 1;
            let j = *index as usize;
            if j < i {
                lp.row_lower_[j] = lp.row_lower_[i];
                lp.row_upper_[j] = lp.row_upper_[i];
                self.row_magnitude[j] = self.row_magnitude[i];
                self.row_rounded[j] = self.row_rounded[i];
                self.row_unit[j] = self.row_unit[i];
                self.row_shrinkage[j] = self.row_shrinkage[i];
                self.rowsize[j] = self.rowsize[i];
                self.rowsize_integer[j] = self.rowsize_integer[i];
                self.rowsize_impl_int[j] = self.rowsize_impl_int[i];
                self.rowsize_singleton[j] = self.rowsize_singleton[i];
                self.rowroot[j] = self.rowroot[i];
                self.row_dual_lower[j] = self.row_dual_lower[i];
                self.row_dual_upper[j] = self.row_dual_upper[i];
                self.impl_row_dual_lower[j] = self.impl_row_dual_lower[i];
                self.impl_row_dual_upper[j] = self.impl_row_dual_upper[i];
                self.row_dual_lower_source[j] = self.row_dual_lower_source[i];
                self.row_dual_upper_source[j] = self.row_dual_upper_source[i];
                self.col_impl_source_by_row[j] = std::mem::take(&mut self.col_impl_source_by_row[i]);
                self.changed_row_flag[j] = self.changed_row_flag[i];
                self.single_equation_checked[j] = self.single_equation_checked[i];
                if !lp.row_names_.is_empty() {
                    lp.row_names_.swap(i, j);
                }
            }
        }
        let m = lp.num_row_ as usize;
        lp.row_lower_.truncate(m);
        lp.row_upper_.truncate(m);
        lp.row_names_.truncate(m);
        self.row_magnitude.truncate(m);
        self.row_rounded.truncate(m);
        self.row_unit.truncate(m);
        self.row_shrinkage.truncate(m);
        self.rowsize.truncate(m);
        self.rowsize_integer.truncate(m);
        self.rowsize_impl_int.truncate(m);
        self.rowsize_singleton.truncate(m);
        self.rowroot.truncate(m);
        self.row_dual_lower.truncate(m);
        self.row_dual_upper.truncate(m);
        self.impl_row_dual_lower.truncate(m);
        self.impl_row_dual_upper.truncate(m);
        self.row_dual_lower_source.truncate(m);
        self.row_dual_upper_source.truncate(m);
        self.col_impl_source_by_row.truncate(m);
        self.changed_row_flag.truncate(m);
        self.single_equation_checked.truncate(m);
        for i in 0..n {
            if self.col_lower_source[i] != -1 {
                self.col_lower_source[i] = rows[self.col_lower_source[i] as usize];
            }
            if self.col_upper_source[i] != -1 {
                self.col_upper_source[i] = rows[self.col_upper_source[i] as usize];
            }
        }
        for i in 0..m {
            if self.row_dual_lower_source[i] != -1 {
                self.row_dual_lower_source[i] = cols[self.row_dual_lower_source[i] as usize];
            }
            if self.row_dual_upper_source[i] != -1 {
                self.row_dual_upper_source[i] = cols[self.row_dual_upper_source[i] as usize];
            }
        }
        for set in &mut self.impl_row_dual_source_by_col {
            *set = set.iter().filter(|&&r| rows[r] != -1).map(|&r| rows[r] as usize).collect();
        }
        for set in &mut self.col_impl_source_by_row {
            *set = set.iter().filter(|&&c| cols[c] != -1).map(|&c| cols[c] as usize).collect();
        }
        self.implied_row_bounds.shrink(&rows, lp.num_row_);
        self.implied_dual_row_bounds.shrink(&cols, lp.num_col_);
        for (queue, map) in [
            (&mut self.singleton_columns, &cols),
            (&mut self.changed_col_indices, &cols),
            (&mut self.singleton_rows, &rows),
            (&mut self.changed_row_indices, &rows),
        ] {
            queue.retain_mut(|index| {
                *index = map[*index as usize];
                *index != -1
            });
        }
        for pair in &mut self.substitution_opportunities {
            // skip deleted elements
            if pair.0 == -1 {
                continue;
            }
            pair.0 = rows[pair.0 as usize];
            pair.1 = cols[pair.1 as usize];
        }
        self.substitution_opportunities.retain(|p| p.0 != -1 && p.1 != -1);
        self.register_equations();
        self.row_deleted = vec![false; m];
        self.col_deleted = vec![false; n];
        self.num_deleted_rows = 0;
        self.num_deleted_cols = 0;
        stack.compress_index_maps(&rows, &cols);
        for p in 0..self.a_value.len() {
            if self.a_value[p] == 0.0 {
                continue;
            }
            self.a_col[p] = cols[self.a_col[p] as usize];
            self.a_row[p] = rows[self.a_row[p] as usize];
        }
        if self.input.is_mip() {
            self.rebuild_mip_data(stack, &cols, &rows);
            self.input.solver_mut().mipdata_mut().debug_solution.shrink(&cols);
        }
        self.input.model_mut().set_matrix_dimensions();
        self.analysis_.reset_num_deleted();
    }

    /// `rebuildMipData`: set up the data of the MIP solver for the model again,
    /// after its rows and columns have been renumbered
    pub(super) fn rebuild_mip_data(
        &mut self,
        stack: &HighsPostsolveStack,
        new_col_index: &[HighsInt],
        new_row_index: &[HighsInt],
    ) {
        use crate::mip::{
            highs_conflict_pool::HighsConflictPool, highs_cut_pool::HighsCutPool, highs_domain::HighsDomain,
            highs_objective_function::HighsObjectiveFunction,
        };
        let num_col = self.model().num_col_;
        let options = self.options;
        let mip = self.input.solver_mut();
        mip.mipdata_mut().row_matrix_set = false;
        mip.mipdata_mut().progress.objective_function = HighsObjectiveFunction::new(mip.solver);
        mip.mipdata_mut().domains[0] = HighsDomain::new(mip.solver);
        let data = mip.mipdata_mut();
        data.cliquetable.rebuild(num_col, stack, &data.domains[0], new_col_index, new_row_index);
        self.presolve_clique_table.rebuild(&data.cliquetable);
        data.implications.rebuild(&data.domains[0], stack, new_col_index, new_row_index);
        *data.cutpools[0] = HighsCutPool::new(num_col, options.mip_pool_age_limit, options.mip_pool_soft_limit, 0);
        data.cutpools[0].warm_install = options.mip_warm_install;
        *data.conflictpools[0] = HighsConflictPool::new(5 * options.mip_pool_age_limit, options.mip_pool_soft_limit);
    }

    pub(super) fn to_csc(&mut self) {
        let a = &mut self.input.model_mut().a_matrix_;
        a.format_ = MatrixFormat::kColwise;
        a.start_.clear();
        a.start_.push(0);
        let mut nnz = 0;
        for &size in &self.colsize {
            nnz += size;
            a.start_.push(nnz);
        }
        a.value_.resize(nnz as usize, 0.0);
        a.index_.resize(nnz as usize, 0);
        let mut error = vec![0.0; nnz as usize];
        for p in 0..self.a_value.len() {
            if self.a_value[p] == 0.0 {
                continue;
            }
            let c = self.a_col[p] as usize;
            let i = (a.start_[c + 1] - self.colsize[c]) as usize;
            self.colsize[c] -= 1;
            a.index_[i] = self.a_row[p];
            a.value_[i] = self.a_value[p];
            error[i] = self.a_error[p];
        }
        self.a_error = error;
    }

    pub(super) fn column_cursor(&self, c: usize) -> ListCursor {
        ListCursor::new(self.colhead[c])
    }
    pub(super) fn next_column_entry(&self, cursor: &mut ListCursor) -> Option<HighsSliceNonzero> {
        let p = cursor.next(&self.a_next)?;
        Some(HighsSliceNonzero { index_: self.a_row[p], value_: self.a_value[p] })
    }
    pub(super) fn get_column_vector(&self, c: usize) -> HighsTripletListSlice<'_> {
        HighsTripletListSlice::new(&self.a_row, &self.a_value, &self.a_next, self.colhead[c])
    }
    pub(super) fn get_row_vector(&self, r: usize) -> HighsTripletTreeSlicePreOrder<'_> {
        HighsTripletTreeSlicePreOrder::new(
            &self.a_col,
            &self.a_value,
            &self.ar_left,
            &self.ar_right,
            self.rowroot[r],
        )
    }
    pub(super) fn get_row_positions(&self, r: usize) -> Vec<usize> {
        let mut it = HighsTripletTreeSliceInOrder::new(
            &self.a_col,
            &self.a_value,
            &self.ar_left,
            &self.ar_right,
            self.rowroot[r],
        );
        let mut positions = Vec::with_capacity(self.rowsize[r] as usize);
        while it.next().is_some() {
            positions.push(it.position() as usize);
        }
        positions
    }
    /// `reinsertEquation(row)`
    pub(super) fn reinsert_equation(&mut self, r: usize) {
        // check if this is an equation row and it now has a different size
        if self.equation_size[r] != -1 && self.equation_size[r] != self.rowsize[r] {
            self.erase_equation(r);
            self.insert_equation(r);
        }
    }
    /// `markRowDeleted`
    pub(super) fn mark_row_deleted(&mut self, r: usize) {
        // remove the row from the set of equations. its sides may be undefined,
        // as a term beyond the largest double leaves them, and then they aren't
        // equal
        self.erase_equation(r);
        // prevents row from being added to change vector
        self.changed_row_flag[r] = true;
        self.row_deleted[r] = true;
        self.num_deleted_rows += 1;
        self.single_equation_checked[r] = false;
    }
    pub(super) fn remove_row(&mut self, r: usize) {
        self.mark_row_deleted(r);
        for p in self.get_row_positions(r) {
            self.unlink(p);
        }
    }
    /// The bounds of the row dual `row` as a term of the column sums of
    /// `impliedDualRowBounds`.
    pub(super) fn dual_bounds(&self, row: HighsInt) -> VarBounds {
        let r = row as usize;
        VarBounds {
            lower: self.row_dual_lower[r],
            upper: self.row_dual_upper[r],
            implied_lower: self.impl_row_dual_lower[r],
            implied_upper: self.impl_row_dual_upper[r],
            lower_source: self.row_dual_lower_source[r],
            upper_source: self.row_dual_upper_source[r],
        }
    }

    /// How far an implied bound may miss the bound of a column that it implies:
    /// only rounding errors. once the bound is dropped, the column can violate it
    /// by the difference, and a row with a large coefficient multiplies that
    fn implied_bound_tolerance(&self, bound: f64) -> f64 {
        std_min(self.primal_feastol, kHighsTiny * std_max(1.0, bound.abs()))
    }

    /// `isLowerImplied(col, implLower)`.
    pub(super) fn is_lower_implied_by(&self, col: HighsInt, impl_lower: f64) -> bool {
        let lower = self.model().col_lower_[col as usize];
        lower == -kHighsInf || impl_lower >= lower - self.implied_bound_tolerance(lower)
    }

    /// `isUpperImplied(col, implUpper)`.
    pub(super) fn is_upper_implied_by(&self, col: HighsInt, impl_upper: f64) -> bool {
        let upper = self.model().col_upper_[col as usize];
        upper == kHighsInf || impl_upper <= upper + self.implied_bound_tolerance(upper)
    }

    /// `isLowerStrictlyImplied(col, tolerance)`.
    pub(super) fn is_lower_strictly_implied(&self, col: HighsInt, tolerance: f64) -> bool {
        let c = col as usize;
        let lower = self.model().col_lower_[c];
        lower == -kHighsInf || self.impl_col_lower[c] > lower + tolerance
    }

    /// `isUpperStrictlyImplied(col, tolerance)`.
    pub(super) fn is_upper_strictly_implied(&self, col: HighsInt, tolerance: f64) -> bool {
        let c = col as usize;
        let upper = self.model().col_upper_[c];
        upper == kHighsInf || self.impl_col_upper[c] < upper - tolerance
    }

    /// `isStrictlyImpliedForDual(col, isLowerBound)`.
    fn is_strictly_implied_for_dual(&self, col: HighsInt, is_lower_bound: bool) -> bool {
        let c = col as usize;
        // for singleton columns, a bound that is implied up to rounding errors
        // suffices
        let implied_margin = if self.colsize[c] != 1 {
            self.primal_feastol
        } else {
            let lp = self.model();
            -self.implied_bound_tolerance(if is_lower_bound { lp.col_lower_[c] } else { lp.col_upper_[c] })
        };
        if is_lower_bound {
            self.is_lower_strictly_implied(col, implied_margin)
        } else {
            self.is_upper_strictly_implied(col, implied_margin)
        }
    }

    /// `isImpliedFree(col)`.
    pub(super) fn is_implied_free(&self, col: HighsInt) -> bool {
        self.is_lower_implied(col) && self.is_upper_implied(col)
    }

    /// `isEquation(row)`.
    pub(super) fn is_equation_row(&self, row: HighsInt) -> bool {
        let lp = self.model();
        lp.row_lower_[row as usize] == lp.row_upper_[row as usize]
    }

    /// `isDualImpliedFree(row)`.
    pub(super) fn is_dual_implied_free(&self, row: HighsInt) -> bool {
        self.is_equation_row(row) || self.is_dual_implied_leq(row) || self.is_dual_implied_geq(row)
    }

    /// `isDualImpliedLeq(row)`.
    pub(super) fn is_dual_implied_leq(&self, row: HighsInt) -> bool {
        self.is_dual_implied_leq_by(row, self.impl_row_dual_upper[row as usize])
    }

    /// `isDualImpliedLeq(row, implUpper)`.
    fn is_dual_implied_leq_by(&self, row: HighsInt, impl_upper: f64) -> bool {
        self.model().row_upper_[row as usize] != kHighsInf && impl_upper <= self.row_dual_sign_tolerance()
    }

    /// `isDualImpliedGeq(row)`.
    fn is_dual_implied_geq(&self, row: HighsInt) -> bool {
        self.is_dual_implied_geq_by(row, self.impl_row_dual_lower[row as usize])
    }

    /// `isDualImpliedGeq(row, implLower)`.
    fn is_dual_implied_geq_by(&self, row: HighsInt, impl_lower: f64) -> bool {
        self.model().row_lower_[row as usize] != -kHighsInf && impl_lower >= -self.row_dual_sign_tolerance()
    }

    /// `dualImpliedFreeGetRhsAndRowType(row, rhs, rowType,
    /// relaxRowDualBounds)`: returns `(rhs, rowType)`.
    pub(super) fn dual_implied_free_get_rhs_and_row_type(
        &mut self,
        row: HighsInt,
        relax_row_dual_bounds: bool,
    ) -> (f64, RowType) {
        debug_assert!(self.is_dual_implied_free(row));
        let r = row as usize;
        if self.is_equation_row(row) {
            (self.model().row_upper_[r], RowType::kEq)
        } else if self.is_dual_implied_leq(row) {
            let rhs = self.model().row_upper_[r];
            if relax_row_dual_bounds {
                self.change_row_dual_upper(row, kHighsInf);
            }
            (rhs, RowType::kLeq)
        } else {
            let rhs = self.model().row_lower_[r];
            if relax_row_dual_bounds {
                self.change_row_dual_lower(row, -kHighsInf);
            }
            (rhs, RowType::kGeq)
        }
    }

    /// `isImpliedEquationAtLower(row)`.
    pub(super) fn is_implied_equation_at_lower(&self, row: HighsInt) -> bool {
        self.is_implied_equation_at_lower_by(row, self.impl_row_dual_lower[row as usize])
    }

    /// `isImpliedEquationAtLower(row, implDualLower)`.
    fn is_implied_equation_at_lower_by(&self, row: HighsInt, impl_dual_lower: f64) -> bool {
        self.model().row_lower_[row as usize] != -kHighsInf && impl_dual_lower > self.options.dual_feasibility_tolerance
    }

    /// `isImpliedEquationAtUpper(row)`.
    pub(super) fn is_implied_equation_at_upper(&self, row: HighsInt) -> bool {
        self.is_implied_equation_at_upper_by(row, self.impl_row_dual_upper[row as usize])
    }

    /// `isImpliedEquationAtUpper(row, implDualUpper)`.
    fn is_implied_equation_at_upper_by(&self, row: HighsInt, impl_dual_upper: f64) -> bool {
        self.model().row_upper_[row as usize] != kHighsInf && impl_dual_upper < -self.options.dual_feasibility_tolerance
    }

    /// `checkUpdateRowDualImpliedBounds(col, dualRowLower, dualRowUpper)`:
    /// returns the result and `(dualRowLower, dualRowUpper)`.
    fn check_update_row_dual_implied_bounds(&self, col: HighsInt) -> (bool, f64, f64) {
        let cost = self.model().col_cost_[col as usize];
        let my_dual_row_lower = if self.is_strictly_implied_for_dual(col, true) { cost } else { -kHighsInf };
        let my_dual_row_upper = if self.is_strictly_implied_for_dual(col, false) { cost } else { kHighsInf };
        let ok = (my_dual_row_lower != -kHighsInf && self.implied_dual_row_bounds.get_num_inf_sum_upper_orig(col) <= 1)
            || (my_dual_row_upper != kHighsInf && self.implied_dual_row_bounds.get_num_inf_sum_lower_orig(col) <= 1);
        (ok, my_dual_row_lower, my_dual_row_upper)
    }

    /// `updateRowDualImpliedBounds(row, col, val)`.
    pub(super) fn update_row_dual_implied_bounds_nz(&mut self, row: HighsInt, col: HighsInt, val: f64) {
        let (ok, dual_row_lower, dual_row_upper) = self.check_update_row_dual_implied_bounds(col);
        if !ok {
            return;
        }
        let threshold = 1000. * self.options.dual_feasibility_tolerance;

        // checks whether the column gives the row dual an upper (direction = 1)
        // or lower (direction = -1) bound by relaxing a finite bound that is
        // implied
        let is_relaxed = |h: &Self, col: HighsInt, val: f64, direction: f64| {
            let lp = h.model();
            if direction * val > 0. {
                lp.col_upper_[col as usize] != kHighsInf
            } else {
                lp.col_lower_[col as usize] != -kHighsInf
            }
        };
        // two bounds on the row dual that cross prove that the problem has no
        // optimal solution, and must be kept for that. the exception is when both
        // come from relaxing a finite column bound: if the opposite bound makes
        // the row an implied equation, the bound of this column may be implied
        // only by that equation. relaxing it as well would then make the problem
        // unbounded, i.e. the two bounds on the row dual do not hold together
        let both_relaxed = |h: &Self, opposite_source: HighsInt, direction: f64| {
            if opposite_source == -1 || !is_relaxed(h, col, val, direction) {
                return false;
            }
            // do not use find_nonzero, since it would splay the row
            for nz in h.get_column_vector(opposite_source as usize) {
                if nz.index() == row {
                    return is_relaxed(h, opposite_source, nz.value(), -direction);
                }
            }
            false
        };
        let r = row as usize;
        let check_implied_bound =
            |h: &mut Self, dual_row_bnd: f64, residual_act: f64, direction: f64| {
                if direction * residual_act <= -kHighsInf {
                    return;
                }
                let implied_bound = ((HighsCDouble::from(dual_row_bnd) - residual_act) / val).to_f64();
                if implied_bound.abs() * kHighsTiny > h.options.dual_feasibility_tolerance {
                    return;
                }
                if direction * val > 0. {
                    // only tighten bound if it is tighter by a wide enough margin
                    if implied_bound < h.impl_row_dual_upper[r] - threshold
                        && (implied_bound >= h.impl_row_dual_lower[r]
                            || !both_relaxed(h, h.row_dual_lower_source[r], 1.))
                    {
                        h.change_impl_row_dual_upper(row, implied_bound, col);
                    }
                } else if implied_bound > h.impl_row_dual_lower[r] + threshold
                    && (implied_bound <= h.impl_row_dual_upper[r]
                        || !both_relaxed(h, h.row_dual_upper_source[r], -1.))
                {
                    h.change_impl_row_dual_lower(row, implied_bound, col);
                }
            };
        if dual_row_upper != kHighsInf {
            let residual =
                self.implied_dual_row_bounds
                    .get_residual_sum_lower_orig(col, self.dual_bounds(row), val, None, 0., 0.);
            check_implied_bound(self, dual_row_upper, residual, 1.);
        }
        if dual_row_lower != -kHighsInf {
            let residual =
                self.implied_dual_row_bounds
                    .get_residual_sum_upper_orig(col, self.dual_bounds(row), val, None, 0., 0.);
            check_implied_bound(self, dual_row_lower, residual, -1.);
        }
    }

    /// `updateRowDualImpliedBounds(col)`.
    pub(super) fn update_row_dual_implied_bounds(&mut self, col: HighsInt) {
        if !self.check_update_row_dual_implied_bounds(col).0 {
            return;
        }
        let mut cursor = self.column_cursor(col as usize);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.update_row_dual_implied_bounds_nz(nz.index(), col, nz.value());
        }
    }

    /// `checkUpdateColImpliedBounds(row, rowLower, rowUpper)`: returns the
    /// result and `(rowLower, rowUpper)`.
    fn check_update_col_implied_bounds(&self, row: HighsInt) -> (bool, f64, f64) {
        let r = row as usize;
        let lp = self.model();
        let my_row_lower = if self.is_implied_equation_at_upper(row) { lp.row_upper_[r] } else { lp.row_lower_[r] };
        let my_row_upper = if self.is_implied_equation_at_lower(row) { lp.row_lower_[r] } else { lp.row_upper_[r] };
        let ok = (my_row_lower != -kHighsInf && self.implied_row_bounds.get_num_inf_sum_upper_orig(row) <= 1)
            || (my_row_upper != kHighsInf && self.implied_row_bounds.get_num_inf_sum_lower_orig(row) <= 1);
        (ok, my_row_lower, my_row_upper)
    }

    /// `updateColImpliedBounds(row, col, val, errors)`: errors are those of the
    /// row, or not known yet.
    pub(super) fn update_col_implied_bounds_nz(
        &mut self,
        stack: &HighsPostsolveStack,
        row: HighsInt,
        col: HighsInt,
        val: f64,
        errors: &mut TermErrors,
    ) -> Result {
        let (r, c) = (row as usize, col as usize);
        let mip = self.input.is_mip();
        // in a MIP, a row says nothing about an integer column if no value of the
        // column changes the activity by more than the tolerance. take the range
        // of a fixed column as 1: with a larger coefficient, its bounds can show
        // that the row misses its side by the tolerance
        let lp = self.model();
        let is_continuous = lp.integrality_[c] == HighsVarType::kContinuous;
        if mip
            && !is_continuous
            && val.abs() * std_max(1.0, lp.col_upper_[c] - lp.col_lower_[c]) <= self.primal_feastol
        {
            return Result::kOk;
        }
        let (ok, row_lower, row_upper) = self.check_update_col_implied_bounds(row);
        if !ok {
            return Result::kOk;
        }
        let feastol = self.primal_feastol;
        let threshold = 1000. * feastol;
        // do not use the implied bound if this a not a model row, since the row
        // can be removed and should not be used, e.g., to identify a column as
        // implied free
        let use_impl_bound = !mip || !stack.is_cut_row(row);
        let mut check_implied_bound = |h: &mut Self, row_bnd: f64, residual_act: f64, direction: f64| -> Result {
            if direction * residual_act <= -kHighsInf {
                return Result::kOk;
            }
            let exact_bound = ((HighsCDouble::from(row_bnd) - residual_act) / val).to_f64();
            if exact_bound.abs() * kHighsTiny > feastol {
                return Result::kOk;
            }
            let is_upper = direction * val > 0.;
            let tighter = if is_upper {
                exact_bound < h.impl_col_upper[c] - threshold
            } else {
                exact_bound > h.impl_col_lower[c] + threshold
            };
            // the implied bound with room for an error of the row
            let compute_bound = |h: &Self, mut error: f64, error_of_bounds: bool| {
                // a small coefficient magnifies the rounding errors of the row
                // side and the activity. they must not move the bound of an
                // integer column past an integer, or that of any column past a
                // feasible value
                error /= val.abs();
                let mut bound = exact_bound;
                // the implied bound of a continuous column can be used in rows
                // that magnify an error of any size. sides that presolve has
                // changed without a rounding, or not at all, are exact but for
                // the rounding of their decimals, so there only a large
                // coefficient in the column counts. skip the search for it if the
                // bound is of no use
                if error > feastol
                    || (mip
                        && is_continuous
                        && (h.row_rounded[r]
                            || error_of_bounds
                            || (tighter && error * h.get_max_abs_col_val(c) > feastol)))
                {
                    bound += if is_upper { error } else { -error };
                }
                // do not keep a bound of an integer column that misses an integer
                // by less than the tolerance: another row may multiply what is
                // missing by a large coefficient
                if mip && !is_continuous {
                    bound = if is_upper {
                        std_max(bound, (bound + feastol).quick_floor())
                    } else {
                        std_min(bound, (bound - feastol).quick_ceil())
                    };
                }
                bound
            };
            // only tighten bound if it is tighter by a wide enough margin
            let update_impl_bound = |h: &Self, bound: f64| {
                use_impl_bound
                    && if is_upper {
                        bound < h.impl_col_upper[c] - threshold
                    } else {
                        bound > h.impl_col_lower[c] + threshold
                    }
            };
            // when solving a MIP, keep (1) tighter bounds on integer variables or
            // (2) implied bound (as column bound)
            let update_col_bound = |h: &Self, bound: f64| {
                let lp = h.model();
                let is_tighter = |margin: f64| {
                    if is_upper { bound < lp.col_upper_[c] - margin } else { bound > lp.col_lower_[c] + margin }
                };
                mip && ((!is_continuous && is_tighter(feastol)) || (!use_impl_bound && is_tighter(threshold)))
            };

            let error = kHighsTiny
                * std_max(std_max(std_max(1.0, row_bnd.abs()), residual_act.abs()), h.row_magnitude[r]);
            let mut implied_bound = compute_bound(h, error, false);
            if !update_impl_bound(h, implied_bound) && !update_col_bound(h, implied_bound) {
                return Result::kOk;
            }

            // most bounds are not tighter, so look at the terms of the row only
            // now
            if errors.coefficients < 0.0 {
                *errors = h.term_errors(r);
            }
            let row_term_error = errors.without(col);
            let error_of_bounds = errors.bounds_without(col) > 0.0;
            if row_term_error > error || error_of_bounds {
                implied_bound = compute_bound(
                    h,
                    std_max(error, row_term_error),
                    error_of_bounds || h.row_magnitude[r] != 0.0,
                );
            }
            // the bound has no room for an error that is small
            let bound_error =
                if implied_bound == exact_bound { std_max(error, row_term_error) / val.abs() } else { 0.0 };

            let new_col_bound = update_col_bound(h, implied_bound);
            if update_impl_bound(h, implied_bound) {
                if is_upper {
                    h.change_impl_col_upper(col, implied_bound, row);
                } else {
                    h.change_impl_col_lower(col, implied_bound, row);
                }
            }
            if new_col_bound {
                checked!(h.change_col_bound_with_error(c, implied_bound, !is_upper, bound_error));
            }
            Result::kOk
        };
        if row_upper != kHighsInf {
            let residual =
                self.implied_row_bounds
                    .get_residual_sum_lower_orig(row, self.var_bounds(col), val, None, 0., 0.);
            checked!(check_implied_bound(self, row_upper, residual, 1.));
        }
        if row_lower != -kHighsInf {
            let residual =
                self.implied_row_bounds
                    .get_residual_sum_upper_orig(row, self.var_bounds(col), val, None, 0., 0.);
            checked!(check_implied_bound(self, row_lower, residual, -1.));
        }
        Result::kOk
    }

    /// `updateColImpliedBounds(row)`.
    pub(super) fn update_col_implied_bounds(&mut self, stack: &HighsPostsolveStack, row: HighsInt) -> Result {
        if !self.check_update_col_implied_bounds(row).0 {
            return Result::kOk;
        }
        let mut errors = TermErrors::default();
        let mut cursor = PreOrderCursor::new(self.rowroot[row as usize]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            checked!(self.update_col_implied_bounds_nz(stack, row, self.a_col[p], self.a_value[p], &mut errors));
        }
        Result::kOk
    }

    /// `resetColImpliedBounds(col, row)`.
    pub(super) fn reset_col_implied_bounds(&mut self, c: usize, r: HighsInt) {
        if !self.col_deleted[c] {
            let col = c as HighsInt;
            if self.col_lower_source[c] != -1 && (r == -1 || self.col_lower_source[c] == r) {
                self.change_impl_col_lower(col, -kHighsInf, -1);
            }
            if self.col_upper_source[c] != -1 && (r == -1 || self.col_upper_source[c] == r) {
                self.change_impl_col_upper(col, kHighsInf, -1);
            }
        } else if r != -1 && !self.row_deleted[r as usize] {
            self.col_impl_source_by_row[r as usize].remove(&c);
        }
    }

    /// `resetRowDualImpliedBounds(row, col)`.
    pub(super) fn reset_row_dual_implied_bounds(&mut self, r: usize, col: HighsInt) {
        let row = r as HighsInt;
        if !self.row_deleted[r] {
            if self.row_dual_lower_source[r] != -1 && (col == -1 || self.row_dual_lower_source[r] == col) {
                self.change_impl_row_dual_lower(row, -kHighsInf, -1);
            }
            if self.row_dual_upper_source[r] != -1 && (col == -1 || self.row_dual_upper_source[r] == col) {
                self.change_impl_row_dual_upper(row, kHighsInf, -1);
            }
        } else if col != -1 && !self.col_deleted[col as usize] {
            self.impl_row_dual_source_by_col[col as usize].remove(&r);
        }
    }

    /// `resetColImpliedBoundsDerivedFromRow(row)`.
    pub(super) fn reset_col_implied_bounds_derived_from_row(&mut self, r: usize) {
        if self.col_impl_source_by_row[r].is_empty() {
            return;
        }
        let row = r as HighsInt;
        for c in std::mem::take(&mut self.col_impl_source_by_row[r]) {
            if self.col_lower_source[c] != row && self.col_upper_source[c] != row {
                continue;
            }
            self.reset_col_implied_bounds(c, row);
        }
    }

    /// `resetColImpliedBoundsDerivedFromRowSide(row, isLowerSide, skipCol)`.
    fn reset_col_implied_bounds_derived_from_row_side(&mut self, r: usize, is_lower_side: bool, skip_col: HighsInt) {
        if self.col_impl_source_by_row[r].is_empty() {
            return;
        }
        let row = r as HighsInt;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            if col == skip_col {
                continue;
            }
            let c = col as usize;
            if (self.a_value[p] > 0.) == is_lower_side {
                if self.col_lower_source[c] == row {
                    self.change_impl_col_lower(col, -kHighsInf, -1);
                }
            } else if self.col_upper_source[c] == row {
                self.change_impl_col_upper(col, kHighsInf, -1);
            }
        }
    }

    /// `resetRowDualImpliedBoundsDerivedFromCol(col)`.
    pub(super) fn reset_row_dual_implied_bounds_derived_from_col(&mut self, c: usize) {
        if self.impl_row_dual_source_by_col[c].is_empty() {
            return;
        }
        let col = c as HighsInt;
        for r in std::mem::take(&mut self.impl_row_dual_source_by_col[c]) {
            if self.row_dual_lower_source[r] != col && self.row_dual_upper_source[r] != col {
                continue;
            }
            self.reset_row_dual_implied_bounds(r, col);
        }
    }

    /// `resetRowDualImpliedBoundsIfDualSideLost(col, isLowerBound)`.
    fn reset_row_dual_implied_bounds_if_dual_side_lost(&mut self, c: usize, is_lower_bound: bool) {
        let col = c as HighsInt;
        if self.is_strictly_implied_for_dual(col, is_lower_bound) {
            return;
        }
        if self.impl_row_dual_source_by_col[c].is_empty() {
            return;
        }
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let row = nz.index();
            let r = row as usize;
            if (nz.value() > 0.) == is_lower_bound {
                if self.row_dual_lower_source[r] == col {
                    self.change_impl_row_dual_lower(row, -kHighsInf, -1);
                }
            } else if self.row_dual_upper_source[r] == col {
                self.change_impl_row_dual_upper(row, kHighsInf, -1);
            }
        }
    }

    /// `matrixNonZeroChanged(row, col, oldCoef, newCoef, rowIsDeleted,
    /// colIsDeleted)`.
    pub(super) fn matrix_non_zero_changed(
        &mut self,
        row: HighsInt,
        col: HighsInt,
        old_coef: f64,
        new_coef: f64,
        row_is_deleted: bool,
        col_is_deleted: bool,
    ) {
        let (r, c) = (row as usize, col as usize);
        let reset_all_derived_from_col = col_is_deleted || {
            let dual = self.dual_bounds(row);
            !self.implied_dual_row_bounds.impl_bnds_valid_after_coef_change(col, dual, old_coef, new_coef)
        };
        let reset_all_derived_from_row = row_is_deleted || {
            let primal = self.var_bounds(col);
            !self.implied_row_bounds.impl_bnds_valid_after_coef_change(row, primal, old_coef, new_coef)
        };
        if reset_all_derived_from_col {
            self.reset_row_dual_implied_bounds_derived_from_col(c);
        } else if self.row_dual_lower_source[r] == col || self.row_dual_upper_source[r] == col {
            self.reset_row_dual_implied_bounds(r, col);
        }
        if reset_all_derived_from_row {
            self.reset_col_implied_bounds_derived_from_row(r);
        } else if self.col_lower_source[c] == row || self.col_upper_source[c] == row {
            self.reset_col_implied_bounds(c, row);
        }
        // modifications to row invalidate lifting opportunities
        self.clear_lifting_opportunities(row);
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
    }

    /// `changeRowLower(row, newLower, skipRowDualUpdate)`.
    pub(super) fn change_row_lower(&mut self, r: usize, new_lower: f64, skip_row_dual_update: bool) {
        let row = r as HighsInt;
        let old_lower = self.model().row_lower_[r];
        if old_lower == new_lower {
            return;
        }
        self.input.model_mut().row_lower_[r] = new_lower;
        self.record_side(r, old_lower);
        self.record_side(r, new_lower);
        if !skip_row_dual_update {
            if old_lower == -kHighsInf && new_lower != -kHighsInf {
                self.change_row_dual_upper(row, kHighsInf);
                let mut cursor = PreOrderCursor::new(self.rowroot[r]);
                while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                    self.reset_row_dual_implied_bounds_derived_from_col(self.a_col[p] as usize);
                }
            } else if old_lower != -kHighsInf && new_lower == -kHighsInf {
                self.change_row_dual_upper(row, 0.0);
            }
        }
        if new_lower < old_lower {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
        self.mark_changed_row(r);
    }

    /// `changeRowUpper(row, newUpper, skipRowDualUpdate)`.
    pub(super) fn change_row_upper(&mut self, r: usize, new_upper: f64, skip_row_dual_update: bool) {
        let row = r as HighsInt;
        let old_upper = self.model().row_upper_[r];
        if old_upper == new_upper {
            return;
        }
        self.input.model_mut().row_upper_[r] = new_upper;
        self.record_side(r, old_upper);
        self.record_side(r, new_upper);
        if !skip_row_dual_update {
            if old_upper == kHighsInf && new_upper != kHighsInf {
                self.change_row_dual_lower(row, -kHighsInf);
                let mut cursor = PreOrderCursor::new(self.rowroot[r]);
                while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                    self.reset_row_dual_implied_bounds_derived_from_col(self.a_col[p] as usize);
                }
            } else if old_upper != kHighsInf && new_upper == kHighsInf {
                self.change_row_dual_lower(row, 0.0);
            }
        }
        if new_upper > old_upper {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.row_modified(row);
        }
        self.mark_changed_row(r);
    }

    /// `addToRowLower(row, delta)`.
    pub(super) fn add_to_row_lower(&mut self, r: usize, delta: HighsCDouble) {
        let lower = self.model().row_lower_[r];
        if lower == -kHighsInf {
            return;
        }
        self.change_row_lower(r, (lower + delta).to_f64(), false);
    }

    /// `addToRowUpper(row, delta)`.
    pub(super) fn add_to_row_upper(&mut self, r: usize, delta: HighsCDouble) {
        let upper = self.model().row_upper_[r];
        if upper == kHighsInf {
            return;
        }
        self.change_row_upper(r, (upper + delta).to_f64(), false);
    }

    /// `changeRowDualUpper(row, newUpper)`.
    pub(super) fn change_row_dual_upper(&mut self, row: HighsInt, new_upper: f64) {
        let r = row as usize;
        let old_upper = self.row_dual_upper[r];
        self.row_dual_upper[r] = new_upper;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            self.implied_dual_row_bounds
                .updated_var_upper(col, self.dual_bounds(row), self.a_value[p], old_upper);
            self.mark_changed_col(col as usize);
        }
    }

    /// `changeRowDualLower(row, newLower)`.
    pub(super) fn change_row_dual_lower(&mut self, row: HighsInt, new_lower: f64) {
        let r = row as usize;
        let old_lower = self.row_dual_lower[r];
        self.row_dual_lower[r] = new_lower;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            self.implied_dual_row_bounds
                .updated_var_lower(col, self.dual_bounds(row), self.a_value[p], old_lower);
            self.mark_changed_col(col as usize);
        }
    }

    /// `changeImplColUpper(col, newUpper, originRow)`.
    pub(super) fn change_impl_col_upper(&mut self, col: HighsInt, new_upper: f64, origin_row: HighsInt) {
        let c = col as usize;
        let old_impl_upper = self.impl_col_upper[c];
        let old_upper_source = self.col_upper_source[c];
        let col_upper = self.model().col_upper_[c];
        if old_impl_upper >= col_upper - self.primal_feastol && new_upper < col_upper - self.primal_feastol {
            self.mark_changed_col(c);
        }
        let new_implied_free = self.is_lower_implied(col)
            && !self.is_upper_implied(col)
            && self.is_upper_implied_by(col, new_upper);
        if old_upper_source != origin_row {
            if old_upper_source != -1 && old_upper_source != self.col_lower_source[c] {
                self.col_impl_source_by_row[old_upper_source as usize].remove(&c);
            }
            if origin_row != -1 {
                self.col_impl_source_by_row[origin_row as usize].insert(c);
            }
            self.col_upper_source[c] = origin_row;
        }
        self.impl_col_upper[c] = new_upper;
        // std::min(oldImplUpper, newUpper)
        let min = if new_upper < old_impl_upper { new_upper } else { old_impl_upper };
        if new_implied_free || min < self.model().col_upper_[c] {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds.updated_impl_var_upper(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    old_impl_upper,
                    old_upper_source,
                );
                if new_implied_free && self.is_dual_implied_free(nz.index()) {
                    self.substitution_opportunities.push((nz.index(), col));
                }
                self.mark_changed_row(nz.index() as usize);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, false);
    }

    /// `changeImplColLower(col, newLower, originRow)`.
    pub(super) fn change_impl_col_lower(&mut self, col: HighsInt, new_lower: f64, origin_row: HighsInt) {
        let c = col as usize;
        let old_impl_lower = self.impl_col_lower[c];
        let old_lower_source = self.col_lower_source[c];
        let col_lower = self.model().col_lower_[c];
        if old_impl_lower <= col_lower + self.primal_feastol && new_lower > col_lower + self.primal_feastol {
            self.mark_changed_col(c);
        }
        let new_implied_free = self.is_upper_implied(col)
            && !self.is_lower_implied(col)
            && self.is_lower_implied_by(col, new_lower);
        if old_lower_source != origin_row {
            if old_lower_source != -1 && old_lower_source != self.col_upper_source[c] {
                self.col_impl_source_by_row[old_lower_source as usize].remove(&c);
            }
            if origin_row != -1 {
                self.col_impl_source_by_row[origin_row as usize].insert(c);
            }
            self.col_lower_source[c] = origin_row;
        }
        self.impl_col_lower[c] = new_lower;
        // std::max(oldImplLower, newLower)
        let max = if old_impl_lower < new_lower { new_lower } else { old_impl_lower };
        if new_implied_free || max > self.model().col_lower_[c] {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.implied_row_bounds.updated_impl_var_lower(
                    nz.index(),
                    self.var_bounds(col),
                    nz.value(),
                    old_impl_lower,
                    old_lower_source,
                );
                if new_implied_free && self.is_dual_implied_free(nz.index()) {
                    self.substitution_opportunities.push((nz.index(), col));
                }
                self.mark_changed_row(nz.index() as usize);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, true);
    }

    /// `changeImplRowDualUpper(row, newUpper, originCol)`.
    pub(super) fn change_impl_row_dual_upper(&mut self, row: HighsInt, new_upper: f64, origin_col: HighsInt) {
        let r = row as usize;
        let old_impl_upper = self.impl_row_dual_upper[r];
        let old_upper_source = self.row_dual_upper_source[r];
        let tol = self.options.dual_feasibility_tolerance;
        if old_impl_upper >= -tol && new_upper < -tol {
            self.mark_changed_row(r);
        }
        let new_dual_implied = !self.is_dual_implied_free(row) && self.is_dual_implied_leq_by(row, new_upper);
        let lost_implied_equation = !self.is_equation_row(row)
            && self.is_implied_equation_at_upper(row)
            && !self.is_implied_equation_at_upper_by(row, new_upper);
        if old_upper_source != origin_col {
            if old_upper_source != -1 && old_upper_source != self.row_dual_lower_source[r] {
                self.impl_row_dual_source_by_col[old_upper_source as usize].remove(&r);
            }
            if origin_col != -1 {
                self.impl_row_dual_source_by_col[origin_col as usize].insert(r);
            }
            self.row_dual_upper_source[r] = origin_col;
        }
        self.impl_row_dual_upper[r] = new_upper;
        // std::min(oldImplUpper, newUpper)
        let min = if new_upper < old_impl_upper { new_upper } else { old_impl_upper };
        if new_dual_implied || min < self.row_dual_upper[r] {
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let col = self.a_col[p];
                self.implied_dual_row_bounds.updated_impl_var_upper(
                    col,
                    self.dual_bounds(row),
                    self.a_value[p],
                    old_impl_upper,
                    old_upper_source,
                );
                self.mark_changed_col(col as usize);
                if new_dual_implied && self.is_implied_free(col) {
                    self.substitution_opportunities.push((row, col));
                }
            }
        }
        if lost_implied_equation {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
    }

    /// `changeImplRowDualLower(row, newLower, originCol)`.
    pub(super) fn change_impl_row_dual_lower(&mut self, row: HighsInt, new_lower: f64, origin_col: HighsInt) {
        let r = row as usize;
        let old_impl_lower = self.impl_row_dual_lower[r];
        let old_lower_source = self.row_dual_lower_source[r];
        let tol = self.options.dual_feasibility_tolerance;
        if old_impl_lower <= tol && new_lower > tol {
            self.mark_changed_row(r);
        }
        let new_dual_implied = !self.is_dual_implied_free(row) && self.is_dual_implied_geq_by(row, new_lower);
        let lost_implied_equation = !self.is_equation_row(row)
            && self.is_implied_equation_at_lower(row)
            && !self.is_implied_equation_at_lower_by(row, new_lower);
        if old_lower_source != origin_col {
            if old_lower_source != -1 && old_lower_source != self.row_dual_upper_source[r] {
                self.impl_row_dual_source_by_col[old_lower_source as usize].remove(&r);
            }
            if origin_col != -1 {
                self.impl_row_dual_source_by_col[origin_col as usize].insert(r);
            }
            self.row_dual_lower_source[r] = origin_col;
        }
        self.impl_row_dual_lower[r] = new_lower;
        // std::max(oldImplLower, newLower)
        let max = if old_impl_lower < new_lower { new_lower } else { old_impl_lower };
        if new_dual_implied || max > self.row_dual_lower[r] {
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let col = self.a_col[p];
                self.implied_dual_row_bounds.updated_impl_var_lower(
                    col,
                    self.dual_bounds(row),
                    self.a_value[p],
                    old_impl_lower,
                    old_lower_source,
                );
                self.mark_changed_col(col as usize);
                if new_dual_implied && self.is_implied_free(col) {
                    self.substitution_opportunities.push((row, col));
                }
            }
        }
        if lost_implied_equation {
            self.reset_col_implied_bounds_derived_from_row(r);
        }
    }

    /// `changeColUpper(col, newUpper, error, valueError)`: the errors are those
    /// of the new bound.
    pub(super) fn change_col_upper(&mut self, c: usize, mut new_upper: f64, error: f64, value_error: f64) -> Result {
        let col = c as HighsInt;
        // the bound of an integer column is rounded
        let is_continuous = self.model().integrality_[c] == HighsVarType::kContinuous;
        self.col_upper_error[c] = if is_continuous { stored_bound_error(new_upper, error) } else { 0.0 };
        self.col_upper_value_error[c] = if is_continuous { value_error } else { 0.0 };
        if !is_continuous {
            new_upper = (new_upper + self.primal_feastol).quick_floor();
            if new_upper == self.model().col_upper_[c] {
                return Result::kOk;
            }
        }
        let old_upper = self.model().col_upper_[c];
        self.input.model_mut().col_upper_[c] = new_upper;
        checked!(self.check_col_bounds(c).0);
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.implied_row_bounds
                .updated_var_upper(nz.index(), self.var_bounds(col), nz.value(), old_upper);
            self.mark_changed_row(nz.index() as usize);
        }
        if new_upper > old_upper {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.reset_col_implied_bounds_derived_from_row_side(nz.index() as usize, nz.value() > 0., col);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, false);
        let lp = self.model();
        if self.input.is_mip() && lp.col_lower_[c] == lp.col_upper_[c] {
            let value = lp.col_lower_[c];
            checked!(self.update_clique_table_fixed_col(c, value));
        }
        Result::kOk
    }

    /// `changeColLower(col, newLower, error, valueError)`.
    pub(super) fn change_col_lower(&mut self, c: usize, mut new_lower: f64, error: f64, value_error: f64) -> Result {
        let col = c as HighsInt;
        // the bound of an integer column is rounded
        let is_continuous = self.model().integrality_[c] == HighsVarType::kContinuous;
        self.col_lower_error[c] = if is_continuous { stored_bound_error(new_lower, error) } else { 0.0 };
        self.col_lower_value_error[c] = if is_continuous { value_error } else { 0.0 };
        if !is_continuous {
            new_lower = (new_lower - self.primal_feastol).quick_ceil();
            if new_lower == self.model().col_lower_[c] {
                return Result::kOk;
            }
        }
        let old_lower = self.model().col_lower_[c];
        self.input.model_mut().col_lower_[c] = new_lower;
        checked!(self.check_col_bounds(c).0);
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.implied_row_bounds
                .updated_var_lower(nz.index(), self.var_bounds(col), nz.value(), old_lower);
            self.mark_changed_row(nz.index() as usize);
        }
        if new_lower < old_lower {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.reset_col_implied_bounds_derived_from_row_side(nz.index() as usize, nz.value() < 0., col);
            }
        }
        self.reset_row_dual_implied_bounds_if_dual_side_lost(c, true);
        let lp = self.model();
        if self.input.is_mip() && lp.col_lower_[c] == lp.col_upper_[c] {
            let value = lp.col_lower_[c];
            checked!(self.update_clique_table_fixed_col(c, value));
        }
        Result::kOk
    }

    /// `clearLiftingOpportunities(row)`.
    pub(super) fn clear_lifting_opportunities(&mut self, row: HighsInt) {
        let mut opps = self.lifting_opportunities.lock().unwrap();
        if let Some(tree) = opps.rows.get_mut(&row) {
            tree.clear();
        }
    }

    /// `changeColLower` if `lower`, else `changeColUpper`.
    pub(super) fn change_col_bound(&mut self, c: usize, value: f64, lower: bool) -> Result {
        self.change_col_bound_with_error(c, value, lower, 0.0)
    }

    /// `changeColBounds(col, newLower, newUpper, lowerError, upperError)`.
    pub(super) fn change_col_bounds(
        &mut self,
        c: usize,
        new_lower: f64,
        new_upper: f64,
        lower_error: f64,
        upper_error: f64,
    ) -> Result {
        if new_lower > self.model().col_upper_[c] {
            // change upper bound first
            checked!(self.change_col_upper(c, new_upper, upper_error, 0.0));
            checked!(self.change_col_lower(c, new_lower, lower_error, 0.0));
        } else {
            // change lower bound first
            checked!(self.change_col_lower(c, new_lower, lower_error, 0.0));
            checked!(self.change_col_upper(c, new_upper, upper_error, 0.0));
        }
        Result::kOk
    }

    /// `checkColBounds(col, isFixed)`: returns the result and `isFixed`.
    pub(super) fn check_col_bounds(&self, c: usize) -> (Result, bool) {
        let lp = self.model();
        let bound_diff = lp.col_upper_[c] - lp.col_lower_[c];
        if bound_diff <= 0. {
            if bound_diff < -self.primal_feastol {
                return (Result::kPrimalInfeasible, false);
            }
            if lp.col_lower_[c].abs() == kHighsInf {
                return (Result::kDualInfeasible, false);
            }
            return (Result::kOk, true);
        }
        (Result::kOk, false)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presolve_counts_time_already_spent() {
        let mut presolve = HPresolve::default();
        let mut lp = HighsLp::default();
        let mut timer = HighsTimer::default();
        timer.clock_time[0] = 7.;
        let mut options = HighsOptions::default();
        options.time_limit = 7.;
        presolve.set_input(&mut lp, &options, -1, Some(&timer));
        assert_eq!(presolve.check_time_limit(), Result::kStopped);
        options.time_limit = 8.;
        let mut presolve = HPresolve::default();
        presolve.set_input(&mut lp, &options, -1, Some(&timer));
        assert_eq!(presolve.check_time_limit(), Result::kOk);
    }
}
