//! Port of the drivers of `highs/presolve/HPresolve.cpp`: `run`, `presolve`,
//! the presolve loops, the limits, `moveCutsToPool` and `mergeColumns`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Input, Result};
use super::h_presolve_errors::{std_max, std_min};
use super::h_presolve_initial_sweep::HPresolveInitialSweep;
use super::highs_column_merging::HighsColumnMerging;
use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    pub(crate) fn run_mip(&mut self) -> HighsModelStatus {
        // Even with reductions off, return restart cuts to the pool before
        // perform_restart removes their postsolve indices.
        let mut stack = std::mem::take(&mut self.input.solver_mut().mipdata_mut().progress.post_solve_stack);
        let status = self.run(&mut stack);
        let data = self.input.solver_mut().mipdata_mut();
        data.presolve_status = self.presolve_status_;
        data.progress.post_solve_stack = stack;
        status
    }

    /// `reportReductions` of `run`
    fn report_reductions(&self, stack: &HighsPostsolveStack) {
        if !self.options.presolve_off && self.reduction_limit < kHighsSize_tInf {
            highs_log_user(
                &self.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Presolve performed {} of {} permitted reductions\n",
                    stack.num_reductions(),
                    self.reduction_limit
                ),
            );
        }
    }
    fn report_profiling(&mut self) {
        self.analysis_.presolve_timer_stop(0);
        self.analysis_.report_presolve_timer();
    }
    fn values_too_large(&mut self) -> HighsModelStatus {
        highs_log_user(
            &self.log_options,
            HighsLogType::kWarning,
            "Presolve leads to values that are too large\n",
        );
        self.presolve_status_ = HighsPresolveStatus::kMatrixValueError;
        HighsModelStatus::kPresolveError
    }

    pub fn run(&mut self, stack: &mut HighsPostsolveStack) -> HighsModelStatus {
        use HighsModelStatus as M;
        use HighsPresolveStatus as P;
        self.presolve_status_ = P::kNotSet;
        let result = self.presolve(stack);
        self.analysis_.stop_presolve_rule_log(-1, self.num_deleted_rows, self.num_deleted_cols);
        let size = (self.model().num_row_, self.model().num_col_);
        self.analysis_.analyse_presolve_rule_log(true, self.num_deleted_rows, self.num_deleted_cols, size);
        let mip = self.input.is_mip();
        match result {
            Result::kOk | Result::kStopped => (),
            Result::kPrimalInfeasible => {
                self.presolve_status_ = P::kInfeasible;
                self.report_reductions(stack);
                self.report_profiling();
                return M::kInfeasible;
            }
            Result::kDualInfeasible => {
                self.report_reductions(stack);
                self.report_profiling();
                // a bound that was dropped can be what limits the objective
                if mip && self.input.solver().mipdata().dropped_bound {
                    return self.values_too_large();
                }
                self.presolve_status_ = P::kUnboundedOrInfeasible;
                return M::kUnboundedOrInfeasible;
            }
            Result::kOutOfMemory => {
                self.presolve_status_ = P::kOutOfMemory;
                return M::kMemoryLimit;
            }
            Result::kException => {
                self.presolve_status_ = P::kException;
                return M::kSolveError;
            }
            Result::kSymmetryLost => {
                self.aggregator_lost_symmetry_ = true;
                self.presolve_status_ = P::kNotPresolved;
                self.report_profiling();
                return M::kNotset;
            }
        }
        // kStopped corresponds to reaching the time or reduction limit, in which
        // case any reductions performed are retained, so complete presolve as if
        // it had run to completion
        self.report_reductions(stack);
        self.shrink_problem(stack);

        // Interchangeable columns are merged once, in the main MIP solve. The
        // presolve data structures are not needed any more after that
        let has_data = !self.col_deleted.is_empty();
        let allow_merge = mip
            && self.input.solver().mipdata().merge_columns
            && !self.input.solver().presolved_before()
            && self.allow_rule_[kPresolveRuleMergeColumns as usize]
            && !self.options.presolve_off
            && result == Result::kOk
            && has_data;
        // the errors of the coefficients are lost with the presolve data
        // structures
        if mip && has_data {
            self.pass_on_row_errors();
            self.row_magnitude.clone_from(&self.input.solver().mipdata().row_magnitude);
        } else if mip {
            let num_row = self.model().num_row_ as usize;
            let row_magnitude = self.row_magnitude.clone();
            let data = self.input.solver_mut().mipdata_mut();
            data.row_side_magnitude = row_magnitude;
            data.row_coef_error = vec![0.0; num_row];
        }
        if allow_merge {
            self.to_csc();
            self.merge_columns(stack);
        }
        if mip {
            self.pass_on_mip_data(stack, allow_merge);
        }

        // Possibly populate the model matrix from the presolve matrix data
        // structure
        if has_data && !allow_merge {
            self.to_csc();
        }
        if mip {
            for c in 0..self.col_lower_error.len() {
                let a = &self.model().a_matrix_;
                for el in a.start_[c] as usize..a.start_[c + 1] as usize {
                    let a = &self.model().a_matrix_;
                    let (r, val) = (a.index_[el] as usize, a.value_[el]);
                    self.pass_on_bound_error(r, c, val);
                }
            }
        }
        self.report_profiling();

        if !self.reduced_model_is_accepted() {
            return self.values_too_large();
        }

        // the LP solver takes a finite bound or side that counts as infinite as
        // such
        if mip {
            let infinite_bound = self.options.infinite_bound;
            let dropped =
                |values: &[f64]| values.iter().any(|value| value.is_finite() && value.abs() >= infinite_bound);
            let lp = self.model();
            if dropped(&lp.col_lower_) || dropped(&lp.col_upper_) || dropped(&lp.row_lower_) || dropped(&lp.row_upper_)
            {
                self.input.solver_mut().mipdata_mut().dropped_bound = true;
            }
        }

        if self.model().num_col_ == 0 {
            // Reduced to empty
            if mip {
                let (model, data) = self.input.solver_mut().model_and_data_mut();
                if model.offset_ > data.progress.upper_limit {
                    self.presolve_status_ = P::kInfeasible;
                    return M::kInfeasible;
                }
                data.progress.lower_bound = 0.0;
            } else if self.model().num_row_ != 0 && stack.num_reductions() < self.reduction_limit {
                // An LP with no columns must have no rows, unless the reduction
                // limit has been reached. As exposed when studying 2326
                self.presolve_status_ = P::kNotPresolved;
                return M::kNotset;
            }
            self.presolve_status_ = P::kReducedToEmpty;
            // Make sure that zero row activity from the columnless model is
            // consistent with the bounds
            let lp = self.model();
            let feasible = !lp
                .row_lower_
                .iter()
                .zip(&lp.row_upper_)
                .any(|(&lo, &hi)| lo > self.primal_feastol || hi < -self.primal_feastol);
            return if feasible { M::kOptimal } else { M::kInfeasible };
        }
        self.presolve_status_ = if stack.num_reductions() > 0 { P::kReduced } else { P::kNotReduced };
        M::kNotset
    }

    /// The part of `run` that hands the pools, the errors and the widened sides
    /// to the MIP solver.
    fn pass_on_mip_data(&mut self, stack: &HighsPostsolveStack, merged: bool) {
        let num_nz = if merged {
            self.model().a_matrix_.num_nz()
        } else {
            (self.a_value.len() - self.freeslots.len()) as HighsInt
        };
        let data = self.input.solver_mut().mipdata_mut();
        data.cliquetable.set_max_entries(num_nz);
        data.domains[0].add_cutpool(&mut data.cutpools[0]);
        data.domains[0].add_conflict_pool(&mut data.conflictpools[0]);
        if data.num_restarts != 0 {
            self.move_cuts_to_pool(stack);
        }
        // a restart gets the errors of the sides and those of the bounds, and the
        // search both together, see pass_on_bound_error
        let is_part = self.input.solver().is_presolved_part();
        let Input::Mip(mip) = &mut self.input else { unreachable!() };
        let (model, data) = mip.model_and_data_mut();
        data.row_magnitude.clone_from(&self.row_magnitude);
        data.presolve_magnitude.clone_from(&self.row_magnitude);
        data.row_shrinkage.clone_from(&self.row_shrinkage);
        data.cost_error.clone_from(&self.cost_error);
        data.col_lower_error.clone_from(&self.col_lower_error);
        data.col_upper_error.clone_from(&self.col_upper_error);
        data.col_lower_value_error.clone_from(&self.col_lower_value_error);
        data.col_upper_value_error.clone_from(&self.col_upper_value_error);
        // The rounding error of a side can be larger than the feasibility
        // tolerance. The side gets room for all of it then, or the search can cut
        // off a point that fits in the rows of the original model. The tolerance
        // can't cover a part: a proof that an LP is infeasible multiplies the
        // miss by the weight of the row. More room than about a unit in the last
        // place lets in points that don't fit in the original rows. The error of
        // a column bound is no error of the side. The bound has room for it if it
        // is larger than the tolerance. The sides of a part have the room already
        if is_part {
            return;
        }
        for r in 0..model.num_row_ as usize {
            let room = 2.5e-16 * self.row_magnitude[r];
            if room <= self.primal_feastol {
                continue;
            }
            model.row_lower_[r] -= room;
            model.row_upper_[r] += room;
        }
    }

    /// `mergeColumns`: merge each class of interchangeable columns into one
    /// column. the model has to have its matrix, and the presolve data
    /// structures are not updated
    fn merge_columns(&mut self, stack: &mut HighsPostsolveStack) {
        // merging changes the whole search, so it has to remove a good part of
        // the columns
        const K_MIN_REDUCTION: f64 = 0.05;
        let (num_col, num_row) = (self.model().num_col_, self.model().num_row_);
        let mut merging = HighsColumnMerging::new(self.model());
        if !merging.find_classes(self.model(), K_MIN_REDUCTION, self.options.small_matrix_value) {
            return;
        }
        merging.merge_model(self.input.model_mut(), &mut self.row_magnitude, &mut self.cost_error);
        let new_num_row = self.model().num_row_ as usize;
        let row_magnitude = self.row_magnitude.clone();
        let data = self.input.solver_mut().mipdata_mut();
        data.row_side_magnitude = row_magnitude;
        data.row_coef_error = vec![0.0; new_num_row];
        for r in 0..num_row as usize {
            let new_row = merging.new_row_index()[r];
            if new_row != -1 {
                self.row_shrinkage[new_row as usize] = self.row_shrinkage[r];
            }
        }
        self.row_shrinkage.truncate(new_num_row);
        for error in [
            &mut self.col_lower_error,
            &mut self.col_upper_error,
            &mut self.col_lower_value_error,
            &mut self.col_upper_value_error,
        ] {
            *error = merging.merge_bound_errors(match &self.input {
                Input::Mip(mip) => mip.solver.model(),
                _ => unreachable!(),
            }, error);
        }
        merging.add_reduction(stack);
        self.rebuild_mip_data(stack, merging.new_col_index(), merging.new_row_index());
        self.input.solver_mut().mipdata_mut().debug_solution.shrink(merging.new_col_index());
        highs_log_user(
            &self.log_options,
            HighsLogType::kInfo,
            &format!(
                "Merging {} classes of interchangeable columns: columns {} -> {}, rows {} -> {}\n",
                merging.num_classes(),
                num_col,
                self.model().num_col_,
                num_row,
                self.model().num_row_
            ),
        );
    }

    /// `reducedModelIsAccepted`: whether HiGHS would accept the reduced model
    /// from a user. the values can grow along a chain of substitutions, until
    /// they are too large or, beyond the largest double, undefined. no comparison
    /// with an undefined value holds. the MIP solver passes the model to an LP
    /// solver, which refuses large values. an LP is solved with any that are
    /// finite
    fn reduced_model_is_accepted(&self) -> bool {
        let mip = self.input.is_mip();
        let limit = |value: f64| if mip { value } else { kHighsInf };
        let cost_limit = limit(self.options.infinite_cost);
        let bound_limit = limit(self.options.infinite_bound);
        let matrix_limit = limit(self.options.large_matrix_value);
        let bounds_accepted = |lower: &[f64], upper: &[f64]| {
            lower.iter().zip(upper).all(|(&lower, &upper)| lower < bound_limit && upper > -bound_limit)
        };
        let values_accepted = |values: &[f64], limit: f64| values.iter().all(|value| value.abs() < limit);
        let lp = self.model();
        lp.offset_.is_finite()
            && values_accepted(&lp.col_cost_, cost_limit)
            && bounds_accepted(&lp.col_lower_, &lp.col_upper_)
            && bounds_accepted(&lp.row_lower_, &lp.row_upper_)
            && values_accepted(&lp.a_matrix_.value_, matrix_limit)
    }

    /// `moveCutsToPool`
    fn move_cuts_to_pool(&mut self, stack: &HighsPostsolveStack) {
        let cuts = stack.get_cut_rows();
        if cuts.is_empty() {
            return;
        }
        for row in cuts {
            let r = row as usize;
            let positions = self.get_row_positions(r);
            let mut inds: Vec<_> = positions.iter().map(|&p| self.a_col[p]).collect();
            let mut vals: Vec<_> = positions.iter().map(|&p| self.a_value[p]).collect();
            // the cut pool takes the side as exact, so give it room for its
            // rounding error if presolve has changed it. an integral side stays
            // one
            let integral = self.rowsize_integer[r] + self.rowsize_impl_int[r] == self.rowsize[r]
                && self.row_coefficients_integral(r, 1.0);
            let mut rhs = self.model().row_upper_[r];
            if self.row_magnitude[r] != 0.0 {
                rhs += self.side_error(r);
                if integral {
                    rhs = (rhs + self.primal_feastol).quick_floor();
                }
            }
            let (model, data) = self.input.solver_mut().model_and_data_mut();
            data.cutpools[0].insert_cut(
                model, &data.debug_solution, None, &mut inds, &mut vals, rhs, integral, true, false,
            );
            self.remove_row(r);
        }

        // Compact deleted cut rows. shrink_problem must not be used here because
        // it replaces the cutpool with a new empty one, destroying the cuts that
        // were just added above.
        let old_num_row = self.model().num_row_ as usize;
        let mut new_row_index = vec![-1; old_num_row];
        let mut n = 0;
        for (index, &deleted) in new_row_index.iter_mut().zip(&self.row_deleted) {
            if !deleted {
                *index = n as HighsInt;
                n += 1;
            }
        }
        let Input::Mip(mip) = &mut self.input else { unreachable!() };
        let (lp, data) = mip.model_and_data_mut();
        lp.num_row_ = n as HighsInt;
        // pass_on_row_errors() has set these before the cuts left
        data.row_side_magnitude.resize(old_num_row, 0.0);
        data.row_coef_error.resize(old_num_row, 0.0);
        for values in [
            &mut lp.row_lower_,
            &mut lp.row_upper_,
            &mut self.row_magnitude,
            &mut self.row_unit,
            &mut self.row_shrinkage,
            &mut data.row_side_magnitude,
            &mut data.row_coef_error,
        ] {
            for (r, &new_row) in new_row_index.iter().enumerate() {
                if new_row != -1 {
                    values[new_row as usize] = values[r];
                }
            }
            values.truncate(n);
        }
        lp.row_names_.resize(n, String::new());
        for (row, &value) in self.a_row.iter_mut().zip(&self.a_value) {
            if value != 0.0 {
                *row = new_row_index[*row as usize];
                debug_assert_ne!(*row, -1);
            }
        }
        data.implications.reindex_rows(n as HighsInt, &new_row_index);
    }

    /// `checkTimeLimit`
    pub(super) fn check_time_limit(&self) -> Result {
        if self.input.is_mip() {
            let mip = self.input.solver();
            mip.solver.report_early_solution(mip.mipdata());
        }
        if self.options.time_limit < kHighsInf && self.read_timer() >= self.options.time_limit {
            Result::kStopped
        } else {
            Result::kOk
        }
    }
    /// `timer->read()`
    pub(super) fn read_timer(&self) -> f64 {
        self.timer.as_ref().map_or(0.0, |timer| timer.read(0))
    }

    /// The time check of `runProbing`: `timer->read() > time_limit`.
    pub(super) fn probing_time_limit_reached(&self) -> bool {
        self.read_timer() > self.options.time_limit
    }

    /// `checkLimits`
    pub(super) fn check_limits(&mut self, stack: &HighsPostsolveStack) -> Result {
        let n = stack.num_reductions();
        // Rows and columns without a reduction take time too
        let check_time = n & 1023 == 0 || {
            self.num_check_limits_ = self.num_check_limits_.wrapping_add(1);
            self.num_check_limits_ & 1023 == 0
        };
        if check_time {
            checked!(self.check_time_limit());
        }
        if n >= self.reduction_limit { Result::kStopped } else { Result::kOk }
    }

    pub(super) fn start_rule(&mut self, rule: HighsInt) -> bool {
        let on = self.analysis_.logging_on_;
        if on {
            self.analysis_.start_presolve_rule_log(rule, self.num_deleted_rows, self.num_deleted_cols);
        }
        on
    }
    pub(super) fn stop_rule(&mut self, rule: HighsInt, on: bool) {
        self.analysis_.logging_on_ = on;
        if on {
            self.analysis_.stop_presolve_rule_log(rule, self.num_deleted_rows, self.num_deleted_cols);
        }
    }

    /// `silentLog`
    pub(super) fn silent_log(&self) -> bool {
        self.input.is_mip() && self.input.solver().mipdata().num_restarts > 0
    }
    /// The line with the size of the model.
    fn report_size(&self, num_row: HighsInt, num_col: HighsInt, num_nz: HighsInt, time: f64) {
        // highsTimeSecondToString
        let time = if self.options.timeless_log {
            String::new()
        } else if cfg!(debug_assertions) {
            format!("{time:.6}s")
        } else {
            format!("{}s", time as i32)
        };
        highs_log_user(
            &self.log_options,
            HighsLogType::kInfo,
            &format!("{num_row} rows, {num_col} cols, {num_nz} nonzeros {time}\n"),
        );
    }
    /// `report` of `presolve`
    fn report_reduced_size(&self, time: f64) {
        if self.silent_log() {
            return;
        }
        let lp = self.model();
        self.report_size(
            lp.num_row_ - self.num_deleted_rows,
            lp.num_col_ - self.num_deleted_cols,
            self.num_nonzeros(),
            time,
        );
    }
    /// `numNonzeros`
    pub fn num_nonzeros(&self) -> HighsInt {
        (self.a_value.len() - self.freeslots.len()) as HighsInt
    }

    /// `checkOriginalModelBounds`
    fn check_original_model_bounds(&mut self) -> Result {
        let mip = self.input.is_mip();
        let feastol = self.primal_feastol;
        let lp = self.input.model_mut();
        for c in 0..lp.num_col_ as usize {
            if mip && lp.integrality_[c] != HighsVarType::kContinuous {
                // Perform integer rounding of bounds on integer variables
                lp.col_lower_[c] = (lp.col_lower_[c] - feastol).quick_ceil();
                lp.col_upper_[c] = (lp.col_upper_[c] + feastol).quick_floor();
            }
            // Check for trivial primal infeasibility
            if lp.col_lower_[c] > lp.col_upper_[c] {
                return Result::kPrimalInfeasible;
            }
        }
        if lp.row_lower_.iter().zip(&lp.row_upper_).any(|(lower, upper)| lower > upper) {
            return Result::kPrimalInfeasible;
        }
        Result::kOk
    }

    /// The part of `presolve` that removes the small matrix values of a MIP that
    /// are negligible in their rows: the loader keeps them. a term within the
    /// rounding error of a side must not decide at which bound a row forces a
    /// column, or whether the column is integral. also remove the others if the
    /// term is at most 1e-12 over the bounds of the column. a larger term must
    /// stay, even if it is within the feasibility tolerance: the row is relaxed
    /// by it, and another row or a cost can multiply that room, so that a
    /// solution within the tolerance is better than the optimum. a restart
    /// doesn't know what its rows have lost, so it keeps the rest.
    ///
    /// the term of a column without a bound has no limit, but a column at a usual
    /// value misses the row by far less than the tolerance. such a value is often
    /// left of a sum that cancels in the model. if it stayed, a row could fix or
    /// bound the column by it alone. so remove it as well, and solve the MIP
    /// again with it: see HighsMipSolver::droppedTermsCanCount.
    ///
    /// the sides are relaxed for the terms, and that can make an equation a
    /// ranged row. the LP or a cut would take the sides of an equation as they
    /// are and divide the miss by another small coefficient
    fn drop_small_matrix_values(&mut self) {
        let small = self.options.small_matrix_value;
        let mut loss = vec![0.0; self.model().num_row_ as usize];
        let solver = self.input.solver();
        let presolved_before = solver.presolved_before();
        let first_presolve = !solver.solver.submip && !solver.solver.keeps_small_terms_ && !presolved_before;
        let mut num_bounded = 0;
        for p in 0..self.a_value.len() {
            let val = self.a_value[p];
            let size = val.abs();
            if size > small {
                continue;
            }
            let (r, c) = (self.a_row[p] as usize, self.a_col[p] as usize);
            let (lower, upper) = (self.model().col_lower_[c], self.model().col_upper_[c]);
            if first_presolve && (lower == -kHighsInf || upper == kHighsInf) {
                self.unlink(p);
                self.reinsert_equation(r);
                self.input.solver_mut().mipdata_mut().num_dropped_unbounded_terms += 1;
                continue;
            }
            let miss = size * (upper - lower) + std_min(self.side_error(r), 0.1 * self.primal_feastol);
            if !self.is_cancelled_in_row(val, Some(r), c, 0.0)
                && (presolved_before
                    || !self.is_cancelled(val, c, 0.0, kDefaultMipSmallMatrixValue)
                    || loss[r] + miss > self.primal_feastol)
            {
                continue;
            }
            loss[r] += miss;
            self.relax_row_for_term(r, c, val, 0.0, true);
            self.unlink(p);
            if !self.is_equation_row(r as HighsInt) {
                self.erase_equation(r);
            }
            self.reinsert_equation(r);
            num_bounded += 1;
        }
        let num_unbounded = self.input.solver().mipdata().num_dropped_unbounded_terms;
        if !self.silent_log() && num_bounded + num_unbounded != 0 {
            highs_log_user(
                &self.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Dropped {} matrix values of at most {}, {} of them of columns without a bound\n",
                    num_bounded + num_unbounded,
                    c_format_g(small, 6),
                    num_unbounded
                ),
            );
        }
    }

    /// `presolveReturn` of `presolve`
    fn presolve_return(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        if self.input.is_mip() {
            checked!(self.scale_mip(stack));
        }
        Result::kOk
    }

    fn presolve(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        const K_REPORT_FREQUENCY: f64 = 10.0;
        let options = self.options;
        let mip = self.input.is_mip();
        // convert model to minimization problem
        let lp = self.input.model_mut();
        if lp.sense_ == ObjSense::kMaximize {
            for cost in &mut lp.col_cost_ {
                *cost = -*cost;
            }
            lp.offset_ = -lp.offset_;
            lp.sense_ = ObjSense::kMinimize;
        }

        let mut current_time = self.read_timer();
        let mut last_report_size = self.model().num_col_ + self.model().num_row_;
        let mut last_report_time = current_time;
        if !options.presolve_off && !self.silent_log() {
            highs_log_user(&self.log_options, HighsLogType::kInfo, "Presolving model\n");
            let lp = self.model();
            self.report_size(lp.num_row_, lp.num_col_, lp.num_nz(), current_time);
        }

        checked!(self.check_original_model_bounds());

        if !options.presolve_off
            && !mip
            && options.presolve_rule_test == 0
            && self.allow_rule_[kPresolveRuleInitialSweep as usize]
        {
            let on = self.start_rule(kPresolveRuleInitialSweep as HighsInt);
            let mut sweep = HPresolveInitialSweep {
                lp_: self.input.model_mut(),
                log_options_: &self.log_options,
                dual_feastol_: options.dual_feasibility_tolerance,
                allow_rule_: &self.allow_rule_,
                primal_feastol_: self.primal_feastol,
                num_deleted_cols_: 0,
                num_deleted_rows_: 0,
                row_magnitude_: Vec::new(),
            };
            let result = sweep.run(stack);
            self.num_deleted_cols = sweep.num_deleted_cols_;
            self.num_deleted_rows = sweep.num_deleted_rows_;
            self.row_magnitude = sweep.row_magnitude_;
            self.stop_rule(kPresolveRuleInitialSweep as HighsInt, on);
            checked!(result);
            checked!(self.check_limits(stack));
        }
        if !self.ok_setup_presolve_data_structures() {
            highs_log_user(
                &self.log_options,
                HighsLogType::kError,
                "Insufficient memory for presolve data structures\n",
            );
            return Result::kOutOfMemory;
        }
        if mip {
            self.drop_small_matrix_values();
        }
        // initialize substitution opportunities
        self.setup_substitution_opportunities();

        // another presolve would add rounding errors that the search of the model
        // as a whole does not have
        if mip && self.input.solver().is_presolved_part() {
            return Result::kOk;
        }
        if options.presolve_off {
            highs_log_user(&self.log_options, HighsLogType::kInfo, "\nPresolve is switched off\n");
            return self.presolve_return(stack);
        }
        if options.presolve_rule_test != 0 {
            checked!(self.presolve_rule_test(stack, options.presolve_rule_test));
            return self.presolve_return(stack);
        }
        checked!(self.initial_row_and_col_presolve(stack));

        let mut parallel_calls = 0;
        // kEqualityRowAddition(s) has no basis postsolve, so can only be used
        // when basis postsolve is not required
        let mut try_sparsify = !self.may_require_basis_postsolve_;
        let mut try_probing = mip;
        let mut try_fm = mip;
        let mut num_cliques_before_probing: HighsInt = -1;
        let mut domcol_after_probing_called = false;
        let mut dependent_equations_called = mip;
        // Start of main presolve loop
        loop {
            let lp = self.model();
            let current_size = lp.num_col_ - self.num_deleted_cols + lp.num_row_ - self.num_deleted_rows;
            if options.output_flag {
                current_time = self.read_timer();
                if (current_size as f64) < 0.85 * last_report_size as f64
                    || current_time > last_report_time + K_REPORT_FREQUENCY
                {
                    last_report_size = current_size;
                    last_report_time = current_time;
                    self.report_reduced_size(current_time);
                }
            }
            checked!(self.fast_presolve_loop(stack));
            self.store_current_problem_size();
            // when presolving after a restart the clique table and implication
            // structure may contain substitutions which we apply directly before
            // running the aggregator as they might lose validity otherwise
            if mip {
                checked!(self.apply_conflict_graph_substitutions(stack, &mut 0, false));
            }
            if try_fm && self.allow_rule_[kPresolveRuleFourierMotzkin as usize] {
                checked!(self.fourier_motzkin(stack));
                try_fm = false;
            }
            if self.reduced_to_empty() {
                break;
            }
            if self.allow_rule_[kPresolveRuleAggregator as usize] {
                checked!(self.aggregator_checking_symmetry(stack));
            }
            if self.problem_size_reduction() > 0.05 {
                continue;
            }
            if try_sparsify && self.allow_rule_[kPresolveRuleSparsify as usize] {
                let num_nz = self.num_nonzeros();
                checked!(self.sparsify(stack));
                let nz_reduction = 100.0 * (1.0 - self.num_nonzeros() as f64 / num_nz as f64);
                if nz_reduction > 0.0 {
                    highs_log_dev(
                        &self.log_options,
                        HighsLogType::kInfo,
                        &format!("Sparsify removed {nz_reduction:.1}% of nonzeros\n"),
                    );
                    checked!(self.fast_presolve_loop(stack));
                }
                try_sparsify = false;
            }
            if self.allow_rule_[kPresolveRuleParallelRowsAndCols as usize] && parallel_calls < 5 {
                checked!(self.shrink_if_half_deleted(stack));
                self.store_current_problem_size();
                checked!(self.detect_parallel_rows_and_cols(stack));
                parallel_calls += 1;
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            checked!(self.fast_presolve_loop(stack));
            if mip {
                checked!(self.strengthen_inequalities(stack));
            }
            checked!(self.fast_presolve_loop(stack));
            if mip && num_cliques_before_probing == -1 {
                num_cliques_before_probing = self.input.solver().mipdata().cliquetable.num_cliques();
                self.store_current_problem_size();
                checked!(self.dominated_columns(stack));
                if self.problem_size_reduction() > 0.0 {
                    checked!(self.fast_presolve_loop(stack));
                }
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            // enumerate solutions
            if mip && self.allow_rule_[kPresolveRuleEnumeration as usize] {
                self.store_current_problem_size();
                checked!(self.run_probing(stack, true));
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            if try_probing && self.allow_rule_[kPresolveRuleProbing as usize] {
                // detectImpliedIntegers
                for c in 0..self.colsize.len() {
                    checked!(self.convert_implied_integer(c, None, false));
                }
                self.store_current_problem_size();
                checked!(self.run_probing(stack, false));
                try_probing = self.probing_contingent > self.num_probed
                    && (self.problem_size_reduction() > 1.0 || self.probing_early_abort);
                try_sparsify = true;
                if self.problem_size_reduction() > 0.05 || try_probing {
                    continue;
                }
                checked!(self.fast_presolve_loop(stack));
            }
            if !dependent_equations_called {
                checked!(self.shrink_if_half_deleted(stack));
                self.store_current_problem_size();
                if self.allow_rule_[kPresolveRuleDependentEquations as usize] {
                    self.remove_dependent_equations(stack);
                    dependent_equations_called = true;
                }
                // removeDependentFreeCols returns kOk without changing anything.
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            if mip
                && self.input.solver().mipdata().cliquetable.num_cliques() > num_cliques_before_probing
                && !domcol_after_probing_called
            {
                domcol_after_probing_called = true;
                self.store_current_problem_size();
                checked!(self.dominated_columns(stack));
                if self.problem_size_reduction() > 0.0 {
                    checked!(self.fast_presolve_loop(stack));
                }
                if self.problem_size_reduction() > 0.05 {
                    continue;
                }
            }
            break;
        }
        if !self.reduced_to_empty() {
            self.report_reduced_size(current_time);
        }
        self.presolve_return(stack)
    }

    /// `initialRowAndColPresolve`
    fn initial_row_and_col_presolve(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // full scan over the rows. Fourier-Motzkin is not called here, so no row
        // is added
        for r in 0..self.rowsize.len() {
            if self.row_deleted[r] {
                continue;
            }
            checked!(self.row_presolve(stack, r));
            self.changed_row_flag[r] = false;
        }
        // full scan over the cols
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] {
                continue;
            }
            checked!(self.col_presolve(stack, c));
            self.changed_col_flag[c] = false;
        }
        self.check_limits(stack)
    }

    fn shrink_if_half_deleted(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        if self.num_deleted_cols >= self.model().num_col_ / 2 || self.num_deleted_rows >= self.model().num_row_ / 2 {
            self.shrink_problem(stack);
            self.to_csc();
            if !self.ok_from_csc() {
                return Result::kOutOfMemory;
            }
        }
        Result::kOk
    }

    fn reduced_to_empty(&self) -> bool {
        self.num_deleted_cols == self.model().num_col_ && self.num_deleted_rows == self.model().num_row_
    }

    fn store_current_problem_size(&mut self) {
        self.old_num_col = self.model().num_col_ - self.num_deleted_cols;
        self.old_num_row = self.model().num_row_ - self.num_deleted_rows;
    }

    /// `std::max(rowReduction, colReduction)`: NaN in the row reduction (no
    /// rows left) is returned as it is, as in C++.
    fn problem_size_reduction(&self) -> f64 {
        let col_reduction = 100.0
            * (self.old_num_col - (self.model().num_col_ - self.num_deleted_cols)) as f64
            / self.old_num_col as f64;
        let row_reduction = 100.0
            * (self.old_num_row - (self.model().num_row_ - self.num_deleted_rows)) as f64
            / self.old_num_row as f64;
        std_max(row_reduction, col_reduction)
    }

    pub(super) fn remove_row_singletons(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let mut i = 0;
        while i < self.singleton_rows.len() {
            let r = self.singleton_rows[i] as usize;
            i += 1;
            if !self.row_deleted[r] && self.rowsize[r] <= 1 {
                checked!(self.row_presolve(stack, r));
            }
        }
        self.singleton_rows.clear();
        Result::kOk
    }

    pub(super) fn remove_doubleton_equations(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        use std::ops::Bound::{Excluded, Unbounded};
        let mut from = Unbounded;
        while let Some(&key) = self.equations.range((from, Unbounded)).next() {
            if self.rowsize[key.1] > 2 {
                break;
            }
            checked!(self.row_presolve(stack, key.1));
            from = if self.row_deleted[key.1] { Unbounded } else { Excluded(key) };
        }
        Result::kOk
    }

    fn fast_presolve_loop(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        loop {
            self.store_current_problem_size();
            checked!(self.remove_row_singletons(stack));
            for row in std::mem::take(&mut self.changed_row_indices) {
                let r = row as usize;
                if self.row_deleted[r] {
                    continue;
                }
                checked!(self.row_presolve(stack, r));
                self.changed_row_flag[r] = self.row_deleted[r];
            }
            checked!(self.remove_doubleton_equations(stack));
            let mut i = 0;
            while i < self.singleton_columns.len() {
                let c = self.singleton_columns[i] as usize;
                i += 1;
                if !self.col_deleted[c] {
                    checked!(self.col_presolve(stack, c));
                }
            }
            self.singleton_columns.retain(|&c| !self.col_deleted[c as usize] && self.colsize[c as usize] <= 1);
            for col in std::mem::take(&mut self.changed_col_indices) {
                let c = col as usize;
                if self.col_deleted[c] {
                    continue;
                }
                checked!(self.col_presolve(stack, c));
                self.changed_col_flag[c] = self.col_deleted[c];
            }
            if !(self.problem_size_reduction() > 0.01) {
                break;
            }
        }
        Result::kOk
    }

    pub fn get_presolve_status(&self) -> HighsPresolveStatus {
        self.presolve_status_
    }
    /// whether presolve stopped because the aggregator lost all symmetry of the
    /// binary columns. The model must then be presolved again without it.
    pub fn aggregator_lost_symmetry(&self) -> bool {
        self.aggregator_lost_symmetry_
    }
    pub fn failed(&self) -> bool {
        matches!(
            self.presolve_status_,
            HighsPresolveStatus::kOutOfMemory
                | HighsPresolveStatus::kException
                | HighsPresolveStatus::kMatrixValueError
        )
    }
    pub fn presolve_test_substitute(
        &mut self,
        stack: &mut HighsPostsolveStack,
        substcol: HighsInt,
        staycol: HighsInt,
        offset: f64,
        scale: f64,
    ) -> Result {
        checked!(self.substitute(substcol as usize, staycol as usize, offset, scale, None));
        self.shrink_problem(stack);
        self.to_csc();
        Result::kOk
    }
    pub fn presolve_test_transform_column(
        &mut self,
        stack: &mut HighsPostsolveStack,
        col: HighsInt,
        scale: f64,
        constant: f64,
    ) -> Result {
        self.transform_column(stack, col as usize, scale, constant)
    }
}
