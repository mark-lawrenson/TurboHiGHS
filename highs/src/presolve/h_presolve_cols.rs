//! Port of the column reductions of `highs/presolve/HPresolve.cpp`:
//! `singletonCol`, `emptyCol`, `colPresolve`, `substitute`, `fixCol*` and
//! `removeFixedCol`.
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_clique_table::HPresolveCliqueTable;
use super::h_presolve_errors::TermErrors;
use crate::lp_data::h_const::*;
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    /// `singletonCol`
    fn singleton_col(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let p = self.colhead[c] as usize;
        let r = self.a_row[p] as usize;
        let (row, col, col_coef) = (r as HighsInt, c as HighsInt, self.a_value[p]);
        if self.rowsize[r] == 1 {
            checked!(self.singleton_row(stack, r));
            return if self.col_deleted[c] { Result::kOk } else { self.empty_col(stack, c) };
        }
        if self.allow_rule_[kPresolveRuleDominatedCol as usize] {
            // detect strong / weak domination
            checked!(self.detect_dominated_col(stack, c, false));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        // check if variable is implied integer
        if self.input.is_mip() {
            checked!(self.convert_implied_integer(c, Some(r), false));
        }
        // dual fixing
        if self.allow_rule_[kPresolveRuleDualFixing as usize] {
            checked!(self.dual_fixing(stack, c));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        // singleton column stuffing
        if self.allow_rule_[kPresolveRuleColStuffing as usize] {
            let on = self.start_rule(kPresolveRuleColStuffing as HighsInt);
            checked!(self.singleton_col_stuffing(stack, c));
            self.stop_rule(kPresolveRuleColStuffing as HighsInt, on);
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }

        // the reductions above can remove the other columns of the row. if its
        // small coefficient then magnifies the rounding error of the side, only
        // the rule for a row with one column has room for that
        if self.input.is_mip()
            && self.rowsize[r] == 1
            && self.side_error(r) > self.primal_feastol * col_coef.abs()
        {
            return self.singleton_col(stack, c);
        }

        // update column implied bounds
        checked!(self.update_col_implied_bounds_nz(stack, row, col, col_coef, &mut TermErrors::default()));
        // update row dual implied bounds
        if self.model().integrality_[c] != HighsVarType::kInteger {
            self.update_row_dual_implied_bounds_nz(row, col, col_coef);
        }
        // now check if column is implied free within an equation and
        // substitute the column if that is the case
        if self.is_dual_implied_free(row)
            && self.is_implied_free(col)
            && !self.is_tiny_in_row(r, col_coef)
            && self.allow_rule_[kPresolveRuleFreeColSubstitution as usize]
        {
            if self.model().integrality_[c] == HighsVarType::kInteger {
                match self.is_implied_integral(c) {
                    Err(status) => return status,
                    Ok(false) => return Result::kOk,
                    Ok(true) => (),
                }
                // rounding the side of the row can loosen it, which resets the
                // implied bounds that the test above relied on
                if !self.is_dual_implied_free(row) || !self.is_implied_free(col) {
                    return Result::kOk;
                }
            }
            let on = self.start_rule(kPresolveRuleFreeColSubstitution as HighsInt);
            let positions = self.get_row_positions(r);
            self.substitute_free_col(stack, r, c, &positions, false);
            self.stop_rule(kPresolveRuleFreeColSubstitution as HighsInt, on);
            return self.check_limits(stack);
        }
        if self.allow_rule_[kPresolveRuleZeroCostSingleton as usize] {
            // Remove if col is double-sided finite slack
            checked!(self.zero_cost_singleton(stack, c));
        }
        Result::kOk
    }

    /// `modifyImpliedRowDualBound` of `colPresolve` (MIP only).
    fn modify_implied_row_dual_bound(
        &mut self,
        col: HighsInt,
        row: HighsInt,
        direction: f64,
        is_bound_implied: bool,
        num_inf: HighsInt,
    ) {
        let c = col as usize;
        if !is_bound_implied
            || row == -1
            || num_inf != 1
            || !(direction * self.model().col_cost_[c] >= 0.)
            || self.is_ranged(row)
        {
            return;
        }
        let r = row as usize;
        let p = self.find_nonzero(r, col).unwrap();
        let val = self.a_value[p];
        if self.model().integrality_[c] != HighsVarType::kInteger
            || (self.rowsize_integer[r] == self.rowsize[r] && self.row_coefficients_integral(r, 1.0 / val))
        {
            if direction * val > 0. {
                self.change_impl_row_dual_lower(row, 0.0, col);
            } else {
                self.change_impl_row_dual_upper(row, 0.0, col);
            }
        }
    }

    /// `colPresolve`
    pub(super) fn col_presolve(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let col = c as HighsInt;
        debug_assert!(!self.col_deleted[c]);
        // check bounds
        let (result, is_fixed) = self.check_col_bounds(c);
        checked!(result);
        if is_fixed {
            // remove fixed column
            let lp = self.model();
            stack.removed_fixed_col(
                col,
                lp.col_lower_[c],
                lp.col_cost_[c],
                self.get_column_vector(c).map(|v| (v.index(), v.value())),
            );
            checked!(self.remove_col_with_equal_bounds(c));
            return self.check_limits(stack);
        }
        match self.colsize[c] {
            0 => return self.empty_col(stack, c),
            1 => return self.singleton_col(stack, c),
            _ => {}
        }

        if self.allow_rule_[kPresolveRuleDominatedCol as usize] {
            // detect strong / weak domination
            checked!(self.detect_dominated_col(stack, c, true));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }

        // column is not (weakly) dominated

        // integer columns cannot be used to tighten bounds on dual multipliers
        if self.input.is_mip() {
            // if there is an infinite or redundant column lower bound, the
            // reduced cost of the column must not be positive
            let source = self.col_lower_source[c];
            let implied = self.is_lower_implied(col);
            let num_inf = self.implied_dual_row_bounds.get_num_inf_sum_upper_orig(col);
            self.modify_implied_row_dual_bound(col, source, 1., implied, num_inf);
            // if there is an infinite or redundant column upper bound, the
            // reduced cost of the column must not be negative
            let source = self.col_upper_source[c];
            let implied = self.is_upper_implied(col);
            let num_inf = self.implied_dual_row_bounds.get_num_inf_sum_lower_orig(col);
            self.modify_implied_row_dual_bound(col, source, -1., implied, num_inf);

            // check if variable is implied integer
            checked!(self.convert_implied_integer(c, None, false));

            // shift "binary" variables to have a lower bound of zero
            let (lo, hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
            if self.model().integrality_[c] != HighsVarType::kContinuous
                && lo != 0.
                && (lo != -kHighsInf || hi != kHighsInf)
                && hi - lo > 0.5
                && hi - lo < 1.5
            {
                // substitute with the bound that is smaller in magnitude and
                // only substitute if bound is not large for an integer
                let (scale, constant) = if hi.abs() > lo.abs() { (1., lo) } else { (-1., hi) };
                if constant.abs() < 1000.5 {
                    checked!(self.transform_column(stack, c, scale, constant));
                }
            }
        }

        // dual fixing
        if self.allow_rule_[kPresolveRuleDualFixing as usize] {
            checked!(self.dual_fixing(stack, c));
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        // singleton column stuffing
        if self.allow_rule_[kPresolveRuleColStuffing as usize] {
            let on = self.start_rule(kPresolveRuleColStuffing as HighsInt);
            checked!(self.singleton_col_stuffing(stack, c));
            self.stop_rule(kPresolveRuleColStuffing as HighsInt, on);
            if self.col_deleted[c] {
                return Result::kOk;
            }
        }
        // update dual implied bounds of all rows in given column
        if self.model().integrality_[c] != HighsVarType::kInteger {
            self.update_row_dual_implied_bounds(col);
        }
        self.check_limits(stack)
    }

    /// `emptyCol`
    pub(super) fn empty_col(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let on = self.start_rule(kPresolveRuleEmptyCol as HighsInt);
        let lp = self.model();
        let (lo, hi, mut cost) = (lp.col_lower_[c], lp.col_upper_[c], lp.col_cost_[c]);
        if (cost > 0.0 && lo == -kHighsInf) || (cost < 0.0 && hi == kHighsInf) {
            if cost.abs() > self.options.dual_feasibility_tolerance {
                return Result::kDualInfeasible;
            }
            cost = 0.0;
            self.input.model_mut().col_cost_[c] = 0.0;
        }
        if cost > 0.0 {
            checked!(self.fix_col_to_bound(stack, c, true));
        } else if cost < 0.0 || hi.abs() < lo.abs() {
            checked!(self.fix_col_to_bound(stack, c, false));
        } else if lo != -kHighsInf {
            checked!(self.fix_col_to_bound(stack, c, true));
        } else {
            checked!(self.fix_col_to_zero(stack, c));
        }
        self.stop_rule(kPresolveRuleEmptyCol as HighsInt, on);
        self.check_limits(stack)
    }

    pub(super) fn mark_col_deleted(&mut self, c: usize) {
        // prevents col from being added to change vector
        self.changed_col_flag[c] = true;
        self.col_deleted[c] = true;
        self.num_deleted_cols += 1;
        self.eliminate_clique_col(c as HighsInt);
        let lp = self.input.model_mut();
        if lp.fme_obj_col_ == c as HighsInt {
            lp.fme_obj_col_ = -1;
        }
    }

    fn clique_tables(&mut self) -> Option<(&mut HPresolveCliqueTable, &mut HighsCliqueTable)> {
        if !self.input.is_mip() {
            return None;
        }
        let table = &mut self.input.solver_mut().mipdata_mut().cliquetable;
        Some((&mut self.presolve_clique_table, table))
    }

    pub(super) fn eliminate_clique_col(&mut self, col: HighsInt) {
        if let Some((state, table)) = self.clique_tables() {
            state.eliminate_col(table, col);
        }
    }

    fn apply_clique_fixings(&mut self, fixings: Vec<CliqueVar>) -> Result {
        for v in fixings {
            let c = v.col() as usize;
            if self.col_deleted[c] {
                continue;
            }
            let value = v.val() as f64;
            let (lo, hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
            if value < lo - self.primal_feastol || value > hi + self.primal_feastol {
                return Result::kPrimalInfeasible;
            }
            checked!(self.change_col_bounds(c, value, value, 0.0, 0.0));
        }
        Result::kOk
    }

    /// `updateCliqueTableFixedCol`
    pub(super) fn update_clique_table_fixed_col(&mut self, c: usize, value: f64) -> Result {
        if self.model().integrality_[c] == HighsVarType::kContinuous || (value != 0.0 && value != 1.0) {
            return Result::kOk;
        }
        let Some((state, table)) = self.clique_tables() else {
            return Result::kOk;
        };
        let mut fixings = Vec::new();
        if !state.fix_col(table, c as HighsInt, value != 0.0, &mut fixings) {
            return Result::kPrimalInfeasible;
        }
        self.apply_clique_fixings(fixings)
    }

    /// `updateCliqueTableSubstituteCol`
    fn update_clique_table_substitute_col(&mut self, subst: usize, stay: usize, offset: f64, scale: f64) -> Result {
        let lp = self.model();
        let is_binary = |c: usize| {
            lp.integrality_[c] != HighsVarType::kContinuous && lp.col_lower_[c] == 0.0 && lp.col_upper_[c] == 1.0
        };
        if !is_binary(subst)
            || !is_binary(stay)
            || !((offset == 0.0 && scale == 1.0) || (offset == 1.0 && scale == -1.0))
        {
            return Result::kOk;
        }
        let Some((state, table)) = self.clique_tables() else {
            return Result::kOk;
        };
        let replacement = CliqueVar::new(stay as HighsInt, (scale == 1.0) as HighsInt);
        let mut fixings = Vec::new();
        if !state.substitute_col(table, subst as HighsInt, replacement, &mut fixings) {
            return Result::kPrimalInfeasible;
        }
        self.apply_clique_fixings(fixings)
    }

    /// `fixColToLower` if `lower`, else `fixColToUpper`
    pub(super) fn fix_col_to_bound(&mut self, stack: &mut HighsPostsolveStack, c: usize, lower: bool) -> Result {
        let lp = self.model();
        let bound = if lower { lp.col_lower_[c] } else { lp.col_upper_[c] };
        if bound.abs() == kHighsInf {
            return Result::kDualInfeasible;
        }
        let cost = lp.col_cost_[c];
        let on = self.start_rule(kPresolveRuleFixedCol as HighsInt);
        let entries = self.get_column_vector(c).map(|v| (v.index(), v.value()));
        let error;
        if lower {
            stack.fixed_col_at_lower(c as HighsInt, bound, cost, entries);
            error = self.error_at_lower(c);
        } else {
            stack.fixed_col_at_upper(c as HighsInt, bound, cost, entries);
            error = self.error_at_upper(c);
        }
        let result = self.remove_fixed_col(c, bound, error);
        self.stop_rule(kPresolveRuleFixedCol as HighsInt, on);
        result
    }

    /// `fixColToZero`
    pub(super) fn fix_col_to_zero(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let cost = self.model().col_cost_[c];
        let on = self.start_rule(kPresolveRuleFixedCol as HighsInt);
        stack.fixed_col_at_zero(c as HighsInt, cost, self.get_column_vector(c).map(|v| (v.index(), v.value())));
        let result = self.remove_fixed_col(c, 0.0, 0.0);
        self.stop_rule(kPresolveRuleFixedCol as HighsInt, on);
        result
    }

    /// `removeFixedCol(col)`
    pub(super) fn remove_col_with_equal_bounds(&mut self, c: usize) -> Result {
        let on = self.start_rule(kPresolveRuleFixedCol as HighsInt);
        // the bounds meet, but singleton_row has not set the new one
        let value = self.model().col_lower_[c];
        let result = self.remove_fixed_col(c, value, self.larger_bound_error(c));
        self.stop_rule(kPresolveRuleFixedCol as HighsInt, on);
        result
    }

    /// `removeFixedCol(col, fixval, error)`: error is that of the value
    pub(super) fn remove_fixed_col(&mut self, c: usize, fixval: f64, error: f64) -> Result {
        self.pass_on_error(c, error);
        checked!(self.update_clique_table_fixed_col(c, fixval));
        // mark the column as deleted first so that it is not registered as
        // singleton column upon removing its non-zeros
        self.mark_col_deleted(c);
        let mut pos = self.colhead[c];
        while pos != -1 {
            let p = pos as usize;
            let r = self.a_row[p] as usize;
            let delta = -HighsCDouble::from(self.a_value[p]) * fixval;
            pos = self.a_next[p];
            self.add_to_row_lower(r, delta);
            self.add_to_row_upper(r, delta);
            self.pass_on_coefficient_error(p, fixval);
            self.unlink(p);
            self.reinsert_equation(r);
        }
        let lp = self.input.model_mut();
        lp.offset_ += lp.col_cost_[c] * fixval;
        lp.col_cost_[c] = 0.0;
        Result::kOk
    }

    /// `substitute(substcol, staycol, offset, scale, row)`
    pub(super) fn substitute(
        &mut self,
        subst: usize,
        stay: usize,
        offset: f64,
        scale: f64,
        row: Option<usize>,
    ) -> Result {
        if scale == 0.0 {
            if let Some(r) = row {
                self.remove_row(r);
            }
            return self.remove_fixed_col(subst, offset, 0.0);
        }
        checked!(self.update_clique_table_substitute_col(subst, stay, offset, scale));
        self.mark_col_deleted(subst);
        let scale_error = self.substitution_error(subst, stay, offset, scale, row);
        let mut offset_magnitude = 0.0;
        let mut offset_rounded = false;
        if let Some(r) = row {
            // the offset is the side of the row divided by a coefficient
            let p = self.find_nonzero(r, subst as HighsInt).unwrap();
            offset_magnitude = self.row_magnitude[r] / self.a_value[p].abs();
            offset_rounded = self.row_rounded[r];
            self.remove_row(r);
        }

        // Preserve explicit integrality, i.e., upgrade implied integral column
        // if it is substituting an integral column
        let lp = self.input.model_mut();
        if lp.integrality_[subst] == HighsVarType::kInteger && lp.integrality_[stay] == HighsVarType::kImplicitInteger {
            lp.integrality_[stay] = HighsVarType::kInteger;
            let mut cursor = self.column_cursor(stay);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                let r = nz.index() as usize;
                self.rowsize_integer[r] += 1;
                self.rowsize_impl_int[r] -= 1;
            }
        }

        // substitute the column in each row where it occurs
        let mut pos = self.colhead[subst];
        while pos != -1 {
            let p = pos as usize;
            let r = self.a_row[p] as usize;
            self.restore_unit(r);
            let val = self.a_value[p];
            let error = scale.abs() * (self.a_error[p] + val.abs() * scale_error);
            // walk to the next position before doing any modifications, because
            // the current position will be deleted in the loop below
            pos = self.a_next[p];
            self.pass_on_coefficient_error(p, offset);
            self.unlink(p);

            // adjust the sides
            let delta = -HighsCDouble::from(val) * offset;
            self.add_to_row_lower(r, delta);
            self.add_to_row_upper(r, delta);
            self.increase_row_magnitude(r, val * offset_magnitude, offset_rounded);

            self.add_to_matrix(r as HighsInt, stay as HighsInt, scale * val, error);
            // check if this is an equation row and it now has a different size
            self.reinsert_equation(r);
        }

        // substitute column in the objective function
        let lp = self.input.model_mut();
        let cost = lp.col_cost_[subst];
        if cost != 0.0 {
            lp.offset_ += cost * offset;
            let error = scale.abs() * (self.cost_error[subst] + cost.abs() * scale_error);
            self.add_to_cost(stay, HighsCDouble::from(scale * cost), error);
            self.input.model_mut().col_cost_[subst] = 0.0;
        }
        Result::kOk
    }
}
