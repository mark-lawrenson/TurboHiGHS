//! Port of the row reductions of `highs/presolve/HPresolve.cpp`: `rowPresolve`,
//! `singletonRow` and `doubletonEq`. The reductions of an inequality with
//! integer columns are in `h_presolve_integer_rows.rs`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{std_max, std_min, stored_bound_error};
use super::h_presolve_utils::{compute_singleton_row_bounds, SingletonRowResult};
use crate::lp_data::h_const::*;
use crate::presolve::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_matrix_slice::PreOrderCursor;
use crate::util::highs_utils::fractionality;

impl HPresolve<'_> {
    /// `checkRowPrimalInfeasible` of `rowPresolve`
    fn misses_sides(&self, r: usize, tolerance: f64) -> bool {
        let row = r as HighsInt;
        let lp = self.model();
        self.implied_row_bounds.get_sum_lower(row, 0.0) > lp.row_upper_[r] + tolerance
            || self.implied_row_bounds.get_sum_upper(row, 0.0) < lp.row_lower_[r] - tolerance
    }

    /// `checkRowRedundant` of `rowPresolve`
    pub(super) fn check_row_redundant(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        if !self.is_redundant(r) {
            return Result::kOk;
        }
        let rule = if self.rowsize[r] != 0 { kPresolveRuleRedundantRow } else { kPresolveRuleEmptyRow };
        let on = self.start_rule(rule as HighsInt);
        stack.redundant_row(r as HighsInt);
        self.remove_row(r);
        self.stop_rule(rule as HighsInt, on);
        self.check_limits(stack)
    }

    /// `rowPresolve`
    pub(super) fn row_presolve(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let row = r as HighsInt;
        debug_assert!(!self.row_deleted[r]);

        // check for primal infeasibility
        if self.misses_sides(r, self.row_tolerance(r)) && self.misses_sides(r, self.term_error(r, -1)) {
            return Result::kPrimalInfeasible;
        }
        // check for dual infeasibility
        let tol = self.options.dual_feasibility_tolerance;
        let lp = self.model();
        if (self.impl_row_dual_lower[r] > tol && lp.row_lower_[r] == -kHighsInf)
            || (self.impl_row_dual_upper[r] < -tol && lp.row_upper_[r] == kHighsInf)
        {
            return Result::kDualInfeasible;
        }
        if self.rowsize[r] == 1 {
            return self.singleton_row(stack, r);
        }
        // check for redundancy
        checked!(self.check_row_redundant(stack, r));
        if self.row_deleted[r] {
            return Result::kOk;
        }
        if self.rowsize_integer[r] != 0 || self.rowsize_impl_int[r] != 0 {
            checked!(self.tighten_unit_ranges(r));
        }
        // check for redundancy again
        checked!(self.check_row_redundant(stack, r));
        if self.row_deleted[r] {
            return Result::kOk;
        }

        // Store original bounds
        let (orig_row_lower, orig_row_upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        // Convert to equality constraint and record for dual postsolve
        if !self.is_equation_row(row) {
            if self.is_implied_equation_at_lower(row) {
                // save source before change_row_upper resets it
                let dual_lower_source_col = self.row_dual_lower_source[r];
                self.change_row_upper(r, orig_row_lower, false);
                stack.implied_equation(row, true, self.get_row_vector(r).map(|nz| (nz.index(), nz.value())));
                if !self.input.is_mip() {
                    checked!(self.check_redundant_bounds(dual_lower_source_col));
                }
            } else if self.is_implied_equation_at_upper(row) {
                // save source before change_row_lower resets it
                let dual_upper_source_col = self.row_dual_upper_source[r];
                self.change_row_lower(r, orig_row_upper, false);
                stack.implied_equation(row, false, self.get_row_vector(r).map(|nz| (nz.index(), nz.value())));
                if !self.input.is_mip() {
                    checked!(self.check_redundant_bounds(dual_upper_source_col));
                }
            }
        }

        // Handle doubleton equations
        let is_equation = self.is_equation_row(row);
        if self.rowsize[r] == 2 && is_equation && self.allow_rule_[kPresolveRuleDoubletonEquation as usize] {
            let row_type = if orig_row_lower == orig_row_upper {
                RowType::kEq
            } else if orig_row_upper != kHighsInf {
                RowType::kLeq
            } else {
                RowType::kGeq
            };
            return self.doubleton_eq(stack, r, row_type);
        }

        if self.rowsize_integer[r] != 0 || self.rowsize_impl_int[r] != 0 {
            if is_equation {
                checked!(self.presolve_integer_equation(stack, r));
            } else {
                checked!(self.presolve_integer_inequality(stack, r));
            }
            if self.row_deleted[r] {
                return Result::kOk;
            }
        }

        if self.allow_rule_[kPresolveRuleForcingRow as usize] {
            let positions = self.get_row_positions(r);
            let (mut min, mut max) = (kHighsInf, -kHighsInf);
            for &p in &positions {
                let val = self.a_value[p].abs();
                min = std_min(min, val);
                max = std_max(max, val);
            }
            let dynamism = HighsCDouble::from(max) / HighsCDouble::from(min);
            // >= inequality
            checked!(self.check_forcing_row(stack, r, &positions, 1.0, dynamism));
            if self.row_deleted[r] {
                return Result::kOk;
            }
            // <= inequality
            checked!(self.check_forcing_row(stack, r, &positions, -1.0, dynamism));
            if self.row_deleted[r] {
                return Result::kOk;
            }
        }

        // update implied bounds of all columns in given row
        checked!(self.update_col_implied_bounds(stack, row));
        // extract variable bound constraints
        self.extract_var_bounds(stack, r);
        self.check_limits(stack)
    }

    /// check if setting variable to opposite bound (with respect to bound used
    /// in calculation of bounds on row activity) makes row infeasible.
    /// this is a special case of bound tightening, but only performed once for
    /// binary variables here (see Suhl, Szymanski: Supernode processing of
    /// mixed-integer models. Comput. Optim. Appl. 3(4): 317-331 (1994)).
    fn tighten_unit_ranges(&mut self, r: usize) -> Result {
        let row = r as HighsInt;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let c = self.a_col[p] as usize;
            let val = self.a_value[p];
            let lp = self.model();
            // skip continuous variables and non-binary variables
            if lp.integrality_[c] == HighsVarType::kContinuous || lp.col_upper_[c] != lp.col_lower_[c] + 1.0 {
                continue;
            }
            for direction in [1.0, -1.0] {
                let lp = self.model();
                let (lower, upper) = (lp.col_lower_[c], lp.col_upper_[c]);
                let offset = val.abs() * (HighsCDouble::from(upper) - HighsCDouble::from(lower));
                let (activity, side) = if direction > 0.0 {
                    (self.implied_row_bounds.get_sum_upper_orig(row, -offset), lp.row_lower_[r])
                } else {
                    (self.implied_row_bounds.get_sum_lower_orig(row, offset), lp.row_upper_[r])
                };
                // continue if row is still feasible
                let is_feasible = |tolerance: f64| direction * activity >= direction * side - tolerance;
                if is_feasible(self.row_tolerance(r)) || is_feasible(self.term_error(r, -1)) {
                    continue;
                }
                // tighten bound
                if direction * val > 0.0 {
                    checked!(self.change_col_lower(c, lower + 1.0, 0.0, 0.0));
                } else {
                    checked!(self.change_col_upper(c, upper - 1.0, 0.0, 0.0));
                }
            }
        }
        Result::kOk
    }

    /// `checkRedundantBounds` of `rowPresolve`: a column singleton whose
    /// bound is implied by the row loses the bound.
    fn check_redundant_bounds(&mut self, col: HighsInt) -> Result {
        let c = col as usize;
        debug_assert!(self.model().col_cost_[c] != 0.0);
        if self.colsize[c] != 1 {
            return Result::kOk;
        }
        if self.model().col_cost_[c] > 0. {
            if self.model().col_lower_[c] > self.impl_col_lower[c] - self.primal_feastol {
                checked!(self.change_col_lower(c, -kHighsInf, 0.0, 0.0));
            }
        } else if self.model().col_upper_[c] < self.impl_col_upper[c] + self.primal_feastol {
            checked!(self.change_col_upper(c, kHighsInf, 0.0, 0.0));
        }
        Result::kOk
    }

    /// `checkForcingRow` of `rowPresolve`
    /// 1. direction =  1 (>=): forcing row if upper bound on constraint activity
    ///                         is equal to row's lower bound
    /// 2. direction = -1 (<=): forcing row if lower bound on constraint activity
    ///                         is equal to row's upper bound
    fn check_forcing_row(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        positions: &[usize],
        direction: f64,
        dynamism: HighsCDouble,
    ) -> Result {
        let row = r as HighsInt;
        let lp = self.model();
        let (side, bound, row_type) = if direction > 0.0 {
            (lp.row_lower_[r], self.implied_row_bounds.get_sum_upper_orig(row, 0.0), RowType::kGeq)
        } else {
            (lp.row_upper_[r], self.implied_row_bounds.get_sum_lower_orig(row, 0.0), RowType::kLeq)
        };
        if direction * side == -kHighsInf || direction * bound == kHighsInf {
            return Result::kOk;
        }
        let slack = (direction * (HighsCDouble::from(bound) - HighsCDouble::from(side))).to_f64();
        // a positive slack leaves the columns room to move away from the bounds
        // they would be fixed at, and however small that room is, a fixing can
        // violate other rows with large coefficients. so only allow a rounding
        // error, and do not scale it by the side: a slack of one ulp of a large
        // side can be real
        if slack > kHighsTiny
            || -slack > std_max((HighsCDouble::from(self.primal_feastol) / dynamism).to_f64(), f64::EPSILON)
        {
            return Result::kOk;
        }

        // the rounding error of the side can hide that a column with a small
        // coefficient has room to move away from its bound
        let room = std_max(slack, 0.0) + std_max(self.side_error(r), self.term_error(r, -1));
        for &p in positions {
            let continuous = lp.integrality_[self.a_col[p] as usize] == HighsVarType::kContinuous;
            let distance = if continuous { self.primal_feastol } else { 1.0 };
            if distance * self.a_value[p].abs() <= room {
                return Result::kOk;
            }
        }

        let num_fixings = positions
            .iter()
            .filter(|&&p| {
                let c = self.a_col[p] as usize;
                if direction * self.a_value[p] > 0.0 {
                    lp.col_upper_[c] <= self.impl_col_upper[c]
                } else {
                    lp.col_lower_[c] >= self.impl_col_lower[c]
                }
            })
            .count();
        if num_fixings != self.rowsize[r] as usize {
            return Result::kOk;
        }

        let on = self.start_rule(kPresolveRuleForcingRow as HighsInt);
        stack.forcing_row(row, positions.iter().map(|&p| (self.a_col[p], self.a_value[p])), side, row_type);
        // already mark the row as deleted, since otherwise it would be
        // registered as changed/singleton in the process of fixing and
        // removing the contained columns
        self.mark_row_deleted(r);
        // store the value that the row forces on each column, since fixing one
        // column can change the bounds of the others via the clique table
        let lp = self.model();
        let forced: Vec<_> = positions
            .iter()
            .map(|&p| {
                let c = self.a_col[p] as usize;
                let at_upper = direction * self.a_value[p] > 0.0;
                (c, at_upper, if at_upper { lp.col_upper_[c] } else { lp.col_lower_[c] })
            })
            .collect();
        for (c, at_upper, value) in forced {
            // the row admits no other value. it is deleted by now, so nothing
            // else would notice that fixing the column at a changed bound
            // violates it
            let lp = self.model();
            if value < lp.col_lower_[c] - self.primal_feastol || value > lp.col_upper_[c] + self.primal_feastol {
                return Result::kPrimalInfeasible;
            }
            checked!(self.fix_col_to_bound(stack, c, !at_upper));
        }
        // now the row might be empty, but not necessarily because the implied
        // column bounds might be implied by other rows in which case we cannot
        // fix the column
        stack.redundant_row(row);

        // if there are any new row singletons, also remove them immediately
        checked!(self.remove_row_singletons(stack));
        self.stop_rule(kPresolveRuleForcingRow as HighsInt, on);
        self.check_limits(stack)
    }

    /// `singletonRow`
    pub(super) fn singleton_row(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let on = self.start_rule(kPresolveRuleSingletonRow as HighsInt);
        let row = r as HighsInt;
        let p = self.rowroot[r] as usize;
        let (col, val) = (self.a_col[p], self.a_value[p]);
        let c = col as usize;
        let row_error = std_max(self.side_error(r), self.term_error(r, col));
        // delete row singleton nonzero directly, we have all information that
        // we need in local variables
        self.mark_row_deleted(r);
        self.unlink(p);

        // check for simple redundancy, compute tightened bounds, and check
        // whether the bounds are equal in tolerances
        let lp = self.model();
        let (row_lower, row_upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        let (col_lower, col_upper) = (lp.col_lower_[c], lp.col_upper_[c]);
        let is_continuous = lp.integrality_[c] == HighsVarType::kContinuous;
        let (mut lb, mut ub, mut lower_tightened, mut upper_tightened) = match compute_singleton_row_bounds(
            val,
            row_lower,
            row_upper,
            col_lower,
            col_upper,
            self.primal_feastol,
            !is_continuous,
            row_error,
        ) {
            SingletonRowResult::kPrimalInfeasible => return Result::kPrimalInfeasible,
            SingletonRowResult::kRedundant => {
                stack.redundant_row(row);
                self.stop_rule(kPresolveRuleSingletonRow as HighsInt, on);
                return self.check_limits(stack);
            }
            SingletonRowResult::kBoundsTightened { lb, ub, lower_tightened, upper_tightened } => {
                (lb, ub, lower_tightened, upper_tightened)
            }
        };
        let (lower_side, upper_side) = if val > 0.0 { (row_lower, row_upper) } else { (row_upper, row_lower) };
        if lower_tightened {
            lb = self.remove_quotient_error(lb, HighsCDouble::from(lower_side), val);
        }
        if upper_tightened {
            ub = self.remove_quotient_error(ub, HighsCDouble::from(upper_side), val);
        }

        // a small coefficient magnifies the rounding error of the side. it must
        // not move the bound of a continuous column of a MIP past a feasible
        // value. the row is removed, so a solution may miss it by a small part of
        // the feasibility tolerance only
        let error = self.side_error(r) / val.abs();
        let mut bound_error = error;
        if self.input.is_mip() && error > self.primal_feastol && is_continuous {
            // error is a multiple of the rounding error. A small part of it
            // covers that, and if it is more than the tolerance, the solution is
            // dropped
            let room = std_min(error, std_max(0.1 * self.primal_feastol, 0.05 * self.side_error(r)) / val.abs());
            bound_error = room;
            if lower_tightened {
                lb = std_max(lb - room, col_lower);
            }
            if upper_tightened {
                ub = std_min(ub + room, col_upper);
            }
            lower_tightened = lb > col_lower;
            upper_tightened = ub < col_upper;
        }

        stack.singleton_row(row, col, val, lower_tightened, upper_tightened);

        // just update bounds (and row activities). a new bound comes with the
        // rounding error of the row
        if lower_tightened {
            checked!(self.change_col_lower(c, lb, bound_error, 0.0));
        }
        // update bounds, or remove as fixed column directly
        if ub == lb {
            if upper_tightened {
                self.col_upper_error[c] = if is_continuous { stored_bound_error(ub, bound_error) } else { 0.0 };
                self.col_upper_value_error[c] = 0.0;
            }
            stack.removed_fixed_col(
                col,
                lb,
                self.model().col_cost_[c],
                self.get_column_vector(c).map(|nz| (nz.index(), nz.value())),
            );
            checked!(self.remove_col_with_equal_bounds(c));
        } else if upper_tightened {
            checked!(self.change_col_upper(c, ub, bound_error, 0.0));
        }

        if !self.col_deleted[c] && self.colsize[c] == 0 {
            let result = self.empty_col(stack, c);
            self.stop_rule(kPresolveRuleSingletonRow as HighsInt, on);
            return result;
        }
        self.stop_rule(kPresolveRuleSingletonRow as HighsInt, on);
        self.check_limits(stack)
    }

    /// `colAtPos1Better` of `doubletonEq`: whether to substitute the column of
    /// the first position
    fn first_of_doubleton_is_better(&self, pos1: usize, pos2: usize) -> bool {
        let (c1, c2) = (self.a_col[pos1] as usize, self.a_col[pos2] as usize);
        let (abs1, abs2) = (self.a_value[pos1].abs(), self.a_value[pos2].abs());
        let (size1, size2) = (self.colsize[c1], self.colsize[c2]);
        let lp = self.model();
        let is_integer = |c: usize| lp.integrality_[c] == HighsVarType::kInteger;
        match (is_integer(c1), is_integer(c2)) {
            (true, true) => {
                // both columns integer. For substitution choose smaller absolute
                // coefficient value, or sparser column if values are equal
                let small = self.options.small_matrix_value;
                if abs1 < abs2 - small {
                    true
                } else if abs2 < abs1 - small {
                    false
                } else {
                    size1 < size2
                }
            }
            // one col is integral, substitute the continuous one
            (true, false) => false,
            (false, true) => true,
            (false, false) => {
                // both columns continuous the one with a larger absolute
                // coefficient value if the difference is more than factor 2, and
                // otherwise the one with fewer nonzeros if those are equal
                if size1 == 1 {
                    true
                } else if size2 == 1 {
                    false
                } else if size1 != size2 && std_max(abs1, abs2) <= 2.0 * std_min(abs1, abs2) {
                    size1 < size2
                } else {
                    abs1 > abs2
                }
            }
        }
    }

    /// `doubletonEq`
    fn doubleton_eq(&mut self, stack: &mut HighsPostsolveStack, r: usize, row_type: RowType) -> Result {
        const RULE: HighsInt = kPresolveRuleDoubletonEquation as HighsInt;
        let on = self.start_rule(RULE);
        let mip = self.input.is_mip();
        let feastol = self.primal_feastol;
        let pos1 = self.rowroot[r] as usize;
        let pos2 = if self.ar_right[pos1] != -1 { self.ar_right[pos1] } else { self.ar_left[pos1] } as usize;
        let (subst_pos, stay_pos) =
            if self.first_of_doubleton_is_better(pos1, pos2) { (pos1, pos2) } else { (pos2, pos1) };
        let (subst, stay) = (self.a_col[subst_pos] as usize, self.a_col[stay_pos] as usize);
        let (subst_coef, mut stay_coef) = (self.a_value[subst_pos], self.a_value[stay_pos]);

        // else a feasible point can miss a row by more than the tolerance after
        // the substitution
        if self.is_tiny_in_row(r, subst_coef) || !self.row_error_fits(r, subst, subst_coef) {
            self.stop_rule(RULE, on);
            return Result::kOk;
        }

        let lp = self.model();
        let mut rhs = lp.row_upper_[r];
        if lp.integrality_[subst] == HighsVarType::kInteger && lp.integrality_[stay] == HighsVarType::kInteger {
            // check integrality conditions. the ratio of the coefficients must
            // be integral as well, since any ratio passes a test with a
            // tolerance as large as subst_coef
            let ratio = (stay_coef / subst_coef).quick_round();
            let change = (HighsCDouble::from(subst_coef) * ratio - stay_coef).to_f64();
            if !self.is_integral(stay_coef, 1.0 / subst_coef) {
                self.stop_rule(RULE, on);
                return Result::kOk;
            }
            let round_coef = ratio * subst_coef;

            // the side must be a multiple of subst_coef. if it misses one by no
            // more than what rounding the ratio hides over the bounds of the
            // column, a point of the row can still exist
            let round_rhs = (rhs / subst_coef).quick_round() * subst_coef;
            let miss = (rhs - round_rhs).abs();
            let hidden = if change == 0.0 {
                0.0
            } else {
                change.abs() * std_max(lp.col_lower_[stay].abs(), lp.col_upper_[stay].abs())
            };
            if miss > self.row_tolerance(r) + hidden {
                return Result::kPrimalInfeasible;
            }
            if miss > self.row_tolerance(r) {
                self.stop_rule(RULE, on);
                return Result::kOk;
            }
            stay_coef = round_coef;
            rhs = round_rhs;
        }

        if !self.substitution_is_accurate(subst, stay, rhs / subst_coef, -stay_coef / subst_coef, Some(r)) {
            self.stop_rule(RULE, on);
            return Result::kOk;
        }

        let lp = self.model();
        let (old_stay_lower, old_stay_upper) = (lp.col_lower_[stay], lp.col_upper_[stay]);
        let (subst_lower, subst_upper) = (lp.col_lower_[subst], lp.col_upper_[subst]);
        // if the coefficients have the opposite sign, the implied lower bound of
        // the stay column is computed from the lower bound of the substituted
        // column
        let opposite_sign = subst_coef.is_sign_negative() != stay_coef.is_sign_negative();
        let (bound_for_lower, bound_for_upper) =
            if opposite_sign { (subst_lower, subst_upper) } else { (subst_upper, subst_lower) };
        let implied = |bound: f64, infinite: f64| {
            let implied = if bound.abs() == kHighsInf {
                infinite
            } else {
                ((HighsCDouble::from(rhs) - subst_coef * bound) / stay_coef).to_f64()
            };
            self.remove_quotient_error(implied, rhs - HighsCDouble::from(subst_coef) * bound, stay_coef)
        };
        let mut stay_impl_lower = implied(bound_for_lower, -kHighsInf);
        let mut stay_impl_upper = implied(bound_for_upper, kHighsInf);

        // a small coefficient magnifies the rounding error of the side. it must
        // not round the bound of an integer column past an integer, or move that
        // of any column of a MIP past a feasible value
        let stay_error = std_max(
            std_max(self.side_error(r), self.term_errors(r).coefficients),
            subst_coef.abs() * std_max(self.col_lower_error[subst], self.col_upper_error[subst]),
        ) / stay_coef.abs();
        if lp.integrality_[stay] != HighsVarType::kContinuous {
            let tolerance = std_max(feastol, stay_error);
            stay_impl_lower = (stay_impl_lower - tolerance).quick_ceil();
            stay_impl_upper = (stay_impl_upper + tolerance).quick_floor();
        } else if mip {
            if stay_error > feastol {
                stay_impl_lower -= stay_error;
                stay_impl_upper += stay_error;
            }
        } else {
            // an LP uses the bounds as they are, but one that crosses the other
            // bound of the column by no more than that error doesn't prove
            // infeasibility
            if stay_impl_lower > old_stay_upper + feastol && stay_impl_lower <= old_stay_upper + stay_error {
                stay_impl_lower = old_stay_upper;
            }
            if stay_impl_upper < old_stay_lower - feastol && stay_impl_upper >= old_stay_lower - stay_error {
                stay_impl_upper = old_stay_lower;
            }
        }

        // in a MIP, a bound can count as infinite by now. pass it on as such, as
        // when a model is loaded. next to a finite one, the activity of a row
        // would lose all its other terms
        if mip {
            let mut dropped = false;
            if stay_impl_lower <= -self.options.infinite_bound {
                dropped |= bound_for_lower.is_finite() && old_stay_lower == -kHighsInf;
                stay_impl_lower = -kHighsInf;
            }
            if stay_impl_upper >= self.options.infinite_bound {
                dropped |= bound_for_upper.is_finite() && old_stay_upper == kHighsInf;
                stay_impl_upper = kHighsInf;
            }
            if dropped {
                self.input.solver_mut().mipdata_mut().dropped_bound = true;
            }
        }

        // possibly tighten bounds of the column that stays. a bound that is not
        // tightened lets the substituted column miss its own bound by the
        // difference times the ratio of the coefficients, so allow the
        // feasibility tolerance for both columns
        let bound_tol = feastol * std_min(1.0, (subst_coef / stay_coef).abs());
        let lower_tightened = stay_impl_lower > old_stay_lower + bound_tol;
        let upper_tightened = stay_impl_upper < old_stay_upper - bound_tol;
        let stay_value_error = (subst_coef / stay_coef).abs()
            * std_max(self.col_lower_value_error[subst], self.col_upper_value_error[subst]);
        if lower_tightened {
            checked!(self.change_col_lower(stay, stay_impl_lower, stay_error, stay_value_error));
        }
        if upper_tightened {
            checked!(self.change_col_upper(stay, stay_impl_upper, stay_error, stay_value_error));
        }

        stack.doubleton_equation(
            r as HighsInt,
            subst as HighsInt,
            stay as HighsInt,
            subst_coef,
            stay_coef,
            rhs,
            subst_lower,
            subst_upper,
            self.model().col_cost_[subst],
            lower_tightened,
            upper_tightened,
            row_type,
            self.get_column_vector(subst).map(|nz| (nz.index(), nz.value())),
        );

        // finally modify matrix. if the column that stays is fixed, the equation
        // only gives the other one its value, so remove it at that value. a
        // substitution would move the sides of the other rows by their
        // coefficients times rhs / subst_coef, which can be far larger than the
        // value, and removing the fixed column would move them back. the sides
        // would keep the rounding error, and a small coefficient or the scaling
        // of a row to integers can magnify it beyond the tolerance. an LP keeps
        // the substitution, because the dual postsolve of the equation relies on
        // it
        let mut offset = rhs / subst_coef;
        let mut scale = -stay_coef / subst_coef;
        let lp = self.model();
        if mip && lp.col_lower_[stay] == lp.col_upper_[stay] {
            offset = ((rhs - HighsCDouble::from(stay_coef) * lp.col_lower_[stay]) / subst_coef).to_f64();
            // the value may miss an integer or a bound by the rounding error of
            // the sides. the other rows must not see that. but a value within
            // the bounds can be right however close it is to one, and other rows
            // can multiply it. a value that equals a bound can still be off it by
            // the rounding error of the equation. only integers that nothing was
            // rounded to have none
            let error = std_min(feastol, self.side_error(r) / subst_coef.abs());
            let exact = !lp.has_rounded_integer_
                && self.row_magnitude[r] == 0.0
                && rhs == rhs.quick_floor()
                && subst_coef == subst_coef.quick_floor()
                && stay_coef == stay_coef.quick_floor();
            // the value has the error of the column that stays as well, which
            // can be far larger than that of the equation. the bounds of that
            // column meet, and the value of either can be the wrong one
            let stay_value_miss =
                (stay_coef / subst_coef).abs() * std_max(self.error_at_lower(stay), self.error_at_upper(stay));
            if lp.integrality_[subst] != HighsVarType::kContinuous && fractionality(offset, None) <= feastol {
                offset = offset.quick_round();
            } else if offset <= subst_lower && offset >= subst_lower - error {
                offset = subst_lower;
                if !exact {
                    self.pass_on_side_error(r, subst, subst_coef, true);
                }
                self.pass_on_error(subst, self.error_at_lower(subst));
                self.pass_on_error(subst, stay_value_miss);
            } else if offset >= subst_upper && offset <= subst_upper + error {
                offset = subst_upper;
                if !exact {
                    self.pass_on_side_error(r, subst, subst_coef, true);
                }
                self.pass_on_error(subst, self.error_at_upper(subst));
                self.pass_on_error(subst, stay_value_miss);
            } else {
                self.pass_on_side_error(r, subst, subst_coef, false);
                self.pass_on_error(subst, (stay_coef / subst_coef).abs() * self.larger_bound_error(stay));
            }
            scale = 0.0;
        }
        checked!(self.substitute(subst, stay, offset, scale, Some(r)));

        self.stop_rule(RULE, on);

        // since a column was deleted we might have new row singletons which we
        // immediately remove
        checked!(self.remove_row_singletons(stack));
        self.check_limits(stack)
    }

    /// The simple probing on a single equation of `rowPresolve`: returns the
    /// stored row, the position of the binary column that replaces all others,
    /// and what the tests let the row miss. See section 3.6 "Simple probing on a single
    /// equation", Achterberg et al., Presolve Reductions in Mixed Integer
    /// Programming, INFORMS Journal on Computing 32(2):473-506.
    fn find_probing_column(&mut self, r: usize) -> Option<(Vec<usize>, usize, f64)> {
        let row = r as HighsInt;
        let small = self.options.small_matrix_value;
        let row_upper = self.model().row_upper_[r];
        let implied_lower = self.implied_row_bounds.get_sum_lower(row, 0.0);
        let implied_upper = self.implied_row_bounds.get_sum_upper(row, 0.0);
        if implied_lower == -kHighsInf
            || implied_upper == kHighsInf
            || (implied_lower + implied_upper - 2.0 * row_upper).abs() > small
        {
            return None;
        }
        let bin_coef = (implied_upper - row_upper).abs();
        let positions = self.get_row_positions(r);
        // find a binary variable that implies all other variables to be fixed
        // when it sits at one of its bounds
        let lp = self.model();
        let bin = positions.iter().copied().find(|&p| {
            let c = self.a_col[p] as usize;
            (self.a_value[p].abs() - bin_coef).abs() <= small
                && lp.integrality_[c] == HighsVarType::kInteger
                && (lp.col_upper_[c] - lp.col_lower_[c] - 1.0).abs() <= self.primal_feastol
        })?;
        // the row does not fix a column whose coefficient is tiny, or not much
        // larger than what the two tests above let the row miss
        let mut min_coef = kHighsInf;
        for &p in &positions {
            let c = self.a_col[p] as usize;
            if lp.col_lower_[c] != lp.col_upper_[c] {
                min_coef = std_min(min_coef, self.a_value[p].abs());
            }
        }
        let miss = (implied_lower + implied_upper - 2.0 * row_upper).abs()
            + (self.a_value[bin].abs() - (implied_upper - row_upper).abs()).abs();
        if self.is_tiny_in_row(r, min_coef) || miss > self.primal_feastol * min_coef {
            return None;
        }
        // the row is removed with the other columns, so either all are
        // substituted or none
        let bin_col = self.a_col[bin];
        for &p in &positions {
            let col = self.a_col[p];
            let c = col as usize;
            if col == bin_col || self.model().col_lower_[c] == self.model().col_upper_[c] {
                continue;
            }
            let bounds = self.var_bounds(col);
            let lower = self.implied_row_bounds.get_impl_var_lower(row, bounds);
            let upper = self.implied_row_bounds.get_impl_var_upper(row, bounds);
            if !self.substitution_is_accurate(c, bin_col as usize, lower, upper - lower, None) {
                return None;
            }
        }
        // the tests above splay the tree of the row, so its order can be another one
        // than that of the stored row by now
        Some((positions, bin, miss))
    }

    /// Substitutes all columns of an equation by the binary one at position
    /// `bin`.
    fn probe_single_equation(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        positions: &[usize],
        bin: usize,
        miss: f64,
    ) -> Result {
        let row = r as HighsInt;
        let bin_col = self.a_col[bin];
        let bin_coef = self.a_value[bin];
        // Snapshot bounds as they may change when removing or substituting a
        // column, which would make future substitutions invalid
        let bounds: Vec<_> = positions
            .iter()
            .map(|&p| {
                let bounds = self.var_bounds(self.a_col[p]);
                (
                    self.implied_row_bounds.get_impl_var_lower(row, bounds),
                    self.implied_row_bounds.get_impl_var_upper(row, bounds),
                )
            })
            .collect();
        for (&p, (lower, upper)) in positions.iter().zip(bounds) {
            let col = self.a_col[p];
            // skip binary column
            if col == bin_col {
                continue;
            }
            // Use eliminate_col rather than substitute_col to avoid cascading
            // clique fixings that could corrupt this loop
            self.eliminate_clique_col(col);
            let c = col as usize;
            let fixed = self.model().col_lower_[c];
            if fixed == self.model().col_upper_[c] {
                stack.removed_fixed_col(col, fixed, 0., []);
                checked!(self.remove_col_with_equal_bounds(c));
                continue;
            }
            // the column gets the values of its bounds, but the row can ask for
            // values that differ from them by the miss
            if self.model().integrality_[c] == HighsVarType::kContinuous {
                self.pass_on_error(c, miss / self.a_value[p].abs() + self.larger_bound_error(c));
            }
            // binary at its upper bound -> the column is at the bound that
            // contributes to the minimal activity if the binary coefficient is
            // positive, and the other way round
            let same_sign = bin_coef.is_sign_negative() == self.a_value[p].is_sign_negative();
            let bound = if same_sign { upper } else { lower };
            let scale = if same_sign { lower - upper } else { -(lower - upper) };
            let offset = bound - self.model().col_lower_[bin_col as usize] * scale;
            stack.doubleton_equation(-1, col, bin_col, 1., -scale, offset, lower, upper, 0., false, false, RowType::kEq, []);
            checked!(self.substitute(c, bin_col as usize, offset, scale, None));
        }
        self.remove_row(r);
        checked!(self.check_limits(stack));
        self.remove_row_singletons(stack)
    }

    /// The part of `rowPresolve` for equations with integer columns.
    fn presolve_integer_equation(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        if let Some((positions, bin, miss)) = self.find_probing_column(r) {
            return self.probe_single_equation(stack, r, &positions, bin, miss);
        }
        if self.rowsize_integer[r] + self.rowsize_impl_int[r] < self.rowsize[r] - 1 {
            return Result::kOk;
        }
        let small = self.options.small_matrix_value;
        let row_upper = self.model().row_upper_[r];
        let positions = self.get_row_positions(r);
        let mut continuous = None;
        let mut values = Vec::with_capacity(positions.len());
        for &p in &positions {
            if self.model().integrality_[self.a_col[p] as usize] == HighsVarType::kContinuous {
                continuous = Some((self.a_col[p] as usize, self.a_value[p]));
                continue;
            }
            values.push(self.a_value[p]);
        }
        let is_integral_row = |h: &Self, int_scale: f64| {
            positions.iter().all(|&p| {
                continuous.is_some_and(|(c, _)| h.a_col[p] as usize == c) || h.is_integral(h.a_value[p], int_scale)
            })
        };

        if let Some((c, coef)) = continuous {
            values.push(row_upper);
            let int_scale = HighsIntegers::integral_scale(&values, small, small);
            if int_scale == 0.0 || !(int_scale <= 1e3) || !is_integral_row(self, int_scale) {
                return Result::kOk;
            }
            // the column is a multiple of scale only as far as the side is one of
            // 1 / int_scale. integral_scale allows for a small miss. a side also
            // has the rounding error of its decimals, and a larger one if
            // presolve has changed it. a small coefficient magnifies them in the
            // column
            let mut miss =
                std_max(fractionality(row_upper * int_scale, None) / int_scale, kHighsMacheps * row_upper.abs());
            if self.row_magnitude[r] != 0.0 {
                miss = std_max(miss, self.side_error(r));
            }
            if !(miss <= self.primal_feastol * coef.abs()) {
                return Result::kOk;
            }
            let scale = 1.0 / (coef * int_scale).abs();
            if scale == 1.0 {
                return Result::kOk;
            }
            // transform continuous column x to implicit integer z with
            // x = scale * z
            checked!(self.transform_column(stack, c, scale, 0.0));

            // a scale below 1 magnifies the rounding errors in the bounds of the
            // column, and they must not round a bound past an integer. so move a
            // bound to an integer that is off by no more than 1e-9 in the units
            // before scaling, unless that changes the activity of the equation by
            // more than the tolerance. do the same for the implied bounds, since
            // the activities of the rows depend on them
            let feastol = self.primal_feastol;
            let integral_tol = std_min(1e-9 / scale, feastol * int_scale);
            let is_rounding_error = |bound: f64| {
                let error = fractionality(bound, None);
                error > feastol && error <= integral_tol
            };
            let col = c as HighsInt;
            if is_rounding_error(self.impl_col_lower[c]) {
                self.change_impl_col_lower(col, self.impl_col_lower[c].quick_round(), self.col_lower_source[c]);
            }
            if is_rounding_error(self.impl_col_upper[c]) {
                self.change_impl_col_upper(col, self.impl_col_upper[c].quick_round(), self.col_upper_source[c]);
            }
            let lower = self.model().col_lower_[c];
            if is_rounding_error(lower) {
                checked!(self.change_col_lower(c, lower.quick_round(), 0.0, 0.0));
            }
            let upper = self.model().col_upper_[c];
            if is_rounding_error(upper) {
                checked!(self.change_col_upper(c, upper.quick_round(), 0.0, 0.0));
            }
            checked!(self.convert_implied_integer(c, None, true));
            if int_scale != 1.0 {
                self.scale_to_integral(r, &positions, int_scale);
            }
            return Result::kOk;
        }

        let int_scale = HighsIntegers::integral_scale(&values, small, small);
        if int_scale != 0.0 && int_scale <= 1e3 && is_integral_row(self, int_scale) {
            return self.reduce_modulo(stack, r, positions, int_scale);
        } else if int_scale != 0.0 {
            self.round_sides_to_multiples(r, &positions, int_scale);
        }
        Result::kOk
    }

    /// If all columns of an equation but one have a common divisor, that one
    /// has a fixed residue. Then scales the equation to integers.
    fn reduce_modulo(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        mut positions: Vec<usize>,
        mut int_scale: f64,
    ) -> Result {
        // the scale magnifies the rounding error of the side as well
        let rhs = self.model().row_upper_[r] * int_scale;
        let fraction = fractionality(rhs, None);
        if fraction > self.rounding_tolerance(r, int_scale) {
            return Result::kPrimalInfeasible;
        }
        let rhs = rhs.quick_round();

        let mut candidate = None;
        let mut d = 0i64;
        for (i, &p) in positions.iter().enumerate() {
            let coef = (int_scale * self.a_value[p]).quick_round().abs() as i64;
            let new_gcd = if d == 0 { coef } else { HighsIntegers::gcd(coef, d) };
            if new_gcd == 1 {
                // adding this variable would set the gcd to 1, therefore it must
                // be our candidate x1 for substitution. If another candidate
                // already exists no reduction is possible except for scaling the
                // equation
                if candidate.is_some() {
                    candidate = None;
                    break;
                }
                candidate = Some(i);
            } else {
                d = new_gcd;
            }
        }

        // the residue of the right hand side must be known in spite of its
        // rounding error: no other integer is within that error, or the side is
        // an integer below 2^52, where an error would show as a fraction. and a
        // product of two residues must fit into 64 bits
        let known_rhs = fraction + self.side_error(r) * int_scale < 1.0
            || (fraction == 0.0 && self.side_magnitude(r) * int_scale < 4503599627370496.0);
        if !known_rhs || d > i32::MAX as i64 {
            candidate = None;
        }

        if let Some(i) = candidate {
            let p = positions[i];
            let col = self.a_col[p];
            let c = col as usize;
            // we can substitute x1 = d * z + b, with b = a1^-1 rhs (mod d). a
            // double cannot hold this product if the right hand side is large, so
            // compute b in integers from the residue of rhs
            let mut b = 0.0;
            let rhs_mod = HighsIntegers::mod_i64(rhs as i64, d);
            if rhs_mod != 0 {
                // compute the modular multiplicative inverse a1^-1 (mod d)
                let a1 = HighsIntegers::mod_i64((int_scale * self.a_value[p]).quick_round() as i64, d);
                let a1_inverse = HighsIntegers::modular_inverse(a1, d);
                b = HighsIntegers::mod_i64(a1_inverse * rhs_mod, d) as f64;
            }
            let d = d as f64;
            // round the bounds of z. since x1 is integral, a bound that is not
            // integral is off by at least 1 / d, which can be less than the
            // feasibility tolerance
            let tolerance = std_min(self.primal_feastol, 0.5 / d);
            let z_lower = ((self.model().col_lower_[c] - b) / d - tolerance).quick_ceil();
            let z_upper = ((self.model().col_upper_[c] - b) / d + tolerance).quick_floor();
            if z_lower == z_upper {
                // z is fixed, so directly fix x1 instead of first substituting
                // with d * z + b.
                let fixed = z_lower * d + b;
                checked!(self.change_col_bounds(c, fixed, fixed, 0.0, 0.0));
                stack.removed_fixed_col(
                    col,
                    fixed,
                    self.model().col_cost_[c],
                    self.get_column_vector(c).map(|nz| (nz.index(), nz.value())),
                );
                checked!(self.remove_col_with_equal_bounds(c));
                positions.remove(i);
            } else {
                checked!(self.change_col_bounds(c, z_lower * d + b, z_upper * d + b, 0.0, 0.0));
                checked!(self.transform_column(stack, c, d, b));
            }
            int_scale /= d;
        }

        // also round the side if it is integral only within its rounding error.
        // integral points would miss it by more than the tolerance
        if int_scale != 1.0 || fractionality(self.model().row_upper_[r], None) > self.primal_feastol {
            self.scale_to_integral(r, &positions, int_scale);
        }
        Result::kOk
    }
}
