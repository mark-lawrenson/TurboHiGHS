//! Port of `highs/presolve/HPresolveDualFixing.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{std_max, std_min};
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_matrix_slice::PreOrderCursor;

impl HPresolve<'_> {
    /// `roundingAllowance` lambda: allowance for rounding errors in a row side or
    /// bound. it never exceeds the feasibility tolerance. a miss within that
    /// tolerance must not count as redundant or implied here: fixing or
    /// substituting a column on the strength of it can violate another row or bound
    /// by far more
    fn rounding_allowance(&self, value: f64) -> f64 {
        std_min(self.primal_feastol, 5e-15 * std_max(1.0, value.abs()))
    }

    /// `isRedundantUpToRounding` lambda
    fn is_redundant_up_to_rounding(&self, row: HighsInt) -> bool {
        let lp = self.model();
        let (lower, upper) = (lp.row_lower_[row as usize], lp.row_upper_[row as usize]);
        (lower == -kHighsInf
            || self.implied_row_bounds.get_sum_lower(row, 0.) >= lower - self.rounding_allowance(lower))
            && (upper == kHighsInf
                || self.implied_row_bounds.get_sum_upper(row, 0.) <= upper + self.rounding_allowance(upper))
    }

    pub(super) fn dual_fixing(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let on = self.start_rule(kPresolveRuleDualFixing as HighsInt);
        let result = self.dual_fixing_locks(stack, c);
        self.stop_rule(kPresolveRuleDualFixing as HighsInt, on);
        result
    }

    fn dual_fixing_locks(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let lp = self.model();
        let (lb, ub, cost) = (lp.col_lower_[c], lp.col_upper_[c], lp.col_cost_[c]);
        if lb == ub {
            return Result::kOk;
        }
        let mut down = (cost < 0.) as usize;
        let mut up = (cost > 0.) as usize;
        let (mut down_row, mut up_row) = (-1, -1);
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let lhs = lp.row_lower_[r] != -kHighsInf;
            let rhs = lp.row_upper_[r] != kHighsInf;
            if if nz.value() > 0. { lhs } else { rhs } {
                down += 1;
                down_row = nz.index();
            }
            if if nz.value() > 0. { rhs } else { lhs } {
                up += 1;
                up_row = nz.index();
            }
            if up > 1 && down > 1 {
                break;
            }
        }
        let tol = self.options.dual_feasibility_tolerance;
        if down == 0 || up == 0 {
            if down == 0 {
                if cost > tol || lb > -kHighsInf {
                    return self.fix_col_to_bound(stack, c, true);
                }
            } else if cost < -tol || ub < kHighsInf {
                return self.fix_col_to_bound(stack, c, false);
            }
            return Result::kOk;
        }
        let single_down = down == 1 && down_row != -1;
        let single_up = up == 1 && up_row != -1;
        if single_down || single_up {
            let is_equation = |row: HighsInt| self.model().row_lower_[row as usize] == self.model().row_upper_[row as usize];
            let equation_row = if single_down && is_equation(down_row) {
                down_row
            } else if single_up && is_equation(up_row) {
                up_row
            } else {
                -1
            };
            if equation_row != -1 && !self.single_equation_checked[equation_row as usize] {
                let r = equation_row as usize;
                checked!(self.handle_single_equation(stack, r));
                debug_assert!(!self.row_deleted[r]);
                self.single_equation_checked[r] = true;
                let mut cursor = PreOrderCursor::new(self.rowroot[r]);
                while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                    self.col_in_checked_equation[self.a_col[p] as usize] = true;
                }
                if self.col_deleted[c] {
                    return Result::kOk;
                }
            } else if self.input.is_mip() && lb != -kHighsInf && ub != kHighsInf {
                // try substitution
                if single_down {
                    checked!(self.substitute_col(stack, c, down_row as usize, 1, ub, lb));
                    if self.col_deleted[c] {
                        return Result::kOk;
                    }
                }
                if single_up {
                    checked!(self.substitute_col(stack, c, up_row as usize, -1, lb, ub));
                    if self.col_deleted[c] {
                        return Result::kOk;
                    }
                }
            }
        }
        // try to strengthen bounds. the reductions above can have changed them
        let lp = self.model();
        let (lb, ub, cost) = (lp.col_lower_[c], lp.col_upper_[c], lp.col_cost_[c]);
        for dir in [1., -1.] {
            if dir * cost < 0. {
                continue;
            }
            let current = if dir > 0. { ub } else { lb };
            // compute worst-case bounds (dir = 1: lower bound, dir = -1: upper
            // bound). once the bound reaches the current one within the tolerance
            // below, no further row can make it tighter
            let stop = dir * current - self.primal_feastol;
            let col = c as HighsInt;
            let mut bound = if dir > 0. {
                self.compute_worst_case_lower_bound(col, -1, kHighsInf, 0, stop)
            } else {
                -self.compute_worst_case_upper_bound(col, -1, kHighsInf, 0, stop)
            };
            if bound != -kHighsInf
                && (bound >= dir * current - self.primal_feastol || bound.abs() > self.primal_feastol / kHighsTiny)
            {
                continue;
            }
            let other = if dir > 0. { lb } else { -ub };
            bound = std_max(bound, other);
            if bound < dir * current - self.primal_feastol {
                if bound == other {
                    return self.fix_col_to_bound(stack, c, dir > 0.);
                }
                if self.model().integrality_[c] != HighsVarType::kContinuous {
                    return self.change_col_bound(c, dir * bound, dir < 0.);
                }
            }
            break;
        }
        Result::kOk
    }

    /// The `substituteCol` lambda of `HPresolve::dualFixing`: substitute `col`
    /// by a binary column of `row` whose upper bound implies `col`'s bound.
    fn substitute_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        col: usize,
        row: usize,
        direction: HighsInt,
        col_bound: f64,
        other_col_bound: f64,
    ) -> Result {
        debug_assert!(self.model().col_lower_[col] != -kHighsInf && self.model().col_upper_[col] != kHighsInf);
        // bounds that differ by a rounding error only are both implied up to
        // rounding below. the binary could then move the column to the wrong one,
        // and violate a row
        if (col_bound - other_col_bound).abs() <= self.rounding_allowance(col_bound) {
            return Result::kOk;
        }
        const MAX_SUBST_ROW_SIZE: HighsInt = 1000;
        if self.rowsize_integer[row] == 0 || self.rowsize[row] > MAX_SUBST_ROW_SIZE {
            return Result::kOk;
        }
        // check lhs and rhs for finiteness
        let lhs_finite = self.model().row_lower_[row] != -kHighsInf;
        let rhs_finite = self.model().row_upper_[row] != kHighsInf;
        if lhs_finite && rhs_finite {
            // Row cannot be redundant if the column to be substituted can
            // account for all row activity
            let pos = self.find_nonzero(row, col as HighsInt).expect("column is in the row");
            let col_coef = self.a_value[pos];
            let lp = self.model();
            let activity_range = col_coef.abs() * (HighsCDouble::from(lp.col_upper_[col]) - lp.col_lower_[col]);
            if activity_range > HighsCDouble::from(lp.row_upper_[row]) - lp.row_lower_[row] + 2.0 * self.primal_feastol {
                return Result::kOk;
            }
        }

        // the residual activities checked below exclude one binary column, so
        // they are least restrictive for its largest positive (upper side) and
        // most negative (lower side) coefficient. skip the row if even those
        // cannot make it redundant, by a margin far above the rounding error of
        // the residuals
        if rhs_finite || lhs_finite {
            let lp = self.model();
            let is_binary =
                |j: usize| lp.integrality_[j] == HighsVarType::kInteger && lp.col_lower_[j] == 0.0 && lp.col_upper_[j] == 1.0;
            let mut max_coef = 0.0f64;
            let mut min_coef = 0.0f64;
            for nz in self.get_row_vector(row) {
                let j = nz.index() as usize;
                if j == col || !is_binary(j) {
                    continue;
                }
                max_coef = max_coef.max(nz.value());
                min_coef = min_coef.min(nz.value());
            }
            let r = row as HighsInt;
            let bounds = &self.implied_row_bounds;
            let upper_side_kept = || {
                if bounds.get_num_inf_sum_upper_orig(r) > 0 {
                    return true;
                }
                let max_act = bounds.get_sum_upper_orig(r, 0.0);
                max_act - max_coef > lp.row_upper_[row] + self.primal_feastol + 1e-9 * (1.0 + max_act.abs() + max_coef)
            };
            let lower_side_kept = || {
                if bounds.get_num_inf_sum_lower_orig(r) > 0 {
                    return true;
                }
                let min_act = bounds.get_sum_lower_orig(r, 0.0);
                min_act - min_coef < lp.row_lower_[row] - self.primal_feastol - 1e-9 * (1.0 + min_act.abs() - min_coef)
            };
            if (rhs_finite && upper_side_kept()) || (lhs_finite && lower_side_kept()) {
                return Result::kOk;
            }
        }

        // storeRow / getStoredRow: findNonzero below splays the row
        let stored: Vec<(HighsInt, f64)> =
            self.get_row_positions(row).into_iter().map(|p| (self.a_col[p], self.a_value[p])).collect();
        for (index, value) in stored {
            // skip column index that was passed to this lambda
            if index == col as HighsInt {
                continue;
            }
            let i = index as usize;
            // only consider non-fixed binary variables
            if self.model().integrality_[i] != HighsVarType::kInteger
                || self.model().col_lower_[i] != 0.0
                || self.model().col_upper_[i] != 1.0
            {
                continue;
            }
            // skip binary variable if setting it to its lower bound does not
            // make the row redundant
            let row_upper = self.model().row_upper_[row];
            let row_lower = self.model().row_lower_[row];
            if (rhs_finite
                && self.implied_row_bounds.get_residual_sum_upper_orig(
                    row as HighsInt,
                    self.var_bounds(index),
                    value,
                    None,
                    -kHighsInf,
                    -kHighsInf,
                ) > row_upper + self.rounding_allowance(row_upper))
                || (lhs_finite
                    && self.implied_row_bounds.get_residual_sum_lower_orig(
                        row as HighsInt,
                        self.var_bounds(index),
                        value,
                        None,
                        -kHighsInf,
                        -kHighsInf,
                    ) < row_lower - self.rounding_allowance(row_lower))
            {
                continue;
            }
            // now compute the implied lower bound (direction = 1) or implied
            // upper bound (direction = -1) provided that the binary variable is
            // set to its upper bound.
            let bin_upper = self.model().col_upper_[i];
            let best_bound = if direction > 0 {
                self.compute_implied_lower_bound(col as HighsInt, index, bin_upper, 0)
            } else {
                -self.compute_implied_upper_bound(col as HighsInt, index, bin_upper, 0)
            };
            // check if lower / upper bound is implied
            if best_bound >= direction as f64 * col_bound - self.rounding_allowance(col_bound) {
                // substitute variable
                let offset = other_col_bound;
                let scale = col_bound - other_col_bound;
                if !self.substitution_is_accurate(col, i, offset, scale, None) {
                    continue;
                }
                let (lower, upper) = (self.model().col_lower_[col], self.model().col_upper_[col]);
                stack.doubleton_equation(
                    -1,
                    col as HighsInt,
                    index,
                    1.0,
                    -scale,
                    offset,
                    lower,
                    upper,
                    0.0,
                    false,
                    false,
                    RowType::kEq,
                    [],
                );
                checked!(self.substitute(col, i, offset, scale, None));
                checked!(self.check_limits(stack));
                break;
            }
        }
        Result::kOk
    }

    fn handle_single_equation(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let lp = self.model();
        let check_column = |c: usize, d: f64| {
            if d * lp.col_cost_[c] < 0. {
                return false;
            }
            for nz in self.get_column_vector(c) {
                let i = nz.index() as usize;
                if i == r {
                    continue;
                }
                // skip redundant rows
                if self.is_redundant_up_to_rounding(nz.index()) {
                    continue;
                }
                let (lo, hi) = (lp.row_lower_[i], lp.row_upper_[i]);
                if lo != -kHighsInf && hi != kHighsInf {
                    return false;
                }
                let sign = if lo == -kHighsInf && hi != kHighsInf { 1. } else { -1. };
                if d * sign * nz.value() < 0. {
                    return false;
                }
            }
            true
        };
        let mut entries = Vec::with_capacity(self.rowsize[r] as usize);
        for nz in self.get_row_vector(r) {
            let (c, v) = (nz.index() as usize, nz.value());
            let mark = if check_column(c, v.signum()) {
                1.
            } else if check_column(c, -v.signum()) {
                -1.
            } else {
                0.
            };
            entries.push((c, v, mark));
        }
        'direction: for d in [1., -1.] {
            if !entries.iter().any(|&(_, _, m)| d * m < 0.) {
                continue;
            }
            let mut activity = [HighsCDouble::from(0.); 2];
            for &(c, v, m) in &entries {
                let sc = d * m > 0. && lp.integrality_[c] == HighsVarType::kContinuous;
                let bound = if (d * v > 0.) != sc {
                    lp.col_upper_[c]
                } else {
                    lp.col_lower_[c]
                };
                if bound.abs() == kHighsInf {
                    continue 'direction;
                }
                activity[sc as usize] += HighsCDouble::from(v) * bound;
            }
            let side = lp.row_lower_[r];
            if d * (activity[0] + activity[1]) > d * side + self.rounding_allowance(side) {
                continue;
            }
            for &(c, v, m) in &entries {
                if d * m >= 0. {
                    continue;
                }
                let result = self.fix_col_to_bound(stack, c, d * v < 0.);
                if result != Result::kOk {
                    return result;
                }
            }
            return Result::kOk;
        }
        Result::kOk
    }
}
