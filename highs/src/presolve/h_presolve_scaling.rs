//! Port of the scaling of rows and columns of `highs/presolve/HPresolve.cpp`:
//! `scaleMIP`, `transformColumn`, `roundSidesToMultiples`, `scaleToIntegral`,
//! `restoreUnit` and `scaleStoredRow`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{is_exact_integer, is_short, std_max, std_min, K_COEFFICIENT_ERROR};
use crate::lp_data::h_const::*;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

/// power of two that scales max_abs_val to about one. A coefficient that is
/// scaled to small_matrix_value or less is dropped, here or when the LP is
/// loaded, and a term that counts over a wide range is lost with it. So scale
/// down only as far as min_abs_val stays above that value.
fn compute_scale(min_abs_val: f64, max_abs_val: f64, max_scale: f64, small: f64) -> f64 {
    let mut scale = std_min(max_scale, (-max_abs_val.log2()).quick_round().exp2());
    while scale < 1.0 && min_abs_val * scale <= small {
        scale *= 2.0;
    }
    scale
}

impl HPresolve<'_> {
    /// Do not scale a row up so far that magnitude, or one if that is larger,
    /// exceeds 2^30. The rounding error of a larger value can exceed the
    /// feasibility tolerance, and the LP solver refuses a coefficient of 1e15
    /// and takes a side of 1e20 as infinite. Nor may the error that the row is
    /// known to have, such as a term that was dropped, exceed half of that
    /// tolerance
    fn max_scale_of_row(&self, r: usize, magnitude: f64) -> f64 {
        let mut max_scale = std_max(0.0, 30.0 - std_max(1.0, magnitude).log2().quick_ceil()).exp2();
        while max_scale > 1.0 && kHighsTiny * self.row_magnitude[r] * max_scale > 0.5 * self.primal_feastol {
            max_scale *= 0.5;
        }
        max_scale
    }

    /// `scaleMIP`
    pub(super) fn scale_mip(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let small = self.options.small_matrix_value;
        for r in 0..self.rowsize.len() {
            if self.row_deleted[r] || self.rowsize[r] < 1 {
                continue;
            }
            let positions = self.get_row_positions(r);
            let mut min_abs_val = kHighsInf;
            let mut min_abs_val_kept = kHighsInf;
            let mut max_abs_val = 0.0;
            // the largest side or coefficient of an integer column
            let mut magnitude = self.side_magnitude(r);
            for &p in &positions {
                let c = self.a_col[p] as usize;
                let val = self.a_value[p].abs();
                min_abs_val = std_min(val, min_abs_val);
                if !self.is_cancelled_in_row(self.a_value[p], Some(r), c, self.a_error[p]) {
                    min_abs_val_kept = std_min(val, min_abs_val_kept);
                }
                if self.model().integrality_[c] != HighsVarType::kContinuous {
                    magnitude = std_max(val, magnitude);
                    continue;
                }
                max_abs_val = std_max(val, max_abs_val);
            }

            // rows without continuous columns are not scaled to one
            let max_scale = self.max_scale_of_row(r, magnitude);
            let mut scale =
                if max_abs_val == 0.0 { 1.0 } else { compute_scale(min_abs_val, max_abs_val, max_scale, small) };

            // the other reductions can leave a coefficient of small_matrix_value
            // or less that still counts over the range of its column. scale the
            // row up, so that it is not dropped when the LP is loaded. losing the
            // term is worse than a rounding error of the row that 2^10 magnifies
            while min_abs_val_kept * scale <= small && scale < std_max(1024.0, max_scale) {
                scale *= 2.0;
            }
            if scale == 1.0 {
                continue;
            }
            if self.model().row_upper_[r] == kHighsInf {
                scale = -scale;
            }
            self.scale_stored_row(r, &positions, scale, false);
            self.row_shrinkage[r] = std_min(1.0, self.row_shrinkage[r] * scale.abs());
        }
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] || self.colsize[c] < 1 || self.model().integrality_[c] != HighsVarType::kContinuous {
                continue;
            }
            let mut min_abs_val = kHighsInf;
            let mut max_abs_val = 0.0;
            for nz in self.get_column_vector(c) {
                min_abs_val = std_min(nz.value().abs(), min_abs_val);
                max_abs_val = std_max(nz.value().abs(), max_abs_val);
            }
            let scale = compute_scale(min_abs_val, max_abs_val, 1073741824.0, small);
            if scale == 1.0 {
                continue;
            }
            checked!(self.transform_column(stack, c, scale, 0.0));
        }
        Result::kOk
    }

    /// `transformColumn`: replace column x by x = scale * x' + constant
    pub(super) fn transform_column(
        &mut self,
        stack: &mut HighsPostsolveStack,
        c: usize,
        scale: f64,
        constant: f64,
    ) -> Result {
        let col = c as HighsInt;
        if self.input.is_mip() {
            self.input.solver_mut().mipdata_mut().implications.column_transformed(col, scale, constant);
        }
        // entries of a binary x in the clique table would refer to x, not to x'.
        // a non-binary x is kept, since x' may be binary (colPresolve shift)
        if self.is_binary(col) {
            self.eliminate_clique_col(col);
        }
        stack.linear_transform(col, scale, constant);

        // the new coefficients and bounds are rounded, and a large bound
        // magnifies that. so take the terms out of the activities here and add
        // the new ones below. the activity of the dual row is added up anew
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.implied_row_bounds.remove(nz.index(), self.var_bounds(col), nz.value());
        }
        self.implied_dual_row_bounds.clear(col);

        let bound_scale = 1.0 / scale;
        let transform_bound = |bound: f64| {
            let shifted = bound - constant;
            self.remove_quotient_error(shifted * bound_scale, HighsCDouble::from(shifted), scale)
        };
        let lp = self.model();
        let mut lower = transform_bound(lp.col_lower_[c]);
        let mut upper = transform_bound(lp.col_upper_[c]);
        let mut impl_lower = transform_bound(self.impl_col_lower[c]);
        let mut impl_upper = transform_bound(self.impl_col_upper[c]);
        self.col_lower_error[c] *= bound_scale.abs();
        self.col_upper_error[c] *= bound_scale.abs();
        self.col_lower_value_error[c] *= bound_scale.abs();
        self.col_upper_value_error[c] *= bound_scale.abs();
        if scale < 0.0 {
            std::mem::swap(&mut self.col_lower_error[c], &mut self.col_upper_error[c]);
            std::mem::swap(&mut self.col_lower_value_error[c], &mut self.col_upper_value_error[c]);
            std::mem::swap(&mut lower, &mut upper);
            std::mem::swap(&mut impl_lower, &mut impl_upper);
            std::mem::swap(&mut self.col_lower_source[c], &mut self.col_upper_source[c]);
        }
        self.impl_col_lower[c] = impl_lower;
        self.impl_col_upper[c] = impl_upper;

        let lp = self.input.model_mut();
        lp.col_lower_[c] = lower;
        lp.col_upper_[c] = upper;
        let cost = lp.col_cost_[c];
        lp.offset_ += cost * constant;
        let new_cost = cost * scale;
        lp.col_cost_[c] = new_cost;
        let exact_cost = scale == scale.quick_floor() && is_exact_integer(cost, self.cost_error[c]);
        self.cost_error[c] *= scale.abs();
        if !exact_cost {
            self.cost_error[c] += K_COEFFICIENT_ERROR * new_cost.abs();
        }

        let mut vanished = Vec::new();
        let mut cursor = self.column_cursor(c);
        while let Some(p) = cursor.next(&self.a_next) {
            let val = self.a_value[p];
            let r = self.a_row[p] as usize;
            let row_constant = val * constant;
            // the sides stay as exact as they are if the column is only scaled
            if row_constant != 0.0 {
                self.record_side(r, self.model().row_lower_[r]);
                self.record_side(r, self.model().row_upper_[r]);
                self.record_side(r, row_constant);
                self.pass_on_coefficient_error(p, constant);
                let lp = self.input.model_mut();
                if lp.row_lower_[r] != -kHighsInf {
                    lp.row_lower_[r] -= row_constant;
                }
                if lp.row_upper_[r] != kHighsInf {
                    lp.row_upper_[r] -= row_constant;
                }
                if !is_short(lp.row_lower_[r]) || !is_short(lp.row_upper_[r]) {
                    self.row_rounded[r] = true;
                }
            }
            if val * scale == 0.0 {
                vanished.push(p);
            } else {
                self.a_value[p] *= scale;
                self.a_error[p] *= scale.abs();
            }
            let row = r as HighsInt;
            self.implied_row_bounds.add(row, self.var_bounds(col), self.a_value[p]);
            self.implied_dual_row_bounds.add(col, self.dual_bounds(row), self.a_value[p]);
        }
        // the product can underflow, and a stored coefficient is never zero
        for p in vanished {
            self.unlink(p);
        }

        // finally, use utility methods for rounding scaled bounds of
        // integer-constrained variables and updating bounds on constraint
        // activities accordingly
        let lp = self.model();
        if lp.integrality_[c] != HighsVarType::kContinuous {
            let (lower, upper) = (lp.col_lower_[c], lp.col_upper_[c]);
            checked!(self.change_col_bounds(c, lower, upper, 0.0, 0.0));
        }
        self.mark_changed_col(c);
        Result::kOk
    }

    /// `roundSidesToMultiples`: if every coefficient of the stored row is a
    /// multiple of 1 / scale, then so is its activity at integral points. rounds
    /// each side that is within its rounding error of such a multiple
    pub(super) fn round_sides_to_multiples(&mut self, r: usize, positions: &[usize], mut scale: f64) {
        // find the smallest scale that makes the coefficients integral
        const K_MAX_INTEGER: f64 = 9007199254740992.0;
        let mut gcd = 0;
        for &p in positions {
            let val = self.a_value[p] * scale;
            if val.abs() > K_MAX_INTEGER || !self.is_integral(self.a_value[p], scale) {
                return;
            }
            gcd = HighsIntegers::gcd(gcd, val.quick_round() as i64);
        }
        scale /= gcd as f64;
        // the multiple next to a side must be known in spite of the error
        let error = self.side_error(r);
        if error * scale >= 0.1 {
            return;
        }
        let lp = self.model();
        let old_sides = [lp.row_lower_[r], lp.row_upper_[r]];
        let mut sides = old_sides;
        for side in &mut sides {
            if side.abs() == kHighsInf {
                continue;
            }
            let multiple = (*side * scale).quick_round() / scale;
            if (multiple - *side).abs() > error {
                return;
            }
            *side = multiple;
        }
        if sides[0] != old_sides[0] {
            self.change_row_lower(r, sides[0], false);
        }
        if sides[1] != self.model().row_upper_[r] {
            self.change_row_upper(r, sides[1], false);
        }
        // the sides no longer have the error of the ones they were reduced from
        self.row_magnitude[r] = 0.0;
        self.row_rounded[r] = false;
    }

    /// `scaleToIntegral`: makes the coefficients and the side of an equation
    /// integral
    pub(super) fn scale_to_integral(&mut self, r: usize, positions: &[usize], scale: f64) {
        debug_assert!(self.is_equation_row(r as HighsInt));
        self.scale_stored_row(r, positions, scale, true);
        if !self.input.is_mip() {
            return;
        }
        let mut unit = std_max(1.0, self.row_unit[r] / scale.abs());
        if HighsIntegers::is_storage_error(unit - unit.quick_round(), unit) {
            unit = unit.quick_round();
        }
        self.row_unit[r] = unit;
    }

    /// `restoreUnit`: takes back the scales below 1 that made the row integral,
    /// since a reduction is about to add to it. what that leaves could be within
    /// the tolerances of the scaled row, but not within those of the row before.
    /// returns the factor
    pub(super) fn restore_unit(&mut self, r: usize) -> f64 {
        let unit = self.row_unit[r];
        if unit == 1.0 {
            return 1.0;
        }
        let positions = self.get_row_positions(r);
        // scaling down has rounded the coefficients, and that must not be
        // magnified
        for &p in &positions {
            let val = super::h_presolve_errors::without_storage_error(self.a_value[p]);
            if val != self.a_value[p] {
                self.set_nonzero(p, val, self.a_error[p]);
            }
        }
        self.scale_stored_row(r, &positions, unit, false);
        self.row_unit[r] = 1.0;
        unit
    }

    /// `scaleStoredRow`
    pub(super) fn scale_stored_row(&mut self, r: usize, positions: &[usize], scale: f64, integral: bool) {
        let row = r as HighsInt;
        // the scaled coefficients are rounded, and a large bound magnifies that.
        // so the activity of the row is not scaled but added up anew below. from
        // the activities of the dual rows, take the terms of the row out here
        self.implied_row_bounds.clear(row);
        for &p in positions {
            self.implied_dual_row_bounds.remove(self.a_col[p], self.dual_bounds(row), self.a_value[p]);
        }

        let lp = self.input.model_mut();
        lp.row_upper_[r] *= scale;
        lp.row_lower_[r] *= scale;
        self.row_magnitude[r] *= scale.abs();
        self.impl_row_dual_lower[r] /= scale;
        self.impl_row_dual_upper[r] /= scale;
        self.row_dual_lower[r] /= 1.0f64.copysign(scale);
        self.row_dual_upper[r] /= 1.0f64.copysign(scale);
        for &p in positions {
            self.a_value[p] *= scale;
            self.a_error[p] *= scale.abs();
        }
        if scale < 0.0 {
            std::mem::swap(&mut self.row_dual_lower[r], &mut self.row_dual_upper[r]);
            std::mem::swap(&mut self.impl_row_dual_lower[r], &mut self.impl_row_dual_upper[r]);
            std::mem::swap(&mut self.row_dual_lower_source[r], &mut self.row_dual_upper_source[r]);
            std::mem::swap(&mut lp.row_lower_[r], &mut lp.row_upper_[r]);
        }
        for &p in positions {
            let col = self.a_col[p];
            self.implied_row_bounds.add(row, self.var_bounds(col), self.a_value[p]);
            self.implied_dual_row_bounds.add(col, self.dual_bounds(row), self.a_value[p]);
        }

        // remove tiny coefficients only after the row is completely scaled, since
        // removing a non-zero updates the activities with the scaled coefficient
        for &p in positions {
            let c = self.a_col[p] as usize;
            let (val, error) = self.get_coefficient(p);
            if self.is_cancelled_in_row(val, Some(r), c, error) {
                self.relax_row_for_term(r, c, val, error, false);
                self.unlink(p);
            }
        }

        // rounding the sides of a row with integral coefficients changes the row
        // bounds of the scaled row (and may relax them within the tolerance),
        // which is done using the utilities to keep the implied bounds consistent
        if integral {
            if self.is_equation_row(row) {
                // the side is integral within its rounding error. both sides must
                // get the same value, since an equation has to stay one
                let side = self.model().row_upper_[r].quick_round();
                self.change_row_upper(r, side, false);
                self.change_row_lower(r, side, false);
                return;
            }
            let tolerance = self.rounding_tolerance(r, 1.0);
            let upper = self.model().row_upper_[r];
            if upper != kHighsInf {
                self.change_row_upper(r, (upper + tolerance).quick_floor(), false);
            }
            let lower = self.model().row_lower_[r];
            if lower != -kHighsInf {
                self.change_row_lower(r, (lower - tolerance).quick_ceil(), false);
            }
        }
    }
}
