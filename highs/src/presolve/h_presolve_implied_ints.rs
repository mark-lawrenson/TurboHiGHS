//! Port of `highs/presolve/HPresolveImpliedInts.cpp`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::std_max;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_utils::fractionality;

impl HPresolve<'_> {
    pub(super) fn row_coefficients_integral(&self, row: usize, scale: f64) -> bool {
        self.get_row_vector(row).all(|nz| self.is_integral(nz.value(), scale))
    }

    pub(super) fn is_implied_integral(&mut self, c: usize) -> std::result::Result<bool, Result> {
        let mut dual = true;
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            if self.rowsize[r] < 2 || self.rowsize_integer[r] < self.rowsize[r] {
                dual = false;
                continue;
            }
            let (row_lower, row_upper) = self.implied_row_sides(nz.index());
            if row_upper == row_lower {
                dual = false;
                let scale = 1. / nz.value();
                if !self.row_coefficients_integral(r, scale) {
                    continue;
                }
                // the scale magnifies the rounding error of the side. within
                // that error, the row says neither that the model is infeasible
                // nor that the column is integral
                let side_fraction = fractionality(row_lower * scale, None);
                if side_fraction > self.rounding_tolerance(r, scale) {
                    return Err(Result::kPrimalInfeasible);
                }
                if side_fraction > self.primal_feastol {
                    continue;
                }
                return Ok(true);
            }
        }
        if !dual {
            return Ok(false);
        }
        let small = self.options.small_matrix_value;
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let r = nz.index() as usize;
            let scale = 1. / nz.value();
            if !self.row_coefficients_integral(r, scale) {
                return Ok(false);
            }
            let upper = self.model().row_upper_[r];
            if upper != kHighsInf {
                // right-hand side: scale, round down and unscale again
                let r_upper = nz.value().abs() * (upper * scale.abs() + self.rounding_tolerance(r, scale)).quick_floor();
                if (upper - r_upper).abs() > small {
                    self.change_row_upper(r, r_upper, false);
                }
            }
            let lower = self.model().row_lower_[r];
            if lower != -kHighsInf {
                // left-hand side: scale, round up and unscale again
                let r_lower = nz.value().abs() * (lower * scale.abs() - self.rounding_tolerance(r, scale)).quick_ceil();
                if (lower - r_lower).abs() > small {
                    self.change_row_lower(r, r_lower, false);
                }
            }
        }
        Ok(true)
    }

    /// accept only the error of storing a row side: rounding the column moves
    /// its rows by the distance to the integer times its coefficients, and
    /// another row can have a larger one. a small coefficient magnifies the
    /// error of the row in the column, and there it must stay within the
    /// tolerance.
    ///
    /// the storage error of a large side can exceed the tolerance itself. the
    /// MIP solver rounds the sides of a row of integer columns with no more room
    /// than that, and would round the two sides of an equation past each other.
    /// so no row of the column may move by more than the tolerance
    fn side_is_integral(&self, r: usize, side: f64, val: f64, max_abs_coef: f64) -> bool {
        let scale = 1.0 / val;
        let error = std_max(
            kHighsMacheps * side.abs(),
            if self.row_magnitude[r] == 0.0 { 0.0 } else { self.side_error(r) },
        );
        let value = side * scale;
        let fraction = fractionality(value, None);
        let miss = (HighsCDouble::from(side) - HighsCDouble::from(val) * value.quick_round()).to_f64().abs();
        error * scale.abs() <= std_max(self.primal_feastol, error)
            && fraction <= self.primal_feastol
            && (fraction <= 1e-12 || HighsIntegers::is_storage_error(fraction, value))
            && miss * scale.abs() * max_abs_coef <= self.primal_feastol
    }

    pub(super) fn is_implied_integer(&self, c: usize) -> bool {
        let lp = self.model();
        let mut max_abs_coef = 0.0f64;
        for nz in self.get_column_vector(c) {
            max_abs_coef = std_max(max_abs_coef, nz.value().abs());
        }
        let mut dual = true;
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            if self.rowsize[r] < 2 || self.rowsize_integer[r] + self.rowsize_impl_int[r] < self.rowsize[r] - 1 {
                dual = false;
                continue;
            }
            let (row_lower, row_upper) = self.implied_row_sides(nz.index());
            if row_upper == row_lower {
                dual = false;
                let scale = 1. / nz.value();
                if self.side_is_integral(r, row_lower, nz.value(), max_abs_coef)
                    && self.row_coefficients_integral(r, scale)
                {
                    return true;
                }
            }
        }
        let small = self.options.small_matrix_value;
        if !dual
            || (lp.col_lower_[c] != -kHighsInf && fractionality(lp.col_lower_[c], None) > small)
            || (lp.col_upper_[c] != kHighsInf && fractionality(lp.col_upper_[c], None) > small)
        {
            return false;
        }
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let scale = 1. / nz.value();
            if (lp.row_upper_[r] != kHighsInf && !self.side_is_integral(r, lp.row_upper_[r], nz.value(), max_abs_coef))
                || (lp.row_lower_[r] != -kHighsInf
                    && !self.side_is_integral(r, lp.row_lower_[r], nz.value(), max_abs_coef))
                || !self.row_coefficients_integral(r, scale)
            {
                return false;
            }
        }
        true
    }

    /// The row sides `(rowLower, rowUpper)` with an implied equation
    /// applied, as `isImpliedIntegral` and `isImpliedInteger` compute them.
    fn implied_row_sides(&self, row: crate::util::highs_int::HighsInt) -> (f64, f64) {
        let r = row as usize;
        let lp = self.model();
        let row_lower = if self.is_implied_equation_at_upper(row) { lp.row_upper_[r] } else { lp.row_lower_[r] };
        let row_upper = if self.is_implied_equation_at_lower(row) { lp.row_lower_[r] } else { lp.row_upper_[r] };
        (row_lower, row_upper)
    }

    /// `convertImpliedInteger(col, row, skipInputChecks)`. `row` is the only row
    /// of the column if the caller knows it (e.g. a singleton).
    pub(super) fn convert_implied_integer(&mut self, c: usize, row: Option<usize>, skip_input_checks: bool) -> Result {
        if self.col_deleted[c] {
            return Result::kOk;
        }
        if !skip_input_checks
            && (self.model().integrality_[c] != HighsVarType::kContinuous || !self.is_implied_integer(c))
        {
            return Result::kOk;
        }
        self.input.model_mut().integrality_[c] = HighsVarType::kImplicitInteger;
        if let Some(r) = row {
            self.rowsize_impl_int[r] += 1;
        } else {
            let mut cursor = self.column_cursor(c);
            while let Some(nz) = self.next_column_entry(&mut cursor) {
                self.rowsize_impl_int[nz.index() as usize] += 1;
            }
        }
        let (mut lo, mut hi) = (self.model().col_lower_[c], self.model().col_upper_[c]);
        let (lower, upper) = (self.impl_col_lower[c], self.impl_col_upper[c]);
        if lower > lo + self.primal_feastol {
            lo = lower;
        }
        if upper < hi - self.primal_feastol {
            hi = upper;
        }
        self.change_col_bounds(c, lo, hi, 0.0, 0.0)
    }
}
