//! Port of the rounding-error tracking of `highs/presolve/HPresolve.h` and
//! `highs/presolve/HPresolve.cpp`: sizes and errors of the row sides, of the
//! coefficients, the costs and the column bounds.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{HPresolve, Result};
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::{std_frexp, HighsCDouble};
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_matrix_slice::PreOrderCursor;
use crate::util::highs_utils::{fractionality, term_is_zero};

/// relative error that is assumed for a value that is not computed from other
/// coefficients. it is a multiple of the rounding error of a double, so that a
/// coefficient that is kept although it is close to its error bound is still
/// accurate to a few percent
pub(super) const K_COEFFICIENT_ERROR: f64 = 1e-14;
/// up to this the error of a column bound goes to the search relative to the
/// bound, see `pass_on_bound_error`. it is that of a hundred values
const K_MAX_RELATIVE_BOUND_ERROR: f64 = 100.0 * K_COEFFICIENT_ERROR;
/// the size of a rounding, for each `K_COEFFICIENT_ERROR` in an error bound
pub(crate) const K_ROUNDING_SHARE: f64 = 2.220446049250313e-16 / 1e-14;
/// 2^53
const K_LARGEST_INTEGER: f64 = 9007199254740992.0;

/// `std::max(a, b)`, which returns `a` if either is NaN.
#[inline]
pub(super) fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}
/// `std::min(a, b)`, which returns `a` if either is NaN.
#[inline]
pub(super) fn std_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `HPresolve::TermErrors`: bounds on the errors of the terms of a row.
#[derive(Clone, Copy)]
pub(super) struct TermErrors {
    /// from the coefficients, or negative if they are not known yet
    pub coefficients: f64,
    /// from the bounds of the columns: the largest, that of its column, and
    /// the largest of the other columns
    pub bounds: f64,
    pub other_bounds: f64,
    pub col: HighsInt,
}
impl Default for TermErrors {
    fn default() -> Self {
        Self { coefficients: -1.0, bounds: 0.0, other_bounds: 0.0, col: -1 }
    }
}
impl TermErrors {
    pub fn bounds_without(&self, skip_col: HighsInt) -> f64 {
        if self.col == skip_col { self.other_bounds } else { self.bounds }
    }
    pub fn without(&self, skip_col: HighsInt) -> f64 {
        std_max(self.coefficients, self.bounds_without(skip_col))
    }
}

/// A coefficient and its error bound.
pub(super) type Coefficient = (f64, f64);

/// `HPresolve::NonzeroChange`.
#[derive(Clone, Copy)]
pub(super) struct NonzeroChange {
    pub pos: usize,
    pub val: f64,
    pub col_bound: f64,
}

/// whether a value has so few binary digits that no rounding has reached it. a
/// rounded result has all 53 of them, unless the exact one is as short. so if
/// values are short and so is their sum or product, then that is exact
pub(super) fn is_short(val: f64) -> bool {
    const K_DIGITS: f64 = 1048576.0;
    const K_LARGEST: f64 = 8589934592.0;
    if val.abs() == kHighsInf {
        return true;
    }
    if val.abs() > K_LARGEST || val * K_DIGITS != (val * K_DIGITS).quick_floor() {
        return false;
    }
    // what is left of val with 40 binary digits
    let shifted = val * 8193.0;
    shifted - (shifted - val) == val
}

/// whether a coefficient is an integer that no rounding has touched
pub(super) fn is_exact_integer(val: f64, error: f64) -> bool {
    val == val.quick_floor() && val.abs() <= K_LARGEST_INTEGER && error <= 1.5 * K_COEFFICIENT_ERROR * val.abs()
}

/// the same for one with few binary digits, see `is_short`
pub(super) fn is_exact_short(val: f64, error: f64) -> bool {
    error <= 1.5 * K_COEFFICIENT_ERROR * val.abs() && is_short(val)
}

/// error bound of the sum of two coefficients
pub(super) fn error_of_sum(val1: f64, error1: f64, val2: f64, error2: f64) -> f64 {
    if (is_exact_integer(val1, error1) && is_exact_integer(val2, error2))
        || (is_exact_short(val1, error1) && is_exact_short(val2, error2))
    {
        K_COEFFICIENT_ERROR * (val1 + val2).abs()
    } else {
        error1 + error2
    }
}

/// the integer that val misses only because it was stored, or else val
pub(super) fn without_storage_error(val: f64) -> f64 {
    let integer = val.quick_round();
    if HighsIntegers::is_storage_error(integer - val, integer) { integer } else { val }
}

/// error bound of what the substitution of a column adds to a row: coef is the
/// coefficient of the column there, pivot that in the equation, and other that
/// of another column in the equation
pub(super) fn error_of_product(coef: Coefficient, pivot: Coefficient, other: Coefficient) -> f64 {
    let product = (coef.0 / pivot.0 * other.0).abs();
    if pivot.0.abs() == 1.0
        && is_exact_integer(pivot.0, pivot.1)
        && is_exact_integer(coef.0, coef.1)
        && is_exact_integer(other.0, other.1)
    {
        return K_COEFFICIENT_ERROR * product;
    }
    // so is the division by a power of two
    if std_frexp(pivot.0).0.abs() == 0.5
        && is_exact_short(pivot.0, pivot.1)
        && is_exact_short(coef.0, coef.1)
        && is_exact_short(other.0, other.1)
        && is_short(coef.0 / pivot.0)
        && is_short(product)
    {
        return K_COEFFICIENT_ERROR * product;
    }
    product * (coef.1 / coef.0.abs() + pivot.1 / pivot.0.abs() + other.1 / other.0.abs())
}

/// the error that a new bound of a column has. one that is less than what
/// storing the bound can change is none: the right bound gives the same double,
/// as for a bound of the model
pub(super) fn stored_bound_error(bound: f64, error: f64) -> f64 {
    let size = bound.abs();
    if error <= 0.5 * (size.next_up() - size) { 0.0 } else { error }
}

/// rounds to the nearest double, or to the next one if that is smaller
pub(super) fn round_up(val: HighsCDouble) -> f64 {
    let rounded = val.to_f64();
    // a difference that is much smaller than the spacing of doubles comes from
    // the extended precision itself
    if (val - rounded).to_f64() > 1e-22 * rounded.abs() { rounded.next_up() } else { rounded }
}

impl HPresolve<'_> {
    /// `increaseRowMagnitude`: rounded is whether value stands for a rounding
    /// error of the sides
    pub(super) fn increase_row_magnitude(&mut self, r: usize, value: f64, rounded: bool) {
        if value.abs() == kHighsInf {
            return;
        }
        self.row_magnitude[r] = std_max(self.row_magnitude[r], value.abs());
        if rounded && value != 0.0 {
            self.row_rounded[r] = true;
        }
    }

    /// a side of the row has had this value
    pub(super) fn record_side(&mut self, r: usize, side: f64) {
        self.increase_row_magnitude(r, side, !is_short(side));
    }

    /// the largest side that a row has had
    pub(super) fn side_magnitude(&self, r: usize) -> f64 {
        let lp = self.model();
        let mut magnitude = self.row_magnitude[r];
        if lp.row_lower_[r] != -kHighsInf {
            magnitude = std_max(magnitude, lp.row_lower_[r].abs());
        }
        if lp.row_upper_[r] != kHighsInf {
            magnitude = std_max(magnitude, lp.row_upper_[r].abs());
        }
        magnitude
    }

    /// bound on the rounding error of the sides of a row
    pub(super) fn side_error(&self, r: usize) -> f64 {
        kHighsTiny * std_max(1.0, self.side_magnitude(r))
    }

    /// whether the coefficient at pos has a larger error than one of the model,
    /// because it is what is left of others
    pub(super) fn is_inexact(&self, p: usize) -> bool {
        self.a_error[p] > 2.0 * K_COEFFICIENT_ERROR * self.a_value[p].abs()
    }

    /// error bound of scale times the coefficient at pos. a product of integers
    /// is exact, and so is a short one of short values. any other is rounded,
    /// also if it looks like an integer
    pub(super) fn error_of_multiple(&self, p: usize, scale: f64) -> f64 {
        let (val, val_error) = self.get_coefficient(p);
        let error = scale.abs() * val_error;
        if (scale == scale.quick_floor() && is_exact_integer(val, val_error))
            || (is_short(scale) && is_exact_short(val, val_error) && is_short(scale * val))
        {
            error
        } else {
            error + K_COEFFICIENT_ERROR * (scale * val).abs()
        }
    }

    pub(super) fn get_coefficient(&self, p: usize) -> Coefficient {
        (self.a_value[p], self.a_error[p])
    }

    /// the coefficient that `restore_unit` gives the nonzero at pos
    pub(super) fn get_restored_coefficient(&self, p: usize) -> Coefficient {
        let unit = self.row_unit[self.a_row[p] as usize];
        if unit == 1.0 {
            return self.get_coefficient(p);
        }
        (without_storage_error(self.a_value[p]) * unit, self.a_error[p] * unit)
    }

    /// a term of a row moves to its sides, with the error of the coefficient
    pub(super) fn pass_on_coefficient_error(&mut self, p: usize, value: f64) {
        if self.is_inexact(p) {
            self.increase_row_magnitude(self.a_row[p] as usize, self.a_error[p] * value / kHighsTiny, true);
        }
    }

    pub(super) fn bounds_meet(&self, c: usize) -> bool {
        let lp = self.model();
        lp.col_lower_[c] >= lp.col_upper_[c]
    }
    pub(super) fn larger_bound_error(&self, c: usize) -> f64 {
        std_max(
            std_max(self.col_lower_error[c], self.col_lower_value_error[c]),
            std_max(self.col_upper_error[c], self.col_upper_value_error[c]),
        )
    }
    /// error of the value that a column has if it is fixed at the bound. if the
    /// bounds meet, one of them can have been moved to the other, or have met it
    /// by its own error. the right value can then be off by the error of either
    pub(super) fn error_at_lower(&self, c: usize) -> f64 {
        if self.bounds_meet(c) {
            self.larger_bound_error(c)
        } else {
            std_max(self.col_lower_error[c], self.col_lower_value_error[c])
        }
    }
    pub(super) fn error_at_upper(&self, c: usize) -> f64 {
        if self.bounds_meet(c) {
            self.larger_bound_error(c)
        } else {
            std_max(self.col_upper_error[c], self.col_upper_value_error[c])
        }
    }

    /// the largest of the term errors. a new bound of skipCol doesn't depend on
    /// the old one
    pub(super) fn term_error(&self, r: usize, skip_col: HighsInt) -> f64 {
        self.term_errors(r).without(skip_col)
    }

    /// how far a row may miss its sides: the feasibility tolerance, or the
    /// rounding error of the sides if that is larger
    pub(super) fn row_tolerance(&self, r: usize) -> f64 {
        std_max(self.primal_feastol, self.side_error(r))
    }

    /// how far points may miss a row that goes as redundant: the feasibility
    /// tolerance, but not in the scale of a row that was scaled down
    pub(super) fn redundancy_tolerance(&self, r: usize) -> f64 {
        if self.row_shrinkage[r] == 1.0 {
            return self.primal_feastol;
        }
        std_min(
            self.primal_feastol,
            std_max(self.primal_feastol * self.row_shrinkage[r], self.side_error(r)),
        )
    }

    /// a row that holds scale times row from takes its place
    pub(super) fn inherit_shrinkage(&mut self, r: usize, from: usize, scale: f64) {
        if self.row_shrinkage[from] != 1.0 {
            self.row_shrinkage[r] = std_min(self.row_shrinkage[r], self.row_shrinkage[from] * scale.abs());
        }
    }

    /// how far the implied bound of a row dual may have the wrong sign if the
    /// row is then used as an equation at one of its sides. a MIP allows none
    pub(super) fn row_dual_sign_tolerance(&self) -> f64 {
        if self.input.is_mip() { 0.0 } else { self.options.dual_feasibility_tolerance }
    }

    /// tolerance for rounding a side of a row to an integer after multiplying it
    /// by scale, which magnifies the rounding error of the side
    pub(super) fn rounding_tolerance(&self, r: usize, scale: f64) -> f64 {
        std_min(0.5, std_max(self.primal_feastol, self.side_error(r) * scale.abs()))
    }

    /// whether the rounding error of a row stays within the tolerance of the
    /// other rows of column col, and in a MIP of the objective, if the row is
    /// used to substitute the column there. val is the coefficient of the column
    /// in the row
    pub(super) fn row_error_fits(&self, r: usize, c: usize, val: f64) -> bool {
        let mip = self.input.is_mip();
        let cost = self.model().col_cost_[c];
        if self.row_magnitude[r] == 0.0 {
            if !mip || cost == 0.0 {
                return true;
            }
            let rounding = f64::EPSILON
                * std_max(self.side_magnitude(r), self.term_errors(r).coefficients / K_COEFFICIENT_ERROR)
                / val.abs();
            return cost.abs() * rounding <= self.primal_feastol;
        }
        let error = self.side_error(r) / val.abs();
        if mip && error > self.primal_feastol && cost.abs() * error > self.primal_feastol {
            return false;
        }
        for nz in self.get_column_vector(c) {
            let row = nz.index() as usize;
            if row != r && nz.value().abs() * self.row_unit[row] * error > self.row_tolerance(row) {
                return false;
            }
        }
        true
    }

    /// a row that gives a column its value passes its rounding error on to the
    /// other rows of the column. val is the coefficient of the column in the
    /// row. rounded is whether the value differs from what the row gives
    pub(super) fn pass_on_side_error(&mut self, r: usize, c: usize, val: f64, rounded: bool) {
        // The magnitude of the row itself can change on the way, as in the C++.
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            let value = nz.value() * (self.side_magnitude(r) / val);
            let rounded = rounded || self.row_rounded[r];
            self.increase_row_magnitude(nz.index() as usize, value, rounded);
        }
    }

    /// the value of column col can be off by this error. its rows get as much
    /// room
    pub(super) fn pass_on_error(&mut self, c: usize, error: f64) {
        if error == 0.0 {
            return;
        }
        let mut cursor = self.column_cursor(c);
        while let Some(nz) = self.next_column_entry(&mut cursor) {
            self.increase_row_magnitude(nz.index() as usize, nz.value() * (error / kHighsTiny), true);
        }
    }

    pub(super) fn relative_error(&self, p: Option<usize>) -> f64 {
        match p {
            None => K_COEFFICIENT_ERROR,
            Some(p) => self.a_error[p] / self.a_value[p].abs(),
        }
    }

    /// returns the bound num / den of a column without the rounding error of the
    /// division, if that error alone can keep it from being an integer
    pub(super) fn remove_quotient_error(&self, bound: f64, num: HighsCDouble, den: f64) -> f64 {
        let integer = bound.quick_round();
        let error = (bound - integer).abs();
        if !self.input.is_mip()
            || !(error > self.primal_feastol)
            || error > std_min(0.25, 4.0 * f64::EPSILON * bound.abs())
            || HighsCDouble::from(bound) * den - num == 0.0
        {
            return bound;
        }
        integer
    }

    /// `isCancelled(val, row, col, error)`: whether the coefficient val of
    /// column col can be dropped from a row (None: of the rows that
    /// Fourier-Motzkin makes)
    pub(super) fn is_cancelled_in_row(&self, val: f64, row: Option<usize>, c: usize, error: f64) -> bool {
        let mut max_term = self.options.small_matrix_value;
        if self.input.is_mip() {
            match row {
                None => max_term = kHighsTiny,
                Some(r) if self.is_equation_row(r as HighsInt) => {
                    max_term = std_min(self.primal_feastol, 0.5 * self.side_error(r));
                }
                _ => {}
            }
        }
        self.is_cancelled(val, c, error, max_term)
    }

    /// `isCancelled(val, col, error, maxTerm)`: maxTerm is the largest term
    /// val * col that is negligible
    pub(super) fn is_cancelled(&self, val: f64, c: usize, error: f64, max_term: f64) -> bool {
        // whether the coefficient val of column col can be taken as zero:
        // rounding errors, which error bounds, may have left it, or its term is
        // negligible for every value of the column. a coefficient that is only
        // small in itself can still count over the range of the column
        let lp = self.model();
        val.abs() <= self.options.small_matrix_value
            && (val.abs() <= error || term_is_zero(val, lp.col_lower_[c], lp.col_upper_[c], max_term))
    }

    /// relaxes the sides of a row by what the term val * col can contribute, so
    /// that dropping the term does not cut off a point. An equation keeps equal
    /// sides, unless relax_equation is set
    pub(super) fn relax_row_for_term(&mut self, r: usize, c: usize, val: f64, error: f64, relax_equation: bool) {
        // Without integer columns a miss of small_matrix_value stays that small
        if !self.input.is_mip() || val == 0.0 {
            return;
        }
        let at_lower = val * self.model().col_lower_[c];
        let at_upper = val * self.model().col_upper_[c];
        // an infinite bound is left only for a value that is zero up to
        // underflow
        if !at_lower.is_finite() || !at_upper.is_finite() {
            return;
        }
        // The coefficient may be a rounding error or not, so the row misses its
        // sides by up to the term. The sides of an equation stay equal as well,
        // since the term would make it a ranged row. Such terms count as an
        // error of the sides, and add up. error is a multiple of the rounding
        // error that val can have. A small part of it covers that
        if val.abs() <= error || (self.is_equation_row(r as HighsInt) && !relax_equation) {
            let term = std_max(at_lower.abs(), at_upper.abs()) * (1.0 + 0.05 * error / val.abs());
            self.row_magnitude[r] = std_max(1.0, self.side_magnitude(r)) + term / kHighsTiny;
            self.row_rounded[r] = true;
            return;
        }
        // a side has a rounding error of its own, which must not outweigh the
        // term. room for more than a small part of the feasibility tolerance
        // would let in points that miss the row by more than the tolerance
        let feastol = self.primal_feastol;
        let side_error = |side: f64| {
            let size = std_max(1.0, side.abs());
            std_min(K_COEFFICIENT_ERROR * size, std_max(0.1 * feastol, f64::EPSILON * size))
        };
        let error = side_error(self.model().row_lower_[r]);
        self.add_to_row_lower(r, -HighsCDouble::from(std_max(at_lower, at_upper)) - error);
        let error = side_error(self.model().row_upper_[r]);
        self.add_to_row_upper(r, -HighsCDouble::from(std_min(at_lower, at_upper)) + error);
    }

    /// `isAccurate`: whether a reduction may leave the coefficient val in a
    /// column, given the error that it has at most
    pub(super) fn is_accurate(&self, c: usize, val: f64, error: f64) -> bool {
        if error <= 1e-13 * val.abs() {
            return true;
        }
        let lp = self.model();
        let largest = |bound: f64, impl_bound: f64| std_min(bound.abs(), impl_bound.abs());
        error
            * std_max(
                largest(lp.col_lower_[c], self.impl_col_lower[c]),
                largest(lp.col_upper_[c], self.impl_col_upper[c]),
            )
            <= 0.1 * self.primal_feastol
    }

    /// `staysAccurate`: whether the coefficient stays accurate if val is added
    /// to it once the row has its old unit back
    pub(super) fn stays_accurate(&mut self, r: usize, col: HighsInt, mut val: f64, mut error: f64) -> bool {
        if let Some(p) = self.find_nonzero(r, col) {
            let old = self.get_restored_coefficient(p);
            error = error_of_sum(old.0, old.1, val, error);
            val += old.0;
        }
        // add_to_matrix counts a term that it drops
        let c = col as usize;
        self.is_cancelled_in_row(val, Some(r), c, error) || self.is_accurate(c, val, error)
    }

    /// `substitutionError`: relative error of the factor in
    /// substcol = scale * staycol + offset
    pub(super) fn substitution_error(
        &mut self,
        subst: usize,
        stay: usize,
        offset: f64,
        scale: f64,
        row: Option<usize>,
    ) -> f64 {
        // the scale is the ratio of the coefficients of the row, or a difference
        // of bounds
        let integral = scale == scale.quick_floor();
        if let Some(r) = row {
            let subst_pos = self.find_nonzero(r, subst as HighsInt).unwrap();
            let stay_pos = self.find_nonzero(r, stay as HighsInt).unwrap();
            let (s, t) = (self.get_coefficient(subst_pos), self.get_coefficient(stay_pos));
            if integral && is_exact_integer(s.0, s.1) && is_exact_integer(t.0, t.1) {
                return 0.0;
            }
            if is_short(scale) && is_exact_short(s.0, s.1) && is_exact_short(t.0, t.1) {
                return 0.0;
            }
            return K_COEFFICIENT_ERROR + self.relative_error(Some(subst_pos)) + self.relative_error(Some(stay_pos));
        }
        if (integral && offset == offset.quick_floor()) || (is_short(scale) && is_short(offset)) {
            return 0.0;
        }
        K_COEFFICIENT_ERROR * std_max(1.0, std_max(offset.abs(), (offset + scale).abs()) / scale.abs())
    }

    /// `substitutionIsAccurate(substcol, staycol, offset, scale, row)`: whether
    /// the substitution leaves accurate coefficients only
    pub(super) fn substitution_is_accurate(
        &mut self,
        subst: usize,
        stay: usize,
        offset: f64,
        scale: f64,
        row: Option<usize>,
    ) -> bool {
        if !self.input.is_mip() || scale == 0.0 {
            return true;
        }
        let scale_error = self.substitution_error(subst, stay, offset, scale, row);
        let mut cursor = self.column_cursor(subst);
        while let Some(p) = cursor.next(&self.a_next) {
            let r = self.a_row[p] as usize;
            if Some(r) == row {
                continue;
            }
            let coef = self.get_restored_coefficient(p);
            if !self.stays_accurate(
                r,
                stay as HighsInt,
                scale * coef.0,
                scale.abs() * (coef.1 + coef.0.abs() * scale_error),
            ) {
                return false;
            }
        }
        true
    }

    /// `substitutionIsAccurate(row, col)`: the same for a free column that is
    /// substituted by the stored row
    pub(super) fn free_substitution_is_accurate(&mut self, r: usize, c: usize, positions: &[usize]) -> bool {
        if !self.input.is_mip() {
            return true;
        }
        let pivot = self.find_nonzero(r, c as HighsInt).unwrap();
        let rowscale = -1.0 / self.a_value[pivot];
        let mut cursor = self.column_cursor(c);
        while let Some(p) = cursor.next(&self.a_next) {
            if p == pivot {
                continue;
            }
            let coef = self.get_restored_coefficient(p);
            let scale = coef.0 * rowscale;
            for &q in positions {
                if q != pivot
                    && !self.stays_accurate(
                        self.a_row[p] as usize,
                        self.a_col[q],
                        scale * self.a_value[q],
                        error_of_product(coef, self.get_coefficient(pivot), self.get_coefficient(q)),
                    )
                {
                    return false;
                }
            }
        }
        true
    }

    /// `addToCost`: adds a term with an error bound to the cost of a column.
    /// what may only be the rounding error of the costs that cancelled is
    /// dropped
    pub(super) fn add_to_cost(&mut self, c: usize, val: HighsCDouble, mut error: f64) {
        // an error bound counts K_COEFFICIENT_ERROR for each rounding. that
        // leaves room for coefficients. a cost that is not zero can add up over
        // the range of its column however small it is, and one that should be
        // zero makes a column without a bound unbounded. so count the size of a
        // rounding here
        let mut cost = self.model().col_cost_[c];
        let term = val.to_f64();
        let exact = is_exact_integer(cost, self.cost_error[c]) && is_exact_integer(term, error);
        error = error_of_sum(cost, self.cost_error[c], term, error);
        cost = (cost + val).to_f64();
        if !exact {
            error += K_COEFFICIENT_ERROR * cost.abs();
        }
        self.cost_error[c] = error;
        if cost.abs() <= K_ROUNDING_SHARE * error {
            cost = 0.0;
        }
        self.input.model_mut().col_cost_[c] = cost;
    }

    /// largest value of a column that is known, or zero
    pub(super) fn largest_value(&self, c: usize) -> f64 {
        let lp = self.model();
        let lower = if lp.col_lower_[c] != -kHighsInf { lp.col_lower_[c] } else { self.impl_col_lower[c] };
        let upper = if lp.col_upper_[c] != kHighsInf { lp.col_upper_[c] } else { self.impl_col_upper[c] };
        std_max(
            if lower != -kHighsInf { lower.abs() } else { 0.0 },
            if upper != kHighsInf { upper.abs() } else { 0.0 },
        )
    }

    /// error of the bounds of a column that the activities of its rows use. an
    /// implied bound that is tighter has room for its error already
    pub(super) fn used_bound_error(&self, c: usize) -> f64 {
        let lp = self.model();
        std_max(
            if self.impl_col_lower[c] > lp.col_lower_[c] { 0.0 } else { self.col_lower_error[c] },
            if self.impl_col_upper[c] < lp.col_upper_[c] { 0.0 } else { self.col_upper_error[c] },
        )
    }

    /// how far a bound that the row implies for the column can be off as a value
    pub(super) fn implied_bound_error(&self, row: HighsInt, col: HighsInt) -> f64 {
        let c = col as usize;
        if row == -1 || self.model().integrality_[c] != HighsVarType::kContinuous {
            return 0.0;
        }
        let mut val = 0.0;
        for nz in self.get_column_vector(c) {
            if nz.index() == row {
                val = nz.value();
            }
        }
        if val == 0.0 {
            return 0.0;
        }
        let r = row as usize;
        let row_term_error = self.term_error(r, col);
        let exact_sides =
            self.row_magnitude[r] == 0.0 || (!self.row_rounded[r] && row_term_error <= self.side_error(r));
        let mut error = std_max(self.side_error(r), row_term_error);
        let bounds = self.var_bounds(col);
        for activity in [
            self.implied_row_bounds.get_residual_sum_lower_orig(row, bounds, val, None, 0., 0.),
            self.implied_row_bounds.get_residual_sum_upper_orig(row, bounds, val, None, 0., 0.),
        ] {
            if activity.abs() != kHighsInf {
                error = std_max(error, kHighsTiny * activity.abs());
            }
        }
        error *= 2.0 / val.abs();
        // as in update_col_implied_bounds, the sides of a row that presolve has
        // not rounded are exact but for the rounding of their decimals
        if exact_sides && error * self.get_max_abs_col_val(c) <= self.primal_feastol {
            return 0.0;
        }
        error
    }

    /// bounds on the rounding errors of the terms of a row: the error of a
    /// coefficient counts over the bounds of its column, and that of a bound
    /// times the coefficient. if large terms cancel, then neither the sides nor
    /// the activity of the row show it
    pub(super) fn term_errors(&self, r: usize) -> TermErrors {
        let is_integer = |x: f64| x.abs() >= K_LARGEST_INTEGER || x == (x as i64) as f64;
        let mut errors = TermErrors { coefficients: 0.0, ..Default::default() };
        let integrality = &self.model().integrality_;
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let col = self.a_col[p];
            let c = col as usize;
            let coef = self.a_value[p];
            // the product of two integers is exact, and an integer column has no
            // error in its bounds. most rows need no more than this
            if integrality[c] != HighsVarType::kContinuous && !self.is_inexact(p) && is_integer(coef) {
                continue;
            }
            let bound_error = coef.abs() * self.used_bound_error(c);
            if bound_error > errors.bounds {
                errors.other_bounds = errors.bounds;
                errors.bounds = bound_error;
                errors.col = col;
            } else {
                errors.other_bounds = std_max(errors.other_bounds, bound_error);
            }
            let value = self.largest_value(c);
            let error = self.a_error[p] * value;
            if !(error > errors.coefficients) {
                continue;
            }
            // so is the product with a power of two
            if !self.is_inexact(p)
                && ((is_integer(coef) && is_integer(value)) || std_frexp(coef).0.abs() == 0.5)
            {
                continue;
            }
            errors.coefficients = error;
        }
        errors
    }

    /// whether the sides, the coefficients and the bounds of the columns of a
    /// row are exact and short. so is what the sides leave of the activity then
    pub(super) fn is_exact_row(&self, r: usize) -> bool {
        let lp = self.model();
        if self.row_rounded[r] || !is_short(lp.row_lower_[r]) || !is_short(lp.row_upper_[r]) {
            return false;
        }
        let mut cursor = PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let c = self.a_col[p] as usize;
            if self.is_inexact(p)
                || !is_short(self.a_value[p])
                || self.used_bound_error(c) > 0.0
                || !is_short(lp.col_lower_[c])
                || !is_short(lp.col_upper_[c])
                || (lp.integrality_[c] == HighsVarType::kContinuous
                    && (!is_short(self.impl_col_lower[c]) || !is_short(self.impl_col_upper[c])))
            {
                return false;
            }
        }
        true
    }

    /// the error that each row has, with that of its coefficients
    pub(super) fn row_magnitude_with_terms(&self) -> Vec<f64> {
        let mut magnitude = self.row_magnitude.clone();
        for p in 0..self.a_value.len() {
            if self.a_value[p] != 0.0 && self.is_inexact(p) {
                let r = self.a_row[p] as usize;
                magnitude[r] = std_max(
                    magnitude[r],
                    self.a_error[p] * self.largest_value(self.a_col[p] as usize) / kHighsTiny,
                );
            }
        }
        magnitude
    }

    /// `passOnRowErrors`
    pub(super) fn pass_on_row_errors(&mut self) {
        let row_magnitude = self.row_magnitude_with_terms();
        let mut side_magnitudes = self.row_magnitude.clone();
        let mut coef_errors = vec![0.0; self.row_magnitude.len()];
        for p in 0..self.a_value.len() {
            let val = self.a_value[p];
            if val == 0.0 || !self.is_inexact(p) {
                continue;
            }
            let r = self.a_row[p] as usize;
            // propagation counts only the error of storing for an integer
            if val == val.quick_floor() {
                side_magnitudes[r] = std_max(
                    side_magnitudes[r],
                    self.a_error[p] * self.largest_value(self.a_col[p] as usize) / kHighsTiny,
                );
            } else {
                coef_errors[r] = std_max(coef_errors[r], self.relative_error(Some(p)));
            }
        }
        let data = self.input.solver_mut().mipdata_mut();
        data.row_magnitude = row_magnitude;
        data.row_side_magnitude = side_magnitudes;
        data.row_coef_error = coef_errors;
    }

    /// a value of the search in this row can be off by the error of the bounds
    /// of the column. the search knows the bounds, but not their errors
    pub(super) fn pass_on_bound_error(&mut self, r: usize, c: usize, val: f64) {
        let lp = self.model();
        let bounds = [(lp.col_lower_[c], self.col_lower_error[c]), (lp.col_upper_[c], self.col_upper_error[c])];
        let data = self.input.solver_mut().mipdata_mut();
        for (bound, error) in bounds {
            if error == 0.0 {
                continue;
            }
            let magnitude = val.abs() * error / kHighsTiny;
            data.row_magnitude[r] = std_max(data.row_magnitude[r], magnitude);
            // propagation multiplies a relative error by the terms at the bounds
            // that it uses, so the bound has no error where the column is at
            // zero. it takes the largest one of the row for all terms, so a
            // large one would count too much there
            let relative = error / bound.abs();
            if relative <= K_MAX_RELATIVE_BOUND_ERROR {
                data.row_coef_error[r] = std_max(data.row_coef_error[r], relative);
            } else {
                data.row_side_magnitude[r] = std_max(data.row_side_magnitude[r], magnitude);
            }
        }
    }

    /// `isIntegral`: whether coef * scale can be taken as an integer
    pub(super) fn is_integral(&self, coef: f64, scale: f64) -> bool {
        let val = coef * scale;
        // a coefficient that would be rounded to zero is not integral: its
        // column can have a large value, and that would be left out of the row
        if val.abs() < 0.5 {
            return false;
        }
        // in a MIP, a reduction that takes the coefficients as integers moves
        // the sides or the columns by what rounding changes, and other rows can
        // multiply that. so only the error of storing them is allowed
        let change = fractionality(val, None);
        if !self.input.is_mip() {
            return change <= self.options.small_matrix_value;
        }
        if !HighsIntegers::is_storage_error(change, val) {
            return false;
        }
        // the scale magnifies that error as well. if it can exceed the
        // tolerance, a double of this size doesn't say whether the value is an
        // integer, unless it is a multiple or a quotient of integers
        if HighsIntegers::is_storage_error(self.primal_feastol, val) {
            let divisor = (1.0 / scale).quick_round();
            return coef == coef.quick_floor()
                && (scale == scale.quick_floor()
                    || (HighsIntegers::is_storage_error(divisor * scale - 1.0, 1.0) && coef % divisor == 0.0));
        }
        true
    }

    /// `isTinyInRow`: whether the row cannot determine a column with this
    /// coefficient
    pub(super) fn is_tiny_in_row(&self, r: usize, val: f64) -> bool {
        // a miss of the feasibility tolerance would move the column by one or
        // more, or by as much against the other terms of a row of small
        // coefficients. a large coefficient of another column doesn't make this
        // one worse known
        val.abs() <= self.primal_feastol * std_min(1.0, self.get_max_abs_row_val(r))
    }

    pub(super) fn is_ranged_row(&self, r: usize) -> bool {
        let lp = self.model();
        lp.row_lower_[r] != -kHighsInf && lp.row_upper_[r] != kHighsInf
    }

    /// `isRedundant(row, sumLower, sumUpper)`
    pub(super) fn is_redundant_by(&self, r: usize, sum_lower: f64, sum_upper: f64) -> bool {
        // an empty row has no column left that could satisfy it. it either makes
        // the model infeasible or goes, so allow as much as the test for
        // infeasibility
        let tolerance = if self.rowsize[r] == 0 { self.row_tolerance(r) } else { self.redundancy_tolerance(r) };
        let lp = self.model();
        sum_lower >= lp.row_lower_[r] - tolerance && sum_upper <= lp.row_upper_[r] + tolerance
    }
    /// `isRedundant(row)`
    pub(super) fn is_redundant(&self, r: usize) -> bool {
        let row = r as HighsInt;
        self.is_redundant_by(
            r,
            self.implied_row_bounds.get_sum_lower(row, 0.0),
            self.implied_row_bounds.get_sum_upper(row, 0.0),
        )
    }

    /// `replaceNonzeros`: replaces nonzeros of a row and shifts the given row
    /// side, so that nothing changes for a column at the given bound. Leaves the
    /// row alone and returns false if the shifted side cannot be stored
    /// accurately. error is that of the new values, in addition to that of
    /// storing them.
    pub(super) fn replace_nonzeros(&mut self, r: usize, is_upper: bool, changes: &[NonzeroChange], error: f64) -> bool {
        if changes.is_empty() {
            return false;
        }
        let error_of = |change: &NonzeroChange| error + K_COEFFICIENT_ERROR * change.val.abs();
        // shift the side by the coefficients as they will be stored, and round
        // it so that the row does not become tighter
        let lp = self.model();
        let mut side = HighsCDouble::from(if is_upper { lp.row_upper_[r] } else { lp.row_lower_[r] });
        for change in changes {
            let c = self.a_col[change.pos] as usize;
            side += (HighsCDouble::from(change.val) - self.a_value[change.pos]) * change.col_bound;
            // a negligible term is dropped. the row must still allow for the
            // value of the term that helps most to satisfy it
            if change.val != 0.0 && self.is_cancelled_in_row(change.val, Some(r), c, error_of(change)) {
                side -= HighsCDouble::from(change.val)
                    * (if is_upper == (change.val > 0.0) { lp.col_lower_[c] } else { lp.col_upper_[c] });
            }
        }
        let new_side = if is_upper { round_up(side) } else { -round_up(-side) };
        if (side - new_side).to_f64().abs() > 0.1 * self.primal_feastol {
            return false;
        }

        // the side now holds a part of the old terms, with the error that they
        // had. the new coefficients can be far too small to show it
        let rounded = changes.iter().any(|change| {
            !is_short(self.a_value[change.pos])
                || !is_short(change.val)
                || !is_short(change.col_bound)
                || self.is_inexact(change.pos)
                || self.used_bound_error(self.a_col[change.pos] as usize) != 0.0
        });
        self.increase_row_magnitude(r, self.term_error(r, -1) / kHighsTiny, rounded);

        for change in changes {
            self.set_nonzero(change.pos, change.val, error_of(change));
        }
        if is_upper {
            self.change_row_upper(r, new_side, false);
        } else {
            self.change_row_lower(r, new_side, false);
        }
        true
    }

    /// `setNonzero(pos, val)`: a new value that the reduction chooses does not
    /// inherit the error bound of the old one
    pub(super) fn set_nonzero_value(&mut self, p: usize, val: f64) {
        self.set_nonzero(p, val, K_COEFFICIENT_ERROR * val.abs());
    }

    /// `setNonzero(pos, val, error)`: replaces the value of an existing nonzero
    pub(super) fn set_nonzero(&mut self, p: usize, val: f64, error: f64) {
        let (row, col) = (self.a_row[p], self.a_col[p]);
        let (r, c) = (row as usize, col as usize);
        self.mark_changed_row(r);
        self.mark_changed_col(c);
        self.a_error[p] = error;
        if self.is_cancelled_in_row(val, Some(r), c, error) {
            self.unlink(p);
            return;
        }
        // store the new coefficient before the activities are updated, since the
        // resets in matrix_non_zero_changed may update implied bounds in a
        // cascade, which requires the modified matrix
        let old_coef = std::mem::replace(&mut self.a_value[p], val);
        self.matrix_non_zero_changed(row, col, old_coef, val, false, false);
        // Most of a coefficient can cancel, and what is left keeps the error of
        // what was there. Over the range of the column that is an error of the
        // row, like one of its sides. error is a multiple of the rounding
        // errors, and a fifth of it covers them
        let lp = self.model();
        let size = std_max(
            std_max(lp.col_lower_[c], self.impl_col_lower[c]).abs(),
            std_min(lp.col_upper_[c], self.impl_col_upper[c]).abs(),
        );
        if error > 10.0 * K_COEFFICIENT_ERROR * val.abs() && size != kHighsInf {
            self.increase_row_magnitude(r, 0.2 * error * size / kHighsTiny, true);
        }
    }

    /// `HPRESOLVE_CHECKED_CALL(changeColUpper(...))` for a bound with the error
    /// of its row: `changeColLower` if `lower`, else `changeColUpper`
    pub(super) fn change_col_bound_with_error(&mut self, c: usize, value: f64, lower: bool, error: f64) -> Result {
        if lower {
            self.change_col_lower(c, value, error, 0.0)
        } else {
            self.change_col_upper(c, value, error, 0.0)
        }
    }
}
