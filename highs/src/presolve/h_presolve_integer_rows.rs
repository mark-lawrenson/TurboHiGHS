//! Port of the part of `HPresolve::rowPresolve` (`highs/presolve/HPresolve.cpp`)
//! for inequalities and ranged rows with integer columns.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{round_up, std_max, std_min, NonzeroChange};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

/// What `checkScaleRow` computes for a row that can be scaled to integers.
struct ScaledRow {
    coefs: Vec<f64>,
    rounded_lhs: HighsCDouble,
    rounded_rhs: HighsCDouble,
    fraction_lhs: HighsCDouble,
    fraction_rhs: HighsCDouble,
    min_shift: HighsCDouble,
    max_shift: HighsCDouble,
    max_val: f64,
    lhs_tightened: bool,
    rhs_tightened: bool,
    is_infeasible: bool,
    scale: HighsCDouble,
}

/// `roundRhs`: returns the rounded side, its fraction, and whether rounding
/// tightens it by at least `min_tightening`
fn round_rhs(
    rhs: HighsCDouble,
    min_tightening: HighsCDouble,
    direction: f64,
    tolerance: f64,
    rounding_tol: f64,
) -> (HighsCDouble, HighsCDouble, bool) {
    let rounded = direction * (direction * rhs + rounding_tol).floor();
    let fraction = direction * (rhs - rounded);
    (rounded, fraction, fraction >= min_tightening - tolerance)
}

impl HPresolve<'_> {
    /// `canRoundSides`: a scale magnifies the rounding error of the sides. if
    /// that can be more than half a unit, the integer that a side stands for is
    /// unknown
    fn can_round_sides(&self, r: usize, scale: f64) -> bool {
        self.side_error(r) * scale.abs() <= 0.5
    }

    /// The part of `rowPresolve` for rows that are no equation and have integer
    /// columns.
    pub(super) fn presolve_integer_inequality(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let positions = self.get_row_positions(r);
        if self.rowsize[r] == self.rowsize_integer[r] + self.rowsize_impl_int[r] {
            let coefs: Vec<f64> = positions.iter().map(|&p| self.a_value[p]).collect();
            let small = self.options.small_matrix_value;
            let lp = self.model();
            let int_scale = HighsIntegers::integral_scale(
                &coefs,
                if lp.row_lower_[r] == -kHighsInf { self.primal_feastol } else { small },
                if lp.row_upper_[r] == kHighsInf { self.primal_feastol } else { small },
            );
            if int_scale != 0.0 {
                self.round_sides_to_multiples(r, &positions, int_scale);
                checked!(self.scale_row_to_integers(r, &positions, &coefs, int_scale));
            } else if !self.is_ranged(r as HighsInt) {
                self.strengthen_chvatal_gomory(r, &positions, &coefs);
            }
        }

        // check for redundancy again
        checked!(self.check_row_redundant(stack, r));
        if self.row_deleted[r] {
            return Result::kOk;
        }

        if self.model().row_lower_[r] == -kHighsInf {
            // <= constraint: try to strengthen coefficients
            let implied_upper = self.integral_activity_bound(r, &positions, 1.0);
            if implied_upper != kHighsInf {
                let max_abs_coef = implied_upper - self.model().row_upper_[r];
                self.strengthen_coefs(r, &positions, 1.0, max_abs_coef);
            }
        }
        if self.model().row_upper_[r] == kHighsInf {
            // >= constraint: try to strengthen coefficients
            let implied_lower = self.integral_activity_bound(r, &positions, -1.0);
            if implied_lower != -kHighsInf {
                let max_abs_coef = self.model().row_lower_[r] - implied_lower;
                self.strengthen_coefs(r, &positions, -1.0, max_abs_coef);
            }
        }
        Result::kOk
    }

    /// `checkScaleRow`
    fn check_scale_row(&self, r: usize, positions: &[usize], coefs: &[f64], int_scale: f64) -> Option<ScaledRow> {
        let lp = self.model();
        let (row_lower, row_upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        let lhs_finite = row_lower != -kHighsInf;
        let rhs_finite = row_upper != kHighsInf;
        let col_bounds = |i: usize| {
            let c = self.a_col[positions[i]] as usize;
            (lp.col_lower_[c], lp.col_upper_[c])
        };
        // round the scaled coefficients to the nearest integers, and find the
        // one that counts most over the bounds of its column
        let mut int_coefs = Vec::with_capacity(coefs.len());
        let mut max_val = 0.0;
        let mut reference = 0;
        let mut ref_range = -1.0;
        for (i, &coef) in coefs.iter().enumerate() {
            let int_coef = (HighsCDouble::from(coef) * int_scale + 0.5).floor().to_f64();
            int_coefs.push(int_coef);
            max_val = std_max(int_coef.abs(), max_val);
            if int_coef == 0.0 {
                continue;
            }
            let (lb, ub) = col_bounds(i);
            let range = int_coef.abs() * (ub - lb);
            if range > ref_range {
                reference = i;
                ref_range = range;
            }
        }
        if ref_range < 0.0 {
            return None;
        }
        let mut storage_error = 0.0;
        // int_scale is rounded, so measure against the scale that makes this
        // coefficient integral. it leaves no difference at all in a row that is a
        // multiple of the integral one, since the products of two doubles below
        // are exact
        let (ref_int, ref_coef) = (int_coefs[reference], coefs[reference]);
        let scale = HighsCDouble::from(ref_int) / ref_coef;
        if !self.can_round_sides(r, scale.to_f64()) {
            return None;
        }
        let mut min_shift = HighsCDouble::from(0.0);
        let mut max_shift = HighsCDouble::from(0.0);
        for (i, &coef) in coefs.iter().enumerate() {
            let mut coef_delta = HighsCDouble::from(int_coefs[i]) * ref_coef - HighsCDouble::from(ref_int) * coef;
            if coef_delta == 0.0 {
                continue;
            }
            coef_delta /= ref_coef;
            // the activity of the row changes by coef_delta * x. add up the
            // smallest and the largest change over the bounds of the columns,
            // however small coef_delta is: a bound can be large
            let (lb, ub) = col_bounds(i);
            let abs_delta = coef_delta.to_f64().abs();
            let is_storage_error = HighsIntegers::is_storage_error(abs_delta, int_coefs[i]);
            if lb == -kHighsInf || ub == kHighsInf {
                if is_storage_error && self.is_integral(coef, scale.to_f64()) {
                    continue;
                }
                return None;
            }
            if is_storage_error {
                storage_error += abs_delta * std_max(lb.abs(), ub.abs());
            }
            min_shift += coef_delta * (if coef_delta > 0.0 { lb } else { ub });
            max_shift += coef_delta * (if coef_delta > 0.0 { ub } else { lb });
        }
        // relax the sides, so that the integral row holds wherever the scaled one
        // does
        let mut lhs = HighsCDouble::from(row_lower);
        let mut rhs = HighsCDouble::from(row_upper);
        if lhs_finite {
            lhs *= scale;
            lhs += min_shift;
        }
        if rhs_finite {
            rhs *= scale;
            rhs += max_shift;
        }
        // the scaled row holds in turn wherever the integral one does if rounding
        // tightens a side by the whole range of the change. what is missing must
        // be within the feasibility tolerance of the row before scaling, or
        // within the rounding error of its sides if that is larger. such a side
        // would cut off points of the integral row
        let min_tightening = max_shift - min_shift;
        let rounding_tol = self.rounding_tolerance(r, scale.to_f64());
        let tolerance = if self.side_error(r) > self.primal_feastol {
            rounding_tol
        } else {
            std_min(self.options.small_matrix_value, self.primal_feastol * int_scale)
        };
        // round left-hand and right-hand sides
        let zero = HighsCDouble::from(0.0);
        let (rounded_lhs, fraction_lhs, lhs_tightened) = if lhs_finite {
            round_rhs(lhs, min_tightening, -1.0, tolerance, rounding_tol)
        } else {
            (HighsCDouble::from(-kHighsInf), zero, false)
        };
        let (rounded_rhs, fraction_rhs, rhs_tightened) = if rhs_finite {
            round_rhs(rhs, min_tightening, 1.0, tolerance, rounding_tol)
        } else {
            (HighsCDouble::from(kHighsInf), zero, false)
        };
        // the coefficients may be integral but for the error of storing decimals
        // as doubles. a side that this error alone rounds to the next integer
        // would cut off points with large activities
        if (lhs_finite && (lhs - rounding_tol - storage_error).ceil() != rounded_lhs)
            || (rhs_finite && (rhs + rounding_tol + storage_error).floor() != rounded_rhs)
        {
            return None;
        }
        // check for infeasibility
        let is_infeasible = lhs_finite && rhs_finite && rounded_rhs < rounded_lhs - 0.5;
        // beyond 2^53 not every integer is a double, and a side that is off by
        // one cuts off points
        const K_MAX_INTEGER: f64 = 9007199254740992.0;
        let representable = max_val <= K_MAX_INTEGER
            && (!lhs_finite || rounded_lhs.abs() <= K_MAX_INTEGER)
            && (!rhs_finite || rounded_rhs.abs() <= K_MAX_INTEGER);
        (is_infeasible || representable).then_some(ScaledRow {
            coefs: int_coefs,
            rounded_lhs,
            rounded_rhs,
            fraction_lhs,
            fraction_rhs,
            min_shift,
            max_shift,
            max_val,
            lhs_tightened,
            rhs_tightened,
            is_infeasible,
            scale,
        })
    }

    /// `scaleRow`: stores the integral row divided by `scalar`
    fn store_scaled_row(&mut self, r: usize, positions: &[usize], scaled: &ScaledRow, scalar: f64) {
        if scaled.rounded_lhs != -kHighsInf {
            self.change_row_lower(r, (scaled.rounded_lhs / scalar).to_f64(), false);
        }
        if scaled.rounded_rhs != kHighsInf {
            self.change_row_upper(r, (scaled.rounded_rhs / scalar).to_f64(), false);
        }
        // store every coefficient that the sides were computed for: a small
        // difference can count over the range of a column
        for (&p, &coef) in positions.iter().zip(&scaled.coefs) {
            let val = (HighsCDouble::from(coef) / scalar).to_f64();
            if self.a_value[p] != val {
                self.set_nonzero_value(p, val);
            }
        }
    }

    /// Scales a row to integers and rounds its sides if that tightens it.
    fn scale_row_to_integers(&mut self, r: usize, positions: &[usize], coefs: &[f64], int_scale: f64) -> Result {
        let Some(scaled) = self.check_scale_row(r, positions, coefs, int_scale) else {
            return Result::kOk;
        };
        if scaled.is_infeasible {
            return Result::kPrimalInfeasible;
        }
        let (lhs_tightened, rhs_tightened) = (scaled.lhs_tightened, scaled.rhs_tightened);
        let (row_lower, row_upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        // only accept row whose sides were tightened
        let ranged_or_equation = lhs_tightened && rhs_tightened;
        if !(ranged_or_equation
            || (lhs_tightened && row_upper == kHighsInf)
            || (rhs_tightened && row_lower == -kHighsInf))
        {
            return Result::kOk;
        }
        // check if constraint can be scaled to integral values: not if maximum
        // value in scaled row and scalar are too large
        if !(scaled.max_val > 1000.0 && int_scale > 100.0) {
            self.store_scaled_row(r, positions, &scaled, 1.0);
        } else if ranged_or_equation {
            // scale value is large, just tighten the sides. the coefficients stay
            // as they are, so take out the change that the integral ones made to
            // the activity
            let lhs = (scaled.rounded_lhs - scaled.max_shift) / scaled.scale;
            let rhs = (scaled.rounded_rhs - scaled.min_shift) / scaled.scale;
            if rhs < row_upper - self.primal_feastol {
                self.change_row_upper(r, rhs.to_f64(), false);
            }
            if lhs > self.model().row_lower_[r] + self.primal_feastol {
                self.change_row_lower(r, lhs.to_f64(), false);
            }
        } else {
            // <= or >= inequality
            // scale value is large, so we scale back the altered constraint. the
            // scaled back constraint must be stronger than the original
            // constraint for this to make sense
            let needed = scaled.max_shift - scaled.min_shift - self.primal_feastol;
            if (rhs_tightened && scaled.fraction_rhs < needed) || (lhs_tightened && scaled.fraction_lhs < needed) {
                self.store_scaled_row(r, positions, &scaled, int_scale);
            }
        }
        Result::kOk
    }

    /// Chvatal-Gomory strengthening.
    /// See section 3.4 "Chvatal-Gomory strengthening of inequalities",
    /// Achterberg et al., Presolve Reductions in Mixed Integer Programming,
    /// INFORMS Journal on Computing 32(2):473-506.
    fn strengthen_chvatal_gomory(&mut self, r: usize, positions: &[usize], coefs: &[f64]) {
        const K_MAX_DYNAMISM: f64 = 1e5;
        let row_term_error = self.term_error(r, -1);
        // convert to >= inequality
        // direction = -1: <= constraint, direction = 1: >= constraint
        let lp = self.model();
        let direction = if lp.row_upper_[r] != kHighsInf { -1.0 } else { 1.0 };
        let mut rhs = HighsCDouble::from(if direction < 0.0 { -lp.row_upper_[r] } else { lp.row_lower_[r] });

        // complement or shift variables to have lower bounds of zero
        let mut min_abs_coef = kHighsInf;
        let mut max_abs_coef = 0.0;
        // the bound that each column is measured from, and its range
        let mut shifts = Vec::with_capacity(coefs.len());
        let mut ranges = Vec::with_capacity(coefs.len());
        for (&p, &coef) in positions.iter().zip(coefs) {
            let c = self.a_col[p] as usize;
            let (lb, ub) = (lp.col_lower_[c], lp.col_upper_[c]);
            let val = direction * coef;
            min_abs_coef = std_min(min_abs_coef, val.abs());
            max_abs_coef = std_max(max_abs_coef, val.abs());
            let shift = if val < 0.0 && ub != kHighsInf {
                ub
            } else if val > 0.0 && lb != -kHighsInf {
                lb
            } else {
                // unbounded variable; cannot shift or complement!
                return;
            };
            rhs -= val * HighsCDouble::from(shift);
            shifts.push(shift);
            ranges.push(ub - lb);
        }

        // set up scalars suggested by Achterberg et al.
        let mut scalars = vec![1.0];
        if max_abs_coef / min_abs_coef <= K_MAX_DYNAMISM {
            for t in 1..=5 {
                let t = t as f64;
                scalars.extend([t / max_abs_coef, t / min_abs_coef, (2.0 * t - 1.0) / (2.0 * min_abs_coef)]);
            }
        }
        scalars.sort_by(f64::total_cmp);
        scalars.dedup();

        // find a scalar that produces improved coefficients
        let mut rounded = vec![0.0; coefs.len()];
        let Some(mut rounded_rhs) =
            scalars.into_iter().find_map(|s| self.round_row(r, s, rhs, coefs, &ranges, row_term_error, &mut rounded))
        else {
            return;
        };

        // undo complementation and shifting
        for (i, &coef) in coefs.iter().enumerate() {
            if direction * coef < 0.0 {
                // uncomplement
                rounded[i] = -rounded[i];
            }
            rounded_rhs += rounded[i] * HighsCDouble::from(shifts[i]);
            // flip coefficient sign for <= inequality
            rounded[i] *= direction;
        }
        // flip rhs sign for <= inequality
        rounded_rhs *= direction;

        // replace row by rounded one
        if direction < 0.0 {
            self.change_row_upper(r, rounded_rhs.to_f64(), false);
        } else {
            self.change_row_lower(r, rounded_rhs.to_f64(), false);
        }
        // store every coefficient that the side was computed for: a small
        // difference can count over the range of a column
        for (i, &p) in positions.iter().enumerate() {
            if rounded[i] != coefs[i] {
                self.set_nonzero_value(p, rounded[i]);
            }
        }
    }

    /// `roundRow`: rounds the row with the given scalar, and returns the rounded
    /// side if that improves a coefficient
    fn round_row(
        &self,
        r: usize,
        s: f64,
        rhs: HighsCDouble,
        coefs: &[f64],
        ranges: &[f64],
        row_term_error: f64,
        rounded: &mut [f64],
    ) -> Option<HighsCDouble> {
        if !self.can_round_sides(r, s) {
            return None;
        }
        let small = self.options.small_matrix_value;
        let scalar = HighsCDouble::from(s);
        // round coefficients. one that is a little above an integer is rounded
        // down, and what it loses counts over the bounds of its column
        let mut lost = HighsCDouble::from(0.0);
        for (i, &coef) in coefs.iter().enumerate() {
            // coefficient sign has not been flipped for complemented variables;
            // take absolute value of coefficient.
            let scaled_coef = coef.abs() * scalar;
            rounded[i] = (scaled_coef - kHighsTiny).ceil().to_f64();
            let excess = scaled_coef - rounded[i];
            if excess <= 0.0 {
                continue;
            }
            if ranges[i] != kHighsInf {
                lost += excess * ranges[i];
            } else if !HighsIntegers::is_storage_error(excess.to_f64(), scaled_coef.to_f64()) {
                return None;
            }
        }
        // round rhs (using feasibility tolerance)
        let rounded_rhs = (rhs * scalar
            - lost
            - std_max(self.rounding_tolerance(r, s), std_min(0.5, row_term_error * s)))
        .ceil();
        if rounded_rhs <= self.primal_feastol {
            return None;
        }
        let rhs_ratio = rhs / rounded_rhs;
        // the most that a point of the rounded row can violate the original one
        // by
        let mut max_violation = HighsCDouble::from(0.0);
        let mut accept = false;
        for (i, &coef) in coefs.iter().enumerate() {
            let abs_coef = coef.abs();
            // compare "normalised" coefficients, i.e. coefficients divided by
            // corresponding rhs.
            let threshold = (rounded[i] * rhs_ratio).to_f64();
            // return if coefficient is weaker
            if abs_coef < threshold - small {
                return None;
            }
            // a coefficient that is only a little weaker counts over the bounds
            // of its column
            let deficit = rounded[i] * rhs_ratio - abs_coef;
            if deficit > 0.0
                && (ranges[i] != kHighsInf || !HighsIntegers::is_storage_error(deficit.to_f64(), abs_coef))
            {
                max_violation += deficit * ranges[i];
            }
            // accept rounding if at least one coefficient is improved
            accept = accept || abs_coef > threshold + small;
        }
        (accept && max_violation <= 0.1 * self.primal_feastol).then_some(rounded_rhs)
    }

    /// `integralImplBounds`: Strengthening the coefficient of an integer column
    /// is valid only at integral bounds of the column: it uses that a column
    /// below its upper bound is at least one below it. An implied bound of an
    /// integer column that is within the feasibility tolerance of its column
    /// bound is not rounded into the column bound, so round it here, both in the
    /// bound on the activity of the row and where the side of the row is
    /// shifted.
    fn integral_impl_bounds(&self, row: HighsInt, col: HighsInt) -> (f64, f64) {
        let bounds = self.var_bounds(col);
        let lower = self.implied_row_bounds.get_impl_var_lower(row, bounds);
        let upper = self.implied_row_bounds.get_impl_var_upper(row, bounds);
        if self.model().integrality_[col as usize] == HighsVarType::kContinuous {
            return (lower, upper);
        }
        ((lower - self.primal_feastol).quick_ceil(), (upper + self.primal_feastol).quick_floor())
    }

    /// `integralActivityBound`: the bound on the activity of the row (direction
    /// = 1: upper, -1: lower) from the rounded bounds of its integer columns. it
    /// is summed up here in extended precision, since the side of the row may
    /// cancel most of it
    fn integral_activity_bound(&self, r: usize, positions: &[usize], direction: f64) -> HighsCDouble {
        let row = r as HighsInt;
        let sum = if direction > 0.0 {
            self.implied_row_bounds.get_sum_upper(row, 0.0)
        } else {
            self.implied_row_bounds.get_sum_lower(row, 0.0)
        };
        if direction * sum == kHighsInf {
            return HighsCDouble::from(sum);
        }
        let mut bound = HighsCDouble::from(0.0);
        for &p in positions {
            let val = self.a_value[p];
            if val == 0.0 {
                continue;
            }
            let (lower, upper) = self.integral_impl_bounds(row, self.a_col[p]);
            bound += HighsCDouble::from(val) * (if direction * val > 0.0 { upper } else { lower });
        }
        bound
    }

    /// `strengthenCoefs`
    fn strengthen_coefs(&mut self, r: usize, positions: &[usize], direction: f64, mut max_abs_coef: HighsCDouble) {
        debug_assert!(max_abs_coef >= 0.0);
        // most rows have no coefficient that is larger
        let max_coef = max_abs_coef.to_f64();
        if !positions.iter().any(|&p| self.a_value[p].abs() > max_coef) {
            return;
        }

        // the new coefficient is what the activity of the row can pass its side
        // by. it has the error of the row, and must not be too small
        let row_term_error = self.term_error(r, -1);
        let error = std_max(self.side_error(r), row_term_error);
        if max_abs_coef <= error {
            return;
        }
        // the activity is summed up in extended precision, so it is exact if the
        // sides and the coefficients are
        let mut row_error =
            std_max(if self.row_magnitude[r] == 0.0 { 0.0 } else { self.side_error(r) }, row_term_error);
        if row_error != 0.0 && self.is_exact_row(r) {
            row_error = 0.0;
        }
        // a coefficient that is larger by the error is valid, so with that room
        // it is as good as an exact one
        let add_error = error > self.primal_feastol * max_abs_coef.min(HighsCDouble::from(1.0));
        let add_row_error = !add_error
            && positions.iter().any(|&p| {
                self.a_value[p].abs() > max_abs_coef
                    && !self.is_accurate(self.a_col[p] as usize, max_abs_coef.to_f64(), row_error)
            });
        if add_error {
            max_abs_coef += error;
        } else if add_row_error {
            max_abs_coef += row_error;
        }

        let new_abs_coef = round_up(max_abs_coef);
        if (max_abs_coef - new_abs_coef).to_f64().abs() > 0.1 * self.primal_feastol {
            return;
        }

        let mut changes = Vec::new();
        for &p in positions {
            let col = self.a_col[p];
            let val = direction * self.a_value[p];
            // skip continuous variables
            if self.model().integrality_[col as usize] == HighsVarType::kContinuous {
                continue;
            }
            let (col_lower, col_upper) = self.integral_impl_bounds(r as HighsInt, col);
            if val > max_abs_coef + self.primal_feastol {
                changes.push(NonzeroChange { pos: p, val: direction * new_abs_coef, col_bound: col_upper });
            } else if val < -max_abs_coef - self.primal_feastol {
                changes.push(NonzeroChange { pos: p, val: -direction * new_abs_coef, col_bound: col_lower });
            }
        }
        self.replace_nonzeros(
            r,
            direction > 0.0,
            &changes,
            if add_error || add_row_error { 0.0 } else { row_error },
        );
    }
}
