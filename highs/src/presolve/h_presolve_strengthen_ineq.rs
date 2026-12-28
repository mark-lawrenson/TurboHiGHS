//! Port of `highs/presolve/HPresolveStrengthenIneq.cpp`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{round_up, std_max, NonzeroChange};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_matrix_slice::PreOrderCursor;
use crate::util::highs_utils::fractionality;

impl HPresolve<'_> {
    pub(super) fn strengthen_inequalities(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // position, and whether the term is complemented (-1 in C++ is false)
        let mut terms: Vec<(usize, bool)> = Vec::new();
        let mut costs = Vec::new();
        let mut upper = Vec::new();
        let mut indices = Vec::new();
        let mut cover = Vec::new();
        let mut coefs = Vec::new();
        let mut changes = Vec::new();
        let tol = self.primal_feastol;
        let small = self.options.small_matrix_value;
        for r in 0..self.rowsize.len() {
            let lp = self.model();
            let (lower, upper_side) = (lp.row_lower_[r], lp.row_upper_[r]);
            let limit = 1000.max((lp.num_col_ - self.num_deleted_cols) / 20);
            if self.rowsize[r] <= 1 || self.rowsize[r] > limit || (lower != -kHighsInf && upper_side != kHighsInf) {
                continue;
            }
            let (scale, side) = if lower != -kHighsInf {
                (-1., lower)
            } else {
                (1., upper_side)
            };
            // largest absolute value that violation is computed from
            let mut magnitude = self.side_magnitude(r);
            let mut violation = HighsCDouble::from(-scale * side);
            let mut continuous = HighsCDouble::from(0.);
            let mut negligible = HighsCDouble::from(0.);
            terms.clear();
            costs.clear();
            upper.clear();
            indices.clear();
            let mut skip = false;
            // whether every term is a binary column, or its complement, times one
            let mut unit_terms = true;
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                let c = self.a_col[p] as usize;
                let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
                if lo == -kHighsInf || hi == kHighsInf {
                    skip = true;
                    break;
                }
                let weight = self.a_value[p] * scale;
                let ub = HighsCDouble::from(hi) - HighsCDouble::from(lo);
                let bound = if weight > 0. { hi } else { lo };
                violation += HighsCDouble::from(bound) * weight;
                magnitude = std_max(magnitude, weight.abs() * bound.abs());
                unit_terms = unit_terms
                    && weight.abs() == 1.
                    && ub == 1.
                    && lp.integrality_[c] != HighsVarType::kContinuous;
                let contribution = weight.abs() * ub;
                if lp.integrality_[c] == HighsVarType::kContinuous {
                    continuous += contribution;
                } else if contribution <= tol {
                    negligible += contribution;
                } else {
                    indices.push(costs.len());
                    terms.push((p, weight > 0.));
                    costs.push(HighsCDouble::from(weight.abs()));
                    upper.push(ub);
                }
            }
            if r % 100 == 0 || 10 * self.rowsize[r] > limit {
                checked!(self.check_time_limit());
            }
            if skip {
                continue;
            }
            if violation <= tol {
                checked!(self.row_presolve(stack, r));
                continue;
            }

            // bound on the rounding error of violation. a small difference of large
            // values has the error of the large ones
            let row_term_error = self.term_error(r, -1);
            let error = std_max(kHighsTiny * std_max(1., magnitude), row_term_error);
            let small_val = std_max(std_max(100. * tol, tol * violation.to_f64()), error);
            // set packing, set covering and cardinality rows can't be strengthened.
            // in each step below, one of the terms and an integer slack form the
            // cover, and the violation decreases by one. so the violation stays the
            // number of terms left, or more, and no coefficient of one is above it
            if unit_terms && small_val < 0.5 && fractionality(violation.to_f64(), None) == 0. {
                continue;
            }
            while violation - continuous - negligible > small_val && !indices.is_empty() {
                pdqsort_by(&mut indices, |&i, &j| (costs[i], i) > (costs[j], j));
                let mut lambda = violation - continuous - negligible;
                cover.clear();
                for &i in indices.iter().rev() {
                    let delta = upper[i] * costs[i];
                    if upper[i] <= 1000. && costs[i] > small_val && lambda - delta <= small_val {
                        cover.push(i);
                    } else {
                        lambda -= delta;
                    }
                }
                if cover.is_empty() || lambda <= small_val {
                    break;
                }
                let mut alpha = costs[cover[0]];
                for &i in &cover[1..] {
                    if if costs[i] <= 1e-3 || alpha <= 1e-3 {
                        costs[i] > alpha
                    } else {
                        costs[i] < alpha
                    } {
                        alpha = costs[i];
                    }
                }
                // the error of lambda grows when it is divided by a small
                // coefficient. if it takes the ratio past an integer, rounding up
                // cuts off points
                let tolerance = std_max(tol, error / alpha.to_f64());
                let rhs = (lambda / alpha - tolerance).ceil().max(HighsCDouble::from(1.));
                let mut slack = -rhs;
                let mut step = HighsCDouble::from(kHighsInf);
                coefs.clear();
                for &i in &cover {
                    // the ratio is positive, so the coefficient is at least one,
                    // also when the ratio is less than the tolerance
                    let coef =
                        (costs[i].min(lambda) / alpha - small).ceil().max(HighsCDouble::from(1.)).to_f64();
                    coefs.push(coef);
                    slack += upper[i] * coef;
                    step = step.min(costs[i] / coef);
                }
                // a row that can miss its side by less than the tolerance can give a
                // cover whose right hand side was rounded up beyond what its members
                // reach. the slack then has no feasible value, and the loop would
                // take steps of zero without end. nothing has been changed yet, so
                // stop with the last state
                if slack < 0. {
                    break;
                }
                step = step.min(violation / rhs);
                violation -= step * rhs;
                for (&i, &coef) in cover.iter().zip(&coefs) {
                    costs[i] -= step * coef;
                    if costs[i] * upper[i] <= tol {
                        if costs[i] > 0. {
                            negligible += costs[i] * upper[i];
                        }
                        costs[i] = HighsCDouble::from(0.);
                    }
                }
                indices.retain(|&i| costs[i] > 0.);
                if step * slack <= tol {
                    negligible += step * slack;
                } else {
                    indices.push(costs.len());
                    costs.push(step);
                    upper.push(slack);
                }
            }
            // coefficients that are larger by the error of the row are valid, so
            // with that room they are as good as exact ones
            let mut row_error = std_max(
                if self.row_magnitude[r] == 0. { 0. } else { kHighsTiny * std_max(1., magnitude) },
                row_term_error,
            );
            // the room matters only if a coefficient is larger than without it
            if row_error != 0.
                && indices.iter().any(|&i| i < terms.len() && costs[i] > violation + tol)
                && self.is_exact_row(r)
            {
                row_error = 0.;
            }
            if terms.iter().any(|&(p, _)| !self.is_accurate(self.a_col[p] as usize, violation.to_f64(), row_error)) {
                violation += row_error;
                row_error = 0.;
            }
            // Slack terms participate in later covers but have no entry in the original matrix.
            let threshold = (violation + tol).to_f64();
            indices.retain(|&i| i < terms.len() && !(costs[i].abs() <= threshold));
            if indices.is_empty() {
                continue;
            }
            // update non-zeros and the side of the row
            changes.clear();
            for &i in &indices {
                let (pos, at_upper) = terms[i];
                // the absolute value of the coefficient is reduced by this amount
                let reduction = costs[i] - violation;
                let old = self.a_value[pos];
                let absval = HighsCDouble::from(old.abs()) - reduction;
                let c = self.a_col[pos] as usize;
                let lp = self.model();
                changes.push(NonzeroChange {
                    pos,
                    val: 1f64.copysign(old) * round_up(absval),
                    col_bound: if at_upper { lp.col_upper_[c] } else { lp.col_lower_[c] },
                });
            }
            self.replace_nonzeros(r, scale > 0., &changes, row_error);
        }
        Result::kOk
    }
}
