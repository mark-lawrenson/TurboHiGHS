//! Port of `highs/presolve/HPresolveSparsify.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{error_of_sum, std_max};
use super::highs_postsolve_stack::{HighsPostsolveStack, Nonzero};
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_splay::highs_splay;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq)]
struct Scale(f64);

impl Eq for Scale {}
impl Ord for Scale {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap()
    }
}
impl PartialOrd for Scale {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl HPresolve<'_> {
    pub(super) fn find_nonzero(&mut self, r: usize, col: HighsInt) -> Option<usize> {
        if self.rowroot[r] == -1 {
            return None;
        }
        let root = highs_splay(&col, self.rowroot[r], &mut self.ar_left, &mut self.ar_right, |i| {
            self.a_col[i as usize]
        });
        self.rowroot[r] = root;
        (self.a_col[root as usize] == col).then_some(root as usize)
    }

    /// `cancels`: whether adding scale times the equation leaves a coefficient
    /// that `add_to_matrix` takes as zero. a coefficient that is only small would
    /// stay in the row, and its column would then have to make up for rounding
    /// errors
    fn sparsify_cancels(&self, pos: usize, eq_pos: usize, mut scale: f64) -> bool {
        // the row gets its old unit back before the equation is added
        let r = self.a_row[pos] as usize;
        scale *= self.row_unit[r];
        let coef = self.get_restored_coefficient(pos);
        let val = scale * self.a_value[eq_pos];
        self.is_cancelled_in_row(
            coef.0 + val,
            Some(r),
            self.a_col[eq_pos] as usize,
            error_of_sum(coef.0, coef.1, val, self.error_of_multiple(eq_pos, scale)),
        )
    }

    /// `magnifiesSideError`: whether adding scale times the equation leaves an
    /// integer column with a coefficient so small that the rounding error of the
    /// sides can move a bound of the column past an integer. the sides can almost
    /// cancel as well, and then only `row_magnitude` still tells how large that
    /// error is. what is left of a coefficient that cancels is dropped, so its
    /// term adds to the error
    fn magnifies_side_error(&mut self, eq: usize, positions: &[usize], r: usize, scale: f64) -> bool {
        let row_error = self.side_error(r);
        let eq_error = scale.abs() * self.side_error(eq);
        let mut dropped = 0.0;
        for &eq_pos in positions {
            let col = self.a_col[eq_pos];
            if let Some(p) = self.find_nonzero(r, col) {
                if self.sparsify_cancels(p, eq_pos, scale) {
                    dropped +=
                        (self.a_value[p] + scale * self.a_value[eq_pos]).abs() * self.largest_value(col as usize);
                }
            }
        }
        let error = std_max(row_error, eq_error) + dropped;
        for &eq_pos in positions {
            let col = self.a_col[eq_pos];
            if self.model().integrality_[col as usize] == HighsVarType::kContinuous {
                continue;
            }
            let mut val = scale * self.a_value[eq_pos];
            if let Some(p) = self.find_nonzero(r, col) {
                if self.sparsify_cancels(p, eq_pos, scale) {
                    continue;
                }
                val += self.a_value[p];
            }
            if error > self.primal_feastol * val.abs() {
                return true;
            }
        }
        // the other columns of the row keep their coefficients, so they are only
        // worse off if the equation has the larger error, or a term is dropped
        if eq_error <= row_error && dropped == 0.0 {
            return false;
        }
        self.get_row_vector(r).any(|nz| {
            let col = nz.index();
            self.model().integrality_[col as usize] != HighsVarType::kContinuous
                && !(error <= self.primal_feastol * nz.value().abs())
                && positions.iter().all(|&eq_pos| self.a_col[eq_pos] != col)
        })
    }

    /// `losesAccuracy`
    fn sparsify_loses_accuracy(&mut self, positions: &[usize], r: usize, mut scale: f64) -> bool {
        scale *= self.row_unit[r];
        self.input.is_mip()
            && positions.iter().any(|&eq_pos| {
                !self.stays_accurate(
                    r,
                    self.a_col[eq_pos],
                    scale * self.a_value[eq_pos],
                    self.error_of_multiple(eq_pos, scale),
                )
            })
    }

    pub(super) fn sparsify(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleSparsify as HighsInt);
        checked!(self.remove_row_singletons(stack));
        checked!(self.remove_doubleton_equations(stack));
        let equations: Vec<_> = self.equations.iter().map(|&(_, r)| r).collect();
        let min_value = self.primal_feastol.sqrt();
        let mut targets = Vec::new();
        let mut scales = BTreeMap::<Scale, HighsInt>::new();
        for eq in equations {
            if self.row_deleted[eq] {
                continue;
            }
            checked!(self.check_time_limit());
            // a row plus a multiple of a cut row is weaker once the cut row is gone
            if self.input.is_mip() && stack.is_cut_row(eq as HighsInt) {
                continue;
            }
            let positions = self.get_row_positions(eq);
            let mut sparse = [(HighsInt::MAX, -1); 2];
            for &p in &positions {
                let col = self.a_col[p];
                let len = self.colsize[col as usize];
                if len < sparse[0].0 {
                    sparse[1] = sparse[0];
                    sparse[0] = (len, col);
                } else if len < sparse[1].0 {
                    sparse[1] = (len, col);
                }
            }
            targets.clear();
            let first = sparse[0].1 as usize;
            for (pass, (_, pivot)) in sparse.into_iter().enumerate() {
                if pass == 1
                    && self.model().integrality_[first] == HighsVarType::kInteger
                    && self.model().col_upper_[first] - self.model().col_lower_[first] >= 1.5
                {
                    break;
                }
                let mut pos = self.colhead[pivot as usize];
                'candidate: while pos != -1 {
                    let i = pos as usize;
                    pos = self.a_next[i];
                    let r = self.a_row[i] as usize;
                    if r == eq {
                        continue;
                    }
                    // allow no fillin if a completely continuous row is used to
                    // cancel a row that has integers as there are instances where
                    // this leads to a huge deterioration of cut performance
                    let max_misses =
                        if self.rowsize_integer[eq] == 0 && self.rowsize_integer[r] != 0 { 0 } else { 1 };
                    if pass == 1 && (max_misses == 0 || self.find_nonzero(r, sparse[0].1).is_some()) {
                        continue;
                    }
                    scales.clear();
                    let mut misses = 0;
                    for &p in &positions {
                        let col = self.a_col[p];
                        let nz_pos = if col == pivot {
                            i
                        } else if let Some(q) = self.find_nonzero(r, col) {
                            q
                        } else {
                            let c = col as usize;
                            misses += 1;
                            if pass == 1
                                || misses > max_misses
                                || (self.model().integrality_[c] == HighsVarType::kInteger
                                    && self.model().col_upper_[c] - self.model().col_lower_[c] > 1.5)
                            {
                                continue 'candidate;
                            }
                            continue;
                        };
                        let val = self.a_value[p];
                        let scale = -self.a_value[nz_pos] / val;
                        if scale.abs() > 1e3 {
                            continue;
                        }
                        let tol = min_value / val.abs();
                        if let Some((&Scale(other), n)) = scales.range_mut(Scale(scale - tol)..).next() {
                            if (other - scale).abs() <= tol {
                                // Reject a nearby scale if it would leave a small but nonzero entry.
                                if *n != -1 {
                                    *n = if self.sparsify_cancels(nz_pos, p, other) {
                                        *n + 1
                                    } else {
                                        -1
                                    };
                                }
                                continue;
                            }
                        }
                        scales.entry(Scale(scale)).or_insert(1);
                    }
                    let (mut best, mut count) = (0.0_f64, 0);
                    for (&Scale(scale), &n) in &scales {
                        if n > misses && (n > count || (n == count && scale.abs() < best.abs())) {
                            best = scale;
                            count = n;
                        }
                    }
                    // the rounding error of a large side of the equation would be
                    // too much for the row. the row would lose digits of its own
                    // side
                    let loses_side = |h: &Self| {
                        h.side_error(eq) * best.abs() * h.row_unit[r] > h.row_tolerance(r)
                    };
                    if count > misses && !loses_side(self) {
                        targets.push(Nonzero {
                            index: r as HighsInt,
                            value: best,
                        });
                    }
                }
            }
            targets.retain(|target| {
                let r = target.index as usize;
                !(self.magnifies_side_error(eq, &positions, r, target.value)
                    || self.sparsify_loses_accuracy(&positions, r, target.value))
            });
            if targets.is_empty() {
                continue;
            }
            for target in &mut targets {
                target.value *= self.restore_unit(target.index as usize);
            }
            stack.equality_row_additions(
                eq as HighsInt,
                positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
                &targets,
            );
            let rhs = self.model().row_lower_[eq];
            for target in &targets {
                let r = target.index as usize;
                let delta = HighsCDouble::from(target.value) * rhs;
                self.add_to_row_lower(r, delta);
                self.add_to_row_upper(r, delta);
                self.increase_row_magnitude(r, target.value * self.row_magnitude[eq], self.row_rounded[eq]);
                for &p in &positions {
                    self.add_to_matrix(
                        target.index,
                        self.a_col[p],
                        target.value * self.a_value[p],
                        self.error_of_multiple(p, target.value),
                    );
                }
                self.reinsert_equation(r);
            }
            checked!(self.check_limits(stack));
            checked!(self.remove_row_singletons(stack));
            checked!(self.remove_doubleton_equations(stack));
        }
        self.stop_rule(kPresolveRuleSparsify as HighsInt, on);
        Result::kOk
    }
}
