//! Port of `highs/presolve/HPresolveParallelRowsAndCols.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::{std_max, std_min, K_ROUNDING_SHARE};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_utils::fractionality;
use std::collections::BTreeMap;

impl HPresolve<'_> {
    /// `isEqual`: whether two coefficients that differ by diff can be taken as
    /// equal. in a MIP the difference must come from storing them: a larger one
    /// is an error of the row, and another row can multiply that. an LP allows
    /// it if it doesn't count over the range of the column
    fn coefficients_are_equal(&self, diff: f64, coef: f64, col: HighsInt, error: f64) -> bool {
        // merging columns or rows that are not quite parallel makes a row miss
        // by up to the difference of two coefficients times the range of the
        // column. in a MIP a later reduction can divide that by a small
        // coefficient and round the bound of an integer column past an integer,
        // so allow only rounding errors
        let mip = self.input.is_mip();
        let max_miss = if mip { kHighsTiny } else { self.options.small_matrix_value };
        let c = col as usize;
        self.is_cancelled(diff, c, error, max_miss)
            && (HighsIntegers::is_storage_error(diff, coef) || (!mip && self.is_accurate(c, 0.0, diff.abs())))
    }

    pub(super) fn detect_parallel_rows_and_cols(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleParallelRowsAndCols as HighsInt);
        let options = self.options;
        let small = options.small_matrix_value;
        let mut maxima = vec![(0.0_f64, 0); self.colsize.len()];
        let mut hashes: Vec<_> = self.colsize.iter().map(|&n| n as u64).collect();
        let mut row_max = vec![(0.0_f64, 0); self.rowsize.len()];
        let mut row_hashes: Vec<_> = 
            self.rowsize.iter().zip(&self.rowsize_singleton).map(|(&n, &singleton)| (n - singleton) as u64).collect();
        // Step 1: Determine scales for rows and columns
        for (p, &v) in self.a_value.iter().enumerate() {
            if p & 0xfffff == 0 {
                checked!(self.check_time_limit());
            }
            if v == 0. {
                continue;
            }
            let c = self.a_col[p] as usize;
            let r = self.a_row[p] as usize;
            if self.colsize[c] == 1 {
                maxima[c].0 = v;
                continue;
            }
            let (best, index) = row_max[r];
            if v.abs() >= best.abs() - small && (v.abs() > best.abs() + small || self.a_col[p] < index) {
                row_max[r] = (v, self.a_col[p]);
            }
            let (best, index) = maxima[c];
            if v.abs() >= best.abs() - small && (v.abs() > best.abs() + small || self.a_row[p] < index) {
                maxima[c] = (v, self.a_row[p]);
            }
        }
        // Step 2: Compute hash values for rows and columns excluding singleton
        // columns
        for i in self.sparse_monomials.len()..self.rowsize.len().max(self.colsize.len()) {
            self.sparse_monomials.push(HighsHashHelpers::sparse_monomial(i as HighsInt));
        }
        for (p, &v) in self.a_value.iter().enumerate() {
            if p & 0xfffff == 0 {
                checked!(self.check_time_limit());
            }
            if v == 0. {
                continue;
            }
            let c = self.a_col[p] as usize;
            if self.colsize[c] == 1 {
                hashes[c] = self.a_row[p] as u64;
            } else {
                let r = self.a_row[p] as usize;
                HighsHashHelpers::sparse_combine_monomial(
                    &mut row_hashes[r],
                    self.sparse_monomials[c],
                    HighsHashHelpers::double_hash_code(v / row_max[r].0) as u64,
                );
                HighsHashHelpers::sparse_combine_monomial(
                    &mut hashes[c],
                    self.sparse_monomials[r],
                    HighsHashHelpers::double_hash_code(v / maxima[c].0) as u64,
                );
            }
        }
        // Only equal keys are traversed. emplace_hint inserts after the hint if
        // that has the key, and else before the first element with the key.
        let mut buckets = BTreeMap::<u64, Vec<usize>>::new();
        for i in 0..self.colsize.len() {
            if self.col_deleted[i] {
                continue;
            }
            if self.colsize[i] == 0 {
                let result = self.col_presolve(stack, i);
                if result != Result::kOk {
                    return result;
                }
                continue;
            }
            let bucket = buckets.entry(hashes[i]).or_default();
            let mut deleted = None;
            'candidate: for (index, &j) in bucket.iter().enumerate() {
                if self.col_deleted[j] || self.colsize[i] != self.colsize[j] {
                    continue;
                }
                let lp = self.model();
                let int_i = lp.integrality_[i] == HighsVarType::kInteger;
                let int_j = lp.integrality_[j] == HighsVarType::kInteger;
                let (c, d) = if int_i && (!int_j || maxima[i].0.abs() < maxima[j].0.abs()) {
                    (i, j)
                } else {
                    (j, i)
                };
                let mut scale = maxima[d].0 / maxima[c].0;
                if int_i && int_j && fractionality(scale, Some(&mut scale)) > small {
                    continue;
                }
                let diff = (lp.col_cost_[c] * HighsCDouble::from(scale) - lp.col_cost_[d]).to_f64();
                let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
                let (dl, du) = (lp.col_lower_[d], lp.col_upper_[d]);
                // A compensating integer column must be able to represent the
                // entire grid of the other column after scaling.
                let c_compensates = int_i == int_j;
                let d_compensates = !(int_i && int_j) || scale == 1.;
                let (scaled_lo, scaled_hi) = if scale > 0. { (lo, hi) } else { (-hi, -lo) };
                // LP dual postsolve needs strict redundancy. MIP only needs a feasible replacement.
                let redundant = |col: usize| {
                    let col = col as HighsInt;
                    if self.input.is_mip() {
                        (self.is_lower_implied(col), self.is_upper_implied(col))
                    } else {
                        let tolerance = self.primal_feastol;
                        (self.is_lower_strictly_implied(col, tolerance), self.is_upper_strictly_implied(col, tolerance))
                    }
                };
                let (mut lower, mut upper) = redundant(c);
                if scale < 0. {
                    std::mem::swap(&mut lower, &mut upper);
                }
                let (duplicate_lower, duplicate_upper) = redundant(d);
                // costs are equal only up to rounding errors: treating a cheaper
                // column as equal costs the difference times the distance the
                // column is moved, which can be large
                let tol = std_min(
                    options.dual_feasibility_tolerance,
                    kHighsTiny * std_max((lp.col_cost_[c] * scale).abs(), lp.col_cost_[d].abs()),
                );
                let fix = if diff <= tol && c_compensates && upper && dl != -kHighsInf {
                    Some((d, true))
                } else if diff >= -tol && c_compensates && lower && du != kHighsInf {
                    Some((d, false))
                } else if diff >= -tol && d_compensates && duplicate_upper && scaled_lo != -kHighsInf {
                    Some((c, scale > 0.))
                } else if diff <= tol && d_compensates && duplicate_lower && scaled_hi != kHighsInf {
                    Some((c, scale < 0.))
                } else {
                    None
                };
                if fix.is_none() && diff.abs() > tol {
                    continue;
                }
                if fix.is_none() && int_i && int_j {
                    if scale.abs() > hi - lo + 1. + self.primal_feastol {
                        continue;
                    }
                } else if fix.is_none() && (int_i || int_j) && (scale * (du - dl)).abs() < 1. - self.primal_feastol {
                    continue;
                }
                // now check whether the coefficients are actually parallel
                let max_pos = self.find_nonzero(maxima[c].1 as usize, c as HighsInt);
                let max_error = self.relative_error(max_pos);
                let max_pos = self.find_nonzero(maxima[d].1 as usize, d as HighsInt);
                let scale_error = max_error + self.relative_error(max_pos);
                let mut cursor = self.column_cursor(c);
                while let Some(q) = cursor.next(&self.a_next) {
                    let Some(p) = self.find_nonzero(self.a_row[q] as usize, d as HighsInt) else {
                        continue 'candidate;
                    };
                    let val = self.a_value[q];
                    if !self.coefficients_are_equal(
                        (self.a_value[p] - HighsCDouble::from(scale) * val).to_f64(),
                        self.a_value[p],
                        d as HighsInt,
                        self.a_error[p] + scale.abs() * (self.a_error[q] + val.abs() * scale_error),
                    ) {
                        continue 'candidate;
                    }
                }
                if let Some((col, lower)) = fix {
                    let result = self.fix_col_to_bound(stack, col, lower);
                    if result != Result::kOk {
                        return result;
                    }
                    deleted = Some((index, col));
                    break;
                }
                if !stack.duplicate_column(
                    scale,
                    lo,
                    hi,
                    dl,
                    du,
                    c as HighsInt,
                    d as HighsInt,
                    int_i || int_j,
                    int_i && int_j,
                    options.mip_feasibility_tolerance,
                ) {
                    continue;
                }
                // When merging a continuous variable into an integer variable, the
                // integer will become continuous - since any value in its range
                // can be mapped back to an integer and a continuous variable.
                // Hence the number of integer variables in the rows
                // corresponding to the former integer variable reduces.
                let rowsize_int_reduction = int_i != int_j;
                if rowsize_int_reduction {
                    self.input.model_mut().integrality_[c] = HighsVarType::kContinuous;
                }
                self.mark_changed_col(c);
                // compute bounds of merged variable
                let ((a, a_error, a_value_error), (b, b_error, b_value_error)) = {
                    let lower = (dl, self.col_lower_error[d], self.col_lower_value_error[d]);
                    let upper = (du, self.col_upper_error[d], self.col_upper_value_error[d]);
                    if scale > 0. { (lower, upper) } else { (upper, lower) }
                };
                let lower_value_error = self.col_lower_value_error[c] + scale.abs() * a_value_error;
                let upper_value_error = self.col_upper_value_error[c] + scale.abs() * b_value_error;
                self.eliminate_clique_col(c as HighsInt);
                checked!(self.change_col_bounds(
                    c,
                    lo + scale * a,
                    hi + scale * b,
                    self.col_lower_error[c] + scale.abs() * a_error,
                    self.col_upper_error[c] + scale.abs() * b_error,
                ));
                if self.model().integrality_[c] == HighsVarType::kContinuous {
                    self.col_lower_value_error[c] = lower_value_error;
                    self.col_upper_value_error[c] = upper_value_error;
                }
                self.mark_col_deleted(d);
                // remove all nonzeros of the duplicate column
                while self.colhead[d] != -1 {
                    let p = self.colhead[d] as usize;
                    let r = self.a_row[p] as usize;
                    // if an integer column was merged into a continuous one make
                    // sure to update the integral rowsize
                    if rowsize_int_reduction {
                        self.rowsize_integer[r] -= 1;
                    }
                    self.unlink(p);
                    self.reinsert_equation(r);
                }
                // the cost of col now counts for both. so it can be off by the
                // error of the other cost too, and by the difference of the two
                self.cost_error[c] = std_max(
                    self.cost_error[c],
                    (self.cost_error[d] + diff.abs() / K_ROUNDING_SHARE) / scale.abs(),
                );
                self.input.model_mut().col_cost_[d] = 0.;
                self.reset_col_implied_bounds(c, -1);
                // if an implicit integer and an integer column were merged, check
                // if merged continuous column is implicit integer after merge
                if rowsize_int_reduction
                    && self.model().integrality_[d] == HighsVarType::kImplicitInteger
                    && self.is_implied_integer(c)
                {
                    // C++ does not look at the result
                    self.convert_implied_integer(c, None, true);
                }
                deleted = Some((index, d));
                break;
            }
            if let Some((index, d)) = deleted {
                if d != i {
                    bucket.remove(index);
                }
                let result = self.check_limits(stack);
                if result != Result::kOk {
                    return result;
                }
                let result = self.remove_row_singletons(stack);
                if result != Result::kOk {
                    return result;
                }
            } else {
                bucket.push(i);
            }
        }
        buckets.clear();
        // A cut cannot absorb a permanent constraint: it may later move back to the cut pool.
        let mut order: Vec<_> = (0..self.rowsize.len()).collect();
        crate::ext::pdqsort::pdqsort::pdqsort_by(&mut order, |&a, &b| {
            (stack.is_cut_row(a as HighsInt), a) < (stack.is_cut_row(b as HighsInt), b)
        });
        for i in order {
            if self.row_deleted[i] {
                continue;
            }
            if self.rowsize[i] <= 1
                || (self.rowsize[i] == 2 && self.is_equation_row(i as HighsInt))
                || self.rowsize[i] == self.rowsize_singleton[i]
            {
                let result = self.row_presolve(stack, i);
                if result != Result::kOk {
                    return result;
                }
                continue;
            }
            if self.may_require_basis_postsolve_ && self.rowsize_singleton[i] != 0 {
                continue;
            }
            let bucket = buckets.entry(row_hashes[i]).or_default();
            let mut positions = if bucket.is_empty() { Vec::new() } else { self.get_row_positions(i) };
            let mut deleted = None;
            let mut next = 0;
            // the index in the bucket after which row i goes
            let mut last = None;
            while next < bucket.len() {
                let j = bucket[next];
                last = Some(next);
                next += 1;
                if self.row_deleted[j] {
                    continue;
                }
                let singletons = self.rowsize_singleton[i];
                let other = self.rowsize_singleton[j];
                if self.may_require_basis_postsolve_ && other != 0 {
                    continue;
                }
                if self.rowsize[i] - singletons != self.rowsize[j] - other {
                    continue;
                }
                if other > 1 || singletons > 1 {
                    if (singletons != 0 || !self.is_model_equation(stack, i)) && (other != 0 || !self.is_model_equation(stack, j)) {
                        continue;
                    }
                } else if other != singletons && !self.is_model_equation(stack, i) && !self.is_model_equation(stack, j) {
                    continue;
                }
                let scale = row_max[j].0 / row_max[i].0;
                // C++ looks each column up with findNonzero, which splays row j's tree and
                // so decides the order of later pre-order walks of row j.
                let max_pos = self.find_nonzero(i, row_max[i].1);
                let max_error = self.relative_error(max_pos);
                let max_pos = self.find_nonzero(j, row_max[j].1);
                let scale_error = max_error + self.relative_error(max_pos);
                let mut parallel = true;
                for &p in &positions {
                    let c = self.a_col[p];
                    if self.colsize[c as usize] == 1 {
                        continue;
                    }
                    parallel = self.find_nonzero(j, c).is_some_and(|q| {
                        let val = self.a_value[p];
                        self.coefficients_are_equal(
                            (self.a_value[q] - HighsCDouble::from(scale) * val).to_f64(),
                            self.a_value[q],
                            c,
                            self.a_error[q] + scale.abs() * (self.a_error[p] + val.abs() * scale_error),
                        )
                    });
                    if !parallel {
                        break;
                    }
                }
                if !parallel {
                    continue;
                }
                if singletons == 0 && other == 0 {
                    // remove the implied row dual bounds of both rows, since
                    // they might in general not be valid anymore
                    self.reset_row_dual_implied_bounds(i, -1);
                    self.reset_row_dual_implied_bounds(j, -1);
                    let mut tighten_lower = false;
                    let mut tighten_upper = false;
                    let lp = self.model();
                    let (mut lower, mut upper) = if scale > 0.0 {
                        (lp.row_lower_[i] * scale, lp.row_upper_[i] * scale)
                    } else {
                        (lp.row_upper_[i] * scale, lp.row_lower_[i] * scale)
                    };
                    // the sides can be so large that their rounding error is more
                    // than the feasibility tolerance
                    let tolerance = std_max(self.row_tolerance(j), scale.abs() * self.side_error(i));
                    if upper < self.model().row_upper_[j] {
                        if upper < self.model().row_lower_[j] - tolerance {
                            return Result::kPrimalInfeasible;
                        }
                        if upper < self.model().row_lower_[j] {
                            upper = self.model().row_lower_[j];
                        }
                        if upper < self.model().row_upper_[j] {
                            tighten_upper = true;
                            if scale > 0.0 {
                                let tmp = self.row_dual_lower[i] / scale;
                                self.row_dual_lower[i] = self.row_dual_lower[j] * scale;
                                self.row_dual_lower[j] = tmp;
                            } else {
                                let tmp = self.row_dual_upper[i] / scale;
                                self.row_dual_upper[i] = self.row_dual_lower[j] * scale;
                                self.row_dual_lower[j] = tmp;
                            }
                            self.change_row_upper(j, upper, true);
                        }
                    }
                    if lower > self.model().row_lower_[j] {
                        if lower > self.model().row_upper_[j] + tolerance {
                            return Result::kPrimalInfeasible;
                        }
                        if lower > self.model().row_upper_[j] {
                            lower = self.model().row_upper_[j];
                        }
                        if lower > self.model().row_lower_[j] {
                            tighten_lower = true;
                            if scale > 0.0 {
                                let tmp = self.row_dual_upper[i] / scale;
                                self.row_dual_upper[i] = self.row_dual_upper[j] * scale;
                                self.row_dual_upper[j] = tmp;
                            } else {
                                let tmp = self.row_dual_lower[i] / scale;
                                self.row_dual_lower[i] = self.row_dual_upper[j] * scale;
                                self.row_dual_upper[j] = tmp;
                            }
                            self.change_row_lower(j, lower, true);
                        }
                    }
                    if tighten_upper || tighten_lower {
                        self.increase_row_magnitude(j, scale * self.row_magnitude[i], self.row_rounded[i]);
                    }
                    self.inherit_shrinkage(j, i, scale);
                    stack.duplicate_row(j as HighsInt, tighten_upper, tighten_lower, i as HighsInt, scale);
                    deleted = Some(i);
                    self.mark_row_deleted(i);
                    for &p in &positions {
                        self.unlink(p);
                    }
                    break;
                } else if self.is_model_equation(stack, i) {
                    let row_vec = positions.iter().map(|&p| (self.a_col[p], self.a_value[p])).collect();
                    checked!(self.equality_row_addition(stack, i, j, -scale, row_vec));
                    deleted = Some(j);
                    // the candidate row has changed, remove it from the buckets
                    next -= 1;
                    bucket.remove(next);
                    last = None;
                    // equality_row_addition calls row_presolve, which can delete
                    // or change row i. stop if row i is deleted or only contains
                    // singleton columns
                    if self.row_deleted[i] || self.rowsize[i] == self.rowsize_singleton[i] {
                        break;
                    }
                    positions = self.get_row_positions(i);
                } else if self.is_model_equation(stack, j) {
                    let row_vec = self.get_row_vector(j).map(|nz| (nz.index(), nz.value())).collect();
                    checked!(self.equality_row_addition(stack, j, i, -row_max[i].0 / row_max[j].0, row_vec));
                    deleted = Some(i);
                    break;
                }
            }
            if deleted != Some(i) && !self.row_deleted[i] && self.rowsize[i] != self.rowsize_singleton[i] {
                bucket.insert(last.map_or(0, |last| last + 1), i);
            }
            if deleted.is_some() {
                let result = self.check_limits(stack);
                if result != Result::kOk {
                    return result;
                }
            }
        }
        self.stop_rule(kPresolveRuleParallelRowsAndCols as HighsInt, on);
        Result::kOk
    }

    /// `isModelEquation`: Is the row an equation that holds in the model without
    /// its cut rows?
    fn is_model_equation(&self, stack: &HighsPostsolveStack, r: usize) -> bool {
        let row = r as HighsInt;
        self.is_equation_row(row) && !(self.input.is_mip() && stack.is_cut_row(row))
    }

    fn equality_row_addition(
        &mut self,
        stack: &mut HighsPostsolveStack,
        stay: usize,
        remove: usize,
        mut scale: f64,
        row_vec: Vec<(HighsInt, f64)>,
    ) -> Result {
        debug_assert!(!self.may_require_basis_postsolve_);
        scale *= self.restore_unit(remove);
        let positions = self.get_row_positions(stay);
        // update postsolve information
        stack.equality_row_addition(remove as HighsInt, stay as HighsInt, scale, row_vec);
        for p in positions {
            let c = self.a_col[p];
            if let Some(q) = self.find_nonzero(remove, c) {
                // all common nonzeros are cancelled, as the rows are parallel
                self.unlink(q);
            } else {
                // might introduce a singleton
                self.add_to_matrix(remove as HighsInt, c, scale * self.a_value[p], self.error_of_multiple(p, scale));
            }
        }
        let delta = HighsCDouble::from(scale) * self.model().row_upper_[stay];
        self.add_to_row_lower(remove, delta);
        self.add_to_row_upper(remove, delta);
        self.increase_row_magnitude(remove, scale * self.row_magnitude[stay], self.row_rounded[stay]);
        self.reinsert_equation(remove);
        // row is now a singleton row, doubleton equation, or a row that contains
        // only singletons and we let the normal row presolve handle the cases
        self.row_presolve(stack, remove)
    }
}
