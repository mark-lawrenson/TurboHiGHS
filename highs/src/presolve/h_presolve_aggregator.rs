//! Port of `highs/presolve/HPresolveAggregator.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::error_of_product;
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use super::highs_symmetry::{HighsSymmetries, HighsSymmetryDetection};
use crate::util::highs_matrix_slice::PreOrderCursor;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;

/// Presolve may call the aggregator dozens of times, so all checks of the
/// symmetry together have one limit on their work, a deterministic count that
/// takes about 0.2 seconds. Once it is reached the aggregator runs unchecked.
const MAX_SYMMETRY_WORK: i64 = 2000000;

impl HPresolve<'_> {
    /// `setupSubstitutionOpportunities()`.
    pub(super) fn setup_substitution_opportunities(&mut self) {
        for r in 0..self.model().num_row_ as usize {
            let row = r as HighsInt;
            if !self.is_dual_implied_free(row) {
                continue;
            }
            let mut cursor = PreOrderCursor::new(self.rowroot[r]);
            while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
                if self.is_implied_free(self.a_col[p]) {
                    self.substitution_opportunities.push((row, self.a_col[p]));
                }
            }
        }
    }

    /// `getMaxAbsRowVal(row)`.
    pub(super) fn get_max_abs_row_val(&self, r: usize) -> f64 {
        let mut max_val = 0.0f64;
        for nz in self.get_row_vector(r) {
            let v = nz.value().abs();
            // std::max(std::abs(nz.value()), maxVal)
            if v < max_val {
            } else {
                max_val = v;
            }
        }
        max_val
    }

    /// `getMaxAbsColVal(col)`.
    pub(super) fn get_max_abs_col_val(&self, c: usize) -> f64 {
        let mut max_val = 0.0f64;
        for nz in self.get_column_vector(c) {
            let v = nz.value().abs();
            if v < max_val {
            } else {
                max_val = v;
            }
        }
        max_val
    }

    /// `countFillin(row)` for the stored row `positions`.
    fn count_fillin(&mut self, r: usize, positions: &[usize]) -> HighsInt {
        let mut fillin = 0;
        for &p in positions {
            if self.find_nonzero(r, self.a_col[p]).is_none() {
                fillin += 1;
            }
        }
        fillin
    }

    pub(super) fn aggregator(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleAggregator as HighsInt);
        let options = self.options;
        let mut opps = std::mem::take(&mut self.substitution_opportunities);
        opps.retain(|&(row, col)| {
            !(self.row_deleted[row as usize]
                || self.col_deleted[col as usize]
                || !self.is_implied_free(col)
                || !self.is_dual_implied_free(row))
        });
        let less = |nz1: &(HighsInt, HighsInt), nz2: &(HighsInt, HighsInt)| -> bool {
            let (r1, c1) = (nz1.0 as usize, nz1.1 as usize);
            let (r2, c2) = (nz2.0 as usize, nz2.1 as usize);
            let min_len1 = self.rowsize[r1].min(self.colsize[c1]);
            let min_len2 = self.rowsize[r2].min(self.colsize[c2]);
            if min_len1 == 2 && min_len2 != 2 {
                return true;
            }
            if min_len2 == 2 && min_len1 != 2 {
                return false;
            }
            let size_prod1 = self.rowsize[r1] as i64 * self.colsize[c1] as i64;
            let size_prod2 = self.rowsize[r2] as i64 * self.colsize[c2] as i64;
            if size_prod1 < size_prod2 {
                return true;
            }
            if size_prod2 < size_prod1 {
                return false;
            }
            if min_len1 < min_len2 {
                return true;
            }
            if min_len2 < min_len1 {
                return false;
            }
            (HighsHashHelpers::hash(&(nz1.0 as u32, nz1.1 as u32)), nz1.0, nz1.1)
                < (HighsHashHelpers::hash(&(nz2.0 as u32, nz2.1 as u32)), nz2.0, nz2.1)
        };
        pdqsort_by(&mut opps, less);
        self.substitution_opportunities = opps;

        // the side of an inequality is used as an equation if the row dual has
        // the right sign. there is no tolerance: a dual with the wrong sign costs
        // its value times the slack of the row, which can be large
        let can_substitute = |h: &Self, row: HighsInt, col: HighsInt| {
            h.is_implied_free(col)
                && h.is_dual_implied_free(row)
                && (h.is_equation_row(row)
                    || if h.is_dual_implied_leq(row) {
                        h.impl_row_dual_upper[row as usize]
                    } else {
                        -h.impl_row_dual_lower[row as usize]
                    } <= 0.)
        };
        let mut nfail = 0;
        let mut i = 0;
        while i < self.substitution_opportunities.len() {
            let (row, col) = self.substitution_opportunities[i];
            i += 1;
            let (r, c) = (row as usize, col as usize);
            if self.row_deleted[r] || self.col_deleted[c] || !can_substitute(self, row, col) {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            }
            let Some(nz_pos) = self.find_nonzero(r, col) else {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            };
            // else a feasible point can miss a row by more than the tolerance
            // after the substitution
            if self.is_tiny_in_row(r, self.a_value[nz_pos]) || !self.row_error_fits(r, c, self.a_value[nz_pos]) {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            }
            if self.model().integrality_[c] == HighsVarType::kInteger {
                match self.is_implied_integral(c) {
                    Err(status) => return status,
                    Ok(false) => continue,
                    Ok(true) => (),
                }
                // rounding the sides of the rows can loosen them, which resets
                // the implied bounds that the test above relied on
                if !can_substitute(self, row, col) {
                    continue;
                }
            }
            // in the case where the row has length two or the column has
            // length two we always do the substitution
            if self.rowsize[r] == 2 || self.colsize[c] == 2 {
                let positions = self.get_row_positions(r);
                if !self.free_substitution_is_accurate(r, c, &positions) {
                    self.substitution_opportunities[i - 1].0 = -1;
                    continue;
                }
                self.substitute_free_col(stack, r, c, &positions, true);
                self.substitution_opportunities[i - 1].0 = -1;
                checked!(self.remove_row_singletons(stack));
                checked!(self.check_limits(stack));
                continue;
            }
            let mut max_val = if self.rowsize[r] < self.colsize[c] {
                self.get_max_abs_row_val(r)
            } else {
                self.get_max_abs_col_val(c)
            };
            if self.a_value[nz_pos].abs() < max_val * options.presolve_pivot_threshold {
                max_val = if self.rowsize[r] < self.colsize[c] {
                    self.get_max_abs_col_val(c)
                } else {
                    self.get_max_abs_row_val(r)
                };
                if self.a_value[nz_pos].abs() < max_val * options.presolve_pivot_threshold {
                    self.substitution_opportunities[i - 1].0 = -1;
                    continue;
                }
            }
            let positions = self.get_row_positions(r);
            let mut fillin = -(self.rowsize[r] + self.colsize[c] - 1);
            let rows: Vec<HighsInt> = self.get_column_vector(c).map(|nz| nz.index()).collect();
            for other in rows {
                if other == row {
                    continue;
                }
                fillin += self.count_fillin(other as usize, &positions);
                if fillin > options.presolve_substitution_maxfillin {
                    break;
                }
            }
            if fillin > options.presolve_substitution_maxfillin {
                nfail += 1;
                // if the fill in is too much for multiple tries, then we stop
                if nfail == 3 {
                    break;
                }
                continue;
            }
            nfail = 0;
            if !self.free_substitution_is_accurate(r, c, &positions) {
                self.substitution_opportunities[i - 1].0 = -1;
                continue;
            }
            self.substitute_free_col(stack, r, c, &positions, true);
            self.substitution_opportunities[i - 1].0 = -1;
            checked!(self.remove_row_singletons(stack));
            checked!(self.check_limits(stack));
        }
        self.substitution_opportunities.retain(|p| p.0 != -1);
        self.stop_rule(kPresolveRuleAggregator as HighsInt, on);
        Result::kOk
    }

    /// `substituteFreeCol(row, col, relaxRowDualBounds)` with the
    /// `substitute(row, col, rhs)` it calls.
    pub(super) fn substitute_free_col(
        &mut self,
        stack: &mut HighsPostsolveStack,
        r: usize,
        c: usize,
        positions: &[usize],
        relax_row_dual_bounds: bool,
    ) {
        let (row, col) = (r as HighsInt, c as HighsInt);
        // the column may be implied free only because the row is an implied
        // equation; then its cost can give the row dual the wrong sign, which is
        // corrected in postsolve
        if !self.is_equation_row(row) {
            let row_vec = positions.iter().map(|&p| (self.a_col[p], self.a_value[p]));
            if self.is_implied_equation_at_lower(row) {
                stack.implied_equation(row, true, row_vec);
            } else if self.is_implied_equation_at_upper(row) {
                stack.implied_equation(row, false, row_vec);
            }
        }
        let (rhs, row_type) = self.dual_implied_free_get_rhs_and_row_type(row, relax_row_dual_bounds);
        let cost = self.model().col_cost_[c];
        stack.free_col_substitution(
            row,
            col,
            rhs,
            cost,
            row_type,
            positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
            self.get_column_vector(c).map(|v| (v.index(), v.value())),
        );
        // substitute(row, col, rhs, rowDualBoundRelaxed)
        let pos = self.find_nonzero(r, col).unwrap();
        let substrowscale = -1.0 / self.a_value[pos];
        let pivot = self.get_coefficient(pos);
        self.mark_row_deleted(r);
        self.mark_col_deleted(c);
        // the bound on the dual of an inequality is given up when the row is used
        // as an equation, since the duals of other rows imply it. implied bounds
        // on the duals of other rows that rely on it must go too, as in
        // change_row_lower: otherwise the duals of two rows can imply each
        // other's bound, and both rows are used as an equation although neither
        // has to be tight. this is done once the row is marked as deleted, so
        // that its own implied bounds are kept
        if relax_row_dual_bounds && row_type != RowType::kEq {
            for &p in positions {
                self.reset_row_dual_implied_bounds_derived_from_col(self.a_col[p] as usize);
            }
        }
        // substitute the column in each row where it occurs
        let mut coliter = self.colhead[c];
        while coliter != -1 {
            let colpos = coliter as usize;
            let colrow = self.a_row[colpos];
            coliter = self.a_next[colpos];
            if colrow == row {
                continue;
            }
            let i = colrow as usize;
            self.restore_unit(i);
            let coef = self.get_coefficient(colpos);
            self.pass_on_coefficient_error(colpos, rhs * substrowscale);
            self.unlink(colpos);
            // determine the scale for the substitution row for addition to this row
            let scale = coef.0 * substrowscale;
            // adjust the sides
            self.add_to_row_lower(i, HighsCDouble::from(scale) * rhs);
            self.add_to_row_upper(i, HighsCDouble::from(scale) * rhs);
            self.increase_row_magnitude(i, scale * self.row_magnitude[r], self.row_rounded[r]);
            for &q in positions {
                if self.a_col[q] != col {
                    self.add_to_matrix(
                        colrow,
                        self.a_col[q],
                        scale * self.a_value[q],
                        error_of_product(coef, pivot, self.get_coefficient(q)),
                    );
                }
            }
            // check if this is an equation row and it now has a different size
            self.reinsert_equation(i);
        }
        // substitute column in the objective function
        if self.model().col_cost_[c] != 0.0 {
            let objscale = HighsCDouble::from(self.model().col_cost_[c]) * substrowscale;
            let lp = self.input.model_mut();
            lp.offset_ = (lp.offset_ - objscale * rhs).to_f64();
            let cost = (lp.col_cost_[c], self.cost_error[c]);
            for &p in positions {
                self.add_to_cost(
                    self.a_col[p] as usize,
                    objscale * self.a_value[p],
                    error_of_product(cost, pivot, self.get_coefficient(p)),
                );
            }
            self.input.model_mut().col_cost_[c] = 0.0;
        }
        // finally remove the entries of the row that was used for substitution
        for &p in positions {
            self.unlink(p);
        }
    }

    /// `getCurrentModel`: the model without the rows and columns deleted so far
    fn get_current_model(&self) -> HighsLp {
        let model = self.model();
        let mut lp = HighsLp::default();
        let mut new_row = vec![-1; model.num_row_ as usize];
        for (r, new_row) in new_row.iter_mut().enumerate() {
            if self.row_deleted[r] {
                continue;
            }
            *new_row = lp.num_row_;
            lp.num_row_ += 1;
            lp.row_lower_.push(model.row_lower_[r]);
            lp.row_upper_.push(model.row_upper_[r]);
        }
        lp.a_matrix_.start_ = vec![0];
        for c in 0..model.num_col_ as usize {
            if self.col_deleted[c] {
                continue;
            }
            lp.num_col_ += 1;
            lp.col_cost_.push(model.col_cost_[c]);
            lp.col_lower_.push(model.col_lower_[c]);
            lp.col_upper_.push(model.col_upper_[c]);
            lp.integrality_.push(model.integrality_[c]);
            for nz in self.get_column_vector(c) {
                lp.a_matrix_.index_.push(new_row[nz.index() as usize]);
                lp.a_matrix_.value_.push(nz.value());
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.a_matrix_.num_col_ = lp.num_col_;
        lp.a_matrix_.num_row_ = lp.num_row_;
        lp
    }

    /// Color refinement is cheap, and proves for most models that there is no
    /// symmetry which could be lost
    fn refine_symmetry(&mut self, detection: &mut HighsSymmetryDetection, lp: &HighsLp) -> bool {
        self.aggregator_symmetry_work += lp.a_matrix_.index_.len() as i64;
        detection.work_limit = (MAX_SYMMETRY_WORK - self.aggregator_symmetry_work) as f64;
        detection.load_model_as_graph(lp, self.options.small_matrix_value);
        let candidates = detection.initialize_detection(self.timer.as_ref(), self.options.time_limit)
            && detection.has_binary_candidates();
        self.aggregator_symmetry_work += detection.work;
        candidates
    }

    /// `aggregatorCheckingSymmetry`: runs the aggregator, and returns
    /// `kSymmetryLost` if the model had interchangeable binary columns before it
    /// and has none after it
    pub(super) fn aggregator_checking_symmetry(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        if !self.check_aggregator_symmetry || self.substitution_opportunities.is_empty() {
            return self.aggregator(stack);
        }
        // Where an equation has several columns that are interchangeable, the
        // aggregator substitutes one of them and thereby makes it differ from the
        // others. That is a good trade while other symmetry remains, but orbital
        // fixing and orbitopes only act on binary columns, and have nothing left
        // to do once none of these are interchangeable.
        //
        // The confirmation below has no work left if the refinements reach the
        // limit, and then never finds a symmetry. So they can stop there
        if i64::from(self.num_nonzeros()) >= MAX_SYMMETRY_WORK - self.aggregator_symmetry_work {
            self.check_aggregator_symmetry = false;
            return self.aggregator(stack);
        }
        let model_before = self.get_current_model();
        let mut detection_before = HighsSymmetryDetection::default();
        if !self.refine_symmetry(&mut detection_before, &model_before) {
            checked!(self.check_time_limit());
            self.check_aggregator_symmetry = false;
            return self.aggregator(stack);
        }
        let num_reductions = stack.num_reductions();
        checked!(self.aggregator(stack));
        if stack.num_reductions() != num_reductions {
            let model_after = self.get_current_model();
            // without a column, the model has no symmetry, but is solved. That is
            // no reason to presolve it again without the aggregator
            if model_after.num_col_ == 0 {
                return Result::kOk;
            }
            let mut detection_after = HighsSymmetryDetection::default();
            if !self.refine_symmetry(&mut detection_after, &model_after) {
                // The refinement may only have failed to tell the columns apart
                // before, so confirm that there was a symmetry
                let mut symmetries = HighsSymmetries::default();
                detection_before.work = 0;
                detection_before.work_limit = (MAX_SYMMETRY_WORK - self.aggregator_symmetry_work) as f64;
                detection_before.run(&mut symmetries, self.timer.as_ref(), self.options.time_limit);
                if symmetries.num_generators > 0 {
                    return Result::kSymmetryLost;
                }
                self.check_aggregator_symmetry = false;
            }
        }
        if self.aggregator_symmetry_work >= MAX_SYMMETRY_WORK {
            self.check_aggregator_symmetry = false;
        }
        Result::kOk
    }
}
