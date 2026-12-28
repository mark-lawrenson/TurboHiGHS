//! Port of `highs/mip/HighsLpAggregator.cpp`, `highs/mip/HighsLpAggregator.h`.

use crate::mip::highs_node_sure::SureMut;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_separator::CutView;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::term_is_zero;

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsLpAggregator {
    vectorsum: HighsSparseVectorSum,
    /// the most that the terms dropped since the last clear() can add to the
    /// right-hand side of the aggregation, and to that of its negation
    dropped: f64,
    dropped_negated: f64,
    /// the rows added since the last clear(), and their weights
    rows: Vec<(HighsInt, f64)>,
}

impl HighsLpAggregator {
    pub fn new(lprelaxation: &HighsLpRelaxation) -> HighsLpAggregator {
        let mut vectorsum = HighsSparseVectorSum::default();
        vectorsum.set_dimension(lprelaxation.get_lp_solver().get_lp().num_row_ + lprelaxation.get_lp_solver().get_lp().num_col_);
        HighsLpAggregator { vectorsum, dropped: 0.0, dropped_negated: 0.0, rows: Vec::new() }
    }

    /// add an LP row to the aggregation using the given weight
    #[allow(unsafe_code)]
    pub(super) fn add_row(
        &mut self, mipsolver: CutView<'_>, local: &HighsCutPool, lprelaxation: &HighsLpRelaxation, row: HighsInt, weight: f64,
    ) {
        let (inds, vals) = lprelaxation.get_row(mipsolver, local, row);
        let len = inds.len();

        // Record first touches in row order without branching on each column.
        // Leave one scratch slot even when every index is already in the sum.
        let vectorsum = &mut self.vectorsum;
        let nz = &mut vectorsum.nonzeroinds;
        let mut count = nz.len();
        nz.resize((count + len).min(vectorsum.values.len() + 1), 0);
        // SAFETY: the columns of an LP row are below the number of columns, and values has one more for each row.
        // count grows only with a first touch, of which there are at most len, and at most one for each value
        let (mut values, mut nz_) =
            unsafe { (SureMut::<usize, _>::new(&mut vectorsum.values), SureMut::<usize, _>::new(nz)) };
        for (&col, &val) in inds.iter().zip(&vals[..len]) {
            let sum = &mut values[col as usize];
            nz_[count] = col;
            count += (*sum == 0.0) as usize;
            // An untouched sum has both parts zero, so adding the first term is
            // equivalent to assigning it.
            *sum += weight * val;
            // Keep cancellations marked, as in HighsSparseVectorSum::add.
            if *sum == 0.0 {
                *sum = HighsCDouble::new(f64::MIN_POSITIVE);
            }
        }
        nz.truncate(count);

        self.vectorsum.add(lprelaxation.get_lp_solver().get_lp().num_col_ + row, -weight);
        self.rows.push((row, weight));
    }

    /// returns the current aggregation of LP rows, or its negation, as an
    /// inequality with the upper side that is returned. The aggregation includes
    /// slack variables, so it is an equation with right hand side 0 until terms
    /// that are almost zero are dropped. The side makes up for those.
    #[allow(unsafe_code)]
    pub(super) fn get_current_aggregation(
        &mut self, mipsolver: CutView<'_>, global: &HighsDomain, lprelaxation: &HighsLpRelaxation, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, negate: bool,
    ) -> f64 {
        let droptol = mipsolver.options().small_matrix_value;
        let domain = mipsolver.master_domain(global);
        let num_col = lprelaxation.num_cols();
        let cancelled = f64::MIN_POSITIVE;
        // term_is_zero is false for values above both droptol and the smallest
        // normal double, so only smaller ones need the call.
        let max_zero = max_f(droptol, cancelled);
        let sign = if negate { -1.0 } else { 1.0 };
        // SAFETY: add_row() has had each of these columns in a place of values
        let mut sums = unsafe { SureMut::<usize, _>::new(&mut self.vectorsum.values) };
        let cols = &mut self.vectorsum.nonzeroinds;
        vals.clear();
        vals.resize(cols.len(), 0.0);
        // Backwards, so that the last entry, which fills the gap of a dropped
        // one, is done already
        for i in (0..cols.len()).rev() {
            let col = cols[i];
            let val: f64 = HighsCDouble::to_f64(sums[col as usize]);
            let abs_val = val.abs();
            vals[i] = sign * val;
            // only drop values for columns and not for slack variables of rows as the
            // former are the only ones which might be subject to numerical error. The
            // values for row slack variables are exact copies of the weights used
            // (assuming that separators only add each row once). Also all the
            // separators will only allow rows that do have meaningful coefficient
            // contributions with the used weight
            if abs_val > max_zero || col >= num_col {
                continue;
            }
            // A value this small marks a sum that cancelled, so there is no term.
            // Otherwise term_is_zero keeps the term unless both bounds are finite.
            // It also keeps a sum that is not a number.
            if !(abs_val <= cancelled) {
                let lb = domain.col_lower_[col as usize];
                let ub = domain.col_upper_[col as usize];
                if !term_is_zero(val, lb, ub, droptol) {
                    continue;
                }
                self.dropped += max_f(0.0, -min_f(val * lb, val * ub));
                self.dropped_negated += max_f(0.0, max_f(val * lb, val * ub));
            }
            sums[col as usize] = HighsCDouble::new(0.0);
            cols.swap_remove(i);
            vals.swap_remove(i);
        }
        inds.clone_from(cols);
        // The entries are gone for later calls, so both sides are kept until clear()
        if negate { self.dropped_negated } else { self.dropped }
    }

    /// returns the rows of the current aggregation and their weights
    pub fn get_rows(&self) -> &[(HighsInt, f64)] {
        &self.rows
    }

    /// turns the current aggregation, as the last call gave it, into its
    /// negation and returns the side of that
    pub fn negate_current_aggregation(&self, vals: &mut [f64]) -> f64 {
        for val in vals {
            *val = -*val;
        }
        self.dropped_negated
    }

    /// clear the current aggregation
    pub fn clear(&mut self) {
        self.vectorsum.clear();
        self.dropped = 0.0;
        self.dropped_negated = 0.0;
        self.rows.clear();
    }

    /// checks whether the current aggregation is empty
    pub fn is_empty(&self) -> bool {
        self.vectorsum.nonzeroinds.is_empty()
    }
}
