//! Port of `highs/mip/HighsLpProof.h`: what multipliers of the rows prove about an
//! LP, whatever solver they come from.
//!
//! For any row multipliers y, with d = c - A'y,
//!   offset + sum_i min(y_i r_i) + sum_j min(d_j x_j)
//! over the row sides and column bounds is a lower bound on the optimum of an LP
//! in min-form. With zero costs and no offset it is at most zero if the LP has a
//! point, so a positive one proves that it has none.
//!
//! Three errors can make this too good:
//!
//! - Rounding here. The sum is compensated, so what it loses is a few units of
//!   rounding of the sizes of its terms. The error of a computed d_j is larger
//!   when its terms cancel: up to (terms + 1) units of |c_j| + sum_i |a_ij y_i|,
//!   and a bound of x_j multiplies it. Whatever the sign of the error, it costs
//!   no more than that times the larger bound. The bound has paid for this.
//! - A d_j of the wrong sign on a column without a bound. No finite price covers
//!   it, and no tolerance forgives it: even 1e-13 can be the truth, and the
//!   column may move by 1e13. So nothing is proven if rounding leaves the sign of
//!   a d_j open that such a column needs. That of a basic column always is open,
//!   since the exact multipliers of the basis make its d_j zero. The multipliers
//!   have to be refined then, until they miss that by an error of the second
//!   order.
//! - Rounding in the LP itself. A solution of the MIP can miss a side of a row,
//!   or a bound of a continuous column, by a small move. Its multiplier is the
//!   price of that. The multipliers are huge if the basis is nearly singular,
//!   and then an LP can exclude a point that misses each row by much less than
//!   any tolerance. This is the charge. It is kept apart, because it matters in
//!   another way for each use.
//!
//! The status, the objective and the duals of an LP solver can be off by any
//! amount at such a basis. So a node of the MIP is closed only by a bound that
//! comes from here.

use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_node_lp::smax;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HighsLpProof {
    /// -infinity without a proof
    pub bound: f64,
    pub charge: f64,
    /// what the bound has paid for rounding here
    pub rounding: f64,
}

impl Default for HighsLpProof {
    fn default() -> Self {
        HighsLpProof { bound: -kHighsInf, charge: 0.0, rounding: 0.0 }
    }
}

impl HighsLpProof {
    /// The bound that a node of the MIP may keep. The charge counts in full if it
    /// is more than the part of the objective that does not matter. A smaller one
    /// is left out, or no node would close whose LP ends at the objective of the
    /// incumbent. The bound of the tree is the least one of its leaves, so what is
    /// left out does not add up: the tree is off by at most `negligible`, however
    /// many nodes it has
    pub fn lower_bound(&self, negligible: f64) -> f64 {
        if self.charge <= negligible { self.bound } else { self.bound - self.charge }
    }
}

/// Whether a ray shows that an LP has no point, although a solution of the MIP
/// can miss a bound by the tolerance. The ray is in units of its infeasible
/// basic variable
pub fn proves_infeasible(proof: &HighsLpProof, tolerance: f64) -> bool {
    proof.bound > smax(tolerance, proof.charge)
}

/// Whether no solution of the MIP is between the sides of this row, although
/// each of them can be missed by move and by the tolerance
pub fn sides_exclude(lower: f64, upper: f64, move_: f64, tolerance: f64) -> bool {
    lower - upper > tolerance + 2.0 * move_
}

/// The bounds of the columns that a proof can use, and how far a solution of the
/// MIP can miss each of them. The errors of the coefficients of a column count
/// over its range, and that is not known for a column that lacks a bound. Then
/// `size` is that of its value in the LP, and zero for any other column
#[derive(Clone, Copy, Debug)]
pub struct HighsLpProofColumns<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub lower_move: &'a [f64],
    pub upper_move: &'a [f64],
    pub size: &'a [f64],
}

/// What `HighsLpProofSum` and `prove_lp` compute with: f64 or HighsCDouble
pub trait ProofReal: Copy + From<f64> + std::ops::SubAssign + std::ops::Mul<f64, Output = Self> {
    fn value(self) -> f64;
    fn add_to(self, sum: &mut HighsLpProofSum);
    /// `HighsLpProofSum::addColumns`
    fn add_columns(
        sum: &mut HighsLpProofSum,
        start: &[HighsInt],
        d: &[Self],
        spread: &[f64],
        columns: &HighsLpProofColumns,
        from: usize,
    );
}

/// The terms of the bound and the charge
#[derive(Clone, Debug)]
pub struct HighsLpProofSum {
    sum_: f64,
    lost_: f64, // by the additions
    magnitude_: f64,
    rounded_: f64, // the errors of the d_j, times the bounds
    charge_: f64,
    endless_: bool, // whether a d_j can need a bound that is not there
}

impl HighsLpProofSum {
    /// Columns are added in blocks of at most this many. The terms of a block are
    /// worked out side by side, in a loop without branches that the compiler
    /// vectorises. Their sum is still taken term by term
    pub const kBlock: usize = 64;
    /// A little more than 2^-53, by which a double is off at most
    pub const kRounding: f64 = 1.2e-16;
    /// An error of the second order, as a part of one of the first. That is what a
    /// d_j can miss zero by after a refinement in extended precision. If its terms
    /// add up to s, a column would have to move by 1e25 / s to gain one from it
    pub const kSecondOrder: f64 = 1e-9;

    pub fn new(offset: f64) -> Self {
        HighsLpProofSum {
            sum_: offset,
            lost_: 0.0,
            magnitude_: offset.abs(),
            rounded_: 0.0,
            charge_: 0.0,
            endless_: false,
        }
    }

    /// move is how far a solution of the MIP can miss a side. Returns the
    /// multiplier that counts, with which the reduced costs have to be computed:
    /// it is zero on an infinite side. The product is exact if Real is
    /// HighsCDouble
    pub fn add_row<Real: ProofReal>(&mut self, multiplier: f64, lower: f64, upper: f64, move_: f64) -> f64 {
        if multiplier == 0.0 {
            return 0.0;
        }
        let side = if multiplier > 0.0 { lower } else { upper };
        if side.abs() >= kHighsInf {
            return 0.0;
        }
        (Real::from(multiplier) * side).add_to(self);
        self.charge_ += multiplier.abs() * move_;
        multiplier
    }

    /// For the columns from `from` on, as many as d has: where their entries start
    /// and the last ones end, the reduced costs d, and spread as |c_j| + sum_i
    /// |a_ij y_i|. HighsCDouble is for reduced costs that are exact for these
    /// multipliers. One that is zero for exact multipliers can still have an error
    /// of the second order
    pub fn add_columns<Real: ProofReal>(
        &mut self,
        start: &[HighsInt],
        d: &[Real],
        spread: &[f64],
        columns: &HighsLpProofColumns,
        from: usize,
    ) {
        Real::add_columns(self, start, d, spread, columns, from);
    }

    /// Written so that a NaN proves nothing
    pub fn proof(&self) -> HighsLpProof {
        let rounding = 1e-15 * smax(self.magnitude_, self.sum().abs()) + self.rounded_;
        let bound = self.sum() - rounding;
        // Without a proof there is no charge either: -infinity minus NaN is NaN
        if self.endless_ || !bound.is_finite() || !self.charge_.is_finite() {
            return HighsLpProof::default();
        }
        HighsLpProof { bound, charge: self.charge_, rounding }
    }

    /// The sum of the terms as it is, and that of their sizes
    pub fn sum(&self) -> f64 {
        self.sum_ + self.lost_
    }
    pub fn magnitude(&self) -> f64 {
        self.magnitude_
    }

    /// Of a computed d_j: up to a unit of rounding, 1.11e-16, of its spread for
    /// each operation
    #[inline(always)]
    pub fn reduced_cost_error(num_term: HighsInt, spread: f64) -> f64 {
        Self::kRounding * (num_term + 2) as f64 * spread
    }

    #[inline(always)]
    fn add(&mut self, term: f64) {
        // Exact, whichever of the two is larger
        let sum = self.sum_ + term;
        let moved = sum - self.sum_;
        self.lost_ += (self.sum_ - (sum - moved)) + (term - moved);
        self.sum_ = sum;
        self.magnitude_ += term.abs();
    }
}

impl ProofReal for f64 {
    fn value(self) -> f64 {
        self
    }
    fn add_to(self, sum: &mut HighsLpProofSum) {
        sum.add(self);
    }
    fn add_columns(
        sum: &mut HighsLpProofSum,
        start: &[HighsInt],
        d: &[f64],
        spread: &[f64],
        columns: &HighsLpProofColumns,
        from: usize,
    ) {
        const kBlock: usize = HighsLpProofSum::kBlock;
        let num = d.len();
        assert!(num <= kBlock);
        let end = from + num;
        let start = &start[..num + 1];
        let spread = &spread[..num];
        let (lower, upper) = (&columns.lower[from..end], &columns.upper[from..end]);
        let (lower_move, upper_move) = (&columns.lower_move[from..end], &columns.upper_move[from..end]);
        let size = &columns.size[from..end];
        let mut term = [0.0; kBlock];
        let mut rounded = [0.0; kBlock];
        let mut charge = [0.0; kBlock];
        let mut endless = false;
        for k in 0..num {
            let d = d[k];
            let error = HighsLpProofSum::reduced_cost_error(start[k + 1] - start[k], spread[k]);
            // for a NaN not `lower > -inf`
            let has_lower = !(lower[k] <= -kHighsInf);
            let has_upper = !(upper[k] >= kHighsInf);
            let low = if has_lower { lower[k] } else { 0.0 };
            let up = if has_upper { upper[k] } else { 0.0 };
            term[k] = d * if d > 0.0 { low } else { up };
            rounded[k] = error * smax(low.abs(), up.abs());
            charge[k] = d.abs() * if d > 0.0 { lower_move[k] } else { upper_move[k] }
                + HighsLpProofSum::kRounding * spread[k] * size[k];
            endless |= (!has_lower & (d > -error)) | (!has_upper & (d < error));
        }
        // A d_j that is infinite or NaN spoils the sum
        for k in 0..num {
            sum.add(term[k]);
            sum.rounded_ += rounded[k];
            sum.charge_ += charge[k];
        }
        sum.endless_ |= endless;
    }
}

impl ProofReal for HighsCDouble {
    fn value(self) -> f64 {
        self.to_f64()
    }
    fn add_to(self, sum: &mut HighsLpProofSum) {
        let rounded = self.to_f64();
        let magnitude = sum.magnitude_ + 1e-15 * rounded.abs();
        sum.add(rounded);
        sum.lost_ += (self - rounded).to_f64();
        sum.magnitude_ = magnitude;
    }
    fn add_columns(
        sum: &mut HighsLpProofSum,
        start: &[HighsInt],
        d: &[HighsCDouble],
        spread: &[f64],
        columns: &HighsLpProofColumns,
        from: usize,
    ) {
        for (k, &d) in d.iter().enumerate() {
            let j = from + k;
            let value = d.to_f64();
            sum.charge_ += HighsLpProofSum::kRounding * spread[k] * columns.size[j];
            let side = if value > 0.0 { columns.lower[j] } else { columns.upper[j] };
            if side.abs() < kHighsInf {
                (d * side).add_to(sum);
                sum.charge_ += value.abs()
                    * if value > 0.0 { columns.lower_move[j] } else { columns.upper_move[j] };
                continue;
            }
            let error = HighsLpProofSum::reduced_cost_error(start[k + 1] - start[k], spread[k]);
            if !(value.abs() <= HighsLpProofSum::kSecondOrder * error) {
                sum.endless_ = true;
            }
        }
    }
}

/// What the multipliers y of the rows prove about a column-wise LP with these
/// bounds of its columns. The costs are None for a ray. A solution of the MIP
/// can miss a side of each row by row_move. With HighsCDouble for Real, a proof
/// is lost only to the rounding errors of the multipliers. The part of them that
/// a double doesn't hold can be passed as rest, and an activity that stands in
/// for an infinite side of a row in row_values. That is infinite for a row
/// without one. Both are empty if there is none
pub fn prove_lp<Real: ProofReal>(
    lp: &HighsLp,
    mut y: Vec<f64>,
    cost: Option<&[f64]>,
    row_move: &[f64],
    columns: &HighsLpProofColumns,
    mut rest: Vec<f64>,
    row_values: &[f64],
) -> HighsLpProof {
    const kBlock: usize = HighsLpProofSum::kBlock;
    let matrix = &lp.a_matrix_;
    debug_assert!(matrix.is_colwise());
    let mut sum = HighsLpProofSum::new(if cost.is_some() { lp.offset_ } else { 0.0 });
    for i in 0..lp.num_row_ as usize {
        let mut side = if y[i] > 0.0 { lp.row_lower_[i] } else { lp.row_upper_[i] };
        if side.abs() >= kHighsInf && !row_values.is_empty() {
            side = row_values[i];
        }
        y[i] = sum.add_row::<Real>(y[i], side, side, row_move[i]);
        if rest.is_empty() {
            continue;
        }
        rest[i] = if y[i] == 0.0 { 0.0 } else { sum.add_row::<Real>(rest[i], side, side, 0.0) };
    }
    let num_col = lp.num_col_ as usize;
    let mut from = 0;
    while from < num_col {
        let num = (num_col - from).min(kBlock);
        let mut d = [Real::from(0.0); kBlock];
        let mut spread = [0.0; kBlock];
        for k in 0..num {
            let j = from + k;
            // Such as a binary column that is fixed
            if columns.lower[j] == 0.0
                && columns.upper[j] == 0.0
                && columns.lower_move[j] == 0.0
                && columns.upper_move[j] == 0.0
            {
                continue;
            }
            let mut reduced_cost = Real::from(cost.map_or(0.0, |cost| cost[j]));
            let mut size = reduced_cost.value().abs();
            let entries = matrix.start_[j] as usize..matrix.start_[j + 1] as usize;
            for (&i, &a) in matrix.index_[entries.clone()].iter().zip(&matrix.value_[entries]) {
                let multiplier = y[i as usize];
                if multiplier == 0.0 {
                    continue;
                }
                let term = Real::from(a) * multiplier;
                reduced_cost -= term;
                if !rest.is_empty() {
                    reduced_cost -= Real::from(a) * rest[i as usize];
                }
                size += term.value().abs();
            }
            d[k] = reduced_cost;
            spread[k] = size;
        }
        sum.add_columns(&matrix.start_[from..], &d[..num], &spread, columns, from);
        from += kBlock;
    }
    sum.proof()
}

/// A weaker bound than that of prove_lp, for much less work. Most proofs only
/// have to reach a limit, and this one reaches it nearly always. It has a single
/// price for all errors, a part of
///   size = |offset| + sum_j |c_j| B_j + sum_i |y_i| R_i
/// with B_j the largest size that a bound of column j can have while the rows
/// stay as they are, and R_i = |side_i| + sum_j |a_ij| B_j. That is at least the
/// sum of the sizes of all terms. The parts are those of the worst case for all
/// that the full proof pays and for all that the two can differ by, so this
/// bound is never above that of the full proof. If a bound of a column is beyond
/// B_j, or is not there at all, it proves nothing
#[derive(Clone, Debug)]
pub struct HighsLpQuickProof {
    largest_: Vec<f64>,
    move_: Vec<f64>,
    row_size_: Vec<f64>,
    y_: Vec<f64>,
    error_: f64,
    growth_: f64,
    usable_: bool,
}

impl Default for HighsLpQuickProof {
    fn default() -> Self {
        HighsLpQuickProof {
            largest_: Vec::new(),
            move_: Vec::new(),
            row_size_: Vec::new(),
            y_: Vec::new(),
            error_: 0.0,
            growth_: 1.0,
            usable_: false,
        }
    }
}

impl HighsLpQuickProof {
    /// The part of its size by which a side of a row can be off
    const kCharge: f64 = 1e-15;

    /// The bounds given here are those that stand in for infinite ones of the LP
    pub fn setup(&mut self, lp: &HighsLp, lower: &[f64], upper: &[f64]) {
        let matrix = &lp.a_matrix_;
        debug_assert!(matrix.is_colwise());
        let (num_col, num_row) = (lp.num_col_ as usize, lp.num_row_ as usize);
        self.largest_.resize(num_col, 0.0);
        self.move_.clear();
        self.move_.resize(num_col, 0.0);
        self.row_size_.clear();
        self.row_size_.resize(num_row, 0.0);
        self.usable_ = true;
        let mut max_len = 0;
        for j in 0..num_col {
            let mut size = smax(lower[j].abs(), upper[j].abs());
            for bound in [lp.col_lower_[j], lp.col_upper_[j]] {
                if bound.abs() < kHighsInf {
                    size = smax(size, bound.abs());
                }
            }
            self.usable_ = self.usable_ && size < kHighsInf;
            if !self.usable_ {
                return;
            }
            self.largest_[j] = size;
            let entries = matrix.start_[j] as usize..matrix.start_[j + 1] as usize;
            max_len = max_len.max(entries.len());
            for (&i, a) in matrix.index_[entries.clone()].iter().zip(&matrix.value_[entries]) {
                self.row_size_[i as usize] += a.abs() * size;
            }
        }
        for i in 0..num_row {
            for side in [lp.row_lower_[i], lp.row_upper_[i]] {
                if side.abs() < kHighsInf {
                    self.row_size_[i] += side.abs();
                }
            }
        }
        // The full proof pays for the error of each reduced cost, and they can
        // differ by two such errors. Here a term goes through the sum over the
        // rows, or through that of its block and of the blocks. The rest is what
        // the full proof pays for its own sum
        let num_add =
            (num_row + HighsLpProofSum::kBlock + num_col / HighsLpProofSum::kBlock) as f64 + 2.0;
        self.error_ =
            3.0 * HighsLpProofSum::kRounding * (max_len as f64 + 2.0 + num_add) + 2e-15;
        // For the sums of the charges and sizes, which have no terms that cancel
        self.growth_ = 1.0
            + 1e-12
            + 4.0 * HighsLpProofSum::kRounding * (num_col as f64 + num_row as f64 + max_len as f64);
    }

    pub fn usable(&self) -> bool {
        self.usable_
    }
    pub fn largest(&self, col: HighsInt) -> f64 {
        self.largest_[col as usize]
    }
    /// The most by which a solution of the MIP can miss any bound of the column
    pub fn set_move(&mut self, col: HighsInt, move_: f64) {
        self.move_[col as usize] = move_;
    }
    /// Makes the price of a row cover this move of its sides
    pub fn cover_move(&mut self, row: HighsInt, move_: f64) {
        let size = &mut self.row_size_[row as usize];
        *size = smax(*size, move_ / Self::kCharge);
    }

    /// Minus infinity without a proof. A NaN anywhere ends up in the bound or in
    /// the charge
    pub fn lower_bound(
        &mut self,
        lp: &HighsLp,
        lower: &[f64],
        upper: &[f64],
        multipliers: &[f64],
        negligible: f64,
    ) -> f64 {
        const kBlock: usize = HighsLpProofSum::kBlock;
        if !self.usable_ {
            return -kHighsInf;
        }
        let num_row = lp.num_row_ as usize;
        self.y_.clear();
        self.y_.resize(num_row, 0.0);
        let mut sum = lp.offset_;
        let mut size = lp.offset_.abs();
        for i in 0..num_row {
            // As in the full proof, a multiplier does not count on an infinite side
            let multiplier = multipliers[i];
            let side = if multiplier > 0.0 { lp.row_lower_[i] } else { lp.row_upper_[i] };
            if multiplier == 0.0 || side.abs() >= kHighsInf {
                continue;
            }
            self.y_[i] = multiplier;
            sum += multiplier * side;
            size += multiplier.abs() * self.row_size_[i];
        }
        let y = &self.y_[..];
        let matrix = &lp.a_matrix_;
        let mut charge = 0.0;
        let num_col = lp.num_col_ as usize;
        let mut from = 0;
        while from < num_col {
            let num = (num_col - from).min(kBlock);
            let block = from..from + num;
            let start = &matrix.start_[from..from + num + 1];
            let cost = &lp.col_cost_[block.clone()];
            let lp_lower = &lp.col_lower_[block.clone()];
            let lp_upper = &lp.col_upper_[block.clone()];
            let other_lower = &lower[block.clone()];
            let other_upper = &upper[block.clone()];
            let largest = &self.largest_[block.clone()];
            let move_ = &self.move_[block];
            let mut d = [0.0; kBlock];
            for k in 0..num {
                // Such as a binary column that is fixed
                if lp_lower[k] == 0.0 && lp_upper[k] == 0.0 && move_[k] == 0.0 {
                    continue;
                }
                let mut reduced_cost = cost[k];
                let entries = start[k] as usize..start[k + 1] as usize;
                for (&i, a) in matrix.index_[entries.clone()].iter().zip(&matrix.value_[entries]) {
                    reduced_cost -= a * y[i as usize];
                }
                d[k] = reduced_cost;
            }
            // Side by side, and then the sums
            let mut term = [0.0; kBlock];
            let mut term_size = [0.0; kBlock];
            let mut term_charge = [0.0; kBlock];
            let mut beyond = false;
            for k in 0..num {
                let low = if lp_lower[k] <= -kHighsInf { other_lower[k] } else { lp_lower[k] };
                let up = if lp_upper[k] >= kHighsInf { other_upper[k] } else { lp_upper[k] };
                term[k] = d[k] * if d[k] > 0.0 { low } else { up };
                term_size[k] = cost[k].abs() * largest[k];
                term_charge[k] = d[k].abs() * move_[k];
                beyond |= !(low.abs() <= largest[k]) | !(up.abs() <= largest[k]);
            }
            if beyond {
                return -kHighsInf;
            }
            let mut block_sum = 0.0;
            for k in 0..num {
                block_sum += term[k];
                size += term_size[k];
                charge += term_charge[k];
            }
            sum += block_sum;
            from += kBlock;
        }
        size *= self.growth_;
        charge = self.growth_ * (charge + Self::kCharge * size);
        let bound = sum - self.error_ * size;
        if !bound.is_finite() || !charge.is_finite() {
            return -kHighsInf;
        }
        if charge <= negligible { bound } else { bound - charge }
    }
}
