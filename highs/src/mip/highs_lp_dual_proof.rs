//! Port of the part of `mip/HighsLpRelaxation.cpp` that turns row multipliers into
//! proofs: the conflicts of an LP that is infeasible or beyond the objective limit,
//! the bound that the duals of an LP prove, and the reduced costs of degenerate basic
//! columns.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{
    kBasisValidityInvalid, kHighsInf, kHighsTiny, HighsBasisStatus, HighsLogType, HighsModelStatus,
};
use crate::io::highs_io::highs_log_dev;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::{HighsDomain, ProofActivity};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_lp_proof::{
    prove_lp, proves_infeasible, sides_exclude, HighsLpProof, HighsLpProofColumns, HighsLpProofSum,
    HighsLpQuickProof, ProofReal,
};
use crate::mip::highs_lp_relaxation::{
    cost_rounding_error, integral_objective_tolerance, HighsLpRelaxation, LpContext,
};
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_node_lp::{smax, smin};
use crate::mip::highs_node_lp_rows::InverseRow;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::simplex::simplex_const::kInfeasibilityProofMargin;
use crate::util::h_vector::HVector;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_utils::largest_term;

/// Where a dual proof of a degenerate column goes
pub(crate) struct DualProofTargets<'a> {
    pub local: &'a mut HighsDomain,
    pub global: &'a mut HighsDomain,
    pub conflicts: &'a mut HighsConflictPool,
    pub pseudocost: &'a mut HighsPseudocost,
}

/// `getdualproof` of the C++, with what each case needs
enum Degenerate<'a> {
    Duals(&'a HighsDomain),
    DualsAndProofs(DualProofTargets<'a>),
}

/// What the proofs for the rows of one `node_lp_version` have in common
#[derive(Debug)]
pub(super) struct ProofCache {
    quick: HighsLpQuickProof,
    quick_version: i64,
    rows_version: i64,
    /// for the current rows
    row_moves: Vec<f64>,
    // Of the last full proof. A repair can have changed the bounds
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    lower_moves: Vec<f64>,
    upper_moves: Vec<f64>,
    sizes: Vec<f64>,
}

impl Default for ProofCache {
    fn default() -> Self {
        ProofCache {
            quick: HighsLpQuickProof::default(),
            quick_version: -1,
            rows_version: -1,
            row_moves: Vec::new(),
            col_lower: Vec::new(),
            col_upper: Vec::new(),
            lower_moves: Vec::new(),
            upper_moves: Vec::new(),
            sizes: Vec::new(),
        }
    }
}

impl ProofCache {
    /// The global bounds can differ between the first quick proof for the current rows
    /// and the first full one
    fn cover_row_moves(&mut self) {
        for (i, &move_) in self.row_moves.iter().enumerate() {
            self.quick.cover_move(i as HighsInt, 1.1 * move_);
        }
    }
}

/// By how much a bound of a column of the global domain, or of the LP, can be off,
/// because it is rounded to a double. It is zero for an integer column
fn bound_rounding_error(ms: MipView<'_>, col: usize, bound: f64, model_bound: f64) -> f64 {
    if ms.is_col_integer(col as HighsInt) {
        return 0.0;
    }
    // Domain propagation moves a bound of a continuous column if that makes no
    // difference to it
    if bound != model_bound {
        return ms.mipdata().progress.epsilon;
    }
    if HighsIntegers::is_integer(bound) { 0.0 } else { kHighsTiny * bound.abs() }
}

fn lower_rounding_error(ms: MipView<'_>, col: usize, bound: f64) -> f64 {
    bound_rounding_error(ms, col, bound, ms.model().col_lower_[col])
}

fn upper_rounding_error(ms: MipView<'_>, col: usize, bound: f64) -> f64 {
    bound_rounding_error(ms, col, bound, ms.model().col_upper_[col])
}

/// Tightens the coefficients of a proof and returns its new side. That has room for
/// the rounding of the coefficients and the side to doubles, here and by the caller
fn tighten_proof(globaldomain: &HighsDomain, inds: &mut [HighsInt], vals: &mut [f64], exact_rhs: HighsCDouble) -> f64 {
    let rhs = exact_rhs.to_f64();
    let mut terms = rhs.abs();
    for (&col, &val) in inds.iter().zip(&*vals) {
        let col = col as usize;
        terms += largest_term(val, globaldomain.col_lower_[col], globaldomain.col_upper_[col]);
    }
    let mut side = HighsCDouble::from(rhs);
    globaldomain.tighten_coefficients_cd(inds, vals, &mut side);
    side.to_f64() + 1e-15 * terms
}

pub(super) fn copy_inverse_row(row: &InverseRow<'_>, row_ep: &mut HVector) {
    row_ep.clear();
    row_ep.count = 0;
    row.read(|i, v| {
        row_ep.array[i.at()] = v;
        row_ep.index[row_ep.count as usize] = i.at() as HighsInt;
        row_ep.count += 1;
        true
    });
}

impl HighsLpRelaxation {
    /// By how much the values and sides of a row can be off, because they are rounded
    /// to doubles, integers excepted. The multiplier of the row in a proof magnifies it
    fn row_rounding_error(&self, cx: LpContext<'_>, row: usize) -> f64 {
        let lp = self.lpsolver.get_lp();
        let mut largest = 0.0;
        let mut add = |value: f64, factor: f64| {
            let mut term = (value * factor).abs();
            // most terms are smaller than one before them, whatever part of them counts
            if !(term > largest) {
                return;
            }
            // an integer can be the double nearest to a number that was none
            if HighsIntegers::is_integer(value) {
                term *= 0.25;
            }
            if term > largest && term < kHighsInf {
                largest = term;
            }
        };
        // a side of the model has the rounding error of the largest side before it
        let magnitude =
            if row < cx.ms.num_row() as usize { cx.ms.mipdata().row_magnitude[row] } else { 0.0 };
        add(magnitude, 1.0);
        for side in [lp.row_lower_[row], lp.row_upper_[row]] {
            if side != 0.0 {
                add(side, smax(1.0, magnitude / side.abs()));
            }
        }
        let (inds, vals) = self.get_row(cx.ms.into(), cx.local, row as HighsInt);
        let num_col = cx.global.col_lower_.len();
        let (lower, upper) = (&cx.global.col_lower_[..num_col], &cx.global.col_upper_[..num_col]);
        for (&col, &val) in inds.iter().zip(vals) {
            add(val, lower[col as usize]);
            add(val, upper[col as usize]);
        }
        1e-15 * largest
    }

    /// For HighsLpProof: how far a solution of the MIP can miss the bounds of the
    /// columns and then the sides of the rows of the LP
    pub(super) fn proof_moves(&self, cx: LpContext<'_>) -> Vec<f64> {
        let (num_col, num_row) = (self.num_cols(), self.num_rows());
        let least = kInfeasibilityProofMargin * cx.ms.mipdata().progress.feastol;
        // Integers are exact, and so is a row that has nothing else
        let cols = (0..num_col).map(|i| if cx.ms.is_col_integral(i) { 0.0 } else { least });
        let rows = (0..num_row).map(|i| {
            let error = self.row_rounding_error(cx, i as usize);
            if self.is_row_integral(cx.ms.into(), cx.local, i) { error } else { smax(least, error) }
        });
        cols.chain(rows).collect()
    }

    fn set_up_proof_buffers(&mut self) {
        let (num_row, num_col) = (self.num_rows(), self.num_cols());
        if self.row_ep.size < num_row {
            self.row_ep.setup(num_row);
            if (self.row_ap.values.len() as HighsInt) < num_col {
                self.row_ap.set_dimension(num_col);
                self.dualproofvals.reserve(num_col as usize);
                self.dualproofinds.reserve(num_col as usize);
            }
        }
    }

    pub(super) fn store_dual_inf_proof(&mut self, cx: LpContext<'_>) {
        debug_assert!(*self.lpsolver.get_model_status() == HighsModelStatus::kInfeasible);
        self.hasdualproof = false;
        self.hasdualray = false;
        self.proof_published = false;
        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid {
            return;
        }
        self.set_up_proof_buffers();

        if self.node_lp_solved {
            let ray = self.node_lp.as_ref().expect("the node LP kernel solved this LP").row_multipliers();
            self.row_ep.clear();
            self.row_ep.count = 0;
            for (i, &value) in ray.iter().enumerate() {
                if value != 0.0 {
                    self.row_ep.array[i] = value;
                    self.row_ep.index[self.row_ep.count as usize] = i as HighsInt;
                    self.row_ep.count += 1;
                }
            }
            self.hasdualproof = true;
        } else {
            self.lpsolver.get_dual_ray_sparse(&mut self.hasdualproof, &mut self.row_ep);
        }

        self.hasdualray = self.hasdualproof;
        if !self.hasdualproof {
            highs_log_dev(&cx.ms.options().log_options, HighsLogType::kVerbose, "no dual ray stored\n");
            return;
        }

        self.dualproofinds.clear();
        self.dualproofvals.clear();
        self.dualproofrhs = kHighsInf;
        let ms = cx.ms;
        let mipdata = ms.mipdata();
        let (epsilon, feastol) = (mipdata.progress.epsilon, mipdata.progress.feastol);
        let globaldomain = cx.global;

        let mut upper = HighsCDouble::from(0.0);
        self.row_ap.clear();
        let mut rounding_error = 0.0;

        for i in 0..self.row_ep.count as usize {
            let row = self.row_ep.index[i];
            let weight = -self.row_ep.array[row as usize];
            if weight.abs() * self.get_max_abs_row_val(ms.into(), cx.local, row) <= epsilon {
                continue;
            }
            let side = if weight > 0.0 { self.row_upper(ms.into(), row) } else { self.row_lower(ms.into(), row) };
            if side.abs() == kHighsInf {
                continue;
            }
            upper += HighsCDouble::from(weight) * side;

            let (inds, vals) = self.lprows[row as usize].get(ms.into(), cx.local);
            for (&col, &val) in inds.iter().zip(vals) {
                self.row_ap.add(col, HighsCDouble::from(weight) * val);
            }
            rounding_error += weight.abs() * self.row_rounding_error(cx, row as usize);
        }

        let lp = self.lpsolver.get_lp();
        for &col in self.row_ap.get_nonzeros() {
            let i = col as usize;
            let exact_val = self.row_ap.get_value_cdouble(col);
            let val = exact_val.to_f64();

            // As in compute_dual_proof, only a sum that cancelled is no term
            if val.abs() <= f64::MIN_POSITIVE {
                continue;
            }

            let mut remove_value = val.abs() <= feastol;

            if !remove_value
                && (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] || ms.is_col_continuous(col))
            {
                // remove continuous entries and globally fixed entries whenever the
                // local LP's bound is not tighter than the global bound
                remove_value = if val > 0.0 {
                    lp.col_lower_[i] - globaldomain.col_lower_[i] <= feastol
                } else {
                    globaldomain.col_upper_[i] - lp.col_upper_[i] <= feastol
                };
            }

            if remove_value {
                let bound = if val < 0.0 { globaldomain.col_upper_[i] } else { globaldomain.col_lower_[i] };
                if bound.abs() == kHighsInf {
                    self.hasdualproof = false;
                    return;
                }
                upper -= exact_val * bound;
                rounding_error += val.abs()
                    * if val < 0.0 { upper_rounding_error(ms, i, bound) } else { lower_rounding_error(ms, i, bound) };
                continue;
            }

            self.dualproofvals.push(val);
            self.dualproofinds.push(col);
        }

        self.dualproofrhs =
            tighten_proof(globaldomain, &mut self.dualproofinds, &mut self.dualproofvals, upper + rounding_error);

        mipdata.debug_solution.check_cut(&self.dualproofinds, &self.dualproofvals, self.dualproofrhs);
    }

    pub(super) fn store_dual_ub_proof(&mut self, cx: LpContext<'_>, upper_limit: f64) {
        debug_assert!(*self.lpsolver.get_model_status() == HighsModelStatus::kObjectiveBound);

        let mut inds = std::mem::take(&mut self.dualproofinds);
        let mut vals = std::mem::take(&mut self.dualproofvals);
        let mut rhs = self.dualproofrhs;
        inds.clear();
        vals.clear();
        self.proof_published = false;
        self.hasdualproof = self.lpsolver.get_solution().dual_valid
            && self.compute_dual_proof(cx.ms, cx.local, cx.global, upper_limit, &mut inds, &mut vals, &mut rhs);
        self.dualproofinds = inds;
        self.dualproofvals = vals;
        self.dualproofrhs = if self.hasdualproof { rhs } else { kHighsInf };
    }

    /// The caller decides whether the proof should update the clique table.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_dual_proof(
        &self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        globaldomain: &HighsDomain,
        upperbound: f64,
        inds: &mut Vec<HighsInt>,
        vals: &mut Vec<f64>,
        rhs: &mut f64,
    ) -> bool {
        let cx = LpContext { ms, local, global: globaldomain, ahead: None };
        let mipdata = ms.mipdata();
        let feastol = mipdata.progress.feastol;
        let lp = self.lpsolver.get_lp();
        let solution = self.lpsolver.get_solution();
        let mut row_dual: Vec<f64> = solution.row_dual.clone();

        debug_assert!(upperbound.is_finite());
        let mut upper = HighsCDouble::from(upperbound);
        let mut rounding_error = 0.0;

        for i in 0..lp.num_row_ as usize {
            // @FlipRowDual row_dual[i] < 0 became row_dual[i] > 0
            if row_dual[i] > 0.0 {
                if lp.row_lower_[i] != -kHighsInf {
                    // @FlipRowDual += became -=
                    upper -= HighsCDouble::product(row_dual[i], lp.row_lower_[i]);
                } else {
                    row_dual[i] = 0.0;
                }
                // @FlipRowDual row_dual[i] > 0 became row_dual[i] < 0
            } else if row_dual[i] < 0.0 {
                if lp.row_upper_[i] != kHighsInf {
                    // @FlipRowDual += became -=
                    upper -= HighsCDouble::product(row_dual[i], lp.row_upper_[i]);
                } else {
                    row_dual[i] = 0.0;
                }
            }
            if row_dual[i] != 0.0 {
                rounding_error += row_dual[i].abs() * self.row_rounding_error(cx, i);
            }
        }

        inds.clear();
        vals.clear();
        inds.reserve(lp.num_col_ as usize);
        vals.reserve(lp.num_col_ as usize);
        let a = &lp.a_matrix_;
        for i in 0..lp.num_col_ as usize {
            let mut exact_val = HighsCDouble::from(lp.col_cost_[i]);

            for j in a.start_[i] as usize..a.start_[i + 1] as usize {
                let dual = row_dual[a.index_[j] as usize];
                if dual == 0.0 {
                    continue;
                }
                // @FlipRowDual += became -=
                exact_val -= HighsCDouble::product(a.value_[j], dual);
            }

            let val = exact_val.to_f64();

            // A value this small marks a sum that cancelled, so there is no term. Any
            // other small coefficient relaxes the right-hand side below, however small
            // its term is: all coefficients of a proof can be small, and then an error
            // of 1e-9 removes feasible points when the proof is scaled up.
            if val.abs() <= f64::MIN_POSITIVE {
                continue;
            }

            let mut remove_value = val.abs() <= feastol;

            if !remove_value
                && (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] || ms.is_col_continuous(i as HighsInt))
            {
                remove_value = if val > 0.0 {
                    solution.col_value[i] - globaldomain.col_lower_[i] <= feastol
                } else {
                    globaldomain.col_upper_[i] - solution.col_value[i] <= feastol
                };
            }

            if remove_value {
                if val < 0.0 {
                    let bound = globaldomain.col_upper_[i];
                    if bound == kHighsInf {
                        return false;
                    }
                    upper -= exact_val * bound;
                    rounding_error -= val * upper_rounding_error(ms, i, bound);
                } else {
                    let bound = globaldomain.col_lower_[i];
                    if bound == -kHighsInf {
                        return false;
                    }
                    upper -= exact_val * bound;
                    rounding_error += val * lower_rounding_error(ms, i, bound);
                }
                continue;
            }

            vals.push(val);
            inds.push(i as HighsInt);
        }

        *rhs = tighten_proof(globaldomain, inds, vals, upper + rounding_error);
        debug_assert!(rhs.is_finite());

        mipdata.debug_solution.check_cut(inds, vals, *rhs);

        true
    }

    pub fn compute_dual_inf_proof(
        &self,
        _globaldomain: &HighsDomain,
        inds: &mut Vec<HighsInt>,
        vals: &mut Vec<f64>,
        rhs: &mut f64,
    ) -> bool {
        if !self.hasdualproof {
            return false;
        }

        debug_assert!(self.dualproofrhs.is_finite());

        inds.clone_from(&self.dualproofinds);
        vals.clone_from(&self.dualproofvals);
        *rhs = self.dualproofrhs;
        true
    }

    /// What these multipliers of the rows prove: a bound of the objective, or, as a
    /// ray, that the LP has no point. A solution of the MIP can miss a side of a row, or
    /// a bound of a continuous column, by a rounding error
    fn prove<Real: ProofReal>(
        &mut self,
        cx: LpContext<'_>,
        multipliers: Vec<f64>,
        ray: bool,
        rest: Vec<f64>,
        row_values: &[f64],
    ) -> HighsLpProof {
        let mut proofs = std::mem::take(&mut self.proofs);
        let lp = self.lpsolver.get_lp();
        let (num_col, num_row) = (lp.num_col_ as usize, lp.num_row_ as usize);
        if proofs.rows_version != self.node_lp_version {
            proofs.row_moves.clear();
            proofs.row_moves.extend((0..num_row).map(|i| self.row_rounding_error(cx, i)));
            // No bound is equal to this, so the first proof sets them all
            for bounds in [&mut proofs.col_lower, &mut proofs.col_upper] {
                bounds.clear();
                bounds.resize(num_col, f64::NAN);
            }
            proofs.lower_moves.resize(num_col, 0.0);
            proofs.upper_moves.resize(num_col, 0.0);
            proofs.sizes.resize(num_col, 0.0);
            proofs.rows_version = self.node_lp_version;
            if proofs.quick_version == self.node_lp_version && proofs.quick.usable() {
                proofs.cover_row_moves();
            }
        }
        // Those of a repair are for the bounds that it has set. Most bounds are the
        // same as for the last proof
        if rest.is_empty() {
            let solution = self.lpsolver.get_solution();
            for i in 0..num_col {
                let mut bound = lp.col_lower_[i];
                if bound == -kHighsInf {
                    bound = cx.global.col_lower_[i];
                }
                if proofs.col_lower[i] != bound {
                    proofs.col_lower[i] = bound;
                    proofs.lower_moves[i] = lower_rounding_error(cx.ms, i, bound);
                }
                bound = lp.col_upper_[i];
                if bound == kHighsInf {
                    bound = cx.global.col_upper_[i];
                }
                if proofs.col_upper[i] != bound {
                    proofs.col_upper[i] = bound;
                    proofs.upper_moves[i] = upper_rounding_error(cx.ms, i, bound);
                }
                let lacks_bound = proofs.col_lower[i] == -kHighsInf || proofs.col_upper[i] == kHighsInf;
                proofs.sizes[i] = if lacks_bound && solution.value_valid { solution.col_value[i].abs() } else { 0.0 };
            }
        }
        let proof = prove_lp::<Real>(
            lp,
            multipliers,
            (!ray).then_some(&lp.col_cost_[..]),
            &proofs.row_moves,
            &HighsLpProofColumns {
                lower: &proofs.col_lower,
                upper: &proofs.col_upper,
                lower_move: &proofs.lower_moves,
                upper_move: &proofs.upper_moves,
                size: &proofs.sizes,
            },
            rest,
            row_values,
        );
        self.proofs = proofs;
        proof
    }

    /// The same in extended precision and with repaired multipliers, after a proof in
    /// doubles that is not enough. For row_values, see `repair_multipliers`
    fn prove_again(
        &mut self,
        cx: LpContext<'_>,
        multipliers: &mut [f64],
        ray: bool,
        row_values: &mut Vec<f64>,
    ) -> HighsLpProof {
        let cost_error = cx.ms.mipdata().cost_error;
        let cost_errors: Vec<f64> =
            (0..self.num_cols() as usize).map(|i| cost_rounding_error(cost_error, i)).collect();
        let rest = Self::repair_multipliers(
            cx.ms,
            &mut self.lpsolver,
            &mut self.proofs.col_lower,
            &mut self.proofs.col_upper,
            f64::MAX,
            ray,
            multipliers,
            row_values,
            &cost_errors,
        );
        self.prove::<HighsCDouble>(cx, multipliers.to_vec(), ray, rest, row_values)
    }

    /// A lower bound that is never above that of `prove`, for much less work, or minus
    /// infinity. It is all that is needed if it reaches a limit
    fn quick_bound(&mut self, cx: LpContext<'_>, negligible: f64) -> f64 {
        let lp = self.lpsolver.get_lp();
        let mipdata = cx.ms.mipdata();
        let proofs = &mut self.proofs;
        if proofs.quick_version != self.node_lp_version {
            proofs.quick.setup(lp, &cx.global.col_lower_, &cx.global.col_upper_);
            proofs.quick_version = self.node_lp_version;
            if !proofs.quick.usable() {
                return -kHighsInf;
            }
            // At least row_rounding_error and bound_rounding_error
            for i in 0..cx.ms.num_row() {
                proofs.quick.cover_move(i, 1.1e-15 * mipdata.row_magnitude[i as usize]);
            }
            if proofs.rows_version == self.node_lp_version {
                proofs.cover_row_moves();
            }
            for i in 0..lp.num_col_ {
                if !cx.ms.is_col_integer(i) {
                    let size = proofs.quick.largest(i);
                    proofs.quick.set_move(i, smax(mipdata.progress.epsilon, kHighsTiny * size));
                }
            }
        }
        proofs.quick.lower_bound(
            lp,
            &cx.global.col_lower_,
            &cx.global.col_upper_,
            &self.lpsolver.get_solution().row_dual,
            negligible,
        )
    }

    /// Gives the LP solution the row duals that its bound has been proven with, and the
    /// reduced costs that belong to them. Reduced cost fixing is only right if the bound
    /// and the reduced costs come from the same duals. Without `row_dual` they are those
    /// that the solution has
    fn set_row_duals(&mut self, cx: LpContext<'_>, row_dual: Option<&[f64]>, row_values: &[f64]) {
        let smallest = self.lpsolver.get_options().small_matrix_value;
        for row in 0..self.num_rows() as usize {
            let lp = self.lpsolver.get_lp();
            let own = self.lpsolver.get_solution().row_dual[row];
            let wanted = row_dual.map_or(own, |row_dual| row_dual[row]);
            // a proof leaves out a dual on an infinite side, unless a value stands in
            let mut side = if wanted > 0.0 { lp.row_lower_[row] } else { lp.row_upper_[row] };
            if side.abs() == kHighsInf && !row_values.is_empty() {
                side = row_values[row];
            }
            let dual = if side.abs() == kHighsInf { 0.0 } else { wanted };
            let change = own - dual;
            if change == 0.0 {
                continue;
            }
            let (inds, vals) = self.lprows[row].get(cx.ms.into(), cx.local);
            // const_cast of the solution in the C++
            let solution = &mut self.lpsolver.solution_;
            solution.row_dual[row] = dual;
            // the LP solver has dropped the smaller ones
            for (&col, &val) in inds.iter().zip(vals) {
                if val.abs() > smallest {
                    solution.col_dual[col as usize] += change * val;
                }
            }
        }
    }

    /// The part of an objective of this size that doesn't matter
    pub(super) fn objective_tolerance(ms: MipView<'_>, obj: f64) -> f64 {
        let progress = ms.mipdata().progress;
        if progress.objective_function.is_integral() {
            integral_objective_tolerance(progress)
        } else {
            smax(progress.feastol, 1e-9 * (obj + ms.model().offset_).abs())
        }
    }

    /// The charge of a proof that doesn't matter for an objective of this size
    fn negligible_charge(ms: MipView<'_>, obj: f64) -> f64 {
        // An integral objective has no ties that the charge could keep open: the limit
        // is a step below the incumbent
        if ms.mipdata().progress.objective_function.is_integral() {
            return 0.0;
        }
        ms.options().mip_feasibility_tolerance * smax(1.0, (obj + ms.model().offset_).abs())
    }

    /// The bound that the row duals of the last LP prove, or its objective if they
    /// prove that within the tolerance that the search allows for
    pub(super) fn compute_objective_bound(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        global: &HighsDomain,
        lp_objective: f64,
    ) -> f64 {
        let cx = LpContext { ms, local, global, ahead: None };
        // The node LP kernel has a certified bound. It charges every row and every
        // continuous column alike, and has only doubles. So if that alone keeps the
        // bound from the limit, the proofs here have to decide
        let mut known = -kHighsInf;
        if self.node_lp_solved {
            known = smin(lp_objective, self.node_lp.as_ref().expect("the node LP kernel solved this LP").bound);
            if known > self.objective_limit || lp_objective <= self.objective_limit {
                return known;
            }
        }
        if !self.lpsolver.get_solution().dual_valid {
            return known;
        }
        let tolerance = Self::objective_tolerance(ms, lp_objective);
        let negligible = Self::negligible_charge(ms, lp_objective);
        if self.quick_bound(cx, negligible) >= lp_objective - tolerance {
            // It leaves out the same duals as the full proof
            self.set_row_duals(cx, None, &[]);
            return lp_objective;
        }
        let mut multipliers = self.lpsolver.get_solution().row_dual.clone();
        let proof = self.prove::<f64>(cx, multipliers.clone(), false, Vec::new(), &[]);
        let mut bound = proof.lower_bound(negligible);
        let mut row_values = Vec::new();
        if bound < lp_objective - tolerance && (bound == -kHighsInf || proof.rounding > tolerance) {
            bound = self.prove_again(cx, &mut multipliers, false, &mut row_values).lower_bound(negligible);
        }
        let reached = bound >= lp_objective - tolerance;
        // A bound that decides nothing stays that of the kernel, with its duals
        if self.node_lp_solved && !reached && !(bound > self.objective_limit) {
            return known;
        }
        self.set_row_duals(cx, Some(&multipliers), &row_values);
        if reached { lp_objective } else { bound }
    }

    /// Whether the duals of the last LP prove that its objective exceeds the limit of
    /// `set_objective_limit`
    pub(super) fn limit_proven(&mut self, cx: LpContext<'_>) -> bool {
        if !self.lpsolver.get_solution().dual_valid {
            return false;
        }
        let limit = self.objective_limit;
        let negligible = Self::negligible_charge(cx.ms, limit);
        if self.quick_bound(cx, negligible) > limit {
            return true;
        }
        let mut multipliers = self.lpsolver.get_solution().row_dual.clone();
        let proof = self.prove::<f64>(cx, multipliers.clone(), false, Vec::new(), &[]);
        if proof.lower_bound(negligible) > limit {
            return true;
        }
        if proof.bound != -kHighsInf && proof.lower_bound(negligible) + proof.rounding <= limit {
            return false;
        }
        self.prove_again(cx, &mut multipliers, false, &mut Vec::new()).lower_bound(negligible) > limit
    }

    /// The ray of the last infeasible LP, by row
    fn dual_ray(&self) -> Vec<f64> {
        let mut ray = vec![0.0; self.num_rows() as usize];
        for &row in &self.row_ep.index[..self.row_ep.count as usize] {
            ray[row as usize] = self.row_ep.array[row as usize];
        }
        ray
    }

    /// Whether the ray of the last LP proves that it has no point
    pub(super) fn infeasibility_proven(&mut self, cx: LpContext<'_>) -> bool {
        // That of the LP can be smaller than that of the MIP
        let tolerance = self.lpsolver.get_options().primal_feasibility_tolerance;
        if !self.hasdualray {
            // Presolve can round the sides of an integral row past each other. Highs
            // finds that before it calls simplex, so there is no ray, and no multiplier
            // could use both sides
            let lp = self.lpsolver.get_lp();
            return (0..lp.num_row_ as usize).any(|i| {
                let (lower, upper) = (lp.row_lower_[i], lp.row_upper_[i]);
                lower > upper && sides_exclude(lower, upper, self.row_rounding_error(cx, i), tolerance)
            });
        }
        let mut ray = self.dual_ray();
        let proof = self.prove::<f64>(cx, ray.clone(), true, Vec::new(), &[]);
        proves_infeasible(&proof, tolerance)
            || proves_infeasible(&self.prove_again(cx, &mut ray, true, &mut Vec::new()), tolerance)
    }

    pub(super) fn store_unproven_ray_cols(&mut self, ms: MipView<'_>) {
        let ray = self.dual_ray();
        let lp = self.lpsolver.get_lp();
        let a = &lp.a_matrix_;
        self.has_unproven_ray = true;
        self.unproven_ray_cols.clear();
        for &col in ms.mipdata().integral_cols {
            let c = col as usize;
            if lp.col_lower_[c] == lp.col_upper_[c] {
                continue;
            }
            let entries = a.start_[c] as usize..a.start_[c + 1] as usize;
            let num_term = entries.len() as HighsInt;
            let mut sum = 0.0;
            let mut size = 0.0;
            for el in entries {
                let term = a.value_[el] * ray[a.index_[el] as usize];
                sum += term;
                size += term.abs();
            }
            if sum.abs() > HighsLpProofSum::reduced_cost_error(num_term, size) {
                self.unproven_ray_cols.push(col);
            }
        }
    }

    /// Which columns that are not fixed have a part in what the ray of
    /// `get_unproven_ray_cols` says, or otherwise in what the duals of the last LP say
    pub fn get_cols_of_proof(&self) -> Vec<bool> {
        let lp = self.lpsolver.get_lp();
        let a = &lp.a_matrix_;
        let ray;
        let multipliers = if self.has_unproven_ray {
            ray = self.dual_ray();
            &ray
        } else {
            &self.lpsolver.get_solution().row_dual
        };
        (0..lp.num_col_ as usize)
            .map(|col| {
                lp.col_lower_[col] != lp.col_upper_[col]
                    && ((!self.has_unproven_ray && lp.col_cost_[col] != 0.0)
                        || a.index_[a.start_[col] as usize..a.start_[col + 1] as usize]
                            .iter()
                            .any(|&row| multipliers[row as usize] != 0.0))
            })
            .collect()
    }

    /// Whether the objective of the last LP exceeds a limit that the bound which its
    /// duals prove does not exceed
    pub(super) fn objective_unproven(&self, ms: MipView<'_>, mut limit: f64) -> bool {
        // The node LP kernel would only give the same certified bound again
        if self.node_lp_solved || !Self::unscaled_dual_feasible(self.status) || self.objective_bound == self.objective
        {
            return false;
        }
        // No other LP solution takes the place of a missing bound
        if self.objective_bound == -kHighsInf {
            return true;
        }
        // An integral solution closes the node, because only better ones are of interest
        // then
        if self.fractionalints.is_empty() {
            let progress = ms.mipdata().progress;
            limit = smin(limit, progress.upper_limit_with_offset(ms.model().offset_, self.objective, 0.0, 0.0));
        }
        self.objective > limit && self.objective_bound <= limit
    }

    /// `computeBasicDegenerateDuals` with a dual proof for each column that cannot
    /// leave its bound
    pub(super) fn compute_basic_degenerate_duals(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        threshold: f64,
        targets: DualProofTargets<'_>,
    ) {
        self.degenerate_duals(ms, local, threshold, Degenerate::DualsAndProofs(targets));
    }

    /// `computeBasicDegenerateDuals` with `getdualproof = false`
    pub(super) fn compute_basic_degenerate_duals_only(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        threshold: f64,
        global: &HighsDomain,
    ) {
        self.degenerate_duals(ms, local, threshold, Degenerate::Duals(global));
    }

    /// Takes the row of the tableau from that of the inverse in row_ep: of every column
    /// for a dual proof, and otherwise of the columns that can move. Each column's entry
    /// is its own sum, so leaving out fixed columns changes no other entry
    fn compute_row_ap(&mut self, ms: MipView<'_>, local: &HighsCutPool, fixed_cols: bool) {
        self.row_ap.clear();
        let lp = self.lpsolver.get_lp();
        for &row in &self.row_ep.index[..self.row_ep.count as usize] {
            let row = row as usize;
            let value = self.row_ep.array[row];
            let (inds, vals) = self.lprows[row].get(ms.into(), local);
            for (&col, &val) in inds.iter().zip(vals) {
                if fixed_cols {
                    self.row_ap.add(col, HighsCDouble::from(value) * val);
                } else if lp.col_lower_[col as usize] != lp.col_upper_[col as usize] {
                    self.row_ap.add(col, value * val);
                }
            }
        }
    }

    fn degenerate_duals(&mut self, ms: MipView<'_>, local: &HighsCutPool, threshold: f64, mut mode: Degenerate<'_>) {
        let nk = self.has_node_lp_inverse();
        if !nk && !self.lpsolver.has_invert() {
            return;
        }
        let mipdata = ms.mipdata();
        let (epsilon, feastol) = (mipdata.progress.epsilon, mipdata.progress.feastol);

        // The columns that count, each with its reduced cost for now set to the side
        // of its bound
        let mut k: usize = 0;
        for &col in mipdata.integral_cols {
            let c = col as usize;
            if self.lpsolver.get_basis().col_status[c] != HighsBasisStatus::kBasic {
                continue;
            }
            let lp = self.lpsolver.get_lp();
            let (lb, ub) = (lp.col_lower_[c], lp.col_upper_[c]);
            if ub - lb < feastol {
                continue;
            }

            // const_cast of the solution in the C++
            let solution = &mut self.lpsolver.solution_;
            if solution.col_value[c] - lb < ub - solution.col_value[c] {
                if solution.col_value[c] > lb + feastol {
                    continue;
                }
                solution.col_dual[c] = 1.0;
            } else {
                if solution.col_value[c] < ub - feastol {
                    continue;
                }
                solution.col_dual[c] = -1.0;
            }
            k += 1;
        }

        if k == 0 {
            return;
        }

        let num_col = self.num_cols();
        self.set_up_proof_buffers();

        let basic_index: &[HighsInt] =
            if nk { mipdata.integral_cols } else { &self.lpsolver.get_basic_variables_array().to_vec() };
        let is_marked = |lp: &Self, var: HighsInt| {
            var < num_col
                && (!nk || lp.lpsolver.get_basis().col_status[var as usize] == HighsBasisStatus::kBasic)
                && lp.lpsolver.get_solution().col_dual[var as usize].abs() == 1.0
        };

        if nk {
            let vars: Vec<HighsInt> =
                basic_index.iter().copied().filter(|&var| is_marked(self, var)).take(k).collect();
            self.start_node_lp_inverse_rows(&vars);
        }

        // What the columns give for a row, and the rounding error of the row. The value
        // of a nonbasic row is the side that it is at, whatever the columns give. Many
        // rows of the inverse have entries in the same rows
        let mut row_activities: Vec<Option<(HighsCDouble, f64)>> = Vec::new();

        for (row, &var) in basic_index.iter().enumerate() {
            if k == 0 {
                break;
            }
            if !is_marked(self, var) {
                continue;
            }

            k -= 1;
            let v = var as usize;
            let sign = std::mem::replace(&mut self.lpsolver.solution_.col_dual[v], 0.0);
            let mut degenerate_col_dual = kHighsInf;
            if !nk {
                self.lpsolver.get_basis_inverse_row_sparse(row as HighsInt, &mut self.row_ep);
            }
            {
                let lp = self.lpsolver.get_lp();
                let solution = self.lpsolver.get_solution();
                // Takes in an entry of the row of the inverse, and returns whether the
                // next one can still matter
                let mut add_entry = |r: usize, value: f64| {
                    let (lb, ub) = (lp.row_lower_[r], lp.row_upper_[r]);
                    if lb == ub {
                        return true;
                    }
                    let val = -sign * value;
                    let slack = if val > 0.0 { solution.row_value[r] - lb } else { ub - solution.row_value[r] };
                    if slack > feastol {
                        degenerate_col_dual = smin(degenerate_col_dual, -solution.row_dual[r] / val);
                    }
                    !(degenerate_col_dual < threshold)
                };
                if nk {
                    // Most rows are given up after a few entries, and need no copy
                    let hook = self.node_lp.as_mut().expect("has_node_lp_inverse");
                    let ep = hook.rows.next(&mut hook.K);
                    ep.read(|r, value| add_entry(r.at(), value));
                    if !(degenerate_col_dual < threshold) {
                        copy_inverse_row(&ep, &mut self.row_ep);
                    }
                } else {
                    for &r in &self.row_ep.index[..self.row_ep.count as usize] {
                        if !add_entry(r as usize, self.row_ep.array[r as usize]) {
                            break;
                        }
                    }
                }
            }
            if degenerate_col_dual < threshold {
                continue;
            }

            self.compute_row_ap(ms, local, false);
            let lp = self.lpsolver.get_lp();
            let solution = self.lpsolver.get_solution();
            // The degenerate dual moves the row duals by a multiple of the row of the
            // inverse. The bound then changes by this multiple times the entry of var,
            // which is one, but for these errors: small entries, that are taken for zero,
            // times the range of their columns, and entries of columns and rows that are
            // not exactly at the bound that is meant, var among them
            let mut error =
                (solution.col_value[v] - if sign > 0.0 { lp.col_lower_[v] } else { lp.col_upper_[v] }).abs();
            self.row_ap.cleanup(|col, val| {
                if val.abs() > epsilon {
                    return false;
                }
                let range = lp.col_upper_[col as usize] - lp.col_lower_[col as usize];
                if range < kHighsInf {
                    error += val.abs() * range;
                } else if val.abs() > kHighsTiny {
                    error = kHighsInf;
                }
                true
            });

            for &col in &self.row_ap.nonzeroinds {
                if col == var {
                    continue;
                }
                let c = col as usize;
                let (lb, ub) = (lp.col_lower_[c], lp.col_upper_[c]);
                if lb == ub {
                    continue;
                }
                let dual = solution.col_dual[c];

                let val = sign * self.row_ap.get_value(col);
                if val > epsilon {
                    let mut distance = solution.col_value[c] - lb;
                    if distance > feastol {
                        degenerate_col_dual = smin(degenerate_col_dual, -dual / val);
                        if degenerate_col_dual < threshold {
                            break;
                        }
                        distance = ub - solution.col_value[c];
                    }
                    error += val * distance.abs();
                } else if val < -epsilon {
                    let mut distance = ub - solution.col_value[c];
                    if distance > feastol {
                        degenerate_col_dual = smin(degenerate_col_dual, -dual / val);
                        if degenerate_col_dual < threshold {
                            break;
                        }
                        distance = solution.col_value[c] - lb;
                    }
                    error -= val * distance.abs();
                }
            }

            if degenerate_col_dual < threshold {
                continue;
            }

            if degenerate_col_dual == kHighsInf
                && let Degenerate::DualsAndProofs(targets) = &mut mode
            {
                self.prove_reconvergence(ms, local, var, sign, targets);
                continue;
            }
            let global = match &mode {
                Degenerate::Duals(global) => *global,
                Degenerate::DualsAndProofs(targets) => &*targets.global,
            };
            let cx = LpContext { ms, local, global, ahead: None };

            // The errors of the rows. At a basis that is nearly singular the row of the
            // inverse can be off by any amount, or large
            error += (1.0 - self.row_ap.get_value(var)).abs();
            row_activities.resize(lp.num_row_ as usize, None);
            for &row in &self.row_ep.index[..self.row_ep.count as usize] {
                let r = row as usize;
                let val = -sign * self.row_ep.array[r];
                if val == 0.0 {
                    continue;
                }
                // The bound uses the side that the entry moves the row dual to, unless the
                // row is a limit of the degenerate dual. Then it stays at the other one.
                // The sides can be closer than the tolerance, and the entry large
                let slack = if val > 0.0 {
                    solution.row_value[r] - lp.row_lower_[r]
                } else {
                    lp.row_upper_[r] - solution.row_value[r]
                };
                let is_limit = slack > feastol;
                let side = if (val > 0.0) != is_limit {
                    self.row_lower(ms.into(), row)
                } else {
                    self.row_upper(ms.into(), row)
                };
                let (activity, rounding_error) = *row_activities[r].get_or_insert_with(|| {
                    let (inds, vals) = self.get_row(ms.into(), local, row);
                    let mut sum = HighsCDouble::from(0.0);
                    for (&col, &val) in inds.iter().zip(vals) {
                        sum += HighsCDouble::from(val) * solution.col_value[col as usize];
                    }
                    (sum, self.row_rounding_error(cx, r))
                });
                let miss = (activity - side).to_f64();
                error += val.abs() * (miss.abs() + rounding_error);
            }
            // All of it is in units of var. If var, which is integral, leaves its bound by
            // d >= 1, then the bound rises by the dual times d - error, and so by at least
            // the dual times 1 - error for each unit
            if !(error < 1.0) {
                continue;
            }

            self.lpsolver.solution_.col_dual[v] = sign * (degenerate_col_dual * (1.0 - error));
        }
    }

    /// The row of the inverse in row_ep proves that the column can't leave its bound
    fn prove_reconvergence(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        var: HighsInt,
        sign: f64,
        targets: &mut DualProofTargets<'_>,
    ) {
        self.compute_row_ap(ms, local, true);

        // small coefficients are dropped. the least value of the term over the range of
        // its column relaxes the right-hand side of the proof below, and there is no
        // proof if that is infinite. as in compute_dual_proof, only a sum that cancelled
        // is no term
        let mipdata = ms.mipdata();
        let epsilon = mipdata.progress.epsilon;
        let mut dropped_activity = HighsCDouble::from(0.0);
        let mut valid_proof = true;
        let global = &*targets.global;
        self.row_ap.cleanup(|col, val| {
            if val.abs() > epsilon {
                return false;
            }
            if val.abs() > f64::MIN_POSITIVE {
                let col = col as usize;
                let bound = if sign * val > 0.0 { global.col_lower_[col] } else { global.col_upper_[col] };
                if bound.abs() == kHighsInf {
                    valid_proof = false;
                } else {
                    dropped_activity += HighsCDouble::from(sign * val) * bound;
                }
            }
            true
        });

        let cx = LpContext { ms, local, global, ahead: None };
        let mut rhs = -dropped_activity;
        let mut rounding_error = 0.0;
        for &row in &self.row_ep.index[..self.row_ep.count as usize] {
            if !valid_proof {
                break;
            }
            let val = sign * self.row_ep.array[row as usize];
            if val == 0.0 {
                continue;
            }
            // only this side proves a bound, however small the multiplier is
            let side = if val > 0.0 { self.row_upper(ms.into(), row) } else { self.row_lower(ms.into(), row) };
            if side.abs() == kHighsInf {
                valid_proof = false;
            }
            rhs += HighsCDouble::from(val) * side;
            rounding_error += val.abs() * self.row_rounding_error(cx, row as usize);
        }

        if !valid_proof {
            return;
        }

        self.dualproofvals.clear();
        self.dualproofvals.extend(self.row_ap.nonzeroinds.iter().map(|&col| sign * self.row_ap.get_value(col)));
        let proofrhs =
            tighten_proof(global, &mut self.row_ap.nonzeroinds, &mut self.dualproofvals, rhs + rounding_error);

        let lp = self.lpsolver.get_lp();
        let domchg = if sign == 1.0 {
            HighsDomainChange::new(lp.col_lower_[var as usize], var, HighsBoundType::kUpper)
        } else {
            HighsDomainChange::new(lp.col_upper_[var as usize], var, HighsBoundType::kLower)
        };

        targets.local.conflict_analyze_reconvergence(
            mipdata.conflict_inputs(),
            &domchg,
            &self.row_ap.nonzeroinds,
            &self.dualproofvals,
            proofrhs,
            targets.conflicts,
            targets.global,
            targets.pseudocost,
            &mut ProofActivity::default(),
        );
    }
}
