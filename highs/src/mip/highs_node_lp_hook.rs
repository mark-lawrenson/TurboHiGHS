//! Port of `mip/HighsNodeLpHook.h`: solves warm LPs of the MIP search with
//! HighsNodeLp.
//!
//! The Highs instance stays the owner of the LP. The kernel copies the LP when its
//! rows or costs change, takes column bounds by difference, and writes solution,
//! basis, status and info back.
//!
//! No claim of the kernel is trusted. Each result is certified from the LP that the
//! Highs instance holds, and a result that fails is not written: HiGHS then solves
//! the LP itself, mostly from the kernel's last basis.
//!
//! The counters and the fault injection of `HighsNodeLpStats.h` are for a build of
//! the C++ tests alone (`HIGHS_NODE_LP_STATS`) and are not ported.
#![forbid(unsafe_code)]

use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{
    kBasisValidityValid, kDefaultMipTolerance, kHighsInf, kSolutionStatusFeasible, kSolutionStatusInfeasible,
    kSolutionStatusNone, HighsBasisStatus, HighsModelStatus, ObjSense,
};
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::mip::highs_lp_proof::{proves_infeasible, prove_lp, HighsLpProof, HighsLpProofColumns, HighsLpProofSum};
use crate::mip::highs_node_index::{Pos, Row, Var};
use crate::mip::highs_node_lp::{kCut, kFail, kInfeas, kIter, kOpt, smax, smin, HighsNodeLp, INF};
use crate::mip::highs_node_lp_rows::InverseRows;
use crate::mip::highs_trials_ahead::Ahead;
use crate::mip::highs_work_clock::{Cost, HighsWorkClock};
use crate::simplex::simplex_const::{kInfeasibilityProofMargin, LpAction};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use std::cell::Cell;
use std::sync::Arc;
use std::time::Instant;

/// Updates between refactorisations, and snapshots kept
pub const kMaxUpdate: usize = 48;
const kMaxSnapshot: usize = 40;
/// Bytes kept for them, with their factors. Every LP of every worker and sub-MIP
/// has a kernel, so this bounds what they take together
const kMaxStoreBytes: usize = 512 << 20;
/// A longer solve goes to HiGHS, which starts again. The root LPs of sub-MIPs can
/// need several thousand iterations in both
const kMaxIteration: HighsInt = 10000;
/// What rounding may add to a row activity, of the sum of the sizes of its terms: 8
/// units
const kRowRounding: f64 = 8.0 * 1.11e-16;
// For the second try after a refusal: what the dual values of the wrong sign may
// cost the bound, half of what certify allows, how large one may be if no bound
// limits what it costs, the dual tolerance for a cutoff, and the iterations it may
// take, or a quarter of the first try's
const kSecondGap: f64 = 2.5e-7;
const kSecondEndless: f64 = 1e-12;
const kSecondDual: f64 = 1e-11;
const kSecondIteration: HighsInt = 500;
/// The part of the last dual step that a refined cutoff does without
const kShorterStep: f64 = 1e-7;

/// `certify` takes columns and rows in blocks of this many. A sum is still taken
/// term by term, and a block in which some maximum grows is gone through one by one
const kBlock: usize = HighsLpProofSum::kBlock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Certificate {
    kOk,
    kPrimal,
    kDual,
    kGap,
    kBound,
    kRay,
    kBasis,
}

pub struct NodeLpHook {
    pub K: HighsNodeLp,
    /// of the basis inverse in K
    pub rows: InverseRows,
    pub version: i64,
    /// the kernel stands at the basis that the Highs instance holds
    pub live: bool,
    /// the kernel goes on from an optimum or a cutoff that certify refuses
    pub second_try: bool,
    /// of the last certified result: a lower bound on the LP's optimum
    pub bound: f64,
    // What the proof of a result needs to know about the MIP: its feasibility
    // tolerance, its objective, and how far solutions may miss the bounds of the
    // columns and the sides of the rows of this LP. The owner of the LP sets them.
    // By default all moves are the same
    pub mip_tolerance: f64,
    pub mip_offset: f64,
    pub integral_objective: bool,
    pub moves: Vec<f64>,

    cost_: Vec<f64>,
    row_activity_: Vec<f64>,
    y_: Vec<f64>,
    d_: Vec<f64>,
    /// of each d_j: |c_j| + sum_i |a_ij y_i|
    spread_: Vec<f64>,
    flags_: Vec<u8>,
    stat_: Vec<u8>,
    now_: Vec<u8>,
    /// of the kernel's final basis, columns and then rows
    claim_: Vec<HighsBasisStatus>,
    basic_variable_: Vec<HighsInt>,
    basic_weight_: Vec<f64>,
    max_primal_infeasibility_: f64,
    max_dual_infeasibility_: f64,
    objective_: f64,
}

impl Default for NodeLpHook {
    fn default() -> Self {
        let mut K = HighsNodeLp::new();
        K.maxup = kMaxUpdate;
        K.maxSnaps = kMaxSnapshot;
        K.maxStoreBytes = kMaxStoreBytes;
        NodeLpHook {
            K,
            rows: InverseRows::default(),
            version: -1,
            live: false,
            second_try: true,
            bound: -kHighsInf,
            mip_tolerance: kDefaultMipTolerance,
            mip_offset: 0.0,
            integral_objective: false,
            moves: Vec::new(),
            cost_: Vec::new(),
            row_activity_: Vec::new(),
            y_: Vec::new(),
            d_: Vec::new(),
            spread_: Vec::new(),
            flags_: Vec::new(),
            stat_: Vec::new(),
            now_: Vec::new(),
            claim_: Vec::new(),
            basic_variable_: Vec::new(),
            basic_weight_: Vec::new(),
            max_primal_infeasibility_: 0.0,
            max_dual_infeasibility_: 0.0,
            objective_: 0.0,
        }
    }
}

/// The status that `HighsNodeLp::status` writes as a number
fn basis_status(status: u8) -> HighsBasisStatus {
    match status {
        0 => HighsBasisStatus::kLower,
        1 => HighsBasisStatus::kBasic,
        2 => HighsBasisStatus::kUpper,
        3 => HighsBasisStatus::kZero,
        _ => HighsBasisStatus::kNonbasic,
    }
}

fn set_flags(basis: &HighsBasis, flags: &mut Vec<u8>) {
    flags.clear();
    flags.extend(basis.col_status.iter().chain(&basis.row_status).map(|&s| (s == HighsBasisStatus::kBasic) as u8));
}

/// A nonbasic variable must have the bound that its status names and, if there are
/// values, be at it
fn at_claims(claim: &[HighsBasisStatus], value: Option<&[f64]>, lower: &[f64], upper: &[f64], tolerance: f64) -> bool {
    let num = claim.len();
    let (lower, upper) = (&lower[..num], &upper[..num]);
    let value = value.map(|value| &value[..num]);
    for k in 0..num {
        let bound = match claim[k] {
            HighsBasisStatus::kBasic => continue,
            HighsBasisStatus::kLower => lower[k],
            HighsBasisStatus::kUpper => upper[k],
            HighsBasisStatus::kZero | HighsBasisStatus::kNonbasic => 0.0,
        };
        if bound.abs() >= kHighsInf {
            return false;
        }
        if let Some(value) = value
            && !((value[k] - bound).abs() <= tolerance)
        {
            return false;
        }
    }
    true
}

/// What `infeasibilities` raises
#[derive(Clone, Copy, Default)]
struct Infeasible {
    primal: f64,
    dual: f64,
    /// stays zero unless a value is infinite or NaN
    finite: f64,
}

/// Raises primal to the largest violation of a bound or side, and dual to the
/// largest multiplier of a variable that is away from the bound of its sign.
/// finite is spoiled by a value that is infinite or NaN
fn infeasibilities(value: &[f64], multiplier: &[f64], lower: &[f64], upper: &[f64], tolerance: f64, most: &mut Infeasible) {
    let num = value.len();
    for first in (0..num).step_by(kBlock) {
        let block = first..num.min(first + kBlock);
        let value = &value[block.clone()];
        let len = value.len();
        let multiplier = &multiplier[block.clone()][..len];
        let lower = &lower[block.clone()][..len];
        let upper = &upper[block][..len];
        let (worst_primal, worst_dual) = (most.primal, most.dual);
        let mut violated = false;
        let mut away = false;
        for j in 0..len {
            let under = lower[j] - value[j];
            let over = value[j] - upper[j];
            // One of the two is infinite or NaN if the value is
            violated |= !(under <= worst_primal) | !(over <= worst_primal);
            away |= ((multiplier[j] > worst_dual) & (under < -tolerance))
                | ((multiplier[j] < -worst_dual) & (over < -tolerance));
        }
        if violated {
            for j in 0..len {
                most.finite += 0.0 * value[j];
                most.primal = smax(smax(most.primal, lower[j] - value[j]), value[j] - upper[j]);
            }
        }
        if away {
            for j in 0..len {
                let is_away = if multiplier[j] > 0.0 { value[j] - lower[j] > tolerance } else { upper[j] - value[j] > tolerance };
                if is_away {
                    most.dual = smax(most.dual, multiplier[j].abs());
                }
            }
        }
    }
}

fn lacks_bound(lower: f64, upper: f64) -> bool {
    lower <= -kHighsInf || upper >= kHighsInf
}

impl NodeLpHook {
    pub fn new() -> Self {
        Self::default()
    }

    /// `basicVariables()` is this and then `basic_variables()`
    pub fn list_basic_variables(&mut self) {
        let K = &self.K;
        self.basic_variable_.clear();
        self.basic_weight_.clear();
        for p in Pos::first(K.f.na) {
            self.basic_variable_.push(K.bv[p].at() as HighsInt);
            self.basic_weight_.push(K.b.w[p]);
        }
        for i in Row::first(K.m) {
            if !K.rowpos[i].is_home(K.CAP) {
                continue;
            }
            self.basic_variable_.push(i.slack(K.n).at() as HighsInt);
            self.basic_weight_.push(K.b.w[i.home(K.CAP)]);
        }
    }
    pub fn basic_variables(&self) -> &[HighsInt] {
        &self.basic_variable_
    }
    pub fn edge_weights(&self) -> &[f64] {
        &self.basic_weight_
    }
    /// The certified row multipliers: duals, or the ray of an infeasible LP in units
    /// of its infeasible basic variable
    pub fn row_multipliers(&self) -> &[f64] {
        &self.y_
    }

    fn load(&mut self, lp: &HighsLp) {
        let a = &lp.a_matrix_;
        let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
        self.K.load(
            n, m, &a.start_, &a.index_, &a.value_, &lp.col_cost_, &lp.col_lower_, &lp.col_upper_, &lp.row_lower_,
            &lp.row_upper_, lp.offset_,
        );
        self.cost_.clone_from(&lp.col_cost_);
        if self.moves.len() != n + m {
            self.moves.clear();
            self.moves.resize(n + m, kInfeasibilityProofMargin * self.mip_tolerance);
        }
        self.live = false;
    }

    fn set_claimed_basis(&self, basis: &mut HighsBasis) {
        let n = basis.col_status.len();
        basis.col_status.copy_from_slice(&self.claim_[..n]);
        basis.row_status.copy_from_slice(&self.claim_[n..]);
        basis.valid = true;
        basis.alien = false;
        basis.useful = true;
        basis.was_alien = false;
    }

    /// The tests of the rows in certify, with each activity moved towards its nearer
    /// side by what rounding may have added. Where terms reach 1e10 one step between
    /// doubles is more than the tolerance. So values are taken from that side: the
    /// difference is exact, and a moved activity would be rounded again. Returns
    /// whether the rows are at their claims
    fn test_rounded_rows(&self, lp: &HighsLp, at_bound: f64, tolerance: f64, most: &mut Infeasible) -> bool {
        let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
        let a = &lp.a_matrix_;
        let mut size = vec![0.0; m];
        for (j, x) in self.K.ox.raw()[..n].iter().enumerate() {
            for el in a.start_[j] as usize..a.start_[j + 1] as usize {
                size[a.index_[el] as usize] += (a.value_[el] * x).abs();
            }
        }
        let (mut value, mut lower, mut upper) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for i in 0..m {
            let activity = self.row_activity_[i];
            let mut side = if activity - lp.row_lower_[i] <= lp.row_upper_[i] - activity {
                lp.row_lower_[i]
            } else {
                lp.row_upper_[i]
            };
            // A nonbasic free row is at zero
            if side.abs() >= kHighsInf || self.claim_[n + i] == HighsBasisStatus::kZero {
                side = 0.0;
            }
            let miss = activity - side;
            value[i] = smax(miss.abs() - kRowRounding * size[i], 0.0).copysign(miss);
            lower[i] = lp.row_lower_[i] - side;
            upper[i] = lp.row_upper_[i] - side;
        }
        let mut finite = Infeasible { finite: 0.0, ..*most };
        infeasibilities(&value, &self.y_, &lower, &upper, tolerance, &mut finite);
        (most.primal, most.dual) = (finite.primal, finite.dual);
        at_claims(&self.claim_[n..], Some(&value), &lower, &upper, at_bound)
    }

    /// The proof of certify again, after steps of iterative refinement. A column that
    /// lacks a bound needs a reduced cost whose sign is sure, and that of a basic one
    /// is zero for the exact multipliers. So these are worked out in extended
    /// precision until the basic columns miss zero by no more than an error of the
    /// second order.
    ///
    /// The multipliers of a cutoff are those of the step that takes the reduced cost
    /// of the entering column to zero. A slightly shorter step leaves it the right
    /// sign, and so it does for the columns that tie with it
    fn refined_proof(&mut self, lp: &HighsLp, status: i32) -> HighsLpProof {
        let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
        let a = &lp.a_matrix_;
        let infeasible = status == kInfeas;
        // Only this basic variable has a reduced cost
        let leaving = if status == kOpt { None } else { self.K.cutRow };
        let mut shortened = if status == kCut { kShorterStep } else { 0.0 };
        let mut y = self.y_.clone();
        let mut rest = vec![0.0; m];
        if let Some(leaving) = leaving
            && leaving.is_home(self.K.CAP)
        {
            y[leaving.home_row(self.K.CAP).at()] *= 1.0 - shortened;
            shortened = 0.0;
        }
        for _ in 0..4 {
            let done = Cell::new(true);
            let mut change = vec![0.0; m];
            let reduced_cost = |j: Var| -> f64 {
                if j.is_slack(n) {
                    let i = j.row(n).at();
                    if y[i] != 0.0 {
                        done.set(false);
                    }
                    return -y[i] - rest[i];
                }
                let j = j.at();
                let mut dj = HighsCDouble::from(if infeasible { 0.0 } else { lp.col_cost_[j] });
                let mut spread = dj.to_f64().abs();
                for el in a.start_[j] as usize..a.start_[j + 1] as usize {
                    let aij = HighsCDouble::from(a.value_[el]);
                    let i = a.index_[el] as usize;
                    dj -= aij * y[i];
                    dj -= aij * rest[i];
                    spread += (a.value_[el] * y[i]).abs();
                }
                let value = dj.to_f64();
                if lacks_bound(lp.col_lower_[j], lp.col_upper_[j])
                    && !(value.abs()
                        <= HighsLpProofSum::kSecondOrder
                            * HighsLpProofSum::reduced_cost_error(a.start_[j + 1] - a.start_[j], spread))
                {
                    done.set(false);
                }
                value
            };
            self.K.correct_duals(
                |j, place| {
                    if Some(place) != leaving {
                        return reduced_cost(j);
                    }
                    if shortened == 0.0 { 0.0 } else { shortened * reduced_cost(j) }
                },
                |i, value| change[i.at()] = value,
            );
            if done.get() && shortened == 0.0 {
                break;
            }
            shortened = 0.0;
            for i in 0..m {
                let sum = HighsCDouble::from(y[i]) + rest[i] + change[i];
                y[i] = sum.to_f64();
                rest[i] = (sum - y[i]).to_f64();
            }
        }
        let mut size = vec![0.0; n];
        if !infeasible {
            for j in 0..n {
                if lacks_bound(lp.col_lower_[j], lp.col_upper_[j]) {
                    size[j] = self.K.ox.raw()[j].abs();
                }
            }
        }
        prove_lp::<HighsCDouble>(
            lp,
            y,
            (!infeasible).then_some(&lp.col_cost_[..]),
            &self.moves[n..],
            &HighsLpProofColumns {
                lower: &lp.col_lower_,
                upper: &lp.col_upper_,
                lower_move: &self.moves,
                upper_move: &self.moves,
                size: &size,
            },
            rest,
            &[],
        )
    }

    /// Checks the claim of the kernel against the LP of the Highs instance. Uses of
    /// the kernel: its column values and row duals, or its ray. Everything else,
    /// reduced costs, activities, objective and bound, is recomputed here.
    ///
    /// The proof is a HighsLpProof for all three claims. The ray of an infeasible LP
    /// is a set of row multipliers for zero costs. The kernel has it in its scaled
    /// units. It is taken in units of the infeasible basic variable, whose multiplier
    /// is then one, as in the ray of the simplex solver: the tolerance here is
    /// absolute, and so are those of the conflict that HighsLpRelaxation derives from
    /// the multipliers.
    ///
    /// If taken is true, K does not stand at the basis of the result.
    ///
    /// Written so that a NaN fails: each test is of the form !(value <= limit).
    fn certify(&mut self, lp: &HighsLp, options: &HighsOptions, status: i32, branching: bool, taken: bool) -> Certificate {
        let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
        let a = &lp.a_matrix_;
        let optimal = status == kOpt;
        let infeasible = status == kInfeas;
        let primal_tolerance = options.primal_feasibility_tolerance;
        let dual_tolerance = options.dual_feasibility_tolerance;

        if self.claim_.iter().filter(|&&claim| claim == HighsBasisStatus::kBasic).count() != m {
            return Certificate::kBasis;
        }

        let (col_lower, col_upper) = (&lp.col_lower_[..n], &lp.col_upper_[..n]);
        let (row_lower, row_upper) = (&lp.row_lower_[..m], &lp.row_upper_[..m]);
        let at_bound = primal_tolerance * (1.0 + 1e-7);
        let mut terms = HighsLpProofSum::new(if infeasible { 0.0 } else { lp.offset_ });
        let K = &self.K;
        let row_dual = if infeasible { &K.ray.raw()[..m] } else { &K.od.raw()[n..n + m] };
        let unit = if infeasible { -K.rayUnit } else { 1.0 };
        let (col_move, row_move) = self.moves.split_at(n);
        self.y_.resize(m, 0.0);
        let y = &mut self.y_[..];
        for i in 0..m {
            let yi = row_dual[i] * unit;
            y[i] = terms.add_row::<f64>(yi, row_lower[i], row_upper[i], row_move[i]);
            // Nothing is lost with a multiplier on an infinite side. But a large one
            // is no dual value
            if y[i] != yi && !infeasible && !(yi.abs() <= dual_tolerance) {
                return Certificate::kDual;
            }
        }
        let y = &self.y_[..];

        // Reduced costs, activities and objective from the matrix. The entries of a
        // column are counted up to zero.
        // An integer column fixed at zero adds nothing to the bound, its error or its
        // charge, and it passes every test. The search reads its reduced cost only at
        // the optimum of a node
        let all_duals = optimal && !branching;
        self.d_.resize(n, 0.0);
        self.spread_.resize(n, 0.0);
        if optimal {
            self.row_activity_.clear();
            self.row_activity_.resize(m, 0.0);
        }
        let x = &K.ox.raw()[..n];
        let cost = &lp.col_cost_[..n];
        let d = &mut self.d_[..n];
        let spread = &mut self.spread_[..n];
        let activity = &mut self.row_activity_[..];
        let mut objective = lp.offset_;
        let mut begin = a.start_[0] as usize;
        for j in 0..n {
            let end = a.start_[j + 1] as usize;
            if !all_duals
                && col_lower[j] == 0.0
                && col_upper[j] == 0.0
                && (!optimal || x[j] == 0.0)
                && col_move[j] == 0.0
            {
                d[j] = 0.0;
                spread[j] = 0.0;
                begin = end;
                continue;
            }
            let entries = a.index_[begin..end].iter().zip(&a.value_[begin..end]);
            let mut dj = if infeasible { 0.0 } else { cost[j] };
            let mut size = dj.abs();
            if optimal && x[j] != 0.0 {
                let xj = x[j];
                objective += dj * xj;
                for (&i, &aij) in entries {
                    let i = i as usize;
                    let product = aij * y[i];
                    dj -= product;
                    size += product.abs();
                    activity[i] += aij * xj;
                }
            } else {
                for (&i, &aij) in entries {
                    let product = aij * y[i as usize];
                    dj -= product;
                    size += product.abs();
                }
            }
            d[j] = dj;
            spread[j] = size;
            begin = end;
        }

        let (d, spread) = (&self.d_[..n], &self.spread_[..n]);
        let mut most = Infeasible::default();
        // The moves of the rows cover the errors of their coefficients. Those of a
        // column without a bound count with its value in the LP. A ray has none
        let mut size = [0.0; kBlock];
        for first in (0..n).step_by(kBlock) {
            let block = first..n.min(first + kBlock);
            let num = block.len();
            let (lower, upper) = (&col_lower[block.clone()], &col_upper[block.clone()]);
            let x = &x[block.clone()];
            if !infeasible {
                for k in 0..num {
                    size[k] = if lacks_bound(lower[k], upper[k]) { x[k].abs() } else { 0.0 };
                }
            }
            let move_ = &col_move[block.clone()];
            terms.add_columns(
                &a.start_[first..first + num + 1],
                &d[block.clone()],
                &spread[block.clone()],
                &HighsLpProofColumns { lower, upper, lower_move: move_, upper_move: move_, size: &size[..num] },
                0,
            );
            if !at_claims(&self.claim_[block.clone()], optimal.then_some(x), lower, upper, at_bound) {
                return Certificate::kBasis;
            }
            if optimal {
                infeasibilities(x, &d[block], lower, upper, primal_tolerance, &mut most);
            }
        }
        let activity = &self.row_activity_[..];
        let mut at_sides =
            at_claims(&self.claim_[n..], optimal.then_some(activity), row_lower, row_upper, at_bound);
        if optimal {
            let mut with_rows = most;
            infeasibilities(activity, y, row_lower, row_upper, primal_tolerance, &mut with_rows);
            // Only now, since few LPs have rows that need it
            if with_rows.finite == 0.0
                && !(at_sides && with_rows.primal <= at_bound && with_rows.dual <= 10.0 * dual_tolerance)
            {
                (with_rows.primal, with_rows.dual) = (most.primal, most.dual);
                at_sides = self.test_rounded_rows(lp, at_bound, primal_tolerance, &mut with_rows);
            }
            most = with_rows;
        }
        if !at_sides {
            return Certificate::kBasis;
        }
        let mut proof = terms.proof();
        if proof.bound == -kHighsInf && !taken {
            proof = self.refined_proof(lp, status);
        }
        if infeasible {
            return if proves_infeasible(&proof, self.mip_tolerance) { Certificate::kOk } else { Certificate::kRay };
        }
        // The gap of an optimal solution is judged before anything is charged, which
        // is no fault of the solution
        let gap = objective - terms.sum();
        // Without the exception for a small charge no node would close whose LP ends
        // at the objective of the incumbent. An integral objective needs none: only
        // solutions that are better by a whole step are of interest
        let negligible = if self.integral_objective {
            0.0
        } else {
            self.mip_tolerance * smax(1.0, (proof.bound + self.mip_offset).abs())
        };
        let proven = proof.lower_bound(negligible);
        if !(most.finite == 0.0) || !proven.is_finite() {
            return Certificate::kDual;
        }
        if !optimal {
            if !(proven > options.objective_bound) {
                return Certificate::kBound;
            }
        } else {
            // The tolerance is as in HEkkDual, whose test is on scaled values
            if !(most.primal <= primal_tolerance * (1.0 + 1e-7)) {
                return Certificate::kPrimal;
            }
            if !(most.dual <= 10.0 * dual_tolerance) {
                return Certificate::kDual;
            }
            if !(gap <= 0.5 * primal_tolerance * smax(1.0, 1e-3 * objective.abs())) {
                return Certificate::kGap;
            }
        }
        self.bound = if optimal { smin(proven, objective) } else { proven };
        self.objective_ = objective;
        self.max_primal_infeasibility_ = most.primal;
        self.max_dual_infeasibility_ = most.dual;
        Certificate::kOk
    }

    /// Whether the kernel's own row activities say that its factor is not good any
    /// more. Those of the certificate are from the matrix
    fn drifted(&self) -> bool {
        let K = &self.K;
        let mut far = false;
        for (activity, own) in self.row_activity_.iter().zip(&K.ox.raw()[K.n..K.n + K.m]) {
            far |= (activity - own).abs() > 1e-7;
        }
        far
    }

    /// Returns false if HiGHS has to solve this LP. If only the certificate has
    /// refused it, HiGHS then starts from the kernel's last basis. If branching is
    /// true, the final basis is not worth a snapshot. If fixed is true, the LP starts
    /// from the snapshot of its basis, and nothing that was solved since that was
    /// taken changes the result. Then other threads can have solved it ahead.
    pub fn solve(&mut self, highs: &mut Highs, lp_version: i64, branching: bool, fixed: bool) -> bool {
        self.solve_ahead(highs, lp_version, branching, fixed, None)
    }

    pub(super) fn solve_ahead(
        &mut self, highs: &mut Highs, lp_version: i64, branching: bool, fixed: bool, ahead: Option<Ahead<'_>>,
    ) -> bool {
        let lp = &highs.model_.lp_;
        let basis = &highs.basis_;
        if !basis.valid
            || lp.num_row_ == 0
            || lp.sense_ != ObjSense::kMinimize
            || basis.col_status.len() != lp.num_col_ as usize
            || basis.row_status.len() != lp.num_row_ as usize
        {
            return false;
        }
        // The clock of the LP solver runs here too, so that a long solve keeps to the
        // time limit and HiGHS knows how much is left if it solves the LP again
        highs.timer_.start(0);
        let (before, began, time_limit) = (highs.timer_.read(0), Instant::now(), highs.options_.time_limit);
        self.K.outOfTime = Some(Arc::new(move || before + began.elapsed().as_secs_f64() > time_limit));
        let solved = self.solve_timed(highs, lp_version, branching, fixed, ahead);
        highs.timer_.stop(0);
        self.K.outOfTime = None;
        solved
    }

    /// Takes the result of another thread for the LP that would start from the snapshot
    /// with this serial, if there is one and it passes, and returns its status. K would
    /// have ended with the same bits, and would have counted the same work
    fn take_ahead(
        &mut self, lp: &HighsLp, options: &HighsOptions, ahead: Ahead<'_>, serial: i64, limit: HighsInt, branching: bool,
    ) -> Option<i32> {
        let trial = ahead.take(serial, lp, self.K.cutoff, limit)?;
        let (mut status, mut iterations, mut work) = (kFail, 0, 0);
        trial.with_result(|result| {
            std::mem::swap(&mut self.K.ox, &mut result.value);
            std::mem::swap(&mut self.K.od, &mut result.dual);
            std::mem::swap(&mut self.K.ray, &mut result.ray);
            self.K.rayUnit = result.ray_unit;
            self.claim_.clear();
            self.claim_.extend(result.basis.iter().map(|&s| basis_status(s)));
            (status, iterations, work) = (result.status, result.iterations, result.work);
        });
        let used = self.certify(lp, options, status, branching, true) == Certificate::kOk
            && !(status == kOpt && self.drifted());
        ahead.give(&trial, used);
        if !used {
            return None;
        }
        self.K.its += iterations;
        HighsWorkClock::add_read(work);
        Some(status)
    }

    fn solve_timed(
        &mut self, highs: &mut Highs, lp_version: i64, branching: bool, fixed: bool, ahead: Option<Ahead<'_>>,
    ) -> bool {
        // Highs::addRows can leave the LP row-wise. Separators and dual proofs read
        // it column-wise, which a solve by HiGHS would ensure
        highs.model_.lp_.ensure_colwise();
        let lp = &highs.model_.lp_;
        let options = &highs.options_;
        let (n, m) = (lp.num_col_ as usize, lp.num_row_ as usize);
        if self.version != lp_version || self.K.n != n || self.K.m != m || self.cost_ != lp.col_cost_ {
            if let Some(ahead) = ahead {
                ahead.lp_changes();
            }
            self.load(lp);
            HighsWorkClock::add(Cost::kNodeLpLoadEntry, n as i64 + m as i64 + lp.a_matrix_.num_nz() as i64);
            self.version = lp_version;
        }
        set_flags(&highs.basis_, &mut self.flags_);
        self.K.cutoff = if options.objective_bound < kHighsInf { options.objective_bound } else { INF };
        let iteration0 = self.K.its;
        let limit = options.simplex_iteration_limit;
        let first_limit = limit.min(kMaxIteration);
        let mut status = kFail;
        let mut ok;
        let mut taken = false;
        let (work0, began) = (HighsWorkClock::read(), Instant::now());
        if !fixed {
            self.K.sorted = 0; // the next trials start somewhere else
        }
        if self.live && !fixed && self.flags_ == self.now_ {
            ok = true;
            self.K.set_bounds(&lp.col_lower_, &lp.col_upper_);
        } else if let Some(snapshot) = self.K.find(&self.flags_) {
            let serial = self.K.snaps[snapshot].serial;
            if let Some(ahead) = ahead
                && let Some(result) = self.take_ahead(lp, options, ahead, serial, first_limit, branching)
            {
                (ok, taken, status) = (true, true, result);
            } else {
                ok = self.K.restore(snapshot, fixed);
                if ok {
                    if let Some(ahead) = ahead {
                        ahead.freeze(&self.K, first_limit);
                    }
                    self.K.set_bounds(&lp.col_lower_, &lp.col_upper_);
                }
            }
        } else {
            self.stat_.clear();
            self.stat_.extend(highs.basis_.col_status.iter().chain(&highs.basis_.row_status).map(|&s| s as u8));
            ok = self.K.cold(&self.stat_, &lp.col_lower_, &lp.col_upper_, kMaxIteration);
            if ok {
                self.K.snapshot(&self.flags_);
            }
            // The start of this LP is that of the next ones from here
            if ok && fixed {
                ok = self.K.restore(self.K.snaps.len() - 1, true);
            }
            if ok && let Some(ahead) = ahead {
                ahead.freeze(&self.K, first_limit);
            }
        }
        self.live = false;

        // From here on neither the LP nor the domain changes
        let _opening = ahead.and_then(|ahead| ahead.open(lp));

        let mut certificate = Certificate::kOk;
        let mut singular = false;
        let mut second = false;
        let mut pass = 0;
        while ok && !taken {
            if second {
                let most = kSecondIteration.max((self.K.its - iteration0) as HighsInt / 4);
                let next = if status == kOpt {
                    let room = kSecondGap * smax(1.0, 1e-3 * self.K.z.abs());
                    self.K.sharpen(room, options.dual_feasibility_tolerance, kSecondEndless, most)
                } else {
                    self.K.sharpen_dual(kSecondDual, most)
                };
                // Without an answer, the refusal and the basis of the first try stand
                if next == kFail || next == kIter {
                    singular = next == kFail;
                    ok = false;
                    break;
                }
                status = next;
            } else {
                status = self.K.solve(if pass == 0 { first_limit } else { kMaxIteration });
            }
            if status == kIter && (pass > 0 || limit > kMaxIteration) {
                ok = false;
            }
            if status == kFail {
                ok = false;
            }
            if !ok {
                break;
            }
            // stat_ is read no more
            self.stat_.resize(n + m, 0);
            self.K.status(&mut self.stat_);
            self.claim_.clear();
            self.claim_.extend(self.stat_.iter().map(|&s| basis_status(s)));
            if status == kIter {
                break;
            }
            certificate = self.certify(lp, options, status, branching, false);
            if certificate == Certificate::kOk && !(status == kOpt && self.drifted()) {
                break;
            }
            // Most refusals of an optimum or a cutoff are for dual values that the
            // tolerance of the kernel allows and the bound can't afford
            if self.second_try && !second && certificate != Certificate::kOk && (status == kOpt || status == kCut) {
                second = true;
                pass += 1;
                continue;
            }
            // Fresh factor and values, then on from there; the second time it must do
            if pass == 0 && self.K.f.nup > 0 {
                ok = self.K.refactor_now();
                if ok {
                    pass += 1;
                    continue;
                }
                singular = true;
            }
            if certificate == Certificate::kOk {
                break;
            }
            ok = false;
        }
        if let Some(ahead) = ahead {
            if !taken {
                ahead.timed(began.elapsed().as_secs_f64());
            }
            if ok {
                ahead.counted(HighsWorkClock::read() - work0);
            }
        }
        // The kernel has invalidated what the simplex solver knew about the basis
        highs.ekk_instance_.update_status(LpAction::kNewBasis);
        if !ok {
            // A refused answer is mostly a few iterations from an optimal one, so
            // HiGHS goes on from its basis. It starts from the basis it had if the
            // kernel has reached its iteration limit or failed, or if the basis itself
            // was refused
            if status != kIter
                && status != kFail
                && !singular
                && certificate != Certificate::kOk
                && certificate != Certificate::kBasis
            {
                self.set_claimed_basis(&mut highs.basis_);
            }
            // Nothing else of the kernel's state is reused after a failure
            self.version = -1;
            return false;
        }

        let optimal = status == kOpt;
        let infeasible = status == kInfeas;
        let solution = &mut highs.solution_;
        solution.value_valid = true;
        solution.dual_valid = !infeasible;
        solution.col_value.resize(n, 0.0);
        solution.col_dual.resize(n, 0.0);
        solution.row_value.resize(m, 0.0);
        solution.row_dual.resize(m, 0.0);
        if status == kIter {
            // Nothing is certified, and only the basis is of use to the caller
            solution.value_valid = false;
            solution.dual_valid = false;
            self.bound = -kHighsInf;
        } else if !infeasible {
            let ox = self.K.ox.raw();
            solution.col_value.copy_from_slice(&ox[..n]);
            solution.row_value.copy_from_slice(if optimal { &self.row_activity_[..m] } else { &ox[n..n + m] });
            solution.row_dual.copy_from_slice(&self.y_);
            std::mem::swap(&mut solution.col_dual, &mut self.d_);
            for (dual, &claim) in solution.col_dual.iter_mut().zip(&self.claim_) {
                if claim == HighsBasisStatus::kBasic {
                    *dual = 0.0;
                }
            }
        }
        self.set_claimed_basis(&mut highs.basis_);
        set_flags(&highs.basis_, &mut self.now_);
        self.live = !taken;
        if optimal && !branching {
            self.K.snapshot(&self.now_);
        }

        let info = &mut highs.info_;
        info.valid = true;
        info.simplex_iteration_count = (self.K.its - iteration0) as HighsInt;
        info.ipm_iteration_count = 0;
        info.crossover_iteration_count = 0;
        info.pdlp_iteration_count = 0;
        info.qp_iteration_count = 0;
        info.basis_validity = kBasisValidityValid;
        info.primal_solution_status = if optimal { kSolutionStatusFeasible } else { kSolutionStatusInfeasible };
        info.dual_solution_status =
            if optimal || status == kCut { kSolutionStatusFeasible } else { kSolutionStatusNone };
        info.objective_function_value = if optimal { self.objective_ } else { self.bound };
        info.max_primal_infeasibility = if optimal { self.max_primal_infeasibility_ } else { kHighsInf };
        info.sum_primal_infeasibilities = info.max_primal_infeasibility;
        info.num_primal_infeasibilities =
            (info.max_primal_infeasibility > highs.options_.primal_feasibility_tolerance) as HighsInt;
        info.max_dual_infeasibility = if optimal { self.max_dual_infeasibility_ } else { 0.0 };
        info.sum_dual_infeasibilities = info.max_dual_infeasibility;
        info.num_dual_infeasibilities =
            (info.max_dual_infeasibility > highs.options_.dual_feasibility_tolerance) as HighsInt;
        highs.model_status_ = if optimal {
            HighsModelStatus::kOptimal
        } else if infeasible {
            HighsModelStatus::kInfeasible
        } else if status == kCut {
            HighsModelStatus::kObjectiveBound
        } else {
            HighsModelStatus::kIterationLimit
        };
        true
    }
}
