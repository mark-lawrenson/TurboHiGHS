//! The tests of `check/TestMipSolver.cpp` that look inside an LP relaxation, under the
//! names they have there. With `kernel` false HiGHS solves every LP.
use super::*;
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::HighsVarType;
use crate::lp_data::h_struct::{HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_lp_dual_proof::DualProofTargets;
use crate::mip::highs_lp_proof::{prove_lp, HighsLpProofColumns};
use crate::mip::highs_lp_warm_install::{StoredBasis, WarmStart};
use crate::mip::highs_mip_solver::{new_pseudocost, HighsMipSolver};
use crate::mip::highs_mip_solver_data::{search_inputs, HighsMipSolverData};
use crate::mip::highs_mip_worker::{HighsMipWorker, ParallelSearch};
use crate::presolve::highs_symmetry::HighsOrbitopeMatrix;
use crate::util::highs_c_double::HighsCDouble;
use HighsVarType::{kContinuous, kInteger};

const kLower: HighsBasisStatus = HighsBasisStatus::kLower;
const kUpper: HighsBasisStatus = HighsBasisStatus::kUpper;
const kBasic: HighsBasisStatus = HighsBasisStatus::kBasic;
const kZero: HighsBasisStatus = HighsBasisStatus::kZero;

/// A colwise LP. The lists are those of the C++ tests
#[allow(clippy::too_many_arguments)]
fn model(
    cost: Vec<f64>, col_lower: Vec<f64>, col_upper: Vec<f64>, row_lower: Vec<f64>, row_upper: Vec<f64>,
    start: Vec<HighsInt>, index: Vec<HighsInt>, value: Vec<f64>, integrality: Vec<HighsVarType>,
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = cost.len() as HighsInt;
    lp.num_row_ = row_lower.len() as HighsInt;
    lp.col_cost_ = cost;
    lp.col_lower_ = col_lower;
    lp.col_upper_ = col_upper;
    lp.row_lower_ = row_lower;
    lp.row_upper_ = row_upper;
    lp.a_matrix_.start_ = start;
    lp.a_matrix_.index_ = index;
    lp.a_matrix_.value_ = value;
    lp.integrality_ = integrality;
    lp.set_matrix_dimensions();
    lp
}

/// Sets the data up as far as an LP relaxation needs it, and loads the LP
fn with_relaxation(lp: &HighsLp, kernel: bool, test: impl FnOnce(&HighsMipSolver, &mut HighsMipSolverData)) {
    crate::parallel::highs_parallel::initialize_scheduler(1);
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", false);
    let mut callback = HighsCallback::new(&mut highs);
    let mut ms = HighsMipSolver::new(&mut callback, highs.get_options(), lp, &HighsSolution::default(), false, 0);
    ms.set_profiling(HighsProfiling::default().for_worker(false));
    let mut data = HighsMipSolverData::new(&ms);
    let d = &mut *data;
    d.progress.feastol = 1e-6;
    d.progress.epsilon = 1e-9;
    d.progress.post_solve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    d.rowintegral = vec![0; lp.num_row_ as usize];
    d.setup_propagation_rows(lp);
    // As in setupDomainPropagation, the new domain doesn't know the pools
    *d.domains[0] = *HighsDomain::new(&ms);
    d.domains[0].setup_propagation(
        &ms, &d.ar_start_, &d.ar_index_, &d.ar_value_, &d.row_side_magnitude, &d.row_coef_error, None,
    );
    // Locks that keep the fractional point of the root LP from being rounded
    d.uplocks = vec![1; lp.num_col_ as usize];
    d.downlocks = vec![1; lp.num_col_ as usize];
    let integral = |&col: &HighsInt| lp.integrality_[col as usize] != kContinuous;
    (d.integral_cols, d.continuous_cols) = (0..lp.num_col_).partition(integral);
    d.pseudocosts[0] = new_pseudocost(&ms, &d.progress.post_solve_stack);
    d.nodequeue.set_num_col(lp.num_col_);
    d.lps[0].use_node_lp_kernel = kernel;
    let inputs = search_inputs!(d, false);
    d.lps[0].load_model(MipView::Serial(&ms, &inputs), &d.domains[0]).unwrap();
    d.lps[0].lpsolver.set_option_value("presolve", "off");
    test(&ms, d);
}

fn resolve(ms: &HighsMipSolver, d: &mut HighsMipSolverData, mut local: Option<&mut HighsDomain>) -> Status {
    loop {
        let inputs = search_inputs!(d, false);
        let view = MipView::Serial(ms, &inputs);
        let domain = LpDomain::Local { changes: local.as_deref_mut(), global: &d.domains[0] };
        let result = d.lps[0].resolve_lp(view, &d.cutpools[0], domain, kHighsInf);
        assert!(result.candidate.is_none());
        let (status, proof) = (result.status, result.proof().map(|(inds, vals, rhs)| (inds.to_vec(), vals.to_vec(), rhs)));
        if let Some((inds, vals, rhs)) = proof {
            let (global, mut cliques) = d.global_and_cliques();
            cliques.extract(global, &inds, &vals, rhs);
        }
        if !d.lps[0].is_unsettled() {
            return status;
        }
    }
}

/// The node with the given columns fixed at 1
fn node(d: &HighsMipSolverData, bounds: &[(HighsInt, HighsBoundType, f64)]) -> Box<HighsDomain> {
    let mut local = HighsDomain::clone_boxed(&d.domains[0], None);
    for &(col, kind, value) in bounds {
        local.change_bound(d.propagation(), HighsDomainChange::new(value, col, kind), Reason::branching());
    }
    local
}

fn degenerate_duals(ms: &HighsMipSolver, d: &mut HighsMipSolverData, threshold: f64, local: &mut HighsDomain, proof: bool) {
    let global = HighsDomain::clone_boxed(&d.domains[0], None);
    let mut master = std::mem::replace(&mut d.domains[0], global);
    let inputs = search_inputs!(d, false);
    let view = MipView::Serial(ms, &inputs);
    if proof {
        let targets = DualProofTargets {
            local, global: &mut master, conflicts: &mut d.conflictpools[0], pseudocost: &mut d.pseudocosts[0],
        };
        d.lps[0].compute_basic_degenerate_duals(view, &d.cutpools[0], threshold, targets);
    } else {
        d.lps[0].compute_basic_degenerate_duals_only(view, &d.cutpools[0], threshold, &master);
    }
    d.domains[0] = master;
}

/// The changes of the only conflict in the pool
fn only_conflict(d: &HighsMipSolverData) -> Vec<HighsDomainChange> {
    let pool = &d.conflictpools[0];
    assert_eq!(pool.get_num_conflicts(), 1);
    let (from, to) = pool.get_conflict_ranges()[0];
    pool.get_conflict_entry_vector()[from as usize..to as usize].to_vec()
}

#[test]
fn dual_proof_dropped_terms() {
    // In the proof of a node LP the coefficient of the column y in [0, 900] cancels to
    // -9.1e-13. Its term is at least -8.2e-10, which is small, but the other coefficients
    // of the proof are 4.9e-4. So a proof that drops the term and keeps its right-hand side
    // is off by 1.7e-6 of them. In both models the points with y = 900 and one of b and d
    // at 1 are feasible, without slack in the proof
    let tiny = 2f64.powi(-40);
    let small = 2f64.powi(-11);
    let top = 900.0;
    let limit = 1000.0 + (small - top * tiny);
    // Columns y, b, d and w
    let model = |cost, row_lower, row_upper, start, index, value| {
        let upper = vec![top, 1.0, 1.0, 2000.0];
        let types = vec![kInteger, kInteger, kInteger, kContinuous];
        model(cost, vec![0.0; 4], upper, row_lower, row_upper, start, index, value, types)
    };
    // y + w + small (b + d) <= 1900 + small and (1 + tiny) y + w >= 1900 + 900 tiny. With
    // w eliminated that is b + d <= 1
    let infeasible = model(
        vec![0.0, 0.0, 0.0, 1.0], vec![-kHighsInf, top + 1000.0 + top * tiny],
        vec![top + 1000.0 + small, kHighsInf], vec![0, 2, 3, 4, 6], vec![0, 1, 0, 0, 0, 1],
        vec![1.0, 1.0 + tiny, small, small, 1.0, 1.0],
    );
    // min y + w + small (b + d) for (1 + tiny) y + w >= 1000. With y at 900 and b + d at 1
    // the objective is the limit
    let bounded = model(
        vec![1.0, small, small, 1.0], vec![1000.0], vec![kHighsInf], vec![0, 1, 1, 1, 2], vec![0, 0],
        vec![1.0 + tiny, 1.0],
    );
    for kernel in [false, true] {
        for lp in [&infeasible, &bounded] {
            with_relaxation(lp, kernel, |ms, d| {
                assert_eq!(resolve(ms, d, None), Status::kOptimal);
                let (mut inds, mut vals, mut rhs) = (vec![], vec![], 0.0);
                if lp.num_row_ == 2 {
                    // The node b = d = 1
                    let at_one = [(1, HighsBoundType::kLower, 1.0), (2, HighsBoundType::kLower, 1.0)];
                    let mut local = node(d, &at_one);
                    assert_eq!(resolve(ms, d, Some(&mut local)), Status::kInfeasible);
                    assert!(d.lps[0].compute_dual_inf_proof(&d.domains[0], &mut inds, &mut vals, &mut rhs));
                } else {
                    let inputs = search_inputs!(d, false);
                    let view = MipView::Serial(ms, &inputs);
                    assert!(d.lps[0].compute_dual_proof(
                        view, &d.cutpools[0], &d.domains[0], limit, &mut inds, &mut vals, &mut rhs
                    ));
                }
                // The proof is small (b + d) <= small, or a multiple of it
                assert_eq!(inds, [1, 2]);
                assert_eq!(vals[0], vals[1]);
                assert!(vals[0] > 0.0);
                assert!(rhs >= vals[0] * (1.0 - 1e-9) && rhs <= vals[0] * (1.0 + 1e-9));
            });
        }
    }
}

#[test]
fn degenerate_dual_proof_dropped_terms() {
    // The row is x + b + (1 - kSum) d - kTiny (y_1 + ... + y_n) <= 2 - kSum, times kScale.
    // The term of each y in [0, 900] is at least -8.2e-10 in the row of the tableau for x,
    // and all of them together are at least -kSum = -1.34e-5. That is more than the 1e-5
    // that the analysis of a conflict leaves for rounding. So a proof that drops the terms
    // and keeps its right-hand side says that x is 0 where b is 1. But the point with x and
    // b at 1, d at 0 and each y at 900 is feasible, without slack in the row
    const kNumY: usize = 1 << 14;
    let (tiny, scale, top) = (2f64.powi(-40), 2f64.powi(14), 900.0);
    let sum = kNumY as f64 * (tiny * top);
    // Columns x, b, d and then the y
    let n = 3 + kNumY;
    let mut lp = model(
        vec![1e-3; n], vec![0.0; n], vec![top; n], vec![-kHighsInf], vec![scale * (2.0 - sum)],
        (0..=n as HighsInt).collect(), vec![0; n], vec![-scale * tiny; n], vec![kContinuous; n],
    );
    lp.col_cost_[0] = -1.0;
    lp.integrality_[..3].fill(kInteger);
    // The root LP has x basic, and so has the LP of the node
    lp.col_upper_[..3].copy_from_slice(&[2.0, 1.0, 1.0]);
    lp.a_matrix_.value_[..3].copy_from_slice(&[scale, scale, scale * (1.0 - sum)]);
    for kernel in [false, true] {
        with_relaxation(&lp, kernel, |ms, d| {
            assert_eq!(resolve(ms, d, None), Status::kOptimal);
            // At the node b = d = 1 the LP has x at 0
            let mut local = node(d, &[(1, HighsBoundType::kLower, 1.0), (2, HighsBoundType::kLower, 1.0)]);
            assert_eq!(resolve(ms, d, Some(&mut local)), Status::kOptimal);
            assert_eq!(d.lps[0].has_node_lp_inverse(), kernel);
            assert_eq!(d.conflictpools[0].get_num_conflicts(), 0);
            degenerate_duals(ms, d, kHighsInf, &mut local, true);
            // x = 1 needs b = 0 or d = 0. So the conflict names all three columns
            let conflict = only_conflict(d);
            assert!(conflict.iter().all(|c| c.boundtype == HighsBoundType::kLower && c.boundval == 1.0));
            let mut cols: Vec<_> = conflict.iter().map(|c| c.column).collect();
            cols.sort();
            assert_eq!(cols, [0, 1, 2]);
        });
    }
}

#[test]
fn degenerate_dual_proof_rounding_error() {
    // The rows are x + b + d + z <= Z + 2 and q z = q Z. The row of the tableau for x is
    // x + b + d <= 2, and its side is the difference of two terms of 2e12. Products in
    // doubles took 2.4e-4 off the 2 for q = 75. For q = 0.001 the side of the second row is
    // rounded, and its multiplier of 1000 magnifies that to 7.7e-5. Both are more than the
    // 1e-5 that the analysis of a conflict leaves for rounding. So the conflict had x and
    // only one of b and d, and removed the point with these two at 1, the other at 0 and z
    // at Z, which satisfies the rows exactly
    for (q, z, qz) in [(75.0, 2e12, 1.5e14), (0.001, 2000000000051.0, 2000000000.051)] {
        // Columns x, b, d and z. The root LP has x basic at 2, and so has the LP of the
        // node at 0
        let lp = model(
            vec![-1.0, 1e-3, 1e-3, 0.0], vec![0.0; 4], vec![3.0, 1.0, 1.0, z + 1.0], vec![-kHighsInf, qz],
            vec![z + 2.0, qz], vec![0, 1, 2, 3, 5], vec![0, 0, 0, 0, 1], vec![1.0, 1.0, 1.0, 1.0, q],
            vec![kInteger; 4],
        );
        with_relaxation(&lp, true, |ms, d| {
            assert_eq!(resolve(ms, d, None), Status::kOptimal);
            let mut local = node(d, &[(1, HighsBoundType::kLower, 1.0), (2, HighsBoundType::kLower, 1.0)]);
            assert_eq!(resolve(ms, d, Some(&mut local)), Status::kOptimal);
            degenerate_duals(ms, d, kHighsInf, &mut local, true);
            // The conflict names x, b and d
            let mut cols: Vec<_> = only_conflict(d).iter().map(|c| c.column).collect();
            cols.sort();
            assert_eq!(cols, [0, 1, 2]);
        });
    }
}

/// The degenerate dual of b, which is basic at 0, in the LP
///   min b_cost b + 1000 z, 3 w = w_side, lower <= w_coef w + coef (b - z) <= upper
/// with b and z in {0, 1} and w free
fn degenerate_dual_of_b(b_cost: f64, w_side: f64, w_coef: f64, coef: f64, lower: f64, upper: f64, kernel: bool) -> f64 {
    // Columns b, z and w
    let (mut start, mut index, mut value) = (vec![0, 1, 2, 3], vec![1, 1, 0], vec![coef, -coef, 3.0]);
    if w_coef != 0.0 {
        start[3] = 4;
        index.push(1);
        value.push(w_coef);
    }
    let lp = model(
        vec![b_cost, 1000.0, 0.0], vec![0.0, 0.0, -kHighsInf], vec![1.0, 1.0, kHighsInf], vec![w_side, lower],
        vec![w_side, upper], start, index, value, vec![kInteger, kInteger, kContinuous],
    );
    let mut dual = 0.0;
    with_relaxation(&lp, kernel, |ms, d| {
        let basis = HighsBasis {
            valid: true,
            col_status: vec![kBasic, kLower, kBasic],
            row_status: vec![kLower, if lower == -kHighsInf { kUpper } else { kLower }],
            ..Default::default()
        };
        assert_eq!(d.lps[0].lpsolver.set_basis(&basis, ""), HighsStatus::kOk);
        assert_eq!(resolve(ms, d, None), Status::kOptimal);
        let mut local = node(d, &[]);
        assert_eq!(resolve(ms, d, Some(&mut local)), Status::kOptimal);
        assert_eq!(d.lps[0].has_node_lp_inverse(), kernel);
        assert_eq!(d.lps[0].lpsolver.get_basis().col_status[0], kBasic);
        assert_eq!(d.lps[0].get_solution().col_value[0], 0.0);
        degenerate_duals(ms, d, 1e-6, &mut local, false);
        dual = d.lps[0].get_solution().col_dual[0];
    });
    dual
}

#[test]
fn degenerate_dual_columns_miss_row() {
    // The rows are 3 w = 3 W - 1 and w + (b - z) / 4 <= W. The w that solves the first is a
    // third below W, and W as a double. So the LP has b at 0 without slack in the second
    // row, and b = 1 seems to need z = 1. It got a dual of 999. But b = 1 with z = 0
    // satisfies the rows exactly, and costs -1. The node LP kernel leaves an LP with sides
    // of this size to HiGHS
    let w = 4503599627370497.0;
    assert_eq!(degenerate_dual_of_b(-1.0, 13510798882111490.0, 1.0, 0.25, -kHighsInf, w, false), 0.0);
    // Here the columns meet both rows. But a side as large as W can be the double nearest
    // to a number that leaves room for b, so there is no dual either
    assert_eq!(degenerate_dual_of_b(-1.0, 3.0 * (w - 1.0), 1.0, 0.25, -kHighsInf, w - 1.0, false), 0.0);
    // A smaller side leaves none
    let dual = degenerate_dual_of_b(-1.0, 3000.0, 1.0, 0.25, -kHighsInf, 1000.0, false);
    assert!((dual - 999.0).abs() < 1e-6);
}

#[test]
fn degenerate_dual_close_sides() {
    // The row is 0 <= 1e-7 (b - z) <= 1e-7. Its sides are closer than the feasibility
    // tolerance, and it was taken for an equation. So b got a dual of 1001, for b = z = 1.
    // But b = 1 with z = 0 satisfies the row exactly, and costs 1
    for kernel in [false, true] {
        assert_eq!(degenerate_dual_of_b(1.0, 0.0, 0.0, 1e-7, 0.0, 1e-7, kernel), 0.0);
        let dual = degenerate_dual_of_b(1.0, 0.0, 0.0, 1e-7, 0.0, 0.0, kernel);
        assert!((dual - 1001.0).abs() < 1e-6);
    }
}

#[test]
fn node_lp_kernel_ray_units() {
    // -8 x0 + 86.9 x1 <= 38779238752.1 and x1 >= 446251309, with integers -2 <= x0 <= 0 and
    // x1 >= 0. The point (0, 446251309) has no slack in the first row, and as doubles the
    // row misses it by 4.1e-6. So the LP is infeasible for x0 <= -1, and the proof is
    // x0 >= 5.1e-7, which is within the tolerance of the bound x0 <= 0. The third row is
    // never active, but makes the node LP kernel scale the column of x0. Its proof used to
    // be 64 times this one, which the bound x0 <= 0 seemed to violate: the conflict had no
    // reason, and that closed the whole search
    let side = 38779238752.1;
    let least = 446251309.0;
    let miss = (HighsCDouble::from(86.9) * least - HighsCDouble::from(side)).to_f64() / 8.0;
    assert!(miss > 5e-7 && miss < 6e-7);
    let lp = model(
        vec![2.0, 4.0], vec![-2.0, 0.0], vec![0.0, kHighsInf], vec![-kHighsInf, least, -kHighsInf],
        vec![side, kHighsInf, 2e8], vec![0, 2, 5], vec![0, 2, 0, 1, 2], vec![-8.0, -800.0, 86.9, 1.0, 0.3],
        vec![kInteger; 2],
    );
    for kernel in [false, true] {
        with_relaxation(&lp, kernel, |ms, d| {
            assert_eq!(resolve(ms, d, None), Status::kOptimal);
            // The node, whose LP is solved from the basis of the root LP
            let mut local = node(d, &[(0, HighsBoundType::kUpper, -1.0)]);
            assert_eq!(resolve(ms, d, Some(&mut local)), Status::kInfeasible);
            // The proof is -x0 <= -miss, with room for the rounding error of the side
            let (mut inds, mut vals, mut rhs) = (vec![], vec![], 0.0);
            assert!(d.lps[0].compute_dual_inf_proof(&d.domains[0], &mut inds, &mut vals, &mut rhs));
            assert_eq!(inds, [0]);
            assert_eq!(vals, [-1.0]);
            assert!(rhs >= -miss && rhs < -miss + 2e-15 * side / 8.0);
            // The only reason for the conflict is x0 <= -1. A conflict without a reason
            // closes the whole search
            let mut global = HighsDomain::clone_boxed(&d.domains[0], None);
            let inputs = search_inputs!(d, false);
            local.conflict_analysis_proof(
                inputs.conflict_inputs(), &inds, &vals, rhs, &mut d.conflictpools[0], &mut global,
                &mut d.pseudocosts[0],
            );
            let conflict = only_conflict(d);
            assert_eq!(conflict.len(), 1);
            assert_eq!((conflict[0].column, conflict[0].boundtype, conflict[0].boundval), (0, HighsBoundType::kUpper, -1.0));
        });
    }
}

/// Not in C++: there a proof tightens the global domain at once
#[test]
fn proof_tightens_the_domain_before_it_is_checked() {
    // x + y + 5 z - v >= 2 + 1e-5 with x and y binary, 0 <= z <= 10 and 0 <= v <= 1e11.
    // The LP at z = 0 and v <= 5 is infeasible by 1e-5. With v up to 1e11 in the MIP the
    // rounding error of the row is 2.5e-5, and the ray proves nothing. But the proof is a
    // row of the MIP and gives v <= 50, and with that the error is far below the margin.
    // No other LP before it, because the errors are kept while the LP has the same rows
    let lp = model(
        vec![1.0; 4], vec![0.0; 4], vec![1.0, 1.0, 10.0, 1e11], vec![2.0 + 1e-5], vec![kHighsInf],
        vec![0, 1, 2, 3, 4], vec![0; 4], vec![1.0, 1.0, 5.0, -1.0], vec![kInteger; 4],
    );
    with_relaxation(&lp, false, |ms, d| {
        let mut local = node(d, &[(2, HighsBoundType::kUpper, 0.0), (3, HighsBoundType::kUpper, 5.0)]);
        assert_eq!(resolve(ms, d, Some(&mut local)), Status::kInfeasible);
        assert_eq!(d.domains[0].col_upper_, [1.0, 1.0, 10.0, 50.0]);
    });
}

#[test]
fn mip_orbitope_rounding() {
    // An orbitope can move the branching column of a fractional column to another column
    // of its row. Rounding the LP solution took the moved column, so the fractional one
    // kept its value in the point that was offered
    // objective: min -x0 - x1, binary
    // row: 2 x0 + 2 x1 <= 1
    let lp = model(
        vec![-1.0; 2], vec![0.0; 2], vec![1.0; 2], vec![-kHighsInf], vec![1.0], vec![0, 1, 2], vec![0, 0],
        vec![2.0; 2], vec![kInteger; 2],
    );
    // The LP solution has one column at 1/2. In one of the two orders of the orbitope the
    // other column comes first
    for first in 0..2 {
        with_relaxation(&lp, true, |ms, d| {
            d.uplocks = vec![1, 1];
            d.downlocks = vec![0, 0];
            let mut orbitope = HighsOrbitopeMatrix {
                row_length: 2,
                num_rows: 1,
                num_set_packing_rows: 1,
                column_to_row: Default::default(),
                row_is_set_packing: vec![HighsOrbitopeMatrix::kRowPacking],
                matrix: vec![first, 1 - first],
            };
            for i in 0..2 {
                orbitope.column_to_row.insert(i, 0);
                d.symmetries.column_to_orbitope.insert(i, 0);
            }
            d.symmetries.orbitopes.push(orbitope);
            // a worker in a parallel round
            let search = ParallelSearch {
                inputs: search_inputs!(d, true), domain: &d.domains[0], cuts: &d.cutpools[0],
                conflicts: &d.conflictpools[0], options: ms.options(), model: ms.model(), original: ms.orig_model(),
                timer: &ms.timer_, submip: false, submip_level: 0, worker_count: 2, terminator: &ms.terminator_,
                termination_status: &ms.termination_status_,
            };
            let profile = std::cell::RefCell::new(HighsProfiling::default().for_worker(false));
            let domain = LpDomain::Local { changes: None, global: &d.domains[0] };
            let result = d.lps[0].resolve_lp(MipView::Parallel(&search, &profile), &d.cutpools[0], domain, kHighsInf);
            assert_eq!(result.status, Status::kOptimal);
            let (point, objective, _) = result.candidate.clone().unwrap();
            drop(result);
            // branching is on the first column of the orbitope
            let fractional = d.lps[0].get_fractional_integers();
            assert_eq!(fractional.len(), 1);
            assert_eq!(fractional[0].0, first);
            assert_eq!(point, [0.0, 0.0]);
            assert_eq!(objective, 0.0);
        });
    }
}

#[test]
fn mip_warm_install() {
    // max x + y with x + y <= 2 as the model row; the cut x + y <= 1 lives in the pools of
    // the workers
    let lp = model(
        vec![-1.0; 2], vec![0.0; 2], vec![1.0; 2], vec![-kHighsInf], vec![2.0], vec![0, 1, 2], vec![0, 0],
        vec![1.0; 2], vec![kInteger; 2],
    );
    let violating = [1.0, 1.0];
    let satisfying = [0.0, 0.0];
    let run = |test: &dyn Fn(&HighsMipSolver, &mut HighsMipSolverData, &mut HighsLpRelaxation, &mut HighsCutPool, HighsInt)| {
        with_relaxation(&lp, true, |ms, d| {
            assert!(ms.options().mip_warm_install);
            // Two workers, each with its own LP and cut pool, as in a parallel search
            for i in 1..3 {
                let copy = Box::new(HighsLpRelaxation::clone_from_other(&d.lps[0]).unwrap());
                d.lps.push(copy);
                d.cutpools.push(Box::new(HighsCutPool::new(2, ms.options().mip_pool_age_limit, 10000, i)));
            }
            let mut worker_lp = d.lps.remove(1);
            let mut pool = d.cutpools.remove(1);
            // The first worker finds the cut, from a conflict, and adds it to its LP
            let cut = pool.insert_cut(
                &lp, &d.debug_solution, Some(&d.cutpools[0]), &mut [0, 1], &mut [1.0, 1.0], 1.0, false, true, true,
            );
            assert!(cut >= 0);
            separate(ms, d, &mut worker_lp, &mut pool, &violating, false);
            assert_eq!(worker_lp.num_rows(), 2);
            test(ms, d, &mut worker_lp, &mut pool, cut);
        });
    };
    /// The worker chooses among the cuts that the shared pool offers
    fn separate(ms: &HighsMipSolver, d: &HighsMipSolverData, lp: &mut HighsLpRelaxation, pool: &mut HighsCutPool, point: &[f64], shared: bool) {
        let mut cutset = HighsCutSet::default();
        let mut candidates = Vec::new();
        if shared {
            d.cutpools[0].find_candidates(point, &d.domains[0], 1e-6, lp, &mut candidates);
        }
        pool.separate(point, &d.domains[0], &mut cutset, 1e-6, Some(&d.cutpools[0]), &mut candidates);
        if cutset.num_cuts() > 0 {
            parallel(ms, d, |view| lp.add_cuts(view.into(), pool, &mut cutset));
        }
    }
    fn parallel<R>(ms: &HighsMipSolver, d: &HighsMipSolverData, run: impl FnOnce(MipView<'_>) -> R) -> R {
        let search = ParallelSearch {
            inputs: search_inputs!(d, true), domain: &d.domains[0], cuts: &d.cutpools[0],
            conflicts: &d.conflictpools[0], options: ms.options(), model: ms.model(), original: ms.orig_model(),
            timer: &ms.timer_, submip: false, submip_level: 0, worker_count: 2, terminator: &ms.terminator_,
            termination_status: &ms.termination_status_,
        };
        run(MipView::Parallel(&search, &std::cell::RefCell::new(HighsProfiling::default().for_worker(false))))
    }
    fn stored_basis(lp: &mut HighsLpRelaxation, row_status: Vec<HighsBasisStatus>) -> Arc<StoredBasis> {
        let basis = HighsBasis { valid: true, alien: false, col_status: vec![kBasic, kLower], row_status, ..Default::default() };
        assert_eq!(lp.lpsolver.set_basis(&basis, ""), HighsStatus::kOk);
        lp.store_basis();
        lp.get_stored_basis().unwrap()
    }
    /// Only outside a parallel round does the pool age a cut that has left the LP
    fn remove_cuts(ms: &HighsMipSolver, d: &HighsMipSolverData, lp: &mut HighsLpRelaxation, pool: &mut HighsCutPool, in_round: bool) {
        let global = in_round.then_some(&*d.cutpools[0]);
        parallel(ms, d, |view| lp.remove_cuts(view, LpCutPools { local: pool, global }));
    }
    fn install(ms: &HighsMipSolver, d: &HighsMipSolverData, lp: &mut HighsLpRelaxation, pool: &mut HighsCutPool, basis: &StoredBasis) {
        let start = parallel(ms, d, |view| lp.warm_install(view, pool, &d.domains[0], Some(basis)));
        assert_eq!(start, WarmStart::kFull);
    }

    // a cut stays in the worker's pool while its LP holds it
    run(&|ms, d, lp, pool, cut| {
        let id = pool.get_cut_id(cut);
        let parent = stored_basis(lp, vec![kBasic, kUpper]);
        remove_cuts(ms, d, lp, pool, false);
        assert_eq!(lp.num_rows(), 1);
        install(ms, d, lp, pool, &parent);
        assert_eq!(lp.num_rows(), 2);
        // Points that satisfy the cut age it out of the pool, unless it is in an LP
        for _ in 0..=ms.options().mip_pool_age_limit {
            separate(ms, d, lp, pool, &satisfying, false);
        }
        assert!(pool.holds_cut(cut, id));
    });

    // a cut and its global copy in one LP keep the parent basis
    run(&|ms, d, lp, pool, _| {
        pool.sync_cut_pool(ms.model(), &d.debug_solution, &mut d.cutpools[0], |_, _, _| {});
        assert!(d.cutpools[0].cut_is_conflict(0));
        separate(ms, d, lp, pool, &violating, true);
        assert_eq!(lp.num_rows(), 3);
        // The worker's cut is basic and its global copy is tight
        let parent = stored_basis(lp, vec![kBasic, kBasic, kUpper]);
        let (mut other_lp, mut other_pool) = (d.lps.remove(1), d.cutpools.remove(1));
        install(ms, d, &mut other_lp, &mut other_pool, &parent);
        let installed = other_lp.lpsolver.get_basis();
        assert!(installed.valid);
        assert_eq!(installed.col_status, [kBasic, kLower]);
        assert_eq!(installed.row_status, [kBasic, kUpper]);
    });

    // an open node keeps its cut when the pool gives the slot away
    run(&|ms, d, lp, pool, cut| {
        let lose_cut = |lp: &mut HighsLpRelaxation, pool: &mut HighsCutPool, point: &[f64]| {
            remove_cuts(ms, d, lp, pool, false);
            for _ in 0..=ms.options().mip_pool_age_limit {
                separate(ms, d, lp, pool, point, false);
            }
            assert!(!pool.holds_cut(cut, pool.get_cut_id(cut)));
        };
        let carry = |lp: &mut HighsLpRelaxation, pool: &HighsCutPool| {
            let basis = stored_basis(lp, vec![kBasic, kUpper]);
            parallel(ms, d, |view| lp.carry_rows(view.into(), pool, Some(&basis))).unwrap()
        };
        let first = carry(lp, pool);
        lose_cut(lp, pool, &satisfying);

        // -x - y <= -1 takes the slot
        let other = pool.insert_cut(
            ms.model(), &d.debug_solution, Some(&d.cutpools[0]), &mut [0, 1], &mut [-1.0, -1.0], -1.0, false, true, false,
        );
        assert_eq!(other, cut);
        separate(ms, d, lp, pool, &satisfying, false);
        assert_eq!(lp.num_rows(), 2);
        let second = carry(lp, pool);
        lose_cut(lp, pool, &violating);

        let mut other_lp = HighsLpRelaxation::clone_from_other(&d.lps[1]).unwrap();
        let mut other_pool = HighsCutPool::new(2, ms.options().mip_pool_age_limit, 10000, 2);
        for (basis, sign, slot) in [(&first, 1.0, 0), (&second, -1.0, 1)] {
            remove_cuts(ms, d, &mut other_lp, &mut other_pool, true);
            install(ms, d, &mut other_lp, &mut other_pool, basis);
            assert_eq!(other_lp.num_rows(), 2);
            parallel(ms, d, |view| {
                assert_eq!(other_lp.get_row(view.into(), &other_pool, 1).1, [sign, sign]);
                assert_eq!(other_lp.row_upper(view.into(), 1), sign);
            });
            // Only the first of the two cuts came from a conflict
            assert_eq!(other_pool.cut_is_conflict(slot), sign > 0.0);
        }
    });
}

#[test]
fn mip_lp_repaired_multipliers() {
    // Free columns v, w1 and w2 with w1 = v and w2 = w1, so that v moves both of them. The
    // basis has v at zero
    const kFree: f64 = kHighsInf;
    let prove = |lp: &HighsLp, basis: &(Vec<HighsBasisStatus>, Vec<HighsBasisStatus>), max_loss: f64, time_limit: f64| {
        let basis = HighsBasis {
            valid: true, alien: false, useful: true, col_status: basis.0.clone(), row_status: basis.1.clone(),
            ..Default::default()
        };
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", false);
        highs.set_option_value("presolve", "off");
        assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(highs.set_basis(&basis, ""), HighsStatus::kOk);
        assert_eq!(highs.run(), HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(highs.get_info().simplex_iteration_count, 0);
        let (mut lower, mut upper) = (lp.col_lower_.clone(), lp.col_upper_.clone());
        let zeros = vec![0.0; lp.num_col_ as usize];
        let bound = |highs: &Highs, y: &[f64], lower: &[f64], upper: &[f64], rest: Vec<f64>, row_values: &[f64]| {
            let columns = HighsLpProofColumns { lower, upper, lower_move: &zeros, upper_move: &zeros, size: &zeros };
            let row_move = vec![0.0; lp.num_row_ as usize];
            prove_lp::<HighsCDouble>(highs.get_lp(), y.to_vec(), Some(&lp.col_cost_), &row_move, &columns, rest, row_values).bound
        };
        let mut multipliers = highs.get_solution().row_dual.clone();
        assert_eq!(bound(&highs, &multipliers, &lower, &upper, vec![], &[]), -kHighsInf);
        // The clock of this MIP stands at zero
        highs.set_option_value("time_limit", time_limit);
        let options = highs.get_options().clone();
        let mut callback = HighsCallback::new(&mut highs);
        let mut mip = lp.clone();
        mip.integrality_ = vec![kContinuous; lp.num_col_ as usize];
        let ms = HighsMipSolver::new(&mut callback, &options, &mip, &HighsSolution::default(), false, 0);
        let d = HighsMipSolverData::new(&ms);
        let inputs = search_inputs!(d, false);
        let mut row_values = Vec::new();
        let rest = HighsLpRelaxation::repair_multipliers(
            MipView::Serial(&ms, &inputs), &mut highs, &mut lower, &mut upper, max_loss, false, &mut multipliers,
            &mut row_values, &[],
        );
        bound(&highs, &multipliers, &lower, &upper, rest, &row_values)
    };
    let losses = [0.0, f64::MAX];
    let mut basis = (vec![kLower, kZero, kBasic, kBasic], vec![kLower, kLower, kBasic]);
    let mut lp = model(
        vec![1.0, -0.3, 1000000.1, -999999.8], vec![1.0, -kFree, -kFree, -kFree], vec![1e9, kFree, kFree, kFree],
        vec![0.0, 0.0, -kHighsInf], vec![0.0, 0.0, kHighsInf], vec![0, 1, 3, 5, 6], vec![2, 0, 2, 0, 1, 1],
        vec![1.0, -1.0, 1.0, 1.0, -1.0, 1.0], vec![],
    );
    // Nothing stops v, and the costs of v, w1 and w2 add up to zero but for their rounding
    // to doubles. So the first column alone decides
    for loss in losses {
        assert!((prove(&lp, &basis, loss, kHighsInf) - 1.0).abs() < 1e-9);
    }
    // A large LP can need many repairs, and none is made after the time limit
    for loss in losses {
        assert_eq!(prove(&lp, &basis, loss, 0.0), -kHighsInf);
    }
    // The same costs with a difference that is no rounding error
    lp.col_cost_[1] = -0.3 + 5e-8;
    for loss in losses {
        assert_eq!(prove(&lp, &basis, loss, kHighsInf), -kHighsInf);
    }

    // Now k, the first column, has a cost of -1e-8, which is within the dual tolerance, and
    // -1 <= k + v <= 1000 stops v. Together they move as far as k = 1e9 and v = 1000 - 1e9.
    // So v must not get a bound before k has moved
    lp.col_lower_[0] = 0.0;
    lp.row_lower_[2] = -1.0;
    lp.row_upper_[2] = 1000.0;
    let slope = 2f64.powi(-40);
    lp.col_cost_ = vec![-1e-8, -(1.0 - slope), 1000.0, -999.0];
    let objective = -1e-8 * 1e9 + slope * (1000.0 - 1e9);
    for loss in losses {
        let bound = prove(&lp, &basis, loss, kHighsInf);
        assert!(bound <= objective + 1e-6 && bound > objective - 1e-3);
    }

    // Now v is basic and k + v <= 1000 is tight. Nothing stops v below that. The multiplier
    // of this row is the sum of the three costs, a rounding error, and it needs the lower
    // side that the row lacks
    lp.col_lower_[0] = 1.0;
    lp.row_lower_[2] = -kHighsInf;
    lp.col_cost_ = vec![1.0, 0.3, -1000000.1, 999999.8];
    basis = (vec![kLower, kBasic, kBasic, kBasic], vec![kLower, kLower, kUpper]);
    for loss in losses {
        assert!((prove(&lp, &basis, loss, kHighsInf) - 1.0).abs() < 1e-6);
    }
    lp.col_cost_[1] += 5e-8;
    for loss in losses {
        assert_eq!(prove(&lp, &basis, loss, kHighsInf), -kHighsInf);
    }

    // w1 = 1000000.1 v, w2 = 999999.8 v and z = w1 - w2, so that z = 0.3 v but for the
    // rounding of the coefficients. That is far above the rounding of the costs, 1 for z and
    // -0.3 for v
    lp = model(
        vec![1.0, -0.3, 0.0, 0.0, 1.0], vec![1.0, -kFree, -kFree, -kFree, -kFree],
        vec![1e9, kFree, kFree, kFree, kFree], vec![0.0; 3], vec![0.0; 3], vec![0, 0, 2, 4, 6, 7],
        vec![0, 1, 0, 2, 1, 2, 2], vec![-1000000.1, -999999.8, 1.0, -1.0, 1.0, 1.0, 1.0], vec![],
    );
    basis = (vec![kLower, kZero, kBasic, kBasic, kBasic], vec![kLower; 3]);
    for loss in losses {
        assert!((prove(&lp, &basis, loss, kHighsInf) - 1.0).abs() < 1e-6);
    }
    lp.col_cost_[1] = -0.3 + 5e-8;
    for loss in losses {
        assert_eq!(prove(&lp, &basis, loss, kHighsInf), -kHighsInf);
    }

    // v, k, w1 and w2 with w1 = v, w2 = w1 and v + k <= 1000. The reduced cost of v is a
    // rounding error and nothing stops it on its way down, so its value stands in for a
    // lower bound. Then k, with a cost of -1e-8, moves up to where the row stops it. This
    // gives v a reduced cost of 1e-8, for which its value is no bound: v and k can move on
    // together. Once with v as a column that is not basic, and once with rows that hold v
    // and k at zero from one side
    for rows in [false, true] {
        lp = model(
            vec![-0.7, -1e-8, 1000000.9, -1000000.2], vec![-kFree; 4], vec![kFree; 4],
            vec![0.0, 0.0, -kHighsInf, -kHighsInf, if rows { 0.0 } else { -kHighsInf }],
            vec![0.0, 0.0, 1000.0, if rows { 0.0 } else { kHighsInf }, kHighsInf], vec![0, 3, 5, 7, 8],
            vec![0, 2, 3, 2, 4, 0, 1, 1], vec![-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0], vec![],
        );
        basis = if rows {
            (vec![kBasic; 4], vec![kLower, kLower, kBasic, kUpper, kLower])
        } else {
            (vec![kZero, kZero, kBasic, kBasic], vec![kLower, kLower, kBasic, kBasic, kBasic])
        };
        for loss in losses {
            assert_eq!(prove(&lp, &basis, loss, kHighsInf), -kHighsInf);
        }
        // An upper bound of k stops both
        if !rows {
            continue;
        }
        lp.col_upper_[1] = 1e6;
        for loss in losses {
            assert!((prove(&lp, &basis, loss, kHighsInf) + 0.01).abs() < 1e-3);
        }
    }

    // w1 = v, w2 = w1 and k <= v, with k at its upper bound of 1e9 and v there too. The
    // reduced cost of k is about 5e-9, a rounding error of the large costs, and k has no
    // lower bound. All columns at zero are a solution of cost zero. So the value of k can
    // stand in, but its price of about 5 is no part of a lower bound
    lp = model(
        vec![-0.5 + 5e-9, 100000000.5, -100000000.0, 0.0], vec![-kFree; 4], vec![kFree, kFree, kFree, 1e9],
        vec![0.0, 0.0, -kHighsInf], vec![0.0; 3], vec![0, 2, 4, 5, 6], vec![0, 2, 0, 1, 1, 2],
        vec![-1.0, -1.0, 1.0, -1.0, 1.0, 1.0], vec![],
    );
    basis = (vec![kBasic, kBasic, kBasic, kUpper], vec![kLower, kLower, kUpper]);
    for loss in losses {
        let bound = prove(&lp, &basis, loss, kHighsInf);
        assert!(bound <= 0.0 && bound > -1e-6);
    }

    // The same with v, w1, w2 and k, and v2, w3 and w4 that move alike, with z + v2 >= 0.
    // The free column z has to enter the basis for that row. The value of k stands in before
    // that. It costs the proof something, and the second look at k must not end the repair
    lp = model(
        vec![0.6, 9999999.4, -10000000.0, 0.0, 5e-9, 10000000.0, -10000000.0, 0.0], vec![-kFree; 8], vec![kFree; 8],
        vec![0.0; 6], vec![0.0, 0.0, kHighsInf, 0.0, 0.0, kHighsInf], vec![0, 2, 4, 5, 6, 8, 10, 11, 12],
        vec![0, 2, 0, 1, 1, 2, 3, 5, 3, 4, 4, 5],
        vec![-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0], vec![],
    );
    lp.col_upper_[3] = 1e6;
    basis = (
        vec![kBasic, kBasic, kBasic, kUpper, kBasic, kBasic, kZero, kZero],
        vec![kLower, kLower, kLower, kBasic, kLower, kLower],
    );
    for loss in losses {
        let bound = prove(&lp, &basis, loss, kHighsInf);
        assert!(bound <= 0.0 && bound > -1e-6);
    }

    // v again, with q <= 1000 basic and q - v >= 0, whose multiplier of -5e-8 needs the
    // upper side that the row lacks. The other columns need an exchange each, and there are
    // at most 50. A proof leaves out the multiplier of the row then, which gives v a reduced
    // cost of 5e-8. The LP is unbounded
    lp = model(
        vec![-0.7 + 5e-8, 1000000.9, -1000000.2, -5e-8], vec![-kFree; 4], vec![kFree, kFree, kFree, 1000.0],
        vec![0.0; 3], vec![0.0, 0.0, kHighsInf], vec![0, 2, 4, 5, 6], vec![0, 2, 0, 1, 1, 2],
        vec![-1.0, -1.0, 1.0, -1.0, 1.0, 1.0], vec![],
    );
    basis = (vec![kZero, kBasic, kBasic, kBasic], vec![kLower; 3]);
    for _ in 0..50 {
        lp.a_matrix_.index_.push(lp.num_row_);
        lp.a_matrix_.value_.push(1.0);
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        lp.num_row_ += 1;
        lp.num_col_ += 1;
        lp.col_cost_.push(-1e-8);
        lp.col_lower_.push(-kFree);
        lp.col_upper_.push(kFree);
        lp.row_lower_.push(-kHighsInf);
        lp.row_upper_.push(1.0);
        basis.0.push(kZero);
        basis.1.push(kBasic);
    }
    lp.set_matrix_dimensions();
    for loss in losses {
        assert_eq!(prove(&lp, &basis, loss, kHighsInf), -kHighsInf);
    }
}
