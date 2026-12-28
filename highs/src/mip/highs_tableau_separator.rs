//! Port of `highs/mip/HighsTableauSeparator.cpp`, `highs/mip/HighsTableauSeparator.h`.
#![forbid(unsafe_code)]

use crate::ext::pdqsort::pdqsort::{pdqsort_branchless_by, pdqsort_by};
use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kTableauSepaString, CutView, HighsSeparator, Separator, SeparatorDomain};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::h_vector::HVector;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_utils::fractionality;

#[derive(Clone, Debug, Default)]
struct FractionalInteger {
    fractionality: f64,
    row_ep_norm2: f64,
    score: f64,
    basis_index: HighsInt,
    row_ep: Vec<(HighsInt, f64)>,
}

impl FractionalInteger {
    fn new(basis_index: HighsInt, fractionality: f64) -> FractionalInteger {
        FractionalInteger { fractionality, row_ep_norm2: 0.0, score: -1.0, basis_index, row_ep: Vec::new() }
    }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::pair<double, u64>` compared with `>`.
#[inline]
fn pair_greater(a: (f64, u64), b: (f64, u64)) -> bool {
    b.0 < a.0 || (!(a.0 < b.0) && b.1 < a.1)
}

/// The C++ lambda `tooLong`. size_t arithmetic: a negative difference wraps.
#[inline]
fn too_long(num_nonzeros: usize, num_col: HighsInt) -> bool {
    10usize.wrapping_mul(num_nonzeros) > 10000 + num_col as usize
}

/// The C++ lambda `isSurelyTooLong`: whether a row of the tableau is certain to
/// be too long. Most are if the LP has long rows, and their first columns show
/// it for a fraction of the work. It isn't worth trying if that takes more than
/// a quarter of the columns at best, nor going on with more than half of them
fn is_surely_too_long(
    mip: CutView<'_>,
    cutpool: &HighsCutPool,
    lp_relaxation: &HighsLpRelaxation,
    row_ep: &[(HighsInt, f64)],
    sums: &mut Vec<f64>,
) -> bool {
    let num_col = lp_relaxation.num_cols() as f64;
    let most_nonzeros = 1000.0 + 0.1 * mip.num_col() as f64;
    let most_cols = 0.5 * num_col;
    if most_nonzeros > 0.25 * num_col {
        return false;
    }
    let mut work = 0.0;
    let mut max_term = 0.0;
    for &(row, weight) in row_ep {
        work += lp_relaxation.get_row_len(mip, cutpool, row) as f64;
        max_term = max_f(max_term, weight.abs() * lp_relaxation.get_max_abs_row_val(mip, cutpool, row));
    }
    // get_current_aggregation() keeps an entry above the drop tolerance. The sums
    // here have larger rounding errors
    let terms = row_ep.len() as f64 + 1.0;
    let least = 1.01 * mip.options().small_matrix_value + 1.2e-16 * terms * terms * max_term;

    // Take as many columns as are enough if the entries of the LP rows are
    // spread evenly, and then as many as the entries so far ask for
    let mut end_col = most_nonzeros / (1.0 - (-work / num_col).exp());
    let mut num_nonzeros: usize = 0;
    let mut from: HighsInt = 0;
    loop {
        end_col = 1.25 * end_col + 100.0;
        if !(end_col < most_cols) {
            return false;
        }
        let to = end_col as HighsInt;
        sums.clear();
        sums.resize((to - from) as usize, 0.0);
        for &(row, weight) in row_ep {
            let (mut inds, mut vals) = lp_relaxation.get_row(mip, cutpool, row);
            // the rows of the model are in the order of their columns
            if lp_relaxation.is_model_row(row) {
                let first = inds.partition_point(|&col| col < from);
                let last = first + inds[first..].partition_point(|&col| col < to);
                inds = &inds[first..last];
                vals = &vals[first..last];
            }
            for (&col, &val) in inds.iter().zip(vals) {
                if col >= from && col < to {
                    sums[(col - from) as usize] += weight * val;
                }
            }
        }
        num_nonzeros += sums.iter().filter(|sum| sum.abs() > least).count();
        if too_long(num_nonzeros, mip.num_col()) {
            return true;
        }
        from = to;
        end_col = most_nonzeros * to as f64 / max_f(num_nonzeros as f64, 1.0);
    }
}

pub struct HighsTableauSeparator {
    base: HighsSeparator,
    num_tries: i64,
}

impl HighsTableauSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsTableauSeparator {
        HighsTableauSeparator {
            base: HighsSeparator::new(mipsolver, kTableauSepaString),
            num_tries: 0,
        }
    }
}

impl Separator for HighsTableauSeparator {
    fn base(&self) -> &HighsSeparator {
        &self.base
    }
    fn base_mut(&mut self) -> &mut HighsSeparator {
        &mut self.base
    }

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        cutpool: &mut HighsCutPool,
    ) {
        let nk = lp_relaxation.has_node_lp_inverse();
        if !nk && !lp_relaxation.get_lp_solver().has_invert() {
            return;
        }
        if nk {
            lp_relaxation.list_node_lp_basic_variables();
        }

        let mip = domain.solver;
        if cutpool.get_num_available_cuts() > mip.options().mip_pool_soft_limit {
            return;
        }
        let mipdata = mip.plan();
        let feastol = mip.progress().feastol;

        let num_row = lp_relaxation.num_rows();
        let num_col = lp_relaxation.num_cols();

        let mut base_row_inds: Vec<HighsInt> = Vec::new();
        let mut base_row_vals: Vec<f64> = Vec::new();

        let mut fractional_basisvars: Vec<FractionalInteger> = Vec::with_capacity(num_row as usize);
        {
            let lp_solution = lp_relaxation.get_solution();
            let basisinds =
                if nk { lp_relaxation.node_lp_basic_variables() } else { lp_relaxation.get_lp_solver().get_basic_variables_array() };
            for i in 0..num_row {
                let my_fractionality;
                let bi = basisinds[i as usize];
                if bi >= num_col {
                    let row = bi - num_col;

                    if !lp_relaxation.is_row_integral(mip, cutpool, row) {
                        continue;
                    }

                    my_fractionality = fractionality(lp_solution.row_value[row as usize], None);
                } else {
                    let col = bi;
                    if mip.is_col_continuous(col) {
                        continue;
                    }

                    my_fractionality = fractionality(lp_solution.col_value[col as usize], None);
                }

                if my_fractionality < 1000. * feastol {
                    continue;
                }

                fractional_basisvars.push(FractionalInteger::new(i, my_fractionality));
            }
        }

        if fractional_basisvars.is_empty() {
            return;
        }
        let mut max_tries: i64 = 5000
            + self.get_num_calls() as i64 * 50
            + (mip.progress().total_lp_iterations - mip.heuristic_lp_iterations()) / 10;
        if self.num_tries >= max_tries {
            return;
        }

        max_tries -= self.num_tries;

        max_tries = std::cmp::min(
            max_tries,
            200 + (0.1 * std::cmp::min(num_row, mipdata.integral_cols.len() as HighsInt) as f64) as i64,
        );

        if fractional_basisvars.len() as i64 > max_tries {
            let num_tries = self.num_tries;
            let edge_wt =
                if nk { lp_relaxation.node_lp_edge_weights() } else { lp_relaxation.get_lp_solver().get_dual_edge_weights() };
            // an empty slice is the C++ null pointer
            if !edge_wt.is_empty() {
                pdqsort_by(&mut fractional_basisvars, |f1, f2| {
                    let score1 = f1.fractionality * (1.0 - f1.fractionality) / edge_wt[f1.basis_index as usize];
                    let score2 = f2.fractionality * (1.0 - f2.fractionality) / edge_wt[f2.basis_index as usize];
                    pair_greater(
                        (score1, HighsHashHelpers::hash(&(num_tries + f1.basis_index as i64))),
                        (score2, HighsHashHelpers::hash(&(num_tries + f2.basis_index as i64))),
                    )
                });
            } else {
                pdqsort_by(&mut fractional_basisvars, |f1, f2| {
                    pair_greater(
                        (f1.fractionality, HighsHashHelpers::hash(&(num_tries + f1.basis_index as i64))),
                        (f2.fractionality, HighsHashHelpers::hash(&(num_tries + f2.basis_index as i64))),
                    )
                });
            }

            fractional_basisvars.truncate(max_tries as usize);
        }

        let mut row_ep_buffer = HVector::default();
        row_ep_buffer.setup(num_row);

        self.num_tries += fractional_basisvars.len() as i64;

        if nk {
            let basisinds = lp_relaxation.node_lp_basic_variables();
            let vars: Vec<HighsInt> = fractional_basisvars.iter().map(|f| basisinds[f.basis_index as usize]).collect();
            lp_relaxation.start_node_lp_inverse_rows(&vars);
        }

        for fracvar in fractional_basisvars.iter_mut() {
            if nk {
                lp_relaxation.next_node_lp_inverse_row(&mut row_ep_buffer);
            } else if lp_relaxation.get_lp_solver_mut().get_basis_inverse_row_sparse(fracvar.basis_index, &mut row_ep_buffer)
                != HighsStatus::kOk
            {
                continue;
            }

            // handled by other separator
            if row_ep_buffer.count == 1 {
                continue;
            }

            fracvar.row_ep_norm2 = 0.0;
            let mut min_weight = kHighsInf;
            let mut max_weight = 0.0;
            fracvar.row_ep.reserve(row_ep_buffer.count as usize);
            for j in 0..row_ep_buffer.count as usize {
                let row = row_ep_buffer.index[j];
                let weight = row_ep_buffer.array[row as usize];
                let max_abs_row_val = lp_relaxation.get_max_abs_row_val(mip, cutpool, row);

                let scaled_weight = max_abs_row_val * weight.abs();
                if scaled_weight <= feastol {
                    continue;
                }

                min_weight = min_f(min_weight, scaled_weight);
                max_weight = max_f(max_weight, scaled_weight);
                fracvar.row_ep_norm2 += scaled_weight * scaled_weight;
                fracvar.row_ep.push((row, weight));
            }

            if fracvar.row_ep.len() <= 1 {
                continue;
            }

            if max_weight / min_weight <= 1e4 {
                fracvar.score = fracvar.fractionality * (1.0 - fracvar.fractionality) / fracvar.row_ep_norm2;
            }
        }

        // std::remove_if keeps the order of the others
        fractional_basisvars.retain(|f| !(f.score <= feastol));

        if fractional_basisvars.is_empty() {
            return;
        }

        // operator< is score > other.score
        pdqsort_branchless_by(&mut fractional_basisvars, |a, b| a.score > b.score);
        let mut best_score = -1.0;

        let mip = domain.solver;
        let mut cut_gen = HighsCutGeneration::new(domain.solver, lp_relaxation, cutpool);
        let num_cuts = cut_gen.num_cuts();
        let best_score_fac = [0.0025, 0.01];

        let mut sums: Vec<f64> = Vec::new();

        for fracvar in &fractional_basisvars {
            let added = cut_gen.num_cuts() - num_cuts;
            if added >= 1000 {
                break;
            }

            if fracvar.score < best_score_fac[(added >= 50) as usize] * best_score {
                break;
            }

            if is_surely_too_long(mip, cut_gen.cutpool(), lp_relaxation, &fracvar.row_ep, &mut sums) {
                continue;
            }

            debug_assert!(lp_aggregator.is_empty());
            for row_weight in &fracvar.row_ep {
                lp_aggregator.add_row(mip, cut_gen.cutpool(), lp_relaxation, row_weight.0, row_weight.1);
            }

            let mut rhs = lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut base_row_inds, &mut base_row_vals, false);

            if too_long(base_row_inds.len().wrapping_sub(fracvar.row_ep.len()), mip.num_col()) {
                lp_aggregator.clear();
                continue;
            }

            let len = base_row_inds.len();
            if len > fracvar.row_ep.len() {
                let mut max_abs_val = 0.0;
                let mut min_abs_val = kHighsInf;
                for i in 0..len {
                    if base_row_inds[i] < mip.num_col() {
                        max_abs_val = max_f(base_row_vals[i].abs(), max_abs_val);
                        min_abs_val = min_f(base_row_vals[i].abs(), min_abs_val);
                    }
                }
                if max_abs_val / min_abs_val > 1e6 {
                    lp_aggregator.clear();
                    continue;
                }
            }

            mip.plan().debug_solution.check_row_aggregation(
                lp_relaxation.get_lp_solver().get_lp(),
                &base_row_inds,
                &base_row_vals,
            );

            cut_gen.generate_cut(trans_lp, lp_aggregator, domain, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);
            if domain.global.infeasible() {
                break;
            }

            rhs = lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut base_row_inds, &mut base_row_vals, true);
            cut_gen.generate_cut(trans_lp, lp_aggregator, domain, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);
            if domain.global.infeasible() {
                break;
            }

            lp_aggregator.clear();
            if best_score == -1.0 && cut_gen.num_cuts() != num_cuts {
                best_score = fracvar.score;
            }
        }
    }
}
