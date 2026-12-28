//! Port of `highs/presolve/HPresolveVarBndAggregation.cpp`.
use super::h_presolve::HPresolve;
use super::h_presolve_errors::{std_max, std_min, K_COEFFICIENT_ERROR};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::mip::highs_clique_table::CliqueVar;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::HighsInt;

// PORT-LATER: HighsDomain::looseRowShift, which rc-domain ports
/// How far a bound that a row implies for a column moves out so that it holds
/// also for points that violate the row by the tolerance.
fn loose_row_shift(is_integral: bool, change: f64, val: f64, feastol: f64) -> f64 {
    if !is_integral && val.abs() * change >= 1000.0 * feastol {
        return 0.0;
    }
    feastol / val.abs()
}

impl HPresolve<'_> {
    pub(super) fn extract_var_bounds(&mut self, stack: &HighsPostsolveStack, r: usize) {
        if !self.input.is_mip() || self.rowsize[r] <= 1 || self.rowsize_integer[r] == 0 {
            return;
        }
        let lp = self.model();
        let row = r as HighsInt;
        let sums = &self.implied_row_bounds;
        let nu = sums.get_num_inf_sum_upper(row);
        let nl = sums.get_num_inf_sum_lower(row);
        let mut lhs = lp.row_lower_[r] != -kHighsInf && nu <= 1;
        let mut rhs = lp.row_upper_[r] != kHighsInf && nl <= 1;
        if !lhs && !rhs {
            return;
        }
        let mut binary = None;
        for nz in self.get_row_vector(r) {
            let c = nz.index() as usize;
            if lp.integrality_[c] == HighsVarType::kInteger && lp.col_lower_[c] == 0. && lp.col_upper_[c] == 1. {
                if binary.is_some() {
                    return;
                }
                binary = Some((nz.index(), nz.value()));
            }
        }
        let Some((bin, b)) = binary else {
            return;
        };
        let row_error = std_max(self.side_error(r), self.term_error(r, -1));
        let feastol = self.primal_feastol;
        let mut cursor = crate::util::highs_matrix_slice::PreOrderCursor::new(self.rowroot[r]);
        while let Some(p) = cursor.next(&self.ar_left, &self.ar_right) {
            let lp = self.model();
            let col = self.a_col[p];
            let c = col as usize;
            if col == bin || lp.col_lower_[c] == lp.col_upper_[c] {
                continue;
            }
            let a = self.a_value[p];
            let (mut lo, mut hi) = (-kHighsInf, kHighsInf);
            if lhs {
                let res = sums.get_residual_sum_upper(row, self.var_bounds(col), a, Some(self.var_bounds(bin)), b, 0.);
                if res != kHighsInf {
                    lo = ((HighsCDouble::from(lp.row_lower_[r]) - res) / a.abs()).to_f64();
                    lhs = nu == 0;
                }
            }
            if rhs {
                let res = sums.get_residual_sum_lower(row, self.var_bounds(col), a, Some(self.var_bounds(bin)), b, 0.);
                if res != -kHighsInf {
                    hi = ((HighsCDouble::from(lp.row_upper_[r]) - res) / a.abs()).to_f64();
                    rhs = nl == 0;
                }
            }
            // a small coefficient magnifies the rounding errors of the row. they
            // must not move the bound of an integer column past an integer
            let error = row_error / a.abs();
            let relax = error > feastol;
            if relax {
                lo -= error;
                hi += error;
            }
            // switch sign if continuous variable has a negative coefficient
            if a < 0. {
                (lo, hi) = (-hi, -lo);
            }
            // compute coefficient for binary variable
            let coef = -b / a;
            let int = lp.integrality_[c] != HighsVarType::kContinuous;
            let (lower, upper) = (lp.col_lower_[c], lp.col_upper_[c]);
            // a variable bound can outlive the row, which is removed if no point
            // violates it by more than the tolerance. what the row says about the
            // column can be due to the binary or to the bound of the column, which
            // may be loose so far
            let lo_shift =
                loose_row_shift(int, std_min(lo + std_max(coef, 0.) - lower, coef.abs()), a, feastol);
            let hi_shift =
                loose_row_shift(int, std_min(upper - hi - std_min(coef, 0.), coef.abs()), a, feastol);
            // only record origin for size-2 one-sided rows that can be safely
            // rewritten. a cut row cannot, since the row that replaces rows of the
            // model must stay, and neither can a row that says more than its bound
            let rewritable = self.rowsize[r] == 2 && !self.is_ranged_row(r) && !stack.is_cut_row(row) && !relax;
            let max_shift = if int { feastol } else { 0. };
            let origin = |shift: f64| if rewritable && shift <= max_shift { row } else { -1 };
            let imp = &mut self.input.solver_mut().mipdata_mut().implications;
            if lo != -kHighsInf {
                imp.add_vlb_bound(col, bin, coef, lo - lo_shift, lower, int, origin(lo_shift));
            }
            if hi != kHighsInf {
                imp.add_vub_bound(col, bin, coef, hi + hi_shift, upper, int, origin(hi_shift));
            }
            if !lhs && !rhs {
                break;
            }
        }
    }

    pub(super) fn aggregate_var_bounds(&mut self) {
        let mut consumed = vec![false; self.rowsize.len()];
        let mut bounds = [HighsHashTree::new(), HighsHashTree::new()];
        let mut covers = [Vec::new(), Vec::new()];
        for col in 0..self.model().num_col_ {
            let data = self.input.solver().mipdata();
            let imp = &data.implications;
            let c = col as usize;
            let lp = self.model();
            let (mut lb, mut ub) = (lp.col_lower_[c], lp.col_upper_[c]);
            if self.col_deleted[c] || lp.integrality_[c] == HighsVarType::kInteger && lb == 0. && ub == 1. {
                continue;
            }
            imp.get_vlbs(col).for_each(|&j, v| {
                if !self.col_deleted[j as usize] {
                    lb = lb.max(v.min_value());
                }
            });
            imp.get_vubs(col).for_each(|&j, v| {
                if !self.col_deleted[j as usize] {
                    ub = ub.min(v.max_value());
                }
            });
            if lp.integrality_[c] != HighsVarType::kContinuous {
                lb = (lb - data.progress.feastol).ceil();
                ub = (ub + data.progress.feastol).floor();
            }
            if lb >= ub || lb <= -kHighsInf && ub >= kHighsInf {
                continue;
            }
            let range = if lb > -kHighsInf && ub < kHighsInf {
                (HighsCDouble::from(ub) - lb).to_f64()
            } else {
                kHighsInf
            };
            let mut origins = [false; 2];
            for (side, map) in bounds.iter_mut().enumerate() {
                map.clear();
                let lower = side == 0;
                let base = if lower { lb } else { ub };
                if !base.is_finite() {
                    continue;
                }
                let vars = if lower { imp.get_vlbs(col) } else { imp.get_vubs(col) };
                vars.for_each(|&j, &mut_v| {
                    if self.col_deleted[j as usize] {
                        return;
                    }
                    let mut v = mut_v;
                    let mut a;
                    if lower {
                        if imp.rules.redundant_vlb(&v, lb) {
                            return;
                        }
                        imp.rules.tighten_vlb(&mut v, lb);
                        a = v.constant - HighsCDouble::from(lb);
                        if v.coef > 0. {
                            a += v.coef;
                        }
                    } else {
                        if imp.rules.redundant_vub(&v, ub) {
                            return;
                        }
                        imp.rules.tighten_vub(&mut v, ub);
                        a = HighsCDouble::from(ub) - v.constant;
                        if v.coef < 0. {
                            a -= v.coef;
                        }
                    }
                    if a > range + data.progress.feastol {
                        return;
                    }
                    map.insert(j, (v, a.to_f64()));
                    origins[side] |= v.origin >= 0;
                });
            }
            if !origins[0] && !origins[1] {
                continue;
            }
            for side in 0..2 {
                let mut vars = Vec::new();
                if origins[side] {
                    bounds[side].for_each(|&j, (v, _)| {
                        let val = if side == 0 { v.coef > 0. } else { v.coef < 0. };
                        vars.push(CliqueVar::new(j, val as HighsInt));
                    });
                }
                self.input.solver_mut().mipdata_mut().cliquetable.clique_cover(&mut vars, &mut covers[side]);
            }
            for side in 0..2 {
                let (base, dir) = if side == 0 { (lb, 1.) } else { (ub, -1.) };
                if !base.is_finite() {
                    continue;
                }
                let map = &bounds[side];
                for clique in &covers[side] {
                    if clique.len() < 2 {
                        continue;
                    }
                    let mut row = -1;
                    for var in clique {
                        let origin = map.find(&var.col()).unwrap().0.origin;
                        if origin < 0 || consumed[origin as usize] {
                            continue;
                        }
                        consumed[origin as usize] = true;
                        if row < 0 {
                            row = origin;
                        } else {
                            self.remove_row(origin as usize);
                        }
                    }
                    if row < 0 {
                        continue;
                    }
                    let r = row as usize;
                    for p in self.get_row_positions(r) {
                        self.unlink(p);
                    }
                    self.add_to_matrix(row, col, 1., K_COEFFICIENT_ERROR);
                    let mut bound = HighsCDouble::from(base);
                    for var in clique {
                        let a = map.find(&var.col()).unwrap().1;
                        if var.val() == 1 {
                            self.add_to_matrix(row, var.col(), -dir * a, K_COEFFICIENT_ERROR * a.abs());
                        } else {
                            self.add_to_matrix(row, var.col(), dir * a, K_COEFFICIENT_ERROR * a.abs());
                            bound += dir * a;
                        }
                    }
                    if side == 0 {
                        self.change_row_lower(r, bound.to_f64(), false);
                        self.change_row_upper(r, kHighsInf, false);
                    } else {
                        self.change_row_lower(r, -kHighsInf, false);
                        self.change_row_upper(r, bound.to_f64(), false);
                    }
                }
            }
        }
    }
}
