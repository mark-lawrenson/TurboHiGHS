//! Temporary twin of rc-cuts/cmp/drv.cpp. Put it in highs/src/mip with
//! `#[cfg(test)] mod leaf_cmp;` in mod.rs, then `cargo test --lib leaf_cmp`.
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{kHighsInf, HighsVarType};
use crate::lp_data::h_struct::{HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::feasibilityjump::*;
use crate::mip::highs_clique_table::CliqueUpdates;
use crate::mip::highs_cut_pool::{HighsCutPool, HighsCutSet};
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use crate::mip::highs_independent_parts::HighsIndependentParts;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, LpDomain, Status};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::{search_inputs, search_plan, HighsMipSolverData};
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_modk_separator::HighsModkSeparator;
use crate::mip::highs_network_cut_separator::HighsNetworkCutSeparator;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_path_separator::HighsPathSeparator;
use crate::mip::highs_pseudocost::{HighsPseudocost, HighsPseudocostInitialization};
use crate::mip::highs_separation::SeparationInput;
use crate::mip::highs_separator::{CutView, Separator, SeparatorDomain, SerialCliques};
use crate::mip::highs_tableau_separator::HighsTableauSeparator;
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use std::fmt::Write as _;
use std::sync::atomic::Ordering::Relaxed;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: i32) -> i32 { (self.next() % n as u64) as i32 }
    fn real(&mut self) -> f64 { (self.next() >> 11) as f64 / 9007199254740992.0 }
}
struct Hash(u64);
impl Hash {
    fn new() -> Self { Hash(14695981039346656037) }
    fn i(&mut self, v: i64) { self.0 = (self.0 ^ v as u64).wrapping_mul(1099511628211); self.0 ^= self.0 >> 29; }
    fn d(&mut self, v: f64) { self.i(v.to_bits() as i64); }
}
fn save(name: &str, out: String) { std::fs::write(format!("/tmp/rs-{name}.txt"), out).unwrap(); }

#[test]
fn rowmat() {
    let mut out = String::new();
    for seed in 1..=20u64 {
        let mut r = Rng(seed);
        let n = 5 + r.below(60);
        let mut m = HighsDynamicRowMatrix::new(n);
        let mut live: Vec<i32> = vec![];
        for step in 0..2000 {
            let op = r.below(10);
            if op < 5 || live.is_empty() {
                let (mut ind, mut val) = (vec![], vec![]);
                let mut c = r.below(4);
                while c < n {
                    ind.push(c);
                    let v = r.real() + 0.1;
                    val.push(v * if r.below(2) != 0 { 1. } else { -1. });
                    c += 1 + r.below(12);
                }
                let link = r.below(5) != 0;
                live.push(m.add_row(&ind, &val, ind.len() as i32, link));
            } else if op < 7 {
                let k = r.below(live.len() as i32) as usize;
                m.unlink_columns(live[k]);
            } else {
                let k = r.below(live.len() as i32) as usize;
                m.remove_row(live[k]);
                live.swap_remove(k);
            }
            let mut h = Hash::new();
            h.i(m.get_num_rows() as i64); h.i(m.get_num_del_rows() as i64); h.i(m.nonzero_capacity() as i64);
            for &k in &live { h.i(k as i64); h.i(m.get_row_start(k) as i64); h.i(m.get_row_end(k) as i64); h.i(m.columns_linked(k) as i64); }
            for c in 0..n {
                h.i(m.has_column_entries(c) as i64);
                let stop = r.below(20);
                let mut cnt = 0;
                m.for_each_column_entry::<true, _>(c, |row, v| { h.i(row as i64); h.d(v); cnt += 1; cnt != stop });
                cnt = 0;
                m.for_each_column_entry::<false, _>(c, |row, v| { h.i(row as i64); h.d(v); cnt += 1; cnt != stop });
            }
            writeln!(out, "rowmat {seed} {step} {:016x}", h.0).unwrap();
        }
    }
    save("rowmat", out);
}

fn empty_lp(n: i32, ub: f64, t: HighsVarType) -> HighsLp {
    let k = n as usize;
    let mut lp = HighsLp::default();
    lp.num_col_ = n;
    lp.col_cost_ = vec![0.; k]; lp.col_lower_ = vec![0.; k]; lp.col_upper_ = vec![ub; k];
    lp.integrality_ = vec![t; k]; lp.a_matrix_.start_ = vec![0; k + 1];
    lp.set_matrix_dimensions();
    lp
}

fn mip(highs: &mut Highs, lp: &HighsLp) -> (HighsMipSolver, Box<HighsMipSolverData>) {
    crate::parallel::highs_parallel::initialize_scheduler(1);
    highs.set_option_value("output_flag", false);
    let mut callback = HighsCallback::new(&mut *highs);
    let mut solver = HighsMipSolver::new(&mut callback, highs.get_options(), lp, &HighsSolution::default(), false, 0);
    solver.set_profiling(HighsProfiling::default().for_worker(false));
    let mut data = HighsMipSolverData::new(&solver);
    data.progress.feastol = 1e-6;
    data.progress.epsilon = 1e-9;
    data.rowintegral = vec![0; lp.num_row_ as usize];
    data.setup_propagation_rows(lp);
    data.domains[0].setup_propagation(&solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, None);
    for c in 0..lp.num_col_ {
        if lp.integrality_[c as usize] != HighsVarType::kContinuous { data.integral_cols.push(c); data.integer_cols.push(c); } else { data.continuous_cols.push(c); }
    }
    data.uplocks = vec![1; lp.num_col_ as usize];
    data.downlocks = vec![1; lp.num_col_ as usize];
    (solver, data)
}

#[test]
fn nodeq() {
    let mut out = String::new();
    for seed in 1..=60u64 {
        let mut r = Rng(seed);
        let n = 3 + r.below(20);
        let mut highs = Highs::new();
        let (_solver, mut data) = mip(&mut highs, &empty_lp(n, 12., HighsVarType::kInteger));
        let mut q = HighsNodeQueue::default();
        q.set_num_col(n);
        let mut limit = kHighsInf;
        for step in 0..1500 {
            let mut h = Hash::new();
            let op = r.below(100);
            if op < 60 {
                let (mut chg, mut br) = (vec![], vec![]);
                let mut k = r.below(6);
                while k > 0 {
                    let c = r.below(n);
                    let lower = r.below(2) != 0;
                    let m = if r.below(10) != 0 { 5 } else { 12 };
                    let v = if lower { 1 + r.below(m) } else { 11 - r.below(m) } as f64;
                    br.push(chg.len() as i32);
                    chg.push(HighsDomainChange::new(v, c, if lower { HighsBoundType::kLower } else { HighsBoundType::kUpper }));
                    k -= 1;
                }
                let lb = r.below(40) as f64 * 0.5;
                let est = lb + r.below(8) as f64 * 0.25;
                let depth = 1 + r.below(30);
                h.d(q.emplace_node(chg, br, lb, est, depth, None));
            } else if op < 80 {
                if !q.empty() {
                    let node = if op < 70 { q.pop_best_node() } else { q.pop_best_bound_node() };
                    h.d(node.lower_bound); h.d(node.estimate); h.i(node.depth as i64);
                    for c in &node.domchgstack { h.i(c.column as i64); h.d(c.boundval); h.i((c.boundtype == HighsBoundType::kLower) as i64); }
                    for &b in &node.branchings { h.i(b as i64); }
                    if r.below(2) != 0 { q.count_as_taken(&node); }
                }
            } else if op < 83 {
                q.clear_taken();
            } else if op < 86 {
                if r.below(4) == 0 { limit = f64::min(limit, 10. + r.below(20) as f64 * 0.5); }
                let opt = limit - r.below(3) as f64;
                q.set_optimality_limit(opt);
                h.d(q.perform_bounding(limit));
            } else if op < 98 {
                let c = r.below(n);
                let (dom, ctx) = data.domain_for_propagation();
                let k = c as usize;
                if r.below(6) == 0 && !dom.infeasible() {
                    let lower = r.below(2) != 0;
                    let v = if lower { dom.col_lower_[k] + 1. } else { dom.col_upper_[k] - 1. };
                    if dom.col_lower_[k] + 1. < dom.col_upper_[k] {
                        dom.change_bound_col(ctx, if lower { HighsBoundType::kLower } else { HighsBoundType::kUpper }, c, v, Reason::unspecified());
                    }
                }
                h.d(q.prune_infeasible_nodes(ctx, dom, 1e-6));
                h.i(dom.infeasible() as i64);
                for k in 0..n as usize { h.d(dom.col_lower_[k]); h.d(dom.col_upper_[k]); }
                h.i(dom.get_domain_change_stack().len() as i64);
            } else if r.below(10) == 0 {
                q.clear();
            }
            h.i(q.num_nodes()); h.i(q.num_active_nodes()); h.d(q.get_best_lower_bound()); h.i(q.get_best_bound_domchg_stack_size() as i64);
            for k in 0..n { h.i(q.num_nodes_up(k)); h.i(q.num_nodes_down(k)); }
            h.i(q.lower_min); h.i(q.hybrid_estim_min); h.i(q.suboptimal_min);
            writeln!(out, "nodeq {seed} {step} {op} {} {:016x}", q.num_nodes(), h.0).unwrap();
            if data.get_domain().infeasible() { break; }
        }
    }
    save("nodeq", out);
}

#[test]
fn pscost() {
    let mut out = String::new();
    for seed in 1..=20u64 {
        let mut r = Rng(seed);
        let n = 2 + r.below(30);
        let mut p = [HighsPseudocost::with_num_col(n, 8), HighsPseudocost::with_num_col(n, 8)];
        for step in 0..3000 {
            let w = (r.below(3) == 0) as usize;
            let c = r.below(n);
            match r.below(12) {
                0..=2 => {
                    let s = if r.below(2) != 0 { 1. } else { -1. };
                    let d = s * (r.real() + 1e-3);
                    let o = r.real();
                    p[w].add_observation(c, d, o * r.below(100) as f64);
                }
                3 | 4 => { let k = r.below(50); let up = r.below(2) != 0; p[w].add_inference_observation(c, k, up); }
                5 => { let up = r.below(2) != 0; p[w].add_cutoff_observation(c, up); }
                6 | 7 => p[w].increase_conflict_weight(),
                8 => p[w].increase_conflict_score_up(c),
                9 => p[w].increase_conflict_score_down(c),
                10 => if r.below(20) == 0 { let [a, b] = &mut p; a.flush_pseudo_cost(b); a.sync_pseudo_cost(b); },
                _ => { p[w].set_degeneracy_factor(1. + r.real()); let k = r.below(9); p[w].set_min_reliable(k); }
            }
            let mut h = Hash::new();
            for q in &p {
                let f = r.real() * 9.;
                let off = r.real();
                let den = q.get_score_denominators();
                h.d(den.cost); h.d(den.inferences); h.d(den.cutoffs); h.d(den.conflicts); h.d(q.get_avg_pseudocost());
                for j in 0..n {
                    h.d(q.get_score(j, f)); h.d(q.get_score_up(j, f)); h.d(q.get_score_down(j, f));
                    h.d(q.get_score_with(&den, j, f, off));
                    h.d(q.get_pseudocost_up_offset(j, f, off)); h.d(q.get_pseudocost_down_offset(j, f, off));
                    h.d(q.get_conflict_score_up(j)); h.d(q.get_conflict_score_down(j));
                    h.i(q.get_num_observations(j) as i64); h.i(q.is_reliable(j) as i64); h.d(q.get_avg_inferences_up(j)); h.d(q.get_avg_inferences_down(j));
                }
            }
            writeln!(out, "pscost {seed} {step} {:016x}", h.0).unwrap();
        }
        let init = HighsPseudocostInitialization::new(&p[0], 5);
        let mut h = Hash::new();
        h.d(init.cost_total); h.d(init.inferences_total); h.d(init.conflict_avg_score); h.i(init.nsamplestotal);
        for j in 0..n as usize { h.d(init.pseudocostup[j]); h.i(init.nsamplesup[j] as i64); h.i(init.ninferencesdown[j] as i64); h.d(init.conflictscoreup[j]); h.d(init.conflictscoredown[j]); }
        writeln!(out, "pscost {seed} init {:016x}", h.0).unwrap();
    }
    save("pscost", out);
}

#[test]
fn fj() {
    let mut out = String::new();
    for seed in 1..=200u64 {
        let mut r = Rng(seed);
        let n = 2 + r.below(60);
        let m = 1 + r.below(50);
        let mut s = FeasibilityJumpSolver::new(seed as i32 - 5, 1e-9, 1e-6, 1.0);
        let mut x = vec![];
        let decimals = r.below(2) != 0;
        for _ in 0..n {
            let kind = r.below(6);
            let mut lo = -(r.below(5) as f64);
            let mut up = lo + r.below(8) as f64;
            if kind == 4 { up = kHighsInf; }
            if kind == 5 { lo = -kHighsInf; }
            // the C++ evaluates these arguments from the last to the first
            let cost = if r.below(3) != 0 { (r.below(21) - 10) as f64 } else { 0. };
            let t = if r.below(3) != 0 { VarType::Integer } else { VarType::Continuous };
            s.add_var(t, lo, up, cost);
            x.push(if lo.is_finite() { lo } else { up });
        }
        for _ in 0..m {
            let (mut ind, mut val, mut act) = (vec![], vec![], 0.);
            let mut c = r.below(4);
            while c < n {
                ind.push(c);
                let mut v = (r.below(19) - 9) as f64;
                if v == 0. { v = 1.; }
                if decimals { v += r.real(); }
                val.push(v);
                act += v * (x[c as usize] + r.below(2) as f64);
                c += 1 + r.below(9);
            }
            if ind.is_empty() { r.below(2); continue; }
            let t = r.below(5);
            s.add_constraint(if t == 0 { RowType::Equal } else if t < 3 { RowType::Lte } else { RowType::Gte }, act, ind.len() as i32, &ind, &val, 0);
        }
        s.callback_effort = 2000;
        let (mut h, mut calls, mut sols, mut last) = (Hash::new(), 0, 0, 0);
        s.solve(Some(&x), &mut |st| {
            calls += 1;
            h.i(st.total_effort as i64); h.i(st.effort_since_last_improvement as i64); h.i(st.num_vars as i64);
            h.d(st.solution_objective_value);
            last = st.total_effort;
            if let Some(y) = st.solution { sols += 1; for &v in &y[..n as usize] { h.d(v); } }
            if st.total_effort > 400000 { CallbackControlFlow::Terminate } else { CallbackControlFlow::Continue }
        });
        writeln!(out, "fj {seed} calls {calls} sols {sols} effort {last} {:016x}", h.0).unwrap();
    }
    save("fj", out);
}

#[test]
fn parts() {
    let mut out = String::new();
    for seed in 1..=300u64 {
        let mut r = Rng(seed);
        let n = 1 + r.below(400);
        let m = r.below(300);
        let k = 1 + r.below(6);
        let mut lp = empty_lp(n, 1., HighsVarType::kInteger);
        lp.num_row_ = m;
        let block: Vec<i32> = (0..m).map(|_| r.below(k + 1)).collect();
        lp.a_matrix_.start_ = vec![0];
        for c in 0..n as usize {
            lp.col_cost_[c] = r.below(9) as f64; lp.col_upper_[c] = (1 + r.below(4)) as f64;
            let b = r.below(k);
            for i in 0..m as usize {
                if block[i] == b && r.below(12) == 0 { lp.a_matrix_.index_.push(i as i32); lp.a_matrix_.value_.push(1. + r.real()); }
            }
            let e = lp.a_matrix_.index_.len() as i32;
            lp.a_matrix_.start_.push(e);
        }
        for _ in 0..m { lp.row_lower_.push(-r.below(5) as f64); lp.row_upper_.push(r.below(5) as f64); }
        lp.set_matrix_dimensions();
        let p = HighsIndependentParts::new(&lp);
        let mut h = Hash::new();
        h.i(p.num_parts() as i64); h.i(p.num_empty_rows() as i64);
        for q in 0..p.num_parts() {
            h.i(p.num_cols(q) as i64);
            for i in 0..p.num_cols(q) { h.i(p.col(q, i) as i64); }
            for c in 0..n { h.i(p.col_in_part(q, c) as i64); }
            let rows = p.rows(q);
            for &i in &rows { h.i(i as i64); }
            let e = p.extract(q, &rows);
            h.i(e.num_col_ as i64); h.i(e.num_row_ as i64);
            for v in [&e.col_cost_, &e.col_upper_, &e.row_lower_, &e.row_upper_] { for &v in v.iter() { h.d(v); } }
            for &v in &e.a_matrix_.start_ { h.i(v as i64); }
            for &v in &e.a_matrix_.index_ { h.i(v as i64); }
            for &v in &e.a_matrix_.value_ { h.d(v); }
        }
        writeln!(out, "parts {seed} {} {:016x}", p.num_parts(), h.0).unwrap();
    }
    save("parts", out);
}

#[test]
fn pool() {
    let mut out = String::new();
    for seed in 1..=40u64 {
        let mut r = Rng(seed);
        let n = 20 + r.below(60);
        let mut lp = empty_lp(n, 1., HighsVarType::kContinuous);
        lp.num_row_ = 3; lp.row_lower_ = vec![-kHighsInf; 3]; lp.row_upper_ = vec![1000.; 3];
        lp.a_matrix_.start_ = (0..=n).map(|c| 3 * c).collect();
        lp.a_matrix_.index_ = (0..3 * n).map(|k| k % 3).collect();
        lp.a_matrix_.value_ = vec![1.; 3 * n as usize];
        lp.set_matrix_dimensions();
        let age = 6 + r.below(8);
        let mut highs = Highs::new();
        let (solver, data) = mip(&mut highs, &lp);
        let dom: &HighsDomain = data.get_domain();
        let debug = HighsDebugSol::new();
        let mut g = HighsCutPool::new(n, age, 40, 0);
        let mut w = HighsCutPool::new(n, age, 40, 1);
        let wlp = HighsLpRelaxation::new(solver.options());
        let mut inlp: [Vec<i32>; 2] = [vec![], vec![]];
        let mut made: Vec<(Vec<HighsInt>, Vec<f64>)> = vec![];
        for step in 0..1200 {
            let par = (step / 60) % 2 != 0;
            let mut h = Hash::new();
            let op = r.below(20);
            if step % 60 == 0 && !par && step != 0 {
                g.begin_sync();
                w.sync_cut_pool(&lp, &debug, &mut g, |_, _, _| {});
                g.end_sync();
                g.perform_aging(); w.perform_aging();
            }
            if op < 12 {
                let (mut ind, mut val, mut act) = (vec![], vec![], 0.);
                if !made.is_empty() && r.below(5) == 0 {
                    (ind, val) = made[r.below(made.len() as i32) as usize].clone();
                    let f = if r.below(3) != 0 { 2. } else { 1. };
                    for v in &mut val { *v *= f; }
                    if r.below(3) == 0 { val[0] *= 1.3; }
                } else {
                    let mut c = r.below(n / 3);
                    while c < n {
                        ind.push(c);
                        // C++ order of the two factors is checked by the comparison
                        let a = 1 + r.below(5);
                        val.push(a as f64 * if r.below(2) != 0 { 1. } else { -1. });
                        c += 1 + r.below(n / 2);
                    }
                    let e = ind.len() - 1;
                    ind.swap(0, e); val.swap(0, e);
                    made.push((ind.clone(), val.clone()));
                }
                for &v in &val { act += v * 0.5; }
                let integral = r.below(2) != 0;
                let prop = r.below(6) != 0;
                let conf = r.below(3) == 0;
                let rhs = act - r.real() + 0.3;
                h.i(if par { w.insert_cut(&lp, &debug, Some(&g), &mut ind, &mut val, rhs, integral, prop, conf) }
                    else { g.insert_cut(&lp, &debug, None, &mut ind, &mut val, rhs, integral, prop, conf) } as i64);
                for &c in &ind { h.i(c as i64); }
            } else if op < 14 {
                let x: Vec<f64> = (0..n).map(|_| if r.below(3) != 0 { r.real() } else { r.below(2) as f64 }).collect();
                let (mut cs, mut cand) = (HighsCutSet::default(), vec![]);
                if par {
                    g.find_candidates(&x, dom, 1e-6, &wlp, &mut cand);
                    w.separate(&x, dom, &mut cs, 1e-6, Some(&g), &mut cand);
                } else {
                    g.separate(&x, dom, &mut cs, 1e-6, None, &mut cand);
                }
                for i in 0..cs.num_cuts() as usize {
                    h.i(cs.cutindices[i] as i64); h.i(cs.cutpools[i] as i64); h.d(cs.upper_[i]);
                    for k in cs.ar_start_[i] as usize..cs.ar_start_[i + 1] as usize { h.i(cs.ar_index_[k] as i64); h.d(cs.ar_value_[k]); }
                    inlp[cs.cutpools[i] as usize].push(cs.cutindices[i]);
                }
                h.i(cs.num_cuts() as i64);
                for c in &cand { h.d(c.score); h.i(c.pool as i64); h.i(c.cut as i64); }
            } else if op < 17 {
                for _ in 0..3 {
                    let k = if par { r.below(2) as usize } else { 0 };
                    if inlp[k].is_empty() { continue; }
                    let j = r.below(inlp[k].len() as i32) as usize;
                    let cut = inlp[k].swap_remove(j);
                    let q = if k == 1 { &mut w } else { &mut g };
                    if par { q.release_lp_cut(cut); } else { q.lp_cut_removed(cut); }
                }
            } else if op < 18 {
                if par { w.perform_aging() } else { g.perform_aging() }
            } else {
                let q = if par { &mut w } else { &mut g };
                let c = r.below(1 + q.get_matrix().get_num_rows());
                if c < q.get_matrix().get_num_rows() { q.reset_age(c, par); }
            }
            for q in [&g, &w] {
                h.i(q.get_num_cuts() as i64); h.i(q.get_num_available_cuts() as i64); h.i(q.num_prop_nzs as i64); h.i(q.num_prop_rows as i64); h.d(q.best_observed_score); h.d(q.min_score_factor);
                for i in 0..q.get_matrix().get_num_rows() as usize {
                    h.i(q.ages_[i] as i64); h.d(q.rhs_[i]); h.i(q.num_lps_[i].load(Relaxed) as i64); h.i(q.age_reset_while_locked_[i].load(Relaxed) as i64);
                    h.i(q.is_conflict_[i] as i64); h.i(q.has_synced_[i] as i64);
                }
                for e in &q.prop_rows { h.i(-e.1 as i64); }
                for &a in &q.age_distribution { h.i(a as i64); }
                for c in 0..n {
                    q.get_matrix().for_each_column_entry::<true, _>(c, |row, v| { h.i(row as i64); h.d(v); true });
                    q.get_matrix().for_each_column_entry::<false, _>(c, |row, v| { h.i(row as i64); h.d(v); true });
                }
            }
            writeln!(out, "pool {seed} {step} {op} {} {} {:016x}", g.get_num_cuts(), w.get_num_cuts(), h.0).unwrap();
        }
    }
    save("pool", out);
}

struct Build { lp: HighsLp, cols: Vec<Vec<(i32, f64)>> }
impl Build {
    fn col(&mut self, c: f64, lo: f64, up: f64, integer: bool) -> usize {
        self.lp.col_cost_.push(c); self.lp.col_lower_.push(lo); self.lp.col_upper_.push(up);
        self.lp.integrality_.push(if integer { HighsVarType::kInteger } else { HighsVarType::kContinuous });
        self.cols.push(vec![]);
        self.cols.len() - 1
    }
    fn row(&mut self, lo: f64, up: f64) -> i32 { self.lp.row_lower_.push(lo); self.lp.row_upper_.push(up); self.lp.row_lower_.len() as i32 - 1 }
}

#[test]
fn sep() {
    let dump = std::env::var("DUMP").is_ok();
    let mut out = String::new();
    for seed in 1..=400u64 {
        let mut r = Rng(seed);
        let mut b = Build { lp: HighsLp::default(), cols: vec![] };
        let style = r.below(3);
        let mut vubs: Vec<(i32, i32, f64)> = vec![];
        if style == 0 {
            let nodes = 3 + r.below(6);
            let mut total = 0.;
            let mut dem = vec![0.; nodes as usize];
            for v in 1..nodes as usize { dem[v] = (1 + r.below(9)) as f64; total += dem[v]; }
            for v in 0..nodes as usize { let s = if v != 0 { dem[v] } else { -total }; b.row(s, s); }
            for a in 0..nodes { for c in 0..nodes {
                if a == c || r.below(3) == 0 { continue; }
                let u = if r.below(2) != 0 { total } else { (2 + r.below(12)) as f64 };
                let cx = r.below(4) as f64;
                let x = b.col(cx, 0., kHighsInf, false);
                // arguments of y from the last to the first
                let up = if r.below(4) != 0 { 1. } else { 3. };
                let cy = (3 + r.below(20)) as f64;
                let y = b.col(cy, 0., up, true);
                b.cols[x].push((a, -1.)); b.cols[x].push((c, 1.));
                let i = b.row(-kHighsInf, 0.);
                b.cols[x].push((i, 1.)); b.cols[y].push((i, -u));
            } }
            for v in 0..nodes { let s = b.col(200., 0., kHighsInf, false); b.cols[s].push((v, if v != 0 { 1. } else { -1. })); }
        } else {
            let n = 10 + r.below(60);
            let m = 4 + r.below(20);
            for _ in 0..n {
                let t = r.below(5);
                let up = if t == 0 { 7. } else if t == 1 { 3.5 + r.below(9) as f64 } else { 1. };
                let c = (r.below(41) - 20) as f64;
                b.col(c, 0., up, t != 1);
            }
            for _ in 0..m {
                let (mut sum, mut e) = (0., vec![]);
                let mut j = r.below(5);
                while j < n {
                    let mut v = (1 + r.below(9)) as f64;
                    if style == 2 { v += r.real(); }
                    if r.below(5) == 0 { v = -v; }
                    e.push((j as usize, v));
                    if v > 0. { sum += v * b.lp.col_upper_[j as usize]; }
                    j += 1 + r.below(5);
                }
                let up = (sum * 0.4f64).floor() + 0.5;
                let lo = if r.below(6) == 0 { 0.25 } else { -kHighsInf };
                let k = b.row(lo, up);
                for (j, v) in e { b.cols[j].push((k, v)); }
            }
            for j in 0..n {
                if b.lp.integrality_[j as usize] == HighsVarType::kContinuous && r.below(2) != 0 {
                    let y = r.below(n);
                    if b.lp.integrality_[y as usize] == HighsVarType::kInteger && b.lp.col_upper_[y as usize] == 1. { vubs.push((j, y, b.lp.col_upper_[j as usize])); }
                }
            }
        }
        let Build { mut lp, cols } = b;
        lp.num_col_ = cols.len() as i32; lp.num_row_ = lp.row_lower_.len() as i32;
        lp.a_matrix_.start_ = vec![0];
        for c in &cols { for &(i, v) in c { lp.a_matrix_.index_.push(i); lp.a_matrix_.value_.push(v); } let e = lp.a_matrix_.index_.len() as i32; lp.a_matrix_.start_.push(e); }
        lp.set_matrix_dimensions();
        let mut highs = Highs::new();
        let (solver, mut data) = mip(&mut highs, &lp);
        let data = &mut *data;
        let ok = {
            let inputs = search_inputs!(data, false);
            let view = MipView::Serial(&solver, &inputs);
            data.lps[0].load_model(view, &data.domains[0]).unwrap();
            let result = data.lps[0].resolve_lp(view, &mut data.cutpools[0], LpDomain::Root(&mut data.domains[0]), kHighsInf);
            result.finish(&mut data.domains[0], None) == Status::kOptimal
        };
        let mut h = Hash::new();
        for &v in &data.lps[0].get_solution().col_value { h.d(v); }
        for &v in &data.lps[0].get_solution().row_dual { h.d(v); }
        writeln!(out, "sep {seed} style {style} ok {} lp {:016x} iters {}", ok as i32, if ok { h.0 } else { 0 }, data.lps[0].get_num_lp_iterations()).unwrap();
        if !ok { continue; }
        for &(j, y, u) in &vubs { data.implications.add_vub(&data.domains[0], j, y, u, 0., -1); }
        let plan = search_plan!(data);
        let view = CutView::Serial(&solver, &plan, &data.progress, 0);
        let mut t = HighsTransformedLp::new(view, &data.nodequeue, &data.cutpools[0], &data.lps[0],
            &mut SeparationInput::Serial(&mut data.implications), &mut data.domains[0], None, &data.cliquetable);
        if data.domains[0].infeasible() { writeln!(out, "sep {seed} infeasible").unwrap(); continue; }
        let lp_rel = &mut data.lps[0];
        let mut agg = HighsLpAggregator::new(lp_rel);
        let mut updates = CliqueUpdates { parallel: false, upper_limit: kHighsInf, debug_solution: &data.debug_solution, nodequeue: &mut data.nodequeue, pruned_treeweight: &mut data.pruned_treeweight };
        let mut sd = SeparatorDomain { solver: view, global: &mut data.domains[0], global_pool: None,
            serial: Some(SerialCliques { updates: &mut updates, table: &mut data.cliquetable, implications: &mut data.implications, master: None }) };
        let mut seps: Vec<Box<dyn Separator + Send>> = vec![Box::new(HighsTableauSeparator::new(&solver)), Box::new(HighsPathSeparator::new(&solver)), Box::new(HighsModkSeparator::new(&solver)), Box::new(HighsNetworkCutSeparator::new(&solver))];
        let mut shown = 0;
        for (k, s) in seps.iter_mut().enumerate() {
            let p = &mut data.cutpools[0];
            s.run(lp_rel, &mut agg, &mut t, &mut sd, p);
            let mut g = Hash::new();
            for c in 0..p.get_num_cuts() {
                let (ci, cv) = p.get_cut(c);
                let rhs = p.get_rhs()[c as usize];
                g.d(rhs); g.i(p.cut_is_integral(c) as i64);
                for (&j, &v) in ci.iter().zip(cv) { g.i(j as i64); g.d(v); }
                if dump && c >= shown {
                    write!(out, " cut {c} rhs {:016x}:", rhs.to_bits()).unwrap();
                    for (&j, &v) in ci.iter().zip(cv) { write!(out, " {j} {:016x}", v.to_bits()).unwrap(); }
                    writeln!(out).unwrap();
                }
            }
            shown = p.get_num_cuts();
            writeln!(out, "sep {seed} {k} cuts {shown} {:016x}", g.0).unwrap();
        }
    }
    save("sep", out);
}
