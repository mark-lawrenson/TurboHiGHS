//! Port of `highs/mip/HighsNetworkCutSeparator.cpp`, `highs/mip/HighsNetworkCutSeparator.h`:
//! directed cut-set inequalities on a fixed-charge network embedded in the
//! model, separated at the root by maximum flow.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::io::highs_io::highs_log_dev;
use crate::lp_data::h_const::{kHighsInf, HighsLogType};
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kNetworkSepaString, CutView, HighsSeparator, Separator, SeparatorDomain};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::std_algo;

const kOutside: HighsInt = -2;
const kFlowEps: f64 = 1e-9;
const kInfCap: f64 = 1e30;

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

/// Dinic's maximum flow with double capacities, stopped once the flow reaches
/// a limit.
#[derive(Default)]
struct MaxFlow {
    first: Vec<HighsInt>,
    next: Vec<HighsInt>,
    to: Vec<HighsInt>,
    cap: Vec<f64>,
    level: Vec<HighsInt>,
    iter: Vec<HighsInt>,
    queue: Vec<HighsInt>,
    stack: Vec<HighsInt>,
}

impl MaxFlow {
    fn reset(&mut self, n: usize) {
        self.first.clear();
        self.first.resize(n, -1);
        self.next.clear();
        self.to.clear();
        self.cap.clear();
    }

    fn add_edge(&mut self, u: HighsInt, v: HighsInt, c: f64) -> HighsInt {
        let e = self.to.len() as HighsInt;
        self.to.push(v);
        self.cap.push(c);
        self.next.push(self.first[u as usize]);
        self.first[u as usize] = e;
        self.to.push(u);
        self.cap.push(0.0);
        self.next.push(self.first[v as usize]);
        self.first[v as usize] = e + 1;
        e
    }

    fn bfs(&mut self, s: HighsInt, t: HighsInt) -> bool {
        self.level.clear();
        self.level.resize(self.first.len(), -1);
        self.queue.clear();
        self.queue.push(s);
        self.level[s as usize] = 0;
        let mut k = 0;
        while k < self.queue.len() {
            let u = self.queue[k] as usize;
            let mut e = self.first[u];
            while e != -1 {
                let edge = e as usize;
                let to = self.to[edge] as usize;
                if self.cap[edge] > kFlowEps && self.level[to] < 0 {
                    self.level[to] = self.level[u] + 1;
                    self.queue.push(to as HighsInt);
                }
                e = self.next[edge];
            }
            k += 1;
        }
        self.level[t as usize] >= 0
    }

    fn run(&mut self, s: HighsInt, t: HighsInt, limit: f64) -> f64 {
        let mut flow = 0.0;
        while flow < limit - kFlowEps && self.bfs(s, t) {
            self.iter.clone_from(&self.first);
            // iterative depth-first search; stack holds the edges of the path
            self.stack.clear();
            let mut u = s;
            while flow < limit - kFlowEps {
                if u == t {
                    let mut push = limit - flow;
                    for &e in &self.stack {
                        push = min_f(push, self.cap[e as usize]);
                    }
                    for &e in &self.stack {
                        self.cap[e as usize] -= push;
                        self.cap[(e ^ 1) as usize] += push;
                    }
                    flow += push;
                    // restart from the first saturated edge
                    let mut k = 0;
                    while k < self.stack.len() && self.cap[self.stack[k] as usize] > kFlowEps {
                        k += 1;
                    }
                    self.stack.truncate(k);
                    u = if k == 0 { s } else { self.to[self.stack[k - 1] as usize] };
                    continue;
                }
                let mut e = self.iter[u as usize];
                while e != -1
                    && !(self.cap[e as usize] > kFlowEps
                        && self.level[self.to[e as usize] as usize] == self.level[u as usize] + 1)
                {
                    e = self.next[e as usize];
                }
                self.iter[u as usize] = e;
                if e != -1 {
                    self.stack.push(e);
                    u = self.to[e as usize];
                    continue;
                }
                // dead end
                self.level[u as usize] = -1;
                let Some(back) = self.stack.pop() else { break };
                u = self.to[(back ^ 1) as usize];
                self.iter[u as usize] = self.next[self.iter[u as usize] as usize];
            }
        }
        flow
    }
}

#[derive(Clone, Copy)]
struct Vub {
    /// integer column
    y: HighsInt,
    /// x <= u y
    u: f64,
    /// the bound row
    row: HighsInt,
    /// coefficient of x in that row
    a: f64,
    /// |coefficient of y| in that row
    b: f64,
}

#[derive(Clone, Copy)]
struct Arc {
    col: HighsInt,
    /// node id, or outside
    tail: HighsInt,
    head: HighsInt,
    /// index into vubs, or -1
    vub: HighsInt,
}

struct Cut {
    inds: Vec<HighsInt>,
    vals: Vec<f64>,
    integral: bool,
}

/// Finds flow conservation rows (all coefficients of one magnitude) and
/// variable upper bound rows x <= u y on integer y once, on the presolved
/// model. At the root it takes, for each demand (or supply) node, a minimum
/// cut of the network whose arc capacities are min(u, d) y* in the LP
/// solution. Each cut's node set gives an aggregated row from which the
/// inequality sum_y min(cap_y, D) / D y >= 1 is derived exactly, so a cut is
/// valid whatever rows the detector missed. Does nothing when no network is
/// found, at nodes, and in sub-MIPs, and stops for the rest of the root after
/// a round that finds no violated cut. The first round adds its cuts only if
/// they can close most of the gap (see worthwhile); otherwise the separator
/// stops there without having changed anything.
pub struct HighsNetworkCutSeparator {
    base: HighsSeparator,
    detected: bool,
    found: bool,
    first_round: bool,
    num_nodes: HighsInt,
    /// node id -> row
    node_row: Vec<HighsInt>,
    /// node id -> +1 / -1
    orient: Vec<i32>,
    /// node id -> coefficient magnitude
    scale: Vec<f64>,
    /// node id -> oriented right-hand side
    demand: Vec<f64>,
    /// node id
    is_equation: Vec<bool>,
    /// column -> index into vubs, or -1
    vub_of_col: Vec<HighsInt>,
    vubs: Vec<Vub>,
    arcs: Vec<Arc>,
    rotation: [HighsInt; 2],

    // workspace
    agg: Vec<f64>,
    touched: Vec<HighsInt>,
}

/// The C++ lambda `find`: the root of i and the parity of i relative to it,
/// compressing the path
fn find(parent: &mut [HighsInt], parity: &mut [HighsInt], i: HighsInt) -> (HighsInt, HighsInt) {
    let mut r = i;
    let mut p = 0;
    while parent[r as usize] != r {
        p ^= parity[r as usize];
        r = parent[r as usize];
    }
    let mut pi = p;
    let mut v = i;
    while parent[v as usize] != v {
        let nextv = parent[v as usize];
        let pv = parity[v as usize];
        parent[v as usize] = r;
        parity[v as usize] = pi;
        pi ^= pv;
        v = nextv;
    }
    (r, p)
}

impl HighsNetworkCutSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsNetworkCutSeparator {
        HighsNetworkCutSeparator {
            base: HighsSeparator::new(mipsolver, kNetworkSepaString),
            detected: false,
            found: false,
            first_round: true,
            num_nodes: 0,
            node_row: Vec::new(),
            orient: Vec::new(),
            scale: Vec::new(),
            demand: Vec::new(),
            is_equation: Vec::new(),
            vub_of_col: Vec::new(),
            vubs: Vec::new(),
            arcs: Vec::new(),
            rotation: [0, 0],
            agg: Vec::new(),
            touched: Vec::new(),
        }
    }

    fn detect(&mut self, mipsolver: CutView<'_>, dom: &HighsDomain) {
        self.detected = true;
        self.found = false;
        let model = mipsolver.model();
        let mipdata = mipsolver.plan();
        let m = model.num_row_ as usize;
        let n = model.num_col_ as usize;
        if m == 0 || n == 0 || !model.a_matrix_.is_colwise() {
            return;
        }
        if mipdata.ar_start_.len() != m + 1 {
            return;
        }
        let (ar_start, ar_index, ar_value) = (mipdata.ar_start_, mipdata.ar_index_, mipdata.ar_value_);
        let row_range = |i: usize| ar_start[i] as usize..ar_start[i + 1] as usize;
        let rl = &model.row_lower_;
        let ru = &model.row_upper_;

        // Node rows: every coefficient of one magnitude; equations, or one-sided
        // rows oriented to read >= rhs.
        let mut cand = vec![false; m];
        let mut row_scale = vec![1.0; m];
        let mut forced: Vec<i32> = vec![0; m];
        for i in 0..m {
            if row_range(i).len() < 2 {
                continue;
            }
            let mut amin = kHighsInf;
            let mut amax = 0.0;
            for k in row_range(i) {
                let a = ar_value[k].abs();
                amin = min_f(amin, a);
                amax = max_f(amax, a);
            }
            if amax > amin * (1. + 1e-9) {
                continue;
            }
            let eq = rl[i] == ru[i];
            let ge = rl[i] > -kHighsInf && ru[i] == kHighsInf;
            let le = ru[i] < kHighsInf && rl[i] == -kHighsInf;
            if !(eq || ge || le) {
                continue;
            }
            cand[i] = true;
            row_scale[i] = amax;
            forced[i] = if eq { 0 } else if ge { 1 } else { -1 };
        }

        // Orientations: a column in two node rows wants opposite oriented signs.
        // Union-find with parity; a contradiction marks the column bad.
        let mut parent: Vec<HighsInt> = (0..m as HighsInt).collect();
        let mut parity: Vec<HighsInt> = vec![0; m];
        let mut fixv = forced.clone();
        let a = &model.a_matrix_;
        let col_range = |j: usize| a.start_[j] as usize..a.start_[j + 1] as usize;
        let mut bad_col = vec![false; n];
        for j in 0..n {
            let mut cnt = 0;
            let (mut i1, mut i2) = (-1, -1);
            let (mut v1, mut v2) = (0.0, 0.0);
            for k in col_range(j) {
                let i = a.index_[k];
                if !cand[i as usize] {
                    continue;
                }
                if cnt == 0 {
                    i1 = i;
                    v1 = a.value_[k];
                } else if cnt == 1 {
                    i2 = i;
                    v2 = a.value_[k];
                }
                cnt += 1;
            }
            if cnt > 2 {
                bad_col[j] = true;
                continue;
            }
            if cnt != 2 {
                continue;
            }
            let want = ((v1 > 0.) == (v2 > 0.)) as HighsInt;
            let (r1, p1) = find(&mut parent, &mut parity, i1);
            let (r2, p2) = find(&mut parent, &mut parity, i2);
            if r1 == r2 {
                if (p1 ^ p2) != want {
                    bad_col[j] = true;
                }
                continue;
            }
            let np2 = p1 ^ want ^ p2;
            let sign = if np2 != 0 { -1 } else { 1 };
            let f1 = fixv[r1 as usize];
            let f2 = fixv[r2 as usize];
            if f1 != 0 && f2 != 0 && f2 != f1 * sign {
                bad_col[j] = true;
                continue;
            }
            parent[r2 as usize] = r1;
            parity[r2 as usize] = np2;
            if f1 == 0 && f2 != 0 {
                fixv[r1 as usize] = f2 * sign;
            }
        }
        let mut o: Vec<i32> = vec![0; m];
        for i in 0..m {
            if !cand[i] {
                continue;
            }
            let (r, p) = find(&mut parent, &mut parity, i as HighsInt);
            let fix = fixv[r as usize];
            o[i] = (if fix != 0 { fix } else { 1 }) * (if p != 0 { -1 } else { 1 });
            if forced[i] != 0 && o[i] != forced[i] {
                cand[i] = false;
                o[i] = 0;
            }
        }

        // Variable upper bound rows: sum_k a_k x_k - b y <= 0, y integer, all
        // columns nonnegative.
        self.vub_of_col.clear();
        self.vub_of_col.resize(n, -1);
        self.vubs.clear();
        for i in 0..m {
            if cand[i] || row_range(i).len() < 2 {
                continue;
            }
            for sgn in [1.0, -1.0] {
                let rhs = if sgn > 0. { ru[i] } else { -rl[i] };
                if rhs == kHighsInf || rhs.abs() > 1e-12 {
                    continue;
                }
                let mut num_neg = 0;
                let mut y: HighsInt = -1;
                let mut b = 0.0;
                let mut ok = true;
                for k in row_range(i) {
                    let j = ar_index[k];
                    let v = sgn * ar_value[k];
                    if dom.col_lower_[j as usize] < 0. {
                        ok = false;
                    }
                    if v < 0. {
                        num_neg += 1;
                        y = j;
                        b = -v;
                    }
                }
                if !ok || num_neg != 1 || !mipsolver.is_col_integral(y) {
                    continue;
                }
                for k in row_range(i) {
                    let j = ar_index[k];
                    if j == y {
                        continue;
                    }
                    let a = sgn * ar_value[k];
                    let u = b / a;
                    let v = &mut self.vub_of_col[j as usize];
                    if *v == -1 || u < self.vubs[*v as usize].u {
                        *v = self.vubs.len() as HighsInt;
                        self.vubs.push(Vub { y, u, row: i as HighsInt, a, b });
                    }
                }
            }
        }

        // Nodes and arcs
        let mut node_of_row: Vec<HighsInt> = vec![-1; m];
        self.node_row.clear();
        self.orient.clear();
        self.scale.clear();
        self.demand.clear();
        self.is_equation.clear();
        let mut any_demand = false;
        for i in 0..m {
            if !cand[i] {
                continue;
            }
            node_of_row[i] = self.node_row.len() as HighsInt;
            self.node_row.push(i as HighsInt);
            self.orient.push(o[i]);
            self.scale.push(row_scale[i]);
            let d = (if o[i] > 0 { rl[i] } else { -ru[i] }) / row_scale[i];
            self.demand.push(d);
            self.is_equation.push(rl[i] == ru[i]);
            if d.abs() > 1e-9 {
                any_demand = true;
            }
        }
        self.num_nodes = self.node_row.len() as HighsInt;
        self.arcs.clear();
        let mut internal_vub = 0;
        for j in 0..n {
            if bad_col[j] {
                continue;
            }
            let mut tail = kOutside;
            let mut head = kOutside;
            let mut in_net = false;
            for k in col_range(j) {
                let i = a.index_[k] as usize;
                if !cand[i] {
                    continue;
                }
                in_net = true;
                if o[i] as f64 * a.value_[k] > 0. {
                    head = node_of_row[i];
                } else {
                    tail = node_of_row[i];
                }
            }
            if !in_net {
                continue;
            }
            let vub = self.vub_of_col[j];
            self.arcs.push(Arc { col: j as HighsInt, tail, head, vub });
            if tail >= 0 && head >= 0 && vub != -1 {
                internal_vub += 1;
            }
        }
        self.found = self.num_nodes >= 5 && internal_vub >= 5 && any_demand;
        highs_log_dev(
            &mipsolver.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Network cut-set separator: {}, {} node rows, {} arcs, {} fixed-charge arcs inside\n",
                if self.found { "network found" } else { "no network" },
                self.num_nodes,
                self.arcs.len(),
                internal_vub
            ),
        );
        if self.found {
            self.agg.clear();
            self.agg.resize(n, 0.0);
            self.touched.clear();
        }
    }

    fn cut_from_set(
        &mut self,
        mipsolver: CutView<'_>,
        dom: &HighsDomain,
        node_set: &[HighsInt],
        flip: i32,
        x: &[f64],
        cuts: &mut Vec<Cut>,
    ) -> bool {
        let mipdata = mipsolver.plan();
        if flip < 0 && node_set.iter().any(|&v| !self.is_equation[v as usize]) {
            return false;
        }
        let mut b = 0.0;
        // How far D moves when every row and bound used is violated by one unit
        let mut slack = 0.0;
        for &v in node_set {
            let v = v as usize;
            let i = self.node_row[v] as usize;
            let w = (flip * self.orient[v]) as f64;
            b += flip as f64 * self.demand[v];
            slack += 1.0 / self.scale[v];
            for k in mipdata.ar_start_[i] as usize..mipdata.ar_start_[i + 1] as usize {
                let j = mipdata.ar_index_[k];
                let agg = &mut self.agg[j as usize];
                if *agg == 0.0 {
                    self.touched.push(j);
                }
                // Divide rather than multiply by 1 / scale: a coefficient equal to
                // the scale of its row then gives exactly 1, and a flow between two
                // nodes of the set cancels to exactly zero
                *agg += w * (mipdata.ar_value_[k] / self.scale[v]);
                if *agg == 0.0 {
                    *agg = 1e-300; // keep it marked as touched
                }
            }
        }
        // inflow >= D; inflow of each integer y bounded by ycap[y] * y
        let mut demand = b;
        let mut ok = true;
        let mut ycap: Vec<(HighsInt, f64)> = Vec::new(); // (column, capacity)
        let mut group_max: Vec<(HighsInt, f64)> = Vec::new(); // (vub index, max c/a)
        let mut group_sum: Vec<f64> = Vec::new();
        for &col in &self.touched {
            let j = col as usize;
            let c = self.agg[j];
            self.agg[j] = 0.0;
            if !ok || c.abs() <= 1e-300 {
                continue;
            }
            slack += c.abs();
            // The coefficients of a node row may differ by 1e-9, so a flow inside the
            // set can keep a small coefficient. Its bound can be large enough for the
            // term to serve the demand, so it counts like any other. Taken at its own
            // bound it needs no integer column in the cut.
            if c > 0. && c <= 1e-9 && dom.col_upper_[j] < kHighsInf {
                demand -= c * dom.col_upper_[j];
                continue;
            }
            if c < 0. {
                if dom.col_lower_[j] == -kHighsInf {
                    ok = false;
                    continue;
                }
                demand += -c * dom.col_lower_[j];
                continue;
            }
            let vi = self.vub_of_col[j];
            if vi != -1 {
                // group by the bound row and its y
                let vub = self.vubs[vi as usize];
                let g = group_max
                    .iter()
                    .position(|group| {
                        let other = &self.vubs[group.0 as usize];
                        other.row == vub.row && other.y == vub.y
                    })
                    .unwrap_or_else(|| {
                        group_max.push((vi, 0.0));
                        group_sum.push(0.0);
                        group_max.len() - 1
                    });
                group_max[g].1 = max_f(group_max[g].1, c / vub.a);
                group_sum[g] += c * vub.u;
                continue;
            }
            if mipsolver.is_col_integral(col) && dom.col_upper_[j] < kHighsInf && dom.col_lower_[j] >= 0. {
                ycap.push((col, c));
                continue;
            }
            if dom.col_upper_[j] == kHighsInf {
                ok = false;
                continue;
            }
            demand -= c * dom.col_upper_[j];
        }
        self.touched.clear();
        if !ok {
            return false;
        }
        for (group, &sum) in group_max.iter().zip(&group_sum) {
            let v = &self.vubs[group.0 as usize];
            slack += group.1;
            ycap.push((v.y, min_f(group.1 * v.b, sum)));
        }
        // A point with every y at zero may miss D by the feasibility tolerance of
        // each row and bound and still count as feasible, so D has to be well above
        // that.
        if demand <= mipsolver.progress().feastol * max_f(10.0 * slack, b.abs()) || ycap.is_empty() {
            return false;
        }
        std_algo::sort(&mut ycap);
        let mut inds: Vec<HighsInt> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        let mut lhs = 0.0;
        let mut integral = true;
        for &(col, capacity) in &ycap {
            if inds.last() == Some(&col) {
                *vals.last_mut().unwrap() -= capacity; // accumulate capacity, scaled below
                continue;
            }
            inds.push(col);
            vals.push(-capacity);
        }
        for (&col, val) in inds.iter().zip(&mut vals) {
            let coef = min_f(-*val, demand) / demand;
            if coef < 1e-6 {
                return false;
            }
            if coef != 1.0 {
                integral = false;
            }
            *val = -coef;
            lhs += coef * x[col as usize];
        }
        if lhs >= 1.0 - 1e-4 {
            return false;
        }
        cuts.push(Cut { inds, vals, integral });
        true
    }

    /// Whether the cuts are worth their change of the search path. A cut set
    /// raises the bound only at a node the LP serves with too little fixed
    /// charge, and only through the arcs' integer columns. So most of the nodes
    /// tested must have given a new violated cut, and most of the LP's
    /// fractional integers must be on arcs of the network.
    fn worthwhile(&self, mipsolver: CutView<'_>, lp_relaxation: &HighsLpRelaxation, num_targets: HighsInt, num_short: HighsInt) -> bool {
        let mut on_arc = vec![false; mipsolver.num_col() as usize];
        for a in &self.arcs {
            if a.vub != -1 {
                on_arc[self.vubs[a.vub as usize].y as usize] = true;
            } else if mipsolver.is_col_integral(a.col) {
                on_arc[a.col as usize] = true;
            }
        }
        let fractional = lp_relaxation.get_fractional_integers();
        let num_on_arc = fractional.iter().filter(|f| on_arc[f.0 as usize]).count();
        let open = num_short > 0 && 2 * num_short >= num_targets && 2 * num_on_arc >= fractional.len();
        highs_log_dev(
            &mipsolver.options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Network cut-set separator: gate {}, {} of {} nodes short, {} of {} fractional integers on arcs\n",
                if open { "open" } else { "shut" },
                num_short,
                num_targets,
                num_on_arc,
                fractional.len()
            ),
        );
        open
    }
}

impl Separator for HighsNetworkCutSeparator {
    fn base(&self) -> &HighsSeparator {
        &self.base
    }
    fn base_mut(&mut self) -> &mut HighsSeparator {
        &mut self.base
    }

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        _lp_aggregator: &mut HighsLpAggregator,
        _trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        cutpool: &mut HighsCutPool,
    ) {
        let mipsolver = domain.solver;
        let dom = mipsolver.master_domain(domain.global);
        // Root only, and not in sub-MIPs. The root separates with its own
        // HighsSeparation, whose first call comes before the root LP solution is
        // stored; an instance first called later belongs to a node search and stays
        // off.
        if !self.detected {
            if mipsolver.submip() || !mipsolver.plan().rootlpsol.is_empty() {
                self.detected = true;
                self.found = false;
                return;
            }
            self.detect(mipsolver, dom);
        }
        if !self.found {
            return;
        }

        let x = &lp_relaxation.get_solution().col_value;
        if (x.len() as HighsInt) < mipsolver.num_col() {
            return;
        }
        let num_nodes = self.num_nodes;
        let source = num_nodes;
        let out = num_nodes + 1;
        let num_arcs = self.arcs.len();
        // bounded work per call: at most about 2e7 arc visits per direction
        let max_targets: HighsInt = ((2e7 / (num_arcs as HighsInt + num_nodes).max(1) as f64) as HighsInt).min(300).max(10);

        let mut mf = MaxFlow::default();
        let mut cuts: Vec<Cut> = Vec::new();
        let mut num_targets: HighsInt = 0;
        let mut num_short: HighsInt = 0;
        let mut seen: BTreeSet<Vec<HighsInt>> = BTreeSet::new();
        let mut node_set: Vec<HighsInt> = Vec::new();
        let mut mark: Vec<bool> = Vec::new();
        for flip in [1, -1] {
            let mut targets: Vec<HighsInt> = Vec::new();
            for v in 0..num_nodes as usize {
                if flip > 0 && self.demand[v] > 1e-9 {
                    targets.push(v as HighsInt);
                }
                if flip < 0 && self.demand[v] < -1e-9 && self.is_equation[v] {
                    targets.push(v as HighsInt);
                }
            }
            if targets.is_empty() {
                continue;
            }
            mf.reset(num_nodes as usize + 2);
            let mut arc_edge: Vec<HighsInt> = Vec::with_capacity(num_arcs);
            for arc in &self.arcs {
                let (mut from, mut to) = if flip > 0 { (arc.tail, arc.head) } else { (arc.head, arc.tail) };
                if from == kOutside {
                    from = out;
                }
                if to == kOutside {
                    to = out;
                }
                arc_edge.push(if from == to { -1 } else { mf.add_edge(from, to, 0.0) });
            }
            mf.add_edge(source, out, kInfCap);
            for v in 0..num_nodes as usize {
                let src = if flip > 0 { self.demand[v] < -1e-9 } else { self.demand[v] > 1e-9 || !self.is_equation[v] };
                if src {
                    mf.add_edge(source, v as HighsInt, kInfCap);
                }
            }
            let zero_cap = mf.cap.clone();

            let rot = self.rotation[if flip > 0 { 0 } else { 1 }];
            let count = max_targets.min(targets.len() as HighsInt);
            num_targets += count;
            for q in 0..count {
                let t = targets[(rot + q) as usize % targets.len()];
                let d = self.demand[t as usize].abs();
                mf.cap.clone_from(&zero_cap);
                for (a, &edge) in self.arcs.iter().zip(&arc_edge) {
                    if edge < 0 {
                        continue;
                    }
                    let col = a.col as usize;
                    let c = if a.vub != -1 {
                        let vub = &self.vubs[a.vub as usize];
                        min_f(vub.u, d) * max_f(x[vub.y as usize], 0.0)
                    } else if mipsolver.is_col_integral(a.col) && dom.col_upper_[col] < kHighsInf {
                        min_f(1.0, d) * max_f(x[col], 0.0)
                    } else if dom.col_upper_[col] < kHighsInf {
                        min_f(dom.col_upper_[col], d)
                    } else {
                        kInfCap
                    };
                    mf.cap[edge as usize] = if c >= kInfCap { kInfCap } else { c / d };
                }
                let flow = mf.run(source, t, 1.0);
                if flow >= 1.0 - 1e-6 {
                    continue;
                }
                let num_cuts_before = cuts.len();
                // front cut: nodes not reachable from the source; back cut: nodes
                // reaching t
                for side in 0..2 {
                    mark.clear();
                    mark.resize(num_nodes as usize + 2, false);
                    let start = if side == 0 { source } else { t };
                    mf.queue.clear();
                    mf.queue.push(start);
                    mark[start as usize] = true;
                    let mut h = 0;
                    while h < mf.queue.len() {
                        let u = mf.queue[h] as usize;
                        let mut e = mf.first[u];
                        while e != -1 {
                            let w = mf.to[e as usize];
                            let residual = if side == 0 { mf.cap[e as usize] } else { mf.cap[(e ^ 1) as usize] };
                            if residual > kFlowEps && !mark[w as usize] {
                                mark[w as usize] = true;
                                mf.queue.push(w);
                            }
                            e = mf.next[e as usize];
                        }
                        h += 1;
                    }
                    node_set.clear();
                    for v in 0..num_nodes {
                        if (side == 0) != mark[v as usize] {
                            node_set.push(v);
                        }
                    }
                    if node_set.binary_search(&t).is_err() {
                        continue;
                    }
                    let mut key = node_set.clone();
                    key.push(flip);
                    if !seen.insert(key) {
                        continue;
                    }
                    self.cut_from_set(mipsolver, dom, &node_set, flip, x, &mut cuts);
                }
                if cuts.len() > num_cuts_before {
                    num_short += 1;
                }
            }
            self.rotation[if flip > 0 { 0 } else { 1 }] = (rot + count) % targets.len() as HighsInt;
        }
        if self.first_round {
            self.first_round = false;
            if !self.worthwhile(mipsolver, lp_relaxation, num_targets, num_short) {
                self.found = false;
                return;
            }
        }
        for cut in &mut cuts {
            domain.add_cut(cutpool, &mut cut.inds, &mut cut.vals, -1.0, cut.integral);
        }
        highs_log_dev(
            &mipsolver.options().log_options,
            HighsLogType::kInfo,
            &format!("Network cut-set separator: added {} cuts\n", cuts.len()),
        );
        // A round without a violated cut set ends the separator for this root:
        // later rounds repeat the same maximum flows on a nearly unchanged LP.
        if cuts.is_empty() {
            self.found = false;
        }
    }
}
