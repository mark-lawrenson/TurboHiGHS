//! Port of `mip/HighsNodeQueue.h` and `mip/HighsNodeQueue.cpp`.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::mip::highs_domain::{HighsDomain, Propagation};
use crate::mip::highs_lp_relaxation::StoredBasis;
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_rb_tree::{RbTree, RbTreeLinks};
use crate::util::highs_c_double::std_ldexp;
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::HighsBoundType;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

/// `HighsNodeQueue::BoundNodes`: the open nodes that change one bound of a
/// column. Which they are is only in the nodes themselves: a list for each
/// column took three times their memory, and more time to keep than the few
/// searches through all nodes take
#[derive(Clone, Copy, Debug)]
struct BoundNodes {
    num_nodes: i64,
    /// No open node has a tighter bound: an upper limit of the lower bounds in
    /// col_lower_nodes, and a lower limit of the upper bounds in col_upper_nodes
    tightest: f64,
    /// Where find_loosest_bounds last found a change that is no tighter than the
    /// global bound, or else the loosest change: an open node and the position
    /// in its domchgstack. The next search starts at this node
    loosest_node: i64,
    loosest_pos: HighsInt,
    /// Whether a search through all nodes looks at this bound. After
    /// find_loosest_bounds: whether all open nodes have a tighter bound than the
    /// global one, and the loosest of them
    check: bool,
    loosest: f64,
}

impl BoundNodes {
    fn new(unchanged: f64) -> Self {
        BoundNodes { num_nodes: 0, tightest: unchanged, loosest_node: 0, loosest_pos: 0, check: false, loosest: 0.0 }
    }

    /// `std::max` or `std::min` of the tightest bound and this one.
    fn tighten(&mut self, boundtype: HighsBoundType, boundval: f64) {
        let tighter = match boundtype {
            HighsBoundType::kLower => self.tightest < boundval,
            HighsBoundType::kUpper => boundval < self.tightest,
        };
        if tighter {
            self.tightest = boundval;
        }
    }
}

const BOUND_TYPES: [HighsBoundType; 2] = [HighsBoundType::kLower, HighsBoundType::kUpper];

fn loosest_bound(boundtype: HighsBoundType) -> f64 {
    if boundtype == HighsBoundType::kLower { -kHighsInf } else { kHighsInf }
}

/// `std::max` for doubles: the first argument unless it is less than the second.
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min` for doubles: the first argument unless the second is less.
fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `HighsNodeQueue::OpenNode`.
#[derive(Debug)]
pub struct OpenNode {
    pub domchgstack: Vec<HighsDomainChange>,
    pub branchings: Vec<HighsInt>,
    pub lower_bound: f64,
    pub estimate: f64,
    pub depth: HighsInt,
    /// mip_warm_install: the basis the node's LP starts from, `None` otherwise
    pub warm_basis: Option<Arc<StoredBasis>>,
    pub lower_links: RbTreeLinks<i64>,
    pub hybrid_estim_links: RbTreeLinks<i64>,
    /// the slot of the node, which the C++ trees take from the link itself
    pub self_index: i64,
}

impl Default for OpenNode {
    fn default() -> Self {
        OpenNode {
            domchgstack: Vec::new(),
            branchings: Vec::new(),
            lower_bound: -kHighsInf,
            estimate: -kHighsInf,
            depth: 0,
            warm_basis: None,
            lower_links: RbTreeLinks::default(),
            hybrid_estim_links: RbTreeLinks::default(),
            self_index: -1,
        }
    }
}

impl OpenNode {
    pub fn new(domchgstack: Vec<HighsDomainChange>, branchings: Vec<HighsInt>, lower_bound: f64, estimate: f64, depth: HighsInt, warm_basis: Option<Arc<StoredBasis>>) -> Self {
        OpenNode { domchgstack, branchings, lower_bound, estimate, depth, warm_basis, ..Default::default() }
    }
}

pub struct HighsNodeQueue {
    pub nodes: Vec<OpenNode>,
    /// `std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>`:
    /// the smallest free slot first. The slots are distinct, so the order in
    /// which they come out does not depend on the heap's layout.
    pub freeslots: BinaryHeap<Reverse<i64>>,
    col_lower_nodes: Vec<BoundNodes>,
    col_upper_nodes: Vec<BoundNodes>,
    /// By position in nodes: whether an open node is there
    is_linked: Vec<bool>,
    pub lower_root: i64,
    pub lower_min: i64,
    pub hybrid_estim_root: i64,
    pub hybrid_estim_min: i64,
    pub suboptimal_root: i64,
    pub suboptimal_min: i64,
    pub num_suboptimal: i64,
    pub optimality_limit: f64,
    pub num_col: HighsInt,
    /// For each column, the bound changes in the nodes that the workers took for
    /// the round, and the columns that have any
    taken_up: Vec<HighsInt>,
    taken_down: Vec<HighsInt>,
    taken_cols: Vec<HighsInt>,
}

impl Default for HighsNodeQueue {
    fn default() -> Self {
        HighsNodeQueue {
            nodes: Vec::new(),
            freeslots: BinaryHeap::new(),
            col_lower_nodes: Vec::new(),
            col_upper_nodes: Vec::new(),
            is_linked: Vec::new(),
            lower_root: -1,
            lower_min: -1,
            hybrid_estim_root: -1,
            hybrid_estim_min: -1,
            suboptimal_root: -1,
            suboptimal_min: -1,
            num_suboptimal: 0,
            optimality_limit: kHighsInf,
            num_col: 0,
            taken_up: Vec::new(),
            taken_down: Vec::new(),
            taken_cols: Vec::new(),
        }
    }
}

impl HighsNodeQueue {
    /// `boundNodes(type, col)`
    fn bound_nodes(&mut self, boundtype: HighsBoundType, col: HighsInt) -> &mut BoundNodes {
        match boundtype {
            HighsBoundType::kLower => &mut self.col_lower_nodes[col as usize],
            HighsBoundType::kUpper => &mut self.col_upper_nodes[col as usize],
        }
    }

    /// Prunes the nodes with a bound beyond the opposite global one
    fn prune_nodes_beyond(&mut self, col_lower: &[f64], col_upper: &[f64], feastol: f64, treeweight: &mut HighsCDouble) {
        // The tolerance is lost in the rounding of a large bound. A node whose
        // bound is only equal to the global one is not infeasible
        let is_beyond = |boundtype: HighsBoundType, col: HighsInt, boundval: f64| {
            if boundtype == HighsBoundType::kLower {
                let ub = col_upper[col as usize];
                boundval >= max(ub + feastol, ub.next_up())
            } else {
                let lb = col_lower[col as usize];
                boundval <= min(lb - feastol, lb.next_down())
            }
        };

        let mut any_beyond = false;
        for i in 0..self.num_col {
            for boundtype in BOUND_TYPES {
                let nodes_of_bound = self.bound_nodes(boundtype, i);
                nodes_of_bound.check = is_beyond(boundtype, i, nodes_of_bound.tightest);
                if !nodes_of_bound.check {
                    continue;
                }
                nodes_of_bound.tightest = loosest_bound(boundtype);
                any_beyond = true;
            }
        }
        if !any_beyond {
            return;
        }

        // The nodes to prune, each with the first column that it is pruned for
        let mut delnodes: Vec<(HighsInt, i64)> = Vec::new();
        for (node, _) in self.is_linked.iter().enumerate().filter(|&(_, &linked)| linked) {
            let mut first_col = kHighsIInf;
            for domchg in &self.nodes[node].domchgstack {
                let bounds = if domchg.boundtype == HighsBoundType::kLower { &mut self.col_lower_nodes } else { &mut self.col_upper_nodes };
                let nodes_of_bound = &mut bounds[domchg.column as usize];
                if !nodes_of_bound.check {
                    continue;
                }
                if is_beyond(domchg.boundtype, domchg.column, domchg.boundval) {
                    first_col = first_col.min(domchg.column);
                } else {
                    nodes_of_bound.tighten(domchg.boundtype, domchg.boundval);
                }
            }
            if first_col != kHighsIInf {
                delnodes.push((first_col, node as i64));
            }
        }

        delnodes.sort_unstable();
        for (_, delnode) in delnodes {
            *treeweight += self.prune_node(delnode);
        }
    }

    /// Finds the bounds that are tighter than the global ones in all open nodes
    fn find_loosest_bounds(&mut self, col_lower: &[f64], col_upper: &[f64]) {
        let is_tighter = |domchg: &HighsDomainChange| match domchg.boundtype {
            HighsBoundType::kLower => domchg.boundval > col_lower[domchg.column as usize],
            HighsBoundType::kUpper => domchg.boundval < col_upper[domchg.column as usize],
        };

        let num_open = self.num_nodes();
        let num_slots = self.nodes.len();
        let Self { nodes, is_linked, col_lower_nodes, col_upper_nodes, .. } = self;
        // `isLinked[node]`: a slot has an entry from its first link on
        let is_linked = |node: usize| is_linked[node];

        // Mostly the change that was found last time is still there, and still no
        // tighter than the global bound
        let last_still_answers = |nodes_of_bound: &BoundNodes, boundtype: HighsBoundType, col: HighsInt| {
            let node = nodes_of_bound.loosest_node as usize;
            if node >= num_slots || !is_linked(node) {
                return false;
            }
            nodes[node].domchgstack.get(nodes_of_bound.loosest_pos as usize).is_some_and(|domchg| {
                domchg.column == col && domchg.boundtype == boundtype && !is_tighter(domchg)
            })
        };

        // The bounds to look for, each with the node at which its search starts.
        // That is where the last answer was: the nodes before it had none, and a
        // search from the first node would read them again
        let mut searches: Vec<(usize, HighsBoundType, usize)> = Vec::new();
        for i in 0..col_lower_nodes.len() {
            for boundtype in BOUND_TYPES {
                let nodes_of_bound =
                    if boundtype == HighsBoundType::kLower { &mut col_lower_nodes[i] } else { &mut col_upper_nodes[i] };
                nodes_of_bound.check = false;
                if nodes_of_bound.num_nodes != num_open || last_still_answers(nodes_of_bound, boundtype, i as HighsInt) {
                    continue;
                }
                nodes_of_bound.loosest = -loosest_bound(boundtype);
                let start = nodes_of_bound.loosest_node as usize;
                searches.push((if start < num_slots { start } else { 0 }, boundtype, i));
            }
        }
        // the searches that start at one node all start before it is read, so
        // their order does not matter
        searches.sort_by_key(|search| search.0);

        let mut num_checks: i64 = 0;
        let mut read_node = |node: usize, lower: &mut [BoundNodes], upper: &mut [BoundNodes], num_checks: &mut i64| {
            if !is_linked(node) {
                return;
            }
            for (pos, domchg) in nodes[node].domchgstack.iter().enumerate() {
                let is_lower = domchg.boundtype == HighsBoundType::kLower;
                let nodes_of_bound = &mut (if is_lower { &mut *lower } else { &mut *upper })[domchg.column as usize];
                if !nodes_of_bound.check {
                    continue;
                }
                let tighter = is_tighter(domchg);
                if tighter
                    && (if is_lower { domchg.boundval >= nodes_of_bound.loosest } else { domchg.boundval <= nodes_of_bound.loosest })
                {
                    continue;
                }
                // If all nodes have a tighter bound, then the loosest becomes the
                // global one, and this change answers the next time
                nodes_of_bound.loosest = domchg.boundval;
                nodes_of_bound.loosest_node = node as i64;
                nodes_of_bound.loosest_pos = pos as HighsInt;
                if tighter {
                    continue;
                }
                nodes_of_bound.check = false;
                *num_checks -= 1;
            }
        };

        let mut next = 0;
        let mut node = 0;
        while node < num_slots {
            if num_checks == 0 {
                if next == searches.len() {
                    return;
                }
                node = searches[next].0;
            }
            while next != searches.len() && searches[next].0 == node {
                let (_, boundtype, col) = searches[next];
                (if boundtype == HighsBoundType::kLower { &mut *col_lower_nodes } else { &mut *col_upper_nodes })[col].check = true;
                num_checks += 1;
                next += 1;
            }
            read_node(node, col_lower_nodes, col_upper_nodes, &mut num_checks);
            node += 1;
        }

        // A bound without an answer can have one before the node where its search
        // started
        let mut end = 0;
        num_checks = 0;
        for &(start, boundtype, col) in &searches {
            let check = (if boundtype == HighsBoundType::kLower { &*col_lower_nodes } else { &*col_upper_nodes })[col].check;
            if !check || start == 0 {
                continue;
            }
            end = start;
            num_checks += 1;
        }
        let mut node = 0;
        while node != end && num_checks != 0 {
            read_node(node, col_lower_nodes, col_upper_nodes, &mut num_checks);
            node += 1;
        }
    }

    fn link_estim(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeHybridEstimRbTree { q: self }.link_by_key(node);
    }
    fn unlink_estim(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeHybridEstimRbTree { q: self }.unlink(node);
    }
    fn link_lower(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeLowerRbTree { q: self }.link_by_key(node);
    }
    fn unlink_lower(&mut self, node: i64) {
        debug_assert!(node != -1);
        NodeLowerRbTree { q: self }.unlink(node);
    }
    fn link_suboptimal(&mut self, node: i64) {
        debug_assert!(node != -1);
        SuboptimalNodeRbTree { q: self }.link_by_key(node);
        self.num_suboptimal += 1;
    }
    fn unlink_suboptimal(&mut self, node: i64) {
        debug_assert!(node != -1);
        SuboptimalNodeRbTree { q: self }.unlink(node);
        self.num_suboptimal -= 1;
    }
    fn link_domchgs(&mut self, node: i64) {
        debug_assert!(node != -1);
        let nu = node as usize;
        if self.is_linked.len() <= nu {
            self.is_linked.resize(nu + 1, false);
        }
        self.is_linked[nu] = true;

        let Self { nodes, col_lower_nodes, col_upper_nodes, .. } = self;
        for domchg in &nodes[nu].domchgstack {
            let bounds = if domchg.boundtype == HighsBoundType::kLower { &mut *col_lower_nodes } else { &mut *col_upper_nodes };
            let nodes_of_bound = &mut bounds[domchg.column as usize];
            nodes_of_bound.num_nodes += 1;
            nodes_of_bound.tighten(domchg.boundtype, domchg.boundval);
        }
    }
    fn unlink_domchgs(&mut self, node: i64) {
        debug_assert!(node != -1);
        self.is_linked[node as usize] = false;

        let Self { nodes, col_lower_nodes, col_upper_nodes, .. } = self;
        for domchg in &nodes[node as usize].domchgstack {
            let bounds = if domchg.boundtype == HighsBoundType::kLower { &mut *col_lower_nodes } else { &mut *col_upper_nodes };
            bounds[domchg.column as usize].num_nodes -= 1;
        }
    }
    fn link(&mut self, node: i64) -> f64 {
        let nu = node as usize;
        if self.nodes[nu].lower_bound > self.optimality_limit {
            debug_assert!(self.nodes[nu].estimate != kHighsInf);
            self.nodes[nu].estimate = kHighsInf;
            self.link_suboptimal(node);
            self.link_domchgs(node);
            return depth_weight(self.nodes[nu].depth);
        }
        self.link_estim(node);
        self.link_lower(node);
        self.link_domchgs(node);
        0.0
    }
    fn unlink(&mut self, node: i64) {
        if self.nodes[node as usize].estimate == kHighsInf {
            self.unlink_suboptimal(node);
        } else {
            self.unlink_estim(node);
            self.unlink_lower(node);
        }
        self.unlink_domchgs(node);
        self.freeslots.push(Reverse(node));
    }

    pub fn set_optimality_limit(&mut self, optimality_limit: f64) {
        self.optimality_limit = optimality_limit;
    }

    pub fn perform_bounding(&mut self, upper_limit: f64) -> f64 {
        let mut max_lb_node = NodeLowerRbTree { q: self }.last();
        if max_lb_node == -1 {
            return 0.0;
        }

        let mut treeweight = HighsCDouble::from(0.0);

        while max_lb_node != -1 {
            if self.nodes[max_lb_node as usize].lower_bound < upper_limit {
                break;
            }
            let next = NodeLowerRbTree { q: self }.predecessor(max_lb_node);
            treeweight += self.prune_node(max_lb_node);
            max_lb_node = next;
        }

        if self.optimality_limit < upper_limit {
            while max_lb_node != -1 {
                let nu = max_lb_node as usize;
                if self.nodes[nu].lower_bound < self.optimality_limit {
                    break;
                }
                let next = NodeLowerRbTree { q: self }.predecessor(max_lb_node);
                debug_assert!(self.nodes[nu].estimate != kHighsInf);
                self.unlink_estim(max_lb_node);
                self.unlink_lower(max_lb_node);
                treeweight += depth_weight(self.nodes[nu].depth);
                self.nodes[nu].estimate = kHighsInf;
                self.link_suboptimal(max_lb_node);
                max_lb_node = next;
            }
        }

        if self.num_suboptimal != 0 {
            max_lb_node = SuboptimalNodeRbTree { q: self }.last();
            while max_lb_node != -1 {
                if self.nodes[max_lb_node as usize].lower_bound < upper_limit {
                    break;
                }
                let next = SuboptimalNodeRbTree { q: self }.predecessor(max_lb_node);
                self.unlink(max_lb_node);
                max_lb_node = next;
            }
        }

        f64::from(treeweight)
    }

    pub fn set_num_col(&mut self, numcol: HighsInt) {
        if self.num_col == numcol {
            return;
        }
        self.num_col = numcol;
        self.col_lower_nodes = vec![BoundNodes::new(-kHighsInf); numcol as usize];
        self.col_upper_nodes = vec![BoundNodes::new(kHighsInf); numcol as usize];
    }

    pub fn emplace_node(&mut self, domchgs: Vec<HighsDomainChange>, branchings: Vec<HighsInt>, lower_bound: f64, estimate: f64, depth: HighsInt, warm_basis: Option<Arc<StoredBasis>>) -> f64 {
        debug_assert!(estimate != kHighsInf);
        let pos: i64;
        let mut node = OpenNode::new(domchgs, branchings, lower_bound, estimate, depth, warm_basis);
        if let Some(Reverse(p)) = self.freeslots.pop() {
            pos = p;
            node.self_index = pos;
            self.nodes[pos as usize] = node;
        } else {
            pos = self.nodes.len() as i64;
            node.self_index = pos;
            self.nodes.push(node);
        }
        self.link(pos)
    }

    /// `popBestNode()`: the C++ returns an rvalue reference to the node in
    /// its slot, which the caller moves from; this moves it out.
    pub fn pop_best_node(&mut self) -> OpenNode {
        let best_node = self.hybrid_estim_min;
        self.unlink(best_node);
        self.take_node(best_node)
    }

    pub fn pop_best_bound_node(&mut self) -> OpenNode {
        let best_bound_node = self.lower_min;
        self.unlink(best_bound_node);
        self.take_node(best_bound_node)
    }

    /// The nodes that the workers take for a round are still open: until
    /// clear_taken() the numbers of nodes per column include them
    pub fn count_as_taken(&mut self, node: &OpenNode) {
        self.taken_up.resize(self.num_col as usize, 0);
        self.taken_down.resize(self.num_col as usize, 0);
        for domchg in &node.domchgstack {
            let taken = if domchg.boundtype == HighsBoundType::kLower { &mut self.taken_up } else { &mut self.taken_down };
            taken[domchg.column as usize] += 1;
            self.taken_cols.push(domchg.column);
        }
    }

    pub fn clear_taken(&mut self) {
        for col in self.taken_cols.drain(..) {
            self.taken_up[col as usize] = 0;
            self.taken_down[col as usize] = 0;
        }
    }

    pub fn num_nodes_up(&self, col: HighsInt) -> i64 {
        let taken = if self.taken_cols.is_empty() { 0 } else { self.taken_up[col as usize] };
        self.col_lower_nodes[col as usize].num_nodes + taken as i64
    }

    pub fn num_nodes_down(&self, col: HighsInt) -> i64 {
        let taken = if self.taken_cols.is_empty() { 0 } else { self.taken_down[col as usize] };
        self.col_upper_nodes[col as usize].num_nodes + taken as i64
    }

    pub fn prune_infeasible_nodes(&mut self, ctx: Propagation<'_>, globaldomain: &mut HighsDomain, feastol: f64) -> f64 {
        let mut treeweight = HighsCDouble::from(0.0);
        loop {
            if globaldomain.infeasible() {
                break;
            }
            let numchgs = globaldomain.get_domain_change_stack().len();
            debug_assert!(self.num_col as usize == globaldomain.col_lower_.len());

            self.prune_nodes_beyond(&globaldomain.col_lower_, &globaldomain.col_upper_, feastol, &mut treeweight);

            if self.num_nodes() == 0 {
                break;
            }

            self.find_loosest_bounds(&globaldomain.col_lower_, &globaldomain.col_upper_);
            // A change can fix other columns through their cliques, so that what
            // was found for them is no longer tighter
            for i in 0..self.num_col {
                let iu = i as usize;
                let lower = self.col_lower_nodes[iu];
                if lower.check && lower.loosest > globaldomain.col_lower_[iu] {
                    globaldomain.change_bound_col(ctx, HighsBoundType::kLower, i, lower.loosest, Reason::unspecified());
                    if globaldomain.infeasible() {
                        break;
                    }
                }

                let upper = self.col_upper_nodes[iu];
                if upper.check && upper.loosest < globaldomain.col_upper_[iu] {
                    globaldomain.change_bound_col(ctx, HighsBoundType::kUpper, i, upper.loosest, Reason::unspecified());
                    if globaldomain.infeasible() {
                        break;
                    }
                }
            }

            globaldomain.propagate(ctx);
            if numchgs == globaldomain.get_domain_change_stack().len() {
                break;
            }
        }
        f64::from(treeweight)
    }

    pub fn prune_node(&mut self, node_id: i64) -> f64 {
        let n = &self.nodes[node_id as usize];
        let treeweight = if n.estimate != kHighsInf { depth_weight(n.depth) } else { 0.0 };
        self.unlink(node_id);
        treeweight
    }

    pub fn get_best_lower_bound(&self) -> f64 {
        let lb = if self.lower_min == -1 { kHighsInf } else { self.nodes[self.lower_min as usize].lower_bound };
        if self.suboptimal_min == -1 {
            return lb;
        }
        // std::min(a, b): `a` unless `b < a`
        let a = self.nodes[self.suboptimal_min as usize].lower_bound;
        if lb < a { lb } else { a }
    }

    pub fn get_best_bound_domchg_stack_size(&self) -> HighsInt {
        let size = if self.lower_min == -1 { kHighsIInf } else { self.nodes[self.lower_min as usize].domchgstack.len() as HighsInt };
        if self.suboptimal_min == -1 {
            return size;
        }
        (self.nodes[self.suboptimal_min as usize].domchgstack.len() as HighsInt).min(size)
    }

    /// `clear()`: everything back to a fresh queue of the same columns, except
    /// that nodes which the workers hold stay counted.
    pub fn clear(&mut self) {
        let old = std::mem::take(self);
        self.set_num_col(old.num_col);
        self.taken_up = old.taken_up;
        self.taken_down = old.taken_down;
        self.taken_cols = old.taken_cols;
    }

    pub fn num_nodes(&self) -> i64 {
        (self.nodes.len() - self.freeslots.len()) as i64
    }

    pub fn num_active_nodes(&self) -> i64 {
        (self.nodes.len() - self.freeslots.len()) as i64 - self.num_suboptimal
    }

    pub fn empty(&self) -> bool {
        self.num_active_nodes() == 0
    }

    /// The C++ `std::move(nodes[node])`: the node's vectors move out, its
    /// numbers stay in the slot.
    fn take_node(&mut self, node: i64) -> OpenNode {
        let n = &mut self.nodes[node as usize];
        let kept = OpenNode {
            lower_bound: n.lower_bound,
            estimate: n.estimate,
            depth: n.depth,
            self_index: n.self_index,
            lower_links: n.lower_links,
            hybrid_estim_links: n.hybrid_estim_links,
            ..Default::default()
        };
        std::mem::replace(n, kept)
    }
}

/// Each tree borrows the queue for one operation. Only node indices survive
/// updates to the other trees.
macro_rules! node_tree {
    ($name:ident, $root:ident, $min:ident, $links:ident, $key:ty, |$n:ident| $getkey:expr) => {
        struct $name<'a> {
            q: &'a mut HighsNodeQueue,
        }
        impl RbTree for $name<'_> {
            type Key = $key;
            type Link = i64;
            fn root_node(&self) -> i64 {
                self.q.$root
            }
            fn set_root_node(&mut self, root: i64) {
                self.q.$root = root;
            }
            fn get_rb_tree_links(&self, node: i64) -> &RbTreeLinks<i64> {
                &self.q.nodes[node as usize].$links
            }
            fn get_rb_tree_links_mut(&mut self, node: i64) -> &mut RbTreeLinks<i64> {
                &mut self.q.nodes[node as usize].$links
            }
            fn get_key(&self, node: i64) -> $key {
                let $n = &self.q.nodes[node as usize];
                $getkey
            }
            fn cached_first(&self) -> Option<i64> {
                Some(self.q.$min)
            }
            fn set_cached_first(&mut self, first: i64) {
                self.q.$min = first;
            }
        }
    };
}

node_tree!(NodeLowerRbTree, lower_root, lower_min, lower_links, (f64, HighsInt, f64, i64), |n| {
    (n.lower_bound, n.domchgstack.len() as HighsInt, n.estimate, n.self_index)
});
node_tree!(NodeHybridEstimRbTree, hybrid_estim_root, hybrid_estim_min, hybrid_estim_links, (f64, HighsInt, i64), |n| {
    const K_LB_WEIGHT: f64 = 0.75;
    const K_ESTIM_WEIGHT: f64 = 0.25;
    (K_LB_WEIGHT * n.lower_bound + K_ESTIM_WEIGHT * n.estimate, -(n.domchgstack.len() as HighsInt), n.self_index)
});
node_tree!(SuboptimalNodeRbTree, suboptimal_root, suboptimal_min, lower_links, (f64, i64), |n| {
    (n.lower_bound, n.self_index)
});

#[inline]
fn depth_weight(depth: HighsInt) -> f64 {
    std_ldexp(1.0, (1 - depth) as i32)
}
