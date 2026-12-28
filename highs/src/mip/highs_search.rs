//! Port of `mip/HighsSearch.h` and `mip/HighsSearch.cpp`.
#![forbid(unsafe_code)]
use crate::util::highs_integers::QuickRound;
use crate::lp_data::h_const::{HighsModelStatus, kHighsIInf, kHighsInf, kHighsOffString, kHighsTiny};
use crate::lp_data::h_struct::HighsSolution;
use crate::lp_data::highs_lp_utils::{calculate_row_values_quad_solution, mip_row_feasible_in_lp};
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_domain::{Propagation, Reason};
use crate::mip::highs_mip_solver_data::MipProgress;
use crate::util::highs_c_double::std_ldexp;
use crate::util::highs_utils::fractionality;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_lp_relaxation::{DualProofTargets, HighsLpRelaxation, LpDomain, Playground, Status, StoredBasis};
use crate::mip::highs_mip_solver_data::{kSolutionSourceBranching, kSolutionSourceEvaluateNode, kSolutionSourceHeuristic};
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::lp_data::h_const::{kHighsOnString, kSolutionStatusFeasible};
use crate::simplex::simplex_const::{kSimplexStrategyDual, kSimplexStrategyPrimal};
use crate::io::highs_io::{HighsLogOptions, c_format_g, highs_log_user};
use crate::lp_data::h_const::HighsLogType;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_mip_worker::{ActiveWorker, MipView};
use crate::mip::highs_node_queue::OpenNode;
use crate::mip::highs_pseudocost::{HighsPseudocost, ScoreDenominators};
use crate::mip::highs_round_end::HighsRoundEnd;
use crate::mip::highs_trials_ahead::{Call, HighsTrialsAhead, Lendable};
use crate::mip::highs_work_clock::HighsWorkClock;
use crate::presolve::highs_symmetry::{HighsSymmetries, StabilizerOrbitWorkspace, StabilizerOrbits};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_random::HighsRandom;
use std::sync::Arc;

/// `HighsSearch::ChildSelectionRule`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChildSelectionRule {
    #[default]
    kUp,
    kDown,
    kRootSol,
    kObj,
    kRandom,
    kBestCost,
    kWorstCost,
    kDisjunction,
    kHybridInferenceCost,
}

/// `HighsSearch::NodeResult`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeResult {
    kBoundExceeding,
    kDomainInfeasible,
    kLpInfeasible,
    kBranched,
    kSubOptimal,
    kOpen,
}

/// `HighsSearch::NodeData`.
#[derive(Clone, Debug)]
pub struct NodeData {
    pub lower_bound: f64,
    pub estimate: f64,
    pub branching_point: f64,
    pub lp_objective: f64,
    pub other_child_lb: f64,
    pub node_basis: Option<Arc<StoredBasis>>,
    pub stabilizer_orbits: Option<Arc<StabilizerOrbits>>,
    pub branchingdecision: HighsDomainChange,
    pub domgchg_stack_pos: HighsInt,
    pub skip_depth_count: u8,
    pub opensubtrees: u8,
}

impl NodeData {
    /// `NodeData(parentlb = -kHighsInf, parentestimate = -kHighsInf,
    /// parentBasis = nullptr, stabilizerOrbits = nullptr)`.
    pub fn new(parentlb: f64, parentestimate: f64, parent_basis: Option<Arc<StoredBasis>>, stabilizer_orbits: Option<Arc<StabilizerOrbits>>) -> Self {
        NodeData {
            lower_bound: parentlb,
            estimate: parentestimate,
            branching_point: 0.0,
            lp_objective: -kHighsInf,
            other_child_lb: parentlb,
            node_basis: parent_basis,
            stabilizer_orbits,
            branchingdecision: HighsDomainChange::new(0.0, -1, HighsBoundType::kLower),
            domgchg_stack_pos: -1,
            skip_depth_count: 0,
            opensubtrees: 2,
        }
    }
}

impl Default for NodeData {
    fn default() -> Self {
        NodeData::new(-kHighsInf, -kHighsInf, None, None)
    }
}

/// `HighsSearch::ReliableFlags` (an unscoped enum).
pub const kUpReliable: i32 = 1;
pub const kDownReliable: i32 = 2;
pub const kReliable: i32 = kDownReliable | kUpReliable;

pub(super) struct SearchStatistics {
    nodes: i64,
    leaves: i64,
    treeweight: HighsCDouble,
    lpiterations: i64,
    heurlpiterations: i64,
    sblpiterations: i64,
    ndroppedsols: HighsInt,
    unproven_bound: f64,
}

impl SearchStatistics {
    pub(super) fn merge(self, progress: &mut MipProgress, pruned: &mut HighsCDouble, heur_iters: &mut i64, sb_iters: &mut i64) {
        progress.num_nodes += self.nodes;
        progress.num_leaves += self.leaves;
        *pruned += self.treeweight;
        progress.total_lp_iterations += self.lpiterations;
        *heur_iters += self.heurlpiterations;
        *sb_iters += self.sblpiterations;
        progress.num_dropped_sols += self.ndroppedsols;
        progress.unproven_bound = smin(progress.unproven_bound, self.unproven_bound);
    }
}

pub struct HighsSearch {
    pub localdom: Lendable<HighsDomain>,
    // RENS and RINS learn branching costs on a private copy.
    heuristic_costs: Option<HighsPseudocost>,
    pub random: HighsRandom,
    pub nnodes: i64,
    pub nleaves: i64,
    pub lpiterations: i64,
    pub heurlpiterations: i64,
    pub sblpiterations: i64,
    pub ndroppedsols: HighsInt,
    /// The least bound of the nodes that were given up without a proof, in the
    /// space of the model
    pub unproven_bound: f64,
    pub upper_limit: f64,
    pub treeweight: HighsCDouble,
    pub inds: Vec<HighsInt>,
    pub vals: Vec<f64>,
    pub depthoffset: HighsInt,
    pub inbranching: bool,
    pub count_tree_weight: bool,

    pub childselrule: ChildSelectionRule,

    pub subrootsol: Vec<f64>,
    pub nodestack: Vec<NodeData>,
    /// buffers of `select_branching_candidate`, kept to reuse their memory
    sb_buffers: SbScores,
    strip: Strip,
    pub stabilizer_orbit_workspace: StabilizerOrbitWorkspace,
    pub reliableatnode: HighsHashTable<HighsInt, i32>,
    /// the trials of select_branching_candidate that threads without a worker solve
    trials_ahead: Option<HighsTrialsAhead>,
    /// mip_warm_install: the basis stash_open_nodes took off the stack
    stashed_basis: Option<Arc<StoredBasis>>,
    /// mip_warm_install: the last basis stashed and its copy with its rows
    carry_source: Option<Arc<StoredBasis>>,
    carried: Option<Arc<StoredBasis>>,
}

impl HighsSearch {
    pub fn new(submip: bool, global: &HighsDomain, propagation: Propagation<'_>) -> Self {
        // Worker searches are created between batches, before the master pools lock.
        debug_assert!(!propagation.state.parallel);
        let localdom = HighsDomain::clone_boxed(global, None);
        let childselrule = if submip { ChildSelectionRule::kHybridInferenceCost } else { ChildSelectionRule::kRootSol };
        Self::from_domain(localdom, propagation, childselrule)
    }

    fn from_domain(mut localdom: Box<HighsDomain>, propagation: Propagation<'_>, childselrule: ChildSelectionRule) -> Self {
        // the infeasibility flag is overwritten and lost when setDomainChangeStack
        // is called. therefore, assert that localdom is not infeasible here.
        debug_assert!(!localdom.infeasible());
        localdom.set_domain_change_stack(propagation, &[]);
        HighsSearch {
            localdom: localdom.into(),
            heuristic_costs: None,
            random: HighsRandom::default(),
            nnodes: 0,
            nleaves: 0,
            lpiterations: 0,
            heurlpiterations: 0,
            sblpiterations: 0,
            ndroppedsols: 0,
            unproven_bound: kHighsInf,
            upper_limit: kHighsInf,
            treeweight: HighsCDouble::from(0.0),
            inds: Vec::new(),
            vals: Vec::new(),
            depthoffset: 0,
            inbranching: false,
            count_tree_weight: true,
            childselrule,
            subrootsol: Vec::new(),
            nodestack: Vec::new(),
            sb_buffers: SbScores::default(),
            strip: Strip::default(),
            stabilizer_orbit_workspace: StabilizerOrbitWorkspace::default(),
            reliableatnode: HighsHashTable::new(),
            trials_ahead: None,
            stashed_basis: None,
            carry_source: None,
            carried: None,
        }
    }

    pub fn branching_var_reliable_at_node_flags(&self, col: HighsInt) -> i32 {
        match self.reliableatnode.find(&col) {
            None => 0,
            Some(&v) => v,
        }
    }

    pub fn branching_var_reliable_at_node(&self, col: HighsInt) -> bool {
        matches!(self.reliableatnode.find(&col), Some(&v) if v == kReliable)
    }

    pub fn mark_branching_var_up_reliable_at_node(&mut self, col: HighsInt) {
        *self.reliableatnode.index_mut(&col) |= kUpReliable;
    }

    pub fn mark_branching_var_down_reliable_at_node(&mut self, col: HighsInt) {
        *self.reliableatnode.index_mut(&col) |= kDownReliable;
    }

    pub fn orbits_valid_in_child_node(&self, worker: &ActiveWorker<'_>, branch_chg: &HighsDomainChange) -> bool {
        let branch_col = branch_chg.column;
        // if the variable is integral or we are in an up branch the stabilizer
        // only stays valid if the column has been stabilized
        let curr_node = self.nodestack.last().unwrap();
        match &curr_node.stabilizer_orbits {
            None => return true,
            Some(o) => {
                if o.orbit_cols.is_empty() || o.is_stabilized(worker.context.plan().symmetries, branch_col) {
                    return true;
                }
            }
        }
        // a down branch stays valid if the variable is binary
        branch_chg.boundtype == HighsBoundType::kUpper && self.localdom.is_global_binary(branch_chg.column)
    }

    pub fn open_child_node(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, boundval: f64, branchpoint: f64, boundtype: HighsBoundType) {
        {
            let currnode = self.nodestack.last_mut().unwrap();
            debug_assert!(currnode.opensubtrees == 2);
            currnode.opensubtrees = 1;
            currnode.branching_point = branchpoint;
            currnode.branchingdecision.column = col;
            currnode.branchingdecision.boundval = boundval;
            currnode.branchingdecision.boundtype = boundtype;
        }
        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack.last().unwrap().branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
        let currnode = self.nodestack.last().unwrap();
        let mut child = NodeData::new(
            currnode.lower_bound,
            currnode.estimate,
            currnode.node_basis.clone(),
            if pass_stabilizer { currnode.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);
    }

    pub(super) fn stash_node_to_processed(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation, lb: f64, estimate: f64, depth: HighsInt) {
        let mut branch_positions: Vec<HighsInt> = Vec::new();
        let domchg_stack = self.localdom.get_reduced_domain_change_stack(&mut branch_positions);
        // mip_warm_install: the basis nearest up the stack
        let mut warm_basis = None;
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        if ms.options().mip_warm_install {
            let nearest = self.nodestack.iter().rev().find_map(|node| node.node_basis.as_ref()).or(self.stashed_basis.as_ref());
            // the nodes of one stash share the copy with their basis's rows
            if nearest.map(Arc::as_ptr) != self.carry_source.as_ref().map(Arc::as_ptr) {
                let nearest = nearest.cloned();
                self.carried = lp.carry_rows(ms.into(), worker.cutpool, nearest.as_ref());
                self.carry_source = nearest;
            }
            warm_basis = self.carried.clone();
        }
        worker.state.processed_nodes
            .push((OpenNode::new(domchg_stack, branch_positions, lb, estimate, depth, warm_basis), self.count_tree_weight));
    }

    pub fn set_rins_neighbourhood(&mut self, worker: &ActiveWorker<'_>, basesol: &[f64], relaxsol: &[f64]) {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let feastol = inputs.progress.feastol;
        let ld = &mut self.localdom;
        for i in 0..ms.num_col() {
            let iu = i as usize;
            if !ms.is_col_integer(i) {
                continue;
            }
            if ld.col_lower_[iu] == ld.col_upper_[iu] {
                continue;
            }
            let intval = (basesol[iu] + 0.5).quick_floor();
            if (relaxsol[iu] - intval).abs() < feastol {
                if ld.col_lower_[iu] < intval {
                    let v = if ld.col_upper_[iu] < intval { ld.col_upper_[iu] } else { intval };
                    ld.change_bound_col(inputs.propagation(), HighsBoundType::kLower, i, v, Reason::unspecified());
                }
                if ld.col_upper_[iu] > intval {
                    let v = if intval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { intval };
                    ld.change_bound_col(inputs.propagation(), HighsBoundType::kUpper, i, v, Reason::unspecified());
                }
            }
        }
    }

    pub fn set_rens_neighbourhood(&mut self, worker: &ActiveWorker<'_>, lpsol: &[f64]) {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let feastol = inputs.progress.feastol;
        let ld = &mut self.localdom;
        for i in 0..ms.num_col() {
            let iu = i as usize;
            if !ms.is_col_integer(i) {
                continue;
            }
            if ld.col_lower_[iu] == ld.col_upper_[iu] {
                continue;
            }
            let downval = (lpsol[iu] + feastol).quick_floor();
            let upval = (lpsol[iu] - feastol).quick_ceil();
            if ld.col_lower_[iu] < downval {
                let v = if ld.col_upper_[iu] < downval { ld.col_upper_[iu] } else { downval };
                ld.change_bound_col(inputs.propagation(), HighsBoundType::kLower, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
            if ld.col_upper_[iu] > upval {
                let v = if upval < ld.col_lower_[iu] { ld.col_lower_[iu] } else { upval };
                ld.change_bound_col(inputs.propagation(), HighsBoundType::kUpper, i, v, Reason::unspecified());
                if ld.infeasible() {
                    return;
                }
            }
        }
    }

    pub fn get_cutoff_bound(&self, worker: &ActiveWorker<'_>) -> f64 {
        // std::min(a, b): `a` unless `b < a`
        let a = worker.get_upper_limit();
        if self.upper_limit < a { self.upper_limit } else { a }
    }

    pub fn check_sol(&self, worker: &ActiveWorker<'_>, sol: &[f64], integerfeasible: &mut bool) -> f64 {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let mut objval = HighsCDouble::from(0.0);
        *integerfeasible = true;
        for i in 0..ms.num_col() {
            objval += HighsCDouble::from(sol[i as usize]) * ms.col_cost(i);
            if !*integerfeasible || !ms.is_col_integer(i) {
                continue;
            }
            if fractionality(sol[i as usize], None) > inputs.progress.feastol {
                *integerfeasible = false;
            }
        }
        f64::from(objval)
    }

    pub fn create_new_node(&mut self) {
        let pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        self.nodestack.push(NodeData::default());
        self.nodestack.last_mut().unwrap().domgchg_stack_pos = pos;
    }

    pub fn cutoff_node(&mut self) {
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
    }

    pub fn branch_downwards(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, newub: f64, branchpoint: f64) {
        self.open_child_node(worker, col, newub, branchpoint, HighsBoundType::kUpper);
    }

    pub fn branch_upwards(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, newlb: f64, branchpoint: f64) {
        self.open_child_node(worker, col, newlb, branchpoint, HighsBoundType::kLower);
    }

    pub fn flip_branching_decision(&mut self, node: &mut NodeData) {
        Self::flip_branching_decision_of(node);
    }

    pub(super) fn heuristic(worker: &ActiveWorker<'_>) -> Self {
        let localdom = HighsDomain::clone_boxed(worker.global, worker.locked_pools());
        let mut search = Self::from_domain(localdom, worker.mipdata().propagation(), ChildSelectionRule::kHybridInferenceCost);
        search.heuristic_costs = Some(worker.pc.clone());
        search
    }

    fn add_bound_exceeding_conflict(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation) {
        if worker.get_upper_limit() != kHighsInf {
            let mut rhs = 0.0;
            let ul = worker.get_upper_limit();
            if lp.compute_dual_proof(worker.context.view(&worker.context.inputs()), worker.cutpool, worker.global, ul, &mut self.inds, &mut self.vals, &mut rhs) {
                if let Some(serial) = &mut worker.context.cliques {
                    serial.extract(worker.global, &self.inds, &self.vals, rhs);
                }
                if worker.global.infeasible() {
                    return;
                }
                self.conflict_from_proof(worker, lp, rhs);
            }
        }
    }

    pub(super) fn reset_local_domain(&mut self, ms: MipView<'_>, local: &HighsCutPool, global: &HighsDomain, lp: &mut HighsLpRelaxation) {
        lp.reset_to_global_domain(ms, local, global);
        self.localdom.assign_from(global, None);
    }

    pub fn get_heuristic_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.heurlpiterations + worker.mipdata().heuristic_lp_iterations
    }

    pub fn get_total_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.lpiterations + worker.mipdata().progress.total_lp_iterations
    }

    pub fn get_local_lp_iterations(&self) -> i64 {
        self.lpiterations
    }

    pub fn get_local_nodes(&mut self) -> &mut i64 {
        &mut self.nnodes
    }

    pub fn get_local_leaves(&mut self) -> &mut i64 {
        &mut self.nleaves
    }

    pub fn get_strong_branching_lp_iterations(&self, worker: &ActiveWorker<'_>) -> i64 {
        self.sblpiterations + worker.mipdata().sb_lp_iterations
    }

    pub fn has_node(&self) -> bool {
        !self.nodestack.is_empty()
    }

    pub fn current_node_pruned(&self) -> bool {
        self.nodestack.last().unwrap().opensubtrees == 0
    }

    pub fn get_current_estimate(&self) -> f64 {
        self.nodestack.last().unwrap().estimate
    }

    pub fn get_current_lower_bound(&self) -> f64 {
        self.nodestack.last().unwrap().lower_bound
    }

    pub fn get_current_depth(&self) -> HighsInt {
        self.nodestack.len() as HighsInt + self.depthoffset
    }

    pub(super) fn stash_open_nodes(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        if self.nodestack.is_empty() {
            return;
        }

        // get the basis of the node highest up in the tree
        let basis = self.nodestack.iter_mut().find_map(|node| node.node_basis.take());

        // the nodes stashed below still start from the basis moved out above
        if worker.context.view(&worker.context.inputs()).options().mip_warm_install {
            self.stashed_basis = basis.clone();
        }

        if self.nodestack.last().unwrap().opensubtrees == 0 {
            self.backtrack(worker, lp, false);
        }

        while !self.nodestack.is_empty() && !self.out_of_time(worker) {
            self.stash_top_node(worker, lp);
            self.backtrack(worker, lp, false);
        }

        if !self.nodestack.is_empty() {
            // The time is up, and to propagate each open node of a deep dive can take
            // much longer than the dive did. The search ends here and needs only a
            // bound for what is left. So one node stands in for all of these: the
            // whole model, with the least of their bounds
            let (lb, estimate) = self.bound_of_open_nodes();
            self.nodestack.clear();
            self.localdom.backtrack_to_global(worker.mipdata().progress.upper_limit);
            if lb < kHighsInf && lb <= self.get_cutoff_bound(worker) {
                worker.state.processed_nodes.push((OpenNode::new(Vec::new(), Vec::new(), lb, estimate, 1, None), false));
            }
        }

        self.stashed_basis = None;
        lp.flush_domain(&mut self.localdom, false);
        if let Some(basis) = basis {
            if basis.row_status.len() as HighsInt == lp.num_rows() {
                lp.set_stored_basis(Some(basis));
            }
            lp.recover_basis();
        }
    }

    /// The least bound and the least estimate of the open nodes on the stack
    fn bound_of_open_nodes(&self) -> (f64, f64) {
        let mut lb = kHighsInf;
        let mut estimate = self.nodestack.last().unwrap().estimate;
        for node in &self.nodestack {
            if node.opensubtrees == 0 {
                continue;
            }
            lb = smin(lb, if node.opensubtrees == 1 { smax(node.lower_bound, node.other_child_lb) } else { node.lower_bound });
            estimate = smin(estimate, node.estimate);
        }
        (lb, estimate)
    }

    pub(super) fn stash_current_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation) {
        self.stash_top_node(worker, lp);
    }

    pub(super) fn take_statistics(&mut self) -> SearchStatistics {
        let stats = SearchStatistics {
            nodes: self.nnodes,
            leaves: self.nleaves,
            treeweight: self.treeweight,
            lpiterations: self.lpiterations,
            heurlpiterations: self.heurlpiterations,
            sblpiterations: self.sblpiterations,
            ndroppedsols: self.ndroppedsols,
            unproven_bound: self.unproven_bound,
        };
        self.reset_statistics();
        stats
    }

    pub fn reset_statistics(&mut self) {
        self.nnodes = 0;
        self.nleaves = 0;
        self.treeweight = HighsCDouble::from(0.0);
        self.lpiterations = 0;
        self.heurlpiterations = 0;
        self.sblpiterations = 0;
        self.ndroppedsols = 0;
        self.unproven_bound = kHighsInf;
    }

    pub(super) fn install_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node: OpenNode) {
        let md = worker.mipdata();
        self.localdom.set_domain_change_stack_with_branching(md.propagation(), md.detect_symmetries, &node.domchgstack, &node.branchings);
        let mut global_symmetries_valid = true;
        if md.global_orbits.is_some() {
            // if global orbits have been computed we check whether they are still
            // valid in this node
            let domchgstack = self.localdom.get_domain_change_stack();
            for &i in self.localdom.get_branching_positions() {
                let ch = domchgstack[i as usize];
                let col = ch.column;
                if md.symmetries.column_position[col as usize] == -1 {
                    continue;
                }
                if !worker.global.is_binary(col) || (ch.boundtype == HighsBoundType::kLower && ch.boundval == 1.0) {
                    global_symmetries_valid = false;
                    break;
                }
            }
        }
        let orbits = if global_symmetries_valid { md.global_orbits.clone() } else { None };
        self.nodestack.push(NodeData::new(node.lower_bound, node.estimate, None, orbits));
        self.subrootsol.clear();
        self.depthoffset = node.depth - 1;
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        if let Some(basis) = &node.warm_basis {
            lp.warm_install(ms, worker.cutpool, worker.global, Some(basis));
        } else {
            lp.cold_install(ms, worker.cutpool, worker.global);
        }
    }

    fn add_infeasible_conflict(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        let mut rhs = 0.0;
        if *lp.get_lp_solver().get_model_status() == HighsModelStatus::kObjectiveBound {
            lp.perform_aging(worker.context.view(&worker.context.inputs()), None, worker.global);
        }
        if lp.compute_dual_inf_proof(worker.global, &mut self.inds, &mut self.vals, &mut rhs) {
            if worker.global.infeasible() {
                return;
            }
            self.conflict_from_proof(worker, lp, rhs);
        }
    }

    pub(super) fn select_branching_candidate(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, max_sb_iters: i64, down_node_lb: &mut f64, up_node_lb: &mut f64) -> HighsInt {
        let mut sb = std::mem::take(&mut self.sb_buffers);
        let helpers = worker.context.plan().trial_helpers;
        let trials = self.trials_ahead.take().or_else(|| helpers.cloned().map(HighsTrialsAhead::new));
        let ahead = trials.map(HighsTrialsAhead::begin);
        let candidate = self.select_branching_candidate_with(worker, lp, max_sb_iters, &mut sb, ahead.as_ref(), down_node_lb, up_node_lb);
        self.trials_ahead = ahead.map(Call::end);
        self.sb_buffers = sb;
        candidate
    }

    fn select_branching_candidate_with(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, max_sb_iters: i64, sb: &mut SbScores, ahead: Option<&Call>, down_node_lb: &mut f64, up_node_lb: &mut f64) -> HighsInt {
        debug_assert!(!lp.get_fractional_integers().is_empty());
        // the C++ holds a reference; only `resolveLp` changes the list, and
        // strong branching solves with `run`
        let fracints: Vec<(HighsInt, f64)> = lp.get_fractional_integers().clone();
        sb.reset(fracints.len(), self.get_current_lower_bound());

        // initialize up and down scores of variables that have a reliable
        // pseudocost so that they do not get evaluated
        let inputs = worker.context.inputs();
        let feastol = inputs.progress.feastol;
        let options = worker.context.view(&inputs).options();
        let best_first = options.mip_best_first_strong_branching;
        for (k, &(col, fracval)) in fracints.iter().enumerate() {
            self.report_integral_value(&options.log_options, col, fracval, feastol);

            let pc = self.pc(worker);
            let mut flags = kReliable;
            if !pc.is_reliable(col) {
                // a direction with enough samples of its own is not tested again
                // because the other one has too few
                flags = self.branching_var_reliable_at_node_flags(col);
                if pc.is_reliable_up(col) {
                    flags |= kUpReliable;
                }
                if pc.is_reliable_down(col) {
                    flags |= kDownReliable;
                }
            }
            if flags & kUpReliable != 0 {
                sb.upscore[k] = pc.get_pseudocost_up(col, fracval);
                sb.upscorereliable[k] = true;
            }
            if flags & kDownReliable != 0 {
                sb.downscore[k] = pc.get_pseudocost_down(col, fracval);
                sb.downscorereliable[k] = true;
            }
        }

        let mut min_score = feastol;
        // Its end, which solves the LP of the node again, ends the work ahead first
        let mut playground = lp.playground(worker, ahead);

        loop {
            let worker = &mut *playground.worker;
            let must_stop = self.get_strong_branching_lp_iterations(worker) >= max_sb_iters || self.check_limits(worker, 0);

            if best_first && !must_stop {
                self.settle_hopeless(worker, &fracints, sb);
            }
            let candidate = self.select_best_score(worker, &fracints, sb, &mut min_score, must_stop, best_first);
            let cu = candidate as usize;

            if (sb.upscorereliable[cu] && sb.downscorereliable[cu]) || must_stop {
                *down_node_lb = sb.downbound[cu];
                *up_node_lb = sb.upbound[cu];
                return candidate;
            }

            let ul = worker.get_upper_limit();
            playground.lp.set_objective_limit(worker.context.view(&worker.context.inputs()), ul);

            let col = fracints[cu].0;
            let pc = self.pc(worker);
            // std::make_pair(downscore, avgInfDown) >= std::make_pair(upscore, avgInfUp)
            let (d0, d1) = (sb.downscore[cu], pc.get_avg_inferences_down(col));
            let (u0, u1) = (sb.upscore[cu], pc.get_avg_inferences_up(col));
            let down_not_less = !(d0 < u0 || (!(u0 < d0) && d1 < u1));
            let upbranch = !(!sb.downscorereliable[cu] && (sb.upscorereliable[cu] || down_not_less));
            if let Some(ahead) = ahead {
                self.ask_ahead(playground.worker, ahead, &fracints, sb, min_score, best_first, cu, upbranch);
            }
            if self.strong_branch(&mut playground, &fracints, sb, candidate, upbranch) {
                return -1;
            }
        }
    }

    /// The lambda `askAhead`: asks for the trials that the loop comes to if the next one
    /// has no effect on other scores: every side without a score, in the order in which
    /// `select_best_score` takes the candidates that have one
    #[allow(clippy::too_many_arguments)]
    fn ask_ahead(
        &self, worker: &ActiveWorker<'_>, ahead: &Call, fracints: &[(HighsInt, f64)], sb: &mut SbScores, min_score: f64,
        best_first: bool, candidate: usize, upbranch: bool,
    ) {
        if !ahead.has_room() {
            return;
        }
        let pc = self.pc(worker);
        let orbits = &self.nodestack.last().unwrap().stabilizer_orbits;
        let untested = |sb: &SbScores, k: usize| {
            (sb.upscore[k] == kHighsInf || sb.downscore[k] == kHighsInf)
                && sb.upscore[k] > min_score
                && sb.downscore[k] > min_score
        };
        // False if no thread is free any more
        let ask_for = |sb: &SbScores, k: usize| {
            let up = sb.upscore[k] == kHighsInf;
            let down = sb.downscore[k] == kHighsInf;
            let (col, fracval) = fracints[k];
            let down_first = down && (!up || pc.get_avg_inferences_down(col) >= pc.get_avg_inferences_up(col));
            [!down_first, down_first].into_iter().all(|upside| {
                if !(if upside { up } else { down }) || (k == candidate && upside == upbranch) {
                    return true;
                }
                let branch = if upside {
                    HighsDomainChange::new(fracval.quick_ceil(), col, HighsBoundType::kLower)
                } else {
                    HighsDomainChange::new(fracval.quick_floor(), col, HighsBoundType::kUpper)
                };
                ahead.ask(branch, orbits.clone().filter(|_| self.orbits_valid_in_child_node(worker, &branch)))
            })
        };
        if !best_first {
            let _ = (0..fracints.len()).filter(|&k| untested(sb, k)).all(|k| ask_for(sb, k));
            return;
        }
        // The best expected score first, and the first candidate of those with equal
        // ones. A heap, since few of them find a thread
        let denominators = pc.get_score_denominators();
        let mut queue = std::mem::take(&mut sb.askqueue);
        queue.clear();
        for (k, &frac) in fracints.iter().enumerate() {
            if untested(sb, k) {
                queue.push(AskEntry(Self::expected_score(pc, &denominators, frac, sb.upscore[k], sb.downscore[k]), k));
            }
        }
        let mut queue = std::collections::BinaryHeap::from(queue);
        while let Some(AskEntry(_, k)) = queue.pop() {
            if !ask_for(sb, k) {
                break;
            }
        }
        sb.askqueue = queue.into_vec();
    }

    /// The score to expect of a candidate that has a side without one. On a tie, finish
    /// the candidate that has one side known
    fn expected_score(pc: &HighsPseudocost, denominators: &ScoreDenominators, frac: (HighsInt, f64), up: f64, down: f64) -> f64 {
        let (up_known, down_known) = (up != kHighsInf, down != kHighsInf);
        let expected = pc.get_score_with(
            denominators,
            frac.0,
            if up_known { up } else { Self::expected_gain(pc, frac, true) },
            if down_known { down } else { Self::expected_gain(pc, frac, false) },
        );
        if up_known || down_known { expected } else { expected - 1e-9 }
    }

    /// The errors that `selectBranchingCandidate` logs for a value that is integral
    /// or beyond the bounds
    fn report_integral_value(&self, log_options: &HighsLogOptions, col: HighsInt, fracval: f64, feastol: f64) {
        let (lower, upper) = (self.localdom.col_lower_[col as usize], self.localdom.col_upper_[col as usize]);
        let lower_residual = (fracval - lower) - feastol;
        let upper_residual = (upper - fracval) - feastol;
        for (ok, relation, limit, bound, sign, name, residual) in [
            (lower_residual > 0.0, "<=", lower + feastol, lower, '+', "lower", lower_residual),
            (upper_residual > 0.0, ">=", upper - feastol, upper, '-', "upper", upper_residual),
        ] {
            if ok {
                continue;
            }
            let g = |value| c_format_g(value, 6);
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "HighsSearch::selectBranchingCandidate Error fracval = {} {relation} {} = {} {sign} {} = localdom.col_{name}_[col] {sign} getFeasTol(): Residual {}\n",
                    g(fracval), g(limit), g(bound), g(feastol), g(residual)
                ),
            );
        }
        debug_assert!(lower_residual > -1e-12 && upper_residual > -1e-12);
    }

    /// The gain that the pseudocosts expect on one side of a candidate
    fn expected_gain(pc: &HighsPseudocost, (col, fracval): (HighsInt, f64), up: bool) -> f64 {
        if up { pc.get_pseudocost_up(col, fracval) } else { pc.get_pseudocost_down(col, fracval) }
    }

    /// With mip_best_first_strong_branching: settles the candidates that would
    /// not beat the best one known on both sides even with a gain well above
    /// what is expected of them, by a margin that shrinks with their samples.
    /// They keep their expected gains and are not tested.
    fn settle_hopeless(&self, worker: &ActiveWorker<'_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores) {
        let pc = self.pc(worker);
        let denominators = pc.get_score_denominators();
        let mut best = -1.0;
        for (k, &(col, _)) in fracints.iter().enumerate() {
            if !sb.upscorereliable[k] || !sb.downscorereliable[k] || sb.upscore[k] == kHighsInf || sb.downscore[k] == kHighsInf {
                continue;
            }
            best = smax(best, pc.get_score_with(&denominators, col, sb.upscore[k], sb.downscore[k]));
        }
        if best < 0.0 {
            return;
        }
        let hopeful_gain = |frac: (HighsInt, f64), up: bool| {
            let n = if up { pc.get_num_observations_up(frac.0) } else { pc.get_num_observations_down(frac.0) };
            (1.0 + 1.0 / (n as f64 + 1.0).sqrt()) * Self::expected_gain(pc, frac, up)
        };
        for (k, &frac) in fracints.iter().enumerate() {
            if sb.upscorereliable[k] && sb.downscorereliable[k] {
                continue;
            }
            // the finite score of an untested side is a bound from another child
            let up = if sb.upscorereliable[k] { sb.upscore[k] } else { smin(sb.upscore[k], hopeful_gain(frac, true)) };
            let down = if sb.downscorereliable[k] { sb.downscore[k] } else { smin(sb.downscore[k], hopeful_gain(frac, false)) };
            if pc.get_score_with(&denominators, frac.0, up, down) >= best {
                continue;
            }
            if !sb.upscorereliable[k] {
                sb.upscore[k] = smin(sb.upscore[k], Self::expected_gain(pc, frac, true));
                sb.upscorereliable[k] = true;
            }
            if !sb.downscorereliable[k] {
                sb.downscore[k] = smin(sb.downscore[k], Self::expected_gain(pc, frac, false));
                sb.downscorereliable[k] = true;
            }
        }
    }


    pub fn get_parent_node_data(&self) -> Option<&NodeData> {
        if self.nodestack.len() <= 1 {
            return None;
        }
        Some(&self.nodestack[self.nodestack.len() - 2])
    }

    pub(super) fn evaluate_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> NodeResult {
        debug_assert!(!self.nodestack.is_empty());
        let top = self.nodestack.len() - 1;
        let parent = self.parent_info();
        let inheuristic = self.heuristic_costs.is_some();

        if !inheuristic && self.nodestack[top].lower_bound > worker.get_optimality_limit() {
            return NodeResult::kSubOptimal;
        }

        self.localdom.propagate(worker.mipdata().propagation());

        if !inheuristic && !self.localdom.infeasible() {
            let sym = worker.context.plan().symmetries;
            if sym.num_perms > 0
                && self.nodestack[top].stabilizer_orbits.is_none()
                && parent.as_ref().map_or(true, |p| !p.has_orbits || !p.orbit_cols_empty)
            {
                let orbits = sym.compute_stabilizer_orbits(&self.localdom, &mut self.stabilizer_orbit_workspace);
                self.nodestack[top].stabilizer_orbits = Some(orbits);
            }
            if let Some(o) = self.nodestack[top].stabilizer_orbits.clone() {
                o.orbital_fixing(worker.mipdata().propagation(), sym, &mut self.localdom);
            } else {
                sym.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
            }
        }
        if let Some(p) = &parent {
            let inferences = self.localdom.get_domain_change_stack().len() as i64 - (self.nodestack[top].domgchg_stack_pos as i64 + 1);
            self.pc_mut(worker).add_inference_observation(
                p.branchingdecision.column,
                inferences as HighsInt,
                p.branchingdecision.boundtype == HighsBoundType::kLower,
            );
        }

        let mut result = NodeResult::kOpen;

        if self.localdom.infeasible() {
            result = NodeResult::kDomainInfeasible;
            self.node_domain_infeasible(worker, &parent);
        } else {
            lp.flush_domain(&mut self.localdom, false);
            lp.set_objective_limit(worker.context.view(&worker.context.inputs()), worker.get_upper_limit());

            let oldnumiters = lp.get_num_lp_iterations();
            let status = self.solve_node_lp(worker, lp);
            self.lpiterations += lp.get_num_lp_iterations() - oldnumiters;

            let olb = self.localdom.get_objective_lower_bound();
            self.nodestack[top].lower_bound = smax(olb, self.nodestack[top].lower_bound);

            if self.localdom.infeasible() {
                result = NodeResult::kDomainInfeasible;
                self.node_domain_infeasible(worker, &parent);
            } else if HighsLpRelaxation::scaled_optimal(status) {
                lp.store_basis();
                {
                    let inputs = worker.context.inputs();
                    let solver = worker.context.view(&inputs);
                    lp.perform_aging(solver, None, worker.global);

                    let estimate = lp.compute_best_estimate(solver, self.pc(worker));
                    let cn = &mut self.nodestack[top];
                    cn.node_basis = lp.get_stored_basis();
                    cn.estimate = estimate;
                    cn.lp_objective = lp.get_objective();
                }

                if let Some(p) = &parent {
                    if p.lp_objective != -kHighsInf && p.branching_point != p.branchingdecision.boundval {
                        let delta = p.branchingdecision.boundval - p.branching_point;
                        let objdelta = smax(0.0, self.nodestack[top].lp_objective - p.lp_objective);
                        self.pc_mut(worker).add_observation(p.branchingdecision.column, delta, objdelta);
                    }
                }

                if HighsLpRelaxation::unscaled_primal_feasible(status) && lp.get_fractional_integers().is_empty() {
                    let cutoffbnd = self.get_cutoff_bound(worker);
                    let source = if inheuristic { kSolutionSourceHeuristic } else { kSolutionSourceEvaluateNode };
                    worker.publish(&lp.get_lp_solver().get_solution().col_value, lp.get_objective(), source, true);
                    if worker.get_upper_limit() < cutoffbnd {
                        lp.set_objective_limit(worker.context.view(&worker.context.inputs()), worker.get_upper_limit());
                    }
                }

                if HighsLpRelaxation::unscaled_dual_feasible(status) {
                    let bound = lp.get_objective_bound();
                    let cn = &mut self.nodestack[top];
                    cn.lower_bound = smax(bound, cn.lower_bound);
                    let (lower_bound, lp_objective) = (cn.lower_bound, cn.lp_objective);

                    // The objective at an integral solution may be a rounding error
                    // below that of the incumbent. It closes the node as well if the
                    // duals prove it: there is nothing to branch on
                    if lower_bound > self.get_cutoff_bound(worker)
                        || (lp.get_fractional_integers().is_empty()
                            && (inheuristic || lp.objective_proven(worker.context.view(&worker.context.inputs())))
                            && lp_objective + kHighsTiny * lp_objective.abs() > self.get_cutoff_bound(worker))
                    {
                        result = NodeResult::kBoundExceeding;
                        self.add_bound_exceeding_conflict(worker, lp);
                    } else {
                        let ul = worker.get_upper_limit();
                        let limited = ul != kHighsInf;
                        {
                            let inputs = worker.context.inputs();
                            let solver = worker.context.view(&inputs);
                            if !inheuristic {
                                let threshold = if limited {
                                    let gap = ul - bound;
                                    gap + smax(10.0 * inputs.progress.feastol, inputs.progress.epsilon * gap)
                                } else {
                                    kHighsInf
                                };
                                lp.compute_basic_degenerate_duals(solver, worker.cutpool, threshold, DualProofTargets {
                                    local: &mut self.localdom, global: worker.global, conflicts: worker.conflicts, pseudocost: worker.pc,
                                });
                            }
                            if limited {
                                HighsRedcostFixing::propagate_red_cost(solver, &mut self.localdom, worker.global, lp, worker.cutpool, worker.conflicts, worker.pc, ul);
                            }
                        }
                        if limited || !inheuristic {
                            self.localdom.propagate(worker.mipdata().propagation());
                            if self.localdom.infeasible() {
                                result = NodeResult::kDomainInfeasible;
                                self.node_domain_infeasible(worker, &parent);
                            } else if !self.localdom.get_changed_cols().is_empty() {
                                return self.evaluate_node(worker, lp);
                            }
                        }
                    }
                } else if lp.get_objective() > self.get_cutoff_bound(worker) {
                    // the LP is not solved to dual feasibility due to
                    // scaling/numerics therefore we compute a conflict
                    // constraint as if the LP was bound exceeding and
                    // propagate the local domain again. The lp relaxation class will
                    // take care to consider the dual multipliers with an increased
                    // zero tolerance due to the dual infeasibility when computing the
                    // proof
                    self.add_bound_exceeding_conflict(worker, lp);
                    self.localdom.propagate(worker.mipdata().propagation());
                    if self.localdom.infeasible() {
                        result = NodeResult::kBoundExceeding;
                    }
                }
            } else if status == Status::kInfeasible {
                if *lp.get_lp_solver().get_model_status() == HighsModelStatus::kObjectiveBound {
                    result = NodeResult::kBoundExceeding;
                } else {
                    result = NodeResult::kLpInfeasible;
                }
                self.add_infeasible_conflict(worker, lp);
                self.parent_cutoff_observation(worker, &parent);
            }
        }

        if result != NodeResult::kOpen {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            self.treeweight += std_ldexp(1.0, (1 - self.get_current_depth()) as i32);
            self.nodestack[top].opensubtrees = 0;
        } else if !inheuristic && self.nodestack[top].lower_bound > worker.get_optimality_limit() {
            result = NodeResult::kSubOptimal;
            self.add_bound_exceeding_conflict(worker, lp);
        }

        result
    }

    /// The LP of a node, solved again if its result has no proof or its solution
    /// violates the model
    fn solve_node_lp(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> Status {
        let localdom = &mut *self.localdom;
        let mut status = lp.resolve_worker_lp(worker, Some(localdom));
        let cutoff = smin(worker.get_upper_limit(), self.upper_limit);
        if self.heuristic_costs.is_none() && lp.objective_unproven(worker.context.view(&worker.context.inputs()), cutoff) {
            status = lp.improve_duals(|lp| lp.resolve_worker_lp(worker, Some(localdom)));
        }
        if lp.solution_violates_model(worker.context.view(&worker.context.inputs()), worker.get_upper_bound()) {
            let epsilon = worker.mipdata().progress.epsilon;
            let solution;
            (status, solution) = lp.improve_primal(epsilon, |lp| lp.resolve_worker_lp(worker, Some(localdom)));
            if let Some(solution) = solution {
                worker.publish_repaired(solution);
            }
        }
        status
    }

    pub(super) fn evaluate_dive_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        // A dive goes on from the LP solution of each node that stays open. If the LP
        // ends with an error, then there may be none. The dive drops the node then,
        // which claims nothing about it: a dive only looks for solutions
        self.evaluate_node(worker, lp);
        if !self.current_node_pruned() && !lp.get_solution().value_valid {
            self.cutoff_node();
        }
    }

    pub(super) fn branch(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> NodeResult {
        debug_assert!(self.localdom.get_changed_cols().is_empty());
        debug_assert!(self.nodestack.last().unwrap().opensubtrees == 2);
        self.nodestack.last_mut().unwrap().branchingdecision.column = -1;
        // Without presolve the LP relaxation of the model itself can close the node
        let own_model = self.heuristic_costs.is_none() && {
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            !ms.submip() && ms.options().presolve == kHighsOffString
        };
        let mut bounded_by_own_model = false;

        // At the root it can settle everything at once. If the LP solution misses the
        // tolerances once its scaling is taken back, then the search could otherwise
        // go through all such points and never end
        if own_model
            && worker.mipdata().progress.num_nodes == 0
            && self.nodestack.len() == 1
            && !HighsLpRelaxation::unscaled_primal_feasible(lp.get_status())
            && self.closed_by_own_model(worker, &mut bounded_by_own_model)
        {
            return NodeResult::kLpInfeasible;
        }

        self.inbranching = true;
        self.strip.num_closed = 0;
        self.strip.inds.clear();

        let minrel = self.pc(worker).get_min_reliable();
        // A policy replaces the number that the search would take, not its own last
        // answer
        let policy = worker.context.plan().search_policy;
        let mut own_minrel = minrel;
        let mut child_lb = self.get_current_lower_bound();
        let mut result = NodeResult::kOpen;
        while self.nodestack.last().unwrap().opensubtrees == 2
            && HighsLpRelaxation::scaled_optimal(lp.get_status())
            && !lp.get_fractional_integers().is_empty()
        {
            let mut sbmaxiters: i64 = 0;
            if policy.is_some() {
                self.pc_mut(worker).set_min_reliable(own_minrel);
            }
            if minrel > 0 {
                let sbiters = self.get_strong_branching_lp_iterations(worker);
                sbmaxiters = 100000
                    + ((self.get_total_lp_iterations(worker) - self.get_heuristic_lp_iterations(worker) - self.get_strong_branching_lp_iterations(worker)) >> 1);
                if worker.context.plan().num_restarts <= 2 {
                    sbmaxiters >>= 2;
                }
                if sbiters > sbmaxiters {
                    self.pc_mut(worker).set_min_reliable(0);
                } else if sbiters > (sbmaxiters >> 1) {
                    let reductionratio = (sbiters - (sbmaxiters >> 1)) as f64 / (sbmaxiters - (sbmaxiters >> 1)) as f64;
                    let minrelreduced = (minrel as f64 - reductionratio * (minrel - 1) as f64) as HighsInt;
                    self.pc_mut(worker).set_min_reliable(minrel.min(minrelreduced));
                }
            }

            let degeneracy_fac = lp.compute_lp_degneracy(&self.localdom);
            let pc = self.pc_mut(worker);
            pc.set_degeneracy_factor(degeneracy_fac);
            if degeneracy_fac >= 10.0 {
                pc.set_min_reliable(0);
            }
            if let Some(policy) = policy {
                own_minrel = self.pc(worker).get_min_reliable();
                if own_minrel > 0 {
                    let wanted = policy.min_reliable_within_bounds(&worker.search_view(), own_minrel);
                    self.pc_mut(worker).set_min_reliable(wanted);
                }
            }
            let mut down_node_lb = self.get_current_lower_bound();
            let mut up_node_lb = self.get_current_lower_bound();
            let branchcand = self.select_branching_candidate(worker, lp, sbmaxiters, &mut down_node_lb, &mut up_node_lb);
            let top = self.nodestack.len() - 1;
            child_lb = self.nodestack[top].lower_bound;
            if branchcand != -1 {
                let (col, bp) = lp.get_fractional_integers()[branchcand as usize];
                self.nodestack[top].branchingdecision.column = col;
                self.nodestack[top].branching_point = bp;

                let up = self.up_child_first(worker, lp, col, bp);
                let cn = &mut self.nodestack[top];
                if up {
                    cn.branchingdecision.boundtype = HighsBoundType::kLower;
                    cn.branchingdecision.boundval = bp.quick_ceil();
                    cn.other_child_lb = down_node_lb;
                    child_lb = up_node_lb;
                } else {
                    cn.branchingdecision.boundtype = HighsBoundType::kUpper;
                    cn.branchingdecision.boundval = bp.quick_floor();
                    cn.other_child_lb = up_node_lb;
                    child_lb = down_node_lb;
                }
                result = NodeResult::kBranched;
                break;
            }

            if self.nodestack[top].opensubtrees == 0 {
                result = NodeResult::kLpInfeasible;
                break;
            }

            debug_assert!(!self.localdom.get_changed_cols().is_empty());
            result = self.evaluate_node(worker, lp);
            if result == NodeResult::kSubOptimal {
                break;
            }
        }
        self.inbranching = false;
        let pc = self.pc_mut(worker);
        pc.set_min_reliable(minrel);
        pc.set_degeneracy_factor(1.0);

        let top = self.nodestack.len() - 1;
        debug_assert!(self.nodestack[top].opensubtrees == 2 || self.nodestack[top].opensubtrees == 0);

        if self.nodestack[top].opensubtrees != 2 || result == NodeResult::kSubOptimal {
            return result;
        }

        if self.nodestack[top].branchingdecision.column == -1 {
            // Without a column to split, the search only goes on because the LP solution
            // violates the model, or because the LP has no result with a proof. The
            // errors of the model itself are smaller
            if own_model && self.closed_by_own_model(worker, &mut bounded_by_own_model) {
                return NodeResult::kLpInfeasible;
            }
            if let Some(result) = self.split_without_candidate(worker, lp, own_model) {
                return result;
            }
        }

        if self.nodestack[top].branchingdecision.column == -1 {
            return self.solve_fixed_node(worker, lp, own_model);
        }

        // finally open a new node with the branching decision added and
        // remember that we have one open subtree left
        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack[top].branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
        let cn = &mut self.nodestack[top];
        cn.opensubtrees = 1;
        let mut child = NodeData::new(
            smax(child_lb, cn.lower_bound),
            cn.estimate,
            cn.node_basis.clone(),
            if pass_stabilizer { cn.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);

        NodeResult::kBranched
    }

    /// The `switch (childselrule)` of `branch`
    fn up_child_first(&mut self, worker: &ActiveWorker<'_>, lp: &HighsLpRelaxation, col: HighsInt, bp: f64) -> bool {
        let (eps, feastol) = (worker.mipdata().progress.epsilon, worker.mipdata().progress.feastol);
        let pc = self.heuristic_costs.as_ref().unwrap_or(worker.pc);
        let cost = |col: HighsInt| worker.context.model().col_cost_[col as usize];
        match self.childselrule {
            ChildSelectionRule::kUp => true,
            ChildSelectionRule::kDown => false,
            ChildSelectionRule::kRootSol => {
                let mut down_prio = pc.get_avg_inferences_down(col) + eps;
                let mut up_prio = pc.get_avg_inferences_up(col) + eps;
                let (down_val, up_val) = (bp.quick_floor(), bp.quick_ceil());
                let within = |rootsol: f64| {
                    if rootsol < down_val {
                        down_val
                    } else if rootsol > up_val {
                        up_val
                    } else {
                        rootsol
                    }
                };
                let mut rootsol = None;
                if !self.subrootsol.is_empty() {
                    rootsol = Some(within(self.subrootsol[col as usize]));
                } else {
                    if self.nodestack.last().unwrap().lp_objective != -kHighsInf {
                        self.subrootsol.clone_from(&lp.get_solution().col_value);
                    }
                    if !worker.context.plan().rootlpsol.is_empty() {
                        rootsol = Some(within(worker.context.plan().rootlpsol[col as usize]));
                    }
                }
                if let Some(rootsol) = rootsol {
                    up_prio *= 1.0 + (bp - rootsol);
                    down_prio *= 1.0 + (rootsol - bp);
                }
                up_prio + eps >= down_prio
            }
            ChildSelectionRule::kObj => cost(col) >= 0.0,
            ChildSelectionRule::kRandom => self.random.bit(),
            ChildSelectionRule::kBestCost => {
                !(pc.get_pseudocost_up_offset(col, bp, feastol) > pc.get_pseudocost_down_offset(col, bp, feastol))
            }
            ChildSelectionRule::kWorstCost => pc.get_pseudocost_up(col, bp) >= pc.get_pseudocost_down(col, bp),
            ChildSelectionRule::kDisjunction => {
                let nq = &worker.mipdata().nodequeue;
                let numnodesup = nq.num_nodes_up(col);
                let numnodesdown = nq.num_nodes_down(col);
                if numnodesup > numnodesdown {
                    true
                } else if numnodesdown > numnodesup {
                    false
                } else {
                    cost(col) >= 0.0
                }
            }
            ChildSelectionRule::kHybridInferenceCost => {
                let up_score = (1.0 + pc.get_avg_inferences_up(col)) / pc.get_pseudocost_up_offset(col, bp, feastol);
                let down_score = (1.0 + pc.get_avg_inferences_down(col)) / pc.get_pseudocost_down_offset(col, bp, feastol);
                up_score >= down_score
            }
        }
    }

    /// The lambda `closedByOwnModel` of `branch`
    fn closed_by_own_model(&mut self, worker: &mut ActiveWorker<'_>, bounded_by_own_model: &mut bool) -> bool {
        if !*bounded_by_own_model {
            let bound = self.bound_of_own_model(worker);
            let currnode = self.nodestack.last_mut().unwrap();
            currnode.lower_bound = smax(currnode.lower_bound, bound);
        }
        *bounded_by_own_model = true;
        let lower_bound = self.get_current_lower_bound();
        if lower_bound != kHighsInf && lower_bound <= self.get_cutoff_bound(worker) {
            return false;
        }
        self.cutoff_node();
        true
    }

    /// Close the node without a proof. Its bound stays in the dual bound,
    /// because a better solution can be here. That does not matter for a
    /// heuristic or a sub-MIP, which prove nothing about the MIP
    fn give_up(&mut self, worker: &ActiveWorker<'_>) {
        if self.heuristic_costs.is_none() && !worker.context.view(&worker.context.inputs()).submip() {
            self.unproven_bound = smin(self.unproven_bound, self.get_current_lower_bound() + worker.context.model().offset_);
        }
        self.cutoff_node();
    }

    /// The part of `branch` that looks for a column to split when no candidate is
    /// left. Returns a result if the node is given up
    fn split_without_candidate(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation, own_model: bool) -> Option<NodeResult> {
        // Branch where it can lead to a solution that does not violate the model.
        // Otherwise the search can enumerate the values of a column that has no part
        // in it, and never end if that column has no bound. The LP can miss the
        // tolerances once its scaling is taken back
        let mut never_met = false; // whether no split can change the violated rows
        if own_model && HighsLpRelaxation::scaled_optimal(lp.get_status()) {
            // Such a solution was not even tried, but the limit of the dropped solutions
            // has to count it
            if !HighsLpRelaxation::unscaled_primal_feasible(lp.get_status()) {
                self.ndroppedsols += 1;
            }
            let lp_value = &lp.get_solution().col_value;
            let (col, violated) = self.select_col_of_violated_row(worker, lp_value);
            never_met = violated && col == -1;
            if col != -1 {
                // Split next to the value of the column in the LP. Its nearest integer
                // goes first, and two such splits fix the column there
                let lower = self.localdom.col_lower_[col as usize];
                let upper = self.localdom.col_upper_[col as usize];
                let value = lp_value[col as usize];
                let nearest = smin(smax(value.quick_round(), lower), upper);
                let up = nearest == upper || (value < nearest && nearest > lower);
                let currnode = self.nodestack.last_mut().unwrap();
                currnode.branchingdecision =
                    HighsDomainChange::new(nearest, col, if up { HighsBoundType::kLower } else { HighsBoundType::kUpper });
                currnode.branching_point = nearest;
                return None;
            }
        }

        // The LP can be infeasible by less than its errors allow for, or its solution
        // can violate rows that have no column to split. A split can leave that as it
        // is, and such splits could go on without end. So the column needs a part in
        // what the multipliers say, or propagation has to change a bound of another
        // column that has one
        let integral_cols = worker.context.plan().integral_cols;
        if let Some(ray_cols) = lp.get_unproven_ray_cols() {
            self.split_any_of(worker, lp, ray_cols, &SplitHelps::Matters);
            if self.has_no_split() {
                let has_part = SplitHelps::HasPart { in_proof: lp.get_cols_of_proof(), ray: true };
                self.split_any_of(worker, lp, integral_cols, &has_part);
            }
            if self.has_no_split() {
                self.split_any_of(worker, lp, integral_cols, &SplitHelps::RaisesBound);
            }
            if self.has_no_split() {
                let inputs = worker.context.inputs();
                let ms = worker.context.view(&inputs);
                if integral_cols.iter().any(|&i| !self.localdom.is_fixed(i) && Self::can_matter(ms, &self.localdom, i)) {
                    self.give_up(worker);
                    return Some(NodeResult::kLpInfeasible);
                }
            }
        } else if never_met {
            let has_part = SplitHelps::HasPart { in_proof: lp.get_cols_of_proof(), ray: false };
            self.split_any_of(worker, lp, integral_cols, &has_part);
        } else {
            self.split_any_of(worker, lp, integral_cols, &SplitHelps::Matters);
        }
        None
    }

    fn has_no_split(&self) -> bool {
        self.nodestack.last().unwrap().branchingdecision.column == -1
    }

    /// The lambda `splitAnyOf` of `branch`
    fn split_any_of(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation, cols: &[HighsInt], helps: &SplitHelps) {
        let mut bestscore = -1.0;
        // solution branching failed, so choose any integer variable to branch
        // on in case we have a different solution status could happen due to a
        // fail in the LP solution process
        self.pc_mut(worker).set_degeneracy_factor(1e6);
        let feastol = worker.mipdata().progress.feastol;
        // An LP that is optimal at an integral solution leaves the node open if its
        // duals don't prove the objective. A split anywhere else would leave that
        // LP as it is, and one side of a split beside the solution excludes it
        let at_solution = lp.get_status() == Status::kOptimal;

        for &i in cols {
            let iu = i as usize;
            let (lo, hi) = (self.localdom.col_lower_[iu], self.localdom.col_upper_[iu]);
            if hi - lo < 0.5 {
                continue;
            }

            let value = if at_solution { lp.get_solution().col_value[iu] } else { 0.0 };
            let fracval = if at_solution && value >= lo && value <= hi {
                (value + 0.5).quick_floor() + if value + 0.5 < hi { 0.5 } else { -0.5 }
            } else if lo != -kHighsInf && hi != kHighsInf {
                (0.5 * (lo + hi + 0.5)).quick_floor() + 0.5
            } else if lo != -kHighsInf {
                lo + 0.5
            } else if hi != kHighsInf {
                hi - 0.5
            } else {
                0.5
            };
            // Integers above 2^53 are not one apart, so there is nothing to split at
            if fracval.quick_floor() == fracval.quick_ceil() {
                continue;
            }

            let score = self.pc(worker).get_score(i, fracval);
            debug_assert!(score >= 0.0);

            if score > bestscore && self.split_helps(worker, helps, i, fracval) {
                bestscore = score;
                let pc = self.pc(worker);
                let cost = if HighsLpRelaxation::unscaled_dual_feasible(lp.get_status()) {
                    lp.get_solution().col_dual[iu]
                } else {
                    worker.context.model().col_cost_[iu]
                };
                let branch_upwards = if cost.abs() > feastol && self.get_cutoff_bound(worker) < kHighsInf {
                    // branch in direction of worsening cost first in case the column has
                    // cost and we do have an upper bound
                    cost > 0.0
                } else if pc.get_avg_inferences_up(i) > pc.get_avg_inferences_down(i) + feastol {
                    // column does not have (reduced) cost above tolerance so branch in
                    // direction of more inferences
                    true
                } else if pc.get_avg_inferences_up(i) < pc.get_avg_inferences_down(i) - feastol {
                    false
                } else {
                    // number of inferences give a tie, so we branch in the direction that
                    // does have a less recent domain change to avoid branching the same
                    // integer column into the same direction over and over
                    let mut col_lower_pos: HighsInt = -1;
                    let mut col_upper_pos: HighsInt = -1;
                    let nch = self.localdom.get_num_domain_changes();
                    self.localdom.get_col_lower_pos(i, nch, &mut col_lower_pos);
                    self.localdom.get_col_upper_pos(i, nch, &mut col_upper_pos);
                    col_lower_pos <= col_upper_pos
                };
                let (boundtype, boundval) = if branch_upwards {
                    (HighsBoundType::kLower, fracval.quick_ceil())
                } else {
                    (HighsBoundType::kUpper, fracval.quick_floor())
                };
                let cn = self.nodestack.last_mut().unwrap();
                cn.branching_point = boundval;
                cn.branchingdecision = HighsDomainChange::new(boundval, i, boundtype);
            }
        }

        self.pc_mut(worker).set_degeneracy_factor(1.0);
    }

    /// The lambdas `matters`, `raisesBound` and `hasPart` of `branch`
    fn split_helps(&mut self, worker: &ActiveWorker<'_>, helps: &SplitHelps, col: HighsInt, value: f64) -> bool {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        match helps {
            SplitHelps::Matters => Self::can_matter(ms, &self.localdom, col),
            // Splits of a column with a cost raise the bound that the rows beside the ray
            // prove, and a binary column can be split only once
            SplitHelps::RaisesBound => {
                let c = col as usize;
                Self::can_matter(ms, &self.localdom, col)
                    && (ms.col_cost(col) != 0.0 || self.localdom.col_upper_[c] - self.localdom.col_lower_[c] == 1.0)
            }
            SplitHelps::HasPart { in_proof, ray } => {
                (!ray && in_proof[col as usize])
                    || self.changes_proof(worker, in_proof, HighsDomainChange::new(value.quick_ceil(), col, HighsBoundType::kLower))
                    || self.changes_proof(worker, in_proof, HighsDomainChange::new(value.quick_floor(), col, HighsBoundType::kUpper))
            }
        }
    }

    /// The lambda `changesProof` of `branch`
    fn changes_proof(&mut self, worker: &ActiveWorker<'_>, in_proof: &[bool], split: HighsDomainChange) -> bool {
        let num_changes = self.localdom.get_domain_change_stack().len();
        self.localdom.change_bound(worker.mipdata().propagation(), split, Reason::branching());
        self.localdom.propagate(worker.mipdata().propagation());
        let changed = self.localdom.infeasible()
            || self.localdom.get_domain_change_stack()[num_changes..]
                .iter()
                .any(|change| change.column != split.column && in_proof[change.column as usize]);
        self.localdom.backtrack(worker.mipdata().progress.upper_limit);
        self.localdom.clear_changed_cols();
        changed
    }

    /// Whether the value of the column can matter in this domain. Without a
    /// cost and with rows that can't bind it doesn't
    pub(super) fn can_matter(ms: MipView<'_>, localdom: &HighsDomain, col: HighsInt) -> bool {
        if ms.col_cost(col) != 0.0 {
            return true;
        }
        let matrix = &ms.model().a_matrix_;
        let start = matrix.start_[col as usize] as usize;
        let end = matrix.start_[col as usize + 1] as usize;
        matrix.index_[start..end]
            .iter()
            .any(|&row| localdom.get_min_activity(row) < ms.row_lower(row) || localdom.get_max_activity(row) > ms.row_upper(row))
    }

    /// For an integral solution of the LP that violates rows of the model: only
    /// the integer columns that these rows depend on can change that. These are
    /// their own, and those of the rows that share a continuous column with them.
    /// Returns one that is not fixed, a column of a violated row first, or -1 if
    /// there is none, and whether a row is violated
    fn select_col_of_violated_row(&self, worker: &ActiveWorker<'_>, lp_value: &[f64]) -> (HighsInt, bool) {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let (orig_model, model) = (ms.orig_model(), ms.model());
        // Presolve scales the rows even if it is off, so that they can be within the
        // tolerance where those of the model are not
        let mut solution = HighsSolution::default();
        solution.col_value = lp_value[..ms.num_col() as usize].to_vec();
        for &i in inputs.integer_cols {
            solution.col_value[i as usize] = solution.col_value[i as usize].quick_round();
        }
        solution.value_valid = true;
        inputs.progress.post_solve_stack.undo_primal_shared(ms.options(), &mut solution);
        calculate_row_values_quad_solution(orig_model, &mut solution, -1);
        let tolerance = ms.options().mip_feasibility_tolerance;
        let mut rounding_errors = Vec::new();
        let mut rows: Vec<HighsInt> = Vec::new();
        let mut found = vec![false; model.num_row_ as usize];
        for i in 0..model.num_row_ {
            let orig_row = inputs.progress.post_solve_stack.get_orig_row_index(i);
            if orig_row >= orig_model.num_row_
                || mip_row_feasible_in_lp(
                    orig_model, &solution.col_value, orig_row, solution.row_value[orig_row as usize], tolerance, &mut rounding_errors,
                )
            {
                continue;
            }
            rows.push(i);
            found[i as usize] = true;
        }

        // Take the column whose rounding changes a violated row the most. Go on to
        // further rows only while there is no column
        let mut col = -1;
        let mut max_change = -1.0;
        let num_violated = rows.len();
        let mut k = 0;
        while k != rows.len() {
            if k >= num_violated && col != -1 {
                break;
            }
            let (inds, vals) = inputs.get_row(rows[k]);
            for (&i, &val) in inds.iter().zip(vals) {
                if self.localdom.is_fixed(i) {
                    continue;
                }
                if ms.is_col_integral(i) {
                    let value = lp_value[i as usize];
                    let change = (val * (value - value.quick_round())).abs();
                    if change > max_change {
                        max_change = change;
                        col = i;
                    }
                    continue;
                }
                let matrix = &model.a_matrix_;
                for &row in &matrix.index_[matrix.start_[i as usize] as usize..matrix.start_[i as usize + 1] as usize] {
                    if !found[row as usize] {
                        found[row as usize] = true;
                        rows.push(row);
                    }
                }
            }
            k += 1;
        }
        (col, num_violated != 0)
    }

    /// The end of `branch` for a node without a column to split
    fn solve_fixed_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, own_model: bool) -> NodeResult {
        if self.settled(worker, lp, own_model) {
            return NodeResult::kLpInfeasible;
        }
        lp.set_iteration_limit(kHighsIInf);

        // create a fresh LP only with model rows since all integer columns are
        // fixed, the cutting planes are not required and the LP could not be solved
        // so we want to make it as easy as possible
        let mut lp_copy = {
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            let mut lp_copy = Box::new(HighsLpRelaxation::new(ms.options()));
            // If the solver refuses even the model, then C++ throws, and the solve
            // ends with an error. Here the node is given up
            let loaded = lp_copy.load_model(ms, worker.global).is_ok();
            if loaded {
                lp_copy.get_lp_solver_mut().change_cols_bounds_by_range(
                    0, ms.num_col() - 1, &self.localdom.col_lower_, &self.localdom.col_upper_,
                );
            }
            loaded.then_some(lp_copy)
        };

        if let Some(lp) = lp_copy.as_deref_mut() {
            // reevaluate the node with LP presolve enabled
            lp.get_lp_solver_mut().set_option_value("presolve", kHighsOnString);
            if let Some(result) = self.reevaluate(worker, lp, own_model) {
                return result;
            }
            // LP still not solved, reevaluate with primal simplex
            lp.get_lp_solver_mut().clear_solver();
            lp.get_lp_solver_mut().set_option_value("simplex_strategy", kSimplexStrategyPrimal);
            let result = self.reevaluate(worker, lp, own_model);
            lp.get_lp_solver_mut().set_option_value("simplex_strategy", kSimplexStrategyDual);
            if let Some(result) = result {
                return result;
            }
            // LP still not solved, reevaluate with IPM instead of simplex
            lp.get_lp_solver_mut().clear_solver();
            lp.get_lp_solver_mut().set_option_value("solver", "ipm");
            if let Some(result) = self.reevaluate(worker, lp, own_model) {
                return result;
            }
        }
        highs_log_user(
            &worker.context.view(&worker.context.inputs()).options().log_options,
            HighsLogType::kWarning,
            "Failed to solve node with all integer columns fixed. Its bound limits the dual bound\n",
        );
        self.give_up(worker);
        NodeResult::kLpInfeasible
    }

    /// The lambda `reevaluate` of `branch`: None if the node is still open
    fn reevaluate(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, own_model: bool) -> Option<NodeResult> {
        let mut result = self.evaluate_node(worker, lp);
        if result == NodeResult::kOpen && self.settled(worker, lp, own_model) {
            result = NodeResult::kLpInfeasible;
        }
        (result != NodeResult::kOpen).then_some(result)
    }

    /// Whether the node is closed or given up. If the LP was solved to
    /// optimality, then its point violates the model or is worse there,
    /// otherwise the node would not be open. After presolve such a point is
    /// counted as dropped, and solveMip looks for a better one. Without presolve
    /// the LP of the model itself has not closed the node, so it is given up
    fn settled(&mut self, worker: &ActiveWorker<'_>, lp: &mut HighsLpRelaxation, own_model: bool) -> bool {
        if self.lp_unbounded(worker, lp) {
            return true;
        }
        if lp.get_status() != Status::kOptimal
            || !(self.heuristic_costs.is_some() || lp.objective_proven(worker.context.view(&worker.context.inputs())))
        {
            return false;
        }
        if own_model {
            self.give_up(worker);
        }
        self.cutoff_node();
        true
    }

    /// `backtrack(recoverBasis = true)`: backtrack one level in DFS manner. Without
    /// recover_basis, as in stash_open_nodes, it goes no further once the time is up
    pub fn backtrack(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, recover_basis: bool) -> bool {
        self.backtrack_impl(worker, lp, recover_basis, false)
    }

    pub fn backtrack_plunge(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        self.backtrack_impl(worker, lp, true, true)
    }

    pub fn backtrack_until_depth(&mut self, worker: &ActiveWorker<'_>, lp: &mut HighsLpRelaxation, target_depth: HighsInt) -> bool {
        if self.nodestack.is_empty() {
            return false;
        }
        if self.get_current_depth() >= target_depth {
            self.nodestack.last_mut().unwrap().opensubtrees = 0;
        }

        while self.nodestack.last().unwrap().opensubtrees == 0 {
            self.depthoffset += self.nodestack.last().unwrap().skip_depth_count as HighsInt;
            self.nodestack.pop();
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            if self.nodestack.is_empty() {
                lp.flush_domain(&mut self.localdom, false);
                return false;
            }
            if self.get_current_depth() >= target_depth {
                self.nodestack.last_mut().unwrap().opensubtrees = 0;
            }
        }

        {
            let currnode = self.nodestack.last_mut().unwrap();
            debug_assert!(currnode.opensubtrees == 1);
            currnode.opensubtrees = 0;
            Self::flip_branching_decision_of(currnode);
        }

        let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
        let decision = self.nodestack.last().unwrap().branchingdecision;
        let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
        self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
        let c = self.nodestack.last().unwrap();
        let mut child = NodeData::new(
            c.lower_bound,
            c.estimate,
            c.node_basis.clone(),
            if pass_stabilizer { c.stabilizer_orbits.clone() } else { None },
        );
        child.domgchg_stack_pos = domchg_pos;
        self.nodestack.push(child);

        lp.flush_domain(&mut self.localdom, false);
        let num_row = lp.get_lp().num_row_;
        if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
            if b.row_status.len() as HighsInt == num_row {
                lp.set_stored_basis(Some(b));
            }
        }
        lp.recover_basis();

        true
    }


    pub(super) fn dive(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node_lim: i64) -> NodeResult {
        self.reliableatnode.clear();
        loop {
            self.nnodes += 1;
            let mut result = self.evaluate_node(worker, lp);
            HighsRoundEnd::publish_work_clock();
            if self.check_limits(worker, self.nnodes) {
                return result;
            }
            if result != NodeResult::kOpen {
                return result;
            }
            result = self.branch(worker, lp);
            if result != NodeResult::kBranched {
                return result;
            }
            if self.nnodes >= node_lim {
                return result;
            }
        }
    }

    pub fn get_local_domain(&self) -> &HighsDomain {
        &self.localdom
    }

    pub fn get_local_domain_mut(&mut self) -> &mut HighsDomain {
        &mut self.localdom
    }

    pub(super) fn solve_depth_first(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, mut maxbacktracks: i64, maxnodes: i64) {
        loop {
            if maxbacktracks == 0 {
                break;
            }
            let result = self.dive(worker, lp, maxnodes);
            // if a limit was reached the result might be open
            if result == NodeResult::kOpen {
                break;
            }
            if self.nnodes >= maxnodes {
                break;
            }
            maxbacktracks -= 1;
            if !self.backtrack(worker, lp, true) {
                break;
            }
        }
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, worker: &ActiveWorker<'_>, node_offset: i64) -> bool {
        self.check_limits_message(worker, node_offset, "MIP check limits")
    }

    /// `checkLimits(nodeOffset, message)`: `message` is what the interrupt
    /// callback is told.
    pub fn check_limits_message(&self, worker: &ActiveWorker<'_>, node_offset: i64, message: &str) -> bool {
        if worker.context.parallel() {
            return self.check_local_limits(worker);
        }
        worker.mipdata().check_limits_message(worker.context.serial(), worker.global, node_offset, message)
    }

    pub fn out_of_time(&self, worker: &ActiveWorker<'_>) -> bool {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        ms.timer().read(0) >= ms.options().time_limit
    }

    pub fn check_local_limits(&self, worker: &ActiveWorker<'_>) -> bool {
        let md = worker.mipdata();
        let ms = worker.context.view(&md);
        let o = ms.options();
        if ms.terminator().concurrency() > 0 && ms.terminator_terminated() {
            return true;
        }
        let stop = md.worker_clock_stop.load(std::sync::atomic::Ordering::Relaxed);
        if stop <= HighsWorkClock::read() {
            return true;
        }
        if !ms.submip() && worker.state.upper_bound < kHighsInf && o.objective_target > -kHighsInf {
            let internal_target = (ms.orig_model().sense_ as HighsInt) as f64 * o.objective_target - ms.model().offset_;
            if worker.state.upper_bound < internal_target {
                return true;
            }
        }
        if o.mip_max_nodes != kHighsIInf && md.progress.num_nodes + self.nnodes >= o.mip_max_nodes as i64 {
            return true;
        }
        if o.mip_max_leaves != kHighsIInf && md.progress.num_leaves + self.nleaves >= o.mip_max_leaves as i64 {
            return true;
        }
        if o.time_limit < kHighsInf && ms.timer().read(0) >= o.time_limit {
            return true;
        }
        false
    }


    fn pc<'a>(&'a self, worker: &'a ActiveWorker<'_>) -> &'a HighsPseudocost {
        self.heuristic_costs.as_ref().unwrap_or(worker.pc)
    }

    pub(super) fn pc_mut<'a>(&'a mut self, worker: &'a mut ActiveWorker<'_>) -> &'a mut HighsPseudocost {
        self.heuristic_costs.as_mut().unwrap_or(worker.pc)
    }

    /// `flipBranchingDecision(currnode)`, which reads nothing but the node.
    fn flip_branching_decision_of(currnode: &mut NodeData) {
        let fallbackbranch = currnode.branchingdecision.boundval == currnode.branching_point;
        if currnode.branchingdecision.boundtype == HighsBoundType::kLower {
            currnode.branchingdecision.boundtype = HighsBoundType::kUpper;
            currnode.branchingdecision.boundval = (currnode.branchingdecision.boundval - 0.5).quick_floor();
        } else {
            currnode.branchingdecision.boundtype = HighsBoundType::kLower;
            currnode.branchingdecision.boundval = (currnode.branchingdecision.boundval + 0.5).quick_ceil();
        }
        if fallbackbranch {
            currnode.branching_point = currnode.branchingdecision.boundval;
        }
    }

    /// The part both conflict functions end with: conflict analysis of the proof
    /// in `inds`, `vals` and `rhs`, then a conflict cut from it.
    fn conflict_from_proof(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation, mut rhs: f64) {
        let inputs = worker.context.inputs();
        let pc = self.heuristic_costs.as_mut().unwrap_or(worker.pc);
        self.localdom.conflict_analysis_proof(inputs.conflict_inputs(), &self.inds, &self.vals, rhs, worker.conflicts, worker.global, pc);
        let mut cut_gen = HighsCutGeneration::new(worker.context.view(&inputs), lp, worker.cutpool);
        inputs.debug_solution.check_cut(&self.inds, &self.vals, rhs);
        let globaldom = &mut *worker.global;
        if cut_gen.generate_conflict(&self.localdom, globaldom, &mut self.inds, &mut self.vals, &mut rhs) {
            let serial = worker.context.cliques.as_mut().expect("global conflict outside serial search");
            serial.extract(globaldom, &self.inds, &self.vals, rhs);
        }
    }

    /// The body both `stashCurrentNode` and `stashOpenNodes` repeat for the
    /// node on top of the stack.
    fn stash_top_node(&mut self, worker: &mut ActiveWorker<'_>, lp: &HighsLpRelaxation) {
        let oldchangedcols = self.localdom.get_changed_cols().len();
        let mut prune = self.nodestack.last().unwrap().lower_bound > self.get_cutoff_bound(worker);
        if !prune {
            self.localdom.propagate(worker.mipdata().propagation());
            self.localdom.clear_changed_cols_from(oldchangedcols);
            prune = self.localdom.infeasible();
            if prune {
                self.analyze_conflict(worker);
            }
        }
        if !prune {
            let top = self.nodestack.last().unwrap();
            let lb = smax(top.lower_bound, self.localdom.get_objective_lower_bound());
            let estimate = top.estimate;
            let depth = self.get_current_depth();
            self.stash_node_to_processed(worker, lp, lb, estimate, depth);
        } else {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            if self.count_tree_weight {
                self.treeweight += std_ldexp(1.0, (1 - self.get_current_depth()) as i32);
            }
        }
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
    }

    /// The body of `backtrack` and of `backtrackPlunge` (`plunge`), which
    /// always recovers the basis and sends a child whose bound exceeds the
    /// optimality limit to the processed nodes instead of diving into it.
    fn backtrack_impl(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, recover_basis: bool, plunge: bool) -> bool {
        if self.nodestack.is_empty() {
            return false;
        }
        debug_assert!(self.nodestack.last().unwrap().opensubtrees == 0);
        loop {
            while self.nodestack.last().unwrap().opensubtrees == 0 {
                if !recover_basis && self.out_of_time(worker) {
                    return true;
                }
                self.count_tree_weight = true;
                self.depthoffset += self.nodestack.last().unwrap().skip_depth_count as HighsInt;
                if self.nodestack.len() == 1 {
                    if recover_basis {
                        if let Some(b) = self.nodestack.last_mut().unwrap().node_basis.take() {
                            lp.set_stored_basis(Some(b));
                        }
                    }
                    self.nodestack.pop();
                    self.localdom.backtrack_to_global(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);
                    if recover_basis {
                        lp.recover_basis();
                    }
                    return false;
                }

                self.nodestack.pop();
                self.localdom.backtrack(worker.mipdata().progress.upper_limit);

                if self.nodestack.last().unwrap().opensubtrees != 0 {
                    self.count_tree_weight = self.nodestack.last().unwrap().skip_depth_count == 0;
                    // repropagate the node, as it may have become infeasible due
                    // to conflicts
                    let old_num_domchgs = self.localdom.get_num_domain_changes();
                    let old_num_changed_cols = self.localdom.get_changed_cols().len();
                    self.localdom.propagate(worker.mipdata().propagation());
                    if !self.localdom.infeasible() && old_num_domchgs != self.localdom.get_num_domain_changes() {
                        let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
                        let sym = worker.context.plan().symmetries;
                        if let Some(o) = orbits {
                            o.orbital_fixing(worker.mipdata().propagation(), sym, &mut self.localdom);
                        } else {
                            sym.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
                        }
                    }
                    if self.localdom.infeasible() {
                        self.analyze_conflict(worker);
                        self.localdom.clear_changed_cols_from(old_num_changed_cols);
                        if self.count_tree_weight {
                            self.treeweight += std_ldexp(1.0, (-self.get_current_depth()) as i32);
                        }
                        self.nodestack.last_mut().unwrap().opensubtrees = 0;
                    }
                }
            }

            {
                let currnode = self.nodestack.last_mut().unwrap();
                debug_assert!(currnode.opensubtrees == 1);
                currnode.opensubtrees = 0;
                Self::flip_branching_decision_of(currnode);
            }
            let domchg_pos = self.localdom.get_domain_change_stack().len() as HighsInt;
            let num_changed_cols = self.localdom.get_changed_cols().len();
            let decision = self.nodestack.last().unwrap().branchingdecision;
            let pass_stabilizer = self.orbits_valid_in_child_node(worker, &decision);
            self.localdom.change_bound(worker.mipdata().propagation(), decision, Reason::branching());
            let (lower_bound, other_child_lb, estimate) = {
                let c = self.nodestack.last().unwrap();
                (c.lower_bound, c.other_child_lb, c.estimate)
            };
            // std::max(a, b): `a` unless `a < b`
            let mut nodelb = if lower_bound < other_child_lb { other_child_lb } else { lower_bound };
            let mut prune = nodelb > self.get_cutoff_bound(worker) || self.localdom.infeasible();
            if !prune {
                self.localdom.propagate(worker.mipdata().propagation());
                prune = self.localdom.infeasible();
                if prune {
                    self.analyze_conflict(worker);
                }
            }
            if !prune {
                worker.context.plan().symmetries.propagate_orbitopes(worker.mipdata().propagation(), &mut self.localdom);
                prune = self.localdom.infeasible();
            }
            let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
            if !prune && pass_stabilizer {
                if let Some(o) = &orbits {
                    o.orbital_fixing(worker.mipdata().propagation(), worker.context.plan().symmetries, &mut self.localdom);
                    prune = self.localdom.infeasible();
                }
            }
            if prune {
                self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                self.localdom.clear_changed_cols_from(num_changed_cols);
                if self.count_tree_weight {
                    self.treeweight += std_ldexp(1.0, (-self.get_current_depth()) as i32);
                }
                continue;
            }

            if plunge {
                let olb = self.localdom.get_objective_lower_bound();
                if nodelb < olb {
                    nodelb = olb;
                }
                let node_to_queue = nodelb > worker.get_optimality_limit();
                if node_to_queue {
                    let depth = self.get_current_depth() + 1;
                    self.stash_node_to_processed(worker, lp, nodelb, estimate, depth);
                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    self.localdom.clear_changed_cols_from(num_changed_cols);
                    continue;
                }
            }

            let basis = self.nodestack.last().unwrap().node_basis.clone();
            let mut child = NodeData::new(nodelb, estimate, basis, if pass_stabilizer { orbits } else { None });
            lp.flush_domain(&mut self.localdom, false);
            child.domgchg_stack_pos = domchg_pos;
            self.nodestack.push(child);
            break;
        }

        if recover_basis {
            if let Some(b) = self.nodestack.last().unwrap().node_basis.clone() {
                lp.set_stored_basis(Some(b));
                lp.recover_basis();
            }
        }

        true
    }

    /// The lambda `selectBestScore` of `selectBranchingCandidate`.
    fn select_best_score(&self, worker: &ActiveWorker<'_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, min_score: &mut f64, final_selection: bool, best_first: bool) -> HighsInt {
        let pc = self.pc(worker);
        let nq = &worker.mipdata().nodequeue;
        let feastol = worker.mipdata().progress.feastol;
        let mut best: HighsInt = -1;
        let mut best_untested: HighsInt = -1;
        let mut best_untested_score = -1.0;
        let mut bestscore = -1.0;
        let mut bestnodes = -1.0;
        let mut bestnumnodes: i64 = 0;

        let oldminscore = *min_score;
        let denominators = pc.get_score_denominators();
        for (k, &(col, fracval)) in fracints.iter().enumerate() {
            if sb.upscore[k] <= oldminscore {
                sb.upscorereliable[k] = true;
            }
            if sb.downscore[k] <= oldminscore {
                sb.downscorereliable[k] = true;
            }

            let s = 1e-3
                * smin(
                    if sb.upscorereliable[k] { sb.upscore[k] } else { 0.0 },
                    if sb.downscorereliable[k] { sb.downscore[k] } else { 0.0 },
                );
            *min_score = smax(s, *min_score);

            let (up_known, down_known) = (sb.upscore[k] != kHighsInf, sb.downscore[k] != kHighsInf);
            let score = if sb.upscore[k] <= oldminscore || sb.downscore[k] <= oldminscore {
                pc.get_score_with(&denominators, col, smin(sb.upscore[k], oldminscore), smin(sb.downscore[k], oldminscore))
            } else if !up_known || !down_known {
                if final_selection { pc.get_score(col, fracval) } else { kHighsInf }
            } else {
                pc.get_score_with(&denominators, col, sb.upscore[k], sb.downscore[k])
            };

            if best_first && score == kHighsInf {
                let expected = Self::expected_score(pc, &denominators, (col, fracval), sb.upscore[k], sb.downscore[k]);
                if best_untested == -1 || expected > best_untested_score {
                    best_untested_score = expected;
                    best_untested = k as HighsInt;
                }
                continue;
            }

            debug_assert!(score >= 0.0);
            let upnodes = nq.num_nodes_up(col);
            let downnodes = nq.num_nodes_down(col);
            let mut nodes = 0.0;
            let numnodes = upnodes + downnodes;
            if upnodes != 0 || downnodes != 0 {
                nodes = (downnodes as f64 / numnodes as f64) * (upnodes as f64 / numnodes as f64);
            }
            // std::make_pair(nodes, numnodes) > std::make_pair(bestnodes, bestnumnodes)
            let pair_greater = bestnodes < nodes || (!(nodes < bestnodes) && bestnumnodes < numnodes);
            if score > bestscore || (score > bestscore - feastol && pair_greater) {
                bestscore = score;
                best = k as HighsInt;
                bestnodes = nodes;
                bestnumnodes = numnodes;
            }
        }
        if best_untested != -1 { best_untested } else { best }
    }

    /// The step `strongBranch` ends with when a branch is pruned or exceeds the
    /// optimality limit: open the other child, with the parent closed or not.
    fn open_other_child_after_strong_branch(&mut self, worker: &ActiveWorker<'_>, col: HighsInt, upbranch: bool, downval: f64, upval: f64, fracval: f64, opensubtrees: u8) {
        if upbranch {
            self.branch_downwards(worker, col, downval, fracval);
        } else {
            self.branch_upwards(worker, col, upval, fracval);
        }
        let n = self.nodestack.len();
        self.nodestack[n - 2].opensubtrees = opensubtrees;
        self.nodestack[n - 2].skip_depth_count = 1;
        self.depthoffset -= 1;
    }

    /// The lambda `strongBranch` of `selectBranchingCandidate`: true if the
    /// node was branched on its result, or closed.
    fn strong_branch(&mut self, playground: &mut Playground<'_, '_>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, candidate: HighsInt, upbranch: bool) -> bool {
        let ahead = playground.ahead;
        let pools_change = || {
            if let Some(ahead) = ahead {
                ahead.pools_change();
            }
        };
        let worker = &mut *playground.worker;
        let cu = candidate as usize;
        let (col, fracval) = fracints[cu];
        let upval = fracval.quick_ceil();
        let downval = fracval.quick_floor();

        let mut inferences: i64 = -(self.localdom.get_domain_change_stack().len() as i64) - 1;
        let boundtype = if upbranch { HighsBoundType::kLower } else { HighsBoundType::kUpper };
        let boundval = if upbranch { upval } else { downval };
        let domchg = HighsDomainChange::new(boundval, col, boundtype);

        let orbits = self.nodestack.last().unwrap().stabilizer_orbits.clone();
        let orbits = orbits.filter(|_| self.orbits_valid_in_child_node(worker, &domchg));
        Self::apply_branch(worker.mipdata().propagation(), worker.context.plan().symmetries, &mut self.localdom, domchg, orbits.as_deref());

        inferences += self.localdom.get_domain_change_stack().len() as i64;
        if self.localdom.infeasible() {
            pools_change();
            self.analyze_conflict(worker);
            self.pc_mut(worker).add_cutoff_observation(col, upbranch);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            self.localdom.clear_changed_cols();

            if !self.strip.inds.is_empty() {
                // propagation leaves no proof for this side of the strip, so get one
                // from the LP
                self.localdom.change_bound(worker.mipdata().propagation(), domchg, Reason::branching());
                let status = self.solve_trial(playground);
                self.localdom.backtrack(playground.worker.mipdata().progress.upper_limit);
                playground.lp.flush_domain(&mut self.localdom, false);
                if status == Status::kInfeasible && self.prune_empty_strip(playground.worker, playground.lp) {
                    return true;
                }
            }

            self.open_other_child_after_strong_branch(playground.worker, col, upbranch, downval, upval, fracval, 0);
            return true;
        }

        self.pc_mut(worker).add_inference_observation(col, inferences as HighsInt, upbranch);

        if let Some(ahead) = ahead {
            ahead.set_next(&domchg);
        }
        let status = self.solve_trial(playground);
        let worker = &mut *playground.worker;
        let lp = &mut *playground.lp;

        if HighsLpRelaxation::scaled_optimal(status) {
            lp.perform_aging(worker.context.view(&worker.context.inputs()), None, worker.global);

            let delta = if upbranch { upval - fracval } else { downval - fracval };
            let mut integerfeasible = false;
            let sol: &[f64] = &lp.get_solution().col_value;
            let solobj = self.check_sol(worker, sol, &mut integerfeasible);

            let mut objdelta = smax(solobj - lp.get_objective(), 0.0);
            if objdelta <= worker.mipdata().progress.epsilon {
                objdelta = 0.0;
            }

            if upbranch {
                sb.upscore[cu] = objdelta;
                sb.upscorereliable[cu] = true;
                self.mark_branching_var_up_reliable_at_node(col);
            } else {
                sb.downscore[cu] = objdelta;
                sb.downscorereliable[cu] = true;
                self.mark_branching_var_down_reliable_at_node(col);
            }
            self.pc_mut(worker).add_observation(col, delta, objdelta);
            self.analyze_solution(worker, ahead, fracints, sb, col, objdelta, sol);

            if HighsLpRelaxation::unscaled_primal_feasible(status) && integerfeasible {
                let cutoffbnd = self.get_cutoff_bound(worker);
                let source = if self.heuristic_costs.is_some() { kSolutionSourceHeuristic } else { kSolutionSourceBranching };
                pools_change();
                worker.publish(&lp.get_lp_solver().get_solution().col_value, solobj, source, true);
                if worker.get_upper_limit() < cutoffbnd {
                    lp.set_objective_limit(worker.context.view(&worker.context.inputs()), worker.get_upper_limit());
                }
            }

            if HighsLpRelaxation::unscaled_dual_feasible(status) {
                let solbound = lp.compute_objective_bound(worker.context.view(&worker.context.inputs()), worker.cutpool, worker.global, solobj);
                if upbranch {
                    sb.upbound[cu] = solbound;
                } else {
                    sb.downbound[cu] = solbound;
                }
                if solbound > worker.get_optimality_limit() {
                    pools_change();
                    self.add_bound_exceeding_conflict(worker, lp);

                    let pruned = solbound > self.get_cutoff_bound(worker);
                    if pruned {
                        worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
                    }

                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);

                    self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, if pruned { 0 } else { 1 });
                    let n = self.nodestack.len();
                    self.nodestack[n - 2].other_child_lb = solbound;
                    return true;
                }
            } else if solobj > self.get_cutoff_bound(worker) {
                pools_change();
                self.add_bound_exceeding_conflict(worker, lp);
                self.localdom.propagate(worker.mipdata().propagation());
                if self.localdom.infeasible() {
                    self.localdom.backtrack(worker.mipdata().progress.upper_limit);
                    lp.flush_domain(&mut self.localdom, false);
                    self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, 0);
                    return true;
                }
            }
        } else if status == Status::kInfeasible {
            worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
            pools_change();
            self.add_infeasible_conflict(worker, lp);
            self.pc_mut(worker).add_cutoff_observation(col, upbranch);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            lp.flush_domain(&mut self.localdom, false);

            if self.prune_empty_strip(worker, lp) {
                return true;
            }

            self.open_other_child_after_strong_branch(worker, col, upbranch, downval, upval, fracval, 0);
            return true;
        } else {
            // in case of an LP error we set the score of this variable to zero
            // to avoid choosing it as branching candidate if possible
            sb.downscore[cu] = 0.0;
            sb.upscore[cu] = 0.0;
            sb.downscorereliable[cu] = true;
            sb.upscorereliable[cu] = true;
            self.mark_branching_var_up_reliable_at_node(col);
            self.mark_branching_var_down_reliable_at_node(col);
        }

        self.localdom.backtrack(worker.mipdata().progress.upper_limit);
        lp.flush_domain(&mut self.localdom, false);
        false
    }

    /// Solves the LP of a trial and counts its iterations
    fn solve_trial(&mut self, playground: &mut Playground<'_, '_>) -> Status {
        let before = playground.lp.get_num_lp_iterations();
        let status = playground.solve_lp(&mut self.localdom);
        let numiters = playground.lp.get_num_lp_iterations() - before;
        self.lpiterations += numiters;
        self.sblpiterations += numiters;
        status
    }

    /// The lambda `pruneEmptyStrip`
    fn prune_empty_strip(&mut self, worker: &ActiveWorker<'_>, lp: &HighsLpRelaxation) -> bool {
        if !self.strip_empty(worker, lp) {
            return false;
        }
        worker.context.plan().debug_solution.node_pruned(&self.localdom, self.get_cutoff_bound(worker));
        self.localdom.clear_changed_cols();
        self.treeweight += std_ldexp(1.0, (1 - self.get_current_depth()) as i32);
        self.nodestack.last_mut().unwrap().opensubtrees = 0;
        true
    }

    /// Adds the proof of the last infeasible LP to the strip, and returns whether
    /// the strip has no integral point
    fn strip_empty(&mut self, worker: &ActiveWorker<'_>, lp: &HighsLpRelaxation) -> bool {
        // closing one side now and then is usual, so look only at long runs
        const kMinClosed: i64 = 100;
        self.strip.num_closed += 1;
        if self.strip.num_closed <= kMinClosed {
            return false;
        }

        let mut rhs = 0.0;
        if !lp.compute_dual_inf_proof(worker.global, &mut self.inds, &mut self.vals, &mut rhs) {
            return false;
        }
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let localdom = &self.localdom;
        let bounds = |col: HighsInt| (localdom.col_lower_[col as usize], localdom.col_upper_[col as usize]);
        let progress = inputs.progress;
        self.strip.add_proof(&mut self.inds, &mut self.vals, rhs, bounds, |col| ms.is_col_integral(col), progress.epsilon, progress.feastol)
    }

    /// One side of the lambda `analyzeSolution`: fixes `col` to `bound` by
    /// `boundtype`, propagates, and says whether the strong branching solution
    /// stays valid under the implied changes (false also when infeasible).
    fn probe_other_fixing(&mut self, worker: &mut ActiveWorker<'_>, ahead: Option<&Call>, boundtype: HighsBoundType, col: HighsInt, bound: f64, sol: &[f64]) -> bool {
        let feastol = worker.mipdata().progress.feastol;
        let num_changed_cols = self.localdom.get_changed_cols().len();
        let domchg_stack_size = self.localdom.get_domain_change_stack().len();

        // `changeBound(boundtype, col, val)`: the reason defaults to branching
        self.localdom.change_bound_col(worker.mipdata().propagation(), boundtype, col, bound, Reason::branching());
        if !self.localdom.infeasible() {
            self.localdom.propagate(worker.mipdata().propagation());
        }
        if self.localdom.infeasible() {
            if let Some(ahead) = ahead {
                ahead.pools_change();
            }
            self.analyze_conflict(worker);
            self.localdom.backtrack(worker.mipdata().progress.upper_limit);
            self.localdom.clear_changed_cols_from(num_changed_cols);
            return false;
        }

        let domchgstack = self.localdom.get_domain_change_stack();
        let new_stack_size = domchgstack.len();
        let mut solution_valid = true;
        for j in domchg_stack_size + 1..new_stack_size {
            let ch = &domchgstack[j];
            if ch.boundtype == HighsBoundType::kLower {
                if ch.boundval > sol[ch.column as usize] + feastol {
                    solution_valid = false;
                    break;
                }
            } else if ch.boundval < sol[ch.column as usize] - feastol {
                solution_valid = false;
                break;
            }
        }

        self.localdom.backtrack(worker.mipdata().progress.upper_limit);
        self.localdom.clear_changed_cols_from(num_changed_cols);
        solution_valid
    }

    /// The lambda `analyzeSolution` of `selectBranchingCandidate`.
    fn analyze_solution(&mut self, worker: &mut ActiveWorker<'_>, ahead: Option<&Call>, fracints: &[(HighsInt, f64)], sb: &mut SbScores, col: HighsInt, objdelta: f64, sol: &[f64]) {
        let feastol = worker.mipdata().progress.feastol;
        for k in 0..fracints.len() {
            let (kcol, otherfracval) = fracints[k];
            if kcol == col {
                continue;
            }
            let kc = kcol as usize;
            let otherdownval = otherfracval.quick_floor();
            let otherupval = otherfracval.quick_ceil();
            if sol[kc] <= otherdownval + feastol {
                // Nothing new: the score cannot improve, or it is zero already and
                // another sample of zero changes little
                if sb.downscore[k] <= smax(objdelta, feastol) {
                    continue;
                }
                if self.localdom.col_upper_[kc] > otherdownval + feastol
                    && !self.probe_other_fixing(worker, ahead, HighsBoundType::kUpper, kcol, otherdownval, sol)
                {
                    continue;
                }
                if objdelta <= feastol {
                    self.pc_mut(worker).add_observation(kcol, otherdownval - otherfracval, objdelta);
                    self.mark_branching_var_down_reliable_at_node(kcol);
                }
                sb.downscore[k] = smin(sb.downscore[k], objdelta);
            } else if sol[kc] >= otherupval - feastol {
                if sb.upscore[k] <= smax(objdelta, feastol) {
                    continue;
                }
                if self.localdom.col_lower_[kc] < otherupval - feastol
                    && !self.probe_other_fixing(worker, ahead, HighsBoundType::kLower, kcol, otherupval, sol)
                {
                    continue;
                }
                if objdelta <= feastol {
                    self.pc_mut(worker).add_observation(kcol, otherupval - otherfracval, objdelta);
                    self.mark_branching_var_up_reliable_at_node(kcol);
                }
                sb.upscore[k] = smin(sb.upscore[k], objdelta);
            }
        }
    }

    fn parent_info(&self) -> Option<ParentInfo> {
        self.get_parent_node_data().map(|p| ParentInfo {
            branchingdecision: p.branchingdecision,
            lp_objective: p.lp_objective,
            branching_point: p.branching_point,
            has_orbits: p.stabilizer_orbits.is_some(),
            orbit_cols_empty: p.stabilizer_orbits.as_ref().map_or(true, |o| o.orbit_cols.is_empty()),
        })
    }

    /// The cutoff observation `evaluateNode` records for the parent's branching.
    fn parent_cutoff_observation(&mut self, worker: &mut ActiveWorker<'_>, parent: &Option<ParentInfo>) {
        if let Some(p) = parent {
            if p.lp_objective != -kHighsInf && p.branching_point != p.branchingdecision.boundval {
                let upbranch = p.branchingdecision.boundtype == HighsBoundType::kLower;
                self.pc_mut(worker).add_cutoff_observation(p.branchingdecision.column, upbranch);
            }
        }
    }

    /// The block `evaluateNode` repeats when the local domain is infeasible.
    fn node_domain_infeasible(&mut self, worker: &mut ActiveWorker<'_>, parent: &Option<ParentInfo>) {
        self.localdom.clear_changed_cols();
        self.parent_cutoff_observation(worker, parent);
        self.analyze_conflict(worker);
    }

    fn analyze_conflict(&mut self, worker: &mut ActiveWorker<'_>) {
        let inputs = worker.context.inputs().conflict_inputs();
        let pc = self.heuristic_costs.as_mut().unwrap_or(worker.pc);
        self.localdom.conflict_analysis(inputs, worker.conflicts, worker.global, pc);
    }

    /// `applyBranch`: changes a bound of a copy of the node's domain as the search
    /// does for a branch, and propagates it. The orbits are those of the node if they
    /// are valid in this child, else None
    pub(super) fn apply_branch(ctx: Propagation<'_>, sym: &HighsSymmetries, domain: &mut HighsDomain, branch: HighsDomainChange, orbits: Option<&StabilizerOrbits>) {
        domain.change_bound(ctx, branch, Reason::branching());
        domain.propagate(ctx);
        if domain.infeasible() {
            return;
        }
        match orbits {
            Some(orbits) => {
                orbits.orbital_fixing(ctx, sym, domain);
            }
            None => {
                sym.propagate_orbitopes(ctx, domain);
            }
        }
    }

    /// The lambda `lpUnbounded` of `branch`. With all integer columns fixed, an LP
    /// that is unbounded at a primal feasible point gives a feasible point of the
    /// MIP and a ray in the continuous columns alone, so the MIP is unbounded.
    /// Pruning the node as infeasible instead would discard that proof and could
    /// let the search conclude "optimal".
    fn lp_unbounded(&mut self, worker: &ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        if lp.get_status() != Status::kUnbounded
            || lp.get_lp_solver().get_info().primal_solution_status != kSolutionStatusFeasible
            || !lp.ray_proven(worker.context.view(&worker.context.inputs()), worker.cutpool)
        {
            return false;
        }
        worker.context.plan().unbounded_node_found.store(true, std::sync::atomic::Ordering::Relaxed);
        self.cutoff_node();
        true
    }
}

/// Which splits `split_any_of` takes
enum SplitHelps {
    Matters,
    RaisesBound,
    /// `in_proof` is what `get_cols_of_proof` returns, and `ray` whether that is of a ray
    HasPart { in_proof: Vec<bool>, ray: bool },
}

/// The scores `selectBranchingCandidate` keeps per fractional column; the
/// C++ lambdas capture them by reference.
#[derive(Default)]
struct SbScores {
    upscore: Vec<f64>,
    downscore: Vec<f64>,
    upscorereliable: Vec<bool>,
    downscorereliable: Vec<bool>,
    upbound: Vec<f64>,
    downbound: Vec<f64>,
    /// the candidates to ask for ahead, by their expected score
    askqueue: Vec<AskEntry>,
}

/// An expected score and its candidate: `std::pair<double, HighsInt>` with -k
#[derive(Clone, Copy, PartialEq)]
struct AskEntry(f64, usize);

impl Eq for AskEntry {}

impl PartialOrd for AskEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AskEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

impl SbScores {
    fn reset(&mut self, numfrac: usize, lower_bound: f64) {
        for (values, value) in [
            (&mut self.upscore, kHighsInf), (&mut self.downscore, kHighsInf),
            (&mut self.upbound, lower_bound), (&mut self.downbound, lower_bound),
        ] {
            values.clear();
            values.resize(numfrac, value);
        }
        for reliable in [&mut self.upscorereliable, &mut self.downscorereliable] {
            reliable.clear();
            reliable.resize(numfrac, false);
        }
    }
}

/// A node can have a feasible LP and no integral point in a strip
/// lower <= sum vals_i * x_inds_i <= upper that is unbounded along its
/// direction. Closing one side of a fractional column at a time then never
/// ends. This is the strip that the infeasible LPs of `branch` have proved for
/// the current node, with integral coefficients and sides
#[derive(Default)]
struct Strip {
    num_closed: i64,
    inds: Vec<HighsInt>,
    vals: Vec<f64>,
    lower: f64,
    upper: f64,
}

impl Strip {
    /// The rest of `stripEmpty`, for the proof sum vals_i * x_inds_i <= rhs. `bounds`
    /// are those of the node
    #[allow(clippy::too_many_arguments)]
    fn add_proof(
        &mut self, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, rhs: f64, bounds: impl Fn(HighsInt) -> (f64, f64),
        is_integral: impl Fn(HighsInt) -> bool, epsilon: f64, feastol: f64,
    ) -> bool {
        // Large coefficients would magnify the rounding errors of the right hand side
        const kMaxCoef: f64 = 1000.0;
        // the proof is a globally valid inequality. Within the bounds of this node,
        // move all columns to the right hand side except for the integral ones that
        // the node does not bound on both sides
        let mut upper = HighsCDouble::from(rhs);
        let mut magnitude = rhs.abs();
        let mut len = 0;
        for i in 0..inds.len() {
            let col = inds[i];
            let (lb, ub) = bounds(col);
            if is_integral(col) && (lb == -kHighsInf || ub == kHighsInf) {
                inds[len] = col;
                vals[len] = vals[i];
                len += 1;
                continue;
            }
            let bound = if vals[i] > 0.0 { lb } else { ub };
            if bound.abs() == kHighsInf {
                return false;
            }
            upper -= HighsCDouble::from(vals[i]) * bound;
            magnitude += (vals[i] * bound).abs();
        }
        if len < 2 {
            return false;
        }
        inds.truncate(len);
        vals.truncate(len);

        // divide by the first coefficient, since a proof comes with any factor, and
        // scale to coprime integers. The columns have no bound, so that an error in
        // the ratio of two coefficients is not covered by any change of the right
        // hand side: accept rounding errors of the proof only
        let first = vals[0].abs();
        for val in vals.iter_mut() {
            *val /= first;
        }
        let scale = HighsIntegers::integral_scale(vals, epsilon, epsilon);
        if scale == 0.0 {
            return false;
        }
        let int0 = scale.quick_round();
        let mut divisor: i64 = 0;
        for val in vals.iter_mut() {
            let intval = (*val * scale).quick_round();
            if intval == 0.0
                || intval.abs() > kMaxCoef
                || (HighsCDouble::from(*val) * int0 - intval).to_f64().abs() > kHighsTiny * intval.abs()
            {
                return false;
            }
            *val = intval;
            divisor = HighsIntegers::gcd(divisor, intval as i64);
        }
        // the scale can leave a common divisor
        let divisor = divisor as f64;
        for val in vals.iter_mut() {
            *val /= divisor;
        }
        // the proof leaves out terms of up to epsilon and its side is rounded. Once
        // scaled, these errors must stay within the tolerance of the rounding below
        let factor = int0 / (first * divisor);
        if factor * (epsilon + kHighsTiny * magnitude) > feastol {
            return false;
        }
        let upper = (upper / first * int0 / divisor + feastol).floor().to_f64();

        let sign = if vals[0] > 0.0 { 1.0 } else { -1.0 };
        for val in vals.iter_mut() {
            *val *= sign;
        }
        if *inds != self.inds || *vals != self.vals {
            self.inds.clone_from(inds);
            self.vals.clone_from(vals);
            self.lower = -kHighsInf;
            self.upper = kHighsInf;
        }
        if sign > 0.0 {
            self.upper = smin(self.upper, upper);
        } else {
            self.lower = smax(self.lower, -upper);
        }
        self.lower > self.upper
    }
}

/// `std::min(a, b)`: `a` unless `b < a`.
#[inline]
pub(super) fn smin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max(a, b)`: `a` unless `a < b`.
#[inline]
pub(super) fn smax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// What `evaluateNode` reads of the parent node, which it never changes.
#[derive(Clone)]
struct ParentInfo {
    branchingdecision: HighsDomainChange,
    lp_objective: f64,
    branching_point: f64,
    has_orbits: bool,
    orbit_cols_empty: bool,
}

/// `TEST_CASE("mip-open-nodes-time-limit")` of `check/TestMipSolver.cpp`
#[test]
fn mip_open_nodes_time_limit() {
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::h_struct::HighsProfiling;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::lp_data::highs_lp::HighsLp;
    use crate::mip::highs_mip_solver::HighsMipSolver;
    use crate::mip::highs_mip_solver_data::{HighsMipSolverData, search_inputs};
    use crate::mip::highs_mip_worker::HighsMipWorker;
    use crate::mip::highs_separation::{RoundSolver, SeparationRound};

    // At the end of a dive every open node is propagated and goes to the queue.
    // For a deep dive that can take minutes. After the time limit no open node is
    // looked at, and one node stands in for all of them
    let num_col = 6;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0; 6];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0; 6];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    // x_0 = 1 needs x_i = 1 for all i
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = (0..=num_col).collect();
    lp.a_matrix_.index_ = vec![0; 6];
    lp.a_matrix_.value_ = vec![1.0; 6];
    lp.a_matrix_.value_[0] = 1.0 - num_col as f64;
    lp.set_matrix_dimensions();

    for late in [false, true] {
        // The clock of this MIP stands at zero
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", false);
        highs.set_option_value("time_limit", if late { 0.0 } else { kHighsInf });
        let callback = HighsCallback::new(&mut highs);
        let mut solver = HighsMipSolver::new(&callback, highs.get_options(), &lp, &HighsSolution::default(), false, 0);
        solver.set_profiling(HighsProfiling::default().for_worker(false));
        let mut data = HighsMipSolverData::new(&solver);
        data.progress.feastol = 1e-6;
        data.rowintegral.push(1);
        data.setup_propagation_rows(&lp);
        data.domains[0].setup_propagation(
            &solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, &data.row_side_magnitude, &data.row_coef_error, None,
        );
        data.pseudocosts[0] = Box::new(HighsPseudocost::with_num_col(num_col, 8));
        let inputs = search_inputs!(data, false);
        data.lps[0].load_model(MipView::Serial(&solver, &inputs), &data.domains[0]).unwrap();
        let worker = HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
        data.workers.push(worker);

        let (mut round, worker, _) = SeparationRound::serial(&solver, &mut data, false);
        let (relaxation, mut active) = round.search(RoundSolver::Serial(&solver), worker);
        active.with_search(|search, active| {
            search.install_node(active, relaxation, OpenNode::new(Vec::new(), Vec::new(), 2.0, 3.0, 1, None));
            for col in 0..num_col {
                search.branch_upwards(active, col, 1.0, 0.5);
            }
            search.cutoff_node();
            search.stash_open_nodes(active, relaxation);
            assert!(!search.has_node());
            assert!(search.get_local_domain().get_domain_change_stack().is_empty());
            assert_eq!(search.treeweight == 0.0, late);
        });
        // Of the other children, all but that of x_0 are infeasible
        assert_eq!(active.state.processed_nodes.len(), 1);
        let node = &active.state.processed_nodes[0].0;
        assert_eq!(node.lower_bound, 2.0);
        assert_eq!(node.domchgstack.len(), if late { 0 } else { 1 });
    }
}

#[test]
fn strip_closes_when_two_proofs_leave_no_integral_side() {
    let free = |_: HighsInt| (-kHighsInf, kHighsInf);
    let add = |strip: &mut Strip, vals: [f64; 2], rhs: f64| {
        strip.add_proof(&mut vec![0, 1], &mut vals.to_vec(), rhs, free, |_| true, 1e-9, 1e-6)
    };
    // 0.3 x - 0.2 y <= 0.17 is 3 x - 2 y <= 1, any factor aside
    let mut strip = Strip::default();
    assert!(!add(&mut strip, [0.3, -0.2], 0.17));
    assert_eq!((strip.inds.as_slice(), strip.vals.as_slice()), (&[0, 1][..], &[3.0, -2.0][..]));
    assert_eq!((strip.lower, strip.upper), (-kHighsInf, 1.0));
    // 3 x - 2 y >= 1 leaves one value, and >= 1.5 leaves none
    assert!(!add(&mut strip, [-6.0, 4.0], -2.0));
    assert_eq!((strip.lower, strip.upper), (1.0, 1.0));
    assert!(add(&mut strip, [-6.0, 4.0], -3.0));
    // Another direction starts another strip
    assert!(!add(&mut strip, [1.0, 1.0], 5.5));
    assert_eq!((strip.vals.as_slice(), strip.lower, strip.upper), (&[1.0, 1.0][..], -kHighsInf, 5.0));
}

#[test]
fn strip_moves_bounded_columns_to_the_side() {
    // z is in [2, 4], so 2 x - 4 y + z <= 9 proves 2 x - 4 y <= 7, or x - 2 y <= 3
    let bounds = |col: HighsInt| if col == 2 { (2.0, 4.0) } else { (-kHighsInf, kHighsInf) };
    let mut strip = Strip::default();
    let (mut inds, mut vals) = (vec![0, 1, 2], vec![2.0, -4.0, 1.0]);
    assert!(!strip.add_proof(&mut inds, &mut vals, 9.0, bounds, |_| true, 1e-9, 1e-6));
    assert_eq!((inds, vals, strip.upper), (vec![0, 1], vec![1.0, -2.0], 3.0));
    // A continuous column without the bound that the proof needs says nothing
    let mut strip = Strip::default();
    let (mut inds, mut vals) = (vec![0, 1, 2], vec![2.0, -4.0, 1.0]);
    assert!(!strip.add_proof(&mut inds, &mut vals, 9.0, |_| (-kHighsInf, kHighsInf), |col| col != 2, 1e-9, 1e-6));
    assert!(strip.inds.is_empty());
}
