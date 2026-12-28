//! Port of `mip/HighsTreeSearch.h` and `mip/HighsTreeSearch.cpp`: the tree
//! search of the MIP solver, from the root node to the end of the search or the
//! next restart.
#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::highs_log_dev;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::{HighsBasisStatus, HighsLogType, HighsModelStatus, kHighsIInf, kHighsInf};
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling};
use crate::lp_data::highs_callback::kExternalMipSolutionQueryOriginBeforeDive;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_solution::is_basis_consistent;
use crate::mip::highs_clique_table::CliqueUpdates;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::HighsBoundType;
use crate::mip::highs_lanes::{HighsLanes, kShareOfRound};
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status as LpStatus};
use crate::mip::highs_mip_solver::{HighsMipSolver, new_pseudocost};
use crate::mip::highs_mip_solver_data::{HeuristicBudget, HighsMipSolverData, kSolutionSourceNone, search_inputs};
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker, MipView, ParallelSearch};
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_round_end::{HighsRoundEnd, Participation};
use crate::mip::highs_search::{HighsSearch, NodeResult};
use crate::mip::highs_search_control::Part;
use crate::mip::highs_separation::{RoundSolver, SeparationRound};
use crate::mip::highs_trials_ahead::HighsTrialHelpers;
use crate::mip::highs_work_clock::{HighsWorkClock, Scope};
use crate::mip::mip_timer::*;
use crate::parallel::highs_parallel::{TaskGroup, thread_num};
use crate::util::highs_c_double::{HighsCDouble, std_ldexp};
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_integers::HighsIntegers;

/// `HighsTreeSearch::Outcome`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    kFinished,
    kRestart,
    kPause,
}

/// Each worker votes at the end of a round on its own estimate of the tree's size
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestartVote {
    kNoCheck,
    kNoHugeTree,
    kHugeTree,
    kWouldRestart,
}

/// Maximum node processing budget for each worker in a batch during parallel
const kMaxNodesPerWorker: HighsInt = 100;

/// `std::min` on doubles: `(b < a) ? b : a`.
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

fn start_clock(ms: &HighsMipSolver, clock: HighsInt) {
    ms.profiling().expect("serial MIP profile").start(clock, false);
}

fn stop_clock(ms: &HighsMipSolver, clock: HighsInt) {
    ms.profiling().expect("serial MIP profile").stop(clock);
}

/// `mip_opportunistic_search`, which `mip_search_simulate_concurrency` overrides.
fn opportunistic(options: &HighsOptions) -> bool {
    options.mip_opportunistic_search && !options.mip_search_simulate_concurrency
}

/// Owns the choice of the workers' nodes, the rounds they run in and what is
/// synchronised between rounds. The workers, the node queue, the global domain,
/// the pools and the incumbent stay in `HighsMipSolverData`, which every call
/// borrows: other parts of the MIP solver read them there.
///
/// `new` reads the state at the start of the tree search, so call it where C++
/// constructs `HighsTreeSearch`. Keep the object after `kPause`: another `run`
/// goes on with the search. After `kRestart` or `kFinished` it is used up.
pub struct HighsTreeSearch {
    // Workers. The master worker has the global data to itself until there are
    // more workers, and then gets copies like the others.
    max_num_workers: HighsInt,
    num_workers: HighsInt,

    /// The clock of the longest worker in a round that had lanes, until they are
    /// closed
    longest_worker_of_lanes: Option<i64>,
    /// The clocks at which the workers of the last round finished, and 0 for a
    /// thread without one
    finish: Vec<i64>,

    // Restarts. The values of the last check are updated between rounds.
    num_huge_tree_estim: HighsInt,
    num_nodes_last_check: i64,
    next_check: i64,
    treeweight_last_check: f64,
    upper_lim_last_check: f64,
    lower_bound_last_check: f64,

    // The choice of nodes: from the node queue to each worker's prepared_nodes
    last_lb_leave: i64,
    num_queue_leaves: i64,

    max_nodes_per_worker_lim: HighsInt,

    num_stall_nodes: i64,

    // What a round needs from the ones before it
    started: bool,
    search_indices: Vec<HighsInt>,
    worker_restart_votes: Vec<RestartVote>,
    stall_nodes_per_worker: Vec<HighsInt>,
    /// Don't separate the root node again
    root_node: bool,
    node_lim: HighsInt,
}

impl HighsTreeSearch {
    pub fn new(ms: &HighsMipSolver, md: &HighsMipSolverData) -> Self {
        let max_num_workers = ms.get_max_num_workers();
        HighsTreeSearch {
            max_num_workers,
            num_workers: 1,
            finish: Vec::new(),
            num_huge_tree_estim: 0,
            num_nodes_last_check: md.progress.num_nodes,
            longest_worker_of_lanes: None,
            next_check: md.progress.num_nodes,
            treeweight_last_check: 0.0,
            upper_lim_last_check: md.progress.upper_limit,
            lower_bound_last_check: md.progress.lower_bound,
            last_lb_leave: 0,
            num_queue_leaves: 0,
            max_nodes_per_worker_lim: if max_num_workers > 1 { kMaxNodesPerWorker } else { 10000 },
            num_stall_nodes: 0,
            started: false,
            search_indices: Vec::new(),
            worker_restart_votes: Vec::new(),
            stall_nodes_per_worker: Vec::new(),
            root_node: true,
            node_lim: 0,
        }
    }

    /// The workers of an earlier search live until the next one starts: whether
    /// there are several is visible to the root node in between.
    fn destroy_old_workers(md: &mut HighsMipSolverData) {
        if md.workers.len() <= 1 {
            return;
        }
        md.domains.truncate(1);
        md.lps.truncate(1);
        md.pseudocosts.truncate(1);
        md.workers.truncate(1);
        md.cutpools.truncate(1);
        md.conflictpools.truncate(1);
    }

    /// The pools of a worker, which its domain gets as well
    fn add_worker_pools(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        let options = ms.options();
        md.domains.push(HighsDomain::clone_boxed(md.get_domain(), md.locked_pools()));
        let index = md.cutpools.len() as HighsInt;
        md.cutpools.push(Box::new(HighsCutPool::new(ms.num_col(), options.mip_pool_age_limit, options.mip_pool_soft_limit, index)));
        md.conflictpools.push(Box::new(HighsConflictPool::new(5 * options.mip_pool_age_limit, options.mip_pool_soft_limit)));
        let domain = md.domains.last_mut().unwrap();
        domain.add_cutpool(md.cutpools.last_mut().unwrap());
        debug_assert!(domain.get_domain_change_stack().is_empty());
        domain.add_conflict_pool(md.conflictpools.last_mut().unwrap());
        md.pseudocosts.push(new_pseudocost(ms, &md.progress.post_solve_stack));
    }

    fn create_new_workers(ms: &HighsMipSolver, md: &mut HighsMipSolverData, num_new_workers: HighsInt) -> Result<(), HighsModelStatus> {
        if num_new_workers <= 0 {
            return Ok(());
        }
        // Remove all cuts from non-global pool for copied LP
        let mut copy = Box::new(HighsLpRelaxation::clone_from_other(md.get_lp())?);
        copy.remove_worker_specific_rows(ms.num_row(), &md.firstrootbasis);
        md.lps.push(copy);
        for i in 0..num_new_workers {
            if i != 0 {
                let copy = HighsLpRelaxation::clone_from_other(md.lps.last().unwrap())?;
                md.lps.push(Box::new(copy));
            }
            Self::add_worker_pools(ms, md);
            let mut worker = HighsMipWorker::new(ms, md.domains.last().unwrap(), &md.progress, md.propagation());
            // `notifyCutPoolsLpCopied(1)`
            for (pool, cut) in md.lps.last().unwrap().copied_cuts(ms.num_row()) {
                md.cutpools[pool].increase_num_lps(cut, 1);
            }
            // the worker isn't among the others yet
            worker.randgen.initialise(ms.options().random_seed as HighsUInt + md.workers.len() as HighsUInt);
            md.debug_solution.register_domain(worker.search().get_local_domain());
            md.workers.push(worker);
        }
        Ok(())
    }

    /// Use case: Change pointers in master worker to local copies of global info
    fn construct_additional_worker_data(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        debug_assert!(md.cutpools.len() == 1 && md.conflictpools.len() == 1);
        Self::add_worker_pools(ms, md);
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let worker = &mut md.workers[0];
        worker.reset_search(ms.submip, &md.domains[1], ctx);
        worker.reset_sepa(ms);
    }

    fn more_workers_wanted(&self, md: &HighsMipSolverData) -> bool {
        self.num_workers < self.max_num_workers && md.nodequeue.num_nodes() > self.num_workers as i64
    }

    fn add_workers(&mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData) -> Result<(), HighsModelStatus> {
        let new_max_num_workers = std::cmp::min(md.nodequeue.num_nodes() as HighsInt, self.max_num_workers);
        md.get_pseudo_cost_mut().remove_changed();
        if self.num_workers == 1 {
            Self::construct_additional_worker_data(ms, md);
        }
        Self::create_new_workers(ms, md, new_max_num_workers - self.num_workers)?;
        self.num_workers = new_max_num_workers;
        Ok(())
    }

    fn sync_solutions(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        // Note: Upper bound / limit of workers updated via addIncumbent
        for worker in 0..md.workers.len() {
            for (sol, obj, source) in std::mem::take(&mut md.workers[worker].solutions_) {
                md.add_incumbent(ms, &sol, obj, source, true, false);
            }
            for sol in std::mem::take(&mut md.workers[worker].solutions_to_repair_) {
                md.add_repaired_incumbent(ms, &sol);
            }
        }
    }

    /// C++ defers what the workers' domains are told of the conflict pool to the
    /// end, where each does so in a task. Here a change waits in the inbox of the
    /// domain until its bounds change, so there is nothing to defer: the bounds
    /// that it is taken in with are the same. The global domain takes in its own
    /// before a clique of a synced cut can change its bounds.
    fn sync_pools(ms: &HighsMipSolver, md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() || md.parallel_lock_active() {
            return;
        }
        let model = ms.model();
        let (conflicts, worker_conflicts) = md.conflictpools.split_first_mut().unwrap();
        let (cuts, worker_cuts) = md.cutpools.split_first_mut().unwrap();
        let mut updates = CliqueUpdates {
            parallel: false,
            upper_limit: md.progress.upper_limit,
            debug_solution: &md.debug_solution,
            nodequeue: &mut md.nodequeue,
            pruned_treeweight: &mut md.pruned_treeweight,
        };
        cuts.begin_sync();
        for &i in indices {
            worker_conflicts[i as usize].copy_conflicts_to(conflicts);
            worker_cuts[i as usize].sync_cut_pool(model, &md.debug_solution, cuts, |inds, vals, rhs| {
                if inds.len() <= 100 {
                    md.cliquetable.extract_cliques_from_cut(
                        &mut updates, &mut md.implications, &mut md.domains[0], md.progress.feastol,
                        md.num_clique_entries_after_presolve, inds, vals, rhs,
                    );
                }
            });
        }
        cuts.end_sync();
        cuts.perform_aging();
        // Apply the age resets that the workers buffered while the pool was locked
        conflicts.perform_aging(true);

        // Those of all workers, also of one that had no node in this round
        for pool in worker_conflicts {
            pool.clear();
        }
    }

    fn sync_global_domain(md: &mut HighsMipSolverData, indices: &[HighsInt]) {
        if !md.has_multiple_workers() {
            return;
        }
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let (global, workers) = md.domains.split_first_mut().unwrap();
        for &i in indices {
            for domchg in workers[i as usize].get_domain_change_stack() {
                let c = domchg.column as usize;
                if (domchg.boundtype == HighsBoundType::kLower && domchg.boundval > global.col_lower_[c])
                    || (domchg.boundtype == HighsBoundType::kUpper && domchg.boundval < global.col_upper_[c])
                {
                    global.change_bound(ctx, *domchg, Reason::unspecified());
                }
            }
        }
    }

    fn do_reset_worker_domain(
        ms: MipView<'_>, global: &HighsDomain, domain: &mut HighsDomain, local: &HighsCutPool,
        lp: &mut HighsLpRelaxation, worker: &mut HighsMipWorker,
    ) {
        // Any thread can take this task, so its work is not counted on the clock of
        // the one that does
        let _uncounted = Scope::new(false);
        let ctx = ms.mipdata().propagation();
        for domchg in global.get_domain_change_stack() {
            domain.change_bound(ctx, *domchg, Reason::unspecified());
            if domain.infeasible() {
                return;
            }
        }
        debug_assert_eq!(global.col_lower_, domain.col_lower_);
        debug_assert_eq!(global.col_upper_, domain.col_upper_);
        domain.set_domain_change_stack(ctx, &[]);
        worker.search_mut().reset_local_domain(ms, local, domain, lp);
        domain.clear_changed_cols();
    }

    /// The tasks of `resetGlobalDomain`. The lock of the parallel search is off in
    /// them, so they propagate as the main thread does
    fn reset_worker_domains(&self, ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        let mut results: Vec<_> = (0..self.num_workers)
            .map(|_| (RefCell::new(ms.profiling().unwrap().for_worker(ms.submip)), 0))
            .collect();
        let (global, domains) = md.domains.split_first_mut().unwrap();
        let (global, pools) = (&**global, &md.cutpools);
        let shared = ParallelSearch {
            inputs: search_inputs!(md, false), domain: global, cuts: &pools[0], conflicts: &md.conflictpools[0],
            options: ms.options(), model: ms.model(), original: ms.orig_model(), timer: &ms.timer_, submip: ms.submip,
            submip_level: ms.submip_level, worker_count: md.workers.len(),
            terminator: &ms.terminator_, termination_status: &ms.termination_status_,
        };
        let shared = &shared;
        let jobs = md.workers.iter_mut().zip(&mut md.lps).zip(domains.iter_mut().zip(&pools[1..])).zip(&mut results)
            .map(|(((worker, lp), (domain, local)), (profile, thread))| move || {
                Self::do_reset_worker_domain(MipView::Parallel(shared, profile), global, domain, local, lp, worker);
                *thread = thread_num() as usize;
            });
        run_jobs(ms.options(), self.num_workers as usize, jobs);
        for (profile, thread) in results {
            ms.profiling().unwrap().merge_worker(&mut profile.into_inner(), thread);
        }
    }

    fn reset_global_domain(&self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, force: bool, reset_workers: bool) {
        // if global propagation found bound changes, we update the domain
        if md.get_domain().get_changed_cols().is_empty() && !force {
            return;
        }
        start_clock(ms, kMipClockUpdateLocalDomain as HighsInt);
        highs_log_dev!(
            &ms.options().log_options,
            HighsLogType::kInfo,
            "added {} global bound changes\n", md.get_domain().get_changed_cols().len() as HighsInt,
        );
        let state = md.implications.state(md.progress.upper_limit, md.parallel_lock_active());
        md.cliquetable.cleanup_fixed(state, &mut md.domains[0]);
        if md.has_multiple_workers() && reset_workers {
            // Sync worker domains here. cleanupFixed might have found extra changes
            self.reset_worker_domains(ms, md);
        }
        let changed: Vec<HighsInt> = md.get_domain().get_changed_cols().clone();
        for col in changed {
            md.cleanup_varbounds(col);
        }

        let (domain, ctx) = md.domain_for_propagation();
        domain.set_domain_change_stack(ctx, &[]);
        if !md.has_multiple_workers() {
            md.workers[0].search_mut().reset_local_domain(
                MipView::Serial(ms, &search_inputs!(md, false)), &md.cutpools[0], &md.domains[0], &mut md.lps[0],
            );
        }
        md.get_domain_mut().clear_changed_cols();
        md.remove_fixed_indices();
        stop_clock(ms, kMipClockUpdateLocalDomain as HighsInt);
    }

    fn sync_global_pseudo_cost(md: &mut HighsMipSolverData) {
        if !md.has_multiple_workers() {
            return;
        }
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        for worker in workers {
            global.flush_pseudo_cost(worker);
        }
    }

    fn reset_worker_pseudo_costs(&self, options: &HighsOptions, md: &mut HighsMipSolverData) {
        if !md.has_multiple_workers() {
            return;
        }
        // The search indices are always the first workers. In multi-worker mode
        // even the master has its own copy after slot 0.
        let (global, workers) = md.pseudocosts.split_first_mut().unwrap();
        reset_pseudo_costs(options, global, &mut workers[..self.search_indices.len()]);
    }

    fn check_restart(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker, mut num_worker_votes: HighsInt, curr_tree_weight: HighsCDouble) -> RestartVote {
        let options = ms.options();
        let n_nodes = worker.search().nnodes + md.progress.num_nodes;
        let incumbent_rule = options.mip_restart_tree_incumbent_rule;
        let incumbent_allows = incumbent_rule == 0 || (incumbent_rule == 1) == (worker.upper_limit != kHighsInf);
        if ms.submip || n_nodes < self.next_check || !options.mip_allow_restart || !incumbent_allows {
            return RestartVote::kNoCheck;
        }
        let n_tree_restarts = md.num_restarts - md.num_restarts_root;
        let tree_weight = curr_tree_weight + md.pruned_treeweight;
        let curr_node_estim = (self.num_nodes_last_check - md.num_nodes_before_run) as f64
            + (n_nodes - self.num_nodes_last_check) as f64 * (1.0 - tree_weight).to_f64()
                / max_f((tree_weight - self.treeweight_last_check).to_f64(), md.progress.epsilon);

        let mut active_integer_ratio = 1.0 - md.percentage_inactive_integers() / 100.0;
        active_integer_ratio *= active_integer_ratio;
        let mut huge_tree = false;

        let mut gap_reduction = 1.0;
        if worker.upper_limit != kHighsInf {
            let old_gap = self.upper_lim_last_check - self.lower_bound_last_check;
            let new_gap = worker.upper_limit - md.progress.lower_bound;
            gap_reduction = old_gap / new_gap;
        }

        if gap_reduction < 1.0 + (options.mip_restart_tree_gap_reduction / active_integer_ratio)
            && curr_node_estim
                >= active_integer_ratio * options.mip_restart_tree_size_factor * (n_nodes - md.num_nodes_before_run) as f64
        {
            huge_tree = true;
        } else {
            num_worker_votes = -kHighsIInf;
        }

        let min_huge_tree_offset =
            (md.progress.num_leaves + worker.search().nleaves - md.progress.num_leaves_before_run) / 1000;
        let min_huge_tree_estim = HighsIntegers::nearest_integer(
            active_integer_ratio
                * (options.mip_restart_tree_min_estimates + min_huge_tree_offset as f64)
                * options.mip_restart_tree_growth.powf(n_tree_restarts as f64),
        );

        if (self.num_huge_tree_estim + num_worker_votes) as i64 >= min_huge_tree_estim {
            RestartVote::kWouldRestart
        } else if huge_tree {
            RestartVote::kHugeTree
        } else {
            RestartVote::kNoHugeTree
        }
    }

    fn perform_restart(ms: &mut HighsMipSolver, md: &mut HighsMipSolverData) {
        highs_log_user(&ms.options().log_options, HighsLogType::kInfo, "\nRestarting search from the root node\n");
        md.perform_restart(ms);
        stop_clock(ms, kMipClockSearch as HighsInt);
    }

    /// Whether the search restarts. The caller performs it
    fn check_worker_restart_votes(&mut self, ms: &HighsMipSolver, md: &HighsMipSolverData) -> bool {
        let mut num_voters: HighsInt = 0;
        let mut num_huge_tree_votes: HighsInt = 0;
        let mut num_restart_votes: HighsInt = 0;
        for &vote in &self.worker_restart_votes {
            if vote != RestartVote::kNoCheck {
                num_voters += 1;
                if vote == RestartVote::kWouldRestart {
                    num_restart_votes += 1;
                } else if vote == RestartVote::kHugeTree {
                    num_huge_tree_votes += 1;
                }
            }
        }
        // Force a restart if enough individual workers vote for it
        if ms.options().mip_allow_restart && num_voters >= 2 && num_restart_votes as f64 / num_voters as f64 >= 0.25 {
            return true;
        }
        // Using joint information after workers are synced, query a restart
        let master = &md.workers[0];
        let vote = self.check_restart(ms, md, master, (num_restart_votes + num_huge_tree_votes + 2) / 2, master.search().treeweight);
        if vote == RestartVote::kWouldRestart {
            return true;
        }

        // Update the appropriate values in case of no restart
        if vote == RestartVote::kHugeTree {
            self.next_check = md.progress.num_nodes + 100;
            self.num_huge_tree_estim += (num_restart_votes + num_huge_tree_votes + 2) / 2;
        } else if vote == RestartVote::kNoHugeTree {
            self.num_huge_tree_estim = 0;
            self.treeweight_last_check = md.pruned_treeweight.to_f64();
            self.num_nodes_last_check = md.progress.num_nodes;
            self.upper_lim_last_check = md.progress.upper_limit;
            self.lower_bound_last_check = md.progress.lower_bound;
        }
        false
    }

    fn nodes_installed(md: &HighsMipSolverData) -> bool {
        md.workers.iter().any(|worker| worker.search().has_node())
    }

    fn get_search_indices_with_no_nodes(&mut self, md: &mut HighsMipSolverData) {
        self.search_indices.clear();
        self.worker_restart_votes.fill(RestartVote::kNoCheck);
        let num_search_workers = std::cmp::min(self.num_workers, md.nodequeue.num_active_nodes() as HighsInt);

        for i in 0..num_search_workers {
            let worker = &mut md.workers[i as usize];
            debug_assert!(!worker.search().has_node());
            self.search_indices.push(i);
            worker.set_allow_heuristics(true);
        }
    }

    /// The deterministic search prepares up to `mip_search_prepared_nodes` per
    /// worker as the queue holds enough, so that a worker whose plunges end early
    /// moves on instead of waiting at the sync. Opportunistic search, whose rounds
    /// need not wait for the slowest worker, prepares up to eight. A node a worker
    /// does not reach goes back to the queue.
    fn nodes_per_worker(options: &HighsOptions, num_workers: usize, num_active_nodes: i64) -> usize {
        const kMaxNodesPerWorkerPrepared: usize = 8;
        if num_workers <= 1 {
            return 1;
        }
        let most = if opportunistic(options) { kMaxNodesPerWorkerPrepared } else { options.mip_search_prepared_nodes as usize };
        most.min(num_active_nodes as usize / num_workers).max(1)
    }

    fn prepare_nodes(&mut self, options: &HighsOptions, md: &mut HighsMipSolverData) {
        let indices = &self.search_indices;
        let num_nodes_per_worker = Self::nodes_per_worker(options, indices.len(), md.nodequeue.num_active_nodes());
        for j in 0..num_nodes_per_worker {
            for &i in indices {
                if (indices.len() == 1 && self.num_queue_leaves - self.last_lb_leave >= 10)
                    || (indices.len() > 1 && i == 0 && j == 0)
                {
                    let node = md.nodequeue.pop_best_bound_node();
                    md.workers[i as usize].prepared_nodes.push(node);
                    self.last_lb_leave = self.num_queue_leaves;
                } else {
                    let best_bound_node_stack_size = md.nodequeue.get_best_bound_domchg_stack_size();
                    let best_bound_node_lb = md.nodequeue.get_best_lower_bound();
                    let node = md.nodequeue.pop_best_node();
                    if node.lower_bound == best_bound_node_lb && node.domchgstack.len() as HighsInt == best_bound_node_stack_size {
                        self.last_lb_leave = self.num_queue_leaves;
                    }
                    md.workers[i as usize].prepared_nodes.push(node);
                }
                self.num_queue_leaves += 1;
            }
        }
        if indices.len() > 1 {
            for &i in indices {
                for node in &md.workers[i as usize].prepared_nodes {
                    md.nodequeue.count_as_taken(node);
                }
            }
        }
    }

    /// Hands the workers' buffered nodes, statistics and solutions to the global
    /// data and checks the limits. False when the search is over
    fn end_round(&mut self, ms: &mut HighsMipSolver, md: &mut HighsMipSolverData) -> bool {
        md.nodequeue.clear_taken();
        // Check if one worker sent an early global termination signal
        let stop = md.worker_clock_stop.load(Ordering::Relaxed);
        let mut early_terminated_worker = None;
        if stop != i64::MAX {
            early_terminated_worker = self.search_indices.iter().copied().find(|&i| {
                let worker = &md.workers[i as usize];
                worker.early_termination && worker.early_termination_clock == stop
            });
            debug_assert!(early_terminated_worker.is_some());
            if let Some(first) = early_terminated_worker {
                // Clear all buffered solve information from workers that are not
                // the earliest to terminate
                for &i in &self.search_indices {
                    if i == first {
                        continue;
                    }
                    let worker = &mut *md.workers[i as usize];
                    worker.processed_nodes.clear();
                    // Record the work about to be cleared, with heuristic and
                    // separation LP iterations also in the LP total, as when they
                    // are flushed
                    let search = worker.search_ptr_.as_deref_mut().expect("search_ptr_ is set");
                    let (heur, sepa) = (worker.heur_stats.lp_iterations, worker.sepa_stats.sepa_lp_iterations);
                    md.discarded_nodes += search.nnodes;
                    md.discarded_lp_iterations += search.lpiterations + heur + sepa;
                    md.discarded_heuristic_lp_iterations += search.heurlpiterations + heur;
                    md.discarded_sepa_lp_iterations += sepa;
                    worker.payoffs.clear();
                    search.reset_statistics();
                    worker.reset_heur_stats();
                    worker.reset_sepa_stats();
                    worker.solutions_.clear();
                    worker.solutions_to_repair_.clear();
                }
                self.search_indices.clear();
                self.search_indices.push(first);
            } else {
                md.worker_clock_stop.store(i64::MAX, Ordering::Relaxed);
                for &i in &self.search_indices {
                    md.workers[i as usize].early_termination = false;
                }
            }
        }

        // If one worker ended the search, the round counts only up to there: how far
        // the others came depends on timing. A sub-MIP's worker has no clock of its
        // own, and its work is in that of the main thread.
        if early_terminated_worker.is_none() {
            md.telemetry.add_round(&self.finish);
        } else if !ms.submip {
            md.telemetry.add_to_path(stop);
        }

        // Sync statistics, check infeasibility, and flush nodes from worker queues
        let mut infeasible = false;
        for &i in &self.search_indices {
            let slot = i as usize + usize::from(md.has_multiple_workers());
            let worker = &mut *md.workers[i as usize];
            if md.domains[slot].infeasible() {
                infeasible = true;
            }
            start_clock(ms, kMipClockOpenNodesToQueue0 as HighsInt);
            debug_assert!(!worker.search().has_node());
            for (node, count_tree_weight) in std::mem::take(&mut worker.processed_nodes) {
                let tmp_tree_weight = md.nodequeue.emplace_node(
                    node.domchgstack, node.branchings, node.lower_bound, node.estimate, node.depth, node.warm_basis,
                );
                if count_tree_weight {
                    worker.search_mut().treeweight += tmp_tree_weight;
                }
            }
            stop_clock(ms, kMipClockOpenNodesToQueue0 as HighsInt);
            worker.search_mut().take_statistics().merge(
                &mut md.progress, &mut md.pruned_treeweight, &mut md.heuristic_lp_iterations, &mut md.sb_lp_iterations,
            );
            // syncSepaStats
            *md.cliquetable.get_num_neighbourhood_queries() += worker.sepa_stats.num_neighbourhood_queries;
            md.sepa_lp_iterations += worker.sepa_stats.sepa_lp_iterations;
            md.progress.total_lp_iterations += worker.sepa_stats.sepa_lp_iterations;
            worker.reset_sepa_stats();
            HighsPrimalHeuristics::merge_statistics(ms, md, i as usize);
            md.telemetry.payoffs.take(&mut md.workers[i as usize].payoffs);
        }

        if infeasible {
            Self::close_tree(ms, md);
            return false;
        }

        Self::sync_solutions(ms, md);
        if let Some(longest) = self.longest_worker_of_lanes.take()
            && early_terminated_worker.is_none()
            && let Some(mut lanes) = md.lanes.take()
        {
            lanes.close(ms, md, longest);
            md.lanes = Some(lanes);
        }

        if early_terminated_worker.is_none() {
            Self::update_lower_bound_from_queue(ms, md);
        }

        if md.check_limits(ms, 0) || early_terminated_worker.is_some() {
            md.print_display_line(ms, kSolutionSourceNone);
            return false;
        }

        for &i in &self.search_indices {
            let stall_nodes = std::mem::take(&mut self.stall_nodes_per_worker[i as usize]);
            if stall_nodes == 0 {
                self.num_stall_nodes = 0;
            } else {
                self.num_stall_nodes += stall_nodes as i64;
            }
            let stall_limit = ms.options().mip_max_stall_nodes;
            if stall_limit != kHighsIInf && self.num_stall_nodes >= stall_limit.max(1) as i64 {
                ms.modelstatus_.set(HighsModelStatus::kSolutionLimit);
                return false;
            }
        }

        true
    }

    /// Nothing is left to search: the lower bound is the upper bound
    fn close_tree(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        md.nodequeue.clear();
        md.pruned_treeweight = HighsCDouble::from(1.0);
        let bound = min_f(kHighsInf, md.progress.upper_bound);
        md.progress.update_lower_bound(ms, bound, true, true);
    }

    fn update_lower_bound_from_queue(ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        let bound = min_f(md.progress.upper_bound, md.nodequeue.get_best_lower_bound());
        md.progress.update_lower_bound(ms, bound, true, true);
    }

    /// Shares cuts, conflicts and bounds. False when the search is over
    fn sync_round(&mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData) -> bool {
        // Sync global information
        start_clock(ms, kMipClockDomainPropagate as HighsInt);
        Self::sync_pools(ms, md, &self.search_indices);
        Self::sync_global_domain(md, &self.search_indices);
        md.propagate_global();
        stop_clock(ms, kMipClockDomainPropagate as HighsInt);

        start_clock(ms, kMipClockPruneInfeasibleNodes as HighsInt);
        {
            let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
            md.pruned_treeweight += md.nodequeue.prune_infeasible_nodes(ctx, &mut md.domains[0], md.progress.feastol);
        }
        stop_clock(ms, kMipClockPruneInfeasibleNodes as HighsInt);

        if md.get_domain().infeasible() {
            Self::close_tree(ms, md);
            md.print_display_line(ms, kSolutionSourceNone);
            return false;
        }

        Self::update_lower_bound_from_queue(ms, md);
        md.print_display_line(ms, kSolutionSourceNone);

        if md.nodequeue.empty() {
            return false;
        }

        // Reset global domain and sync worker's global domains.
        let several = md.has_multiple_workers();
        self.reset_global_domain(ms, md, self.more_workers_wanted(md), several);

        if md.domains[usize::from(several)..].iter().any(|domain| domain.infeasible()) {
            Self::close_tree(ms, md);
            md.print_display_line(ms, kSolutionSourceNone);
            return false;
        }

        true
    }

    fn start(&mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData) {
        self.started = true;
        let ctx = md.implications.state(md.progress.upper_limit, md.parallel_lock_active()).with_cliques(&md.cliquetable);
        let master = &mut md.workers[0];
        master.reset_search(ms.submip, &md.domains[0], ctx);
        master.reset_sepa(ms);
        master.upper_bound = md.progress.upper_bound;
        master.upper_limit = md.progress.upper_limit;
        master.optimality_limit = md.progress.optimality_limit;
        Self::destroy_old_workers(md);
        md.debug_solution.register_domain(md.workers[0].search().get_local_domain());

        let max_num_workers = self.max_num_workers as usize;
        self.search_indices = Vec::with_capacity(max_num_workers);
        self.search_indices.push(0);
        self.worker_restart_votes = vec![RestartVote::kNoCheck; max_num_workers];
        self.stall_nodes_per_worker = vec![0; max_num_workers];
        self.node_lim = if max_num_workers > 1 { 1 } else { self.max_nodes_per_worker_lim }; // ramp-up
    }

    pub fn run(&mut self, ms: &mut HighsMipSolver, md: &mut HighsMipSolverData) -> Outcome {
        if !self.started {
            self.start(ms, md);
        }

        start_clock(ms, kMipClockSearch as HighsInt);

        // Main solve loop
        while !md.nodequeue.empty() {
            if ms.is_time_to_pause(md) {
                stop_clock(ms, kMipClockSearch as HighsInt);
                return Outcome::kPause;
            }

            // Possibly query existence of an external solution
            if !ms.submip {
                md.query_external_solution(ms, kExternalMipSolutionQueryOriginBeforeDive);
                if md.nodequeue.empty() {
                    // The solution has pruned every node. Those pruned as suboptimal
                    // within the gap still limit the dual bound
                    Self::update_lower_bound_from_queue(ms, md);
                    break;
                }
            }

            // Update global pseudo-cost with worker information
            Self::sync_global_pseudo_cost(md);

            // Get new candidate worker search indices
            self.get_search_indices_with_no_nodes(md);

            // Only update worker's pseudo-costs that have been assigned a node
            self.reset_worker_pseudo_costs(ms.options(), md);

            // Assign nodes to workers
            if self.root_node {
                let node = md.nodequeue.pop_best_bound_node();
                md.workers[0].prepared_nodes.push(node);
            } else {
                self.prepare_nodes(ms.options(), md);
            }

            if self.node_lim != self.max_nodes_per_worker_lim {
                if self.num_workers >= self.max_num_workers {
                    self.node_lim = std::cmp::max(20, 2 * self.node_lim);
                }
                if self.node_lim >= self.max_nodes_per_worker_lim {
                    self.node_lim = self.max_nodes_per_worker_lim;
                }
            }

            // Process nodes (separation / heuristics / dives)
            self.process_nodes(ms, md, 100);

            self.root_node = false;

            if !self.end_round(ms, md) {
                break;
            }

            debug_assert!(!Self::nodes_installed(md));

            if !self.sync_round(ms, md) {
                break;
            }
            md.update_telemetry(ms);

            if self.node_lim == self.max_nodes_per_worker_lim && self.check_worker_restart_votes(ms, md) {
                Self::perform_restart(ms, md);
                return Outcome::kRestart;
            }

            if self.more_workers_wanted(md)
                && let Err(status) = self.add_workers(ms, md)
            {
                // The copy of an LP failed, for which C++ has no return value
                ms.modelstatus_.set(status);
                break;
            }
        }
        Self::sync_solutions(ms, md);
        stop_clock(ms, kMipClockSearch as HighsInt);
        if let Some(helpers) = &md.trial_helpers {
            let [asked, solved, taken] = helpers.counts();
            highs_log_dev!(
                &ms.options().log_options,
                HighsLogType::kInfo,
                "Trials ahead: {asked} asked for, {solved} solved, {taken} taken\n",
            );
        }

        Outcome::kFinished
    }
}

/// `runTask` without the parallel lock: a job for each of `len` workers
fn run_jobs<F: FnOnce() + Send>(options: &HighsOptions, len: usize, jobs: impl Iterator<Item = F>) {
    if len > 1 && !options.mip_search_simulate_concurrency {
        TaskGroup::scope(|tasks| {
            for job in jobs {
                tasks.spawn(job);
            }
        });
    } else {
        for job in jobs {
            job();
        }
    }
}

fn reset_pseudo_costs(options: &HighsOptions, global: &HighsPseudocost, workers: &mut [Box<HighsPseudocost>]) {
    run_jobs(options, workers.len(), workers.iter_mut().map(|worker| move || global.sync_pseudo_cost(worker)));
}

/// How far behind its own clock a worker asks who had finished: a millisecond of
/// counted work, and a sixteenth of the clock
const kLookBehind: i64 = 1000000000;

/// When the workers of a round stop.
///
/// Workers that have used up their nodes for the current round are done. With
/// opportunistic search, once half of the round's workers (and at least four)
/// are done, the others stop at their next node or dive instead of being waited
/// for; their remaining prepared nodes go back to the queue. When a round ends
/// then depends on timing, so node counts are not repeatable between runs with
/// several threads.
///
/// The deterministic search ends its rounds in the same way, but judges who is
/// done by work clocks. A worker asks who had finished a little before its own
/// clock, which the others have mostly passed, so that it seldom waits for an
/// answer. Workers wait for each other, so each needs a thread of its own.
struct RoundStop {
    by_clock: Option<Arc<HighsRoundEnd>>,
    done: AtomicUsize,
    workers_to_end: usize,
}

impl RoundStop {
    fn over(&self, worker: usize) -> bool {
        if let Some(round_end) = &self.by_clock {
            HighsRoundEnd::publish_work_clock();
            let clock = HighsWorkClock::read();
            let stamp = clock - clock / 16 - kLookBehind;
            return stamp > 0 && round_end.ended_before(worker, stamp);
        }
        self.done.load(Ordering::Relaxed) >= self.workers_to_end
    }
}

/// The arguments of `processNodes` that are the same for all workers
struct RoundLimits<'a> {
    skip_separation: bool,
    node_lim: HighsInt,
    plunge_limit: HighsInt,
    iterlimit: HighsInt,
    /// `nodeLim == maxNodesPerWorkerLim`
    full_batch: bool,
    stop: RoundStop,
    /// If they run in this round
    lanes: Option<&'a HighsLanes>,
    helpers: Option<Arc<HighsTrialHelpers>>,
}

impl RoundLimits<'_> {
    fn end_round(&self) {
        if let Some(helpers) = &self.helpers {
            helpers.end_round();
        }
    }
}

/// What a worker does with its nodes in a round
pub(super) struct NodeBatch<'a> {
    pub options: &'a HighsOptions,
    pub basis: &'a HighsBasis,
    /// `worker_clock_stop`
    pub stop: &'a AtomicI64,
    pub lower_bound: f64,
    pub heuristics: NodeHeuristics<'a>,
}

/// Parallel jobs see the incumbent and work budget at the start of the batch.
/// Serial dives can publish a new incumbent and merge iterations immediately.
pub(super) enum NodeHeuristics<'a> {
    Serial { state: &'a mut HighsPrimalHeuristics, budget: HeuristicBudget, heur_iters: &'a mut i64, sb_iters: &'a mut i64 },
    Parallel { state: &'a HighsPrimalHeuristics, allowed: bool },
}

/// The payoff of a plunge, which leaves out its heuristics
struct Plunge {
    work: i64,
    lp_iters: i64,
    weight: HighsCDouble,
}

impl Plunge {
    fn start(worker: &HighsMipWorker) -> Self {
        let mut plunge = Plunge { work: -HighsWorkClock::read(), lp_iters: 0, weight: HighsCDouble::from(0.0) };
        plunge.count(worker, -1);
        plunge
    }

    fn count(&mut self, worker: &HighsMipWorker, sign: i64) {
        self.lp_iters += sign * (worker.search().lpiterations + worker.payoffs[Part::kNodeCuts].lp_iterations);
        self.weight += sign as f64 * worker.search().treeweight;
    }
}

impl NodeBatch<'_> {
    fn serial(&self) -> bool {
        matches!(self.heuristics, NodeHeuristics::Serial { .. })
    }

    /// The clocks of the main thread run only if the parallel lock is off
    fn start_clock(&self, worker: &ActiveWorker<'_>, clock: HighsInt) {
        if self.serial() {
            start_clock(worker.context.serial(), clock);
        }
    }

    fn stop_clock(&self, worker: &ActiveWorker<'_>, clock: HighsInt) {
        if self.serial() {
            stop_clock(worker.context.serial(), clock);
        }
    }

    fn evaluate_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) {
        self.start_clock(worker, kMipClockEvaluateNode1 as HighsInt);
        if worker.with_search(|search, worker| search.evaluate_node(worker, lp)) == NodeResult::kSubOptimal {
            worker.with_search(|search, worker| search.stash_current_node(worker, lp));
        }
        self.stop_clock(worker, kMipClockEvaluateNode1 as HighsInt);
    }

    fn assign_early_termination(&self, worker: &mut ActiveWorker<'_>) {
        if worker.global.infeasible() || self.lower_bound > worker.get_optimality_limit() {
            // updateWorkerEarlyTermination
            let clock = HighsMipSolverData::stop_round_at_clock(self.stop);
            if !worker.state.early_termination {
                worker.state.early_termination_clock = clock;
            }
            worker.state.early_termination = true;
        }
    }

    fn prune_node(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        debug_assert!(!*infeasible);
        self.start_clock(worker, kMipClockNodePrunedLoop as HighsInt);
        let mut pruned = false;
        if worker.state.search().current_node_pruned() {
            worker.with_search(|search, worker| search.backtrack(worker, lp, true));
            worker.global.propagate(worker.context.inputs().propagation());
            pruned = true;
            *worker.state.search_mut().get_local_nodes() += 1;
            *worker.state.search_mut().get_local_leaves() += 1;
            if worker.global.infeasible() {
                self.assign_early_termination(worker);
                *infeasible = true;
            }
        }
        self.stop_clock(worker, kMipClockNodePrunedLoop as HighsInt);
        pruned
    }

    /// Returns whether the node was allowed cuts
    fn separate_and_store_basis(&self, solver: RoundSolver<'_>, node: &mut SeparationRound<'_>, worker: &mut HighsMipWorker, infeasible: &mut bool) -> bool {
        let allow_cuts = self.options.mip_allow_cut_separation_at_nodes && {
            let (_, active) = node.search(solver, worker);
            active.context.plan().search_policy.is_none_or(|policy| {
                policy.node_cuts(&active.search_view(), active.state.search().get_current_depth())
            })
        };
        if allow_cuts {
            node.separate(solver, worker);
        } else {
            node.search(solver, worker).1.cutpool.perform_aging();
        }

        let (lp, mut active) = node.search(solver, worker);
        let worker = &mut active;
        if worker.global.infeasible() {
            worker.state.search_mut().cutoff_node();
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            self.assign_early_termination(worker);
            *infeasible = true;
            return allow_cuts;
        }

        if !matches!(lp.get_status(), LpStatus::kError | LpStatus::kNotSet) {
            lp.store_basis();
        }

        if !lp.get_stored_basis().is_some_and(|basis| is_basis_consistent(lp.get_lp(), &basis)) {
            let mut b = self.basis.clone();
            b.row_status.resize(lp.num_rows() as usize, HighsBasisStatus::kBasic);
            lp.set_stored_basis(Some(Arc::new(b.into())));
        }
        allow_cuts
    }

    /// Whether the plunge ends
    fn backtrack_plunge(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation) -> bool {
        self.start_clock(worker, kMipClockBacktrackPlunge as HighsInt);
        let backtrack_plunge = worker.with_search(|search, worker| search.backtrack_plunge(worker, lp));
        self.stop_clock(worker, kMipClockBacktrackPlunge as HighsInt);

        if !backtrack_plunge {
            return true;
        }

        debug_assert!(worker.state.search().has_node());

        if worker.conflicts.get_num_conflicts() > self.options.mip_pool_soft_limit {
            worker.conflicts.perform_aging(false);
        }
        false
    }

    fn more_heuristics_allowed(&self, worker: &ActiveWorker<'_>) -> bool {
        let allowed = match &self.heuristics {
            NodeHeuristics::Parallel { allowed, .. } => *allowed,
            NodeHeuristics::Serial { budget, heur_iters, sb_iters, .. } => {
                let c = worker.context.cliques.as_ref().expect("serial search has live progress");
                budget.allows(worker.context.serial().submip, c.progress, *c.updates.pruned_treeweight, **heur_iters, **sb_iters)
            }
        };
        match worker.context.plan().search_policy {
            Some(policy) => policy.heuristics_within_bounds(&worker.search_view(), allowed),
            None => allowed,
        }
    }

    fn run_heuristics(&mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, infeasible: &mut bool) -> bool {
        self.start_clock(worker, kMipClockDiveEvaluateNode as HighsInt);
        let evaluate_node_result = worker.with_search(|search, worker| search.evaluate_node(worker, lp));
        self.stop_clock(worker, kMipClockDiveEvaluateNode as HighsInt);

        if evaluate_node_result == NodeResult::kSubOptimal {
            return true;
        }

        if worker.state.search().current_node_pruned() {
            *worker.state.search_mut().get_local_leaves() += 1;
            return false;
        }

        // Once the time is up, a heuristic would still load an LP of its own and
        // factorize its basis before it ends
        if worker.state.search().out_of_time(worker) {
            return false;
        }

        self.start_clock(worker, kMipClockDivePrimalHeuristics as HighsInt);
        if worker.mipdata().progress.incumbent.is_empty() {
            self.run_heuristic(worker, lp, kMipClockDiveRandomizedRounding as HighsInt, |heuristics, worker, _, sol| {
                heuristics.randomized_rounding(worker, sol);
            });
        }
        if worker.mipdata().progress.incumbent.is_empty() {
            if self.options.mip_heuristic_run_rens {
                self.run_heuristic(worker, lp, kMipClockDiveRens as HighsInt, |heuristics, worker, lp, sol| {
                    heuristics.RENS(worker, lp, sol);
                });
            }
        } else if self.options.mip_heuristic_run_rins {
            self.run_heuristic(worker, lp, kMipClockDiveRins as HighsInt, |heuristics, worker, lp, sol| {
                heuristics.RINS(worker, lp, sol);
            });
        }
        self.stop_clock(worker, kMipClockDivePrimalHeuristics as HighsInt);

        if worker.global.infeasible() {
            *infeasible = true;
        }
        false
    }

    fn run_heuristic(
        &mut self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, clock: HighsInt,
        run: impl FnOnce(&mut HighsPrimalHeuristics, &mut ActiveWorker<'_>, &mut HighsLpRelaxation, &[f64]),
    ) {
        self.start_clock(worker, clock);
        let sol = lp.get_lp_solver().get_solution().col_value.clone();
        match &mut self.heuristics {
            NodeHeuristics::Serial { state, .. } => run(state, worker, lp, &sol),
            // Parallel dives use the worker's RNG and accumulate observations
            // locally. Only serial dives update the master column order and RNG.
            NodeHeuristics::Parallel { state, .. } => run(&mut (**state).clone(), worker, lp, &sol),
        }
        self.stop_clock(worker, clock);
    }

    fn dive(&self, worker: &mut ActiveWorker<'_>, lp: &mut HighsLpRelaxation, node_lim: HighsInt) -> bool {
        let dive_node_lim = if node_lim == kHighsIInf { i64::MAX } else { worker.state.search().nnodes + node_lim as i64 };
        if !worker.state.search().current_node_pruned() {
            self.start_clock(worker, kMipClockTheDive as HighsInt);
            let search_dive_result = worker.with_search(|search, worker| search.dive(worker, lp, dive_node_lim));
            self.stop_clock(worker, kMipClockTheDive as HighsInt);
            if search_dive_result == NodeResult::kSubOptimal {
                return true;
            }
            *worker.state.search_mut().get_local_leaves() += 1;
        }
        node_lim != kHighsIInf && worker.state.search().nnodes >= dive_node_lim
    }

    /// The lambda `processWorkerNodes`, but for the vote on a restart, which the
    /// main thread asks for after the round. Returns the number of stall nodes
    fn process_worker_nodes(
        &mut self, index: usize, solver: RoundSolver<'_>, round: &mut SeparationRound<'_>,
        worker: &mut HighsMipWorker, limits: &RoundLimits<'_>,
    ) -> HighsInt {
        let node_lim = limits.node_lim as i64;
        let mut stalls = 0;
        worker.prep_node_idx = 0;
        let mut total_nodes_explored: i64 = 0;
        let mut consider_heuristics = true;
        let mut stop = false;
        while worker.prep_node_idx != worker.prepared_nodes.len() {
            let mut nodes_explored: i64 = 0;
            let mut last_local_node_count = worker.search().nnodes;
            let node = std::mem::take(&mut worker.prepared_nodes[worker.prep_node_idx]);
            let depth = node.depth;
            let mut plunge_part = None;
            let mut plunge = Plunge::start(worker);
            if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &self.heuristics {
                round.refresh_iterations(**heur_iters, **sb_iters);
            }
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.install_node(worker, lp, node));
            active.state.prep_node_idx += 1;
            if active.state.search().get_current_estimate() >= active.state.upper_limit {
                stalls += 1;
            }
            if !limits.skip_separation {
                self.evaluate_node(&mut active, lp);
                self.assign_early_termination(&mut active);
                if self.prune_node(&mut active, lp, &mut stop) {
                    total_nodes_explored += 1;
                    if active.state.early_termination {
                        stop = true;
                    }
                    if stop || total_nodes_explored >= node_lim || limits.stop.over(index) {
                        break;
                    }
                    continue;
                }
                if stop || active.state.search().check_limits(&active, 0) {
                    break;
                }
                active.display(lp);
                let allowed_cuts = self.separate_and_store_basis(solver, round, worker, &mut stop);
                plunge_part = Some(if allowed_cuts { Part::kPlungeAfterCuts } else { Part::kPlungeWithoutCuts });
                if stop {
                    break;
                }
            }
            let (lp, mut active) = round.search(solver, worker);
            let worker = &mut active;
            if let Some(lanes) = limits.lanes
                && consider_heuristics
                && HighsLpRelaxation::scaled_optimal(lp.get_status())
            {
                lanes.note_point(index, &lp.get_solution().col_value, worker.context.model().num_col_ as usize);
            }
            worker.conflicts.perform_aging(false);
            lp.set_iteration_limit(limits.iterlimit);
            loop {
                if consider_heuristics
                    && (limits.skip_separation || limits.full_batch)
                    && worker.state.get_allow_heuristics()
                    && self.more_heuristics_allowed(worker)
                {
                    let clock = HighsWorkClock::read();
                    let suboptimal = self.run_heuristics(worker, lp, &mut stop);
                    plunge.work -= HighsWorkClock::read() - clock;
                    if suboptimal || stop {
                        break;
                    }
                }
                consider_heuristics = false;
                // Once the time is up, no dive starts either. Its first LP would be
                // loaded and factorized as well
                if worker.global.infeasible() || worker.state.search().out_of_time(worker) {
                    stop = true;
                    break;
                }
                if self.dive(worker, lp, limits.node_lim) {
                    break;
                }
                let local_nodes = worker.state.search().nnodes;
                if worker.state.search().check_limits(worker, local_nodes) {
                    stop = true;
                    break;
                }

                nodes_explored += local_nodes - last_local_node_count;
                last_local_node_count = local_nodes;
                if nodes_explored >= limits.plunge_limit as i64 || limits.stop.over(index) {
                    break;
                }
                if self.backtrack_plunge(worker, lp) {
                    break;
                }
                if let NodeHeuristics::Serial { heur_iters, sb_iters, .. } = &mut self.heuristics {
                    plunge.count(worker.state, 1);
                    let stats = worker.state.search_mut().take_statistics();
                    let c = worker.context.cliques.as_mut().unwrap();
                    stats.merge(c.progress, c.updates.pruned_treeweight, heur_iters, sb_iters);
                    worker.context.heur_iters = **heur_iters;
                    worker.context.sb_iters = **sb_iters;
                    plunge.count(worker.state, -1);
                    worker.display(lp);
                    last_local_node_count = 0;
                }
            }
            nodes_explored += worker.state.search().nnodes - last_local_node_count;
            total_nodes_explored += nodes_explored;
            self.assign_early_termination(worker);
            if worker.state.early_termination {
                stop = true;
            }
            worker.with_search(|search, worker| search.stash_open_nodes(worker, lp));
            if let Some(part) = plunge_part {
                plunge.count(worker.state, 1);
                // Of the weight of the node, which is 2^(1 - depth)
                let share = std_ldexp(plunge.weight.to_f64(), (depth - 1) as i32);
                worker.state.payoffs[part].add_call(share > 0.0, share, plunge.lp_iters, plunge.work + HighsWorkClock::read());
            }
            if total_nodes_explored >= node_lim || stop || limits.stop.over(index) {
                break;
            }
        }
        if worker.search().has_node() {
            let (lp, mut active) = round.search(solver, worker);
            active.with_search(|search, worker| search.stash_open_nodes(worker, lp));
        }
        let count_tree_weight = worker.search().count_tree_weight;
        worker.processed_nodes.extend(worker.prepared_nodes.drain(..).skip(worker.prep_node_idx).map(|node| (node, count_tree_weight)));
        worker.prep_node_idx = 0;
        limits.stop.done.fetch_add(1, Ordering::Relaxed);
        if let Some(helpers) = &limits.helpers {
            helpers.release(1);
        }
        stalls
    }
}

impl ActiveWorker<'_> {
    fn display(&mut self, lp: &HighsLpRelaxation) {
        let Some(c) = &mut self.context.cliques else { return };
        c.progress.print_display_line(self.context.solver.serial(), c.updates.nodequeue, *c.updates.pruned_treeweight,
            lp.num_rows(), self.cutpool.get_num_cuts(), self.conflicts.get_num_conflicts(), kSolutionSourceNone);
    }
}

impl HighsTreeSearch {
    /// The end of `processWorkerNodes`
    fn worker_vote(&self, ms: &HighsMipSolver, md: &HighsMipSolverData, worker: &HighsMipWorker) -> RestartVote {
        if self.node_lim != self.max_nodes_per_worker_lim {
            return RestartVote::kNoCheck;
        }
        // Need to spoof tree weight
        let mut curr_tree_weight = worker.search().treeweight;
        for (node, count_tree_weight) in &worker.processed_nodes {
            if *count_tree_weight && node.lower_bound > worker.optimality_limit {
                curr_tree_weight += std_ldexp(1.0, (1 - node.depth) as i32);
            }
        }
        self.check_restart(ms, md, worker, 1, curr_tree_weight)
    }

    /// Each worker takes its prepared_nodes in turn, and leaves the open nodes in
    /// its processed_nodes
    fn process_nodes(&mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, plunge_limit: HighsInt) {
        let active = self.search_indices.len();
        self.finish.clear();
        self.finish.resize(self.max_num_workers as usize, 0);
        // They are not in the data while the round borrows those
        let mut lanes = md.lanes.take();
        let longest = if active == 0 { 0 } else { self.run_round(ms, md, plunge_limit, lanes.as_deref_mut()) };
        if let Some(lanes) = &mut lanes {
            lanes.count(longest);
        }
        md.lanes = lanes;
    }

    /// Returns the clock of the longest worker
    fn run_round(
        &mut self, ms: &HighsMipSolver, md: &mut HighsMipSolverData, plunge_limit: HighsInt, lanes: Option<&mut HighsLanes>,
    ) -> i64 {
        let options = ms.options();
        let active = self.search_indices.len();
        let workers_to_end = if active > 1 && opportunistic(options) { (active / 2).max(4) } else { usize::MAX };
        let num_finished_to_end = (active / 2).max(4);
        let own_threads = ms.own_threads();
        let ends_early = active > num_finished_to_end && options.mip_search_early_round_end && own_threads;
        // With lanes every thread gets a task, in which a lane follows the worker, if
        // there is one. So no task is left that could end up on top of another one.
        let max_num_workers = self.max_num_workers as usize;
        let lanes = lanes.filter(|_| own_threads)
            .and_then(|lanes| lanes.open(ms, md, 0, max_num_workers, kShareOfRound).then_some(&*lanes));
        let num_tasks = if lanes.is_some() { max_num_workers } else { active };
        let round_end =
            (ends_early || lanes.is_some()).then(|| Arc::new(HighsRoundEnd::new(active, num_finished_to_end as HighsInt, num_tasks as HighsInt)));

        // A thread without a worker solves trials of strong branching ahead of those that
        // have one, also while it has a lane
        let mut helpers = None;
        if own_threads && self.max_num_workers > 1 && options.mip_node_lp_kernel {
            let own = md.trial_helpers.get_or_insert_with(|| Arc::new(HighsTrialHelpers::new(options.mip_search_trials_ahead)));
            own.begin_round(self.max_num_workers - active as HighsInt);
            helpers = Some(own.clone());
        }

        let avgiter = md.get_lp().get_avg_solve_iters();
        let iterlimit = ((10.0 * max_f(avgiter, md.avgrootlpiters)) as HighsInt)
            .max(10000)
            .max(((3 * md.firstrootlpiters) / 2) as HighsInt);
        let limits = RoundLimits {
            skip_separation: self.root_node,
            node_lim: self.node_lim,
            plunge_limit,
            iterlimit,
            full_batch: self.node_lim == self.max_nodes_per_worker_lim,
            lanes,
            stop: RoundStop { by_clock: round_end.clone().filter(|_| ends_early), done: AtomicUsize::new(0), workers_to_end },
            helpers,
        };
        let limits = &limits;

        if !md.has_multiple_workers() {
            debug_assert_eq!(active, 1);
            let (mut round, worker, mut batch) = SeparationRound::serial(ms, md, false);
            let mut process = || batch.process_worker_nodes(0, RoundSolver::Serial(ms), &mut round, worker, limits);
            // A sub-MIP has one worker, whose work is that of the worker that solves
            // the sub-MIP
            let stalls = if let (Some(lanes), Some(round_end)) = (lanes, &round_end) {
                let stalls = TaskGroup::scope(|tasks| {
                    for i in active..num_tasks {
                        tasks.spawn_on_worker(move || {
                            round_end.start();
                            lanes.run(i, round_end);
                        });
                    }
                    let participation = Participation::new(round_end, 0);
                    let stalls = process();
                    drop(participation);
                    lanes.run(0, round_end);
                    stalls
                });
                self.finish[0] = round_end.finish_of(0);
                self.longest_worker_of_lanes = Some(round_end.longest());
                stalls
            } else if ms.submip {
                process()
            } else {
                let _clock = Scope::new(false);
                let stalls = process();
                self.finish[0] = HighsWorkClock::read_alone();
                stalls
            };
            limits.end_round();
            self.stall_nodes_per_worker[0] += stalls;
            self.worker_restart_votes[0] = self.worker_vote(ms, md, &md.workers[0]);
            return self.finish[0];
        }

        let mut results: Vec<_> = (0..active)
            .map(|_| (RefCell::new(ms.profiling().unwrap().for_worker(ms.submip)), None))
            .collect();
        ms.set_parallel_lock(md, true);
        // Node preparation assigns a contiguous prefix. Each job borrows one
        // worker and one result slot until the group joins.
        let round_end = round_end.as_ref();
        let mut jobs = SeparationRound::parallel_workers(ms, md, active).zip(&mut results).enumerate()
            .map(|(i, ((worker, mut round, mut batch, inputs), (profile, result)))| move || {
                let mut process = || batch.process_worker_nodes(i, RoundSolver::Parallel(&inputs, profile), &mut round, worker, limits);
                let (stalls, finish) = if let Some(round_end) = round_end {
                    let participation = Participation::new(round_end, i);
                    let stalls = process();
                    drop(participation);
                    // The worker has left its work clock, so nothing that a lane does
                    // changes when the round ends
                    if let Some(lanes) = lanes {
                        lanes.run(i, round_end);
                    }
                    (stalls, 0)
                } else {
                    let _clock = Scope::new(false);
                    (process(), HighsWorkClock::read_alone())
                };
                *result = Some((stalls, finish, thread_num() as usize));
            });
        if let Some(round_end) = round_end {
            // This thread takes the first worker itself rather than sync, so the
            // others are all stolen
            let mut first = jobs.next().expect("the first worker has a node");
            TaskGroup::scope(|tasks| {
                for job in jobs {
                    tasks.spawn_on_worker(job);
                }
                if let Some(lanes) = lanes {
                    for i in active..num_tasks {
                        tasks.spawn_on_worker(move || {
                            round_end.start();
                            lanes.run(i, round_end);
                        });
                    }
                }
                first();
            });
        } else {
            run_jobs(options, active, jobs);
        }
        ms.set_parallel_lock(md, false);
        limits.end_round();
        for (i, (profile, result)) in results.into_iter().enumerate() {
            let (stalls, finish, thread) = result.expect("worker finished before merge");
            ms.profiling().unwrap().merge_worker(&mut profile.into_inner(), thread);
            self.finish[i] = round_end.map_or(finish, |round_end| round_end.finish_of(i));
            self.stall_nodes_per_worker[i] += stalls;
            self.worker_restart_votes[i] = self.worker_vote(ms, md, &md.workers[i]);
        }
        let longest = round_end.map_or_else(|| self.finish.iter().copied().max().unwrap_or(0), |round_end| round_end.longest());
        if lanes.is_some() {
            self.longest_worker_of_lanes = Some(longest);
        }
        longest
    }
}

#[test]
fn worker_pseudo_costs_merge_each_observation_once() {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    HighsTaskExecutor::initialize(2);
    for simulate in [false, true] {
        let options = HighsOptions { mip_search_simulate_concurrency: simulate, ..Default::default() };
        let mut global = HighsPseudocost::with_num_col(2, 1);
        global.add_observation(1, 0.5, 4.);
        let mut workers = [0, 1].map(|_| Box::new(HighsPseudocost::with_num_col(2, 1)));
        reset_pseudo_costs(&options, &global, &mut workers);
        workers[0].add_observation(0, -0.25, 3.);
        workers[1].add_observation(1, 0.5, 2.);
        for worker in &mut workers {
            global.flush_pseudo_cost(worker);
        }
        reset_pseudo_costs(&options, &global, &mut workers);
        for worker in &mut workers {
            assert_eq!(worker.get_num_observations_down(0), 1);
            assert_eq!(worker.get_num_observations_up(1), 2);
            assert_eq!(worker.get_avg_pseudocost(), 8.);
            global.flush_pseudo_cost(worker);
        }
        assert_eq!(global.get_num_observations(0), 1);
        assert_eq!(global.get_num_observations(1), 2);
    }
    HighsTaskExecutor::shutdown(true);
}

/// `mip_search_prepared_nodes` as the queue holds enough, at least one, and one
/// for a single worker
#[test]
fn nodes_per_worker_follow_the_option_and_the_queue() {
    let mut options = HighsOptions { mip_search_prepared_nodes: 8, ..Default::default() };
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 1, 1000), 1);
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 1000), 8);
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 31), 3);
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 8), 1);
    options.mip_search_prepared_nodes = 2;
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 1000), 2);
    // Opportunistic search has a limit of its own, unless it is simulated
    options.mip_opportunistic_search = true;
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 1000), 8);
    options.mip_search_simulate_concurrency = true;
    assert_eq!(HighsTreeSearch::nodes_per_worker(&options, 8, 1000), 2);
}

/// Every task of a round that ends by work clocks waits until all have started,
/// also the one of the main thread. So each has to get a thread while the threads
/// are still leaving the tasks before it
#[cfg(test)]
fn run_rounds_after(tasks_before: fn(usize)) {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;
    const kNumWorkers: usize = 8;
    const kNumRounds: usize = 3000;

    let (done, wait) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        HighsTaskExecutor::initialize(kNumWorkers as i32);
        for round in 0..kNumRounds {
            tasks_before(kNumWorkers);
            let round_end = Arc::new(HighsRoundEnd::new(kNumWorkers, 4, kNumWorkers as HighsInt));
            let ended = AtomicUsize::new(0);
            let take_part = |i: usize| {
                let _participation = Participation::new(&round_end, i);
                HighsWorkClock::add_read(i as i64);
                ended.fetch_add(1, Ordering::Relaxed);
            };
            let take_part = &take_part;
            TaskGroup::scope(|tasks| {
                for i in 1..kNumWorkers {
                    tasks.spawn_on_worker(move || take_part(i));
                }
                take_part(0);
            });
            assert_eq!(ended.into_inner(), kNumWorkers);
            assert_eq!(round_end.longest(), kNumWorkers as i64 - 1);
            done.send(round).unwrap();
        }
        HighsTaskExecutor::shutdown(true);
    });
    for round in 0..kNumRounds {
        let ended = wait.recv_timeout(std::time::Duration::from_secs(20));
        assert_eq!(ended, Ok(round), "a worker of the round has no thread");
    }
}

#[test]
fn every_worker_of_a_round_gets_a_thread_after_a_sync() {
    run_rounds_after(|num| run_jobs(&HighsOptions::default(), num, (0..num).map(|_| || {})));
}

// The workers of an owned group can still hold their permits after `task_wait`, so
// a plain `spawn` could leave a task to its owner, who waits for it to start
#[test]
fn every_worker_of_a_round_gets_a_thread_after_an_owned_group() {
    run_rounds_after(|num| {
        let group = TaskGroup::new();
        for _ in 0..num {
            group.spawn(|| {});
        }
        group.task_wait();
    });
}

/// `TEST_CASE("mip-fresh-lp-reports-to-worker")` of `check/TestMipSolver.cpp`
#[test]
fn mip_fresh_lp_reports_to_worker() {
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::h_struct::{HighsProfiling, HighsSolution};
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::lp_data::highs_lp::HighsLp;
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    // branch() solves a node whose integer columns are all fixed on a fresh LP
    // when the LP of the worker has failed. If that LP is unbounded, its feasible
    // point is a solution. In a parallel round it belongs to the worker, and it
    // was written to the shared incumbent
    // objective: min -y
    // columns: x (integer, fixed at 1), y >= 0 (continuous)
    // row: y - x >= 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![-1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.set_matrix_dimensions();

    HighsTaskExecutor::initialize(1);
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", false);
    let callback = HighsCallback::new(&mut highs);
    let mut solver = HighsMipSolver::new(&callback, highs.get_options(), &lp, &HighsSolution::default(), false, 0);
    let mut profiling = HighsProfiling::default();
    profiling.initialize(true, false);
    solver.set_profiling(profiling);
    let mut data = HighsMipSolverData::new(&solver);
    data.progress.feastol = 1e-6;
    data.progress.epsilon = 1e-9;
    data.rowintegral.push(0);
    data.progress.post_solve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    data.setup_propagation_rows(&lp);
    data.domains[0].setup_propagation(
        &solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, &data.row_side_magnitude, &data.row_coef_error, None,
    );
    data.integral_cols.push(0);
    data.integer_cols.push(0);
    data.continuous_cols.push(1);
    let inputs = search_inputs!(data, false);
    data.lps[0].load_model(MipView::Serial(&solver, &inputs), &data.domains[0]).unwrap();
    let worker = HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
    data.workers.push(worker);

    // two workers in a parallel round
    HighsTreeSearch::construct_additional_worker_data(&solver, &mut data);
    HighsTreeSearch::create_new_workers(&solver, &mut data, 1).unwrap();
    solver.set_parallel_lock(&mut data, true);
    assert!(data.parallel_lock_active());
    {
        let profile = RefCell::new(solver.profiling().unwrap().for_worker(false));
        let (worker, mut round, _, inputs) = SeparationRound::parallel_workers(&solver, &mut data, 2).nth(1).unwrap();
        // The LP of the worker is not solved, as after a failure
        let (relaxation, mut active) = round.search(RoundSolver::Parallel(&inputs, &profile), worker);
        active.with_search(|search, active| {
            search.create_new_node();
            assert_eq!(search.branch(active, relaxation), NodeResult::kLpInfeasible);
        });
    }
    assert!(data.unbounded_node_found.load(Ordering::Relaxed));
    assert_eq!(data.workers[1].solutions_.len(), 1);
    assert!(data.workers[1].upper_bound < kHighsInf);
    assert_eq!(data.progress.upper_bound, kHighsInf);
    assert!(data.progress.incumbent.is_empty());

    solver.set_parallel_lock(&mut data, false);
    HighsTaskExecutor::shutdown(true);
}
