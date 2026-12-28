//! The tests of `check/TestMipSolver.cpp` on `HighsMipSolver::search_policy` and on
//! trials ahead
use crate::instance;
use crate::test_node_lp::Random;
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsModelStatus, HighsVarType, kHighsInf};
use highs::lp_data::h_struct::{HighsProfiling, HighsSolution};
use highs::lp_data::highs_callback::HighsCallback;
use highs::lp_data::highs_status::HighsStatus;
use highs::mip::highs_mip_solver::HighsMipSolver;
use highs::mip::highs_search_control::*;
use highs::parallel::highs_parallel::initialize_scheduler;
use highs::util::highs_int::HighsInt;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

const kRootCutRound: usize = 0;
const kRootRestart: usize = 1;
const kNodeCuts: usize = 2;
const kNodeCutRound: usize = 3;
const kHeuristics: usize = 4;
const kSubMipAdded: usize = 5;
const kSubMipRefused: usize = 6;
const kMinReliable: usize = 7;
const kNumHooks: usize = 8;

/// Counts what it is asked, and refuses or changes what one hook decides
struct OneHookPolicy {
    hook: usize,
    // The search stays repeatable, since no answer depends on these
    asked: [AtomicI32; kNumHooks],
}

impl OneHookPolicy {
    fn changes(&self, hook: usize) -> bool {
        self.asked[hook].fetch_add(1, Ordering::Relaxed);
        hook == self.hook
    }
}

impl HighsSearchPolicy for OneHookPolicy {
    fn root_cut_round(&self, _: &HighsSearchView, _: HighsInt) -> bool {
        !self.changes(kRootCutRound)
    }
    fn root_restart(&self, _: &HighsSearchView, _: f64) -> bool {
        !self.changes(kRootRestart)
    }
    fn node_cuts(&self, _: &HighsSearchView, _: HighsInt) -> bool {
        !self.changes(kNodeCuts)
    }
    fn node_cut_round(&self, _: &HighsSearchView, _: HighsInt) -> bool {
        !self.changes(kNodeCutRound)
    }
    fn heuristics(&self, _: &HighsSearchView, allowed: bool) -> bool {
        self.changes(kHeuristics) != allowed
    }
    // Counts a sub-MIP that the search wouldn't start as asked at the first of
    // its two entries, and one that it would start at the second
    fn sub_mip(&self, _: &HighsSearchView, _: f64, allowed: bool) -> bool {
        self.changes(if allowed { kSubMipRefused } else { kSubMipAdded }) != allowed
    }
    fn min_reliable(&self, _: &HighsSearchView, num: HighsInt) -> HighsInt {
        if self.changes(kMinReliable) { 1 } else { num }
    }
}

/// Decides at random, by a hash of all that it sees. So the search repeats only
/// if nothing of that depends on timing
struct HashPolicy;

fn hash(view: &HighsSearchView, hook: u64, argument: i64) -> u64 {
    let mut h = hook;
    let mut add = |value: f64| {
        h = (h ^ value.to_bits()).wrapping_mul(0x9e3779b97f4a7c15);
        h ^= h >> 32;
    };
    let state = view.state;
    add(argument as f64);
    add(view.submip_level as f64);
    for payoffs in [&state.payoffs, view.own] {
        for part in payoffs.parts {
            for value in
                [part.calls as f64, part.paid as f64, part.streak as f64, part.lp_iterations as f64, part.work as f64, part.gain]
            {
                add(value);
            }
        }
    }
    for bound in [&state.lower, &state.upper] {
        for value in [bound.value, bound.num_gains as f64, bound.last_gain as f64] {
            add(value);
        }
    }
    for value in [
        state.num_nodes, state.lp_iterations, state.sb_lp_iterations, state.path as i64, state.num_rounds as i64,
        state.work_in_rounds, state.wait_in_rounds,
    ] {
        add(value as f64);
    }
    add(state.root_passes.len() as f64);
    h
}

impl HighsSearchPolicy for HashPolicy {
    fn root_cut_round(&self, view: &HighsSearchView, num_rounds: HighsInt) -> bool {
        hash(view, 1, num_rounds as i64) % 8 != 0
    }
    fn root_restart(&self, view: &HighsSearchView, _: f64) -> bool {
        hash(view, 2, 0) % 2 != 0
    }
    fn node_cuts(&self, view: &HighsSearchView, depth: HighsInt) -> bool {
        hash(view, 3, depth as i64) % 2 != 0
    }
    fn node_cut_round(&self, view: &HighsSearchView, num_rounds: HighsInt) -> bool {
        hash(view, 4, num_rounds as i64) % 2 != 0
    }
    fn heuristics(&self, view: &HighsSearchView, allowed: bool) -> bool {
        hash(view, 5, allowed as i64) % 2 != 0
    }
    fn sub_mip(&self, view: &HighsSearchView, _: f64, allowed: bool) -> bool {
        hash(view, 7, allowed as i64) % 2 != 0
    }
    fn min_reliable(&self, view: &HighsSearchView, num: HighsInt) -> HighsInt {
        (hash(view, 6, num as i64) % 100) as HighsInt - 10
    }
}

struct PolicyRun {
    status: HighsModelStatus,
    objective: f64,
    nodes: i64,
    lp_iterations: i64,
    telemetry: HighsSearchTelemetry,
}

fn solve_with_policy(model: &str, threads: i32, policy: Option<Arc<dyn HighsSearchPolicy>>) -> PolicyRun {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", false);
    assert_eq!(highs.read_model(&instance(&format!("{model}.mps"))), HighsStatus::kOk);
    highs.set_option_value("threads", threads);
    highs.set_option_value("mip_rel_gap", 0.0);
    highs.set_option_value("mip_abs_gap", 0.0);
    Highs::reset_global_scheduler(true);
    initialize_scheduler(threads);
    let callback = HighsCallback::new(&mut highs);
    let mut solver =
        HighsMipSolver::new(&callback, highs.get_options(), highs.get_lp(), &HighsSolution::default(), false, 0);
    let mut profiling = HighsProfiling::default();
    profiling.initialize(false, false);
    solver.set_profiling(profiling);
    solver.search_policy = policy;
    solver.run();
    PolicyRun {
        status: solver.modelstatus_.get(),
        objective: solver.primal_bound_,
        nodes: solver.node_count_,
        lp_iterations: solver.total_lp_iterations_,
        telemetry: solver.mipdata().telemetry.clone(),
    }
}

// The model restarts its root, and its search asks at every hook, but never
// whether to add a sub-MIP
const kModel: &str = "lseu";
const kOptimum: f64 = 1120.0;

#[test]
fn mip_search_policy_that_changes_nothing_leaves_the_path_alone() {
    struct Nothing;
    impl HighsSearchPolicy for Nothing {}
    for threads in [1, 8] {
        let none = solve_with_policy(kModel, threads, None);
        let same = solve_with_policy(kModel, threads, Some(Arc::new(Nothing)));
        assert_eq!(same.nodes, none.nodes);
        assert_eq!(same.lp_iterations, none.lp_iterations);
        assert_eq!(same.objective, none.objective);
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn mip_search_policy_each_hook_changes_the_search_and_not_the_optimum() {
    let none = solve_with_policy(kModel, 8, None);
    let none_of_other = solve_with_policy("dcmulti", 8, None);
    for hook in 0..kNumHooks {
        let other = hook == kSubMipAdded;
        let policy = Arc::new(OneHookPolicy { hook, asked: Default::default() });
        let run = solve_with_policy(if other { "dcmulti" } else { kModel }, 8, Some(policy.clone()));
        assert!(policy.asked[hook].load(Ordering::Relaxed) > 0, "hook {hook}");
        assert_ne!(run.lp_iterations, if other { &none_of_other } else { &none }.lp_iterations, "hook {hook}");
        assert_eq!(run.status, HighsModelStatus::kOptimal);
        assert!((run.objective - if other { 188182.0 } else { kOptimum }).abs() < 1e-6, "hook {hook}");
        if hook == kRootRestart {
            assert_eq!(run.telemetry.root_passes.len(), 1);
        }
        if hook == kNodeCuts {
            assert_eq!(run.telemetry.payoffs[Part::kNodeCuts].calls, 0);
            assert_eq!(run.telemetry.payoffs[Part::kPlungeAfterCuts].calls, 0);
            assert!(run.telemetry.payoffs[Part::kPlungeWithoutCuts].calls > 0);
        }
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn mip_search_policy_sees_the_same_whatever_the_threads_do() {
    let first = solve_with_policy(kModel, 8, Some(Arc::new(HashPolicy)));
    let second = solve_with_policy(kModel, 8, Some(Arc::new(HashPolicy)));
    assert_eq!(first.status, HighsModelStatus::kOptimal);
    assert!((first.objective - kOptimum).abs() < 1e-6);
    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.lp_iterations, second.lp_iterations);
    assert!(first.telemetry.num_rounds > 1);
    assert_eq!(first.telemetry.path, second.telemetry.path);
    assert_eq!(first.telemetry.wait_in_rounds, second.telemetry.wait_in_rounds);
    Highs::reset_global_scheduler(true);
}

/// Solves without and with trials ahead, and returns the LP iterations
fn same_path(h: &mut Highs, threads: HighsInt) -> i64 {
    Highs::reset_thread_scheduler(true);
    h.set_option_value("threads", threads);
    let [without, with] = [false, true].map(|ahead| {
        h.set_option_value("mip_search_trials_ahead", ahead);
        h.clear_solver();
        assert_eq!(h.run(), HighsStatus::kWarning);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kSolutionLimit);
        let info = h.get_info();
        let counts = (info.mip_node_count, info.simplex_iteration_count as i64, info.mip_dual_bound);
        (counts, h.get_solution().col_value.clone())
    });
    assert_eq!(without, with);
    without.0.1
}

#[test]
fn mip_trials_ahead() {
    // While a round has fewer workers than threads, the others solve trials of
    // strong branching ahead. The search has to take the same path without them.
    // A covering model whose LPs take long enough for the others to help
    let mut random = Random::new(5);
    const num_row: usize = 50;
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.set_option_value("parallel", "on");
    h.set_option_value("mip_node_lp_kernel", true);
    h.set_option_value("mip_root_sepa_rounds_factor", 0.0);
    h.set_option_value("mip_max_nodes", 30);
    for _ in 0..num_row {
        h.add_row((4 + random.below(11)) as f64, kHighsInf, 0, &[], &[]);
    }
    let mut rows: Vec<HighsInt> = (0..num_row as HighsInt).collect();
    for j in 0..2 * num_row {
        let mut value = Vec::new();
        for k in 0..6 {
            rows.swap(k, k + random.below(num_row - k));
            value.push((1 + random.below(9)) as f64);
        }
        h.add_col((10 + random.below(21)) as f64, 0.0, 1.0, 6, &rows[..6], &value);
        h.change_col_integrality(j as HighsInt, HighsVarType::kInteger);
    }
    for threads in [4, 8] {
        same_path(&mut h, threads);
    }

    // Two columns of a wide range whose costs differ by less than the tolerance:
    // some LPs get a second try in the kernel while others solve trials ahead
    h.set_option_value("presolve", "off"); // it would drop one of them
    h.set_option_value("mip_max_nodes", 8);
    for i in 0..num_row {
        let index = [i as HighsInt, ((i + 1) % num_row) as HighsInt];
        let cost = 2.0 + 0.25 * random.below(9) as f64;
        for less in [0.0, 5e-8] {
            h.add_col(cost - less, 0.0, 1e5, 2, &index, &[1.0, 1.0]);
        }
    }
    let twice = same_path(&mut h, 8);
    assert_eq!(same_path(&mut h, 8), twice);
    h.set_option_value("mip_node_lp_second_try", false);
    assert_ne!(same_path(&mut h, 8), twice);
    Highs::reset_thread_scheduler(true);
}
