//! Port of `highs/mip/HighsSearchControl.h`: what the MIP search measures about
//! itself while it runs, and the decisions that a policy can change because of it.

use crate::highs_log_dev;
use crate::io::highs_io::{HighsLogOptions, c_format_g};
use crate::lp_data::h_const::{HighsLogType, kHighsInf};
use crate::mip::highs_node_lp::smax;
use crate::mip::highs_work_clock::HighsWorkClock;
use crate::util::highs_int::HighsInt;

/// What the calls of one part of the search have cost and brought so far.
///
/// Work is that of HighsWorkClock, so two runs of one search count the same. Its
/// prices were fitted with the node LP kernel on (mip_node_lp_kernel), and it is
/// off by default. So a policy that weighs LP work against other work has to say
/// on which build it was tuned.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsPayoff {
    pub calls: i64,
    /// calls that brought anything
    pub paid: i64,
    /// calls since the last one that did
    pub streak: i64,
    pub lp_iterations: i64,
    pub work: i64,
    pub gain: f64,
}

impl HighsPayoff {
    /// `add(pays, gained, iterations, worked)`
    pub fn add_call(&mut self, pays: bool, gained: f64, iterations: i64, worked: i64) {
        self.calls += 1;
        self.paid += pays as i64;
        self.streak = if pays { 0 } else { self.streak + 1 };
        self.lp_iterations += iterations;
        self.work += worked;
        self.gain += gained;
    }

    /// Adds calls that came after those counted here
    pub fn add(&mut self, later: &HighsPayoff) {
        self.calls += later.calls;
        self.paid += later.paid;
        self.streak = if later.paid != 0 { later.streak } else { self.streak + later.streak };
        self.lp_iterations += later.lp_iterations;
        self.work += later.work;
        self.gain += later.gain;
    }
}

/// `HighsPayoffs::Part`
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// a cut round of the root; gains objective of its LP
    kRootCuts,
    /// the cut rounds of a queued node; the same of its LP
    kNodeCuts,
    /// a sub-MIP; gains objective of the incumbent
    kSubMips,
    /// a plunge from a queued node that was allowed cuts, without its heuristics;
    /// gains the share of the node's tree weight that it closes
    kPlungeAfterCuts,
    kPlungeWithoutCuts,
}
pub const kNumParts: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsPayoffs {
    pub parts: [HighsPayoff; kNumParts],
}

impl std::ops::Index<Part> for HighsPayoffs {
    type Output = HighsPayoff;
    fn index(&self, part: Part) -> &HighsPayoff {
        &self.parts[part as usize]
    }
}
impl std::ops::IndexMut<Part> for HighsPayoffs {
    fn index_mut(&mut self, part: Part) -> &mut HighsPayoff {
        &mut self.parts[part as usize]
    }
}

impl HighsPayoffs {
    pub fn clear(&mut self) {
        *self = Self::default();
    }
    /// Adds calls that came after those counted here, and clears them there
    pub fn take(&mut self, later: &mut HighsPayoffs) {
        for (part, later) in self.parts.iter_mut().zip(&later.parts) {
            part.add(later);
        }
        later.clear();
    }
}

/// `HighsSearchTelemetry::Bound`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound {
    /// of the original model, to be minimised
    pub value: f64,
    /// from one update to the next
    pub num_gains: i64,
    /// the critical path at that time
    pub last_gain: i64,
}

impl Bound {
    fn new(value: f64) -> Self {
        Bound { value, num_gains: 0, last_gain: 0 }
    }
    fn gained(&mut self, value: f64, path: i64) {
        self.value = value;
        self.num_gains += 1;
        self.last_gain = path;
    }
    /// A restart moves the bounds to another offset and back, which rounds them
    fn tolerance(&self) -> f64 {
        if self.value.abs() == kHighsInf { 0.0 } else { 1e-9 * smax(1.0, self.value.abs()) }
    }
}

/// `HighsSearchTelemetry::RootPass`: the start of a root node: the first, or one
/// after a restart
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootPass {
    pub path: i64,
    pub num_nodes: i64,
    pub lp_iterations: i64,
    pub num_integer_cols: HighsInt,
}

/// The state of one MIP search. A sub-MIP has one of its own, which starts
/// empty. The main thread writes it between parallel rounds, so the workers can
/// read it during a round. What they do themselves goes to
/// HighsMipWorker::payoffs until the round ends.
#[derive(Clone, Debug)]
pub struct HighsSearchTelemetry {
    pub payoffs: HighsPayoffs,
    pub lower: Bound,
    pub upper: Bound,
    pub root_passes: Vec<RootPass>,

    // Of the search as in HighsMipSolverData, at the last update
    pub num_nodes: i64,
    pub lp_iterations: i64,
    pub sb_lp_iterations: i64,

    /// Work on the critical path: that of the main thread, and of the longest
    /// worker of each round
    pub path: i64,
    // Of the rounds, and over all threads
    pub num_rounds: i64,
    pub work_in_rounds: i64,
    pub wait_in_rounds: i64,

    main_clock_: i64, // up to where it is in the path
}

impl Default for HighsSearchTelemetry {
    fn default() -> Self {
        HighsSearchTelemetry {
            payoffs: HighsPayoffs::default(),
            lower: Bound::new(-kHighsInf),
            upper: Bound::new(kHighsInf),
            root_passes: Vec::new(),
            num_nodes: 0,
            lp_iterations: 0,
            sb_lp_iterations: 0,
            path: 0,
            num_rounds: 0,
            work_in_rounds: 0,
            wait_in_rounds: 0,
            main_clock_: HighsWorkClock::read(),
        }
    }
}

impl HighsSearchTelemetry {
    /// On the main thread, outside of rounds
    pub fn update(&mut self, lower_bound: f64, upper_bound: f64) {
        let clock = HighsWorkClock::read();
        self.path += clock - self.main_clock_;
        self.main_clock_ = clock;
        if lower_bound > self.lower.value + self.lower.tolerance() {
            self.lower.gained(lower_bound, self.path);
        }
        if upper_bound < self.upper.value - self.upper.tolerance() {
            self.upper.gained(upper_bound, self.path);
        }
    }

    /// Work of others that the main thread has waited for
    pub fn add_to_path(&mut self, work: i64) {
        self.path += work;
    }

    /// A round, by the clocks at which its workers finished, one for each thread
    pub fn add_round(&mut self, finish: &[i64]) {
        let longest = *finish.iter().max().unwrap();
        self.num_rounds += 1;
        self.add_to_path(longest);
        for work in finish {
            self.work_in_rounds += work;
            self.wait_in_rounds += longest - work;
        }
    }

    pub fn log(&self, log_options: &HighsLogOptions) {
        let seconds = |work: i64| 1e-12 * work as f64;
        highs_log_dev!(
            log_options,
            HighsLogType::kInfo,
            "\nSearch telemetry, in counted seconds\n\
             \x20 Path {:.6}; rounds {}, work in them {:.6}, waiting {:.6}\n\
             \x20 Dual bound: {} gains, the last at {:.6}\n\
             \x20 Primal bound: {} gains, the last at {:.6}\n",
            seconds(self.path),
            self.num_rounds,
            seconds(self.work_in_rounds),
            seconds(self.wait_in_rounds),
            self.lower.num_gains,
            seconds(self.lower.last_gain),
            self.upper.num_gains,
            seconds(self.upper.last_gain)
        );
        for pass in &self.root_passes {
            highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                "  Root at {:.6}: {} nodes, {} LP iterations, {} integer columns\n",
                seconds(pass.path),
                pass.num_nodes,
                pass.lp_iterations,
                pass.num_integer_cols
            );
        }
        const NAMES: [&str; kNumParts] =
            ["Root cut rounds", "Node cuts", "Sub-MIPs", "Plunges after cuts", "Plunges without"];
        for (name, part) in NAMES.iter().zip(&self.payoffs.parts) {
            highs_log_dev!(
                log_options,
                HighsLogType::kInfo,
                "  {:<18} {} calls, {} paid, streak {}, {} LP iterations, work {:.6}, gain {}\n",
                name,
                part.calls,
                part.paid,
                part.streak,
                part.lp_iterations,
                seconds(part.work),
                c_format_g(part.gain, 12)
            );
        }
    }
}

/// All that a policy may decide from: the state as the last round left it, and
/// what the worker that asks has done since. It never holds what another worker
/// is doing, because how far that has come depends on timing.
#[derive(Clone, Copy)]
pub struct HighsSearchView<'a> {
    pub state: &'a HighsSearchTelemetry,
    pub own: &'a HighsPayoffs,
    /// 0 in the main MIP
    pub submip_level: HighsInt,
}

impl HighsSearchView<'_> {
    pub fn payoff(&self, part: Part) -> HighsPayoff {
        let mut sum = self.state.payoffs[part];
        sum.add(&self.own[part]);
        sum
    }
}

/// Where the search would not run heuristics or a sub-MIP, a policy can still
/// have them if the sub-MIP is no deeper than this level
pub const kMaxAddedSubMipLevel: HighsInt = 3;
/// The range of minReliable, whose upper end is that of the search if higher
pub const kLeastReliable: HighsInt = 1;
pub const kMostReliable: HighsInt = 64;

fn can_add_sub_mip(view: &HighsSearchView) -> bool {
    view.submip_level < kMaxAddedSubMipLevel
}

/// Changes decisions of the MIP search while it runs. Without one the search
/// takes its own.
///
/// The workers of a round ask the same object at the same time, and the search
/// stays repeatable only if the answers do. So a policy has no state and decides
/// from its arguments alone.
///
/// The functions that return true by default are asked only if the search would
/// go on, so a policy can end something early but never make it endless. The
/// other three have bounds that no policy can lift.
///
/// A sub-MIP asks the policy of its parent, with its own state. It asks all but
/// min_reliable, since it does no strong branching, and root_restart only after
/// its first root LP. Lanes ask nothing.
#[allow(unused_variables)]
pub trait HighsSearchPolicy: Send + Sync {
    /// Whether the root goes on to another cut round after this many
    fn root_cut_round(&self, view: &HighsSearchView, num_rounds: HighsInt) -> bool {
        true
    }

    /// Whether the root starts again, with this percentage of integer columns
    /// inactive. A restart that the cut rounds of the main MIP ask for has to pass
    /// once more at the end of the root. Restarts of the tree ask nothing.
    fn root_restart(&self, view: &HighsSearchView, fixing_rate: f64) -> bool {
        true
    }

    /// Whether a node from the queue, which the worker has evaluated, gets cuts
    fn node_cuts(&self, view: &HighsSearchView, depth: HighsInt) -> bool {
        true
    }

    /// Whether it gets another cut round after this many
    fn node_cut_round(&self, view: &HighsSearchView, num_rounds: HighsInt) -> bool {
        true
    }

    /// Whether heuristics run now. The search would decide as given. In the tree
    /// it is asked at most once for each worker and round, about all heuristics of
    /// the worker's first node: the roundings, and RENS or RINS. At a root with an
    /// incumbent it is asked before root reduced cost and again before RENS, but
    /// not if lanes take their place. A root without an incumbent doesn't ask: it
    /// runs both.
    fn heuristics(&self, view: &HighsSearchView, allowed: bool) -> bool {
        allowed
    }

    /// Whether RENS or RINS solves a sub-MIP or only dives, once it has fixed this
    /// share of the integer columns. Below 0.1 it always dives. The search would
    /// decide as given: a sub-MIP starts none of its own after it has found a
    /// better solution or one of its own has returned. If the sub-MIP turns out
    /// infeasible, the call fixes about half as much and asks again.
    fn sub_mip(&self, view: &HighsSearchView, fixing_rate: f64, allowed: bool) -> bool {
        allowed
    }

    /// How many observations make a pseudocost reliable at this branching. The
    /// search would take the given number. It isn't asked where the search has
    /// stopped strong branching, at its budget or in a degenerate LP.
    fn min_reliable(&self, view: &HighsSearchView, num_observations: HighsInt) -> HighsInt {
        num_observations
    }

    // The answers within their bounds. No policy overrides these
    fn heuristics_within_bounds(&self, view: &HighsSearchView, allowed: bool) -> bool {
        self.heuristics(view, allowed) && (allowed || can_add_sub_mip(view))
    }
    fn sub_mip_within_bounds(&self, view: &HighsSearchView, fixing_rate: f64, allowed: bool) -> bool {
        self.sub_mip(view, fixing_rate, allowed) && (allowed || can_add_sub_mip(view))
    }
    fn min_reliable_within_bounds(&self, view: &HighsSearchView, num_observations: HighsInt) -> HighsInt {
        self.min_reliable(view, num_observations)
            .min(kMostReliable.max(num_observations))
            .max(kLeastReliable)
    }
}
