//! Port of `mip/HighsTrialsAhead.h`: threads without a worker solve strong branching
//! LPs ahead of the search.
//!
//! A trial of strong branching starts from the snapshot of its node's basis alone
//! (`HighsNodeLp::restore`). So its result follows, bit for bit, from that start, the
//! bounds of the columns, the cutoff and the iteration limit, and any thread can solve
//! it at any time. While the search solves one trial, threads that have no worker
//! solve those that it is likely to ask for next. When it comes to one of these, it
//! takes the result if all of the above is what it would have solved the LP with, and
//! certifies and counts it as its own. Otherwise it solves the LP itself. So the search
//! takes the same path whatever the number of threads and their timing, and whatever
//! goes wrong here.
//!
//! The C++ shares by pointer what other threads read of the search. Here the search
//! lends it, see [`Lendable`], and takes it back where the C++ closes a gate:
//! - The LP in its kernel, which stays as it is for as long as a call of strong
//!   branching lasts. All kernels share its matrix, so nobody copies that.
//! - Its domain, only while it is in the kernel for a trial.
//! - Its pools, the clique table and the cutoff, until it is about to write to one of
//!   them (`pools_change`). That ends the work ahead for that call, since the domains
//!   that the others have copied don't know of the change.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{kHighsInf, HighsVarType};
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_domain::{HighsDomain, Propagation};
use crate::mip::highs_domain_change::HighsDomainChange;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_node_index::{Row, Table, Var};
use crate::mip::highs_node_lp::{kCut, kFail, kInfeas, kOpt, HighsNodeLp, LoadedLp, OutOfTime, Start};
use crate::mip::highs_search::HighsSearch;
use crate::mip::highs_work_clock::{HighsWorkClock, Scope};
use crate::parallel::highs_parallel::{num_threads, thread_num, TaskGroup};
use crate::presolve::highs_symmetry::{HighsSymmetries, StabilizerOrbits};
use crate::util::highs_int::HighsInt;
use std::cell::RefCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;

/// Something of the search that other threads may read for a while. The owner uses it
/// as if it were its own, but may not write to it while it is lent: that would be a
/// missing `pools_change`, and panics.
#[derive(Debug, Default)]
pub struct Lendable<T>(Arc<T>);

impl<T> Lendable<T> {
    pub fn new(value: T) -> Self {
        Lendable(Arc::new(value))
    }

    fn lend(&self) -> Arc<T> {
        self.0.clone()
    }
}

impl<T> From<Box<T>> for Lendable<T> {
    fn from(value: Box<T>) -> Self {
        Lendable(Arc::from(value))
    }
}

impl<T> std::ops::Deref for Lendable<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Lendable<T> {
    fn deref_mut(&mut self) -> &mut T {
        Arc::get_mut(&mut self.0).expect("no thread that solves trials ahead reads what is about to change")
    }
}

/// What a thread keeps from one trial to the next
#[derive(Default)]
struct Helper {
    /// of strong branching that it is ready for
    call: i64,
    kernel: HighsNodeLp,
    /// the LP in the kernel, or 0
    loaded: i64,
    /// of the node
    domain: Option<Box<HighsDomain>>,
}

/// The threads of a parallel round that have no worker, or none that still works
pub struct HighsTrialHelpers {
    free: AtomicI32,
    any_all_round: AtomicBool,
    helpers: Vec<Mutex<Option<Box<Helper>>>>,
    enabled: bool,
    /// Trials that were asked for, that a helper has solved, and whose result the
    /// search has used. Only for the log
    num_asked: AtomicI64,
    num_solved: AtomicI64,
    num_taken: AtomicI64,
}

impl HighsTrialHelpers {
    pub fn new(enabled: bool) -> Self {
        HighsTrialHelpers {
            free: AtomicI32::new(0),
            any_all_round: AtomicBool::new(false),
            helpers: (0..num_threads()).map(|_| Mutex::default()).collect(),
            enabled,
            num_asked: AtomicI64::new(0),
            num_solved: AtomicI64::new(0),
            num_taken: AtomicI64::new(0),
        }
    }

    /// On the main thread, before a round in which this many threads have no worker,
    /// and after it
    pub fn begin_round(&self, num: HighsInt) {
        self.any_all_round.store(num > 0, Ordering::Relaxed);
        self.free.store(if self.enabled { num } else { 0 }, Ordering::SeqCst);
    }
    pub fn end_round(&self) {
        self.begin_round(0);
    }
    /// A worker has finished, or a task that took a thread
    pub fn release(&self, num: i32) {
        if self.enabled {
            self.free.fetch_add(num, Ordering::Relaxed);
        }
    }
    fn take(&self) -> bool {
        if !self.any() {
            return false;
        }
        if self.free.fetch_sub(1, Ordering::Relaxed) > 0 {
            return true;
        }
        self.release(1);
        false
    }
    fn any(&self) -> bool {
        self.free.load(Ordering::Relaxed) > 0
    }
    fn any_all_round(&self) -> bool {
        self.any_all_round.load(Ordering::Relaxed)
    }

    /// How many trials were asked for, solved ahead and taken
    pub fn counts(&self) -> [i64; 3] {
        [&self.num_asked, &self.num_solved, &self.num_taken].map(|count| count.load(Ordering::Relaxed))
    }
}

#[derive(Default)]
struct Wait(u32);

impl Wait {
    fn pause(&mut self) {
        self.0 += 1;
        if self.0 < 1000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

// `Trial::State`
const kFree: u8 = 0;
const kAsked: u8 = 1;
const kBegun: u8 = 2;
const kSolving: u8 = 3;
const kDone: u8 = 4;
const kFailed: u8 = 5;

/// What `HighsNodeLp` has after a solve
#[derive(Default)]
pub(super) struct TrialResult {
    pub status: i32,
    pub iterations: i64,
    pub work: i64,
    pub value: Table<Var, f64>,
    pub dual: Table<Var, f64>,
    pub ray: Table<Row, f64>,
    pub ray_unit: f64,
    pub basis: Vec<u8>,
}

/// The locks are for the compiler: `state` says whose turn it is
pub(super) struct Trial {
    /// The branch, and the orbits of the node if they hold in this child
    request: Mutex<(HighsDomainChange, Option<Arc<StabilizerOrbits>>)>,
    state: AtomicU8,
    /// The bounds of the columns, known from kSolving on
    bounds: RwLock<(Vec<f64>, Vec<f64>)>,
    /// once kDone
    result: Mutex<TrialResult>,
}

impl Trial {
    fn wait_while(&self, busy: u8) -> u8 {
        let mut wait = Wait::default();
        loop {
            let state = self.state.load(Ordering::Acquire);
            if state != busy {
                return state;
            }
            wait.pause();
        }
    }

    fn same_bounds(&self, lp: &HighsLp) -> bool {
        let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        let (lower, upper) = &*self.bounds.read().unwrap();
        same(lower, &lp.col_lower_) && same(upper, &lp.col_upper_)
    }

    pub(super) fn with_result(&self, read: impl FnOnce(&mut TrialResult)) {
        read(&mut self.result.lock().unwrap());
    }
}

/// What propagation reads apart from the domain
struct Pools {
    cliques: Arc<HighsCliqueTable>,
    implications: Arc<HighsImplications>,
    symmetries: Arc<HighsSymmetries>,
    upper_limit: f64,
    parallel: bool,
}

impl Pools {
    fn propagation(&self) -> Propagation<'_> {
        self.implications.state(self.upper_limit, self.parallel).with_cliques(&self.cliques)
    }
}

/// Where the trials of a call start, and when they end
#[derive(Default)]
struct Frozen {
    call: i64,
    start: Start,
    lp: Arc<LoadedLp>,
    cutoff: f64,
    limit: HighsInt,
    /// The LPs end at the time limit, as those of the search do, which may be waiting
    /// for one of them
    out_of_time: Option<OutOfTime>,
}

/// The domain of the search in a trial, and the bounds in its LP
#[derive(Default)]
struct OpenTrial {
    domain: Option<Arc<HighsDomain>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// The domain of the node and the bounds in its LP, which stay as they are once the
/// first helper has copied them
#[derive(Default)]
struct Node {
    domain: Option<Box<HighsDomain>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

const kMissing: u8 = 0;
const kCopying: u8 = 1;
const kReady: u8 = 2;

/// What the tasks of a search read. `pools` and `trial` are gates: a thread is inside
/// while it holds the lock to read, and the search closes one by writing `None`,
/// which waits for those that are inside
struct Shared {
    helpers: Arc<HighsTrialHelpers>,
    over: Arc<AtomicBool>,
    frozen: AtomicBool,
    /// of the tasks
    num_ended: AtomicI32,
    node_state: AtomicU8,
    /// written before `frozen` is set
    start: RwLock<Frozen>,
    pools: RwLock<Option<Pools>>,
    trial: RwLock<OpenTrial>,
    node: RwLock<Node>,
}

/// As `HighsLpRelaxation::flush_domain`
fn flush(domain: &mut HighsDomain, lower: &mut [f64], upper: &mut [f64]) {
    for &col in domain.get_changed_cols() {
        if domain.variable_type(col) == HighsVarType::kContinuous {
            continue;
        }
        lower[col as usize] = domain.col_lower_[col as usize];
        upper[col as usize] = domain.col_upper_[col as usize];
    }
    domain.clear_changed_cols();
}

fn copy_apart(to: &mut Option<Box<HighsDomain>>, from: &HighsDomain) {
    match to {
        Some(to) => to.copy_apart(from),
        None => *to = Some(HighsDomain::clone_apart(from)),
    }
}

/// On another thread
impl Shared {
    fn over(&self) -> bool {
        self.over.load(Ordering::Relaxed)
    }

    /// `Inside`: enters a gate, unless the call is over before it opens
    fn enter<'a, T>(&self, gate: &'a RwLock<T>, is_open: impl Fn(&T) -> bool) -> Option<RwLockReadGuard<'a, T>> {
        let mut wait = Wait::default();
        while !self.over() {
            let inside = gate.read().unwrap();
            if is_open(&inside) {
                return Some(inside);
            }
            drop(inside);
            wait.pause();
        }
        None
    }

    fn run(&self, trial: &Trial, owner: HighsInt) {
        let thread = thread_num();
        let mut panic = None;
        // A full deque runs a task in place, where nothing else goes on
        if thread != owner {
            let _apart = Scope::new(false);
            let mut helper = self.helpers.helpers[thread as usize].lock().unwrap();
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.solve(trial, &mut helper))) {
                // The search must not wait for this trial. The end of the call passes
                // the panic on
                *helper = None;
                if matches!(trial.state.load(Ordering::Relaxed), kBegun | kSolving) {
                    trial.state.store(kFailed, Ordering::Release);
                }
                panic = Some(payload);
            }
        }
        self.num_ended.fetch_add(1, Ordering::SeqCst);
        self.helpers.release(1);
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
    }

    /// The first helper copies the domain of the node. False if the call ends first
    fn node_copied(&self) -> bool {
        let mut wait = Wait::default();
        while !self.over() {
            match self.node_state.compare_exchange(kMissing, kCopying, Ordering::Acquire, Ordering::Acquire) {
                Ok(_) => self.copy_node(),
                Err(kReady) => return true,
                Err(_) => {}
            }
            wait.pause();
        }
        false
    }

    fn copy_node(&self) {
        let mut node = self.node.write().unwrap();
        let Node { domain, lower, upper } = &mut *node;
        {
            // The search is in the kernel, and its domain stands as in a trial
            let Some(trial) = self.enter(&self.trial, |trial| trial.domain.is_some()) else { return };
            copy_apart(domain, trial.domain.as_ref().unwrap());
            lower.clone_from(&trial.lower);
            upper.clone_from(&trial.upper);
        }
        // One step back is the node
        let Some(pools) = self.enter(&self.pools, Option::is_some) else { return };
        let domain = domain.as_deref_mut().unwrap();
        domain.backtrack(pools.as_ref().unwrap().upper_limit);
        flush(domain, lower, upper);
        self.node_state.store(kReady, Ordering::Release);
    }

    fn solve(&self, trial: &Trial, helper: &mut Option<Box<Helper>>) {
        let mut wait = Wait::default();
        while !self.frozen.load(Ordering::Acquire) {
            if self.over() {
                return;
            }
            wait.pause();
        }
        // The search writes to it only once all tasks of this call have ended
        let start = self.start.read().unwrap();
        let Helper { call, kernel, loaded, domain } = &mut **helper.get_or_insert_default();
        if *call != start.call {
            *call = 0;
            if !self.node_copied() {
                return;
            }
            copy_apart(domain, self.node.read().unwrap().domain.as_ref().unwrap());
            if self.over() {
                return;
            }
            if *loaded != start.lp.loaded {
                kernel.copy_lp(&start.lp);
                *loaded = start.lp.loaded;
            }
            if self.over() {
                return;
            }
            kernel.adopt(&start.start);
            kernel.cutoff = start.cutoff;
            kernel.stop = Some(self.over.clone());
            kernel.outOfTime = start.out_of_time.clone();
            *call = start.call;
        }
        let domain = domain.as_deref_mut().unwrap();
        let infeasible = {
            // Changes of bounds, also back, read the pools
            let Some(pools) = self.enter(&self.pools, Option::is_some) else { return };
            let pools = pools.as_ref().unwrap();
            // The search may have solved it by now
            if trial.state.compare_exchange(kAsked, kBegun, Ordering::AcqRel, Ordering::Relaxed).is_err() {
                return;
            }
            let (branch, orbits) = trial.request.lock().unwrap().clone();
            HighsSearch::apply_branch(pools.propagation(), &pools.symmetries, domain, branch, orbits.as_deref());
            let infeasible = domain.infeasible();
            if !infeasible {
                let node = self.node.read().unwrap();
                let (lower, upper) = &mut *trial.bounds.write().unwrap();
                lower.clone_from(&node.lower);
                upper.clone_from(&node.upper);
                flush(domain, lower, upper);
            }
            domain.backtrack(pools.upper_limit);
            domain.clear_changed_cols();
            infeasible
        };
        if infeasible {
            trial.state.store(kFailed, Ordering::Release);
            return;
        }
        trial.state.store(kSolving, Ordering::Release);

        let work = HighsWorkClock::read();
        let iterations = kernel.its;
        let mut ok = kernel.restore(0, true);
        if ok {
            let mut result = trial.result.lock().unwrap();
            {
                let (lower, upper) = &*trial.bounds.read().unwrap();
                kernel.set_bounds(lower, upper);
            }
            result.status = kernel.solve(start.limit);
            ok = matches!(result.status, kOpt | kInfeas | kCut);
            if ok {
                result.work = HighsWorkClock::read() - work;
                result.iterations = kernel.its - iterations;
                result.value.vec().resize(kernel.N, 0.0);
                result.dual.vec().resize(kernel.N, 0.0);
                std::mem::swap(&mut result.value, &mut kernel.ox);
                std::mem::swap(&mut result.dual, &mut kernel.od);
                std::mem::swap(&mut result.ray, &mut kernel.ray);
                result.ray_unit = kernel.rayUnit;
                result.basis.resize(kernel.N, 0);
                kernel.status(&mut result.basis);
                self.helpers.num_solved.fetch_add(1, Ordering::Relaxed);
            } else if result.status == kFail {
                // Nothing of the kernel is reused after a failure
                *loaded = 0;
                *call = 0;
            }
        }
        trial.state.store(if ok { kDone } else { kFailed }, Ordering::Release);
    }
}

/// Of the search alone
struct Own {
    trials: Vec<Arc<Trial>>,
    next: Option<Arc<Trial>>,
    /// spawned in this call
    num_tasks: i32,
    /// that the search has the results of
    num_trials: i32,
    /// no reason has come up to stop
    usable: bool,
    /// of an LP of its own, on average
    seconds: f64,
    call: i64,
}

/// The trials ahead of one search, between its calls of strong branching
pub struct HighsTrialsAhead {
    shared: Arc<Shared>,
    own: Own,
}

/// Shorter LPs are solved before another thread has a copy of their start
const kLeastSeconds: f64 = 2e-4;

impl HighsTrialsAhead {
    pub fn new(helpers: Arc<HighsTrialHelpers>) -> Self {
        HighsTrialsAhead {
            shared: Arc::new(Shared {
                helpers,
                over: Arc::default(),
                frozen: AtomicBool::new(false),
                num_ended: AtomicI32::new(0),
                node_state: AtomicU8::new(kMissing),
                start: RwLock::default(),
                pools: RwLock::new(None),
                trial: RwLock::default(),
                node: RwLock::default(),
            }),
            own: Own {
                trials: Vec::new(),
                next: None,
                num_tasks: 0,
                num_trials: 0,
                usable: false,
                seconds: -1.0,
                call: 0,
            },
        }
    }

    pub(super) fn begin(mut self) -> Call {
        static LAST: AtomicI64 = AtomicI64::new(0);
        self.own.call = LAST.fetch_add(1, Ordering::Relaxed) + 1;
        self.own.num_trials = 0;
        self.own.usable = true;
        self.shared.over.store(false, Ordering::SeqCst);
        self.shared.frozen.store(false, Ordering::SeqCst);
        self.shared.node_state.store(kMissing, Ordering::SeqCst);
        Call { shared: self.shared, own: RefCell::new(self.own), group: TaskGroup::new(), owner: thread_num() }
    }
}

/// One call of strong branching. Its end waits for the threads that still work for
/// it, which stop at their next pivot. If a panic ends it, the group does
pub(super) struct Call {
    shared: Arc<Shared>,
    own: RefCell<Own>,
    group: TaskGroup<'static>,
    owner: HighsInt,
}

impl Call {
    pub fn end(self) -> HighsTrialsAhead {
        self.stop();
        HighsTrialsAhead { shared: self.shared.clone(), own: self.own.into_inner() }
    }

    /// For the search: is a thread free for a trial, and are the LPs worth it?
    pub fn has_room(&self) -> bool {
        let own = self.own.borrow();
        self.shared.helpers.any() && own.usable && (own.seconds < 0.0 || own.seconds > kLeastSeconds)
    }

    /// The search is likely to ask for this trial. False if no thread is free
    pub fn ask(&self, branch: HighsDomainChange, orbits: Option<Arc<StabilizerOrbits>>) -> bool {
        let mut own = self.own.borrow_mut();
        if own.find(&branch).is_some() {
            return true;
        }
        if !self.shared.helpers.take() {
            return false;
        }
        let free = own.trials.iter().rfind(|trial| trial.state.load(Ordering::Acquire) == kFree).cloned();
        let trial = if let Some(trial) = free {
            *trial.request.lock().unwrap() = (branch, orbits);
            trial
        } else {
            let trial = Arc::new(Trial {
                request: Mutex::new((branch, orbits)),
                state: AtomicU8::new(kFree),
                bounds: RwLock::default(),
                result: Mutex::default(),
            });
            own.trials.push(trial.clone());
            trial
        };
        trial.state.store(kAsked, Ordering::Release);
        own.num_tasks += 1;
        self.shared.helpers.num_asked.fetch_add(1, Ordering::Relaxed);
        let (shared, owner) = (self.shared.clone(), self.owner);
        self.group.spawn(move || shared.run(&trial, owner));
        true
    }

    /// The next LP of the search is this trial
    pub fn set_next(&self, branch: &HighsDomainChange) {
        let mut own = self.own.borrow_mut();
        own.next = own.find(branch).cloned();
    }

    /// The search is about to write to its pools, the clique table or the cutoff.
    /// Waits for those that read them
    pub fn pools_change(&self) {
        self.give_up();
        self.close_pools();
    }

    fn close_pools(&self) {
        *self.shared.pools.write().unwrap() = None;
    }

    /// For the kernel of the search, which has just restored the start of all trials
    /// of this call. Other threads can begin from now on
    fn freeze(&self, kernel: &HighsNodeLp, limit: HighsInt, ms: MipView<'_>) {
        let own = self.own.borrow();
        if own.num_tasks == 0 || !own.usable {
            return;
        }
        let serial = kernel.snaps.last().expect("the start has a snapshot").serial;
        if self.shared.frozen.load(Ordering::Relaxed) {
            // Loaded again after a failure: the start is another one from here on
            let same = self.shared.start.read().unwrap().start.snap.serial == serial;
            drop(own);
            if !same {
                self.give_up();
            }
            return;
        }
        {
            let mut start = self.shared.start.write().unwrap();
            kernel.freeze(&mut start.start);
            start.call = own.call;
            start.lp = kernel.lp.clone();
            start.cutoff = kernel.cutoff;
            start.limit = limit;
            let time_limit = ms.options().time_limit;
            start.out_of_time = (time_limit < kHighsInf).then(|| {
                let (before, began) = (ms.timer().read(0), Instant::now());
                Arc::new(move || before + began.elapsed().as_secs_f64() > time_limit) as OutOfTime
            });
        }
        let inputs = ms.mipdata();
        *self.shared.pools.write().unwrap() = Some(Pools {
            cliques: inputs.cliquetable.lend(),
            implications: inputs.implications.lend(),
            symmetries: inputs.symmetries.lend(),
            upper_limit: inputs.progress.upper_limit,
            parallel: inputs.parallel,
        });
        self.shared.frozen.store(true, Ordering::Release);
    }

    /// The kernel is about to load its LP again
    fn lp_changes(&self) {
        if self.shared.frozen.load(Ordering::Relaxed) {
            self.stop();
        }
    }

    fn take(&self, serial: i64, lp: &HighsLp, cutoff: f64, limit: HighsInt) -> Option<Arc<Trial>> {
        let trial = self.own.borrow_mut().next.take()?;
        let mut state = match trial.state.compare_exchange(kAsked, kFree, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return None,
            Err(state) => state,
        };
        // A new incumbent moves the cutoff for the rest of the call
        let same_start = {
            let start = self.shared.start.read().unwrap();
            serial == start.start.snap.serial && cutoff == start.cutoff && limit == start.limit
        };
        if !same_start {
            self.give_up();
        }
        if !self.own.borrow().usable {
            return None;
        }
        if state == kBegun {
            state = trial.wait_while(kBegun);
        }
        if state == kSolving && trial.same_bounds(lp) {
            state = trial.wait_while(kSolving);
        }
        (state == kDone && trial.same_bounds(lp)).then_some(trial)
    }

    /// Nothing that other threads still solve in this call is of use
    fn give_up(&self) {
        self.own.borrow_mut().usable = false;
        self.shared.over.store(true, Ordering::Relaxed);
    }

    /// Ends the work ahead for this call, and waits until no other thread reads
    /// anything of the search any more
    pub fn stop(&self) {
        self.pools_change();
        if self.own.borrow().num_tasks == 0 {
            return;
        }
        self.group.cancel();
        self.group.task_wait();
        let mut own = self.own.borrow_mut();
        self.shared.helpers.release(own.num_tasks - self.shared.num_ended.swap(0, Ordering::SeqCst));
        own.num_tasks = 0;
        for trial in &own.trials {
            trial.state.store(kFree, Ordering::SeqCst);
        }
        own.next = None;
    }
}

impl Own {
    fn find(&self, branch: &HighsDomainChange) -> Option<&Arc<Trial>> {
        self.trials
            .iter()
            .find(|trial| trial.state.load(Ordering::Relaxed) != kFree && trial.request.lock().unwrap().0 == *branch)
    }
}

/// What the kernel of the search needs in a trial. The domain is that of the trial, and
/// neither it nor the LP, whose bounds are those of the domain, changes in the kernel
#[derive(Clone, Copy)]
pub(super) struct Ahead<'a> {
    pub call: &'a Call,
    pub ms: MipView<'a>,
    pub domain: &'a Lendable<HighsDomain>,
}

impl<'a> Ahead<'a> {
    pub fn freeze(self, kernel: &HighsNodeLp, limit: HighsInt) {
        self.call.freeze(kernel, limit, self.ms);
    }

    pub fn lp_changes(self) {
        self.call.lp_changes();
    }

    /// The result for the next LP if another thread has it or is about to. The caller
    /// would start from the snapshot with this serial
    pub fn take(self, serial: i64, lp: &HighsLp, cutoff: f64, limit: HighsInt) -> Option<Arc<Trial>> {
        self.call.take(serial, lp, cutoff, limit)
    }

    /// The search has no use for a trial any more
    pub fn give(self, trial: &Trial, used: bool) {
        self.call.shared.helpers.num_taken.fetch_add(used as i64, Ordering::Relaxed);
        trial.state.store(kFree, Ordering::SeqCst);
    }

    /// The search has the result of a trial, which was counted with this work, whoever
    /// has solved it. If a thread had no worker for all of the round, it could have been
    /// another thread, but for the first trial of a call
    pub fn counted(self, work: i64) {
        let mut own = self.call.own.borrow_mut();
        own.num_trials += 1;
        if own.num_trials > 1 && self.call.shared.helpers.any_all_round() {
            HighsWorkClock::share(work - work / 4);
        }
    }

    /// How long the search has solved an LP of its own
    pub fn timed(self, seconds: f64) {
        let mut own = self.call.own.borrow_mut();
        own.seconds = if own.seconds < 0.0 { seconds } else { 0.9 * own.seconds + 0.1 * seconds };
    }

    /// `Opening`: while this lives, others can copy the domain, until one has
    pub fn open(self, lp: &HighsLp) -> Option<Opening<'a>> {
        let shared = &*self.call.shared;
        if !shared.frozen.load(Ordering::Relaxed) || shared.node_state.load(Ordering::Relaxed) == kReady {
            return None;
        }
        let mut trial = shared.trial.write().unwrap();
        trial.lower.clone_from(&lp.col_lower_);
        trial.upper.clone_from(&lp.col_upper_);
        trial.domain = Some(self.domain.lend());
        Some(Opening(shared))
    }
}

pub(super) struct Opening<'a>(&'a Shared);

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        self.0.trial.write().unwrap().domain = None;
    }
}
