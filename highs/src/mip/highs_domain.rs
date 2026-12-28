//! Port of `mip/HighsDomain.h` and `mip/HighsDomain.cpp`.
//!
//! The nested C++ types are module-level here: `HighsDomain::Reason` is
//! [`Reason`], `HighsDomain::ConflictSet` is [`ConflictSet`],
//! `HighsDomain::CutpoolPropagation` is [`CutpoolPropagation`], and so on.
//!
//! A domain owns its propagation state and pool subscriptions. The C++ copy
//! constructor is [`HighsDomain::clone_boxed`], and `operator=` is
//! [`HighsDomain::assign_from`]. Both create independent subscriptions.

use crate::mip::highs_node_sure::{Sure, SureMut};
use crate::util::highs_integers::QuickRound;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::highs_lp_utils::kRowRoundingError;
use crate::lp_data::h_const::{HighsVarType, kHighsIInf, kHighsInf, kHighsInvMacheps, kHighsMacheps, kHighsTiny};
use crate::mip::highs_conflict_pool::{kMaxConflictLen, ConflictEvent, ConflictRows, HighsConflictPool};
use crate::mip::highs_cut_pool::{CutEvent, CutRows, HighsCutPool};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::highs_objective_function::HighsObjectiveFunction;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_implications::Implication;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_work_clock::{Cost, HighsWorkClock};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_rb_tree::{RbTree, RbTreeLinks};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};

// A pool delivers events in registration order. Only a domain owns its inbox;
// neither dropping it nor copying it requires access to the pool itself.
//
// A domain flushes its inboxes at every propagation step, and almost always
// finds them empty. `pending` changes only under the lock, so a domain reads
// it without locking and locks only an inbox that has events: two atomic
// read-modify-writes per inbox per step were 5% of a node-heavy solve.
struct Inbox<T> {
    pending: AtomicBool,
    events: Mutex<Vec<T>>,
}

impl<T> Inbox<T> {
    fn new() -> Self {
        Inbox { pending: AtomicBool::new(false), events: Mutex::new(Vec::new()) }
    }

    fn push(&self, event: T) {
        let mut events = self.events.lock().unwrap();
        events.push(event);
        self.pending.store(true, Ordering::Release);
    }

    /// The events delivered so far, or `None` without locking when there are none.
    fn take(&self) -> Option<MutexGuard<'_, Vec<T>>> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let events = self.events.lock().unwrap();
        self.pending.store(false, Ordering::Relaxed);
        Some(events)
    }

    /// Forget the events delivered so far.
    fn discard(&self) {
        if let Some(mut events) = self.take() {
            events.clear();
        }
    }
}

pub(super) struct Registrations<T>(Mutex<Vec<Weak<Inbox<T>>>>);

impl<T: Clone> Registrations<T> {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(Vec::new())))
    }

    fn subscribe(self: &Arc<Self>, register: bool) -> Subscription<T> {
        let inbox = Arc::new(Inbox::new());
        if register {
            self.0.lock().unwrap().push(Arc::downgrade(&inbox));
        }
        Subscription { registrations: self.clone(), inbox, register }
    }

    pub(super) fn notify(&self, event: T) {
        for inbox in self.0.lock().unwrap().iter().filter_map(Weak::upgrade) {
            inbox.push(event.clone());
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

struct Subscription<T> {
    registrations: Arc<Registrations<T>>,
    inbox: Arc<Inbox<T>>,
    register: bool,
}

impl<T> Drop for Subscription<T> {
    fn drop(&mut self) {
        if self.register {
            let own = Arc::downgrade(&self.inbox);
            self.registrations.0.lock().unwrap().retain(|entry| !entry.ptr_eq(&own));
        }
    }
}

/// `HighsDomain::RowError`: the rounding error that presolve can have left in a
/// model row: that of its sides, and that of its coefficients, relative to the
/// terms of the row
#[derive(Clone, Copy, Debug, Default)]
pub struct RowError {
    pub side: f64,
    pub coef: f64,
}

/// `HighsDomain::TermErrors`: the sum of `term_error` over a row. The largest
/// one, which can be infinite, is kept apart, so that the sum is known without
/// the column that the row bounds
#[derive(Clone, Copy, Debug)]
pub struct TermErrors {
    pub pos: HighsInt,
    pub largest: f64,
    pub others: f64,
    /// how many terms have a coefficient or a bound that is no integer
    pub num_fractional: HighsInt,
}

impl Default for TermErrors {
    fn default() -> Self {
        TermErrors { pos: -1, largest: 0.0, others: 0.0, num_fractional: 0 }
    }
}

impl TermErrors {
    fn add(&mut self, i: HighsInt, term: f64) {
        if self.pos == -1 || term > self.largest {
            self.others += self.largest;
            self.largest = term;
            self.pos = i;
        } else {
            self.others += term;
        }
    }

    fn without(&self, i: HighsInt, term: f64) -> f64 {
        if i == self.pos { self.others } else { self.largest + (self.others - term) }
    }
}

/// `HighsDomain::ProofActivity`: the least activity of a proof in the global
/// domain. It stays the same until the global domain has more bound changes
#[derive(Clone, Copy, Debug)]
pub struct ProofActivity {
    pub finite: HighsCDouble,
    pub num_inf: HighsInt,
    pub num_domchgs: HighsInt,
}

impl Default for ProofActivity {
    fn default() -> Self {
        ProofActivity { finite: HighsCDouble::from(0.0), num_inf: 0, num_domchgs: -1 }
    }
}

/// `HighsDomain::GlobalActivities`: the activities of the model rows at the last
/// time that no local bound change was left. A probe that fixes many binary
/// columns is undone by copying them back, see `is_large_probe`. A copy of a
/// domain doesn't get them
#[derive(Default)]
struct GlobalActivities {
    min: Vec<HighsCDouble>,
    max: Vec<HighsCDouble>,
    /// Rows whose capacity threshold was worked out while they were valid
    threshold_rows: Vec<HighsInt>,
    /// Whether adding and subtracting coefficients is exact for integers
    exact: bool,
    valid: bool,
    /// Whether they have just been copied back, so that no row is left to undo
    restored: bool,
}

/// `HighsDomain::Reason`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reason {
    pub type_: HighsInt,
    pub index: HighsInt,
}

impl Reason {
    pub const kBranching: HighsInt = -1;
    pub const kUnknown: HighsInt = -2;
    pub const kModelRowUpper: HighsInt = -3;
    pub const kModelRowLower: HighsInt = -4;
    pub const kCliqueTable: HighsInt = -5;
    pub const kConflictingBounds: HighsInt = -6;
    pub const kObjective: HighsInt = -7;

    pub fn branching() -> Reason {
        Reason { type_: Self::kBranching, index: 0 }
    }
    pub fn unspecified() -> Reason {
        Reason { type_: Self::kUnknown, index: 0 }
    }
    pub fn clique_table(col: HighsInt, val: HighsInt) -> Reason {
        Reason { type_: Self::kCliqueTable, index: 2 * col + val }
    }
    pub fn model_row_upper(row: HighsInt) -> Reason {
        Reason { type_: Self::kModelRowUpper, index: row }
    }
    pub fn model_row_lower(row: HighsInt) -> Reason {
        Reason { type_: Self::kModelRowLower, index: row }
    }
    pub fn cut(cutpool: HighsInt, cut: HighsInt) -> Reason {
        Reason { type_: cutpool, index: cut }
    }
    pub fn conflicting_bounds(pos: HighsInt) -> Reason {
        Reason { type_: Self::kConflictingBounds, index: pos }
    }
    pub fn objective() -> Reason {
        Reason { type_: Self::kObjective, index: 0 }
    }
}

/// `HighsDomain::ConflictSet::LocalDomChg`: ordered by `pos` alone. In the
/// C++ a `std::set<LocalDomChg>` keyed by `pos` holds a `mutable domchg`; here
/// a frontier is a [`Frontier`], `BTreeMap<pos, domchg>`, which iterates in
/// the same order.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalDomChg {
    pub pos: HighsInt,
    pub domchg: HighsDomainChange,
}

/// `std::set<HighsDomain::ConflictSet::LocalDomChg>`.
pub type Frontier = BTreeMap<HighsInt, HighsDomainChange>;

/// `HighsDomain::ConflictSet::ResolveCandidate`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveCandidate {
    pub delta: f64,
    pub base_bound: f64,
    pub prio: f64,
    pub bound_pos: HighsInt,
    pub value_pos: HighsInt,
}

impl ResolveCandidate {
    /// `operator<`: higher priority first, then lower bound position.
    pub fn lt_cpp(&self, other: &Self) -> bool {
        if self.prio > other.prio {
            return true;
        }
        if other.prio > self.prio {
            return false;
        }
        self.bound_pos < other.bound_pos
    }
}

/// `HighsDomain::ConflictSet`. Borrows a local and the global domain for the
/// time of one conflict analysis, as the C++ references do.
pub struct ConflictSet<'a> {
    inputs: ConflictInputs<'a>,
    pub localdom: &'a HighsDomain,
    pub globaldom: &'a HighsDomain,

    pub reason_side_frontier: Frontier,
    pub reconvergence_frontier: Frontier,
    /// `std::vector<std::set<LocalDomChg>::iterator>`: the `pos` keys of
    /// entries of `reason_side_frontier`, kept as a heap.
    pub resolve_queue: std::collections::BinaryHeap<HighsInt>,
    pub resolved_domain_changes: Vec<LocalDomChg>,
    pub resolve_buffer: Vec<ResolveCandidate>,
}

/// `HighsDomain::CutpoolPropagation`.
pub struct CutpoolPropagation {
    rows: Arc<RwLock<CutRows>>,
    events: Subscription<CutEvent>,
    activity: Mutex<CutActivity>,
    /// see [`HighsDomain::copy_apart`]
    apart: bool,
}

#[derive(Default)]
struct CutActivity {
    pub activitycuts_: Vec<HighsCDouble>,
    pub activitycutsinf_: Vec<HighsInt>,
    pub propagatecutflags_: Vec<u8>,
    pub propagatecutinds_: Vec<HighsInt>,
    pub capacity_threshold_: Vec<f64>,
}

// A copy into a domain that has had one keeps its memory, as the C++ assignment does
impl Clone for CutActivity {
    fn clone(&self) -> Self {
        CutActivity {
            activitycuts_: self.activitycuts_.clone(),
            activitycutsinf_: self.activitycutsinf_.clone(),
            propagatecutflags_: self.propagatecutflags_.clone(),
            propagatecutinds_: self.propagatecutinds_.clone(),
            capacity_threshold_: self.capacity_threshold_.clone(),
        }
    }

    fn clone_from(&mut self, other: &Self) {
        self.activitycuts_.clone_from(&other.activitycuts_);
        self.activitycutsinf_.clone_from(&other.activitycutsinf_);
        self.propagatecutflags_.clone_from(&other.propagatecutflags_);
        self.propagatecutinds_.clone_from(&other.propagatecutinds_);
        self.capacity_threshold_.clone_from(&other.capacity_threshold_);
    }
}

/// `HighsDomain::ConflictPoolPropagation::WatchedLiteral`.
#[derive(Clone, Copy, Debug)]
pub struct WatchedLiteral {
    pub domchg: HighsDomainChange,
    pub slot: HighsInt,
}

impl Default for WatchedLiteral {
    fn default() -> Self {
        WatchedLiteral { domchg: HighsDomainChange::new(0.0, -1, HighsBoundType::kLower), slot: -1 }
    }
}

/// `HighsDomain::ConflictPoolPropagation::WatchEntry`.
#[derive(Clone, Copy, Debug)]
pub struct WatchEntry {
    pub boundval: f64,
    pub pos: HighsInt,
}

/// `HighsDomain::ConflictPoolPropagation::WatchList`: the literals watched on a
/// bound of a column, in the order they were linked; visited from the back, so
/// that the latest linked comes first. An unlinked literal leaves an entry with
/// pos -1 until the list is compacted.
#[derive(Debug, Default)]
pub struct WatchList {
    pub entries: Vec<WatchEntry>,
    pub num_unlinked: HighsInt,
}

// A copy into a domain that has had one keeps its memory, as the C++ assignment does
impl Clone for WatchList {
    fn clone(&self) -> Self {
        WatchList {
            entries: self.entries.clone(),
            num_unlinked: self.num_unlinked.clone(),
        }
    }

    fn clone_from(&mut self, other: &Self) {
        self.entries.clone_from(&other.entries);
        self.num_unlinked.clone_from(&other.num_unlinked);
    }
}

/// `HighsDomain::ConflictPoolPropagation`.
pub struct ConflictPoolPropagation {
    rows: Arc<RwLock<ConflictRows>>,
    events: Subscription<ConflictEvent>,
    watches: Mutex<ConflictWatches>,
    /// see [`HighsDomain::copy_apart`]
    apart: bool,
}

/// `kMinLiteralsKeepScan`: a shorter conflict is scanned from the front, which
/// costs less than to keep the place of its last scan.
const kMinLiteralsKeepScan: HighsInt = 64;

/// `HighsDomain::ConflictPoolPropagation::LastScan`: where the last scan of a long
/// conflict found its first two inactive literals, as positions in the pool, and
/// the domain's `num_relaxed_` at that time. While that count stays, bounds only
/// got tighter: every literal that the scan passed is still active, and the next
/// scan goes on from there.
#[derive(Clone, Copy, Debug)]
struct LastScan {
    num_relaxed: i64,
    first: HighsInt,
    second: HighsInt,
}

impl Default for LastScan {
    fn default() -> Self {
        LastScan { num_relaxed: -1, first: 0, second: 0 }
    }
}

struct ConflictWatches {
    pub col_lower_watched_: Vec<WatchList>,
    pub col_upper_watched_: Vec<WatchList>,
    pub conflict_flag_: Vec<u8>,
    pub propagate_conflict_inds_: Vec<HighsInt>,
    pub watched_literals_: Vec<WatchedLiteral>,
    pub last_scan_: Vec<LastScan>,
}

// A copy into a domain that has had one keeps its memory, as the C++ assignment does
impl Clone for ConflictWatches {
    fn clone(&self) -> Self {
        ConflictWatches {
            col_lower_watched_: self.col_lower_watched_.clone(),
            col_upper_watched_: self.col_upper_watched_.clone(),
            conflict_flag_: self.conflict_flag_.clone(),
            propagate_conflict_inds_: self.propagate_conflict_inds_.clone(),
            watched_literals_: self.watched_literals_.clone(),
            last_scan_: self.last_scan_.clone(),
        }
    }

    fn clone_from(&mut self, other: &Self) {
        self.col_lower_watched_.clone_from(&other.col_lower_watched_);
        self.col_upper_watched_.clone_from(&other.col_upper_watched_);
        self.conflict_flag_.clone_from(&other.conflict_flag_);
        self.propagate_conflict_inds_.clone_from(&other.propagate_conflict_inds_);
        self.watched_literals_.clone_from(&other.watched_literals_);
        self.last_scan_.clone_from(&other.last_scan_);
    }
}

/// `HighsDomain::DualFixProbingPropagation::RowSide`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RowSide {
    pub row: HighsInt,
    pub is_rhs: bool,
}

impl RowSide {
    /// `operator size_t`.
    pub fn index(&self) -> usize {
        (2 * self.row + self.is_rhs as HighsInt) as usize
    }
}

/// `HighsDomain::DualFixProbingPropagation::DualFixProbingFixDirection`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DualFixProbingFixDirection {
    #[default]
    FixUndecided,
    FixLowerBound,
    FixUpperBound,
}

/// `HighsDomain::DualFixProbingPropagation::FixedZeroCostColumn`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedZeroCostColumn {
    pub col: HighsInt,
    pub direction: DualFixProbingFixDirection,
}

/// `HighsDomain::DualFixProbingPropagation`.
pub struct DualFixProbingPropagation {
    /// Per row side: 1 when recorded as redundant, 2 when it removes no lock that
    /// `collect_candidates` counts (every column of it has a coefficient or cost of
    /// the wrong sign), 0 otherwise. A side is not checked when its flag has a bit
    /// of `skip_mask_`: while probing that includes the sides that remove no lock,
    /// as recording them would change nothing.
    pub redundant_row_flags_: Vec<u8>,
    pub skip_mask_: u8,
    pub redundant_row_inds_: Vec<RowSide>,
    pub previous_redundant_row_size: HighsInt,
    pub num_global_redundant_rows_: HighsInt,
    pub num_cached_global_redundant_rows_: HighsInt,

    pub zero_cost_directions_: Vec<DualFixProbingFixDirection>,
    pub fixed_zero_cost_columns_: Vec<FixedZeroCostColumn>,

    pub applying_zero_cost_fixings_: bool,
    pub zero_cost_start_pos_: HighsInt,

    pub enabled_: bool,

    pub col_lower_locks_original_: Vec<HighsInt>,
    pub col_upper_locks_original_: Vec<HighsInt>,
    pub col_lower_reduced_num_locks_: Vec<HighsInt>,
    pub col_upper_reduced_num_locks_: Vec<HighsInt>,
    pub clear_col_num_reduced_locks_: Vec<HighsInt>,

    pub candidate_fixed_cols_: Vec<HighsInt>,
    pub candidate_col_fixed_flags_: Vec<u8>,
    pub global_candidate_fixed_cols_: Vec<HighsInt>,
}

impl Default for DualFixProbingPropagation {
    fn default() -> Self {
        DualFixProbingPropagation {
            redundant_row_flags_: Vec::new(),
            skip_mask_: 1,
            redundant_row_inds_: Vec::new(),
            previous_redundant_row_size: 0,
            num_global_redundant_rows_: 0,
            num_cached_global_redundant_rows_: 0,
            zero_cost_directions_: Vec::new(),
            fixed_zero_cost_columns_: Vec::new(),
            applying_zero_cost_fixings_: false,
            zero_cost_start_pos_: kHighsIInf,
            enabled_: false,
            col_lower_locks_original_: Vec::new(),
            col_upper_locks_original_: Vec::new(),
            col_lower_reduced_num_locks_: Vec::new(),
            col_upper_reduced_num_locks_: Vec::new(),
            clear_col_num_reduced_locks_: Vec::new(),
            candidate_fixed_cols_: Vec::new(),
            candidate_col_fixed_flags_: Vec::new(),
            global_candidate_fixed_cols_: Vec::new(),
        }
    }
}

impl DualFixProbingPropagation {
    pub fn set_enabled(&mut self, val: bool) {
        self.enabled_ = val;
        self.skip_mask_ = if val { 3 } else { 1 };
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled_
    }

    /// active only when new redundant rows are found.
    pub fn is_active(&self) -> bool {
        self.enabled_ && (!self.candidate_fixed_cols_.is_empty() || self.redundant_row_inds_.len() as HighsInt > self.previous_redundant_row_size)
    }

    pub fn is_zero_cost_fixing_active(&self) -> bool {
        self.applying_zero_cost_fixings_
    }

    pub fn set_zero_cost_fixing_position(&mut self, v: HighsInt) {
        self.zero_cost_start_pos_ = v;
    }

    pub fn get_zero_cost_fixing_position(&self) -> HighsInt {
        self.zero_cost_start_pos_
    }

    fn begin_probing(&mut self, dom: &HighsDomain) {
        self.previous_redundant_row_size = self.num_global_redundant_rows_;
        debug_assert!(self.redundant_row_inds_.len() as HighsInt == self.num_global_redundant_rows_);
        self.fixed_zero_cost_columns_.clear();
        self.set_zero_cost_fixing_position(kHighsIInf);
        self.applying_zero_cost_fixings_ = false;
        self.set_enabled(true);

        for &col in self.clear_col_num_reduced_locks_.iter() {
            self.col_lower_reduced_num_locks_[col as usize] = 0;
            self.col_upper_reduced_num_locks_[col as usize] = 0;
        }
        self.clear_col_num_reduced_locks_.clear();
        self.cache_global_redundant_rows(dom);
    }

    pub fn end_probing(&mut self) {
        self.set_enabled(false);
        // sides recorded while probing remove a lock, so their flag was 0
        for i in self.num_global_redundant_rows_ as usize..self.redundant_row_inds_.len() {
            let k = self.redundant_row_inds_[i].index();
            self.redundant_row_flags_[k] = 0;
        }
        self.redundant_row_inds_.truncate(self.num_global_redundant_rows_ as usize);
        self.fixed_zero_cost_columns_.clear();
        self.applying_zero_cost_fixings_ = false;
        for &col in self.candidate_fixed_cols_.iter() {
            self.candidate_col_fixed_flags_[col as usize] = 0;
        }
        self.candidate_fixed_cols_.clear();
    }

    fn recompute_locks(&mut self, model: &DomainModel) {
        let nrow = model.row_lower_.len();
        let ncol = model.col_cost_.len();
        self.redundant_row_flags_.clear();
        self.redundant_row_flags_.resize(2 * nrow, 0);
        self.redundant_row_inds_.clear();
        self.redundant_row_inds_.reserve(2 * nrow);
        self.zero_cost_directions_.clear();
        self.zero_cost_directions_.resize(ncol, DualFixProbingFixDirection::FixUndecided);
        self.fixed_zero_cost_columns_.clear();
        self.fixed_zero_cost_columns_.reserve(ncol);

        self.applying_zero_cost_fixings_ = false;
        self.previous_redundant_row_size = 0;
        self.num_global_redundant_rows_ = 0;
        self.num_cached_global_redundant_rows_ = 0;

        for v in [
            &mut self.col_lower_locks_original_,
            &mut self.col_upper_locks_original_,
            &mut self.col_lower_reduced_num_locks_,
            &mut self.col_upper_reduced_num_locks_,
        ] {
            v.clear();
            v.resize(ncol, 0);
        }

        self.candidate_fixed_cols_.clear();
        self.candidate_fixed_cols_.reserve(ncol);
        self.candidate_col_fixed_flags_.clear();
        self.candidate_col_fixed_flags_.resize(ncol, 0);
        self.clear_col_num_reduced_locks_.clear();
        self.clear_col_num_reduced_locks_.reserve(ncol);
        self.global_candidate_fixed_cols_.clear();
        self.global_candidate_fixed_cols_.reserve(ncol);

        // compute the locks for each variable
        let a = &model.a_matrix_;
        for col in 0..a.num_col_ as usize {
            for k in a.start_[col] as usize..a.start_[col + 1] as usize {
                let row = a.index_[k] as usize;
                let val = a.value_[k];
                let lhs = model.row_lower_[row];
                let rhs = model.row_upper_[row];
                if (val > 0.0 && rhs != kHighsInf) || (val < 0.0 && lhs != -kHighsInf) {
                    self.col_upper_locks_original_[col] += 1;
                }
                if (val > 0.0 && lhs != -kHighsInf) || (val < 0.0 && rhs != kHighsInf) {
                    self.col_lower_locks_original_[col] += 1;
                }
            }
        }

        // A redundant side reduces the lower lock of a column with cost >= 0 when
        // its coefficient is positive on the left side (negative on the right),
        // and the upper lock of a column with cost <= 0 otherwise; see
        // collect_candidates.
        for row in 0..nrow as HighsInt {
            let mut reduces_lock = [false; 2];
            let (inds, vals) = model.get_row(row);
            for (&col, &val) in inds.iter().zip(vals) {
                if val == 0.0 {
                    continue;
                }
                let cost = model.col_cost_[col as usize];
                for is_rhs in [false, true] {
                    let reduces_lower_lock = (val > 0.0) != is_rhs;
                    if if reduces_lower_lock { cost >= 0.0 } else { cost <= 0.0 } {
                        reduces_lock[is_rhs as usize] = true;
                    }
                }
            }
            for is_rhs in [false, true] {
                if !reduces_lock[is_rhs as usize] {
                    self.redundant_row_flags_[RowSide { row, is_rhs }.index()] = 2;
                }
            }
        }
    }

    fn cache_global_redundant_rows(&mut self, dom: &HighsDomain) {
        let md = &dom.model;
        // Go through rows made redundant via domain changes made while
        // dualFixProbingPropagation was not enabled
        while self.num_cached_global_redundant_rows_ < self.num_global_redundant_rows_ {
            let side = self.redundant_row_inds_[self.num_cached_global_redundant_rows_ as usize];
            let start = md.ar_start_[side.row as usize];
            let end = md.ar_start_[side.row as usize + 1];
            for i in start..end {
                let val = md.ar_value_[i as usize];
                if val == 0.0 {
                    continue;
                }
                let col = md.ar_index_[i as usize];
                let is_upper_lock = (val > 0.0) == side.is_rhs;
                let locks = if is_upper_lock {
                    &mut self.col_upper_locks_original_[col as usize]
                } else {
                    &mut self.col_lower_locks_original_[col as usize]
                };
                *locks -= 1;
                let cost = md.col_cost_[col as usize];
                if *locks == 0 && ((is_upper_lock && cost <= 0.0) || (!is_upper_lock && cost >= 0.0)) {
                    self.global_candidate_fixed_cols_.push(col);
                }
            }
            self.num_cached_global_redundant_rows_ += 1;
        }

        // Schedule candidate fixes. These will naturally get fixed in the
        // global domain over time.
        let mut num_candidates = 0usize;
        for k in 0..self.global_candidate_fixed_cols_.len() {
            let col = self.global_candidate_fixed_cols_[k];
            if dom.is_fixed(col) || self.candidate_col_fixed_flags_[col as usize] != 0 {
                continue;
            }
            self.global_candidate_fixed_cols_[num_candidates] = col;
            num_candidates += 1;
            self.candidate_col_fixed_flags_[col as usize] = 1;
            self.candidate_fixed_cols_.push(col);
        }
        self.global_candidate_fixed_cols_.truncate(num_candidates);
    }

    fn add_redundant_row(&mut self, side: RowSide) {
        self.redundant_row_inds_.push(side);
        self.redundant_row_flags_[side.index()] = 1;
        if !self.is_enabled() {
            self.num_global_redundant_rows_ += 1;
        }
    }

    fn add_candidate_fixing(&mut self, col: HighsInt) {
        if self.candidate_col_fixed_flags_[col as usize] == 0 {
            self.candidate_fixed_cols_.push(col);
            self.candidate_col_fixed_flags_[col as usize] = 1;
        }
    }

    fn collect_candidates(&mut self, dom: &HighsDomain) {
        let s = self;
        let md = &dom.model;
        let cost_of = |col: HighsInt| md.col_cost_[col as usize];

        let mut i = s.previous_redundant_row_size as usize;
        while i != s.redundant_row_inds_.len() {
            let idx = s.redundant_row_inds_[i];
            let row = idx.row;
            let is_lhs = !idx.is_rhs;
            let start = md.ar_start_[row as usize];
            let end = md.ar_start_[row as usize + 1];
            for j in start..end {
                let col = md.ar_index_[j as usize];
                if dom.is_fixed(col) {
                    continue;
                }
                let val = md.ar_value_[j as usize];
                let cost = cost_of(col);
                if val != 0.0 {
                    let c = col as usize;
                    // if LHS: Positive val removes a lower lock, negative an upper
                    // if RHS: Negative val removes a lower lock, positive an upper
                    let reduces_lower_lock = (val > 0.0) == is_lhs;
                    if reduces_lower_lock && cost >= 0.0 {
                        if s.col_lower_reduced_num_locks_[c] == 0 && s.col_upper_reduced_num_locks_[c] == 0 {
                            s.clear_col_num_reduced_locks_.push(col);
                        }
                        s.col_lower_reduced_num_locks_[c] += 1;
                        if s.col_lower_reduced_num_locks_[c] == s.col_lower_locks_original_[c] {
                            s.add_candidate_fixing(col);
                        }
                    } else if !reduces_lower_lock && cost <= 0.0 {
                        if s.col_lower_reduced_num_locks_[c] == 0 && s.col_upper_reduced_num_locks_[c] == 0 {
                            s.clear_col_num_reduced_locks_.push(col);
                        }
                        s.col_upper_reduced_num_locks_[c] += 1;
                        if s.col_upper_reduced_num_locks_[c] == s.col_upper_locks_original_[c] {
                            s.add_candidate_fixing(col);
                        }
                    }
                }
            }
            i += 1;
        }

        s.previous_redundant_row_size = s.redundant_row_inds_.len() as HighsInt;
    }
}

impl HighsDomain {
    pub fn recompute_locks(&mut self) {
        let mut probing = std::mem::take(&mut self.dual_fix_probing_propagation);
        probing.recompute_locks(&self.model);
        self.dual_fix_probing_propagation = probing;
        for row in 0..self.model.a_matrix_.num_row_ {
            self.update_rhs_redundant(row);
            self.update_lhs_redundant(row);
        }
    }

    pub fn begin_probing(&mut self) {
        let mut probing = std::mem::take(&mut self.dual_fix_probing_propagation);
        probing.begin_probing(self);
        self.dual_fix_probing_propagation = probing;
    }

    /// Record a side of a row if its activity makes it redundant
    fn update_rhs_redundant(&mut self, row: HighsInt) {
        let idx = RowSide { row, is_rhs: true };
        let side = self.model.row_upper_[row as usize];
        let probing = &mut self.dual_fix_probing_propagation;
        if self.activitymaxinf_[row as usize] != 0 || probing.redundant_row_flags_[idx.index()] & probing.skip_mask_ != 0 || side == kHighsInf {
            return;
        }
        if is_miss_negligible(self.activitymax_[row as usize] - side, side, self.model.feastol) {
            probing.add_redundant_row(idx);
        }
    }

    fn update_lhs_redundant(&mut self, row: HighsInt) {
        let idx = RowSide { row, is_rhs: false };
        let side = self.model.row_lower_[row as usize];
        let probing = &mut self.dual_fix_probing_propagation;
        if self.activitymininf_[row as usize] != 0 || probing.redundant_row_flags_[idx.index()] & probing.skip_mask_ != 0 || side == -kHighsInf {
            return;
        }
        if is_miss_negligible(side - self.activitymin_[row as usize], side, self.model.feastol) {
            probing.add_redundant_row(idx);
        }
    }

    fn propagate_dual_fix(&mut self, ctx: Propagation<'_>) {
        // Restore the state before changing bounds: each change can mark more rows redundant.
        let mut probing = std::mem::take(&mut self.dual_fix_probing_propagation);
        probing.collect_candidates(self);
        self.dual_fix_probing_propagation = probing;
        let dom = self;

        // The C++ iterates the vector by range-for; bound changes below only read
        // it (they reach `update_*_redundant`, which push to other vectors).
        for k in 0..dom.dual_fix_probing_propagation.candidate_fixed_cols_.len() {
            let col = dom.dual_fix_probing_propagation.candidate_fixed_cols_[k];
            let c = col as usize;
            if dom.is_fixed(col) {
                continue;
            }
            let cost = dom.model.col_cost_[c];
            let s = &mut dom.dual_fix_probing_propagation;
            let can_be_fixed_to_lower = dom.col_lower_[c] != -kHighsInf && cost >= 0.0 && s.col_lower_reduced_num_locks_[c] == s.col_lower_locks_original_[c];
            let can_be_fixed_to_upper = dom.col_upper_[c] != kHighsInf && cost <= 0.0 && s.col_upper_reduced_num_locks_[c] == s.col_upper_locks_original_[c];
            if !can_be_fixed_to_lower && !can_be_fixed_to_upper {
                continue;
            }
            if cost == 0.0 {
                let mut direction = s.zero_cost_directions_[c];
                if direction == DualFixProbingFixDirection::FixUndecided {
                    direction = if can_be_fixed_to_lower {
                        DualFixProbingFixDirection::FixLowerBound
                    } else {
                        DualFixProbingFixDirection::FixUpperBound
                    };
                }
                if direction == DualFixProbingFixDirection::FixLowerBound && can_be_fixed_to_lower {
                    s.fixed_zero_cost_columns_.push(FixedZeroCostColumn { col, direction: DualFixProbingFixDirection::FixLowerBound });
                } else if direction == DualFixProbingFixDirection::FixUpperBound && can_be_fixed_to_upper {
                    s.fixed_zero_cost_columns_.push(FixedZeroCostColumn { col, direction: DualFixProbingFixDirection::FixUpperBound });
                }
            } else {
                if can_be_fixed_to_lower {
                    let v = dom.col_lower_[c];
                    dom.change_bound_col(ctx, HighsBoundType::kUpper, col, v, Reason::unspecified());
                } else if can_be_fixed_to_upper {
                    let v = dom.col_upper_[c];
                    dom.change_bound_col(ctx, HighsBoundType::kLower, col, v, Reason::unspecified());
                }
                if dom.infeasible() {
                    break;
                }
            }
        }

        let s = &mut dom.dual_fix_probing_propagation;
        for k in 0..s.candidate_fixed_cols_.len() {
            let x = s.candidate_fixed_cols_[k];
            s.candidate_col_fixed_flags_[x as usize] = 0;
        }
        s.candidate_fixed_cols_.clear();
    }

    fn propagate_zero_costs(&mut self, ctx: Propagation<'_>, lifting: &mut Option<&mut dyn FnMut(&mut HighsDomain)>) {
        if self.dual_fix_probing_propagation.fixed_zero_cost_columns_.is_empty() {
            return;
        }

        if let Some(f) = lifting.take() {
            f(self);
        }

        let dom = self;
        let s = &mut dom.dual_fix_probing_propagation;
        s.applying_zero_cost_fixings_ = true;
        if s.zero_cost_start_pos_ == kHighsIInf {
            s.set_zero_cost_fixing_position(dom.domchgstack_.len() as HighsInt);
        }

        for k in 0..s.fixed_zero_cost_columns_.len() {
            let s = &dom.dual_fix_probing_propagation;
            let fixing = s.fixed_zero_cost_columns_[k];
            let c = fixing.col as usize;
            if dom.is_fixed(fixing.col) {
                continue;
            }
            debug_assert!(
                s.zero_cost_directions_[c] == DualFixProbingFixDirection::FixUndecided
                    || s.zero_cost_directions_[c] == fixing.direction
            );
            if fixing.direction == DualFixProbingFixDirection::FixLowerBound {
                let v = dom.col_lower_[c];
                dom.change_bound_col(ctx, HighsBoundType::kUpper, fixing.col, v, Reason::unspecified());
            } else {
                let v = dom.col_upper_[c];
                dom.change_bound_col(ctx, HighsBoundType::kLower, fixing.col, v, Reason::unspecified());
            }
            if !dom.infeasible() {
                dom.dual_fix_probing_propagation.zero_cost_directions_[c] = fixing.direction;
            } else {
                break;
            }
        }

        dom.dual_fix_probing_propagation.fixed_zero_cost_columns_.clear();
    }
}

/// `HighsDomain::ObjectivePropagation::ObjectiveContribution`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectiveContribution {
    pub contribution: f64,
    pub col: HighsInt,
    pub partition: HighsInt,
    pub links: RbTreeLinks<HighsInt>,
}

/// `HighsDomain::ObjectivePropagation::PartitionCliqueData`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PartitionCliqueData {
    pub rhs: HighsInt,
}

/// `HighsDomain::ObjectivePropagation`.
#[derive(Clone)]
pub struct ObjectivePropagation {
    active: bool,
    pub objective_lower: HighsCDouble,
    pub num_inf_obj_lower: HighsInt,
    pub capacity_threshold: f64,
    pub is_propagated: bool,

    pub objective_lower_contributions: Vec<ObjectiveContribution>,
    pub contribution_partition_sets: Vec<(HighsInt, HighsInt)>,
    pub propagation_cons_buffer: Vec<f64>,
    pub partition_clique_data: Vec<PartitionCliqueData>,
}

impl Default for ObjectivePropagation {
    fn default() -> Self {
        ObjectivePropagation {
            active: false,
            objective_lower: HighsCDouble::from(0.0),
            num_inf_obj_lower: 0,
            capacity_threshold: 0.0,
            is_propagated: false,
            objective_lower_contributions: Vec::new(),
            contribution_partition_sets: Vec::new(),
            propagation_cons_buffer: Vec::new(),
            partition_clique_data: Vec::new(),
        }
    }
}

impl ObjectivePropagation {
    fn new(dom: &HighsDomain) -> Self {
        let mut s = ObjectivePropagation { active: true, ..Default::default() };
        let of = &dom.model.objective_function;
        let cost = &dom.model.col_cost_;
        let obj_nonzeros = of.get_objective_nonzeros();
        let partition_starts = of.get_clique_partition_starts();
        let num_partitions = of.get_num_clique_partitions();

        if num_partitions != 0 {
            s.partition_clique_data.resize(num_partitions as usize, PartitionCliqueData::default());
        }

        s.is_propagated = false;
        s.capacity_threshold = kHighsInf;
        s.objective_lower = HighsCDouble::from(0.0);
        s.num_inf_obj_lower = 0;
        s.objective_lower_contributions
            .resize(partition_starts[num_partitions as usize] as usize, ObjectiveContribution::default());
        s.contribution_partition_sets.resize(num_partitions as usize, (-1, -1));

        for i in 0..num_partitions {
            let iu = i as usize;
            s.partition_clique_data[iu].rhs = 1;
            for j in partition_starts[iu]..partition_starts[iu + 1] {
                let ju = j as usize;
                let col = obj_nonzeros[ju];
                let cst = cost[col as usize];
                s.objective_lower_contributions[ju].col = col;
                s.objective_lower_contributions[ju].partition = i;
                if cst > 0.0 {
                    s.objective_lower += cst;
                    s.objective_lower_contributions[ju].contribution = cst;
                    s.partition_clique_data[iu].rhs -= 1;
                    if dom.col_lower_[col as usize] == 0.0 {
                        ObjectiveContributionTree::new(&mut s, i).link_by_key(j);
                    }
                } else {
                    s.objective_lower_contributions[ju].contribution = -cst;
                    if dom.col_upper_[col as usize] == 1.0 {
                        ObjectiveContributionTree::new(&mut s, i).link_by_key(j);
                    }
                }
            }
            let worst_pos = ObjectiveContributionTree::new(&mut s, i).first();
            if worst_pos != -1 {
                s.objective_lower -= s.objective_lower_contributions[worst_pos as usize].contribution;
            }
        }

        // add contribution of remaining objective nonzeros
        for i in partition_starts[num_partitions as usize] as usize..obj_nonzeros.len() {
            let col = obj_nonzeros[i];
            let cu = col as usize;
            let cst = cost[cu];
            if cst > 0.0 {
                if dom.col_lower_[cu] == -kHighsInf {
                    s.num_inf_obj_lower += 1;
                } else {
                    s.objective_lower += HighsCDouble::from(dom.col_lower_[cu]) * cst;
                }
            } else if dom.col_upper_[cu] == kHighsInf {
                s.num_inf_obj_lower += 1;
            } else {
                s.objective_lower += HighsCDouble::from(dom.col_upper_[cu]) * cst;
            }
        }

        s.recompute_capacity_threshold(dom);
        s
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    fn should_be_propagated(&self, dom: &HighsDomain, upper_limit: f64) -> bool {
        if self.is_propagated {
            return false;
        }
        if self.num_inf_obj_lower > 1 {
            return false;
        }
        if dom.infeasible_ {
            return false;
        }
        if upper_limit == kHighsInf {
            return false;
        }
        if upper_limit - self.objective_lower > self.capacity_threshold {
            return false;
        }
        true
    }

    /// Return the proof coefficients and RHS at the requested stack position.
    fn get_propagation_constraint(&self, dom: &HighsDomain, upper_limit: f64, domchgStackSize: HighsInt, domchgCol: HighsInt) -> (Vec<f64>, f64) {
        let of = &dom.model.objective_function;
        let num_partitions = of.get_num_clique_partitions();
        let inds: &[HighsInt] = of.get_objective_nonzeros();
        let mut vals = of.get_objective_values_packed().clone();
        let cost = &dom.model.col_cost_;
        let partition_starts = of.get_clique_partition_starts();

        let mut tmp_rhs = HighsCDouble::from(upper_limit);
        for i in 0..num_partitions as usize {
            let start = partition_starts[i] as usize;
            let end = partition_starts[i + 1] as usize;
            let mut largest = 0.0;
            for j in start..end {
                let c = inds[j];
                let mut pos: HighsInt = 0;
                // skip the column we might want to explain a bound change for and
                // take the second largest column instead.
                if c == domchgCol {
                    continue;
                }
                if cost[c as usize] > 0.0 {
                    let lb = dom.get_col_lower_pos(c, domchgStackSize, &mut pos);
                    if lb < 1.0 {
                        largest = dmax(largest, cost[c as usize]);
                    }
                } else {
                    let ub = dom.get_col_upper_pos(c, domchgStackSize, &mut pos);
                    if ub > 0.0 {
                        largest = dmax(largest, -cost[c as usize]);
                    }
                }
            }

            tmp_rhs += HighsCDouble::from(largest) * (self.partition_clique_data[i].rhs as f64);
            for v in &mut vals[start..end] {
                *v -= largest.copysign(*v);
            }
        }

        (vals, f64::from(tmp_rhs))
    }

    fn recompute_capacity_threshold(&mut self, dom: &HighsDomain) {
        let of = &dom.model.objective_function;
        let partition_starts = of.get_clique_partition_starts();
        let num_partitions = of.get_num_clique_partitions();

        self.capacity_threshold = -dom.feastol();
        for i in 0..num_partitions {
            let tree = ObjectiveContributionTree::new(self, i);
            let worst_pos = tree.first();
            if worst_pos == -1 {
                continue;
            }
            let olc = &tree.op.objective_lower_contributions;
            if dom.is_fixed(olc[worst_pos as usize].col) {
                continue;
            }
            let mut contribution = olc[worst_pos as usize].contribution;
            let best_pos = tree.last();
            if best_pos != worst_pos {
                contribution -= olc[best_pos as usize].contribution;
            }
            self.capacity_threshold = dmax(self.capacity_threshold, contribution * (1.0 - dom.feastol()));
        }

        let obj_nonzeros = of.get_objective_nonzeros();
        for i in partition_starts[num_partitions as usize] as usize..obj_nonzeros.len() {
            let col = obj_nonzeros[i];
            let cu = col as usize;
            self.capacity_threshold = dmax(
                self.capacity_threshold,
                dom.model.col_cost_[cu].abs() * bound_range(dom.col_upper_[cu], dom.col_lower_[cu], dom.feastol(), dom.variable_type(col)),
            );
        }
    }

}

impl HighsDomain {
    /// Marks the domain infeasible by the objective.
    fn set_objective_infeasible(&mut self) {
        self.infeasible_ = true;
        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
        self.infeasible_reason = Reason::objective();
    }

    /// `updateActivityLbChange` (`lower`) and `updateActivityUbChange`. Written
    /// for a column of positive cost and its lower bound; for an upper bound the
    /// signs mirror: the cost is negative, the infinite bound is +inf, and in a
    /// clique partition the bound relaxes to 1 and tightens to 0.
    fn update_objective_activity(&mut self, upper_limit: f64, col: HighsInt, oldbound: f64, newbound: f64, lower: bool) {
        let dom = self;
        let cu = col as usize;
        let cst = dom.model.col_cost_[cu];
        // a lower bound counts for a positive cost, an upper bound for a negative
        if if lower { cst <= 0.0 } else { cst >= 0.0 } {
            if cst != 0.0 && (if lower { newbound < oldbound } else { newbound > oldbound }) {
                let range = if lower {
                    -cst * bound_range(dom.col_upper_[cu], newbound, dom.feastol(), dom.variable_type(col))
                } else {
                    cst * bound_range(newbound, dom.col_lower_[cu], dom.feastol(), dom.variable_type(col))
                };
                dom.obj_prop_.capacity_threshold = dmax(dom.obj_prop_.capacity_threshold, range);
                dom.obj_prop_.is_propagated = false;
            }
            return;
        }

        let feastol = dom.feastol();
        let vartype = dom.variable_type(col);
        let partition_pos = dom.model.objective_function.get_col_clique_partition(col);
        let s = &mut dom.obj_prop_;
        s.is_propagated = false;
        let inf = if lower { -kHighsInf } else { kHighsInf };

        if partition_pos == -1 {
            if oldbound == inf {
                s.num_inf_obj_lower -= 1;
            } else {
                s.objective_lower -= HighsCDouble::from(oldbound) * cst;
            }
            if newbound == inf {
                s.num_inf_obj_lower += 1;
            } else {
                s.objective_lower += HighsCDouble::from(newbound) * cst;
            }

            if if lower { newbound < oldbound } else { newbound > oldbound } {
                let range = bound_range(dom.col_upper_[cu], dom.col_lower_[cu], feastol, vartype);
                s.capacity_threshold = dmax(s.capacity_threshold, if lower { cst * range } else { -cst * range });
            } else if s.num_inf_obj_lower == 0 && s.objective_lower > upper_limit {
                dom.set_objective_infeasible();
                dom.update_objective_activity(upper_limit, col, newbound, oldbound, lower);
            }
        } else {
            let ppu = partition_pos as usize;
            let relaxed = if lower { 0.0 } else { 1.0 };
            if newbound == relaxed {
                // binary bound of variable in clique partition is relaxed
                let partition = s.objective_lower_contributions[ppu].partition;
                let mut tree = ObjectiveContributionTree::new(s, partition);
                let curr_first = tree.first();

                tree.link_by_key(partition_pos);
                let first = tree.first();

                let mut old_contribution = 0.0;
                if curr_first != -1 {
                    old_contribution = s.objective_lower_contributions[curr_first as usize].contribution;
                }

                let pos_contribution = s.objective_lower_contributions[ppu].contribution;
                if partition_pos == first && pos_contribution != old_contribution {
                    s.objective_lower += old_contribution;
                    s.objective_lower -= pos_contribution;

                    // update the capacity threshold with the difference of the new
                    // highest contribution position to the lowest contribution as
                    // the column with the lowest contribution can be fixed to its
                    // bound that yields the highest objective value.
                    let best_pos = ObjectiveContributionTree::new(s, partition).last();
                    let mut delta = pos_contribution;
                    if best_pos != partition_pos {
                        delta -= s.objective_lower_contributions[best_pos as usize].contribution;
                    }
                    s.capacity_threshold = dmax(delta * (1.0 - feastol), s.capacity_threshold);
                } else {
                    // the new linked column could be the one with the new lowest
                    // contribution so update the capacity threshold to ensure
                    // propagation runs when it can be fixed to the bound that
                    // yields the highest objective value
                    s.capacity_threshold = dmax((old_contribution - pos_contribution) * (1.0 - feastol), s.capacity_threshold);
                }
            } else {
                // binary bound of variable in clique partition is tightened
                let partition = s.objective_lower_contributions[ppu].partition;
                let mut tree = ObjectiveContributionTree::new(s, partition);
                let was_first = tree.first() == partition_pos;
                tree.unlink(partition_pos);

                if was_first {
                    let new_worst = tree.first();
                    s.objective_lower += s.objective_lower_contributions[ppu].contribution;
                    if new_worst != -1 {
                        s.objective_lower -= s.objective_lower_contributions[new_worst as usize].contribution;
                    }
                }

                if s.num_inf_obj_lower == 0 && s.objective_lower > upper_limit {
                    dom.set_objective_infeasible();
                    dom.update_objective_activity(upper_limit, col, newbound, oldbound, lower);
                }
            }
        }
    }

    fn propagate_objective(&mut self, ctx: Propagation<'_>) {
        let dom = self;
        let s = &dom.obj_prop_;
        let upper_limit = ctx.state.upper_limit;
        if !s.should_be_propagated(dom, upper_limit) {
            return;
        }
        let of = &dom.model.objective_function;

        if s.num_inf_obj_lower == 0 && s.objective_lower > upper_limit {
            dom.set_objective_infeasible();
            return;
        }

        let obj_nonzeros = of.get_objective_nonzeros();

        let mut capacity = upper_limit - s.objective_lower;
        if s.num_inf_obj_lower == 1 {
            // Scan non-binary columns for infinite bound contribution until the
            // one column that contributes with an infinite bound is found which is
            // the only column that can be propagated
            for i in of.get_num_binaries_in_objective() as usize..obj_nonzeros.len() {
                let col = obj_nonzeros[i];
                let cu = col as usize;
                let cst = dom.model.col_cost_[cu];
                if (cst > 0.0 && dom.col_lower_[cu] != -kHighsInf) || (cst < 0.0 && dom.col_upper_[cu] != kHighsInf) {
                    continue;
                }
                dom.check_change_bound(
                    ctx,
                    if cst > 0.0 { HighsBoundType::kUpper } else { HighsBoundType::kLower },
                    col,
                    capacity / cst,
                    Reason::objective(),
                );
                break;
            }
        } else {
            let num_partitions = of.get_num_clique_partitions();
            let start = of.get_clique_partition_starts()[num_partitions as usize] as usize;
            let end = obj_nonzeros.len();
            loop {
                let mut num_bound_changes: HighsInt = 0;
                for i in 0..num_partitions {
                    let tree = ObjectiveContributionTree::new(&mut dom.obj_prop_, i);
                    let worst = tree.first();
                    if worst == -1 {
                        continue;
                    }

                    let second_worst = tree.successor(worst);
                    let s = &dom.obj_prop_;
                    let mut contribution = s.objective_lower_contributions[worst as usize].contribution;
                    if second_worst != -1 {
                        contribution -= s.objective_lower_contributions[second_worst as usize].contribution;
                    }

                    // the upper limit already uses a tolerance, so we can do a hard
                    // cutoff
                    if contribution > f64::from(capacity) {
                        let col = s.objective_lower_contributions[worst as usize].col;
                        let cu = col as usize;
                        if dom.model.col_cost_[cu] > 0.0 {
                            if dom.col_upper_[cu] > 0.0 {
                                num_bound_changes += 1;
                                dom.change_bound_col(ctx, HighsBoundType::kUpper, col, 0.0, Reason::objective());
                                if dom.infeasible_ {
                                    break;
                                }
                            }
                        } else if dom.col_lower_[cu] < 1.0 {
                            num_bound_changes += 1;
                            dom.change_bound_col(ctx, HighsBoundType::kLower, col, 1.0, Reason::objective());
                            if dom.infeasible_ {
                                break;
                            }
                        }
                    } else if second_worst != -1 {
                        // it might be that we can the column with the lowest
                        // possible contribution to its bound value that yields the
                        // highest objective contribution.
                        loop {
                            // A bound change may unlink several columns in this partition.
                            let tree = ObjectiveContributionTree::new(&mut dom.obj_prop_, i);
                            let best = tree.last();
                            let first = tree.first();
                            if best == first {
                                break;
                            }
                            // difference to the column with the highest
                            // contribution is the objective increase when fixing
                            // the column to its bound with the lowest objective
                            // contribution. Due to the clique information that
                            // means the current column with the highest
                            // contribution will contribute with its worst bound.
                            let olc = &dom.obj_prop_.objective_lower_contributions;
                            if olc[first as usize].contribution - olc[best as usize].contribution > f64::from(capacity) {
                                let col = olc[best as usize].col;
                                if dom.model.col_cost_[col as usize] > 0.0 {
                                    debug_assert!(dom.col_lower_[col as usize] < 1.0);
                                    num_bound_changes += 1;
                                    dom.change_bound_col(ctx, HighsBoundType::kLower, col, 1.0, Reason::objective());
                                    if dom.infeasible_ {
                                        break;
                                    }
                                } else {
                                    debug_assert!(dom.col_upper_[col as usize] > 0.0);
                                    num_bound_changes += 1;
                                    dom.change_bound_col(ctx, HighsBoundType::kUpper, col, 0.0, Reason::objective());
                                    if dom.infeasible_ {
                                        break;
                                    }
                                }
                            } else {
                                break;
                            }

                        }

                        if dom.infeasible_ {
                            break;
                        }
                    }
                }

                if dom.infeasible_ {
                    break;
                }

                for i in start..end {
                    let col = dom.model.objective_function.get_objective_nonzeros()[i];
                    let cu = col as usize;
                    let cst = dom.model.col_cost_[cu];
                    if cst > 0.0 {
                        let bound = (capacity + HighsCDouble::from(dom.col_lower_[cu]) * cst) / cst;
                        if dom.check_change_bound(ctx, HighsBoundType::kUpper, col, bound, Reason::objective()) {
                            num_bound_changes += 1;
                        }
                    } else {
                        let bound = (capacity + HighsCDouble::from(dom.col_upper_[cu]) * cst) / cst;
                        if dom.check_change_bound(ctx, HighsBoundType::kLower, col, bound, Reason::objective()) {
                            num_bound_changes += 1;
                        }
                    }
                    if dom.infeasible_ {
                        break;
                    }
                }
                if dom.infeasible_ {
                    break;
                }

                if num_bound_changes == 0 {
                    break;
                }
                capacity = upper_limit - dom.obj_prop_.objective_lower;
            }
        }

        let mut s = std::mem::take(&mut dom.obj_prop_);
        s.recompute_capacity_threshold(dom);
        s.is_propagated = true;
        dom.obj_prop_ = s;
    }
}

/// A clique edit can trigger propagation. Borrow the rest of the inputs for
/// the edit and reborrow the table only while applying the implied bounds.
#[derive(Clone, Copy)]
pub struct ImplicationState<'a> {
    pub(super) bounds: &'a [HighsHashTree<HighsInt, Implication>],
    pub(super) upper_limit: f64,
    pub(super) parallel: bool,
}

impl<'a> ImplicationState<'a> {
    pub fn with_cliques(self, cliques: &'a HighsCliqueTable) -> Propagation<'a> {
        Propagation { cliques, state: self }
    }
}

#[derive(Clone, Copy)]
pub struct Propagation<'a> {
    cliques: &'a HighsCliqueTable,
    pub(super) state: ImplicationState<'a>,
}

#[derive(Clone, Copy)]
pub struct ConflictInputs<'a> {
    pub(super) propagation: Propagation<'a>,
    pub(super) nodequeue: &'a HighsNodeQueue,
    pub(super) num_integral: usize,
}

/// The immutable part of a reduced model. A restart or a presolve reduction
/// replaces the snapshot; all search domains for that model share it.
struct DomainModel {
    a_matrix_: HighsSparseMatrix,
    col_cost_: Vec<f64>,
    col_lower_: Vec<f64>,
    col_upper_: Vec<f64>,
    row_lower_: Vec<f64>,
    row_upper_: Vec<f64>,
    /// `HighsMipSolverData::rowSideMagnitude` and `rowCoefError`
    row_side_magnitude: Vec<f64>,
    row_coef_error: Vec<f64>,
    has_rounded_integer_: bool,
    integrality_: Vec<HighsVarType>,
    submip: bool,
    feastol: f64,
    epsilon: f64,
    ar_start_: Vec<HighsInt>,
    ar_index_: Vec<HighsInt>,
    ar_value_: Vec<f64>,
    objective_function: HighsObjectiveFunction,
}

impl DomainModel {
    fn new(ms: &HighsMipSolver) -> Self {
        let lp = ms.model();
        Self {
            a_matrix_: lp.a_matrix_.clone(),
            col_cost_: lp.col_cost_.clone(),
            col_lower_: lp.col_lower_.clone(),
            col_upper_: lp.col_upper_.clone(),
            row_lower_: lp.row_lower_.clone(),
            row_upper_: lp.row_upper_.clone(),
            row_side_magnitude: Vec::new(),
            row_coef_error: Vec::new(),
            has_rounded_integer_: lp.has_rounded_integer_,
            integrality_: lp.integrality_.clone(),
            submip: ms.submip,
            feastol: ms.options().mip_feasibility_tolerance,
            epsilon: ms.options().small_matrix_value,
            ar_start_: Vec::new(),
            ar_index_: Vec::new(),
            ar_value_: Vec::new(),
            objective_function: HighsObjectiveFunction::default(),
        }
    }

    fn get_row(&self, row: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.ar_start_[row as usize] as usize;
        let end = self.ar_start_[row as usize + 1] as usize;
        (&self.ar_index_[start..end], &self.ar_value_[start..end])
    }

    /// The error that presolve can have left in a model row
    fn row_error(&self, row: HighsInt) -> RowError {
        RowError { side: kHighsTiny * self.row_side_magnitude[row as usize], coef: self.row_coef_error[row as usize] }
    }

    /// the rounding error in the difference between a side of a row and its least
    /// or greatest activity
    fn row_rounding_error(&self, row: HighsInt, min_activity: bool, col_lower: &[f64], col_upper: &[f64]) -> f64 {
        let (inds, vals) = self.get_row(row);
        let mut sum = 0.0;
        for (&col, &val) in inds.iter().zip(vals) {
            sum += (val * if (val > 0.0) == min_activity { col_lower[col as usize] } else { col_upper[col as usize] }).abs();
        }
        let error = self.row_error(row);
        (kRowRoundingError + error.coef) * sum + error.side
    }
}

/// `HighsDomain`.
pub struct HighsDomain {
    model: Arc<DomainModel>,
    global: bool,
    pub changedcolsflags_: Vec<u8>,
    pub changedcols_: Vec<HighsInt>,

    /// Bound changes that propagate has found but not yet applied. Keeps its
    /// memory between calls, and is not copied with the domain.
    prop_changed_bounds_: Vec<(HighsDomainChange, Reason)>,
    /// What `scan_row` finds. Not copied either.
    large_entries_: Vec<HighsInt>,

    pub domchgstack_: Vec<HighsDomainChange>,
    pub domchgreason_: Vec<Reason>,
    pub prevboundval_: Vec<(f64, HighsInt)>,

    pub activitymin_: Vec<HighsCDouble>,
    pub activitymax_: Vec<HighsCDouble>,
    pub activitymininf_: Vec<HighsInt>,
    pub activitymaxinf_: Vec<HighsInt>,
    pub capacity_threshold_: Vec<f64>,
    global_activities_: GlobalActivities,
    pub propagateflags_: Vec<u8>,
    pub propagateinds_: Vec<HighsInt>,
    pub obj_prop_: ObjectivePropagation,

    pub cutpoolpropagation: Vec<CutpoolPropagation>,
    pub conflict_pool_propagation: Vec<ConflictPoolPropagation>,
    pub dual_fix_probing_propagation: DualFixProbingPropagation,

    pub infeasible_: bool,
    pub infeasible_reason: Reason,
    pub infeasible_pos: HighsInt,
    implication_depth_: HighsInt,
    pending_implications_: Vec<HighsInt>,

    pub col_lower_pos_: Vec<HighsInt>,
    pub col_upper_pos_: Vec<HighsInt>,
    pub branch_pos_: Vec<HighsInt>,
    /// How often a bound got looser, see [`LastScan`]
    num_relaxed_: i64,
    pub redundant_rows_: HighsHashTable<HighsInt>,
    pub record_redundant_rows_: bool,
    pub dual_fix_probing_active_: bool,
    propagate_loose_rows_: bool,

    pub col_lower_: Vec<f64>,
    pub col_upper_: Vec<f64>,
}

impl HighsDomain {
    /// `HighsDomain(HighsMipSolver& mipsolver)`.
    pub fn new(m: &HighsMipSolver) -> Box<Self> {
        let ncol = m.num_col() as usize;
        Box::new(HighsDomain {
            model: Arc::new(DomainModel::new(m)),
            global: true,
            changedcolsflags_: vec![0; ncol],
            changedcols_: Vec::with_capacity(ncol),
            prop_changed_bounds_: Vec::new(),
            large_entries_: Vec::new(),
            domchgstack_: Vec::new(),
            domchgreason_: Vec::new(),
            prevboundval_: Vec::new(),
            activitymin_: Vec::new(),
            activitymax_: Vec::new(),
            activitymininf_: Vec::new(),
            activitymaxinf_: Vec::new(),
            capacity_threshold_: Vec::new(),
            global_activities_: GlobalActivities::default(),
            propagateflags_: Vec::new(),
            propagateinds_: Vec::new(),
            obj_prop_: ObjectivePropagation::default(),
            cutpoolpropagation: Vec::new(),
            conflict_pool_propagation: Vec::new(),
            dual_fix_probing_propagation: DualFixProbingPropagation::default(),
            infeasible_: false,
            infeasible_reason: Reason::unspecified(),
            // uninitialised in the C++ until markInfeasible
            infeasible_pos: 0,
            implication_depth_: 0,
            pending_implications_: Vec::new(),
            col_lower_pos_: vec![-1; ncol],
            col_upper_pos_: vec![-1; ncol],
            branch_pos_: Vec::new(),
            num_relaxed_: 0,
            redundant_rows_: HighsHashTable::new(),
            record_redundant_rows_: false,
            dual_fix_probing_active_: false,
            propagate_loose_rows_: false,
            col_lower_: m.model().col_lower_.clone(),
            col_upper_: m.model().col_upper_.clone(),
        })
    }

    /// The C++ copy constructor: a copy with its own pool registrations. As in the C++, the
    /// dual-fix probing state, the redundant rows and their flags are not
    /// copied but start empty.
    pub fn clone_boxed(other: &HighsDomain, locked: Option<(&HighsCutPool, &HighsConflictPool)>) -> Box<HighsDomain> {
        Self::copy_boxed(other, locked, false)
    }

    /// A new domain that is a copy of `other` apart from its pools, see
    /// [`Self::copy_apart`].
    pub fn clone_apart(other: &HighsDomain) -> Box<HighsDomain> {
        Self::copy_boxed(other, None, true)
    }

    fn copy_boxed(other: &HighsDomain, locked: Option<(&HighsCutPool, &HighsConflictPool)>, apart: bool) -> Box<HighsDomain> {
        let mut d = Box::new(HighsDomain {
            model: other.model.clone(),
            global: false,
            changedcolsflags_: other.changedcolsflags_.clone(),
            changedcols_: other.changedcols_.clone(),
            prop_changed_bounds_: Vec::new(),
            large_entries_: Vec::new(),
            domchgstack_: other.domchgstack_.clone(),
            domchgreason_: other.domchgreason_.clone(),
            prevboundval_: other.prevboundval_.clone(),
            activitymin_: other.activitymin_.clone(),
            activitymax_: other.activitymax_.clone(),
            activitymininf_: other.activitymininf_.clone(),
            activitymaxinf_: other.activitymaxinf_.clone(),
            capacity_threshold_: other.capacity_threshold_.clone(),
            global_activities_: GlobalActivities::default(),
            propagateflags_: other.propagateflags_.clone(),
            propagateinds_: other.propagateinds_.clone(),
            obj_prop_: other.obj_prop_.clone(),
            cutpoolpropagation: Vec::new(),
            conflict_pool_propagation: Vec::new(),
            dual_fix_probing_propagation: DualFixProbingPropagation::default(),
            infeasible_: other.infeasible_,
            infeasible_reason: other.infeasible_reason,
            infeasible_pos: other.infeasible_pos,
            implication_depth_: 0,
            pending_implications_: Vec::new(),
            col_lower_pos_: other.col_lower_pos_.clone(),
            col_upper_pos_: other.col_upper_pos_.clone(),
            branch_pos_: other.branch_pos_.clone(),
            num_relaxed_: other.num_relaxed_,
            redundant_rows_: HighsHashTable::new(),
            record_redundant_rows_: false,
            dual_fix_probing_active_: false,
            propagate_loose_rows_: false,
            col_lower_: other.col_lower_.clone(),
            col_upper_: other.col_upper_.clone(),
        });
        d.copy_propagations_from(other, locked, apart);
        d
    }

    /// `operator=`. As in the C++, `infeasible_pos`, the redundant rows and the
    /// dual-fix probing state stay; probing ends.
    pub fn assign_from(&mut self, other: &HighsDomain, locked: Option<(&HighsCutPool, &HighsConflictPool)>) {
        self.assign(other, locked, false);
    }

    /// `copyApart`: makes this domain a copy that no pool knows of, for another
    /// thread. It reads the pools when it propagates, but resets no age there, and it
    /// isn't told of what they add or delete later.
    ///
    /// A copy apart owns all of its state. With the pools it shares only their rows,
    /// behind the `Arc<RwLock<..>>` that every domain reads them by, and its inbox is
    /// on no pool's list, so it can move to another thread and be dropped there. As in
    /// the C++, what it reads repeats only if the pools do not change meanwhile.
    pub fn copy_apart(&mut self, other: &HighsDomain) {
        self.assign(other, None, true);
    }

    fn assign(&mut self, other: &HighsDomain, locked: Option<(&HighsCutPool, &HighsConflictPool)>, apart: bool) {
        if std::ptr::eq(self, other) {
            return;
        }
        self.changedcolsflags_.clone_from(&other.changedcolsflags_);
        self.changedcols_.clone_from(&other.changedcols_);
        self.domchgstack_.clone_from(&other.domchgstack_);
        self.domchgreason_.clone_from(&other.domchgreason_);
        self.prevboundval_.clone_from(&other.prevboundval_);
        self.activitymin_.clone_from(&other.activitymin_);
        self.activitymax_.clone_from(&other.activitymax_);
        self.activitymininf_.clone_from(&other.activitymininf_);
        self.activitymaxinf_.clone_from(&other.activitymaxinf_);
        self.capacity_threshold_.clone_from(&other.capacity_threshold_);
        self.global_activities_ = GlobalActivities::default();
        self.propagateflags_.clone_from(&other.propagateflags_);
        self.propagateinds_.clone_from(&other.propagateinds_);
        self.obj_prop_.clone_from(&other.obj_prop_);
        self.model.clone_from(&other.model);
        self.infeasible_ = other.infeasible_;
        self.infeasible_reason = other.infeasible_reason;
        self.col_lower_pos_.clone_from(&other.col_lower_pos_);
        self.col_upper_pos_.clone_from(&other.col_upper_pos_);
        self.branch_pos_.clone_from(&other.branch_pos_);
        self.num_relaxed_ = other.num_relaxed_;
        self.col_lower_.clone_from(&other.col_lower_);
        self.col_upper_.clone_from(&other.col_upper_);
        self.copy_propagations_from(other, locked, apart);
        self.dual_fix_probing_active_ = false;
        self.dual_fix_probing_propagation.end_probing();
    }

    /// The bounds in two slices that have one length also for the compiler, so that a column is checked once for both
    #[inline(always)]
    fn bounds(&self) -> (&[f64], &[f64]) {
        let num_col = self.col_lower_.len();
        (&self.col_lower_[..num_col], &self.col_upper_[..num_col])
    }

    pub fn compute_min_activity(
        &self,
        start: HighsInt,
        end: HighsInt,
        ARindex: &[HighsInt],
        ARvalue: &[f64],
        ninfmin: &mut HighsInt,
        activitymin: &mut HighsCDouble,
    ) {
        *activitymin = HighsCDouble::from(0.0);
        *ninfmin = 0;
        if self.infeasible_ {
            for j in start..end {
                let col = ARindex[j as usize];
                let val = ARvalue[j as usize];
                debug_assert!((col as usize) < self.col_lower_.len());
                let mut tmp: HighsInt = 0;
                let lb = self.get_col_lower_pos(col, self.infeasible_pos - 1, &mut tmp);
                let ub = self.get_col_upper_pos(col, self.infeasible_pos - 1, &mut tmp);
                let contributionmin = activity_contribution_min(val, lb, ub);
                if contributionmin == -kHighsInf {
                    *ninfmin += 1;
                } else {
                    *activitymin += contributionmin;
                }
            }
        } else {
            let entries = start as usize..end as usize;
            let (lower, upper) = self.bounds();
            for (&col, &val) in ARindex[entries.clone()].iter().zip(&ARvalue[entries]) {
                let contributionmin = activity_contribution_min(val, lower[col as usize], upper[col as usize]);
                if contributionmin == -kHighsInf {
                    *ninfmin += 1;
                } else {
                    *activitymin += contributionmin;
                }
            }
        }
        activitymin.renormalize();
    }

    pub fn compute_max_activity(
        &self,
        start: HighsInt,
        end: HighsInt,
        ARindex: &[HighsInt],
        ARvalue: &[f64],
        ninfmax: &mut HighsInt,
        activitymax: &mut HighsCDouble,
    ) {
        *activitymax = HighsCDouble::from(0.0);
        *ninfmax = 0;
        if self.infeasible_ {
            for j in start..end {
                let col = ARindex[j as usize];
                let val = ARvalue[j as usize];
                debug_assert!((col as usize) < self.col_lower_.len());
                let mut tmp: HighsInt = 0;
                let lb = self.get_col_lower_pos(col, self.infeasible_pos - 1, &mut tmp);
                let ub = self.get_col_upper_pos(col, self.infeasible_pos - 1, &mut tmp);
                let contribution = activity_contribution_max(val, lb, ub);
                if contribution == kHighsInf {
                    *ninfmax += 1;
                } else {
                    *activitymax += contribution;
                }
            }
        } else {
            let entries = start as usize..end as usize;
            let (lower, upper) = self.bounds();
            for (&col, &val) in ARindex[entries.clone()].iter().zip(&ARvalue[entries]) {
                let contribution = activity_contribution_max(val, lower[col as usize], upper[col as usize]);
                if contribution == kHighsInf {
                    *ninfmax += 1;
                } else {
                    *activitymax += contribution;
                }
            }
        }
        activitymax.renormalize();
    }

    pub fn adjusted_ub(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        let c = col as usize;
        let bound;
        if self.variable_type(col) != HighsVarType::kContinuous {
            bound = f64::from((boundVal + self.feastol()).floor());
            *accept = bound < self.col_upper_[c] && self.col_upper_[c] - bound > 1000.0 * self.feastol() * bound.abs();
        } else {
            // take the lower bound for a value just below it. taking it for a value
            // above it would cut off feasible points, and a row with a large
            // coefficient can need them
            if boundVal >= self.col_lower_[c] - self.epsilon() && boundVal <= self.col_lower_[c] {
                bound = self.col_lower_[c];
            } else {
                bound = f64::from(boundVal);
            }
            if self.col_upper_[c] == kHighsInf {
                *accept = true;
            } else if bound + 1000.0 * self.feastol() < self.col_upper_[c] {
                let mut relative_improve = self.col_upper_[c] - bound;
                if self.col_lower_[c] != -kHighsInf {
                    relative_improve /= self.col_upper_[c] - self.col_lower_[c];
                } else {
                    relative_improve /= dmax(self.col_upper_[c].abs(), bound.abs());
                }
                *accept = relative_improve >= 0.3;
            } else {
                *accept = false;
            }
        }
        bound
    }

    pub fn adjusted_lb(&self, col: HighsInt, boundVal: HighsCDouble, accept: &mut bool) -> f64 {
        let c = col as usize;
        let bound;
        if self.variable_type(col) != HighsVarType::kContinuous {
            bound = f64::from((boundVal - self.feastol()).ceil());
            *accept = bound > self.col_lower_[c] && bound - self.col_lower_[c] > 1000.0 * self.feastol() * bound.abs();
        } else {
            // as in adjusted_ub
            if boundVal <= self.col_upper_[c] + self.epsilon() && boundVal >= self.col_upper_[c] {
                bound = self.col_upper_[c];
            } else {
                bound = f64::from(boundVal);
            }
            if self.col_lower_[c] == -kHighsInf {
                *accept = true;
            } else if bound - 1000.0 * self.feastol() > self.col_lower_[c] {
                let mut relative_improve = bound - self.col_lower_[c];
                if self.col_upper_[c] != kHighsInf {
                    relative_improve /= self.col_upper_[c] - self.col_lower_[c];
                } else {
                    relative_improve /= dmax(self.col_lower_[c].abs(), bound.abs());
                }
                *accept = relative_improve >= 0.3;
            } else {
                *accept = false;
            }
        }
        bound
    }

    /// What a term of a row adds to its rounding error, in units of
    /// `kRowRoundingError`. This is the size of the term, or a quarter of it if both
    /// numbers are integers. An integer can be the double nearest to a number that
    /// was none, and that error is at most half a machine epsilon. `exact_bound` says
    /// that the bound has no error, as for an integer column
    fn term_error(val: f64, bound: f64, exact_bound: bool) -> f64 {
        let size = (val * bound).abs();
        if exact_bound && is_integer(val) && is_integer(bound) { 0.25 * size } else { size }
    }

    /// The bound that gives the least or the greatest activity of a term
    fn activity_bound(&self, col: HighsInt, val: f64, min_activity: bool) -> f64 {
        if (val > 0.0) == min_activity { self.col_lower_[col as usize] } else { self.col_upper_[col as usize] }
    }

    /// For the terms that give the least or the greatest activity of a row
    fn term_errors(&self, inds: &[HighsInt], vals: &[f64], min_activity: bool) -> TermErrors {
        let mut terms = TermErrors::default();
        for (i, (&col, &val)) in inds.iter().zip(vals).enumerate() {
            terms.add(i as HighsInt, self.activity_term_error(col, val, min_activity));
            terms.num_fractional += !self.is_integer_term(col, val, min_activity) as HighsInt;
        }
        terms
    }

    fn is_integer_term(&self, col: HighsInt, val: f64, min_activity: bool) -> bool {
        is_integer(val) && is_integer(self.activity_bound(col, val, min_activity))
    }

    fn activity_term_error(&self, col: HighsInt, val: f64, min_activity: bool) -> f64 {
        Self::term_error(val, self.activity_bound(col, val, min_activity), self.variable_type(col) != HighsVarType::kContinuous)
    }

    /// The error that presolve can have left in a model row
    fn row_error(&self, row: HighsInt) -> RowError {
        self.model.row_error(row)
    }

    /// How far to widen the bound of a column that a row gives, because of rounding
    /// errors. Zero if they do not matter. `terms` is the sum of `term_error` over the
    /// other columns. The side of the row and the bound itself count too. `row_error`
    /// is what the row has on top of that from presolve. The side of a cut has room
    /// for its error already. `integer_terms` says that the other terms are products
    /// of integers, whose tiny errors do not matter
    #[allow(clippy::too_many_arguments)]
    fn bound_error(
        &self,
        col: HighsInt,
        side: f64,
        row_error: &RowError,
        mut terms: f64,
        val: f64,
        bound: f64,
        is_conflict_cut: bool,
        integer_terms: bool,
    ) -> f64 {
        terms += Self::term_error(val, bound, true);
        let mut error = kRowRoundingError * (terms + Self::term_error(1.0, side, true)) + row_error.coef * terms + row_error.side;
        // the slack of a conflict cut already covers some of the error
        if is_conflict_cut {
            error -= self.conflict_cut_slack(col, val);
        }
        error /= val.abs();
        // the bound of an integer column is rounded with feastol, which covers a
        // smaller error. widen the bound of a continuous column by any error: other
        // rows can derive further bounds from it, and each can multiply the error.
        // only an error that is hardly more than that of storing the bound is left
        // out, so that rows of small integers give exact bounds. the terms of
        // continuous columns count in full, and that covers what was left out here
        let mut negligible = if self.variable_type(col) != HighsVarType::kContinuous {
            self.feastol()
        } else {
            1.5 * kHighsMacheps * bound.abs()
        };
        // if all numbers are integers, the only error is that one of them may have
        // been rounded when the file was read. if none was, such a bound is exact.
        // otherwise s + k >= 4 with s <= 3 gives k a bound just below 1, and
        // k <= 1e6 u then lets the integer column u stay at feastol
        if integer_terms
            && !self.model.has_rounded_integer_
            && row_error.coef == 0.0
            && row_error.side == 0.0
            && is_integer(val)
            && is_integer(side)
            && is_integer(bound)
        {
            negligible = dmax(negligible, 1e-12);
        }
        if error <= negligible { 0.0 } else { error }
    }

    /// whether no value of an integer column changes the activity of a row by more
    /// than feastol
    fn within_row_tolerance(&self, col: HighsInt, val: f64) -> bool {
        // the row says nothing about a column if no value of the column changes its
        // activity by more than the tolerance. take the range of a fixed column as 1:
        // with a larger coefficient, its bounds can show that the row misses its side
        // by the tolerance
        self.variable_type(col) != HighsVarType::kContinuous
            && val.abs() * dmax(1.0, self.col_upper_[col as usize] - self.col_lower_[col as usize]) <= self.feastol()
    }

    /// How much more than its right-hand side a conflict cut must allow for a column
    /// with this coefficient. The cut is scaled up when it is built, by up to 1024,
    /// and a feasible point can miss it by a scaled rounding error. The bound of an
    /// integer column taken from it is rounded with feastol in the units of the
    /// column, which is less than feastol in the units of the cut if the coefficient
    /// is below 1. Other cuts get no slack: scaled down, they would admit points that
    /// miss the rows they come from. The bound of a continuous column is not rounded
    /// and stays as it is.
    fn conflict_cut_slack(&self, col: HighsInt, val: f64) -> f64 {
        if self.variable_type(col) == HighsVarType::kContinuous {
            return 0.0;
        }
        self.feastol() * dmax(0.0, 1.0 - val.abs())
    }

    /// What the propagation of a row allowed beyond its side for this column, in the
    /// units of the row. Conflict analysis must allow the same.
    #[allow(clippy::too_many_arguments)]
    fn explanation_slack(&self, col: HighsInt, side: f64, row_error: &RowError, terms: f64, val: f64, bound: f64, is_conflict_cut: bool) -> f64 {
        (if is_conflict_cut { self.conflict_cut_slack(col, val) } else { 0.0 })
            + self.bound_error(col, side, row_error, terms, val, bound, is_conflict_cut, false) * val.abs()
    }

    /// Propagate as if each side of a row was looser by feastol. Presolve removes a
    /// row that no point violates by more than that. If a clique, an implication or a
    /// variable bound follows from trying a value, it outlives the row, so it must not
    /// depend on such a violation
    pub fn set_propagate_loose_rows(&mut self, val: bool) {
        self.propagate_loose_rows_ = val;
    }

    /// How far the bound of a column moves if the row that implies it is looser by
    /// feastol. `val` is the coefficient of the column, and `change` is how much
    /// tighter the bound is than the one before. The bound of an integer column is
    /// rounded, so any shift can matter. That of a continuous column is exact, and so
    /// is a variable bound that follows. A small shift would only spoil it, so there is
    /// none unless it takes away a thousandth of what the row implies
    pub fn loose_row_shift(is_integral: bool, change: f64, val: f64, feastol: f64) -> f64 {
        if !is_integral && val.abs() * change >= 1000.0 * feastol {
            return 0.0;
        }
        feastol / val.abs()
    }

    /// Gets the whole row, and looks for new bounds of the columns at the given
    /// positions of it. The others have to fit in the room of the row, but their
    /// terms count for the rounding error of a new bound
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_row_upper(
        &self,
        Rindex: &[HighsInt],
        Rvalue: &[f64],
        entries: &[HighsInt],
        Rupper: f64,
        minactivity: &HighsCDouble,
        ninfmin: HighsInt,
        reason: Reason,
        boundchgs: &mut Vec<(HighsDomainChange, Reason)>,
        is_conflict_cut: bool,
        row_error: &RowError,
    ) {
        debug_assert!(f64::from(*minactivity).is_finite());
        if ninfmin > 1 {
            return;
        }
        let mut terms = TermErrors::default();
        let mut error_of_bound = |i: usize, bound_val: HighsCDouble| {
            if terms.pos == -1 {
                terms = self.term_errors(Rindex, Rvalue, true);
            }
            let others = terms.without(i as HighsInt, self.activity_term_error(Rindex[i], Rvalue[i], true));
            let integer_terms = terms.num_fractional == !self.is_integer_term(Rindex[i], Rvalue[i], true) as HighsInt;
            self.bound_error(Rindex[i], Rupper, row_error, others, Rvalue[i], f64::from(bound_val), is_conflict_cut, integer_terms)
        };
        // because of a rounding error, a row can miss its side although each column
        // is at the bound that suits the row best. the bounds that follow from the
        // row cross these bounds by the miss divided by the coefficient. that can be
        // more than feastol, and the node would be infeasible. so if the miss is no
        // more than 1e-8, fix the columns at these bounds
        let fix_columns = ninfmin == 0 && *minactivity > Rupper && *minactivity - Rupper <= 1e-8;
        let room = room_in_row(Rupper - *minactivity);
        for &i in entries {
            let i = i as usize;
            let (index, val) = (Rindex[i], Rvalue[i]);
            let col = index as usize;
            if fits_in_row(val, self.col_lower_[col], self.col_upper_[col], room) {
                continue;
            }

            let actcontribution = activity_contribution_min(val, self.col_lower_[col], self.col_upper_[col]);
            let resact = if ninfmin == 1 {
                if actcontribution != -kHighsInf {
                    continue;
                }
                *minactivity
            } else {
                *minactivity - actcontribution
            };

            let mut bound_val = if fix_columns { actcontribution } else { Rupper - resact };
            if is_conflict_cut {
                bound_val += self.conflict_cut_slack(index, val);
            }
            bound_val /= val;
            let is_upper = val > 0.0;
            if self.propagate_loose_rows_ {
                let change = if is_upper { self.col_upper_[col] - f64::from(bound_val) } else { f64::from(bound_val) - self.col_lower_[col] };
                let is_integral = self.variable_type(index) != HighsVarType::kContinuous;
                let shift = Self::loose_row_shift(is_integral, change, val, self.feastol());
                bound_val += if is_upper { shift } else { -shift };
            }
            // skips a bound that is too large, and one that is undefined because
            // activities passed the largest double
            if !is_usable_bound(bound_val, self.feastol()) {
                continue;
            }

            let mut accept = false;
            if is_upper {
                let mut bound = self.adjusted_ub(index, bound_val, &mut accept);
                accept = accept && !self.within_row_tolerance(index, val);
                if accept {
                    let error = error_of_bound(i, bound_val);
                    if error > 0.0 {
                        bound = self.adjusted_ub(index, bound_val + error, &mut accept);
                    }
                }
                if accept {
                    boundchgs.push((HighsDomainChange::new(bound, index, HighsBoundType::kUpper), reason));
                }
            } else {
                let mut bound = self.adjusted_lb(index, bound_val, &mut accept);
                accept = accept && !self.within_row_tolerance(index, val);
                if accept {
                    let error = error_of_bound(i, bound_val);
                    if error > 0.0 {
                        bound = self.adjusted_lb(index, bound_val - error, &mut accept);
                    }
                }
                if accept {
                    boundchgs.push((HighsDomainChange::new(bound, index, HighsBoundType::kLower), reason));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propagate_row_lower(
        &self,
        Rindex: &[HighsInt],
        Rvalue: &[f64],
        entries: &[HighsInt],
        Rlower: f64,
        maxactivity: &HighsCDouble,
        ninfmax: HighsInt,
        reason: Reason,
        boundchgs: &mut Vec<(HighsDomainChange, Reason)>,
        row_error: &RowError,
    ) {
        debug_assert!(f64::from(*maxactivity).is_finite());
        if ninfmax > 1 {
            return;
        }
        let mut terms = TermErrors::default();
        let mut error_of_bound = |i: usize, bound_val: HighsCDouble| {
            if terms.pos == -1 {
                terms = self.term_errors(Rindex, Rvalue, false);
            }
            let others = terms.without(i as HighsInt, self.activity_term_error(Rindex[i], Rvalue[i], false));
            let integer_terms = terms.num_fractional == !self.is_integer_term(Rindex[i], Rvalue[i], false) as HighsInt;
            self.bound_error(Rindex[i], Rlower, row_error, others, Rvalue[i], f64::from(bound_val), false, integer_terms)
        };
        // as in propagate_row_upper
        let fix_columns = ninfmax == 0 && *maxactivity < Rlower && Rlower - *maxactivity <= 1e-8;
        let room = room_in_row(*maxactivity - Rlower);
        for &i in entries {
            let i = i as usize;
            let (index, val) = (Rindex[i], Rvalue[i]);
            let col = index as usize;
            if fits_in_row(val, self.col_lower_[col], self.col_upper_[col], room) {
                continue;
            }

            let actcontribution = activity_contribution_max(val, self.col_lower_[col], self.col_upper_[col]);
            let resact = if ninfmax == 1 {
                if actcontribution != kHighsInf {
                    continue;
                }
                *maxactivity
            } else {
                *maxactivity - actcontribution
            };

            let mut bound_val = if fix_columns { actcontribution } else { Rlower - resact };
            bound_val /= val;
            let is_upper = val < 0.0;
            if self.propagate_loose_rows_ {
                let change = if is_upper { self.col_upper_[col] - f64::from(bound_val) } else { f64::from(bound_val) - self.col_lower_[col] };
                let is_integral = self.variable_type(index) != HighsVarType::kContinuous;
                let shift = Self::loose_row_shift(is_integral, change, val, self.feastol());
                bound_val += if is_upper { shift } else { -shift };
            }
            // skips a bound that is too large, and one that is undefined because
            // activities passed the largest double
            if !is_usable_bound(bound_val, self.feastol()) {
                continue;
            }

            let mut accept = false;
            if is_upper {
                let mut bound = self.adjusted_ub(index, bound_val, &mut accept);
                accept = accept && !self.within_row_tolerance(index, val);
                if accept {
                    let error = error_of_bound(i, bound_val);
                    if error > 0.0 {
                        bound = self.adjusted_ub(index, bound_val + error, &mut accept);
                    }
                }
                if accept {
                    boundchgs.push((HighsDomainChange::new(bound, index, HighsBoundType::kUpper), reason));
                }
            } else {
                let mut bound = self.adjusted_lb(index, bound_val, &mut accept);
                accept = accept && !self.within_row_tolerance(index, val);
                if accept {
                    let error = error_of_bound(i, bound_val);
                    if error > 0.0 {
                        bound = self.adjusted_lb(index, bound_val - error, &mut accept);
                    }
                }
                if accept {
                    boundchgs.push((HighsDomainChange::new(bound, index, HighsBoundType::kLower), reason));
                }
            }
        }
    }

    pub fn get_changed_cols(&self) -> &Vec<HighsInt> {
        &self.changedcols_
    }

    pub fn add_cutpool(&mut self, cutpool: &mut HighsCutPool) {
        self.cutpoolpropagation.push(CutpoolPropagation {
            rows: cutpool.rows.clone(),
            events: cutpool.propagation_domains.subscribe(true),
            activity: Mutex::default(),
            apart: false,
        });
    }

    pub fn add_conflict_pool(&mut self, pool: &mut HighsConflictPool) {
        self.conflict_pool_propagation.push(ConflictPoolPropagation::new(self.col_lower_.len(), pool));
    }

    // Use the bounds and stack positions at notification time,
    // before either can change. An index can be deleted and reused in one batch.
    fn flush_pool_events(&self) {
        for prop in &self.cutpoolpropagation {
            if let Some(mut events) = prop.events.inbox.take() {
                let mut activity = prop.activity.lock().unwrap();
                for event in events.drain(..) {
                    match event {
                        CutEvent::Added { cut, propagate, indices, values, rhs } => {
                            activity.cut_added(self, cut, propagate, &indices, &values, rhs);
                        }
                        CutEvent::Deleted { cut, propagation_only } => activity.cut_deleted(self, cut, propagation_only),
                    }
                }
            }
        }
        for prop in &self.conflict_pool_propagation {
            if let Some(mut events) = prop.events.inbox.take() {
                let mut watches = prop.watches.lock().unwrap();
                for event in events.drain(..) {
                    match event {
                        ConflictEvent::Added(index, entries) => watches.conflict_added(self, index, &entries),
                        ConflictEvent::Deleted(index) => watches.conflict_deleted(index),
                    }
                }
            }
        }
    }

    /// `clearChangedCols()`.
    pub fn clear_changed_cols(&mut self) {
        for &i in self.changedcols_.iter() {
            self.changedcolsflags_[i as usize] = 0;
        }
        self.changedcols_.clear();
    }

    pub fn remove_continuous_changed_cols(&mut self) {
        for &i in self.changedcols_.iter() {
            self.changedcolsflags_[i as usize] = (self.variable_type(i) != HighsVarType::kContinuous) as u8;
        }
        let flags = &self.changedcolsflags_;
        self.changedcols_.retain(|&i| flags[i as usize] != 0);
    }

    /// `clearChangedCols(size_t start)`.
    pub fn clear_changed_cols_from(&mut self, start: usize) {
        for i in start..self.changedcols_.len() {
            let c = self.changedcols_[i] as usize;
            self.changedcolsflags_[c] = 0;
        }
        self.changedcols_.truncate(start);
    }

    pub fn is_changed_col(&self, col: HighsInt) -> bool {
        self.changedcolsflags_[col as usize] != 0
    }

    pub fn mark_propagate(&mut self, row: HighsInt) {
        let r = row as usize;
        if self.propagateflags_[r] == 0 {
            let m = &self.model;
            let proplower = !self.is_row_lower_redundant(row)
                && (self.activitymaxinf_[r] == 1 || self.activitymax_[r] - m.row_lower_[row as usize] <= self.capacity_threshold_[r]);
            let propupper = !self.is_row_upper_redundant(row)
                && (self.activitymininf_[r] == 1 || m.row_upper_[row as usize] - self.activitymin_[r] <= self.capacity_threshold_[r]);
            if proplower || propupper {
                self.propagateinds_.push(row);
                self.propagateflags_[r] = 1;
            }
        }
    }

    pub fn is_active(&self, domchg: &HighsDomainChange) -> bool {
        if domchg.boundtype == HighsBoundType::kLower {
            domchg.boundval <= self.col_lower_[domchg.column as usize]
        } else {
            domchg.boundval >= self.col_upper_[domchg.column as usize]
        }
    }

    pub fn mark_propagate_cut(&mut self, reason: Reason) {
        match reason.type_ {
            Reason::kUnknown
            | Reason::kCliqueTable
            | Reason::kBranching
            | Reason::kModelRowLower
            | Reason::kModelRowUpper
            | Reason::kConflictingBounds
            | Reason::kObjective => {}
            t => {
                let ncut = self.cutpoolpropagation.len() as HighsInt;
                debug_assert!(t >= 0 && t < ncut + self.conflict_pool_propagation.len() as HighsInt);
                self.flush_pool_events();
                if t < ncut {
                    let prop = &mut self.cutpoolpropagation[t as usize];
                    let rhs = prop.rows.read().unwrap().rhs[reason.index as usize];
                    prop.activity.get_mut().unwrap().mark_propagate_cut(reason.index, rhs);
                } else {
                    self.conflict_pool_propagation[(t - ncut) as usize].watches.get_mut().unwrap().mark_propagate_conflict(reason.index);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn setup_propagation(&mut self, ms: &HighsMipSolver, starts: &[HighsInt], indices: &[HighsInt], values: &[f64], side_magnitude: &[f64], coef_error: &[f64], objective: Option<&HighsObjectiveFunction>) {
        let mut model = DomainModel::new(ms);
        model.row_side_magnitude = side_magnitude.to_vec();
        model.row_coef_error = coef_error.to_vec();
        model.ar_start_ = starts.to_vec();
        model.ar_index_ = indices.to_vec();
        model.ar_value_ = values.to_vec();
        if let Some(of) = objective {
            model.objective_function = of.clone();
        }
        self.model = Arc::new(model);
        if objective.is_some() {
            self.obj_prop_ = ObjectivePropagation::new(self);
        }
        let nrow = self.model.row_lower_.len();
        self.activitymin_.resize(nrow, HighsCDouble::default());
        self.activitymininf_.resize(nrow, 0);
        self.activitymax_.resize(nrow, HighsCDouble::default());
        self.activitymaxinf_.resize(nrow, 0);
        self.capacity_threshold_.resize(nrow, 0.0);
        self.propagateflags_.resize(nrow, 0);
        self.propagateinds_.reserve(nrow);

        self.global_activities_ = GlobalActivities {
            exact: self.model.a_matrix_.value_.iter().all(|&val| val.abs() <= (1 << 20) as f64 && val == val.quick_floor()),
            ..Default::default()
        };

        for i in 0..nrow {
            let md = &self.model;
            let start = md.ar_start_[i];
            let end = md.ar_start_[i + 1];
            let (mut ninf, mut act) = (0, HighsCDouble::default());
            self.compute_min_activity(start, end, &md.ar_index_, &md.ar_value_, &mut ninf, &mut act);
            let min = (ninf, act);
            self.compute_max_activity(start, end, &md.ar_index_, &md.ar_value_, &mut ninf, &mut act);
            (self.activitymininf_[i], self.activitymin_[i]) = min;
            self.activitymaxinf_[i] = ninf;
            self.activitymax_[i] = act;

            self.recompute_capacity_threshold(i as HighsInt);

            let row = i as HighsInt;
            if (self.activitymininf_[i] <= 1 && self.model.row_upper_[row as usize] != kHighsInf)
                || (self.activitymaxinf_[i] <= 1 && self.model.row_lower_[row as usize] != -kHighsInf)
            {
                self.mark_propagate(row);
            }
        }
    }

    /// `markInfeasible(Reason reason = Reason::unspecified())`.
    pub fn mark_infeasible(&mut self, reason: Reason) {
        self.flush_pool_events();
        self.infeasible_ = true;
        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
        self.infeasible_reason = reason;
    }

    pub fn infeasible(&self) -> bool {
        self.infeasible_
    }

    pub fn change_bound(&mut self, ctx: Propagation<'_>, mut boundchg: HighsDomainChange, reason: Reason) {
        self.flush_pool_events();
        debug_assert!(boundchg.column >= 0);
        debug_assert!((boundchg.column as usize) < self.col_upper_.len());
        let c = boundchg.column as usize;

        let prev_pos;
        if boundchg.boundtype == HighsBoundType::kLower {
            if self.variable_type(boundchg.column) != HighsVarType::kContinuous {
                boundchg.boundval = (boundchg.boundval - self.feastol()).quick_ceil();
            }
            if boundchg.boundval <= self.col_lower_[c] {
                if reason.type_ != Reason::kBranching {
                    return;
                }
                boundchg.boundval = self.col_lower_[c];
            }
            if boundchg.boundval > self.col_upper_[c] {
                if boundchg.boundval - self.col_upper_[c] > self.feastol() {
                    HighsDebugSol.node_pruned(self, kHighsInf);
                    if !self.infeasible_ {
                        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
                        self.infeasible_ = true;
                        self.infeasible_reason = Reason::conflicting_bounds(self.domchgstack_.len() as HighsInt);
                    }
                } else {
                    boundchg.boundval = self.col_upper_[c];
                    if boundchg.boundval == self.col_lower_[c] {
                        return;
                    }
                }
            }
            prev_pos = self.col_lower_pos_[c];
            self.col_lower_pos_[c] = self.domchgstack_.len() as HighsInt;
        } else {
            if self.variable_type(boundchg.column) != HighsVarType::kContinuous {
                boundchg.boundval = (boundchg.boundval + self.feastol()).quick_floor();
            }
            if boundchg.boundval >= self.col_upper_[c] {
                if reason.type_ != Reason::kBranching {
                    return;
                }
                boundchg.boundval = self.col_upper_[c];
            }
            if boundchg.boundval < self.col_lower_[c] {
                if self.col_lower_[c] - boundchg.boundval > self.feastol() {
                    HighsDebugSol.node_pruned(self, kHighsInf);
                    if !self.infeasible_ {
                        self.infeasible_pos = self.domchgstack_.len() as HighsInt;
                        self.infeasible_ = true;
                        self.infeasible_reason = Reason::conflicting_bounds(self.domchgstack_.len() as HighsInt);
                    }
                } else {
                    boundchg.boundval = self.col_lower_[c];
                    if boundchg.boundval == self.col_upper_[c] {
                        return;
                    }
                }
            }
            prev_pos = self.col_upper_pos_[c];
            self.col_upper_pos_[c] = self.domchgstack_.len() as HighsInt;
        }

        HighsDebugSol.bound_change_added(self, &boundchg, reason.type_ == Reason::kBranching);

        if reason.type_ == Reason::kBranching {
            self.branch_pos_.push(self.domchgstack_.len() as HighsInt);
        }

        debug_assert!(prev_pos < self.domchgstack_.len() as HighsInt);

        let binary = self.is_binary(boundchg.column);

        let oldbound = self.do_change_bound(ctx.state.upper_limit, &boundchg);

        self.prevboundval_.push((oldbound, prev_pos));
        self.domchgstack_.push(boundchg);
        self.domchgreason_.push(reason);

        if !binary || self.infeasible_ || !self.is_fixed(boundchg.column) {
            return;
        }
        // Limit how deep the recursion can go
        const K_MAX_IMPLICATION_DEPTH: HighsInt = 256;
        if self.implication_depth_ == K_MAX_IMPLICATION_DEPTH {
            self.pending_implications_.push(boundchg.column);
            return;
        }
        self.implication_depth_ += 1;
        let at_max_recursive_depth = self.implication_depth_ == K_MAX_IMPLICATION_DEPTH;
        let mut implication_col = boundchg.column;
        loop {
            let ic = implication_col as usize;
            ctx.cliques.add_implications(ctx.state, self, implication_col, (self.col_lower_[ic] > 0.5) as HighsInt);
            if !self.infeasible_ {
                ctx.apply_implications(self, implication_col, (self.col_lower_[ic] > 0.5) as HighsInt);
            }
            if !at_max_recursive_depth || self.infeasible_ {
                break;
            }
            let Some(next) = self.pending_implications_.pop() else { break };
            implication_col = next;
        }
        if at_max_recursive_depth {
            self.pending_implications_.clear();
        }
        self.implication_depth_ -= 1;
    }

    /// `changeBound(boundtype, col, boundval, reason)`.
    pub fn change_bound_col(&mut self, ctx: Propagation<'_>, boundtype: HighsBoundType, col: HighsInt, boundval: f64, reason: Reason) {
        self.change_bound(ctx, HighsDomainChange::new(boundval, col, boundtype), reason);
    }

    pub fn check_change_bound(&mut self, ctx: Propagation<'_>, boundtype: HighsBoundType, col: HighsInt, boundval: HighsCDouble, reason: Reason) -> bool {
        if !is_usable_bound(boundval, self.feastol()) {
            return false;
        }
        let mut accept = false;
        let bound = if boundtype == HighsBoundType::kLower {
            self.adjusted_lb(col, boundval, &mut accept)
        } else {
            self.adjusted_ub(col, boundval, &mut accept)
        };
        if !accept {
            return false;
        }
        self.change_bound_col(ctx, boundtype, col, bound, reason);
        true
    }

    /// `fixCol(col, val, Reason reason = Reason::unspecified())`.
    pub fn fix_col(&mut self, ctx: Propagation<'_>, col: HighsInt, val: f64, reason: Reason) {
        let c = col as usize;
        if self.col_lower_[c] < val {
            self.change_bound(ctx, HighsDomainChange::new(val, col, HighsBoundType::kLower), reason);
            if !self.infeasible_ {
                self.propagate(ctx);
            }
        }

        if !self.infeasible_ && self.col_upper_[c] > val {
            self.change_bound(ctx, HighsDomainChange::new(val, col, HighsBoundType::kUpper), reason);
        }
    }

    pub fn backtrack_to_global(&mut self, upper_limit: f64) {
        self.flush_pool_events();
        self.global_activities_.valid = false;
        let mut k = self.domchgstack_.len() as HighsInt - 1;
        let old_infeasible = self.infeasible_;
        let old_reason = self.infeasible_reason;

        if self.infeasible_ && self.infeasible_pos == self.domchgstack_.len() as HighsInt {
            self.infeasible_ = false;
            self.infeasible_reason = Reason::unspecified();
        }

        while k >= 0 {
            let ku = k as usize;
            let (prevbound, prevpos) = self.prevboundval_[ku];
            debug_assert!(prevpos < k);
            let ch = self.domchgstack_[ku];
            HighsDebugSol.bound_change_removed(self, &ch);

            if ch.boundtype == HighsBoundType::kLower {
                debug_assert!(self.col_lower_pos_[ch.column as usize] == k);
                self.col_lower_pos_[ch.column as usize] = prevpos;
            } else {
                debug_assert!(self.col_upper_pos_[ch.column as usize] == k);
                self.col_upper_pos_[ch.column as usize] = prevpos;
            }

            if prevbound != ch.boundval {
                // change back to global bound
                self.do_change_bound(upper_limit, &HighsDomainChange::new(prevbound, ch.column, ch.boundtype));
            }

            if self.infeasible_ && self.infeasible_pos == k {
                self.infeasible_ = false;
                self.infeasible_reason = Reason::unspecified();
            }

            k -= 1;
        }

        if old_infeasible {
            self.mark_propagate_cut(old_reason);
            self.infeasible_reason = Reason::unspecified();
            self.infeasible_ = false;
        }

        let numreason = self.domchgreason_.len() as HighsInt;
        for i in (k + 1)..numreason {
            let r = self.domchgreason_[i as usize];
            self.mark_propagate_cut(r);
        }

        self.domchgstack_.clear();
        self.prevboundval_.clear();
        self.domchgreason_.clear();
        self.branch_pos_.clear();
    }

    /// Whether the last branching is the only one, all changes since then fix binary
    /// columns, and undoing them row by row takes longer than copying the activities
    fn is_large_probe(&self) -> bool {
        if !self.global_activities_.exact || self.branch_pos_.len() != 1 || self.infeasible_ || self.record_redundant_rows_ {
            return false;
        }
        let a_start = &self.model.a_matrix_.start_;
        let mut num_entries: i64 = 0;
        for i in self.branch_pos_[0] as usize..self.domchgstack_.len() {
            let HighsDomainChange { boundval, column, .. } = self.domchgstack_[i];
            if !is_flip(self.prevboundval_[i].0, boundval) || !self.is_fixed(column) {
                return false;
            }
            num_entries += (a_start[column as usize + 1] - a_start[column as usize]) as i64;
        }
        2 * num_entries > self.num_model_rows() as i64
    }

    /// All activities have to be integers that a double holds with room for the
    /// coefficients. Then fixing binary columns and undoing it gives the same bits
    fn store_global_activities(&mut self) {
        let is_exact = |activity: &HighsCDouble| {
            let val = f64::from(*activity);
            val.abs() <= 1e15 && val == val.quick_floor() && activity.hi.to_bits() == val.to_bits() && activity.lo.to_bits() == 0
        };
        let global = &mut self.global_activities_;
        global.min.clone_from(&self.activitymin_);
        global.max.clone_from(&self.activitymax_);
        global.valid = global.min.iter().all(is_exact) && global.max.iter().all(is_exact);
    }

    /// Before the bounds are undone. A capacity threshold is at least what each
    /// column that isn't fixed adds to it. Only in a row where it was worked out
    /// during the probe do the columns that the probe fixed have to be added again
    fn restore_global_activities(&mut self) {
        let first = self.branch_pos_[0];
        let tol = self.feastol();
        for &row in &self.global_activities_.threshold_rows {
            let threshold = &mut self.capacity_threshold_[row as usize];
            let (inds, vals) = self.model.get_row(row);
            for (&col, &val) in inds.iter().zip(vals) {
                let c = col as usize;
                if self.col_lower_pos_[c] < first && self.col_upper_pos_[c] < first {
                    continue;
                }
                *threshold = dmax3(*threshold, val.abs() * bound_range(1.0, 0.0, tol, self.model.integrality_[c]), tol);
            }
        }
        self.activitymin_.copy_from_slice(&self.global_activities_.min);
        self.activitymax_.copy_from_slice(&self.global_activities_.max);
    }

    pub fn backtrack(&mut self, upper_limit: f64) -> HighsDomainChange {
        self.flush_pool_events();
        let mut k = self.domchgstack_.len() as HighsInt - 1;
        let old_infeasible = self.infeasible_;
        let old_reason = self.infeasible_reason;

        if self.infeasible_ && self.infeasible_pos == self.domchgstack_.len() as HighsInt {
            self.infeasible_ = false;
            self.infeasible_reason = Reason::unspecified();
        }

        let large_probe = self.is_large_probe();
        self.global_activities_.restored = large_probe && self.global_activities_.valid;
        if self.global_activities_.restored {
            self.restore_global_activities();
        }

        while k >= 0 {
            let ku = k as usize;
            let (prevbound, prevpos) = self.prevboundval_[ku];
            debug_assert!(prevpos < k);
            let ch = self.domchgstack_[ku];
            HighsDebugSol.bound_change_removed(self, &ch);

            if ch.boundtype == HighsBoundType::kLower {
                debug_assert!(self.col_lower_pos_[ch.column as usize] == k);
                self.col_lower_pos_[ch.column as usize] = prevpos;
            } else {
                debug_assert!(self.col_upper_pos_[ch.column as usize] == k);
                self.col_upper_pos_[ch.column as usize] = prevpos;
            }

            // change back to global bound
            self.do_change_bound(upper_limit, &HighsDomainChange::new(prevbound, ch.column, ch.boundtype));

            if self.infeasible_ && self.infeasible_pos == k {
                self.infeasible_ = false;
                self.infeasible_reason = Reason::unspecified();
            }

            if self.domchgreason_[ku].type_ == Reason::kBranching {
                self.branch_pos_.pop();
                break;
            }

            k -= 1;
        }

        self.global_activities_.restored = false;
        if self.branch_pos_.is_empty() {
            self.global_activities_.threshold_rows.clear();
        }
        if large_probe && !self.global_activities_.valid {
            self.store_global_activities();
        }

        if old_infeasible {
            self.mark_propagate_cut(old_reason);
            self.infeasible_reason = Reason::unspecified();
            self.infeasible_ = false;
        }

        let numreason = self.domchgreason_.len() as HighsInt;
        for i in (k + 1)..numreason {
            let r = self.domchgreason_[i as usize];
            self.mark_propagate_cut(r);
        }

        if k < 0 {
            self.domchgstack_.clear();
            self.prevboundval_.clear();
            self.domchgreason_.clear();
            self.branch_pos_.clear();
            return HighsDomainChange::new(0.0, -1, HighsBoundType::kLower);
        }

        let ku = k as usize;
        let backtrackboundchg = self.domchgstack_[ku];
        self.domchgstack_.truncate(ku);
        self.domchgreason_.truncate(ku);
        self.prevboundval_.truncate(ku);

        backtrackboundchg
    }

    pub fn get_branching_positions(&self) -> &Vec<HighsInt> {
        &self.branch_pos_
    }

    pub fn get_previous_bounds(&self) -> &Vec<(f64, HighsInt)> {
        &self.prevboundval_
    }

    /// Walk the prevboundval_ chain until we find a position where the bound
    /// value is strictly past the target (in the given direction).
    pub fn walk_bound_chain(&self, pos: &mut HighsInt, target: f64, direction: HighsInt) -> bool {
        let dir = direction as f64;
        while *pos != -1 && dir * self.prevboundval_[*pos as usize].0 >= dir * target {
            *pos = self.prevboundval_[*pos as usize].1;
        }
        *pos != -1
    }

    pub fn get_domain_change_stack(&self) -> &Vec<HighsDomainChange> {
        &self.domchgstack_
    }

    pub fn get_domain_change_reason(&self) -> &Vec<Reason> {
        &self.domchgreason_
    }

    pub fn get_objective_lower_bound(&self) -> f64 {
        if self.obj_prop_.is_active() && self.obj_prop_.num_inf_obj_lower == 0 {
            return f64::from(self.obj_prop_.objective_lower);
        }
        -kHighsInf
    }

    /// `getCutoffConstraint(vals, inds, len, rhs)`: returns (vals, inds, rhs).
    pub fn get_cutoff_constraint(&mut self, upper_limit: f64) -> (&[f64], &[HighsInt], f64) {
        let n = self.domchgstack_.len() as HighsInt;
        let (vals, rhs) = self.obj_prop_.get_propagation_constraint(self, upper_limit, n, -1);
        self.obj_prop_.propagation_cons_buffer = vals;
        (&self.obj_prop_.propagation_cons_buffer, self.model.objective_function.get_objective_nonzeros(), rhs)
    }

    pub fn get_num_domain_changes(&self) -> HighsInt {
        self.domchgstack_.len() as HighsInt
    }

    pub fn col_bounds_are_global(&self, col: HighsInt) -> bool {
        self.col_lower_pos_[col as usize] == -1 && self.col_upper_pos_[col as usize] == -1
    }

    pub fn get_branch_depth(&self) -> HighsInt {
        self.branch_pos_.len() as HighsInt
    }

    pub fn get_reduced_domain_change_stack(&self, branchingPositions: &mut Vec<HighsInt>) -> Vec<HighsDomainChange> {
        let mut reducedstack: Vec<HighsDomainChange> = Vec::new();
        if self.domchgstack_.is_empty() {
            return reducedstack;
        }
        let add_change_to_reduced_stack = |i: HighsInt, reducedstack: &mut Vec<HighsDomainChange>, branchingPositions: &mut Vec<HighsInt>| {
            let iu = i as usize;
            if self.domchgreason_[iu].type_ == Reason::kBranching {
                branchingPositions.push(reducedstack.len() as HighsInt);
            } else {
                let mut k = i;
                while self.prevboundval_[k as usize].1 != -1 {
                    k = self.prevboundval_[k as usize].1;
                    if self.domchgreason_[k as usize].type_ == Reason::kBranching {
                        branchingPositions.push(reducedstack.len() as HighsInt);
                        break;
                    }
                }
            }
            reducedstack.push(self.domchgstack_[iu]);
        };
        // Collect tightest bound on each column in stack order
        let stackSize = self.domchgstack_.len() as HighsInt;
        let numCols = self.col_lower_.len() as HighsInt;
        let mut logNumCols: HighsInt = 0;
        let mut v = numCols - 1;
        while v > 0 {
            logNumCols += 1;
            v >>= 1;
        }
        if (stackSize - 1) / numCols <= logNumCols {
            // Stack smaller than n * (1 + ceil(log2(n)))
            reducedstack.reserve(stackSize as usize);
            branchingPositions.reserve(self.branch_pos_.len());
            for i in 0..stackSize {
                let d = &self.domchgstack_[i as usize];
                // keep only the tightest bound change for each variable
                if (d.boundtype == HighsBoundType::kLower && self.col_lower_pos_[d.column as usize] != i)
                    || (d.boundtype == HighsBoundType::kUpper && self.col_upper_pos_[d.column as usize] != i)
                {
                    continue;
                }
                add_change_to_reduced_stack(i, &mut reducedstack, branchingPositions);
            }
        } else {
            // Stack is large. Avoid iterating over entire stack to hedge
            // against worst-case performance
            let mut positions: Vec<HighsInt> = Vec::with_capacity(2 * numCols as usize);
            for col in 0..numCols as usize {
                if self.col_lower_pos_[col] != -1 {
                    positions.push(self.col_lower_pos_[col]);
                }
                if self.col_upper_pos_[col] != -1 {
                    positions.push(self.col_upper_pos_[col]);
                }
            }
            // pdqsort of distinct integers: any correct sort gives this order
            positions.sort_unstable();
            reducedstack.reserve(positions.len());
            branchingPositions.reserve(positions.len().min(self.branch_pos_.len()));
            for &i in positions.iter() {
                add_change_to_reduced_stack(i, &mut reducedstack, branchingPositions);
            }
        }

        reducedstack.shrink_to_fit();
        reducedstack
    }

    /// `setDomainChangeStack(domchgstack)`.
    pub fn set_domain_change_stack(&mut self, ctx: Propagation<'_>, domchgstack: &[HighsDomainChange]) {
        self.flush_pool_events();
        self.infeasible_ = false;
        HighsDebugSol.reset_domain(self);

        self.reset_stack_positions();
        for k in 0..domchgstack.len() {
            let ch = domchgstack[k];
            let c = ch.column as usize;
            if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                continue;
            }
            if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                continue;
            }
            self.change_bound(ctx, ch, Reason::unspecified());
            if self.infeasible_ {
                break;
            }
        }
    }

    /// `setDomainChangeStack(domchgstack, branchingPositions)`.
    pub fn set_domain_change_stack_with_branching(&mut self, ctx: Propagation<'_>, detect_symmetries: bool, domchgstack: &[HighsDomainChange], branchingPositions: &[HighsInt]) {
        self.flush_pool_events();
        self.infeasible_ = false;
        HighsDebugSol.reset_domain(self);
        let no_symmetry = !detect_symmetries;

        self.reset_stack_positions();
        let stacksize = domchgstack.len() as HighsInt;
        let mut k: HighsInt = 0;
        for &branch_pos in branchingPositions {
            while k < branch_pos {
                let ch = domchgstack[k as usize];
                let c = ch.column as usize;
                k += 1;
                if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                    continue;
                }
                if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                    continue;
                }
                self.change_bound(ctx, ch, Reason::unspecified());
                if !self.infeasible_ {
                    self.propagate(ctx);
                }
                if self.infeasible_ {
                    return;
                }
            }

            if k == stacksize {
                return;
            }

            let ch = domchgstack[k as usize];
            let c = ch.column as usize;
            // Remove redundant branching changes unless symmetry is active
            if no_symmetry {
                if ch.boundtype == HighsBoundType::kLower {
                    if ch.boundval <= self.col_lower_[c] {
                        if ch.boundval < self.col_lower_[c] {
                            continue;
                        }
                        if self.col_lower_pos_[c] != -1 {
                            continue;
                        }
                    }
                } else if ch.boundval >= self.col_upper_[c] {
                    if ch.boundval > self.col_upper_[c] {
                        continue;
                    }
                    if self.col_upper_pos_[c] != -1 {
                        continue;
                    }
                }
            }

            self.change_bound(ctx, ch, Reason::branching());
            if !self.infeasible_ {
                self.propagate(ctx);
            }
            if self.infeasible_ {
                return;
            }
        }

        while k < stacksize {
            let ch = domchgstack[k as usize];
            let c = ch.column as usize;
            k += 1;
            if ch.boundtype == HighsBoundType::kLower && ch.boundval <= self.col_lower_[c] {
                continue;
            }
            if ch.boundtype == HighsBoundType::kUpper && ch.boundval >= self.col_upper_[c] {
                continue;
            }
            HighsDebugSol.bound_change_added(self, &ch, true);
            self.change_bound(ctx, ch, Reason::unspecified());
            if !self.infeasible_ {
                self.propagate(ctx);
            }
            if self.infeasible_ {
                break;
            }
        }
    }

    pub fn propagate(&mut self, ctx: Propagation<'_>) -> bool {
        self.propagate_with_lifting(ctx, None)
    }

    pub fn get_col_lower_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        let mut lb = self.col_lower_[col as usize];
        *pos = self.col_lower_pos_[col as usize];
        while *pos > stackpos || (*pos != -1 && self.prevboundval_[*pos as usize].0 == lb) {
            lb = self.prevboundval_[*pos as usize].0;
            *pos = self.prevboundval_[*pos as usize].1;
        }
        lb
    }

    pub fn get_col_upper_pos(&self, col: HighsInt, stackpos: HighsInt, pos: &mut HighsInt) -> f64 {
        let mut ub = self.col_upper_[col as usize];
        *pos = self.col_upper_pos_[col as usize];
        while *pos > stackpos || (*pos != -1 && self.prevboundval_[*pos as usize].0 == ub) {
            ub = self.prevboundval_[*pos as usize].0;
            *pos = self.prevboundval_[*pos as usize].1;
        }
        ub
    }

    pub fn conflict_analysis(&mut self, inputs: ConflictInputs<'_>, conflictPool: &mut HighsConflictPool, globaldom: &mut HighsDomain, pseudocost: &mut HighsPseudocost) {
        if std::ptr::eq(globaldom, self) {
            return;
        }
        if globaldom.infeasible() || !self.infeasible_ {
            return;
        }
        globaldom.propagate(inputs.propagation);
        if globaldom.infeasible() {
            return;
        }
        let mut conflict_set = ConflictSet::new(inputs, self, globaldom);
        conflict_set.conflict_analysis(conflictPool, pseudocost);
    }

    pub fn conflict_analysis_proof(
        &mut self,
        inputs: ConflictInputs<'_>,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        globaldom: &mut HighsDomain,
        pseudocost: &mut HighsPseudocost,
    ) {
        if std::ptr::eq(globaldom, self) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }
        globaldom.propagate(inputs.propagation);
        if globaldom.infeasible() {
            return;
        }
        let mut conflict_set = ConflictSet::new(inputs, self, globaldom);
        conflict_set.conflict_analysis_proof(proofinds, proofvals, proofrhs, conflictPool, pseudocost);
    }

    /// If several bound changes follow from the same proof, the calls can share its
    /// activity. The one of a single call is `ProofActivity::default()`
    #[allow(clippy::too_many_arguments)]
    pub fn conflict_analyze_reconvergence(
        &mut self,
        inputs: ConflictInputs<'_>,
        domchg: &HighsDomainChange,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        globaldom: &mut HighsDomain,
        pseudocost: &mut HighsPseudocost,
        activitymin: &mut ProofActivity,
    ) {
        if std::ptr::eq(globaldom, self) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }
        globaldom.propagate(inputs.propagation);
        if globaldom.infeasible() {
            return;
        }

        let num_domchgs = globaldom.domchgstack_.len() as HighsInt;
        if activitymin.num_domchgs != num_domchgs {
            globaldom.compute_min_activity(0, proofinds.len() as HighsInt, proofinds, proofvals, &mut activitymin.num_inf, &mut activitymin.finite);
            activitymin.num_domchgs = num_domchgs;
        }
        if activitymin.num_inf != 0 {
            return;
        }

        let mut conflict_set = ConflictSet::new(inputs, self, globaldom);

        let frontier = std::mem::take(&mut conflict_set.reconvergence_frontier);
        let explained = conflict_set.explain_bound_change_leq(
            &frontier,
            &LocalDomChg { pos: self.domchgstack_.len() as HighsInt, domchg: *domchg },
            proofinds,
            proofvals,
            proofrhs,
            f64::from(activitymin.finite),
            false,
            RowError::default(),
        );
        conflict_set.reconvergence_frontier = frontier;
        if !explained {
            return;
        }

        if conflict_set.explanation_too_long() {
            return;
        }

        for ldc in &conflict_set.resolved_domain_changes {
            conflict_set.reconvergence_frontier.entry(ldc.pos).or_insert(ldc.domchg);
        }

        let mut depth = self.branch_pos_.len() as HighsInt;
        while depth > 0 {
            let branch_pos = self.branch_pos_[depth as usize - 1] as usize;
            if self.domchgstack_[branch_pos].boundval != self.prevboundval_[branch_pos].0 {
                break;
            }
            depth -= 1;
        }

        let mut frontier = std::mem::take(&mut conflict_set.reconvergence_frontier);
        conflict_set.resolve_depth(&mut frontier, depth, 0, pseudocost, 0, false);
        conflictPool.add_reconvergence_cut(self, &frontier, domchg);
    }

    pub fn tighten_coefficients_cd(&self, inds: &mut [HighsInt], vals: &mut [f64], rhs: &mut HighsCDouble) {
        let len = inds.len();
        let mut maxactivity = HighsCDouble::from(0.0);

        let vals = &mut vals[..len];
        let (lower, upper_) = self.bounds();
        for (&col, &val) in inds.iter().zip(&*vals) {
            let c = col as usize;
            if val > 0.0 {
                if upper_[c] == kHighsInf {
                    return;
                }
                maxactivity += HighsCDouble::product(upper_[c], val);
            } else {
                if lower[c] == -kHighsInf {
                    return;
                }
                maxactivity += HighsCDouble::product(lower[c], val);
            }
        }

        let maxabscoef = maxactivity - *rhs;
        if maxabscoef > self.feastol() {
            let mut upper = *rhs;
            let mut tightened: HighsInt = 0;
            let mac = f64::from(maxabscoef);
            for (&col, val) in inds.iter().zip(vals) {
                // few coefficients are too large, and the type is read only for them
                if !(val.abs() > mac) || self.variable_type(col) == HighsVarType::kContinuous {
                    continue;
                }
                let c = col as usize;
                if *val > mac {
                    let delta = *val - maxabscoef;
                    upper -= delta * upper_[c];
                    *val = mac;
                } else {
                    let delta = -*val - maxabscoef;
                    upper += delta * lower[c];
                    *val = -mac;
                }
                tightened += 1;
            }

            if tightened != 0 {
                *rhs = upper;
            }
        }
    }

    pub fn get_min_activity(&self, row: HighsInt) -> f64 {
        if self.activitymininf_[row as usize] == 0 { f64::from(self.activitymin_[row as usize]) } else { -kHighsInf }
    }

    pub fn get_max_activity(&self, row: HighsInt) -> f64 {
        if self.activitymaxinf_[row as usize] == 0 { f64::from(self.activitymax_[row as usize]) } else { kHighsInf }
    }

    // the differences between activities and row sides are computed in full
    // precision before comparing with the tolerance, since comparing a
    // HighsCDouble with a double rounds it first; this keeps the redundancy
    // and infeasibility checks consistent at the tolerance boundary
    pub fn is_row_lower_redundant(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let lower = self.model.row_lower_[row as usize];
        lower == -kHighsInf || (self.activitymininf_[r] == 0 && f64::from(lower - self.activitymin_[r]) <= self.feastol())
    }

    pub fn is_row_upper_redundant(&self, row: HighsInt) -> bool {
        let r = row as usize;
        let upper = self.model.row_upper_[row as usize];
        upper == kHighsInf || (self.activitymaxinf_[r] == 0 && f64::from(self.activitymax_[r] - upper) <= self.feastol())
    }

    pub fn get_min_cut_activity(&self, cutpool: &HighsCutPool, cut: HighsInt) -> f64 {
        self.min_cut_activity(&cutpool.rows, cut)
    }

    fn min_cut_activity(&self, rows: &Arc<RwLock<CutRows>>, cut: HighsInt) -> f64 {
        self.flush_pool_events();
        for prop in &self.cutpoolpropagation {
            if Arc::ptr_eq(&prop.rows, rows) {
                let cutpoolprop = prop.activity.lock().unwrap();
                let c = cut as usize;
                return if c < cutpoolprop.propagatecutflags_.len()
                    && (cutpoolprop.propagatecutflags_[c] & 2) == 0
                    && cutpoolprop.activitycutsinf_[c] == 0
                {
                    f64::from(cutpoolprop.activitycuts_[c])
                } else {
                    -kHighsInf
                };
            }
        }
        -kHighsInf
    }

    pub fn is_binary(&self, col: HighsInt) -> bool {
        self.variable_type(col) != HighsVarType::kContinuous && self.col_lower_[col as usize] == 0.0 && self.col_upper_[col as usize] == 1.0
    }

    pub fn is_global_binary(&self, col: HighsInt) -> bool {
        self.variable_type(col) != HighsVarType::kContinuous && self.model.col_lower_[col as usize] == 0.0 && self.model.col_upper_[col as usize] == 1.0
    }

    pub fn variable_type(&self, col: HighsInt) -> HighsVarType {
        self.model.integrality_[col as usize]
    }

    pub(super) fn row_bounds(&self, row: HighsInt) -> (f64, f64) {
        (self.model.row_lower_[row as usize], self.model.row_upper_[row as usize])
    }

    pub fn is_fixed(&self, col: HighsInt) -> bool {
        self.col_lower_[col as usize] == self.col_upper_[col as usize]
    }

    pub fn is_fixed_to_val(&self, col: HighsInt, val: HighsInt) -> bool {
        self.col_lower_[col as usize] == val as f64 && self.col_upper_[col as usize] == val as f64
    }

    pub fn is_fixing(&self, domchg: &HighsDomainChange) -> bool {
        let otherbound = if domchg.boundtype == HighsBoundType::kUpper {
            self.col_lower_[domchg.column as usize]
        } else {
            self.col_upper_[domchg.column as usize]
        };
        (domchg.boundval - otherbound).abs() <= self.epsilon()
    }

    /// The tolerance is lost in the rounding of a large bound. The flipped bound
    /// must exclude the bound all the same: otherwise a conflict that has it holds
    /// at each point where the bound does
    pub fn flip(&self, domchg: &HighsDomainChange) -> HighsDomainChange {
        let bound = domchg.boundval;
        let is_integral = self.variable_type(domchg.column) != HighsVarType::kContinuous;
        if domchg.boundtype == HighsBoundType::kLower {
            let mut flipped = bound - self.feastol();
            if is_integral {
                flipped = flipped.quick_ceil() - 1.0;
            }
            return HighsDomainChange::new(dmin(flipped, bound.next_down()), domchg.column, HighsBoundType::kUpper);
        }
        let mut flipped = bound + self.feastol();
        if is_integral {
            flipped = flipped.quick_floor() + 1.0;
        }
        HighsDomainChange::new(dmax(flipped, bound.next_up()), domchg.column, HighsBoundType::kLower)
    }

    pub fn feastol(&self) -> f64 {
        self.model.feastol
    }

    pub fn epsilon(&self) -> f64 {
        self.model.epsilon
    }

    pub fn num_model_nonzeros(&self) -> HighsInt {
        self.model.a_matrix_.num_nz()
    }

    pub(super) fn num_model_rows(&self) -> HighsInt {
        self.model.row_lower_.len() as HighsInt
    }

    pub fn in_submip(&self) -> bool {
        self.model.submip
    }

    pub fn clear_redundant_rows(&mut self) {
        self.redundant_rows_.clear();
    }

    pub fn get_redundant_rows(&self) -> &HighsHashTable<HighsInt> {
        &self.redundant_rows_
    }

    pub fn get_redundant_row_value(&self, row: HighsInt) -> f64 {
        let m = &self.model;
        if m.row_lower_[row as usize] != -kHighsInf {
            debug_assert!(m.row_upper_[row as usize] == kHighsInf);
            f64::from(self.activitymin_[row as usize] - m.row_lower_[row as usize])
        } else {
            debug_assert!(m.row_upper_[row as usize] != kHighsInf);
            f64::from(self.activitymax_[row as usize] - m.row_upper_[row as usize])
        }
    }

    pub fn set_record_redundant_rows(&mut self, val: bool) {
        self.record_redundant_rows_ = val;
    }

    pub fn is_redundant_row(&self, row: HighsInt) -> bool {
        self.is_row_lower_redundant(row) && self.is_row_upper_redundant(row)
    }

    pub fn get_dual_fix_probing_propagation(&mut self) -> &mut DualFixProbingPropagation {
        &mut self.dual_fix_probing_propagation
    }

    pub fn set_dual_fix_probing_active(&mut self, val: bool) {
        self.dual_fix_probing_active_ = val;
    }

    pub fn get_dual_fix_probing_active(&self) -> bool {
        self.dual_fix_probing_active_
    }

    // private in the C++

    /// Goes over a row or a cut once before it is propagated. Returns its capacity
    /// threshold, and puts the positions of the entries that do not fit in the
    /// room, see `fits_in_row`, into `large_entries`
    #[allow(unsafe_code)]
    fn scan_row(&self, Rindex: &[HighsInt], Rvalue: &[f64], room: f64, large_entries: &mut Vec<HighsInt>) -> f64 {
        large_entries.clear();
        let tolerance = self.feastol();
        let (lower, upper) = self.bounds();
        // SAFETY: Rindex is a row of the model or a cut, whose columns are those of the model
        let (lower, upper) = unsafe { (Sure::<usize, _>::new(lower), Sure::<usize, _>::new(upper)) };
        let first_free =
            Rindex.iter().position(|&col| upper[col as usize] != lower[col as usize]).unwrap_or(Rindex.len());

        // Only a column with a larger product of coefficient and range can raise
        // the threshold, because bound_range() is never more than the range. In a
        // long row few do, and few do not fit, so that most entries take one
        // product and one comparison. A fixed column fits, unless the row misses
        // its side
        let mut threshold = tolerance;
        let mut limit = dmin(threshold, room);
        let start = if room < 0.0 { 0 } else { first_free };
        for (i, (&col, &value)) in Rindex.iter().zip(Rvalue).enumerate().skip(start) {
            let val = value.abs();
            let lb = lower[col as usize];
            let ub = upper[col as usize];
            let range = val * (ub - lb);
            if range <= limit {
                continue;
            }
            // also for an undefined range
            if range.is_nan() || range > room {
                large_entries.push(i as HighsInt);
            }
            if range > threshold {
                threshold = dmax(threshold, val * bound_range(ub, lb, tolerance, self.variable_type(col)));
                limit = dmin(threshold, room);
            }
        }
        if first_free == Rindex.len() { -tolerance } else { threshold }
    }

    fn recompute_capacity_threshold(&mut self, row: HighsInt) {
        let (rindex, rvalue) = self.model.get_row(row);
        let mut large_entries = std::mem::take(&mut self.large_entries_);
        self.capacity_threshold_[row as usize] = self.scan_row(rindex, rvalue, kHighsInf, &mut large_entries);
        self.large_entries_ = large_entries;
    }

    fn do_change_bound(&mut self, upper_limit: f64, boundchg: &HighsDomainChange) -> f64 {
        self.flush_pool_events();
        let c = boundchg.column as usize;
        let oldbound;
        if boundchg.boundtype == HighsBoundType::kLower {
            oldbound = self.col_lower_[c];
            self.col_lower_[c] = boundchg.boundval;
            if oldbound != boundchg.boundval {
                self.num_relaxed_ += i64::from(boundchg.boundval < oldbound);
                if !self.infeasible_ {
                    self.update_activity::<true>(upper_limit, boundchg.column, oldbound, boundchg.boundval);
                }
                if !self.is_changed_col(boundchg.column) {
                    self.changedcolsflags_[c] = 1;
                    self.changedcols_.push(boundchg.column);
                }
            }
        } else {
            oldbound = self.col_upper_[c];
            self.col_upper_[c] = boundchg.boundval;
            if oldbound != boundchg.boundval {
                self.num_relaxed_ += i64::from(boundchg.boundval > oldbound);
                if !self.infeasible_ {
                    self.update_activity::<false>(upper_limit, boundchg.column, oldbound, boundchg.boundval);
                }
                if !self.is_changed_col(boundchg.column) {
                    self.changedcolsflags_[c] = 1;
                    self.changedcols_.push(boundchg.column);
                }
            }
        }
        oldbound
    }

    /// Moves the activities of the rows of a column from the old to the new value of
    /// one of its bounds and marks the rows that may now propagate. Returns the end
    /// of the entries that were visited: all of them, or those up to a row that has
    /// become infeasible.
    #[allow(unsafe_code)]
    fn update_row_activities_with<const LOWER: bool, const FLIP: bool, const TRACK_REDUNDANCY: bool>(
        &mut self,
        col: HighsInt,
        oldbound: f64,
        newbound: f64,
    ) -> HighsInt {
        let tol = self.feastol();
        let var_type = self.variable_type(col);
        let record_rows = self.record_redundant_rows_ && !self.dual_fix_probing_propagation.is_zero_cost_fixing_active();
        // What the loops do not change is borrowed apart from what they do
        let HighsDomain {
            model,
            activitymin_: min_act,
            activitymax_: max_act,
            activitymininf_: min_inf,
            activitymaxinf_: max_inf,
            capacity_threshold_: threshold,
            propagateinds_,
            propagateflags_: marked,
            dual_fix_probing_propagation: probing,
            redundant_rows_,
            col_lower_,
            col_upper_,
            ..
        } = self;
        let start = model.a_matrix_.start_[col as usize];
        let end = model.a_matrix_.start_[col as usize + 1];
        let range_of = start as usize..end as usize;
        let entries = model.a_matrix_.index_[range_of.clone()].iter().zip(&model.a_matrix_.value_[range_of]);
        let num_row = min_act.len();
        assert!([max_act.len(), min_inf.len(), max_inf.len(), threshold.len(), marked.len()] == [num_row; 5]);
        assert!(model.row_lower_.len() == num_row && model.row_upper_.len() == num_row);
        // SAFETY: the rows of a column of the model are below the number of its rows
        let (mut min_act, mut max_act, mut min_inf, mut max_inf, mut threshold, mut marked, row_lower, row_upper) = unsafe {
            (
                SureMut::<usize, _>::new(min_act), SureMut::<usize, _>::new(max_act), SureMut::<usize, _>::new(min_inf),
                SureMut::<usize, _>::new(max_inf), SureMut::<usize, _>::new(threshold), SureMut::<usize, _>::new(marked),
                Sure::<usize, _>::new(&model.row_lower_), Sure::<usize, _>::new(&model.row_upper_),
            )
        };

        // An activity changes by the coefficient times step. Fixing or releasing a
        // binary column (FLIP) changes it by exactly the coefficient.
        let inf = if LOWER { -kHighsInf } else { kHighsInf };
        let added_infs = added_infs(oldbound, newbound, inf);
        let step = bound_step(oldbound, newbound, inf);
        let flip = f64::from(step);
        let relaxed = if LOWER { step <= 0.0 } else { step >= 0.0 };

        // The range of the column, for the rows whose capacity grows
        let otherbound = if LOWER { col_upper_[col as usize] } else { col_lower_[col as usize] };
        let has_range = newbound != otherbound;
        let range = if !has_range {
            0.0
        } else if LOWER {
            bound_range(otherbound, newbound, tol, var_type)
        } else {
            bound_range(newbound, otherbound, tol, var_type)
        };

        // A bound that is released by a finite amount can make no row infeasible or
        // propagate, so that only the activities and the thresholds are left to do
        if added_infs == 0 && !record_rows && relaxed {
            for (&row, &val) in entries {
                let r = row as usize;
                let act = if (val > 0.0) == LOWER { &mut min_act[r] } else { &mut max_act[r] };
                if FLIP {
                    *act += flip * val;
                } else {
                    *act += step * val;
                }
                if has_range {
                    threshold[r] = dmax3(threshold[r], val.abs() * range, tol);
                }
            }
            return end;
        }

        for (k, (&row, &val)) in entries.enumerate() {
            let r = row as usize;
            let lower = row_lower[r];
            let upper = row_upper[r];
            let is_min = (val > 0.0) == LOWER;
            let (act, ninf) = if is_min { (&mut min_act[r], &mut min_inf[r]) } else { (&mut max_act[r], &mut max_inf[r]) };
            if FLIP {
                *act += flip * val;
            } else {
                *ninf += added_infs;
                *act += step * val;
            }
            let (act, ninf) = (*act, *ninf);

            let lower_redundant = |min_act: &SureMut<'_, usize, HighsCDouble>, min_inf: &SureMut<'_, usize, HighsInt>| lower == -kHighsInf || (min_inf[r] == 0 && lower - min_act[r] <= tol);
            let upper_redundant = |max_act: &SureMut<'_, usize, HighsCDouble>, max_inf: &SureMut<'_, usize, HighsInt>| upper == kHighsInf || (max_inf[r] == 0 && max_act[r] - upper <= tol);

            if record_rows && (lower != -kHighsInf) == is_min && (upper == kHighsInf) == is_min {
                // `updateRedundantRows`
                if lower_redundant(&min_act, &min_inf) && upper_redundant(&max_act, &max_inf) {
                    redundant_rows_.insert_key(row);
                } else {
                    // row that was found to be redundant should not be non-redundant
                    debug_assert!(redundant_rows_.find(&row).is_none());
                }
            }

            // The side that dual-fix probing may now record as redundant is the one
            // that the activity has moved away from
            if TRACK_REDUNDANCY {
                let idx = RowSide { row, is_rhs: !is_min };
                let side = if is_min { lower } else { upper };
                if probing.redundant_row_flags_[idx.index()] & probing.skip_mask_ == 0 && ninf == 0 && side.abs() != kHighsInf {
                    let miss = if is_min { side - act } else { act - side };
                    // No miss above feastol is negligible, and most are far above it
                    if miss <= tol && is_miss_negligible(miss, side, tol) {
                        probing.add_redundant_row(idx);
                    }
                }
            }

            if relaxed {
                if has_range {
                    threshold[r] = dmax3(threshold[r], val.abs() * range, tol);
                }
                continue;
            }

            // The room that the activity leaves to the side of the row that it has
            // come closer to. A row without this side has nothing to propagate.
            if ninf > 1 || (if is_min { upper == kHighsInf } else { lower == -kHighsInf }) {
                continue;
            }
            let room = f64::from(if is_min { upper - act } else { act - lower });
            // A row whose terms are large can miss the side by more than the
            // tolerance only because of rounding errors
            if ninf == 0 && room < -tol && room < -tol - model.row_rounding_error(row, is_min, col_lower_, col_upper_) {
                HighsDebugSol.node_pruned(self, kHighsInf);
                self.infeasible_ = true;
                self.infeasible_pos = self.domchgstack_.len() as HighsInt;
                self.infeasible_reason = if is_min { Reason::model_row_upper(row) } else { Reason::model_row_lower(row) };
                return start + k as HighsInt + 1;
            }

            // As mark_propagate, but whether a side is redundant is asked last,
            // since most rows have too much room for it to matter
            if marked[r] != 0 {
                continue;
            }
            let near = ninf == 1 || room <= threshold[r];
            let near_upper = if is_min { near } else { upper != kHighsInf && (min_inf[r] == 1 || upper - min_act[r] <= threshold[r]) };
            let near_lower = if is_min { lower != -kHighsInf && (max_inf[r] == 1 || max_act[r] - lower <= threshold[r]) } else { near };
            if (near_lower && !lower_redundant(&min_act, &min_inf)) || (near_upper && !upper_redundant(&max_act, &max_inf)) {
                propagateinds_.push(row);
                marked[r] = 1;
            }
        }

        end
    }

    fn update_row_activities<const LOWER: bool>(&mut self, col: HighsInt, oldbound: f64, newbound: f64) -> HighsInt {
        if self.global_activities_.restored {
            return self.model.a_matrix_.start_[col as usize + 1];
        }

        let track_redundancy = (if LOWER { newbound > oldbound } else { newbound < oldbound }) && self.get_dual_fix_probing_active();
        // The change of a binary column to one of its bounds, or back
        let is_flip = is_flip(oldbound, newbound);
        if !is_flip || self.branch_pos_.is_empty() {
            self.global_activities_.valid = false;
        }
        match (is_flip, track_redundancy) {
            (true, true) => self.update_row_activities_with::<LOWER, true, true>(col, oldbound, newbound),
            (false, true) => self.update_row_activities_with::<LOWER, false, true>(col, oldbound, newbound),
            (true, false) => self.update_row_activities_with::<LOWER, true, false>(col, oldbound, newbound),
            (false, false) => self.update_row_activities_with::<LOWER, false, false>(col, oldbound, newbound),
        }
    }

    /// `updateActivityLbChange` (`LOWER`) and `updateActivityUbChange`
    fn update_activity<const LOWER: bool>(&mut self, upper_limit: f64, col: HighsInt, mut oldbound: f64, mut newbound: f64) {
        let d = self;
        let mip = &d.model;
        let start = mip.a_matrix_.start_[col as usize];
        let end = mip.a_matrix_.start_[col as usize + 1];
        HighsWorkClock::add(Cost::kBoundChangeEntry, (end - start + 4) as i64);

        debug_assert!(!d.infeasible_);

        if d.obj_prop_.is_active() {
            d.update_objective_activity(upper_limit, col, oldbound, newbound, LOWER);
            if d.infeasible_ {
                return;
            }
        }

        let end = d.update_row_activities::<LOWER>(col, oldbound, newbound);

        if d.infeasible_ {
            debug_assert!(d.infeasible_reason.type_ == Reason::kModelRowLower || d.infeasible_reason.type_ == Reason::kModelRowUpper);
            debug_assert!(d.infeasible_reason.index == d.model.a_matrix_.index_[end as usize - 1]);
        } else {
            // If cutpoolpropagation[i] returns infeasible, we still need to update
            // the domain threshold values using cutpoolpropagation[j], j > i, and
            // reverse the activity changes made by cutpoolpropagation[j] j < i.
            let mut infeascutpool = 0;
            for k in 0..d.cutpoolpropagation.len() {
                let row = d.cutpoolpropagation[k].update_activity::<LOWER>(d, col, oldbound, newbound, false);
                if let Some(row) = row {
                    HighsDebugSol.node_pruned(d, kHighsInf);
                    d.mark_infeasible(Reason::cut(k as HighsInt, row));
                    infeascutpool = k;
                }
            }
            for k in 0..infeascutpool {
                d.cutpoolpropagation[k].update_activity::<LOWER>(d, col, oldbound, newbound, true);
            }
        }

        if d.infeasible_ {
            std::mem::swap(&mut oldbound, &mut newbound);
            // the infinite bound of the moving side
            let inf = if LOWER { -kHighsInf } else { kHighsInf };
            for i in start..end {
                let iu = i as usize;
                let mip = &d.model;
                let r = mip.a_matrix_.index_[iu] as usize;
                let val = mip.a_matrix_.value_[iu];
                if (val > 0.0) == LOWER {
                    d.activitymin_[r] += compute_delta(val, oldbound, newbound, inf, &mut d.activitymininf_[r]);
                } else {
                    d.activitymax_[r] += compute_delta(val, oldbound, newbound, inf, &mut d.activitymaxinf_[r]);
                }
            }
            if d.obj_prop_.is_active() {
                d.update_objective_activity(upper_limit, col, oldbound, newbound, LOWER);
            }
        } else {
            for prop in &mut d.conflict_pool_propagation {
                let p = prop.watches.get_mut().unwrap();
                if LOWER {
                    p.update_activity_lb_change(col, oldbound, newbound);
                } else {
                    p.update_activity_ub_change(col, oldbound, newbound);
                }
            }
        }
    }

    /// The part both `setDomainChangeStack` start with: forget the positions of
    /// the stack's changes and clear it.
    fn reset_stack_positions(&mut self) {
        for domchg in &self.domchgstack_ {
            if domchg.boundtype == HighsBoundType::kLower {
                self.col_lower_pos_[domchg.column as usize] = -1;
            } else {
                self.col_upper_pos_[domchg.column as usize] = -1;
            }
        }
        self.prevboundval_.clear();
        self.domchgstack_.clear();
        self.domchgreason_.clear();
        self.branch_pos_.clear();
    }

    fn have_propagation_rows(&self, upper_limit: f64) -> bool {
        self.flush_pool_events();
        if !self.propagateinds_.is_empty() {
            return true;
        }
        if self.obj_prop_.is_active() && self.obj_prop_.should_be_propagated(self, upper_limit) {
            return true;
        }
        for cutpoolprop in &self.cutpoolpropagation {
            if !cutpoolprop.activity.lock().unwrap().propagatecutinds_.is_empty() {
                return true;
            }
        }
        for conflictprop in &self.conflict_pool_propagation {
            if !conflictprop.watches.lock().unwrap().propagate_conflict_inds_.is_empty() {
                return true;
            }
        }
        if !self.infeasible_ && self.dual_fix_probing_propagation.is_active() {
            return true;
        }
        false
    }

    pub(super) fn propagate_with_lifting(&mut self, ctx: Propagation<'_>, mut lifting: Option<&mut dyn FnMut(&mut HighsDomain)>) -> bool {
        let d = self;
        let mut propagateinds: Vec<HighsInt> = Vec::new();

        if !d.have_propagation_rows(ctx.state.upper_limit) {
            return false;
        }

        // Each batch reads the same bounds. Collect only the changes it produces,
        // in the order the C++ reads them back from its per-row scratch space.
        let mut changedbounds = std::mem::take(&mut d.prop_changed_bounds_);
        changedbounds.clear();
        let mut large_entries = std::mem::take(&mut d.large_entries_);

        while d.have_propagation_rows(ctx.state.upper_limit) {
            if d.obj_prop_.is_active() {
                d.propagate_objective(ctx);
            }

            let num_conflict_pools = d.conflict_pool_propagation.len();
            for conflict_pool in 0..num_conflict_pools {
                loop {
                    d.flush_pool_events();
                    let watches = d.conflict_pool_propagation[conflict_pool].watches.get_mut().unwrap();
                    if watches.propagate_conflict_inds_.is_empty() {
                        break;
                    }
                    std::mem::swap(&mut propagateinds, &mut watches.propagate_conflict_inds_);
                    d.propagate_conflicts(ctx, conflict_pool, &propagateinds);
                    propagateinds.clear();
                }
            }

            if !d.propagateinds_.is_empty() {
                std::mem::swap(&mut propagateinds, &mut d.propagateinds_);

                for &row in &propagateinds {
                    d.propagateflags_[row as usize] = 0;
                }

                if !d.infeasible_ {
                    for &i in &propagateinds {
                        let iu = i as usize;
                        let (row_lower, row_upper) = d.row_bounds(i);
                        let (rindex, rvalue) = d.model.get_row(i);
                        HighsWorkClock::add(Cost::kPropagatedEntry, rindex.len() as i64 + 4);

                        let propagate_upper = !d.is_row_upper_redundant(i);
                        if propagate_upper {
                            d.activitymin_[iu].renormalize();
                        }
                        let propagate_lower = !d.is_row_lower_redundant(i);
                        if propagate_lower {
                            d.activitymax_[iu].renormalize();
                        }
                        if !propagate_upper && !propagate_lower {
                            continue;
                        }

                        // An entry that fits in the room of both sides tightens no bound
                        let mut room = kHighsInf;
                        if propagate_upper && d.activitymininf_[iu] <= 1 {
                            room = room_in_row(row_upper - d.activitymin_[iu]);
                        }
                        if propagate_lower && d.activitymaxinf_[iu] <= 1 {
                            room = dmin(room, room_in_row(d.activitymax_[iu] - row_lower));
                        }
                        d.capacity_threshold_[iu] = d.scan_row(rindex, rvalue, room, &mut large_entries);
                        if d.global_activities_.valid {
                            d.global_activities_.threshold_rows.push(i);
                        }
                        if large_entries.is_empty() {
                            continue;
                        }

                        let row_error = d.row_error(i);
                        if propagate_upper {
                            d.propagate_row_upper(
                                rindex,
                                rvalue,
                                &large_entries,
                                row_upper,
                                &d.activitymin_[iu],
                                d.activitymininf_[iu],
                                Reason::model_row_upper(i),
                                &mut changedbounds,
                                false,
                                &row_error,
                            );
                        }

                        if propagate_lower {
                            d.propagate_row_lower(
                                rindex,
                                rvalue,
                                &large_entries,
                                row_lower,
                                &d.activitymax_[iu],
                                d.activitymaxinf_[iu],
                                Reason::model_row_lower(i),
                                &mut changedbounds,
                                &row_error,
                            );
                        }
                    }

                    for (change, reason) in changedbounds.drain(..) {
                        d.change_bound(ctx, change, reason);
                        if d.infeasible_ {
                            break;
                        }
                    }
                }

                propagateinds.clear();
            }

            let numpools = d.cutpoolpropagation.len();
            for cutpool in 0..numpools {
                d.flush_pool_events();
                let prop = &d.cutpoolpropagation[cutpool];
                let mut cutpoolprop = prop.activity.lock().unwrap();
                if cutpoolprop.propagatecutinds_.is_empty() {
                    continue;
                }
                std::mem::swap(&mut propagateinds, &mut cutpoolprop.propagatecutinds_);

                for &cut in &propagateinds {
                    cutpoolprop.propagatecutflags_[cut as usize] &= 2;
                }

                if !d.infeasible_ {
                    let pool = prop.rows.read().unwrap();
                    for &i in &propagateinds {
                        let iu = i as usize;
                        // first check if cut is marked as deleted
                        if cutpoolprop.propagatecutflags_[iu] & 2 != 0 {
                            continue;
                        }
                        let (rindex, rvalue) = pool.matrix.cut_slice(i);
                        HighsWorkClock::add(Cost::kPropagatedEntry, rindex.len() as i64 + 4);
                        cutpoolprop.activitycuts_[iu].renormalize();

                        let rhs = pool.rhs[iu];
                        let room = if cutpoolprop.activitycutsinf_[iu] <= 1 {
                            room_in_row(rhs - cutpoolprop.activitycuts_[iu])
                        } else {
                            kHighsInf
                        };
                        cutpoolprop.capacity_threshold_[iu] = d.scan_row(rindex, rvalue, room, &mut large_entries);
                        if large_entries.is_empty() {
                            continue;
                        }

                        d.propagate_row_upper(
                            rindex,
                            rvalue,
                            &large_entries,
                            rhs,
                            &cutpoolprop.activitycuts_[iu],
                            cutpoolprop.activitycutsinf_[iu],
                            Reason::cut(cutpool as HighsInt, i),
                            &mut changedbounds,
                            pool.is_conflict[iu] != 0,
                            &RowError::default(),
                        );
                    }

                    drop(pool);
                    drop(cutpoolprop);
                    let mut last_cut = -1;
                    let apart = prop.apart;
                    for (change, reason) in changedbounds.drain(..) {
                        if reason.index != last_cut && !apart {
                            let pool = d.cutpoolpropagation[cutpool].rows.read().unwrap();
                            pool.resets.lock().unwrap().push((reason.index, ctx.state.parallel));
                            last_cut = reason.index;
                        }
                        d.change_bound(ctx, change, reason);
                        if d.infeasible_ {
                            break;
                        }
                    }
                }

                propagateinds.clear();
            }

            if !d.infeasible_ && d.dual_fix_probing_propagation.is_active() {
                d.propagate_dual_fix(ctx);
            }
            if !d.infeasible_ && d.dual_fix_probing_propagation.is_enabled() && !d.have_propagation_rows(ctx.state.upper_limit) {
                d.propagate_zero_costs(ctx, &mut lifting);
            }
        }

        d.prop_changed_bounds_ = changedbounds;
        d.large_entries_ = large_entries;
        true
    }

    /// Copies what the pools' rows did to the source, as the assignment of the C++
    /// deques does. A subscription to the same pool stays as it is, so that copies
    /// between domains with the same pools change no list and can run in parallel;
    /// what it has not delivered yet is part of the copy already, since the source
    /// takes its own events first (a global domain keeps activity for unlinked cuts
    /// even when its copy is local). While workers run, new copies of global pool
    /// state must not subscribe to events. With `apart` new copies are apart, see
    /// [`Self::copy_apart`]; those that exist stay what they are.
    fn copy_propagations_from(&mut self, other: &HighsDomain, locked: Option<(&HighsCutPool, &HighsConflictPool)>, apart: bool) {
        other.flush_pool_events();
        self.cutpoolpropagation.truncate(other.cutpoolpropagation.len());
        for (i, cp) in other.cutpoolpropagation.iter().enumerate() {
            let register = locked.is_none_or(|(pool, _)| !Arc::ptr_eq(&cp.rows, &pool.rows));
            if i == self.cutpoolpropagation.len() {
                let apart = apart || cp.apart;
                self.cutpoolpropagation.push(CutpoolPropagation {
                    rows: cp.rows.clone(),
                    events: cp.events.registrations.subscribe(register && !apart),
                    activity: Mutex::new(cp.activity.lock().unwrap().clone()),
                    apart,
                });
                continue;
            }
            let own = &mut self.cutpoolpropagation[i];
            if !Arc::ptr_eq(&own.rows, &cp.rows) {
                own.rows = cp.rows.clone();
                own.events = cp.events.registrations.subscribe(register && !own.apart);
            }
            own.events.inbox.discard();
            own.activity.get_mut().unwrap().clone_from(&cp.activity.lock().unwrap());
        }
        self.conflict_pool_propagation.truncate(other.conflict_pool_propagation.len());
        for (i, cp) in other.conflict_pool_propagation.iter().enumerate() {
            let register = locked.is_none_or(|(_, pool)| !Arc::ptr_eq(&cp.rows, &pool.rows));
            if i == self.conflict_pool_propagation.len() {
                let apart = apart || cp.apart;
                self.conflict_pool_propagation.push(ConflictPoolPropagation {
                    rows: cp.rows.clone(),
                    events: cp.events.registrations.subscribe(register && !apart),
                    watches: Mutex::new(cp.watches.lock().unwrap().clone()),
                    apart,
                });
                continue;
            }
            let own = &mut self.conflict_pool_propagation[i];
            if !Arc::ptr_eq(&own.rows, &cp.rows) {
                own.rows = cp.rows.clone();
                own.events = cp.events.registrations.subscribe(register && !own.apart);
            }
            own.events.inbox.discard();
            own.watches.get_mut().unwrap().clone_from(&cp.watches.lock().unwrap());
        }
    }
}

impl CutpoolPropagation {
    fn update_activity<const LOWER: bool>(&self, dom: &HighsDomain, col: HighsInt, oldbound: f64, newbound: f64, undo: bool) -> Option<HighsInt> {
        let rows = self.rows.read().unwrap();
        self.activity.lock().unwrap().update_activity::<LOWER>(dom, &rows, col, oldbound, newbound, undo)
    }
}

impl CutActivity {
    fn cut_added(&mut self, dom: &HighsDomain, cut: HighsInt, propagate: bool, indices: &[HighsInt], values: &[f64], rhs: f64) {
        if !propagate && !dom.global {
            return;
        }

        if self.activitycuts_.len() as HighsInt <= cut {
            let n = cut as usize + 1;
            self.activitycuts_.resize(n, HighsCDouble::default());
            self.activitycutsinf_.resize(n, 0);
            self.propagatecutflags_.resize(n, 2);
            self.capacity_threshold_.resize(n, 0.0);
        }

        let c = cut as usize;
        self.propagatecutflags_[c] &= !2u8;
        let (mut ninf, mut act) = (0, HighsCDouble::default());
        dom.compute_min_activity(0, indices.len() as HighsInt, indices, values, &mut ninf, &mut act);
        self.activitycutsinf_[c] = ninf;
        self.activitycuts_[c] = act;

        if propagate {
            self.capacity_threshold_[c] = dom.scan_row(indices, values, kHighsInf, &mut Vec::new());
            self.mark_propagate_cut(cut, rhs);
        }
    }
    fn cut_deleted(&mut self, dom: &HighsDomain, cut: HighsInt, propagation_only: bool) {
        if propagation_only && dom.global {
            debug_assert!(dom.branch_pos_.is_empty());
            return;
        }
        if (cut as usize) < self.propagatecutflags_.len() {
            self.propagatecutflags_[cut as usize] |= 2;
        }
    }
    fn mark_propagate_cut(&mut self, cut: HighsInt, rhs: f64) {
        let c = cut as usize;
        if self.propagatecutflags_[c] == 0
            && (self.activitycutsinf_[c] == 1 || rhs - self.activitycuts_[c] <= self.capacity_threshold_[c])
        {
            self.propagatecutinds_.push(cut);
            self.propagatecutflags_[c] |= 1;
        }
    }

    /// `updateActivity<kLower>`: the change of a lower (`LOWER`) or upper bound
    /// moves the minimal activity of the cuts in which the column has a positive
    /// (`LOWER`) or negative coefficient. Returns the cut that is infeasible by it,
    /// and then the activities are as before. With `undo` only the activities
    /// change, by a change that this pool has seen, back to the old bound; in a
    /// domain that is infeasible already only the thresholds do.
    fn update_activity<const LOWER: bool>(
        &mut self,
        dom: &HighsDomain,
        pool: &CutRows,
        col: HighsInt,
        oldbound: f64,
        newbound: f64,
        undo: bool,
    ) -> Option<HighsInt> {
        let matrix = &pool.matrix;
        if !matrix.has_column_entries(col) {
            return None;
        }

        // What the loops do not change is computed before them
        let tol = dom.feastol();
        let otherbound = if LOWER { dom.col_upper_[col as usize] } else { dom.col_lower_[col as usize] };
        let has_range = newbound != otherbound;
        let range = if !has_range {
            0.0
        } else if LOWER {
            bound_range(otherbound, newbound, tol, dom.variable_type(col))
        } else {
            bound_range(newbound, otherbound, tol, dom.variable_type(col))
        };

        if !undo && (if LOWER { newbound < oldbound } else { newbound > oldbound }) && has_range {
            let thresholds = &mut self.capacity_threshold_;
            let raise_threshold = |row: HighsInt, val: f64| {
                let threshold = &mut thresholds[row as usize];
                *threshold = dmax3(*threshold, val.abs() * range, tol);
                true
            };
            if LOWER {
                matrix.for_each_column_entry::<false, _>(col, raise_threshold);
            } else {
                matrix.for_each_column_entry::<true, _>(col, raise_threshold);
            }
        }

        if dom.infeasible_ && !undo {
            return None;
        }

        // The step of a binary column that is fixed or released is 1 or -1
        let inf = if LOWER { -kHighsInf } else { kHighsInf };
        let added_infs = added_infs(oldbound, newbound, inf);
        let step = bound_step(oldbound, newbound, inf);
        let flip = f64::from(step);
        let is_flip = is_flip(oldbound, newbound);
        let relaxed = if LOWER { step <= 0.0 } else { step >= 0.0 };

        let mut failed = None;
        if !undo {
            matrix.for_each_column_entry::<LOWER, _>(col, |row, val| {
                let r = row as usize;
                debug_assert!((val > 0.0) == LOWER);
                self.activitycutsinf_[r] += added_infs;
                if is_flip {
                    self.activitycuts_[r] += flip * val;
                } else {
                    self.activitycuts_[r] += step * val;
                }

                if relaxed {
                    if has_range {
                        self.capacity_threshold_[r] = dmax3(self.capacity_threshold_[r], val.abs() * range, tol);
                    }
                    return true;
                }

                if self.activitycutsinf_[r] == 0 && self.activitycuts_[r] - pool.rhs[r] > tol {
                    failed = Some(row);
                    return false;
                }

                self.mark_propagate_cut(row, pool.rhs[r]);
                true
            });
        }

        if undo || failed.is_some() {
            // Undo the change up to the cut that is infeasible, if it is in this pool
            matrix.for_each_column_entry::<LOWER, _>(col, |row, val| {
                let r = row as usize;
                self.activitycutsinf_[r] -= added_infs;
                if is_flip {
                    self.activitycuts_[r] += -flip * val;
                } else {
                    self.activitycuts_[r] += -step * val;
                }
                failed != Some(row)
            });
        }
        failed
    }
}

impl ConflictPoolPropagation {
    fn new(ncol: usize, pool: &HighsConflictPool) -> Self {
        Self {
            rows: pool.rows.clone(),
            events: pool.propagation_domains.subscribe(true),
            watches: Mutex::new(ConflictWatches {
                col_lower_watched_: vec![WatchList::default(); ncol],
                col_upper_watched_: vec![WatchList::default(); ncol],
                conflict_flag_: Vec::new(),
                propagate_conflict_inds_: Vec::new(),
                watched_literals_: Vec::new(),
                last_scan_: Vec::new(),
            }),
            apart: false,
        }
    }
}

enum ConflictAction {
    None,
    Infeasible,
    Change(HighsDomainChange),
}

impl ConflictWatches {
    fn watch_list(&mut self, d: HighsDomainChange) -> &mut WatchList {
        if d.boundtype == HighsBoundType::kLower {
            &mut self.col_lower_watched_[d.column as usize]
        } else {
            &mut self.col_upper_watched_[d.column as usize]
        }
    }

    pub fn link_watched_literal(&mut self, link_pos: HighsInt) {
        let d = self.watched_literals_[link_pos as usize].domchg;
        debug_assert!(d.column != -1);
        let list = self.watch_list(d);
        let slot = list.entries.len() as HighsInt;
        list.entries.push(WatchEntry { boundval: d.boundval, pos: link_pos });
        self.watched_literals_[link_pos as usize].slot = slot;
    }

    pub fn unlink_watched_literal(&mut self, link_pos: HighsInt) {
        let lp = link_pos as usize;
        if self.watched_literals_[lp].domchg.column == -1 {
            return;
        }
        // the C++ takes a reference to the list before clearing the column
        let d = self.watched_literals_[lp].domchg;
        let slot = self.watched_literals_[lp].slot;
        self.watched_literals_[lp].domchg.column = -1;
        let list = if d.boundtype == HighsBoundType::kLower {
            &mut self.col_lower_watched_[d.column as usize]
        } else {
            &mut self.col_upper_watched_[d.column as usize]
        };
        let entries = &mut list.entries;
        entries[slot as usize].pos = -1;
        list.num_unlinked += 1;

        while entries.last().is_some_and(|e| e.pos == -1) {
            entries.pop();
            list.num_unlinked -= 1;
        }

        // compact when most entries are unlinked, keeping the order of the rest
        if list.num_unlinked >= 8 && 2 * list.num_unlinked > entries.len() as HighsInt {
            let mut num_linked: HighsInt = 0;
            for k in 0..entries.len() {
                let entry = entries[k];
                if entry.pos == -1 {
                    continue;
                }
                self.watched_literals_[entry.pos as usize].slot = num_linked;
                entries[num_linked as usize] = entry;
                num_linked += 1;
            }
            entries.truncate(num_linked as usize);
            list.num_unlinked = 0;
        }
    }

    pub fn conflict_deleted(&mut self, conflict: HighsInt) {
        debug_assert!((conflict as usize) < self.conflict_flag_.len());
        self.conflict_flag_[conflict as usize] |= 8;
        self.unlink_watched_literal(2 * conflict);
        self.unlink_watched_literal(2 * conflict + 1);
    }

    fn entry_pos(d: &HighsDomain, e: &HighsDomainChange) -> HighsInt {
        if e.boundtype == HighsBoundType::kLower {
            d.col_lower_pos_[e.column as usize]
        } else {
            d.col_upper_pos_[e.column as usize]
        }
    }

    fn conflict_added(&mut self, dom: &HighsDomain, conflict: HighsInt, conflict_entries: &[HighsDomainChange]) {
        let (start, end) = (0, conflict_entries.len() as HighsInt);

        if self.conflict_flag_.len() as HighsInt <= conflict {
            self.watched_literals_.resize(2 * conflict as usize + 2, WatchedLiteral::default());
            self.conflict_flag_.resize(conflict as usize + 1, 0);
            self.last_scan_.resize(conflict as usize + 1, LastScan::default());
        }
        self.last_scan_[conflict as usize].num_relaxed = -1;

        let mut num_watched: HighsInt = 0;
        for i in start..end {
            let e = conflict_entries[i as usize];
            if dom.is_active(&e) {
                continue;
            }
            let watch_pos = 2 * conflict + num_watched;
            self.watched_literals_[watch_pos as usize].domchg = e;
            self.link_watched_literal(watch_pos);
            num_watched += 1;
            if num_watched == 2 {
                break;
            }
        }
        match num_watched {
            0 => {
                let mut latest_active: [(HighsInt, HighsInt); 2] = [(0, 0); 2];
                let mut num_active: HighsInt = 0;
                for i in start..end {
                    let pos = Self::entry_pos(dom, &conflict_entries[i as usize]);
                    match num_active {
                        0 => {
                            latest_active[0] = (pos, i);
                            num_active = 1;
                        }
                        1 => {
                            latest_active[1] = (pos, i);
                            num_active = 2;
                            if latest_active[0].0 < latest_active[1].0 {
                                latest_active.swap(0, 1);
                            }
                        }
                        _ => {
                            if pos > latest_active[1].0 {
                                latest_active[1] = (pos, i);
                                if latest_active[0].0 < latest_active[1].0 {
                                    latest_active.swap(0, 1);
                                }
                            }
                        }
                    }
                }
                for i in 0..num_active {
                    let watch_pos = 2 * conflict + i;
                    self.watched_literals_[watch_pos as usize].domchg = conflict_entries[latest_active[i as usize].1 as usize];
                    self.link_watched_literal(watch_pos);
                }
            }
            1 => {
                let mut latest_active: HighsInt = -1;
                let mut latest_pos: HighsInt = -1;
                for i in start..end {
                    let e = &conflict_entries[i as usize];
                    // the inactive literal is already watched, so only consider
                    // the active ones
                    if !dom.is_active(e) {
                        continue;
                    }
                    let pos = Self::entry_pos(dom, e);
                    if pos > latest_pos {
                        latest_active = i;
                        latest_pos = pos;
                    }
                }
                if latest_active != -1 {
                    let watch_pos = 2 * conflict + 1;
                    self.watched_literals_[watch_pos as usize].domchg = conflict_entries[latest_active as usize];
                    self.link_watched_literal(watch_pos);
                }
            }
            _ => {}
        }

        let c = conflict as usize;
        self.conflict_flag_[c] = num_watched as u8 | (self.conflict_flag_[c] & 4);
        self.mark_propagate_conflict(conflict);
    }

    pub fn mark_propagate_conflict(&mut self, conflict: HighsInt) {
        let c = conflict as usize;
        if self.conflict_flag_[c] < 2 {
            self.propagate_conflict_inds_.push(conflict);
            self.conflict_flag_[c] |= 4;
        }
    }

    pub fn update_activity_lb_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let entries = &self.col_lower_watched_[col as usize].entries;
        for k in (0..entries.len()).rev() {
            let i = entries[k].pos;
            if i == -1 {
                continue;
            }
            let conflict = i >> 1;
            let boundval = entries[k].boundval;
            // uint8_t in the C++: -1 wraps to 255
            let num_inactive_delta = ((boundval > newbound) as u8).wrapping_sub((boundval > oldbound) as u8);
            if num_inactive_delta != 0 {
                let c = conflict as usize;
                self.conflict_flag_[c] = self.conflict_flag_[c].wrapping_add(num_inactive_delta);
                if self.conflict_flag_[c] < 2 {
                    self.propagate_conflict_inds_.push(conflict);
                    self.conflict_flag_[c] |= 4;
                }
            }
        }
    }

    pub fn update_activity_ub_change(&mut self, col: HighsInt, oldbound: f64, newbound: f64) {
        let entries = &self.col_upper_watched_[col as usize].entries;
        for k in (0..entries.len()).rev() {
            let i = entries[k].pos;
            if i == -1 {
                continue;
            }
            let conflict = i >> 1;
            let boundval = entries[k].boundval;
            let num_inactive_delta = ((boundval < newbound) as u8).wrapping_sub((boundval < oldbound) as u8);
            if num_inactive_delta != 0 {
                let c = conflict as usize;
                self.conflict_flag_[c] = self.conflict_flag_[c].wrapping_add(num_inactive_delta);
                if self.conflict_flag_[c] < 2 {
                    self.propagate_conflict_inds_.push(conflict);
                    self.conflict_flag_[c] |= 4;
                }
            }
        }
    }

    fn propagate_conflict(&mut self, dom: &HighsDomain, pool: &ConflictRows, conflict: HighsInt) -> ConflictAction {
        let c = conflict as usize;
        // remove propagate flag, but keep watched and deleted information
        self.conflict_flag_[c] &= 3 | 8;
        // if two inactive literals are watched or conflict has been deleted skip
        if self.conflict_flag_[c] >= 2 || dom.infeasible_ {
            return ConflictAction::None;
        }

        let entries = &pool.conflict_entries_;
        let (start, end) = pool.conflict_ranges_[c];
        if start == -1 {
            self.unlink_watched_literal(2 * conflict);
            self.unlink_watched_literal(2 * conflict + 1);
            return ConflictAction::None;
        }

        // Keep the first two inactive literals in pool order, even when one of
        // the old watches is still inactive.
        let stop = end;
        let next_inactive = |mut entry: HighsInt| {
            while entry != stop && dom.is_active(&entries[entry as usize]) {
                entry += 1;
            }
            entry
        };
        let mut first = start;
        let mut last_second = first;
        let keep_scan = end - start >= kMinLiteralsKeepScan;
        if keep_scan && self.last_scan_[c].num_relaxed == dom.num_relaxed_ {
            // All literals before the last two and between them are still active
            first = self.last_scan_[c].first;
            last_second = self.last_scan_[c].second;
            if dom.is_active(&entries[first as usize]) {
                first = last_second;
            }
        }
        first = next_inactive(first);
        if first == stop {
            self.conflict_flag_[c] = 0;
            return ConflictAction::Infeasible;
        }

        let second = next_inactive((first + 1).max(last_second));
        if keep_scan {
            self.last_scan_[c] = LastScan { num_relaxed: dom.num_relaxed_, first, second };
        }
        if second == stop {
            self.conflict_flag_[c] = 1;
            let domchg = dom.flip(&entries[first as usize]);
            return if dom.is_active(&domchg) { ConflictAction::None } else { ConflictAction::Change(domchg) };
        }

        self.conflict_flag_[c] = 2;
        let w0 = 2 * conflict;
        if self.watched_literals_[w0 as usize].domchg != entries[first as usize] {
            self.unlink_watched_literal(w0);
            self.watched_literals_[w0 as usize].domchg = entries[first as usize];
            self.link_watched_literal(w0);
        }

        let w1 = 2 * conflict + 1;
        if self.watched_literals_[w1 as usize].domchg != entries[second as usize] {
            self.unlink_watched_literal(w1);
            self.watched_literals_[w1 as usize].domchg = entries[second as usize];
            self.link_watched_literal(w1);
        }
        ConflictAction::None
    }
}

impl HighsDomain {
    /// `propagateConflict` for each of `conflicts` in turn.
    ///
    /// Most conflicts change no bound. The pool's rows and the watches stay
    /// locked across a run of those, and are released, as for every single
    /// conflict before, only to apply a change or to deliver pool events.
    fn propagate_conflicts(&mut self, ctx: Propagation<'_>, index: usize, conflicts: &[HighsInt]) {
        HighsWorkClock::add(Cost::kConflict, conflicts.len() as i64);
        let mut next = 0;
        while next < conflicts.len() {
            self.flush_pool_events();
            let prop = &self.conflict_pool_propagation[index];
            // A bound change can immediately revisit these watches. Release both
            // borrows before applying the action.
            let (conflict, action) = {
                let rows = prop.rows.read().unwrap();
                let mut watches = prop.watches.lock().unwrap();
                loop {
                    let conflict = conflicts[next];
                    next += 1;
                    let action = watches.propagate_conflict(self, &rows, conflict);
                    if !matches!(action, ConflictAction::None) || next == conflicts.len() || self.has_pool_events() {
                        break (conflict, action);
                    }
                }
            };
            let reason = Reason::cut((self.cutpoolpropagation.len() + index) as HighsInt, conflict);
            match action {
                ConflictAction::None => continue,
                ConflictAction::Infeasible => {
                    HighsDebugSol.node_pruned(self, kHighsInf);
                    self.mark_infeasible(reason);
                }
                ConflictAction::Change(change) => self.change_bound(ctx, change, reason),
            }
            if !self.conflict_pool_propagation[index].apart {
                ConflictRows::request_age_reset(&self.conflict_pool_propagation[index].rows, conflict);
            }
        }
    }

    /// Whether a pool has delivered events that `flush_pool_events` has not taken.
    fn has_pool_events(&self) -> bool {
        self.cutpoolpropagation.iter().any(|p| p.events.inbox.pending.load(Ordering::Acquire))
            || self.conflict_pool_propagation.iter().any(|p| p.events.inbox.pending.load(Ordering::Acquire))
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use crate::lp_data::highs_lp::HighsLp;
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_struct::HighsSolution;
    use crate::lp_data::highs_callback::HighsCallback;

    #[test]
    fn reassignment_and_reused_conflict_keep_independent_watches() {
        let mut highs = Highs::new();
        let mut callback = HighsCallback::new(&mut highs);
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.col_cost_ = vec![0.; 2];
        lp.col_lower_ = vec![0.; 2];
        lp.col_upper_ = vec![4.; 2];
        lp.integrality_ = vec![HighsVarType::kInteger; 2];
        lp.a_matrix_.start_ = vec![0; 3];
        lp.set_matrix_dimensions();
        let solution = HighsSolution::default();
        let mut solver = Box::new(HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0));
        let data = HighsMipSolverData::new(&solver);
        solver.set_mipdata(Some(data));
        let data = solver.mipdata_mut();
        data.progress.feastol = 1e-6;
        let mut copy = HighsDomain::clone_boxed(data.get_domain(), data.locked_pools());
        let pool = &mut data.conflictpools[0];
        pool.add_conflict_from_other_pool(&[HighsDomainChange::new(3., 0, HighsBoundType::kLower)]);
        pool.remove_conflict(0);
        pool.add_conflict_from_other_pool(&[HighsDomainChange::new(2., 1, HighsBoundType::kLower)]);
        assert_eq!(pool.get_modification_count(0), 3);

        copy.propagate(data.propagation());
        assert_eq!(copy.col_upper_, [4., 1.]);
        assert_eq!(data.get_domain().col_upper_, [4., 4.]);
        copy.assign_from(data.get_domain(), data.locked_pools());
        assert_eq!(data.conflictpools[0].propagation_domains.len(), 2);
        assert_eq!(data.cutpools[0].propagation_domains.len(), 2);
        copy.propagate(data.propagation());
        assert_eq!(copy.col_upper_, [4., 1.]);
        drop(copy);
        assert_eq!(data.conflictpools[0].propagation_domains.len(), 1);
        assert_eq!(data.cutpools[0].propagation_domains.len(), 1);
        let (domain, ctx) = data.domain_for_propagation();
        domain.propagate(ctx);
        assert_eq!(data.get_domain().col_upper_, [4., 1.]);
    }

    /// C++ test `mip-conflict-length-limit`
    #[test]
    fn mip_conflict_length_limit() {
        // The limit on the pool counts conflicts. On models with many integer columns
        // thousands of conflicts of thousands of bounds took gigabytes, so that a
        // long one isn't kept. With x_1 + ... + x_n <= length - 1, the conflict of
        // length columns that are fixed at 1 needs all of them
        let n = 5000;
        for length in [900, 1500] {
            let mut highs = Highs::new();
            let mut callback = HighsCallback::new(&mut highs);
            let mut lp = HighsLp::default();
            lp.num_col_ = n;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![0.; n as usize];
            lp.col_lower_ = vec![0.; n as usize];
            lp.col_upper_ = vec![1.; n as usize];
            lp.integrality_ = vec![HighsVarType::kInteger; n as usize];
            lp.row_lower_ = vec![-kHighsInf];
            lp.row_upper_ = vec![(length - 1) as f64];
            lp.a_matrix_.start_ = (0..=n).collect();
            lp.a_matrix_.index_ = vec![0; n as usize];
            lp.a_matrix_.value_ = vec![1.; n as usize];
            lp.set_matrix_dimensions();
            let solution = HighsSolution::default();
            let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0);
            let mut data = HighsMipSolverData::new(&solver);
            data.progress.feastol = 1e-6;
            data.setup_propagation_rows(&lp);
            data.domains[0].setup_propagation(&solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, &data.row_side_magnitude, &data.row_coef_error, None);
            data.nodequeue.set_num_col(n);
            data.integral_cols = (0..n).collect();

            let mut localdom = HighsDomain::clone_boxed(data.get_domain(), data.locked_pools());
            for col in 0..length {
                localdom.change_bound_col(data.propagation(), HighsBoundType::kLower, col, 1., Reason::unspecified());
            }
            localdom.propagate(data.propagation());
            assert!(localdom.infeasible());
            let mut conflictpool = HighsConflictPool::new(5, 100);
            let mut globaldom = HighsDomain::clone_boxed(data.get_domain(), data.locked_pools());
            let mut pseudocost = HighsPseudocost::with_num_col(n, 8);
            localdom.conflict_analysis(data.search_inputs().conflict_inputs(), &mut conflictpool, &mut globaldom, &mut pseudocost);
            assert_eq!(conflictpool.get_num_conflicts(), if length == 900 { 1 } else { 0 });
        }
    }
}

impl<'a> ConflictSet<'a> {
    /// `ConflictSet(HighsDomain& localdom, const HighsDomain& globaldom)`.
    pub fn new(inputs: ConflictInputs<'a>, localdom: &'a HighsDomain, globaldom: &'a HighsDomain) -> Self {
        ConflictSet {
            inputs,
            localdom,
            globaldom,
            reason_side_frontier: Frontier::new(),
            reconvergence_frontier: Frontier::new(),
            resolve_queue: std::collections::BinaryHeap::new(),
            resolved_domain_changes: Vec::new(),
            resolve_buffer: Vec::new(),
        }
    }

    /// `conflictAnalysis(conflictPool, pseudocost)`.
    pub fn conflict_analysis(&mut self, conflictPool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) {
        let n = self.ld().domchgstack_.len();
        self.resolved_domain_changes.reserve(n);

        if !self.explain_infeasibility() {
            return;
        }
        if !self.score_resolved(pseudocost) {
            return;
        }

        let mut frontier = std::mem::take(&mut self.reason_side_frontier);
        for locdomchg in &self.resolved_domain_changes {
            Self::insert_into_frontier(&mut frontier, locdomchg);
        }
        self.reason_side_frontier = frontier;

        self.resolve_depths(conflictPool, pseudocost);
    }

    /// `conflictAnalysis(proofinds, proofvals, prooflen, proofrhs, conflictPool, pseudocost)`.
    pub fn conflict_analysis_proof(
        &mut self,
        proofinds: &[HighsInt],
        proofvals: &[f64],
        proofrhs: f64,
        conflictPool: &mut HighsConflictPool,
        pseudocost: &mut HighsPseudocost,
    ) {
        let n = self.ld().domchgstack_.len();
        self.resolved_domain_changes.reserve(n);

        let mut ninfmin: HighsInt = 0;
        let mut activitymin = HighsCDouble::default();
        self.gd().compute_min_activity(0, proofinds.len() as HighsInt, proofinds, proofvals, &mut ninfmin, &mut activitymin);
        if ninfmin != 0 {
            return;
        }

        if !self.explain_infeasibility_leq(proofinds, proofvals, proofrhs, f64::from(activitymin), 0.0) {
            return;
        }
        if !self.score_resolved(pseudocost) {
            return;
        }

        // `std::set::insert` of a range: the first entry of a position stays
        for ldc in &self.resolved_domain_changes {
            self.reason_side_frontier.entry(ldc.pos).or_insert(ldc.domchg);
        }

        self.resolve_depths(conflictPool, pseudocost);
    }

    #[inline]
    fn ld(&self) -> &'a HighsDomain {
        self.localdom
    }

    #[inline]
    fn gd(&self) -> &'a HighsDomain {
        self.globaldom
    }

    /// The activity of the other columns that `explainBoundChange*` need for the
    /// bound `domchg`, which is at most (`leq`: at least) the first number, the
    /// rounding error that the activity takes over from it, and the room that
    /// all reasons together may miss it by. None if the slack is undefined.
    ///
    /// `terms` are the rounding errors of the terms of the other columns when
    /// the bound changed, and `global_terms` the terms of all columns at the
    /// global bounds that the activity starts from.
    #[allow(clippy::too_many_arguments)]
    fn needed_activity(
        &self,
        domchg: &LocalDomChg,
        domchg_val: f64,
        rhs: f64,
        row_error: &RowError,
        terms: f64,
        global_terms: f64,
        is_conflict_cut: bool,
        leq: bool,
    ) -> Option<(f64, HighsCDouble, f64)> {
        let ld = self.ld();
        let col = domchg.domchg.column;
        let boundval = domchg.domchg.boundval;
        let is_continuous = ld.variable_type(col) == HighsVarType::kContinuous;
        let mut b0 = boundval;
        // the bound of a continuous variable is not relaxed: other rows can
        // multiply even a tiny difference
        if !is_continuous {
            // in case of an integral variable the bound was rounded and can be
            // relaxed by 1-feastol. We use 1 - 10 * feastol for numerical safety.
            if domchg.domchg.boundtype == HighsBoundType::kLower {
                b0 -= 1.0 - 10.0 * ld.feastol();
            } else {
                b0 += 1.0 - 10.0 * ld.feastol();
            }
        }

        // now multiply the bound constraint with the coefficient value in the
        // constraint to obtain b0
        b0 *= domchg_val;

        // compute the bound of M that is necessary
        let mut needed = rhs - b0;
        // as in propagate_row_upper and propagate_row_lower
        let mut slack = ld.explanation_slack(col, rhs, row_error, terms, domchg_val, boundval, is_conflict_cut);
        // M is a rounded activity, and all its terms count for its error, also
        // those of integers. The errors of the coefficients count at the global
        // bounds, since reasons are left out or relaxed. All reasons together made
        // the bound change, so only such an error can be missing then
        let mut all_reasons_room = 0.0;
        if is_continuous {
            let activity_error =
                kRowRoundingError * (global_terms + rhs.abs() + b0.abs()) + row_error.coef * (global_terms + b0.abs());
            slack += activity_error;
            all_reasons_room = 2.0 * activity_error;
        }
        // another cut in the slot can have a column whose bound was infinite when
        // the bound changed. An infinite slack turns M into NaN, and all reasons
        // would be left out
        if leq && !slack.is_finite() {
            return None;
        }
        // only the difference of M and the needed activity counts, so M takes a
        // rounding error of it that is larger than the tolerance
        let mut exact_bound = HighsCDouble::from(boundval);
        if !is_continuous {
            let sign = if domchg.domchg.boundtype == HighsBoundType::kLower { -1.0 } else { 1.0 };
            exact_bound += sign * (1.0 - 10.0 * ld.feastol());
        }
        let exact = rhs - exact_bound * domchg_val;
        let rounding_error = if leq {
            needed += slack;
            needed - (exact + slack)
        } else {
            needed -= slack;
            needed - (exact - slack)
        };
        Some((needed, rounding_error, all_reasons_room))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn explain_bound_change_geq(
        &mut self,
        current_frontier: &Frontier,
        domchg: &LocalDomChg,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
        maxAct: f64,
        row_error: RowError,
    ) -> bool {
        if maxAct == kHighsInf || maxAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        // get the coefficient value of the column for which we want to explain
        // the bound change
        let mut domchg_val = 0.0;
        let mut terms = 0.0;
        let mut global_terms = 0.0;
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = self.inputs.nodequeue;
        let mut m = HighsCDouble::from(maxAct);
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            global_terms += (vals[i] * if vals[i] > 0.0 { gd.col_upper_[cu] } else { gd.col_lower_[cu] }).abs();
            if col == domchg.domchg.column {
                domchg_val = vals[i];
                continue;
            }
            let exact_bound = ld.variable_type(col) != HighsVarType::kContinuous;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let ub = ld.get_col_upper_pos(col, domchg.pos, &mut cand.bound_pos);
                terms += HighsDomain::term_error(vals[i], ub, exact_bound);
                if gd.col_upper_[cu] <= ub || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_upper_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_upper_[cu]);
                    }
                    if cand.base_bound <= ub {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_upper_[cu];
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            } else {
                let lb = ld.get_col_lower_pos(col, domchg.pos, &mut cand.bound_pos);
                terms += HighsDomain::term_error(vals[i], lb, exact_bound);
                if gd.col_lower_[cu] >= lb || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != gd.col_lower_[cu] {
                        m += vals[i] * (HighsCDouble::from(cand.base_bound) - gd.col_lower_[cu]);
                    }
                    if cand.base_bound >= lb {
                        continue;
                    }
                } else {
                    cand.base_bound = gd.col_lower_[cu];
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            }
            self.resolve_buffer.push(cand);
        }

        if domchg_val == 0.0 {
            return false;
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // to explain the bound change we start from the bound constraint, multiply
        // it by the columns coefficient in the constraint. Then the bound
        // constraint is a0 * x0 >= b0 and the constraint a0 * x0 + \sum ai * xi >=
        // b. Let the max activity of \sum ai xi be M, then the constraint yields
        // the bound a0 * x0 >= b - M. If M is sufficiently small the bound
        // constraint is implied. Therefore we decrease M by updating it with the
        // stronger local bounds until M <= b - b0 holds.
        let Some((m_upper, rounding_error, all_reasons_room)) =
            self.needed_activity(domchg, domchg_val, rhs, &row_error, terms, global_terms, false, false)
        else {
            return false;
        };
        if rounding_error.abs() > ld.feastol() {
            m += rounding_error;
        }

        // M is the current residual activity initially
        let c = domchg.domchg.column as usize;
        if domchg_val < 0.0 {
            m -= HighsCDouble::from(domchg_val) * gd.col_lower_[c];
        } else {
            m -= HighsCDouble::from(domchg_val) * gd.col_upper_[c];
        }

        self.resolve_linear_geq(m, m_upper, vals, all_reasons_room)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn explain_bound_change_leq(
        &mut self,
        current_frontier: &Frontier,
        domchg: &LocalDomChg,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
        minAct: f64,
        is_conflict_cut: bool,
        row_error: RowError,
    ) -> bool {
        if minAct == -kHighsInf || minAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        // get the coefficient value of the column for which we want to explain
        // the bound change
        let mut domchg_val = 0.0;
        let mut terms = 0.0;
        let mut global_terms = 0.0;
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = self.inputs.nodequeue;
        let mut m = HighsCDouble::from(minAct);
        let (global_lower, global_upper) = gd.bounds();
        for (i, (&col, &val)) in inds.iter().zip(vals).enumerate() {
            let cu = col as usize;
            global_terms += (val * if val > 0.0 { global_lower[cu] } else { global_upper[cu] }).abs();
            if col == domchg.domchg.column {
                domchg_val = val;
                continue;
            }
            let exact_bound = ld.variable_type(col) != HighsVarType::kContinuous;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if val > 0.0 {
                let lb = ld.get_col_lower_pos(col, domchg.pos, &mut cand.bound_pos);
                terms += HighsDomain::term_error(val, lb, exact_bound);
                if global_lower[cu] >= lb || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != global_lower[cu] {
                        m += val * (HighsCDouble::from(cand.base_bound) - global_lower[cu]);
                    }
                    if cand.base_bound >= lb {
                        continue;
                    }
                } else {
                    cand.base_bound = global_lower[cu];
                }
                cand.delta = val * (lb - cand.base_bound);
                cand.prio = compute_prio(val, lb, global_lower[cu], nodequeue.num_nodes_up(col));
            } else {
                let ub = ld.get_col_upper_pos(col, domchg.pos, &mut cand.bound_pos);
                terms += HighsDomain::term_error(val, ub, exact_bound);
                if global_upper[cu] <= ub || cand.bound_pos == -1 {
                    continue;
                }
                if let Some(it) = current_frontier.get(&cand.bound_pos) {
                    cand.base_bound = it.boundval;
                    if cand.base_bound != global_upper[cu] {
                        m += val * (HighsCDouble::from(cand.base_bound) - global_upper[cu]);
                    }
                    if cand.base_bound <= ub {
                        continue;
                    }
                } else {
                    cand.base_bound = global_upper[cu];
                }
                cand.delta = val * (ub - cand.base_bound);
                cand.prio = compute_prio(val, ub, global_upper[cu], nodequeue.num_nodes_down(col));
            }
            self.resolve_buffer.push(cand);
        }

        if domchg_val == 0.0 {
            return false;
        }

        // The reason of a bound change names a cut by its slot in the pool. The cut
        // can have aged out since, and the slot can hold another one. That cut is
        // valid too, but it explains the bound only if it bounds the column on the
        // same side
        if (domchg_val > 0.0) != (domchg.domchg.boundtype == HighsBoundType::kUpper) {
            return false;
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // to explain the bound change we start from the bound constraint, multiply
        // it by the columns coefficient in the constraint. Then the bound
        // constraint is a0 * x0 <= b0 and the constraint a0 * x0 + \sum ai * xi <=
        // b. Let the min activity of \sum ai xi be M, then the constraint yields
        // the bound a0 * x0 <= b - M. If M is sufficiently large the bound
        // constraint is implied. Therefore we increase M by updating it with the
        // stronger local bounds until M >= b - b0 holds.
        let Some((m_lower, rounding_error, all_reasons_room)) =
            self.needed_activity(domchg, domchg_val, rhs, &row_error, terms, global_terms, is_conflict_cut, true)
        else {
            return false;
        };
        if rounding_error.abs() > ld.feastol() {
            m += rounding_error;
        }

        // M is the global residual activity initially
        let c = domchg.domchg.column as usize;
        if domchg_val < 0.0 {
            m -= HighsCDouble::from(domchg_val) * gd.col_upper_[c];
        } else {
            m -= HighsCDouble::from(domchg_val) * gd.col_lower_[c];
        }

        self.resolve_linear_leq(m, m_lower, vals, all_reasons_room)
    }

    pub fn resolve_linear_geq(&mut self, mut m: HighsCDouble, m_upper: f64, vals: &[f64], all_reasons_room: f64) -> bool {
        let ld = self.ld();
        self.resolved_domain_changes.clear();
        let mut covered = f64::from(m - m_upper);
        if covered > 0.0 {
            for reason_domchg in &self.resolve_buffer {
                let pos = reason_domchg.bound_pos;
                m += reason_domchg.delta;
                self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
                covered = f64::from(m - m_upper);
                if covered <= 0.0 {
                    break;
                }
            }

            // none of the reasons is relaxed if they miss by no more than the room
            if covered > all_reasons_room {
                return false;
            }

            if covered < -ld.feastol() {
                // there is room for relaxing bounds / dropping unneeded bound
                // changes from the explanation
                for k in (0..self.resolved_domain_changes.len()).rev() {
                    let reason_domchg = self.resolve_buffer[k];
                    let val = vals[reason_domchg.value_pos as usize];
                    let ResolveCandidate { delta, base_bound, .. } = reason_domchg;
                    let HighsDomainChange { boundval, column, boundtype } = self.resolved_domain_changes[k].domchg;
                    let is_continuous = ld.variable_type(column) == HighsVarType::kContinuous;
                    let relaxed = relaxed_bound(((m_upper - (m - delta)) / val) + base_bound, boundtype, is_continuous, ld.feastol());
                    let missed = m - delta - m_upper;
                    let is_lower = boundtype == HighsBoundType::kLower;

                    if if is_lower { relaxed - boundval >= -ld.feastol() } else { relaxed - boundval <= ld.feastol() } {
                        continue;
                    }
                    let distance = if is_lower { relaxed - base_bound } else { base_bound - relaxed };
                    if is_continuous && needed_near_base(distance, missed, ld.feastol()) {
                        continue;
                    }

                    self.resolved_domain_changes[k].domchg.boundval = relaxed;

                    // only drop if explanation stays valid without this entry
                    let at_base = if is_lower { relaxed - base_bound <= ld.epsilon() } else { relaxed - base_bound >= -ld.epsilon() };
                    if at_base && missed <= ld.feastol() {
                        // domain change can be fully removed from conflict
                        self.resolved_domain_changes.swap_remove(k);
                        m -= delta;
                    } else {
                        // bound can be relaxed
                        if !ld.walk_bound_chain(&mut self.resolved_domain_changes[k].pos, relaxed, if is_lower { 1 } else { -1 }) {
                            return false;
                        }
                        m += val * (HighsCDouble::from(relaxed) - boundval);
                    }

                    covered = f64::from(m - m_upper);
                    if covered >= -ld.feastol() {
                        break;
                    }
                }
                debug_assert!(covered <= ld.feastol());
            }
        }
        true
    }

    pub fn resolve_linear_leq(&mut self, mut m: HighsCDouble, m_lower: f64, vals: &[f64], all_reasons_room: f64) -> bool {
        let ld = self.ld();
        self.resolved_domain_changes.clear();
        let mut covered = f64::from(m - m_lower);
        if covered < 0.0 {
            for reason_domchg in &self.resolve_buffer {
                let pos = reason_domchg.bound_pos;
                m += reason_domchg.delta;
                self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
                covered = f64::from(m - m_lower);
                if covered >= 0.0 {
                    break;
                }
            }

            // as in resolve_linear_geq
            if covered < -all_reasons_room {
                return false;
            }

            if covered > ld.feastol() {
                // there is room for relaxing bounds / dropping unneeded bound
                // changes from the explanation
                for k in (0..self.resolved_domain_changes.len()).rev() {
                    let reason_domchg = self.resolve_buffer[k];
                    let val = vals[reason_domchg.value_pos as usize];
                    let ResolveCandidate { delta, base_bound, .. } = reason_domchg;
                    let HighsDomainChange { boundval, column, boundtype } = self.resolved_domain_changes[k].domchg;
                    let is_continuous = ld.variable_type(column) == HighsVarType::kContinuous;
                    let relaxed = relaxed_bound(((m_lower - (m - delta)) / val) + base_bound, boundtype, is_continuous, ld.feastol());
                    let is_lower = boundtype == HighsBoundType::kLower;

                    if if is_lower { relaxed - boundval >= -ld.feastol() } else { relaxed - boundval <= ld.feastol() } {
                        continue;
                    }
                    let distance = if is_lower { relaxed - base_bound } else { base_bound - relaxed };
                    if is_continuous && needed_near_base(distance, m_lower - (m - delta), ld.feastol()) {
                        continue;
                    }

                    self.resolved_domain_changes[k].domchg.boundval = relaxed;

                    // only drop if explanation stays valid without this entry
                    let at_base = if is_lower { relaxed - base_bound <= ld.epsilon() } else { relaxed - base_bound >= -ld.epsilon() };
                    if at_base && m - delta - m_lower >= -ld.feastol() {
                        // domain change can be fully removed from conflict
                        self.resolved_domain_changes.swap_remove(k);
                        m -= delta;
                    } else {
                        // bound can be relaxed
                        if !ld.walk_bound_chain(&mut self.resolved_domain_changes[k].pos, relaxed, if is_lower { 1 } else { -1 }) {
                            return false;
                        }
                        m += val * (HighsCDouble::from(relaxed) - boundval);
                    }

                    covered = f64::from(m - m_lower);
                    if covered <= ld.feastol() {
                        break;
                    }
                }
                debug_assert!(covered >= -ld.feastol());
            }
        }
        true
    }

    /// The error that presolve can have left in a model row, for any bounds that
    /// an explanation can end with. It starts from the local bounds and relaxes
    /// them, at most to the global ones, and the terms can be larger there
    fn row_error_at_any_bounds(&self, row: HighsInt, inds: &[HighsInt], vals: &[f64], min_activity: bool) -> RowError {
        let (ld, gd) = (self.ld(), self.gd());
        let mut error = ld.row_error(row);
        if error.coef == 0.0 {
            return error;
        }
        let mut terms = 0.0;
        for (&col, &val) in inds.iter().zip(vals) {
            let c = col as usize;
            let lower = (val > 0.0) == min_activity;
            let global_bound = if lower { gd.col_lower_[c] } else { gd.col_upper_[c] };
            let local_bound = if lower { ld.col_lower_[c] } else { ld.col_upper_[c] };
            terms += val.abs() * dmax(global_bound.abs(), local_bound.abs());
        }
        error.side += error.coef * terms;
        error
    }

    pub fn explain_infeasibility(&mut self) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        let reason = ld.infeasible_reason;
        match reason.type_ {
            Reason::kUnknown | Reason::kBranching => false,
            Reason::kConflictingBounds => {
                self.resolved_domain_changes.clear();
                let conflicting_bound_pos = reason.index;
                let ch = ld.domchgstack_[conflicting_bound_pos as usize];
                self.resolved_domain_changes.push(LocalDomChg { pos: conflicting_bound_pos, domchg: ch });
                let mut other_bound_pos: HighsInt = -1;
                if ch.boundtype == HighsBoundType::kLower {
                    ld.get_col_upper_pos(ch.column, conflicting_bound_pos, &mut other_bound_pos);
                } else {
                    ld.get_col_lower_pos(ch.column, conflicting_bound_pos, &mut other_bound_pos);
                }
                if other_bound_pos != -1 {
                    self.resolved_domain_changes
                        .push(LocalDomChg { pos: other_bound_pos, domchg: ld.domchgstack_[other_bound_pos as usize] });
                }
                true
            }
            Reason::kCliqueTable => {
                debug_assert!(false);
                false
            }
            Reason::kModelRowLower => {
                let row = reason.index;
                let (inds, vals) = ld.model.get_row(row);
                let max_act = gd.get_max_activity(row);
                let side_error = self.row_error_at_any_bounds(row, inds, vals, false).side;
                self.explain_infeasibility_geq(inds, vals, ld.model.row_lower_[row as usize], max_act, side_error)
            }
            Reason::kModelRowUpper => {
                let row = reason.index;
                let (inds, vals) = ld.model.get_row(row);
                let min_act = gd.get_min_activity(row);
                let side_error = self.row_error_at_any_bounds(row, inds, vals, true).side;
                self.explain_infeasibility_leq(inds, vals, ld.model.row_upper_[row as usize], min_act, side_error)
            }
            Reason::kObjective => {
                let (vals, rhs) = ld.obj_prop_.get_propagation_constraint(ld, self.inputs.propagation.state.upper_limit, ld.infeasible_pos, -1);
                let inds = ld.model.objective_function.get_objective_nonzeros();
                let vals = vals.as_slice();
                let mut ninfmin: HighsInt = 0;
                let mut min_act = HighsCDouble::default();
                gd.compute_min_activity(0, inds.len() as HighsInt, inds, vals, &mut ninfmin, &mut min_act);
                // This case should only happen when a globally unbounded column is
                // bounded in the local domain, e.g., by a branching choice in some
                // heuristic.
                if ninfmin > 0 {
                    return false;
                }
                self.explain_infeasibility_leq(inds, vals, rhs, f64::from(min_act), 0.0)
            }
            t => {
                let ncut = ld.cutpoolpropagation.len() as HighsInt;
                if t < ncut {
                    let cut_index = reason.index;
                    let rows = &ld.cutpoolpropagation[t as usize].rows;
                    let min_act = gd.min_cut_activity(rows, cut_index);
                    let pool = rows.read().unwrap();
                    let (inds, vals) = pool.matrix.cut_slice(cut_index);
                    self.explain_infeasibility_leq(inds, vals, pool.rhs[cut_index as usize], min_act, 0.0)
                } else {
                    ld.flush_pool_events();
                    let cpp = &ld.conflict_pool_propagation[(t - ncut) as usize];
                    if cpp.watches.lock().unwrap().conflict_flag_[reason.index as usize] & 8 != 0 {
                        return false;
                    }
                    let rows = cpp.rows.read().unwrap();
                    self.explain_infeasibility_conflict(rows.entries(reason.index))
                }
            }
        }
    }

    pub fn explain_infeasibility_conflict(&mut self, conflict: &[HighsDomainChange]) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        self.resolved_domain_changes.clear();
        for c in conflict {
            if gd.is_active(c) {
                continue;
            }
            let mut pos: HighsInt = -1;
            if c.boundtype == HighsBoundType::kLower {
                let lb = ld.get_col_lower_pos(c.column, ld.infeasible_pos, &mut pos);
                if pos == -1 || lb < c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, 1) {
                    return false;
                }
            } else {
                let ub = ld.get_col_upper_pos(c.column, ld.infeasible_pos, &mut pos);
                if pos == -1 || ub > c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, -1) {
                    return false;
                }
            }
            self.resolved_domain_changes.push(LocalDomChg { pos, domchg: *c });
        }
        true
    }

    pub fn explain_infeasibility_geq(&mut self, inds: &[HighsInt], vals: &[f64], rhs: f64, maxAct: f64, side_error: f64) -> bool {
        if maxAct == kHighsInf || maxAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut infeasible_pos = kHighsIInf;
        if ld.infeasible_ {
            infeasible_pos = ld.infeasible_pos;
        }
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = self.inputs.nodequeue;
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let ub = ld.get_col_upper_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_upper_[cu];
                if cand.base_bound <= ub || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            } else {
                let lb = ld.get_col_lower_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_lower_[cu];
                if cand.base_bound >= lb || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            }
            self.resolve_buffer.push(cand);
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // compute the lower bound of M that is necessary
        let m_upper = rhs - dmax(dmax(10.0, rhs.abs()) * ld.feastol(), side_error);

        debug_assert!(self.reason_side_frontier.is_empty());
        self.resolve_linear_geq(HighsCDouble::from(maxAct), m_upper, vals, 0.0)
    }

    pub fn explain_infeasibility_leq(&mut self, inds: &[HighsInt], vals: &[f64], rhs: f64, minAct: f64, side_error: f64) -> bool {
        if minAct == -kHighsInf || minAct.abs() > kHighsInvMacheps {
            return false;
        }
        let ld = self.ld();
        let gd = self.gd();
        let mut infeasible_pos = kHighsIInf;
        if ld.infeasible_ {
            infeasible_pos = ld.infeasible_pos;
        }
        self.resolve_buffer.reserve(inds.len());
        self.resolve_buffer.clear();
        let nodequeue = self.inputs.nodequeue;
        for i in 0..inds.len() {
            let col = inds[i];
            let cu = col as usize;
            let mut cand = ResolveCandidate { value_pos: i as HighsInt, ..Default::default() };
            if vals[i] > 0.0 {
                let lb = ld.get_col_lower_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_lower_[cu];
                if cand.base_bound >= lb || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (lb - cand.base_bound);
                cand.prio = compute_prio(vals[i], lb, gd.col_lower_[cu], nodequeue.num_nodes_up(col));
            } else {
                let ub = ld.get_col_upper_pos(col, infeasible_pos, &mut cand.bound_pos);
                cand.base_bound = gd.col_upper_[cu];
                if cand.base_bound <= ub || cand.bound_pos == -1 {
                    continue;
                }
                cand.delta = vals[i] * (ub - cand.base_bound);
                cand.prio = compute_prio(vals[i], ub, gd.col_upper_[cu], nodequeue.num_nodes_down(col));
            }
            self.resolve_buffer.push(cand);
        }

        pdqsort_by(&mut self.resolve_buffer, resolve_candidate_less);

        // compute the lower bound of M that is necessary
        let m_lower = rhs + dmax(dmax(10.0, rhs.abs()) * ld.feastol(), side_error);

        self.resolve_linear_leq(HighsCDouble::from(minAct), m_lower, vals, 0.0)
    }

    pub fn explain_bound_change(&mut self, current_frontier: &Frontier, domchg: LocalDomChg) -> bool {
        HighsWorkClock::add(Cost::kExplanation, 1);
        let ld = self.ld();
        let gd = self.gd();
        let reason = ld.domchgreason_[domchg.pos as usize];
        match reason.type_ {
            Reason::kUnknown | Reason::kBranching | Reason::kConflictingBounds => false,
            Reason::kCliqueTable => {
                let col = reason.index >> 1;
                let val = reason.index & 1;
                self.resolved_domain_changes.clear();
                let mut bound_pos: HighsInt = -1;
                if val != 0 {
                    ld.get_col_lower_pos(col, domchg.pos, &mut bound_pos);
                } else {
                    ld.get_col_upper_pos(col, domchg.pos, &mut bound_pos);
                }
                if bound_pos != -1 {
                    self.resolved_domain_changes.push(LocalDomChg { pos: bound_pos, domchg: ld.domchgstack_[bound_pos as usize] });
                }
                true
            }
            Reason::kModelRowLower => {
                let row = reason.index;
                let (inds, vals) = ld.model.get_row(row);
                let max_act = gd.get_max_activity(row);
                let row_error = if ld.variable_type(domchg.domchg.column) == HighsVarType::kContinuous {
                    ld.row_error(row)
                } else {
                    self.row_error_at_any_bounds(row, inds, vals, false)
                };
                self.explain_bound_change_geq(current_frontier, &domchg, inds, vals, ld.model.row_lower_[row as usize], max_act, row_error)
            }
            Reason::kModelRowUpper => {
                let row = reason.index;
                let (inds, vals) = ld.model.get_row(row);
                let min_act = gd.get_min_activity(row);
                let row_error = if ld.variable_type(domchg.domchg.column) == HighsVarType::kContinuous {
                    ld.row_error(row)
                } else {
                    self.row_error_at_any_bounds(row, inds, vals, true)
                };
                self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, ld.model.row_upper_[row as usize], min_act, false, row_error)
            }
            Reason::kObjective => {
                let (vals, rhs) = ld.obj_prop_.get_propagation_constraint(ld, self.inputs.propagation.state.upper_limit, domchg.pos, domchg.domchg.column);
                let inds = ld.model.objective_function.get_objective_nonzeros();
                let vals = vals.as_slice();
                let mut ninfmin: HighsInt = 0;
                let mut min_act = HighsCDouble::default();
                gd.compute_min_activity(0, inds.len() as HighsInt, inds, vals, &mut ninfmin, &mut min_act);
                // todo: treat case with a single infinite contribution
                if ninfmin > 0 {
                    return false;
                }
                self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, rhs, f64::from(min_act), false, RowError::default())
            }
            t => {
                let ncut = ld.cutpoolpropagation.len() as HighsInt;
                if t < ncut {
                    let cut_index = reason.index;
                    let rows = &ld.cutpoolpropagation[t as usize].rows;
                    let min_act = gd.min_cut_activity(rows, cut_index);
                    let pool = rows.read().unwrap();
                    let (inds, vals) = pool.matrix.cut_slice(cut_index);
                    let (rhs, is_conflict) = (pool.rhs[cut_index as usize], pool.is_conflict[cut_index as usize] != 0);
                    self.explain_bound_change_leq(current_frontier, &domchg, inds, vals, rhs, min_act, is_conflict, RowError::default())
                } else {
                    ld.flush_pool_events();
                    let cpp = &ld.conflict_pool_propagation[(t - ncut) as usize];
                    if cpp.watches.lock().unwrap().conflict_flag_[reason.index as usize] & 8 != 0 {
                        return false;
                    }
                    let rows = cpp.rows.read().unwrap();
                    self.explain_bound_change_conflict(&domchg, rows.entries(reason.index))
                }
            }
        }
    }

    pub fn explain_bound_change_conflict(&mut self, locdomchg: &LocalDomChg, conflict: &[HighsDomainChange]) -> bool {
        let ld = self.ld();
        let gd = self.gd();
        self.resolved_domain_changes.clear();
        let domchg = ld.flip(&locdomchg.domchg);
        let mut found_domchg = false;
        for c in conflict {
            if !found_domchg && c.column == domchg.column && c.boundtype == domchg.boundtype {
                if c.boundtype == HighsBoundType::kLower {
                    if c.boundval <= domchg.boundval {
                        found_domchg = true;
                        continue;
                    }
                } else if c.boundval >= domchg.boundval {
                    found_domchg = true;
                    continue;
                }
            }
            if gd.is_active(c) {
                continue;
            }
            let mut pos: HighsInt = -1;
            if c.boundtype == HighsBoundType::kLower {
                let lb = ld.get_col_lower_pos(c.column, locdomchg.pos - 1, &mut pos);
                if pos == -1 || lb < c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, 1) {
                    return false;
                }
            } else {
                let ub = ld.get_col_upper_pos(c.column, locdomchg.pos - 1, &mut pos);
                if pos == -1 || ub > c.boundval {
                    return false;
                }
                if !ld.walk_bound_chain(&mut pos, c.boundval, -1) {
                    return false;
                }
            }
            self.resolved_domain_changes.push(LocalDomChg { pos, domchg: ld.domchgstack_[pos as usize] });
        }
        found_domchg
    }

    pub fn resolvable(&self, dom_chg_pos: HighsInt) -> bool {
        !matches!(self.ld().domchgreason_[dom_chg_pos as usize].type_, Reason::kBranching | Reason::kUnknown)
    }

    /// `insertIntoFrontier`: true if the position was new. The frontier is
    /// ordered by stack position only, so if an entry for the same position
    /// already exists, keep the stronger of the two relaxed bounds.
    pub fn insert_into_frontier(frontier: &mut Frontier, locdomchg: &LocalDomChg) -> bool {
        match frontier.entry(locdomchg.pos) {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(locdomchg.domchg);
                true
            }
            std::collections::btree_map::Entry::Occupied(mut e) => {
                let bound = &mut e.get_mut().boundval;
                if locdomchg.domchg.boundtype == HighsBoundType::kLower {
                    *bound = dmax(*bound, locdomchg.domchg.boundval);
                } else if locdomchg.domchg.boundval < *bound {
                    // std::min(bound, new): `bound` unless `new < bound`
                    *bound = locdomchg.domchg.boundval;
                }
                false
            }
        }
    }

    pub fn resolve_depth(
        &mut self,
        frontier: &mut Frontier,
        mut depth_level: HighsInt,
        stop_size: HighsInt,
        pseudocost: &mut HighsPseudocost,
        min_resolve: HighsInt,
        increase_conflict_score: bool,
    ) -> HighsInt {
        let ld = self.ld();
        self.resolve_queue.clear();
        let start_pos = if depth_level == 0 { 0 } else { ld.branch_pos_[depth_level as usize - 1] + 1 };
        while depth_level < ld.branch_pos_.len() as HighsInt {
            let branch_pos = ld.branch_pos_[depth_level as usize] as usize;
            if ld.domchgstack_[branch_pos].boundval != ld.prevboundval_[branch_pos].0 {
                break;
            }
            depth_level += 1;
        }

        let mut empty = true;
        let range: Vec<HighsInt> = if depth_level == ld.branch_pos_.len() as HighsInt {
            frontier.range(start_pos..).map(|(&p, _)| p).collect()
        } else {
            let end = ld.branch_pos_[depth_level as usize];
            if end < start_pos { Vec::new() } else { frontier.range(start_pos..=end).map(|(&p, _)| p).collect() }
        };
        for p in range {
            empty = false;
            if self.resolvable(p) {
                self.resolve_queue.push(p);
            }
        }

        if empty {
            return -1;
        }

        let mut num_resolved: HighsInt = 0;

        while self.resolve_queue.len() as HighsInt > stop_size || (!self.resolve_queue.is_empty() && num_resolved < min_resolve) {
            let pos = self.resolve_queue.pop().unwrap();
            let ldc = LocalDomChg { pos, domchg: frontier[&pos] };
            if !self.explain_bound_change(frontier, ldc) {
                continue;
            }

            num_resolved += 1;
            frontier.remove(&pos);
            for k in 0..self.resolved_domain_changes.len() {
                let i = self.resolved_domain_changes[k];
                if Self::insert_into_frontier(frontier, &i) {
                    if increase_conflict_score {
                        let ch = ld.domchgstack_[i.pos as usize];
                        if ch.boundtype == HighsBoundType::kLower {
                            pseudocost.increase_conflict_score_up(ch.column);
                        } else {
                            pseudocost.increase_conflict_score_down(ch.column);
                        }
                    }
                    if i.pos >= start_pos && self.resolvable(i.pos) {
                        self.resolve_queue.push(i.pos);
                    }
                }
            }
        }

        num_resolved
    }

    pub fn compute_cuts(&mut self, depth_level: HighsInt, conflict_pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) -> HighsInt {
        let ld = self.ld();
        let mut frontier = std::mem::take(&mut self.reason_side_frontier);
        let min_resolve = if depth_level == ld.branch_pos_.len() as HighsInt { 1 } else { 0 };
        let num_resolved = self.resolve_depth(&mut frontier, depth_level, 1, pseudocost, min_resolve, true);
        self.reason_side_frontier = frontier;
        if num_resolved == -1 {
            return -1;
        }
        let mut num_conflicts: HighsInt = 0;
        if num_resolved > 0 {
            // add conflict cut
            HighsDebugSol.check_conflict_reason_frontier(&self.reason_side_frontier, &ld.domchgstack_);
            num_conflicts += HighsInt::from(conflict_pool.add_conflict_cut(ld, &self.reason_side_frontier));
        }

        // if the queue size is 1 then we have a resolvable UIP that is not the
        // branch vertex
        if self.resolve_queue.len() == 1 {
            let uip_pos = self.resolve_queue.pop().unwrap();
            let uip = LocalDomChg { pos: uip_pos, domchg: self.reason_side_frontier[&uip_pos] };
            self.resolve_queue.clear();

            // compute the UIP reconvergence cut
            let mut frontier = std::mem::take(&mut self.reconvergence_frontier);
            frontier.clear();
            frontier.insert(uip.pos, uip.domchg);
            let num_resolved = self.resolve_depth(&mut frontier, depth_level, 0, pseudocost, 0, false);

            if num_resolved > 0 && !frontier.contains_key(&uip.pos) {
                num_conflicts += HighsInt::from(conflict_pool.add_reconvergence_cut(ld, &frontier, &uip.domchg));
            }
            self.reconvergence_frontier = frontier;
        }

        num_conflicts
    }

    /// The loop over the depth levels both `conflictAnalysis` end with.
    fn resolve_depths(&mut self, conflict_pool: &mut HighsConflictPool, pseudocost: &mut HighsPseudocost) {
        let ld = self.ld();
        HighsDebugSol.check_conflict_reason_frontier(&self.reason_side_frontier, &ld.domchgstack_);

        let mut num_conflicts: HighsInt = 0;
        let mut last_depth = ld.branch_pos_.len() as HighsInt;
        let mut curr_depth = last_depth;
        while curr_depth >= 0 {
            if curr_depth > 0 {
                // skip redundant branching changes which are just added for
                // symmetry handling
                let branchpos = ld.branch_pos_[curr_depth as usize - 1] as usize;
                if ld.domchgstack_[branchpos].boundval == ld.prevboundval_[branchpos].0 {
                    last_depth -= 1;
                    curr_depth -= 1;
                    continue;
                }
            }
            let num_new_conflicts = self.compute_cuts(curr_depth, conflict_pool, pseudocost);
            // if the depth level was empty, do not consider it
            if num_new_conflicts == -1 {
                last_depth -= 1;
                curr_depth -= 1;
                continue;
            }

            num_conflicts += num_new_conflicts;
            // if no conflict was found in the first non-empty depth level we stop
            // here
            if num_conflicts == 0 {
                break;
            }
            // if no conflict was found in this depth level and all conflicts of
            // the first 5 non-empty depth levels are generated we stop here
            if last_depth - curr_depth >= 4 && num_new_conflicts == 0 {
                break;
            }
            curr_depth -= 1;
        }

        // if we stopped in the highest non-empty depth it means no conflicts
        // where added yet. We want to at least add the current conflict frontier
        // as it means the bound change leading to infeasibility was the last
        // branching itself and hence should have been propagated in the previous
        // depth but was not, e.g. because the threshold for an integral variable
        // was not reached.
        if curr_depth == last_depth {
            conflict_pool.add_conflict_cut(ld, &self.reason_side_frontier);
        }
    }

    /// The conflict weight and scores both `conflictAnalysis` add; false if the
    /// explanation is too long to go on.
    fn score_resolved(&mut self, pseudocost: &mut HighsPseudocost) -> bool {
        pseudocost.increase_conflict_weight();
        for locdomchg in &self.resolved_domain_changes {
            if locdomchg.domchg.boundtype == HighsBoundType::kLower {
                pseudocost.increase_conflict_score_up(locdomchg.domchg.column);
            } else {
                pseudocost.increase_conflict_score_down(locdomchg.domchg.column);
            }
        }
        !self.explanation_too_long()
    }

    /// Whether what explains a bound change or an infeasibility is too long to
    /// learn from
    fn explanation_too_long(&self) -> bool {
        let len = self.resolved_domain_changes.len();
        len > kMaxConflictLen as usize || 10 * len > 1000 + 3 * self.inputs.num_integral
    }
}

/// `std::max(a, b)` for doubles: `a` unless `a < b`.
#[inline]
fn dmax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min(a, b)` for doubles: `a` unless `b < a`.
#[inline]
fn dmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max({a, b, c})`: the first largest.
#[inline]
fn dmax3(a: f64, b: f64, c: f64) -> f64 {
    let mut m = a;
    if m < b {
        m = b;
    }
    if m < c {
        m = c;
    }
    m
}

fn bound_range(upper_bound: f64, lower_bound: f64, tolerance: f64, var_type: HighsVarType) -> f64 {
    // the range is infinite if one of the bounds is infinite
    if lower_bound <= -kHighsInf || upper_bound >= kHighsInf {
        return kHighsInf;
    }
    let range = upper_bound - lower_bound;
    range - if var_type == HighsVarType::kContinuous { dmax(0.3 * range, 1000.0 * tolerance) } else { tolerance }
}

fn activity_contribution_min(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if ub == kHighsInf {
            return HighsCDouble::from(-kHighsInf);
        }
        HighsCDouble::product(ub, coef)
    } else {
        if lb == -kHighsInf {
            return HighsCDouble::from(-kHighsInf);
        }
        HighsCDouble::product(lb, coef)
    }
}

fn activity_contribution_max(coef: f64, lb: f64, ub: f64) -> HighsCDouble {
    if coef < 0.0 {
        if lb == -kHighsInf {
            return HighsCDouble::from(kHighsInf);
        }
        HighsCDouble::product(lb, coef)
    } else {
        if ub == kHighsInf {
            return HighsCDouble::from(kHighsInf);
        }
        HighsCDouble::product(ub, coef)
    }
}

/// The change of a bound, by which an activity changes with a coefficient of 1.
/// A bound that is infinite before or after the change counts as 0.
#[inline]
fn bound_step(oldbound: f64, newbound: f64, inf: f64) -> HighsCDouble {
    if oldbound == inf {
        return HighsCDouble::from(newbound);
    }
    if newbound == inf {
        return HighsCDouble::from(-oldbound);
    }
    HighsCDouble::from(newbound) - HighsCDouble::from(oldbound)
}

/// By how many infinite contributions the change of a bound changes an activity
#[inline]
fn added_infs(oldbound: f64, newbound: f64, inf: f64) -> HighsInt {
    if oldbound == inf {
        -1
    } else if newbound == inf {
        1
    } else {
        0
    }
}

/// Whether a binary column is fixed at the other bound or released from it
#[inline]
fn is_flip(oldbound: f64, newbound: f64) -> bool {
    (oldbound == 0.0 && newbound == 1.0) || (oldbound == 1.0 && newbound == 0.0)
}

/// Propagation asks this for many terms, and a cast is cheaper than a call of
/// round. From 2^53 on, a double can stand for another integer
#[inline]
fn is_integer(x: f64) -> bool {
    x.abs() < 9007199254740992.0 && x == (x as i64) as f64
}

/// `isMissNegligible`: whether a row side that is missed by the given amount is
/// redundant. Allow only rounding errors: a column fixed because the row is
/// redundant stays in the row, and propagating the row can then cut off feasible
/// points
#[inline]
fn is_miss_negligible(miss: HighsCDouble, side: f64, feastol: f64) -> bool {
    miss <= dmin(feastol, 5e-15 * dmax(1.0, side.abs()))
}

/// The room that a row leaves its entries: the distance from its smallest
/// activity to its upper side, or from its largest to its lower side. Taken a
/// little too small, so that `fits_in_row` holds in exact arithmetic. If the row
/// misses its side, the room is negative and no entry fits. None fits either if
/// an activity passed the largest double, which leaves the distance undefined
#[inline]
fn room_in_row(distance: HighsCDouble) -> f64 {
    let room = (1.0 - kHighsTiny) * f64::from(distance);
    if room.is_nan() { -kHighsInf } else { room }
}

/// Whether the column can move over its whole range within the room of the row.
/// Then the row tightens no bound of it, and one product has shown that before
/// any exact arithmetic. If one entry can move without limit, the others tighten
/// nothing either, and that one doesn't fit
#[inline]
fn fits_in_row(val: f64, lb: f64, ub: f64, room: f64) -> bool {
    val.abs() * (ub - lb) <= room
}

/// Whether a new bound is neither too large nor undefined
#[inline]
fn is_usable_bound(boundval: HighsCDouble, feastol: f64) -> bool {
    boundval.abs() * kHighsTiny <= feastol
}

/// Whether a reason is needed, but by less than the tolerance from its base
/// bound. That happens to the bound of a continuous column. Without the reason
/// the row misses by a tiny amount, but the rows that use the explained bound
/// can multiply that. So the reason keeps the bound it has: it is not left out,
/// and it is not relaxed to a bound that says nothing
fn needed_near_base(distance: f64, missed: HighsCDouble, feastol: f64) -> bool {
    missed > 0.0 && distance <= feastol
}

/// The bound that a relaxed reason needs, as a double, and as an integer if its
/// column is integral. For a large bound the rounding to a double can lose more
/// than the tolerance. A bound just below a large integer becomes that integer,
/// and the explanation would hold where the row is met. Then the bound moves on
fn relaxed_bound(needed: HighsCDouble, boundtype: HighsBoundType, is_continuous: bool, feastol: f64) -> f64 {
    let step = if is_continuous { 0.0 } else { 1.0 };
    let mut bound = f64::from(needed);
    if boundtype == HighsBoundType::kLower {
        if !is_continuous {
            bound = bound.quick_ceil();
        }
        if needed - bound > feastol {
            bound = dmax(bound + step, bound.next_up());
        }
    } else {
        if !is_continuous {
            bound = bound.quick_floor();
        }
        if bound - needed > feastol {
            bound = dmin(bound - step, bound.next_down());
        }
    }
    bound
}

fn compute_delta(val: f64, oldbound: f64, newbound: f64, inf: f64, numinfs: &mut HighsInt) -> HighsCDouble {
    // Fixing or releasing a binary variable contributes the coefficient exactly.
    if oldbound == 0.0 && newbound == 1.0 {
        return HighsCDouble::from(val);
    }
    if oldbound == 1.0 && newbound == 0.0 {
        return HighsCDouble::from(-val);
    }

    if oldbound == inf {
        *numinfs -= 1;
        HighsCDouble::from(newbound) * val
    } else if newbound == inf {
        *numinfs += 1;
        HighsCDouble::from(-oldbound) * val
    } else {
        (HighsCDouble::from(newbound) - HighsCDouble::from(oldbound)) * val
    }
}

/// `ObjectivePropagation::ObjectiveContributionTree`: the tree of the columns
/// of one clique partition, by largest contribution first. Borrow the tree
/// only between bound changes, since each change can update its links.
struct ObjectiveContributionTree<'a> {
    op: &'a mut ObjectivePropagation,
    partition: usize,
}

impl<'a> ObjectiveContributionTree<'a> {
    fn new(op: &'a mut ObjectivePropagation, partition: HighsInt) -> Self {
        ObjectiveContributionTree { op, partition: partition as usize }
    }
}

impl RbTree for ObjectiveContributionTree<'_> {
    type Key = (f64, HighsInt);
    type Link = HighsInt;

    fn root_node(&self) -> HighsInt {
        self.op.contribution_partition_sets[self.partition].0
    }
    fn set_root_node(&mut self, root: HighsInt) {
        self.op.contribution_partition_sets[self.partition].0 = root
    }
    fn get_rb_tree_links(&self, node: HighsInt) -> &RbTreeLinks<HighsInt> {
        &self.op.objective_lower_contributions[node as usize].links
    }
    fn get_rb_tree_links_mut(&mut self, node: HighsInt) -> &mut RbTreeLinks<HighsInt> {
        &mut self.op.objective_lower_contributions[node as usize].links
    }
    fn get_key(&self, node: HighsInt) -> (f64, HighsInt) {
        let c = &self.op.objective_lower_contributions[node as usize];
        (-c.contribution, c.col)
    }
    fn cached_first(&self) -> Option<HighsInt> {
        Some(self.op.contribution_partition_sets[self.partition].1)
    }
    fn set_cached_first(&mut self, first: HighsInt) {
        self.op.contribution_partition_sets[self.partition].1 = first
    }
}

#[inline]
fn compute_prio(val: f64, bound: f64, globalbound: f64, numnodes: i64) -> f64 {
    (val * (bound - globalbound) * ((1 + numnodes) as f64)).abs()
}

/// `ResolveCandidate::operator<`.
#[inline]
fn resolve_candidate_less(a: &ResolveCandidate, b: &ResolveCandidate) -> bool {
    if a.prio > b.prio {
        return true;
    }
    if b.prio > a.prio {
        return false;
    }
    a.bound_pos < b.bound_pos
}
