//! Port of `mip/HighsCutPool.h` and `mip/HighsCutPool.cpp`.
#![forbid(unsafe_code)]
use crate::ext::pdqsort::pdqsort::{pdqsort_branchless_by, pdqsort_by};
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::{HighsHashHelpers, HighsHashTable};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_domain::{HighsDomain, Registrations};
use crate::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::util::highs_int::HighsInt;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicI16, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

// The LP borrows slices directly from the pool. Domains share a separate
// column index, updated in the same order, without borrowing the LP's rows.
pub(super) struct CutRows {
    pub matrix: HighsDynamicRowMatrix,
    pub rhs: Vec<f64>,
    /// `cutIsConflict`, for propagation and the explanation of a bound change
    pub is_conflict: Vec<u8>,
    pub resets: Mutex<Vec<(HighsInt, bool)>>,
}

#[derive(Clone)]
pub(super) enum CutEvent {
    Added { cut: HighsInt, propagate: bool, indices: Arc<[HighsInt]>, values: Arc<[f64]>, rhs: f64 },
    Deleted { cut: HighsInt, propagation_only: bool },
}

#[derive(Clone, Debug, Default)]
pub struct HighsCutSet {
    pub cutindices: Vec<HighsInt>,
    pub cutpools: Vec<HighsInt>,
    pub ar_start_: Vec<HighsInt>,
    pub ar_index_: Vec<HighsInt>,
    pub ar_value_: Vec<f64>,
    /// Currently only ever contains -kHighsInf
    pub lower_: Vec<f64>,
    pub upper_: Vec<f64>,
}

impl HighsCutSet {
    pub fn num_cuts(&self) -> HighsInt {
        self.cutindices.len() as HighsInt
    }

    pub fn resize(&mut self, nnz: HighsInt) {
        let ncuts = self.num_cuts() as usize;
        self.lower_.resize(ncuts, -kHighsInf);
        self.upper_.resize(ncuts, 0.0);
        self.ar_start_.resize(ncuts + 1, 0);
        self.ar_index_.resize(nnz as usize, 0);
        self.ar_value_.resize(nnz as usize, 0.0);
    }

    pub fn clear(&mut self) {
        self.cutindices.clear();
        self.cutpools.clear();
        self.upper_.clear();
        self.ar_start_.clear();
        self.ar_index_.clear();
        self.ar_value_.clear();
    }

    pub fn empty(&self) -> bool {
        self.cutindices.is_empty()
    }
}

/// A cut copied out of its pool, which can outlive it there
#[derive(Clone, Debug, Default)]
pub struct HighsCutCopy {
    pub index: Vec<HighsInt>,
    pub value: Vec<f64>,
    pub rhs: f64,
    pub integral: bool,
    pub conflict: bool,
}

/// A violated cut, for the choice among the cuts of several pools
#[derive(Clone, Copy, Debug, Default)]
pub struct HighsCutCandidate {
    pub score: f64,
    pub pool: HighsInt,
    pub cut: HighsInt,
}

/// The cuts that separate() has chosen, by column. Most of them share no column
/// with a candidate, and going through its columns finds those that do
struct ChosenCuts {
    /// For each column, the numbers of the chosen cuts and their coefficients
    entries: Vec<Vec<(HighsInt, f64)>>,
    normalization: Vec<f64>,
    /// Zero for all cuts between two calls of any_parallel()
    product: Vec<f64>,
    met: Vec<HighsInt>,
}

impl ChosenCuts {
    fn new(num_col: HighsInt) -> Self {
        ChosenCuts { entries: vec![Vec::new(); num_col as usize], normalization: Vec::new(), product: Vec::new(), met: Vec::new() }
    }

    fn add(&mut self, pool: &HighsCutPool, cut: HighsInt) {
        let (index, value) = pool.get_cut(cut);
        let number = self.product.len() as HighsInt;
        for (&col, &val) in index.iter().zip(value) {
            self.entries[col as usize].push((number, val));
        }
        self.normalization.push(pool.get_row_normalization(cut));
        self.product.push(0.0);
    }

    /// The number of entries that the chosen cuts have in the columns of a cut
    fn num_shared(&self, pool: &HighsCutPool, cut: HighsInt) -> i64 {
        pool.get_cut(cut).0.iter().map(|&col| self.entries[col as usize].len() as i64).sum()
    }

    /// Whether get_parallelism() of a chosen cut and this one is above the
    /// limit. The products are summed up in the same order as there
    fn any_parallel(&mut self, pool: &HighsCutPool, cut: HighsInt, limit: f64) -> bool {
        let (index, value) = pool.get_cut(cut);
        for (&col, &val) in index.iter().zip(value) {
            for &(number, coef) in &self.entries[col as usize] {
                let product = &mut self.product[number as usize];
                if *product == 0.0 {
                    self.met.push(number);
                }
                *product += coef * val;
            }
        }
        let normalization = pool.get_row_normalization(cut);
        let mut parallel = false;
        for &number in &self.met {
            let n = number as usize;
            if self.product[n] * self.normalization[n] * normalization > limit {
                parallel = true;
            }
            self.product[n] = 0.0;
        }
        self.met.clear();
        parallel
    }
}

pub struct HighsCutPool {
    pub matrix_: HighsDynamicRowMatrix,
    pub rhs_: Vec<f64>,
    pub ages_: Vec<i16>,
    /// `std::deque<std::atomic<int16_t>>`
    pub num_lps_: Vec<AtomicI16>,
    /// Was the cut propagated?
    pub age_reset_while_locked_: Vec<AtomicU8>,
    /// Has the cut been globally synced?
    pub has_synced_: Vec<u8>,
    pub rownormalization_: Vec<f64>,
    pub maxabscoef_: Vec<f64>,
    pub rowintegral: Vec<u8>,
    /// Was the cut derived from a conflict?
    pub is_conflict_: Vec<u8>,
    /// Id of the cut in a slot, from `HighsLpRelaxation::take_row_ids`: an LP
    /// row added from the slot carries it, and a reused slot gets a new one
    pub ids_: Vec<u64>,
    /// The copy that `copy_cut` has given out of the cut in a slot
    copies_: Vec<OnceLock<Arc<HighsCutCopy>>>,
    /// `options.mip_warm_install`, set for the global pool alone. Only with it
    /// are slot_of_id_ and aliases_ filled (`mapIds` in the C++)
    pub warm_install: bool,
    /// The slot holding the cut of an id, which is the slot's own id or that of
    /// a worker pool's cut synced into it, with the slot's id when the entry was
    /// made to detect reuse
    slot_of_id_: HighsHashTable<u64, (HighsInt, u64)>,
    aliases_: Vec<Vec<u64>>,
    /// `std::unordered_multimap<uint64_t, HighsInt>`. Only looked up by key
    /// (`equal_range`) and erased by (key, cut), so its iteration order never
    /// reaches the result; each key keeps its cuts in the order in
    /// which libstdc++ visits them: the last inserted first.
    pub hash_to_cut_map: HashMap<u64, Vec<HighsInt>>,
    pub(super) propagation_domains: Arc<Registrations<CutEvent>>,
    pub(super) rows: Arc<RwLock<CutRows>>,
    /// The linked rows in the order in which they lose propagation: the oldest
    /// first, and of equal age the higher slot. A row's key is the time at which
    /// its age was 0, so that aging every row moves none of them.
    pub prop_rows: BTreeSet<(HighsInt, HighsInt)>,
    /// passes that aged the pool
    age_clock_: HighsInt,
    /// key of the cut in hash_to_cut_map
    hash_: Vec<u64>,

    pub best_observed_score: f64,
    pub min_score_factor: f64,
    pub min_density_lim: f64,

    pub agelim_: HighsInt,
    pub softlimit_: HighsInt,
    pub num_lp_cuts: HighsInt,
    pub num_prop_nzs: HighsInt,
    pub num_prop_rows: HighsInt,
    pub age_distribution: Vec<HighsInt>,
    pub sort_buffer: Vec<(HighsInt, f64)>,

    /// the cuts that this sync has added
    synced_cuts_: Vec<HighsInt>,

    pub index_: HighsInt,
}

impl HighsCutPool {
    pub fn new(ncols: HighsInt, agelim: HighsInt, softlimit: HighsInt, index: HighsInt) -> Self {
        HighsCutPool {
            matrix_: HighsDynamicRowMatrix::new(ncols),
            rhs_: Vec::new(),
            ages_: Vec::new(),
            num_lps_: Vec::new(),
            age_reset_while_locked_: Vec::new(),
            has_synced_: Vec::new(),
            rownormalization_: Vec::new(),
            maxabscoef_: Vec::new(),
            rowintegral: Vec::new(),
            is_conflict_: Vec::new(),
            ids_: Vec::new(),
            copies_: Vec::new(),
            warm_install: false,
            slot_of_id_: HighsHashTable::default(),
            aliases_: Vec::new(),
            hash_to_cut_map: HashMap::new(),
            propagation_domains: Registrations::new(),
            rows: Arc::new(RwLock::new(CutRows {
                matrix: HighsDynamicRowMatrix::new(ncols),
                rhs: Vec::new(),
                is_conflict: Vec::new(),
                resets: Mutex::default(),
            })),
            prop_rows: BTreeSet::new(),
            age_clock_: 0,
            hash_: Vec::new(),
            best_observed_score: 0.0,
            min_score_factor: 0.9,
            min_density_lim: 0.1 * ncols as f64,
            agelim_: agelim,
            softlimit_: softlimit,
            num_lp_cuts: 0,
            num_prop_nzs: 0,
            num_prop_rows: 0,
            age_distribution: vec![0; agelim.max(1) as usize + 1],
            sort_buffer: Vec::new(),
            synced_cuts_: Vec::new(),
            index_: index,
        }
    }

    pub fn get_matrix(&self) -> &HighsDynamicRowMatrix {
        &self.matrix_
    }

    pub fn get_rhs(&self) -> &Vec<f64> {
        &self.rhs_
    }

    pub fn get_cut_id(&self, cut: HighsInt) -> u64 {
        self.ids_[cut as usize]
    }

    /// Whether the slot holds the cut with this id
    pub fn holds_cut(&self, cut: HighsInt, id: u64) -> bool {
        (cut as usize) < self.ids_.len() && self.ids_[cut as usize] == id && self.rhs_[cut as usize] != kHighsInf
    }

    /// With mip_warm_install, in the global pool: the slot holding the cut with
    /// this id, its own or a worker pool's synced into it, or -1
    pub fn find_cut(&self, id: u64) -> HighsInt {
        match self.slot_of_id_.find(&id) {
            Some(&(cut, slot_id)) if self.holds_cut(cut, slot_id) => cut,
            _ => -1,
        }
    }

    /// Rows in an LP, of age -1, come last
    fn prop_key(&self, cut: HighsInt, age: HighsInt) -> (HighsInt, HighsInt) {
        (if age < 0 { kHighsIInf } else { self.age_clock_ - age }, -cut)
    }

    fn move_prop_row(&mut self, cut: HighsInt, old_age: HighsInt, new_age: HighsInt) {
        if !self.matrix_.columns_linked(cut) {
            return;
        }
        let (old, new) = (self.prop_key(cut, old_age), self.prop_key(cut, new_age));
        self.prop_rows.remove(&old);
        self.prop_rows.insert(new);
    }

    fn age(&self, cut: HighsInt) -> HighsInt {
        self.ages_[cut as usize] as HighsInt
    }

    /// Book a cut added to an LP outside separate(). Workers book the cuts of
    /// the shared pool with [`Self::share_lp_cut`] instead.
    pub fn cut_added_to_lp(&mut self, cut: HighsInt) {
        self.apply_age_resets();
        self.share_lp_cut(cut);
        let age = self.age(cut);
        if age < 0 {
            return;
        }
        self.age_distribution[age as usize] -= 1;
        self.num_lp_cuts += 1;
        self.move_prop_row(cut, age, -1);
        self.ages_[cut as usize] = -1;
    }

    /// `cutAddedToLp(cut, thread_safe = true)`: the cut gets its age at the
    /// next sync.
    pub(super) fn share_lp_cut(&self, cut: HighsInt) {
        self.num_lps_[cut as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// `isDuplicate`: the slot of the cut that this one is parallel to.
    pub fn find_duplicate(&self, hash: u64, norm: f64, Rindex: &[HighsInt], Rvalue: &[f64]) -> Option<HighsInt> {
        let range = self.hash_to_cut_map.get(&hash)?;
        let arvalue = self.matrix_.get_ar_value();
        let arindex = self.matrix_.get_ar_index();
        let rlen = Rindex.len();
        for &rowindex in range {
            let start = self.matrix_.get_row_start(rowindex) as usize;
            let end = self.matrix_.get_row_end(rowindex) as usize;
            if end - start != rlen {
                continue;
            }
            if Rindex == &arindex[start..end] {
                let mut dotprod = 0.0;
                for i in 0..rlen {
                    dotprod += Rvalue[i] * arvalue[start + i];
                }
                let parallelism = dotprod * self.rownormalization_[rowindex as usize] * norm;
                if parallelism >= 1.0 - 1e-6 {
                    return Some(rowindex);
                }
            }
        }
        None
    }

    // Propagation only borrows the pool. Apply serial requests before the
    // next operation on ages, including selection of rows to unlink. Parallel
    // requests still reach the original atomic flags for worker sync.
    fn apply_age_resets(&mut self) {
        let resets = std::mem::take(&mut *self.rows.read().unwrap().resets.lock().unwrap());
        for (cut, thread_safe) in resets {
            self.reset_age(cut, thread_safe);
        }
    }

    pub fn reset_age(&mut self, cut: HighsInt, thread_safe: bool) {
        let c = cut as usize;
        if self.ages_[c] > 0 {
            if thread_safe {
                self.age_reset_while_locked_[c].store(1, Ordering::Relaxed);
                return;
            }
            self.move_prop_row(cut, self.age(cut), 0);
            self.age_distribution[self.ages_[c] as usize] -= 1;
            self.age_distribution[0] += 1;
            self.ages_[c] = 0;
            self.age_reset_while_locked_[c].store(0, Ordering::Relaxed);
        }
    }

    /// `getParallelism(row1, row2)`.
    pub fn get_parallelism(&self, row1: HighsInt, row2: HighsInt) -> f64 {
        self.get_parallelism_pool(row1, row2, self)
    }

    /// `getParallelism(row1, row2, pool2)`.
    pub fn get_parallelism_pool(&self, row1: HighsInt, row2: HighsInt, pool2: &HighsCutPool) -> f64 {
        let (i1, v1) = self.get_cut(row1);
        let (i2, v2) = pool2.get_cut(row2);
        sparse_dot(i1, v1, i2, v2) * self.rownormalization_[row1 as usize] * pool2.rownormalization_[row2 as usize]
    }

    pub fn perform_aging(&mut self) {
        self.apply_age_resets();
        let cut_index_end = self.matrix_.get_num_rows();

        let mut agelim = self.agelim_;
        let mut num_available_cuts = self.get_num_available_cuts();
        while agelim > 5 && num_available_cuts > self.softlimit_ {
            num_available_cuts -= self.age_distribution[agelim as usize];
            agelim -= 1;
        }

        for i in 0..cut_index_end {
            let iu = i as usize;
            let num_lps = self.num_lps_[iu].load(Ordering::Relaxed);
            // Catch buffered changes (should only occur in parallel case)
            if num_lps > 0 && self.ages_[iu] >= 0 {
                // Cut has been added to the LP, but age changes haven't been made
                self.age_distribution[self.ages_[iu] as usize] -= 1;
                self.move_prop_row(i, self.age(i), -1);
                self.ages_[iu] = -1;
                self.num_lp_cuts += 1;
                self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
            } else if num_lps == 0 && self.ages_[iu] == -1 && self.rhs_[iu] != kHighsInf {
                // Cut was removed from the LP, but age changes haven't been made
                self.move_prop_row(i, -1, 0); // of age 1 once the clock steps below
                self.ages_[iu] = 1;
                self.num_lp_cuts -= 1;
                self.age_distribution[1] += 1;
                self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
                continue;
            } else if self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1 {
                self.reset_age(i, false);
            }
            self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
            if self.ages_[iu] < 0 {
                continue;
            }

            self.age_distribution[self.ages_[iu] as usize] -= 1;
            self.ages_[iu] += 1;

            if self.ages_[iu] as HighsInt > agelim {
                self.notify_cut_deleted(i, false);
                if self.matrix_.columns_linked(i) {
                    let key = self.prop_key(i, self.age(i) - 1);
                    self.prop_rows.remove(&key);
                    self.num_prop_rows -= 1;
                    self.num_prop_nzs -= self.get_row_length(i);
                }
                debug_assert!(num_lps == 0);
                self.matrix_.remove_row(i);
                self.ages_[iu] = -1;
                self.rhs_[iu] = kHighsInf;
                self.has_synced_[iu] = 0;
            } else {
                self.age_distribution[self.ages_[iu] as usize] += 1;
            }
        }
        self.age_clock_ += 1;

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
    }

    /// During parallel search, perform_aging reconciles ages after the batch.
    pub(super) fn release_lp_cut(&self, cut: HighsInt) -> i16 {
        self.num_lps_[cut as usize].fetch_sub(1, Ordering::Relaxed)
    }

    pub fn lp_cut_removed(&mut self, cut: HighsInt) {
        let c = cut as usize;
        if self.release_lp_cut(cut) > 1 {
            return;
        }
        self.apply_age_resets();
        self.move_prop_row(cut, self.age(cut), 1);
        self.ages_[c] = 1;
        self.num_lp_cuts -= 1;
        self.age_distribution[1] += 1;
    }

    pub fn set_age_limit(&mut self, agelim: HighsInt) {
        self.apply_age_resets();
        self.agelim_ = agelim;
        self.age_distribution.resize(self.agelim_.max(1) as usize + 1, 0);
    }

    pub fn increase_num_lps(&self, cut: HighsInt, n: HighsInt) {
        debug_assert!(self.num_lps_[cut as usize].load(Ordering::Relaxed) >= 1);
        self.num_lps_[cut as usize].fetch_add(n as i16, Ordering::Relaxed);
    }

    fn score(&self, i: HighsInt, sol: &[f64], domprop: &HighsDomain, feastol: f64) -> Option<f64> {
        let (indices, values) = self.get_cut(i);
        let mut viol = -self.rhs_[i as usize];
        for (&col, &coef) in indices.iter().zip(values) {
            viol += coef * sol[col as usize];
        }
        if viol <= feastol {
            return None;
        }
        // Only entries away from minimal activity contribute to the norm.
        let num_col = domprop.col_lower_.len();
        let (sol, lower, upper) = (&sol[..num_col], &domprop.col_lower_[..num_col], &domprop.col_upper_[..num_col]);
        let mut rownorm = HighsCDouble::from(0.0);
        let mut num_active_nzs: HighsInt = 0;
        for (&col, &coef) in indices.iter().zip(values) {
            let c = col as usize;
            let active = if coef > 0.0 {
                sol[c] > lower[c] + feastol
            } else {
                sol[c] < upper[c] - feastol
            };
            if active {
                rownorm += coef * coef;
                num_active_nzs += 1;
            }
        }
        Some(viol / (num_active_nzs as f64 * f64::from(rownorm).sqrt()))
    }

    /// `separate` for a pool that other workers read at the same time, with the
    /// LP that the cuts are for: the pool is left as it is, only the cuts in that
    /// LP are skipped, and the violated cuts are added to the candidates.
    pub(super) fn find_candidates(
        &self, sol: &[f64], domprop: &HighsDomain, feastol: f64, worker_lp: &HighsLpRelaxation, candidates: &mut Vec<HighsCutCandidate>,
    ) {
        let nrows = self.matrix_.get_num_rows();
        let mut in_worker_lp = vec![0u8; nrows as usize];
        worker_lp.mark_cuts(self.index_, &mut in_worker_lp);
        for i in 0..nrows {
            // An age of -1 only says that the cut was in some LP at the last
            // sync, so the rows of this worker's LP are asked instead
            if in_worker_lp[i as usize] != 0 || self.rhs_[i as usize] == kHighsInf {
                continue;
            }
            if let Some(score) = self.score(i, sol, domprop, feastol) {
                candidates.push(HighsCutCandidate { score, pool: self.index_, cut: i });
            }
        }
    }

    /// Ages the pool, adds its violated cuts to the candidates and chooses the
    /// cuts for the LP among all of them. `candidates` holds those that
    /// [`Self::find_candidates`] found in the pool `global`, which the workers
    /// share, and is empty with one worker. The candidates chosen from are left in it.
    pub fn separate(
        &mut self,
        sol: &[f64],
        domprop: &HighsDomain,
        cutset: &mut HighsCutSet,
        feastol: f64,
        global: Option<&HighsCutPool>,
        candidates: &mut Vec<HighsCutCandidate>,
    ) {
        self.apply_age_resets();
        let nrows = self.matrix_.get_num_rows();

        let mut agelim = self.agelim_;
        let mut num_cuts = self.get_num_cuts() - self.num_lp_cuts;
        while agelim > 1 && num_cuts > self.softlimit_ {
            num_cuts -= self.age_distribution[agelim as usize];
            agelim -= 1;
        }
        self.age_clock_ += 1;

        for i in 0..nrows {
            let iu = i as usize;
            // cuts that are already in the LP, with an age of -1, are skipped
            if self.ages_[iu] < 0 {
                continue;
            }

            // if the cut is not violated more than feasibility tolerance
            // we skip it and increase its age, otherwise we reset its age
            self.age_distribution[self.ages_[iu] as usize] -= 1;
            let Some(score) = self.score(i, sol, domprop, feastol) else {
                self.ages_[iu] += 1;
                if self.age(i) >= agelim {
                    let h = self.hash_[iu];

                    self.notify_cut_deleted(i, false);

                    if self.matrix_.columns_linked(i) {
                        let key = self.prop_key(i, self.age(i));
                        self.prop_rows.remove(&key);
                        self.num_prop_rows -= 1;
                        self.num_prop_nzs -= self.get_row_length(i);
                    }

                    debug_assert!(self.num_lps_[iu].load(Ordering::Relaxed) == 0);
                    self.matrix_.remove_row(i);
                    self.ages_[iu] = -1;
                    self.rhs_[iu] = kHighsInf;
                    self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
                    self.has_synced_[iu] = 0;
                    if let Some(v) = self.hash_to_cut_map.get_mut(&h) {
                        if let Some(p) = v.iter().position(|&r| r == i) {
                            v.remove(p);
                        }
                        if v.is_empty() {
                            self.hash_to_cut_map.remove(&h);
                        }
                    }
                } else {
                    self.age_distribution[self.ages_[iu] as usize] += 1;
                }
                continue;
            };
            self.move_prop_row(i, self.age(i) + 1, 0);
            self.ages_[iu] = 0;
            self.age_distribution[0] += 1;
            candidates.push(HighsCutCandidate { score, pool: self.index_, cut: i });
        }
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
        if !candidates.is_empty() {
            self.select_cuts(candidates, domprop.col_lower_.len() as HighsInt, cutset, global);
        }
    }

    /// `cutpools[index]` in separate(): this pool or the one all workers share.
    fn pool_at<'a>(&'a self, index: HighsInt, global: Option<&'a HighsCutPool>) -> &'a HighsCutPool {
        if index == self.index_ {
            return self;
        }
        let pool = global.expect("only workers choose from the global pool");
        debug_assert_eq!(index, pool.index_);
        pool
    }

    /// The choice among the candidates at the end of `separate`.
    fn select_cuts(&mut self, candidates: &mut Vec<HighsCutCandidate>, num_col: HighsInt, cutset: &mut HighsCutSet, global: Option<&HighsCutPool>) {
        let n = candidates.len() as u64;
        pdqsort_by(candidates, |a, b| {
            if a.score > b.score {
                return true;
            }
            if a.score < b.score {
                return false;
            }
            let ha: u64 = ((a.cut as u64) << 32).wrapping_add(n);
            let hb: u64 = ((b.cut as u64) << 32).wrapping_add(n);
            (HighsHashHelpers::hash(&ha), a.cut, a.pool) > (HighsHashHelpers::hash(&hb), b.cut, b.pool)
        });

        // std::max(a, b): `a` unless `a < b`
        if !(candidates[0].score < self.best_observed_score) {
            self.best_observed_score = candidates[0].score;
        }
        let min_score = self.min_score_factor * self.best_observed_score;

        // std::upper_bound with `mscore > c.score`: the first c with c.score < minScore
        let mut numefficacious = candidates.partition_point(|c| !(min_score > c.score)) as HighsInt;

        let lower_threshold = (candidates.len() / 20) as HighsInt;
        let upper_threshold = candidates.len() as HighsInt - 1;

        if numefficacious <= lower_threshold {
            numefficacious = (candidates.len() / 2).max(1) as HighsInt;
            self.min_score_factor = candidates[numefficacious as usize - 1].score / self.best_observed_score;
        } else if numefficacious > upper_threshold {
            self.min_score_factor = candidates[upper_threshold as usize].score / self.best_observed_score;
        }

        candidates.truncate(numefficacious as usize);

        let orignumcuts = cutset.num_cuts() as usize;
        let origselectednnz = cutset.ar_index_.len() as HighsInt;
        let mut selectednnz = origselectednnz;

        // To compare each candidate with every cut chosen before it can take half
        // a minute if there are 200,000 of them. So once that has gone over more
        // entries than it takes to sort the chosen cuts by column, a candidate is
        // only compared with those that share a column, wherever that is less work
        let mut chosen: Option<ChosenCuts> = None;
        let mut num_compared: i64 = 0;

        for c in candidates.iter() {
            let pool = self.pool_at(c.pool, global);
            let num_chosen = cutset.cutindices.len();
            if chosen.is_none() && num_compared > 4 * (num_col as i64 + selectednnz as i64) {
                let mut cuts = ChosenCuts::new(num_col);
                for (&cut, &index) in cutset.cutindices.iter().zip(&cutset.cutpools) {
                    cuts.add(self.pool_at(index, global), cut);
                }
                chosen = Some(cuts);
            }
            // The entries of the candidate and of an average chosen cut
            let num_entries = (pool.get_row_length(c.cut) + selectednnz / (num_chosen as HighsInt).max(1)) as i64;
            // The candidate can be parallel to one of the first, so go through as
            // many cuts one by one as take the work of the columns
            let mut num_first = num_chosen;
            if let Some(chosen) = &chosen {
                num_first = (num_chosen as i64).min(1 + chosen.num_shared(pool, c.cut) / num_entries) as usize;
            }
            let mut discard = false;
            const MAXPAR: f64 = 0.1;
            let mut i = 0;
            while i != num_first && !discard {
                discard = self.pool_at(cutset.cutpools[i], global).get_parallelism_pool(cutset.cutindices[i], c.cut, pool) > MAXPAR;
                i += 1;
            }
            num_compared += i as i64 * num_entries;
            if !discard && i != num_chosen {
                discard = chosen.as_mut().unwrap().any_parallel(pool, c.cut, MAXPAR);
            }

            if discard {
                continue;
            }

            cutset.cutindices.push(c.cut);
            cutset.cutpools.push(c.pool);
            selectednnz += pool.get_row_length(c.cut);
            if let Some(chosen) = &mut chosen {
                chosen.add(pool, c.cut);
            }
            // a cut of the shared pool gets its age at the next sync
            if c.pool == self.index_ {
                self.cut_added_to_lp(c.cut);
            } else {
                pool.share_lp_cut(c.cut);
            }
        }

        cutset.resize(selectednnz);

        let mut offset = origselectednnz as usize;
        for i in orignumcuts..cutset.cutindices.len() {
            let pool = self.pool_at(cutset.cutpools[i], global);
            let cut = cutset.cutindices[i];
            let (inds, vals) = pool.get_cut(cut);
            cutset.ar_start_[i] = offset as HighsInt;
            cutset.upper_[i] = pool.rhs_[cut as usize];
            cutset.ar_index_[offset..offset + inds.len()].copy_from_slice(inds);
            cutset.ar_value_[offset..offset + vals.len()].copy_from_slice(vals);
            offset += inds.len();
        }

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
        let nc = cutset.num_cuts() as usize;
        cutset.ar_start_[nc] = offset as HighsInt;
    }

    pub fn separate_lp_cuts_after_restart(&mut self, cutset: &mut HighsCutSet) {
        self.apply_age_resets();
        // should only be called after a restart with a fresh row matrix right now
        debug_assert!(self.matrix_.get_num_del_rows() == 0);
        let numcuts = self.matrix_.get_num_rows() as usize;

        cutset.cutindices.resize(numcuts, 0);
        cutset.cutpools.resize(numcuts, self.index_);
        for (k, c) in cutset.cutindices.iter_mut().enumerate() {
            *c = k as HighsInt;
        }
        cutset.resize(self.matrix_.nonzero_capacity() as HighsInt);

        let mut offset = 0usize;
        for i in 0..cutset.num_cuts() {
            let iu = i as usize;
            self.age_distribution[self.ages_[iu] as usize] -= 1;
            self.num_lp_cuts += 1;
            self.move_prop_row(i, self.age(i), -1);
            self.num_lps_[iu].store(1, Ordering::Relaxed);
            self.ages_[iu] = -1;
            cutset.ar_start_[iu] = offset as HighsInt;
            let cut = cutset.cutindices[iu];
            let start = self.matrix_.get_row_start(cut) as usize;
            let end = self.matrix_.get_row_end(cut) as usize;
            cutset.upper_[iu] = self.rhs_[cut as usize];
            let arindex = self.matrix_.get_ar_index();
            let arvalue = self.matrix_.get_ar_value();
            for j in start..end {
                cutset.ar_value_[offset] = arvalue[j];
                cutset.ar_index_[offset] = arindex[j];
                offset += 1;
            }
        }

        let nc = cutset.num_cuts() as usize;
        cutset.ar_start_[nc] = offset as HighsInt;
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
    }

    pub fn cut_is_integral(&self, cut: HighsInt) -> bool {
        self.rowintegral[cut as usize] != 0
    }

    pub fn cut_is_conflict(&self, cut: HighsInt) -> bool {
        self.is_conflict_[cut as usize] != 0
    }

    pub fn set_cut_is_conflict(&mut self, cut: HighsInt, is_conflict: bool) {
        self.is_conflict_[cut as usize] = is_conflict as u8;
        self.rows.write().unwrap().is_conflict[cut as usize] = is_conflict as u8;
    }

    pub fn get_num_cuts(&self) -> HighsInt {
        self.matrix_.get_num_rows() - self.matrix_.get_num_del_rows()
    }

    pub fn get_num_available_cuts(&self) -> HighsInt {
        self.get_num_cuts() - self.num_lp_cuts
    }

    pub fn get_max_abs_cut_coef(&self, cut: HighsInt) -> f64 {
        self.maxabscoef_[cut as usize]
    }

    pub fn get_row_normalization(&self, cut: HighsInt) -> f64 {
        self.rownormalization_[cut as usize]
    }

    /// The caller owns any clique updates after an accepted global cut.
    /// `Rindex` and `Rvalue` hold `Rlen` entries; they come back sorted by index.
    pub fn add_cut(
        &mut self,
        mipsolver: &HighsMipSolver,
        Rindex: &mut [HighsInt],
        Rvalue: &mut [f64],
        rhs: f64,
        integral: bool,
        propagate: bool,
        isConflict: bool,
    ) -> HighsInt {
        let mipdata = mipsolver.mipdata();
        let global = mipdata.get_cut_pool();
        let is_global = Arc::ptr_eq(&self.propagation_domains, &global.propagation_domains);
        self.insert_cut(
            mipsolver.model(), &mipdata.debug_solution, (!is_global).then_some(global),
            Rindex, Rvalue, rhs, integral, propagate, isConflict,
        )
    }

    /// Only a local pool needs a second duplicate check against the global pool.
    pub(crate) fn insert_cut(
        &mut self,
        model: &HighsLp,
        debug_solution: &HighsDebugSol,
        global: Option<&HighsCutPool>,
        Rindex: &mut [HighsInt],
        Rvalue: &mut [f64],
        rhs: f64,
        integral: bool,
        propagate: bool,
        isConflict: bool,
    ) -> HighsInt {
        self.insert_cut_or_duplicate(model, debug_solution, global, Rindex, Rvalue, rhs, integral, propagate, isConflict)
            .unwrap_or(-1)
    }

    /// `addCut` with `duplicate`: the slot of the new cut, or the pool and the
    /// slot of the cut that it duplicates.
    pub(crate) fn insert_cut_or_duplicate(
        &mut self,
        model: &HighsLp,
        debug_solution: &HighsDebugSol,
        global: Option<&HighsCutPool>,
        Rindex: &mut [HighsInt],
        Rvalue: &mut [f64],
        rhs: f64,
        integral: bool,
        mut propagate: bool,
        isConflict: bool,
    ) -> Result<HighsInt, (HighsInt, HighsInt)> {
        self.apply_age_resets();
        debug_solution.check_cut(Rindex, Rvalue, rhs);

        let rlen = Rindex.len();
        self.sort_buffer.resize(rlen, (0, 0.0));

        // compute 1/||a|| for the cut as it is only computed once
        let mut norm = 0.0;
        let mut maxabscoef = 0.0f64;
        for i in 0..rlen {
            norm += Rvalue[i] * Rvalue[i];
            // std::max(maxabscoef, |v|)
            if maxabscoef < Rvalue[i].abs() {
                maxabscoef = Rvalue[i].abs();
            }
            self.sort_buffer[i] = (Rindex[i], Rvalue[i]);
        }
        pdqsort_branchless_by(&mut self.sort_buffer, |a, b| a.0 < b.0);
        for i in 0..rlen {
            Rindex[i] = self.sort_buffer[i].0;
            Rvalue[i] = self.sort_buffer[i].1;
        }
        let h = compute_cut_hash(Rindex, Rvalue, maxabscoef);
        let normalization = 1.0 / norm.sqrt();

        if let Some(slot) = global.and_then(|pool| pool.find_duplicate(h, normalization, Rindex, Rvalue)) {
            return Err((0, slot));
        }
        if let Some(slot) = self.find_duplicate(h, normalization, Rindex, Rvalue) {
            return Err((self.index_, slot));
        }

        if propagate {
            let new_prop_nzs = self.num_prop_nzs + rlen as HighsInt;
            let avg_model_nzs = model.a_matrix_.num_nz() as f64 / model.num_row_ as f64;
            let new_avg_prop_nzs = new_prop_nzs as f64 / (self.num_prop_rows + 1) as f64;
            const ALPHA: f64 = 2.0;
            let lim = {
                let a = ALPHA * avg_model_nzs;
                if a < self.min_density_lim { self.min_density_lim } else { a }
            };
            if isConflict {
                // for conflicts we allow an increased average propagation density
                if new_avg_prop_nzs > lim {
                    propagate = false;
                } else {
                    self.num_prop_rows += 1;
                    self.num_prop_nzs = new_prop_nzs;
                }
            } else {
                // for cuts we do not want to accept any dense cuts and don't use
                // the average but its actual length
                if rlen as f64 >= lim {
                    propagate = false;
                } else {
                    self.num_prop_rows += 1;
                    self.num_prop_nzs = new_prop_nzs;
                }
            }
        }

        // if we have more than twice the number of nonzeros of the model in use
        // for propagation we stop propagating the rows with the highest age
        let mut prop_row_excess_nzs = self.num_prop_nzs - 2 * model.a_matrix_.num_nz();
        if prop_row_excess_nzs > 0 {
            let mut removed: Vec<(HighsInt, HighsInt)> = Vec::new();
            for &e in &self.prop_rows {
                if prop_row_excess_nzs <= 0 {
                    break;
                }
                let len = self.get_row_length(-e.1);
                prop_row_excess_nzs -= len;
                self.num_prop_nzs -= len;
                self.num_prop_rows -= 1;
                removed.push(e);
            }
            for &(_, neg_row) in &removed {
                let row = -neg_row;
                self.matrix_.unlink_columns(row);
                self.notify_cut_deleted(row, true);
            }
            for e in &removed {
                self.prop_rows.remove(e);
            }
        }

        // if no such cut exists we append the new cut
        let rowindex = self.matrix_.add_row(Rindex, Rvalue, rlen as HighsInt, propagate);
        self.hash_to_cut_map.entry(h).or_default().insert(0, rowindex);

        let ru = rowindex as usize;
        if ru == self.rhs_.len() {
            let n = ru + 1;
            self.rhs_.resize(n, 0.0);
            self.ages_.resize(n, 0);
            self.num_lps_.resize_with(n, Default::default);
            self.age_reset_while_locked_.resize_with(n, Default::default);
            self.has_synced_.resize(n, 0);
            self.rownormalization_.resize(n, 0.0);
            self.maxabscoef_.resize(n, 0.0);
            self.rowintegral.resize(n, 0);
            self.is_conflict_.resize(n, 0);
            self.hash_.resize(n, 0);
            self.ids_.resize(n, 0);
            self.copies_.resize_with(n, OnceLock::new);
        }
        // the slot's earlier cut, if any, can no longer be found by its ids
        if self.warm_install && ru < self.aliases_.len() {
            self.slot_of_id_.erase(&self.ids_[ru]);
            for id in self.aliases_[ru].drain(..) {
                self.slot_of_id_.erase(&id);
            }
        }

        // set the right hand side and reset the age
        self.rhs_[ru] = rhs;
        self.ages_[ru] = (self.agelim_ - 5).max(0) as i16;
        self.age_distribution[self.ages_[ru] as usize] += 1;
        self.rowintegral[ru] = integral as u8;
        self.is_conflict_[ru] = isConflict as u8;
        self.hash_[ru] = h;
        self.ids_[ru] = HighsLpRelaxation::take_row_ids(1);
        self.copies_[ru] = OnceLock::new();
        if self.warm_install {
            self.slot_of_id_.insert(self.ids_[ru], (rowindex, self.ids_[ru]));
        }
        self.num_lps_[ru].store(0, Ordering::Relaxed);
        self.age_reset_while_locked_[ru].store(0, Ordering::Relaxed);
        self.has_synced_[ru] = 0;
        if propagate {
            let key = self.prop_key(rowindex, self.age(rowindex));
            self.prop_rows.insert(key);
        }
        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);

        self.rownormalization_[ru] = normalization;
        self.maxabscoef_[ru] = maxabscoef;

        {
            let mut rows = self.rows.write().unwrap();
            let index = rows.matrix.add_row(Rindex, Rvalue, rlen as HighsInt, propagate);
            assert_eq!(index, rowindex);
            rows.rhs.resize(self.rhs_.len(), 0.0);
            rows.rhs[ru] = rhs;
            rows.is_conflict.resize(self.rhs_.len(), 0);
            rows.is_conflict[ru] = isConflict as u8;
        }
        self.propagation_domains.notify(CutEvent::Added {
            cut: rowindex,
            propagate,
            indices: Arc::from(&*Rindex),
            values: Arc::from(&*Rvalue),
            rhs,
        });

        Ok(rowindex)
    }

    /// A copy of the cut in a slot. Every caller gets the same one, so the open
    /// nodes that keep a cut share its copy. Workers may call this on one pool at
    /// the same time
    pub fn copy_cut(&self, cut: HighsInt) -> Arc<HighsCutCopy> {
        self.copies_[cut as usize]
            .get_or_init(|| {
                let (index, value) = self.get_cut(cut);
                Arc::new(HighsCutCopy {
                    index: index.to_vec(),
                    value: value.to_vec(),
                    rhs: self.rhs_[cut as usize],
                    integral: self.cut_is_integral(cut),
                    conflict: self.cut_is_conflict(cut),
                })
            })
            .clone()
    }

    /// Give a cut an age, -1 for one that is in an LP
    fn set_age(&mut self, cut: HighsInt, age: HighsInt) {
        let old_age = self.age(cut);
        if old_age == age {
            return;
        }
        self.move_prop_row(cut, old_age, age);
        if old_age < 0 {
            self.num_lp_cuts -= 1;
        } else {
            self.age_distribution[old_age as usize] -= 1;
        }
        if age < 0 {
            self.num_lp_cuts += 1;
        } else {
            self.age_distribution[age as usize] += 1;
        }
        self.ages_[cut as usize] = age as i16;
    }

    /// Called on the global pool before the workers' cuts are added
    pub fn begin_sync(&mut self) {
        self.apply_age_resets();
        // Adding a cut can take the oldest ones out of propagation, so the ages
        // have to show first what the workers did with the cuts since the last
        // sync
        for i in 0..self.matrix_.get_num_rows() {
            let iu = i as usize;
            if self.rhs_[iu] == kHighsInf {
                continue;
            }
            if self.num_lps_[iu].load(Ordering::Relaxed) > 0 {
                self.set_age(i, -1);
            } else if self.ages_[iu] < 0 || self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1 {
                self.set_age(i, 0);
            }
            self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);
        }
    }

    /// Called on the global pool after the workers' cuts were added
    pub fn end_sync(&mut self) {
        self.apply_age_resets();
        // a cut that has propagated since it was added has the age 0 and keeps it
        for cut in std::mem::take(&mut self.synced_cuts_) {
            if self.ages_[cut as usize] == 1 {
                self.set_age(cut, (self.agelim_ - 5).max(0));
            }
        }
    }

    pub fn get_row_length(&self, row: HighsInt) -> HighsInt {
        self.matrix_.get_row_end(row) - self.matrix_.get_row_start(row)
    }

    /// `getCut(cut, cutlen, cutinds, cutvals)`: the indices and values.
    pub fn get_cut(&self, cut: HighsInt) -> (&[HighsInt], &[f64]) {
        self.matrix_.cut_slice(cut)
    }
}

impl HighsDynamicRowMatrix {
    pub(super) fn cut_slice(&self, cut: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.get_row_start(cut);
        let end = self.get_row_end(cut);
        // Conflict analysis can revisit an expired cut. Its (-1, -1) range
        // has length zero in C++, but -1 is not a valid slice offset.
        if (start, end) == (-1, -1) {
            return (&[], &[]);
        }
        let range = start as usize..end as usize;
        (&self.get_ar_index()[range.clone()], &self.get_ar_value()[range])
    }
}

impl HighsCutPool {
    /// Copies the cuts that were used to the global pool. `added` is called for
    /// each new cut there, sorted by column, where the C++ `addCut` extracts its
    /// cliques.
    pub(super) fn sync_cut_pool(
        &mut self, model: &HighsLp, debug_solution: &HighsDebugSol, syncpool: &mut HighsCutPool,
        mut added: impl FnMut(&[HighsInt], &[f64], f64),
    ) {
        self.apply_age_resets();
        let cut_index_end = self.matrix_.get_num_rows();
        let mut idxs: Vec<HighsInt> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();

        for i in 0..cut_index_end {
            let iu = i as usize;
            // Only sync cuts in the LP that are not already synced
            if (self.num_lps_[iu].load(Ordering::Relaxed) > 0 || self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1)
                && self.has_synced_[iu] == 0
            {
                let (rindex, rvalue) = self.get_cut(i);
                idxs.clear();
                idxs.extend_from_slice(rindex);
                vals.clear();
                vals.extend_from_slice(rvalue);
                let integral = self.rowintegral[iu] != 0;
                let synced = match syncpool.insert_cut_or_duplicate(
                    model, debug_solution, None, &mut idxs, &mut vals, self.rhs_[iu], integral, true, false,
                ) {
                    Ok(synced) => {
                        added(&idxs, &vals, self.rhs_[iu]);
                        // Its cliques can change bounds, and the cut can have
                        // propagated then
                        syncpool.apply_age_resets();
                        // The copy of a conflict cut needs the same slack in
                        // propagation. It is marked here and not on insertion,
                        // which would also let denser cuts propagate. A cut that
                        // syncpool already has keeps its own mark
                        syncpool.set_cut_is_conflict(synced, self.is_conflict_[iu] != 0);
                        // The usual age of a new cut is high. Until the sync ends
                        // the cut is young, so that the next ones don't take it
                        // out of propagation
                        if syncpool.ages_[synced as usize] > 0 {
                            syncpool.set_age(synced, 1);
                        }
                        syncpool.synced_cuts_.push(synced);
                        synced
                    }
                    Err((_, slot)) => slot,
                };
                // a node stashed with this worker's cut finds the global copy by
                // its id
                if syncpool.warm_install {
                    let s = synced as usize;
                    if syncpool.aliases_.len() <= s {
                        syncpool.aliases_.resize(s + 1, Vec::new());
                    }
                    syncpool.aliases_[s].push(self.ids_[iu]);
                    syncpool.slot_of_id_.insert(self.ids_[iu], (synced, syncpool.ids_[s]));
                }
                self.has_synced_[iu] = 1;
            }
        }

        debug_assert!(self.prop_rows.len() as HighsInt == self.num_prop_rows);
    }

    /// Tells every propagation domain that `cut` is deleted.
    fn notify_cut_deleted(&self, cut: HighsInt, deleted_only_for_propagation: bool) {
        let mut rows = self.rows.write().unwrap();
        if deleted_only_for_propagation {
            rows.matrix.unlink_columns(cut);
        } else {
            rows.matrix.remove_row(cut);
            rows.rhs[cut as usize] = kHighsInf;
        }
        self.propagation_domains.notify(CutEvent::Deleted { cut, propagation_only: deleted_only_for_propagation });
    }
}

fn compute_cut_hash(Rindex: &[HighsInt], Rvalue: &[f64], maxabscoef: f64) -> u64 {
    let scale = 1.0 / maxabscoef;
    let value_hash_codes: Vec<u32> = Rvalue.iter().map(|&v| HighsHashHelpers::double_hash_code(scale * v)).collect();
    HighsHashHelpers::vector_hash(Rindex) ^ (HighsHashHelpers::vector_hash(&value_hash_codes[..]) >> 32)
}

/// The dot product of two rows sorted by column.
fn sparse_dot(ind1: &[HighsInt], val1: &[f64], ind2: &[HighsInt], val2: &[f64]) -> f64 {
    let (mut i1, mut i2) = (0usize, 0usize);
    let mut dotprod = 0.0;
    while i1 != ind1.len() && i2 != ind2.len() {
        let col1 = ind1[i1];
        let col2 = ind2[i2];
        if col1 < col2 {
            i1 += 1;
        } else if col2 < col1 {
            i2 += 1;
        } else {
            dotprod += val1[i1] * val2[i2];
            i1 += 1;
            i2 += 1;
        }
    }
    dotprod
}

/// C++ test `mip-cut-selection-by-column`
#[test]
fn mip_cut_selection_by_column() {
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::h_struct::HighsSolution;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::mip::highs_mip_solver::HighsMipSolver;
    use crate::util::highs_random::HighsRandom;

    // A cut is not chosen if it is nearly parallel to one chosen before it. If
    // there are many, separate() meets only those that share a column with the
    // candidate, and it has to choose as a comparison with all of them does
    const kNumCol: HighsInt = 200;
    let n = kNumCol as usize;
    let mut lp = HighsLp::default();
    lp.num_col_ = kNumCol;
    lp.col_cost_ = vec![0.; n];
    lp.col_lower_ = vec![0.; n];
    lp.col_upper_ = vec![1.; n];
    lp.integrality_ = vec![HighsVarType::kInteger; n];
    lp.a_matrix_.start_ = vec![0; n + 1];
    lp.set_matrix_dimensions();
    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &HighsSolution::default(), false, 0);
    let domain = HighsDomain::new(&solver);
    let debug = HighsDebugSol::new();
    let mut shared = HighsCutPool::new(kNumCol, 10, 10000, 0);
    let mut own = HighsCutPool::new(kNumCol, 10, 10000, 1);

    // Cuts of 2 to 8 entries in the shared pool and in one of a worker, all of
    // them violated at the point
    let point = vec![0.5; n];
    let mut random = HighsRandom::new(1);
    for k in 0..2000 {
        let first = random.integer_sup(kNumCol);
        let step = 1 + random.integer_sup(24);
        let len = 2 + random.integer_sup(7);
        let mut index: Vec<HighsInt> = Vec::new();
        let mut value: Vec<f64> = Vec::new();
        let mut side = -random.real(0.5, 5.);
        for i in 0..len {
            index.push((first + i * step) % kNumCol);
            let size = random.real(1., 9.);
            value.push(size * if random.bit() { 1. } else { -1. });
            side += value[i as usize] * point[index[i as usize] as usize];
        }
        if k % 2 == 0 {
            shared.insert_cut(&lp, &debug, None, &mut index, &mut value, side, false, false, false);
        } else {
            own.insert_cut(&lp, &debug, Some(&shared), &mut index, &mut value, side, false, false, false);
        }
    }

    let mut cutset = HighsCutSet::default();
    let mut candidates = Vec::new();
    let worker_lp = HighsLpRelaxation::new(solver.options());
    shared.find_candidates(&point, &domain, 1e-6, &worker_lp, &mut candidates);
    own.separate(&point, &domain, &mut cutset, 1e-6, Some(&shared), &mut candidates);

    let mut pools: Vec<HighsInt> = Vec::new();
    let mut cuts: Vec<HighsInt> = Vec::new();
    for c in &candidates {
        let pool = own.pool_at(c.pool, Some(&shared));
        let parallel = pools.iter().zip(&cuts)
            .any(|(&p, &cut)| own.pool_at(p, Some(&shared)).get_parallelism_pool(cut, c.cut, pool) > 0.1);
        if !parallel {
            pools.push(c.pool);
            cuts.push(c.cut);
        }
    }
    assert!(cuts.len() > 50);
    assert_eq!(cutset.cutpools, pools);
    assert_eq!(cutset.cutindices, cuts);
}
