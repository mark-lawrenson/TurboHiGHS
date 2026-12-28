//! Port of the part of `mip/HighsLpRelaxation.cpp` that keeps bases with the rows that
//! they were taken on (`Checkpoint`), and starts an LP from one (mip_warm_install).
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{kHighsInf, HighsBasisStatus};
use crate::lp_data::h_struct::HighsBasis;
use crate::mip::highs_cut_pool::{HighsCutCopy, HighsCutPool, HighsCutSet};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, PendingSolve};
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_separator::CutView;
use crate::util::highs_int::HighsInt;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A basis of an LP relaxation. `rows` is there if `store_basis` has taken it (the
/// `Checkpoint` of the C++, which knows its own by their deleter), and None for a
/// basis from anywhere else
#[derive(Clone, Debug, Default)]
pub struct StoredBasis {
    pub basis: HighsBasis,
    rows: Option<StoredRows>,
}

/// The rows that a stored basis was taken on
#[derive(Clone, Debug, Default)]
struct StoredRows {
    /// The model rows come first, with consecutive ids
    first_model_row_id: u64,
    cut_ids: Vec<u64>,
    /// With mip_warm_install: the pool and slot of each cut row
    cut_slots: Vec<(HighsInt, HighsInt)>,
    /// Set by `carry_rows`: a copy of each nonbasic cut row, so that a worker
    /// whose pools no longer hold it can add it back, or None
    carried: Vec<Option<Arc<HighsCutCopy>>>,
}

impl From<HighsBasis> for StoredBasis {
    fn from(basis: HighsBasis) -> Self {
        StoredBasis { basis, rows: None }
    }
}

impl std::ops::Deref for StoredBasis {
    type Target = HighsBasis;
    fn deref(&self) -> &HighsBasis {
        &self.basis
    }
}

/// `HighsLpRelaxation::WarmStart`: how `warm_install` started the LP
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmStart {
    kCold,
    kPartial,
    kFull,
}

impl HighsLpRelaxation {
    pub fn store_basis(&mut self) {
        if self.currentbasisstored || !self.lpsolver.get_basis().valid {
            return;
        }
        let num_model_rows = self.lprows.partition_point(|row| row.is_model());
        let cuts = &self.lprows[num_model_rows..];
        let rows = StoredRows {
            first_model_row_id: if num_model_rows > 0 { self.lprows[0].id } else { 0 },
            cut_ids: cuts.iter().map(|row| row.id).collect(),
            cut_slots: if self.slot_ids {
                cuts.iter().map(|row| (row.cutpoolindex, row.index)).collect()
            } else {
                Vec::new()
            },
            carried: Vec::new(),
        };
        self.basischeckpoint =
            Some(Arc::new(StoredBasis { basis: self.lpsolver.get_basis().clone(), rows: Some(rows) }));
        self.currentbasisstored = true;
    }

    /// Maps a basis stored on rows with the ids stored_ids onto the current LP: a kept
    /// row takes its stored status, a new row enters basic, and a removed row drops out.
    /// Returns true when the result is a basis: every removed row was basic and as many
    /// variables are basic as there are rows
    pub(super) fn map_basis(&self, stored: &HighsBasis, stored_ids: &[u64]) -> (HighsBasis, bool) {
        debug_assert_eq!(stored.row_status.len(), stored_ids.len());
        let basic = HighsBasisStatus::kBasic;
        let mut out = HighsBasis::default();
        out.col_status.clone_from(&stored.col_status);
        out.row_status.resize(self.lprows.len(), basic);
        let mut clean = stored.col_status.len() == self.lpsolver.get_lp().num_col_ as usize;

        let mut stored_row: HashMap<u64, usize> = HashMap::with_capacity(stored_ids.len());
        for (i, &id) in stored_ids.iter().enumerate() {
            // An LP can hold a worker's cut and its copy in the global pool, which are
            // one row here. Of a basic and a nonbasic row the nonbasic one stays: that
            // drops a row and a basic variable
            match stored_row.entry(id) {
                Entry::Vacant(entry) => {
                    entry.insert(i);
                }
                Entry::Occupied(mut entry) => {
                    if stored.row_status[*entry.get()] == basic {
                        entry.insert(i);
                    }
                }
            }
        }
        let mut kept = vec![false; stored_ids.len()];
        for (row, status) in self.lprows.iter().zip(&mut out.row_status) {
            if let Some(&j) = stored_row.get(&row.id) {
                *status = stored.row_status[j];
                kept[j] = true;
            }
        }

        clean = clean && kept.iter().zip(&stored.row_status).all(|(&kept, &status)| kept || status == basic);
        let num_basic = out.col_status.iter().chain(&out.row_status).filter(|&&status| status == basic).count();
        clean = clean && num_basic == self.lprows.len();

        out.valid = false;
        out.alien = !clean;
        out.useful = true;
        (out, clean)
    }

    /// mip_warm_install: starts the LP from a basis stored by `store_basis`, adding
    /// the nonbasic cut rows of the basis that the LP lacks from the global pool or
    /// this worker's own. kFull when every one could be added, kPartial when some
    /// are gone and the basis left without them is repaired, kCold (LP unchanged)
    /// when the basis is not a stored one
    pub(super) fn warm_install(
        &mut self,
        ms: MipView<'_>,
        own: &mut HighsCutPool,
        global: &HighsDomain,
        basis: Option<&StoredBasis>,
    ) -> WarmStart {
        let Some((stored, rows)) = basis.and_then(|stored| Some((stored, stored.rows.as_ref()?))) else {
            self.cold_install(ms, own, global);
            return WarmStart::kCold;
        };
        // Its later solves can start from where this one ends
        if self.pending_solve == PendingSolve::kOriginal {
            self.cold_install(ms, own, global);
        }
        let num_model_rows = ms.num_row() as usize;
        if rows.cut_slots.len() != rows.cut_ids.len()
            || stored.row_status.len() != num_model_rows + rows.cut_ids.len()
            || stored.col_status.len() != self.num_cols() as usize
        {
            self.cold_install(ms, own, global);
            return WarmStart::kCold;
        }

        // Serial work has one pool, and it is the global one
        let master = ms.parallel_master_cuts();
        let mut in_lp: HashSet<u64> = self.lprows.iter().map(|row| row.id).collect();

        // The stored rows' ids, with a cut synced from another worker's pool taking the
        // id of its copy in the global pool
        let first = rows.first_model_row_id;
        let mut ids: Vec<u64> = (first..first + num_model_rows as u64).chain(rows.cut_ids.iter().copied()).collect();
        let mut cutset = HighsCutSet::default();
        let mut nnz = 0;
        let mut missing = false;
        let mut tight = HashSet::new();
        let mut twice = false;
        for (i, &(pool, slot)) in rows.cut_slots.iter().enumerate() {
            let k = num_model_rows + i;
            let mut found = None;
            if pool == own.index_ && own.holds_cut(slot, ids[k]) {
                found = Some((own.index_, slot));
            } else {
                let master = master.unwrap_or(&*own);
                let cut = master.find_cut(ids[k]);
                if cut != -1 {
                    found = Some((0, cut));
                    ids[k] = master.get_cut_id(cut);
                }
            }
            if stored.row_status[k] == HighsBasisStatus::kBasic {
                continue;
            }
            if found.is_none()
                && let Some(Some(copy)) = rows.carried.get(i)
            {
                // gone from the pools this worker can read: add the copy to its own
                let added = own.insert_cut_or_duplicate(
                    ms.model(),
                    ms.mipdata().debug_solution,
                    master,
                    &mut copy.index.clone(),
                    &mut copy.value.clone(),
                    copy.rhs,
                    copy.integral,
                    true,
                    false,
                );
                let (from, cut) = match added {
                    Ok(cut) => {
                        // the copy of a conflict cut needs its slack in propagation again
                        own.set_cut_is_conflict(cut, copy.conflict);
                        (own.index_, cut)
                    }
                    Err(duplicate) => duplicate,
                };
                let pool = if from == own.index_ { &*own } else { master.expect("a duplicate in the global pool") };
                ids[k] = pool.get_cut_id(cut);
                found = Some((from, cut));
            }
            let Some((from, cut)) = found else {
                missing = true;
                continue;
            };
            twice = !tight.insert(ids[k]) || twice;
            if !in_lp.insert(ids[k]) {
                continue;
            }
            cutset.cutindices.push(cut);
            cutset.cutpools.push(from);
            let pool = if from == own.index_ { &*own } else { master.expect("only parallel LPs share cuts") };
            nnz += pool.get_row_length(cut);
        }

        // a basis without some of its tight rows is no start, and neither is one with two
        // nonbasic copies of a cut: the LP keeps its own
        if missing || twice {
            self.cold_install(ms, own, global);
        }
        self.pending_solve = PendingSolve::kNone;
        if missing {
            return WarmStart::kPartial;
        }

        if cutset.num_cuts() > 0 {
            cutset.resize(nnz);
            let mut pos = 0;
            for j in 0..cutset.cutindices.len() {
                let cut = cutset.cutindices[j];
                let is_own = cutset.cutpools[j] == own.index_;
                let pool = if is_own { &*own } else { master.expect("only parallel LPs share cuts") };
                let (inds, vals) = pool.get_cut(cut);
                cutset.ar_start_[j] = pos as HighsInt;
                cutset.ar_index_[pos..pos + inds.len()].copy_from_slice(inds);
                cutset.ar_value_[pos..pos + vals.len()].copy_from_slice(vals);
                pos += inds.len();
                cutset.lower_[j] = -kHighsInf;
                cutset.upper_[j] = pool.get_rhs()[cut as usize];
                // A worker ages its own pool in its rounds, which deletes every cut not
                // marked as in an LP: only a cut of the global pool can wait for
                // perform_aging to mark it
                if is_own { own.cut_added_to_lp(cut) } else { pool.share_lp_cut(cut) }
            }
            cutset.ar_start_[cutset.cutindices.len()] = pos as HighsInt;
            self.add_cuts(ms.into(), own, &mut cutset);
        }

        let (mapped, clean) = self.map_basis(stored, &ids);
        debug_assert!(clean || twice);
        if !clean {
            return WarmStart::kPartial;
        }
        self.lpsolver.set_basis(&mapped, "HighsLpRelaxation::warmInstall");
        WarmStart::kFull
    }

    /// mip_warm_install: a copy of a basis stored by `store_basis`, with copies of
    /// its nonbasic cut rows that the pools still hold, for a node stashed to the
    /// queue. Any other basis is returned as it is.
    ///
    /// The C++ also asks the pool of another worker, which a parallel round here can't
    /// read. A row that came from there keeps the copy that it was stashed with
    pub(super) fn carry_rows(
        &self,
        ms: CutView<'_>,
        local: &HighsCutPool,
        basis: Option<&Arc<StoredBasis>>,
    ) -> Option<Arc<StoredBasis>> {
        let stored = basis?;
        let Some(rows) = stored.rows.as_ref().filter(|rows| rows.cut_slots.len() == rows.cut_ids.len()) else {
            return Some(Arc::clone(stored));
        };
        let num_model_rows = stored.row_status.len() - rows.cut_slots.len();
        let mut copy = StoredBasis::clone(stored);
        let carried = &mut copy.rows.as_mut().expect("cloned with its rows").carried;
        carried.resize(rows.cut_slots.len(), None);
        for (i, &(pool, cut)) in rows.cut_slots.iter().enumerate() {
            let pool = if pool == local.index_ { Some(local) } else { ms.parallel_master_cuts().filter(|_| pool == 0) };
            if stored.row_status[num_model_rows + i] != HighsBasisStatus::kBasic
                && let Some(pool) = pool
                && pool.holds_cut(cut, rows.cut_ids[i])
            {
                carried[i] = Some(pool.copy_cut(cut));
            }
        }
        Some(Arc::new(copy))
    }
}
