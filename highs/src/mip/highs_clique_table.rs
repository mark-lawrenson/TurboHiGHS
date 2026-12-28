//! Port of `mip/HighsCliqueTable.h` and `mip/HighsCliqueTable.cpp`.
#![forbid(unsafe_code)]

use crate::util::highs_integers::QuickRound;
use crate::lp_data::h_const::kHighsIInf;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::lp_data::h_const::HighsVarType;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_domain::{HighsDomain, ImplicationState};
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_independent_parts::HighsIndependentParts;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_hash::{HighsHashTable, HighsHashable};
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;
use std::collections::BTreeSet;
use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_branchless_by, pdqsort_by};
use crate::mip::highs_domain::Reason;
use crate::lp_data::h_const::{kHighsInf, kHighsTiny};
use crate::mip::highs_domain_change::HighsBoundType;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::std_algo::partition;
use crate::mip::highs_redcost_fixing::OrdF64;

/// What the callers of the clique table lend each other. The table itself no longer
/// prunes nodes of the queue when it adds an edge.
pub(crate) struct CliqueUpdates<'a> {
    pub debug_solution: &'a HighsDebugSol,
    pub nodequeue: &'a mut HighsNodeQueue,
    pub pruned_treeweight: &'a mut HighsCDouble,
    pub upper_limit: f64,
    pub parallel: bool,
}

impl CliqueUpdates<'_> {
    fn state<'a>(&self, implications: &'a HighsImplications) -> ImplicationState<'a> {
        implications.state(self.upper_limit, self.parallel)
    }
}

pub(crate) struct CliqueExtraction<'a> {
    pub updates: CliqueUpdates<'a>,
    pub implications: &'a mut HighsImplications,
    pub domain: &'a mut HighsDomain,
    pub ar_start_: &'a [HighsInt],
    pub ar_index_: &'a [HighsInt],
    ar_value_: &'a [f64],
    row_magnitude: &'a [f64],
    feastol: f64,
    epsilon: f64,
}

impl HighsMipSolverData {
    pub(crate) fn clique_extraction(&mut self) -> (&mut HighsCliqueTable, CliqueExtraction<'_>) {
        let updates = CliqueUpdates {
            parallel: self.parallel_lock_active(),
            upper_limit: self.progress.upper_limit,
            debug_solution: &self.debug_solution,
            nodequeue: &mut self.nodequeue,
            pruned_treeweight: &mut self.pruned_treeweight,
        };
        let inputs = CliqueExtraction {
            updates,
            implications: &mut self.implications,
            domain: &mut self.domains[0],
            ar_start_: &self.ar_start_,
            ar_index_: &self.ar_index_,
            ar_value_: &self.ar_value_,
            row_magnitude: &self.row_magnitude,
            feastol: self.progress.feastol,
            epsilon: self.progress.epsilon,
        };
        (&mut self.cliquetable, inputs)
    }

    pub fn add_clique(&mut self, vars: &mut [CliqueVar], equality: bool, origin: HighsInt) {
        let (table, mut inputs) = self.clique_extraction();
        let state = inputs.updates.state(inputs.implications);
        table.add_clique(&mut inputs.updates, state, inputs.domain, vars, equality, origin);
    }

    pub fn extract_cliques(&mut self, rows: Vec<HighsInt>, transform_rows: bool) {
        let (table, inputs) = self.clique_extraction();
        table.extract_cliques(inputs, rows, transform_rows);
    }

    pub fn extract_cliques_from_cut(&mut self, inds: &[HighsInt], vals: &[f64], rhs: f64) {
        let entries = self.num_clique_entries_after_presolve;
        let (table, mut inputs) = self.clique_extraction();
        table.extract_cliques_from_cut(
            &mut inputs.updates, inputs.implications, inputs.domain, inputs.feastol, entries, inds, vals, rhs,
        );
    }

    pub fn extract_obj_cliques(&mut self) {
        let binaries = self.progress.objective_function.get_num_binaries_in_objective();
        let (table, mut inputs) = self.clique_extraction();
        table.extract_obj_cliques(&mut inputs.updates, inputs.implications, inputs.domain, binaries, inputs.feastol);
    }
}

/// `HighsCliqueTable::CliqueVar`: the C++ bit field `col : 31, val : 1`
/// (`col : 63, val : 1` with `highsint64`), packed into one `HighsUInt` as
/// the compiler lays it out (col in the low bits), so that hashing its bytes
/// gives the C++ hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CliqueVar(pub HighsUInt);

/// Mask of the `col` bits of a `CliqueVar`.
const CLIQUEVAR_COL_MASK: HighsUInt = HighsUInt::MAX >> 1;
/// Position of the `val` bit of a `CliqueVar`.
const CLIQUEVAR_VAL_SHIFT: u32 = HighsUInt::BITS - 1;

impl CliqueVar {
    #[inline]
    pub fn new(col: HighsInt, val: HighsInt) -> Self {
        CliqueVar((col as HighsUInt & CLIQUEVAR_COL_MASK) | ((val as HighsUInt & 1) << CLIQUEVAR_VAL_SHIFT))
    }
    #[inline]
    pub fn col(&self) -> HighsInt {
        (self.0 & CLIQUEVAR_COL_MASK) as HighsInt
    }
    #[inline]
    pub fn val(&self) -> HighsInt {
        (self.0 >> CLIQUEVAR_VAL_SHIFT) as HighsInt
    }
    #[inline]
    pub fn set_col(&mut self, col: HighsInt) {
        self.0 = (self.0 & !CLIQUEVAR_COL_MASK) | (col as HighsUInt & CLIQUEVAR_COL_MASK);
    }
    #[inline]
    pub fn set_val(&mut self, val: HighsInt) {
        self.0 = (self.0 & CLIQUEVAR_COL_MASK) | ((val as HighsUInt & 1) << CLIQUEVAR_VAL_SHIFT);
    }
    #[inline]
    pub fn index(&self) -> HighsInt {
        2 * self.col() + self.val()
    }
    #[inline]
    pub fn weight(&self, sol: &[f64]) -> f64 {
        if self.val() != 0 { sol[self.col() as usize] } else { 1.0 - sol[self.col() as usize] }
    }
    #[inline]
    pub fn complement(&self) -> CliqueVar {
        CliqueVar::new(self.col(), 1 - self.val())
    }
}

impl HighsHashable for CliqueVar {
    const SIZE: usize = std::mem::size_of::<HighsUInt>();
    const ALIGN: usize = std::mem::align_of::<HighsUInt>();
    fn write_bytes(&self, out: &mut [u8]) {
        out[..Self::SIZE].copy_from_slice(&self.0.to_ne_bytes());
    }
}

/// `HighsCliqueTable::Clique`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clique {
    pub start: HighsInt,
    pub end: HighsInt,
    pub origin: HighsInt,
    pub num_zero_fixed: HighsInt,
    pub equality: bool,
}

impl Clique {
    pub fn num_active(&self) -> HighsInt {
        self.end - self.start - self.num_zero_fixed
    }
}

/// `HighsCliqueTable::Substitution`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Substitution {
    pub substcol: HighsInt,
    pub replace: CliqueVar,
}

/// `HighsCliqueTable::SizeTwoLinks`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SizeTwoLinks {
    pub prev: HighsInt,
    pub next: HighsInt,
}

/// `HighsCliqueTable::BronKerboschData`.
pub struct BronKerboschData<'a> {
    pub sol: &'a [f64],
    pub p: Vec<CliqueVar>,
    pub r: Vec<CliqueVar>,
    pub z: Vec<CliqueVar>,
    pub cliques: Vec<Vec<CliqueVar>>,
    pub neighbourhood_inds: Vec<HighsInt>,
    pub w_r: f64,
    pub min_w: f64,
    pub feastol: f64,
    pub ncalls: HighsInt,
    pub maxcalls: HighsInt,
    pub maxcliques: HighsInt,
    pub max_neighbourhood_queries: i64,
    pub num_neighbourhood_queries: i64,
}

impl<'a> BronKerboschData<'a> {
    pub fn new(sol: &'a [f64]) -> Self {
        BronKerboschData {
            sol,
            p: Vec::new(),
            r: Vec::new(),
            z: Vec::new(),
            cliques: Vec::new(),
            neighbourhood_inds: Vec::new(),
            w_r: 0.0,
            min_w: 1.05,
            feastol: 1e-6,
            ncalls: 0,
            maxcalls: 10000,
            maxcliques: 100,
            max_neighbourhood_queries: i64::MAX,
            num_neighbourhood_queries: 0,
        }
    }

    pub fn stop(&self) -> bool {
        self.maxcalls == self.ncalls || self.cliques.len() as i32 as HighsInt == self.maxcliques || self.num_neighbourhood_queries > self.max_neighbourhood_queries
    }
}

pub struct HighsCliqueTable {
    pub cliqueentries: Vec<CliqueVar>,

    pub inverted_hash_list: Vec<HighsHashTree<HighsInt, HighsInt>>,
    // the size-two cliques of each literal, with the other literal of each, so
    // that a walk over the neighbours need not look the cliques up
    pub inverted_hash_list_size_two: Vec<HighsHashTree<HighsInt, CliqueVar>>,
    pub size_two_cliques: HighsHashTable<(CliqueVar, CliqueVar), HighsInt>,
    // the clique table may contain several size-two cliques on the same edge;
    // sizeTwoCliques stores one of them, and all of them are kept in a doubly
    // linked list (indexed by clique id, -1 marks the ends)
    pub size_two_links: Vec<SizeTwoLinks>,

    pub freespaces: BTreeSet<(HighsInt, HighsInt)>,
    pub freeslots: Vec<HighsInt>,
    pub cliques: Vec<Clique>,
    pub numcliquesvar: Vec<HighsInt>,
    pub infeasvertexstack: Vec<CliqueVar>,

    pub colsubstituted: Vec<HighsInt>,
    pub substitutions: Vec<Substitution>,
    pub deletedrows: Vec<HighsInt>,
    pub cliqueextensions: Vec<(HighsInt, CliqueVar)>,
    pub iscandidate: Vec<u8>,
    // position of each clique variable (by index()) in the vector that is
    // being partitioned into cliques, -1 for variables that are not being
    // partitioned; scratch storage of the partition functions
    pub clq_var_pos: Vec<HighsInt>,
    pub col_deleted: Vec<u8>,
    pub cliquehits: Vec<u32>,
    pub cliquehitinds: Vec<HighsInt>,

    pub randgen: HighsRandom,
    pub nfixings: HighsInt,
    pub num_entries: HighsInt,
    pub max_entries: HighsInt,
    pub in_presolve_probing: bool,

    pub num_neighbourhood_queries: i64,

    // Merging a clique extends it by literals that share a clique with each of
    // its members. After a merge no unfixed literal outside the clique does,
    // and one can only start to do so by gaining a neighbour, since merging
    // adds no edges and fixing or deleting columns only removes them. So a
    // later merge of a clique with the same members needs to consider only the
    // literals that may have gained a neighbour since. edge_epoch counts
    // events, literal_edge_epoch is the event at which a literal last may have
    // gained a neighbour, and clique_maximal_epoch the event at which the clique
    // in a slot was left by a merge (0 if not, or if the slot changed since).
    pub edge_epoch: i64,
    pub literal_edge_epoch: Vec<i64>,
    pub clique_maximal_epoch: Vec<i64>,
    // set while adding a clique whose literals already share cliques pairwise
    pub adding_known_edges: bool,
    // the last slot recorded by record_maximal for each set of members, by a
    // hash of the set, since a clique is often removed and added again with the
    // same members; the members are compared before the record is used
    pub maximal_cliques: HighsHashTable<u64, HighsInt>,
    pub member_mark: Vec<u8>,
    // position of each literal in the set collect_cliques_for_subsumption
    // collects for, -1 outside it
    subset_pos: Vec<HighsInt>,
    // size-two cliques in the table with a member fixed to zero; fixing one
    // removes the clique at once, so this is 0 between such fixings
    num_size_two_zero_fixed: HighsInt,
    // Checking a set of literals for subsumption finds the cliques that hold
    // each unfixed literal of a clique and no other (its subsets) and those
    // that contain the set. A clique is a subset of a set only if the set
    // holds all its members of undeleted columns, so a new subset can only
    // come from a clique added with members no other clique has, or one that
    // changed its members or fixed one, and each such change marks one of
    // those members: set_epoch counts changes, and literal_set_epoch holds the
    // last at each literal by a clique of size two and literal_set_epoch_large
    // by a larger one. subset_free_sets holds for sets of literals the
    // change after which a check last found no subset, and subset_free_set_index
    // finds them by a hash of the set; members are compared before use.
    set_epoch: i64,
    literal_set_epoch: Vec<i64>,
    literal_set_epoch_large: Vec<i64>,
    subset_free_sets: Vec<SubsetFreeSet>,
    subset_free_set_index: HighsHashTable<u64, HighsInt>,
    // set while adding cliques whose changes are marked by the caller
    adding_known_set: bool,
}

/// `HighsCliqueTable::SubsetFreeSet`.
struct SubsetFreeSet {
    epoch: i64,
    members: Vec<CliqueVar>,
}

/// A hash of a set of literals that does not depend on their order: the sum
/// of a mix of each index.
fn literal_set_hash(vars: &[CliqueVar]) -> u64 {
    let mut hash: u64 = 0;
    for v in vars {
        let mut x = (v.index() as u64).wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        hash = hash.wrapping_add(x ^ (x >> 31));
    }
    hash
}

impl HighsCliqueTable {
    pub fn new(ncols: HighsInt) -> Self {
        let mut s = HighsCliqueTable {
            cliqueentries: Vec::new(),
            inverted_hash_list: Vec::new(),
            inverted_hash_list_size_two: Vec::new(),
            size_two_cliques: HighsHashTable::new(),
            size_two_links: Vec::new(),
            freespaces: BTreeSet::new(),
            freeslots: Vec::new(),
            cliques: Vec::new(),
            numcliquesvar: Vec::new(),
            infeasvertexstack: Vec::new(),
            colsubstituted: Vec::new(),
            substitutions: Vec::new(),
            deletedrows: Vec::new(),
            cliqueextensions: Vec::new(),
            iscandidate: Vec::new(),
            clq_var_pos: Vec::new(),
            col_deleted: Vec::new(),
            cliquehits: Vec::new(),
            cliquehitinds: Vec::new(),
            randgen: HighsRandom::new(0),
            nfixings: 0,
            num_entries: 0,
            max_entries: kHighsIInf,
            in_presolve_probing: false,
            num_neighbourhood_queries: 0,
            edge_epoch: 0,
            literal_edge_epoch: Vec::new(),
            clique_maximal_epoch: Vec::new(),
            adding_known_edges: false,
            maximal_cliques: HighsHashTable::new(),
            member_mark: Vec::new(),
            subset_pos: Vec::new(),
            num_size_two_zero_fixed: 0,
            set_epoch: 0,
            literal_set_epoch: Vec::new(),
            literal_set_epoch_large: Vec::new(),
            subset_free_sets: Vec::new(),
            subset_free_set_index: HighsHashTable::new(),
            adding_known_set: false,
        };
        s.resize(ncols as usize);
        s
    }

    pub fn resize(&mut self, ncols: usize) {
        self.inverted_hash_list.resize_with(2 * ncols, Default::default);
        self.inverted_hash_list_size_two.resize_with(2 * ncols, Default::default);
        self.literal_edge_epoch.resize(2 * ncols, 0);
        self.literal_set_epoch.resize(2 * ncols, 0);
        self.literal_set_epoch_large.resize(2 * ncols, 0);
        self.numcliquesvar.resize(2 * ncols, 0);
        self.clq_var_pos.resize(2 * ncols, -1);
        self.colsubstituted.resize(ncols, 0);
        self.col_deleted.resize(ncols, 0);
    }

    pub fn set_in_presolve_probing_flag(&mut self, in_presolve_probing: bool) {
        self.in_presolve_probing = in_presolve_probing;
    }

    pub fn get_num_entries(&self) -> HighsInt {
        self.num_entries
    }

    pub fn get_randgen(&mut self) -> &mut HighsRandom {
        &mut self.randgen
    }

    pub fn get_num_neighbourhood_queries(&mut self) -> &mut i64 {
        &mut self.num_neighbourhood_queries
    }

    // ---- private methods of the C++ ----

    pub fn unlink(&mut self, pos: HighsInt, cliqueid: HighsInt) {
        debug_assert!(pos >= 0);
        let idx = self.cliqueentries[pos as usize].index() as usize;
        self.numcliquesvar[idx] -= 1;
        let cliquelen = self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
        if cliquelen == 2 {
            self.inverted_hash_list_size_two[idx].erase(&cliqueid);
        } else {
            self.inverted_hash_list[idx].erase(&cliqueid);
        }
    }

    pub fn mark_new_edges(&mut self, cliqueid: HighsInt) {
        self.clique_maximal_epoch[cliqueid as usize] = 0;
        if self.adding_known_edges {
            return;
        }
        self.edge_epoch += 1;
        let epoch = self.edge_epoch;
        let c = self.cliques[cliqueid as usize];
        for i in c.start..c.end {
            self.literal_edge_epoch[self.cliqueentries[i as usize].index() as usize] = epoch;
        }
    }

    /// Marks a clique that has new members or fewer unfixed ones.
    pub(crate) fn mark_changed_clique(&mut self, cliqueid: HighsInt) {
        // a set holds no literal of a deleted column, so the clique is a subset of
        // a set only if the set holds each of its members whose column is not
        // deleted. mark one, in as few cliques as possible
        let mut marked: Option<usize> = None;
        let members = self.members(cliqueid);
        for v in members {
            if self.col_deleted[v.col() as usize] != 0 {
                continue;
            }
            let idx = v.index() as usize;
            if marked.is_none_or(|marked| self.numcliquesvar[idx] < self.numcliquesvar[marked]) {
                marked = Some(idx);
            }
        }
        let size_two = members.len() == 2;
        let Some(marked) = marked else { return };
        self.set_epoch += 1;
        if size_two {
            self.literal_set_epoch[marked] = self.set_epoch;
        } else {
            self.literal_set_epoch_large[marked] = self.set_epoch;
        }
    }

    /// The entries of a clique in the table.
    fn members(&self, cliqueid: HighsInt) -> &[CliqueVar] {
        let c = &self.cliques[cliqueid as usize];
        &self.cliqueentries[c.start as usize..c.end as usize]
    }

    fn record_subset_free(&mut self, clique: &[CliqueVar], epoch: i64) {
        let hash = literal_set_hash(clique);
        if let Some(&index) = self.subset_free_set_index.find(&hash) {
            // a set with the same hash takes the place of the one recorded
            let set = &mut self.subset_free_sets[index as usize];
            set.epoch = epoch;
            set.members.clear();
            set.members.extend_from_slice(clique);
            return;
        }
        self.subset_free_set_index.insert(hash, self.subset_free_sets.len() as HighsInt);
        self.subset_free_sets.push(SubsetFreeSet { epoch, members: clique.to_vec() });
    }

    /// Whether another clique has the same members and none of them fixed.
    fn has_identical_clique(&mut self, cliqueid: HighsInt) -> bool {
        let mut member_mark = std::mem::take(&mut self.member_mark);
        member_mark.resize(self.inverted_hash_list.len(), 0);
        let members = self.members(cliqueid);
        let found = if members.len() == 2 {
            // cliques on the same edge are linked
            let SizeTwoLinks { prev, next } = self.size_two_links[cliqueid as usize];
            [prev, next].iter().any(|&other| other != -1 && self.cliques[other as usize].num_zero_fixed == 0)
        } else {
            let mut fewest = members[0];
            for &v in &members[1..] {
                if self.num_cliques_var(v) < self.num_cliques_var(fewest) {
                    fewest = v;
                }
            }
            for v in members {
                member_mark[v.index() as usize] = 1;
            }
            let found = self.inverted_hash_list[fewest.index() as usize].for_each_until(|&other, _| {
                other != cliqueid && self.cliques[other as usize].num_zero_fixed == 0 && {
                    let others = self.members(other);
                    others.len() == members.len() && others.iter().all(|v| member_mark[v.index() as usize] != 0)
                }
            });
            for v in members {
                member_mark[v.index() as usize] = 0;
            }
            found
        };
        self.member_mark = member_mark;
        found
    }

    /// The outcome of `clique_subsumption` for the given set if a recorded check
    /// shows it has no subset in the table, without searching the cliques of every
    /// member: whether the set is redundant, the dominating origin and the identical
    /// clique, as `clique_subsumption` would set them.
    fn subsumption_unchanged(&mut self, clique: &[CliqueVar]) -> Option<(bool, HighsInt, HighsInt)> {
        if clique.is_empty() {
            return None;
        }
        let &index = self.subset_free_set_index.find(&literal_set_hash(clique))?;
        if self.subset_free_sets[index as usize].members.len() != clique.len() {
            return None;
        }
        let mut member_mark = std::mem::take(&mut self.member_mark);
        member_mark.resize(self.inverted_hash_list.len(), 0);
        for v in clique {
            member_mark[v.index() as usize] = 1;
        }
        let result = self.subsumption_since(clique, &self.subset_free_sets[index as usize], &member_mark);
        for v in clique {
            member_mark[v.index() as usize] = 0;
        }
        self.member_mark = member_mark;
        result
    }

    /// `subsumption_unchanged` once the members of the set are marked.
    fn subsumption_since(&self, clique: &[CliqueVar], record: &SubsetFreeSet, member_mark: &[u8]) -> Option<(bool, HighsInt, HighsInt)> {
        let is_member = |v: &CliqueVar| member_mark[v.index() as usize] != 0;
        if !record.members.iter().all(is_member) {
            return None;
        }
        let num_vars = clique.len() as HighsInt;

        // a subset that is new since the record holds a literal of the set marked
        // since, so it is among the cliques of those literals. clique_subsumption
        // counts the members of a clique in the set as its hits
        let is_subset = |cliqueid: HighsInt| {
            let members = self.members(cliqueid);
            let num_zero_fixed = self.cliques[cliqueid as usize].num_zero_fixed;
            let mut misses = 0;
            for v in members {
                if !is_member(v) {
                    misses += 1;
                    if misses > num_zero_fixed {
                        return false;
                    }
                }
            }
            // a subset has as many hits as unfixed members; with as many as the set
            // has members it contains the set
            misses == num_zero_fixed && members.len() as HighsInt - misses != num_vars
        };
        // a clique of size two with both members in the set is a subset unless
        // it is the set or has a member fixed; those on one edge are linked
        let edge_is_subset = |v: CliqueVar, w: CliqueVar| {
            if num_vars == 2 {
                return false;
            }
            let mut c = self.size_two_cliques.find(&sorted_edge(v, w)).copied().unwrap_or(-1);
            while c != -1 {
                if self.cliques[c as usize].num_zero_fixed == 0 {
                    return true;
                }
                c = self.size_two_links[c as usize].next;
            }
            false
        };
        for &v in clique {
            let idx = v.index() as usize;
            if self.literal_set_epoch_large[idx] > record.epoch && self.inverted_hash_list[idx].for_each_until(|&c, _| is_subset(c)) {
                return None;
            }
            if self.literal_set_epoch[idx] > record.epoch {
                let new_subset = if num_vars <= self.numcliquesvar[idx] {
                    clique.iter().any(|&w| w != v && edge_is_subset(v, w))
                } else {
                    self.inverted_hash_list_size_two[idx].for_each_until(|&c, _| is_subset(c))
                };
                if new_subset {
                    return None;
                }
            }
        }

        // every clique that contains the set contains each literal, so search
        // those of the literal in the fewest cliques
        let mut fewest = clique[0];
        for &v in clique {
            if self.num_cliques_var(v) < self.num_cliques_var(fewest) {
                fewest = v;
            }
        }
        let mut redundant = false;
        let mut dominating_origin = kHighsIInf;
        let mut identical: Vec<HighsInt> = Vec::new();
        let mut check_superset = |cliqueid: HighsInt| {
            let members = self.members(cliqueid);
            let len = members.len() as HighsInt;
            let mut misses = len - num_vars;
            if misses < 0 {
                return;
            }
            for v in members {
                if !is_member(v) {
                    misses -= 1;
                    if misses < 0 {
                        return;
                    }
                }
            }
            redundant = true;
            if len == num_vars {
                identical.push(cliqueid);
            }
            let origin = self.cliques[cliqueid as usize].origin;
            if origin != kHighsIInf && origin != -1 {
                dominating_origin = origin;
            }
        };
        self.inverted_hash_list[fewest.index() as usize].for_each(|&c, _| check_superset(c));
        if num_vars <= 2 {
            self.inverted_hash_list_size_two[fewest.index() as usize].for_each(|&c, _| check_superset(c));
        }
        // clique_subsumption reports the last identical clique in the order it
        // meets the cliques of the first literal
        let mut identical_clique = -1;
        if identical.len() == 1 {
            identical_clique = identical[0];
        } else if identical.len() > 1 {
            let mut find_last = |cliqueid: HighsInt| {
                if identical.contains(&cliqueid) {
                    identical_clique = cliqueid;
                }
            };
            let first = clique[0].index() as usize;
            self.inverted_hash_list[first].for_each(|&c, _| find_last(c));
            if num_vars <= 2 {
                self.inverted_hash_list_size_two[first].for_each(|&c, _| find_last(c));
            }
        }
        Some((redundant, dominating_origin, identical_clique))
    }

    pub fn member_set_hash(&self, cliqueid: HighsInt) -> u64 {
        let c = self.cliques[cliqueid as usize];
        literal_set_hash(&self.cliqueentries[c.start as usize..c.end as usize])
    }

    pub fn record_maximal(&mut self, cliqueid: HighsInt, epoch: i64) {
        self.clique_maximal_epoch[cliqueid as usize] = epoch;
        let hash = self.member_set_hash(cliqueid);
        *self.maximal_cliques.index_mut(&hash) = cliqueid;
    }

    /// Whether the clique last recorded for the hash of the given literals is
    /// in the table and contains each unfixed one of them, which then occur once.
    pub fn recorded_clique_contains(&mut self, globaldom: &HighsDomain, cliquevars: &[CliqueVar]) -> bool {
        let other = match self.maximal_cliques.find(&literal_set_hash(cliquevars)) {
            Some(&o) => o,
            None => return false,
        };
        let oc = self.cliques[other as usize];
        if oc.start == -1 {
            return false;
        }
        self.member_mark.resize(self.inverted_hash_list.len(), 0);
        for i in oc.start..oc.end {
            self.member_mark[self.cliqueentries[i as usize].index() as usize] = 1;
        }
        // each unfixed entry must be a member, and no entry may occur twice
        let mut contained = true;
        for v in cliquevars {
            if !contained {
                break;
            }
            if globaldom.is_fixed(v.col()) {
                continue;
            }
            contained = self.member_mark[v.index() as usize] != 0;
            self.member_mark[v.index() as usize] = 0;
        }
        for i in oc.start..oc.end {
            self.member_mark[self.cliqueentries[i as usize].index() as usize] = 0;
        }
        contained
    }

    /// The event recorded for the members of the clique in the slot, 0 if none.
    pub fn maximal_epoch(&mut self, cliqueid: HighsInt) -> i64 {
        let cid = cliqueid as usize;
        if self.clique_maximal_epoch[cid] != 0 {
            return self.clique_maximal_epoch[cid];
        }
        // look for another slot with the same members and a record
        let other = match self.maximal_cliques.find(&self.member_set_hash(cliqueid)) {
            Some(&o) => o,
            None => return 0,
        };
        let (oc, cc) = (self.cliques[other as usize], self.cliques[cid]);
        if other == cliqueid || oc.start == -1 || self.clique_maximal_epoch[other as usize] == 0 || oc.end - oc.start != cc.end - cc.start {
            return 0;
        }
        self.member_mark.resize(self.inverted_hash_list.len(), 0);
        for i in oc.start..oc.end {
            self.member_mark[self.cliqueentries[i as usize].index() as usize] = 1;
        }
        let mut same_members = true;
        let mut i = cc.start;
        while i != cc.end && same_members {
            same_members = self.member_mark[self.cliqueentries[i as usize].index() as usize] != 0;
            i += 1;
        }
        for i in oc.start..oc.end {
            self.member_mark[self.cliqueentries[i as usize].index() as usize] = 0;
        }
        if same_members { self.clique_maximal_epoch[other as usize] } else { 0 }
    }

    pub fn link(&mut self, pos: HighsInt, cliqueid: HighsInt) {
        debug_assert!(pos >= 0);
        debug_assert!(self.col_deleted[self.cliqueentries[pos as usize].col() as usize] == 0);
        let idx = self.cliqueentries[pos as usize].index() as usize;
        self.numcliquesvar[idx] += 1;
        self.clique_maximal_epoch[cliqueid as usize] = 0;
        if !self.adding_known_edges {
            self.edge_epoch += 1;
            self.literal_edge_epoch[idx] = self.edge_epoch;
        }
        let Clique { start, end, .. } = self.cliques[cliqueid as usize];
        if end - start == 2 {
            let other = self.cliqueentries[if pos == start { start + 1 } else { start } as usize];
            self.inverted_hash_list_size_two[idx].insert(cliqueid, other);
        } else {
            self.inverted_hash_list[idx].insert(cliqueid, pos);
        }
    }

    /// `findCommonCliqueId(numQueries, v1, v2) const`.
    pub fn find_common_clique_id_counted(&self, num_queries: &mut i64, v1: CliqueVar, v2: CliqueVar) -> HighsInt {
        *num_queries += 1;
        if !self.inverted_hash_list_size_two[v1.index() as usize].empty()
            && !self.inverted_hash_list_size_two[v2.index() as usize].empty()
        {
            if let Some(&id) = self.size_two_cliques.find(&sorted_edge(v1, v2)) {
                return id;
            }
        }
        let h1 = &self.inverted_hash_list[v1.index() as usize];
        let h2 = &self.inverted_hash_list[v2.index() as usize];
        match h1.find_common(h2) {
            Some(e) => *e.key(),
            None => -1,
        }
    }

    /// `findCommonCliqueId(v1, v2)`: counts in `numNeighbourhoodQueries`.
    pub fn find_common_clique_id(&mut self, v1: CliqueVar, v2: CliqueVar) -> HighsInt {
        let mut n = self.num_neighbourhood_queries;
        let r = self.find_common_clique_id_counted(&mut n, v1, v2);
        self.num_neighbourhood_queries = n;
        r
    }

    pub fn process_infeasible_vertices(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain) {
        while !self.infeasvertexstack.is_empty() && !globaldom.infeasible() {
            let mut v = self.infeasvertexstack.pop().unwrap().complement();

            self.resolve_substitution(&mut v);
            let wasfixed = globaldom.is_fixed(v.col());
            globaldom.fix_col(state.with_cliques(self), v.col(), v.val() as f64, Reason::unspecified());
            if globaldom.infeasible() {
                return;
            }
            if !wasfixed {
                self.nfixings += 1;
            }
            if self.col_deleted[v.col() as usize] != 0 {
                continue;
            }
            self.col_deleted[v.col() as usize] = 1;

            let v_hash_lists = std::mem::take(&mut self.inverted_hash_list[v.index() as usize]);
            let v_hash_lists_size_two = std::mem::take(&mut self.inverted_hash_list_size_two[v.index() as usize]);

            let mut fix_others_and_remove = |t: &mut HighsCliqueTable, cliqueid: HighsInt| -> bool {
                let start = t.cliques[cliqueid as usize].start;
                let end = t.cliques[cliqueid as usize].end;

                for i in start..end {
                    let e = t.cliqueentries[i as usize];
                    if e.col() == v.col() || t.col_deleted[e.col() as usize] != 0 {
                        continue;
                    }
                    if !t.fix_col(state, globaldom, e, false) {
                        return true;
                    }
                }

                t.remove_clique(cliqueid, true);
                false
            };

            let infeas = v_hash_lists.for_each_until(|&cliqueid, _| fix_others_and_remove(self, cliqueid));
            if infeas {
                return;
            }

            let infeas = v_hash_lists_size_two.for_each_until(|&cliqueid, _| fix_others_and_remove(self, cliqueid));
            if infeas {
                return;
            }

            let v_hash_lists = std::mem::take(&mut self.inverted_hash_list[v.complement().index() as usize]);
            let v_hash_lists_size_two = std::mem::take(&mut self.inverted_hash_list_size_two[v.complement().index() as usize]);

            v_hash_lists_size_two.for_each(|&cliqueid, _| {
                let num_zero_fixed = &mut self.cliques[cliqueid as usize].num_zero_fixed;
                if *num_zero_fixed == 0 {
                    self.num_size_two_zero_fixed += 1;
                }
                *num_zero_fixed += 1;
                self.mark_changed_clique(cliqueid);
                self.fix_last_active_and_remove(state, globaldom, cliqueid);
            });

            debug_assert!(self.cliquehitinds.is_empty());
            let mut clq: Vec<CliqueVar> = Vec::new();
            let in_presolve_probing = self.in_presolve_probing;
            v_hash_lists.for_each(|&cliqueid, _| {
                let cid = cliqueid as usize;
                self.cliques[cid].num_zero_fixed += 1;
                self.mark_changed_clique(cliqueid);
                if self.cliques[cid].num_active() <= 1 {
                    self.fix_last_active_and_remove(state, globaldom, cliqueid);
                } else if !in_presolve_probing
                    && self.cliques[cid].num_zero_fixed >= HighsInt::max(10, (self.cliques[cid].end - self.cliques[cid].start) >> 1)
                {
                    let equality = self.cliques[cid].equality;
                    let origin = self.cliques[cid].origin;
                    clq.clear();
                    clq.extend_from_slice(&self.cliqueentries[self.cliques[cid].start as usize..self.cliques[cid].end as usize]);

                    debug_assert!(
                        clq.iter().map(|x| self.col_deleted[x.col() as usize] as HighsInt).sum::<HighsInt>()
                            == self.cliques[cid].num_zero_fixed
                    );

                    self.remove_clique(cliqueid, false);
                    let n = {
                        let cd = &self.col_deleted;
                        remove_if_clq(&mut clq, |x| globaldom.is_fixed_to_val(x.col(), 1 - x.val()) || cd[x.col() as usize] != 0)
                    };
                    clq.truncate(n);
                    if clq.len() > 1 {
                        self.do_add_clique(&clq, equality, origin);
                    } else if equality {
                        if clq.is_empty() || globaldom.is_fixed_to_val(clq[0].col(), 1 - clq[0].val()) {
                            globaldom.mark_infeasible(Reason::unspecified());
                        } else if !globaldom.is_fixed(clq[0].col()) {
                            self.fix_col(state, globaldom, clq[0].complement(), false);
                        }
                    }
                }
            });
        }

        self.propagate_and_cleanup(state, globaldom);
    }

    pub fn propagate_and_cleanup(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain) {
        let mut start = globaldom.get_domain_change_stack().len();
        globaldom.propagate(state.with_cliques(self));
        let mut end = globaldom.get_domain_change_stack().len();

        while !globaldom.infeasible() && start != end {
            for k in start..end {
                let col = globaldom.get_domain_change_stack()[k].column;
                if !globaldom.is_fixed(col) {
                    continue;
                }
                let lb = globaldom.col_lower_[col as usize];
                if lb != 1.0 && lb != 0.0 {
                    continue;
                }

                let fixval = lb as HighsInt;
                let v = CliqueVar::new(col, 1 - fixval);
                if self.num_cliques_var(v) != 0 {
                    self.vertex_infeasible(state, globaldom, col, 1 - fixval);
                    if globaldom.infeasible() {
                        return;
                    }
                }
            }
            start = globaldom.get_domain_change_stack().len();
            globaldom.propagate(state.with_cliques(self));
            end = globaldom.get_domain_change_stack().len();
        }
    }

    pub fn add_size_two_clique(&mut self, cliqueid: HighsInt) {
        let start = self.cliques[cliqueid as usize].start;
        if self.cliques[cliqueid as usize].end - start != 2 {
            return;
        }
        let edge = sorted_edge(self.cliqueentries[start as usize], self.cliqueentries[start as usize + 1]);
        let prev = match self.size_two_cliques.find(&edge) {
            None => {
                // first clique on this edge
                self.size_two_cliques.insert(edge, cliqueid);
                self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev: -1, next: -1 };
                return;
            }
            Some(&p) => p,
        };
        // insert the clique after the stored one
        let next = self.size_two_links[prev as usize].next;
        self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev, next };
        self.size_two_links[prev as usize].next = cliqueid;
        if next != -1 {
            self.size_two_links[next as usize].prev = cliqueid;
        }
    }

    pub fn remove_size_two_clique(&mut self, cliqueid: HighsInt) {
        let start = self.cliques[cliqueid as usize].start;
        if self.cliques[cliqueid as usize].end - start != 2 {
            return;
        }
        let prev = self.size_two_links[cliqueid as usize].prev;
        let next = self.size_two_links[cliqueid as usize].next;
        if prev != -1 {
            self.size_two_links[prev as usize].next = next;
        } else {
            // the clique is the stored one, so store the next one if there is one
            let edge = sorted_edge(self.cliqueentries[start as usize], self.cliqueentries[start as usize + 1]);
            let id = self.size_two_cliques.find_mut(&edge);
            debug_assert!(id.as_ref().map_or(false, |x| **x == cliqueid));
            if next != -1 {
                *id.unwrap() = next;
            } else {
                self.size_two_cliques.erase(&edge);
            }
        }
        if next != -1 {
            self.size_two_links[next as usize].prev = prev;
        }
        self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev: -1, next: -1 };
    }

    pub fn record_substitution(&mut self, substitution: Substitution) {
        self.substitutions.push(substitution);
        self.colsubstituted[substitution.substcol as usize] = self.substitutions.len() as HighsInt;

        self.replace_literal(CliqueVar::new(substitution.substcol, 1), substitution.replace);
        self.replace_literal(CliqueVar::new(substitution.substcol, 0), substitution.replace.complement());
    }

    pub fn replace_literal(&mut self, substituted_var: CliqueVar, replacement_var: CliqueVar) {
        let si = substituted_var.index() as usize;
        let ri = replacement_var.index() as usize;
        self.numcliquesvar[ri] += self.numcliquesvar[si];
        self.numcliquesvar[si] = 0;

        let subst_list = std::mem::take(&mut self.inverted_hash_list[si]);
        let mut replaced: Vec<HighsInt> = Vec::new();
        {
            let replace_list = &mut self.inverted_hash_list[ri];
            let entries = &mut self.cliqueentries;
            subst_list.for_each(|&cliqueid, &location| {
                replace_list.insert(cliqueid, location);
                entries[location as usize] = replacement_var;
                replaced.push(cliqueid);
            });
        }
        // each clique holds the substituted literal once, so marking after the
        // loop sees the same members and gives the same epochs as in it
        for cliqueid in replaced {
            self.mark_new_edges(cliqueid);
            self.mark_changed_clique(cliqueid);
        }
        // subst_list is dropped: substList.clear()

        let subst_list_size_two = std::mem::take(&mut self.inverted_hash_list_size_two[si]);
        let mut ids: Vec<HighsInt> = Vec::new();
        subst_list_size_two.for_each(|&cliqueid, _| ids.push(cliqueid));
        for cliqueid in ids {
            let mut pos = self.cliques[cliqueid as usize].start;
            let mut other_pos = pos + 1;

            if self.cliqueentries[other_pos as usize] == substituted_var {
                std::mem::swap(&mut pos, &mut other_pos);
            }

            // the other literal may be the replacement or its complement, or the
            // substituted one if an earlier substitution left it twice in the clique
            let other = self.cliqueentries[other_pos as usize];
            self.inverted_hash_list_size_two[ri].insert(cliqueid, other);
            if let Some(stored_at_other) = self.inverted_hash_list_size_two[other.index() as usize].find_mut(&cliqueid) {
                *stored_at_other = replacement_var;
            }
            self.remove_size_two_clique(cliqueid);
            self.cliqueentries[pos as usize] = replacement_var;
            self.add_size_two_clique(cliqueid);
            self.mark_new_edges(cliqueid);
            self.mark_changed_clique(cliqueid);
        }
    }

    // ---- public methods ----

    pub fn partition_neighbourhood(&self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        self.query_neighbourhood(neighbourhood_inds, num_neighbourhood_queries, v, q);

        for i in 0..neighbourhood_inds.len() {
            q.swap(i, neighbourhood_inds[i] as usize);
        }

        neighbourhood_inds.len() as HighsInt
    }

    pub fn shrink_to_neighbourhood(&mut self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        self.query_neighbourhood(neighbourhood_inds, num_neighbourhood_queries, v, q);

        for i in 0..neighbourhood_inds.len() {
            q[i] = q[neighbourhood_inds[i] as usize];
        }

        neighbourhood_inds.len() as HighsInt
    }

    /// `fixCol(globaldom, v, doProcessInfeasibleVertices = false)`.
    pub fn fix_col(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, v: CliqueVar, do_process_infeasible_vertices: bool) -> bool {
        let wasfixed = globaldom.is_fixed(v.col());
        globaldom.fix_col(state.with_cliques(self), v.col(), (1 - v.val()) as f64, Reason::unspecified());
        if globaldom.infeasible() {
            return false;
        }
        if !wasfixed {
            self.nfixings += 1;
            self.infeasvertexstack.push(v);
            if do_process_infeasible_vertices {
                self.process_infeasible_vertices(state, globaldom);
            }
        }
        true
    }

    pub fn process_new_edge(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, mut v1: CliqueVar, mut v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            if v1.val() == v2.val() {
                self.fix_col(state, globaldom, v1, true);
                return false;
            }
            return true;
        }

        if self.have_common_clique(v1.complement(), v2) {
            self.fix_col(state, globaldom, v2, true);
            false
        } else if self.have_common_clique(v2.complement(), v1) {
            self.fix_col(state, globaldom, v1, true);
            false
        } else {
            // return if complements are not in a clique
            if !self.found_cover(state, globaldom, v1.complement(), v2.complement()) {
                return false;
            }
            if globaldom.infeasible() {
                return true;
            }

            self.found_cover(state, globaldom, v1, v2);
            if globaldom.is_fixed(v1.col()) || globaldom.is_fixed(v2.col()) || globaldom.infeasible() {
                return true;
            }

            let substitution = if v2.col() < v1.col() {
                if v1.val() == 1 {
                    v2 = v2.complement();
                }
                Substitution { substcol: v1.col(), replace: v2 }
            } else {
                if v2.val() == 1 {
                    v1 = v1.complement();
                }
                Substitution { substcol: v2.col(), replace: v1 }
            };

            self.record_substitution(substitution);

            true
        }
    }

    /// `doAddClique(cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    /// Returns the id of the added clique, or -1 if none was added.
    pub fn do_add_clique(&mut self, cliquevars: &[CliqueVar], equality: bool, origin: HighsInt) -> HighsInt {
        let numcliquevars = cliquevars.len() as HighsInt;
        // a clique without at least two members says nothing
        if numcliquevars < 2 {
            return -1;
        }

        let cliqueid: HighsInt;

        if self.freeslots.is_empty() {
            cliqueid = self.cliques.len() as HighsInt;
            self.cliques.push(Clique::default());
            self.size_two_links.push(SizeTwoLinks { prev: -1, next: -1 });
            self.clique_maximal_epoch.push(0);
        } else {
            cliqueid = self.freeslots.pop().unwrap();
        }
        let cid = cliqueid as usize;

        self.cliques[cid].equality = equality;
        self.cliques[cid].origin = origin;

        let max_end: HighsInt;
        let found = if self.freespaces.is_empty() {
            None
        } else {
            self.freespaces.range((numcliquevars, -1)..).next().copied()
        };
        match found {
            None => {
                self.cliques[cid].start = self.cliqueentries.len() as HighsInt;
                self.cliques[cid].end = self.cliques[cid].start + numcliquevars;
                max_end = self.cliques[cid].end;
                self.cliqueentries.resize(self.cliques[cid].end as usize, CliqueVar::default());
            }
            Some(freespace) => {
                self.freespaces.remove(&freespace);
                self.cliques[cid].start = freespace.1;
                self.cliques[cid].end = self.cliques[cid].start + numcliquevars;
                max_end = self.cliques[cid].start + freespace.0;
            }
        }

        self.cliques[cid].num_zero_fixed = 0;

        let mut fixtozero = false;
        let mut k = self.cliques[cid].start;
        for i in 0..numcliquevars as usize {
            let mut v = cliquevars[i];

            self.resolve_substitution(&mut v);
            // presolve may have applied the substitution the other way round, and
            // then the column that replaces this one is gone
            if self.col_deleted[v.col() as usize] != 0 {
                v = cliquevars[i];
            }

            // leave out a member whose column is deleted, since num_zero_fixed only
            // counts those deleted from now on. the column need not be fixed to
            // zero, so one of the others need not be one
            if self.col_deleted[v.col() as usize] != 0 {
                self.cliques[cid].equality = false;
                continue;
            }

            if fixtozero {
                self.infeasvertexstack.push(v);
                continue;
            }

            // due to substitutions the variable may occur together with its
            // complement in this clique and we can fix all other variables in the
            // clique to zero:
            //          x + ~x + ... <= 1
            //   <=> x + 1 - x + ... <= 1
            //   <=>             ... <= 0
            let clq_has_v_compl = if numcliquevars == 2 {
                self.inverted_hash_list_size_two[v.complement().index() as usize].contains(&cliqueid)
            } else {
                self.inverted_hash_list[v.complement().index() as usize].contains(&cliqueid)
            };

            if clq_has_v_compl {
                fixtozero = true;
                for j in self.cliques[cid].start..k {
                    if self.cliqueentries[j as usize].col() != v.col() {
                        self.infeasvertexstack.push(self.cliqueentries[j as usize]);
                    }
                    self.unlink(j, cliqueid);
                }
                k = self.cliques[cid].start;
                continue;
            }

            // due to substitutions the variable may occur twice in this clique and
            // we can fix it to zero:  x + x + ... <= 1  <=>  2x <= 1 <=> x <= 0.5
            // <=> x = 0
            let inserted = if numcliquevars == 2 {
                let start = self.cliques[cid].start;
                if k == start {
                    // the second literal takes the place of this one below
                    self.inverted_hash_list_size_two[v.index() as usize].insert(cliqueid, v)
                } else {
                    let first = self.cliqueentries[start as usize];
                    let inserted = self.inverted_hash_list_size_two[v.index() as usize].insert(cliqueid, first);
                    if inserted {
                        *self.inverted_hash_list_size_two[first.index() as usize].find_mut(&cliqueid).unwrap() = v;
                    }
                    inserted
                }
            } else {
                self.inverted_hash_list[v.index() as usize].insert(cliqueid, k)
            };

            if !inserted {
                self.infeasvertexstack.push(v);
                continue;
            }

            self.cliqueentries[k as usize] = v;
            self.numcliquesvar[v.index() as usize] += 1;
            k += 1;
        }

        if max_end > k {
            if self.cliqueentries.len() as HighsInt == max_end {
                self.cliqueentries.truncate(k as usize);
            } else {
                self.freespaces.insert((max_end - k, k));
            }

            if self.cliques[cid].end > k {
                match k - self.cliques[cid].start {
                    0 => {
                        // clique empty, so just mark it as deleted
                        self.cliques[cid].start = -1;
                        self.cliques[cid].end = -1;
                        self.freeslots.push(cliqueid);
                        return -1;
                    }
                    1 => {
                        // size 1 clique is redundant, so unlink the single linked
                        // entry and mark it as deleted
                        self.unlink(self.cliques[cid].start, cliqueid);
                        self.cliques[cid].start = -1;
                        self.cliques[cid].end = -1;
                        self.freeslots.push(cliqueid);
                        return -1;
                    }
                    2 => {
                        // due to substitutions the clique became smaller and is now
                        // of size two as a result we need to link it to the size
                        // two cliqueset instead of the normal cliqueset
                        let start = self.cliques[cid].start;
                        self.unlink(start, cliqueid);
                        self.unlink(start + 1, cliqueid);

                        self.cliques[cid].end = k;

                        self.link(start, cliqueid);
                        self.link(start + 1, cliqueid);
                    }
                    _ => {
                        self.cliques[cid].end = k;
                    }
                }
            }
        }

        let clique_len = self.cliques[cid].end - self.cliques[cid].start;
        self.num_entries += clique_len;
        self.add_size_two_clique(cliqueid);
        self.mark_new_edges(cliqueid);
        // a clique with the same members as one in the table gives no set a subset
        // that it did not have
        if !self.adding_known_set && !self.has_identical_clique(cliqueid) {
            self.mark_changed_clique(cliqueid);
        }
        cliqueid
    }

    /// `addClique(mipsolver, cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    pub(crate) fn add_clique(
        &mut self,
        updates: &mut CliqueUpdates<'_>,
        state: ImplicationState<'_>,
        globaldom: &mut HighsDomain,
        cliquevars: &mut [CliqueVar],
        equality: bool,
        origin: HighsInt,
    ) {
        updates.debug_solution.check_clique(cliquevars);

        // lambda for checking the (complemented) clique
        let mut check_clique = |t: &mut HighsCliqueTable, cv: &mut [CliqueVar], gd: &mut HighsDomain, has_new_edge: &mut bool, complement: bool| {
            if complement {
                for v in cv.iter_mut() {
                    *v = v.complement();
                }
            }
            let done = t.fix_all_vars_in_clique(state, gd, cv, has_new_edge);
            if complement {
                for v in cv.iter_mut() {
                    *v = v.complement();
                }
            }
            done
        };

        // resolve substitutions
        for v in cliquevars.iter_mut() {
            self.resolve_substitution(v);
        }

        // initialise flag
        let mut has_new_edge = false;

        // check if all variables can be fixed or infeasibility is detected
        if check_clique(self, cliquevars, globaldom, &mut has_new_edge, false) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }

        if cliquevars.len() == 2 && equality {
            // try complemented clique
            if check_clique(self, cliquevars, globaldom, &mut has_new_edge, true) {
                return;
            }
            if globaldom.infeasible() {
                return;
            }
        }

        if !has_new_edge && origin == kHighsIInf {
            return;
        }

        // processing the new edges above may have fixed an entry to one (e.g. a
        // column and its complement after resolving substitutions). then every
        // other entry is zero, and dropping the fixed entries below would leave a
        // wrong equality clique
        if self.fix_others_if_one_is_set(state, globaldom, cliquevars) {
            return;
        }

        // the checks above looked at every pair of unfixed entries unless the
        // clique was too large
        let known_edges = !has_new_edge && cliquevars.len() <= MAX_NUM_CLIQUE_VARS;
        let numcliquevars = remove_if_clq(cliquevars, |v| globaldom.is_fixed(v.col()));
        if numcliquevars < 2 {
            return;
        }

        self.adding_known_edges = known_edges;
        self.do_add_clique(&cliquevars[..numcliquevars], equality, origin);
        self.adding_known_edges = false;
        self.process_infeasible_vertices(state, globaldom);
    }

    /// `removeClique(cliqueid, recordDeletedRow = true)`.
    pub fn remove_clique(&mut self, cliqueid: HighsInt, record_deleted_row: bool) {
        let cid = cliqueid as usize;
        if record_deleted_row && self.cliques[cid].origin != kHighsIInf && self.cliques[cid].origin != -1 {
            self.deletedrows.push(self.cliques[cid].origin);
        }

        let start = self.cliques[cid].start;
        debug_assert!(start != -1);
        let end = self.cliques[cid].end;
        let len = end - start;
        if len == 2 && self.cliques[cid].num_zero_fixed != 0 {
            self.num_size_two_zero_fixed -= 1;
        }
        self.remove_size_two_clique(cliqueid);

        for i in start..end {
            self.unlink(i, cliqueid);
        }

        self.freeslots.push(cliqueid);
        self.freespaces.insert((len, start));

        self.cliques[cid].start = -1;
        self.cliques[cid].end = -1;
        self.clique_maximal_epoch[cid] = 0;
        self.num_entries -= len;
    }

    pub fn fix_last_active_and_remove(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, cliqueid: HighsInt) {
        let cid = cliqueid as usize;
        if self.cliques[cid].equality && self.cliques[cid].num_active() == 1 {
            for i in self.cliques[cid].start..self.cliques[cid].end {
                let e = self.cliqueentries[i as usize];
                if self.col_deleted[e.col() as usize] != 0 {
                    continue;
                }
                if !globaldom.is_fixed(e.col()) {
                    self.fix_col(state, globaldom, e.complement(), false);
                } else if globaldom.col_lower_[e.col() as usize] != e.val() as f64 {
                    globaldom.mark_infeasible(Reason::unspecified());
                }
                break;
            }
        }
        self.remove_clique(cliqueid, true);
    }

    /// `resolveSubstitution(CliqueVar& v)`.
    pub fn resolve_substitution(&self, v: &mut CliqueVar) {
        while self.colsubstituted[v.col() as usize] != 0 {
            let subst = self.substitutions[self.colsubstituted[v.col() as usize] as usize - 1];
            *v = if v.val() == 1 { subst.replace } else { subst.replace.complement() };
        }
    }

    /// `resolveSubstitution(col, val, rhs)`.
    pub fn resolve_substitution_col(&self, col: &mut HighsInt, val: &mut f64, offset: &mut f64) {
        while self.colsubstituted[*col as usize] != 0 {
            let subst = self.substitutions[self.colsubstituted[*col as usize] as usize - 1];
            if subst.replace.val() == 0 {
                *offset += *val;
                *val = -*val;
            }
            *col = subst.replace.col();
        }
    }

    pub fn get_deleted_rows(&mut self) -> &mut Vec<HighsInt> {
        &mut self.deletedrows
    }

    pub fn get_substitutions(&self) -> &Vec<Substitution> {
        &self.substitutions
    }

    pub fn clear_substitutions(&mut self) {
        for subst in self.substitutions.iter() {
            self.colsubstituted[subst.substcol as usize] = 0;
        }
        self.substitutions.clear();
    }

    pub fn get_substitution(&self, col: HighsInt) -> Option<&Substitution> {
        let c = self.colsubstituted[col as usize];
        if c != 0 { Some(&self.substitutions[c as usize - 1]) } else { None }
    }

    pub fn get_clique_extensions(&mut self) -> &mut Vec<(HighsInt, CliqueVar)> {
        &mut self.cliqueextensions
    }

    pub fn set_max_entries(&mut self, num_nz: HighsInt) {
        self.max_entries = 2000000 + 10 * num_nz;
    }

    pub fn is_full(&self) -> bool {
        self.num_entries >= self.max_entries
    }

    pub fn get_num_fixings(&self) -> HighsInt {
        self.nfixings
    }

    /// `cliquePartition(clqVars, partitionStart)`.
    pub fn clique_partition(&mut self, clq_vars: &mut Vec<CliqueVar>, partition_start: &mut Vec<HighsInt>) {
        let n = clq_vars.len() as HighsInt;
        self.randgen.shuffle(clq_vars.as_mut_slice(), n);

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = n;
        partition_start.clear();
        partition_start.reserve(clq_vars.len());

        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        let mut pos = 0;
        while pos < num_clq_vars {
            partition_start.push(pos);
            pos = self.extend_clique(&mut neighbourhood_inds, &mut vars, pos, num_clq_vars, None);
        }
        partition_start.push(num_clq_vars);
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;
    }

    /// `cliquePartition(objective, clqVars, partitionStart)`.
    pub fn clique_partition_objective(&mut self, objective: &[f64], clq_vars: &mut Vec<CliqueVar>, partition_start: &mut Vec<HighsInt>) {
        let n = clq_vars.len() as HighsInt;
        self.randgen.shuffle(clq_vars.as_mut_slice(), n);

        let mut objective_order = |v1: &CliqueVar, v2: &CliqueVar| {
            (2 * v1.val() - 1) as f64 * objective[v1.col() as usize] > (2 * v2.val() - 1) as f64 * objective[v2.col() as usize]
        };
        pdqsort_branchless_by(clq_vars.as_mut_slice(), |a, b| objective_order(a, b));

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = n;
        partition_start.clear();
        partition_start.reserve(clq_vars.len());
        let mut extension_end = num_clq_vars;
        partition_start.push(0);
        let mut last_swapped_index: HighsInt = 0;
        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        for i in 0..num_clq_vars {
            if i == extension_end {
                partition_start.push(i);
                extension_end = num_clq_vars;
                if last_swapped_index >= i {
                    vars.sort(i, last_swapped_index + 1, &mut objective_order);
                }
                last_swapped_index = 0;
            }
            let v = vars.entries[i as usize];
            let extension_start = i + 1;
            let mut nq = self.num_neighbourhood_queries;
            extension_end =
                self.partition_neighbourhood_indexed(&mut neighbourhood_inds, &mut nq, v, &mut vars, extension_start, extension_end)
                    + extension_start;
            self.num_neighbourhood_queries = nq;
            if let Some(&last) = neighbourhood_inds.last() {
                last_swapped_index = (last + extension_start).max(last_swapped_index);
            }
        }

        partition_start.push(num_clq_vars);
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;
    }

    pub fn clique_cover(&mut self, clq_vars: &mut Vec<CliqueVar>, cover: &mut Vec<Vec<CliqueVar>>) {
        cover.clear();
        if clq_vars.is_empty() {
            return;
        }

        // extend_clique borrows self mutably, so take the counts of this
        // call's variables (it does not change them) instead of the whole table.
        let numcliquesvar: std::collections::HashMap<HighsInt, HighsInt> =
            clq_vars.iter().map(|v| (v.index(), self.numcliquesvar[v.index() as usize])).collect();
        let mut candidate_order =
            |a: &CliqueVar, b: &CliqueVar| numcliquesvar[&a.index()] > numcliquesvar[&b.index()];

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = clq_vars.len() as HighsInt;
        let mut pos = 0;

        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        while pos < num_clq_vars {
            let clique_end = self.extend_clique(&mut neighbourhood_inds, &mut vars, pos, num_clq_vars, Some(&mut candidate_order));

            let mut clique: Vec<CliqueVar> = vars.entries[pos as usize..clique_end as usize].to_vec();

            for i in 0..pos as usize {
                let ci = vars.entries[i];
                let n0 = clique.len();
                let mut all = true;
                for k in 0..n0 {
                    if !self.have_common_clique(ci, clique[k]) {
                        all = false;
                        break;
                    }
                }
                if all {
                    clique.push(ci);
                }
            }

            cover.push(clique);
            pos = clique_end;
        }
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;

        // count variable occurrences
        let mut count: HighsHashTable<HighsInt, HighsInt> = HighsHashTable::new();
        for clique in cover.iter() {
            for var in clique {
                if let Some(c) = count.find_mut(&var.index()) {
                    *c += 1;
                } else {
                    count.insert(var.index(), 1);
                }
            }
        }

        // remove cliques where every member appears in at least one other clique
        let mut kept = 0usize;
        for c in 0..cover.len() {
            let all = cover[c].iter().all(|var| count.find(&var.index()).map_or(0, |x| *x) >= 2);
            if all {
                for var in cover[c].iter() {
                    *count.find_mut(&var.index()).unwrap() -= 1;
                }
            } else {
                cover.swap(kept, c);
                kept += 1;
            }
        }
        cover.truncate(kept);
    }

    pub fn found_cover(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, v1: CliqueVar, v2: CliqueVar) -> bool {
        let mut commonclique = self.find_common_clique_id(v1, v2);
        if commonclique == -1 {
            return false;
        }

        while commonclique != -1 {
            let start = self.cliques[commonclique as usize].start;
            let end = self.cliques[commonclique as usize].end;

            for i in start..end {
                let e = self.cliqueentries[i as usize];
                if e == v1 || e == v2 || self.col_deleted[e.col() as usize] != 0 {
                    continue;
                }
                if !self.fix_col(state, globaldom, e, false) {
                    return true;
                }
            }

            self.remove_clique(commonclique, true);
            commonclique = self.find_common_clique_id(v1, v2);
        }

        self.process_infeasible_vertices(state, globaldom);
        true
    }

    /// `extractCliques(mipsolver, transformRows = true)`.
    fn extract_cliques(&mut self, mut md: CliqueExtraction<'_>, rows: Vec<HighsInt>, transform_rows: bool) {
        let mut inds: Vec<HighsInt> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        let mut perm: Vec<HighsInt> = Vec::new();
        let mut complementation: Vec<i8> = Vec::new();
        let mut clique: Vec<CliqueVar> = Vec::new();
        let mut entries: HighsHashTable<HighsInt, f64> = HighsHashTable::new();
        let mut offset: f64;

        let globaldom = md.domain;
        let implics = md.implications;
        let updates = &mut md.updates;
        for i in rows {
            let (lower, upper) = globaldom.row_bounds(i);
            let start = md.ar_start_[i as usize];
            let end = md.ar_start_[i as usize + 1];

            // catch set packing and partitioning constraints that already have the
            // form of a clique without transformations and add those cliques with
            // the rows being recorded. only <= and = rows are checked because
            // normaliseCliqueRows has already flipped >= rows to <= form.
            if upper < kHighsInf {
                let mut issetppc = true;
                let mut fixed_term = HighsCDouble::from(0.0);
                let mut num_comp: HighsInt = 0;
                for j in start..end {
                    let col = md.ar_index_[j as usize];
                    let val = md.ar_value_[j as usize];

                    // handle fixed non-binary variables
                    if !globaldom.is_binary(col) && globaldom.is_fixed(col) {
                        fixed_term += HighsCDouble::from(globaldom.col_upper_[col as usize]) * val;
                        continue;
                    }

                    // check if we have a set partitioning / packing row
                    issetppc = globaldom.is_binary(col) && val.abs() == 1.0;
                    if !issetppc {
                        break;
                    }

                    // count number of complemented binaries (with coefficient -1)
                    if val < 0.0 {
                        num_comp += 1;
                    }
                }

                if issetppc {
                    // subtract fixed term and round right-hand side
                    let rhs = f64::from(((-fixed_term + upper) + md.feastol).floor());

                    if rhs == 1.0 - num_comp as f64 {
                        // subtract fixed term and round left-hand side if finite
                        let mut lhs = lower;
                        if lhs > -kHighsInf {
                            lhs = f64::from(((-fixed_term + lhs) - md.feastol).ceil());
                        }

                        clique.clear();

                        for j in start..end {
                            let col = md.ar_index_[j as usize];
                            let val = md.ar_value_[j as usize];
                            let dir: HighsInt = if val > 0.0 { 1 } else { 0 };

                            // skip non-binary variables (fixed, see previous loop)
                            // and binaries that are fixed to "inactive" values
                            if !globaldom.is_binary(col) || globaldom.is_fixed_to_val(col, 1 - dir) {
                                continue;
                            }

                            // add to clique
                            clique.push(CliqueVar::new(col, dir));
                        }

                        // add clique to clique table
                        if clique.len() >= 2 {
                            let state = updates.state(implics);
                            self.add_clique(updates, state, globaldom, clique.as_mut_slice(), rhs == lhs, i);
                            if globaldom.infeasible() {
                                return;
                            }
                        }
                        continue;
                    }
                }
            }

            if !transform_rows || self.is_full() {
                continue;
            }

            offset = 0.0;
            for j in start..end {
                let mut col = md.ar_index_[j as usize];
                let mut val = md.ar_value_[j as usize];

                self.resolve_substitution_col(&mut col, &mut val, &mut offset);
                if let Some(e) = entries.find_mut(&col) {
                    *e += val;
                } else {
                    entries.insert(col, val);
                }
            }

            let mut check_row = |t: &mut HighsCliqueTable, mut rhs: f64, direction: HighsInt| {
                if direction as f64 * rhs == kHighsInf {
                    return;
                }
                rhs = direction as f64 * (rhs - offset);
                // the largest side or term tells how large the rounding error of
                // the right-hand side is
                let mut largest = dmax(dmax(1.0, rhs.abs()), md.row_magnitude[i as usize]);
                let mut smallest = 1.0;
                inds.clear();
                vals.clear();
                complementation.clear();
                let mut freevar = false;
                let mut nbin: HighsInt = 0;

                for entry in entries.iter() {
                    let col = *entry.key();
                    let val = direction as f64 * *entry.value();

                    if val == 0.0 {
                        continue;
                    }

                    let bound = if val < 0.0 { globaldom.col_upper_[col as usize] } else { globaldom.col_lower_[col as usize] };
                    freevar = bound.abs() == kHighsInf;
                    if freevar {
                        break;
                    }

                    rhs -= val * bound;
                    largest = dmax(largest, (val * bound).abs());

                    // a small coefficient is dropped only after the right-hand side
                    // was relaxed by the least value of its term, which can be large
                    if val.abs() < md.epsilon {
                        continue;
                    }

                    if globaldom.is_binary(col) {
                        nbin += 1;
                    } else if globaldom.variable_type(col) != HighsVarType::kContinuous {
                        smallest = dmin(smallest, val.abs());
                    }

                    vals.push(val.abs());
                    inds.push(col);
                    complementation.push(if val < 0.0 { -1 } else { 1 });
                }

                if !freevar && nbin != 0 {
                    // an error above the tolerance would make cliques that the row
                    // does not imply. A small coefficient magnifies it, and the
                    // variable bound of an integer column must not lose an integer
                    // to it
                    let error = kHighsTiny * largest;
                    if error > md.feastol * smallest {
                        rhs += error;
                    }
                    t.extract_cliques_row(updates, implics, globaldom, &mut inds, &mut vals, &mut complementation, rhs, nbin, &mut perm, &mut clique, md.feastol);
                }
            };

            check_row(self, upper, 1);
            check_row(self, lower, -1);

            entries.clear();
        }
    }

    pub(super) fn extract_cliques_from_cut(
        &mut self,
        updates: &mut CliqueUpdates<'_>,
        implics: &mut HighsImplications,
        globaldom: &mut HighsDomain,
        feastol: f64,
        entries_after_presolve: HighsInt,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
    ) {
        if self.is_full() {
            return;
        }
        let len = inds.len();

        let state = updates.state(implics);

        let mut minact = HighsCDouble::from(0.0);
        let mut nbin: HighsInt = 0;
        for i in 0..len {
            let c = inds[i] as usize;
            if globaldom.is_binary(inds[i]) {
                nbin += 1;
            }

            if vals[i] > 0.0 {
                if globaldom.col_lower_[c] == -kHighsInf {
                    return;
                }
                minact += HighsCDouble::product(globaldom.col_lower_[c], vals[i]);
            } else {
                if globaldom.col_upper_[c] == kHighsInf {
                    return;
                }
                minact += HighsCDouble::product(globaldom.col_upper_[c], vals[i]);
            }
        }

        if -minact + rhs < 0.0 {
            minact = HighsCDouble::from(rhs);
        }

        for i in 0..len {
            if globaldom.variable_type(inds[i]) == HighsVarType::kContinuous {
                continue;
            }
            let c = inds[i] as usize;

            let implied_bound = (-minact + rhs) / vals[i];
            let bound_tol = dmax(globaldom.feastol(), globaldom.epsilon() / vals[i].abs());
            if vals[i] > 0.0 {
                let bound_val = f64::from(implied_bound + globaldom.col_lower_[c] + bound_tol).quick_floor();
                globaldom.change_bound_col(state.with_cliques(self), HighsBoundType::kUpper, inds[i], bound_val, Reason::unspecified());
                if globaldom.infeasible() {
                    return;
                }
            } else {
                let bound_val = f64::from(implied_bound + globaldom.col_upper_[c] - bound_tol).quick_ceil();
                globaldom.change_bound_col(state.with_cliques(self), HighsBoundType::kLower, inds[i], bound_val, Reason::unspecified());
                if globaldom.infeasible() {
                    return;
                }
            }
        }

        if nbin <= 1 {
            return;
        }

        let mut perm: Vec<HighsInt> = (0..len as HighsInt).collect();

        let binaryend = partition(perm.as_mut_slice(), |&pos| globaldom.is_binary(inds[pos as usize]));

        nbin = binaryend as HighsInt;

        // if not all variables are binary, we extract variable upper and lower
        // bounds constraints on the non-binary variable for each binary variable
        // in the constraint:
        if (nbin as usize) < len {
            // A bound on column j is implied for binary i only if the implied
            // activity is below |a_j| (u_j - l_j + 1 if j is integral, else + 0):
            // otherwise the implied bound is no tighter than the current one, even
            // before rounding. Pairs that miss this by far more than rounding error
            // are skipped without computing the implied bound.
            let nb = nbin as usize;
            let mut threshold = vec![0.0; len - nb];
            let mut scale = vec![0.0; len - nb];
            let mut max_threshold = -kHighsInf;
            let mut max_scale = 0.0;
            for j in nb..len {
                let col = inds[perm[j] as usize];
                let absval = vals[perm[j] as usize].abs();
                let lb = globaldom.col_lower_[col as usize];
                let ub = globaldom.col_upper_[col as usize];
                let integral = globaldom.variable_type(col) != HighsVarType::kContinuous;
                let mut t = if absval == 0.0 { kHighsInf } else { absval * (ub - lb + if integral { 1.0 } else { 0.0 }) };
                let mut sc = absval * (lb.abs() + ub.abs() + 1.0);
                if !(t < kHighsInf) || !(sc < kHighsInf) {
                    t = kHighsInf;
                    sc = 0.0;
                }
                threshold[j - nb] = t;
                scale[j - nb] = sc;
                // std::max(a, b) keeps a unless a < b
                if max_threshold < t {
                    max_threshold = t;
                }
                if max_scale < sc {
                    max_scale = sc;
                }
            }
            let misses_threshold = |activity: f64, t: f64, sc: f64| activity >= t + 1e-9 * (activity.abs() + sc);

            for i in 0..nb {
                let bincol = inds[perm[i] as usize];
                let implied_activity = (-minact + rhs) - vals[perm[i] as usize].abs();
                let activity = f64::from(implied_activity);
                if misses_threshold(activity, max_threshold, max_scale) {
                    continue;
                }
                for j in nb..len {
                    if misses_threshold(activity, threshold[j - nb], scale[j - nb]) {
                        continue;
                    }
                    let col = inds[perm[j] as usize];
                    let cu = col as usize;
                    if globaldom.is_fixed(col) {
                        continue;
                    }
                    let vj = vals[perm[j] as usize];

                    if vj > 0.0 {
                        let mut implcolub = f64::from((implied_activity + HighsCDouble::from(globaldom.col_lower_[cu]) * vj) / vj);
                        if globaldom.variable_type(col) != HighsVarType::kContinuous {
                            implcolub = (implcolub + feastol).quick_floor();
                        }

                        if implcolub < globaldom.col_upper_[cu] - feastol {
                            let coef: f64;
                            let constant: f64;
                            if vals[perm[i] as usize] < 0.0 {
                                coef = globaldom.col_upper_[cu] - implcolub;
                                constant = implcolub;
                            } else {
                                // make sure that upper bound is not infinite to
                                // avoid adding VUB with coefficient '-kHighsInf'
                                // and constant 'kHighsInf'
                                if globaldom.col_upper_[cu] == kHighsInf {
                                    continue;
                                }
                                coef = implcolub - globaldom.col_upper_[cu];
                                constant = globaldom.col_upper_[cu];
                            }
                            implics.add_vub(globaldom, col, bincol, coef, constant, -1);
                        }
                    } else {
                        let mut implcollb = f64::from((implied_activity + HighsCDouble::from(globaldom.col_upper_[cu]) * vj) / vj);
                        if globaldom.variable_type(col) != HighsVarType::kContinuous {
                            implcollb = (implcollb - feastol).quick_ceil();
                        }

                        if implcollb > globaldom.col_lower_[cu] + feastol {
                            let coef: f64;
                            let constant: f64;
                            if vals[perm[i] as usize] < 0.0 {
                                coef = globaldom.col_lower_[cu] - implcollb;
                                constant = implcollb;
                            } else {
                                // make sure that lower bound is not infinite to
                                // avoid adding VLB with coefficient 'kHighsInf'
                                // and constant '-kHighsInf'
                                if globaldom.col_lower_[cu] == -kHighsInf {
                                    continue;
                                }
                                coef = implcollb - globaldom.col_lower_[cu];
                                constant = globaldom.col_lower_[cu];
                            }
                            implics.add_vlb(globaldom, col, bincol, coef, constant, -1);
                        }
                    }
                }
            }
        }

        // only one binary means we do have no cliques
        if nbin <= 1 {
            return;
        }

        let mut clique: Vec<CliqueVar> = Vec::with_capacity(nbin as usize);

        pdqsort_by(&mut perm[..binaryend], |&p1, &p2| (vals[p1 as usize].abs(), p1) > (vals[p2 as usize].abs(), p2));
        // check if any cliques exists
        if vals[perm[0] as usize].abs() + vals[perm[1] as usize].abs() <= f64::from((-minact + rhs) + feastol) {
            return;
        }

        let max_new_entries = (entries_after_presolve + 100000 + 4 * globaldom.num_model_nonzeros())
            .min(self.num_entries + 10 * nbin);

        let mut k = nbin as usize - 1;
        while k != 0 && self.num_entries < max_new_entries {
            let mincliqueval = f64::from((-minact + rhs) - vals[perm[k] as usize].abs() + feastol);
            let cliqueend = perm[..k].partition_point(|&p| vals[p as usize].abs() > mincliqueval);

            // no clique for this variable
            if cliqueend == 0 {
                k -= 1;
                continue;
            }

            clique.clear();

            for j in 0..cliqueend {
                let pos = perm[j] as usize;
                if vals[pos] < 0.0 {
                    clique.push(CliqueVar::new(inds[pos], 0));
                } else {
                    clique.push(CliqueVar::new(inds[pos], 1));
                }
            }

            if vals[perm[k] as usize] < 0.0 {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 0));
            } else {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 1));
            }

            if clique.len() >= 2 {
                self.add_clique(updates, updates.state(implics), globaldom, clique.as_mut_slice(), false, kHighsIInf);
                if globaldom.infeasible() || self.num_entries >= max_new_entries {
                    return;
                }
            }

            // further cliques are just subsets of this clique
            if cliqueend == k {
                return;
            }
            k -= 1;
        }
    }

    pub(super) fn extract_obj_cliques(
        &mut self, updates: &mut CliqueUpdates<'_>, implics: &HighsImplications, globaldom: &mut HighsDomain,
        mut nbin: HighsInt, feastol: f64,
    ) {
        if nbin <= 1 {
            return;
        }
        if globaldom.get_objective_lower_bound() == -kHighsInf {
            return;
        }

        let (vals, inds, rhs) = {
            let (v, i, r) = globaldom.get_cutoff_constraint(updates.upper_limit);
            (v.to_vec(), i.to_vec(), r)
        };
        let len = inds.len() as HighsInt;

        let mut perm: Vec<HighsInt> = (0..nbin).collect();

        let binaryend = partition(perm.as_mut_slice(), |&pos| vals[pos as usize] != 0.0 && !globaldom.is_fixed(inds[pos as usize]));

        nbin = binaryend as HighsInt;

        // only one binary means we do have no cliques
        if nbin <= 1 {
            return;
        }

        let mut clique: Vec<CliqueVar> = Vec::with_capacity(nbin as usize);

        pdqsort_by(&mut perm[..binaryend], |&p1, &p2| (vals[p1 as usize].abs(), p1) > (vals[p2 as usize].abs(), p2));

        // check if any cliques exists
        let mut minact = HighsCDouble::from(0.0);
        let mut ninf: HighsInt = 0;
        globaldom.compute_min_activity(0, len, &inds, &vals, &mut ninf, &mut minact);
        if vals[perm[0] as usize].abs() + vals[perm[1] as usize].abs() <= f64::from((-minact + rhs) + feastol) {
            return;
        }

        let mut k = nbin as usize - 1;
        while k != 0 {
            let mincliqueval = f64::from((-minact + rhs) - vals[perm[k] as usize].abs() + feastol);
            let cliqueend = perm[..k].partition_point(|&p| vals[p as usize].abs() > mincliqueval);

            // no clique for this variable
            if cliqueend == 0 {
                k -= 1;
                continue;
            }

            clique.clear();

            for j in 0..cliqueend {
                let pos = perm[j] as usize;
                if vals[pos] < 0.0 {
                    clique.push(CliqueVar::new(inds[pos], 0));
                } else {
                    clique.push(CliqueVar::new(inds[pos], 1));
                }
            }

            if vals[perm[k] as usize] < 0.0 {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 0));
            } else {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 1));
            }

            if clique.len() >= 2 {
                self.add_clique(updates, updates.state(implics), globaldom, clique.as_mut_slice(), false, kHighsIInf);
                if globaldom.infeasible() {
                    return;
                }
            }

            // further cliques are just subsets of this clique
            if cliqueend == k {
                return;
            }
            k -= 1;
        }
    }

    pub fn vertex_infeasible(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        let wasfixed = globaldom.is_fixed(col);
        globaldom.fix_col(state.with_cliques(self), col, (1 - val) as f64, Reason::unspecified());
        if globaldom.infeasible() {
            return;
        }
        if !wasfixed {
            self.nfixings += 1;
        }
        self.infeasvertexstack.push(CliqueVar::new(col, val));
        self.process_infeasible_vertices(state, globaldom);
    }

    pub fn have_common_clique(&mut self, v1: CliqueVar, v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            return false;
        }
        self.find_common_clique_id(v1, v2) != -1
    }

    /// `haveCommonClique(numQueries, v1, v2) const`.
    pub fn have_common_clique_counted(&self, num_queries: &mut i64, v1: CliqueVar, v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            return false;
        }
        self.find_common_clique_id_counted(num_queries, v1, v2) != -1
    }

    /// `findCommonClique(v1, v2)`: the entries of a common clique, empty if
    /// there is none.
    pub fn find_common_clique(&mut self, v1: CliqueVar, v2: CliqueVar) -> &[CliqueVar] {
        if v1 == v2 {
            return &[];
        }
        let clq = self.find_common_clique_id(v1, v2);
        if clq == -1 {
            return &[];
        }
        let c = &self.cliques[clq as usize];
        &self.cliqueentries[c.start as usize..c.end as usize]
    }

    pub(super) fn separate_cliques(
        &mut self,
        mipsolver: super::highs_separator::CutView<'_>,
        globaldom: &HighsDomain,
        sol: &[f64],
        cutpool: &mut HighsCutPool,
        feastol: f64,
    ) {
        let mut randgen = std::mem::take(&mut self.randgen);
        let mut queries = 0;
        let mut cliques = self.find_clique_cuts(mipsolver, sol, cutpool, feastol, &mut randgen, &mut queries);
        self.randgen = randgen;
        self.num_neighbourhood_queries += queries;
        if self.cliques.len() > 2 {
            for clique in &mut cliques {
                let nremoved = self.run_clique_subsumption(globaldom, clique);
                if !clique.is_empty() && nremoved != 0 {
                    self.do_add_clique(clique, false, -1);
                }
            }
        }
    }

    pub(super) fn find_clique_cuts(
        &self,
        mipsolver: super::highs_separator::CutView<'_>,
        sol: &[f64],
        cutpool: &mut HighsCutPool,
        feastol: f64,
        randgen: &mut HighsRandom,
        queries: &mut i64,
    ) -> Vec<Vec<CliqueVar>> {
        let md = mipsolver.plan();
        let mut data = BronKerboschData::new(sol);
        data.feastol = feastol;
        data.max_neighbourhood_queries = 1000000 + 100i64 * mipsolver.model().a_matrix_.num_nz() as i64 + mipsolver.progress().total_lp_iterations * 1000;
        if self.num_neighbourhood_queries > data.max_neighbourhood_queries {
            return Vec::new();
        }
        data.max_neighbourhood_queries -= self.num_neighbourhood_queries;

        for &i in md.integral_cols.iter() {
            if self.colsubstituted[i as usize] != 0 || self.col_deleted[i as usize] != 0 {
                continue;
            }
            // ADD_ZERO_WEIGHT_VARS is defined
            if self.num_cliques_col(i, false) != 0 {
                if CliqueVar::new(i, 0).weight(sol) > feastol {
                    data.p.push(CliqueVar::new(i, 0));
                } else {
                    data.z.push(CliqueVar::new(i, 0));
                }
            }
            if self.num_cliques_col(i, true) != 0 {
                if CliqueVar::new(i, 1).weight(sol) > feastol {
                    data.p.push(CliqueVar::new(i, 1));
                } else {
                    data.z.push(CliqueVar::new(i, 1));
                }
            }
        }

        let plen = data.p.len() as HighsInt;
        self.bron_kerbosch_recurse(&mut data, plen, &[]);

        let mut inds: Vec<HighsInt> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        let mut cliques = std::mem::take(&mut data.cliques);
        for clique in cliques.iter_mut() {
            // ADD_ZERO_WEIGHT_VARS
            let mut extensionend = data.z.len() as HighsInt;
            for &v in clique.iter() {
                extensionend = self.partition_neighbourhood(
                    &mut data.neighbourhood_inds,
                    &mut data.num_neighbourhood_queries,
                    v,
                    &mut data.z[..extensionend as usize],
                );
                if extensionend == 0 {
                    break;
                }
            }

            if extensionend != 0 {
                randgen.shuffle(&mut data.z[..], extensionend);

                let mut i: HighsInt = 0;
                while i < extensionend {
                    let k = i + 1;
                    let zi = data.z[i as usize];
                    extensionend = k + self.partition_neighbourhood(
                        &mut data.neighbourhood_inds,
                        &mut data.num_neighbourhood_queries,
                        zi,
                        &mut data.z[k as usize..extensionend as usize],
                    );
                    i += 1;
                }

                clique.extend_from_slice(&data.z[..extensionend as usize]);
            }

            let mut rhs = 1.0;
            inds.clear();
            vals.clear();

            for v in clique.iter() {
                inds.push(v.col());
                if v.val() == 0 {
                    vals.push(-1.0);
                    rhs -= 1.0;
                } else {
                    vals.push(1.0);
                }
            }

            rhs = (rhs + 0.5f64).quick_floor();

            cutpool.insert_cut(mipsolver.model(), md.debug_solution, mipsolver.parallel_master_cuts(), &mut inds, &mut vals, rhs, true, false, false);
        }

        *queries += data.num_neighbourhood_queries;
        cliques
    }

    /// `separateCliques(sol, globaldom, feastol)`: the C++ body is `exit(0)`.
    pub fn separate_cliques_dom(&mut self, _sol: &[f64], _globaldom: &HighsDomain, _feastol: f64) -> Vec<Vec<CliqueVar>> {
        std::process::exit(0);
    }

    pub fn compute_maximal_cliques(&mut self, vars: &[CliqueVar], feastol: f64) -> Vec<Vec<CliqueVar>> {
        // return if there are no variables
        if vars.is_empty() {
            return Vec::new();
        }

        // find max column index in clique variables
        let mut maxcolindex = 0usize;
        for var in vars {
            maxcolindex = (var.col() as usize).max(maxcolindex);
        }

        // set up data
        let mut sol = vec![0.0; maxcolindex + 1];
        for var in vars {
            sol[var.col() as usize] = var.val() as f64;
        }
        let mut data = BronKerboschData::new(&sol);
        data.feastol = feastol;

        for &var in vars {
            if self.colsubstituted[var.col() as usize] != 0 || self.col_deleted[var.col() as usize] != 0 {
                continue;
            }
            if self.num_cliques_var(var) != 0 {
                data.p.push(var);
            }
        }

        let plen = data.p.len() as HighsInt;
        self.bron_kerbosch_recurse(&mut data, plen, &[]);

        std::mem::take(&mut data.cliques)
    }

    pub fn cleanup_fixed(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain) {
        let numcol = globaldom.col_upper_.len() as HighsInt;
        let oldnfixings = self.nfixings;
        for i in 0..numcol {
            if self.col_deleted[i as usize] != 0 || !globaldom.is_fixed(i) {
                continue;
            }
            let lb = globaldom.col_lower_[i as usize];
            if lb != 1.0 && lb != 0.0 {
                continue;
            }

            let fixval = lb as HighsInt;
            let v = CliqueVar::new(i, 1 - fixval);

            self.vertex_infeasible(state, globaldom, v.col(), v.val());
            if globaldom.infeasible() {
                return;
            }
        }

        if self.nfixings != oldnfixings {
            self.propagate_and_cleanup(state, globaldom);
        }
    }

    // fixes the other column of each substitution with one fixed column. the
    // domain must be feasible and set up for propagation
    pub fn fix_substituted_cols(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain) {
        // a substituted column no longer occurs in any clique (see
        // recordSubstitution), so a fixing of one column of a substitution is not
        // propagated to the other one by the cliques. hence, fix the other column
        // of each substitution with one fixed column, and repeat for chains of
        // substitutions
        let mut new_fixing = true;
        while new_fixing {
            new_fixing = false;
            for subst in self.substitutions.iter() {
                let subst_fixed = globaldom.is_fixed(subst.substcol);
                if !subst_fixed && !globaldom.is_fixed(subst.replace.col()) {
                    continue;
                }
                let fixed_col = if subst_fixed { subst.substcol } else { subst.replace.col() };
                let other_col = if subst_fixed { subst.replace.col() } else { subst.substcol };
                // the columns take the same value if the replacement literal is
                // uncomplemented, and complementary values otherwise
                let fixed_val: HighsInt = if globaldom.is_fixed_to_val(fixed_col, 1) { 1 } else { 0 };
                let other_val = if subst.replace.val() == 1 { fixed_val } else { 1 - fixed_val };
                if globaldom.is_fixed_to_val(other_col, other_val) {
                    continue;
                }
                // fixes the other column, or detects the infeasibility if it is
                // fixed to the other value
                globaldom.fix_col(state.with_cliques(self), other_col, other_val as f64, Reason::unspecified());
                if globaldom.infeasible() {
                    return;
                }
                new_fixing = true;
            }
        }
    }

    pub fn add_implications(&self, state: ImplicationState<'_>, domain: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        let mut v = CliqueVar::new(col, val);

        while self.colsubstituted[v.col() as usize] != 0 {
            let subst = self.substitutions[self.colsubstituted[v.col() as usize] as usize - 1];
            v = if v.val() == 1 { subst.replace } else { subst.replace.complement() };
            if v.val() == 1 {
                if domain.col_lower_[v.col() as usize] == 1.0 {
                    continue;
                }
                domain.change_bound_col(state.with_cliques(self), HighsBoundType::kLower, v.col(), 1.0, Reason::clique_table(col, val));
                if domain.infeasible() {
                    return;
                }
            } else {
                if domain.col_upper_[v.col() as usize] == 0.0 {
                    continue;
                }
                domain.change_bound_col(state.with_cliques(self), HighsBoundType::kUpper, v.col(), 0.0, Reason::clique_table(col, val));
                if domain.infeasible() {
                    return;
                }
            }
        }

        // fixes a member of a clique of v to zero, and returns whether that is
        // infeasible. a member that is zero already needs no look at col_deleted
        let mut fix_to_zero = |u: CliqueVar| -> bool {
            let uc = u.col() as usize;
            if if u.val() == 1 { domain.col_upper_[uc] == 0.0 } else { domain.col_lower_[uc] == 1.0 } {
                return false;
            }
            if u.col() == v.col() || self.col_deleted[uc] != 0 {
                return false;
            }

            let (boundtype, boundval) = if u.val() == 1 { (HighsBoundType::kUpper, 0.0) } else { (HighsBoundType::kLower, 1.0) };
            domain.change_bound_col(state.with_cliques(self), boundtype, u.col(), boundval, Reason::clique_table(col, val));
            domain.infeasible()
        };

        let infeas = self.inverted_hash_list[v.index() as usize]
            .for_each_until(|&cliqueid, _| self.members(cliqueid).iter().any(|&u| fix_to_zero(u)));

        if infeas {
            return;
        }

        self.inverted_hash_list_size_two[v.index() as usize].for_each_until(|_, &other| fix_to_zero(other));
    }

    pub fn get_num_implications(&self, col: HighsInt) -> HighsInt {
        // first count all cliques as one implication, so that cliques of size two
        // are accounted for already
        let i0 = CliqueVar::new(col, 0).index() as usize;
        let i1 = CliqueVar::new(col, 1).index() as usize;
        let mut numimplics = self.numcliquesvar[i0] + self.numcliquesvar[i1];

        // now loop over cliques larger than size two and add the cliquelength - 1
        // as additional implications
        let mut count_implics = |cliqueid: HighsInt| {
            let c = &self.cliques[cliqueid as usize];
            let mut nimplics = c.num_active() - 1;
            nimplics *= 1 + c.equality as HighsInt;
            numimplics += nimplics - 1;
        };
        self.inverted_hash_list[i0].for_each(|&c, _| count_implics(c));
        self.inverted_hash_list[i1].for_each(|&c, _| count_implics(c));
        numimplics
    }

    /// `getNumImplications(col, val)`.
    pub fn get_num_implications_val(&self, col: HighsInt, val: bool) -> HighsInt {
        let i_val = CliqueVar::new(col, val as HighsInt).index() as usize;

        // each size two clique is one implication
        let mut numimplics = self.numcliquesvar[i_val];

        // now loop over cliques larger than size two and add the cliquelength - 1
        // as additional implications
        self.inverted_hash_list[i_val].for_each(|&cliqueid, _| {
            let c = &self.cliques[cliqueid as usize];
            let mut nimplics = c.num_active() - 1;
            nimplics *= 1 + c.equality as HighsInt;
            numimplics += nimplics - 1;
        });

        numimplics
    }

    pub fn run_clique_merging(&mut self, state: ImplicationState<'_>, globaldomain: &mut HighsDomain) {
        let mut extensionvars: Vec<CliqueVar> = Vec::new();
        let mut member_order: Vec<CliqueVar> = Vec::new();
        self.iscandidate.resize(self.inverted_hash_list.len(), 0);
        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(self.inverted_hash_list.len());

        let numcliqueslots = self.cliques.len() as HighsInt;
        let max_new_entries = self.num_entries + globaldomain.num_model_nonzeros();
        let mut have_non_model_cliques_to_merge = false;
        for k in 0..numcliqueslots {
            let ku = k as usize;
            if self.cliques[ku].start == -1 {
                continue;
            }
            if !self.cliques[ku].equality && self.cliques[ku].origin == kHighsIInf {
                continue;
            }
            if self.cliques[ku].origin == -1 {
                have_non_model_cliques_to_merge = true;
                continue;
            }
            let numclqvars = self.cliques[ku].end - self.cliques[ku].start;
            debug_assert!(numclqvars != 0);
            if numclqvars == 0 {
                continue;
            }

            let clqvars: Vec<CliqueVar> =
                self.cliqueentries[self.cliques[ku].start as usize..self.cliques[ku].end as usize].to_vec();

            let mut extensionstart = clqvars[0];
            let mut numcliques = self.num_cliques_var(clqvars[0]);
            for i in 1..numclqvars as usize {
                let this_num_clqs = self.num_cliques_var(clqvars[i]);
                if this_num_clqs < numcliques {
                    numcliques = this_num_clqs;
                    extensionstart = clqvars[i];
                }
            }

            // if the clique was maximal at some event, only literals that may have
            // gained a neighbour since can extend it (see clique_maximal_epoch)
            let maximal_before = self.maximal_epoch(k);

            for v in clqvars.iter() {
                self.iscandidate[v.index() as usize] = 1;
            }

            self.add_cands(globaldomain, extensionstart, &mut extensionvars, maximal_before);

            for v in clqvars.iter() {
                self.iscandidate[v.index() as usize] = 0;
            }
            for v in extensionvars.iter() {
                self.iscandidate[v.index() as usize] = 0;
            }

            // keep the candidates that share a clique with every member. each step
            // keeps them in order, so the order of the members does not change the
            // result; those in few cliques, with few neighbours, go first
            if !extensionvars.is_empty() {
                member_order.clone_from(&clqvars);
                member_order.sort_by_key(|&v| self.num_cliques_var(v));
            }
            for &v in &member_order {
                if extensionvars.is_empty() {
                    break;
                }
                if v == extensionstart {
                    continue;
                }

                let mut nq = self.num_neighbourhood_queries;
                let new_size = self.shrink_to_neighbourhood(&mut neighbourhood_inds, &mut nq, v, &mut extensionvars);
                self.num_neighbourhood_queries = nq;
                extensionvars.truncate(new_size as usize);
            }
            member_order.clear();

            let num_candidates = extensionvars.len();
            if !extensionvars.is_empty() {
                // todo, shuffle extension vars?
                let n = extensionvars.len() as HighsInt;
                self.randgen.shuffle(extensionvars.as_mut_slice(), n);
                let mut i = 0usize;
                while i < extensionvars.len() {
                    let extvar = extensionvars[i];
                    i += 1;

                    let mut nq = self.num_neighbourhood_queries;
                    let new_size =
                        i + self.shrink_to_neighbourhood(&mut neighbourhood_inds, &mut nq, extvar, &mut extensionvars[i..]) as usize;
                    self.num_neighbourhood_queries = nq;
                    extensionvars.truncate(new_size);
                }
            }

            // the extension is maximal: a candidate it leaves out does not share a
            // clique with one of its literals. nothing done below adds an edge
            self.edge_epoch += 1;
            let merge_epoch = self.edge_epoch;

            if self.cliques[ku].equality {
                for idx in 0..extensionvars.len() {
                    let v = extensionvars[idx];
                    self.vertex_infeasible(state, globaldomain, v.col(), v.val());
                }
                // the extension is fixed, so the clique is maximal if it took every
                // candidate
                if extensionvars.len() == num_candidates {
                    self.record_maximal(k, merge_epoch);
                }
            } else {
                let originrow = self.cliques[ku].origin;
                self.cliques[ku].origin = kHighsIInf;

                let num_extensions = extensionvars.len();
                let (s, e) = (self.cliques[ku].start as usize, self.cliques[ku].end as usize);
                extensionvars.extend_from_slice(&self.cliqueentries[s..e]);
                let n = {
                    let cd = &self.col_deleted;
                    remove_if_clq(&mut extensionvars[num_extensions..], |c| cd[c.col() as usize] != 0)
                };
                extensionvars.truncate(num_extensions + n);
                // the clique checks its own members, unfixed, if it found no extension
                let own_members = num_extensions == 0 && self.cliques[ku].num_zero_fixed == 0 && extensionvars.len() as HighsInt == numclqvars;
                self.remove_clique(k, true);

                // check extension
                let mut redundant = false;
                let mut dominating_origin = kHighsIInf;
                let mut identical_clique: HighsInt = -1;
                let unchanged = self.subsumption_unchanged(&extensionvars);
                let subset_free = if let Some(outcome) = unchanged {
                    (redundant, dominating_origin, identical_clique) = outcome;
                    true
                } else {
                    let num_infeasible = self.infeasvertexstack.len();
                    let mut removed_subset = false;
                    self.clique_subsumption(
                        &extensionvars,
                        &mut redundant,
                        &mut dominating_origin,
                        &mut |t: &mut HighsCliqueTable, cliqueid| {
                            removed_subset = true;
                            t.remove_clique(cliqueid, true);
                        },
                        Some(&mut identical_clique),
                    );
                    !removed_subset && self.infeasvertexstack.len() == num_infeasible
                };
                // the set has no subset in the table now
                let num_set_vars = extensionvars.len();
                if subset_free {
                    self.set_epoch += 1;
                    self.record_subset_free(&extensionvars, self.set_epoch);
                }
                // a clique with the same members is maximal too
                if identical_clique != -1 && num_extensions == 0 && extensionvars.len() as HighsInt == numclqvars {
                    self.record_maximal(identical_clique, merge_epoch);
                }

                if !redundant {
                    for i in 0..num_extensions {
                        self.cliqueextensions.push((originrow, extensionvars[i]));
                    }

                    let n = remove_if_clq(&mut extensionvars, |v| globaldomain.is_fixed_to_val(v.col(), 1 - v.val()));
                    extensionvars.truncate(n);

                    if extensionvars.len() > 1 {
                        // the members of the merged clique share cliques pairwise,
                        // and a clique added again as it was changes no set's subsets
                        self.adding_known_edges = true;
                        self.adding_known_set = own_members;
                        let newid = self.do_add_clique(&extensionvars, false, originrow);
                        self.adding_known_edges = false;
                        self.adding_known_set = false;
                        if newid != -1 {
                            let nc = self.cliques[newid as usize];
                            if own_members && (nc.end - nc.start) as usize != num_set_vars {
                                self.mark_changed_clique(newid);
                            }
                            if nc.end - nc.start == numclqvars + num_extensions as HighsInt
                                && extensionvars[..] == self.cliqueentries[nc.start as usize..nc.end as usize]
                            {
                                self.record_maximal(newid, merge_epoch);
                            }
                        }
                    }
                } else {
                    // the extended clique is redundant, check if the row can be
                    // removed
                    if dominating_origin != kHighsIInf {
                        self.deletedrows.push(originrow);
                    } else {
                        // this clique is redundant in the cliquetable but its row is
                        // not necessarily. Also there might be rows that have been
                        // deleted due to being dominated by this row after adding
                        // the lifted entries so they must be added to the
                        // cliqueextension vector
                        for i in 0..num_extensions {
                            self.cliqueextensions.push((originrow, extensionvars[i]));
                        }
                    }
                }
            }

            extensionvars.clear();
            self.process_infeasible_vertices(state, globaldomain);

            if self.num_entries >= max_new_entries {
                break;
            }
        }

        if have_non_model_cliques_to_merge {
            for k in 0..numcliqueslots {
                let ku = k as usize;
                if self.cliques[ku].start == -1 {
                    continue;
                }
                if self.cliques[ku].origin != -1 {
                    continue;
                }

                extensionvars.clear();
                let (s, e) = (self.cliques[ku].start as usize, self.cliques[ku].end as usize);
                extensionvars.extend_from_slice(&self.cliqueentries[s..e]);
                let mut maximal = self.maximal_epoch(k);
                self.remove_clique(k, true);
                self.run_clique_merging_clique_maximal(state, globaldomain, &mut extensionvars, false, &mut maximal);

                if extensionvars.len() > 1 {
                    // the members of the merged clique share cliques pairwise
                    self.adding_known_edges = true;
                    let newid = self.do_add_clique(&extensionvars, false, kHighsIInf);
                    self.adding_known_edges = false;
                    if maximal != 0 && newid != -1 {
                        let nc = self.cliques[newid as usize];
                        if (nc.end - nc.start) as usize == extensionvars.len()
                            && extensionvars[..] == self.cliqueentries[nc.start as usize..nc.end as usize]
                        {
                            self.record_maximal(newid, maximal);
                        }
                    }
                }
            }
        }
    }

    /// `runCliqueMerging(globaldomain, clique, equation = false)`.
    pub fn run_clique_merging_clique(&mut self, state: ImplicationState<'_>, globaldomain: &mut HighsDomain, clique: &mut Vec<CliqueVar>, equation: bool) {
        let mut maximal = 0;
        self.run_clique_merging_clique_maximal(state, globaldomain, clique, equation, &mut maximal);
    }

    /// `runCliqueMerging(globaldomain, clique, equation, maximal)`. maximal: on
    /// entry an event at which no unfixed literal outside the clique shared a
    /// clique with all its members (as returned by maximal_epoch), or 0; on
    /// return such an event for the merged clique if the merge left it with all
    /// its members and the extension, or 0.
    pub fn run_clique_merging_clique_maximal(
        &mut self,
        state: ImplicationState<'_>,
        globaldomain: &mut HighsDomain,
        clique: &mut Vec<CliqueVar>,
        equation: bool,
        maximal: &mut i64,
    ) {
        let mut extensionstart = CliqueVar::default();
        let mut numcliques = kHighsIInf;
        self.iscandidate.resize(self.inverted_hash_list.len(), 0);
        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(self.inverted_hash_list.len());

        let initial_clique_size = clique.len();
        for i in 0..initial_clique_size {
            if globaldomain.is_fixed(clique[i].col()) {
                continue;
            }

            let this_num_clqs = self.num_cliques_var(clique[i]);
            if this_num_clqs < numcliques {
                numcliques = this_num_clqs;
                extensionstart = clique[i];
            }
        }

        if numcliques == kHighsIInf {
            clique.clear();
            *maximal = 0;
            return;
        }

        for i in 0..initial_clique_size {
            self.iscandidate[clique[i].index() as usize] = 1;
        }

        // if the clique was maximal at event maximal, only literals that may have
        // gained a neighbour since can extend it (see clique_maximal_epoch)
        let maximal_before = *maximal;
        self.add_cands(globaldomain, extensionstart, clique, maximal_before);

        let size_with_candidates = clique.len();
        for i in 0..size_with_candidates {
            self.iscandidate[clique[i].index() as usize] = 0;
        }

        let mut i = 0;
        while i != initial_clique_size && initial_clique_size < clique.len() {
            if clique[i] == extensionstart {
                i += 1;
                continue;
            }

            let ci = clique[i];
            let mut nq = self.num_neighbourhood_queries;
            let new_size =
                initial_clique_size + self.shrink_to_neighbourhood(&mut neighbourhood_inds, &mut nq, ci, &mut clique[initial_clique_size..]) as usize;
            self.num_neighbourhood_queries = nq;
            clique.truncate(new_size);
            i += 1;
        }

        if initial_clique_size < clique.len() {
            // todo, shuffle extension vars?
            let n = (clique.len() - initial_clique_size) as HighsInt;
            self.randgen.shuffle(&mut clique[initial_clique_size..], n);
            let mut i = initial_clique_size;
            while i < clique.len() {
                let extvar = clique[i];
                i += 1;

                let mut nq = self.num_neighbourhood_queries;
                let new_size = i + self.shrink_to_neighbourhood(&mut neighbourhood_inds, &mut nq, extvar, &mut clique[i..]) as usize;
                self.num_neighbourhood_queries = nq;
                clique.truncate(new_size);
            }
        }

        // the extension is maximal: a candidate it leaves out does not share a
        // clique with one of its literals. nothing done below adds an edge
        self.edge_epoch += 1;
        let merge_epoch = self.edge_epoch;
        let merged_size = clique.len();

        if equation {
            let mut i = initial_clique_size;
            while i < clique.len() {
                self.vertex_infeasible(state, globaldomain, clique[i].col(), clique[i].val());
                i += 1;
            }
            *maximal = 0;
        } else {
            self.run_clique_subsumption(globaldomain, clique);

            if !clique.is_empty() {
                let n = remove_if_clq(clique, |v| globaldomain.is_fixed_to_val(v.col(), 1 - v.val()));
                clique.truncate(n);
            }
            *maximal = if clique.len() == merged_size { merge_epoch } else { 0 };
        }

        self.process_infeasible_vertices(state, globaldomain);
    }

    pub fn rebuild(&mut self, ncols: HighsInt, post_solve_stack: &HighsPostsolveStack, globaldomain: &HighsDomain, c_index: &[HighsInt], _r_index: &[HighsInt]) {
        let mut new_clique_table = HighsCliqueTable::new(ncols);
        new_clique_table.set_in_presolve_probing_flag(self.in_presolve_probing);
        // the new table has a subset of the edges of this one, so the literals keep
        // their epochs and the cliques that keep all members their searches
        new_clique_table.edge_epoch = self.edge_epoch;
        for (col, &newcol) in c_index.iter().enumerate() {
            if newcol < 0 || newcol >= ncols {
                continue;
            }
            let newcol = newcol as usize;
            new_clique_table.literal_edge_epoch[2 * newcol] = self.literal_edge_epoch[2 * col];
            new_clique_table.literal_edge_epoch[2 * newcol + 1] = self.literal_edge_epoch[2 * col + 1];
        }
        new_clique_table.set_epoch = self.set_epoch;
        for (col, &newcol) in c_index.iter().enumerate() {
            if newcol < 0 || newcol >= ncols {
                continue;
            }
            for val in 0..2 {
                let (new_index, index) = (2 * newcol as usize + val, 2 * col + val);
                new_clique_table.literal_set_epoch[new_index] = self.literal_set_epoch[index];
                new_clique_table.literal_set_epoch_large[new_index] = self.literal_set_epoch_large[index];
            }
        }
        let mut members: Vec<CliqueVar> = Vec::new();
        for record in &self.subset_free_sets {
            members.clear();
            for v in &record.members {
                let newcol = c_index[v.col() as usize];
                if newcol < 0 || newcol >= ncols {
                    break;
                }
                members.push(CliqueVar::new(newcol, v.val()));
            }
            if members.len() == record.members.len() {
                new_clique_table.record_subset_free(&members, record.epoch);
            }
        }
        new_clique_table.adding_known_edges = true;
        new_clique_table.adding_known_set = true;
        for i in 0..self.cliques.len() {
            if self.cliques[i].start == -1 {
                continue;
            }
            let num_active = self.cliques[i].num_active();

            for k in self.cliques[i].start..self.cliques[i].end {
                let e = self.cliqueentries[k as usize];
                let col = c_index[e.col() as usize];

                if self.col_deleted[e.col() as usize] != 0
                    || col == -1
                    || !globaldomain.is_binary(col)
                    || !post_solve_stack.is_col_linearly_transformable(col)
                {
                    self.cliqueentries[k as usize].set_col(kHighsIInf);
                } else {
                    self.cliqueentries[k as usize].set_col(col);
                }
            }

            let (s, e) = (self.cliques[i].start as usize, self.cliques[i].end as usize);
            let numvars = remove_if_clq(&mut self.cliqueentries[s..e], |v| v.col() == kHighsIInf) as HighsInt;
            // Preserve equality if all active entries survive, else relax to <=.
            if numvars <= 1 {
                continue;
            }

            let origin = if self.cliques[i].origin != kHighsIInf { -1 } else { kHighsIInf };
            let newid = new_clique_table.do_add_clique(
                &self.cliqueentries[s..s + numvars as usize],
                numvars == num_active && self.cliques[i].equality,
                origin,
            );
            if self.clique_maximal_epoch[i] != 0 && newid != -1 && numvars == self.cliques[i].end - self.cliques[i].start {
                let nc = new_clique_table.cliques[newid as usize];
                if nc.end - nc.start == numvars {
                    new_clique_table.record_maximal(newid, self.clique_maximal_epoch[i]);
                }
            }
            // a clique that keeps its members and has none fixed changes no subset
            if newid != -1 {
                let nc = new_clique_table.cliques[newid as usize];
                if self.cliques[i].num_zero_fixed != 0 || numvars != self.cliques[i].end - self.cliques[i].start || nc.end - nc.start != numvars {
                    new_clique_table.mark_changed_clique(newid);
                }
            }
        }
        new_clique_table.adding_known_edges = false;
        new_clique_table.adding_known_set = false;

        *self = new_clique_table;
    }

    pub fn build_from(&mut self, orig_model: &HighsLp, init: &HighsCliqueTable) {
        debug_assert!(init.colsubstituted.len() == self.colsubstituted.len());
        let ncols = init.colsubstituted.len() as HighsInt;
        let mut new_clique_table = HighsCliqueTable::new(ncols);
        new_clique_table.set_in_presolve_probing_flag(self.in_presolve_probing);
        let ncliques = init.cliques.len();
        let mut clq_buffer: Vec<CliqueVar> = Vec::with_capacity(2 * orig_model.num_col_ as usize);
        for i in 0..ncliques {
            if init.cliques[i].start == -1 {
                continue;
            }
            if init.cliques[i].num_active() <= 1 {
                continue;
            }

            clq_buffer.clear();
            clq_buffer.extend_from_slice(&init.cliqueentries[init.cliques[i].start as usize..init.cliques[i].end as usize]);
            let n = remove_if_clq(&mut clq_buffer, |v| {
                orig_model.col_lower_[v.col() as usize] != 0.0
                    || orig_model.col_upper_[v.col() as usize] != 1.0
                    || init.col_deleted[v.col() as usize] != 0
            });
            clq_buffer.truncate(n);
            if clq_buffer.len() <= 1 {
                continue;
            }

            let origin = if init.cliques[i].origin != kHighsIInf { -1 } else { kHighsIInf };
            new_clique_table.do_add_clique(&clq_buffer, false, origin);
        }

        new_clique_table.colsubstituted = init.colsubstituted.clone();
        new_clique_table.substitutions = init.substitutions.clone();
        *self = new_clique_table;
    }

    /// `buildFrom(init, parts, part, domain)`: the cliques of the model as a whole that
    /// hold for one of its independent parts
    pub fn build_from_whole(&mut self, init: &HighsCliqueTable, parts: &HighsIndependentParts<'_>, part: HighsInt, domain: &HighsDomain) {
        let mut clique: Vec<CliqueVar> = Vec::new();
        // Each clique comes up at each of its literals, and is taken at the first
        let mut take = |cliqueid: HighsInt, v: CliqueVar| {
            let from = &init.cliques[cliqueid as usize];
            if init.cliqueentries[from.start as usize] != v {
                return;
            }
            clique.clear();
            for entry in init.members(cliqueid) {
                let col = parts.col_in_part(part, entry.col());
                if col != -1 && domain.is_binary(col) && init.col_deleted[entry.col() as usize] == 0 {
                    clique.push(CliqueVar::new(col, entry.val()));
                }
            }
            let equality = from.equality && clique.len() as HighsInt == from.num_active();
            self.do_add_clique(&clique, equality, if from.origin != kHighsIInf { -1 } else { kHighsIInf });
        };
        for i in 0..parts.num_cols(part) {
            for val in 0..2 {
                let v = CliqueVar::new(parts.col(part, i), val);
                init.inverted_hash_list[v.index() as usize].for_each(|&cliqueid, _| take(cliqueid, v));
                init.inverted_hash_list_size_two[v.index() as usize].for_each(|&cliqueid, _| take(cliqueid, v));
            }
        }
    }

    pub fn num_cliques(&self) -> HighsInt {
        (self.cliques.len() - self.freeslots.len()) as HighsInt
    }

    /// `numCliques(CliqueVar v)`.
    pub fn num_cliques_var(&self, v: CliqueVar) -> HighsInt {
        self.numcliquesvar[v.index() as usize]
    }

    /// `numCliques(col, val)`.
    pub fn num_cliques_col(&self, col: HighsInt, val: bool) -> HighsInt {
        self.numcliquesvar[CliqueVar::new(col, val as HighsInt).index() as usize]
    }

    /// `runCliqueSubsumption(globaldom, clique)`.
    pub fn run_clique_subsumption(&mut self, globaldom: &HighsDomain, clique: &mut Vec<CliqueVar>) -> HighsInt {
        // remove deleted cols
        let n = remove_if_clq(clique, |v| self.col_deleted[v.col() as usize] != 0);
        clique.truncate(n);

        // return if clique does not have enough elements
        if clique.len() <= 2 {
            return 0;
        }

        // callback for removing cliques
        let mut nremoved: HighsInt = 0;
        let mut redundant = false;
        let mut dominating_origin = kHighsIInf;
        self.clique_subsumption(clique, &mut redundant, &mut dominating_origin, &mut |t: &mut HighsCliqueTable, cliqueid| {
            nremoved += 1;
            t.cliques[cliqueid as usize].origin = kHighsIInf;
            t.remove_clique(cliqueid, true);
        }, None);

        if redundant {
            clique.clear();
        }

        if !self.infeasvertexstack.is_empty() {
            let n = remove_if_clq(clique, |v| globaldom.is_fixed(v.col()));
            clique.truncate(n);
        }

        nremoved
    }

    /// `cliqueSubsumption(clique, redundant, dominatingOrigin, removeCliqueCallback)`.
    pub fn clique_subsumption(
        &mut self,
        clique: &[CliqueVar],
        redundant: &mut bool,
        dominating_origin: &mut HighsInt,
        remove_clique_callback: &mut dyn FnMut(&mut HighsCliqueTable, HighsInt),
        mut identical_clique: Option<&mut HighsInt>,
    ) {
        // collect indices of cliques that contain variables from the
        // provided vector
        if !self.collect_cliques_for_subsumption(clique) {
            self.collect_cliques(clique);
        }

        // initialise
        *redundant = false;
        *dominating_origin = kHighsIInf;
        if let Some(ic) = identical_clique.as_deref_mut() {
            *ic = -1;
        }

        let hitinds = std::mem::take(&mut self.cliquehitinds);
        for &cliqueid in hitinds.iter() {
            let cid = cliqueid as usize;
            // remember hits and zero out vector
            let hits = self.cliquehits[cid] as HighsInt;
            self.cliquehits[cid] = 0;

            if hits == clique.len() as HighsInt {
                // clique is redundant
                *redundant = true;
                if let Some(ic) = identical_clique.as_deref_mut() {
                    if self.cliques[cid].end - self.cliques[cid].start == hits {
                        *ic = cliqueid;
                    }
                }
                if self.cliques[cid].origin != kHighsIInf && self.cliques[cid].origin != -1 {
                    *dominating_origin = self.cliques[cid].origin;
                }
            } else if self.cliques[cid].num_active() == hits {
                // clique is subset of another clique
                if self.cliques[cid].equality {
                    // subset of clique is an equality clique (stored in the clique
                    // table), thus the remaining variables can be fixed
                    let size_two = self.cliques[cid].end - self.cliques[cid].start == 2;
                    for &v in clique {
                        let v_has_clq = if size_two {
                            self.inverted_hash_list_size_two[v.index() as usize].contains(&cliqueid)
                        } else {
                            self.inverted_hash_list[v.index() as usize].contains(&cliqueid)
                        };
                        if !v_has_clq {
                            self.infeasvertexstack.push(v);
                        }
                    }
                } else {
                    // clique from clique table contains a subset of the variables,
                    // thus it can be removed
                    remove_clique_callback(self, cliqueid);
                }
            }
        }
        // clear vector of cliques indices
        self.cliquehitinds = hitinds;
        self.cliquehitinds.clear();
    }

    /// `collectCliques(clique)`.
    pub fn collect_cliques(&mut self, clique: &[CliqueVar]) {
        // resize vector
        if self.cliquehits.len() < self.cliques.len() {
            self.cliquehits.resize(self.cliques.len(), 0);
        }
        let hits = &mut self.cliquehits;
        let inds = &mut self.cliquehitinds;
        for &v in clique {
            self.inverted_hash_list[v.index() as usize].for_each(|&cliqueid, _| {
                if hits[cliqueid as usize] == 0 {
                    inds.push(cliqueid);
                }
                hits[cliqueid as usize] += 1;
            });
            self.inverted_hash_list_size_two[v.index() as usize].for_each(|&cliqueid, _| {
                if hits[cliqueid as usize] == 0 {
                    inds.push(cliqueid);
                }
                hits[cliqueid as usize] += 1;
            });
        }
    }

    /// `collect_cliques` for `clique_subsumption`, keeping of the size-two cliques only
    /// those it would find to be subsets of the set, in the same order. False if it
    /// does not apply, leaving nothing collected.
    fn collect_cliques_for_subsumption(&mut self, clique: &[CliqueVar]) -> bool {
        // A size-two clique is a subset if its members in the set are its members
        // not fixed to zero; with none fixed to zero that is both members, and it
        // is the set itself if that has two. collect_cliques meets it first at the
        // member that comes first in the set, after the larger cliques of that
        // member. So a member's size-two subsets that it meets first are the
        // cliques on its edges to later members, and edge lookups find them
        // without walking its cliques. Where they are two or more, their order is
        // that of the walk
        if clique.len() < 2 || self.num_size_two_zero_fixed != 0 {
            return false;
        }
        if self.subset_pos.len() < self.inverted_hash_list.len() {
            self.subset_pos.resize(self.inverted_hash_list.len(), -1);
        }
        let mut num_set = 0;
        while num_set != clique.len() {
            let pos = &mut self.subset_pos[clique[num_set].index() as usize];
            if *pos != -1 {
                break;
            }
            *pos = num_set as HighsInt;
            num_set += 1;
        }
        // collect_cliques counts a literal twice if it occurs twice
        let applies = num_set == clique.len();
        if applies {
            if self.cliquehits.len() < self.cliques.len() {
                self.cliquehits.resize(self.cliques.len(), 0);
            }
            for p in 0..clique.len() {
                self.collect_cliques_of_member(clique, p);
            }
        }
        for v in &clique[..num_set] {
            self.subset_pos[v.index() as usize] = -1;
        }
        applies
    }

    /// The part of `collect_cliques_for_subsumption` for the member at position `p`.
    fn collect_cliques_of_member(&mut self, clique: &[CliqueVar], p: usize) {
        let v = clique[p];
        let hits = &mut self.cliquehits;
        let inds = &mut self.cliquehitinds;
        self.inverted_hash_list[v.index() as usize].for_each(|&cliqueid, _| {
            if hits[cliqueid as usize] == 0 {
                inds.push(cliqueid);
            }
            hits[cliqueid as usize] += 1;
        });

        let size_two = &self.inverted_hash_list_size_two[v.index() as usize];
        if size_two.empty() {
            return;
        }
        let num_collected = inds.len();
        // look up the edges if there are fewer than the cliques of the member
        let mut walk = self.numcliquesvar[v.index() as usize] <= (clique.len() - p - 1) as HighsInt;
        if !walk {
            'edges: for &w in &clique[p + 1..] {
                if self.inverted_hash_list_size_two[w.index() as usize].empty() {
                    continue;
                }
                let mut c = self.size_two_cliques.find(&sorted_edge(v, w)).copied().unwrap_or(-1);
                while c != -1 {
                    if self.cliques[c as usize].num_zero_fixed == 0 {
                        if inds.len() != num_collected {
                            walk = true;
                            break 'edges;
                        }
                        inds.push(c);
                        hits[c as usize] = 2;
                    }
                    c = self.size_two_links[c as usize].next;
                }
            }
            if walk {
                hits[inds[num_collected] as usize] = 0;
                inds.truncate(num_collected);
            }
        }
        if walk {
            size_two.for_each(|&cliqueid, other| {
                if self.subset_pos[other.index() as usize] > p as HighsInt && self.cliques[cliqueid as usize].num_zero_fixed == 0 {
                    inds.push(cliqueid);
                    hits[cliqueid as usize] = 2;
                }
            });
        }
    }

    /// `bronKerboschRecurse(data, Plen, X, Xlen) const`.
    pub fn bron_kerbosch_recurse(&self, data: &mut BronKerboschData, mut plen: HighsInt, x: &[CliqueVar]) {
        let mut w = data.w_r;

        for i in 0..plen as usize {
            w += data.p[i].weight(data.sol);
        }

        if w < data.min_w - data.feastol {
            return;
        }

        if plen == 0 && x.is_empty() {
            let clique = data.r.clone();

            if data.min_w < w - data.feastol {
                data.maxcliques -= data.cliques.len() as HighsInt;
                data.cliques.clear();
                data.min_w = w;
            }
            data.cliques.push(clique);
            // do not further search for cliques that are violated less than this
            // current clique
            return;
        }

        data.ncalls += 1;

        if data.stop() {
            return;
        }

        let mut pivweight = -1.0;
        let mut pivot = CliqueVar::new(0, 0);

        for xi in x {
            if xi.weight(data.sol) > pivweight {
                pivweight = xi.weight(data.sol);
                pivot = *xi;
                if pivweight >= 1.0 - data.feastol {
                    break;
                }
            }
        }

        if pivweight < 1.0 - data.feastol {
            for i in 0..plen as usize {
                if data.p[i].weight(data.sol) > pivweight {
                    pivweight = data.p[i].weight(data.sol);
                    pivot = data.p[i];
                    if pivweight >= 1.0 - data.feastol {
                        break;
                    }
                }
            }
        }

        let mut pminus_nu: Vec<CliqueVar> = Vec::with_capacity(plen as usize);
        let mut ninds = std::mem::take(&mut data.neighbourhood_inds);
        self.query_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, pivot, &data.p[..plen as usize]);
        ninds.push(plen);
        let mut k = 0usize;
        for &i in ninds.iter() {
            while (k as HighsInt) < i {
                pminus_nu.push(data.p[k]);
                k += 1;
            }
            k += 1;
        }
        data.neighbourhood_inds = ninds;

        let sol = data.sol;
        pdqsort_by(&mut pminus_nu, |a, b| (a.weight(sol), a.index()) > (b.weight(sol), b.index()));

        let mut local_x: Vec<CliqueVar> = x.to_vec();

        for &v in pminus_nu.iter() {
            let mut ninds = std::mem::take(&mut data.neighbourhood_inds);
            let new_plen =
                self.partition_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, v, &mut data.p[..plen as usize]);
            let new_xlen = self.partition_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, v, &mut local_x);
            data.neighbourhood_inds = ninds;

            // add v to R, update the weight, and do the recursive call
            data.r.push(v);
            let wv = v.weight(data.sol);
            data.w_r += wv;
            let xs = local_x[..new_xlen as usize].to_vec();
            self.bron_kerbosch_recurse(data, new_plen, &xs);
            if data.stop() {
                return;
            }

            // remove v from R restore the weight and continue the loop in this call
            data.r.pop();
            data.w_r -= wv;

            w -= wv;
            if w < data.min_w {
                return;
            }
            // find the position of v in the vertices removed from P for the
            // recursive call and also remove it from the set P for this call
            let mut vpos: HighsInt = -1;
            for i in new_plen..plen {
                if data.p[i as usize] == v {
                    vpos = i;
                    break;
                }
            }

            // do the removal by first swapping it to the end of P and reduce the
            // size of P accordingly
            debug_assert!(vpos != -1);

            plen -= 1;
            data.p.swap(vpos as usize, plen as usize);

            local_x.push(v);
        }
    }

    /// `queryNeighbourhood(neighbourhoodInds, numQueries, v, q, N) const`. The
    /// C++ splits the queries over the threads when the table is large and then
    /// sorts the indices, which gives the same indices and count as one loop.
    pub fn query_neighbourhood(&self, neighbourhood_inds: &mut Vec<HighsInt>, num_queries: &mut i64, v: CliqueVar, q: &[CliqueVar]) {
        neighbourhood_inds.clear();

        if self.num_cliques_var(v) == 0 {
            return;
        }

        // When the cliques of v have few entries compared to the candidates, mark
        // their members once and look each candidate up, instead of intersecting
        // the clique sets of v and each candidate. A candidate shares a clique with
        // v exactly when it is marked and is not on the column of v. The result
        // and the count of queries are those of querying every candidate.
        let n = q.len() as HighsInt;
        let mut num_clique_entries: HighsInt = 0;
        let mut num_size_two_cliques = self.numcliquesvar[v.index() as usize];
        let max_clique_entries = 16 * n;
        if !self.inverted_hash_list[v.index() as usize].for_each_until(|&cliqueid, _| {
            num_clique_entries += self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
            num_size_two_cliques -= 1;
            num_clique_entries > max_clique_entries
        }) && num_clique_entries + 2 * num_size_two_cliques <= max_clique_entries
        {
            thread_local! {
                static MARK: std::cell::RefCell<(Vec<u32>, u32)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
            }
            MARK.with(|m| {
                let mut m = m.borrow_mut();
                let (mark, stamp) = &mut *m;
                if mark.len() < self.inverted_hash_list.len() {
                    mark.resize(self.inverted_hash_list.len(), 0);
                }
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    mark.fill(0);
                    *stamp = 1;
                }
                let stamp = *stamp;
                let mut mark_members = |cliqueid: HighsInt| {
                    let c = &self.cliques[cliqueid as usize];
                    for i in c.start..c.end {
                        mark[self.cliqueentries[i as usize].index() as usize] = stamp;
                    }
                };
                self.inverted_hash_list[v.index() as usize].for_each(|&c, _| mark_members(c));
                self.inverted_hash_list_size_two[v.index() as usize].for_each(|_, other| mark[other.index() as usize] = stamp);

                for (i, &qi) in q.iter().enumerate() {
                    if qi.col() == v.col() {
                        continue;
                    }
                    *num_queries += 1;
                    if mark[qi.index() as usize] == stamp {
                        neighbourhood_inds.push(i as HighsInt);
                    }
                }
            });
            return;
        }

        for (i, &qi) in q.iter().enumerate() {
            if self.have_common_clique_counted(num_queries, v, qi) {
                neighbourhood_inds.push(i as HighsInt);
            }
        }
    }

    /// `findNeighbourhoodByCliques(neighbourhoodInds, numQueries, v, vars, start, end) const`.
    pub fn find_neighbourhood_by_cliques(
        &self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        num_queries: &mut i64,
        v: CliqueVar,
        vars: &IndexedCliqueVars,
        start: HighsInt,
        end: HighsInt,
    ) -> bool {
        // count the entries of the cliques of v; enumerating them is only cheaper
        // than querying all candidates if there are at most as many as candidates
        let num_candidates = end - start;
        let mut num_clique_entries: HighsInt = 0;
        if self.inverted_hash_list[v.index() as usize].for_each_until(|&cliqueid, _| {
            num_clique_entries += self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
            num_clique_entries > num_candidates
        }) {
            return false;
        }
        if self.inverted_hash_list_size_two[v.index() as usize].for_each_until(|_, _| {
            num_clique_entries += 2;
            num_clique_entries > num_candidates
        }) {
            return false;
        }
        *num_queries += num_clique_entries as i64;

        // collect the candidates among the members of the cliques of v
        neighbourhood_inds.clear();
        let mut add_neighbour = |u: CliqueVar| {
            if u.col() == v.col() {
                return;
            }
            let pos = vars.pos[u.index() as usize];
            if pos >= start && pos < end {
                neighbourhood_inds.push(pos - start);
            }
        };
        self.inverted_hash_list[v.index() as usize].for_each(|&c, _| self.members(c).iter().for_each(|&u| add_neighbour(u)));
        self.inverted_hash_list_size_two[v.index() as usize].for_each(|_, &other| add_neighbour(other));

        // same order as queryNeighbourhood, without duplicates (a candidate may
        // share several cliques with v)
        pdqsort(neighbourhood_inds);
        neighbourhood_inds.dedup();
        true
    }

    /// `partitionNeighbourhood(neighbourhoodInds, numQueries, v, vars, start, end) const`.
    pub fn partition_neighbourhood_indexed(
        &self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        num_queries: &mut i64,
        v: CliqueVar,
        vars: &mut IndexedCliqueVars,
        start: HighsInt,
        end: HighsInt,
    ) -> HighsInt {
        // the positions of the candidates are known, so the neighbourhood may be
        // found by enumerating the cliques of v instead of querying all candidates
        if !self.find_neighbourhood_by_cliques(neighbourhood_inds, num_queries, v, vars, start, end) {
            self.query_neighbourhood(neighbourhood_inds, num_queries, v, &vars.entries[start as usize..end as usize]);
        }

        // move the neighbours to the front of the candidates (keeping their
        // order), so that the remaining candidates are [start, start + number of
        // neighbours); swapping also updates the positions
        for i in 0..neighbourhood_inds.len() {
            vars.swap(start + i as HighsInt, start + neighbourhood_inds[i]);
        }

        neighbourhood_inds.len() as HighsInt
    }

    /// The lambda `fixOthersIfOneIsSet` of `addClique` (fix d6a9d7d): fixes
    /// every other entry to zero if an entry is fixed to one; returns true if it
    /// did, or if it detected infeasibility.
    fn fix_others_if_one_is_set(&mut self, state: ImplicationState<'_>, globaldom: &mut HighsDomain, cliquevars: &[CliqueVar]) -> bool {
        let n = cliquevars.len();
        for i in 0..n {
            if !globaldom.is_fixed_to_val(cliquevars[i].col(), cliquevars[i].val()) {
                continue;
            }
            // column is fixed to 1, every other entry can be fixed to zero
            for k in 0..n {
                if k == i {
                    continue;
                }
                if !self.fix_col(state, globaldom, cliquevars[k], false) {
                    return true;
                }
            }
            self.process_infeasible_vertices(state, globaldom);
            return true;
        }
        false
    }

    /// The lambda `fixAllVarsInClique` of `addClique`.
    fn fix_all_vars_in_clique(
        &mut self,
        state: ImplicationState<'_>,
        globaldom: &mut HighsDomain,
        cliquevars: &[CliqueVar],
        has_new_edge: &mut bool,
    ) -> bool {
        if self.fix_others_if_one_is_set(state, globaldom, cliquevars) {
            return !globaldom.infeasible();
        }

        let numcliquevars = cliquevars.len();
        if numcliquevars > MAX_NUM_CLIQUE_VARS {
            return false;
        }

        // every pair of unfixed entries shares a clique if a clique in the table
        // contains them all (as when a row is extracted again), and then the
        // checks below change nothing but the count of queries, one per pair
        if self.recorded_clique_contains(globaldom, cliquevars) {
            let num_unfixed = cliquevars.iter().filter(|v| !globaldom.is_fixed(v.col())).count() as i64;
            self.num_neighbourhood_queries += num_unfixed * (num_unfixed - 1) / 2;
            return false;
        }

        // todo, sort new clique to allow log n lookup of membership in size by
        // binary search

        let mut i = 0usize;
        while i + 1 < numcliquevars {
            if globaldom.is_fixed(cliquevars[i].col()) {
                i += 1;
                continue;
            }
            if self.num_cliques_var(cliquevars[i]) == 0 && self.num_cliques_var(cliquevars[i].complement()) == 0 {
                *has_new_edge = true;
                i += 1;
                continue;
            }

            for j in i + 1..numcliquevars {
                if globaldom.is_fixed(cliquevars[j].col()) {
                    continue;
                }

                if self.have_common_clique(cliquevars[i], cliquevars[j]) {
                    continue;
                }

                *has_new_edge = true;

                let iscover = self.process_new_edge(state, globaldom, cliquevars[i], cliquevars[j]);
                if globaldom.infeasible() {
                    return false;
                }

                if iscover {
                    for k in 0..numcliquevars {
                        if k == i || k == j {
                            continue;
                        }
                        if !self.fix_col(state, globaldom, cliquevars[k], false) {
                            return false;
                        }
                    }
                    self.process_infeasible_vertices(state, globaldom);
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// `extendClique<Sort>(neighbourhoodInds, vars, seedPos, extensionEnd, candidateOrder)`;
    /// `order` is `None` for the overload without sorting.
    fn extend_clique(
        &mut self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        vars: &mut IndexedCliqueVars,
        seed_pos: HighsInt,
        mut extension_end: HighsInt,
        mut order: Option<&mut dyn FnMut(&CliqueVar, &CliqueVar) -> bool>,
    ) -> HighsInt {
        let mut i = seed_pos;
        while i < extension_end {
            if let Some(o) = order.as_mut() {
                vars.sort(i, extension_end, &mut |a: &CliqueVar, b: &CliqueVar| o(a, b));
            }
            let v = vars.entries[i as usize];
            let extension_start = i + 1;
            let mut nq = self.num_neighbourhood_queries;
            extension_end = self.partition_neighbourhood_indexed(neighbourhood_inds, &mut nq, v, vars, extension_start, extension_end)
                + extension_start;
            self.num_neighbourhood_queries = nq;
            i += 1;
        }
        extension_end
    }

    /// The private `extractCliques(mipsolver, inds, vals, complementation, rhs,
    /// nbin, perm, clique, feastol)`.
    #[allow(clippy::too_many_arguments)]
    fn extract_cliques_row(
        &mut self,
        updates: &mut CliqueUpdates<'_>,
        implics: &mut HighsImplications,
        globaldom: &mut HighsDomain,
        inds: &mut Vec<HighsInt>,
        vals: &mut Vec<f64>,
        complementation: &mut Vec<i8>,
        rhs: f64,
        _nbin: HighsInt,
        perm: &mut Vec<HighsInt>,
        clique: &mut Vec<CliqueVar>,
        feastol: f64,
    ) {
        perm.clear();
        perm.extend(0..inds.len() as HighsInt);

        let binaryend = partition(perm.as_mut_slice(), |&pos| globaldom.is_binary(inds[pos as usize]));
        let nbin = binaryend as HighsInt;
        let ntotal = perm.len() as HighsInt;

        // if not all variables are binary, we extract variable upper and lower
        // bounds constraints on the non-binary variable for each binary variable
        // in the constraint
        if nbin < ntotal {
            for i in 0..nbin as usize {
                let bincol = inds[perm[i] as usize];
                let impliedub = HighsCDouble::from(rhs) - vals[perm[i] as usize];
                if implics.too_many_var_bounds() {
                    break;
                }
                for j in nbin as usize..ntotal as usize {
                    let col = inds[perm[j] as usize];
                    if globaldom.is_fixed(col) {
                        continue;
                    }

                    let colub = HighsCDouble::from(globaldom.col_upper_[col as usize]) - globaldom.col_lower_[col as usize];
                    let mut implcolub = impliedub / vals[perm[j] as usize];
                    // the variable bound can outlive the row. what the row says about
                    // the column can be due to the binary or to the bound of the column
                    let is_integral = globaldom.variable_type(col) != HighsVarType::kContinuous;
                    implcolub += HighsDomain::loose_row_shift(
                        is_integral,
                        dmin(f64::from(colub - implcolub), vals[perm[i] as usize] / vals[perm[j] as usize]),
                        vals[perm[j] as usize],
                        feastol,
                    );
                    if is_integral {
                        implcolub = HighsCDouble::from((f64::from(implcolub) + feastol).quick_floor());
                    }

                    if implcolub < colub - feastol {
                        let coef: HighsCDouble;
                        let mut constant: HighsCDouble;

                        if complementation[perm[i] as usize] == -1 {
                            coef = colub - implcolub;
                            constant = implcolub;
                        } else {
                            coef = implcolub - colub;
                            constant = colub;
                        }

                        if complementation[perm[j] as usize] == -1 {
                            constant -= globaldom.col_upper_[col as usize];
                            implics.add_vlb(globaldom, col, bincol, -f64::from(coef), -f64::from(constant), -1);
                        } else {
                            constant += globaldom.col_lower_[col as usize];
                            implics.add_vub(globaldom, col, bincol, f64::from(coef), f64::from(constant), -1);
                        }
                    }
                }
            }
        }

        // only one binary means we do have no cliques
        if nbin <= 1 {
            return;
        }

        pdqsort_by(&mut perm[..binaryend], |&p1, &p2| (vals[p1 as usize], p1) > (vals[p2 as usize], p2));
        // check if any cliques exists
        if vals[perm[0] as usize] + vals[perm[1] as usize] <= rhs + feastol {
            return;
        }

        // check if this is a set packing constraint (or easily transformable
        // into one)
        if (vals[perm[0] as usize] - vals[perm[nbin as usize - 1] as usize]).abs() <= feastol
            && rhs < 2.0 * vals[perm[nbin as usize - 1] as usize] - feastol
        {
            // the coefficients on the binary variables are all equal and the
            // right hand side is strictly below two times the coefficient value.
            // Therefore the constraint can be transformed into a set packing
            // constraint by relaxing out all non-binary variables (if any),
            // dividing by the coefficient value of the binary variables, and then
            // possibly rounding down the right hand side
            clique.clear();

            for j in 0..nbin as usize {
                let pos = perm[j] as usize;
                if complementation[pos] == -1 {
                    clique.push(CliqueVar::new(inds[pos], 0));
                } else {
                    clique.push(CliqueVar::new(inds[pos], 1));
                }
            }

            self.add_clique(updates, updates.state(implics), globaldom, &mut clique[..nbin as usize], false, kHighsIInf);
            return;
        }

        let mut k = nbin as usize - 1;
        while k != 0 {
            let mincliqueval = rhs - vals[perm[k] as usize] + feastol;
            let cliqueend = perm[..k].partition_point(|&p| vals[p as usize] > mincliqueval);

            // no clique for this variable
            if cliqueend == 0 {
                k -= 1;
                continue;
            }

            clique.clear();

            for j in 0..cliqueend {
                let pos = perm[j] as usize;
                if complementation[pos] == -1 {
                    clique.push(CliqueVar::new(inds[pos], 0));
                } else {
                    clique.push(CliqueVar::new(inds[pos], 1));
                }
            }

            if complementation[perm[k] as usize] == -1 {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 0));
            } else {
                clique.push(CliqueVar::new(inds[perm[k] as usize], 1));
            }

            if clique.len() >= 2 {
                self.add_clique(updates, updates.state(implics), globaldom, clique.as_mut_slice(), false, kHighsIInf);
                if globaldom.infeasible() {
                    return;
                }
            }

            // further cliques are just subsets of this clique
            if cliqueend == k {
                return;
            }
            k -= 1;
        }
    }

    /// The lambda `addCands` of both `runCliqueMerging`.
    /// `maximal_before`: if the clique was maximal at that event, only literals
    /// that may have gained a neighbour since can extend it (see
    /// clique_maximal_epoch); 0 for none.
    fn add_cands(&mut self, globaldomain: &HighsDomain, extensionstart: CliqueVar, out: &mut Vec<CliqueVar>, maximal_before: i64) {
        let literal_edge_epoch = &self.literal_edge_epoch;
        let iscandidate = &mut self.iscandidate;
        let cliques = &self.cliques;
        let cliqueentries = &self.cliqueentries;
        let mut add = |cliqueid: HighsInt| {
            let start = cliques[cliqueid as usize].start;
            let end = cliques[cliqueid as usize].end;

            for i in start..end {
                let e = cliqueentries[i as usize];
                if iscandidate[e.index() as usize] != 0
                    || globaldomain.is_fixed(e.col())
                    || (maximal_before != 0 && literal_edge_epoch[e.index() as usize] <= maximal_before)
                {
                    continue;
                }

                iscandidate[e.index() as usize] = 1;
                out.push(e);
            }
        };
        self.inverted_hash_list[extensionstart.index() as usize].for_each(|&c, _| add(c));
        self.inverted_hash_list_size_two[extensionstart.index() as usize].for_each(|&c, _| add(c));
    }
}

/// `maxNumCliqueVars` of `addClique`.
const MAX_NUM_CLIQUE_VARS: usize = 100;

/// `sortedEdge(v1, v2)`.
fn sorted_edge(v1: CliqueVar, v2: CliqueVar) -> (CliqueVar, CliqueVar) {
    if v1.col() > v2.col() {
        return (v2, v1);
    }
    (v1, v2)
}

/// `std::remove_if` as libstdc++ does it: the kept entries move to the front
/// in order, the tail keeps what was there. Returns the new end.
fn remove_if_clq(v: &mut [CliqueVar], mut pred: impl FnMut(CliqueVar) -> bool) -> usize {
    let mut first = match v.iter().position(|&x| pred(x)) {
        Some(p) => p,
        None => return v.len(),
    };
    for i in first + 1..v.len() {
        if !pred(v[i]) {
            v[first] = v[i];
            first += 1;
        }
    }
    first
}

/// `HighsCliqueTable::IndexedCliqueVars`. The C++ holds references to the
/// vector and to the table's `clqVarPos`; here it owns both while it lives
/// (taken with `mem::take`), and `finish` gives them back after resetting
/// the positions as the C++ destructor does.
pub struct IndexedCliqueVars {
    pub entries: Vec<CliqueVar>,
    pub pos: Vec<HighsInt>,
}

impl IndexedCliqueVars {
    pub fn new(entries: Vec<CliqueVar>, pos: Vec<HighsInt>) -> Self {
        let mut s = IndexedCliqueVars { entries, pos };
        let n = s.entries.len() as HighsInt;
        s.set_positions(0, n);
        s
    }
    pub fn finish(mut self) -> (Vec<CliqueVar>, Vec<HighsInt>) {
        for v in self.entries.iter() {
            self.pos[v.index() as usize] = -1;
        }
        (self.entries, self.pos)
    }
    pub fn sort(&mut self, start: HighsInt, end: HighsInt, order: &mut impl FnMut(&CliqueVar, &CliqueVar) -> bool) {
        pdqsort_branchless_by(&mut self.entries[start as usize..end as usize], |a, b| order(a, b));
        self.set_positions(start, end);
    }
    pub fn swap(&mut self, i: HighsInt, j: HighsInt) {
        self.entries.swap(i as usize, j as usize);
        self.pos[self.entries[i as usize].index() as usize] = i;
        self.pos[self.entries[j as usize].index() as usize] = j;
    }
    fn set_positions(&mut self, start: HighsInt, end: HighsInt) {
        for i in start..end {
            self.pos[self.entries[i as usize].index() as usize] = i;
        }
    }
}

/// `std::min(a, b)` for doubles: `b` only if `b < a`.
#[inline]
fn dmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `std::max(a, b)` for doubles: `b` only if `a < b`.
#[inline]
fn dmax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}
