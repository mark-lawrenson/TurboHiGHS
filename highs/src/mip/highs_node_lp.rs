//! Port of `highs/mip/HighsNodeLp.h`: dual simplex kernel for the short warm LP
//! re-solves of the MIP search.
//!
//! - The LU factor of the active rows is fixed between refactorisations and
//!   numbered in pivot order. Basis changes are product-form columns on the
//!   active rows, read by row in BTRAN.
//! - Rows whose own slack is basic never enter factor or updates; a slack that
//!   leaves adds its row as a short row list.
//! - PRICE scans active columns only: rows of the matrix keep nonbasic, nonfixed
//!   columns in front.
//! - Snapshots let a sibling or a strong-branching LP start from the parent's
//!   factor, updates and weights. Updates are append-only between
//!   refactorisations, so going back is a truncation.
//!
//! Positions: 0..na-1 are the active basic variables (pivot order, then rows
//! that joined since the refactorisation), CAP+i is the basic slack of row i.
//!
//! Nothing here is trusted: HighsNodeLpHook certifies each result against the LP
//! that the Highs instance holds.
//!
//! The C++ has scalar, SSE2 and AVX2 loops. A default x86-64 build asks the
//! processor for AVX2 at run time. All of them give the same bits, since each
//! value is worked out by itself and nothing is fused (-ffp-contract=off). Here
//! there is one source: loops over blocks of fixed size, with the order of terms
//! and the treatment of zero and NaN of the vector loops where these differ from
//! the scalar one (`step`). The loops over the updates are compiled for AVX2 too,
//! the others gain nothing from it (`has_wide`).
//!
//! Rows, columns, variables and positions have a type of their own each
//! (`highs_node_index`). Some short loops take plain slices, and these places
//! keep plain numbers, since they mix what they number: the scratch lists of
//! `make_pass`, `number` and `sort_active`, and the undo list `moved`.
//!
//! What differs in form from the C++ class:
//! - `lp` has what no solve changes. Kernels share it, so that another thread
//!   can start from it while this one solves (`copy_lp`).
//! - `f` is the factor in force. A snapshot's factor is swapped with it whole.
//! - `s` has the work space of the solves with it.

use crate::util::highs_integers::QuickRound;
use std::hint::cold_path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use crate::mip::highs_node_index::{entries, Col, Cut, CutMut, Place, Pos, Row, Table, Var};
use crate::mip::highs_node_lu::{NodeLu, Pivots};
use crate::mip::highs_node_sure::{Pairs, Sure, SureMut};
use crate::mip::highs_work_clock::{Cost, HighsWorkClock};

pub const INF: f64 = f64::INFINITY;
pub const TINY: f64 = 1e-14;
pub const MARK: f64 = 1e-50;

// nodelp::Status
pub const kOpt: i32 = 0;
pub const kInfeas: i32 = 1;
pub const kCut: i32 = 2;
pub const kFail: i32 = 3;
pub const kIter: i32 = 4;
pub const kStopped: i32 = 5;

/// Asked at every INVERT, and before every few of the weights that a start
/// computes. The solve or the start then fails
pub type OutOfTime = Arc<dyn Fn() -> bool + Send + Sync>;

/// `std::max`: the first one if they are equal or not ordered
#[inline(always)]
pub(crate) fn smax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}
/// `std::min`
#[inline(always)]
pub(crate) fn smin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
/// `_mm_max_pd`: the second one if they are equal or not ordered
#[inline(always)]
fn vmax(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `std::vector::assign`
#[inline]
fn assign<T: Clone>(v: &mut Vec<T>, num: usize, value: T) {
    v.clear();
    v.resize(num, value);
}

#[inline(always)]
pub fn setb(b: &mut [u64], s: usize) {
    b[s >> 6] |= 1 << (s & 63);
}

/// `std::vector::assign`
#[inline]
fn assign_table<K, T: Clone>(v: &mut Table<K, T>, num: usize, value: T) {
    assign(v.vec(), num, value);
}

#[inline(always)]
fn range(start: &[i32], k: usize) -> std::ops::Range<usize> {
    start[k] as usize..start[k + 1] as usize
}

/// |v| > TINY from the bits of v, for loops that count. Doubling drops the sign,
/// and a NaN lies beyond infinity
#[inline(always)]
pub fn not_tiny(bits: u64) -> bool {
    const T: u64 = TINY.to_bits().wrapping_mul(2);
    const I: u64 = INF.to_bits().wrapping_mul(2);
    bits.wrapping_mul(2).wrapping_sub(T).wrapping_sub(1) < I - T
}

/// exp2(round(log2(v))). The limit between two powers of two is a mantissa of
/// sqrt(2), so that adding what is missing from there to 2 leaves the exponent
/// of the right one. Next to the limit the rounding error of log2 decides, and
/// zero, denormal, negative and infinite numbers and NaN are left to log2 too
pub fn nearest_power(v: f64) -> f64 {
    const ONE: u64 = 1 << 52;
    const ROOT: u64 = 0x6A09E667F3BCD;
    const NEAR: u64 = 1 << 20;
    let bits = v.to_bits();
    if (bits & (ONE - 1)).wrapping_sub(ROOT).wrapping_add(NEAR) < 2 * NEAR
        || bits.wrapping_sub(ONE) >= 2046 * ONE
    {
        return v.log2().quick_round().exp2();
    }
    f64::from_bits((bits + (ONE - ROOT)) & !(ONE - 1))
}

/// `nodelp::Vec`
#[derive(Clone, Default)]
pub struct NodeVec {
    pub a: Table<Pos, f64>,
    pub ix: Vec<Pos>,
    /// aq and bf: the values on the slack rows, which are listed in ix[nk..nz)
    /// and zero in a
    pub sl: Vec<f64>,
    pub nz: usize,
    /// leading entries of ix that are active positions
    pub nk: usize,
    /// these are in ascending order
    pub ascending: bool,
}

impl NodeVec {
    fn init(&mut self, size: usize) {
        assign_table(&mut self.a, size, 0.0);
        assign(&mut self.ix, size + 1, Pos::default());
        self.nz = 0;
        self.nk = 0;
    }
    pub fn clear(&mut self) {
        let num = if self.sl.is_empty() { self.nz } else { self.nk };
        for &p in &self.ix[..num] {
            self.a[p] = 0.0;
        }
        self.nz = 0;
        self.nk = 0;
    }
    /// The same if the active positions are 0..num-1: a stretch of memory costs
    /// less than a list of a few of its places
    pub fn clear_active(&mut self, num: usize) {
        if 4 * self.nk <= num {
            return self.clear();
        }
        self.a.raw_mut()[..num].fill(0.0);
        if self.sl.is_empty() {
            for &p in &self.ix[self.nk..self.nz] {
                self.a[p] = 0.0;
            }
        }
        self.nz = 0;
        self.nk = 0;
    }
    #[inline(always)]
    pub fn at(&self, k: usize) -> f64 {
        if k < self.nk { self.a[self.ix[k]] } else { self.sl[k - self.nk] }
    }
}

/// Eight values in one cache line
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line(pub [f64; 8]);

/// Whether the processor has AVX2, which a default x86-64 build can't assume. The loops that gain from it are compiled
/// for both. Each value is worked out by itself, so that both have the same bits
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_wide() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// y += x * v
#[inline(always)]
fn add_lines(y: &mut [Line], v: &[Line], x: f64) {
    for (y, v) in y.iter_mut().zip(v) {
        // written as a whole: entry by entry this stays scalar code
        y.0 = core::array::from_fn(|l| y.0[l] + v.0[l] * x);
    }
}

/// An entry of the factor as a stream: a[i] or a[t] loses v times the other one
#[derive(Clone, Copy, Debug, Default)]
pub struct Ent {
    pub i: Pos,
    pub t: Pos,
    pub v: f64,
}

// A dense solve goes through all of L and U, and each subtraction from a
// pivot waits for the one before. So once a factor has seen a few solves,
// pivots that don't need each other go two at a time. The terms of a pivot keep
// their order, and the result has the same bits. FTRAN keeps the stream for U,
// where most pivots have one term and nothing to wait for
#[derive(Clone, Copy, Debug, Default)]
struct Two {
    v: [f64; 2],
    t: [Pos; 2],
}
#[derive(Clone, Copy, Debug, Default)]
struct Pair {
    p: [Pos; 2], // the second Z if there is none
    num: i32,    // terms
}
#[derive(Clone, Debug, Default)]
struct Pass {
    uses: i32,
    pair: Vec<Pair>,
    two: Vec<Two>,
}
const kFtranL: usize = 0;
const kBtranU: usize = 1;
const kBtranL: usize = 2;
const kPasses: usize = 3;
const kPairUses: i32 = 10; // before the pairs are worth making

/// The factor of the active rows, fixed and in pivot order, with the entries of
/// the active columns on the slack rows and the product-form updates since
#[derive(Clone, Default)]
pub struct Factor {
    pub us: Table<Pos, i32>,
    pub ui: Vec<Pos>,
    pub urs: Table<Pos, i32>,
    pub uri: Vec<Pos>,
    pub ls: Table<Pos, i32>,
    pub li: Vec<Pos>,
    pub lrs: Table<Pos, i32>,
    pub lri: Vec<Pos>,
    pub lrows: Vec<Pos>,
    pub uv: Vec<f64>,
    pub uinv: Table<Pos, f64>,
    pub urv: Vec<f64>,
    pub lv: Vec<f64>,
    pub lrv: Vec<f64>,
    pub Lm: Vec<u64>,
    pub Rm: Vec<u64>,
    // the same factor as one stream of entries in pivot order: a solve is one
    // loop, with no branch per column
    pub SL: Vec<Ent>,
    pub SU: Vec<Ent>,
    passes: [Pass; kPasses],
    // slack-row entries of each active column
    pub ss: Table<Pos, i32>,
    pub se: Table<Pos, i32>,
    pub si: Vec<Pos>,
    pub sv: Vec<f64>,
    pub sc: Vec<Pos>, // position of an entry's column, as factored
    pub stop_: usize,
    // product-form updates
    pub er: Vec<Pos>,
    pub es: Vec<i32>,
    pub ei: Vec<Pos>,
    pub ers: Vec<i32>,
    pub eri: Vec<Pos>,
    /// where the entry that belongs to one in eri stood in the slack-row list of
    /// its column
    pub erx: Vec<i32>,
    pub etype: Vec<u8>,
    pub ev: Vec<f64>,
    pub einv: Vec<f64>,
    pub erv: Vec<f64>,
    // undo log of the slack-row lists, one entry per update
    pub oss: Vec<i32>,
    pub ose: Vec<i32>,
    pub ostop: Vec<i32>,
    /// row by position, for all positions
    pub rowOf: Table<Pos, Row>,
    pub k0: usize,
    pub na: usize,
    pub nup: usize,
}

const kIntBytes: usize = 4;
const kEntryBytes: usize = 4 + 8;

impl Factor {
    fn bytes(&self) -> usize {
        let mut sum = 0;
        macro_rules! add {
            ($size:expr, $($part:ident)*) => { $(sum += self.$part.capacity() * $size;)* };
        }
        add!(kIntBytes, us ui urs uri ls li lrs lri lrows ss se si sc er es ei ers eri erx oss
             ose ostop rowOf);
        add!(8, uv uinv urv lv lrv sv ev einv erv);
        for pass in &self.passes {
            sum += pass.pair.capacity() * size_of::<Pair>()
                + pass.two.capacity() * size_of::<Two>();
        }
        sum + (self.SL.capacity() + self.SU.capacity()) * size_of::<Ent>()
    }
    /// of the entries in use, with those of passes even if they aren't made yet.
    /// This decides which snapshots are kept, so it has the sizes of the C++
    fn held(&self) -> usize {
        const _: () = assert!(size_of::<Ent>() == 16 && size_of::<Two>() == 24);
        let (nl, nu) = (self.li.len(), self.ui.len());
        (nl + nu) * (2 * kEntryBytes + size_of::<Ent>())
            + (2 * nl + nu) * size_of::<Two>()
            + (self.stop_ + self.eri.len()) * kEntryBytes
            + (self.sc.len() + 7 * self.ss.len() + self.eri.len()) * kIntBytes
            + self.ei.len() * kEntryBytes
    }
    /// all but the matrix part (si, sv, rowOf) and the passes
    fn copy_parts(&mut self, f: &Factor) {
        macro_rules! copy {
            ($($part:ident)*) => { $(self.$part.clone_from(&f.$part);)* };
        }
        copy!(us ui urs uri ls li lrs lri lrows ss se sc er es ei ers eri erx oss ose ostop
              uv uinv urv lv lrv ev einv erv Lm Rm SL SU etype);
        self.k0 = f.k0;
        self.na = f.na;
        self.nup = f.nup;
        self.stop_ = f.stop_;
    }
    fn clear_updates(&mut self) {
        self.er.clear();
        assign(&mut self.es, 1, 0);
        self.ei.clear();
        self.ev.clear();
        assign(&mut self.ers, 1, 0);
        self.eri.clear();
        self.erx.clear();
        self.erv.clear();
        self.einv.clear();
        self.etype.clear();
        self.oss.clear();
        self.ose.clear();
        self.ostop.clear();
        self.nup = 0;
    }
    /// forgets all updates but the first num
    fn truncate_updates(&mut self, num: usize) {
        self.er.truncate(num);
        self.einv.truncate(num);
        self.etype.truncate(num);
        self.oss.truncate(num);
        self.ose.truncate(num);
        self.ostop.truncate(num);
        self.es.truncate(num + 1);
        let end = self.es[num] as usize;
        self.ei.truncate(end);
        self.ev.truncate(end);
        self.ers.truncate(num + 1);
        let end = self.ers[num] as usize;
        self.eri.truncate(end);
        self.erx.truncate(end);
        self.erv.truncate(end);
    }
}

// The updates by column, for the dense FTRAN. A row gets a slot when an
// update first has an entry in it, and a column has a value for each slot in
// use by then. Many rows never get one, so the columns are short and full.
// They are made when a solve needs them.
#[derive(Clone, Copy, Debug, Default)]
struct Column {
    inv: f64,   // 1 / pivot
    pos: Pos,   // of the pivot
    slot: i32,  // of the pivot
    from: i32,  // entries in eri of the row that joined, if one did
    to: i32,
    slots: i32, // in use after this update. Slot 0 is for rows without one
    first: u32, // lines in col_val, none if ei and ev do with less work
    end: u32,
}

/// The work space of the solves with the factor
#[derive(Clone)]
pub struct Solves {
    pub streamCost: f64,
    pub pivotCost: f64,
    etaDense: f64,
    cap: usize,
    pub B: Vec<u64>,
    pub B2: Vec<u64>,
    /// the updates by row, for BTRAN: `stride` lines for each position
    pub E: Vec<Line>,
    pub stride: usize,
    g: Vec<Line>,
    cols: Vec<Column>,
    slotOf: Table<Pos, i32>, // slot by position and position by slot
    posOf: Vec<Pos>,
    nslot: usize,
    col_val: Vec<Line>,
    sums: Vec<Line>, // zero between solves
    pub sbuf: Vec<Pos>,
    pub tmpi: Vec<i32>,
    /// slack-row entries that the last FTRAN had loaded, listed in sbuf
    pub nsl: usize,
}

impl Default for Solves {
    fn default() -> Self {
        Solves {
            streamCost: 1.6,
            pivotCost: 45.0,
            etaDense: 0.15,
            cap: 0,
            B: Vec::new(),
            B2: Vec::new(),
            E: Vec::new(),
            stride: 8,
            g: Vec::new(),
            cols: Vec::new(),
            slotOf: Table::default(),
            posOf: Vec::new(),
            nslot: 1,
            col_val: Vec::new(),
            sums: Vec::new(),
            sbuf: Vec::new(),
            tmpi: Vec::new(),
            nsl: 0,
        }
    }
}

/// stable
fn sort_by(key: impl Fn(i32) -> usize, keys: usize, from: &[i32], to: &mut [i32], count: &mut [i32]) {
    let count = &mut count[..keys + 1];
    count.fill(0);
    for &p in from {
        count[key(p) + 1] += 1;
    }
    for k in 0..keys {
        count[k + 1] += count[k];
    }
    for &p in from {
        let c = &mut count[key(p)];
        to[*c as usize] = p;
        *c += 1;
    }
}

/// The terms of pivot p are start[p] to start[p + 1] - 1, each value(e, p)
/// times the value at index[e]. If DOWN, pivots and terms go from the first
/// one on, else from the last one back
fn make_pass<const DOWN: bool>(
    pass: &mut Pass,
    k0: usize,
    none: Pos,
    tmpi: &mut [i32],
    start: &[i32],
    index: &[Pos],
    value: impl Fn(usize, Pos) -> f64,
) {
    let (level, rest) = tmpi.split_at_mut(k0);
    let (found, rest) = rest.split_at_mut(k0);
    let (sorted, count) = rest.split_at_mut(k0);
    let terms = |p: usize| (start[p + 1] - start[p]) as usize;
    let (mut num, mut most, mut depth) = (0, 0, 0);
    for s in 0..k0 {
        let p = if DOWN { s } else { k0 - 1 - s };
        let mut l = 0;
        for &i in &index[range(start, p)] {
            l = l.max(level[i.at()] + 1);
        }
        level[p] = l;
        found[num] = p as i32;
        num += (l > 0) as usize;
        most = most.max(terms(p));
        depth = depth.max(l);
    }
    // A pivot needs only those of lower levels. In a level those with most
    // terms come first, so that the two of a pair have about as many
    sort_by(|p| most - terms(p as usize), most, &found[..num], sorted, count);
    sort_by(|p| level[p as usize] as usize, depth as usize + 1, &sorted[..num], found, count);
    pass.pair.clear();
    pass.two.clear();
    let mut k = 0;
    while k < num {
        let p = found[k] as usize;
        k += 1;
        let mut q = none;
        if k < num && level[found[k] as usize] == level[p] {
            q = Pos::new(found[k] as usize);
            k += 1;
        }
        let np = terms(p);
        pass.pair.push(Pair { p: [Pos::new(p), q], num: np as i32 });
        let first = pass.two.len();
        pass.two.resize(first + np, Two { v: [0.0; 2], t: [none; 2] });
        let two = &mut pass.two[first..];
        let mut lane = |h: usize, r: Pos| {
            let entries = range(start, r.at());
            for (s, two) in two[..entries.len()].iter_mut().enumerate() {
                let e = if DOWN { entries.start + s } else { entries.end - 1 - s };
                two.v[h] = value(e, r);
                two.t[h] = index[e];
            }
        };
        lane(0, Pos::new(p));
        if q != none {
            lane(1, q);
        }
    }
}

/// The places of the set bits of four
const PLACES: [[u32; 4]; 16] = {
    let mut of = [[0; 4]; 16];
    let mut bits = 0;
    while bits < 16 {
        let (mut l, mut num) = (0, 0);
        while l < 4 {
            if bits >> l & 1 != 0 {
                of[bits][num] = l;
                num += 1;
            }
            l += 1;
        }
        bits += 1;
    }
    of
};

/// zeroes the values of a with |value| <= TINY and lists the other positions in
/// ascending order; returns how many. ix has room for all
#[allow(unsafe_code)]
pub fn list_nonzeros(a: &mut [f64], ix: &mut [Pos]) -> usize {
    let ix = &mut ix[..a.len()];
    let mut nz = 0;
    let mut p = 0;
    let (fours, rest) = a.as_chunks_mut::<4>();
    for v in fours {
        // The flags as whole words: LLVM makes one comparison, one mask and one movemask of these loops
        let mut keep = [0u64; 4];
        for l in 0..4 {
            keep[l] = if v[l].abs() > TINY { !0 } else { 0 };
        }
        for l in 0..4 {
            v[l] = f64::from_bits(v[l].to_bits() & keep[l]);
        }
        let mut bits = 0;
        for l in 0..4 {
            bits |= ((keep[l] != 0) as usize) << l;
        }
        // nz <= p, so all four stay inside ix, also those that don't count
        // SAFETY: that is, nz + 4 <= p + 4 <= a.len(), the length of ix
        let out = unsafe { &mut *ix.get_unchecked_mut(nz..nz + 4).as_mut_ptr().cast::<[Pos; 4]>() };
        let first = p as u32;
        *out = PLACES[bits].map(|l| Pos::new((first + l) as usize));
        nz += bits.count_ones() as usize;
        p += 4;
    }
    for v in rest {
        let keep = v.abs() > TINY;
        ix[nz] = Pos::new(p);
        nz += keep as usize;
        if !keep {
            *v = 0.0;
        }
        p += 1;
    }
    nz
}

impl Solves {
    #[inline(always)]
    pub fn use_stream(&self, f: &Factor, dens: f64) -> bool {
        let k0 = f.k0 as f64;
        self.streamCost * (f.SL.len() + f.SU.len()) as f64 + k0 < self.pivotCost * dens * k0
    }

    /// false: the caller has to go through the stream
    #[inline]
    #[allow(unsafe_code)] // see sure.rs
    fn by_pairs(tmpi: &mut [i32], cap: usize, which: usize, f: &mut Factor, a: &mut [f64]) -> bool {
        let Factor { passes, k0, us, ui, uv, uinv, ls, li, lv, lrs, lri, lrv, .. } = f;
        // SAFETY: F, V. The pairs have the positions of the factor, and Z, below CAP
        let mut a = unsafe { SureMut::<Pos, _>::new(a) };
        let pass = &mut passes[which];
        if pass.uses < kPairUses {
            pass.uses += 1;
            if pass.uses < kPairUses {
                return false;
            }
            let none = Pos::new(cap - 1); // Z
            match which {
                kFtranL => {
                    make_pass::<true>(pass, *k0, none, tmpi, lrs.raw(), lri, |e, _| lrv[e])
                }
                kBtranU => make_pass::<true>(pass, *k0, none, tmpi, us.raw(), ui, |e, p| {
                    uv[e] * uinv[p]
                }),
                _ => make_pass::<false>(pass, *k0, none, tmpi, ls.raw(), li, |e, _| lv[e]),
            }
        }
        let mut two = &pass.two[..];
        for q in &pass.pair {
            let (terms, rest) = two.split_at(q.num as usize);
            two = rest;
            let p = q.p;
            let mut x = [a[p[0]], a[p[1]]];
            for t in terms {
                let y = [a[t.t[0]], a[t.t[1]]];
                x[0] -= t.v[0] * y[0];
                x[1] -= t.v[1] * y[1];
            }
            a[p[0]] = x[0];
            a[p[1]] = x[1];
        }
        true
    }

    fn grow_e(&mut self, rows: usize) {
        if rows * self.stride <= self.E.len() {
            return;
        }
        assign(&mut self.E, (rows + rows / 4 + 64) * self.stride, Line::default());
    }

    #[inline(always)]
    pub(crate) fn e_row(&self, p: Pos) -> &[Line] {
        &self.E[p.at() * self.stride..(p.at() + 1) * self.stride]
    }
    /// the value of update e at p
    #[inline(always)]
    fn e_value(&mut self, p: Pos, e: usize) -> &mut f64 {
        &mut self.E[p.at() * self.stride + (e >> 3)].0[e & 7]
    }

    fn pack_updates(&mut self, f: &Factor) {
        let mut num = self.nslot;
        let mut end = self.cols.last().map_or(0, |c| c.end as usize);
        for e in self.cols.len()..f.er.len() {
            let first = end;
            let slot = self.slotOf[f.er[e]];
            let entries = range(&f.es, e);
            // the slots before the values: that tells how long the column is
            for &p in &f.ei[entries.clone()] {
                let s = &mut self.slotOf[p];
                if *s == 0 {
                    *s = num as i32;
                    self.posOf[num] = p;
                    num += 1;
                }
            }
            if 4 * entries.len() >= num {
                end += num.div_ceil(8);
                if self.col_val.len() < end {
                    self.col_val.resize(end + end / 2 + 64, Line::default());
                }
                let lines = &mut self.col_val[first..end];
                lines.fill(Line::default());
                for (&p, &v) in f.ei[entries.clone()].iter().zip(&f.ev[entries]) {
                    let s = self.slotOf[p] as usize;
                    lines[s >> 3].0[s & 7] = v;
                }
            }
            self.cols.push(Column {
                inv: f.einv[e],
                pos: f.er[e],
                slot,
                from: f.ers[e],
                to: f.ers[e + 1],
                slots: num as i32,
                first: first as u32,
                end: end as u32,
            });
        }
        self.nslot = num;
    }
    /// forget all but the first ones
    fn unpack_updates(&mut self, keep: usize) {
        if self.cols.len() <= keep {
            return;
        }
        self.cols.truncate(keep);
        let slots = self.cols.last().map_or(1, |c| c.slots as usize);
        for &p in &self.posOf[slots..self.nslot] {
            self.slotOf[p] = 0;
        }
        self.nslot = slots;
    }

    /// Apply the updates to a. The terms of a row are summed up from the first
    /// update to the last, from zero again after its own pivot, and subtracted at
    /// once. Terms that are zero can be left out: a sum starts at 0.0, so it is
    /// never -0.0, and adding a zero of either sign keeps its bits.
    #[allow(unsafe_code)]
    pub fn apply_updates(&mut self, f: &Factor, a: CutMut<Pos, f64>) {
        if self.cols.len() < f.er.len() {
            self.pack_updates(f);
        }
        #[cfg(target_arch = "x86_64")]
        if has_wide() {
            // SAFETY: the processor has AVX2
            return unsafe { self.apply_columns_wide(f, a) };
        }
        self.apply_columns(f, a)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn apply_columns_wide(&mut self, f: &Factor, a: CutMut<Pos, f64>) {
        self.apply_columns(f, a)
    }
    #[inline(always)]
    #[allow(unsafe_code)] // see sure.rs
    fn apply_columns(&mut self, f: &Factor, mut a: CutMut<Pos, f64>) {
        let num_lines = self.sums.len();
        // SAFETY: F and V for the updates and a. pack_updates() gives each position that they have a slot, below nslot,
        // and there is a sum for each slot below CAP, in whole lines
        let (mut a, mut s, so, joined, eta) = unsafe {
            (
                SureMut::<Pos, _>::new(a.raw_mut()), SureMut::<usize, _>::new(&mut self.sums),
                Sure::<Pos, _>::new(self.slotOf.raw()), Pairs::new(&f.eri, &f.erv), Pairs::new(&f.ei, &f.ev),
            )
        };
        for (e, c) in self.cols.iter().enumerate() {
            let (pos, slot) = (c.pos, c.slot as usize);
            let mut x = a[pos] - s[slot >> 3].0[slot & 7];
            for (i, v) in joined.part(c.from as usize..c.to as usize) {
                let t = so[i] as usize;
                x -= v * (a[i] - s[t >> 3].0[t & 7]);
            }
            x *= c.inv;
            a[pos] = x;
            s[slot >> 3].0[slot & 7] = 0.0;
            if x == 0.0 {
                continue;
            }
            if c.first < c.end {
                add_lines(s.part(0..num_lines), &self.col_val[c.first as usize..c.end as usize], x);
            } else {
                for (i, v) in eta.part(range(&f.es, e)) {
                    let t = so[i] as usize;
                    s[t >> 3].0[t & 7] += v * x;
                }
            }
        }
        // Slot 0 and the padding are zero already, unless this solve overflowed.
        // That must not spoil later ones
        let mut lines = s.part(0..num_lines).iter_mut();
        for (l, p) in self.posOf[..self.nslot].chunks(8).enumerate() {
            let line = lines.next().unwrap();
            for (k, (&p, &v)) in p.iter().zip(&line.0).enumerate() {
                if l + k > 0 {
                    a[p] -= v;
                }
            }
            *line = Line::default();
        }
        *lines.next().unwrap() = Line::default();
    }

    /// solve with the factor and the updates; right-hand side by position in v,
    /// result in place
    #[allow(unsafe_code)] // see sure.rs
    pub fn ftran(&mut self, f: &mut Factor, v: &mut NodeVec, dens: &mut f64) {
        let (k0, na, cap) = (f.k0, f.na, self.cap);
        let dense = self.use_stream(f, *dens);
        // A column of A meets few columns of L, however dense the result gets. So
        // L goes by nonzeros in a dense solve too if the right-hand side is
        // sparse. Only zeros are left out then, no tiny values: that has the
        // stream's bits
        let sparseL = !dense || 16 * v.nz < f.SL.len();
        let NodeVec { a, ix, .. } = v;
        let size = a.len();
        // SAFETY: V, and F for the positions in ix
        let (mut a, mut ix) = unsafe { (SureMut::<Pos, _>::new(a.raw_mut()), SureMut::<usize, _>::new(ix)) };
        let mut ns = 0;
        {
            let (b, sb) = (&mut self.B[..], &mut self.sbuf[..]);
            for &p in &*ix.part(0..v.nz) {
                if p.is_home(cap) {
                    sb[ns] = p;
                    ns += 1;
                } else if sparseL && p.at() < k0 {
                    setb(b, p.at());
                }
            }
        }
        let nw = (k0 >> 6) + 1;
        if sparseL {
            let drop = if dense { 0.0 } else { TINY };
            // SAFETY: B, F
            let (mut b, l) = unsafe { (SureMut::<usize, _>::new(&mut self.B), Pairs::new(&f.li, &f.lv)) };
            for wd in 0..nw {
                let mut done = 0u64;
                let mask = f.Lm[wd];
                loop {
                    let q = b[wd] & mask & !done;
                    if q == 0 {
                        break;
                    }
                    let s = q.trailing_zeros();
                    done |= (2u64 << s).wrapping_sub(1);
                    let t = Pos::new(wd * 64 + s as usize);
                    let xv = a[t];
                    if xv.abs() <= drop {
                        continue;
                    }
                    let entries = entries(&f.ls, t);
                    for (i, l) in l.part(entries) {
                        a[i] -= l * xv;
                        b.set(i.at());
                    }
                }
            }
        }
        let mut nk = 0;
        if !dense {
            // SAFETY: B, F
            let (mut b, u) = unsafe { (SureMut::<usize, _>::new(&mut self.B), Pairs::new(&f.ui, &f.uv)) };
            for wd in (0..nw).rev() {
                while b[wd] != 0 {
                    let s = 63 - b[wd].leading_zeros();
                    b[wd] &= !(1u64 << s);
                    let t = Pos::new(wd * 64 + s as usize);
                    let mut xv = a[t];
                    if xv.abs() <= TINY {
                        a[t] = 0.0;
                        continue;
                    }
                    xv *= f.uinv[t];
                    a[t] = xv;
                    ix[nk] = t;
                    nk += 1;
                    let entries = entries(&f.us, t);
                    for (i, u) in u.part(entries) {
                        a[i] -= u * xv;
                        b.set(i.at());
                    }
                }
            }
        } else {
            let mut end = k0; // the values from here to k0 are zero
            if sparseL {
                let b = &mut self.B[..];
                let mut wd = nw;
                while wd > 0 && b[wd - 1] == 0 {
                    wd -= 1;
                }
                end = if wd > 0 { 64 * wd - b[wd - 1].leading_zeros() as usize } else { 0 };
                b[..wd].fill(0);
            } else if !Self::by_pairs(&mut self.tmpi, cap, kFtranL, f, a.part(0..size)) {
                for e in &f.SL {
                    a[e.i] -= e.v * a[e.t];
                }
            }
            for u in f.SU[..f.us[Pos::new(end)] as usize].iter().rev() {
                a[u.i] -= u.v * a[u.t];
            }
            for (x, un) in a.part(0..end).iter_mut().zip(&f.uinv.raw()[..end]) {
                *x *= un;
            }
        }
        let ne = f.er.len();
        let denseUpdates =
            dense && ne > 0 && f.ei.len() as f64 > self.etaDense * na as f64 * ne as f64;
        if dense {
            HighsWorkClock::add(Cost::kNodeLpDenseEntry, (f.SL.len() + f.SU.len() + k0 + na) as i64);
        }
        HighsWorkClock::add(
            Cost::kNodeLpUpdateEntry,
            if denseUpdates { na as i64 * ne as i64 } else { f.ei.len() as i64 },
        );
        if denseUpdates {
            self.apply_updates(f, CutMut::of(a.part(0..size)));
        } else {
            let etype = &f.etype[..ne];
            let einv = &f.einv[..ne];
            let (er, es) = (&f.er[..ne], &f.es[..ne + 1]);
            // SAFETY: F
            let (eta, joined) = unsafe { (Pairs::new(&f.ei, &f.ev), Pairs::new(&f.eri, &f.erv)) };
            for e in 0..ne {
                let r = er[e];
                let mut xr = a[r];
                if etype[e] != 0 {
                    for (i, v) in joined.part(range(&f.ers, e)) {
                        xr -= v * a[i];
                    }
                    if xr.abs() <= TINY {
                        a[r] = 0.0;
                        continue;
                    }
                    if !dense {
                        ix[nk] = r;
                        nk += 1;
                    }
                } else if xr.abs() <= TINY {
                    continue;
                }
                xr *= einv[e];
                a[r] = xr;
                let entries = eta.part(range(es, e));
                if dense {
                    for (i, v) in entries {
                        a[i] -= v * xr;
                    }
                } else {
                    for (i, v) in entries {
                        let y = &mut a[i];
                        let mut t = *y;
                        ix[nk] = i;
                        nk += (t == 0.0) as usize;
                        t -= v * xr;
                        *y = if t == 0.0 { MARK } else { t };
                    }
                }
            }
        }
        let mut k2 = 0;
        if dense {
            k2 = list_nonzeros(a.part(0..na), ix.part(0..na));
        } else {
            for k in 0..nk {
                let p = ix[k];
                let y = &mut a[p];
                if y.abs() > TINY {
                    ix[k2] = p;
                    k2 += 1;
                } else {
                    *y = 0.0;
                }
            }
        }
        v.nk = k2;
        v.nz = k2;
        v.ascending = dense;
        self.nsl = ns;
        HighsWorkClock::add(Cost::kNodeLpSparseEntry, k2 as i64);
        *dens += 0.1 * (k2 as f64 / (na as f64 + 1.0) - *dens);
    }

    /// Subtracts the columns at the active positions of v, times their values, on
    /// the slack rows. Lists the rows in sbuf, first those that were loaded, then
    /// the others as they are first touched, and returns how many it has listed.
    ///
    /// If plain, an exact zero needs no MARK: the next term would round it away,
    /// because a term is above 1e-33. That term lists its row once more.
    pub fn slack_rows(&mut self, f: &Factor, v: &mut NodeVec, plain: bool) -> usize {
        if plain { self.slack_rows_as::<true>(f, v) } else { self.slack_rows_as::<false>(f, v) }
    }
    #[allow(unsafe_code)] // see sure.rs
    fn slack_rows_as<const PLAIN: bool>(&mut self, f: &Factor, v: &mut NodeVec) -> usize {
        let mut ns = self.nsl;
        // SAFETY: V, F
        let (mut a, mut sb, from, to, column) = unsafe {
            (
                SureMut::<Pos, _>::new(v.a.raw_mut()), SureMut::<usize, _>::new(&mut self.sbuf),
                Sure::<Pos, _>::new(f.ss.raw()), Sure::<Pos, _>::new(f.se.raw()), Pairs::new(&f.si, &f.sv),
            )
        };
        for &p in &v.ix[..v.nk] {
            let x = -a[p]; // t + s * -x has the bits of t - s * x
            let (fours, last) = column.fours(from[p] as usize..to[p] as usize);
            let mut add = |i: Pos, s: f64, to: &mut Pos| {
                let y = &mut a[i];
                let t = *y + s * x;
                *to = i;
                let first = y.to_bits() == 0; // no zero is negative here
                *y = if PLAIN || t != 0.0 { t } else { MARK };
                first as usize
            };
            // Four at a time: their places in the list are checked at once
            for (i, s) in fours {
                let sb: &mut [Pos; 4] = sb.part(ns..ns + 4).try_into().unwrap();
                let mut num = 0;
                for l in 0..4 {
                    num += add(i[l], s[l], &mut sb[num & 3]);
                }
                ns += num;
            }
            for (i, s) in last {
                ns += add(i, s, &mut sb[ns]);
            }
        }
        ns
    }
    /// Moves the values on the first num rows in sbuf from v.a to v.sl, without
    /// the tiny ones, and lists their rows in v.ix. A row that comes again is zero
    /// by then
    #[allow(unsafe_code)] // see sure.rs
    pub fn pack_slacks(&self, v: &mut NodeVec, num: usize) {
        let NodeVec { a, ix, sl, nz, nk, .. } = v;
        // SAFETY: V. No more rows than there are entries in sl have a value, and one place more is written
        let (mut a, mut ix, mut sl) = unsafe {
            (SureMut::<Pos, _>::new(a.raw_mut()), SureMut::<usize, _>::new(&mut ix[*nk..]), SureMut::<usize, _>::new(sl))
        };
        let mut end = 0;
        for &i in &self.sbuf[..num] {
            let t = std::mem::replace(&mut a[i], 0.0);
            ix[end] = i;
            sl[end] = t;
            end += not_tiny(t.to_bits()) as usize;
        }
        *nz = *nk + end;
    }

    /// The work of a btran whose updates leave nk positions. The search reads the
    /// clock, so InverseRows counts each row as if it were solved alone
    pub fn count_btran(&self, f: &Factor, nk: usize, dense: bool) {
        HighsWorkClock::add(Cost::kNodeLpUpdateEntry, nk as i64 * f.er.len() as i64);
        if dense {
            HighsWorkClock::add(Cost::kNodeLpDenseEntry, (f.SL.len() + f.SU.len() + f.k0) as i64);
        }
    }

    /// The sums of slack_rows(v) without the list of their rows, if plain. The
    /// caller knows the rows it reads and zeroes all slack rows in the end.
    ///
    /// stream: the columns as factored in one loop over their entries, with no
    /// branch per column. For a v from the dense loops of ftran, which list the
    /// positions in ascending order and leave exact zeros on the others. Rows that
    /// left the slack rows get sums too, which nobody reads.
    #[allow(unsafe_code)] // see sure.rs
    fn slack_sums(&mut self, f: &Factor, v: &mut NodeVec, stream: bool) {
        // SAFETY: F
        let entries = unsafe { Pairs::new(&f.si, &f.sv) };
        let column = |f: &Factor, a: &mut SureMut<Pos, f64>, p: Pos| {
            let x = -a[p]; // t + s * -x has the bits of t - s * x
            for (i, s) in entries.part(f.ss[p] as usize..f.se[p] as usize) {
                a[i] += s * x;
            }
        };
        // the columns at p..q-1
        fn run(f: &Factor, a: &mut SureMut<Pos, f64>, p: usize, q: usize) {
            if p == q {
                return;
            }
            let e = f.ss[Pos::new(p)] as usize..f.se[Pos::new(q - 1)] as usize;
            for ((&i, &s), &c) in f.si[e.clone()].iter().zip(&f.sv[e.clone()]).zip(&f.sc[e]) {
                a[i] -= s * a[c];
            }
        }
        // SAFETY: V
        let a = &mut unsafe { SureMut::<Pos, _>::new(v.a.raw_mut()) };
        if !stream {
            for &p in &v.ix[..v.nk] {
                column(f, a, p);
            }
            return;
        }
        // the positions with another column since the factorisation, in order
        let b = &mut self.B[..];
        for &r in &f.er {
            if r.at() < f.k0 {
                setb(b, r.at());
            }
        }
        let mut p = 0;
        for wd in 0..=f.k0 >> 6 {
            while b[wd] != 0 {
                let r = wd * 64 + b[wd].trailing_zeros() as usize;
                b[wd] &= b[wd] - 1;
                run(f, a, p, r);
                column(f, a, Pos::new(r));
                p = r + 1;
            }
        }
        run(f, a, p, f.k0);
        for p in Pos::range(f.k0..f.na) {
            column(f, a, p);
        }
    }
}

/// B' y = c for a cost of each active position, which y holds at first
#[allow(unsafe_code)] // see sure.rs
fn solve_duals(f: &Factor, mut y: CutMut<Pos, f64>) {
    // SAFETY: V, F
    let (mut y, eta, joined, l, u) = unsafe {
        (
            SureMut::<Pos, _>::new(y.raw_mut()), Pairs::new(&f.ei, &f.ev), Pairs::new(&f.eri, &f.erv),
            Pairs::new(&f.lri, &f.lrv), Pairs::new(&f.uri, &f.urv),
        )
    };
    for e in (0..f.er.len()).rev() {
        let r = f.er[e];
        let mut s = y[r];
        for (i, v) in eta.part(range(&f.es, e)) {
            s -= v * y[i];
        }
        s *= f.einv[e];
        y[r] = s;
        if f.etype[e] != 0 {
            for (i, v) in joined.part(range(&f.ers, e)) {
                y[i] -= v * s;
            }
        }
    }
    for t in Pos::first(f.k0) {
        let mut v = y[t];
        if v == 0.0 {
            continue;
        }
        v *= f.uinv[t];
        y[t] = v;
        for (i, u) in u.part(entries(&f.urs, t)) {
            y[i] -= u * v;
        }
    }
    for &t in f.lrows.iter().rev() {
        let v = y[t];
        if v != 0.0 {
            for (i, l) in l.part(entries(&f.lrs, t)) {
                y[i] -= l * v;
            }
        }
    }
}

/// What no solve changes of an LP that a kernel has loaded. Any number of
/// kernels can share it, also while one of them solves
#[derive(Clone, Default)]
pub struct LoadedLp {
    pub m: usize,
    pub n: usize,
    pub N: usize,
    pub CAP: usize,
    pub maxup: usize,
    pub offset: f64,
    pub plainSums: bool,
    // A x + s = 0
    pub cs: Table<Col, i32>,
    pub ci: Vec<Row>,
    pub cv: Vec<f64>,
    pub rs: Table<Row, i32>,
    pub scol: Table<Var, f64>,
    pub srow: Table<Row, f64>,
    pub wfl: Table<Var, f64>,
    pub pt: Table<Var, f64>,
    pub c0: Table<Var, f64>,
    // the bounds of the slacks
    pub slack_lo: Table<Row, f64>,
    pub slack_up: Table<Row, f64>,
    /// Names the LP and its scaling, over all kernels of the process
    pub loaded: i64,
}

impl LoadedLp {
    /// The factor from a basic variable of the scaled LP to that of the LP
    pub fn unscale(&self, v: Var) -> f64 {
        if v.is_slack(self.n) { 1.0 / self.srow[v.row(self.n)] } else { self.scol[v] }
    }
}

fn next_load() -> i64 {
    static LAST: AtomicI64 = AtomicI64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
}

/// a column before its bounds change
#[derive(Clone, Copy, Debug)]
pub struct Change {
    j: Col,
    mv: i8,
    x: f64,
    d: f64,
    l: f64,
    u: f64,
}

/// The rest of the state follows from this: the bounds from the changes since,
/// xb from x, and the slacks that are basic in place from the factor
#[derive(Clone, Default)]
pub struct Snap {
    pub serial: i64,
    pub ver: i32,
    pub nup: usize,
    pub na: usize,
    feasible: bool,
    copied: bool,
    z: f64,
    densA: f64,
    densT: f64,
    densB: f64,
    rng: u64,
    /// 1 if basic
    pub stat: Vec<u8>,
    pos: Table<Var, Pos>,
    bv: Table<Pos, Var>, // of the active positions
    mv: Table<Var, i8>,
    x: Table<Var, f64>,
    d: Table<Var, f64>,
    w: Vec<f64>, // of the active positions, then of the homes of all rows
    log: Vec<Change>, // until the next snapshot
}

impl Snap {
    fn bytes(&self) -> usize {
        self.stat.capacity()
            + self.mv.capacity()
            + (self.pos.capacity() + self.bv.capacity()) * kIntBytes
            + (self.x.capacity() + self.d.capacity() + self.w.capacity()) * 8
            + self.log.capacity() * size_of::<Change>()
    }
    fn copy_from(&mut self, s: &Snap) {
        self.serial = s.serial;
        self.ver = s.ver;
        self.nup = s.nup;
        self.na = s.na;
        self.feasible = s.feasible;
        self.copied = s.copied;
        self.z = s.z;
        self.densA = s.densA;
        self.densT = s.densT;
        self.densB = s.densB;
        self.rng = s.rng;
        self.stat.clone_from(&s.stat);
        self.pos.clone_from(&s.pos);
        self.bv.clone_from(&s.bv);
        self.mv.clone_from(&s.mv);
        self.x.clone_from(&s.x);
        self.d.clone_from(&s.d);
        self.w.clone_from(&s.w);
        self.log.clone_from(&s.log);
    }
}

/// `sizeof(Change)` in the C++, which counts in `held_bytes`
const kChangeBytes: usize = 40;

/// All that an LP starts from after restore(k, true), for other kernels
#[derive(Clone, Default)]
pub struct Start {
    pub factor: Factor,
    pub snap: Snap,
    pub lower: Table<Col, f64>,
    pub upper: Table<Col, f64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Cand {
    pub a: f64,
    pub dj: f64,
    pub range: f64,
    pub j: Var,
}

// ------------------------------------------------- weights from scratch
const kRun: usize = 16;
const kGroup: usize = 64;

/// The values of a pivot for the rows that are solved side by side
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Run([f64; kRun]);

/// an entry of a right-hand side
#[derive(Clone, Copy, Debug, Default)]
struct Rhs {
    v: f64,
    at: Pos,
}
/// v times the values from at on
#[derive(Clone, Copy, Debug, Default)]
struct Term {
    v: f64,
    at: u32,
}
/// a pivot in the pass through U or L
#[derive(Clone, Copy, Debug, Default)]
struct Stop {
    t: Pos,
    from: u32, // where its values are before the pass
    term: u32, // what is subtracted from them
    end: u32,
}
#[derive(Clone, Copy, Debug, Default)]
struct WeightRow {
    p: Pos, // and its right-hand side in rhs
    begin: u32,
    end: u32,
    place: [i32; 2], // of the first pivot in U and of the last one in L
}

#[derive(Clone, Default)]
struct Weights {
    todo: Vec<WeightRow>,
    todo2: Vec<WeightRow>,
    ones: Vec<WeightRow>,
    rhs: Vec<Rhs>,
    terms: Vec<Term>,
    stops: Vec<Stop>,
    last: Table<Pos, Pos>, // pivot that a pivot reaches in U
    placeU: Table<Pos, i32>,
    placeL: Table<Pos, i32>,
    slot: Table<Pos, u32>,
    fillU: Table<Pos, i32>,
    fillL: Table<Pos, i32>,
    batch: Vec<Run>,
}

/// Gives the pivots in B, and those that they reach up through U or down
/// through L, the slots from num on, and returns the end of the slots. The
/// terms of a pivot begin at base + begin, and the next one goes to fill. U
/// leaves its pivots in B for L, which clears them
#[allow(clippy::too_many_arguments, unsafe_code)] // see sure.rs
fn reach<const UP: bool>(
    b: &mut [u64],
    nw: usize,
    mut num: usize,
    start: Cut<Pos, i32>,
    index: &[Pos],
    value: &[f64],
    begin: Cut<Pos, i32>,
    mut fill: CutMut<Pos, i32>,
    base: usize,
    term: &mut [Term],
    mut slot: CutMut<Pos, u32>,
    stops: &mut [Stop],
) -> usize {
    // SAFETY: B, F for the lists of U or L. begin and fill are the starts of the other way through the same entries, so
    // that next is inside the terms of its pivot, and each pivot has one stop
    let (mut b, start, entry, begin, mut fill, mut term, mut slot, mut stops) = unsafe {
        (
            SureMut::<usize, _>::new(b), Sure::<Pos, _>::new(start.raw()), Pairs::new(index, value),
            Sure::<Pos, _>::new(begin.raw()), SureMut::<Pos, _>::new(fill.raw_mut()), SureMut::<usize, _>::new(term),
            SureMut::<Pos, _>::new(slot.raw_mut()), SureMut::<usize, _>::new(stops),
        )
    };
    for k in 0..nw {
        let wd = if UP { k } else { nw - 1 - k };
        let mut left = b[wd];
        while left != 0 {
            let s = if UP { left.trailing_zeros() } else { 63 - left.leading_zeros() };
            left ^= 1u64 << s;
            let t = Pos::new(wd * 64 + s as usize);
            let at = num as u32;
            if UP {
                slot[t] = at;
            }
            stops[num] = Stop {
                t,
                from: slot[t],
                term: (base + begin[t] as usize) as u32,
                end: (base + fill[t] as usize) as u32,
            };
            num += 1;
            fill[t] = begin[t];
            for (i, v) in entry.part(start[t] as usize..start[Pos::new(t.at() + 1)] as usize) {
                let bit = 1u64 << (i.at() & 63);
                left |= if i.at() >> 6 == wd { bit } else { 0 };
                b[i.at() >> 6] |= bit;
                let next = &mut fill[i];
                term[base + *next as usize] = Term { v, at };
                *next += 1;
            }
        }
        if !UP {
            b[wd] = 0;
        }
    }
    num
}

impl Weights {
    #[allow(unsafe_code)] // see sure.rs
    fn group(
        &mut self,
        first: usize,
        num: usize,
        f: &Factor,
        b: &mut [u64],
        cap: usize,
        w: &mut Table<Pos, f64>,
    ) {
        let r = &self.todo[first..first + num];
        for r in r {
            for e in &self.rhs[r.begin as usize..r.end as usize] {
                setb(b, e.at.at());
            }
        }
        let nw = (f.k0 >> 6) + 1;
        // slot 0 stays zero
        let nu = reach::<true>(
            b, nw, 1, f.urs.cut(), &f.uri, &f.urv, f.us.cut(), self.fillU.cut_mut(), 0,
            &mut self.terms, self.slot.cut_mut(), &mut self.stops,
        );
        let end = reach::<false>(
            b, nw, nu, f.lrs.cut(), &f.lri, &f.lrv, f.ls.cut(), self.fillL.cut_mut(),
            f.urs[Pos::new(f.k0)] as usize, &mut self.terms, self.slot.cut_mut(), &mut self.stops,
        );
        if self.batch.len() < end {
            self.batch.resize(end + end / 2, Run([0.0; kRun]));
        }
        let stops = &self.stops[..end];
        // SAFETY: reach() gave each pivot that a row or a term leads to a slot below end, and the terms of a stop lie
        // inside the lists of its pivot
        let (mut A, terms, slot, uinv) = unsafe {
            (
                SureMut::<usize, _>::new(&mut self.batch), Sure::<usize, _>::new(&self.terms),
                Sure::<Pos, _>::new(self.slot.raw()), Sure::<Pos, _>::new(f.uinv.raw()),
            )
        };
        for r in r.chunks(kRun) {
            for a in A.part(0..nu) {
                a.0 = [0.0; kRun];
            }
            for (l, r) in r.iter().enumerate() {
                for e in &self.rhs[r.begin as usize..r.end as usize] {
                    A[slot[e.at] as usize].0[l] = e.v;
                }
            }
            // The value at a stop, before the pivot
            let value = |A: Sure<usize, Run>, p: &Stop| {
                let mut x = A[p.from as usize].0;
                for e in terms.part(p.term as usize..p.end as usize) {
                    let y = &A[e.at as usize].0;
                    // written as a whole: entry by entry this stays scalar code
                    x = core::array::from_fn(|h| x[h] - y[h] * e.v);
                }
                x
            };
            for (s, p) in stops.iter().enumerate().take(nu).skip(1) {
                let inv = uinv[p.t];
                A[s].0 = value(A.read(), p).map(|x| x * inv);
            }
            let mut sum = [0.0; kRun];
            for (s, p) in stops.iter().enumerate().skip(nu) {
                let x = value(A.read(), p);
                A[s].0 = x;
                sum = core::array::from_fn(|h| sum[h] + x[h] * x[h]);
            }
            for (l, r) in r.iter().enumerate() {
                w[r.p] = sum[l] + if r.p.is_home(cap) { 1.0 } else { 0.0 };
            }
        }
        for s in &self.stops[1..nu] {
            self.slot[s.t] = 0;
        }
    }

    /// stable
    fn sort_todo(&mut self, by: usize, k0: usize, count: &mut [i32]) {
        let count = &mut count[..k0 + 1];
        count.fill(0);
        for r in &self.todo {
            count[r.place[by] as usize + 1] += 1;
        }
        for t in 0..k0 {
            count[t + 1] += count[t];
        }
        self.todo2.resize(self.todo.len(), WeightRow::default());
        for r in &self.todo {
            let c = &mut count[r.place[by] as usize];
            self.todo2[*c as usize] = *r;
            *c += 1;
        }
        std::mem::swap(&mut self.todo, &mut self.todo2);
    }
}

/// Numbers the pivots so that each is followed by those below it in a forest.
/// The parent of a pivot is a later one, or an earlier one, or -1
pub(crate) fn number(parent: &[i32], later: bool, size: &mut [i32], place: &mut [i32]) {
    let k0 = parent.len();
    size.fill(1);
    for s in 0..k0 {
        let t = if later { s } else { k0 - 1 - s };
        if parent[t] >= 0 {
            size[parent[t] as usize] += size[t];
        }
    }
    let mut roots = 0;
    for s in 0..k0 {
        let t = if later { k0 - 1 - s } else { s };
        let own = size[t];
        let next = if parent[t] >= 0 { &mut size[parent[t] as usize] } else { &mut roots };
        let at = *next;
        *next += own;
        place[t] = at;
        size[t] = at + 1; // from now on the next free place below t
    }
}

/// The matrix by row, with the active columns in front of each row
#[derive(Clone, Default)]
pub struct Rows {
    pub ri: Vec<Col>,
    pub rv: Vec<f64>,
    /// where the active entries of a row end
    pub ract: Table<Row, i32>,
    c2r: Vec<i32>,
    r2c: Vec<i32>,
}

impl Rows {
    /// the entries of row i that are not active: its basic and fixed columns
    #[inline(always)]
    pub fn passive(&self, lp: &LoadedLp, i: Row) -> std::ops::Range<usize> {
        self.ract[i] as usize..entries(&lp.rs, i).end
    }
    #[inline(always)]
    fn swap(&mut self, a: i32, b: i32) {
        if a == b {
            return;
        }
        let (a, b) = (a as usize, b as usize);
        self.ri.swap(a, b);
        self.rv.swap(a, b);
        self.r2c.swap(a, b);
        self.c2r[self.r2c[a] as usize] = a as i32;
        self.c2r[self.r2c[b] as usize] = b as i32;
    }
    /// Moves the entries of column j to the active ones of their rows, or from them
    #[allow(unsafe_code)] // see sure.rs
    pub(crate) fn shift<const IN: bool>(&mut self, lp: &LoadedLp, j: Col) {
        let Rows { ri, rv, ract, c2r, r2c } = self;
        // SAFETY: R. The place where the active entries of a row end is inside the row, since entry k is on the
        // other side: nbp tells that
        let (mut ri, mut rv, mut ract, mut c2r, mut r2c, ci) = unsafe {
            (
                SureMut::<usize, _>::new(ri), SureMut::<usize, _>::new(rv), SureMut::<Row, _>::new(ract.raw_mut()),
                SureMut::<usize, _>::new(c2r), SureMut::<usize, _>::new(r2c), Sure::<usize, _>::new(&lp.ci),
            )
        };
        for k in entries(&lp.cs, j) {
            let next = &mut ract[ci[k]];
            let to = if IN { *next } else { *next - 1 };
            *next = if IN { to + 1 } else { to };
            let at = c2r[k];
            if at == to {
                continue;
            }
            let (a, b) = (at as usize, to as usize);
            let (j, v) = (ri[a], rv[a]);
            (ri[a], rv[a]) = (ri[b], rv[b]);
            (ri[b], rv[b]) = (j, v);
            // entry k stood at a, and another one of the row at b
            let other = r2c[b];
            r2c[a] = other;
            r2c[b] = k as i32;
            c2r[other as usize] = at;
            c2r[k] = to;
        }
    }
    /// moves the entry at `at` of row i to the active ones, or from them
    #[inline(always)]
    fn enter(&mut self, at: i32, i: Row) {
        let to = self.ract[i];
        self.ract[i] = to + 1;
        self.swap(at, to);
    }
    #[inline(always)]
    fn leave(&mut self, at: i32, i: Row) {
        let to = self.ract[i] - 1;
        self.ract[i] = to;
        self.swap(at, to);
    }
}

/// Where `step` finds its numbers: at the places 0, 1, ..., or at those in a
/// list. The values are plain slices, since they lie by position or by place in
/// the list of the slack rows. `gate` gives zero where the column is zero, so that nothing changes
/// there, not even the sign of a zero
trait Places: Copy {
    fn index(self, k: usize) -> Pos;
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4];
    fn set(self, a: &mut SureMut<usize, f64>, k: usize, v: [f64; 4]);
    fn gate(v: f64, col: f64) -> f64;
}
#[derive(Clone, Copy)]
pub struct All;
#[derive(Clone, Copy)]
pub struct Listed<'a>(pub &'a [Pos]);
/// the same without tiny values
#[derive(Clone, Copy)]
pub struct NotTiny<'a>(pub &'a [Pos]);

impl Places for All {
    #[inline(always)]
    fn index(self, k: usize) -> Pos {
        Pos::new(k)
    }
    #[inline(always)]
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4] {
        a.part(k..k + 4).try_into().unwrap()
    }
    #[inline(always)]
    fn set(self, a: &mut SureMut<usize, f64>, k: usize, v: [f64; 4]) {
        a.part(k..k + 4).copy_from_slice(&v);
    }
    #[inline(always)]
    fn gate(v: f64, col: f64) -> f64 {
        f64::from_bits(v.to_bits() & if col != 0.0 { !0 } else { 0 })
    }
}
impl Places for Listed<'_> {
    #[inline(always)]
    fn index(self, k: usize) -> Pos {
        self.0[k]
    }
    #[inline(always)]
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4] {
        let ix: &[Pos; 4] = self.0[k..k + 4].try_into().unwrap();
        [a[ix[0].at()], a[ix[1].at()], a[ix[2].at()], a[ix[3].at()]]
    }
    #[inline(always)]
    fn set(self, a: &mut SureMut<usize, f64>, k: usize, v: [f64; 4]) {
        let ix: &[Pos; 4] = self.0[k..k + 4].try_into().unwrap();
        for l in 0..4 {
            a[ix[l].at()] = v[l];
        }
    }
    #[inline(always)]
    fn gate(v: f64, _: f64) -> f64 {
        v
    }
}

/// Reads the entries of tau, or those of the entering column
trait Reads: Copy {
    fn one(self, a: Sure<usize, f64>, k: usize) -> f64;
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4];
}
impl Reads for All {
    #[inline(always)]
    fn one(self, a: Sure<usize, f64>, k: usize) -> f64 {
        a[k]
    }
    #[inline(always)]
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4] {
        Places::four(self, a, k)
    }
}
impl Reads for Listed<'_> {
    #[inline(always)]
    fn one(self, a: Sure<usize, f64>, k: usize) -> f64 {
        a[self.0[k].at()]
    }
    #[inline(always)]
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4] {
        Places::four(self, a, k)
    }
}
impl Reads for NotTiny<'_> {
    #[inline(always)]
    fn one(self, a: Sure<usize, f64>, k: usize) -> f64 {
        let v = a[self.0[k].at()];
        if v.abs() > TINY { v } else { 0.0 }
    }
    #[inline(always)]
    fn four(self, a: Sure<usize, f64>, k: usize) -> [f64; 4] {
        Places::four(Listed(self.0), a, k)
            .map(|v| f64::from_bits(v.to_bits() & if v.abs() > TINY { !0 } else { 0 }))
    }
}

/// Values, bounds and weights of the basic variables, by position
#[derive(Clone, Default)]
pub struct Basics {
    pub xb: Table<Pos, f64>,
    pub lb: Table<Pos, f64>,
    pub ub: Table<Pos, f64>,
    pub w: Table<Pos, f64>,
    pub inf: Table<Pos, f64>,
    pub ptb: Table<Pos, f64>,
    pub least: Table<Pos, f64>, // of w
    /// the infeasible positions, and whether a position is listed
    pub il: Vec<Pos>,
    pub inl: Table<Pos, u8>,
    pub nil: usize,
}

impl Basics {
    /// Without a branch on what is infeasible, which can't be foreseen
    #[inline(always)]
    fn set_inf(&mut self, p: Pos) {
        let v = self.xb[p];
        let q = smax(self.lb[p] - v, v - self.ub[p]);
        let f = if q > self.ptb[p] { q * q } else { 0.0 };
        let out = (f > 0.0) as u8;
        self.inf[p] = f;
        self.il[self.nil] = p;
        self.nil += (out & (1 - self.inl[p])) as usize;
        self.inl[p] |= out;
    }
    /// the same for the positions below num, of which none is listed
    fn set_infs(&mut self, num: usize) {
        let (xb, lb, ub) = (&self.xb.raw()[..num], &self.lb.raw()[..num], &self.ub.raw()[..num]);
        let (ptb, inf) = (&self.ptb.raw()[..num], &mut self.inf.raw_mut()[..num]);
        let (inl, il) = (&mut self.inl.raw_mut()[..num], &mut self.il[self.nil..][..num]);
        let mut end = 0;
        for p in 0..num {
            let q = smax(lb[p] - xb[p], xb[p] - ub[p]);
            let f = if q > ptb[p] { q * q } else { 0.0 };
            inf[p] = f;
            il[end] = Pos::new(p);
            end += (f > 0.0) as usize;
            inl[p] = (f > 0.0) as u8;
        }
        self.nil += end;
    }
    fn clear_list(&mut self) {
        for &p in &self.il[..self.nil] {
            self.inl[p] = 0;
        }
        self.nil = 0;
    }

    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    pub fn choose_row(&mut self) -> Option<Pos> {
        let (mut bn, mut bd) = (0.0, 1.0);
        let mut br = None;
        let mut k = 0;
        // SAFETY: P. il lists a position once, and it has one place more than there are
        let (inf, w, mut inl, mut il) = unsafe {
            (
                Sure::<Pos, _>::new(self.inf.raw()), Sure::<Pos, _>::new(self.w.raw()),
                SureMut::<Pos, _>::new(self.inl.raw_mut()), SureMut::<usize, _>::new(&mut self.il),
            )
        };
        for t in 0..self.nil {
            let p = il[t];
            let v = inf[p];
            il[k] = p; // no branch on v: which rows leave looks random
            k += (v > 0.0) as usize;
            inl[p] = (v > 0.0) as u8;
            // A branch, for few rows are better than all before them. Blended, each comparison would wait for the last
            if v * bd > bn * w[p] {
                cold_path();
                bn = v;
                bd = w[p];
                br = Some(p);
            }
        }
        self.nil = k;
        br
    }

    /// Values, weights and infeasibilities at the positions at[0..num) after a
    /// step. The entries of the entering column are col, those of tau are t.
    ///
    /// The C++ takes four or two positions at a time, and one at the end if num
    /// is odd. That one is skipped where the column is zero. The others take in a
    /// tau that isn't finite even there, so these two loops differ like that
    ///
    /// # Safety
    /// The positions of `at` are those of the basis, and `of_col` and `of_tau` ask for places in `col` and `t`
    #[allow(private_bounds, clippy::too_many_arguments, unsafe_code)] // see sure.rs
    #[inline(never)]
    pub unsafe fn step<P: Places, C: Reads, T: Reads>(
        &mut self,
        num: usize,
        at: P,
        of_col: C,
        col: &[f64],
        of_tau: T,
        t: &[f64],
        thp: f64,
        nw: f64,
        kai: f64,
    ) {
        let Basics { xb, lb, ub, w, inf, ptb, least, il, inl, nil } = self;
        // SAFETY: P for the arrays by position, and V: the lists have positions, and col and t a value for each of them or
        // one for each place in the list. il lists a position once, and it has one place more than there are
        let (xb, w, inf, lb, ub, ptb, least, col, t, mut il, mut inl) = unsafe {
            (
                &mut SureMut::new(xb.raw_mut()), &mut SureMut::new(w.raw_mut()), &mut SureMut::new(inf.raw_mut()),
                Sure::new(lb.raw()), Sure::new(ub.raw()), Sure::new(ptb.raw()), Sure::new(least.raw()),
                Sure::new(col), Sure::new(t), SureMut::<usize, _>::new(il), SureMut::<Pos, _>::new(inl.raw_mut()),
            )
        };
        let mut end = *nil;
        let mut add = |p: Pos| {
            il[end] = p;
            end += (inl[p] == 0) as usize;
            inl[p] = 1;
        };
        let mut k = 0;
        while k + 4 <= num {
            let v = of_col.four(col, k);
            let tau = of_tau.four(t, k);
            let x0 = at.four(xb.read(), k);
            let w0 = at.four(w.read(), k);
            let min = at.four(least, k);
            let (l, u, tol) = (at.four(lb, k), at.four(ub, k), at.four(ptb, k));
            let mut x = [0.0; 4];
            let mut w1 = [0.0; 4];
            let mut f = [0.0; 4];
            let mut is = [0u64; 4];
            for h in 0..4 {
                x[h] = x0[h] - P::gate(thp * v[h], v[h]);
            }
            for h in 0..4 {
                let by = nw * v[h] + kai * tau[h];
                w1[h] = vmax(P::gate(min[h], v[h]), w0[h] + v[h] * by);
            }
            for h in 0..4 {
                let q = vmax(x[h] - u[h], l[h] - x[h]);
                is[h] = if q > tol[h] { !0 } else { 0 };
                f[h] = f64::from_bits((q * q).to_bits() & is[h]);
            }
            at.set(xb, k, x);
            at.set(w, k, w1);
            at.set(inf, k, f);
            if is[0] | is[1] | is[2] | is[3] != 0 {
                for h in 0..4 {
                    if is[h] != 0 {
                        add(at.index(k + h));
                    }
                }
            }
            k += 4;
        }
        while k < num {
            let place = at.index(k);
            let p = place.at();
            let v = of_col.one(col, k);
            if v == 0.0 && k + 1 == num && num % 2 == 1 {
                break;
            }
            let x = xb[p] - P::gate(thp * v, v);
            xb[p] = x;
            let by = nw * v + kai * of_tau.one(t, k);
            w[p] = vmax(P::gate(least[p], v), w[p] + v * by);
            let q = vmax(x - ub[p], lb[p] - x);
            let is = q > ptb[p];
            inf[p] = if is { q * q } else { 0.0 };
            if is {
                add(place);
            }
            k += 1;
        }
        *nil = end;
    }
}

pub struct HighsNodeLp {
    pub lp: Arc<LoadedLp>,
    pub m: usize,
    pub n: usize,
    pub N: usize,
    pub CAP: usize,
    /// a position that always holds zero
    pub Z: Pos,
    pub r: Rows,
    pub c: Table<Var, f64>,
    pub lo: Table<Var, f64>,
    pub up: Table<Var, f64>,
    pub x: Table<Var, f64>,
    pub d: Table<Var, f64>,
    /// the bounds without scaling
    pub ul: Table<Col, f64>,
    pub uu: Table<Col, f64>,
    pub mv: Table<Var, i8>,
    pub pos: Table<Var, Pos>,
    /// the active columns, and the place of each there or -1
    pub nbl: Vec<Col>,
    pub nbp: Table<Col, i32>,
    pub nnb: usize,
    pub offset: f64,
    pub cutoff: f64,
    pub z: f64,
    pub dtol: f64,
    pub perturbed: bool,
    pub shifted: f64,
    pub shiftTol: f64,
    pub outOfTime: Option<OutOfTime>,
    /// read at every pivot: a solve ends with kStopped, and restore() can follow
    pub stop: Option<Arc<AtomicBool>>,
    // basis by position
    pub bv: Table<Pos, Var>,
    /// HighsNodeLu fills this in. At all other times each row has a position
    pub rowpos: Table<Row, Place>,
    /// the basic columns and the rows without a basic slack, for HighsNodeLu
    basic: Vec<Col>,
    open: Vec<Row>,
    pub b: Basics,
    pub maxup: usize,
    lu: NodeLu,
    pub f: Factor,
    pub s: Solves,
    pub rho: NodeVec,
    pub aq: NodeVec,
    pub tau: NodeVec,
    pub bf: NodeVec,
    acc: Table<Col, f64>,
    tl: Vec<Col>,
    tv: Vec<f64>,
    pub tj: Vec<Var>,
    pub ta: Vec<f64>,
    pub nt: usize,
    pub cand: Vec<Cand>, // those that the step may pass, by group
    ca: Vec<f64>,        // all candidates, field by field
    cd: Vec<f64>,
    cj: Vec<Var>,
    at: Vec<i32>,
    pub grpv: Vec<i32>,
    pub fewTaken: bool,
    pub ox: Table<Var, f64>,
    pub od: Table<Var, f64>,
    tmpw: Table<Var, f64>,
    pub its: i64, // pivots, over all solves
    pub densA: f64,
    pub densT: f64,
    pub densB: f64,
    pub rng: u64,
    // Boxes, so that a snapshot moves from one list to the next as a pointer
    pub snaps: Vec<Box<Snap>>,
    freeSnaps: Vec<Box<Snap>>,
    store: Vec<(i32, Box<Factor>)>,
    pool: Vec<Box<Factor>>,
    pub ver: i32,
    vers: i32,
    /// The updates are numbered as they are made, over all factors. born has the
    /// last number given at each place. In a factor that came back from the store
    /// the update there can be older, but not younger
    pub born: Vec<i64>,
    pub births: i64,
    serials: i64,
    pub maxSnaps: usize,
    pub maxStoreBytes: usize,
    /// The snapshot for which sort_active() has put the lists in order, or 0, and
    /// every column that has moved since: where its entries stood in their rows,
    /// its place in nbl or -1 if it had none, and the column. Taking the moves
    /// back leaves the lists as sort_active() would, without going through the
    /// matrix
    pub sorted: i64,
    moved: Vec<i32>,
    chg: Vec<Col>,
    nl_: Vec<f64>,
    nu_: Vec<f64>,
    weights: Weights,
    /// of a cutoff or a ray: the position of the basic variable whose reduced cost
    /// isn't zero, if there is one
    pub cutRow: Option<Pos>,
    /// times ray: the multiplier of the infeasible basic variable is one, without
    /// scaling
    pub rayUnit: f64,
    /// weights w of the rows with w'Ax <= max w'r violated by every point in the
    /// bounds
    pub ray: Table<Row, f64>,
}

impl Default for HighsNodeLp {
    fn default() -> Self {
        HighsNodeLp {
            lp: Arc::default(),
            m: 0,
            n: 0,
            N: 0,
            CAP: 0,
            Z: Pos::default(),
            r: Rows::default(),
            c: Table::default(),
            lo: Table::default(),
            up: Table::default(),
            x: Table::default(),
            d: Table::default(),
            ul: Table::default(),
            uu: Table::default(),
            mv: Table::default(),
            pos: Table::default(),
            nbl: Vec::new(),
            nbp: Table::default(),
            nnb: 0,
            offset: 0.0,
            cutoff: INF,
            z: 0.0,
            dtol: 1e-7,
            perturbed: false,
            shifted: 0.0,
            shiftTol: 1e-9,
            outOfTime: None,
            stop: None,
            bv: Table::default(),
            rowpos: Table::default(),
            basic: Vec::new(),
            open: Vec::new(),
            b: Basics::default(),
            maxup: 64,
            lu: NodeLu::default(),
            f: Factor::default(),
            s: Solves::default(),
            rho: NodeVec::default(),
            aq: NodeVec::default(),
            tau: NodeVec::default(),
            bf: NodeVec::default(),
            acc: Table::default(),
            tl: Vec::new(),
            tv: Vec::new(),
            tj: Vec::new(),
            ta: Vec::new(),
            nt: 0,
            cand: Vec::new(),
            ca: Vec::new(),
            cd: Vec::new(),
            cj: Vec::new(),
            at: Vec::new(),
            grpv: Vec::new(),
            fewTaken: true,
            ox: Table::default(),
            od: Table::default(),
            tmpw: Table::default(),
            its: 0,
            densA: 0.1,
            densT: 0.1,
            densB: 0.1,
            rng: 88172645463325252,
            snaps: Vec::new(),
            freeSnaps: Vec::new(),
            store: Vec::new(),
            pool: Vec::new(),
            ver: 0,
            vers: 0,
            born: Vec::new(),
            births: 0,
            serials: 0,
            maxSnaps: 1000000,
            maxStoreBytes: usize::MAX,
            sorted: 0,
            moved: Vec::new(),
            chg: Vec::new(),
            nl_: Vec::new(),
            nu_: Vec::new(),
            weights: Weights::default(),
            cutRow: Some(Pos::new(0)),
            rayUnit: 1.0,
            ray: Table::default(),
        }
    }
}

/// Geometric scaling by powers of two, only when the entries are spread as
/// HiGHS's test has it. `cs`, `ci` and `val` are the matrix by column
fn new_scales(lp: &mut LoadedLp, val: &[f64]) {
    let LoadedLp { m, n, cs, ci, scol, srow, .. } = lp;
    let (m, n) = (*m, *n);
    assign_table(scol, n, 1.0);
    assign_table(srow, m, 1.0);
    let (mut mn, mut mx) = (INF, 0.0);
    for v in val {
        let v = v.abs();
        if v > 0.0 {
            mn = smin(mn, v);
            mx = smax(mx, v);
        }
    }
    if mn >= 0.2 && mx <= 5.0 {
        return;
    }
    // 1 / sqrt(smallest * largest), or one without a nonzero entry
    let product = |least: f64, most: f64| if most > 0.0 { least * most } else { 1.0 };
    let invert = |scale: &mut [f64]| scale.iter_mut().for_each(|s| *s = 1.0 / s.sqrt());
    let (mut lo1, mut hi1) = (vec![0.0; m], vec![0.0; m]);
    for _ in 0..4 {
        lo1.fill(INF);
        hi1.fill(0.0);
        for (column, &scale) in cs.raw().windows(2).zip(scol.raw()) {
            let column = column[0] as usize..column[1] as usize;
            for (&i, v) in ci[column.clone()].iter().zip(&val[column]) {
                let v = v.abs() * scale;
                lo1[i.at()] = smin(lo1[i.at()], v);
                hi1[i.at()] = smax(hi1[i.at()], v);
            }
        }
        for ((s, &lo), &hi) in srow.raw_mut().iter_mut().zip(&lo1).zip(&hi1) {
            *s = product(lo, hi);
        }
        invert(srow.raw_mut());
        for (column, s) in cs.raw().windows(2).zip(scol.raw_mut()) {
            let (mut a, mut b) = (INF, 0.0);
            let column = column[0] as usize..column[1] as usize;
            for (&i, v) in ci[column.clone()].iter().zip(&val[column]) {
                let v = v.abs() * srow[i];
                a = smin(a, v);
                b = smax(b, v);
            }
            *s = product(a, b);
        }
        invert(scol.raw_mut());
    }
    for s in srow.raw_mut() {
        *s = nearest_power(*s);
    }
    for j in Col::first(n) {
        let mut b = 0.0;
        let column = entries(cs, j);
        for (&i, v) in ci[column.clone()].iter().zip(&val[column]) {
            b = smax(b, v.abs() * srow[i]);
        }
        scol[j.var()] = if b > 0.0 { nearest_power(1.0 / b) } else { 1.0 };
    }
}

impl HighsNodeLp {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn rnd(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    fn late(&self) -> bool {
        self.outOfTime.as_ref().is_some_and(|late| late())
    }
    fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|stop| stop.load(Ordering::Relaxed))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(unsafe_code)] // see sure.rs
    pub fn load<I: Copy + Into<i64>>(
        &mut self,
        nc: usize,
        nr: usize,
        st: &[I],
        idx: &[I],
        val: &[f64],
        cost: &[f64],
        cl: &[f64],
        cu: &[f64],
        rl: &[f64],
        ru: &[f64],
        off: f64,
    ) {
        self.clear_e(0);
        // Another kernel can still read the last LP, but mostly none does
        if Arc::get_mut(&mut self.lp).is_none() {
            self.lp = Arc::default();
        }
        let lp = Arc::get_mut(&mut self.lp).unwrap();
        let (n, m) = (nc, nr);
        lp.n = n;
        lp.m = m;
        lp.N = n + m;
        lp.maxup = self.maxup;
        lp.CAP = m + self.maxup + 8;
        lp.offset = off;
        lp.cs.vec().clear();
        lp.cs.vec().extend(st[..n + 1].iter().map(|&k| k.into() as i32));
        let nz = lp.cs.raw()[n] as usize;
        let val = &val[..nz];
        lp.ci.clear();
        lp.ci.extend(idx[..nz].iter().map(|&i| Row::new(i.into() as usize)));
        new_scales(lp, val);
        // One pass counts the entries of the rows, the next one scales them and
        // puts them in place
        assign_table(&mut lp.rs, m + 1, 0);
        let rs = lp.rs.raw_mut();
        let mut least = INF;
        for (&i, v) in lp.ci.iter().zip(val) {
            rs[i.at() + 1] += 1;
            let v = v.abs();
            least = if v > 0.0 && v < least { v } else { least };
        }
        for i in 0..m {
            rs[i + 1] += rs[i];
        }
        lp.cv.resize(nz, 0.0);
        let r = &mut self.r;
        r.ri.resize(nz + 4, Col::default()); // price() reads up to three entries too many
        r.rv.resize(nz + 4, 0.0);
        r.c2r.resize(nz, 0);
        r.r2c.resize(nz, 0);
        r.ract.vec().clear(); // for now the next place in a row
        r.ract.vec().extend_from_slice(&lp.rs.raw()[..m]);
        assign_table(&mut lp.wfl, n + m, 1.0);
        {
            // SAFETY: the loop above has read a count for each row index, checked, so that they are below m, and next
            // goes through the places of its row, which end before nz
            let (mut next, srow, mut ri, mut rv, mut r2c) = unsafe {
                (
                    SureMut::<Row, _>::new(r.ract.raw_mut()), Sure::<Row, _>::new(lp.srow.raw()),
                    SureMut::<usize, _>::new(&mut r.ri), SureMut::<usize, _>::new(&mut r.rv),
                    SureMut::<usize, _>::new(&mut r.r2c),
                )
            };
            let columns = lp.cs.raw().windows(2).zip(lp.scol.raw()).zip(lp.wfl.raw_mut());
            for (j, ((column, &scale), wfl)) in columns.enumerate() {
                let column = column[0] as usize..column[1] as usize;
                let mut q = 0.0;
                let to = lp.cv[column.clone()].iter_mut().zip(&mut r.c2r[column.clone()]);
                for (((k, &i), &v), (cv, c2r)) in
                    column.clone().zip(&lp.ci[column.clone()]).zip(&val[column]).zip(to)
                {
                    let p = next[i] as usize;
                    next[i] += 1;
                    let v = v * (scale * srow[i]);
                    *cv = v;
                    ri[p] = Col::new(j);
                    rv[p] = v;
                    *c2r = p as i32;
                    r2c[p] = k as i32;
                    q += v * v;
                }
                if q > 0.0 {
                    *wfl = 1.0 / q;
                }
            }
        }
        r.ract.raw_mut().copy_from_slice(&lp.rs.raw()[..m]);
        // at most the smallest nonzero entry
        for scale in [lp.scol.raw(), lp.srow.raw()] {
            if let Some(&first) = scale.first() {
                least *= scale.iter().fold(first, |a, &b| smin(a, b));
            }
        }
        lp.plainSums = least > 1e-19;
        self.ul.vec().clear();
        self.ul.vec().extend_from_slice(&cl[..n]);
        self.uu.vec().clear();
        self.uu.vec().extend_from_slice(&cu[..n]);
        lp.c0.vec().clear();
        lp.c0.vec().extend(cost[..n].iter().zip(lp.scol.raw()).map(|(c, s)| c * s));
        lp.c0.vec().resize(n + m, 0.0);
        // Within the tolerance in the units of the LP and, as in HEkk, after
        // scaling. With the first alone, a basic variable of a column with large
        // entries could end further outside its bounds than HEkk leaves it
        lp.pt.vec().clear();
        self.lo.vec().clear();
        self.up.vec().clear();
        self.lo.vec().extend(cl[..n].iter().zip(lp.scol.raw()).map(|(lower, scale)| lower / scale));
        self.up.vec().extend(cu[..n].iter().zip(lp.scol.raw()).map(|(upper, scale)| upper / scale));
        lp.pt.vec().extend(lp.scol.raw().iter().map(|scale| 1e-6 * smin(1.0, 1.0 / scale)));
        lp.slack_lo.vec().clear();
        lp.slack_up.vec().clear();
        lp.slack_lo.vec().extend(ru[..m].iter().zip(lp.srow.raw()).map(|(upper, scale)| -upper * scale));
        lp.slack_up.vec().extend(rl[..m].iter().zip(lp.srow.raw()).map(|(lower, scale)| -lower * scale));
        lp.pt.vec().extend(lp.srow.raw().iter().map(|&scale| 1e-6 * smin(1.0, scale)));
        // from the slack to the activity: exact, since srow is a power of two
        lp.scol.vec().extend(lp.srow.raw().iter().map(|scale| -1.0 / scale));
        lp.loaded = next_load();
        self.lo.vec().extend_from_slice(lp.slack_lo.raw());
        self.up.vec().extend_from_slice(lp.slack_up.raw());
        self.make_room();
    }

    /// `copyLp`: loads the LP that another kernel has loaded (its `lp`), from what
    /// no solve changes there. It has no bounds of columns and no basis before
    /// adopt()
    pub fn copy_lp(&mut self, lp: &Arc<LoadedLp>) {
        self.clear_e(0);
        self.lp = lp.clone();
        self.maxup = lp.maxup;
        let nz = lp.ci.len();
        for (bound, of_slacks) in [(&mut self.lo, &lp.slack_lo), (&mut self.up, &lp.slack_up)] {
            assign_table(bound, lp.n, 0.0);
            bound.vec().extend_from_slice(of_slacks.raw());
        }
        // sort_active() fills these
        self.r.ri.resize(nz + 4, Col::default());
        self.r.rv.resize(nz + 4, 0.0);
        self.r.c2r.resize(nz, 0);
        self.r.r2c.resize(nz, 0);
        self.r.ract.vec().resize(lp.m, 0);
        self.make_room();
        for i in Row::first(self.m) {
            let (p, v) = (i.home(self.CAP), i.slack(self.n));
            self.bv[p] = v;
            self.b.lb[p] = self.lo[v];
            self.b.ub[p] = self.up[v];
            self.b.ptb[p] = lp.pt[v];
            self.b.least[p] = lp.wfl[v];
        }
    }
    /// The name of the LP that is loaded, over all kernels of the process
    pub fn loaded(&self) -> i64 {
        self.lp.loaded
    }

    /// The work space of an LP, all of it empty
    fn make_room(&mut self) {
        let lp = &self.lp;
        let (m, n, N, cap) = (lp.m, lp.n, lp.N, lp.CAP);
        self.m = m;
        self.n = n;
        self.N = N;
        self.CAP = cap;
        self.Z = Pos::new(cap - 1);
        self.offset = lp.offset;
        self.c.clone_from(&lp.c0);
        let nz = lp.ci.len();
        self.sorted = 0;
        assign_table(&mut self.x, N, 0.0);
        assign_table(&mut self.d, N, 0.0);
        assign_table(&mut self.mv, N, 0);
        assign_table(&mut self.pos, N, self.Z);
        assign(&mut self.nbl, n, Col::default());
        assign_table(&mut self.nbp, n, -1);
        self.nnb = 0;
        let sz = cap + m;
        assign_table(&mut self.bv, sz, Var::default());
        assign_table(&mut self.rowpos, m, Place::default());
        let b = &mut self.b;
        assign_table(&mut b.xb, sz, 0.0);
        assign_table(&mut b.lb, sz, 0.0);
        assign_table(&mut b.ub, sz, 0.0);
        assign_table(&mut b.w, sz, 1.0);
        assign_table(&mut b.inf, sz, 0.0);
        assign_table(&mut b.ptb, sz, 1e-6);
        assign_table(&mut b.least, sz, 1.0);
        assign_table(&mut b.inl, sz, 0);
        assign(&mut b.il, sz + 1, Pos::default());
        b.nil = 0;
        self.f.k0 = 0;
        self.f.na = 0;
        assign(&mut self.f.Lm, cap / 64 + 2, 0);
        assign(&mut self.f.Rm, cap / 64 + 2, 0);
        assign_table(&mut self.f.ss, cap, 0);
        assign_table(&mut self.f.se, cap, 0);
        self.f.er.clear();
        assign(&mut self.f.es, 1, 0);
        self.f.ei.clear();
        self.rho.init(sz);
        self.aq.init(sz);
        self.tau.init(sz);
        self.bf.init(sz);
        assign(&mut self.aq.sl, m + 1, 0.0);
        assign(&mut self.bf.sl, m + 1, 0.0);
        let s = &mut self.s;
        s.cap = cap;
        assign(&mut s.B, cap / 64 + 2, 0);
        assign(&mut s.B2, cap / 64 + 2, 0);
        // slack_rows lists at most each row that was loaded and each entry
        s.sbuf.resize((2 * sz + 2).max(m + nz + 1), Pos::default());
        assign(&mut s.tmpi, 4 * sz + 8, 0);
        s.cols.clear();
        s.nslot = 1;
        assign_table(&mut s.slotOf, cap, 0);
        assign(&mut s.posOf, cap, Pos::default());
        assign(&mut s.sums, cap / 8 + 2, Line::default());
        let stride = self.maxup.div_ceil(8);
        if stride != s.stride {
            s.E.clear();
        }
        s.stride = stride;
        assign(&mut s.g, stride, Line::default());
        assign_table(&mut self.acc, n + 1, 0.0);
        self.tl.resize(nz + 4, Col::default());
        self.tv.resize(nz + 4, 0.0);
        assign(&mut self.tj, N + 1, Var::default());
        assign(&mut self.ta, N + 1, 0.0);
        self.cand.resize(N + 1, Cand::default());
        self.ca.resize(N + 1, 0.0);
        self.cd.resize(N + 1, 0.0);
        self.cj.resize(N + 1, Var::default());
        self.at.resize(N + 1, 0);
        self.grpv.resize(N + 2, 0);
        assign_table(&mut self.ox, N, 0.0);
        assign_table(&mut self.od, N, 0.0);
        assign_table(&mut self.tmpw, N, 1.0);
        self.lu.setup(m);
        self.perturbed = false;
        self.drop_snaps(0);
        self.ver = 0;
        self.born.resize(self.maxup + 8, 0);
        self.name_slack_rows();
    }
    /// The rows of the slacks that are basic in place. A factor from the pool can
    /// be of another LP
    fn name_slack_rows(&mut self) {
        self.f.rowOf.vec().resize(self.CAP + self.m, Row::default());
        for i in Row::first(self.m) {
            self.f.rowOf[i.home(self.CAP)] = i;
        }
    }

    // ------------------------------------------------ active columns in front of
    // each row
    fn activate(&mut self, j: Col) {
        if self.nbp[j] >= 0 {
            return;
        }
        if self.sorted != 0 {
            self.note(j, -1);
        }
        self.nbp[j] = self.nnb as i32;
        self.nbl[self.nnb] = j;
        self.nnb += 1;
        self.r.shift::<true>(&self.lp, j);
    }
    fn deactivate(&mut self, j: Col) {
        let q = self.nbp[j];
        if q < 0 {
            return;
        }
        if self.sorted != 0 {
            self.note(j, q);
        }
        self.nnb -= 1;
        let last = self.nbl[self.nnb];
        self.nbl[q as usize] = last;
        self.nbp[last] = q;
        self.nbp[j] = -1;
        self.r.shift::<false>(&self.lp, j);
    }
    #[inline]
    fn set_active(&mut self, v: Var) {
        if let Some(j) = v.col(self.n) {
            if self.pos[v] == self.Z && self.mv[v] != 0 {
                self.activate(j);
            } else {
                self.deactivate(j);
            }
        }
    }
    fn note(&mut self, j: Col, q: i32) {
        if self.moved.len() > self.r.c2r.len() {
            self.sorted = 0; // sorting again is no dearer
            return;
        }
        self.moved.extend_from_slice(&self.r.c2r[entries(&self.lp.cs, j)]);
        self.moved.push(q);
        self.moved.push(j.at() as i32);
    }
    fn move_back(&mut self) {
        let mut end = self.moved.len();
        while end > 0 {
            let (j, q) = (Col::new(self.moved[end - 1] as usize), self.moved[end - 2]);
            let rows = &self.lp.ci[entries(&self.lp.cs, j)];
            end -= 2 + rows.len();
            let from = &self.moved[end..end + rows.len()];
            if q < 0 {
                for (&at, &i) in from.iter().zip(rows) {
                    self.r.leave(at, i);
                }
                self.nnb -= 1;
                self.nbp[j] = -1;
            } else {
                for (&at, &i) in from.iter().zip(rows) {
                    self.r.enter(at, i);
                }
                // another column stands at q, if j wasn't last
                let last = self.nnb;
                self.nnb += 1;
                if q as usize != last {
                    let other = self.nbl[q as usize];
                    self.nbl[last] = other;
                    self.nbp[other] = last as i32;
                }
                self.nbl[q as usize] = j;
                self.nbp[j] = q;
            }
        }
        self.moved.clear();
    }
    /// Leaves the active columns, and both parts of each row, in the order of the
    /// columns, wherever set_active() has moved them
    fn sort_active(&mut self) {
        let (m, n, none) = (self.m, self.n, self.Z);
        let lp = &*self.lp;
        // next place of each row
        let (front, back) = self.s.tmpi.split_at_mut(m);
        let mut front = CutMut::<Row, i32>::of(front);
        let mut back = CutMut::<Row, i32>::of(back);
        front.raw_mut().fill(0);
        self.nnb = 0;
        for j in Col::first(n) {
            let active = self.pos[j.var()] == none && self.mv[j.var()] != 0;
            self.nbp[j] = if active { self.nnb as i32 } else { -1 };
            if !active {
                continue;
            }
            self.nbl[self.nnb] = j;
            self.nnb += 1;
            for &i in &lp.ci[entries(&lp.cs, j)] {
                front[i] += 1;
            }
        }
        for i in Row::first(m) {
            back[i] = lp.rs[i] + front[i];
            self.r.ract[i] = back[i];
            front[i] = lp.rs[i];
        }
        for j in Col::first(n) {
            let next = if self.nbp[j] >= 0 { &mut front } else { &mut back };
            for k in entries(&lp.cs, j) {
                let q = &mut next[lp.ci[k]];
                self.r.ri[*q as usize] = j;
                self.r.rv[*q as usize] = lp.cv[k];
                self.r.c2r[k] = *q;
                self.r.r2c[*q as usize] = k as i32;
                *q += 1;
            }
        }
    }

    // ---------------------------------------------------------------- factor
    /// The columns in `basic` are basic, in this order, on the rows in `open`, which
    /// are as many and have OPEN in rowpos. The slacks of all other rows are basic
    /// and in place
    #[allow(unsafe_code)] // see sure.rs
    fn refactor(&mut self) -> bool {
        let k = self.basic.len();
        self.clear_e(0);
        if self.snaps.last().is_some_and(|s| s.ver == self.ver) {
            let mut other = self.pool.pop().unwrap_or_default();
            std::mem::swap(&mut self.f, &mut other);
            self.store.push((self.ver, other));
            self.name_slack_rows();
        }
        self.f.er.clear(); // E is empty, which load() has to see if this fails
        self.vers += 1;
        self.ver = self.vers;
        HighsWorkClock::add(Cost::kNodeLpFactorRow, self.m as i64);
        let cap = self.CAP;
        let lp = &*self.lp;
        let f = &mut self.f;
        f.us.vec().resize(k + 1, 0);
        f.ls.vec().resize(k + 1, 0);
        f.uinv.vec().resize(k, 0.0);
        f.ss.vec().resize(cap, 0);
        f.se.vec().resize(cap, 0);
        let room = lp.ci.len() + 1024;
        if f.si.len() < room {
            f.si.resize(room, Pos::default());
            f.sv.resize(room, 0.0);
        }
        let mut rc = CutMut::<Pos, i32>::of(&mut self.s.tmpi);
        if !self.lu.build(
            lp.cs.cut(), &lp.ci, &lp.cv, k, &mut self.basic, &self.open, self.rowpos.cut_mut(),
            cap, &mut f.si, &mut f.sv,
            &mut Pivots {
                row: f.rowOf.cut_mut(),
                col: self.bv.cut_mut(),
                inverse: f.uinv.cut_mut(),
                l_start: f.ls.cut_mut(),
                u_start: f.us.cut_mut(),
                s_start: f.ss.cut_mut(),
                s_end: f.se.cut_mut(),
            },
            &mut f.li,
            rc.cut_mut(),
        ) {
            return false;
        }
        self.b.clear_list();
        f.na = k;
        f.k0 = k;
        f.stop_ = self.lu.num_s;
        for pass in &mut f.passes {
            pass.uses = 0;
        }
        // L by row and as a stream; rc has the entries in each row
        let nl = self.lu.num_l;
        f.lv.clear();
        f.lv.extend_from_slice(&self.lu.lv[..nl]);
        f.lrs.vec().resize(k + 1, 0);
        f.lri.resize(nl, Pos::default());
        f.lrv.resize(nl, 0.0);
        f.SL.resize(nl, Ent::default());
        f.lrows.clear();
        assign(&mut f.Lm, cap / 64 + 2, 0);
        assign(&mut f.Rm, cap / 64 + 2, 0);
        let mut sum = 0;
        for p in Pos::first(k) {
            let num = rc[p];
            f.lrs[p] = sum;
            rc[p] = sum;
            sum += num;
            if num > 0 {
                setb(&mut f.Rm, p.at());
                f.lrows.push(p);
            }
        }
        f.lrs[Pos::new(k)] = sum;
        // SAFETY: the counts of the rows of L add up to nl, and next goes through the places of its row
        let (mut lri, mut lrv, mut next) = unsafe {
            (
                SureMut::<usize, _>::new(&mut f.lri), SureMut::<usize, _>::new(&mut f.lrv),
                SureMut::<Pos, _>::new(rc.raw_mut()),
            )
        };
        for t in Pos::first(k) {
            let entries = entries(&f.ls, t);
            if entries.is_empty() {
                continue;
            }
            setb(&mut f.Lm, t.at());
            let column = f.li[entries.clone()].iter().zip(&f.lv[entries.clone()]);
            for ((&p, &v), to) in column.zip(&mut f.SL[entries]) {
                let next = &mut next[p];
                let q = *next as usize;
                *next += 1;
                lri[q] = t;
                lrv[q] = v;
                *to = Ent { i: p, t, v };
            }
        }
        // the same for U
        let nu = self.lu.num_u;
        f.ui.clear();
        f.ui.extend_from_slice(&self.lu.ui[..nu]);
        f.uv.clear();
        f.uv.extend_from_slice(&self.lu.uv[..nu]);
        f.urs.vec().resize(k + 1, 0);
        f.uri.resize(nu, Pos::default());
        f.urv.resize(nu, 0.0);
        f.SU.resize(nu, Ent::default());
        rc.raw_mut()[..k].fill(0);
        for &p in &f.ui {
            rc[p] += 1;
        }
        sum = 0;
        for p in Pos::first(k) {
            let num = rc[p];
            f.urs[p] = sum;
            rc[p] = sum;
            sum += num;
        }
        f.urs[Pos::new(k)] = sum;
        // SAFETY: as for L
        let (mut uri, mut urv, mut next) = unsafe {
            (
                SureMut::<usize, _>::new(&mut f.uri), SureMut::<usize, _>::new(&mut f.urv),
                SureMut::<Pos, _>::new(rc.raw_mut()),
            )
        };
        for t in Pos::first(k) {
            let inv = f.uinv[t];
            let entries = entries(&f.us, t);
            let column = f.ui[entries.clone()].iter().zip(&f.uv[entries.clone()]);
            for ((&p, &v), to) in column.zip(&mut f.SU[entries]) {
                let next = &mut next[p];
                let q = *next as usize;
                *next += 1;
                uri[q] = t;
                urv[q] = v;
                *to = Ent { i: p, t, v: v * inv };
            }
        }
        self.s.grow_e(k + self.maxup + 2);
        f.clear_updates();
        // three more than are used: that is the size that Factor::held counts
        f.sc.resize(f.stop_ + 3, Pos::default());
        // four at a time: what is too much belongs to the columns that follow
        let sc = &mut f.sc[..];
        for (p, (&begin, &end)) in Pos::first(k).zip(f.ss.raw().iter().zip(f.se.raw())) {
            for e in (begin as usize..end as usize).step_by(4) {
                sc[e..e + 4].fill(p);
            }
        }
        for p in Pos::first(k) {
            self.place(p, self.bv[p]);
        }
        true
    }
    #[inline]
    fn place(&mut self, p: Pos, v: Var) {
        self.bv[p] = v;
        self.pos[v] = p;
        self.b.lb[p] = self.lo[v];
        self.b.ub[p] = self.up[v];
        self.b.ptb[p] = self.lp.pt[v];
        self.b.least[p] = self.lp.wfl[v];
    }
    /// factor of the basis in force. Slacks that are basic in active positions
    /// take their rows back; the other slack rows stay as they are
    fn refactor_basis(&mut self) -> bool {
        if self.late() {
            return false;
        }
        self.keep();
        let (cap, n, na) = (self.CAP, self.n, self.f.na);
        self.basic.clear();
        self.open.clear();
        for p in Pos::first(na) {
            let v = self.bv[p];
            let w = self.b.w[p];
            self.tmpw[v] = w;
            if let Some(j) = v.col(n) {
                self.basic.push(j);
                continue;
            }
            let i = v.row(n);
            let home = i.home(cap);
            self.rowpos[i] = home.place();
            self.place(home, v);
            self.b.w[home] = w;
        }
        for p in Pos::first(na) {
            let i = self.f.rowOf[p];
            if self.rowpos[i].is_home(cap) {
                continue;
            }
            self.rowpos[i] = Place::OPEN;
            self.open.push(i);
        }
        if self.basic.len() != self.open.len() || !self.refactor() {
            return false;
        }
        for p in Pos::first(self.f.na) {
            self.b.w[p] = self.tmpw[self.bv[p]];
        }
        true
    }
    pub fn refactor_now(&mut self) -> bool {
        if !self.refactor_basis() {
            return false;
        }
        self.compute_duals(false);
        let mut list = std::mem::take(&mut self.tj);
        let num = self.list_misplaced(&mut list);
        for &j in &list[..num] {
            self.x[j] = self.side(j);
            self.set_active(j);
        }
        self.tj = list;
        self.compute_primal();
        true
    }
    /// keeps the sides, whatever the signs of the duals
    fn refactor_now2(&mut self) -> bool {
        if !self.refactor_basis() {
            return false;
        }
        self.compute_duals(false);
        self.compute_primal();
        true
    }
    /// Lists the nonbasic variables that side() would move, and the free ones, and
    /// returns how many. mv has the side of each variable and is zero for a fixed
    /// one, so a variable stays unless its dual value got the wrong sign, or
    /// primal() has moved it to a bound at infinity. That is rare but can't be
    /// foreseen for the others, hence no branch
    pub fn list_misplaced(&self, list: &mut [Var]) -> usize {
        const DIR: [f64; 4] = [-1.0, 0.0, 1.0, 0.0];
        let (end, none, dtol) = (self.N, self.Z, self.dtol);
        let (dual, value) = (&self.d.raw()[..end], &self.x.raw()[..end]);
        let (l, u) = (&self.lo.raw()[..end], &self.up.raw()[..end]);
        let (mv, at) = (&self.mv.raw()[..end], &self.pos.raw()[..end]);
        let mut num = 0;
        for j in 0..end {
            let mj = mv[j];
            // the bits, since a zero can have another sign
            let bound = if mj < 0 { u[j] } else { l[j] };
            list[num] = Var::new(j);
            num += ((at[j] == none)
                & ((value[j].to_bits() != bound.to_bits())
                    | (value[j].abs() == INF)
                    | (dual[j] * DIR[(mj + 1) as usize & 3] < -dtol))) as usize;
        }
        num
    }

    // ---------------------------------------------------------------- snapshots
    /// After the factor in force has been replaced: its rows, and the first num of
    /// its updates by row
    fn place_factor(&mut self, num: usize) {
        for i in Row::first(self.m) {
            self.rowpos[i] = i.home(self.CAP).place();
        }
        let f = &self.f;
        for p in Pos::first(f.na) {
            self.rowpos[f.rowOf[p]] = p.place();
        }
        self.s.grow_e(f.k0 + self.maxup + 2);
        for e in 0..num {
            let entries = range(&f.es, e);
            for (&p, &v) in f.ei[entries.clone()].iter().zip(&f.ev[entries]) {
                *self.s.e_value(p, e) = v;
            }
        }
    }
    pub fn freeze(&self, start: &mut Start) {
        start.factor.copy_parts(&self.f);
        start.factor.si.clear();
        start.factor.si.extend_from_slice(&self.f.si[..self.f.stop_]);
        start.factor.sv.clear();
        start.factor.sv.extend_from_slice(&self.f.sv[..self.f.stop_]);
        start.factor.rowOf.clone_from(&self.f.rowOf);
        start.snap.copy_from(self.snaps.last().unwrap());
        start.lower.clone_from(&self.ul);
        start.upper.clone_from(&self.uu);
    }
    /// For a kernel that has copied the LP: from here on restore(0, true) leads to
    /// the start, with the same bits
    pub fn adopt(&mut self, start: &Start) {
        self.drop_snaps(0);
        let mut snap = self.freeSnaps.pop().unwrap_or_default();
        snap.copy_from(&start.snap);
        self.snaps.push(snap);
        self.ver = start.snap.ver;
        self.vers = start.snap.ver;
        self.clear_e(0);
        let f = &mut self.f;
        f.copy_parts(&start.factor);
        let num = start.factor.si.len();
        let room = (self.lp.ci.len() + 1024).max(num).max(f.si.len());
        f.si.resize(room, Pos::default());
        f.sv.resize(room, 0.0);
        f.si[..num].copy_from_slice(&start.factor.si);
        f.sv[..num].copy_from_slice(&start.factor.sv);
        f.rowOf.clone_from(&start.factor.rowOf);
        for pass in &mut f.passes {
            pass.uses = 0;
        }
        self.place_factor(self.f.nup);
        self.ul.clone_from(&start.lower);
        self.uu.clone_from(&start.upper);
        for j in Col::first(self.n) {
            let v = j.var();
            self.lo[v] = self.ul[j] / self.lp.scol[v];
            self.up[v] = self.uu[j] / self.lp.scol[v];
        }
        self.sorted = 0;
    }
    pub fn clear_e(&mut self, from: usize) {
        self.s.unpack_updates(from);
        if self.s.E.is_empty() {
            return;
        }
        for e in from..self.f.er.len() {
            for &p in &self.f.ei[range(&self.f.es, e)] {
                *self.s.e_value(p, e) = 0.0;
            }
        }
    }
    /// Statuses as HighsBasisStatus. A nonbasic variable that is fixed has mv = 0,
    /// and the slack of a row is minus its activity
    pub fn status(&self, st: &mut [u8]) {
        let none = self.Z;
        let up = |j: Var| if j.is_slack(self.n) { 1 } else { -1 };
        for (j, st) in Var::first(self.N).zip(&mut st[..self.N]) {
            let move_ = self.mv[j];
            *st = if self.pos[j] != none {
                1
            } else if move_ == 2 {
                3
            } else if move_ == up(j) {
                2
            } else {
                0
            };
        }
    }
    /// `drop`: keep k snapshots
    fn drop_snaps(&mut self, k: usize) {
        while self.snaps.len() > k {
            self.freeSnaps.extend(self.snaps.pop());
        }
        let ver = self.snaps.last().map(|s| s.ver);
        while self.store.last().is_some_and(|f| ver.is_none_or(|ver| f.0 > ver)) {
            let (_, factor) = self.store.pop().unwrap();
            if self.pool.len() < 4 {
                self.pool.push(factor);
            }
        }
    }
    fn store_bytes(&self) -> usize {
        self.store.iter().map(|f| f.1.bytes()).sum::<usize>()
            + self.snaps.iter().chain(&self.freeSnaps).map(|s| s.bytes()).sum::<usize>()
            + self.pool.iter().map(|f| f.bytes()).sum::<usize>()
    }
    /// Of the snapshots and their factors, without the room that is left in them.
    /// That depends on what was solved here, and trials of strong branching can be
    /// solved by other kernels
    fn held_bytes(&self) -> usize {
        self.store.iter().map(|f| f.1.held()).sum::<usize>()
            + self
                .snaps
                .iter()
                .map(|s| {
                    self.N * (2 + kIntBytes + 2 * 8)
                        + self.m * 8
                        + s.na * (kIntBytes + 8)
                        + s.log.len() * kChangeBytes
                })
                .sum::<usize>()
    }
    pub fn snapshot(&mut self, stat: &[u8]) {
        // The oldest goes when there are too many, or when they and their factors
        // take too much and nothing kept for reuse is left to free. A factor goes
        // with its last snapshot; the newest one stays
        if self.maxStoreBytes != usize::MAX {
            while (!self.pool.is_empty() || self.freeSnaps.len() > 1)
                && self.store_bytes() > self.maxStoreBytes
            {
                if self.pool.pop().is_none() {
                    self.freeSnaps.pop();
                }
            }
        }
        while self.snaps.len() >= self.maxSnaps
            || (self.snaps.len() > 1 && self.held_bytes() > self.maxStoreBytes)
        {
            let oldest = self.snaps.remove(0);
            if self.freeSnaps.is_empty() {
                self.freeSnaps.push(oldest);
            }
            while let (Some(f), Some(s)) = (self.store.first(), self.snaps.first()) {
                if f.0 >= s.ver {
                    break;
                }
                self.store.remove(0);
            }
        }
        let mut s = self.freeSnaps.pop().unwrap_or_default();
        self.serials += 1;
        s.serial = self.serials;
        s.ver = self.ver;
        s.nup = self.f.nup;
        s.na = self.f.na;
        s.z = self.z;
        s.densA = self.densA;
        s.densT = self.densT;
        s.densB = self.densB;
        s.rng = self.rng;
        s.feasible = self.b.nil == 0;
        s.copied = false;
        s.stat.clear();
        s.stat.extend_from_slice(&stat[..self.N]);
        s.log.clear();
        for p in Pos::first(self.f.na) {
            self.x[self.bv[p]] = self.b.xb[p];
        }
        for i in Row::first(self.m) {
            if self.rowpos[i].is_home(self.CAP) {
                self.x[i.slack(self.n)] = self.b.xb[i.home(self.CAP)];
            }
        }
        self.snaps.push(s);
    }
    /// A new snapshot is only a mark. The state is copied when it is about to
    /// change: whatever changes the basis, duals or weights calls this first. New
    /// bounds alone do not, since the log has all that hot() changes. About half
    /// of the marks never need a copy: the search goes back further, or the next
    /// LP ends at the same basis, and then find() returns the later snapshot
    pub fn keep(&mut self) {
        let Some(s) = self.snaps.last_mut() else { return };
        if s.copied {
            return;
        }
        let s = &mut **s;
        s.copied = true;
        s.pos.clone_from(&self.pos);
        s.mv.clone_from(&self.mv);
        s.x.clone_from(&self.x);
        s.d.clone_from(&self.d);
        let na = self.f.na;
        s.bv.vec().clear();
        s.bv.vec().extend_from_slice(&self.bv.raw()[..na]);
        s.w.clear();
        s.w.extend_from_slice(&self.b.w.raw()[..na]);
        s.w.extend_from_slice(&self.b.w.raw()[self.CAP..]);
        for q in s.log.iter().rev() {
            let j = q.j.var();
            s.mv[j] = q.mv;
            s.x[j] = q.x;
            s.d[j] = q.d;
        }
    }
    fn log_bounds(&mut self, j: Col) {
        if let Some(s) = self.snaps.last_mut() {
            let v = j.var();
            s.log.push(Change {
                j,
                mv: self.mv[v],
                x: self.x[v],
                d: self.d[v],
                l: self.ul[j],
                u: self.uu[j],
            });
        }
    }
    /// The last snapshot whose basic variables are these
    pub fn find(&self, stat: &[u8]) -> Option<usize> {
        self.snaps.iter().rposition(|s| s.stat == stat[..self.N])
    }

    #[inline(never)] // see run()
    /// false: the stored factor does not fit the snapshot, and the kernel has to
    /// be loaded again.
    ///
    /// fixed: what follows has the same bits however often the kernel went back to
    /// this snapshot, and whatever it solved in between. Without it the last LP
    /// leaves its mark on the order in which sums are taken and ties decided, on
    /// the running densities and on the random numbers
    pub fn restore(&mut self, k: usize, fixed: bool) -> bool {
        if k + 1 == self.snaps.len() {
            self.keep();
        }
        if !self.snaps[k].copied {
            return false; // find() returns the later one instead
        }
        for q in (k..self.snaps.len()).rev() {
            while let Some(c) = self.snaps[q].log.pop() {
                let v = c.j.var();
                self.ul[c.j] = c.l;
                self.uu[c.j] = c.u;
                self.lo[v] = c.l / self.lp.scol[v];
                self.up[v] = c.u / self.lp.scol[v];
            }
        }
        self.drop_snaps(k + 1);
        let (ver, nup, na) = (self.snaps[k].ver, self.snaps[k].nup, self.snaps[k].na);
        if ver != self.ver {
            self.clear_e(0);
            // the newest stored factor is this snapshot's
            let Some((_, mut other)) = self.store.pop() else { return false };
            std::mem::swap(&mut self.f, &mut other);
            if self.pool.len() < 4 {
                self.pool.push(other);
            }
            self.ver = ver;
            self.place_factor(nup);
        } else {
            self.clear_e(nup);
        }
        let f = &mut self.f;
        for e in (nup..f.er.len()).rev() {
            let np = f.er[e];
            f.ss[np] = f.oss[e];
            f.se[np] = f.ose[e];
            f.stop_ = f.ostop[e] as usize;
            if f.etype[e] != 0 {
                let row = f.rowOf[np];
                self.rowpos[row] = row.home(self.CAP).place();
                f.na -= 1;
                for q in range(&f.ers, e).rev() {
                    let end = &mut f.se[f.eri[q]];
                    let t = *end as usize;
                    *end += 1;
                    if fixed {
                        f.si.swap(f.erx[q] as usize, t);
                        f.sv.swap(f.erx[q] as usize, t);
                    }
                }
            }
        }
        if f.er.len() > nup {
            f.truncate_updates(nup);
        }
        f.nup = nup;
        if f.na != na {
            return false;
        }
        self.true_costs();
        let snaps = std::mem::take(&mut self.snaps);
        let s = &snaps[k];
        self.pos.clone_from(&s.pos);
        self.mv.clone_from(&s.mv);
        self.x.clone_from(&s.x);
        self.d.clone_from(&s.d);
        let (cap, n) = (self.CAP, self.n);
        self.b.w.raw_mut()[..na].copy_from_slice(&s.w[..na]);
        self.b.w.raw_mut()[cap..].copy_from_slice(&s.w[na..]);
        self.z = s.z;
        self.b.clear_list();
        for p in Pos::first(na) {
            let v = s.bv[p];
            self.place(p, v);
            self.b.xb[p] = self.x[v];
            self.b.inf[p] = 0.0;
        }
        self.b.xb.raw_mut()[cap..].copy_from_slice(&self.x.raw()[n..]);
        self.b.inf.raw_mut()[cap..].fill(0.0);
        if !s.feasible {
            self.set_all_inf();
        }
        if fixed {
            if self.sorted == s.serial {
                self.move_back();
            } else {
                self.sort_active();
                self.moved.clear();
                self.sorted = s.serial;
            }
            self.densA = s.densA;
            self.densT = s.densT;
            self.densB = s.densB;
            self.rng = s.rng;
        } else {
            let none = self.Z;
            for first in (0..n).step_by(64) {
                let last = (first + 64).min(n);
                let mut any = false; // in most stretches nothing has moved
                for ((&at, &mv), &listed) in self.pos.raw()[first..last]
                    .iter()
                    .zip(&self.mv.raw()[first..last])
                    .zip(&self.nbp.raw()[first..last])
                {
                    any |= ((at == none) & (mv != 0)) != (listed >= 0);
                }
                if any {
                    for j in Var::range(first..last) {
                        self.set_active(j); // nothing happens unless it is misplaced
                    }
                }
            }
        }
        self.snaps = snaps;
        true
    }
    fn true_costs(&mut self) {
        if self.perturbed || self.shifted > 0.0 {
            self.c.clone_from(&self.lp.c0);
            self.perturbed = false;
            self.shifted = 0.0;
        }
    }
    fn set_all_inf(&mut self) {
        for p in Pos::first(self.f.na) {
            self.b.set_inf(p);
        }
        for i in Row::first(self.m) {
            if self.rowpos[i].is_home(self.CAP) {
                self.b.set_inf(i.home(self.CAP));
            }
        }
    }
    /// bounds by difference with the ones in force
    pub fn set_bounds(&mut self, l: &[f64], u: &[f64]) {
        let n = self.n;
        let (l, u) = (&l[..n], &u[..n]);
        let mut chg = std::mem::take(&mut self.chg);
        let mut nl = std::mem::take(&mut self.nl_);
        let mut nu = std::mem::take(&mut self.nu_);
        chg.clear();
        nl.clear();
        nu.clear();
        for first in (0..n).step_by(64) {
            let s = first..(first + 64).min(n);
            let mut any = 0;
            for (a, b) in self.ul.raw()[s.clone()].iter().zip(&l[s.clone()]) {
                any |= a.to_bits() ^ b.to_bits();
            }
            for (a, b) in self.uu.raw()[s.clone()].iter().zip(&u[s.clone()]) {
                any |= a.to_bits() ^ b.to_bits();
            }
            if any == 0 {
                continue;
            }
            for j in Col::range(s) {
                let (l, u) = (l[j.at()], u[j.at()]);
                if self.ul[j] != l || self.uu[j] != u {
                    self.log_bounds(j);
                    chg.push(j);
                    nl.push(l);
                    nu.push(u);
                    self.ul[j] = l;
                    self.uu[j] = u;
                }
            }
        }
        self.hot(&chg, &nl, &nu);
        self.chg = chg;
        self.nl_ = nl;
        self.nu_ = nu;
    }
}

// -------------------------------------------------------------------- values
impl HighsNodeLp {
    /// slack-row entries of the column that enters at position p
    fn new_column(&mut self, p: Pos, q: Var) {
        let f = &mut self.f;
        f.ss[p] = f.stop_ as i32;
        if let Some(j) = q.col(self.n) {
            let lp = &*self.lp;
            let entries = entries(&lp.cs, j);
            if f.stop_ + entries.len() > f.si.len() {
                let size = 2 * f.si.len();
                f.si.resize(size, Pos::default());
                f.sv.resize(size, 0.0);
            }
            for (&i, &v) in lp.ci[entries.clone()].iter().zip(&lp.cv[entries]) {
                let l = self.rowpos[i];
                if l.is_home(self.CAP) {
                    f.si[f.stop_] = l.pos();
                    f.sv[f.stop_] = v;
                    f.stop_ += 1;
                }
            }
        }
        f.se[p] = f.stop_ as i32;
    }
    /// v += x * the column of variable j
    pub fn add_to(lp: &LoadedLp, rowpos: &Table<Row, Place>, v: &mut NodeVec, j: Var, x: f64) {
        let NodeVec { a, ix, nz, .. } = v;
        let mut end = *nz;
        let mut add = |i: Pos, term: f64| {
            let y = &mut a[i];
            let mut t = *y;
            ix[end] = i;
            end += (t == 0.0) as usize;
            t += term;
            *y = if t == 0.0 { MARK } else { t };
        };
        if let Some(j) = j.col(lp.n) {
            let entries = entries(&lp.cs, j);
            for (&i, &c) in lp.ci[entries.clone()].iter().zip(&lp.cv[entries]) {
                add(rowpos[i].pos(), c * x);
            }
        } else {
            add(rowpos[j.row(lp.n)].pos(), x);
        }
        *nz = end;
    }

    // from scratch
    pub fn side(&mut self, j: Var) -> f64 {
        let (l, u, d, dtol) = (self.lo[j], self.up[j], self.d[j], self.dtol);
        if l == u {
            self.mv[j] = 0;
            return l;
        }
        let (fl, fu) = (l > -INF, u < INF);
        if fl && fu {
            if d > dtol {
                self.mv[j] = 1;
            } else if d < -dtol {
                self.mv[j] = -1;
            } else if self.mv[j] != -1 {
                self.mv[j] = 1;
            }
            return if self.mv[j] == 1 { l } else { u };
        }
        if fl {
            self.mv[j] = 1;
            if d < -dtol {
                self.shift(j);
            }
            return l;
        }
        if fu {
            self.mv[j] = -1;
            if d > dtol {
                self.shift(j);
            }
            return u;
        }
        self.mv[j] = 2;
        if d.abs() > dtol {
            self.shift(j);
        }
        0.0
    }
    fn shift(&mut self, j: Var) {
        self.c[j] -= self.d[j];
        self.d[j] = 0.0;
        self.perturbed = true;
    }
    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    fn compute_primal(&mut self) {
        let (n, m, N, cap, none) = (self.n, self.m, self.N, self.CAP, self.Z);
        let na = self.f.na;
        let lp = &*self.lp;
        let list = &mut self.tj[..];
        let row = self.rowpos.cut();
        // First lists, without a branch on what is basic or zero, then the loops
        let mut num = 0;
        for (j, (&at, &v)) in self.pos.raw()[..n].iter().zip(&self.x.raw()[..n]).enumerate() {
            list[num] = Var::new(j);
            num += ((at == none) & (v != 0.0)) as usize;
        }
        // SAFETY: V, R, P
        let (mut a, row_at, column) = unsafe {
            (
                SureMut::<Pos, _>::new(self.aq.a.raw_mut()), Sure::<Row, _>::new(row.raw()), Pairs::new(&lp.ci, &lp.cv),
            )
        };
        for &j in &list[..num] {
            let v = self.x[j];
            let Some(j) = j.col(n) else { break }; // the list has columns only
            for (i, c) in column.part(entries(&lp.cs, j)) {
                a[row_at[i].pos()] -= c * v;
            }
        }
        for p in Pos::first(na) {
            let j = self.f.rowOf[p].slack(n);
            if self.pos[j] == none {
                a[p] -= self.x[j];
            }
        }
        num = 0;
        for p in row.raw() {
            let p = p.pos();
            self.aq.ix[num] = p;
            num += (a[p] != 0.0) as usize;
        }
        self.aq.nz = num;
        let mut dn = 1.0;
        self.s.ftran(&mut self.f, &mut self.aq, &mut dn);
        if lp.plainSums {
            self.s.slack_sums(&self.f, &mut self.aq, false); // nobody needs the list of the rows
        } else {
            self.s.slack_rows(&self.f, &mut self.aq, false);
        }
        self.b.clear_list();
        let a = &mut self.aq.a;
        self.b.xb.raw_mut()[..na].copy_from_slice(&a.raw()[..na]);
        self.b.set_infs(na);
        for p in row.raw() {
            if p.is_home(cap) {
                let p = p.pos();
                let v = a[p];
                self.b.xb[p] = if v.abs() > TINY { v } else { 0.0 };
                self.b.set_inf(p);
            }
        }
        a.raw_mut()[cap..cap + m].fill(0.0);
        self.aq.clear();
        // Terms that are zero don't change the sum, and most are
        let term = &mut self.ta[..];
        num = 0;
        let (d, x, pos) = (&self.d.raw()[..N], &self.x.raw()[..N], &self.pos.raw()[..N]);
        for ((&d, &x), &at) in d.iter().zip(x).zip(pos) {
            let t = d * x;
            term[num] = t;
            num += ((at == none) & (t != 0.0)) as usize;
        }
        let mut z = self.offset;
        for t in &term[..num] {
            z += t;
        }
        self.z = z;
    }
    /// Solves once more for what the rows are off by, which is the rounding error
    /// of compute_primal
    fn refine_primal(&mut self) {
        let (n, m, cap, none) = (self.n, self.m, self.CAP, self.Z);
        let value = |j: Var| {
            let p = self.pos[j];
            if p == none { self.x[j] } else { self.b.xb[p] }
        };
        let lp = &*self.lp;
        let a = &mut self.aq.a;
        for j in Col::first(n) {
            let v = value(j.var());
            if v == 0.0 {
                continue;
            }
            for k in entries(&lp.cs, j) {
                a[self.rowpos[lp.ci[k]].pos()] -= lp.cv[k] * v;
            }
        }
        let mut nz = 0;
        for i in Row::first(m) {
            let at = self.rowpos[i].pos();
            a[at] -= value(i.slack(n));
            self.aq.ix[nz] = at;
            nz += (a[at] != 0.0) as usize;
        }
        self.aq.nz = nz;
        let mut dn = 1.0;
        self.s.ftran(&mut self.f, &mut self.aq, &mut dn);
        self.s.slack_rows(&self.f, &mut self.aq, lp.plainSums);
        let a = &mut self.aq.a;
        for p in Pos::first(self.f.na) {
            self.b.xb[p] += a[p];
        }
        for p in self.rowpos.raw() {
            if p.is_home(cap) {
                self.b.xb[p.pos()] += a[p.pos()];
            }
        }
        a.raw_mut()[cap..cap + m].fill(0.0);
        self.aq.clear();
        self.set_all_inf();
    }
    /// refine: solve once more for what the basic variables have left, which is
    /// the rounding error of the first solve
    fn compute_duals(&mut self, refine: bool) {
        // The dual value of a row whose slack is basic in place is the cost of
        // that slack. That is zero until a shift or a perturbation changes it
        let n = self.n;
        self.d.raw_mut()[..n].copy_from_slice(&self.c.raw()[..n]);
        for i in Row::first(self.m) {
            let cost = self.c[i.slack(n)];
            let in_place = self.rowpos[i].is_home(self.CAP);
            self.d[i.slack(n)] = if in_place { 0.0 } else { cost };
            if !in_place || cost == 0.0 {
                continue;
            }
            let entries = entries(&self.lp.rs, i);
            for (&j, &v) in self.r.ri[entries.clone()].iter().zip(&self.r.rv[entries]) {
                self.d[j.var()] -= v * cost;
            }
        }
        for _ in 0..=refine as i32 {
            self.add_duals();
        }
        for &v in &self.bv.raw()[..self.f.na] {
            self.d[v] = 0.0;
        }
    }
    /// Solves for the row multipliers that take d to zero on the basis, and takes
    /// their rows from d
    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    fn add_duals(&mut self) {
        let na = self.f.na;
        let y = &mut self.tau.a;
        // SAFETY: P, R
        let (mut d, rows) =
            unsafe { (SureMut::<Var, _>::new(self.d.raw_mut()), Pairs::new(&self.r.ri, &self.r.rv)) };
        for (y, &v) in y.raw_mut()[..na].iter_mut().zip(&self.bv.raw()[..na]) {
            *y = d[v];
        }
        solve_duals(&self.f, y.cut_mut());
        for (y, &i) in y.raw_mut()[..na].iter_mut().zip(&self.f.rowOf.raw()[..na]) {
            let v = std::mem::replace(y, 0.0);
            if v == 0.0 {
                continue;
            }
            d[i.slack(self.n)] -= v;
            for (j, a) in rows.part(entries(&self.lp.rs, i)) {
                d[j.var()] -= a * v;
            }
        }
    }

    /// squared row norms of B^{-1} right after a refactorisation. In a large LP
    /// they take seconds, so this returns false once the time is up.
    ///
    /// The weight of a basic variable is the squared norm of its row of B^{-1},
    /// added up from the last pivot to the first. Rows that pass much the same
    /// pivots form a group. A group follows the pattern of U and L once, and lists
    /// for each pivot what is subtracted there, in the order of the pass. Then
    /// kRun of its rows at a time are solved side by side.
    /// No weight depends on the groups: a row reads no values of another one, and
    /// where only others have entries it subtracts and adds zeros.
    fn fresh_weights(&mut self) -> bool {
        // Rows that end in the same pivot of U have the way through L in common.
        // Among them, those from the same part of U are next to each other
        let (cap, none) = (self.CAP, self.Z);
        let f = &self.f;
        let k0 = f.k0;
        let g = &mut self.weights;
        g.last.vec().resize(cap, Pos::default());
        g.placeU.vec().resize(k0, 0);
        g.placeL.vec().resize(k0, 0);
        let (parent, size) = self.s.tmpi.split_at_mut(k0);
        for t in Pos::first(k0) {
            let row = entries(&f.lrs, t);
            parent[t.at()] = if row.is_empty() { -1 } else { f.lri[row.end - 1].at() as i32 };
        }
        number(parent, false, &mut size[..k0], g.placeL.raw_mut());
        for t in Pos::first(k0).rev() {
            let row = &f.uri[entries(&f.urs, t)];
            parent[t.at()] = row.first().map_or(-1, |i| i.at() as i32);
            let mut end = t;
            for &i in row {
                end = end.max(g.last[i]);
            }
            g.last[t] = end;
        }
        number(parent, true, &mut size[..k0], g.placeU.raw_mut());

        g.todo.clear();
        g.ones.clear();
        g.rhs.clear();
        for p in Pos::first(k0) {
            if entries(&f.urs, p).is_empty() && entries(&f.lrs, p).is_empty() {
                self.b.w[p] = f.uinv[p] * f.uinv[p];
                continue;
            }
            let num = g.rhs.len() as u32;
            g.todo.push(WeightRow {
                p,
                begin: num,
                end: num + 1,
                place: [g.placeU[p], g.placeL[g.last[p]]],
            });
            g.rhs.push(Rhs { v: 1.0, at: p });
        }
        for i in Row::first(self.m) {
            if !self.rowpos[i].is_home(cap) {
                continue;
            }
            let home = i.home(cap);
            let begin = g.rhs.len();
            let (mut first, mut end) = (none, Pos::new(0));
            let row = self.r.passive(&self.lp, i);
            for (&j, &v) in self.r.ri[row.clone()].iter().zip(&self.r.rv[row]) {
                let t = self.pos[j.var()];
                if t == none {
                    continue; // a nonbasic column
                }
                g.rhs.push(Rhs { v: -v, at: t });
                first = first.min(t);
                end = end.max(g.last[t]);
            }
            let num = g.rhs.len();
            let mut r = WeightRow {
                p: home,
                begin: begin as u32,
                end: num as u32,
                place: [0; 2],
            };
            if num == begin {
                self.b.w[home] = 1.0;
            } else if num == begin + 1 {
                g.ones.push(r);
            } else {
                r.place = [g.placeU[first], g.placeL[end]];
                g.todo.push(r);
            }
        }
        g.sort_todo(0, k0, &mut self.s.tmpi);
        g.sort_todo(1, k0, &mut self.s.tmpi);

        assign_table(&mut g.slot, k0, 0);
        g.fillU.clone_from(&f.us);
        g.fillL.clone_from(&f.ls);
        let end = Pos::new(k0);
        g.terms.resize((f.urs[end] + f.lrs[end]) as usize + 1, Term::default());
        g.stops.resize(2 * k0 + 1, Stop::default());
        let num = g.todo.len();
        for k in (0..num).step_by(kGroup) {
            if self.outOfTime.as_ref().is_some_and(|late| late()) {
                return false;
            }
            g.group(k, kGroup.min(num - k), f, &mut self.s.B, cap, &mut self.b.w);
        }
        // slack rows with one basic column need no solve
        for r in &g.ones {
            let e = g.rhs[r.begin as usize];
            self.b.w[r.p] = 1.0 + e.v * e.v * self.b.w[e.at];
        }
        true
    }

    // ---------------------------------------------------------------- starts
    /// The largest dual value of the wrong sign at an infinite bound, where no
    /// change of side cures it
    fn worst_dual(&self) -> f64 {
        let mut most = 0.0;
        for j in Var::first(self.N) {
            if self.pos[j] != self.Z {
                continue;
            }
            if self.lo[j] == -INF {
                most = smax(most, self.d[j]);
            }
            if self.up[j] == INF {
                most = smax(most, -self.d[j]);
            }
        }
        most
    }
    /// The bounds of all positions again, after a change of lo and up. Those of a
    /// row have the bounds of its slack even while that is not basic
    fn set_position_bounds(&mut self) {
        for p in Pos::first(self.f.na) {
            self.b.lb[p] = self.lo[self.bv[p]];
            self.b.ub[p] = self.up[self.bv[p]];
        }
        self.b.lb.raw_mut()[self.CAP..].copy_from_slice(&self.lo.raw()[self.n..]);
        self.b.ub.raw_mut()[self.CAP..].copy_from_slice(&self.up.raw()[self.n..]);
    }
    fn set_sides(&mut self) {
        for j in Var::first(self.N) {
            if self.pos[j] == self.Z {
                self.x[j] = self.side(j);
            }
        }
        for j in Col::first(self.n) {
            self.set_active(j.var());
        }
    }
    /// Leads from a basis with large wrong signs to one without any. A sub-MIP or
    /// a restart brings one, taken through presolve. A shift of the costs hides
    /// the signs too, but then the dual simplex solves another LP and the way back
    /// from its optimum is long. As in HEkkDual, solve the LP with every finite
    /// bound at zero and every infinite one 1 away, or 1000 for a free column. All
    /// signs are right at its optimum if any basis has them so
    fn phase1(&mut self, itlim: i32) -> bool {
        let (lower, upper, sides) = (self.lo.clone(), self.up.clone(), self.mv.clone());
        let (offset0, cutoff0) = (self.offset, self.cutoff);
        for j in Var::first(self.N) {
            let (below, above) = (lower[j] == -INF, upper[j] == INF);
            self.lo[j] = if !below { 0.0 } else if above { -1000.0 } else { -1.0 };
            self.up[j] = if !above { 0.0 } else if below { 1000.0 } else { 1.0 };
        }
        self.offset = 0.0;
        self.cutoff = INF;
        self.set_position_bounds();
        self.set_sides();
        self.compute_primal();
        let status = if self.fresh_weights() { self.solve(itlim) } else { kFail };

        self.lo = lower;
        self.up = upper;
        self.offset = offset0;
        self.cutoff = cutoff0;
        for j in Var::first(self.N) {
            if self.pos[j] == self.Z && sides[j] != 0 {
                self.mv[j] = sides[j];
            }
        }
        self.set_position_bounds();
        if status != kOpt || !self.refactor_basis() {
            return false;
        }
        self.compute_duals(false);
        true
    }
    /// stat as HighsBasisStatus: 0 lower, 1 basic, 2 upper; rows in terms of their
    /// activity. itlim is 100000 by default
    pub fn cold(&mut self, stat: &[u8], cl: &[f64], cu: &[f64], itlim: i32) -> bool {
        if self.late() {
            return false;
        }
        self.keep();
        let (n, m, cap, none) = (self.n, self.m, self.CAP, self.Z);
        for j in Col::first(n) {
            let (v, l, u) = (j.var(), cl[j.at()], cu[j.at()]);
            // bits, since a zero can change its sign
            if self.ul[j].to_bits() != l.to_bits() || self.uu[j].to_bits() != u.to_bits() {
                self.log_bounds(j);
            }
            self.ul[j] = l;
            self.uu[j] = u;
            self.lo[v] = l / self.lp.scol[v];
            self.up[v] = u / self.lp.scol[v];
        }
        self.true_costs();
        self.basic.clear();
        self.open.clear();
        for j in Col::first(n) {
            let (v, stat) = (j.var(), stat[j.at()]);
            self.pos[v] = none;
            if stat == 1 {
                if self.basic.len() == m {
                    return false;
                }
                self.basic.push(j);
                self.mv[v] = 0;
            } else {
                self.mv[v] = if stat == 2 { -1 } else { 1 };
            }
        }
        for i in Row::first(m) {
            let (v, home) = (i.slack(n), i.home(cap));
            let stat = stat[v.at()];
            if stat == 1 {
                self.rowpos[i] = home.place();
                self.place(home, v);
                self.mv[v] = 0;
            } else {
                self.rowpos[i] = Place::OPEN;
                self.open.push(i);
                self.pos[v] = none;
                self.mv[v] = if stat == 2 { 1 } else { -1 };
                self.b.inf[home] = 0.0;
            }
        }
        if self.basic.len() != self.open.len() || !self.refactor() {
            return false;
        }
        self.compute_duals(false);
        // Phase 1 where HiGHS has it. It keeps the weights
        let wrong_signs = self.worst_dual() > self.dtol.sqrt();
        if wrong_signs && !self.phase1(itlim) {
            return false;
        }
        self.set_sides();
        self.compute_primal();
        wrong_signs || self.fresh_weights()
    }
    #[inline(never)] // see run()
    fn hot(&mut self, idx: &[Col], nl: &[f64], nu: &[f64]) {
        let none = self.Z;
        self.bf.nz = 0;
        for ((&col, &l), &u) in idx.iter().zip(nl).zip(nu) {
            let j = col.var();
            let p = self.pos[j];
            let was_fixed = p == none && self.nbp[col] < 0;
            self.lo[j] = l / self.lp.scol[j];
            self.up[j] = u / self.lp.scol[j];
            if p != none {
                self.b.lb[p] = self.lo[j];
                self.b.ub[p] = self.up[j];
                self.b.set_inf(p);
                continue;
            }
            if was_fixed {
                self.d[j] = self.fresh_dual(col, self.c[j]); // PRICE skips fixed columns
            }
            let nx = self.side(j);
            let dx = nx - self.x[j];
            self.set_active(j);
            if dx == 0.0 {
                continue;
            }
            self.z += self.d[j] * dx;
            self.x[j] = nx;
            Self::add_to(&self.lp, &self.rowpos, &mut self.bf, j, -dx);
        }
        if self.bf.nz > 0 {
            self.move_primal();
        }
    }
    /// by the columns loaded in bf
    fn move_primal(&mut self) {
        self.s.ftran(&mut self.f, &mut self.bf, &mut self.densA);
        let num = self.s.slack_rows(&self.f, &mut self.bf, self.lp.plainSums);
        self.s.pack_slacks(&mut self.bf, num);
        let NodeVec { a, ix, sl, nk, nz, .. } = &self.bf;
        for &p in &ix[..*nk] {
            self.b.xb[p] += a[p];
            self.b.set_inf(p);
        }
        for (&p, &v) in ix[*nk..*nz].iter().zip(sl) {
            self.b.xb[p] += v;
            self.b.set_inf(p);
        }
        self.bf.clear();
    }

    // ---------------------------------------------------------------- BTRAN
    /// What btran does before the factor: the right-hand side for row p of B^{-1}
    /// and the first num updates, from the last one back. The result is in rho.a,
    /// at the positions rho.ix[0..returned value)
    #[allow(unsafe_code)]
    pub fn btran_updates(&mut self, p: Pos, num: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if has_wide() {
            // SAFETY: the processor has AVX2
            return unsafe { self.btran_updates_wide(p, num) };
        }
        self.btran_updates_body(p, num)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn btran_updates_wide(&mut self, p: Pos, num: usize) -> usize {
        self.btran_updates_body(p, num)
    }
    #[inline(always)]
    #[allow(unsafe_code)] // see sure.rs
    fn btran_updates_body(&mut self, p: Pos, num: usize) -> usize {
        let NodeVec { a, ix, .. } = &mut self.rho;
        let f = &self.f;
        // SAFETY: V, R, P, F
        let (mut a, mut ix, pos, row, joined) = unsafe {
            (
                SureMut::<Pos, _>::new(a.raw_mut()), SureMut::<usize, _>::new(ix), Sure::<Var, _>::new(self.pos.raw()),
                Pairs::new(&self.r.ri, &self.r.rv), Pairs::new(&f.eri, &f.erv),
            )
        };
        let mut nk = 0;
        if p.is_home(self.CAP) {
            let none = self.Z;
            for (j, v) in row.part(self.r.passive(&self.lp, p.home_row(self.CAP))) {
                let l = pos[j.var()];
                if l != none {
                    a[l] = -v;
                    ix[nk] = l;
                    nk += 1;
                }
            }
        } else {
            a[p] = 1.0;
            ix[nk] = p;
            nk += 1;
        }
        if num == 0 {
            return nk;
        }
        let (er, einv, etype) = (&f.er[..num], &f.einv[..num], &f.etype[..num]);
        // Whole blocks of eight updates: a loop that ends anywhere costs a branch
        // miss. What the blocks add to the sums from e on is never read
        let blocks = num.div_ceil(8);
        let (E, stride) = (&self.s.E[..], self.s.stride);
        let row = |p: Pos, blocks: usize| &E[p.at() * stride..p.at() * stride + blocks];
        let G = &mut self.s.g[..blocks];
        for &l in &*ix.part(0..nk) {
            add_lines(G, row(l, blocks), a[l]);
        }
        for e in (0..num).rev() {
            let r = er[e];
            let before = e.div_ceil(8);
            let old = a[r];
            let s = G[e >> 3].0[e & 7];
            if old == 0.0 && s == 0.0 {
                continue;
            }
            let mut nw = (old - s) * einv[e];
            if nw.abs() <= TINY {
                nw = 0.0;
            }
            ix[nk] = r;
            nk += (old == 0.0) as usize;
            a[r] = if nw == 0.0 { MARK } else { nw };
            add_lines(&mut G[..before], row(r, before), nw - old);
            if etype[e] != 0 && nw != 0.0 {
                for (l, v) in joined.part(range(&f.ers, e)) {
                    let dv = -v * nw;
                    let y = &mut a[l];
                    let mut t = *y;
                    ix[nk] = l;
                    nk += (t == 0.0) as usize;
                    t += dv;
                    *y = if t == 0.0 { MARK } else { t };
                    add_lines(&mut G[..before], row(l, before), dv);
                }
            }
        }
        G.fill(Line::default());
        nk
    }
    /// row p of B^{-1} by position (= by row); returns its squared norm
    #[allow(unsafe_code)] // see sure.rs
    pub fn btran(&mut self, p: Pos) -> f64 {
        let nk = self.btran_updates(p, self.f.er.len());
        let dense = self.s.use_stream(&self.f, self.densB);
        self.s.count_btran(&self.f, nk, dense);
        let NodeVec { a, ix, nz, nk: num_active, .. } = &mut self.rho;
        let size = a.len();
        // SAFETY: V
        let (mut a, mut ix, mut touched) = unsafe {
            (SureMut::<Pos, _>::new(a.raw_mut()), SureMut::<usize, _>::new(ix), SureMut::<usize, _>::new(&mut self.s.sbuf))
        };
        let f = &mut self.f;
        let k0 = f.k0;
        // joined rows are final; the others go through the factor
        let mut out = 0;
        let mut nrm = 0.0;
        let mut start = k0;
        for &t in &*ix.part(0..nk) {
            if t.at() >= k0 {
                let v = a[t];
                if v.abs() > TINY {
                    touched[out] = t;
                    out += 1;
                    nrm += v * v;
                } else {
                    a[t] = 0.0;
                }
            } else if dense {
                start = start.min(t.at());
            } else {
                setb(&mut self.s.B, t.at());
            }
        }
        let mut kk = 0;
        if !dense {
            let nw = (k0 >> 6) + 1;
            // SAFETY: B, F
            let (mut b, mut b2, l, u) = unsafe {
                (
                    SureMut::<usize, _>::new(&mut self.s.B), SureMut::<usize, _>::new(&mut self.s.B2),
                    Pairs::new(&f.lri, &f.lrv), Pairs::new(&f.uri, &f.urv),
                )
            };
            for wd in 0..nw {
                while b[wd] != 0 {
                    let t = Pos::new(wd * 64 + b[wd].trailing_zeros() as usize);
                    b[wd] &= b[wd] - 1;
                    let mut yv = a[t];
                    if yv.abs() <= TINY {
                        a[t] = 0.0;
                        continue;
                    }
                    yv *= f.uinv[t];
                    a[t] = yv;
                    b2.set(t.at());
                    for (i, u) in u.part(entries(&f.urs, t)) {
                        a[i] -= u * yv;
                        b.set(i.at());
                    }
                }
            }
            for wd in (0..nw).rev() {
                let mut done = 0u64;
                let mask = f.Rm[wd];
                loop {
                    let q = b2[wd] & mask & !done;
                    if q == 0 {
                        break;
                    }
                    let s = 63 - q.leading_zeros();
                    done |= !((1u64 << s) - 1);
                    let t = Pos::new(wd * 64 + s as usize);
                    let yv = a[t];
                    for (i, l) in l.part(entries(&f.lrs, t)) {
                        a[i] -= l * yv;
                        b2.set(i.at());
                    }
                }
            }
            for wd in 0..nw {
                let mut q = std::mem::replace(&mut b2[wd], 0);
                while q != 0 {
                    let t = Pos::new(wd * 64 + q.trailing_zeros() as usize);
                    q &= q - 1;
                    let v = a[t];
                    if v.abs() > TINY {
                        ix[kk] = t;
                        kk += 1;
                        nrm += v * v;
                    } else {
                        a[t] = 0.0;
                    }
                }
            }
        } else {
            for (x, un) in a.part(start..k0).iter_mut().zip(&f.uinv.raw()[start..k0]) {
                *x *= un;
            }
            if !Solves::by_pairs(&mut self.s.tmpi, self.s.cap, kBtranU, f, a.part(0..size)) {
                for e in &f.SU[f.us[Pos::new(start)] as usize..] {
                    a[e.t] -= e.v * a[e.i];
                }
            }
            if !Solves::by_pairs(&mut self.s.tmpi, self.s.cap, kBtranL, f, a.part(0..size)) {
                for e in f.SL.iter().rev() {
                    a[e.t] -= e.v * a[e.i];
                }
            }
            kk = list_nonzeros(a.part(0..k0), ix.part(0..k0));
            for &t in &*ix.part(0..kk) {
                let v = a[t];
                nrm += v * v;
            }
        }
        ix.part(kk..kk + out).copy_from_slice(touched.part(0..out));
        kk += out;
        *num_active = kk;
        self.densB += 0.1 * (kk as f64 / (f.na as f64 + 1.0) - self.densB);
        if p.is_home(self.CAP) {
            a[p] = 1.0;
            ix[kk] = p;
            kk += 1;
            nrm += 1.0;
        }
        *nz = kk;
        nrm
    }

    // ---------------------------------------------------------------- an iteration
    /// the variable at position r gives way to the one whose column is in aq;
    /// returns the position of the new variable
    fn update_factor(&mut self, r: Pos, alpha: f64) -> Pos {
        let cap = self.CAP;
        let none = self.Z;
        let f = &mut self.f;
        let e = f.er.len();
        let mut np = r;
        if r.is_home(cap) {
            let i = r.home_row(cap);
            np = Pos::new(f.na);
            f.na += 1;
            let row = self.r.passive(&self.lp, i);
            for (&j, &v) in self.r.ri[row.clone()].iter().zip(&self.r.rv[row]) {
                let l = self.pos[j.var()];
                if l == none {
                    continue;
                }
                f.eri.push(l);
                f.erv.push(v);
                f.se[l] -= 1;
                let (s, t) = (f.ss[l] as usize, f.se[l] as usize);
                let mut at = t;
                // the last one is at t anyway
                for q in s..t {
                    if f.si[q] == r {
                        f.si.swap(q, t);
                        f.sv.swap(q, t);
                        at = q;
                        break;
                    }
                }
                f.erx.push(at as i32);
            }
            self.rowpos[i] = np.place();
            f.rowOf[np] = i;
            f.etype.push(1);
            self.b.inf[r] = 0.0;
            f.oss.push(0);
            f.ose.push(0);
        } else {
            f.etype.push(0);
            f.oss.push(f.ss[r]);
            f.ose.push(f.se[r]);
        }
        f.ostop.push(f.stop_ as i32);
        f.ers.push(f.eri.len() as i32);
        f.er.push(np);
        self.births += 1;
        self.born[e] = self.births;
        f.einv.push(1.0 / alpha);
        // All entries but the pivot
        let nk = self.aq.nk;
        f.ei.reserve(nk);
        f.ev.reserve(nk);
        for &p in &self.aq.ix[..nk] {
            if p == r {
                continue;
            }
            let v = self.aq.a[p];
            f.ei.push(p);
            f.ev.push(v);
            *self.s.e_value(p, e) = v;
        }
        f.es.push(f.ei.len() as i32);
        f.nup += 1;
        np
    }
    /// pivotal row on the active columns and the nonbasic slacks
    #[allow(unsafe_code)] // see sure.rs
    fn price(&mut self) {
        let NodeVec { a, ix, nz, nk, .. } = &self.rho;
        // SAFETY: F for the rows by position, and V
        let (row, a, ix) =
            unsafe { (Sure::<Pos, _>::new(self.f.rowOf.raw()), Sure::<Pos, _>::new(a.raw()), Sure::<usize, _>::new(ix)) };
        // The terms of all rows, in the order of rho. The next row overwrites
        // what is copied beyond a row's active entries
        let mut work = 0;
        // SAFETY: R. tl and tv have a place for each entry of the LP and three more
        let (mut tl, mut tv, entries, from, to) = unsafe {
            (
                SureMut::<usize, _>::new(&mut self.tl), SureMut::<usize, _>::new(&mut self.tv),
                Pairs::new(&self.r.ri, &self.r.rv), Sure::<Row, _>::new(self.lp.rs.raw()),
                Sure::<Row, _>::new(self.r.ract.raw()),
            )
        };
        for &p in ix.part(0..*nz) {
            let i = row[p];
            let x = a[p];
            let begin = from[i] as usize;
            let len = to[i] as usize - begin;
            // whole fours, with what comes after the last active entry
            let part = len.next_multiple_of(4);
            let (fours, _) = entries.fours(begin..begin + part);
            let (to, _) = tl.part(work..work + part).as_chunks_mut::<4>();
            let (term, _) = tv.part(work..work + part).as_chunks_mut::<4>();
            for ((to, term), (col, val)) in to.iter_mut().zip(term).zip(fours) {
                *to = *col;
                *term = val.map(|v| v * x);
            }
            work += len;
        }
        HighsWorkClock::add(Cost::kNodeLpSparseEntry, (work + nz) as i64);
        let list = work < self.nnb / 2;
        let to = &self.tl[..work];
        let term = &self.tv[..work];
        // SAFETY: R and P for the columns in to and nbl, and N + 1 places in tj and ta
        let (mut y, mut jx, mut va, pos) = unsafe {
            (
                SureMut::<Col, _>::new(self.acc.raw_mut()), SureMut::<usize, _>::new(&mut self.tj),
                SureMut::<usize, _>::new(&mut self.ta), Sure::<Var, _>::new(self.pos.raw()),
            )
        };
        if list && !self.lp.plainSums {
            for (&j, &t) in to.iter().zip(term) {
                let y = &mut y[j];
                let t = *y + t;
                *y = if t == 0.0 { MARK } else { t };
            }
        } else {
            for (&j, &t) in to.iter().zip(term) {
                y[j] += t;
            }
        }
        // Few terms: their columns in the order of the first term of each. The
        // other terms of a column find the zero that the first one leaves
        let from = if list { to } else { &self.nbl[..self.nnb] };
        let mut end = 0;
        for &j in from {
            let v = std::mem::replace(&mut y[j], 0.0);
            jx[end] = j.var();
            va[end] = v;
            end += not_tiny(v.to_bits()) as usize;
        }
        // The slack of an active row is nonbasic, at Z, or at an active position,
        // below Z. The row of a leaving slack comes after rho.nk: that is basic
        for &p in ix.part(0..*nk) {
            let j = row[p].slack(self.n);
            jx[end] = j;
            va[end] = a[p];
            end += (pos[j] >= self.Z) as usize;
        }
        self.nt = end;
    }
    /// The first part of the ratio test. The candidates have an alpha above Ta and
    /// a dual value that goes towards zero, both in the direction of mv. Puts
    /// those that the step may pass into cand, group by group: all within the
    /// largest step that keeps the dual values of the ones that are left above
    /// -dtol. Group g begins at grpv[g]. Takes groups until left is negative,
    /// which each candidate lowers by alpha times its range, and returns their
    /// number. If left is infinite, it is NaN after a candidate without a bound:
    /// that one can't be passed either
    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    pub fn groups(&mut self, sg: f64, Ta: f64, left: &mut f64) -> usize {
        self.grpv[0] = 0;
        if self.fewTaken && self.first_group(sg, Ta, left) {
            // the same, but faster
            self.fewTaken = self.grpv[1] as usize <= self.nt / 16;
            return (self.grpv[1] > 0) as usize;
        }
        // SAFETY: P. The lists of candidates have more places than there are variables, and hit has their places
        let (mut a, mut dj, mut var, mut hit, mut C, mv, d, lo, up) = unsafe {
            (
                SureMut::<usize, _>::new(&mut self.ca), SureMut::<usize, _>::new(&mut self.cd),
                SureMut::<usize, _>::new(&mut self.cj), SureMut::<usize, _>::new(&mut self.at),
                SureMut::<usize, _>::new(&mut self.cand), Sure::<Var, _>::new(self.mv.raw()),
                Sure::<Var, _>::new(self.d.raw()), Sure::<Var, _>::new(self.lo.raw()),
                Sure::<Var, _>::new(self.up.raw()),
            )
        };
        let grp = &mut self.grpv[..];
        let mut slope = *left;
        let (mut cn, mut ng) = (0, 0);

        // The candidates. The sign of alpha is as good as random, so that no
        // branch depends on it
        const DIR: [f64; 4] = [-1.0, 0.0, 1.0, 1.0];
        let dirsg = [-sg, 0.0, sg, sg];
        let mut nc = 0;
        for (&j, &t) in self.tj[..self.nt].iter().zip(&self.ta) {
            let mj = mv[j];
            let h = (mj + 1) as usize & 3;
            let mut al = t * dirsg[h];
            let mut dual = d[j] * DIR[h];
            if mj == 2 {
                al = al.abs();
                dual = 0.0;
            }
            a[nc] = al;
            dj[nc] = dual;
            var[nc] = j;
            nc += (al > Ta) as usize;
        }
        let mut from = 0; // hit[from..cn): where the last group was
        let mut first = true;
        while cn < nc && slope >= 0.0 {
            let mut step = INF;
            let mut kn = usize::MAX;
            let mut num = cn;
            for k in from..nc {
                if !(dj[k] <= step * a[k]) {
                    continue;
                }
                hit[num] = k as i32; // the step only shrinks: all within it are here
                num += 1;
                let rel = dj[k] + self.dtol;
                if rel < step * a[k] {
                    step = rel / a[k];
                    kn = k;
                }
            }
            if kn == usize::MAX {
                break;
            }
            macro_rules! take {
                ($k:expr) => {{
                    let k = $k;
                    let j = var[k];
                    let range = up[j] - lo[j];
                    C[cn] = Cand { a: a[k], dj: dj[k], range, j };
                    slope -= range * a[k];
                    hit[cn] = k as i32;
                    cn += 1;
                    a[k] = f64::NAN; // no scan finds it again
                }};
            }
            if first {
                for i in 0..num {
                    let k = hit[i] as usize;
                    if dj[k] <= step * a[k] {
                        take!(k);
                    }
                }
            } else {
                // The entries in front move to the places of the last group, as if
                // swapped with it: their order decides ties. The one that set the
                // step is taken even if rounding leaves it outside
                while from < cn {
                    let k = hit[from] as usize;
                    a[k] = a[from];
                    dj[k] = dj[from];
                    var[k] = var[from];
                    if kn == from {
                        kn = k;
                    }
                    from += 1;
                }
                for k in from..nc {
                    if dj[k] <= step * a[k] || k == kn {
                        take!(k);
                    }
                }
            }
            if cn > from {
                ng += 1;
                grp[ng] = cn as i32;
            }
            first = false;
        }
        self.fewTaken = ng < 2 && cn <= self.nt / 16;
        *left = slope;
        ng
    }
    /// Most ratio tests end in the first group and take few candidates of many.
    /// The step only shrinks, so that few are within it when this scan meets them,
    /// and the others need no place in a list. If another group may follow, this
    /// returns false and leaves slope as it was. A test that takes many candidates
    /// or groups is slower this way: the next one then goes without this scan
    #[allow(unsafe_code)] // see sure.rs
    fn first_group(&mut self, sg: f64, Ta: f64, slope: &mut f64) -> bool {
        // A fixed variable is no candidate. A free one is at an alpha of any sign,
        // with a dual value of zero
        const DIR: [f64; 4] = [-1.0, f64::NAN, 1.0, 0.0];
        // SAFETY: P. The lists of candidates have more places than there are variables
        let (mut a, mut dj, mut var, mv, d) = unsafe {
            (
                SureMut::<usize, _>::new(&mut self.ca), SureMut::<usize, _>::new(&mut self.cd),
                SureMut::<usize, _>::new(&mut self.cj), Sure::<Var, _>::new(self.mv.raw()),
                Sure::<Var, _>::new(self.d.raw()),
            )
        };
        let mut nc = 0;
        // Not infinite, so that a product with zero is zero
        let mut step = f64::MAX;
        let mut meet = |j: Var, t: f64, step: &mut f64| {
            let mj = mv[j];
            let dir = DIR[(mj + 1) as usize & 3];
            let al = if mj == 2 { t.abs() } else { t * dir * sg };
            let dual = d[j] * dir;
            if !(al > Ta) || !(dual <= *step * al) {
                return;
            }
            a[nc] = al;
            dj[nc] = dual;
            var[nc] = j;
            nc += 1;
            let rel = dual + self.dtol;
            if rel < *step * al {
                *step = rel / al;
            }
        };
        let (twos, last) = self.tj[..self.nt].as_chunks::<2>();
        let (row, last_row) = self.ta[..self.nt].as_chunks::<2>();
        let mut limit = step * sg;
        for (j, t) in twos.iter().zip(row) {
            // true wherever meet() keeps one, and at a free variable: 0 <= 0
            let near = |l: usize| {
                let j = j[l];
                let side = DIR[(mv[j] + 1) as usize & 3];
                d[j] * side <= t[l] * side * limit
            };
            if near(0) | near(1) {
                meet(j[0], t[0], &mut step);
                meet(j[1], t[1], &mut step);
                limit = step * sg;
            }
        }
        for (&j, &t) in last.iter().zip(last_row) {
            meet(j, t, &mut step);
        }
        let mut rest = *slope;
        let mut cn = 0;
        for ((&a, &dj), &j) in a.part(0..nc).iter().zip(&*dj.part(0..nc)).zip(&*var.part(0..nc)) {
            if dj <= step * a {
                let range = self.up[j] - self.lo[j];
                self.cand[cn] = Cand { a, dj, range, j };
                rest -= range * a;
                cn += 1;
            }
        }
        if nc > 0 && !(rest < 0.0) {
            return false;
        }
        *slope = rest;
        self.grpv[1] = cn as i32;
        true
    }
    /// The entries on the slack rows of the columns at the active positions of v,
    /// counted until there are enough
    fn slack_entries(&self, v: &NodeVec, enough: i64) -> i64 {
        let f = &self.f;
        let (from, to) = (f.ss.raw(), &f.se.raw()[..f.ss.len()]);
        let len = |p: Pos| (to[p.at()] - from[p.at()]) as i64;
        let mut sum = 0;
        if 2 * v.nk > f.na {
            let parts = v.a.raw()[..f.na].chunks(64).zip(to.chunks(64)).zip(from.chunks(64));
            for ((a, to), from) in parts {
                if sum >= enough {
                    break;
                }
                let mut some = 0;
                for ((&a, &to), &from) in a.iter().zip(to).zip(from) {
                    some += if a != 0.0 { to - from } else { 0 };
                }
                sum += some as i64;
            }
        } else {
            for ix in v.ix[..v.nk].chunks(64) {
                if sum >= enough {
                    break;
                }
                sum += ix.iter().map(|&p| len(p)).sum::<i64>();
            }
        }
        sum
    }
    /// steepest-edge solve on rho, on the slack rows only where aq is nonzero;
    /// then primal values and weights
    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    fn dse_and_update(&mut self, alpha: f64, thp: f64, wr: f64) {
        let dense = self.s.use_stream(&self.f, self.densT); // as ftran decides
        std::mem::swap(&mut self.rho, &mut self.tau);
        self.s.ftran(&mut self.f, &mut self.tau, &mut self.densT);
        let (na, m, cap) = (self.f.na, self.m, self.CAP);
        let aq_nk = self.aq.nk;
        let num = self.aq.nz - aq_nk;
        let mut by_row = 0i64;
        for &p in &self.aq.ix[aq_nk..self.aq.nz] {
            by_row += self.r.passive(&self.lp, p.home_row(cap)).len() as i64;
        }
        let by_col = self.slack_entries(&self.tau, by_row);

        let plain = self.lp.plainSums;
        let (kai, nw) = (-2.0 / alpha, wr / (alpha * alpha));
        let aq = &self.aq;
        let active = Listed(&aq.ix[..aq_nk]);
        let rows = &aq.ix[aq_nk..aq.nz];
        let slack = Listed(rows);
        let t = self.tau.a.cut();
        // The order of the infeasible rows decides ties
        if aq.ascending && 2 * aq_nk > na {
            // SAFETY: P, V
            unsafe { self.b.step(na, All, All, aq.a.raw(), All, t.raw(), thp, nw, kai) };
        } else {
            // SAFETY: P, V
            unsafe { self.b.step(aq_nk, active, active, aq.a.raw(), active, t.raw(), thp, nw, kai) };
        }
        if by_row <= by_col {
            let sum = &mut self.ta[..num];
            let (r, lp) = (&self.r, &*self.lp);
            // SAFETY: R, P, V. A basic column has a position with a value, and one that is not basic has Z, below CAP
            let (entries, pos, t) = unsafe {
                (
                    Pairs::new(&r.ri, &r.rv), Sure::<Var, _>::new(self.pos.raw()), Sure::<Pos, _>::new(t.raw()),
                )
            };
            for (sum, &p) in sum.iter_mut().zip(rows) {
                let mut v = t[p];
                let (fours, last) = entries.fours(r.passive(lp, p.home_row(cap)));
                for (j, a) in fours {
                    for l in 0..4 {
                        v -= a[l] * t[pos[j[l].var()]];
                    }
                }
                for (j, a) in last {
                    v -= a * t[pos[j.var()]];
                }
                *sum = v;
            }
            // SAFETY: P, V
            unsafe { self.b.step(num, slack, All, &aq.sl, All, sum, thp, nw, kai) };
            for &p in &self.s.sbuf[..self.s.nsl] {
                self.tau.a[p] = 0.0;
            }
        } else {
            // zeroing all slack rows costs less than a list of the rows, unless
            // the columns have few entries
            let list = !plain || m as i64 > 4 * by_col;
            let mut num_listed = 0;
            if list {
                num_listed = self.s.slack_rows(&self.f, &mut self.tau, plain);
            } else {
                let stream = dense
                    && ((self.f.stop_ + 10 * self.f.er.len()) as i64)
                        < by_col + 10 * self.tau.nk as i64;
                self.s.slack_sums(&self.f, &mut self.tau, stream);
            }
            let t = &mut self.tau.a;
            // SAFETY: P, V
            unsafe { self.b.step(num, slack, All, &aq.sl, NotTiny(rows), t.raw(), thp, nw, kai) };
            if !list {
                t.raw_mut()[cap..cap + m].fill(0.0);
            }
            for &p in &self.s.sbuf[..num_listed] {
                t[p] = 0.0;
            }
        }
        self.tau.clear_active(na);
    }
    #[inline(never)] // see run()
    #[allow(clippy::too_many_arguments)]
    pub fn basis_change(
        &mut self,
        r: Pos,
        q: Var,
        bound: f64,
        thp: f64,
        alpha: f64,
        wr: f64,
        at_lower: bool,
    ) {
        let p = self.bv[r];
        let np = self.update_factor(r, alpha);
        self.x[p] = bound;
        self.pos[p] = self.Z;
        self.mv[p] = if self.lo[p] == self.up[p] { 0 } else if at_lower { 1 } else { -1 };
        self.place(np, q);
        self.mv[q] = 0;
        self.b.xb[np] = self.x[q] + thp;
        self.b.w[np] = wr / (alpha * alpha);
        self.b.set_inf(np);
        self.new_column(np, q);
        self.set_active(p);
        self.set_active(q);
        self.aq.clear_active(self.f.na);
    }

    fn fresh_dual(&self, j: Col, cj: f64) -> f64 {
        let mut v = cj;
        let entries = entries(&self.lp.cs, j);
        for (&i, &a) in self.lp.ci[entries.clone()].iter().zip(&self.lp.cv[entries]) {
            let s = i.slack(self.n);
            v += a * (self.d[s] - self.c[s]);
        }
        v
    }
    /// the costs in force are not the true ones
    pub fn off_cost(&self) -> bool {
        self.perturbed || self.shifted > self.shiftTol
    }
    /// valid bound for the true costs from the current duals
    fn true_bound(&self) -> f64 {
        let (n, N, none) = (self.n, self.N, self.Z);
        let c0 = &self.lp.c0;
        let mut s = self.offset;
        let is_fixed = |j: Col| self.pos[j.var()] == none && self.nbp[j] < 0;
        if !self.off_cost() {
            for &j in &self.nbl[..self.nnb] {
                s += self.d[j.var()] * self.x[j.var()];
            }
            for j in Var::range(n..N) {
                s += if self.pos[j] == none { self.d[j] * self.x[j] } else { 0.0 };
            }
            for j in Col::first(n) {
                let x = self.x[j.var()];
                if is_fixed(j) && x != 0.0 {
                    s += self.fresh_dual(j, self.c[j.var()]) * x;
                }
            }
            return s;
        }
        for j in Var::first(N) {
            let mut dj = self.d[j];
            if j.col(n).is_some_and(is_fixed) {
                continue;
            }
            dj -= self.c[j] - c0[j];
            if dj.abs() < 1e-13 {
                continue;
            }
            s += dj * if dj > 0.0 { self.lo[j] } else { self.up[j] };
        }
        for j in Col::first(n) {
            let x = self.x[j.var()];
            if is_fixed(j) && x != 0.0 {
                s += self.fresh_dual(j, c0[j.var()]) * x;
            }
        }
        s
    }
    pub fn perturb(&mut self) {
        self.perturbed = true;
        let mut big = 0.0;
        for c in &self.lp.c0.raw()[..self.n] {
            big = smax(big, c.abs());
        }
        let base = 5e-7 * if big > 100.0 { big.sqrt().sqrt() } else { 1.0 };
        for j in Var::first(self.N) {
            if self.pos[j] != self.Z || self.mv[j] == 0 || self.mv[j] == 2 {
                continue;
            }
            let e = (1.0 + self.lp.c0[j].abs())
                * base
                * (1.0 + self.rnd())
                * if j.is_slack(self.n) { 1e-1 } else { 1.0 };
            let e = self.mv[j] as f64 * e;
            self.c[j] += e;
            self.d[j] += e;
            self.z += e * self.x[j];
        }
    }

    /// Adds the pivotal row times `by` to the duals: d + x * -t has the bits of d - t * x
    #[inline(never)] // see run()
    #[allow(unsafe_code)] // see sure.rs
    fn step_duals(&mut self, by: f64) {
        // SAFETY: P
        let mut d = unsafe { SureMut::<Var, _>::new(self.d.raw_mut()) };
        let (js, last) = self.tj[..self.nt].as_chunks::<4>();
        let (ts, last_ts) = self.ta[..self.nt].as_chunks::<4>();
        for (j, t) in js.iter().zip(ts) {
            for l in 0..4 {
                d[j[l]] += t[l] * by;
            }
        }
        for (&j, &t) in last.iter().zip(last_ts) {
            d[j] += t * by;
        }
    }

    /// itlim is 100000 by default
    pub fn solve(&mut self, itlim: i32) -> i32 {
        let (mut it, mut stall, mut cleanups) = (0, 0, 0);
        let mut next_check = self.cutoff;
        loop {
            if self.stopped() {
                return kStopped;
            }
            if self.f.nup >= self.maxup && !self.refactor_now() {
                return kFail;
            }
            HighsWorkClock::add(Cost::kNodeLpIteration, 1);
            it += 1;
            if it - 1 > itlim {
                self.output(false, 0.0);
                return kIter;
            }

            let mut wr = 0.0;
            let r = loop {
                let Some(r) = self.b.choose_row() else { break None };
                self.keep();
                wr = self.btran(r);
                let old = std::mem::replace(&mut self.b.w[r], wr);
                if old >= 0.25 * wr {
                    break Some(r);
                }
                self.rho.clear();
            };
            let Some(r) = r else {
                if self.off_cost() {
                    cleanups += 1;
                    if cleanups > 8 {
                        return kFail;
                    }
                    let s = self.primal(0.0, 0.0, 0.0, 5000);
                    if s == 1 {
                        stall = 0;
                        continue;
                    }
                    if s < 0 {
                        return kFail;
                    }
                }
                self.output(false, 0.0);
                return if self.finite() { kOpt } else { kFail };
            };
            let below = self.b.xb[r] < self.b.lb[r];
            let bound = if below { self.b.lb[r] } else { self.b.ub[r] };
            let delta = self.b.xb[r] - bound;
            let sg = if below { -1.0 } else { 1.0 };
            self.price();

            let nup = self.f.nup;
            let Ta = if nup < 10 { 1e-9 } else if nup < 20 { 3e-8 } else { 1e-6 };
            let mut slope = delta.abs();
            let ng = self.groups(sg, Ta, &mut slope);
            let cn = self.grpv[ng] as usize;
            let tol = self.b.ptb[r];
            if cn == 0 || slope > tol {
                let mut room = 0.0;
                for (&j, &t) in self.tj[..self.nt].iter().zip(&self.ta) {
                    let al = t * sg;
                    let a = if self.mv[j] == 2 { al.abs() } else { al * self.mv[j] as f64 };
                    if a > 1e-11 && a <= Ta {
                        room += a * (self.up[j] - self.lo[j]);
                    }
                }
                if slope > tol + room {
                    self.its += 1;
                    self.cutRow = Some(r);
                    self.set_ray(r, below);
                    self.rho.clear();
                    return kInfeas;
                }
                self.rho.clear();
                if nup == 0 || !self.refactor_now() {
                    return kFail;
                }
                continue;
            }
            let C = &self.cand[..cn];
            let mut amax = 0.0;
            for c in C {
                amax = smax(amax, c.a);
            }
            let fin = smin(0.1 * amax, 1.0);
            let mut bi = usize::MAX;
            let mut g0 = 0;
            for gg in (0..ng).rev() {
                let mut bm = 0.0;
                let mut bb = usize::MAX;
                let group = range(&self.grpv, gg);
                for k in group.clone() {
                    if C[k].a > bm {
                        bm = C[k].a;
                        bb = k;
                    }
                }
                if bm > fin {
                    bi = bb;
                    g0 = group.start;
                    break;
                }
            }
            if bi == usize::MAX {
                for (k, c) in C.iter().enumerate() {
                    if c.a == amax {
                        bi = k;
                    }
                }
                g0 = 0;
            }
            let entering = C[bi];
            let q = entering.j;
            let mut alphaR = entering.a * sg * self.mv[q] as f64;
            if self.mv[q] == 2 {
                for (&j, &t) in self.tj[..self.nt].iter().zip(&self.ta) {
                    if j == q {
                        alphaR = t;
                    }
                }
            }
            if entering.dj < 0.0 {
                self.shifted += self.d[q].abs();
                self.c[q] -= self.d[q];
                self.d[q] = 0.0;
            }
            let thd = self.d[q] / alphaR;
            if thd == 0.0 {
                g0 = 0;
            }
            let (mut left, mut dz) = (delta.abs(), 0.0);
            for c in &C[..g0] {
                left -= c.a * c.range;
                dz += c.dj * c.range;
            }
            dz += self.d[q] * (left * sg / alphaR);

            if self.z + dz > next_check {
                let z1 = self.true_bound();
                let off = self.off_cost();
                if z1 + (if off { 0.0 } else { dz }) > self.cutoff {
                    self.its += 1;
                    self.cutRow = Some(r);
                    self.output(true, if off { 0.0 } else { thd });
                    if off || thd == 0.0 {
                        self.cutRow = None;
                    }
                    self.rho.clear();
                    return kCut;
                }
                if !off {
                    self.z = z1;
                } else {
                    next_check = self.z + dz + 1e-6 * smax(1.0, self.z.abs());
                }
            }
            if dz <= 1e-9 * smax(1.0, self.z.abs()) {
                stall += 1;
                if stall > 100 && !self.perturbed {
                    self.rho.clear();
                    self.perturb();
                    continue;
                }
            } else if stall > 0 {
                stall -= 1;
            }
            self.aq.nz = 0;
            Self::add_to(&self.lp, &self.rowpos, &mut self.aq, q, 1.0);
            self.s.ftran(&mut self.f, &mut self.aq, &mut self.densA);
            let num = self.s.slack_rows(&self.f, &mut self.aq, self.lp.plainSums);
            let alpha = self.aq.a[r];
            self.s.pack_slacks(&mut self.aq, num);

            if (alpha - alphaR).abs() > 1e-7 * smax(1.0, alpha.abs()) || alpha.abs() < 1e-9 {
                self.aq.clear();
                self.rho.clear();
                if self.f.nup == 0 || !self.refactor_now() {
                    return kFail;
                }
                continue;
            }
            if g0 > 0 {
                self.bf.nz = 0;
                for k in 0..g0 {
                    let Cand { j, range, .. } = self.cand[k];
                    let dx = self.mv[j] as f64 * range;
                    self.x[j] = if self.mv[j] == 1 { self.up[j] } else { self.lo[j] };
                    self.mv[j] = -self.mv[j];
                    Self::add_to(&self.lp, &self.rowpos, &mut self.bf, j, -dx);
                }
                self.move_primal();
            }
            self.step_duals(-thd);
            self.d[q] = 0.0;
            self.d[self.bv[r]] = -thd;

            let thp = (self.b.xb[r] - bound) / alpha;
            self.dse_and_update(alpha, thp, wr);
            self.z += dz;
            self.basis_change(r, q, bound, thp, alpha, wr, below);
            self.its += 1;
        }
    }
    fn set_ray(&mut self, r: Pos, below: bool) {
        let lp = &*self.lp;
        assign_table(&mut self.ray, self.m, 0.0);
        self.rayUnit = lp.unscale(self.bv[r]);
        let sign = if below { 1.0 } else { -1.0 };
        for &p in &self.rho.ix[..self.rho.nz] {
            let i = self.f.rowOf[p];
            self.ray[i] = sign * self.rho.a[p] * lp.srow[i];
        }
    }

    /// What the reduced cost of j costs, for `primal`
    fn dual_cost(&self, j: Var, room: f64, tol: f64, endless: f64) -> f64 {
        let v = if self.mv[j] == 2 { self.d[j].abs() } else { -self.d[j] * self.mv[j] as f64 };
        if room == 0.0 {
            return if v > self.dtol { v } else { 0.0 };
        }
        if !(v > 0.0) {
            return 0.0;
        }
        let (n, scol) = (self.n, &self.lp.scol);
        let range_ = self.up[j] - self.lo[j];
        let pay = |over: f64| if over > 1.0 { 2.0 * room * over } else { 0.0 };
        if range_ < INF {
            let over = v / (5.0 * tol * scol[j].abs());
            return smax(pay(over), v * range_);
        }
        // No bound to pay with. The certificate takes the multiplier of such a
        // row for zero, and that moves the dual values of all columns in it
        let slack = j.is_slack(n);
        let mut over = v / ((if slack { 0.5 * tol } else { endless }) * scol[j].abs());
        let mut size = smax(1.0, self.x[j].abs());
        if slack {
            for e in entries(&self.lp.rs, j.row(n)) {
                let col = self.r.ri[e].var();
                let width = self.up[col] - self.lo[col];
                let a = self.r.rv[e].abs();
                let most = if width < INF { 5.0 * tol } else { endless };
                size += a * if width < INF { width } else { 1.0 };
                over = smax(over, v * a / (most * scol[col]));
            }
        }
        smax(pay(over), v * size)
    }

    /// remove cost shifts from an optimal basis: 0 optimal for the true costs, 1
    /// go on with the dual, -1 failure
    ///
    /// With room, a dual value of the wrong sign counts by what it costs the
    /// bound, itself times the range of its variable. The simplex goes on until
    /// all of them together cost no more than room and each is at most 5 tol in
    /// the units of the LP, or endless if its variable has no bound on that side
    fn primal(&mut self, room: f64, tol: f64, endless: f64, itlim: i32) -> i32 {
        self.keep();
        self.c.clone_from(&self.lp.c0);
        self.perturbed = false;
        self.shifted = 0.0;
        self.compute_duals(room > 0.0);
        let none = self.Z;
        for _ in 0..itlim {
            if self.stopped() {
                return 1; // solve() ends then
            }
            let mut q = None;
            let (mut best, mut all) = (0.0, 0.0);
            let mut look = |j: Var| {
                let v = self.dual_cost(j, room, tol, endless);
                all += v;
                if v > best {
                    best = v;
                    q = Some(j);
                }
            };
            for &j in &self.nbl[..self.nnb] {
                look(j.var());
            }
            for j in Var::range(self.n..self.N) {
                if self.pos[j] == none && self.mv[j] != 0 {
                    look(j);
                }
            }
            let Some(q) = q.filter(|_| !(room > 0.0 && all <= room)) else {
                self.z = self.true_bound();
                return 0;
            };
            if self.f.nup >= self.maxup {
                if !self.refactor_now2() {
                    return -1;
                }
                continue;
            }
            let dir = if self.d[q] < 0.0 { 1.0 } else { -1.0 };
            self.aq.nz = 0;
            Self::add_to(&self.lp, &self.rowpos, &mut self.aq, q, 1.0);
            self.s.ftran(&mut self.f, &mut self.aq, &mut self.densA);
            let num = self.s.slack_rows(&self.f, &mut self.aq, self.lp.plainSums);
            self.s.pack_slacks(&mut self.aq, num);
            let (aq, b) = (&self.aq, &mut self.b);
            let mut tm = INF; // two passes with the feasibility tolerance
            for k in 0..aq.nz {
                let p = aq.ix[k];
                let rt = -dir * aq.at(k);
                if rt > 1e-9 {
                    tm = smin(tm, (b.ub[p] - b.xb[p] + b.ptb[p]) / rt);
                } else if rt < -1e-9 {
                    tm = smin(tm, (b.lb[p] - b.xb[p] - b.ptb[p]) / rt);
                }
            }
            let mut r = None;
            let (mut ba, mut step, mut alpha) = (0.0, INF, 0.0);
            let mut low = false;
            for k in 0..aq.nz {
                let p = aq.ix[k];
                let v = aq.at(k);
                let rt = -dir * v;
                let s = if rt > 1e-9 {
                    (b.ub[p] - b.xb[p]) / rt
                } else if rt < -1e-9 {
                    (b.lb[p] - b.xb[p]) / rt
                } else {
                    continue;
                };
                if s <= tm && rt.abs() > ba {
                    ba = rt.abs();
                    r = Some(p);
                    alpha = v;
                    step = smax(0.0, s);
                    low = rt < 0.0;
                }
            }
            let range = self.up[q] - self.lo[q];
            if step == INF && !(range < INF) {
                self.aq.clear(); // a ray, even if it meets a row
                return -1;
            }
            if step >= range {
                // bound to bound
                for k in 0..aq.nz {
                    let p = aq.ix[k];
                    b.xb[p] -= dir * range * aq.at(k);
                    b.set_inf(p);
                }
                self.x[q] = if self.mv[q] == 1 { self.up[q] } else { self.lo[q] };
                self.mv[q] = -self.mv[q];
                self.aq.clear();
                continue;
            }
            let r = r.unwrap(); // the step is finite, so a position set it
            let wr = self.btran(r);
            self.price();
            let thd = self.d[q] / alpha;
            for (&j, &t) in self.tj[..self.nt].iter().zip(&self.ta) {
                self.d[j] -= thd * t;
            }
            self.d[q] = 0.0;
            self.d[self.bv[r]] = -thd;
            self.dse_and_update(alpha, dir * step, wr);
            let bound = if low { self.b.lb[r] } else { self.b.ub[r] };
            self.basis_change(r, q, bound, dir * step, alpha, wr, low);
            self.its += 1;
            if self.infeasible() {
                for j in Var::first(self.N) {
                    if self.pos[j] == none {
                        let nx = self.side(j);
                        if nx != self.x[j] {
                            self.x[j] = nx;
                        }
                    }
                }
                self.compute_primal();
                return 1;
            }
        }
        -1
    }
    fn infeasible(&mut self) -> bool {
        self.b.nil > 0 && self.b.choose_row().is_some()
    }
    /// Goes on from an optimal basis until the dual values of the wrong sign cost
    /// the bound no more than room. Within the tolerance a small one can still
    /// cost much, if its variable has a wide range. Returns kFail if the basis has
    /// no factor, and kIter if most iterations lead to no answer
    pub fn sharpen(&mut self, room: f64, tol: f64, endless: f64, most: i32) -> i32 {
        let end = self.its + most as i64;
        if !self.refactor_now2() {
            return kFail;
        }
        self.refine_primal();
        for _ in 0..4 {
            let before = self.its;
            let left = (end - self.its) as i32;
            if left <= 0 {
                return kIter;
            }
            let mut next =
                if self.infeasible() { 1 } else { self.primal(room, tol, endless, left) };
            if next < 0 {
                return kIter;
            }
            if next == 0 {
                if self.its == before {
                    break; // the values are fresh
                }
                self.compute_primal();
                self.refine_primal();
                if self.infeasible() {
                    next = 1;
                }
            }
            if next == 1 {
                let status = self.solve(((end - self.its) as i32).max(1));
                if status != kOpt {
                    return if status == kFail { kIter } else { status };
                }
                self.compute_primal();
                self.refine_primal();
            }
        }
        self.output(false, 0.0);
        if self.finite() { kOpt } else { kIter }
    }
    /// The same for a cutoff: on with the dual simplex, with a small tolerance and
    /// to the end of the LP, since duals that reach the cutoff didn't prove it
    pub fn sharpen_dual(&mut self, tol: f64, most: i32) -> i32 {
        let (usual, limit) = (self.dtol, self.cutoff);
        self.dtol = tol;
        self.cutoff = INF;
        let ok = self.refactor_now();
        let status = if ok { self.solve(most) } else { kFail };
        self.dtol = usual;
        self.cutoff = limit;
        if ok && status == kFail { kIter } else { status }
    }

    /// row of the inverse of the unscaled basis for a basic structural variable:
    /// out(row, value)
    pub fn inverse_row(&mut self, v: Var, mut out: impl FnMut(Row, f64)) {
        self.btran(self.pos[v]);
        let lp = &*self.lp;
        let unscale = lp.unscale(v);
        for &p in &self.rho.ix[..self.rho.nz] {
            let i = self.f.rowOf[p];
            out(i, self.rho.a[p] * lp.srow[i] * unscale);
        }
        self.rho.clear();
    }
    /// The change of the row multipliers that lowers the reduced cost of each
    /// basic variable v by reduction(v, place), where place is its position. All
    /// values are without scaling. The reduced cost of a slack is minus the
    /// multiplier of its row. out(row, value) gets the change
    pub fn correct_duals(
        &mut self,
        mut reduction: impl FnMut(Var, Pos) -> f64,
        mut out: impl FnMut(Row, f64),
    ) {
        let na = self.f.na;
        let y = &mut self.tau.a;
        for p in Pos::first(na) {
            let v = self.bv[p];
            y[p] = reduction(v, p) * self.lp.scol[v];
        }
        solve_duals(&self.f, y.cut_mut());
        for p in Pos::first(na) {
            let i = self.f.rowOf[p];
            out(i, y[p] * self.lp.srow[i]);
            y[p] = 0.0;
        }
    }
    /// Whether a double holds all values and reduced costs. If each of some free
    /// columns is a large multiple of another one, then they can grow beyond that,
    /// and no comparison with a bound shows it
    fn finite(&self) -> bool {
        let mut beyond = false;
        for (x, d) in self.ox.raw()[..self.N].iter().zip(&self.d.raw()[..self.N]) {
            beyond |= !(x.abs() < INF) | !(d.abs() < INF);
        }
        !beyond
    }
    /// what a MIP reads after a node LP: column values, row activities and row
    /// duals (unscaled). NodeLpHook gets the reduced costs from the row duals
    fn output(&mut self, cut: bool, thd: f64) {
        let (n, m, N, cap) = (self.n, self.m, self.N, self.CAP);
        let lp = &*self.lp;
        let (x, scol) = (&self.x.raw()[..n], &lp.scol.raw()[..n]);
        for ((o, x), s) in self.ox.raw_mut()[..n].iter_mut().zip(x).zip(scol) {
            *o = x * s;
        }
        for i in Row::first(m) {
            let j = i.slack(n);
            let v = if self.rowpos[i].is_home(cap) { self.b.xb[i.home(cap)] } else { self.x[j] };
            self.ox[j] = v * lp.scol[j];
            self.od[j] = -self.d[j] * lp.srow[i];
        }
        for p in Pos::first(self.f.na) {
            let v = self.bv[p];
            self.ox[v] = self.b.xb[p] * lp.scol[v];
        }
        if cut {
            for (&j, &t) in self.tj[..self.nt].iter().zip(&self.ta) {
                if j.is_slack(n) {
                    self.od[j] = -(self.d[j] - thd * t) * lp.srow[j.row(n)];
                }
            }
            if let Some(j) = self.cutRow.map(|r| self.bv[r]).filter(|j| j.is_slack(n)) {
                self.od[j] = thd * lp.srow[j.row(n)];
            }
        }
        if self.off_cost() {
            for j in Var::range(n..N) {
                self.od[j] += (self.c[j] - lp.c0[j]) * lp.srow[j.row(n)];
            }
        }
    }
}
