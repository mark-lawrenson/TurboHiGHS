//! Port of `highs/mip/HighsNodeLu.h`: LU factors of a basis for HighsNodeLp,
//! without its slack rows.
//!
//! The pivots, their order, the numbers and the order of the entries are those
//! of HFactor::build with its default settings, to the last bit. HFactor gives
//! every basic slack a pivot of its own and lets it take part in each pass over
//! the rows. No decision depends on these pivots, since a row that has one is
//! out of the count of every column, so that they are left out here:
//!
//! - Unit columns and singletons (buildSimple, 1 and 2). Each pass visits the
//!   columns in the same order. After the first, a column is read again only if
//!   a row became a singleton or one of two open rows of the column has pivoted.
//! - The rest by Markowitz pivots (buildSimple, 3, and buildKernel), with rows
//!   and columns renumbered in the order in which HFactor lists them. All ties
//!   are broken by the order of the count lists and of the entries in a row or a
//!   column, which are kept as HFactor keeps them. The largest value of a column
//!   is found when the search asks for it.
//!
//! A pivot that HFactor defers as too small leaves a row or a column without a
//! pivot, so that the basis is singular in the end. This stops at once.

use crate::lp_data::h_const::kHighsTiny;
use crate::mip::highs_node_sure::SureMut;
use crate::mip::highs_node_index::{entries, Col, Cut, CutMut, OpenRow, Place, Pos, Row, Table, Var};
use crate::util::h_factor_const::{kDefaultPivotThreshold, kDefaultPivotTolerance};
use std::ops::Range;

/// `Room::need`: at least `k` entries. Memory only grows, and what is in it stays
#[inline]
fn need<T: Copy + Default>(v: &mut Vec<T>, k: usize) {
    if v.len() < k {
        v.resize(k + k / 2 + 16, T::default());
    }
}


/// By pivot, in the caller's memory: its row, its column, 1 / pivot, where its
/// entries begin in L and U (one more than pivots), and where those on the
/// slack rows begin and end
pub struct Pivots<'a> {
    pub row: CutMut<'a, Pos, Row>,
    pub col: CutMut<'a, Pos, Var>,
    pub inverse: CutMut<'a, Pos, f64>,
    pub l_start: CutMut<'a, Pos, i32>,
    pub u_start: CutMut<'a, Pos, i32>,
    pub s_start: CutMut<'a, Pos, i32>,
    pub s_end: CutMut<'a, Pos, i32>,
}

#[derive(Clone, Copy, Default)]
struct OpenCol {
    begin: i32, // the active entries
    num: i32,
    out: i32, // the entries on pivoted rows, from the last one back
    end: i32,
    next: i32,
    prev: i32,
    least: f64, // of an acceptable pivot, or negative if not known
}

#[derive(Clone, Copy, Default)]
struct RowState {
    begin: i32,
    num: i32,
    room: i32,
    next: i32,
    prev: i32,
    before: i32, // num when the pivot began
    step: Pos,   // the last pivot whose column has an entry in the row
    row: Row,    // of the matrix
}

#[derive(Clone, Copy, Default)]
struct Two {
    a: Row,
    b: Row,
}

trait Linked {
    fn next(&mut self) -> &mut i32;
    fn prev(&mut self) -> &mut i32;
}
impl Linked for OpenCol {
    #[inline(always)]
    fn next(&mut self) -> &mut i32 {
        &mut self.next
    }
    #[inline(always)]
    fn prev(&mut self) -> &mut i32 {
        &mut self.prev
    }
}
impl Linked for RowState {
    #[inline(always)]
    fn next(&mut self) -> &mut i32 {
        &mut self.next
    }
    #[inline(always)]
    fn prev(&mut self) -> &mut i32 {
        &mut self.prev
    }
}

#[inline]
fn link<T: Linked>(head: &mut [i32], list: &mut [T], i: usize, count: i32) {
    let next = head[count as usize];
    *list[i].prev() = -2 - count;
    *list[i].next() = next;
    head[count as usize] = i as i32;
    if next >= 0 {
        *list[next as usize].prev() = i as i32;
    }
}

#[inline]
fn unlink<T: Linked>(head: &mut [i32], list: &mut [T], i: usize) {
    let (prev, next) = (*list[i].prev(), *list[i].next());
    if prev >= 0 {
        *list[prev as usize].next() = next;
    } else {
        head[(-prev - 2) as usize] = next;
    }
    if next >= 0 {
        *list[next as usize].prev() = prev;
    }
}

/// The position of x in a, or its length if x is missing
#[inline]
fn find(a: &[i32], x: i32) -> usize {
    let (fours, rest) = a.as_chunks::<4>();
    for (k, c) in fours.iter().enumerate() {
        let hits = (c[0] == x) as u32
            | ((c[1] == x) as u32) << 1
            | ((c[2] == x) as u32) << 2
            | ((c[3] == x) as u32) << 3;
        if hits != 0 {
            return 4 * k + hits.trailing_zeros() as usize;
        }
    }
    for (k, &y) in rest.iter().enumerate() {
        if y == x {
            return a.len() - rest.len() + k;
        }
    }
    a.len()
}

/// `std::max`
#[inline(always)]
fn smax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

fn least_pivot(v: &[f64]) -> f64 {
    let mut largest = 0.0;
    for &x in v {
        largest = smax(largest, x.abs());
    }
    smax(largest * kDefaultPivotThreshold, kDefaultPivotTolerance)
}

/// of a row whose entries no pivot has met. Equal to no pivot
const NO_PIVOT: Pos = Pos::new(u32::MAX as usize);
const SHIFT: u32 = 40;
const ONE: u64 = 1 << SHIFT;

#[derive(Clone, Default)]
pub struct NodeLu {
    /// The entries of U by column. The index is the pivot of their row
    pub ui: Vec<Pos>,
    /// Those of L. They are written before the pivots of their rows are known:
    /// first with the rows of the matrix, and those from the Markowitz pivots with
    /// the numbers of the open rows. The C++ has one list for both and puts the
    /// pivots in their place
    l_row: Vec<Row>,
    l_open: Vec<OpenRow>,
    pub lv: Vec<f64>,
    pub uv: Vec<f64>,
    pub num_l: usize,
    pub num_u: usize,
    pub num_s: usize,

    // by row: how many columns without a pivot have an entry, and the sum of
    // their numbers below that
    count_: Table<Row, u64>,
    row_bits_: Vec<u64>,
    watch_: Vec<Two>,
    todo_: Vec<i32>,
    // kernel
    c_: Vec<OpenCol>,
    r_: Vec<RowState>,
    ci_: Vec<i32>,
    ri_: Vec<i32>,
    col_head_: Vec<i32>,
    row_head_: Vec<i32>,
    stamp_: Vec<i32>,
    cv_: Vec<f64>,
    multiplier_: Vec<f64>,
}

impl NodeLu {
    pub fn setup(&mut self, num_row: usize) {
        self.count_.vec().clear();
        self.count_.vec().resize(num_row, 0);
        self.row_bits_.clear();
        self.row_bits_.resize(num_row / 64 + 1, 0);
    }

    /// Factorises the columns cols[0..nc) of the matrix on the rows rows[0..nc).
    /// Returns false if they are singular there. at is by row: OPEN for these
    /// rows, which get their pivot instead, and a position from slack on for all
    /// others. si and sv take the entries on the others, with that position as
    /// index. li gets the index of each entry of L, and row_count, which is by
    /// pivot, the number of entries in its row of L. Overwrites cols.
    pub fn build(
        &mut self,
        start: Cut<Col, i32>,
        index: &[Row],
        value: &[f64],
        nc: usize,
        cols: &mut [Col],
        rows: &[Row],
        mut at: CutMut<Row, Place>,
        slack: usize,
        si: &mut [Pos],
        sv: &mut [f64],
        out: &mut Pivots,
        li: &mut Vec<Pos>,
        mut row_count: CutMut<Pos, i32>,
    ) -> bool {
        out.l_start[Pos::new(0)] = 0;
        out.u_start[Pos::new(0)] = 0;
        let cols = &mut cols[..nc];
        let rows = &rows[..nc];
        let mut count = self.count_.cut_mut();
        for &i in rows {
            count[i] = 0;
        }

        // Unit columns pivot at once. The others are counted by row
        let mut k = 0usize;
        let mut num = 0usize;
        let mut nz = 0usize;
        for t in 0..nc {
            let j = cols[t];
            let Range { start: begin, end } = entries(&start, j);
            if end - begin == 1 && value[begin] == 1.0 && at[index[begin]] == Place::OPEN {
                let i = index[begin];
                let p = Pos::new(k);
                at[i] = p.place();
                out.row[p] = i;
                out.col[p] = j.var();
                out.inverse[p] = 1.0;
                out.s_start[p] = 0;
                out.s_end[p] = 0;
                k += 1;
                let p = Pos::new(k);
                out.l_start[p] = 0;
                out.u_start[p] = 0;
                continue;
            }
            let key = ONE + num as u64;
            for &i in &index[begin..end] {
                // The rows of basic slacks are counted too and never read, so
                // that their count can wrap
                let c = &mut count[i];
                *c = c.wrapping_add(key);
            }
            nz += end - begin;
            cols[num] = j;
            num += 1;
        }
        for &i in rows {
            if at[i].is_open() && count[i] >> SHIFT == 1 {
                at[i] = Place::SINGLE;
            }
        }

        need(&mut self.l_row, nz + 1);
        need(&mut self.ui, nz + 1);
        need(&mut self.lv, nz + 1);
        need(&mut self.uv, nz + 1);
        need(&mut self.watch_, num);
        need(&mut self.todo_, num);
        let (mut nl, mut nu, mut ns) = (0usize, 0usize, 0usize);
        let mut left = num;
        {
            let l_row = &mut self.l_row[..];
            let ui = &mut self.ui[..];
            let lv = &mut self.lv[..];
            let uv = &mut self.uv[..];
            let watch = &mut self.watch_[..num];
            let todo = &mut self.todo_[..num];
            let mut first = true;
            while left > 0 {
                let mut keep = 0;
                for i in 0..left {
                    let t = if first { i } else { todo[i] as usize };
                    if !first
                        && at[watch[t].a] == Place::OPEN
                        && at[watch[t].b] == Place::OPEN
                    {
                        todo[keep] = t as i32;
                        keep += 1;
                        continue;
                    }
                    // Write the entries behind those of the factors, as if this
                    // were a pivot
                    let j = cols[t];
                    let Range { start: begin, end } = entries(&start, j);
                    let len = end - begin;
                    let (mut end_l, mut end_u, mut end_s) = (0usize, 0usize, 0usize);
                    {
                        // Each of the three gets every entry, since which one it is
                        // can't be foreseen. Only one keeps it, and the others are
                        // overwritten
                        let (l_row, lv) = (&mut l_row[nl..nl + len], &mut lv[nl..nl + len]);
                        let (ui, uv) = (&mut ui[nu..nu + len], &mut uv[nu..nu + len]);
                        let (si, sv) = (&mut si[ns..ns + len], &mut sv[ns..ns + len]);
                        for (&i_row, &v) in index[begin..end].iter().zip(&value[begin..end]) {
                            let p = at[i_row];
                            l_row[end_l] = i_row;
                            lv[end_l] = v;
                            ui[end_u] = p.pos_if_any();
                            uv[end_u] = v;
                            si[end_s] = p.pos_if_any();
                            sv[end_s] = v;
                            end_l += p.is_open() as usize;
                            end_u += p.is_active(slack) as usize;
                            end_s += p.is_home(slack) as usize;
                        }
                    }
                    let (na, u, s) = (nl + end_l, nu + end_u, ns + end_s);
                    if na == nl {
                        return false;
                    }
                    let mut e = nl;
                    if na - nl > 1 {
                        while e < na && at[l_row[e]] != Place::SINGLE {
                            e += 1;
                        }
                        if e == na {
                            watch[t].a = l_row[nl];
                            watch[t].b = l_row[nl + 1];
                            todo[keep] = t as i32;
                            keep += 1;
                            continue;
                        }
                    }
                    let i_row = l_row[e];
                    let inverse = 1.0 / lv[e];
                    if na - nl > 1 {
                        for f in nl..na {
                            if f == e {
                                continue;
                            }
                            let r = l_row[f];
                            l_row[nl] = r;
                            lv[nl] = lv[f] * inverse;
                            nl += 1;
                            let c = &mut count[r];
                            *c -= ONE + t as u64;
                            if *c >> SHIFT == 1 {
                                at[r] = Place::SINGLE;
                                watch[(*c & (ONE - 1)) as usize].a = r;
                            }
                        }
                    }
                    let p = Pos::new(k);
                    at[i_row] = p.place();
                    out.row[p] = i_row;
                    out.col[p] = j.var();
                    out.inverse[p] = inverse;
                    out.s_start[p] = ns as i32;
                    ns = s;
                    out.s_end[p] = ns as i32;
                    k += 1;
                    let p = Pos::new(k);
                    out.l_start[p] = nl as i32;
                    nu = u;
                    out.u_start[p] = nu as i32;
                }
                if keep == left {
                    break;
                }
                left = keep;
                first = false;
            }
        }
        let nl0 = nl;
        self.num_l = nl;
        self.num_u = nu;
        self.num_s = ns;
        if left > 0
            && !self.kernel(start, index, value, left, k, cols, rows, &mut at, slack, si, sv, out)
        {
            return false;
        }
        // L was written before the pivots of its rows were known
        row_count.raw_mut()[..nc].fill(0);
        li.clear();
        li.reserve(self.num_l);
        for &i in &self.l_row[..nl0] {
            let p = at[i].pos();
            li.push(p);
            row_count[p] += 1;
        }
        for &r in &self.l_open[..self.num_l - nl0] {
            let p = self.r_[r.at()].step;
            li.push(p);
            row_count[p] += 1;
        }
        true
    }

    #[allow(unsafe_code)]
    fn kernel(
        &mut self,
        start: Cut<Col, i32>,
        index: &[Row],
        value: &[f64],
        nk: usize,
        mut k: usize,
        cols: &[Col],
        rows: &[Row],
        at: &mut CutMut<Row, Place>,
        slack: usize,
        si: &mut [Pos],
        sv: &mut [f64],
        out: &mut Pivots,
    ) -> bool {
        let NodeLu {
            l_open, ui, lv, uv, num_l, num_u, num_s, count_, row_bits_, todo_, c_, r_, ci_, ri_,
            col_head_, row_head_, stamp_, cv_, multiplier_, ..
        } = self;
        let nl0 = *num_l; // the entries from here on are in l_open
        let mut at = at.cut_mut();
        let todo = &todo_[..nk];
        let (mut nl, mut nu, mut ns) = (*num_l, *num_u, *num_s);

        // Number the open rows in increasing order
        need(r_, nk + 1);
        need(c_, nk);
        need(row_head_, nk + 1);
        need(col_head_, nk + 1);
        let R = &mut r_[..nk + 1];
        let C = &mut c_[..nk];
        let row_head = &mut row_head_[..nk + 1];
        let col_head = &mut col_head_[..nk + 1];
        row_head.fill(-1);
        col_head.fill(-1);
        let bits = &mut row_bits_[..];
        for &i in rows {
            if at[i].is_open() {
                bits[i.at() >> 6] |= 1 << (i.at() & 63);
            }
        }
        let mut r_top = 0usize;
        let mut q = 0usize;
        for w in 0..bits.len() {
            while bits[w] != 0 {
                let i = Row::new(w * 64 + bits[w].trailing_zeros() as usize);
                bits[w] &= bits[w] - 1;
                let num = (count_[i] >> SHIFT) as i32;
                if num == 0 {
                    bits.fill(0);
                    return false;
                }
                R[q].row = i;
                R[q].begin = r_top as i32;
                R[q].num = 0;
                R[q].room = 2 * num;
                R[q].step = NO_PIVOT;
                r_top += 2 * num as usize;
                link(row_head, R, q, num);
                at[i] = Place::numbered(OpenRow::new(q));
                q += 1;
            }
        }
        R[nk].begin = r_top as i32;
        R[nk].num = 0;
        need(ri_, r_top + 4);

        let mut c_top = 0usize;
        for &t in todo {
            c_top += 2 * entries(&start, cols[t as usize]).len();
        }
        need(ci_, c_top + 4);
        need(cv_, c_top + 4);
        c_top = 0;
        for c in 0..nk {
            let mut p = c_top;
            let column = entries(&start, cols[todo[c] as usize]);
            for (&i_row, &v) in index[column.clone()].iter().zip(&value[column]) {
                // No branch on whether the row is open, which can't be foreseen.
                // An entry of another row goes to the empty row at the end
                let i = at[i_row];
                let is = i.is_open();
                let X = &mut R[if is { i.open_row().at() } else { nk }];
                ci_[p] = i.open_row().at() as i32;
                cv_[p] = v;
                ri_[(X.begin + X.num) as usize] = c as i32;
                X.num += is as i32;
                p += is as usize;
            }
            let num = (p - c_top) as i32;
            C[c].begin = c_top as i32;
            C[c].num = num;
            c_top += 2 * num as usize;
            C[c].out = c_top as i32;
            C[c].end = c_top as i32;
            C[c].least = -1.0;
            link(col_head, C, c, num);
        }

        need(multiplier_, nk);
        need(stamp_, nk);
        let multiplier = &mut multiplier_[..nk];
        let stamp = &mut stamp_[..nk];
        multiplier.fill(0.0);
        stamp.fill(0);
        // SAFETY: the entries of an open column in ci_, and those of L in l_open, are open rows, numbered below nk
        let (mut multiplier, mut stamp) =
            unsafe { (SureMut::<usize, _>::new(multiplier), SureMut::<usize, _>::new(stamp)) };
        let mut step = 0i32;

        for left in (0..nk).rev() {
            // Search. pe and re are where the pivot is in its column and its row,
            // if that is known
            let mut pc = col_head[1];
            let mut pr = row_head[1];
            let mut pe = -1i32;
            let mut re = -1i32;
            if pc >= 0 {
                pe = C[pc as usize].begin;
                pr = ci_[pe as usize];
            } else if pr >= 0 {
                re = R[pr as usize].begin;
                pc = ri_[re as usize];
            } else {
                // HFactor goes on until it has read enough columns and rows, but
                // takes only a smaller merit than the best. All rows and columns
                // of smaller count are read by now, so that an entry not seen yet
                // has a merit of at least (count - 1)^2, and of (count - 1) *
                // count once all columns of this count are read: stop when the
                // best is no larger
                let limit = left.min(8);
                let mut tried = 0usize;
                let mut merit = i64::MAX;
                let mut found = false;
                let mut count = 2usize;
                while !found && count <= nk {
                    let other = count as i64 - 1;
                    if merit <= other * other {
                        break;
                    }
                    let mut c = col_head[count];
                    while c >= 0 {
                        let X = &mut C[c as usize];
                        let begin = X.begin as usize;
                        let values = &cv_[begin..begin + count];
                        if X.least < 0.0 {
                            X.least = least_pivot(values);
                        }
                        let least = X.least;
                        for (e, (&r, &v)) in
                            ci_[begin..begin + count].iter().zip(values).enumerate()
                        {
                            let m = other * (R[r as usize].num as i64 - 1);
                            if m < merit && v.abs() >= least {
                                merit = m;
                                pc = c;
                                pr = r;
                                pe = (begin + e) as i32;
                                re = -1;
                            }
                        }
                        if merit <= other * other || {
                            tried += 1;
                            tried - 1 >= limit && pc >= 0
                        } {
                            found = true;
                            break;
                        }
                        c = X.next;
                    }
                    if merit <= other * (if found { other } else { count as i64 }) {
                        break;
                    }
                    let mut r = row_head[count];
                    while r >= 0 {
                        let begin = R[r as usize].begin as usize;
                        for (e, &c) in ri_[begin..begin + count].iter().enumerate() {
                            let X = &mut C[c as usize];
                            let m = other * (X.num as i64 - 1);
                            if m >= merit {
                                continue;
                            }
                            let (b, num) = (X.begin as usize, X.num as usize);
                            let f = b + find(&ci_[b..b + num], r);
                            if X.least < 0.0 {
                                X.least = least_pivot(&cv_[b..b + num]);
                            }
                            if cv_[f].abs() >= X.least {
                                merit = m;
                                pc = c;
                                pr = r;
                                pe = f as i32;
                                re = (begin + e) as i32;
                            }
                        }
                        if merit <= other * count as i64 || {
                            tried += 1;
                            tried - 1 >= limit && pc >= 0
                        } {
                            found = true;
                            break;
                        }
                        if found {
                            break;
                        }
                        r = R[r as usize].next;
                    }
                    count += 1;
                }
                if pc < 0 {
                    return false;
                }
            }
            let (pc, pr) = (pc as usize, pr as usize);

            // Take the pivot out of its column and its row
            let (p_begin, p_num) = (C[pc].begin as usize, C[pc].num as usize);
            let (q_begin, q_num) = (R[pr].begin as usize, R[pr].num as usize);
            let pe = if pe < 0 {
                p_begin + find(&ci_[p_begin..p_begin + p_num], pr as i32)
            } else {
                pe as usize
            };
            let re = if re < 0 {
                q_begin + find(&ri_[q_begin..q_begin + q_num], pc as i32)
            } else {
                re as usize
            };
            let pivot = cv_[pe];
            if pivot.abs() < kDefaultPivotTolerance {
                return false;
            }
            let n = p_num - 1;
            C[pc].num = n as i32;
            ci_[pe] = ci_[p_begin + n];
            cv_[pe] = cv_[p_begin + n];
            let q_num = q_num - 1;
            R[pr].num = q_num as i32;
            ri_[re] = ri_[q_begin + q_num];
            unlink(col_head, C, pc);
            unlink(row_head, R, pr);

            // The rest of the column goes to L. Each row makes room for the fill
            // that it may get
            let l0 = nl;
            if n > 0 {
                need(l_open, nl + n - nl0);
                need(lv, nl + n);
                for e in p_begin..p_begin + n {
                    let r = ci_[e];
                    let v = cv_[e] / pivot;
                    l_open[nl - nl0] = OpenRow::new(r as usize);
                    lv[nl] = v;
                    nl += 1;
                    multiplier[r as usize] = v;
                    let X = &mut R[r as usize];
                    X.before = X.num;
                    X.step = Pos::new(k);
                    X.num -= 1;
                    let (b, num) = (X.begin as usize, X.num as usize);
                    let row = &mut ri_[b..b + num + 1];
                    row[find(row, pc as i32)] = row[num];
                    if num + q_num > X.room as usize {
                        let room = 2 * (num + q_num);
                        X.room = room as i32;
                        need(ri_, r_top + room + 4);
                        ri_.copy_within(b..b + num, r_top);
                        X.begin = r_top as i32;
                        r_top += room;
                    }
                }
            }

            // The entries above go to U, the last one first
            let k_pos = Pos::new(k);
            out.s_start[k_pos] = ns as i32;
            let j = cols[todo[pc] as usize];
            let Range { start: j_begin, end: j_end } = entries(&start, j);
            let (p_out, p_end) = (C[pc].out as usize, C[pc].end as usize);
            let above = p_end - p_out + j_end - j_begin;
            need(ui, nu + above + 1);
            need(uv, nu + above + 1);
            for (u, &p) in ui[nu..nu + p_end - p_out].iter_mut().zip(&ci_[p_out..p_end]) {
                *u = Pos::new(p as usize); // from out on, ci_ has pivots
            }
            uv[nu..nu + p_end - p_out].copy_from_slice(&cv_[p_out..p_end]);
            nu += p_end - p_out;
            for (&i, &v) in index[j_begin..j_end].iter().zip(&value[j_begin..j_end]).rev() {
                // to both, and only the right one keeps it, as in build()
                let p = at[i];
                si[ns] = p.pos_if_any();
                sv[ns] = v;
                ui[nu] = p.pos_if_any();
                uv[nu] = v;
                ns += p.is_home(slack) as usize;
                nu += p.is_active(slack) as usize;
            }

            // Eliminate from the other columns of the pivot row
            let l_rows = &l_open[l0 - nl0..nl - nl0];
            let l_values = &lv[l0..nl];
            for re in q_begin..q_begin + q_num {
                let c = ri_[re] as usize;
                let X = &mut C[c];
                let before = X.num;
                X.least = -1.0;
                let mut b = X.begin as usize;
                let mut num = X.num as usize - 1;
                let f = b + find(&ci_[b..b + num + 1], pr as i32);
                let u = cv_[f];
                ci_[f] = ci_[b + num];
                cv_[f] = cv_[b + num];
                X.out -= 1;
                ci_[X.out as usize] = k as i32;
                cv_[X.out as usize] = u;
                if n > 0 {
                    if b + num + n > X.out as usize {
                        let (x_out, x_end) = (X.out as usize, X.end as usize);
                        let above = x_end - x_out;
                        let room = 2 * (num + n + above);
                        need(ci_, c_top + room + 4);
                        need(cv_, c_top + room + 4);
                        ci_.copy_within(b..b + num, c_top);
                        cv_.copy_within(b..b + num, c_top);
                        b = c_top;
                        c_top += room;
                        ci_.copy_within(x_out..x_end, c_top - above);
                        cv_.copy_within(x_out..x_end, c_top - above);
                        X.begin = b as i32;
                        X.end = c_top as i32;
                        X.out = (c_top - above) as i32;
                    }
                    let index = &mut ci_[b..b + num + n];
                    let value = &mut cv_[b..b + num + n];
                    let mut small = false;
                    step += 1;
                    if 4 * n <= num + 8 {
                        // few rows: look for each
                        for (&r, &l) in l_rows.iter().zip(l_values) {
                            let r = r.at();
                            let f = find(&index[..num], r as i32);
                            if f == num {
                                continue;
                            }
                            let v = value[f] - u * l;
                            value[f] = v;
                            stamp[r] = step;
                            small |= v.abs() < kHighsTiny;
                        }
                    } else {
                        for (&r, value) in index[..num].iter().zip(&mut value[..num]) {
                            let v = *value - u * multiplier[r as usize];
                            *value = v;
                            stamp[r as usize] = step;
                            small |= v.abs() < kHighsTiny;
                        }
                    }
                    if small {
                        let mut keep = 0;
                        for e in 0..num {
                            let r = index[e];
                            let v = value[e];
                            if v.abs() < kHighsTiny && R[r as usize].step == k_pos {
                                let Y = &mut R[r as usize];
                                Y.num -= 1;
                                let (b, num) = (Y.begin as usize, Y.num as usize);
                                let row = &mut ri_[b..b + num + 1];
                                row[find(row, c as i32)] = row[num];
                            } else {
                                index[keep] = r;
                                value[keep] = v;
                                keep += 1;
                            }
                        }
                        num = keep;
                    }
                    for (&r, &l) in l_rows.iter().zip(l_values) {
                        let r = r.at();
                        if stamp[r] == step {
                            continue;
                        }
                        index[num] = r as i32;
                        value[num] = -u * l;
                        num += 1;
                        let Y = &mut R[r];
                        ri_[(Y.begin + Y.num) as usize] = c as i32;
                        Y.num += 1;
                    }
                }
                X.num = num as i32;
                if num as i32 != before {
                    unlink(col_head, C, c);
                    link(col_head, C, c, num as i32);
                }
            }
            for &r in l_rows {
                let r = r.at();
                multiplier[r] = 0.0;
                if R[r].num != R[r].before {
                    unlink(row_head, R, r);
                    let num = R[r].num;
                    link(row_head, R, r, num);
                }
            }

            R[pr].step = k_pos;
            out.row[k_pos] = R[pr].row;
            out.col[k_pos] = j.var();
            out.inverse[k_pos] = 1.0 / pivot;
            out.s_end[k_pos] = ns as i32;
            k += 1;
            out.l_start[Pos::new(k)] = nl as i32;
            out.u_start[Pos::new(k)] = nu as i32;
        }
        for r in &R[..nk] {
            at[r.row] = r.step.place();
        }
        *num_l = nl;
        *num_u = nu;
        *num_s = ns;
        true
    }
}
