//! Port of `highs/mip/HighsNodeLpRows.h`: lists of rows of the basis inverse that
//! HighsNodeLp holds.
//!
//! After a node LP the MIP reads a row of B^{-1} for every basic integer column
//! at a bound, and for the rows the tableau separator picks. Each row here has
//! the values and the order of entries that HighsNodeLp::inverse_row gives, to
//! the last bit, and densB ends where one btran after the other leaves it. The
//! list is known before the first row is read, which saves most of the work:
//!
//! - A row that no update touches, and whose rows in L and U are empty, is one
//!   entry.
//! - The others pass the factor eight side by side, sorted so that the eight
//!   have most pivots in common. A pivot where all of them are zero is left out.
//!
//! btran takes a sparse or a dense path through the factor, which round
//! differently. The choice rests on densB, and so on the number of entries in
//! the rows before. The rows are solved with the path that the last known
//! numbers predict. Then the choice is made again in the order of the list, and
//! a row whose path was predicted wrongly is solved again.
//!
//! Solved rows are kept until the next INVERT. Updates are only appended or
//! taken back from the end, and those after the last one that touches a row
//! leave it alone. So a row is as it was if that update is still the same.

use crate::mip::highs_node_index::{entries, Cut, Pos, Row, Table, Var};
use crate::mip::highs_node_lp::{number, setb, Ent, HighsNodeLp, Line, TINY};

/// rows that are solved side by side, each in its own lane
const W: usize = 8;
/// A solve of few rows uses the first half of the lanes only
const HALF: usize = W / 2;
const kWindow: usize = 128;
// The rows are dropped when they have more pivots than this many times those of
// the factor, within bounds
const kHeldPerPivot: usize = 16;
const kMinHeld: usize = 1 << 15;
const kMaxHeld: usize = 1 << 18;

/// where the entries of a row are: in one lane of the pivots from pivot on,
/// the last one first, and then from extra on. count is what densB takes in,
/// all entries but that of a basic slack in its own row. It is negative if
/// there is no result
#[derive(Clone, Copy, Debug, Default)]
struct Solved {
    pivot: usize,
    num_pivot: usize,
    lane: usize,
    extra: usize,
    num_extra: usize,
    count: i32,
}
const NONE: Solved =
    Solved { pivot: 0, num_pivot: 0, lane: 0, extra: 0, num_extra: 0, count: -1 };

pub struct InverseRow<'a> {
    srow: Cut<'a, Row, f64>,
    rows: &'a InverseRows,
    at: Solved,
    scale: f64,
}

impl InverseRow<'_> {
    /// calls use_(i, v) for each entry v in row i of the LP, until it returns
    /// false
    pub fn read(&self, mut use_: impl FnMut(Row, f64) -> bool) {
        let at = &self.at;
        let pivots = at.pivot..at.pivot + at.num_pivot;
        let row = &self.rows.pivot_row_[pivots.clone()];
        let lanes = &self.rows.pivot_lanes_[pivots.clone()];
        let value = &self.rows.pivot_value_[pivots];
        // Eight pivots at a time have a bit for each of their values
        let mine = 0x0101010101010101u64 << at.lane;
        let mut end = at.num_pivot;
        while end > 0 {
            let from = end.saturating_sub(8);
            let mut bytes = [0u8; 8];
            bytes[..end - from].copy_from_slice(&lanes[from..end]);
            let mut q = u64::from_le_bytes(bytes) & mine;
            while q != 0 {
                let s = 63 - q.leading_zeros() as usize;
                q ^= 1u64 << s;
                let k = from + s / 8;
                let i = row[k];
                if !use_(i, value[k].0[at.lane] * self.srow[i] * self.scale) {
                    return;
                }
            }
            end = from;
        }
        let extra = at.extra..at.extra + at.num_extra;
        for (&i, &v) in
            self.rows.extra_row_[extra.clone()].iter().zip(&self.rows.extra_value_[extra])
        {
            if !use_(i, v * self.srow[i] * self.scale) {
                return;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Job {
    p: Pos,            // of the variable
    num_update: usize, // later updates leave the row alone
    touched: usize,    // positions that the updates leave
    /// right-hand side of the factor, from the first solve
    rhs: Option<(usize, usize)>,
    extra: usize,
    num_extra: usize,
    path: [Solved; 2], // sparse, dense
    result: Solved,
}
impl Default for Job {
    fn default() -> Self {
        Job {
            p: Pos::default(),
            num_update: 0,
            touched: 0,
            rhs: None,
            extra: 0,
            num_extra: 0,
            path: [NONE; 2],
            result: NONE,
        }
    }
}

/// The rows that were solved with the factor held_ver_, by position: valid with
/// this many updates, if the last of them is not younger than the row
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    round: i32,
    num_update: usize,
    touched: usize,
    births: i64,
    path: [Solved; 2],
}

#[derive(Default)]
pub struct InverseRows {
    var_: Vec<Var>,
    next_: usize,
    end_: usize,
    job_: Vec<Job>,
    todo_: Vec<u64>,
    rhs_pivot_: Vec<Pos>,
    rhs_value_: Vec<f64>,
    held_ver_: Option<i32>,
    held_round_: i32,
    held_: Table<Pos, Held>,
    // results: the pivots of each solve with their lanes, and single entries
    num_pivot_: usize,
    pivot_row_: Vec<Row>,
    pivot_lanes_: Vec<u8>,
    pivot_value_: Vec<Line>,
    extra_row_: Vec<Row>,
    extra_value_: Vec<f64>,
    /// count of the last row of each variable, negative if there was none
    last_count_: Table<Var, i32>,
    /// number of updates up to the last one that pivoted in each position
    pivoted_: Table<Pos, usize>,
    work_: Table<Pos, Line>,
    clear_: Vec<Pos>,
    // of the factor sorted_ver_: the last pivot that a row reaches in U, and the
    // place of each pivot in the forests of the rows of L and U
    sorted_ver_: Option<i32>,
    last_pivot_: Table<Pos, Pos>,
    place_l_: Table<Pos, i32>,
    place_u_: Table<Pos, i32>,
    tmp_: Vec<i32>,
}

type Lanes<const R: usize> = [f64; R];

#[inline(always)]
fn lanes<const R: usize>(line: &Line) -> &Lanes<R> {
    line.0.first_chunk().unwrap()
}
#[inline(always)]
fn lanes_mut<const R: usize>(line: &mut Line) -> &mut Lanes<R> {
    line.0.first_chunk_mut().unwrap()
}
#[inline(always)]
fn any_nonzero(x: &[f64]) -> bool {
    let mut any = false;
    for v in x {
        any |= *v != 0.0;
    }
    any
}

/// x -= sum of e.v times the row e.i for the entries e, one after the other
#[inline(always)]
fn pull<'a, const R: usize>(
    A: &Table<Pos, Line>,
    x: &mut Lanes<R>,
    entries: impl Iterator<Item = &'a Ent>,
) {
    for e in entries {
        let q = lanes::<R>(&A[e.i]);
        for h in 0..R {
            x[h] -= e.v * q[h];
        }
    }
}

/// passes the values x of a pivot on to the rows in index, unless they are all
/// zero. The dense path only marks the pivots that will read them
#[inline(always)]
fn pass_on<const R: usize>(
    A: &mut Table<Pos, Line>,
    x: &Lanes<R>,
    dense: bool,
    index: &[Pos],
    value: &[f64],
    b: &mut [u64],
) -> bool {
    #[inline(always)]
    fn push(
        A: &mut Table<Pos, Line>,
        x: &[f64],
        at: usize,
        index: &[Pos],
        value: &[f64],
        b: &mut [u64],
    ) {
        for (&i, &v) in index.iter().zip(value) {
            for (q, x) in A[i].0[at..at + x.len()].iter_mut().zip(x) {
                *q -= v * x;
            }
            setb(b, i.at());
        }
    }
    let low = any_nonzero(&x[..HALF]);
    let high = R > HALF && any_nonzero(&x[R - HALF..]);
    if !low && !high {
        return false;
    }
    if dense {
        for &i in index {
            setb(b, i.at());
        }
    } else if !high {
        push(A, &x[..HALF], 0, index, value, b);
    } else if !low {
        push(A, &x[R - HALF..], HALF, index, value, b);
    } else {
        push(A, &x[..], 0, index, value, b);
    }
    true
}

impl InverseRows {
    /// next() gives the rows of the basic variables var, one after the other. All
    /// of them have to be read before the kernel does anything else
    pub fn start(&mut self, var: impl IntoIterator<Item = Var>) {
        self.var_.clear();
        self.var_.extend(var);
        self.next_ = 0;
        self.end_ = 0;
    }
    /// valid until the next call
    pub fn next<'a>(&'a mut self, K: &'a mut HighsNodeLp) -> InverseRow<'a> {
        if self.next_ == self.end_ {
            self.solve_window(K);
        }
        let v = self.var_[self.next_];
        let at = self.job_[self.next_ % kWindow].result;
        self.next_ += 1;
        InverseRow { srow: K.lp.srow.cut(), rows: self, at, scale: K.lp.unscale(v) }
    }

    fn solve_window(&mut self, K: &mut HighsNodeLp) {
        let first = self.end_;
        let num = kWindow.min(self.var_.len() - first);
        self.end_ = first + num;
        self.job_.resize(kWindow, Job::default());
        self.rhs_pivot_.clear();
        self.rhs_value_.clear();
        let limit = kMaxHeld.min(kMinHeld.max(kHeldPerPivot * K.f.k0));
        if self.held_ver_ != Some(K.ver)
            || self.num_pivot_ > limit
            || self.extra_row_.len() > limit
        {
            self.held_ver_ = Some(K.ver);
            self.held_round_ += 1;
            if self.held_.len() < K.CAP {
                self.held_.vec().resize(K.CAP, Held::default());
            }
            self.extra_row_.clear();
            self.extra_value_.clear();
            self.num_pivot_ = 0;
        }
        if self.last_count_.len() != K.N {
            self.last_count_.vec().clear();
            self.last_count_.vec().resize(K.N, -1);
        }
        if self.pivoted_.len() < K.CAP {
            self.pivoted_.vec().resize(K.CAP, 0);
        }
        for (e, &r) in K.f.er.iter().enumerate() {
            self.pivoted_[r] = e + 1;
        }
        for k in 0..num {
            self.set_up(K, k, K.pos[self.var_[first + k]]);
        }
        for &r in &K.f.er {
            self.pivoted_[r] = 0;
        }

        let num_active = K.f.na as f64 + 1.0;
        let mut done = 0;
        while done < num {
            let mut dens = K.densB;
            self.todo_.clear();
            for k in done..num {
                let dense = K.s.use_stream(&K.f, dens) as usize;
                let mut count = self.job_[k].path[dense].count;
                if count < 0 {
                    self.todo_.push((dense as u64) << 63 | k as u64);
                    count = self.last_count_[self.var_[first + k]];
                }
                if count >= 0 {
                    dens += 0.1 * (count as f64 / num_active - dens);
                }
            }
            self.solve_rows(K);
            while done < num {
                let dense = K.s.use_stream(&K.f, K.densB);
                let known = self.job_[done].path[dense as usize];
                if known.count < 0 {
                    break;
                }
                K.s.count_btran(&K.f, self.job_[done].touched, dense);
                K.densB += 0.1 * (known.count as f64 / num_active - K.densB);
                self.job_[done].result = known;
                self.last_count_[self.var_[first + done]] = known.count;
                done += 1;
            }
        }
        for r in &self.job_[..num] {
            if r.rhs.is_some() && !r.p.is_home(K.CAP) {
                self.held_[r.p] = Held {
                    round: self.held_round_,
                    num_update: r.num_update,
                    touched: r.touched,
                    births: K.births,
                    path: r.path,
                };
            }
        }
    }

    fn set_up(&mut self, K: &HighsNodeLp, k: usize, p: Pos) {
        let mut r = Job { p, num_update: K.f.er.len(), touched: 1, ..Job::default() };
        if !p.is_home(K.CAP) {
            // updates after the last one that touches the row leave it alone
            let q = &K.s.e_row(p)[..r.num_update.div_ceil(W)];
            let mut e = 0;
            if let Some(line) = q.iter().rposition(|x| any_nonzero(&x.0)) {
                e = W * line + 1 + q[line].0.iter().rposition(|&x| x != 0.0).unwrap();
            }
            e = e.max(self.pivoted_[p]);
            r.num_update = e;
            let f = &K.f;
            let h = &self.held_[p];
            if e == 0 && entries(&f.urs, p).is_empty() && entries(&f.lrs, p).is_empty() {
                let extra = self.extra_row_.len();
                self.add_extra(K, p, f.uinv[p]);
                let num = self.extra_row_.len() - extra;
                r.path = [Solved { extra, num_extra: num, count: num as i32, ..NONE }; 2];
            } else if h.round == self.held_round_
                && h.num_update == e
                && (e == 0 || K.born[e - 1] <= h.births)
            {
                r.touched = h.touched;
                r.path = h.path;
            }
        }
        self.job_[k] = r;
    }

    fn add_extra(&mut self, K: &HighsNodeLp, l: Pos, v: f64) {
        if !(v.abs() > TINY) {
            return;
        }
        self.extra_row_.push(K.f.rowOf[l]);
        self.extra_value_.push(v);
    }

    /// the right-hand side of the factor. Rows that joined after INVERT are final
    fn prepare(&mut self, K: &mut HighsNodeLp, k: usize) {
        let mut r = self.job_[k];
        let rhs = self.rhs_pivot_.len();
        r.extra = self.extra_row_.len();
        r.touched = K.btran_updates(r.p, r.num_update);
        for k in 0..r.touched {
            let l = K.rho.ix[k];
            let v = std::mem::replace(&mut K.rho.a[l], 0.0);
            if l.at() < K.f.k0 {
                self.rhs_pivot_.push(l);
                self.rhs_value_.push(v);
            } else {
                self.add_extra(K, l, v);
            }
        }
        if r.p.is_home(K.CAP) {
            self.add_extra(K, r.p, 1.0);
        }
        r.rhs = Some((rhs, self.rhs_pivot_.len()));
        r.num_extra = self.extra_row_.len() - r.extra;
        self.job_[k] = r;
    }

    /// the rows in todo_: the path in the highest bit, and the place in job_
    fn solve_rows(&mut self, K: &mut HighsNodeLp) {
        let mut todo = std::mem::take(&mut self.todo_);
        for &key in &todo {
            let k = key as usize % kWindow;
            if self.job_[k].rhs.is_none() {
                self.prepare(K, k);
            }
        }
        if todo.len() > 2 * W {
            if self.sorted_ver_ != Some(K.ver) {
                self.sort_pivots(K);
            }
            for key in &mut todo {
                let r = &self.job_[*key as usize % kWindow];
                let (begin, end) = r.rhs.unwrap();
                if begin == end {
                    continue;
                }
                let mut last = Pos::new(0);
                for &p in &self.rhs_pivot_[begin..end] {
                    last = last.max(self.last_pivot_[p]);
                }
                *key |= ((r.num_update > 0) as u64) << 62
                    | (self.place_l_[last] as u64) << 35
                    | (self.place_u_[self.rhs_pivot_[begin]] as u64) << 8;
            }
            todo.sort_unstable();
        }
        for dense in [false, true] {
            let mut row = [0; W];
            let mut nb = 0;
            for &key in &todo {
                if (key >> 63 != 0) != dense {
                    continue;
                }
                row[nb] = key as usize % kWindow;
                nb += 1;
                if nb == W {
                    self.solve_lanes(K, &row, dense);
                    nb = 0;
                }
            }
            if nb > 0 {
                self.solve_lanes(K, &row[..nb], dense);
            }
        }
        self.todo_ = todo;
    }

    fn solve_lanes(&mut self, K: &mut HighsNodeLp, row: &[usize], dense: bool) {
        let k0 = K.f.k0;
        if self.work_.len() < k0 {
            self.work_.vec().clear();
            self.work_.vec().resize(k0, Line::default());
        }
        for (l, &k) in row.iter().enumerate() {
            let (begin, end) = self.job_[k].rhs.unwrap();
            for (&p, &v) in self.rhs_pivot_[begin..end].iter().zip(&self.rhs_value_[begin..end]) {
                self.work_[p].0[l] = v;
                setb(&mut K.s.B, p.at());
            }
        }
        let begin = self.num_pivot_;
        // one more, since a pivot is written before it is known to count
        if self.pivot_row_.len() < begin + k0 + 1 {
            let size = 2 * (begin + k0 + 8);
            self.pivot_row_.resize(size, Row::default());
            self.pivot_lanes_.resize(size, 0);
            self.pivot_value_.resize(size, Line::default());
        }
        let num = if row.len() > HALF {
            self.pass_u::<W>(K, dense);
            self.pass_l::<W>(K, dense)
        } else {
            self.pass_u::<HALF>(K, dense);
            self.pass_l::<HALF>(K, dense)
        };
        for (l, &k) in row.iter().enumerate() {
            let r = &mut self.job_[k];
            let count = num[l] as i32 + r.num_extra as i32 - r.p.is_home(K.CAP) as i32;
            r.path[dense as usize] = Solved {
                pivot: begin,
                num_pivot: self.num_pivot_ - begin,
                lane: l,
                extra: r.extra,
                num_extra: r.num_extra,
                count,
            };
        }
    }

    fn pass_u<const R: usize>(&mut self, K: &mut HighsNodeLp, dense: bool) {
        let A = &mut self.work_;
        let f = &K.f;
        let (b, b2) = (&mut K.s.B[..], &mut K.s.B2[..]);
        for wd in 0..=f.k0 >> 6 {
            while b[wd] != 0 {
                let t = Pos::new(wd * 64 + b[wd].trailing_zeros() as usize);
                b[wd] &= b[wd] - 1;
                let inv = f.uinv[t];
                let mut x = *lanes::<R>(&A[t]);
                if !dense {
                    for x in &mut x {
                        *x = if x.abs() > TINY { *x } else { 0.0 };
                    }
                }
                for x in &mut x {
                    *x *= inv;
                }
                if dense {
                    pull(A, &mut x, f.SU[entries(&f.us, t)].iter());
                }
                *lanes_mut::<R>(&mut A[t]) = x;
                let e = entries(&f.urs, t);
                if pass_on::<R>(A, &x, dense, &f.uri[e.clone()], &f.urv[e], b) {
                    setb(b2, t.at());
                }
            }
        }
    }

    /// A pivot is final when its turn comes: its values move to the results
    fn pass_l<const R: usize>(&mut self, K: &mut HighsNodeLp, dense: bool) -> [u32; W] {
        let A = &mut self.work_;
        let f = &K.f;
        let b2 = &mut K.s.B2[..];
        let mut num = [0u32; W];
        let mut k = self.num_pivot_;
        for wd in (0..=f.k0 >> 6).rev() {
            while b2[wd] != 0 {
                let s = 63 - b2[wd].leading_zeros();
                b2[wd] ^= 1u64 << s;
                let t = Pos::new(wd * 64 + s as usize);
                let mut x = *lanes::<R>(&A[t]);
                if dense {
                    pull(A, &mut x, f.SL[entries(&f.ls, t)].iter().rev());
                }
                let mut lanes_ = 0u32;
                for h in 0..R {
                    let is = (x[h].abs() > TINY) as u32;
                    num[h] += is;
                    lanes_ |= is << h;
                }
                *lanes_mut::<R>(&mut self.pivot_value_[k]) = x;
                self.pivot_row_[k] = f.rowOf[t];
                self.pivot_lanes_[k] = lanes_ as u8;
                k += (lanes_ != 0) as usize;
                // later pivots of the dense path still read the values
                *lanes_mut::<R>(&mut A[t]) = if dense { x } else { [0.0; R] };
                if dense {
                    self.clear_.push(t);
                }
                let e = entries(&f.lrs, t);
                if !e.is_empty() {
                    pass_on::<R>(A, &x, dense, &f.lri[e.clone()], &f.lrv[e], b2);
                }
            }
        }
        for t in self.clear_.drain(..) {
            A[t] = Line::default();
        }
        self.num_pivot_ = k;
        num
    }

    /// Rows that end their pass through U in the same tree of the rows of L have
    /// most of the work in common
    fn sort_pivots(&mut self, K: &HighsNodeLp) {
        let f = &K.f;
        let k0 = f.k0;
        self.sorted_ver_ = Some(K.ver);
        self.last_pivot_.vec().resize(k0, Pos::default());
        self.place_l_.vec().resize(k0, 0);
        self.place_u_.vec().resize(k0, 0);
        self.tmp_.resize(2 * k0, 0);
        let (parent, size) = self.tmp_.split_at_mut(k0);
        for t in Pos::first(k0).rev() {
            let row = &f.uri[entries(&f.urs, t)];
            let mut last = t;
            for &i in row {
                last = last.max(self.last_pivot_[i]);
            }
            self.last_pivot_[t] = last;
            parent[t.at()] = row.iter().min().map_or(-1, |i| i.at() as i32);
        }
        number(parent, true, size, self.place_u_.raw_mut());
        for t in Pos::first(k0) {
            let row = &f.lri[entries(&f.lrs, t)];
            parent[t.at()] = row.iter().max().map_or(-1, |i| i.at() as i32);
        }
        number(parent, false, size, self.place_l_.raw_mut());
    }
}
