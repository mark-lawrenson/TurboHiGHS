//! Port of `highs/mip/HighsBox.h`.
//!
//! The C++ box holds a reference to its model. Here each function that reads the
//! model gets it, so that a search can own both and write the next box into the
//! model. It has to be the one that `reset` got, and unchanged since.
//!
//! Left out: the prefetches, and with them `prefetchColumn`, `prefetchEntries`
//! and `prefetchRows`. They change no result.

use crate::util::highs_integers::QuickRound;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::lp_data::h_const::{HighsVarType, MatrixFormat, ObjSense, kHighsInf};
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_node_lp::{smax, smin};
use crate::mip::highs_work_clock::{Cost, HighsWorkClock};
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::highs_sparse_transpose;

/// What the boxes are taken from: the presolved model, which may carry cuts as
/// further rows, with a basis of its relaxation. Nothing changes it once it is
/// made, so threads can share it.
#[derive(Clone, Default)]
pub struct HighsBoxModel {
    pub lp: HighsLp, // integrality included
    pub basis: HighsBasis,
    pub ARstart: Vec<HighsInt>,
    pub ARindex: Vec<HighsInt>,
    pub ARvalue: Vec<f64>,
    /// The columns with a cost, which are the entries of the objective row
    pub costIndex: Vec<HighsInt>,
    pub costValue: Vec<f64>,
    pub feastol: f64,
}

impl HighsBoxModel {
    pub fn new(lp: HighsLp, basis: HighsBasis, feastol: f64) -> Self {
        let mut model = HighsBoxModel { lp, basis, feastol, ..Default::default() };
        model.add_rowwise();
        model
    }
    /// For a model that is filled by `HighsBox::extract`, again and again
    pub fn empty(feastol: f64) -> Self {
        HighsBoxModel { feastol, ..Default::default() }
    }

    pub fn add_rowwise(&mut self) {
        let lp = &self.lp;
        highs_sparse_transpose(
            lp.num_row_,
            lp.num_col_,
            &lp.a_matrix_.start_,
            &lp.a_matrix_.index_,
            &lp.a_matrix_.value_,
            &mut self.ARstart,
            &mut self.ARindex,
            &mut self.ARvalue,
        );
        self.costIndex.clear();
        self.costValue.clear();
        for (c, &cost) in lp.col_cost_[..lp.num_col_ as usize].iter().enumerate() {
            if cost == 0.0 {
                continue;
            }
            self.costIndex.push(c as HighsInt);
            self.costValue.push(cost);
        }
    }

    /// The entries of a column: rows and values
    #[inline(always)]
    pub(crate) fn column(&self, c: usize) -> (&[HighsInt], &[f64]) {
        let a = &self.lp.a_matrix_;
        let entries = a.start_[c] as usize..a.start_[c + 1] as usize;
        (&a.index_[entries.clone()], &a.value_[entries])
    }
    /// The entries of a row, of which the last one is the objective
    #[inline(always)]
    fn row(&self, r: usize, start: HighsInt, len: HighsInt) -> (&[HighsInt], &[f64]) {
        let entries = start as usize..(start + len) as usize;
        if r == self.lp.num_row_ as usize {
            (&self.costIndex[entries.clone()], &self.costValue[entries])
        } else {
            (&self.ARindex[entries.clone()], &self.ARvalue[entries])
        }
    }
    #[inline(always)]
    fn is_continuous(&self, c: usize) -> bool {
        self.lp.integrality_[c] == HighsVarType::kContinuous
    }
}

/// The least (0) and the largest (1) activity of a row, each as a finite part
/// and the number of infinite terms, and the largest |a| (upper - lower) of a
/// column in it, or more: a row with more room than that tightens nothing.
#[derive(Clone, Copy, Debug, Default)]
struct Activity {
    sum: [f64; 2],
    capacity: f64,
    inf: [HighsInt; 2],
}

impl Activity {
    fn add(&mut self, a: f64, lower: f64, upper: f64) {
        let at = if a > 0.0 { [lower, upper] } else { [upper, lower] };
        for side in 0..2 {
            if at[side].abs() == kHighsInf {
                self.inf[side] += 1;
            } else {
                self.sum[side] += a * at[side];
            }
        }
        self.capacity = smax(self.capacity, a.abs() * (upper - lower));
    }
    #[inline(always)]
    fn shift(&mut self, side: usize, a: f64, from: f64, to: f64) {
        if from.abs() == kHighsInf {
            self.inf[side] -= 1;
        } else {
            self.sum[side] -= a * from;
        }
        if to.abs() == kHighsInf {
            self.inf[side] += 1;
        } else {
            self.sum[side] += a * to;
        }
    }
}

/// All that a change of a bound reads and writes in a row. A box of a large
/// model touches its rows in random order, and nearly each of them is a cache
/// miss, so this has a cache line to itself.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
struct Row {
    act: Activity,
    lower: f64,
    upper: f64,
    start: HighsInt, // of the entries
    len: HighsInt,
    queued: bool,
    touched: bool,
}
const _: () = assert!(size_of::<Row>() == 64 || size_of::<HighsInt>() != 4);

impl Row {
    fn new(act: Activity, lower: f64, upper: f64, start: HighsInt, len: HighsInt) -> Self {
        Row { act, lower, upper, start, len, queued: false, touched: false }
    }
}

const kMargin: f64 = 1e-11;

/// What a row asks first about a column: how far apart its bounds are, and the
/// same with a margin that is far above all rounding errors. Any room rules
/// out a fixed column
#[derive(Clone, Copy, Debug, Default)]
struct Range {
    exact: f64,
    reach: f64,
}

impl Range {
    #[inline(always)]
    fn new(lower: f64, upper: f64) -> Self {
        let exact = upper - lower;
        Range {
            exact,
            reach: if lower == upper {
                -kHighsInf
            } else {
                exact + kMargin * (lower.abs() + upper.abs())
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Change {
    col: HighsInt,
    lower: f64,
    upper: f64,
}

/// Whether a list of changed columns or rows, which is in random order, is so
/// long that it takes less time to go through all of them in order
fn is_long(list: usize, all: usize) -> bool {
    list > all / 8
}

/// A box around a point: some integer columns are fixed at its values, rows
/// are propagated, and what stays free becomes a model of its own that holds
/// only the free columns and the rows that can still bind.
///
/// It reads nothing but the rows and columns of the presolved model, which stay
/// as they are until a restart, so it can be used beside a search that changes
/// the cut and conflict pools, the cliques and the domains.
#[derive(Clone, Default)]
pub struct HighsBox {
    feastol_: f64,
    numRow_: usize, // the objective is row numRow_
    infeasible_: bool,
    integralBounds_: bool, // those of the integer columns at reset()
    conflictRow_: HighsInt,
    stop_: Option<Arc<AtomicBool>>,
    numFree_: HighsInt,
    baseFree_: HighsInt,
    baseLower_: Vec<f64>,
    baseUpper_: Vec<f64>,
    lower_: Vec<f64>,
    upper_: Vec<f64>,
    // Whether the bounds of a column are equal
    baseFixed_: Vec<bool>,
    fixed_: Vec<bool>,
    baseRange_: Vec<Range>,
    range_: Vec<Range>,
    base_: Vec<Activity>,
    row_: Vec<Row>,
    trail_: Vec<Change>,
    rows_: Vec<HighsInt>,
    rowmap_: Vec<HighsInt>,
    queue_: Vec<HighsInt>,
    touched_: Vec<HighsInt>,
}

impl HighsBox {
    pub fn new(model: &HighsBoxModel) -> Self {
        HighsBox { feastol_: model.feastol, integralBounds_: true, ..Default::default() }
    }

    /// Starts over with the model as it is now and these bounds, whatever was left
    /// unfinished. Points of interest cost at most objLimit. Returns false if the
    /// bounds leave no such point.
    pub fn reset(&mut self, data: &HighsBoxModel, lower: &[f64], upper: &[f64], objLimit: f64) -> bool {
        let model = &data.lp;
        let (num_col, num_row) = (model.num_col_ as usize, model.num_row_ as usize);
        self.numRow_ = num_row;
        self.rowmap_.clear();
        self.rowmap_.resize(num_row + 1, -1);
        self.queue_.clear();
        self.touched_.clear();
        for v in [&mut self.baseLower_, &mut self.lower_] {
            v.clear();
            v.extend_from_slice(lower);
        }
        for v in [&mut self.baseUpper_, &mut self.upper_] {
            v.clear();
            v.extend_from_slice(upper);
        }
        self.base_.clear();
        self.base_.resize(num_row + 1, Activity::default());
        for c in 0..num_col {
            let (index, value) = data.column(c);
            for (&r, &a) in index.iter().zip(value) {
                self.base_[r as usize].add(a, lower[c], upper[c]);
            }
            if model.col_cost_[c] != 0.0 {
                self.base_[num_row].add(model.col_cost_[c], lower[c], upper[c]);
            }
        }
        HighsWorkClock::add(
            Cost::kBoxEntry,
            model.a_matrix_.num_nz() as i64 + model.num_col_ as i64,
        );
        self.row_.clear();
        for r in 0..num_row {
            let start = data.ARstart[r];
            let len = data.ARstart[r + 1] - start;
            self.row_.push(Row::new(
                self.base_[r],
                model.row_lower_[r],
                model.row_upper_[r],
                start,
                len,
            ));
        }
        let len = data.costIndex.len() as HighsInt;
        self.row_.push(Row::new(self.base_[num_row], -kHighsInf, objLimit, 0, len));
        self.trail_.clear();
        self.infeasible_ = false;
        self.integralBounds_ = true;
        self.numFree_ = 0;
        self.fixed_.clear();
        self.range_.clear();
        for (c, (&l, &u)) in lower[..num_col].iter().zip(&upper[..num_col]).enumerate() {
            self.fixed_.push(l == u);
            self.range_.push(Range::new(l, u));
            self.numFree_ += (data.lp.integrality_[c] == HighsVarType::kInteger && l != u) as HighsInt;
            if !data.is_continuous(c) && (l != l.quick_floor() || u != u.quick_floor()) {
                self.integralBounds_ = false;
            }
        }
        self.baseFixed_.clone_from(&self.fixed_);
        self.baseRange_.clone_from(&self.range_);
        for r in 0..=num_row {
            self.queue_row(r);
        }
        self.settle_base(data)
    }

    /// Takes back all fixings and lowers the limit for every box from now on.
    /// Returns false if that leaves no point.
    pub fn lower_obj_limit(&mut self, data: &HighsBoxModel, objLimit: f64) -> bool {
        self.clear();
        self.set_obj_limit(objLimit);
        self.settle_base(data)
    }

    /// Takes back all fixings
    pub fn clear(&mut self) {
        if is_long(self.trail_.len(), self.lower_.len()) {
            self.lower_.copy_from_slice(&self.baseLower_);
            self.upper_.copy_from_slice(&self.baseUpper_);
            self.fixed_.copy_from_slice(&self.baseFixed_);
            self.range_.copy_from_slice(&self.baseRange_);
        } else {
            for change in &self.trail_ {
                let c = change.col as usize;
                self.lower_[c] = self.baseLower_[c];
                self.upper_[c] = self.baseUpper_[c];
                self.fixed_[c] = self.baseFixed_[c];
                self.range_[c] = self.baseRange_[c];
            }
        }
        self.trail_.clear();
        self.for_touched(|row, base| row.act = *base);
        self.numFree_ = self.baseFree_;
        self.infeasible_ = false;
    }

    /// Fixes the column and propagates. A fixing that leaves no point is taken
    /// back, and false is returned.
    pub fn fix(&mut self, data: &HighsBoxModel, col: HighsInt, value: f64) -> bool {
        let c = col as usize;
        if value < self.lower_[c] || value > self.upper_[c] {
            return false;
        }
        let mark = self.trail_.len();
        if self.lower_[c] < value {
            self.tighten(data, c, value, self.upper_[c]);
        }
        if self.upper_[c] > value {
            self.tighten(data, c, self.lower_[c], value);
        }
        self.propagate(data);
        if !self.infeasible_ {
            return true;
        }
        self.undo(data, mark);
        false
    }

    /// A mark to go back to with undo
    pub fn mark(&self) -> usize {
        self.trail_.len()
    }
    pub fn undo(&mut self, data: &HighsBoxModel, mark: usize) {
        while self.trail_.len() > mark {
            let change = self.trail_.pop().unwrap();
            self.set_bounds::<false>(data, change.col as usize, change.lower, change.upper);
        }
        self.infeasible_ = false;
    }

    /// Sets tighter bounds and propagates. Returns false if they leave no point;
    /// the caller goes back to a mark then. The bounds of an integer column must be
    /// integral: propagate_row() relies on it.
    pub fn restrict(&mut self, data: &HighsBoxModel, col: HighsInt, lower: f64, upper: f64) -> bool {
        let c = col as usize;
        let lower = smax(lower, self.lower_[c]);
        let upper = smin(upper, self.upper_[c]);
        if lower > upper {
            return false;
        }
        if lower != self.lower_[c] || upper != self.upper_[c] {
            self.tighten(data, c, lower, upper);
        }
        self.propagate(data);
        !self.infeasible_
    }

    /// Propagates what is pending. False if the bounds leave no point.
    pub fn settle(&mut self, data: &HighsBoxModel) -> bool {
        self.propagate(data);
        !self.infeasible_
    }

    /// Points of interest cost at most this from now on
    pub fn set_obj_limit(&mut self, objLimit: f64) {
        self.row_[self.numRow_].upper = objLimit;
        self.queue_row(self.numRow_);
    }

    /// Propagation ends, as if no point were left, once this is true
    pub fn set_stop(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop_ = stop;
    }
    /// The row in which propagation last found that no point is left. The
    /// objective is the row after the last one
    pub fn conflict_row(&self) -> HighsInt {
        self.conflictRow_
    }

    #[inline(always)]
    pub fn is_fixed(&self, col: HighsInt) -> bool {
        self.fixed_[col as usize]
    }
    #[inline(always)]
    pub fn is_integer(&self, data: &HighsBoxModel, col: HighsInt) -> bool {
        data.lp.integrality_[col as usize] == HighsVarType::kInteger
    }
    /// The integer columns that are not fixed
    pub fn num_free(&self) -> HighsInt {
        self.numFree_
    }
    /// The bounds of the columns, `lower()` and `upper()`
    pub fn lower(&self) -> &[f64] {
        &self.lower_
    }
    pub fn upper(&self) -> &[f64] {
        &self.upper_
    }

    /// Writes the model of the box. A point of it plus the fixed values is a
    /// point of the full model, and its objective, offset included, is the
    /// objective of that point.
    pub fn extract(
        &mut self,
        data: &HighsBoxModel,
        bx: &mut HighsLp,
        basis: &mut HighsBasis,
        cols: &mut Vec<HighsInt>,
    ) {
        let model = &data.lp;
        bx.clear();
        bx.has_rounded_integer_ = model.has_rounded_integer_;
        let with_basis = data.basis.valid;
        basis.col_status.clear();
        basis.row_status.clear();
        basis.valid = with_basis;
        cols.clear();
        self.rows_.clear();
        let mut offset = 0.0;
        for c in 0..model.num_col_ as usize {
            if self.fixed_[c] {
                offset += model.col_cost_[c] * self.lower_[c];
                continue;
            }
            cols.push(c as HighsInt);
            for &r in data.column(c).0 {
                if self.rowmap_[r as usize] != -1 {
                    continue;
                }
                self.rowmap_[r as usize] = -2;
                self.rows_.push(r);
            }
        }
        let mut work = 0i64;
        let mut num_kept = 0;
        for &r in &self.rows_ {
            let r = r as usize;
            let (row_lower, row_upper) = (model.row_lower_[r], model.row_upper_[r]);
            let act = &self.row_[r].act;
            let lower_binds =
                row_lower != -kHighsInf && (act.inf[0] > 0 || act.sum[0] < row_lower - 1e-9);
            let upper_binds =
                row_upper != kHighsInf && (act.inf[1] > 0 || act.sum[1] > row_upper + 1e-9);
            if !lower_binds && !upper_binds {
                continue;
            }
            let entries = data.ARstart[r] as usize..data.ARstart[r + 1] as usize;
            work += entries.len() as i64;
            let mut fixed = 0.0;
            for (&c, &a) in data.ARindex[entries.clone()].iter().zip(&data.ARvalue[entries]) {
                if self.fixed_[c as usize] {
                    fixed += a * self.lower_[c as usize];
                }
            }
            bx.row_lower_.push(if lower_binds { row_lower - fixed } else { -kHighsInf });
            bx.row_upper_.push(if upper_binds { row_upper - fixed } else { kHighsInf });
            self.rowmap_[r] = num_kept;
            num_kept += 1;
            if with_basis {
                basis.row_status.push(data.basis.row_status[r]);
            }
        }
        bx.num_col_ = cols.len() as HighsInt;
        bx.num_row_ = num_kept;
        bx.offset_ = offset;
        bx.sense_ = ObjSense::kMinimize;
        let matrix = &mut bx.a_matrix_;
        matrix.format_ = MatrixFormat::kColwise;
        matrix.num_col_ = bx.num_col_;
        matrix.num_row_ = bx.num_row_;
        matrix.start_.clear();
        matrix.start_.push(0);
        for &c in cols.iter() {
            let c = c as usize;
            bx.col_cost_.push(model.col_cost_[c]);
            bx.col_lower_.push(self.lower_[c]);
            bx.col_upper_.push(self.upper_[c]);
            bx.integrality_.push(model.integrality_[c]);
            if with_basis {
                basis.col_status.push(data.basis.col_status[c]);
            }
            let (index, value) = data.column(c);
            for (&r, &a) in index.iter().zip(value) {
                let r = self.rowmap_[r as usize];
                if r < 0 {
                    continue;
                }
                matrix.index_.push(r);
                matrix.value_.push(a);
            }
            matrix.start_.push(matrix.index_.len() as HighsInt);
        }
        for &r in &self.rows_ {
            self.rowmap_[r as usize] = -1;
        }
        HighsWorkClock::add(
            Cost::kBoxEntry,
            work + matrix.index_.len() as i64 + model.num_col_ as i64,
        );
    }

    /// The point of the full model that belongs to a point of the box
    pub fn complete(&self, cols: &[HighsInt], point: &[f64], full: &mut Vec<f64>) {
        full.clone_from(&self.lower_);
        for (&c, &x) in cols.iter().zip(point) {
            full[c as usize] = x;
        }
    }

    /// Calls f(row, base) for each touched row, and then no row is touched
    fn for_touched(&mut self, mut f: impl FnMut(&mut Row, &mut Activity)) {
        if is_long(self.touched_.len(), self.numRow_) {
            for (row, base) in self.row_.iter_mut().zip(&mut self.base_) {
                if !row.touched {
                    continue;
                }
                f(row, base);
                row.touched = false;
            }
        } else {
            for &r in &self.touched_ {
                let row = &mut self.row_[r as usize];
                f(row, &mut self.base_[r as usize]);
                row.touched = false;
            }
        }
        self.touched_.clear();
    }

    /// What holds for the bounds alone holds for every box in them
    fn settle_base(&mut self, data: &HighsBoxModel) -> bool {
        self.propagate(data);
        if self.infeasible_ {
            return false;
        }
        self.baseLower_.copy_from_slice(&self.lower_);
        self.baseUpper_.copy_from_slice(&self.upper_);
        self.baseFixed_.copy_from_slice(&self.fixed_);
        self.baseRange_.copy_from_slice(&self.range_);
        self.trail_.clear();
        self.for_touched(|row, base| *base = row.act);
        self.baseFree_ = self.numFree_;
        true
    }

    #[inline(always)]
    fn queue_row(&mut self, r: usize) {
        let row = &mut self.row_[r];
        if row.queued {
            return;
        }
        let act = &row.act;
        let reach = act.capacity - self.feastol_;
        let up = row.upper != kHighsInf
            && act.inf[0] <= 1
            && (act.inf[0] == 1 || row.upper - act.sum[0] < reach);
        let low = row.lower != -kHighsInf
            && act.inf[1] <= 1
            && (act.inf[1] == 1 || act.sum[1] - row.lower < reach);
        if !up && !low {
            return;
        }
        row.queued = true;
        self.queue_.push(r as HighsInt);
    }

    #[inline(always)]
    fn touch(&mut self, r: usize) {
        if self.row_[r].touched {
            return;
        }
        self.row_[r].touched = true;
        self.touched_.push(r as HighsInt);
    }

    /// Sets the bounds of the column, and queues its rows if QUEUE is true
    fn set_bounds<const QUEUE: bool>(&mut self, data: &HighsBoxModel, col: usize, lower: f64, upper: f64) {
        let (old_lower, old_upper) = (self.lower_[col], self.upper_[col]);
        let wider = lower < old_lower || upper > old_upper;
        let mut move_row = |r: usize, a: f64| {
            self.touch(r);
            let act = &mut self.row_[r].act;
            if wider {
                act.capacity = smax(act.capacity, a.abs() * (upper - lower));
            }
            // not `a <= 0`, for a NaN
            let negative = if a > 0.0 { 0 } else { 1 };
            if lower != old_lower {
                act.shift(negative, a, old_lower, lower);
            }
            if upper != old_upper {
                act.shift(1 - negative, a, old_upper, upper);
            }
            if QUEUE {
                self.queue_row(r);
            }
        };
        let (index, value) = data.column(col);
        for (&r, &a) in index.iter().zip(value) {
            move_row(r as usize, a);
        }
        let cost = data.lp.col_cost_[col];
        if cost != 0.0 {
            move_row(data.lp.num_row_ as usize, cost);
        }
        let fixed = lower == upper;
        if data.lp.integrality_[col] == HighsVarType::kInteger {
            self.numFree_ += self.fixed_[col] as HighsInt - fixed as HighsInt;
        }
        self.lower_[col] = lower;
        self.upper_[col] = upper;
        self.fixed_[col] = fixed;
        self.range_[col] = Range::new(lower, upper);
        HighsWorkClock::add(Cost::kBoxEntry, (index.len() as i64 + 4) / 2);
    }

    fn tighten(&mut self, data: &HighsBoxModel, col: usize, lower: f64, upper: f64) {
        self.trail_.push(Change {
            col: col as HighsInt,
            lower: self.lower_[col],
            upper: self.upper_[col],
        });
        self.set_bounds::<true>(data, col, lower, upper);
    }

    /// Takes a bound that a row implies, if it is worth taking
    fn implied(&mut self, data: &HighsBoxModel, col: usize, mut value: f64, is_upper: bool) {
        if value.abs() > 1e15 {
            return;
        }
        let (mut lower, mut upper) = (self.lower_[col], self.upper_[col]);
        let continuous = data.is_continuous(col);
        if !continuous {
            value = if is_upper {
                (value + self.feastol_).quick_floor()
            } else {
                (value - self.feastol_).quick_ceil()
            };
        }
        // As HighsDomain does: small steps aren't worth their work, and two rows
        // could chase each other with them for ever on columns without a bound
        let gain = if is_upper { upper - value } else { value - lower };
        if !continuous {
            if gain <= 1000.0 * self.feastol_ * value.abs() {
                return;
            }
        } else if gain != kHighsInf {
            let range = upper - lower;
            let scale = if range != kHighsInf {
                range
            } else {
                smax((if is_upper { upper } else { lower }).abs(), value.abs())
            };
            if gain <= 1000.0 * self.feastol_ || gain < 0.3 * scale {
                return;
            }
        }
        if is_upper {
            upper = value;
        } else {
            lower = value;
        }
        if lower > upper {
            if lower - upper > self.feastol_ {
                self.infeasible_ = true;
                return;
            }
            // Within the tolerance: keep the bound that was there
            if is_upper {
                upper = lower;
            } else {
                lower = upper;
            }
        }
        if lower == self.lower_[col] && upper == self.upper_[col] {
            return;
        }
        self.tighten(data, col, lower, upper);
    }

    /// The largest |a| times range of four entries. An entry that is zero can give
    /// NaN, which is left out: it neither tightens a column nor adds capacity
    #[inline(always)]
    fn most_of_four(&self, index: &[HighsInt], value: &[f64]) -> Range {
        let mut most = Range { exact: 0.0, reach: -kHighsInf };
        for (&c, &a) in index.iter().zip(value) {
            let range = &self.range_[c as usize];
            let a = a.abs();
            most.exact = smax(most.exact, a * range.exact);
            most.reach = smax(most.reach, a * range.reach);
        }
        most
    }

    fn propagate_row(&mut self, data: &HighsBoxModel, r: usize) {
        // implied() moves the row, but what the row says now holds for all of it
        let Row { act, lower: row_lower, upper: row_upper, start, len, .. } = self.row_[r];
        let (index, value) = data.row(r, start, len);
        let tol = self.feastol_ * smax(1.0, act.sum[0].abs());
        let up = row_upper != kHighsInf && act.inf[0] <= 1;
        let low = row_lower != -kHighsInf && act.inf[1] <= 1;
        if (up && act.inf[0] == 0 && act.sum[0] > row_upper + tol)
            || (low && act.inf[1] == 0 && act.sum[1] < row_lower - tol)
        {
            self.infeasible_ = true;
            return;
        }
        // A side with this much room beyond the range of a column says nothing about
        // it. Few columns are near that, so this spares most of them a division. The
        // margins are far above the rounding errors of what implied() would get. The
        // bound of an integer column is rounded after that, which changes nothing
        // here if the bound that the column has is integral.
        // A side with an infinite term can tighten the column of that term only. The
        // range of that column is infinite, so a finite room never rules it out.
        let mut room = if self.integralBounds_ { f64::MAX } else { -kHighsInf };
        if up && act.inf[0] == 0 {
            room = smin(
                room,
                row_upper - act.sum[0] - kMargin * (row_upper.abs() + act.sum[0].abs()),
            );
        }
        if low && act.inf[1] == 0 {
            room = smin(
                room,
                act.sum[1] - row_lower - kMargin * (row_lower.abs() + act.sum[1].abs()),
            );
        }
        let mut capacity = 0.0;
        for (index, value) in index.chunks(4).zip(value.chunks(4)) {
            // Mostly all four are ruled out, and one branch says so
            if index.len() == 4 {
                let most = self.most_of_four(index, value);
                if most.reach <= room {
                    capacity = smax(capacity, most.exact);
                    continue;
                }
            }
            for (&c, &a) in index.iter().zip(value) {
                let c = c as usize;
                let range = self.range_[c];
                let most = a.abs() * range.exact;
                if a.abs() * range.reach <= room {
                    capacity = smax(capacity, most);
                    continue;
                }
                if a == 0.0 {
                    continue;
                }
                if up {
                    // the least that the others can add
                    let at = if a > 0.0 { self.lower_[c] } else { self.upper_[c] };
                    let alone = at.abs() == kHighsInf;
                    if act.inf[0] == alone as HighsInt {
                        let rest = if alone { act.sum[0] } else { act.sum[0] - a * at };
                        self.implied(data, c, (row_upper - rest) / a, a > 0.0);
                        if self.infeasible_ {
                            return;
                        }
                    }
                }
                if low && !self.fixed_[c] {
                    let at = if a > 0.0 { self.upper_[c] } else { self.lower_[c] };
                    let alone = at.abs() == kHighsInf;
                    if act.inf[1] == alone as HighsInt {
                        let rest = if alone { act.sum[1] } else { act.sum[1] - a * at };
                        self.implied(data, c, (row_lower - rest) / a, a < 0.0);
                        if self.infeasible_ {
                            return;
                        }
                    }
                }
                capacity = smax(capacity, a.abs() * (self.upper_[c] - self.lower_[c]));
            }
        }
        self.touch(r);
        self.row_[r].act.capacity = capacity;
        // The objective counts as if it had an entry for every column
        let len = if r == self.numRow_ { data.lp.num_col_ } else { len };
        HighsWorkClock::add(Cost::kBoxEntry, len as i64 + 4);
    }

    fn propagate(&mut self, data: &HighsBoxModel) {
        let mut q = 0;
        while q != self.queue_.len() {
            let r = self.queue_[q];
            q += 1;
            self.row_[r as usize].queued = false;
            if self.infeasible_ {
                continue;
            }
            self.propagate_row(data, r as usize);
            if self.infeasible_ {
                self.conflictRow_ = r;
            }
            if self.stop_.as_ref().is_some_and(|stop| stop.load(Ordering::Relaxed)) {
                self.infeasible_ = true;
            }
        }
        self.queue_.clear();
    }
}
