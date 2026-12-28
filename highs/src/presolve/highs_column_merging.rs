//! Port of `highs/presolve/HighsColumnMerging.cpp`, `highs/presolve/HighsColumnMerging.h`:
//! merges each class of interchangeable columns of a MIP into one column.
//!
//! The C++ class holds a reference to the model; here the methods that read or
//! write the model take it as an argument.
use crate::util::highs_integers::QuickRound;
use super::highs_postsolve_stack::{HighsPostsolveStack, MergedClass, MergedMember};
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::{h_const::*, highs_lp::HighsLp};
use crate::util::highs_c_double::std_frexp;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::HighsInt;

/// a bound of a merged column, or a number of a merged row, isn't larger than
/// this, so that a feasibility tolerance of 1e-6 still means something
const kMaxMergedValue: f64 = 1e9;
/// passes after which the classes are not looked at any further
const kMaxNumPass: HighsInt = 100;

const M61: u64 = HighsHashHelpers::M61();

fn add_codes(a: u64, b: u64) -> u64 {
    let sum = a + b;
    if sum >= M61 { sum - M61 } else { sum }
}

/// the double, an integer of 53 bits times a power of two, modulo 2^61 - 1
fn value_code(value: f64) -> u64 {
    let (mantissa, mut exponent) = std_frexp(value.abs());
    // 2^61 is 1 in this field
    exponent = (exponent - 53) % 61;
    if exponent < 0 {
        exponent += 61;
    }
    let code = HighsHashHelpers::multiply_modM61((mantissa * 9007199254740992.0) as u64, 1u64 << exponent);
    if value < 0.0 && code != 0 { M61 - code } else { code }
}

fn is_whole(value: f64) -> bool {
    value.is_infinite() || value == value.quick_floor()
}

fn abs_if_finite(value: f64) -> f64 {
    if value.is_infinite() { 0.0 } else { value.abs() }
}

/// a sum of doubles that knows whether it is exact
#[derive(Clone, Copy)]
struct ExactSum {
    hi: f64,
    lo: f64,
    exact: bool,
}

impl ExactSum {
    const kZero: ExactSum = ExactSum { hi: 0.0, lo: 0.0, exact: true };

    /// x + y = a + b, and x is the sum rounded to a double
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let x = a + b;
        let z = x - a;
        (x, (a - (x - z)) + (b - z))
    }

    fn add(&mut self, value: f64) {
        let (hi, error) = Self::two_sum(self.hi, value);
        let (lo, lost) = Self::two_sum(self.lo, error);
        (self.hi, self.lo) = Self::two_sum(hi, lo);
        if lost != 0.0 {
            self.exact = false;
        }
    }

    fn is_double(&self) -> bool {
        self.exact && self.lo == 0.0
    }
    fn is_zero(&self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }
    fn same(&self, other: &ExactSum) -> bool {
        self.hi == other.hi && self.lo == other.lo
    }
}

/// sums of coefficients over the cells that occur in a row or column
struct CellSums {
    sum: Vec<ExactSum>,
    present: Vec<bool>,
    cells: Vec<HighsInt>,
}

impl CellSums {
    fn new(num_cell: usize) -> Self {
        CellSums { sum: vec![ExactSum::kZero; num_cell], present: vec![false; num_cell], cells: Vec::new() }
    }

    fn add(&mut self, cell: HighsInt, value: f64) {
        let c = cell as usize;
        if !self.present[c] {
            self.present[c] = true;
            self.cells.push(cell);
        }
        self.sum[c].add(value);
    }

    fn clear(&mut self) {
        for &cell in &self.cells {
            self.sum[cell as usize] = ExactSum::kZero;
            self.present[cell as usize] = false;
        }
        self.cells.clear();
    }

    /// whether all sums agree. a cell that doesn't occur has the sum zero
    fn same(&self, other: &CellSums) -> bool {
        self.cells
            .iter()
            .chain(&other.cells)
            .all(|&cell| self.sum[cell as usize].same(&other.sum[cell as usize]))
    }
}

/// the rows of the network and the side of the bipartition they are on. two
/// nodes can be tied to be on the same or on different sides
struct Sides {
    parent_: Vec<HighsInt>,
    size_: Vec<HighsInt>,
    differs_: Vec<bool>,
    joined_: Vec<HighsInt>,
}

impl Sides {
    fn new(num_node: usize) -> Self {
        Sides {
            parent_: (0..num_node as HighsInt).collect(),
            size_: vec![1; num_node],
            differs_: vec![false; num_node],
            joined_: Vec::new(),
        }
    }

    /// the root of the node, and whether the node is on the other side
    fn find(&self, mut node: HighsInt) -> (HighsInt, bool) {
        let mut differs = false;
        while self.parent_[node as usize] != node {
            differs ^= self.differs_[node as usize];
            node = self.parent_[node as usize];
        }
        (node, differs)
    }

    /// returns false if the nodes are tied in the other way already
    fn tie(&mut self, node0: HighsInt, node1: HighsInt, differs: bool) -> bool {
        let mut root0 = self.find(node0);
        let mut root1 = self.find(node1);
        if root0.0 == root1.0 {
            return (root0.1 != root1.1) == differs;
        }
        if self.size_[root0.0 as usize] > self.size_[root1.0 as usize] {
            std::mem::swap(&mut root0, &mut root1);
        }
        self.parent_[root0.0 as usize] = root1.0;
        self.differs_[root0.0 as usize] = (root0.1 != root1.1) != differs;
        self.size_[root1.0 as usize] += self.size_[root0.0 as usize];
        self.joined_.push(root0.0);
        true
    }

    fn num_ties(&self) -> usize {
        self.joined_.len()
    }

    /// take back all but the first ties
    fn restore(&mut self, num_ties: usize) {
        while self.joined_.len() > num_ties {
            let node = self.joined_.pop().unwrap() as usize;
            let parent = self.parent_[node] as usize;
            self.size_[parent] -= self.size_[node];
            self.parent_[node] = node as HighsInt;
            self.differs_[node] = false;
        }
    }
}

/// The classes are those of the coarsest partition of the columns and rows for
/// which
/// - the columns of a class have the same cost and bounds, and are all integer
///   or all continuous,
/// - the rows of a class have the same bounds,
/// - any two rows of a class have the same sum of coefficients over each class
///   of columns, and any two columns of a class over each class of rows.
///
/// Every point can then be averaged over the classes without violating a row or
/// changing the objective. So a class of continuous columns becomes one column
/// for their common value, and each class of rows becomes one row.
///
/// A class of integer columns becomes one integer column for their sum, if each
/// whole value of the sum can be split into whole values for the members. A row
/// in which all members have the same coefficient only depends on the sum. The
/// other rows, and the sum itself if any row depends on it, have to form a
/// network matrix. The test for that is the one of Heller and Tompkins (1956)
/// for matrices with at most two entries of 1 or -1 in each column.
///
/// Numbers are only taken as equal if they are the same double, and a class for
/// which the merged model would need a rounded number isn't merged
#[derive(Default)]
pub struct HighsColumnMerging {
    num_col_: usize,
    num_row_: usize,

    // the matrix by rows, and the values modulo the prime 2^61 - 1, in which sums
    // are exact, by columns and by rows
    ar_start_: Vec<HighsInt>,
    ar_index_: Vec<HighsInt>,
    ar_value_: Vec<f64>,
    a_code_: Vec<u64>,
    ar_code_: Vec<u64>,

    // rows with whole numbers and integer columns only, and the largest of the
    // absolute values of the finite bounds and the coefficients
    whole_row_: Vec<bool>,
    row_max_: Vec<f64>,

    // the partition into cells: columns are the elements 0, ..., num_col_ - 1,
    // and rows the elements from num_col_
    element_: Vec<HighsInt>,
    position_: Vec<HighsInt>,
    cell_: Vec<HighsInt>,
    cell_start_: Vec<HighsInt>,
    cell_size_: Vec<HighsInt>,
    sum_: Vec<u64>,
    queued_: Vec<bool>,
    queue_: Vec<HighsInt>,
    touched_: Vec<HighsInt>,

    // the network that splits the sums: a node for each row that sees the members
    // of a class differently and for each sum that has to be kept, and an arc for
    // each member of an integer class. node 0 stands for no node
    arc_tail_: Vec<HighsInt>,
    arc_head_: Vec<HighsInt>,
    num_node_: HighsInt,

    classes_: Vec<MergedClass>,
    members_: Vec<MergedMember>,
    new_col_index_: Vec<HighsInt>,
    new_row_index_: Vec<HighsInt>,
}

/// `start[i]..start[i + 1]`
fn range(start: &[HighsInt], i: usize) -> std::ops::Range<usize> {
    start[i] as usize..start[i + 1] as usize
}

impl HighsColumnMerging {
    pub fn new(lp: &HighsLp) -> Self {
        debug_assert!(lp.a_matrix_.is_colwise());
        debug_assert!(lp.integrality_.len() == lp.num_col_ as usize);
        HighsColumnMerging { num_col_: lp.num_col_ as usize, num_row_: lp.num_row_ as usize, ..Default::default() }
    }

    /// the index of each column in the merged model, or -1 if it is gone.
    /// a merged integer column is a new one, behind those that stay. a merged
    /// continuous column takes the place of the first member of its class
    pub fn new_col_index(&self) -> &[HighsInt] {
        &self.new_col_index_
    }
    /// the same for the rows
    pub fn new_row_index(&self) -> &[HighsInt] {
        &self.new_row_index_
    }
    pub fn num_classes(&self) -> HighsInt {
        self.classes_.len() as HighsInt
    }

    fn num_cells(&self) -> usize {
        self.cell_start_.len()
    }
    /// the first element of the cell
    fn first(&self, cell: usize) -> usize {
        self.element_[self.cell_start_[cell] as usize] as usize
    }
    /// whether the cell is a class of columns that can be merged
    fn is_mergeable(&self, cell: usize) -> bool {
        self.cell_size_[cell] > 1 && self.first(cell) < self.num_col_
    }
    fn is_integer(&self, lp: &HighsLp, cell: usize) -> bool {
        lp.integrality_[self.first(cell)] == HighsVarType::kInteger
    }

    fn setup(&mut self, lp: &HighsLp) {
        let start = &lp.a_matrix_.start_;
        let index = &lp.a_matrix_.index_;
        let value = &lp.a_matrix_.value_;
        let (num_col, num_row) = (self.num_col_, self.num_row_);
        let num_nz = start[num_col] as usize;

        self.whole_row_ =
            (0..num_row).map(|row| is_whole(lp.row_lower_[row]) && is_whole(lp.row_upper_[row])).collect();
        self.row_max_ =
            (0..num_row).map(|row| abs_if_finite(lp.row_lower_[row]).max(abs_if_finite(lp.row_upper_[row]))).collect();

        self.a_code_ = value[..num_nz].iter().map(|&v| value_code(v)).collect();
        self.ar_start_ = vec![0; num_row + 1];
        for col in 0..num_col {
            let integer = lp.integrality_[col] == HighsVarType::kInteger;
            for el in range(start, col) {
                let row = index[el] as usize;
                self.ar_start_[row + 1] += 1;
                self.row_max_[row] = self.row_max_[row].max(value[el].abs());
                if !integer || !is_whole(value[el]) {
                    self.whole_row_[row] = false;
                }
            }
        }
        for row in 0..num_row {
            self.ar_start_[row + 1] += self.ar_start_[row];
        }
        self.ar_index_ = vec![0; num_nz];
        self.ar_value_ = vec![0.0; num_nz];
        self.ar_code_ = vec![0; num_nz];
        let mut next = self.ar_start_[..num_row].to_vec();
        for col in 0..num_col {
            for el in range(start, col) {
                let pos = next[index[el] as usize] as usize;
                next[index[el] as usize] += 1;
                self.ar_index_[pos] = col as HighsInt;
                self.ar_value_[pos] = value[el];
                self.ar_code_[pos] = self.a_code_[el];
            }
        }

        // columns that have to stay alone, and for the other integer columns a hash
        // of the entries that the members of a class have to share, because they
        // can't be entries of a network matrix
        let mut alone: Vec<HighsInt> = vec![-1; num_col];
        let mut shared = vec![0u64; num_col];
        for col in 0..num_col {
            match lp.integrality_[col] {
                HighsVarType::kContinuous | HighsVarType::kImplicitInteger => {}
                HighsVarType::kInteger => {
                    if !is_whole(lp.col_lower_[col]) || !is_whole(lp.col_upper_[col]) {
                        alone[col] = col as HighsInt;
                    }
                    for el in range(start, col) {
                        let row = index[el] as usize;
                        if self.whole_row_[row] && value[el].abs() == 1.0 {
                            continue;
                        }
                        let row_hash = HighsHashHelpers::hash(&(row as u64)) & M61;
                        shared[col] =
                            add_codes(shared[col], HighsHashHelpers::multiply_modM61(self.a_code_[el], row_hash));
                    }
                }
                _ => alone[col] = col as HighsInt,
            }
        }
        if lp.fme_obj_col_ >= 0 {
            alone[lp.fme_obj_col_ as usize] = lp.fme_obj_col_;
        }

        let num_element = num_col + num_row;
        self.element_ = (0..num_element as HighsInt).collect();
        self.position_ = vec![0; num_element];
        self.cell_ = vec![0; num_element];
        self.sum_ = vec![0; num_element];

        let col_key = |col: HighsInt| {
            let c = col as usize;
            (
                lp.integrality_[c] == HighsVarType::kInteger,
                alone[c],
                lp.col_cost_[c],
                lp.col_lower_[c],
                lp.col_upper_[c],
                shared[c],
            )
        };
        let row_key = |element: HighsInt| {
            let row = element as usize - num_col;
            (lp.row_lower_[row], lp.row_upper_[row])
        };
        pdqsort_by(&mut self.element_[..num_col], |&a, &b| (col_key(a), a) < (col_key(b), b));
        pdqsort_by(&mut self.element_[num_col..], |&a, &b| (row_key(a), a) < (row_key(b), b));
        let mut first = 0;
        for i in 0..num_element {
            self.position_[self.element_[i] as usize] = i as HighsInt;
            let last = i + 1 == num_col
                || i + 1 == num_element
                || if i < num_col {
                    col_key(self.element_[i]) != col_key(self.element_[i + 1])
                } else {
                    row_key(self.element_[i]) != row_key(self.element_[i + 1])
                };
            if !last {
                continue;
            }
            self.add_cell(first, i + 1 - first);
            first = i + 1;
        }
    }

    fn add_cell(&mut self, start: usize, size: usize) {
        let cell = self.num_cells() as HighsInt;
        self.cell_start_.push(start as HighsInt);
        self.cell_size_.push(size as HighsInt);
        self.queued_.push(true);
        self.queue_.push(cell);
        for i in start..start + size {
            self.cell_[self.element_[i] as usize] = cell;
        }
    }

    fn refine(&mut self, lp: &HighsLp) {
        // split cells until the elements of each cell have the same sum of
        // coefficients over every other cell
        let a_start = &lp.a_matrix_.start_;
        let a_index = &lp.a_matrix_.index_;
        let num_col = self.num_col_;
        while let Some(cell) = self.queue_.pop() {
            let cell = cell as usize;
            self.queued_[cell] = false;
            let begin = self.cell_start_[cell] as usize;
            let end = begin + self.cell_size_[cell] as usize;
            let mut touched = std::mem::take(&mut self.touched_);
            touched.clear();
            {
                let (cell_, cell_size) = (&self.cell_, &self.cell_size_);
                let sum = &mut self.sum_;
                let mut add = |element: usize, code: u64| {
                    if cell_size[cell_[element] as usize] == 1 {
                        return;
                    }
                    // the sum can pass zero, then the element is listed again
                    if sum[element] == 0 {
                        touched.push(element as HighsInt);
                    }
                    sum[element] = add_codes(sum[element], code);
                };
                for i in begin..end {
                    let element = self.element_[i] as usize;
                    if element < num_col {
                        for el in range(a_start, element) {
                            add(num_col + a_index[el] as usize, self.a_code_[el]);
                        }
                    } else {
                        for el in range(&self.ar_start_, element - num_col) {
                            add(self.ar_index_[el] as usize, self.ar_code_[el]);
                        }
                    }
                }
            }
            pdqsort_by(&mut touched, |&a, &b| {
                (self.cell_[a as usize], self.sum_[a as usize], a) < (self.cell_[b as usize], self.sum_[b as usize], b)
            });
            touched.dedup();
            let num_touched = touched.len();
            let mut to = 0;
            let mut from = 0;
            while from != num_touched {
                let split = self.cell_[touched[from] as usize];
                // skip elements with the sum zero, which come first
                while to != num_touched && self.cell_[touched[to] as usize] == split {
                    if self.sum_[touched[to] as usize] == 0 {
                        from = to + 1;
                    }
                    to += 1;
                }
                if from != to {
                    self.split_cell(split as usize, &touched[from..to]);
                }
                from = to;
            }
            for &element in &touched {
                self.sum_[element as usize] = 0;
            }
            self.touched_ = touched;
        }
    }

    /// `touched` are the elements from `from` to `to` of the C++'s `touched_`
    fn split_cell(&mut self, cell: usize, touched: &[HighsInt]) {
        // split the cell by the sums of its touched elements, which are in order. all
        // other elements have the sum zero
        let start = self.cell_start_[cell] as usize;
        let end = start + self.cell_size_[cell] as usize;
        let num = touched.len();
        let num_other = end - start - num;
        if num_other == 0 && self.sum_[touched[0] as usize] == self.sum_[touched[num - 1] as usize] {
            return;
        }
        // move the touched elements to the end of the cell
        for k in (0..num).rev() {
            let element = touched[k] as usize;
            let new_position = end - (num - k);
            let other = self.element_[new_position];
            self.element_[self.position_[element] as usize] = other;
            self.position_[other as usize] = self.position_[element];
            self.element_[new_position] = element as HighsInt;
            self.position_[element] = new_position as HighsInt;
        }
        // the largest part stays the cell: the sums over it follow from those over
        // the cell as it was and the other parts, so only these have to be queued
        let mut parts: Vec<(usize, usize)> = Vec::new();
        if num_other > 0 {
            parts.push((start, num_other));
        }
        let mut k = 0;
        while k != num {
            let first = k;
            while k != num && self.sum_[touched[k] as usize] == self.sum_[touched[first] as usize] {
                k += 1;
            }
            parts.push((end - (num - first), k - first));
        }
        let mut largest = 0;
        for part in 1..parts.len() {
            if parts[part].1 > parts[largest].1 {
                largest = part;
            }
        }
        self.cell_start_[cell] = parts[largest].0 as HighsInt;
        self.cell_size_[cell] = parts[largest].1 as HighsInt;
        for (part, &(part_start, part_size)) in parts.iter().enumerate() {
            if part != largest {
                self.add_cell(part_start, part_size);
            }
        }
    }

    fn dissolve(&mut self, cell: usize) {
        // the first element keeps the cell, see split_cell
        let start = self.cell_start_[cell] as usize;
        let end = start + self.cell_size_[cell] as usize;
        self.cell_size_[cell] = 1;
        for i in start + 1..end {
            self.add_cell(i, 1);
        }
    }

    fn num_removed_col(&self) -> HighsInt {
        (0..self.num_cells()).filter(|&cell| self.is_mergeable(cell)).map(|cell| self.cell_size_[cell] - 1).sum()
    }

    /// dissolve the classes of integer columns with a sum that can't always be
    /// split. returns whether there is any, and leaves the network otherwise
    fn dissolve_unsplittable(&mut self, lp: &HighsLp) -> bool {
        let start = &lp.a_matrix_.start_;
        let index = &lp.a_matrix_.index_;
        let value = &lp.a_matrix_.value_;
        let num_row = self.num_row_;

        // large classes come first, since a class can only stay if its arcs fit to
        // those of the classes before it
        let mut order: Vec<usize> =
            (0..self.num_cells()).filter(|&cell| self.is_mergeable(cell) && self.is_integer(lp, cell)).collect();
        pdqsort_by(&mut order, |&a, &b| (-self.cell_size_[a], a) < (-self.cell_size_[b], b));

        // nodes are the rows, and behind them the sum of each class in the order
        let mut sides = Sides::new(num_row + order.len());
        let mut num_seen: Vec<HighsInt> = vec![0; num_row];
        let mut first_value = vec![0.0; num_row];
        let mut open = vec![false; num_row];
        let mut rows: Vec<usize> = Vec::new();
        let mut failed: Vec<usize> = Vec::new();
        // the nodes of a column, with the sign of its entry
        type Entries = [(HighsInt, bool); 2];
        let mut arcs: Vec<(usize, Entries)> = Vec::new();

        for (k, &cell) in order.iter().enumerate() {
            let size = self.cell_size_[cell];
            let begin = self.cell_start_[cell] as usize;
            let members = &self.element_[begin..begin + size as usize];
            // a row is open unless all members have the same coefficient in it
            for &col in members {
                for el in range(start, col as usize) {
                    let row = index[el] as usize;
                    if num_seen[row] == 0 {
                        rows.push(row);
                        first_value[row] = value[el];
                        open[row] = false;
                    } else if value[el] != first_value[row] {
                        open[row] = true;
                    }
                    num_seen[row] += 1;
                }
            }
            let mut keep_sum = false;
            for &row in &rows {
                if num_seen[row] != size {
                    open[row] = true;
                }
                if !open[row] {
                    keep_sum = true;
                }
                num_seen[row] = 0;
            }
            rows.clear();

            let first = members[0] as usize;
            let mut ok = size as f64 * abs_if_finite(lp.col_lower_[first]).max(abs_if_finite(lp.col_upper_[first]))
                <= kMaxMergedValue;
            let num_ties = sides.num_ties();
            let num_arcs = arcs.len();
            for &col in members {
                if !ok {
                    break;
                }
                let col = col as usize;
                let mut entries: Entries = [(-1, true); 2];
                let mut num_entry = 0;
                if keep_sum {
                    entries[num_entry].0 = (num_row + k) as HighsInt;
                    num_entry += 1;
                }
                for el in range(start, col) {
                    if !ok {
                        break;
                    }
                    let row = index[el] as usize;
                    if !open[row] {
                        continue;
                    }
                    ok = num_entry < 2
                        && self.whole_row_[row]
                        && value[el].abs() == 1.0
                        && self.cell_size_[self.cell_[self.num_col_ + row] as usize] as f64 * self.row_max_[row]
                            <= kMaxMergedValue;
                    if ok {
                        entries[num_entry] = (row as HighsInt, value[el] > 0.0);
                        num_entry += 1;
                    }
                }
                if ok && num_entry == 2 {
                    ok = sides.tie(entries[0].0, entries[1].0, entries[0].1 == entries[1].1);
                }
                arcs.push((col, entries));
            }
            if ok {
                continue;
            }
            sides.restore(num_ties);
            arcs.truncate(num_arcs);
            failed.push(cell);
        }

        if !failed.is_empty() {
            for cell in failed {
                self.dissolve(cell);
            }
            return true;
        }

        // with the signs of the rows on one side swapped, each column has at most one
        // entry of 1 and at most one of -1. it is the arc from the first to the
        // second
        self.num_node_ = 0;
        let mut node: Vec<HighsInt> = vec![0; num_row + order.len()];
        self.arc_tail_ = vec![0; self.num_col_];
        self.arc_head_ = vec![0; self.num_col_];
        for (col, entries) in &arcs {
            for entry in entries {
                if entry.0 == -1 {
                    continue;
                }
                let n = &mut node[entry.0 as usize];
                if *n == 0 {
                    self.num_node_ += 1;
                    *n = self.num_node_;
                }
                let is_tail = entry.1 != sides.find(entry.0).1;
                let end = if is_tail { &mut self.arc_tail_[*col] } else { &mut self.arc_head_[*col] };
                debug_assert!(*end == 0);
                *end = *n;
            }
        }
        false
    }

    /// look at the partition with the doubles themselves: dissolve each class of
    /// columns for which the merged model needs a number that isn't a double or a
    /// coefficient that is too small, and find out whether all sums agree, as the
    /// codes say. returns whether a class was dissolved, and whether they agree
    fn dissolve_inexact(&mut self, lp: &HighsLp, small_matrix_value: f64) -> (bool, bool) {
        let start = &lp.a_matrix_.start_;
        let index = &lp.a_matrix_.index_;
        let value = &lp.a_matrix_.value_;
        let num_col = self.num_col_;
        let num_cell = self.num_cells();
        let mut equitable = true;
        let mut failed = vec![false; num_cell];
        let mut first_sums = CellSums::new(num_cell);
        let mut sums = CellSums::new(num_cell);

        for cell in 0..num_cell {
            let is_col = self.first(cell) < num_col;
            if is_col {
                if self.cell_size_[cell] == 1 {
                    continue;
                }
                let size = self.cell_size_[cell] as f64;
                let cost = lp.col_cost_[self.first(cell)];
                // the C++ calls std::fma
                if !self.is_integer(lp, cell) && cost.mul_add(size, -(cost * size)) != 0.0 {
                    failed[cell] = true;
                }
            }
            for k in 0..self.cell_size_[cell] as usize {
                let element = self.element_[self.cell_start_[cell] as usize + k] as usize;
                let own_sums = if k == 0 { &mut first_sums } else { &mut sums };
                if is_col {
                    for el in range(start, element) {
                        own_sums.add(self.cell_[num_col + index[el] as usize], value[el]);
                    }
                } else {
                    for el in range(&self.ar_start_, element - num_col) {
                        own_sums.add(self.cell_[self.ar_index_[el] as usize], self.ar_value_[el]);
                    }
                }
                for &other in &own_sums.cells {
                    let other = other as usize;
                    let sum = &own_sums.sum[other];
                    // a sum over one coefficient is exact
                    if !sum.exact {
                        failed[if is_col { cell } else { other }] = true;
                    }
                    if is_col || k != 0 || self.cell_size_[other] == 1 || self.is_integer(lp, other) {
                        continue;
                    }
                    // the coefficient of a merged continuous column
                    if !sum.is_double() || (sum.hi != 0.0 && sum.hi.abs() <= small_matrix_value) {
                        failed[other] = true;
                    }
                }
                if k == 0 {
                    continue;
                }
                if !first_sums.same(&sums) {
                    equitable = false;
                }
                sums.clear();
            }
            first_sums.clear();
        }

        let mut dissolved = false;
        for cell in 0..num_cell {
            if !failed[cell] {
                continue;
            }
            debug_assert!(self.is_mergeable(cell));
            self.dissolve(cell);
            dissolved = true;
        }
        (dissolved, equitable)
    }

    /// find the classes, and return whether merging them removes at least the
    /// given share of the columns. a merged coefficient that isn't zero is larger
    /// than small_matrix_value
    pub fn find_classes(&mut self, lp: &HighsLp, min_reduction: f64, small_matrix_value: f64) -> bool {
        if self.num_col_ == 0 || self.num_row_ == 0 {
            return false;
        }
        self.setup(lp);
        // each pass takes classes apart, so that fewer columns go
        for _ in 0..kMaxNumPass {
            self.refine(lp);
            let num_removed = self.num_removed_col();
            if num_removed == 0 || (num_removed as f64) < min_reduction * self.num_col_ as f64 {
                return false;
            }
            if self.dissolve_unsplittable(lp) {
                continue;
            }
            let (dissolved, equitable) = self.dissolve_inexact(lp, small_matrix_value);
            if dissolved {
                continue;
            }
            // two different sums can have the same code, but don't in practice
            if !equitable {
                return false;
            }

            // the classes and their members, in the order of the first member
            let mut class_index = vec![usize::MAX; self.num_cells()];
            let mut next: Vec<usize> = Vec::new();
            for col in 0..self.num_col_ {
                let cell = self.cell_[col] as usize;
                if self.cell_size_[cell] == 1 {
                    continue;
                }
                if class_index[cell] == usize::MAX {
                    class_index[cell] = self.classes_.len();
                    next.push(self.members_.len());
                    self.classes_.push(MergedClass {
                        cost: lp.sense_ as i32 as f64 * lp.col_cost_[col],
                        col: col as HighsInt,
                        size: self.cell_size_[cell],
                        integral: self.is_integer(lp, cell),
                    });
                    self.members_.resize(self.members_.len() + self.cell_size_[cell] as usize, MergedMember::default());
                }
                let pos = &mut next[class_index[cell]];
                self.members_[*pos] =
                    MergedMember { col: col as HighsInt, tail: self.arc_tail_[col], head: self.arc_head_[col] };
                *pos += 1;
            }
            return true;
        }
        false
    }

    /// the largest of the errors of the columns of each cell. the columns of a
    /// class have the same costs and bounds, but maybe not the same errors
    fn max_errors(&self, error: &[f64]) -> Vec<f64> {
        let mut max_error = vec![0.0f64; self.num_cells()];
        for col in 0..self.num_col_ {
            let cell = self.cell_[col] as usize;
            max_error[cell] = max_error[cell].max(error[col]);
        }
        max_error
    }

    /// the errors of the lower or upper bounds of the merged columns, from those
    /// of the columns before. the bounds of integer columns have none.
    /// `lp` is the merged model
    pub fn merge_bound_errors(&self, lp: &HighsLp, error: &[f64]) -> Vec<f64> {
        let max_error = self.max_errors(error);
        let mut merged = vec![0.0; lp.num_col_ as usize];
        for col in 0..self.num_col_ {
            if self.new_col_index_[col] != -1 {
                merged[self.new_col_index_[col] as usize] = max_error[self.cell_[col] as usize];
            }
        }
        merged
    }

    /// replace the model, which must be the one that the classes were found for,
    /// by the merged one. row_magnitude has the largest side that each row has
    /// had in presolve, and gets those of the merged rows. cost_error has bounds
    /// on the errors of the costs, and gets those of the merged columns
    pub fn merge_model(&mut self, lp: &mut HighsLp, row_magnitude: &mut Vec<f64>, cost_error: &mut Vec<f64>) {
        let num_cell = self.num_cells();
        let num_col = self.num_col_;
        // columns that stay keep their order, and new ones come behind them
        let mut col_of_cell: Vec<HighsInt> = vec![-1; num_cell];
        let mut kept_cols: Vec<usize> = Vec::new();
        self.new_col_index_ = vec![-1; num_col];
        for col in 0..num_col {
            let cell = self.cell_[col] as usize;
            if col_of_cell[cell] != -1 || (self.is_mergeable(cell) && self.is_integer(lp, cell)) {
                continue;
            }
            self.new_col_index_[col] = kept_cols.len() as HighsInt;
            col_of_cell[cell] = self.new_col_index_[col];
            kept_cols.push(col);
        }
        for merged in &self.classes_ {
            if !merged.integral {
                continue;
            }
            col_of_cell[self.cell_[merged.col as usize] as usize] = kept_cols.len() as HighsInt;
            kept_cols.push(merged.col as usize);
        }

        // each class of rows becomes the first of them. it is multiplied by the size
        // of the class if the coefficient of a merged integer column would not be
        // whole otherwise. all rows of the class are added up then
        let mut done = vec![false; num_cell];
        let mut row_lower: Vec<f64> = Vec::new();
        let mut row_upper: Vec<f64> = Vec::new();
        let mut row_names: Vec<String> = Vec::new();
        let mut row_index: Vec<HighsInt> = Vec::new();
        let mut col_index: Vec<HighsInt> = Vec::new();
        let mut coefficient: Vec<f64> = Vec::new();
        let mut sums = CellSums::new(num_cell);
        let mut num_entry: Vec<HighsInt> = vec![0; num_cell];
        let mut first_value = vec![0.0; num_cell];
        let mut varies = vec![false; num_cell];
        // the rows of a class have the same sides, but these need not be equally
        // exact
        let mut cell_magnitude = vec![0.0f64; num_cell];
        for row in 0..self.num_row_ {
            let magnitude = &mut cell_magnitude[self.cell_[num_col + row] as usize];
            *magnitude = magnitude.max(row_magnitude[row]);
        }
        row_magnitude.clear();
        self.new_row_index_ = vec![-1; self.num_row_];
        for row in 0..self.num_row_ {
            let row_cell = self.cell_[num_col + row] as usize;
            if done[row_cell] {
                continue;
            }
            done[row_cell] = true;
            for el in range(&self.ar_start_, row) {
                let cell = self.cell_[self.ar_index_[el] as usize];
                sums.add(cell, self.ar_value_[el]);
                let cell = cell as usize;
                if num_entry[cell] == 0 {
                    first_value[cell] = self.ar_value_[el];
                    varies[cell] = false;
                } else if self.ar_value_[el] != first_value[cell] {
                    varies[cell] = true;
                }
                num_entry[cell] += 1;
            }
            // whether the row is open for a merged integer class, see
            // dissolve_unsplittable
            let is_open: Vec<bool> = sums
                .cells
                .iter()
                .map(|&cell| {
                    let cell = cell as usize;
                    self.is_integer(lp, cell) && (varies[cell] || num_entry[cell] != self.cell_size_[cell])
                })
                .collect();
            let mut scale = 1.0;
            for (&cell, &open) in sums.cells.iter().zip(&is_open) {
                if open && !sums.sum[cell as usize].is_zero() {
                    scale = self.cell_size_[row_cell] as f64;
                }
            }
            let new_row = row_lower.len() as HighsInt;
            let num_nz = coefficient.len();
            for (&cell, &open) in sums.cells.iter().zip(&is_open) {
                let cell = cell as usize;
                let merged_value = if open {
                    sums.sum[cell].hi * scale / self.cell_size_[cell] as f64
                } else if self.is_integer(lp, cell) {
                    first_value[cell] * scale
                } else {
                    sums.sum[cell].hi * scale
                };
                num_entry[cell] = 0;
                if merged_value == 0.0 {
                    continue;
                }
                row_index.push(new_row);
                col_index.push(col_of_cell[cell]);
                coefficient.push(merged_value);
            }
            sums.clear();
            // a row in which everything cancels says nothing, unless it is infeasible
            if coefficient.len() == num_nz && lp.row_lower_[row] <= 0.0 && lp.row_upper_[row] >= 0.0 {
                continue;
            }
            self.new_row_index_[row] = new_row;
            row_lower.push(lp.row_lower_[row] * scale);
            row_upper.push(lp.row_upper_[row] * scale);
            row_magnitude.push(cell_magnitude[row_cell] * scale);
            if !lp.row_names_.is_empty() {
                row_names.push(std::mem::take(&mut lp.row_names_[row]));
            }
        }

        let new_num_col = kept_cols.len();
        let mut col_cost = Vec::with_capacity(new_num_col);
        let max_error = self.max_errors(cost_error);
        cost_error.clear();
        let mut col_lower = Vec::with_capacity(new_num_col);
        let mut col_upper = Vec::with_capacity(new_num_col);
        let mut integrality = Vec::with_capacity(new_num_col);
        let mut col_names: Vec<String> = Vec::new();
        for &col in &kept_cols {
            let cell = self.cell_[col] as usize;
            let is_sum = self.is_mergeable(cell) && self.is_integer(lp, cell);
            let size = self.cell_size_[cell] as f64;
            let cost_factor = if is_sum { 1.0 } else { size };
            let bound_factor = if is_sum { size } else { 1.0 };
            col_cost.push(lp.col_cost_[col] * cost_factor);
            cost_error.push(max_error[cell] * cost_factor);
            col_lower.push(lp.col_lower_[col] * bound_factor);
            col_upper.push(lp.col_upper_[col] * bound_factor);
            // the common value of columns that are implied integer need not be whole
            integrality.push(if self.is_mergeable(cell) && !is_sum {
                HighsVarType::kContinuous
            } else {
                lp.integrality_[col]
            });
            if !lp.col_names_.is_empty() {
                col_names.push(std::mem::take(&mut lp.col_names_[col]));
            }
        }

        let mut a_start: Vec<HighsInt> = vec![0; new_num_col + 1];
        for &col in &col_index {
            a_start[col as usize + 1] += 1;
        }
        for col in 0..new_num_col {
            a_start[col + 1] += a_start[col];
        }
        let mut next = a_start[..new_num_col].to_vec();
        let mut a_index: Vec<HighsInt> = vec![0; coefficient.len()];
        let mut a_value = vec![0.0; coefficient.len()];
        for el in 0..coefficient.len() {
            let pos = next[col_index[el] as usize] as usize;
            next[col_index[el] as usize] += 1;
            a_index[pos] = row_index[el];
            a_value[pos] = coefficient[el];
        }

        if lp.fme_obj_col_ >= 0 {
            lp.fme_obj_col_ = self.new_col_index_[lp.fme_obj_col_ as usize];
        }
        // the classes and cells are only valid for the model as it was
        lp.num_col_ = new_num_col as HighsInt;
        lp.num_row_ = row_lower.len() as HighsInt;
        lp.col_cost_ = col_cost;
        lp.col_lower_ = col_lower;
        lp.col_upper_ = col_upper;
        lp.integrality_ = integrality;
        lp.col_names_ = col_names;
        lp.row_lower_ = row_lower;
        lp.row_upper_ = row_upper;
        lp.row_names_ = row_names;
        lp.a_matrix_.start_ = a_start;
        lp.a_matrix_.index_ = a_index;
        lp.a_matrix_.value_ = a_value;
        lp.set_matrix_dimensions();
    }

    /// register the classes for postsolve, once the model is merged
    pub fn add_reduction(&self, postsolve_stack: &mut HighsPostsolveStack) {
        postsolve_stack.merged_columns(
            self.num_node_,
            self.classes_.clone(),
            self.members_.clone(),
            &self.new_row_index_,
            &self.new_col_index_,
        );
    }
}
