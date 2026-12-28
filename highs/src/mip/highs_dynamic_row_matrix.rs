//! Port of `mip/HighsDynamicRowMatrix.h` and `mip/HighsDynamicRowMatrix.cpp`.
use crate::util::highs_int::HighsInt;
use std::collections::BTreeSet;

/// A nonzero of a linked row as its column stores it. The position of the
/// nonzero in the row arrays finds its slot again
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnEntry {
    pub value: f64,
    pub row: HighsInt,
    pub pos: HighsInt,
}

/// The place of a column's entries, and how many of them are left from rows
/// that have been unlinked. Their row is -1. They stay until the column is
/// tidied up
#[derive(Clone, Copy, Debug, Default)]
pub struct Column {
    pub start: HighsInt,
    pub size: HighsInt,
    pub capacity: HighsInt,
    pub num_unlinked: HighsInt,
}

/// The columns with their entries of one sign, side by side in the order in
/// which the rows were linked. They are visited from the back, the latest row
/// first
#[derive(Clone, Debug, Default)]
pub struct Columns {
    pub entries: Vec<ColumnEntry>,
    pub cols: Vec<Column>,
}

impl Columns {
    fn new(ncols: HighsInt) -> Self {
        Columns { entries: Vec::new(), cols: vec![Column::default(); ncols as usize] }
    }

    #[inline]
    fn for_each_entry<F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, mut f: F) {
        let c = &self.cols[col as usize];
        let start = c.start as usize;
        for entry in self.entries[start..start + c.size as usize].iter().rev() {
            if entry.row != -1 && !f(entry.row, entry.value) {
                break;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsDynamicRowMatrix {
    /// vector of index ranges in the index and value arrays of AR for each row
    pub ar_range_: Vec<(HighsInt, HighsInt)>,
    /// column indices for each nonzero in AR
    pub ar_index_: Vec<HighsInt>,
    /// values for each nonzero in AR
    pub ar_value_: Vec<f64>,

    pub cols_pos_: Columns,
    pub cols_neg_: Columns,

    /// slot in its column for each nonzero of a linked row
    pub col_slot_: Vec<HighsInt>,

    pub cols_linked: Vec<u8>,

    /// ordered set of free spaces (length, start) in the row arrays
    pub freespaces_: BTreeSet<(HighsInt, HighsInt)>,

    /// deleted rows whose indices can be reused
    pub deletedrows_: Vec<HighsInt>,
}

impl HighsDynamicRowMatrix {
    pub fn new(ncols: HighsInt) -> Self {
        HighsDynamicRowMatrix {
            cols_pos_: Columns::new(ncols),
            cols_neg_: Columns::new(ncols),
            ..Default::default()
        }
    }

    pub fn columns_linked(&self, rowindex: HighsInt) -> bool {
        self.cols_linked[rowindex as usize] != 0
    }

    /// adds a row to the matrix with the given values and returns its index
    pub fn add_row(&mut self, Rindex: &[HighsInt], Rvalue: &[f64], Rlen: HighsInt, linkCols: bool) -> HighsInt {
        let rowindex: HighsInt;
        let start: HighsInt;
        let end: HighsInt;

        // insert the row in an existing empty space or append the values to the
        // end if no space that is large enough exists
        let found = if self.freespaces_.is_empty() {
            None
        } else {
            self.freespaces_.range((Rlen, -1 as HighsInt)..).next().copied()
        };
        match found {
            None => {
                start = self.ar_index_.len() as HighsInt;
                end = start + Rlen;
                let e = end as usize;
                self.ar_index_.resize(e, 0);
                self.ar_value_.resize(e, 0.0);
                self.col_slot_.resize(e, 0);
            }
            Some(freeslot) => {
                self.freespaces_.remove(&freeslot);
                start = freeslot.1;
                end = start + Rlen;
                // if the space was not completely occupied, we register the
                // remainder of it again
                if freeslot.0 > Rlen {
                    self.freespaces_.insert((freeslot.0 - Rlen, end));
                }
            }
        }

        // register the range of values for this row with a reused or a new index
        if let Some(r) = self.deletedrows_.pop() {
            rowindex = r;
            self.ar_range_[r as usize] = (start, end);
            self.cols_linked[r as usize] = linkCols as u8;
        } else {
            rowindex = self.ar_range_.len() as HighsInt;
            self.ar_range_.push((start, end));
            self.cols_linked.push(linkCols as u8);
        }

        for i in start..end {
            let iu = i as usize;
            self.ar_index_[iu] = Rindex[(i - start) as usize];
            self.ar_value_[iu] = Rvalue[(i - start) as usize];
        }

        // link the row values to the columns
        if !linkCols {
            return rowindex;
        }

        for i in start..end {
            self.link_entry(rowindex, i);
        }

        rowindex
    }

    /// links the nonzero at the given position of the row arrays to its column
    fn link_entry(&mut self, rowindex: HighsInt, pos: HighsInt) {
        let p = pos as usize;
        let value = self.ar_value_[p];
        let columns = if value > 0.0 { &mut self.cols_pos_ } else { &mut self.cols_neg_ };
        let entries = &mut columns.entries;
        let col = &mut columns.cols[self.ar_index_[p] as usize];
        if col.size == col.capacity {
            // The column moves to the end with twice the room. The places it
            // leaves behind are never more than those it has
            let start = entries.len();
            col.capacity = std::cmp::max(4, 2 * col.size);
            entries.resize(start + col.capacity as usize, ColumnEntry::default());
            let old = col.start as usize;
            entries.copy_within(old..old + col.size as usize, start);
            col.start = start as HighsInt;
        }
        self.col_slot_[p] = col.size;
        entries[(col.start + col.size) as usize] = ColumnEntry { value, row: rowindex, pos };
        col.size += 1;
    }

    /// takes the nonzeros of a linked row out of their columns
    fn unlink_entries(&mut self, rowindex: HighsInt) {
        let (start, end) = self.ar_range_[rowindex as usize];
        for i in start as usize..end as usize {
            let columns = if self.ar_value_[i] > 0.0 { &mut self.cols_pos_ } else { &mut self.cols_neg_ };
            let col = &mut columns.cols[self.ar_index_[i] as usize];
            let first = col.start as usize;
            let entries = &mut columns.entries[first..first + col.size as usize];
            let slot = self.col_slot_[i] as usize;
            debug_assert!(entries[slot].row == rowindex);
            entries[slot].row = -1;
            col.num_unlinked += 1;
            if 2 * col.num_unlinked > col.size {
                // `dropUnlinked`: take the entries of unlinked rows out
                let mut num_kept = 0;
                for k in 0..entries.len() {
                    let entry = entries[k];
                    if entry.row == -1 {
                        continue;
                    }
                    entries[num_kept] = entry;
                    self.col_slot_[entry.pos as usize] = num_kept as HighsInt;
                    num_kept += 1;
                }
                col.size = num_kept as HighsInt;
                col.num_unlinked = 0;
            }
        }
    }

    pub fn unlink_columns(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        if self.cols_linked[r] == 0 {
            return;
        }
        self.cols_linked[r] = 0;
        self.unlink_entries(rowindex);
    }

    /// removes the row with the given index from the matrix, afterwards the
    /// index can be reused for new rows
    pub fn remove_row(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        let (start, end) = self.ar_range_[r];
        if self.cols_linked[r] != 0 {
            self.unlink_entries(rowindex);
        }
        self.deletedrows_.push(rowindex);
        self.freespaces_.insert((end - start, start));
        // set the range to -1,-1 to indicate a deleted row
        self.ar_range_[r] = (-1, -1);
    }

    pub fn nonzero_capacity(&self) -> usize {
        self.ar_value_.len()
    }

    /// `forEachColumnEntry<kPositive>`: calls `f(row, value)` for the positive
    /// or the negative entries of the column until it returns false, the row
    /// that was linked last first.
    #[inline]
    pub fn for_each_column_entry<const POSITIVE: bool, F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, f: F) {
        if POSITIVE { &self.cols_pos_ } else { &self.cols_neg_ }.for_each_entry(col, f);
    }

    /// Also counts entries of unlinked rows that the column still holds.
    pub fn has_column_entries(&self, col: HighsInt) -> bool {
        self.cols_pos_.cols[col as usize].size != 0 || self.cols_neg_.cols[col as usize].size != 0
    }

    pub fn get_num_rows(&self) -> HighsInt {
        self.ar_range_.len() as HighsInt
    }

    pub fn get_num_del_rows(&self) -> HighsInt {
        self.deletedrows_.len() as HighsInt
    }

    pub fn get_row_start(&self, row: HighsInt) -> HighsInt {
        self.ar_range_[row as usize].0
    }

    pub fn get_row_end(&self, row: HighsInt) -> HighsInt {
        self.ar_range_[row as usize].1
    }

    pub fn get_ar_index(&self) -> &[HighsInt] {
        &self.ar_index_
    }

    pub fn get_ar_value(&self) -> &[f64] {
        &self.ar_value_
    }
}
