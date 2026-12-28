//! Port of `highs/mip/HighsIndependentParts.cpp`, `highs/mip/HighsIndependentParts.h`:
//! finds the parts of a model that share no row, so that each can be solved
//! alone.
//!
//! PORT-LATER: nothing calls this yet. Its callers are HighsMipSolver and
//! HighsCliqueTable.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{MatrixFormat, ObjSense};
use crate::lp_data::highs_lp::HighsLp;
use crate::util::highs_disjoint_sets::HighsDisjointSets;
use crate::util::highs_int::HighsInt;

pub struct HighsIndependentParts<'a> {
    lp: &'a HighsLp,
    /// The columns of one part after the other, and where each part starts
    cols: Vec<HighsInt>,
    start: Vec<HighsInt>,
    /// Where each column is in cols
    position: Vec<HighsInt>,
    num_empty_rows: HighsInt,
}

impl<'a> HighsIndependentParts<'a> {
    /// Parts of fewer columns than this on average are not worth it to solve each
    /// alone. The solve of a tiny model takes about 10 ms
    pub const kMinMeanCols: HighsInt = 50;

    pub fn new(lp: &'a HighsLp) -> Self {
        let matrix = &lp.a_matrix_;
        debug_assert!(matrix.is_colwise());
        let num_col = lp.num_col_ as usize;
        let mut sets: HighsDisjointSets = HighsDisjointSets::new(lp.num_col_);
        let mut col_of_row: Vec<HighsInt> = vec![-1; lp.num_row_ as usize];
        for col in 0..num_col {
            for &row in &matrix.index_[matrix.start_[col] as usize..matrix.start_[col + 1] as usize] {
                let other = &mut col_of_row[row as usize];
                if *other == -1 {
                    *other = col as HighsInt;
                } else {
                    sets.merge(*other, col as HighsInt);
                }
            }
        }

        let num_empty_rows = col_of_row.iter().filter(|&&col| col == -1).count() as HighsInt;

        let mut size: Vec<HighsInt> = vec![0; num_col];
        let mut set: Vec<HighsInt> = vec![0; num_col];
        for col in 0..num_col {
            set[col] = sets.get_set(col as HighsInt);
            size[set[col] as usize] += 1;
        }
        let mut first: Vec<usize> = (0..num_col).filter(|&col| size[col] != 0).collect();
        // std::stable_sort
        first.sort_by(|&a, &b| size[b].cmp(&size[a]));

        // From here on size holds where the next column of the set goes
        let mut start: Vec<HighsInt> = vec![0];
        for s in first {
            let begin = *start.last().unwrap();
            start.push(begin + size[s]);
            size[s] = begin;
        }
        let mut cols: Vec<HighsInt> = vec![0; num_col];
        let mut position: Vec<HighsInt> = vec![0; num_col];
        for col in 0..num_col {
            let next = &mut size[set[col] as usize];
            position[col] = *next;
            cols[*next as usize] = col as HighsInt;
            *next += 1;
        }
        HighsIndependentParts { lp, cols, start, position, num_empty_rows }
    }

    pub fn num_parts(&self) -> HighsInt {
        self.start.len() as HighsInt - 1
    }

    /// The part with the most columns comes first
    pub fn num_cols(&self, part: HighsInt) -> HighsInt {
        self.start[part as usize + 1] - self.start[part as usize]
    }

    /// The column of the model that is column i of the part
    pub fn col(&self, part: HighsInt, i: HighsInt) -> HighsInt {
        self.cols[(self.start[part as usize] + i) as usize]
    }

    /// The column of the part that is this column of the model, or -1
    pub fn col_in_part(&self, part: HighsInt, col: HighsInt) -> HighsInt {
        let i = self.position[col as usize] - self.start[part as usize];
        if i >= 0 && i < self.num_cols(part) { i } else { -1 }
    }

    /// Rows without an entry, which belong to no part
    pub fn num_empty_rows(&self) -> HighsInt {
        self.num_empty_rows
    }

    fn part_cols(&self, part: HighsInt) -> &[HighsInt] {
        &self.cols[self.start[part as usize] as usize..self.start[part as usize + 1] as usize]
    }

    /// The rows of one part, in the order of the model
    pub fn rows(&self, part: HighsInt) -> Vec<HighsInt> {
        let matrix = &self.lp.a_matrix_;
        let mut rows: Vec<HighsInt> = Vec::new();
        for &col in self.part_cols(part) {
            let col = col as usize;
            rows.extend_from_slice(&matrix.index_[matrix.start_[col] as usize..matrix.start_[col + 1] as usize]);
        }
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// The model of one part, with its rows. It is to be minimised, like a
    /// presolved model, and has no offset
    pub fn extract(&self, part: HighsInt, rows: &[HighsInt]) -> HighsLp {
        let model = self.lp;
        let matrix = &model.a_matrix_;
        let mut lp = HighsLp::default();
        lp.sense_ = ObjSense::kMinimize;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = vec![0];
        for &col in self.part_cols(part) {
            let col = col as usize;
            lp.col_cost_.push(model.col_cost_[col]);
            lp.col_lower_.push(model.col_lower_[col]);
            lp.col_upper_.push(model.col_upper_[col]);
            lp.integrality_.push(model.integrality_[col]);
            for el in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                // std::lower_bound
                lp.a_matrix_.index_.push(rows.partition_point(|&row| row < matrix.index_[el]) as HighsInt);
                lp.a_matrix_.value_.push(matrix.value_[el]);
            }
            let end = lp.a_matrix_.index_.len() as HighsInt;
            lp.a_matrix_.start_.push(end);
        }
        for &row in rows {
            lp.row_lower_.push(model.row_lower_[row as usize]);
            lp.row_upper_.push(model.row_upper_[row as usize]);
        }
        lp.num_col_ = self.num_cols(part);
        lp.num_row_ = rows.len() as HighsInt;
        lp.a_matrix_.num_col_ = lp.num_col_;
        lp.a_matrix_.num_row_ = lp.num_row_;
        lp
    }
}
