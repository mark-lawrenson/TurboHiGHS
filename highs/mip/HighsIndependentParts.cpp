/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsIndependentParts.h"

#include <algorithm>
#include <cassert>

#include "util/HighsDisjointSets.h"

HighsIndependentParts::HighsIndependentParts(const HighsLp& lp) : lp_(lp) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  HighsDisjointSets<> sets(lp.num_col_);
  std::vector<HighsInt> col_of_row(lp.num_row_, -1);
  for (HighsInt col = 0; col != lp.num_col_; ++col)
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el) {
      HighsInt& other = col_of_row[matrix.index_[el]];
      if (other == -1)
        other = col;
      else
        sets.merge(other, col);
    }

  num_empty_rows_ =
      HighsInt(std::count(col_of_row.begin(), col_of_row.end(), -1));

  std::vector<HighsInt> size(lp.num_col_, 0);
  std::vector<HighsInt> set(lp.num_col_);
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    set[col] = sets.getSet(col);
    ++size[set[col]];
  }
  std::vector<HighsInt> first;
  for (HighsInt col = 0; col != lp.num_col_; ++col)
    if (size[col]) first.push_back(col);
  std::stable_sort(first.begin(), first.end(),
                   [&](HighsInt a, HighsInt b) { return size[a] > size[b]; });

  // From here on size holds where the next column of the set goes
  start_.push_back(0);
  for (const HighsInt s : first) {
    start_.push_back(start_.back() + size[s]);
    size[s] = start_[start_.size() - 2];
  }
  cols_.resize(lp.num_col_);
  position_.resize(lp.num_col_);
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    position_[col] = size[set[col]]++;
    cols_[position_[col]] = col;
  }
}

std::vector<HighsInt> HighsIndependentParts::rows(const HighsInt part) const {
  const HighsSparseMatrix& matrix = lp_.a_matrix_;
  std::vector<HighsInt> rows;
  for (HighsInt k = start_[part]; k != start_[part + 1]; ++k)
    rows.insert(rows.end(), matrix.index_.begin() + matrix.start_[cols_[k]],
                matrix.index_.begin() + matrix.start_[cols_[k] + 1]);
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

HighsLp HighsIndependentParts::extract(
    const HighsInt part, const std::vector<HighsInt>& rows) const {
  const HighsSparseMatrix& matrix = lp_.a_matrix_;
  HighsLp lp;
  lp.sense_ = ObjSense::kMinimize;
  lp.has_rounded_integer_ = lp_.has_rounded_integer_;
  lp.has_rounded_numbers_ = lp_.has_rounded_numbers_;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_.assign(1, 0);
  for (HighsInt k = start_[part]; k != start_[part + 1]; ++k) {
    const HighsInt col = cols_[k];
    lp.col_cost_.push_back(lp_.col_cost_[col]);
    lp.col_lower_.push_back(lp_.col_lower_[col]);
    lp.col_upper_.push_back(lp_.col_upper_[col]);
    lp.integrality_.push_back(lp_.integrality_[col]);
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el) {
      lp.a_matrix_.index_.push_back(HighsInt(
          std::lower_bound(rows.begin(), rows.end(), matrix.index_[el]) -
          rows.begin()));
      lp.a_matrix_.value_.push_back(matrix.value_[el]);
    }
    lp.a_matrix_.start_.push_back(HighsInt(lp.a_matrix_.index_.size()));
  }
  for (const HighsInt row : rows) {
    lp.row_lower_.push_back(lp_.row_lower_[row]);
    lp.row_upper_.push_back(lp_.row_upper_[row]);
  }
  lp.num_col_ = numCols(part);
  lp.num_row_ = HighsInt(rows.size());
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  return lp;
}
