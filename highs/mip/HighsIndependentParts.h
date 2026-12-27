/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsIndependentParts.h
 * @brief Finds the parts of a model that share no row, so that each can be
 * solved alone
 */
#ifndef MIP_HIGHS_INDEPENDENT_PARTS_H_
#define MIP_HIGHS_INDEPENDENT_PARTS_H_

#include <vector>

#include "lp_data/HighsLp.h"

class HighsIndependentParts {
 public:
  // Parts of fewer columns than this on average are not worth it to solve each
  // alone. The solve of a tiny model takes about 10 ms
  static constexpr HighsInt kMinMeanCols = 50;

  explicit HighsIndependentParts(const HighsLp& lp);

  HighsInt numParts() const { return HighsInt(start_.size()) - 1; }
  // The part with the most columns comes first
  HighsInt numCols(const HighsInt part) const {
    return start_[part + 1] - start_[part];
  }

  // The column of the model that is column i of the part
  HighsInt col(const HighsInt part, const HighsInt i) const {
    return cols_[start_[part] + i];
  }
  // The column of the part that is this column of the model, or -1
  HighsInt colInPart(const HighsInt part, const HighsInt col) const {
    const HighsInt i = position_[col] - start_[part];
    return i >= 0 && i < numCols(part) ? i : -1;
  }

  // Rows without an entry, which belong to no part
  HighsInt numEmptyRows() const { return num_empty_rows_; }

  // The rows of one part, in the order of the model
  std::vector<HighsInt> rows(const HighsInt part) const;
  // The model of one part, with its rows. It is to be minimised, like a
  // presolved model, and has no offset
  HighsLp extract(const HighsInt part, const std::vector<HighsInt>& rows) const;

 private:
  const HighsLp& lp_;
  // The columns of one part after the other, and where each part starts
  std::vector<HighsInt> cols_;
  std::vector<HighsInt> start_;
  // Where each column is in cols_
  std::vector<HighsInt> position_;
  HighsInt num_empty_rows_;
};

#endif
