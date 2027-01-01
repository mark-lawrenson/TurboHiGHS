/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef PRESOLVE_HIGHS_PRESOLVE_INITIAL_SWEEP_H_
#define PRESOLVE_HIGHS_PRESOLVE_INITIAL_SWEEP_H_

#include "lp_data/HConst.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"

namespace presolve {

class HighsPostsolveStack;

class HPresolveInitialSweep {
 public:
  enum class Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
  };

  // row_magnitude gets, for each row that is left, the largest side that the
  // row has had, or 0 if the sweep hasn't changed its sides
  HPresolveInitialSweep(HighsLp& lp, const HighsOptions& options,
                        const std::vector<HighsBool>& allow_rule,
                        const double primal_feastol,
                        std::vector<double>& row_magnitude);

  Result run(HighsPostsolveStack& postsolve_stack);

  HighsInt numDeletedRows() const { return num_deleted_rows_; }
  HighsInt numDeletedCols() const { return num_deleted_cols_; }
  // whether a singleton row gave a column a bound that isn't exact
  bool roundedColBound() const { return rounded_col_bound_; }

 private:
  HighsLp& lp_;
  const HighsOptions& options_;
  const std::vector<HighsBool>& allow_rule_;
  const double primal_feastol_;
  std::vector<double>& row_magnitude_;
  HighsInt num_deleted_rows_;
  HighsInt num_deleted_cols_;
  bool rounded_col_bound_ = false;

  Result checkColBounds(HighsInt col, bool& isFixed);
  Result emptyCol(HighsPostsolveStack& postsolve_stack, HighsInt col);
  void removeFixedCol(HighsInt col);
  void increaseRowMagnitude(HighsInt row, double value);
  // the largest side that a row has had
  double sideMagnitude(HighsInt row) const;
  double sideError(HighsInt row) const;
  Result emptyRow(HighsPostsolveStack& postsolve_stack, HighsInt row);
  Result singletonRow(HighsPostsolveStack& postsolve_stack, HighsInt row,
                      HighsInt col, double val);
  double getMaxAbsColVal(HighsInt col) const;
};

}  // namespace presolve
#endif
