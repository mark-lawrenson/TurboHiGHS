/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsCutLog.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "mip/HighsMipSolverData.h"

static bool sameModel(const HighsLp& a, const HighsLp& b) {
  return a.col_lower_ == b.col_lower_ && a.col_upper_ == b.col_upper_ &&
         a.col_cost_ == b.col_cost_ && a.integrality_ == b.integrality_ &&
         a.row_lower_ == b.row_lower_ && a.row_upper_ == b.row_upper_ &&
         a.a_matrix_ == b.a_matrix_;
}

void HighsCutLog::writeModel(const HighsLp& lp, HighsInt num_restarts) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  // While a restart moves old cuts to the pool, the matrix still has their rows
  std::vector<std::vector<std::pair<HighsInt, double>>> rows(
      std::max(lp.num_row_, matrix.num_row_));
  for (HighsInt col = 0; col != lp.num_col_; ++col)
    for (HighsInt i = matrix.start_[col]; i != matrix.start_[col + 1]; ++i) {
      if (matrix.index_[i] >= static_cast<HighsInt>(rows.size()))
        rows.resize(matrix.index_[i] + 1);
      rows[matrix.index_[i]].emplace_back(col, matrix.value_[i]);
    }
  fprintf(file_, "M %d %d %d\n", int(lp.num_col_), int(lp.num_row_),
          int(num_restarts));
  for (HighsInt col = 0; col != lp.num_col_; ++col)
    fprintf(file_, "J %.17g %.17g %d %.17g\n", lp.col_lower_[col],
            lp.col_upper_[col],
            int(!lp.integrality_.empty() &&
                lp.integrality_[col] != HighsVarType::kContinuous),
            lp.col_cost_[col]);
  for (HighsInt row = 0; row != lp.num_row_; ++row) {
    fprintf(file_, "R %.17g %.17g", lp.row_lower_[row], lp.row_upper_[row]);
    for (const auto& entry : rows[row])
      fprintf(file_, " %d:%.17g", int(entry.first), entry.second);
    fprintf(file_, "\n");
  }
}

void HighsCutLog::add(const HighsMipSolver& mipsolver,
                      const HighsCutPool& cutpool, const char* source,
                      const HighsInt* index, const double* value, HighsInt len,
                      double upper) {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  // Within a round a worker can know a better solution than the others
  double cutoff = mipdata.upper_limit;
  for (const HighsMipWorker& worker : mipdata.workers)
    if (&worker.getCutPool() == &cutpool)
      cutoff = std::min(cutoff, worker.upper_limit);
  if (cutpool.holds_at_any_cost) cutoff = kHighsInf;

  std::lock_guard<std::mutex> lock(mutex_);
  if (!sameModel(model_, *mipsolver.model_)) {
    model_ = *mipsolver.model_;
    writeModel(model_, mipdata.numRestarts);
  }
  fprintf(file_, "C %s %.17g %.17g", source, cutoff, upper);
  for (HighsInt i = 0; i != len; ++i)
    fprintf(file_, " %d:%.17g", int(index[i]), value[i]);
  fprintf(file_, "\n");
}
