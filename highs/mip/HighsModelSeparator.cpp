/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsModelSeparator.h"

#include <cmath>

#include "mip/HighsCutPool.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"

bool HighsModelSeparatorRunner::runsHere(const HighsMipSolver& mipsolver,
                                         bool atNodes) {
  return !atNodes && !mipsolver.submip && !mipsolver.whole_;
}

bool HighsModelSeparatorRunner::separateFirst(
    const HighsLpRelaxation& lpRelaxation, HighsCutPool& cutpool) {
  const HighsMipSolver& mipsolver = lpRelaxation.getMipSolver();
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  if (!started_) {
    started_ = true;
    found_structure_ = separator_->start(*mipsolver.orig_model_);
  }
  if (!found_structure_) return false;

  const std::vector<double>& reduced = lpRelaxation.getSolution().col_value;
  if (static_cast<HighsInt>(reduced.size()) < mipsolver.numCol()) return false;
  HighsSolution solution;
  solution.col_value.assign(reduced.begin(),
                            reduced.begin() + mipsolver.numCol());
  solution.value_valid = true;
  mipsolver.mipdata_->postSolveStack.undoPrimal(*mipsolver.options_mip_,
                                                solution, -1, true);
  HighsModelRows offered;
  separator_->separate(solution.col_value, offered);

  HighsInt num_formless = 0;
  HighsInt num_added = 0;
  cutpool.holds_at_any_cost = true;
  for (HighsModelRows::Row& row : offered.rows_) {
    if (!mipdata.postSolveStack.transformRowToPresolvedSpace(row.col, row.value,
                                                             row.upper)) {
      ++num_formless;
      continue;
    }
    // Leave out coefficients that are rounding errors, at the bound of the
    // column where the term is smallest. The bounds are those of the model,
    // because the cutoff can have tightened those of the domain
    bool integral = true;
    bool usable = true;
    double activity = 0.0;
    size_t len = 0;
    for (size_t i = 0; i != row.col.size(); ++i) {
      const HighsInt col = row.col[i];
      const double value = row.value[i];
      if (std::fabs(value) <= mipdata.epsilon) {
        const double bound = value > 0 ? mipsolver.model_->col_lower_[col]
                                       : mipsolver.model_->col_upper_[col];
        usable = usable && std::fabs(bound) != kHighsInf;
        row.upper -= value * bound;
        continue;
      }
      integral = integral && value == std::round(value) &&
                 mipsolver.variableType(col) != HighsVarType::kContinuous;
      activity += value * reduced[col];
      row.col[len] = col;
      row.value[len++] = value;
    }
    if (integral) row.upper = std::floor(row.upper + mipdata.feastol);
    if (!usable || len == 0 || activity <= row.upper + 10 * mipdata.feastol)
      continue;
    ++num_added;
    cutpool.addCut(mipsolver, row.col.data(), row.value.data(),
                   static_cast<HighsInt>(len), row.upper, integral);
  }
  cutpool.holds_at_any_cost = false;
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Plug-in %s: %d rows offered, %d added, %d that the presolved "
              "model has no form of\n",
              cutpool.source, int(offered.rows_.size()), int(num_added),
              int(num_formless));
  return num_added > 0;
}
