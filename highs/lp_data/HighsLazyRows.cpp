/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsLazyRows.cpp
 * @brief A MIP that is solved without some of its rows, which the user adds
 * when a solution violates them
 */
#include <algorithm>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsSolution.h"
#include "lp_data/HighsSolve.h"
#include "util/HighsUndoStack.h"
#include "util/HighsUtils.h"

// Asks the user for rows that this solution violates, and adds them to the LP.
// Returns whether the solution violates one of them. Rows that it only misses
// by the tolerance stay, but they are no reason to solve the LP again
static bool addRowsOfUser(HighsMipSolverObject& solver_object, HighsLp& lp) {
  const HighsInfo& info = solver_object.highs_info_;
  const HighsOptions& options = solver_object.options_;
  const std::vector<double>& point = solver_object.solution_.col_value;
  HighsCallback& callback = solver_object.callback_;
  callback.clearHighsCallbackOutput();
  callback.data_out.running_time = solver_object.timer_.read();
  callback.data_out.objective_function_value = info.objective_function_value;
  callback.data_out.mip_node_count = info.mip_node_count;
  callback.data_out.mip_primal_bound = info.objective_function_value;
  callback.data_out.mip_dual_bound = info.mip_dual_bound;
  callback.data_out.mip_gap = info.mip_gap;
  callback.data_out.mip_solution = point;
  callback.clearHighsCallbackInput();
  callback.callbackAction(kCallbackMipDefineLazyConstraints,
                          "MIP lazy constraints");
  const std::vector<HighsLazyRow> rows =
      std::move(callback.data_in.user_lazy_rows);
  callback.clearHighsCallbackInput();
  if (rows.empty()) return false;

  const HighsInt num_new_row = rows.size();
  std::vector<double> lower, upper;
  HighsSparseMatrix matrix;
  matrix.format_ = MatrixFormat::kRowwise;
  matrix.num_col_ = lp.num_col_;
  matrix.num_row_ = num_new_row;
  matrix.start_ = {0};
  for (const HighsLazyRow& row : rows) {
    // As for the rows of a model
    lower.push_back(row.lower <= -options.infinite_bound ? -kHighsInf
                                                         : row.lower);
    upper.push_back(row.upper >= options.infinite_bound ? kHighsInf
                                                        : row.upper);
    matrix.index_.insert(matrix.index_.end(), row.index.begin(),
                         row.index.end());
    matrix.value_.insert(matrix.value_.end(), row.value.begin(),
                         row.value.end());
    matrix.start_.push_back(matrix.index_.size());
  }
  appendRowsToLpVectors(lp, num_new_row, lower, upper);
  lp.a_matrix_.addRows(matrix);
  // Rows that are added to a matrix without entries make it row-wise
  lp.a_matrix_.ensureColwise();
  lp.addRowNames("", num_new_row);
  const HighsInt num_old_row = lp.num_row_;
  lp.num_row_ += num_new_row;

  std::vector<double> row_value;
  lp.a_matrix_.productQuad(row_value, point);
  // As HighsMipSolver::solutionFeasible() judges the rows. Otherwise the next
  // solve could return the same solution again, without end
  std::vector<double> rounding_errors;
  for (HighsInt i = num_old_row; i != lp.num_row_; ++i)
    if (!mipRowFeasible(lp, point, i, row_value[i],
                        options.mip_feasibility_tolerance, rounding_errors))
      return true;
  highsLogUser(options.log_options, HighsLogType::kWarning,
               "The solution satisfies the lazy rows within the tolerance, so "
               "it stands\n");
  return false;
}

HighsStatus solveMipWithLazyRows(HighsMipSolverObject& solver_object,
                                 const std::string& message) {
  const HighsLp& user_lp = solver_object.lp_;
  HighsOptions& options = solver_object.options_;
  HighsInfo& info = solver_object.highs_info_;
  HighsSolution& solution = solver_object.solution_;
  std::vector<HighsObjectiveSolution>& saved =
      solver_object.saved_objective_and_solution_;
  if (options.user_bound_scale != 0) {
    highsLogUser(options.log_options, HighsLogType::kError,
                 "user_bound_scale changes the model, so it can't be used with "
                 "lazy rows\n");
    solution.clear();
    solver_object.model_status_ = HighsModelStatus::kModelError;
    return HighsStatus::kError;
  }

  // The rows are only in a copy, so the model of the user stays as it is
  HighsLp lp = user_lp;
  HighsMipSolverObject round(lp, solution, saved, info, solver_object.callback_,
                             options, solver_object.timer_);
  round.setProfiling(solver_object.profiling_);
  const HighsInt max_nodes = options.mip_max_nodes;
  // Also if a callback throws
  HighsUndoStack options_undo;
  options_undo.save(options.mip_max_nodes);
  const bool limits_nodes = max_nodes != kHighsIInf ||
                            options.mip_max_leaves != kHighsIInf ||
                            options.mip_max_stall_nodes != kHighsIInf;
  // A solution of a MIP without some rows proves a bound for the MIP with them
  const double sense = double(user_lp.sense_);
  double best_bound = -kHighsInf;
  int64_t num_nodes = 0;
  int64_t num_iterations = 0;
  int64_t serial_work = 0;
  bool has_solution;
  HighsStatus status;
  while (true) {
    status = solveMip(round, message);
    num_nodes += info.mip_node_count;
    num_iterations += info.simplex_iteration_count;
    serial_work += info.mip_serial_work;
    if (status != HighsStatus::kError)
      best_bound = std::max(best_bound, sense * info.mip_dual_bound);

    // The rows that are missing can bound the MIP
    if (round.model_status_ == HighsModelStatus::kUnbounded ||
        round.model_status_ == HighsModelStatus::kUnboundedOrInfeasible) {
      highsLogUser(options.log_options, HighsLogType::kWarning,
                   "The MIP is unbounded without the lazy rows that are "
                   "missing. Give its columns bounds\n");
      round.model_status_ = HighsModelStatus::kUnknown;
      status = highsStatusFromHighsModelStatus(round.model_status_);
    }

    has_solution = solution.value_valid && status != HighsStatus::kError &&
                   info.primal_solution_status == kSolutionStatusFeasible;
    if (!has_solution || !addRowsOfUser(round, lp)) break;
    has_solution = false;
    // An improving solution that the user refuses is no reason to stop
    const bool goes_on =
        round.model_status_ == HighsModelStatus::kOptimal ||
        round.model_status_ == HighsModelStatus::kObjectiveTarget ||
        (round.model_status_ == HighsModelStatus::kSolutionLimit &&
         !limits_nodes);
    if (!goes_on) break;
    highsLogUser(options.log_options, HighsLogType::kInfo,
                 "The solution violates lazy rows. Solving the MIP again with "
                 "%d of them\n",
                 int(lp.num_row_ - user_lp.num_row_));
    solution.clear();
    if (max_nodes != kHighsIInf)
      options.mip_max_nodes =
          HighsInt(std::max(int64_t{0}, max_nodes - num_nodes));
  }
  options_undo.reset();
  solver_object.model_status_ = round.model_status_;

  if (has_solution) {
    solution.row_value.resize(user_lp.num_row_);
    // The user has seen only the last solution
    if (saved.size() > 1) saved.erase(saved.begin(), saved.end() - 1);
  } else {
    solution.clear();
    saved.clear();
    info.objective_function_value = kHighsInf;
    getLpKktFailures(options, user_lp, solution, HighsBasis(), info);
    info.max_integrality_violation = kHighsIllegalInfeasibilityMeasure;
    info.mip_gap = kHighsInf;
    if (best_bound > -kHighsInf) info.mip_dual_bound = sense * best_bound;
  }
  info.mip_node_count = num_nodes;
  info.simplex_iteration_count =
      num_iterations > kHighsIInf ? -1 : HighsInt(num_iterations);
  info.mip_serial_work = serial_work;
  return status;
}
