/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsMipSolverData.h"

#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include "../extern/pdqsort/pdqsort.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "mip/HighsCutLog.h"
#include "mip/HighsLanes.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRedcostFixing.h"
#include "mip/MipTimer.h"
#include "parallel/HighsParallel.h"
#include "presolve/HPresolve.h"
#include "util/HighsIntegers.h"

HighsMipSolverData::HighsMipSolverData(HighsMipSolver& mipsolver)
    : mipsolver(mipsolver),
      pseudocosts(1),
      parallel_lock(false),
      heuristics(mipsolver),
      cliquetable(mipsolver.numCol()),
      implications(mipsolver),
      objectiveFunction(mipsolver),
      presolve_status(HighsPresolveStatus::kNotSet),
      cliquesExtracted(false),
      rowMatrixSet(false),
      analyticCenterComputed(false),
      analyticCenterStatus(HighsModelStatus::kNotset),
      detectSymmetries(false),
      numRestarts(0),
      numRestartsRoot(0),
      numCliqueEntriesAfterPresolve(0),
      numCliqueEntriesAfterFirstPresolve(0),
      feastol(0.0),
      epsilon(0.0),
      heuristic_effort(0.0),
      dispfreq(0),
      firstlpsolobj(-kHighsInf),
      rootlpsolobj(-kHighsInf),
      numintegercols(0),
      maxTreeSizeLog2(0),
      pruned_treeweight(0),
      avgrootlpiters(0.0),
      disptime(0.0),
      last_disptime(0.0),
      firstrootlpiters(0),
      num_nodes(0),
      num_leaves(0),
      num_leaves_before_run(0),
      num_nodes_before_run(0),
      total_repair_lp(0),
      total_repair_lp_feasible(0),
      total_repair_lp_iterations(0),
      total_lp_iterations(0),
      heuristic_lp_iterations(0),
      sepa_lp_iterations(0),
      sb_lp_iterations(0),
      total_lp_iterations_before_run(0),
      heuristic_lp_iterations_before_run(0),
      sepa_lp_iterations_before_run(0),
      sb_lp_iterations_before_run(0),
      proven_sub_mip_lp_iterations(0),
      discarded_nodes(0),
      discarded_lp_iterations(0),
      discarded_heuristic_lp_iterations(0),
      discarded_sepa_lp_iterations(0),
      num_disp_lines(0),
      numImprovingSols(0),
      lower_bound(-kHighsInf),
      upper_bound(kHighsInf),
      upper_limit(kHighsInf),
      optimality_limit(kHighsInf),
      debugSolution(mipsolver) {
  domains.emplace_back(mipsolver);
  conflictpools.emplace_back(5 * mipsolver.options_mip_->mip_pool_age_limit,
                             mipsolver.options_mip_->mip_pool_soft_limit);
  cutpools.emplace_back(mipsolver.numCol(),
                        mipsolver.options_mip_->mip_pool_age_limit,
                        mipsolver.options_mip_->mip_pool_soft_limit, 0);
  getDomain().addCutpool(getCutPool());
  getDomain().addConflictPool(getConflictPool());
  worker_clock_stop.store(std::numeric_limits<int64_t>::max(),
                          std::memory_order_relaxed);
  unbounded_node_found.store(false, std::memory_order_relaxed);
}

std::string HighsMipSolverData::solutionSourceToString(
    const int solution_source, const bool code) const {
  if (solution_source == kSolutionSourceNone) {
    if (code) return " ";
    return "None";
    //  } else if (solution_source == kSolutionSourceInitial) {
    //    if (code) return "0";
    //    return "Initial";
  } else if (solution_source == kSolutionSourceBranching) {
    if (code) return "B";
    return "Branching";
  } else if (solution_source == kSolutionSourceCentralRounding) {
    if (code) return "C";
    return "Central rounding";
  } else if (solution_source == kSolutionSourceFeasibilityPump) {
    if (code) return "F";
    return "Feasibility pump";
  } else if (solution_source == kSolutionSourceHeuristic) {
    if (code) return "H";
    return "Heuristic";
  } else if (solution_source == kSolutionSourceShifting) {
    if (code) return "I";
    return "Shifting";
  } else if (solution_source == kSolutionSourceFeasibilityJump) {
    if (code) return "J";
    return "Feasibility jump";
  } else if (solution_source == kSolutionSourceSubMip) {
    if (code) return "L";
    return "Sub-MIP";
  } else if (solution_source == kSolutionSourceEmptyMip) {
    if (code) return "P";
    return "Empty MIP";
  } else if (solution_source == kSolutionSourceRandomizedRounding) {
    if (code) return "R";
    return "Randomized rounding";
  } else if (solution_source == kSolutionSourceSolveLp) {
    if (code) return "S";
    return "Solve LP";
  } else if (solution_source == kSolutionSourceEvaluateNode) {
    if (code) return "T";
    return "Evaluate node";
  } else if (solution_source == kSolutionSourceUnbounded) {
    if (code) return "U";
    return "Unbounded";
  } else if (solution_source == kSolutionSourceUserSolution) {
    if (code) return "X";
    return "User solution";
  } else if (solution_source == kSolutionSourceHighsSolution) {
    if (code) return "Y";
    return "HiGHS solution";
  } else if (solution_source == kSolutionSourceZiRound) {
    if (code) return "Z";
    return "ZI Round";
  } else if (solution_source == kSolutionSourceTrivialZ) {
    if (code) return "z";
    return "Trivial zero";
  } else if (solution_source == kSolutionSourceTrivialL) {
    if (code) return "l";
    return "Trivial lower";
  } else if (solution_source == kSolutionSourceTrivialU) {
    if (code) return "u";
    return "Trivial upper";
  } else if (solution_source == kSolutionSourceTrivialP) {
    if (code) return "p";
    return "Trivial point";
  } else if (solution_source == kSolutionSourceCleanup) {
    if (code) return " ";
    return "";
  } else {
    printf("HighsMipSolverData::solutionSourceToString: Unknown source = %d\n",
           solution_source);
    assert(0 == 111);
    if (code) return "*";
    return "None";
  }
}

double HighsMipSolverData::costRoundingError(const size_t col) const {
  return col < costError.size()
             ? presolve::HPresolve::kRoundingShare * costError[col]
             : 0.0;
}

bool HighsMipSolverData::checkSolution(
    const std::vector<double>& solution) const {
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (solution[i] < mipsolver.model_->col_lower_[i] - feastol) return false;
    if (solution[i] > mipsolver.model_->col_upper_[i] + feastol) return false;
    if (mipsolver.isColInteger(i) && fractionality(solution[i]) > feastol)
      return false;
  }

  return solutionRowFeasible(solution);
}

std::vector<std::tuple<HighsInt, HighsInt, double>>
HighsMipSolverData::getInfeasibleRows(
    const std::vector<double>& solution) const {
  std::vector<std::tuple<HighsInt, HighsInt, double>> infeasibleRows;
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    HighsInt start = ARstart_[i];
    HighsInt end = ARstart_[i + 1];

    HighsCDouble row_activity_quad = 0.0;
    for (HighsInt j = start; j != end; ++j)
      row_activity_quad +=
          static_cast<HighsCDouble>(solution[ARindex_[j]]) * ARvalue_[j];

    double row_activity = static_cast<double>(row_activity_quad);
    if (row_activity > mipsolver.rowUpper(i) + feastol) {
      double difference = std::abs(row_activity - mipsolver.rowUpper(i));
      infeasibleRows.push_back({i, +1, difference});
    }
    if (row_activity < mipsolver.rowLower(i) - feastol) {
      double difference = std::abs(mipsolver.rowLower(i) - row_activity);
      infeasibleRows.push_back({i, -1, difference});
    }
  }
  return infeasibleRows;
}

bool HighsMipSolverData::trySolution(const std::vector<double>& solution,
                                     const int solution_source) {
  if (int(solution.size()) != mipsolver.numCol()) return false;

  HighsCDouble obj = 0;

  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (solution[i] < mipsolver.model_->col_lower_[i] - feastol) return false;
    if (solution[i] > mipsolver.model_->col_upper_[i] + feastol) return false;
    if (mipsolver.isColInteger(i) && fractionality(solution[i]) > feastol)
      return false;

    obj += static_cast<HighsCDouble>(mipsolver.colCost(i)) * solution[i];
  }

  if (!solutionRowFeasible(solution)) return false;

  return addIncumbent(solution, double(obj), solution_source);
}

bool HighsMipSolverData::solutionRowFeasible(
    const std::vector<double>& solution) const {
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    double rowactivity = 0.0;

    HighsInt start = ARstart_[i];
    HighsInt end = ARstart_[i + 1];

    for (HighsInt j = start; j != end; ++j)
      rowactivity += solution[ARindex_[j]] * ARvalue_[j];

    if (rowactivity <= mipsolver.rowUpper(i) + feastol &&
        rowactivity >= mipsolver.rowLower(i) - feastol)
      continue;

    // the row has the room for rounding errors that it has in the check of the
    // solution in the original space
    HighsCDouble activity = 0.0;
    double sum = 0.0;
    for (HighsInt j = start; j != end; ++j) {
      activity +=
          static_cast<HighsCDouble>(solution[ARindex_[j]]) * ARvalue_[j];
      sum += std::fabs(solution[ARindex_[j]] * ARvalue_[j]);
    }
    if (!mipRowFeasible(mipsolver.rowLower(i), static_cast<double>(activity),
                        mipsolver.rowUpper(i), feastol,
                        kRowRoundingError * sum))
      return false;
  }
  return true;
}

HighsModelStatus HighsMipSolverData::trivialHeuristics() {
  //  printf("\nHighsMipSolverData::trivialHeuristics() Number of continuous
  //  columns is %d\n",
  //	 int(continuous_cols.size()));
  if (continuous_cols.size() > 0) return HighsModelStatus::kNotset;
  const HighsInt num_try_heuristic = 4;
  const std::vector<int> heuristic_source = {
      kSolutionSourceTrivialZ, kSolutionSourceTrivialL, kSolutionSourceTrivialU,
      kSolutionSourceTrivialP};

  std::vector<double> col_lower = mipsolver.model_->col_lower_;
  std::vector<double> col_upper = mipsolver.model_->col_upper_;
  const std::vector<double>& row_lower = mipsolver.model_->row_lower_;
  const std::vector<double>& row_upper = mipsolver.model_->row_upper_;
  const HighsSparseMatrix& matrix = mipsolver.model_->a_matrix_;
  // Determine the following properties, according to which some
  // trivial heuristics are duplicated or fail immediately
  bool all_integer_lower_non_positive = true;
  bool all_integer_lower_zero = true;
  bool all_integer_lower_finite = true;
  bool all_integer_upper_finite = true;
  for (HighsInt integer_col = 0; integer_col < numintegercols; integer_col++) {
    HighsInt iCol = integer_cols[integer_col];
    // Round bounds in to nearest integer
    col_lower[iCol] = std::ceil(col_lower[iCol]);
    col_upper[iCol] = std::floor(col_upper[iCol]);
    const bool legal_bounds =
        col_lower[iCol] <= col_upper[iCol] && col_lower[iCol] < kHighsInf &&
        col_upper[iCol] > -kHighsInf && !std::isnan(col_lower[iCol]) &&
        !std::isnan(col_upper[iCol]);
    if (!legal_bounds) {
      assert(legal_bounds);
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                   "HighsMipSolverData::trivialHeuristics() has detected "
                   "infeasible/illegal bounds [%g, %g] for column %d: MIP is "
                   "infeasible\n",
                   col_lower[iCol], col_upper[iCol], int(iCol));
      return HighsModelStatus::kInfeasible;
    }
    // If bounds are inconsistent then MIP is infeasible
    if (col_lower[iCol] > col_upper[iCol]) return HighsModelStatus::kInfeasible;

    if (col_lower[iCol] > 0) all_integer_lower_non_positive = false;
    if (col_lower[iCol]) all_integer_lower_zero = false;
    if (col_lower[iCol] <= -kHighsInf) all_integer_lower_finite = false;
    if (col_upper[iCol] >= kHighsInf) all_integer_upper_finite = false;
    // Only continue if one of the properties still holds
    if (!(all_integer_lower_non_positive || all_integer_lower_zero ||
          all_integer_upper_finite))
      break;
  }
  const bool all_integer_boxed =
      all_integer_lower_finite && all_integer_upper_finite;
  //  printf(
  //      "Trying trivial heuristics\n"
  //      "   all_integer_lower_non_positive = %d\n"
  //      "   all_integer_lower_zero = %d\n"
  //      "   all_integer_upper_finite = %d\n"
  //      "   all_integer_boxed = %d\n",
  //      all_integer_lower_non_positive, all_integer_lower_zero,
  //      all_integer_upper_finite, all_integer_boxed);
  const double feasibility_tolerance =
      mipsolver.options_mip_->mip_feasibility_tolerance;
  // Loop through the trivial heuristics
  std::vector<double> solution(mipsolver.numCol());
  for (HighsInt try_heuristic = 0; try_heuristic < num_try_heuristic;
       try_heuristic++) {
    if (try_heuristic == 0) {
      // First heuristic is to see whether all-zero for integer
      // variables is feasible
      //
      // If there is a positive lower bound then the heuristic fails
      if (!all_integer_lower_non_positive) continue;
      // Determine whether a zero row activity is feasible
      bool heuristic_failed = false;
      for (HighsInt iRow = 0; iRow < mipsolver.numRow(); iRow++) {
        if (row_lower[iRow] > feasibility_tolerance ||
            row_upper[iRow] < -feasibility_tolerance) {
          heuristic_failed = true;
          break;
        }
      }
      if (heuristic_failed) continue;
      solution.assign(mipsolver.numCol(), 0);
    } else if (try_heuristic == 1) {
      // Second heuristic is to see whether all-lower for integer
      // variables (if distinct from all-zero) is feasible
      if (all_integer_lower_zero) continue;
      // Trivially feasible for columns
      if (!solutionRowFeasible(col_lower)) continue;
      solution = col_lower;
    } else if (try_heuristic == 2) {
      // Third heuristic is to see whether all-upper for integer
      // variables is feasible
      //
      // If there is an infinite upper bound then the heuristic fails
      if (!all_integer_upper_finite) continue;
      // Trivially feasible for columns
      if (!solutionRowFeasible(col_upper)) continue;
      solution = col_upper;
    } else if (try_heuristic == 3) {
      // Fourth heuristic is to see whether the "lock point" is feasible
      if (!all_integer_boxed) continue;
      for (HighsInt integer_col = 0; integer_col < numintegercols;
           integer_col++) {
        HighsInt iCol = integer_cols[integer_col];
        HighsInt num_positive_values = 0;
        HighsInt num_negative_values = 0;
        for (HighsInt iEl = matrix.start_[iCol]; iEl < matrix.start_[iCol + 1];
             iEl++) {
          if (matrix.value_[iEl] > 0)
            num_positive_values++;
          else
            num_negative_values++;
        }
        solution[iCol] = num_positive_values > num_negative_values
                             ? col_lower[iCol]
                             : col_upper[iCol];
      }
      // Trivially feasible for columns
      if (!solutionRowFeasible(solution)) continue;
    }

    const double save_upper_bound = upper_bound;
    // The properties above are those of the integer columns alone. An implied
    // integer column, or a column that is fixed, can still exclude the value
    // that it has here
    const bool new_incumbent =
        trySolution(solution, heuristic_source[try_heuristic]);
    const bool lc_report = false;
    if (lc_report) {
      printf("Trivial heuristic %d has been tried", int(try_heuristic));
      if (new_incumbent) {
        printf("; upper bound from %g to %g\n", save_upper_bound, upper_bound);
      } else {
        printf("\n");
      }
    }
  }
  return HighsModelStatus::kNotset;
}

bool HighsMipSolverData::passLp(HighsLp lp, Highs& solver,
                                const bool relax) const {
  // Keep any small matrix values that the MIP keeps. Presolve of the LP depends
  // on the option, so leave it as it is for an LP without such values
  double min_value;
  double max_value;
  if (lp.a_matrix_.hasExtremeValues(kDefaultSmallMatrixValue, kHighsInf,
                                    min_value, max_value)) {
    solver.setOptionValue("small_matrix_value",
                          smallMatrixValue(*mipsolver.options_mip_, true));
    // The LP solver drops the values up to this one. Over the range of a column
    // such a term can count, and an LP without it could be infeasible while the
    // MIP is not. So move the sides of its row by the least and the largest
    // value of the term: then the LP is a relaxation. Only these sides go with
    // the row that the LP solver has, and only those of the model with the row
    // of the model
    const double smallest = solver.getOptions().small_matrix_value;
    if (relax && min_value <= smallest) {
      const HighsSparseMatrix& a = lp.a_matrix_;
      std::vector<HighsCDouble> lower_terms(lp.num_row_, 0.0);
      std::vector<HighsCDouble> upper_terms(lp.num_row_, 0.0);
      const HighsInt num_vec = a.isColwise() ? lp.num_col_ : lp.num_row_;
      for (HighsInt vec = 0; vec != num_vec; ++vec) {
        for (HighsInt el = a.start_[vec]; el != a.start_[vec + 1]; ++el) {
          const double value = a.value_[el];
          if (value == 0.0 || std::fabs(value) > smallest) continue;
          const HighsInt col = a.isColwise() ? vec : a.index_[el];
          const HighsInt row = a.isColwise() ? a.index_[el] : vec;
          double least = lp.col_lower_[col];
          double most = lp.col_upper_[col];
          if (value < 0) std::swap(least, most);
          if (std::fabs(most) == kHighsInf)
            lp.row_lower_[row] = -kHighsInf;
          else
            lower_terms[row] += HighsCDouble(value) * most;
          if (std::fabs(least) == kHighsInf)
            lp.row_upper_[row] = kHighsInf;
          else
            upper_terms[row] += HighsCDouble(value) * least;
        }
      }
      // Rounded to a double, a side may only move outwards
      auto moveSide = [](double& side, const HighsCDouble& terms,
                         const double outwards) {
        if (terms == 0.0 || std::fabs(side) == kHighsInf) return;
        const HighsCDouble exact = side - terms;
        side = static_cast<double>(exact);
        const double rest = static_cast<double>(exact - side);
        if (outwards > 0 ? rest > 0 : rest < 0)
          side = std::nextafter(side, outwards);
      };
      for (HighsInt i = 0; i != lp.num_row_; ++i) {
        moveSide(lp.row_lower_[i], lower_terms[i], -kHighsInf);
        moveSide(lp.row_upper_[i], upper_terms[i], kHighsInf);
      }
    }
  }
  // The user can allow larger values than the default options
  solver.setOptionValue("large_matrix_value",
                        mipsolver.options_mip_->large_matrix_value);
  solver.setOptionValue("infinite_bound",
                        mipsolver.options_mip_->infinite_bound);
  return solver.passModel(std::move(lp)) != HighsStatus::kError;
}

int64_t HighsMipSolverData::solveLpOfModel(
    HighsLp lp, Highs& solver, const double primal_tolerance) const {
  double time_available = std::max(
      mipsolver.options_mip_->time_limit - mipsolver.timer_.read(), 0.1);
  solver.setProfiling(mipsolver.profiling_);
  const bool debug_report = false;
  if (debug_report) {
    solver.setOptionValue("log_dev_level", 2);
    solver.setOptionValue("highs_analysis_level", 4);
  } else {
    solver.setOptionValue("output_flag", false);
  }
  // solver.setOptionValue("simplex_scale_strategy", 0);
  // solver.setOptionValue("presolve", kHighsOffString);
  solver.setOptionValue("time_limit", time_available);
  // Interestingly, the dual feasibility tolerance is not set to a smaller one
  // as in the constructor of HighsLpRelaxation
  solver.setOptionValue("primal_feasibility_tolerance", primal_tolerance);
  // check if only root presolve is allowed
  const bool use_presolve = !mipsolver.options_mip_->mip_root_presolve_only;
  const std::string presolve =
      use_presolve ? kHighsChooseString : kHighsOffString;
  solver.setOptionValue("presolve", presolve);
  // Without a model the solver has no solution, and claims nothing
  if (!passLp(std::move(lp), solver)) return 0;
  // Until a good decision can be made on whether to use simplex,
  // HiPO or IPX to solve an LP without a basis, use simplex
  solver.setOptionValue("solver", kSimplexString);
  solver.optimizeLp();
  int64_t num_iterations = 0;
  auto solveAgain = [&]() {
    num_iterations += solver.getInfo().simplex_iteration_count;
    solver.clearSolver();
    solver.setOptionValue("presolve", kHighsOffString);
    solver.optimizeLp();
  };
  // Rounding in presolve can make a feasible LP look infeasible, or leave a
  // point that violates a row after postsolve. So unless there is a feasible
  // point, solve again without presolve, and not from the basis it left
  if (use_presolve &&
      solver.getInfo().primal_solution_status != kSolutionStatusFeasible &&
      solver.getModelStatus() != HighsModelStatus::kTimeLimit)
    solveAgain();
  // Simplex can solve the scaled LP, find a row violated after unscaling, and
  // stop because every pivot that would repair it is too small. That says
  // nothing about whether the LP is feasible, so solve it without scaling
  if (solver.getInfo().primal_solution_status != kSolutionStatusFeasible &&
      (solver.getModelStatus() == HighsModelStatus::kUnknown ||
       solver.getModelStatus() == HighsModelStatus::kSolveError)) {
    const HighsBasis basis = solver.getBasis();
    const HighsInt scale_strategy = solver.getOptions().simplex_scale_strategy;
    const double violation = solver.getInfo().max_primal_infeasibility;
    solver.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    solveAgain();
    // That can also end at a basis that is much worse. The caller can prove
    // more from the other one then
    if (basis.valid &&
        solver.getInfo().primal_solution_status != kSolutionStatusFeasible &&
        solver.getInfo().max_primal_infeasibility > violation) {
      num_iterations += solver.getInfo().simplex_iteration_count;
      solver.clearSolver();
      solver.setOptionValue("simplex_scale_strategy", scale_strategy);
      solver.setOptionValue("simplex_iteration_limit", 0);
      solver.setBasis(basis);
      solver.optimizeLp();
    }
  }
  // Dual simplex gives up if the costs or bounds lead to very large values,
  // where primal simplex can still succeed
  if (solver.getInfo().primal_solution_status != kSolutionStatusFeasible &&
      solver.getModelStatus() == HighsModelStatus::kSolveError) {
    solver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    solveAgain();
  }
  return num_iterations + solver.getInfo().simplex_iteration_count;
}

void HighsMipSolverData::startAnalyticCenterComputation(
    const highs::parallel::TaskGroup& taskGroup) {
  taskGroup.spawn([&]() {
    // first check if the analytic centre computation should be cancelled, e.g.
    // due to early return in the root node evaluation
    //
    // Highs instantiation
    Highs ipm;
    ipm.setProfiling(mipsolver.profiling_);
    ipm.setOptionValue("output_flag", false);
    const std::vector<double>& sol = ipm.getSolution().col_value;
    // Don't use presolve - because this can lead to postsolve putting
    // integer variables onto bounds. This is not just a "less good"
    // AC. It can have implications leading to erroneous fixing of
    // variables and a suboptimal solution declared as optimal.
    ipm.setOptionValue("presolve", kHighsOffString);
    // Determine the solver
    const std::string mip_ipm_solver = mipsolver.options_mip_->mip_ipm_solver;
    // HiPO does not have centring yet, so use IPX
    const bool use_hipo = false;
    const std::string ipm_solver = use_hipo ? kHipoString : kIpxString;
    ipm.setOptionValue("solver", ipm_solver);
    ipm.setOptionValue("ipm_iteration_limit", 200);
    ipm.setOptionValue("run_crossover", kHighsOffString);
    ipm.setOptionValue("run_centring", true);
    HighsLp lpmodel(*mipsolver.model_);
    lpmodel.col_cost_.assign(lpmodel.num_col_, 0.0);
    lpmodel.integrality_.clear();
    const bool accepted = passLp(std::move(lpmodel), ipm);
    assert(accepted);
    (void)accepted;
    const bool dump_ipm_lp = false;
    if (dump_ipm_lp && !mipsolver.submip) {
      const std::string file_name = mipsolver.model_->model_name_ + "_ac.mps";
      printf(
          "HighsMipSolverData::startAnalyticCenterComputation: Calling "
          "ipm.writeModel(%s)\n",
          file_name.c_str());
      ipm.writeModel(file_name);
      fflush(stdout);
      exit(1);
    }
    const bool ipm_logging = false;
    if (ipm_logging) {
      bool output_flag;
      ipm.getOptionValue("output_flag", output_flag);
      assert(output_flag == false);
      (void)output_flag;
      ipm.setOptionValue("output_flag", !mipsolver.submip);
    }
    const HighsInt profiling_clock =
        use_hipo ? kSubSolverHipoAc : kSubSolverIpxAc;
    // The task may start long after it was spawned, so give the IPM only the
    // time the MIP has left when it does
    ipm.setOptionValue(
        "time_limit",
        std::max(ipm.getRunTime() + mipsolver.options_mip_->time_limit -
                     mipsolver.timer_.read(),
                 0.0));
    if (mipsolver.profiling_) mipsolver.profiling_->start(profiling_clock);
    ipm.optimizeLp();
    if (mipsolver.profiling_) mipsolver.profiling_->stop(profiling_clock);
    if (ipm_logging) ipm.setOptionValue("output_flag", false);
    if (use_hipo && mip_ipm_solver == kHighsChooseString &&
        HighsInt(sol.size()) != mipsolver.numCol()) {
      printf(
          "In HighsMipSolverData::startAnalyticCenterComputation HiPO has "
          "failed to get a solution: status = %s Try IPX\n",
          ipm.modelStatusToString(ipm.getModelStatus()).c_str());
      // HiPO has failed to get a solution, so try IPX
      ipm.setOptionValue("solver", kIpxString);
      ipm.optimizeLp();
    }
    // A point the time limit cut short, in the IPM or in its centring, is no
    // analytic centre, so none is stored
    if (HighsInt(sol.size()) != mipsolver.numCol() ||
        mipsolver.timer_.read() >= mipsolver.options_mip_->time_limit)
      return;
    analyticCenterStatus = ipm.getModelStatus();
    // The model status only indicates that the LP is solved, which is
    // true for any feasible point since the costs are zero. Fixing
    // variables in finishAnalyticCenterComputation requires the point to
    // be centred, so only accept an optimal status if centring succeeded
    if (ipm.getInfo().centring_status != kCentringStatusSuccess)
      analyticCenterStatus = HighsModelStatus::kUnknown;
    analyticCenter = sol;
    analyticCenterRowDual = ipm.getSolution().row_dual;
  });
}

void HighsMipSolverData::finishAnalyticCenterComputation(
    const highs::parallel::TaskGroup& taskGroup) {
  if (mipsolver.profiling_->mip_) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - starting  analytic centre synch\n",
                 mipsolver.timer_.read());
    fflush(stdout);
  }
  taskGroup.sync();
  if (mipsolver.profiling_->mip_) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed analytic centre synch\n",
                 mipsolver.timer_.read());
    fflush(stdout);
  }
  analyticCenterComputed = true;
  // Disable fixings if presolve=off as it possible to produce valid analytic
  // centers close to a bound when adding sets of equalities and redundant
  // constraints
  if (analyticCenterStatus == HighsModelStatus::kOptimal &&
      mipsolver.options_mip_->presolve != kHighsOffString) {
    HighsInt nfixed = 0;
    HighsInt nintfixed = 0;

    // A column whose range the rows shrink to one of its bounds has a large
    // reduced cost at the centre, and all others have almost none. But the
    // centre can also lie next to a bound because the interior point solver
    // stopped too early, so only the duals decide. For any duals, the rows give
    //   sum of weight * column + sum of dual * row = 0,
    // with weight = -(dual * matrix). Each term has a least value, and what
    // these leave to zero is the room that a single column has to leave its
    // bound. A point may miss each row by the tolerance, which adds to the room
    const HighsLp& model = *mipsolver.model_;
    const HighsSparseMatrix& matrix = model.a_matrix_;
    HighsCDouble least = 0.0;
    double error = 0.0;
    auto addLeast = [&](double weight, double lower, double upper) {
      if (weight == 0.0) return;
      const double term = weight * (weight > 0.0 ? lower : upper);
      least += term;
      error += kRowRoundingError * std::fabs(term);
    };
    std::vector<double> weight(mipsolver.numCol());
    for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
      HighsCDouble sum = 0.0;
      for (HighsInt j = matrix.start_[i]; j != matrix.start_[i + 1]; ++j)
        sum -= static_cast<HighsCDouble>(matrix.value_[j]) *
               analyticCenterRowDual[matrix.index_[j]];
      weight[i] = static_cast<double>(sum);
      addLeast(weight[i], model.col_lower_[i], model.col_upper_[i]);
    }
    for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
      addLeast(analyticCenterRowDual[i], model.row_lower_[i],
               model.row_upper_[i]);
      error += feastol * std::fabs(analyticCenterRowDual[i]);
    }
    // infinite if a term has no least value, and then nothing is proven
    const double room =
        error == kHighsInf ? kHighsInf : error - static_cast<double>(least);

    for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
      // an integer column has to be at its bound if it is less than half a unit
      // away
      if (!mipsolver.isColIntegral(i) ||
          mipsolver.mipdata_->getDomain().isFixed(i) ||
          room >= 0.5 * std::fabs(weight[i]))
        continue;

      if (weight[i] > 0.0)
        mipsolver.mipdata_->getDomain().changeBound(
            HighsBoundType::kUpper, i, model.col_lower_[i],
            HighsDomain::Reason::unspecified());
      else
        mipsolver.mipdata_->getDomain().changeBound(
            HighsBoundType::kLower, i, model.col_upper_[i],
            HighsDomain::Reason::unspecified());
      if (mipsolver.mipdata_->getDomain().infeasible()) return;
      ++nfixed;
      if (mipsolver.isColInteger(i)) ++nintfixed;
    }
    if (nfixed > 0)
      highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                  "Fixing %d columns (%d integers) sitting at bound at "
                  "analytic center\n",
                  int(nfixed), int(nintfixed));
    mipsolver.mipdata_->getDomain().propagate();
    if (mipsolver.mipdata_->getDomain().infeasible()) return;
  }
}

void HighsMipSolverData::startSymmetryDetection(
    const highs::parallel::TaskGroup& taskGroup,
    std::unique_ptr<SymmetryDetectionData>& symData) {
  symData = std::unique_ptr<SymmetryDetectionData>(new SymmetryDetectionData());
  symData->symDetection.loadModelAsGraph(
      mipsolver.mipdata_->presolvedModel,
      mipsolver.options_mip_->small_matrix_value);
  detectSymmetries = symData->symDetection.initializeDetection(
      &mipsolver.timer_, mipsolver.options_mip_->time_limit);

  if (detectSymmetries) {
    taskGroup.spawn([&]() {
      double startTime = mipsolver.timer_.getWallTime();
      symData->symDetection.run(symData->symmetries, &mipsolver.timer_,
                                mipsolver.options_mip_->time_limit);
      symData->detectionTime = mipsolver.timer_.getWallTime() - startTime;
    });
  } else
    symData.reset();
}

void HighsMipSolverData::finishSymmetryDetection(
    const highs::parallel::TaskGroup& taskGroup,
    std::unique_ptr<SymmetryDetectionData>& symData) {
  taskGroup.sync();

  symmetries = std::move(symData->symmetries);
  std::string symmetry_time =
      mipsolver.options_mip_->timeless_log
          ? ""
          : highsFormatToString(" %.1fs", symData->detectionTime);
  highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
               "\nSymmetry detection completed in%s\n", symmetry_time.c_str());

  if (symmetries.numGenerators == 0) {
    detectSymmetries = false;
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "No symmetry present\n\n");
  } else if (symmetries.orbitopes.size() == 0) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Found %d generator(s)\n\n", int(symmetries.numGenerators));

  } else {
    if (symmetries.numPerms != 0) {
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                   "Found %d generator(s) and %d full orbitope(s) acting on %d "
                   "columns\n\n",
                   int(symmetries.numPerms), int(symmetries.orbitopes.size()),
                   int(symmetries.columnToOrbitope.size()));
    } else {
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                   "Found %d full orbitope(s) acting on %d columns\n\n",
                   int(symmetries.orbitopes.size()),
                   int(symmetries.columnToOrbitope.size()));
    }
  }
  symData.reset();

  for (HighsOrbitopeMatrix& orbitope : symmetries.orbitopes)
    orbitope.determineOrbitopeType(cliquetable);

  if (symmetries.numPerms != 0) {
    StabilizerOrbitWorkspace workspace;
    globalOrbits = symmetries.computeStabilizerOrbits(getDomain(), workspace);
  }
}

double HighsMipSolverData::limitsToGap(const double use_lower_bound,
                                       const double use_upper_bound, double& lb,
                                       double& ub) const {
  double offset = mipsolver.model_->offset_;
  lb = use_lower_bound + offset;
  if (std::abs(lb) <= epsilon) lb = 0;
  ub = kHighsInf;
  double gap = kHighsInf;
  if (use_upper_bound != kHighsInf) {
    ub = use_upper_bound + offset;
    if (std::fabs(ub) <= epsilon) ub = 0;
    lb = std::min(ub, lb);
    if (ub == 0.0)
      gap = lb == 0.0 ? 0.0 : kHighsInf;
    else
      gap = (ub - lb) / fabs(ub);
  }
  return gap;
}

double HighsMipSolverData::leastGain() const {
  if (!mipsolver.whole_) return feastol;
  // Half of it is left for the tolerances of the parts, which add up too
  const HighsMipSolver::Whole& whole = *mipsolver.whole_;
  return std::max(whole.cost_scale * whole.mipdata.leastGain() /
                      (2 * whole.parts.numParts()),
                  epsilon);
}

double HighsMipSolverData::computeNewUpperLimit(double ub, double mip_abs_gap,
                                                double mip_rel_gap) const {
  double new_upper_limit;
  // With an integral objective, every solution of the current model has an
  // objective that is a multiple of 1/integralScale(), and the limits below
  // are the multiples under ub. They assume ub is such a multiple, as it is
  // for an incumbent found in this model. An incumbent carried over a restart
  // need not be: presolve can move part of its objective into the offset, and
  // then rounding ub down to a multiple cuts off solutions better than it.
  if (objectiveFunction.isIntegral() &&
      fractionality(objectiveFunction.integralScale() * ub) <=
          feastol * objectiveFunction.integralScale()) {
    new_upper_limit =
        (std::floor(objectiveFunction.integralScale() * ub - 0.5) /
         objectiveFunction.integralScale());

    if (mip_rel_gap != 0.0)
      new_upper_limit = std::min(
          new_upper_limit,
          ub - std::ceil(mip_rel_gap * fabs(ub + mipsolver.model_->offset_) *
                             objectiveFunction.integralScale() -
                         mipsolver.mipdata_->epsilon) /
                   objectiveFunction.integralScale());

    if (mip_abs_gap != 0.0)
      new_upper_limit = std::min(
          new_upper_limit,
          ub - std::ceil(mip_abs_gap * objectiveFunction.integralScale() -
                         mipsolver.mipdata_->epsilon) /
                   objectiveFunction.integralScale());

    // add feasibility tolerance so that the next best integer feasible solution
    // is definitely included in the remaining search. With steps above 1 it is
    // relative to the step: the LP bounds of large costs have rounding errors
    // above feastol, and cleanupSolve rounds the dual bound with the same
    // tolerance
    new_upper_limit += integralObjectiveTolerance();
  } else {
    new_upper_limit =
        std::min(ub - leastGain(), std::nextafter(ub, -kHighsInf));

    if (mip_rel_gap != 0.0)
      new_upper_limit =
          std::min(new_upper_limit,
                   ub - mip_rel_gap * fabs(ub + mipsolver.model_->offset_));

    if (mip_abs_gap != 0.0)
      new_upper_limit = std::min(new_upper_limit, ub - mip_abs_gap);
  }

  return new_upper_limit;
}

double HighsMipSolverData::roomOfGaps() const {
  const double rel_gap = mipsolver.options_mip_->mip_rel_gap;
  if (rel_gap >= 1.0) return kHighsInf;
  // The relative gap is a share of the objective, not of the bound
  const double bound = lower_bound + mipsolver.model_->offset_;
  return std::max(rel_gap * std::fabs(bound) /
                      (bound > 0.0 ? 1.0 - rel_gap : 1.0 + rel_gap),
                  mipsolver.options_mip_->mip_abs_gap);
}

bool HighsMipSolverData::gapIsLoose() const {
  if (lower_bound == -kHighsInf) return false;
  const double size =
      std::max(1.0, std::fabs(lower_bound + mipsolver.model_->offset_));
  return 0.1 * roomOfGaps() >= feastol * size;
}

double HighsMipSolverData::provenObjective() const {
  const double objective = lower_bound + roomOfGaps();
  if (!objectiveFunction.isIntegral()) return objective;
  // The first multiple above the bound is proven at any gap: see
  // computeNewUpperLimit
  const double scale = objectiveFunction.integralScale();
  const double tolerance = integralObjectiveTolerance();
  return std::max(objective,
                  std::ceil((lower_bound - tolerance) * scale) / scale +
                      tolerance);
}

bool HighsMipSolverData::moreHeuristicsAllowed(
    const HighsMipWorker& worker) const {
  const bool allowed = heuristicsWithinEffort();
  const HighsSearchPolicy* const policy = mipsolver.search_policy;
  return policy ? policy->heuristicsWithinBounds(worker.searchView(), allowed)
                : allowed;
}

void HighsMipSolverData::updateTelemetry() {
  telemetry.num_nodes = num_nodes;
  telemetry.lp_iterations = total_lp_iterations;
  telemetry.sb_lp_iterations = sb_lp_iterations;
  telemetry.update(lower_bound + mipsolver.model_->offset_,
                   upper_bound + mipsolver.model_->offset_);
}

bool HighsMipSolverData::heuristicsWithinEffort() const {
  // in the beginning of the search and in sub-MIP heuristics we only allow
  // what is proportionally for the currently spent effort. This is because in a
  // sub-MIP we usually do a truncated search and therefore should not
  // extrapolate the time we spent for heuristics as in the other case.
  // Moreover, since we estimate the total effort for exploring the tree based
  // on the weight of the already pruned nodes, the estimated effort the is not
  // expected to be a good prediction in the beginning.
  if (mipsolver.submip || (pruned_treeweight < 1e-3 &&
                           num_leaves - num_leaves_before_run < 10 &&
                           num_nodes - num_nodes_before_run < 1000)) {
    return heuristic_lp_iterations < total_lp_iterations * heuristic_effort;
  } else if (heuristic_lp_iterations <
             100000 + ((total_lp_iterations - heuristic_lp_iterations -
                        sb_lp_iterations) >>
                       1)) {
    // compute the node LP iterations in the current run as only those should be
    // used when estimating the total required LP iterations to complete the
    // search
    int64_t heur_iters_curr_run =
        heuristic_lp_iterations - heuristic_lp_iterations_before_run;
    int64_t sb_iters_curr_run = sb_lp_iterations - sb_lp_iterations_before_run;
    int64_t node_iters_curr_run = total_lp_iterations -
                                  total_lp_iterations_before_run -
                                  heur_iters_curr_run - sb_iters_curr_run;
    // now estimate the total fraction of LP iterations that we have spent on
    // heuristics by assuming the node iterations of the current run will
    // grow proportional to the pruned weight of the current tree and the
    // iterations spent for anything else are just added as an offset
    double total_heuristic_effort_estim =
        heuristic_lp_iterations /
        ((total_lp_iterations - node_iters_curr_run) +
         node_iters_curr_run / std::max(0.01, double(pruned_treeweight)));
    // since heuristics help most in the beginning of the search, we want to
    // spent the time we have for heuristics in the first 80% of the tree
    // exploration. Additionally we want to spent the proportional effort
    // of heuristics that is allowed in the first 30% of tree exploration as
    // fast as possible, which is why we have the max(0.3/0.8,...).
    // Hence, in the first 30% of the tree exploration we allow to spent all
    // effort available for heuristics in that part of the search as early as
    // possible, whereas after that we allow the part that is proportionally
    // adequate when we want to spent all available time in the first 80%.
    if (total_heuristic_effort_estim <
        std::max(0.3 / 0.8, std::min(double(pruned_treeweight), 0.8) / 0.8) *
            heuristic_effort) {
      // printf(
      //     "heuristic lp iterations: %ld, total_lp_iterations: %ld, "
      //     "total_heur_effort_estim = %.3f%%\n",
      //     heuristic_lp_iterations, total_lp_iterations,
      //     total_heuristic_effort_estim);
      return true;
    }
  }

  return false;
}

void HighsMipSolverData::removeFixedIndices() {
  integral_cols.erase(
      std::remove_if(integral_cols.begin(), integral_cols.end(),
                     [&](HighsInt col) { return getDomain().isFixed(col); }),
      integral_cols.end());
  integer_cols.erase(
      std::remove_if(integer_cols.begin(), integer_cols.end(),
                     [&](HighsInt col) { return getDomain().isFixed(col); }),
      integer_cols.end());
  implint_cols.erase(
      std::remove_if(implint_cols.begin(), implint_cols.end(),
                     [&](HighsInt col) { return getDomain().isFixed(col); }),
      implint_cols.end());
  continuous_cols.erase(
      std::remove_if(continuous_cols.begin(), continuous_cols.end(),
                     [&](HighsInt col) { return getDomain().isFixed(col); }),
      continuous_cols.end());
}

void HighsMipSolverData::init() {
  postSolveStack.initializeIndexMaps(mipsolver.numRow(), mipsolver.numCol());
  mipsolver.orig_model_ = mipsolver.model_;
  feastol = mipsolver.options_mip_->mip_feasibility_tolerance;
  epsilon = mipsolver.options_mip_->small_matrix_value;
  takeReadingRemainders();
  if (mipsolver.whole_) {
    const HighsMipSolver::Whole& whole = *mipsolver.whole_;
    const HighsMipSolverData& from = whole.mipdata;
    auto takeRows = [&](const std::vector<double>& all) {
      std::vector<double> own;
      if (!all.empty())
        for (const HighsInt row : whole.rows) own.push_back(all[row]);
      return own;
    };
    auto takeCols = [&](const std::vector<double>& all) {
      std::vector<double> own;
      if (!all.empty())
        for (HighsInt col = 0; col != mipsolver.numCol(); ++col)
          own.push_back(all[whole.parts.col(whole.part, col)]);
      return own;
    };
    presolveMagnitude = takeRows(from.presolveMagnitude);
    rowShrinkage = takeRows(from.rowShrinkage);
    costError = takeCols(from.costError);
    for (double& error : costError) error *= whole.cost_scale;
    colLowerError = takeCols(from.colLowerError);
    colUpperError = takeCols(from.colUpperError);
    colLowerValueError = takeCols(from.colLowerValueError);
    colUpperValueError = takeCols(from.colUpperValueError);
    cliquetable.buildFrom(from.cliquetable, whole.parts, whole.part,
                          getDomain());
    implications.buildFrom(from.implications);
  }
  if (mipsolver.clqtableinit)
    cliquetable.buildFrom(mipsolver.orig_model_, *mipsolver.clqtableinit);
  if (mipsolver.implicinit) implications.buildFrom(*mipsolver.implicinit);
  heuristic_effort = mipsolver.options_mip_->mip_heuristic_effort;
  detectSymmetries = mipsolver.options_mip_->mip_detect_symmetry;

  firstlpsolobj = -kHighsInf;
  rootlpsolobj = -kHighsInf;
  analyticCenterComputed = false;
  analyticCenterStatus = HighsModelStatus::kNotset;
  maxTreeSizeLog2 = 0;
  numRestarts = 0;
  numRestartsRoot = 0;
  numImprovingSols = 0;
  numDroppedSols = 0;
  numDroppedUnboundedTerms = 0;
  dropped_objective = kHighsInf;
  droppedBound = false;
  unproven_bound = kHighsInf;
  pruned_treeweight = 0;
  avgrootlpiters = 0;
  num_nodes = 0;
  num_nodes_before_run = 0;
  num_leaves = 0;
  num_leaves_before_run = 0;
  total_repair_lp = 0;
  total_repair_lp_feasible = 0;
  total_repair_lp_iterations = 0;
  total_lp_iterations = 0;
  heuristic_lp_iterations = 0;
  sepa_lp_iterations = 0;
  sb_lp_iterations = 0;
  total_lp_iterations_before_run = 0;
  heuristic_lp_iterations_before_run = 0;
  sepa_lp_iterations_before_run = 0;
  sb_lp_iterations_before_run = 0;
  proven_sub_mip_lp_iterations = 0;
  discarded_nodes = 0;
  discarded_lp_iterations = 0;
  discarded_heuristic_lp_iterations = 0;
  discarded_sepa_lp_iterations = 0;
  num_disp_lines = 0;
  numCliqueEntriesAfterPresolve = 0;
  numCliqueEntriesAfterFirstPresolve = 0;
  cliquesExtracted = false;
  rowMatrixSet = false;
  lower_bound = -kHighsInf;
  upper_bound = kHighsInf;
  upper_limit = mipsolver.options_mip_->objective_bound;
  optimality_limit = mipsolver.options_mip_->objective_bound;
  worker_clock_stop.store(std::numeric_limits<int64_t>::max(),
                          std::memory_order_relaxed);
  unbounded_node_found.store(false, std::memory_order_relaxed);
  primal_dual_integral.initialise();
  // The P-D integral is measured from the start of the MIP solver
  primal_dual_integral.prev_time = mipsolver.timer_.read();

  if (mipsolver.options_mip_->mip_report_level == 0)
    dispfreq = 0;
  else if (mipsolver.options_mip_->mip_report_level == 1)
    dispfreq = 2000;
  else
    dispfreq = 100;
}

void HighsMipSolverData::continueCounts(const HighsMipSolverData& last_run) {
  numImprovingSols = last_run.numImprovingSols;
  num_nodes = last_run.num_nodes;
  num_nodes_before_run = num_nodes;
  num_leaves = last_run.num_leaves;
  num_leaves_before_run = num_leaves;
  total_repair_lp = last_run.total_repair_lp;
  total_repair_lp_feasible = last_run.total_repair_lp_feasible;
  total_repair_lp_iterations = last_run.total_repair_lp_iterations;
  total_lp_iterations = last_run.total_lp_iterations;
  total_lp_iterations_before_run = total_lp_iterations;
  heuristic_lp_iterations = last_run.heuristic_lp_iterations;
  heuristic_lp_iterations_before_run = heuristic_lp_iterations;
  sepa_lp_iterations = last_run.sepa_lp_iterations;
  sepa_lp_iterations_before_run = sepa_lp_iterations;
  sb_lp_iterations = last_run.sb_lp_iterations;
  sb_lp_iterations_before_run = sb_lp_iterations;
  proven_sub_mip_lp_iterations = last_run.proven_sub_mip_lp_iterations;
  discarded_nodes = last_run.discarded_nodes;
  discarded_lp_iterations = last_run.discarded_lp_iterations;
  discarded_heuristic_lp_iterations =
      last_run.discarded_heuristic_lp_iterations;
  discarded_sepa_lp_iterations = last_run.discarded_sepa_lp_iterations;
  telemetry = last_run.telemetry;
  primal_dual_integral.value = last_run.primal_dual_integral.value;
  primal_dual_integral.prev_lb = -kHighsInf;
  primal_dual_integral.prev_ub = kHighsInf;
  primal_dual_integral.prev_gap = kHighsInf;
}

bool HighsMipSolverData::runMipPresolve(
    const HighsInt presolve_reduction_limit) {
  mipsolver.timer_.start(mipsolver.timer_.presolve_clock);
  presolve::HPresolve presolve;
  presolve.setInput(mipsolver, presolve_reduction_limit);
  mipsolver.modelstatus_ = presolve.run(postSolveStack);
  presolve_status = presolve.getPresolveStatus();
  mipsolver.timer_.stop(mipsolver.timer_.presolve_clock);

  if (presolve.aggregatorLostSymmetry()) return false;
  if (presolve.failed()) return true;
  // Report the final presolve reductions unless this is a restart
  if (mipsolver.options_mip_->presolve != kHighsOffString && numRestarts == 0)
    reportPresolveReductions(mipsolver.options_mip_->log_options,
                             presolve_status, *mipsolver.orig_model_,
                             *mipsolver.model_);
  return true;
}

void HighsMipSolverData::checkAddSolution(const bool from_cleanup_solve) {
  // Run when (re-)starting the MIP solver, or in cleanupSolve
  //
  // The call in cleanupSolve is for cases such as #3118(a) when the
  // MIP is found infeasible in presolve, but a start solution is
  // feasible within the tolerances. Hence the solution in the reduced
  // space cannot be expected to be feasible. Indeed, in #3118 the MIP
  // after presolve is trivially infeasible.
  if (mipsolver.solution_objective_ == kHighsInf) return;
  // Assigning new incumbent
  incumbent = postSolveStack.getReducedPrimalSolution(mipsolver.solution_);
  const bool reduced = postSolveStack.numReductions() > 0;
  // Determine the corresponding objective used by the MIP solver in
  // the reduced space - being the objective for the reduced problem
  // scaled by the sense (since the MIP solver only minimizes) less
  // the offset for the reduced problem - which can be deduced from
  // the objective for the problem in the original space
  double solobj =
      mipsolver.solution_objective_ * (int)mipsolver.orig_model_->sense_ -
      mipsolver.model_->offset_;
  const bool saved_solution_feasible =
      mipsolver.bound_violation_ <=
          mipsolver.options_mip_->mip_feasibility_tolerance &&
      mipsolver.integrality_violation_ <=
          mipsolver.options_mip_->mip_feasibility_tolerance &&
      mipsolver.row_violation_ <=
          mipsolver.options_mip_->mip_feasibility_tolerance;
  if (numRestarts == 0 && !from_cleanup_solve) {
    auto compareSolutionAndObjective = [&](const std::vector<double>& s0,
                                           const double& v0,
                                           const std::vector<double>& s1,
                                           const double& v1) {
      HighsInt num_col = s0.size();
      HighsInt num_col1 = s1.size();
      if (num_col1 != num_col) {
        printf(
            "\nERROR: compareSolutionAndObjective: s0 and s1 have sizes %d and "
            "%d\n",
            int(num_col), int(num_col1));
        assert(num_col1 == num_col);
      }
      HighsInt num_differences = 0;
      double max_difference = 0;
      double sum_differences = 0;
      const HighsInt max_logged_differences = 3;
      bool logged_header = false;

      auto logHeader = [&]() {
        highsLogUser(
            mipsolver.options_mip_->log_options, HighsLogType::kInfo,
            "MIP start solution and its postsolved reduced space image differ\n"
            "   Col   start solution   postsolved image       |diff|\n");
        logged_header = true;
      };

      double abs_difference = std::fabs(v0 - v1);
      double rel_difference =
          abs_difference / (1 + 0.5 * (std::fabs(v0) + fabs(v1)));
      if (rel_difference > 1e-6) {
        logHeader();
        highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                     "   Obj     %12.6g       %12.6g     %8.2g\n", v0, v1,
                     abs_difference);
      }
      for (HighsInt iCol = 0; iCol < num_col; iCol++) {
        double abs_difference = std::fabs(s0[iCol] - s1[iCol]);
        double rel_difference =
            abs_difference /
            (1 + 0.5 * (std::fabs(s0[iCol]) + std::fabs(s1[iCol])));
        if (rel_difference > 1e-6) {
          num_differences++;
          max_difference = std::max(abs_difference, max_difference);
          sum_differences += abs_difference;
          if (!logged_header) logHeader();
          if (num_differences <= max_logged_differences)
            highsLogUser(mipsolver.options_mip_->log_options,
                         HighsLogType::kInfo,
                         "   %3d     %12.6g       %12.6g     %8.2g\n",
                         int(iCol), s0[iCol], s1[iCol], abs_difference);
        }
      }
      HighsInt num_unlogged_differences =
          num_differences - max_logged_differences;
      if (num_unlogged_differences > 0)
        highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                     "   Further %d unlogged difference%s\n",
                     int(num_unlogged_differences),
                     highsIntToPlural(num_unlogged_differences).c_str());
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                   "   Num / max / sum differences of %d / %.4g / %.4g\n",
                   int(num_differences), max_difference, sum_differences);
    };

    if (!saved_solution_feasible) {
      // The current MIP solution should be feasible in the original
      // space, since it's already been tested
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kError,
                   "MIP start solution is not feasible: objective value is "
                   "%.6g with violations:"
                   " variable bound = %.4g; constraint bound = %.4g; "
                   "integrality = %.4g\n",
                   mipsolver.solution_objective_, mipsolver.bound_violation_,
                   mipsolver.row_violation_, mipsolver.integrality_violation_);
      // Reset the solution objecive and clear the saved solution
      mipsolver.solution_objective_ = kHighsInf;
      mipsolver.solution_.clear();
      mipsolver.bound_violation_ = 0;
      mipsolver.integrality_violation_ = 0;
      mipsolver.row_violation_ = 0;
      // The following values should not yet have been changed from
      // their values corresponding to no start solution
      assert(lower_bound == -kHighsInf);
      assert(upper_bound == kHighsInf);
      assert(upper_limit == kHighsInf);
      assert(optimality_limit == kHighsInf);
      return;
    }
    assert(saved_solution_feasible);
    const bool reduced_solution_feasible = checkSolution(incumbent);
    if (reduced_solution_feasible) {
      // Since the supplied solution (mipsolver.solution_) may not
      // correspond to postsolve applied to incumbent (#3510),
      // determine the solution in the original space that is
      // postsolve applied to incumbent - checking its feasibility
      // (and possibly solving a "repair LP" to try to achieve
      // feasibility, as in transformNewIntegerFeasibleSolution)
      double mipsolver_reduced_objective_value;
      double original_space_objective_value;
      HighsSolution original_space_solution;
      MipViolation original_space_violation;
      if (feasibleInOriginalSpace(incumbent, mipsolver_reduced_objective_value,
                                  original_space_solution,
                                  original_space_objective_value,
                                  original_space_violation)) {
        // The solution in the original space is feasible so, if it's
        // an improvement on the start solution (as it may well be
        // since some column values in the start solution that
        // contradict presolve fixings will have been ``corrected'')
        // it and its objective value replace the solution objecive
        // and saved solution, as required to fix #3634
        //
        // Record the previous saved objective to check for changes
        const double previous_mipsolver_solution_objective =
            mipsolver.solution_objective_;
        const bool new_solution_better =
            mipsolver.model_->sense_ == ObjSense::kMinimize
                ? (original_space_objective_value <
                   mipsolver.solution_objective_)
                : (original_space_objective_value >
                   mipsolver.solution_objective_);
        if (new_solution_better) {
          // This should only happen if the problem is reduced by presolve
          assert(reduced);
          // Update the saved objective and solution
          compareSolutionAndObjective(mipsolver.solution_,
                                      mipsolver.solution_objective_,
                                      original_space_solution.col_value,
                                      original_space_objective_value);
          mipsolver.solution_objective_ = original_space_objective_value;
          mipsolver.solution_ = original_space_solution.col_value;
          original_space_violation.copy(mipsolver.bound_violation_,
                                        mipsolver.row_violation_,
                                        mipsolver.integrality_violation_);
          // The objective used by the MIP solver in the reduced space may
          // have changed
          solobj = mipsolver_reduced_objective_value;
          highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                       "MIP start solution is has objective value %.6g in the "
                       "original space, but %.6g in the reduced space\n",
                       previous_mipsolver_solution_objective,
                       mipsolver.solution_objective_);
        }
      }
    }
  }
  if (!saved_solution_feasible) return;
  const double room_price = roomPrice(mipsolver.solution_);
  if (room_price > 0)
    solobj = static_cast<HighsInt>(mipsolver.orig_model_->sense_) *
                 mipsolver.solution_objective_ -
             mipsolver.model_->offset_ + room_price;
  if (solobj < upper_bound) {
    double prev_upper_bound = upper_bound;

    upper_bound = solobj;

    bool bound_change = upper_bound != prev_upper_bound;
    if (!mipsolver.submip && bound_change)
      updatePrimalDualIntegral(lower_bound, lower_bound, prev_upper_bound,
                               upper_bound);

    double new_upper_limit = computeNewUpperLimit(solobj, 0.0, 0.0);

    saveReportMipSolution(new_upper_limit);
    if (new_upper_limit < upper_limit) {
      upper_limit = new_upper_limit;
      optimality_limit =
          computeNewUpperLimit(solobj, mipsolver.options_mip_->mip_abs_gap,
                               mipsolver.options_mip_->mip_rel_gap);
      nodequeue.setOptimalityLimit(optimality_limit);
    }
  }
  if (!mipsolver.submip && mipsolver.callback_->user_callback &&
      mipsolver.callback_->active[kCallbackMipSolution]) {
    assert(!mipsolver.submip);
    mipsolver.callback_->clearHighsCallbackOutput();
    mipsolver.callback_->data_out.mip_solution = mipsolver.solution_;
    const bool interrupt = interruptFromCallbackWithData(
        kCallbackMipSolution, mipsolver.solution_objective_,
        "Feasible solution");
    assert(!interrupt);
  }
}

void HighsMipSolverData::createLp() {
  lps.emplace_back(mipsolver);
  if (mipsolver.profiling_) lps[0].setProfiling(mipsolver.profiling_);
}

/// whether the terms val * step sum up to zero exactly. The values are scaled
/// by one power of two to integers, which are added up in two halves. It is
/// false if that takes integers that don't fit
static bool cancelExactly(
    const std::vector<std::pair<double, int64_t>>& terms) {
  int shift = -1074;
  for (const auto& term : terms) {
    if (!std::isfinite(term.first)) return false;
    // the lowest bit that is set in the value
    int exponent;
    int64_t mantissa = static_cast<int64_t>(
        std::ldexp(std::fabs(std::frexp(term.first, &exponent)), 53));
    if (mantissa == 0) continue;
    exponent -= 53;
    while (mantissa % 2 == 0) {
      mantissa /= 2;
      ++exponent;
    }
    shift = std::max(shift, -exponent);
  }
  constexpr int64_t kHalf = int64_t{1} << 27;
  // half of what fits, as these sizes are rounded
  constexpr double kMaxSum =
      static_cast<double>(std::numeric_limits<int64_t>::max() / 2);
  int64_t high = 0;
  int64_t low = 0;
  double highSize = 0;
  double lowSize = 0;
  for (const auto& term : terms) {
    // an integer of any size, as the shift only moves the bits of the value
    const double scaled = std::ldexp(term.first, shift);
    if (std::fabs(scaled) > kMaxSum) return false;
    const int64_t value = static_cast<int64_t>(scaled);
    const double size = std::fabs(static_cast<double>(term.second));
    highSize += std::fabs(static_cast<double>(value / kHalf)) * size;
    lowSize += std::fabs(static_cast<double>(value % kHalf)) * size;
    if (highSize > kMaxSum || lowSize > kMaxSum) return false;
    high += value / kHalf * term.second;
    low += value % kHalf * term.second;
  }
  return low % kHalf == 0 && high + low / kHalf == 0;
}

void HighsMipSolverData::findFreeShifts() {
  freeShifts.clear();
  // A step has a column without a bound. If the reader has rounded one of its
  // coefficients, then the terms may cancel for the doubles alone, and a
  // solution of the file can lie so far along the step that the difference
  // counts
  const HighsMipSolverData& read =
      mipsolver.whole_ ? mipsolver.whole_->mipdata : *this;
  if (!read.proofsCountReadingErrors()) return;
  const HighsDomain& domain = getDomain();
  std::vector<HighsInt> cols;
  for (HighsInt col : integral_cols)
    if (domain.col_lower_[col] == -kHighsInf ||
        domain.col_upper_[col] == kHighsInf)
      cols.push_back(col);
  if (cols.size() < 2) return;
  const HighsSparseMatrix& matrix = mipsolver.model_->a_matrix_;
  const HighsInt costRow = mipsolver.numRow();
  std::vector<bool> candidate(mipsolver.numCol());
  std::vector<HighsInt> rowCount(costRow + 1);
  std::vector<std::vector<HighsInt>> rowCols(costRow + 1);
  auto forEachRow = [&](HighsInt col, const std::function<void(HighsInt)>& f) {
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el)
      f(matrix.index_[el]);
    if (mipsolver.colCost(col) != 0) f(costRow);
  };
  for (HighsInt col : cols) {
    candidate[col] = true;
    forEachRow(col, [&](HighsInt row) {
      ++rowCount[row];
      rowCols[row].push_back(col);
    });
  }

  // a column that is the only one left in a row can't move, as nothing cancels
  // its change
  std::vector<HighsInt> singletons;
  for (HighsInt row = 0; row <= costRow; ++row)
    if (rowCount[row] == 1) singletons.push_back(row);
  while (!singletons.empty()) {
    const HighsInt row = singletons.back();
    singletons.pop_back();
    if (rowCount[row] != 1) continue;
    for (HighsInt col : rowCols[row]) {
      if (!candidate[col]) continue;
      candidate[col] = false;
      forEachRow(col, [&](HighsInt other) {
        if (--rowCount[other] == 1) singletons.push_back(other);
      });
      break;
    }
  }
  cols.erase(std::remove_if(cols.begin(), cols.end(),
                            [&](HighsInt col) { return !candidate[col]; }),
             cols.end());
  if (cols.size() < 2) return;

  // eliminate the rows of these columns, and the objective, to a basis of the
  // steps that change none of them. The entries that this looks at are limited
  // as those of the search for dominated columns in presolve
  const size_t n = cols.size();
  const int64_t maxWork =
      presolve::HPresolve::baseWorkLimit(mipsolver.numNonzero());
  int64_t work = 0;
  for (HighsInt count : rowCount)
    if (count != 0) work += n;
  if (work > maxWork) return;
  std::map<HighsInt, std::vector<double>> rows;
  for (size_t j = 0; j != n; ++j) {
    for (HighsInt el = matrix.start_[cols[j]]; el != matrix.start_[cols[j] + 1];
         ++el) {
      auto& row = rows[matrix.index_[el]];
      row.resize(n);
      row[j] = matrix.value_[el];
    }
    if (mipsolver.colCost(cols[j]) != 0) {
      auto& row = rows[costRow];
      row.resize(n);
      row[j] = mipsolver.colCost(cols[j]);
    }
  }
  std::vector<std::vector<double>> tab;
  for (auto& row : rows) tab.push_back(std::move(row.second));
  // the column that each of the first rows of the table is solved for
  std::vector<size_t> pivotCol;
  size_t rank = 0;
  for (size_t j = 0; j != n && rank != tab.size(); ++j) {
    work += tab.size() - rank;
    if (work > maxWork) return;
    size_t best = rank;
    for (size_t i = rank; i != tab.size(); ++i)
      if (std::fabs(tab[i][j]) > std::fabs(tab[best][j])) best = i;
    if (std::fabs(tab[best][j]) <= epsilon) continue;
    std::swap(tab[rank], tab[best]);
    const double pivot = tab[rank][j];
    for (double& val : tab[rank]) val /= pivot;
    for (size_t i = 0; i != tab.size(); ++i) {
      const double factor = tab[i][j];
      if (i == rank || factor == 0) continue;
      work += n;
      if (work > maxWork) return;
      for (size_t k = 0; k != n; ++k) {
        tab[i][k] -= factor * tab[rank][k];
        if (std::fabs(tab[i][k]) <= epsilon) tab[i][k] = 0;
      }
    }
    pivotCol.push_back(j);
    ++rank;
  }

  std::vector<bool> used(n);
  size_t numPivot = 0;
  for (size_t j = 0; j != n; ++j) {
    if (numPivot != rank && pivotCol[numPivot] == j) {
      ++numPivot;
      continue;
    }
    std::vector<size_t> support{j};
    std::vector<double> step{1.0};
    for (size_t i = 0; i != rank; ++i)
      if (tab[i][j] != 0) {
        support.push_back(pivotCol[i]);
        step.push_back(-tab[i][j]);
      }
    const double scale = HighsIntegers::integralScale(step, epsilon, epsilon);
    if (scale == 0) continue;
    bool ok = true;
    // the elimination has rounding errors, so the rounded step is checked
    // exactly
    std::map<HighsInt, std::vector<std::pair<double, int64_t>>> terms;
    for (size_t k = 0; k != support.size(); ++k) {
      step[k] = std::round(step[k] * scale);
      const HighsInt col = cols[support[k]];
      // beyond this size a double doesn't tell integers apart
      ok = !used[support[k]] && step[k] != 0 &&
           std::fabs(step[k]) < 9007199254740992.0;
      if (!ok) break;
      const int64_t intstep = static_cast<int64_t>(step[k]);
      terms[costRow].emplace_back(mipsolver.colCost(col), intstep);
      for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el)
        terms[matrix.index_[el]].emplace_back(matrix.value_[el], intstep);
    }
    for (const auto& row : terms) ok = ok && cancelExactly(row.second);
    if (!ok) continue;

    // Not both directions may end at a bound: dual fixing in probing can have
    // put a column at the other end
    bool endsAlong = false;
    bool endsAgainst = false;
    for (size_t k = 0; k != support.size(); ++k) {
      const HighsInt col = cols[support[k]];
      const bool hasLower = domain.col_lower_[col] != -kHighsInf;
      const bool hasUpper = domain.col_upper_[col] != kHighsInf;
      endsAgainst |= step[k] > 0 ? hasLower : hasUpper;
      endsAlong |= step[k] > 0 ? hasUpper : hasLower;
    }
    if (endsAlong && endsAgainst) continue;
    std::vector<std::pair<HighsInt, int64_t>> moves;
    for (size_t k = 0; k != support.size(); ++k)
      moves.emplace_back(cols[support[k]], static_cast<int64_t>(step[k]));
    if (!isStepOfFile(moves, maxWork, work)) continue;
    const double sign = endsAlong ? -1 : 1;
    freeShifts.emplace_back();
    for (size_t k = 0; k != support.size(); ++k) {
      const HighsInt col = cols[support[k]];
      const double end = sign * step[k] > 0 ? domain.col_lower_[col]
                                            : -domain.col_upper_[col];
      freeShifts.back().push_back(
          {col, sign * step[k], std::ceil(end), -kHighsInf, kHighsInf});
      used[support[k]] = true;
    }
  }
  if (!freeShifts.empty()) boundFreeShifts();
}

bool HighsMipSolverData::isStepOfFile(
    const std::vector<std::pair<HighsInt, int64_t>>& step,
    const int64_t maxWork, int64_t& work) const {
  // Presolve rounds the coefficients that it computes, so a step may cancel in
  // the rows of the reduced model alone. The model that was read has the exact
  // ones
  const HighsMipSolver::Whole* const whole = mipsolver.whole_;
  const HighsMipSolverData& read = whole ? whole->mipdata : *this;
  if (scaledUnboundedCol || read.scaledUnboundedCol) return false;
  const HighsLp& lp = *read.mipsolver.orig_model_;
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  work += matrix.start_[lp.num_col_];
  if (work > maxWork) return false;
  auto colRead = [&](HighsInt col) {
    col = postSolveStack.getOrigColIndex(col);
    // a column that presolve has added is none of the part or of the model
    if (whole == nullptr || col >= mipsolver.orig_model_->num_col_)
      return whole == nullptr ? col : lp.num_col_;
    return read.postSolveStack.getOrigColIndex(
        whole->parts.col(whole->part, col));
  };
  // the columns that are left stay where they are, but for those of the step
  std::vector<bool> settled(lp.num_col_);
  auto settle = [&](const HighsInt col) {
    if (col < lp.num_col_) settled[col] = true;
  };
  for (HighsInt col = 0; col != mipsolver.numCol(); ++col) settle(colRead(col));
  if (whole)
    for (HighsInt col = 0; col != read.mipsolver.numCol(); ++col)
      if (whole->parts.colInPart(whole->part, col) == -1)
        settle(read.postSolveStack.getOrigColIndex(col));

  std::vector<HighsInt> rowStart;
  std::vector<HighsInt> rowCol;
  std::vector<double> rowValue;
  highsSparseTranspose(lp.num_row_, lp.num_col_, matrix.start_, matrix.index_,
                       matrix.value_, rowStart, rowCol, rowValue);
  std::vector<int64_t> move(lp.num_col_);
  std::vector<HighsInt> moved;
  std::vector<HighsInt> changed;
  auto setMove = [&](HighsInt col, int64_t val) {
    settled[col] = true;
    move[col] = val;
    moved.push_back(col);
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el)
      changed.push_back(matrix.index_[el]);
  };
  // The step has to be possible again and again. So a bound may only end it if
  // the reduced model has a bound there too
  const HighsDomain& domain = getDomain();
  for (const auto& entry : step) {
    const HighsInt col = colRead(entry.first);
    if (col >= lp.num_col_ ||
        (lp.col_lower_[col] != -kHighsInf &&
         domain.col_lower_[entry.first] == -kHighsInf) ||
        (lp.col_upper_[col] != kHighsInf &&
         domain.col_upper_[entry.first] == kHighsInf))
      return false;
    setMove(col, entry.second);
  }
  // A row that changes tells the move of a removed column if it has only one
  // that isn't settled. A row with more of them waits for the others
  std::vector<HighsInt> waiting;
  std::vector<std::pair<double, int64_t>> terms;
  while (!changed.empty()) {
    const HighsInt row = changed.back();
    changed.pop_back();
    work += rowStart[row + 1] - rowStart[row];
    if (work > maxWork) return false;
    terms.clear();
    HighsCDouble sum = 0.0;
    HighsInt numOpen = 0;
    HighsInt open = -1;
    for (HighsInt el = rowStart[row]; el != rowStart[row + 1]; ++el) {
      const HighsInt col = rowCol[el];
      if (move[col] != 0) {
        terms.emplace_back(rowValue[el], move[col]);
        sum += HighsCDouble(rowValue[el]) * static_cast<double>(move[col]);
      } else if (!settled[col] && rowValue[el] != 0.0) {
        ++numOpen;
        open = el;
      }
    }
    if (cancelExactly(terms)) continue;
    if (numOpen == 0) return false;
    if (numOpen != 1) {
      waiting.push_back(row);
      continue;
    }
    const double val = std::round(static_cast<double>(-sum / rowValue[open]));
    // beyond this size a double doesn't tell integers apart
    if (val == 0.0 || !(std::fabs(val) < 9007199254740992.0)) return false;
    terms.emplace_back(rowValue[open], static_cast<int64_t>(val));
    // An equation says that the column has to move along. An inequality only
    // allows it to, and presolve can have given the column a value of its own
    const HighsInt col = rowCol[open];
    if (lp.row_lower_[row] != lp.row_upper_[row] ||
        lp.col_lower_[col] != -kHighsInf || lp.col_upper_[col] != kHighsInf ||
        !cancelExactly(terms))
      return false;
    setMove(col, static_cast<int64_t>(val));
  }
  for (const HighsInt row : waiting) {
    terms.clear();
    for (HighsInt el = rowStart[row]; el != rowStart[row + 1]; ++el)
      if (move[rowCol[el]] != 0)
        terms.emplace_back(rowValue[el], move[rowCol[el]]);
    if (!cancelExactly(terms)) return false;
  }

  // Not all readers tell which costs they have rounded
  if (lp.has_rounded_numbers_ && lp.reading_remainders_.empty() &&
      !lp.has_reading_remainders_)
    for (const HighsInt col : moved)
      if (lp.has_rounded_integer_ ||
          lp.col_cost_[col] != std::round(lp.col_cost_[col]))
        return false;
  for (const HighsLp::ReadingRemainder& entry : lp.reading_remainders_)
    if (entry.row == HighsLp::kObjectiveRow && entry.remainder != 0.0 &&
        entry.col < lp.num_col_ && move[entry.col] != 0)
      return false;
  terms.clear();
  for (const HighsInt col : moved)
    terms.emplace_back(lp.col_cost_[col], move[col]);
  return cancelExactly(terms);
}

void HighsMipSolverData::boundFreeShifts() {
  // Branching on some columns of a step can go on without end while the bounds
  // of another column stay where they are, if no single row ties it to them.
  // The rows together do: a column can only be so many steps ahead of another.
  // The LP relaxation tells how many. What isn't proven stays infinite: a bound
  // that is too tight drops the node of the solution that has to be kept. All
  // these LPs together get the iterations that one LP of the root may take
  const HighsInt maxIterations = rootLpIterationLimit();
  HighsLp lp = *mipsolver.model_;
  lp.col_lower_ = getDomain().col_lower_;
  lp.col_upper_ = getDomain().col_upper_;
  lp.col_cost_.assign(lp.num_col_, 0.0);
  lp.offset_ = 0;
  lp.sense_ = ObjSense::kMinimize;
  lp.integrality_.clear();
  Highs solver;
  solver.setProfiling(mipsolver.profiling_);
  solver.setOptionValue("output_flag", false);
  solver.setOptionValue("solver", kSimplexString);
  solver.setOptionValue("presolve", kHighsOffString);
  if (!passLp(lp, solver, false)) return;
  // How far a solution of the MIP can miss the sides and the bounds
  std::vector<double> rowMove(lp.num_row_);
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    rowMove[i] = feastol + 1.1e-15 * rowMagnitude[i];
  std::vector<double> colMove(lp.num_col_);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (const double bound : {lp.col_lower_[i], lp.col_upper_[i]})
      if (std::fabs(bound) != kHighsInf)
        colMove[i] =
            std::max(colMove[i], feastol + 1.1e-15 * std::fabs(bound));
  // The least objective that the duals of the last LP prove for a solution. Its
  // status and objective allow for reduced costs of the wrong sign within a
  // tolerance, but a column without a bound can make any of them count
  auto provenObjective = [&]() {
    const HighsSolution& solution = solver.getSolution();
    std::vector<double> size(lp.num_col_, 0.0);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      if (lp.col_lower_[i] == -kHighsInf || lp.col_upper_[i] == kHighsInf)
        size[i] = proofSize(lp.col_lower_[i], lp.col_upper_[i],
                            solution.col_value[i]);
    // The repair can put values in the place of missing bounds. The proof is
    // for the bounds of the model, so it fails then
    std::vector<double> lower = lp.col_lower_;
    std::vector<double> upper = lp.col_upper_;
    std::vector<double> rowValues;
    std::vector<double> multipliers = solution.row_dual;
    std::vector<double> rest = HighsLpRelaxation::repairMultipliers(
        mipsolver, solver, lower, upper, std::numeric_limits<double>::max(),
        false, multipliers, rowValues);
    const HighsLpProof proof = proveLp<HighsCDouble>(
        lp, std::move(multipliers), lp.col_cost_.data(), rowMove.data(),
        {lp.col_lower_.data(), lp.col_upper_.data(), colMove.data(),
         colMove.data(), size.data()},
        std::move(rest));
    return proof.bound - proof.charge;
  };
  auto setCost = [&](const HighsInt col, const double cost) {
    lp.col_cost_[col] = cost;
    solver.changeColCost(col, cost);
  };
  // an LP without an iteration costs the work of its matrix all the same
  const int64_t maxWork =
      presolve::HPresolve::baseWorkLimit(mipsolver.numNonzero());
  int64_t work = 0;
  HighsInt iterations = 0;
  for (auto& shift : freeShifts) {
    const FreeShiftColumn& first = shift.front();
    shift.front().minAhead = shift.front().maxAhead = 0;
    for (size_t k = 1; k != shift.size(); ++k) {
      for (const double sign : {1.0, -1.0}) {
        const double timeLeft =
            mipsolver.options_mip_->time_limit - mipsolver.timer_.read();
        work += mipsolver.numNonzero();
        if (iterations >= maxIterations || work > maxWork || timeLeft <= 0)
          return;
        solver.setOptionValue("simplex_iteration_limit",
                              maxIterations - iterations);
        solver.setOptionValue("time_limit", solver.getRunTime() + timeLeft);
        // x / step - first / first.step, times both steps. So the costs are
        // integers, and a step changes the objective by exactly zero. A power
        // of two brings the smaller one to 1 or more, but below 2
        const double size = std::fabs(shift[k].step);
        const double firstSize = std::fabs(first.step);
        const int exponent = -std::ilogb(std::min(size, firstSize));
        setCost(shift[k].col,
                std::ldexp(std::copysign(firstSize, sign * shift[k].step),
                           exponent));
        setCost(first.col,
                std::ldexp(std::copysign(size, -sign * first.step), exponent));
        solver.optimizeLp();
        const HighsInt used =
            std::max(solver.getInfo().simplex_iteration_count, HighsInt{0});
        iterations += used;
        total_lp_iterations += used;
        if (solver.getModelStatus() != HighsModelStatus::kOptimal) continue;
        const double objective = provenObjective();
        if (objective == -kHighsInf) continue;
        // A step more or less only makes the search drop a node a step later
        const double steps =
            std::ldexp(objective, -exponent) / size / firstSize;
        const double safe = steps - 1e-15 * std::fabs(steps) - 1;
        if (sign > 0)
          shift[k].minAhead = safe;
        else
          shift[k].maxAhead = -safe;
      }
      setCost(shift[k].col, 0);
    }
    setCost(first.col, 0);
  }
}

bool HighsMipSolverData::shiftable(const HighsDomain& localdom) const {
  // Among equally good solutions that differ by steps, the last one before a
  // global bound is never dropped: a further step would leave the bounds. These
  // are the bounds from before the search. Those of now move along with it when
  // nothing better is left behind. If no bound ends the steps, the solution
  // with the first column in [0, step) is the one that is kept.
  // Implied integers count as integers here: a step moves them by whole numbers
  // too, and one of the best solutions has whole values in all of them.
  // This only holds because every other reduction of the search keeps all
  // solutions that are better than the incumbent. One that keeps just some of
  // the equally good ones could drop the solution that this rule relies on, and
  // must not be used beside it.
  // Symmetry handling keeps solutions by a rule of its own
  if (symmetries.numGenerators != 0) return false;
  for (const auto& shift : freeShifts) {
    // the bounds of a node, turned such that a step increases every column. The
    // nearest integers are at or beyond every value that the node allows within
    // the tolerance
    auto lower = [&](const FreeShiftColumn& c) {
      return std::ceil((c.step > 0 ? localdom.col_lower_[c.col]
                                   : -localdom.col_upper_[c.col]) -
                       feastol);
    };
    auto upper = [&](const FreeShiftColumn& c) {
      return std::floor((c.step > 0 ? localdom.col_upper_[c.col]
                                    : -localdom.col_lower_[c.col]) +
                        feastol);
    };
    // the steps that the first column has moved at least and at most, as each
    // column tells. In quad precision the rounding errors are far below the
    // tolerance
    bool hasLeast = false;
    bool hasMost = false;
    HighsCDouble least = 0;
    HighsCDouble most = 0;
    for (const auto& c : shift) {
      const double size = std::fabs(c.step);
      if (lower(c) != -kHighsInf && c.maxAhead != kHighsInf) {
        const HighsCDouble moved = HighsCDouble(lower(c)) / size - c.maxAhead;
        if (!hasLeast || moved > least) least = moved;
        hasLeast = true;
      }
      if (upper(c) != kHighsInf && c.minAhead != -kHighsInf) {
        const HighsCDouble moved = HighsCDouble(upper(c)) / size - c.minAhead;
        if (!hasMost || moved < most) most = moved;
        hasMost = true;
      }
    }
    bool ends = false;
    bool inside = true;
    for (const auto& c : shift) {
      if (c.end == -kHighsInf) continue;
      ends = true;
      const double size = std::fabs(c.step);
      double local = lower(c);
      if (hasLeast && c.minAhead != -kHighsInf)
        local = std::max(
            local, double(ceil((least + c.minAhead) * size - feastol)));
      inside = inside && local != -kHighsInf &&
               HighsCDouble(local) - size >= c.end;
    }
    if (!ends) {
      const double size = std::fabs(shift.front().step);
      inside = (hasLeast && ceil(least * size - feastol) >= size) ||
               (hasMost && floor(most * size + feastol) < 0.0);
    }
    if (inside) return true;
  }
  return false;
}

void HighsMipSolverData::runSetup() {
  const HighsLp& model = *mipsolver.model_;

  // Indicate that the first LP has not been solved
  this->getLp().setSolvedFirstLp(false);

  last_disptime = -kHighsInf;
  disptime = 0;

  // Transform the reference of the objective limit and lower/upper
  // bounds from the original model to the current model, undoing the
  // transformation done before restart so that the offset change due
  // to presolve is incorporated. Bound changes are transitory, so no
  // real gap change, and no update to P-D integral is necessary
  upper_limit -= mipsolver.model_->offset_;
  optimality_limit -= mipsolver.model_->offset_;

  lower_bound -= mipsolver.model_->offset_;
  upper_bound -= mipsolver.model_->offset_;

  // If there is a start solution, checkAddSolution() determines
  // whether it yields an incumbent, requiring a check that it
  // corresponds to a feasible solution in the reduced space. This
  // requires a call to checkSolution, which generally uses the
  // row-wise copy of the matrix (why?) so set it up here, rather than
  // before (re-)initializing number of uplocks and downlocks
  highsSparseTranspose(model.num_row_, model.num_col_, model.a_matrix_.start_,
                       model.a_matrix_.index_, model.a_matrix_.value_, ARstart_,
                       ARindex_, ARvalue_);
  rowMatrixSet = true;

  // The limits set by an incumbent depend on whether the objective is integral,
  // so check that before a start solution is added. An incumbent carried over a
  // restart gets its limits again, because presolve can make the objective
  // integral or its scale coarser
  checkObjIntegrality();
  if (upper_bound != kHighsInf) {
    if (objectiveFunction.isIntegral()) {
      // The limits from before the restart allow for rounding errors at the
      // step that the objective had then. If the step is larger now, a limit
      // that stands for a multiple of it needs the larger tolerance. Otherwise
      // the search can drop a solution with that objective, or end at a bound
      // that cleanupSolve does not round up
      const double scale = objectiveFunction.integralScale();
      const double tolerance = integralObjectiveTolerance();
      for (double* limit : {&upper_limit, &optimality_limit}) {
        const double multiple =
            std::floor((*limit + tolerance) * scale) / scale;
        *limit = std::max(*limit, multiple + tolerance);
      }
    }
    const double new_upper_limit = computeNewUpperLimit(upper_bound, 0.0, 0.0);
    if (new_upper_limit < upper_limit) {
      upper_limit = new_upper_limit;
      optimality_limit =
          computeNewUpperLimit(upper_bound, mipsolver.options_mip_->mip_abs_gap,
                               mipsolver.options_mip_->mip_rel_gap);
    }
    if (objectiveFunction.isIntegral()) {
      // Presolve can move a column within the feasibility tolerance, so the
      // offset of this model can differ a little from that of the last one. The
      // lower bound from before the restart can then exceed the limit although
      // a solution with the objective of the limit exists. The bound only ends
      // the search if it excludes that multiple by half a step
      const double next_step =
          optimality_limit + 0.5 / objectiveFunction.integralScale();
      if (std::max(lower_bound, upper_limit) < next_step)
        lower_bound = std::min(lower_bound, optimality_limit);
    }
  }
  checkAddSolution();

  if (mipsolver.numCol() == 0)
    addIncumbent(std::vector<double>(), 0, kSolutionSourceEmptyMip);

  redcostfixing = HighsRedcostFixing();
  getPseudoCost() = HighsPseudocost(mipsolver);
  nodequeue.setNumCol(mipsolver.numCol());
  nodequeue.setOptimalityLimit(optimality_limit);

  continuous_cols.clear();
  integer_cols.clear();
  implint_cols.clear();
  integral_cols.clear();

  // (re-)initialize number of uplocks and downlocks
  uplocks.assign(model.num_col_, 0);
  downlocks.assign(model.num_col_, 0);
  for (HighsInt i = 0; i != model.num_col_; ++i) {
    HighsInt start = model.a_matrix_.start_[i];
    HighsInt end = model.a_matrix_.start_[i + 1];
    for (HighsInt j = start; j != end; ++j) {
      HighsInt row = model.a_matrix_.index_[j];
      if (model.row_lower_[row] != -kHighsInf) {
        if (model.a_matrix_.value_[j] < 0)
          ++uplocks[i];
        else
          ++downlocks[i];
      }
      if (model.row_upper_[row] != kHighsInf) {
        if (model.a_matrix_.value_[j] < 0)
          ++downlocks[i];
        else
          ++uplocks[i];
      }
    }
  }

  // the most that the numbers of the file can add to each row beyond those of
  // the model. without presolve the rows still have the doubles that were read.
  // a column that is gone was fixed or merged with an equal one
  hiddenFraction.assign(mipsolver.numRow(), 0.0);
  const HighsLp& orig = *mipsolver.orig_model_;
  if (!orig.reading_remainders_.empty() && !mipsolver.submip &&
      mipsolver.options_mip_->presolve == kHighsOffString) {
    auto newIndex = [](const std::vector<HighsInt>& orig_index, HighsInt num) {
      std::vector<HighsInt> index(num, -1);
      for (size_t i = 0; i != orig_index.size(); ++i)
        if (orig_index[i] < num)
          index[orig_index[i]] = static_cast<HighsInt>(i);
      return index;
    };
    const std::vector<HighsInt> rows =
        newIndex(postSolveStack.getOrigRowIndex(), orig.num_row_);
    const std::vector<HighsInt> cols =
        newIndex(postSolveStack.getOrigColIndex(), orig.num_col_);
    for (const HighsLp::ReadingRemainder& entry : orig.reading_remainders_) {
      if (entry.row < 0 || entry.row >= orig.num_row_ || entry.col < 0 ||
          entry.col >= orig.num_col_ || rows[entry.row] == -1)
        continue;
      const HighsInt col = cols[entry.col];
      const HighsLp& lp = col == -1 ? orig : model;
      const HighsInt i = col == -1 ? entry.col : col;
      hiddenFraction[rows[entry.row]] +=
          std::fabs(entry.remainder) *
          std::max(std::fabs(lp.col_lower_[i]), std::fabs(lp.col_upper_[i]));
    }
  }
  // the model of an independent part has no numbers of the file
  if (mipsolver.whole_)
    for (HighsInt row = 0; row != mipsolver.numRow(); ++row) {
      const HighsInt part_row = postSolveStack.getOrigRowIndex(row);
      if (part_row < orig.num_row_)
        hiddenFraction[row] =
            mipsolver.whole_->mipdata
                .hiddenFraction[mipsolver.whole_->rows[part_row]];
    }
  rowintegral.resize(mipsolver.numRow());

#ifdef HIGHS_DEBUGSOL
  if (debugSolution.debugSolActive) {
    debugSolution.debugSolution.clear();
    debugSolution.debugSolution = postSolveStack.getReducedPrimalSolution(
        debugSolution.debugOrigSolution);
    debugSolution.debugSolObjective = 0;
    HighsCDouble debugsolobj = 0.0;
    for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
      debugsolobj += static_cast<HighsCDouble>(mipsolver.colCost(i)) *
                     debugSolution.debugSolution[i];
    debugSolution.debugSolObjective = static_cast<double>(debugsolobj);
    // A start solution or the incumbent of the last run may be as good, and then
    // the search may cut off this one
    debugSolution.newIncumbentFound(upper_limit);
    // Presolve may keep another solution that is as good, and has then cut off
    // this one: a free column that one row holds down is set to what the row
    // allows. The search owes nothing to a point that its model excludes
    if (debugSolution.debugSolActive &&
        !checkSolution(debugSolution.debugSolution)) {
      printf("debug sol inactive: presolve has cut it off\n");
      debugSolution.debugSolActive = false;
    }
    if (debugSolution.debugSolActive) debugSolution.registerDomain(getDomain());
  }
#endif

  // presolve sets these. without it, only the sides themselves are known
  rowMagnitude.resize(mipsolver.numRow());
  rowSideMagnitude.resize(mipsolver.numRow());
  rowCoefError.resize(mipsolver.numRow());
  rowRounding.resize(mipsolver.numRow());

  // compute the maximal absolute coefficients to filter propagation
  maxAbsRowCoef.resize(mipsolver.numRow());
  bool roundCoefs = false;
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    double maxabsval = 0.0;

    HighsInt start = ARstart_[i];
    HighsInt end = ARstart_[i + 1];
    bool integral = true;
    // the most that the fractional parts of the coefficients can add to the
    // activity over the bounds of the columns
    double maxfraction = hiddenFraction[i];
    for (HighsInt j = start; j != end; ++j) {
      HighsInt col = ARindex_[j];
      double fraction = fractionality(ARvalue_[j]);
      // a row with a term that rounding would take out stays as it is
      integral = integral && mipsolver.isColIntegral(col) &&
                 fraction <= epsilon && fraction < std::abs(ARvalue_[j]);
      if (integral && fraction != 0.0) {
        double maxabscol = std::max(std::fabs(model.col_lower_[col]),
                                    std::fabs(model.col_upper_[col]));
        maxfraction += fraction * maxabscol;
      }

      maxabsval = std::max(maxabsval, std::abs(ARvalue_[j]));
    }

    // replace a row that is integral but for fractions far below the tolerance
    // by the integral row. the activities of the two differ by maxfraction at
    // most, so the integral row holds at every integral point that is feasible
    // for the row, and its own integral points miss the row by feastol at most.
    //
    // the coefficients must be rounded with the sides. rounded sides alone cut
    // off a feasible point by the fractions, and the LP solver can divide that
    // by a small coefficient that is left when it combines two rows
    rowintegral[i] = integral && maxfraction <= 0.1 * feastol;
    if (rowintegral[i]) {
      double& lower = presolvedModel.row_lower_[i];
      double& upper = presolvedModel.row_upper_[i];
      if (lower != -kHighsInf)
        lower = std::ceil(lower - (feastol - maxfraction));
      if (upper != kHighsInf)
        upper = std::floor(upper + (feastol - maxfraction));
      for (HighsInt j = start; j != end; ++j) {
        const double rounded = std::round(ARvalue_[j]);
        roundCoefs = roundCoefs || rounded != ARvalue_[j];
        ARvalue_[j] = rounded;
      }
      maxabsval = std::round(maxabsval);
    }
    maxAbsRowCoef[i] = maxabsval;
  }

  // round the same coefficients in the column-wise matrix
  if (roundCoefs) {
    HighsSparseMatrix& matrix = presolvedModel.a_matrix_;
    for (HighsInt j = 0; j != matrix.start_[model.num_col_]; ++j)
      if (rowintegral[matrix.index_[j]])
        matrix.value_[j] = std::round(matrix.value_[j]);
  }

  // compute row activities and propagate all rows once
  objectiveFunction.setupCliquePartition(getDomain(), cliquetable);
  getDomain().setupObjectivePropagation();
  getDomain().computeRowActivities();
  getDomain().propagate();
  // The domain has the cutoff of an incumbent. So if it is empty, then there is
  // no better solution, or none at all
  auto closedByDomain = [&]() {
    if (!getDomain().infeasible()) return false;
    mipsolver.modelstatus_ = HighsModelStatus::kInfeasible;

    updateLowerBound(kHighsInf);

    pruned_treeweight = 1.0;
    return true;
  };
  if (closedByDomain()) return;

  if (model.num_col_ == 0) {
    mipsolver.modelstatus_ = HighsModelStatus::kOptimal;
    return;
  }

  if (checkLimits()) return;
  // extract cliques if they have not been extracted before

  for (HighsInt col : getDomain().getChangedCols())
    implications.cleanupVarbounds(col);
  // A variable bound can be tighter than the propagated bound of a continuous
  // column, which has room for its rounding error
  if (closedByDomain()) return;
  getDomain().clearChangedCols();

  getLp().getLpSolver().setOptionValue("presolve", kHighsOffString);

  rootlpsol.clear();
  firstlpsol.clear();
  HighsInt num_binary = 0;
  HighsInt num_domain_fixed = 0;
  maxTreeSizeLog2 = 0;
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    switch (mipsolver.variableType(i)) {
      case HighsVarType::kContinuous:
        if (getDomain().isFixed(i)) {
          num_domain_fixed++;
          continue;
        }
        continuous_cols.push_back(i);
        break;
      case HighsVarType::kImplicitInteger:
        if (getDomain().isFixed(i)) {
          num_domain_fixed++;
          continue;
        }
        implint_cols.push_back(i);
        integral_cols.push_back(i);
        break;
      case HighsVarType::kInteger:
        if (getDomain().isFixed(i)) {
          num_domain_fixed++;
          if (fractionality(getDomain().col_lower_[i]) > feastol) {
            // integer variable is fixed to a fractional value -> infeasible
            mipsolver.modelstatus_ = HighsModelStatus::kInfeasible;

            updateLowerBound(kHighsInf);

            pruned_treeweight = 1.0;
            return;
          }
          continue;
        }
        integer_cols.push_back(i);
        integral_cols.push_back(i);
        maxTreeSizeLog2 += (HighsInt)std::ceil(
            std::log2(std::min(1024.0, 1.0 + mipsolver.model_->col_upper_[i] -
                                           mipsolver.model_->col_lower_[i])));
        // NB Since this is for counting the number of times the
        // condition is true using the bitwise operator avoids having
        // any conditional branch whereas using the logical operator
        // would require a branch due to short circuit
        // evaluation. Semantically both is equivalent and correct. If
        // there was any code to be executed for the condition being
        // true then there would be a conditional branch in any case
        // and I would have used the logical to begin with.
        //
        // Hence any compiler warning can be ignored safely
        num_binary +=
            (static_cast<HighsInt>(mipsolver.model_->col_lower_[i] == 0.0) &
             static_cast<HighsInt>(mipsolver.model_->col_upper_[i] == 1.0));
        break;
      case HighsVarType::kSemiContinuous:
      case HighsVarType::kSemiInteger:
        highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kError,
                     "Semicontinuous or semiinteger variables should have been "
                     "reformulated away before HighsMipSolverData::runSetup() "
                     "is called.");
        throw std::logic_error("Unexpected variable type");
    }
  }

  basisTransfer();

  numintegercols = integer_cols.size();
  detectSymmetries = detectSymmetries && num_binary > 0;
  numCliqueEntriesAfterPresolve = cliquetable.getNumEntries();
  HighsInt num_col = mipsolver.numCol();
  HighsInt num_general_integer = numintegercols - num_binary;
  HighsInt num_implied_integer = implint_cols.size();
  HighsInt num_continuous = continuous_cols.size();
  assert(num_col == num_continuous + num_binary + num_general_integer +
                        num_implied_integer + num_domain_fixed);
  if (numRestarts == 0) {
    numCliqueEntriesAfterFirstPresolve = cliquetable.getNumEntries();
    // available_core_count() is slow: skip it when nothing is logged
    const HighsInt available_cores =
        mipsolver.options_mip_->output_flag
            ? static_cast<HighsInt>(highs::parallel::available_core_count())
            : 0;
    highsLogUser(
        mipsolver.options_mip_->log_options, HighsLogType::kInfo,
        // clang-format off
		 "\nSolving MIP model with:\n"
		 "   %" HIGHSINT_FORMAT " row%s\n"
		 "   %" HIGHSINT_FORMAT " col%s ("
		 "%" HIGHSINT_FORMAT" binary, "
		 "%" HIGHSINT_FORMAT " integer, "
		 "%" HIGHSINT_FORMAT" implied int., "
		 "%" HIGHSINT_FORMAT " continuous, "
		 "%" HIGHSINT_FORMAT " domain fixed)\n"
		 "   %" HIGHSINT_FORMAT " nonzero%s\n"
		 "   Thread count: "
		 "%" HIGHSINT_FORMAT " available cores, "
		 "%" HIGHSINT_FORMAT " logical processors, "
		 "using up to %" HIGHSINT_FORMAT " workers "
		 "across %" HIGHSINT_FORMAT " threads.\n",
        // clang-format on
        mipsolver.numRow(), mipsolver.numRow() == 1 ? "" : "s", num_col,
        num_col == 1 ? "" : "s", num_binary, num_general_integer,
        num_implied_integer, num_continuous, num_domain_fixed,
        mipsolver.numNonzero(), mipsolver.numNonzero() == 1 ? "" : "s",
        available_cores,
        HighsInt{static_cast<int>(std::thread::hardware_concurrency())},
        mipsolver.getMaxNumWorkers(), HighsInt{highs::parallel::num_threads()});
  } else {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Model after restart has "
                 // clang-format off
		 "%" HIGHSINT_FORMAT " row%s, "
		 "%" HIGHSINT_FORMAT " col%s ("
		 "%" HIGHSINT_FORMAT " bin., "
		 "%" HIGHSINT_FORMAT " int., "
		 "%" HIGHSINT_FORMAT " impl., "
		 "%" HIGHSINT_FORMAT " cont., "
		 "%" HIGHSINT_FORMAT " dom.fix.), and "
		 "%" HIGHSINT_FORMAT " nonzero%s\n",
                 // clang-format on
                 mipsolver.numRow(), mipsolver.numRow() == 1 ? "" : "s",
                 num_col, num_col == 1 ? "" : "s", num_binary,
                 num_general_integer, num_implied_integer, num_continuous,
                 num_domain_fixed, mipsolver.numNonzero(),
                 mipsolver.numNonzero() == 1 ? "" : "s");
  }

  heuristics.setupIntCols();

  if (upper_limit == kHighsInf) analyticCenterComputed = false;
  analyticCenterStatus = HighsModelStatus::kNotset;
  analyticCenter.clear();
  innerDuals = HighsInnerDuals();

  symmetries.clear();
  findFreeShifts();

  if (numRestarts != 0)
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "\n");
}

// By how much a point misses the rows. If the terms of a row are large, a point
// that misses it by more than the tolerance can still count as feasible, and the
// activity is no longer exact enough once it is rounded to a double
static double largestRowMiss(const HighsLp& lp,
                             const std::vector<double>& col_value) {
  std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el)
      activity[lp.a_matrix_.index_[el]] +=
          HighsCDouble(lp.a_matrix_.value_[el]) * col_value[i];
  double miss = 0.0;
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    miss = std::max({miss, static_cast<double>(lp.row_lower_[i] - activity[i]),
                     static_cast<double>(activity[i] - lp.row_upper_[i])});
  return miss;
}

// Whether a point misses a bound, a row or integrality by more than rounding
// errors can explain, which is a part of 1e-9 of the largest term
static bool needsTolerance(const HighsLp& lp,
                           const std::vector<double>& col_value) {
  auto misses = [](const HighsCDouble& value, const double lower,
                   const double upper, const double size) {
    const double below = static_cast<double>(lower - value);
    const double above = static_cast<double>(value - upper);
    return below > 1e-9 * std::max(size, std::fabs(lower)) ||
           above > 1e-9 * std::max(size, std::fabs(upper));
  };
  std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
  std::vector<double> size(lp.num_row_, 1.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const double value = col_value[i];
    if (misses(value, lp.col_lower_[i], lp.col_upper_[i],
               std::max(1.0, std::fabs(value))) ||
        (lp.integrality_[i] == HighsVarType::kInteger &&
         fractionality(value) > 1e-9))
      return true;
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      const HighsInt row = lp.a_matrix_.index_[el];
      const HighsCDouble term = HighsCDouble(lp.a_matrix_.value_[el]) * value;
      activity[row] += term;
      size[row] = std::max(size[row], std::fabs(static_cast<double>(term)));
    }
  }
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    if (misses(activity[i], lp.row_lower_[i], lp.row_upper_[i], size[i]))
      return true;
  return false;
}

void HighsMipSolverData::polishIncumbent() {
  const HighsLp& lp = *mipsolver.orig_model_;
  if (!lp.isMip() || lp.hasSemiVariables() ||
      !needsTolerance(lp, mipsolver.solution_))
    return;
  HighsSolution solution;
  solution.col_value = mipsolver.solution_;
  solution.value_valid = true;
  if (!repairSolution(solution, true, true)) return;
  // With exact integers a row with large terms can need the room for rounding
  // errors that the solution did without
  if (roomPrice(solution.col_value) > roomPrice(mipsolver.solution_)) return;
  MipViolation violation;
  HighsCDouble objective;
  mipsolver.solutionFeasible(&lp, solution.col_value, &solution.row_value,
                             violation, objective);
  violation.copy(mipsolver.bound_violation_, mipsolver.row_violation_,
                 mipsolver.integrality_violation_);
  mipsolver.solution_ = std::move(solution.col_value);
  mipsolver.solution_objective_ = static_cast<double>(objective);
  upper_bound =
      static_cast<HighsInt>(lp.sense_) * mipsolver.solution_objective_ -
      mipsolver.model_->offset_;
}

void HighsMipSolverData::giveBackTolerance() {
  const HighsLp& model = *mipsolver.orig_model_;
  // A strict tolerance, as in repairSolution. The miss counts as it is, however
  // large the terms of the row are, because flat coefficients can multiply it
  const double tolerance =
      std::max(1e-3 * mipsolver.options_mip_->mip_feasibility_tolerance,
               kMinimumKktTolerance);
  if (model.hasSemiVariables() ||
      largestRowMiss(model, mipsolver.solution_) <= tolerance)
    return;
  HighsLp lp = model;
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (lp.integrality_[i] == HighsVarType::kInteger)
      lp.col_lower_[i] = lp.col_upper_[i] = std::round(mipsolver.solution_[i]);
  lp.integrality_.clear();
  HighsLp without_values = lp;
  for (double& value : without_values.a_matrix_.value_)
    if (std::fabs(value) <= mipsolver.options_mip_->small_matrix_value)
      value = 0;

  // Whether there is such a solution of the LP
  auto useSolutionOf = [&](HighsLp use_lp) {
    Highs solver;
    solver.setProfiling(mipsolver.profiling_);
    solver.setOptionValue("output_flag", false);
    solver.setOptionValue("solver", kSimplexString);
    solver.setOptionValue("presolve", kHighsOffString);
    solver.setOptionValue(
        "time_limit",
        std::max(mipsolver.options_mip_->time_limit - mipsolver.timer_.read(),
                 0.1));
    solver.setOptionValue("primal_feasibility_tolerance", tolerance);
    if (!passLp(std::move(use_lp), solver, false)) return false;
    solver.optimizeLp();
    if (solver.getModelStatus() != HighsModelStatus::kOptimal) return false;
    HighsSolution solution = solver.getSolution();
    calculateRowValuesQuad(model, solution);
    MipViolation violation;
    HighsCDouble objective;
    if (!mipsolver.solutionFeasible(&model, solution.col_value,
                                    &solution.row_value, violation, objective))
      return false;
    violation.copy(mipsolver.bound_violation_, mipsolver.row_violation_,
                   mipsolver.integrality_violation_);
    mipsolver.solution_ = std::move(solution.col_value);
    mipsolver.solution_objective_ = static_cast<double>(objective);
    return true;
  };
  if (!useSolutionOf(std::move(without_values))) useSolutionOf(std::move(lp));
}

bool HighsMipSolverData::repairSolution(HighsSolution& solution,
                                        const bool feasible,
                                        const bool polish) {
  if (!feasible && refutedByRay(solution.col_value)) return false;
  const HighsLp& lp = *mipsolver.orig_model_;
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  std::vector<double> col_value = solution.col_value;
  std::vector<double> col_lower = lp.col_lower_;
  std::vector<double> col_upper = lp.col_upper_;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (lp.integrality_[i] != HighsVarType::kInteger) continue;
    col_value[i] = std::round(col_value[i]);
    col_lower[i] = std::max(lp.col_lower_[i], col_value[i]);
    col_upper[i] = std::min(lp.col_upper_[i], col_value[i]);
  }

  // A feasible point is only replaced by one that is not worse, and that meets
  // the rows within the tolerance or misses them by less
  bool repaired = false;
  bool have_point = feasible;
  double point_miss = 0;
  HighsCDouble point_objective = 0;
  if (feasible) {
    point_miss = largestRowMiss(lp, solution.col_value);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      point_objective += HighsCDouble(lp.col_cost_[i]) * solution.col_value[i];
    point_objective += lp.offset_;
  }
  // Returns whether value meets the rows within the tolerance
  auto acceptIfFeasible = [&](const std::vector<double>& value) {
    HighsSolution candidate;
    candidate.col_value = value;
    candidate.value_valid = true;
    calculateRowValuesQuad(lp, candidate);
    MipViolation violation;
    HighsCDouble objective;
    if (!mipsolver.solutionFeasible(&lp, candidate.col_value,
                                    &candidate.row_value, violation, objective))
      return false;
    const double miss = largestRowMiss(lp, value);
    const double loss = static_cast<HighsInt>(lp.sense_) *
                        static_cast<double>(objective - point_objective);
    const double size = std::fabs(static_cast<double>(point_objective));
    bool accept;
    if (polish) {
      // It must not open a gap that is closed
      auto isOpen = [&](const HighsCDouble& obj) {
        return clearlyBetter(lower_bound, static_cast<HighsInt>(lp.sense_) *
                                                  static_cast<double>(obj) -
                                              mipsolver.model_->offset_);
      };
      accept = loss <= feastol + 1e-9 * size && !needsTolerance(lp, value) &&
               (!isOpen(objective) || isOpen(point_objective));
    } else {
      accept = !have_point || ((miss <= tolerance || miss < point_miss) &&
                               loss <= feastol * std::max(1.0, size));
    }
    if (accept) {
      solution = std::move(candidate);
      point_miss = miss;
      point_objective = objective;
      have_point = true;
      repaired = true;
    }
    return miss <= tolerance;
  };

  Highs solver;
  ++total_repair_lp;
  if (polish) {
    solver.setProfiling(mipsolver.profiling_);
    solver.setOptionValue("output_flag", false);
    solver.setOptionValue("solver", kSimplexString);
    solver.setOptionValue(
        "time_limit",
        std::max(mipsolver.options_mip_->time_limit - mipsolver.timer_.read(),
                 0.1));
    // A better point is not worth much of the time of the search
    solver.setOptionValue(
        "simplex_iteration_limit",
        static_cast<HighsInt>(
            std::min(int64_t{kHighsIInf}, 1000 + total_lp_iterations / 20)));
  } else {
    HighsLp fixed_lp = lp;
    fixed_lp.integrality_.clear();
    fixed_lp.col_lower_ = col_lower;
    fixed_lp.col_upper_ = col_upper;
    total_repair_lp_iterations +=
        solveLpOfModel(std::move(fixed_lp), solver, feastol);
    const bool meets_rows =
        solver.getInfo().primal_solution_status == kSolutionStatusFeasible &&
        acceptIfFeasible(solver.getSolution().col_value);
    // HiGHS refuses the LP, and has no columns then, if a column is fixed at a
    // value that counts as infinite
    if ((meets_rows && solver.getModelStatus() == HighsModelStatus::kOptimal) ||
        solver.getModelStatus() == HighsModelStatus::kTimeLimit ||
        solver.getNumCol() != lp.num_col_) {
      total_repair_lp_feasible += repaired;
      return repaired;
    }
    if (!feasible && refutedByRayOf(solver, solution.col_value)) return false;
  }

  // Simplex can stop short of the optimum, or of a feasible point, for two
  // reasons. If the terms of a row are large, it can't tell a small violation
  // from a rounding error, and may call the point optimal that is to be
  // repaired. And it refuses a pivot that is small compared with the largest
  // entry of its row, where it counts the columns that are fixed.
  // So the columns of the second LP are the moves of the other columns from
  // col_value, and its sides are what col_value leaves of the sides, computed
  // in extended precision
  std::vector<HighsInt> free_cols;
  std::vector<bool> can_move(lp.num_row_);
  HighsLp moves_lp;
  HighsBasis basis = solver.getBasis();
  moves_lp.sense_ = lp.sense_;
  moves_lp.num_row_ = lp.num_row_;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (col_lower[i] >= col_upper[i]) {
      col_value[i] = col_lower[i];
      continue;
    }
    if (basis.valid) basis.col_status[free_cols.size()] = basis.col_status[i];
    free_cols.push_back(i);
    moves_lp.col_cost_.push_back(lp.col_cost_[i]);
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      can_move[lp.a_matrix_.index_[el]] = true;
      moves_lp.a_matrix_.index_.push_back(lp.a_matrix_.index_[el]);
      moves_lp.a_matrix_.value_.push_back(lp.a_matrix_.value_[el]);
    }
    moves_lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(moves_lp.a_matrix_.index_.size()));
  }
  moves_lp.num_col_ = static_cast<HighsInt>(free_cols.size());
  moves_lp.setMatrixDimensions();

  // Sets the bounds and the sides, with the rows widened by slack and by the
  // room for their rounding errors. Unless use_room is set, only rows that no
  // move can change have that room
  auto setBounds = [&](const double slack, const bool use_room) {
    auto subtract = [](const double bound, const HighsCDouble& value) {
      return std::fabs(bound) == kHighsInf ? bound : double(bound - value);
    };
    moves_lp.col_lower_.clear();
    moves_lp.col_upper_.clear();
    for (const HighsInt i : free_cols) {
      moves_lp.col_lower_.push_back(subtract(col_lower[i], col_value[i]));
      moves_lp.col_upper_.push_back(subtract(col_upper[i], col_value[i]));
    }
    std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el)
        activity[lp.a_matrix_.index_[el]] +=
            HighsCDouble(lp.a_matrix_.value_[el]) * col_value[i];
    // If the rows leave no freedom, as in a chain of equations, then the
    // rounding errors of the matrix values and sides can leave no point at all,
    // though the model has one. So give each row the room that it has for its
    // rounding error, but for the part that rounding the new values can take
    const std::vector<double> room = rowRoundingErrors(lp, col_value);
    std::vector<double> free_value(lp.num_col_, 0.0);
    for (const HighsInt i : free_cols) free_value[i] = col_value[i];
    const std::vector<double> free_room = rowRoundingErrors(lp, free_value);
    moves_lp.row_lower_.clear();
    moves_lp.row_upper_.clear();
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      const double width = use_room || !can_move[i]
                               ? slack + room[i] - 0.5 * free_room[i]
                               : slack;
      moves_lp.row_lower_.push_back(
          subtract(lp.row_lower_[i], activity[i] + width));
      moves_lp.row_upper_.push_back(
          subtract(lp.row_upper_[i], activity[i] - width));
    }
  };
  auto solveMoves = [&]() {
    solver.optimizeLp();
    total_repair_lp_iterations +=
        std::max(HighsInt{0}, solver.getInfo().simplex_iteration_count);
    if (solver.getModelStatus() == HighsModelStatus::kInfeasible ||
        !solver.getSolution().value_valid)
      return;
    const std::vector<double>& move = solver.getSolution().col_value;
    std::vector<double> value = col_value;
    for (size_t k = 0; k != free_cols.size(); ++k) {
      const HighsInt i = free_cols[k];
      value[i] =
          std::min(std::max(value[i] + move[k], col_lower[i]), col_upper[i]);
    }
    acceptIfFeasible(value);
    // The next LP starts from a feasible point. Another one can be far away
    if (solver.getInfo().primal_solution_status == kSolutionStatusFeasible)
      col_value = std::move(value);
  };

  // Simplex can use the tolerance to reach points that are much better than the
  // optimum, for example if rows are nearly parallel. So first look for a point
  // with a strict tolerance. Only if there is none, make the tolerance a part
  // of the sides
  solver.setOptionValue("presolve", kHighsOffString);
  solver.setOptionValue("primal_feasibility_tolerance",
                        std::max(1e-3 * tolerance, kMinimumKktTolerance));
  solver.setOptionValue("dual_feasibility_tolerance", kMinimumKktTolerance);
  solver.setOptionValue("dual_simplex_pivot_growth_tolerance", 1e-12);
  // The first LP can have turned scaling off, and used primal simplex
  solver.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyChoose);
  solver.setOptionValue("simplex_strategy", kSimplexStrategyDual);
  // A point that needs the room of the rows is repaired without it
  setBounds(0, !polish && point_miss <= tolerance);
  if (free_cols.empty()) {
    acceptIfFeasible(col_value);
    // These sides have the terms of col_value already, and a point is wanted
    // here, not a relaxation
  } else if (passLp(moves_lp, solver, false)) {
    if (basis.valid) {
      // The columns that are left out can be basic
      basis.col_status.resize(free_cols.size());
      basis.alien = true;
      solver.setBasis(basis);
    }
    solveMoves();
    HighsInt num_unsolved = 0;
    const HighsInt num_try = feasible ? 0 : 3;
    for (HighsInt i = 0; i != num_try && !repaired; ++i) {
      if (solver.getModelStatus() == HighsModelStatus::kInfeasible) {
        if (i > 0) break;
      } else if (solver.getInfo().primal_solution_status !=
                 kSolutionStatusFeasible) {
        // Dual simplex gives up if the costs or bounds lead to very large
        // values, where primal simplex can still succeed. Whether scaling helps
        // differs from LP to LP
        if (++num_unsolved > 2) break;
        solver.clearSolver();
        solver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
        solver.setOptionValue("simplex_scale_strategy",
                              num_unsolved == 1 ? kSimplexScaleStrategyOff
                                                : kSimplexScaleStrategyChoose);
      }
      // Otherwise the point was refused because of the rounding errors of large
      // moves. Solving again from there corrects them
      setBounds(0.99 * tolerance, true);
      solver.changeColsBounds(0, moves_lp.num_col_ - 1,
                              moves_lp.col_lower_.data(),
                              moves_lp.col_upper_.data());
      solver.changeRowsBounds(0, moves_lp.num_row_ - 1,
                              moves_lp.row_lower_.data(),
                              moves_lp.row_upper_.data());
      solveMoves();
    }
  }
  total_repair_lp_feasible += repaired;
  return repaired;
}

HighsLp HighsMipSolverData::moveLp(const std::vector<double>& solution) const {
  // This LP is about the change of the solution, not about its values: they are
  // too large for a double to tell a miss from a rounding error
  const HighsLp& lp = *mipsolver.orig_model_;
  HighsLp move_lp = lp;
  move_lp.integrality_.clear();
  move_lp.offset_ = 0;
  std::vector<HighsCDouble> lower(lp.row_lower_.begin(), lp.row_lower_.end());
  std::vector<HighsCDouble> upper(lp.row_upper_.begin(), lp.row_upper_.end());
  if (knowsRemainders())
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      if (lp.row_lower_[i] != -kHighsInf) lower[i] += rowLowerRemainder[i];
      if (lp.row_upper_[i] != kHighsInf) upper[i] += rowUpperRemainder[i];
    }
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (lp.integrality_[i] == HighsVarType::kInteger) {
      move_lp.col_lower_[i] = move_lp.col_upper_[i] =
          std::round(solution[i]) - solution[i];
    } else {
      move_lp.col_lower_[i] = std::min(lp.col_lower_[i] - solution[i], 0.0);
      move_lp.col_upper_[i] = std::max(lp.col_upper_[i] - solution[i], 0.0);
    }
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      const HighsInt row = lp.a_matrix_.index_[el];
      HighsCDouble term = HighsCDouble(lp.a_matrix_.value_[el]) * solution[i];
      if (knowsRemainders()) term += valueRemainder[el] * solution[i];
      if (lp.row_lower_[row] != -kHighsInf) lower[row] -= term;
      if (lp.row_upper_[row] != kHighsInf) upper[row] -= term;
    }
  }
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    move_lp.row_lower_[i] = static_cast<double>(lower[i]);
    move_lp.row_upper_[i] = static_cast<double>(upper[i]);
  }
  return move_lp;
}

bool HighsMipSolverData::integersRefuted(
    const std::vector<double>& solution,
    const std::vector<HighsInt>* rows) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  HighsLp move_lp = moveLp(solution);
  if (rows) {
    std::vector<double> lower(lp.num_row_, -kHighsInf);
    std::vector<double> upper(lp.num_row_, kHighsInf);
    for (const HighsInt i : *rows) {
      lower[i] = move_lp.row_lower_[i];
      upper[i] = move_lp.row_upper_[i];
    }
    move_lp.row_lower_ = std::move(lower);
    move_lp.row_upper_ = std::move(upper);
  }
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  auto rounding = [](const double value) {
    const double size = std::fabs(value);
    return size < kHighsInf ? kHighsMacheps * size : 0.0;
  };
  // Another solution with these integers can have much larger values in the
  // continuous columns. So the errors of their coefficients count at the
  // largest size that the bounds allow. That can be infinite
  std::vector<double> largest(lp.num_col_);
  std::vector<double> move(lp.num_col_, 0.0);
  std::vector<double> col_room(lp.num_col_, 0.0);
  bool all_integers = true;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (lp.integrality_[i] == HighsVarType::kInteger) {
      largest[i] = std::fabs(std::round(solution[i]));
      move[i] = move_lp.col_lower_[i];
      continue;
    }
    all_integers = false;
    largest[i] =
        std::max(std::fabs(lp.col_lower_[i]), std::fabs(lp.col_upper_[i])) +
        tolerance;
    col_room[i] = tolerance + rounding(solution[i]) +
                  rounding(lp.col_lower_[i]) + rounding(lp.col_upper_[i]);
  }
  std::vector<double> row_room = unknownReadingErrors(largest);
  // The LP has the doubles as coefficients of the other changes
  if (knowsRemainders())
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      if (lp.integrality_[i] != HighsVarType::kInteger)
        for (HighsInt el = lp.a_matrix_.start_[i];
             el != lp.a_matrix_.start_[i + 1]; ++el)
          if (valueRemainder[el] != 0.0)
            row_room[lp.a_matrix_.index_[el]] +=
                std::fabs(valueRemainder[el]) *
                (largest[i] + std::fabs(solution[i]));
  std::vector<HighsBool> of_integers(lp.num_row_, true);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (lp.integrality_[i] != HighsVarType::kInteger)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el)
        of_integers[lp.a_matrix_.index_[el]] = false;

  // The moves of the integers are fixed, so they settle a row that has no other
  // columns. The LP solver can take a miss just above the tolerance for
  // feasible
  std::vector<double> change;
  calculateRowValuesQuad(move_lp, move, change);
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    if (of_integers[i] &&
        !mipRowFeasible(move_lp.row_lower_[i] - row_room[i], change[i],
                        move_lp.row_upper_[i] + row_room[i], tolerance))
      return true;
    row_room[i] += tolerance + rounding(move_lp.row_lower_[i]) +
                   rounding(move_lp.row_upper_[i]);
  }
  if (all_integers) return false;

  // The changes are small, so the bounds that the rows imply for them are much
  // more accurate than those for the values. If the rows miss by little more
  // than the tolerance, then the LP solver often has no result
  HighsLp room_lp = move_lp;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    room_lp.row_lower_[i] -= row_room[i];
    room_lp.row_upper_[i] += row_room[i];
  }
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    room_lp.col_lower_[i] -= col_room[i];
    room_lp.col_upper_[i] += col_room[i];
  }
  if (propagationProvesInfeasible(room_lp, 0.0)) return true;

  // The status of the LP solver proves nothing. Its ray does, if it still
  // excludes every solution after paying for all errors
  Highs solver;
  solveLpOfModel(move_lp, solver, tolerance);
  if (solver.getModelStatus() != HighsModelStatus::kInfeasible) return false;
  bool has_ray = false;
  std::vector<double> ray(lp.num_row_);
  if (solver.getDualRay(has_ray, ray.data()) != HighsStatus::kOk || !has_ray)
    return false;
  // The row room has the errors of the coefficients already
  const std::vector<double> no_size(lp.num_col_, 0.0);
  const HighsLpProofColumns columns{move_lp.col_lower_.data(),
                                    move_lp.col_upper_.data(), col_room.data(),
                                    col_room.data(), no_size.data()};
  std::vector<double> col_lower = move_lp.col_lower_;
  std::vector<double> col_upper = move_lp.col_upper_;
  std::vector<double> row_values;
  std::vector<double> repaired = ray;
  std::vector<double> rest = HighsLpRelaxation::repairMultipliers(
      mipsolver, solver, col_lower, col_upper, 0.0, true, repaired, row_values);
  return provesInfeasible(proveLp<HighsCDouble>(move_lp, ray, nullptr,
                                                row_room.data(), columns),
                          0.0) ||
         provesInfeasible(
             proveLp<HighsCDouble>(move_lp, repaired, nullptr, row_room.data(),
                                   columns, std::move(rest)),
             0.0);
}

static bool refutes(const HighsMipSolverData::IntegerRay& ray,
                    const std::vector<double>& solution) {
  double sum = ray.bound;
  double size = std::fabs(ray.bound);
  for (size_t k = 0; k != ray.index.size(); ++k) {
    const double integer = std::round(solution[ray.index[k]]);
    const double term = ray.value[k] * integer;
    const double error = ray.error[k] * std::fabs(integer);
    sum += term - error;
    size += std::fabs(term) + error;
  }
  const HighsInt num_term = static_cast<HighsInt>(2 * ray.index.size());
  return sum > HighsLpProofSum::reducedCostError(num_term, size);
}

bool HighsMipSolverData::refutedByRay(const std::vector<double>& solution) {
  for (auto ray = integerRays.begin(); ray != integerRays.end(); ++ray) {
    if (!refutes(*ray, solution)) continue;
    std::rotate(integerRays.begin(), ray, ray + 1);
    return true;
  }
  return false;
}

bool HighsMipSolverData::refutedByRayOf(Highs& solver,
                                        const std::vector<double>& solution) {
  const HighsLp& lp = *mipsolver.orig_model_;
  std::vector<double> multiplier(lp.num_row_);
  bool has_ray = false;
  if (solver.getModelStatus() != HighsModelStatus::kInfeasible ||
      solver.getDualRay(has_ray, multiplier.data()) != HighsStatus::kOk ||
      !has_ray)
    return false;

  // The part of the proof that has no integers. The other columns of a point
  // can be much larger than those of the solution. So rounding errors count at
  // the largest size that the bounds allow. If that is infinite in a row that
  // the ray needs, then it says nothing
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  HighsLp rest_lp = lp;
  std::vector<double> largest(lp.num_col_, 0.0);
  std::vector<double> col_room(lp.num_col_, 0.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (lp.integrality_[i] == HighsVarType::kInteger) {
      rest_lp.col_lower_[i] = rest_lp.col_upper_[i] = 0.0;
      continue;
    }
    col_room[i] = tolerance;
    largest[i] =
        std::max(std::fabs(lp.col_lower_[i]), std::fabs(lp.col_upper_[i])) +
        tolerance;
  }
  // The checks of a solution take the doubles of the model or the numbers of
  // its file. So what the reader rounded away is an error too
  auto valueError = [&](const HighsInt el) {
    return kRowRoundingError * std::fabs(lp.a_matrix_.value_[el]) +
           (knowsRemainders() ? std::fabs(valueRemainder[el]) : 0.0);
  };
  std::vector<double> row_room = unknownReadingErrors(largest);
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    row_room[i] += tolerance;
    if (knowsRemainders())
      row_room[i] +=
          std::fabs(rowLowerRemainder[i]) + std::fabs(rowUpperRemainder[i]);
    // As in mipRowFeasible()
    for (const double side : {lp.row_lower_[i], lp.row_upper_[i]})
      row_room[i] +=
          std::min(1e-13 * std::max(1.0, std::fabs(side)), tolerance);
  }
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el)
      if (valueError(el) != 0.0)
        row_room[lp.a_matrix_.index_[el]] += valueError(el) * largest[i];
  const std::vector<double> no_size(lp.num_col_, 0.0);
  const HighsLpProofColumns columns{rest_lp.col_lower_.data(),
                                    rest_lp.col_upper_.data(), col_room.data(),
                                    col_room.data(), no_size.data()};
  std::vector<double> value(lp.num_col_);
  const HighsLpProof proof =
      proveLp<double>(rest_lp, multiplier, nullptr, row_room.data(), columns,
                      {}, {}, {}, value.data());

  // The reading errors of the integer columns are less than their rounding
  // errors
  IntegerRay ray;
  ray.bound = proof.bound - proof.charge;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    if (lp.integrality_[i] != HighsVarType::kInteger) continue;
    double size = 0.0;
    double error = 0.0;
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      const double weight = std::fabs(multiplier[lp.a_matrix_.index_[el]]);
      size += weight * std::fabs(lp.a_matrix_.value_[el]);
      error += weight * 2 * valueError(el);
    }
    if (error == 0.0) continue;
    ray.index.push_back(i);
    ray.value.push_back(value[i]);
    ray.error.push_back(error + HighsLpProofSum::reducedCostError(
                                    lp.a_matrix_.start_[i + 1] -
                                        lp.a_matrix_.start_[i],
                                    size));
  }
  if (!refutes(ray, solution)) return false;
  if (static_cast<HighsInt>(integerRays.size()) ==
      mipsolver.options_mip_->mip_pool_soft_limit)
    integerRays.pop_back();
  integerRays.insert(integerRays.begin(), std::move(ray));
  return true;
}

bool HighsMipSolverData::proofsCountReadingErrors() const {
  const HighsLp& lp = *mipsolver.orig_model_;
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  std::vector<HighsInt> row_length(lp.num_row_);
  for (HighsInt el = 0; el != matrix.start_[lp.num_col_]; ++el)
    if (matrix.value_[el] != 0.0) ++row_length[matrix.index_[el]];
  std::vector<double> size(lp.num_col_, 0.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    bool has_lower = lp.col_lower_[i] != -kHighsInf;
    bool has_upper = lp.col_upper_[i] != kHighsInf;
    // A row that has no other columns is a bound too
    for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el) {
      const HighsInt row = matrix.index_[el];
      const double value = matrix.value_[el];
      if (row_length[row] != 1 || value == 0.0) continue;
      const bool row_has_lower = lp.row_lower_[row] != -kHighsInf;
      const bool row_has_upper = lp.row_upper_[row] != kHighsInf;
      has_lower = has_lower || (value > 0 ? row_has_lower : row_has_upper);
      has_upper = has_upper || (value > 0 ? row_has_upper : row_has_lower);
    }
    if (!has_lower || !has_upper) size[i] = kHighsInf;
  }
  if (knowsRemainders()) {
    // Only a coefficient that was rounded has an error
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      if (size[i] == kHighsInf)
        for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el)
          if (valueRemainder[el] != 0.0) return false;
    return true;
  }
  const std::vector<double> errors = rowReadingErrors(lp, size);
  return std::all_of(errors.begin(), errors.end(),
                     [](const double error) { return error < kHighsInf; });
}

void HighsMipSolverData::takeReadingRemainders() {
  rowLowerRemainder.clear();
  rowUpperRemainder.clear();
  valueRemainder.clear();
  unlimitedRemainder.clear();
  costRemainder.clear();
  fileSums.clear();
  const HighsLp& lp = *mipsolver.orig_model_;
  if (lp.reading_remainders_.empty() && !lp.has_reading_remainders_) return;
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  std::vector<double> lower(lp.num_row_, 0.0);
  std::vector<double> upper(lp.num_row_, 0.0);
  std::vector<double> value(matrix.numNz(), 0.0);
  std::vector<double> cost(lp.num_col_, 0.0);
  bool knows_costs = true;
  // The place of the entries of a column by their rows
  std::vector<HighsInt> place(lp.num_row_, -1);
  HighsInt last_col = -1;
  auto forgetPlaces = [&]() {
    if (last_col != -1)
      for (HighsInt el = matrix.start_[last_col];
           el != matrix.start_[last_col + 1]; ++el)
        place[matrix.index_[el]] = -1;
  };
  for (const HighsLp::ReadingRemainder& entry : lp.reading_remainders_) {
    if (entry.row >= lp.num_row_ || entry.col >= lp.num_col_) return;
    if (entry.row == HighsLp::kObjectiveRow) {
      // The user can have scaled the costs, and the rows are as they were
      knows_costs = knows_costs && lp.col_cost_[entry.col] == entry.value;
      cost[entry.col] = entry.remainder;
      continue;
    }
    if (entry.col == HighsLp::kLowerSide) {
      if (lp.row_lower_[entry.row] != entry.value) return;
      lower[entry.row] = entry.remainder;
    } else if (entry.col == HighsLp::kUpperSide) {
      if (lp.row_upper_[entry.row] != entry.value) return;
      upper[entry.row] = entry.remainder;
    } else {
      if (entry.col != last_col) {
        forgetPlaces();
        last_col = entry.col;
        for (HighsInt el = matrix.start_[last_col];
             el != matrix.start_[last_col + 1]; ++el)
          place[matrix.index_[el]] = el;
      }
      const HighsInt el = place[entry.row];
      if (el == -1 || matrix.value_[el] != entry.value) return;
      value[el] = entry.remainder;
    }
  }
  rowLowerRemainder = std::move(lower);
  rowUpperRemainder = std::move(upper);
  valueRemainder = std::move(value);
  // If the proofs of the search don't count the reading errors, they can close
  // the node of a solution that meets the numbers of the file. So a check that
  // lets in solutions that miss the doubles needs a search that keeps them
  const bool proofs_count = proofsCountReadingErrors();
  if (!proofs_count && knows_costs) {
    unlimitedRemainder = valueRemainder;
    costRemainder = std::move(cost);
    setupFileSums();
  }
  if (!proofs_count || !lp.has_reading_remainders_) {
    rowLowerRemainder.clear();
    rowUpperRemainder.clear();
    valueRemainder.clear();
  }
}

// How many digits a double has after the decimal point: as many as binary ones
static double numDecimals(const double value) {
  if (value == 0.0) return 0.0;
  int exponent;
  const double mantissa = std::ldexp(std::frexp(value, &exponent), 53);
  int zeros = 0;
  for (uint64_t digits = static_cast<uint64_t>(std::fabs(mantissa));
       digits % 2 == 0; digits /= 2)
    ++zeros;
  return std::max(53 - exponent - zeros, 0);
}

void HighsMipSolverData::setupFileSums() {
  const HighsLp& lp = *mipsolver.orig_model_;
  // Powers of ten are doubles up to this one, and nobody knows what was rounded
  // away from a bound
  if (lp.reading_decimals_ > 22 || lp.has_rounded_bounds_) return;
  fileUnits = std::pow(10.0, lp.reading_decimals_);
  std::vector<std::vector<std::pair<HighsInt, double>>> terms(lp.num_row_);
  std::vector<bool> usable(lp.num_row_, true);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      if (lp.a_matrix_.value_[el] == 0.0) continue;
      const HighsInt row = lp.a_matrix_.index_[el];
      const double units = std::round(static_cast<double>(
          (HighsCDouble(lp.a_matrix_.value_[el]) + unlimitedRemainder[el]) *
          fileUnits));
      // Below 2^53 the rounded number is the one in the file. But the reader
      // counts only the decimals of the numbers that it has rounded. One that
      // is a double, or that no reader has seen, can have more of them, and
      // then it is no whole number of units
      if (lp.integrality_[i] != HighsVarType::kInteger ||
          std::fabs(units) >= 9007199254740992.0 ||
          (unlimitedRemainder[el] == 0.0 &&
           numDecimals(lp.a_matrix_.value_[el]) > lp.reading_decimals_))
        usable[row] = false;
      terms[row].emplace_back(i, units);
    }

  std::vector<HighsCDouble> lower(lp.row_lower_.begin(), lp.row_lower_.end());
  std::vector<HighsCDouble> upper(lp.row_upper_.begin(), lp.row_upper_.end());
  for (const HighsLp::ReadingRemainder& entry : lp.reading_remainders_) {
    if (entry.col == HighsLp::kLowerSide) lower[entry.row] += entry.remainder;
    if (entry.col == HighsLp::kUpperSide) upper[entry.row] += entry.remainder;
  }
  // The two sides of a sum can be two rows of the file
  std::map<std::vector<std::pair<HighsInt, double>>,
           std::pair<HighsCDouble, HighsCDouble>>
      sums;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    if (!usable[i]) continue;
    auto sum = sums.emplace(std::move(terms[i]),
                            std::make_pair(HighsCDouble(-kHighsInf),
                                           HighsCDouble(kHighsInf)));
    std::pair<HighsCDouble, HighsCDouble>& sides = sum.first->second;
    if (lp.row_lower_[i] != -kHighsInf && lower[i] > sides.first)
      sides.first = lower[i];
    if (lp.row_upper_[i] != kHighsInf && upper[i] < sides.second)
      sides.second = upper[i];
  }
  for (const auto& sum : sums) {
    const std::pair<HighsCDouble, HighsCDouble>& sides = sum.second;
    if (static_cast<double>(sides.first) == -kHighsInf ||
        static_cast<double>(sides.second) == kHighsInf)
      continue;
    int64_t divisor = 0;
    FileSum file_sum;
    for (const std::pair<HighsInt, double>& term : sum.first) {
      if (lp.col_lower_[term.first] != -kHighsInf &&
          lp.col_upper_[term.first] != kHighsInf)
        file_sum.bounded.push_back(term);
      else
        divisor = HighsIntegers::gcd(
            divisor, static_cast<int64_t>(std::fabs(term.second)));
    }
    if (divisor == 0) continue;
    file_sum.divisor = static_cast<double>(divisor);
    file_sum.lower = sides.first * fileUnits;
    file_sum.upper = sides.second * fileUnits;
    fileSums.push_back(std::move(file_sum));
  }
}

bool HighsMipSolverData::meetsFile(const std::vector<double>& solution,
                                   const bool is_direction) const {
  if (unlimitedRemainder.empty()) return false;
  const HighsLp& lp = *mipsolver.orig_model_;
  // A direction must not change what has a limit
  auto limit = [&](const double value) {
    return is_direction && std::fabs(value) != kHighsInf ? 0.0 : value;
  };
  // Any point of the file will do, so all values are rounded to whole numbers,
  // also those of continuous columns. If no number has more than n digits after
  // the decimal point, then a row misses its side by a multiple of 10^-n. So the
  // miss is zero if it is less than that, and extended precision can prove it
  const double file_decimals = lp.reading_decimals_;
  auto unit = [](const double decimals) { return std::pow(10.0, -decimals); };
  if (unit(file_decimals) == 0.0) return false;

  std::vector<double> lower_remainder(lp.num_row_, 0.0);
  std::vector<double> upper_remainder(lp.num_row_, 0.0);
  for (const HighsLp::ReadingRemainder& entry : lp.reading_remainders_) {
    if (is_direction) break;
    if (entry.col == HighsLp::kLowerSide)
      lower_remainder[entry.row] = entry.remainder;
    else if (entry.col == HighsLp::kUpperSide)
      upper_remainder[entry.row] = entry.remainder;
  }

  std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
  std::vector<double> size(lp.num_row_, 0.0);
  std::vector<double> num(lp.num_row_, 0.0);
  std::vector<double> row_decimals(lp.num_row_, file_decimals);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const HighsVarType type = lp.integrality_[i];
    const double value = std::round(solution[i]);
    const bool is_off = value == 0.0 && (type == HighsVarType::kSemiInteger ||
                                         type == HighsVarType::kSemiContinuous);
    if (!is_off) {
      if (value < limit(lp.col_lower_[i]) || value > limit(lp.col_upper_[i]))
        return false;
      if (!is_direction && lp.has_rounded_bounds_ && value != 0.0 &&
          (value == lp.col_lower_[i] || value == lp.col_upper_[i]))
        return false;
    }
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      const HighsInt row = lp.a_matrix_.index_[el];
      const double coefficient = lp.a_matrix_.value_[el];
      if (coefficient == 0.0) continue;
      activity[row] += HighsCDouble::product(coefficient, value);
      activity[row] += HighsCDouble::product(unlimitedRemainder[el], value);
      size[row] += std::fabs(coefficient * value);
      ++num[row];
      if (unlimitedRemainder[el] == 0.0)
        row_decimals[row] =
            std::max(row_decimals[row], numDecimals(coefficient));
    }
  }
  // Whether value - side >= 0 for a sign of 1, and <= 0 for a sign of -1
  auto keeps = [&](const HighsInt row, const double side,
                   const double remainder, const double sign) {
    if (std::fabs(side) == kHighsInf) return true;
    const double miss =
        sign * static_cast<double>(side - activity[row] + remainder);
    // The remainders are doubles, and so rounded as well: that is in here
    const double error =
        kFilePrecision * (num[row] + 2.0) * (size[row] + std::fabs(side));
    if (miss + error < 0.0) return true;
    double decimals = row_decimals[row];
    if (remainder == 0.0) decimals = std::max(decimals, numDecimals(side));
    // Half of it, for the rounding of these numbers
    return std::fabs(miss) + error < 0.5 * unit(decimals);
  };
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    if (!keeps(i, limit(lp.row_lower_[i]), lower_remainder[i], 1.0) ||
        !keeps(i, limit(lp.row_upper_[i]), upper_remainder[i], -1.0))
      return false;
  return true;
}

bool HighsMipSolverData::isWholeRay(const std::vector<double>& lp_value) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  const double sense = static_cast<HighsInt>(lp.sense_);
  std::vector<double> last(lp.num_col_, 0.0);
  std::vector<double> direction(lp.num_col_);
  // Values below the least one are left out
  auto isRayAt = [&](const double scale, const double least) {
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      direction[i] = std::fabs(lp_value[i]) < least
                         ? 0.0
                         : std::round(scale * lp_value[i]);
    if (direction == last) return false;
    last = direction;
    HighsCDouble gain = 0.0;
    double size = 0.0;
    double num = 2.0;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (direction[i] == 0.0) continue;
      gain -= HighsCDouble::product(lp.col_cost_[i], direction[i]) * sense;
      gain -= HighsCDouble::product(costRemainder[i], direction[i]) * sense;
      size += std::fabs(lp.col_cost_[i] * direction[i]);
      ++num;
    }
    return static_cast<double>(gain) > kFilePrecision * num * size &&
           meetsFile(direction, true);
  };
  // A small scale also rounds away what the LP can't tell from zero
  for (double scale = 1.0; scale <= 10.0; ++scale)
    if (isRayAt(scale, 0.0)) return true;
  // The common denominator of the values can be larger. A column with small
  // coefficients alone can have any small value, so also try without those
  for (const double least : {feastol, 1e-2}) {
    double scale = 1.0;
    for (HighsInt i = 0; i != lp.num_col_ && scale < 1e9; ++i) {
      const double value = std::fabs(lp_value[i]);
      if (value < least) continue;
      const double scaled = scale * value;
      scale *= static_cast<double>(HighsIntegers::denominator(
          scaled - std::floor(scaled), feastol, 1000000));
    }
    if (scale < 1e9 && isRayAt(scale, least)) return true;
  }
  return false;
}

bool HighsMipSolverData::fileHasRay() const {
  if (unlimitedRemainder.empty()) return false;
  const HighsLp& lp = *mipsolver.orig_model_;
  std::vector<HighsBool> held(lp.num_col_, false);
  std::vector<double> moves;
  if (fileHasRay(held, moves)) return true;
  if (moves.empty()) return false;
  // The LP solver drops small values. If those alone forbid a direction that
  // pays more than the ray, then the LP returns that one however often it is
  // refined. So look once more for a ray, one that moves no column with such a
  // value. A ray that needs such a column is still missed
  bool moved = false;
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el)
      if (lp.a_matrix_.value_[el] != 0.0 &&
          std::fabs(lp.a_matrix_.value_[el]) <=
              mipsolver.options_mip_->small_matrix_value) {
        held[i] = true;
        moved = moved || moves[i] != 0.0;
      }
  return moved && fileHasRay(held, moves);
}

bool HighsMipSolverData::fileHasRay(const std::vector<HighsBool>& held,
                                    std::vector<double>& moves) const {
  moves.clear();
  const HighsLp& lp = *mipsolver.orig_model_;
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  auto coefficient = [&](const HighsInt el) {
    return HighsCDouble(matrix.value_[el]) + unlimitedRemainder[el];
  };

  // The LP of the directions that keep each bound and side. A row that can get
  // slack has a column for that, because the slack has a price below. A
  // coefficient of the file is so close to its double that this LP doesn't tell
  // them apart
  const HighsInt sense = static_cast<HighsInt>(lp.sense_);
  HighsLp ray_lp;
  ray_lp.num_row_ = lp.num_row_;
  ray_lp.row_lower_.assign(lp.num_row_, 0.0);
  ray_lp.row_upper_.assign(lp.num_row_, 0.0);
  ray_lp.a_matrix_ = matrix;
  auto addBounds = [&](const bool down, const bool up, const double limit) {
    ray_lp.col_lower_.push_back(down ? -limit : 0.0);
    ray_lp.col_upper_.push_back(up ? limit : 0.0);
  };
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const bool can_move =
        !held[i] && (lp.integrality_[i] == HighsVarType::kContinuous ||
                     lp.integrality_[i] == HighsVarType::kInteger);
    addBounds(can_move && lp.col_lower_[i] == -kHighsInf,
              can_move && lp.col_upper_[i] == kHighsInf, 1.0);
  }
  std::vector<HighsInt> slack_rows;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    const bool down = lp.row_lower_[i] == -kHighsInf;
    const bool up = lp.row_upper_[i] == kHighsInf;
    if (!down && !up) continue;
    addBounds(down, up, kHighsInf);
    slack_rows.push_back(i);
    ray_lp.a_matrix_.index_.push_back(i);
    ray_lp.a_matrix_.value_.push_back(-1.0);
    ray_lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(ray_lp.a_matrix_.index_.size()));
  }
  ray_lp.num_col_ = static_cast<HighsInt>(ray_lp.col_lower_.size());
  ray_lp.a_matrix_.num_col_ = ray_lp.num_col_;
  // The columns that can move can all have small coefficients in a row, and
  // then any direction meets it within the tolerance. So scale each row by the
  // largest of them
  std::vector<double> row_scale(lp.num_row_, 0.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (ray_lp.col_lower_[i] != ray_lp.col_upper_[i])
      for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el)
        row_scale[matrix.index_[el]] = std::max(row_scale[matrix.index_[el]],
                                                std::fabs(matrix.value_[el]));
  for (double& scale : row_scale)
    scale = scale == 0.0 ? 1.0 : std::exp2(-std::floor(std::log2(scale)));
  for (size_t el = 0; el != ray_lp.a_matrix_.index_.size(); ++el)
    ray_lp.a_matrix_.value_[el] *= row_scale[ray_lp.a_matrix_.index_[el]];

  // Refine the duals with the numbers of the file: what they leave of the costs
  // is the objective of the next solve, scaled up. Along a direction that keeps
  // the rows it is worth the same as the costs. Stop once the duals show up to
  // rounding that no direction is better than none.
  // A direction can also miss a side of the file by less than the LP can tell.
  // So once the duals get no better, refine the direction in the same way: what
  // it leaves of the bounds and sides, scaled up, are those of the next solve
  Highs solver;
  std::vector<HighsCDouble> dual(lp.num_row_, 0.0);
  std::vector<HighsCDouble> direction(ray_lp.num_col_, 0.0);
  double last_violation = kHighsInf;
  double last_miss = kHighsInf;
  bool refines_direction = false;
  // The rays of drawn models all showed in the first four rounds. Without one
  // the status of the search stands, also if its time is over
  const HighsInt max_rounds = 10;
  for (HighsInt round = 0; round != max_rounds; ++round) {
    const double time_left =
        mipsolver.options_mip_->time_limit - mipsolver.timer_.read();
    if (time_left <= 0.0) return false;
    std::vector<double> rest(ray_lp.num_col_);
    double violation = 0.0;
    for (HighsInt i = 0; i != ray_lp.num_col_; ++i) {
      if (ray_lp.col_lower_[i] == ray_lp.col_upper_[i]) continue;
      HighsCDouble sum = 0.0;
      double size = 0.0;
      double num_terms = 0.0;
      if (i < lp.num_col_) {
        sum = (HighsCDouble(lp.col_cost_[i]) + costRemainder[i]) *
              static_cast<double>(sense);
        size = std::fabs(lp.col_cost_[i]);
        num_terms = matrix.start_[i + 1] - matrix.start_[i] + 1;
        for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el) {
          const HighsCDouble term = coefficient(el) * dual[matrix.index_[el]];
          sum -= term;
          size += std::fabs(static_cast<double>(term));
        }
      } else {
        sum = dual[slack_rows[i - lp.num_col_]];
      }
      rest[i] = static_cast<double>(sum);
      const double wrong =
          std::max(ray_lp.col_upper_[i] > 0.0 ? -rest[i] : 0.0,
                   ray_lp.col_lower_[i] < 0.0 ? rest[i] : 0.0);
      if (wrong > kFilePrecision * num_terms * size)
        violation = std::max(violation, wrong);
    }
    if (violation == 0.0) {
      moves.clear();
      return false;
    }
    if (!(violation < 0.5 * last_violation)) refines_direction = true;
    // A column that costs more than this could only move below the tolerance
    const double limit = 1.0 / feastol;
    for (double& cost : rest)
      cost = std::max(-limit, std::min(cost / violation, limit));

    double miss = 1.0;
    if (last_violation == kHighsInf) {
      ray_lp.col_cost_ = std::move(rest);
      solveLpOfModel(ray_lp, solver, feastol);
    } else {
      solver.changeColsCost(0, ray_lp.num_col_ - 1, rest.data());
      if (refines_direction) {
        std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
        miss = 0.0;
        for (HighsInt i = 0; i != ray_lp.num_col_; ++i) {
          miss = std::max(
              {miss, static_cast<double>(ray_lp.col_lower_[i] - direction[i]),
               static_cast<double>(direction[i] - ray_lp.col_upper_[i])});
          if (i >= lp.num_col_) {
            activity[slack_rows[i - lp.num_col_]] -= direction[i];
            continue;
          }
          for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el)
            activity[matrix.index_[el]] += coefficient(el) * direction[i];
        }
        for (HighsInt i = 0; i != lp.num_row_; ++i)
          miss = std::max(
              miss, std::fabs(static_cast<double>(activity[i])) * row_scale[i]);
        if (miss == 0.0 || !(miss < 0.5 * last_miss)) return false;
        last_miss = miss;
        // A bound that is further away than the limit can't matter
        auto scaled = [&](const HighsCDouble& value) {
          return std::max(
              -limit, std::min(static_cast<double>(value / miss), limit));
        };
        std::vector<double> lower(ray_lp.num_col_, -kHighsInf);
        std::vector<double> upper(ray_lp.num_col_, kHighsInf);
        for (HighsInt i = 0; i != ray_lp.num_col_; ++i) {
          if (ray_lp.col_lower_[i] != -kHighsInf)
            lower[i] = scaled(ray_lp.col_lower_[i] - direction[i]);
          if (ray_lp.col_upper_[i] != kHighsInf)
            upper[i] = scaled(ray_lp.col_upper_[i] - direction[i]);
        }
        std::vector<double> side(lp.num_row_);
        for (HighsInt i = 0; i != lp.num_row_; ++i)
          side[i] = scaled(-activity[i] * row_scale[i]);
        solver.changeColsBounds(0, ray_lp.num_col_ - 1, lower.data(),
                                upper.data());
        solver.changeRowsBounds(0, lp.num_row_ - 1, side.data(), side.data());
      }
      solver.setOptionValue("time_limit", solver.getRunTime() + time_left);
      solver.optimizeLp();
    }
    if (solver.getModelStatus() != HighsModelStatus::kOptimal ||
        !solver.getBasis().valid || !solver.getSolution().dual_valid)
      return false;
    for (HighsInt i = 0; i != ray_lp.num_col_; ++i) {
      if (!refines_direction) direction[i] = 0.0;
      direction[i] += HighsCDouble(solver.getSolution().col_value[i]) * miss;
    }
    // The row of a slack in the basis has no equation
    HighsBasis basis = solver.getBasis();
    for (size_t k = 0; k != slack_rows.size(); ++k)
      if (basis.col_status[lp.num_col_ + k] == HighsBasisStatus::kBasic)
        basis.row_status[slack_rows[k]] = HighsBasisStatus::kBasic;
    std::vector<double> value(lp.num_col_);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      value[i] = static_cast<double>(direction[i]);
    if (isWholeRay(value) ||
        isRay(lp, unlimitedRemainder, costRemainder, basis, value))
      return true;
    moves.resize(lp.num_col_);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      moves[i] = std::max(moves[i], std::fabs(value[i]));
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      dual[i] += HighsCDouble(solver.getSolution().row_dual[i]) * row_scale[i] *
                 violation;
    last_violation = violation;
  }
  return false;
}

bool HighsMipSolverData::fileLpIsInfeasible(
    const std::vector<double>& col_lower,
    const std::vector<double>& col_upper) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  // Nobody knows what was rounded away from a bound
  if (unlimitedRemainder.empty() || lp.has_rounded_bounds_) return false;
  std::vector<double> lower_remainder(lp.num_row_, 0.0);
  std::vector<double> upper_remainder(lp.num_row_, 0.0);
  for (const HighsLp::ReadingRemainder& entry : lp.reading_remainders_) {
    if (entry.col == HighsLp::kLowerSide)
      lower_remainder[entry.row] = entry.remainder;
    else if (entry.col == HighsLp::kUpperSide)
      upper_remainder[entry.row] = entry.remainder;
  }

  // An LP has no solution if a sum of its rows asks for more than the bounds of
  // the columns allow. The multipliers of such a sum are a ray of this LP. It
  // has a column for each side and for each bound that isn't zero, and a row
  // for each column
  HighsLp proof_lp;
  std::vector<double> value_remainder;
  std::vector<double> cost_remainder;
  std::vector<std::vector<std::pair<HighsInt, HighsInt>>> entries(lp.num_row_);
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el)
      if (lp.a_matrix_.value_[el] != 0.0)
        entries[lp.a_matrix_.index_[el]].emplace_back(i, el);
  std::vector<HighsInt>& start = proof_lp.a_matrix_.start_;
  std::vector<HighsInt>& index = proof_lp.a_matrix_.index_;
  std::vector<double>& value = proof_lp.a_matrix_.value_;
  start.assign(1, 0);
  auto endColumn = [&](const double cost, const double remainder,
                       const double lower, const double upper) {
    proof_lp.col_cost_.push_back(-cost);
    cost_remainder.push_back(-remainder);
    proof_lp.col_lower_.push_back(lower);
    proof_lp.col_upper_.push_back(upper);
    start.push_back(static_cast<HighsInt>(index.size()));
  };
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    const bool has_lower = lp.row_lower_[i] != -kHighsInf;
    const bool has_upper = lp.row_upper_[i] != kHighsInf;
    const bool is_equation = lp.row_lower_[i] == lp.row_upper_[i];
    auto addSide = [&](const double side, const double remainder,
                       const double lower, const double upper) {
      for (const std::pair<HighsInt, HighsInt>& entry : entries[i]) {
        index.push_back(entry.first);
        value.push_back(lp.a_matrix_.value_[entry.second]);
        value_remainder.push_back(unlimitedRemainder[entry.second]);
      }
      endColumn(side, remainder, lower, upper);
    };
    if (has_lower)
      addSide(lp.row_lower_[i], lower_remainder[i],
              is_equation ? -kHighsInf : 0.0, kHighsInf);
    if (has_upper && !is_equation)
      addSide(lp.row_upper_[i], upper_remainder[i], -kHighsInf, 0.0);
  }
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    // A semi-continuous column can be zero too
    const bool is_semi = lp.integrality_[i] == HighsVarType::kSemiContinuous ||
                         lp.integrality_[i] == HighsVarType::kSemiInteger;
    const double lower =
        is_semi ? std::min(col_lower[i], 0.0) : col_lower[i];
    const double upper = col_upper[i];
    proof_lp.row_lower_.push_back(lower == 0.0 ? -kHighsInf : 0.0);
    proof_lp.row_upper_.push_back(upper == 0.0 ? kHighsInf : 0.0);
    auto addBound = [&](const double bound, const double least,
                        const double most) {
      index.push_back(i);
      value.push_back(1.0);
      value_remainder.push_back(0.0);
      endColumn(bound, 0.0, least, most);
    };
    if (lower != -kHighsInf && lower != 0.0) addBound(lower, 0.0, kHighsInf);
    if (upper != kHighsInf && upper != 0.0) addBound(upper, -kHighsInf, 0.0);
  }
  proof_lp.num_row_ = lp.num_col_;
  proof_lp.num_col_ = static_cast<HighsInt>(proof_lp.col_cost_.size());
  proof_lp.integrality_.assign(proof_lp.num_col_, HighsVarType::kContinuous);
  proof_lp.a_matrix_.num_col_ = proof_lp.num_col_;
  proof_lp.a_matrix_.num_row_ = proof_lp.num_row_;
  return pivotsToRay(proof_lp, value_remainder, cost_remainder);
}

bool HighsMipSolverData::pivotsToRay(
    const HighsLp& lp, const std::vector<double>& value_remainder,
    const std::vector<double>& cost_remainder) const {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  const size_t dim = lp.num_row_;
  // The inverse is dense, and must not take more room than the model
  if (dim * dim > matrix.value_.size() + lp.num_col_ + lp.num_row_)
    return false;

  // Primal simplex from the point zero, where it stays: the first step that is
  // longer than zero is the ray. The numbers of the file can differ by less
  // than doubles can tell, so all of it is in extended precision. A row has a
  // slack for what it adds up to, with an index after those of the columns
  const HighsInt num_var = lp.num_col_ + lp.num_row_;
  auto canMove = [&](const HighsInt var, const bool up) {
    if (var < lp.num_col_)
      return up ? lp.col_upper_[var] > 0.0 : lp.col_lower_[var] < 0.0;
    const HighsInt row = var - lp.num_col_;
    return up ? lp.row_upper_[row] > 0.0 : lp.row_lower_[row] < 0.0;
  };
  auto forEachEntry = [&](const HighsInt var,
                          const std::function<void(HighsInt, HighsCDouble)>&
                              apply) {
    if (var >= lp.num_col_) {
      apply(var - lp.num_col_, -1.0);
      return;
    }
    for (HighsInt el = matrix.start_[var]; el != matrix.start_[var + 1]; ++el)
      apply(matrix.index_[el],
            HighsCDouble(matrix.value_[el]) + value_remainder[el]);
  };
  auto cost = [&](const HighsInt var) {
    return var < lp.num_col_
               ? HighsCDouble(lp.col_cost_[var]) + cost_remainder[var]
               : HighsCDouble(0.0);
  };
  // A sum that is no more than its rounding errors is zero
  auto isZero = [&](const HighsCDouble& sum, const double size) {
    return std::fabs(static_cast<double>(sum)) <=
           kFilePrecision * static_cast<double>(dim + 1) * size;
  };
  auto absolute = [](const HighsCDouble& value) {
    return std::fabs(static_cast<double>(value));
  };

  std::vector<HighsInt> basic(dim);
  std::vector<HighsBool> is_basic(num_var, false);
  std::vector<HighsCDouble> inverse(dim * dim, 0.0);
  for (size_t i = 0; i != dim; ++i) {
    basic[i] = lp.num_col_ + static_cast<HighsInt>(i);
    is_basic[basic[i]] = true;
    inverse[i * dim + i] = -1.0;
  }
  // The rule of the smallest index never comes back to a basis, unless rounding
  // makes it
  std::set<std::vector<HighsBool>> seen;
  while (seen.insert(is_basic).second) {
    std::vector<HighsCDouble> dual(dim, 0.0);
    std::vector<double> dual_size(dim, 0.0);
    for (size_t k = 0; k != dim; ++k)
      for (size_t i = 0; i != dim; ++i) {
        const HighsCDouble term = cost(basic[k]) * inverse[k * dim + i];
        dual[i] += term;
        dual_size[i] += absolute(term);
      }
    // A product takes the low part of a number to be small
    for (HighsCDouble& sum : dual) sum.renormalize();
    HighsInt entering = -1;
    bool up = false;
    for (HighsInt var = 0; var != num_var && entering == -1; ++var) {
      if (is_basic[var]) continue;
      HighsCDouble sum = cost(var);
      double size = absolute(sum);
      forEachEntry(var, [&](const HighsInt row, const HighsCDouble& value) {
        sum -= value * dual[row];
        size += absolute(value) * dual_size[row];
      });
      if (isZero(sum, size)) continue;
      up = sum < 0.0;
      if (canMove(var, up)) entering = var;
    }
    if (entering == -1) return false;

    // How the basic variables move with it, and the first that can't
    std::vector<HighsCDouble> change(dim, 0.0);
    std::vector<double> change_size(dim, 0.0);
    forEachEntry(entering, [&](const HighsInt row, const HighsCDouble& value) {
      for (size_t k = 0; k != dim; ++k) {
        const HighsCDouble term = inverse[k * dim + row] * value;
        change[k] -= term;
        change_size[k] += absolute(term);
      }
    });
    size_t leaving = dim;
    for (size_t k = 0; k != dim; ++k) {
      change[k].renormalize();
      if (isZero(change[k], change_size[k])) {
        change[k] = 0.0;
        continue;
      }
      if (!canMove(basic[k], (change[k] > 0.0) == up) &&
          (leaving == dim || basic[k] < basic[leaving]))
        leaving = k;
    }
    if (leaving == dim) {
      HighsBasis basis;
      std::vector<double> value(lp.num_col_, 0.0);
      for (HighsInt i = 0; i != num_var; ++i)
        (i < lp.num_col_ ? basis.col_status : basis.row_status)
            .push_back(is_basic[i] ? HighsBasisStatus::kBasic
                                   : HighsBasisStatus::kNonbasic);
      // Only which of the basic columns move is asked for
      for (size_t k = 0; k != dim; ++k)
        if (basic[k] < lp.num_col_ && change[k] != 0.0) value[basic[k]] = 1.0;
      if (entering < lp.num_col_)
        value[entering] = up ? 1.0 : -1.0;
      else
        return false;
      return isRay(lp, value_remainder, cost_remainder, basis, value);
    }

    is_basic[basic[leaving]] = false;
    is_basic[entering] = true;
    basic[leaving] = entering;
    const HighsCDouble pivot = -change[leaving];
    for (size_t j = 0; j != dim; ++j) inverse[leaving * dim + j] /= pivot;
    for (size_t k = 0; k != dim; ++k)
      if (k != leaving)
        for (size_t j = 0; j != dim; ++j) {
          inverse[k * dim + j] += change[k] * inverse[leaving * dim + j];
          inverse[k * dim + j].renormalize();
        }
  }
  return false;
}

bool HighsMipSolverData::isRay(const HighsLp& lp,
                               const std::vector<double>& value_remainder,
                               const std::vector<double>& cost_remainder,
                               const HighsBasis& basis,
                               const std::vector<double>& lp_value) const {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  const HighsInt sense = static_cast<HighsInt>(lp.sense_);
  auto coefficient = [&](const HighsInt el) {
    return HighsCDouble(matrix.value_[el]) + value_remainder[el];
  };

  // The nonbasic columns of the direction are at 0, 1 or -1, and the nonbasic
  // rows don't change. Those equations give the basic columns
  std::vector<HighsCDouble> direction(lp.num_col_, 0.0);
  std::vector<HighsInt> cols;
  std::vector<HighsInt> basic_cols;
  std::vector<HighsInt> rows;
  std::vector<HighsInt> place(lp.num_row_, -1);
  std::vector<HighsBool> taken(lp.num_col_, false);
  auto takeColumn = [&](const HighsInt i) {
    taken[i] = true;
    cols.push_back(i);
    if (basis.col_status[i] == HighsBasisStatus::kBasic)
      basic_cols.push_back(i);
    else
      direction[i] = std::round(lp_value[i]);
    for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el) {
      const HighsInt row = matrix.index_[el];
      if (basis.row_status[row] == HighsBasisStatus::kBasic ||
          place[row] != -1 || matrix.value_[el] == 0.0)
        continue;
      place[row] = static_cast<HighsInt>(rows.size());
      rows.push_back(row);
    }
  };
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (std::fabs(lp_value[i]) > feastol) takeColumn(i);
  // The columns that don't move are left out, because zero can't be told from a
  // rounding error. But if there are more equations than columns, then the
  // numbers of the file can need the others in these rows as well
  for (bool grows = true; grows && rows.size() != basic_cols.size();) {
    grows = false;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (taken[i] || basis.col_status[i] != HighsBasisStatus::kBasic) continue;
      for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el)
        if (place[matrix.index_[el]] != -1 && matrix.value_[el] != 0.0) {
          takeColumn(i);
          grows = true;
          break;
        }
    }
  }
  // The inverse is dense, and must not take more room than the model
  const size_t dim = basic_cols.size();
  if (rows.size() != dim ||
      dim * dim > matrix.value_.size() + lp.num_col_ + lp.num_row_)
    return false;

  // The approximate inverse of the equations, by Gauss-Jordan elimination. Rows
  // that differ by less than a double can tell need extended precision here. A
  // sum that has cancelled is normalized, because a product takes its low part
  // to be small
  std::vector<HighsCDouble> equations(dim * dim, 0.0);
  std::vector<HighsCDouble> left(equations.size());
  std::vector<HighsCDouble> inverse(dim * dim, 0.0);
  for (size_t k = 0; k != dim; ++k) {
    const HighsInt col = basic_cols[k];
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el)
      if (place[matrix.index_[el]] != -1)
        equations[place[matrix.index_[el]] * dim + k] = coefficient(el);
    inverse[k * dim + k] = 1.0;
  }
  left = equations;
  for (size_t k = 0; k != dim; ++k) {
    size_t pivot = k;
    for (size_t i = k + 1; i != dim; ++i)
      if (abs(left[i * dim + k]) > abs(left[pivot * dim + k]))
        pivot = i;
    const HighsCDouble pivot_value = left[pivot * dim + k];
    if (static_cast<double>(pivot_value) == 0.0) return false;
    for (size_t j = 0; j != dim; ++j) {
      std::swap(left[k * dim + j], left[pivot * dim + j]);
      std::swap(inverse[k * dim + j], inverse[pivot * dim + j]);
      left[k * dim + j] /= pivot_value;
      inverse[k * dim + j] /= pivot_value;
    }
    for (size_t i = 0; i != dim; ++i) {
      const HighsCDouble factor = left[i * dim + k];
      if (i == k || static_cast<double>(factor) == 0.0) continue;
      for (size_t j = 0; j != dim; ++j) {
        left[i * dim + j] -= factor * left[k * dim + j];
        left[i * dim + j].renormalize();
        inverse[i * dim + j] -= factor * inverse[k * dim + j];
        inverse[i * dim + j].renormalize();
      }
    }
  }

  std::vector<HighsCDouble> activity(lp.num_row_);
  std::vector<double> activity_error(lp.num_row_);
  auto computeActivity = [&](const std::vector<double>& error) {
    std::fill(activity.begin(), activity.end(), HighsCDouble(0.0));
    std::fill(activity_error.begin(), activity_error.end(), 0.0);
    const double term_error = kFilePrecision * static_cast<double>(cols.size());
    for (const HighsInt i : cols)
      for (HighsInt el = matrix.start_[i]; el != matrix.start_[i + 1]; ++el) {
        const HighsInt row = matrix.index_[el];
        activity[row] += coefficient(el) * direction[i];
        activity_error[row] +=
            std::fabs(matrix.value_[el]) *
            (term_error * std::fabs(static_cast<double>(direction[i])) +
             error[i]);
      }
    for (HighsCDouble& sum : activity) sum.renormalize();
  };

  // Refine the basic columns until that gives nothing more. The limit below
  // takes the sizes of these terms, so they have to get small, and not only
  // their sum
  std::vector<double> error(lp.num_col_, 0.0);
  double last_size = kHighsInf;
  while (true) {
    computeActivity(error);
    double largest_size = 0.0;
    std::vector<HighsCDouble> changes(dim, 0.0);
    for (size_t i = 0; i != dim; ++i) {
      double size = 0.0;
      for (size_t j = 0; j != dim; ++j) {
        const HighsCDouble term = inverse[i * dim + j] * activity[rows[j]];
        changes[i] -= term;
        size += std::fabs(static_cast<double>(term));
      }
      largest_size = std::max(largest_size, size);
    }
    if (!(largest_size < 0.5 * last_size)) break;
    last_size = largest_size;
    for (size_t i = 0; i != dim; ++i) {
      direction[basic_cols[i]] += changes[i];
      direction[basic_cols[i]].renormalize();
    }
  }

  // How far the refined columns can be from the exact solution x of the
  // equations E x = b. With the approximate inverse R and the residual r, their
  // error e is R r + (I - R E) e. If the norm of I - R E is below one, then E
  // has an inverse, and e has a limit. Twice that pays for the rounding here
  std::vector<double> defect(dim, 0.0);
  std::vector<double> residual(dim, 0.0);
  double norm = 0.0;
  double largest_residual = 0.0;
  for (size_t i = 0; i != dim; ++i) {
    for (size_t j = 0; j != dim; ++j) {
      HighsCDouble sum = i == j ? 1.0 : 0.0;
      double size = 1.0;
      for (size_t k = 0; k != dim; ++k) {
        const HighsCDouble term = equations[k * dim + j] * inverse[i * dim + k];
        sum -= term;
        size += std::fabs(static_cast<double>(term));
      }
      defect[i] += std::fabs(static_cast<double>(sum)) +
                   kFilePrecision * static_cast<double>(dim + 1) * size;
      residual[i] +=
          std::fabs(static_cast<double>(inverse[i * dim + j])) *
          (std::fabs(static_cast<double>(activity[rows[j]])) +
           activity_error[rows[j]]);
    }
    norm = std::max(norm, 2 * defect[i]);
    largest_residual = std::max(largest_residual, 2 * residual[i]);
  }
  if (!(norm < 1.0)) return false;
  for (size_t i = 0; i != dim; ++i)
    error[basic_cols[i]] =
        2 * (residual[i] + defect[i] * largest_residual / (1.0 - norm));

  // The exact direction has to keep the bounds of each column and the sides of
  // each row, and to improve the objective, whatever the errors are
  computeActivity(error);
  auto keeps = [](const double lower, const HighsCDouble& value,
                  const double upper, const double value_error) {
    return (lower == -kHighsInf || value >= 2 * value_error) &&
           (upper == kHighsInf || value <= -2 * value_error);
  };
  HighsCDouble gain = 0.0;
  double gain_error = 0.0;
  for (const HighsInt i : cols) {
    if (!keeps(lp.col_lower_[i], direction[i], lp.col_upper_[i], error[i]))
      return false;
    gain -= (HighsCDouble(lp.col_cost_[i]) + cost_remainder[i]) * direction[i] *
            static_cast<double>(sense);
    gain_error += std::fabs(lp.col_cost_[i]) *
                  (kFilePrecision * static_cast<double>(cols.size()) *
                       std::fabs(static_cast<double>(direction[i])) +
                   error[i]);
  }
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    if (place[i] == -1 && activity_error[i] != 0.0 &&
        !keeps(lp.row_lower_[i], activity[i], lp.row_upper_[i],
               activity_error[i]))
      return false;
  return gain > 2 * gain_error;
}

std::vector<double> HighsMipSolverData::unknownReadingErrors(
    const std::vector<double>& col_value) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  return knowsRemainders() ? std::vector<double>(lp.num_row_, 0.0)
                           : rowReadingErrors(lp, col_value);
}

bool HighsMipSolverData::pointExists(
    const std::vector<double>& solution, const std::vector<double>& move,
    const std::vector<double>& row_room,
    std::vector<HighsInt>* missed_rows) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  // The sum of num products in extended precision is off by at most
  // 2 gamma^2 times the sum of their sizes, with gamma = num * u / (1 - num *
  // u) and the unit roundoff u, and by the rounding of the result (after Ogita,
  // Rump and Oishi, Accurate sum and dot product, 2005; here the errors of the
  // products and of the sums add up one by one). The rest of this test takes
  // less than four more roundings of the result
  auto certain = [&](const HighsCDouble& miss, const double num,
                     const double size, const double room) {
    const double u = 0.5 * kHighsMacheps;
    const double gamma = num * u / (1.0 - num * u);
    const double value = static_cast<double>(miss);
    return value + 4.0 * u * std::fabs(value) + 2.0 * gamma * gamma * size <=
           tolerance + room;
  };
  auto between = [&](const double lower, const HighsCDouble& value,
                     const double upper, const double num, const double size,
                     const double room, const double lower_remainder,
                     const double upper_remainder) {
    return (lower == -kHighsInf ||
            certain(lower - value + lower_remainder, num + 2,
                    size + std::fabs(lower), room)) &&
           (upper == kHighsInf ||
            certain(value - upper - upper_remainder, num + 2,
                    size + std::fabs(upper), room));
  };
  std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
  std::vector<double> size(lp.num_row_, 0.0);
  std::vector<double> num(lp.num_row_, 0.0);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const bool integer = lp.integrality_[i] == HighsVarType::kInteger;
    const double value = integer ? std::round(solution[i]) : solution[i];
    const double change = integer ? 0.0 : move[i];
    const double largest = std::fabs(value) + std::fabs(change);
    if (!between(lp.col_lower_[i], HighsCDouble(value) + change,
                 lp.col_upper_[i], 2, largest, 0.0, 0.0, 0.0))
      return false;
    for (HighsInt el = lp.a_matrix_.start_[i]; el != lp.a_matrix_.start_[i + 1];
         ++el) {
      const HighsInt row = lp.a_matrix_.index_[el];
      const double coefficient = lp.a_matrix_.value_[el];
      activity[row] += HighsCDouble::product(coefficient, value);
      activity[row] += HighsCDouble::product(coefficient, change);
      size[row] += std::fabs(coefficient) * largest;
      num[row] += 2;
      if (knowsRemainders()) {
        activity[row] += HighsCDouble::product(valueRemainder[el], value);
        activity[row] += HighsCDouble::product(valueRemainder[el], change);
        num[row] += 2;
      }
    }
  }
  bool exists = true;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    if (between(lp.row_lower_[i], activity[i], lp.row_upper_[i], num[i],
                size[i], row_room[i],
                knowsRemainders() ? rowLowerRemainder[i] : 0.0,
                knowsRemainders() ? rowUpperRemainder[i] : 0.0))
      continue;
    exists = false;
    if (!missed_rows) break;
    missed_rows->push_back(i);
  }
  return exists;
}

bool HighsMipSolverData::needsRoom(const std::vector<double>& solution,
                                   std::vector<HighsInt>* rows) const {
  const HighsLp& lp = *mipsolver.orig_model_;
  // The doubles of the model don't count if the numbers of its file are known
  if (!knowsRemainders()) {
    std::vector<double> row_value;
    calculateRowValuesQuad(lp, solution, row_value);
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      if (!mipRowFeasible(lp.row_lower_[i], row_value[i], lp.row_upper_[i],
                          mipsolver.options_mip_->mip_feasibility_tolerance)) {
        if (!rows) return true;
        rows->push_back(i);
      }
    if (rows && !rows->empty()) return true;
  }
  // The value of a row is a double, which can't tell a miss from zero if the
  // side is large, and an integer that is off by the tolerance can hide one.
  // But a solution that meets the decimals of the model misses the doubles by
  // their reading errors
  std::vector<double> room = unknownReadingErrors(solution);
  if (!lp.has_rounded_numbers_ || knowsRemainders()) {
    // No reading error is unknown, but a solver that keeps the tolerance
    // in doubles can miss it by their rounding, as mipRowFeasible() allows. In
    // a row where that is as large as the tolerance, it could hide any miss
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      for (const double side : {lp.row_lower_[i], lp.row_upper_[i]})
        if (std::fabs(side) != kHighsInf)
          room[i] = std::max(room[i], std::fabs(side));
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el)
        room[lp.a_matrix_.index_[el]] =
            std::max(room[lp.a_matrix_.index_[el]],
                     std::fabs(lp.a_matrix_.value_[el] * solution[i]));
    for (double& row_room : room) {
      row_room = 1e-13 * std::max(row_room, 1.0);
      if (row_room >= mipsolver.options_mip_->mip_feasibility_tolerance)
        row_room = 0.0;
    }
  }
  return !pointExists(solution, std::vector<double>(lp.num_col_, 0.0), room,
                      rows);
}

double HighsMipSolverData::roomPrice(const std::vector<double>& solution,
                                     std::vector<double>* point) {
  if (!needsRoom(solution)) return 0;
  if (refutedByRay(solution)) return kHighsInf;

  const HighsLp& lp = *mipsolver.orig_model_;
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  double objective = lp.offset_;
  double size = std::fabs(lp.offset_);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    objective += lp.col_cost_[i] * solution[i];
    size += std::fabs(lp.col_cost_[i] * solution[i]);
  }

  // The best way to meet all rows with the same integers
  HighsLp move_lp = moveLp(solution);
  // With exact integers, a row that has no other columns can only miss a side
  // because of its decimals: a solution that meets those can miss the doubles
  // by their reading errors. The values of other columns are rounded, and a
  // miss because of that can hide a gain. If the proofs of the search don't
  // count the errors, they can close the node of a better solution that meets
  // the decimals. This one must not become the optimum then
  const std::vector<double> counted_errors =
      proofsCountReadingErrors() ? unknownReadingErrors(solution)
                                 : std::vector<double>(lp.num_row_, 0.0);
  std::vector<double> reading_error = counted_errors;
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (lp.integrality_[i] != HighsVarType::kInteger)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el)
        reading_error[lp.a_matrix_.index_[el]] = 0.0;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    move_lp.row_lower_[i] -= reading_error[i];
    move_lp.row_upper_[i] += reading_error[i];
  }
  Highs solver;
  ++total_repair_lp;
  total_repair_lp_iterations += solveLpOfModel(move_lp, solver, tolerance);
  if (solver.getNumCol() != lp.num_col_) return kHighsInf;

  // The LP solver drops tiny coefficients, so check the move with all of them.
  // A move can be large too, and gets no room for that: it would have no price
  auto moveCounts = [&](const std::vector<double>& room) {
    return solver.getModelStatus() == HighsModelStatus::kOptimal &&
           pointExists(solution, solver.getSolution().col_value, room);
  };
  if (!moveCounts(reading_error)) {
    // No point need meet the exact sides, although one meets them within the
    // tolerance. So make that a part of the sides, but for what the LP solver
    // may miss them by. The reading errors of each row are a part of them too,
    // as far as the proofs count them
    const double lp_tolerance =
        std::max(1e-3 * tolerance, kMinimumKktTolerance);
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      const double room =
          tolerance - lp_tolerance + counted_errors[i] - reading_error[i];
      move_lp.row_lower_[i] -= room;
      move_lp.row_upper_[i] += room;
    }
    // A bound can be missed by the tolerance as well
    const double col_room = tolerance - lp_tolerance;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (lp.integrality_[i] == HighsVarType::kInteger) continue;
      move_lp.col_lower_[i] =
          std::min(lp.col_lower_[i] - col_room - solution[i], 0.0);
      move_lp.col_upper_[i] =
          std::max(lp.col_upper_[i] + col_room - solution[i], 0.0);
    }
    // The first solve can leave an iteration limit and other options
    solver.clear();
    total_repair_lp_iterations += solveLpOfModel(move_lp, solver, lp_tolerance);
    if (solver.getNumCol() != lp.num_col_) return kHighsInf;
    if (!moveCounts(counted_errors)) {
      refutedByRayOf(solver, solution);
      return kHighsInf;
    }
  }
  const std::vector<double>& move = solver.getSolution().col_value;

  // The objective has the rounding errors of its own terms too
  const HighsInt sense = static_cast<HighsInt>(lp.sense_);
  HighsCDouble cost = 0;
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    cost += HighsCDouble(lp.col_cost_[i]) * move[i];
  const double price = std::max(sense * static_cast<double>(cost), 0.0) +
                       kRowRoundingError * size;
  if (std::isnan(price)) return kHighsInf;
  objective = sense * objective - mipsolver.model_->offset_;
  if (!clearlyBetter(objective, objective + price)) return 0;
  if (point) {
    *point = solution;
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      (*point)[i] = lp.integrality_[i] == HighsVarType::kInteger
                        ? std::round(solution[i])
                        : solution[i] + move[i];
  }
  return price;
}

bool HighsMipSolverData::feasibleInOriginalSpace(
    const std::vector<double>& reduced_col_value,
    double& mipsolver_reduced_objective_value,
    HighsSolution& original_space_solution,
    double& original_space_objective_value,
    MipViolation& original_space_violation) {
  original_space_solution.col_value = reduced_col_value;
  original_space_solution.value_valid = true;
  // Perform primal postsolve to get the original column values
  const HighsInt report_col = -kHighsIInf;
  this->reportOriginalPresolvedCol(report_col, reduced_col_value);
  postSolveStack.undoPrimal(*mipsolver.options_mip_, original_space_solution,
                            report_col);
  // Determine the row values, as they aren't computed in primal
  // postsolve
  HighsStatus return_status =
      calculateRowValuesQuad(*mipsolver.orig_model_, original_space_solution);
  if (kAllowDeveloperAssert) assert(return_status == HighsStatus::kOk);
  bool allow_try_again = true;
  // A row may miss its side by the tolerance and a rounding error. Such a point
  // is repaired like one that is not feasible
try_again:

  // compute the objective value in the original space
  HighsCDouble original_space_quad_objective_value = 0;
  bool feasible = mipsolver.solutionFeasible(
      mipsolver.orig_model_, original_space_solution.col_value,
      &original_space_solution.row_value, original_space_violation,
      original_space_quad_objective_value);
  double bound_violation_ = 0;
  double row_violation_ = 0;
  double integrality_violation_ = 0;
  original_space_violation.copy(bound_violation_, row_violation_,
                                integrality_violation_);
  original_space_objective_value = double(original_space_quad_objective_value);
  if (allow_try_again &&
      (!feasible ||
       largestRowMiss(*mipsolver.orig_model_,
                      original_space_solution.col_value) >
           mipsolver.options_mip_->mip_feasibility_tolerance) &&
      repairSolution(original_space_solution, feasible)) {
    allow_try_again = false;
    goto try_again;
  }
  // Determine the objective used by the MIP solver in the reduced
  // space - being the objective for the reduced problem scaled by the
  // sense (since the MIP solver only minimizes) less the offset for
  // the reduced problem
  mipsolver_reduced_objective_value =
      static_cast<double>(static_cast<HighsInt>(mipsolver.orig_model_->sense_) *
                              original_space_quad_objective_value -
                          mipsolver.model_->offset_);

  return feasible;
}

bool HighsMipSolverData::meetsOriginalModel(
    const std::vector<double>& reduced_col_value, const double objective,
    const double bound) {
  HighsSolution solution;
  MipViolation violation;
  double reduced_objective;
  double original_objective;
  if (!feasibleInOriginalSpace(reduced_col_value, reduced_objective, solution,
                               original_objective, violation))
    return false;
  const HighsOptions& options = *mipsolver.options_mip_;
  const double size = std::fabs(reduced_objective + mipsolver.model_->offset_);
  const double gap = std::max(options.mip_abs_gap, options.mip_rel_gap * size);
  return reduced_objective - bound <= std::max(gap, leastGain()) &&
         objective - reduced_objective <= leastGain() &&
         largestRowMiss(*mipsolver.orig_model_, solution.col_value) <=
             mipsolver.options_mip_->mip_feasibility_tolerance &&
         roomPrice(solution.col_value) == 0;
}

bool HighsMipSolverData::clearlyBetter(const double objective,
                                       const double other,
                                       const double other_in_model) const {
  if (other == kHighsInf) return objective < kHighsInf;
  return objective < other - closedGap(other_in_model);
}

double HighsMipSolverData::closedGap(const double objective_in_model) const {
  const double size = std::fabs(objective_in_model);
  return std::max({mipsolver.options_mip_->mip_abs_gap,
                   mipsolver.options_mip_->mip_rel_gap * size,
                   feastol * std::max(size, 1.0)});
}

double HighsMipSolverData::transformNewIntegerFeasibleSolution(
    const std::vector<double>& sol, const double solobj,
    const bool possibly_store_as_new_incumbent, double* room_price) {
  double original_space_objective_value;
  MipViolation original_space_violation;
  HighsSolution solution;
  double mipsolver_reduced_objective_value;
  bool feasible = feasibleInOriginalSpace(
      sol, mipsolver_reduced_objective_value, solution,
      original_space_objective_value, original_space_violation);
  double bound_violation_ = 0;
  double row_violation_ = 0;
  double integrality_violation_ = 0;
  original_space_violation.copy(bound_violation_, row_violation_,
                                integrality_violation_);

  // A solution that needs the room for rounding errors must not cut off one
  // that is only worse by what the first gains from them. Without a price it
  // bounds nothing, but it is kept while there is no other. With a price there
  // is a solution with its integers that does without the room, and that one
  // takes its place: the gain is no better solution of the model, and would
  // leave a gap that nothing can close. If presolve has solved the reduced
  // model, then there is nothing to cut off, and cleanupSolve decides
  if (feasible && possibly_store_as_new_incumbent && !sol.empty()) {
    HighsSolution point;
    const double price = roomPrice(solution.col_value, &point.col_value);
    mipsolver_reduced_objective_value += price;
    if (room_price) *room_price = price;
    if (!point.col_value.empty() && !needsRoom(point.col_value)) {
      const HighsLp& lp = *mipsolver.orig_model_;
      calculateRowValuesQuad(lp, point.col_value, point.row_value);
      MipViolation violation;
      HighsCDouble objective;
      if (mipsolver.solutionFeasible(&lp, point.col_value, &point.row_value,
                                     violation, objective)) {
        violation.copy(bound_violation_, row_violation_,
                       integrality_violation_);
        original_space_objective_value = static_cast<double>(objective);
        mipsolver_reduced_objective_value =
            static_cast<double>(static_cast<HighsInt>(lp.sense_) * objective -
                                mipsolver.model_->offset_);
        solution.col_value = std::move(point.col_value);
      }
    }
  }

  // Possible MIP solution callback
  if (!mipsolver.submip && feasible && mipsolver.callback_->user_callback &&
      mipsolver.callback_->active[kCallbackMipSolution]) {
    mipsolver.callback_->clearHighsCallbackOutput();
    mipsolver.callback_->data_out.mip_solution = solution.col_value;
    const bool interrupt = interruptFromCallbackWithData(
        kCallbackMipSolution, original_space_objective_value,
        "Feasible solution");
    assert(!interrupt);
  }

  const bool keep = mipsolver_reduced_objective_value == kHighsInf &&
                    !mipsolver.haveFeasibleSolution();

  // The search relies on solobj for this part of the reduced model. That is
  // wrong if the solution violates the model, or if it is clearly worse once
  // that is repaired. A solution that is only integral within the tolerance may
  // get worse for that reason, and then the search goes on to branch on it
  auto integral = [&]() {
    return sol.empty() ||
           std::all_of(integer_cols.begin(), integer_cols.end(),
                       [&](const HighsInt col) {
                         return fractionality(sol[col]) <= epsilon;
                       });
  };
  const bool dropped =
      possibly_store_as_new_incumbent &&
      (!feasible || (clearlyBetter(solobj, mipsolver_reduced_objective_value) &&
                     integral()));
  if (dropped) {
    ++numDroppedSols;
    dropped_objective =
        std::min(dropped_objective, solobj + mipsolver.model_->offset_);
  }

  // Catch the case where the repaired solution now has worse
  // objective (as used by the MIP solver in the reduced space) than
  // the current stored solution
  if (mipsolver_reduced_objective_value >= upper_bound && !sol.empty() &&
      !keep) {
    return mipsolver_reduced_objective_value;
  }

  // If presolve has solved the rest of the model, then upper_bound is not that
  // of the incumbent. The rows of the reduced model have room for rounding
  // errors, so its optimum can be worse than the incumbent in the original
  // model. Its objective still bounds what was left, and the incumbent stays
  if (possibly_store_as_new_incumbent && feasible && !dropped && sol.empty() &&
      mipsolver.haveFeasibleSolution()) {
    const double sense = static_cast<double>(mipsolver.orig_model_->sense_);
    if (sense * mipsolver.solution_objective_ + roomPrice(mipsolver.solution_) <
        sense * original_space_objective_value + roomPrice(solution.col_value))
      return mipsolver_reduced_objective_value;
  }

  if (possibly_store_as_new_incumbent) {
    // Store the solution as incumbent in the original space if there
    // is no solution or if it is feasible. If presolve has solved the
    // reduced model, then a dropped solution is an error
    if (feasible && !(dropped && sol.empty())) {
      // if (!allow_try_again)
      //   printf("repaired solution with value %g\n",
      //   original_space_objective_value);
      // store
      if (!fileHasPoint && !unlimitedRemainder.empty() &&
          mipsolver.haveFeasibleSolution())
        fileHasPoint = meetsFile(mipsolver.solution_);
      mipsolver.row_violation_ = row_violation_;
      mipsolver.bound_violation_ = bound_violation_;
      mipsolver.integrality_violation_ = integrality_violation_;
      mipsolver.solution_ = std::move(solution.col_value);
      mipsolver.solution_objective_ = original_space_objective_value;
    } else {
      bool currentFeasible =
          mipsolver.solution_objective_ != kHighsInf &&
          mipsolver.bound_violation_ <=
              mipsolver.options_mip_->mip_feasibility_tolerance &&
          mipsolver.integrality_violation_ <=
              mipsolver.options_mip_->mip_feasibility_tolerance &&
          mipsolver.row_violation_ <=
              mipsolver.options_mip_->mip_feasibility_tolerance;
      if (!feasible)
        original_space_violation.log(mipsolver.options_mip_->log_options,
                                     original_space_objective_value,
                                     "Solution");
      if (!currentFeasible) {
        // if the current incumbent is non existent or also not feasible we
        // still store the new one
        mipsolver.row_violation_ = row_violation_;
        mipsolver.bound_violation_ = bound_violation_;
        mipsolver.integrality_violation_ = integrality_violation_;
        mipsolver.solution_ = std::move(solution.col_value);
        mipsolver.solution_objective_ = original_space_objective_value;
      }

      // return infinity so that it is not used for bounding
      return kHighsInf;
    }
  }

  // Return the objective used by the MIP solver in the reduced space
  // - being the objective for the reduced problem scaled by the sense
  // (since the MIP solver only minimizes) less the offset for the
  // reduced problem
  return mipsolver_reduced_objective_value;
}

double HighsMipSolverData::percentageInactiveIntegers() const {
  // a restart can leave a model without integer columns
  if (numintegercols == 0) return 0.0;
  return 100.0 *
         (1.0 - static_cast<double>(integer_cols.size() -
                                    cliquetable.getSubstitutions().size()) /
                    numintegercols);
}

bool HighsMipSolverData::shouldStartOver() const {
  if (numRestarts == 0 || mipsolver.submip || mipsolver.whole_ ||
      !mipsolver.options_mip_->mip_allow_restart ||
      mipsolver.options_mip_->presolve == kHighsOffString ||
      !objectiveFunction.isIntegral() || lower_bound > upper_limit)
    return false;
  const double scale = objectiveFunction.integralScale();
  if (upper_bound + mipsolver.model_->offset_ >
      first_restart_objective - 0.5 / scale)
    return false;
  // The highest multiple of the step within the limit has to be the lowest one
  // that the bound allows. It was that at the first restart already, or the
  // bound has gained a step in the search, which would be lost
  const double tolerance = integralObjectiveTolerance();
  const double value = std::floor(upper_limit * scale);
  return value == std::ceil((lower_bound - tolerance) * scale) &&
         (value - 1) / scale + mipsolver.model_->offset_ + tolerance <
             first_restart_bound;
}

void HighsMipSolverData::performRestart() {
  HighsBasis root_basis;
  HighsPseudocostInitialization pscostinit(
      getPseudoCost(), mipsolver.options_mip_->mip_pscost_minreliable,
      postSolveStack);

  mipsolver.pscostinit = &pscostinit;
  if (numRestarts == 0) {
    first_restart_objective = upper_bound + mipsolver.model_->offset_;
    first_restart_bound = lower_bound + mipsolver.model_->offset_;
  }
  ++numRestarts;
  num_leaves_before_run = num_leaves;
  num_nodes_before_run = num_nodes;
  total_lp_iterations_before_run = total_lp_iterations;
  heuristic_lp_iterations_before_run = heuristic_lp_iterations;
  sepa_lp_iterations_before_run = sepa_lp_iterations;
  sb_lp_iterations_before_run = sb_lp_iterations;
  HighsInt numLpRows = getLp().getLp().num_row_;
  HighsInt numModelRows = mipsolver.numRow();
  HighsInt numCuts = numLpRows - numModelRows;
  postSolveStack.appendCutsToModel(numCuts);
  auto integrality = std::move(presolvedModel.integrality_);
  double offset = presolvedModel.offset_;
  HighsLp model = std::move(presolvedModel);
  presolvedModel = getLp().getLp();
  presolvedModel.offset_ = offset;
  presolvedModel.integrality_ = std::move(integrality);
  // The LP solver takes its numbers as exact
  presolvedModel.copyReading(model);
  // The rows of the model are those of the LP but for the coefficients that its
  // solver has dropped, and the sides that passLp() has moved for them. Without
  // such coefficients keep the matrix of the LP: its entries can have another
  // order, and presolve depends on it
  const double smallest = getLp().getLpSolver().getOptions().small_matrix_value;
  const std::vector<double>& values = model.a_matrix_.value_;
  if (std::any_of(values.begin(), values.end(), [&](const double value) {
        return value != 0.0 && std::fabs(value) <= smallest;
      })) {
    std::copy(model.row_lower_.begin(), model.row_lower_.end(),
              presolvedModel.row_lower_.begin());
    std::copy(model.row_upper_.begin(), model.row_upper_.end(),
              presolvedModel.row_upper_.begin());
    const HighsSparseMatrix lp_matrix = std::move(presolvedModel.a_matrix_);
    HighsSparseMatrix& matrix = presolvedModel.a_matrix_;
    matrix = HighsSparseMatrix();
    matrix.num_col_ = lp_matrix.num_col_;
    matrix.num_row_ = lp_matrix.num_row_;
    auto addEntries = [&](const HighsSparseMatrix& from, const HighsInt col,
                          const HighsInt first_row) {
      for (HighsInt el = from.start_[col]; el != from.start_[col + 1]; ++el) {
        if (from.index_[el] < first_row) continue;
        matrix.index_.push_back(from.index_[el]);
        matrix.value_.push_back(from.value_[el]);
      }
    };
    for (HighsInt col = 0; col != matrix.num_col_; ++col) {
      addEntries(model.a_matrix_, col, 0);
      addEntries(lp_matrix, col, numModelRows);
      matrix.start_.push_back(static_cast<HighsInt>(matrix.index_.size()));
    }
  }
#ifdef HIGHS_DEBUGSOL
  const bool debugSolActive = debugSolution.debugSolActive.exchange(false);
#endif

  const HighsBasis& basis = firstrootbasis;
  if (basis.valid) {
    // if we have a basis after solving the root LP, we expand it to the
    // original space so that it can be used for constructing a starting basis
    // for the presolved model after the restart
    root_basis.col_status.resize(postSolveStack.getNextColIndex());
    root_basis.row_status.resize(postSolveStack.getNextRowIndex(),
                                 HighsBasisStatus::kBasic);
    root_basis.valid = true;
    root_basis.useful = true;

    for (HighsInt i = 0; i < static_cast<HighsInt>(basis.col_status.size());
         ++i)
      root_basis.col_status[postSolveStack.getOrigColIndex(i)] =
          basis.col_status[i];

    for (HighsInt i = 0; i < static_cast<HighsInt>(basis.row_status.size());
         ++i)
      root_basis.row_status[postSolveStack.getOrigRowIndex(i)] =
          basis.row_status[i];

    mipsolver.rootbasis = &root_basis;
  }

  // Transform the reference of the objective limit and lower/upper
  // bounds to the original model, since offset will generally change
  // in presolve. Bound changes are transitory, so no real gap change,
  // and no update to P-D integral is necessary
  upper_limit += mipsolver.model_->offset_;
  optimality_limit += mipsolver.model_->offset_;

  upper_bound += mipsolver.model_->offset_;
  lower_bound += mipsolver.model_->offset_;

  // remove the current incumbent. Any incumbent is already transformed into the
  // original space and kept there
  incumbent.clear();
  pruned_treeweight = 0;
  nodequeue.clear();
  globalOrbits.reset();

  // Need to be able to set presolve reduction limit separately when
  // restarting - so that bugs in presolve restart can be investigated
  // independently (see #1553)
  //
  // However, when restarting, presolve is (naturally) applied to the
  // presolved problem, so have to control the number of _further_
  // presolve reductions
  //
  // The number of further presolve reductions must be positive,
  // otherwise the MIP solver cycles, hence
  // restart_presolve_reduction_limit cannot be zero
  //
  // Although postSolveStack.numReductions() is size_t, it makes no
  // sense to use presolve_reduction_limit when the number of
  // reductions is vast
  HighsInt num_reductions = HighsInt(postSolveStack.numReductions());
  HighsInt restart_presolve_reduction_limit =
      mipsolver.options_mip_->restart_presolve_reduction_limit;
  assert(restart_presolve_reduction_limit);
  HighsInt further_presolve_reduction_limit =
      restart_presolve_reduction_limit >= 0
          ? num_reductions + restart_presolve_reduction_limit
          : -1;
  const double previous_lower_bound = lower_bound;
  // Keep unproven_bound: the global domain can exclude by now what the search
  // gave up, because it has only what the open nodes have in common
  runMipPresolve(further_presolve_reduction_limit);

  if (mipsolver.modelstatus_ != HighsModelStatus::kNotset) {
    // transform the objective limit to the current model
    upper_limit -= mipsolver.model_->offset_;
    optimality_limit -= mipsolver.model_->offset_;

    if (mipsolver.modelstatus_ == HighsModelStatus::kOptimal) {
      const double previous_upper_bound = upper_bound;
      mipsolver.mipdata_->upper_bound = 0;
      if (mipsolver.mipdata_->transformNewIntegerFeasibleSolution(
              std::vector<double>(), 0) == kHighsInf) {
        // Solution is not feasible (due to an error in presolve), as in
        // HighsMipSolver::run(). Its bound is then wrong as well, so keep the
        // bounds and any incumbent from before the restart. Presolve sets the
        // lower bound to zero when it reduces the model to empty
        mipsolver.modelstatus_ = HighsModelStatus::kSolveError;
        upper_bound = previous_upper_bound;
        lower_bound = previous_lower_bound;
      }
    }
    if (mipsolver.modelstatus_ != HighsModelStatus::kOptimal)
      upper_bound -= mipsolver.model_->offset_;

    // lower_bound still relates to the original model, and the offset
    // is never applied, since MIP solving is complete, and
    // lower_bound is set to upper_bound, so apply the offset now, so
    // that housekeeping in updatePrimalDualIntegral is correct
    lower_bound -= mipsolver.model_->offset_;

    if (mipsolver.modelstatus_ == HighsModelStatus::kSolveError ||
        mipsolver.modelstatus_ == HighsModelStatus::kPresolveError)
      return;

    // There must be a gap change, since it's now zero, so always call
    // updatePrimalDualIntegral (unless solving a sub-MIP)
    //
    // Surely there must be a lower bound change
    updateLowerBound(upper_bound, true,
                     mipsolver.modelstatus_ != HighsModelStatus::kOptimal);
    // If presolve found the rest of the search infeasible, cleanupSolve sets
    // kOptimal if there is a feasible solution
    return;
  }
  // Bounds are currently in the original space since presolve will have
  // changed offset_
#ifdef HIGHS_DEBUGSOL
  debugSolution.debugSolActive = debugSolActive;
#endif
  runSetup();
  if (mipsolver.terminate()) return;

  postSolveStack.removeCutsFromModel(numCuts);

  // HighsNodeQueue oldNodeQueue;
  // std::swap(nodequeue, oldNodeQueue);

  // Ensure master worker is pointing to the correct cut and conflict pools
  if (!workers.empty()) {
    workers[0].setCutPool(&getCutPool());
    workers[0].setConflictPool(&getConflictPool());
    workers[0].setGlobalDomain(&getDomain());
    workers[0].setPseudocost(&getPseudoCost());
    workers[0].upper_bound = upper_bound;
    workers[0].upper_limit = upper_limit;
    workers[0].optimality_limit = optimality_limit;
  }

  // Log the cuts that presolve kept. Only now do the model, its offset and the
  // objective limit belong together
  if (mipsolver.cut_log_) {
    const HighsCutPool& cutpool = getCutPool();
    for (HighsInt cut = 0; cut != cutpool.getNumCuts(); ++cut) {
      HighsInt len;
      const HighsInt* index;
      const double* value;
      cutpool.getCut(cut, len, index, value);
      mipsolver.cut_log_->add(mipsolver, cutpool, "restart", index, value, len,
                              cutpool.getRhs()[cut]);
    }
  }

  // remove the pointer into the stack-space of this function
  if (mipsolver.rootbasis == &root_basis) mipsolver.rootbasis = nullptr;
  mipsolver.pscostinit = nullptr;
}

void HighsMipSolverData::basisTransfer() {
  // if a root basis is given, construct a basis for the root LP from
  // in the reduced problem space after presolving
  if (mipsolver.rootbasis) {
    const HighsInt numRow = mipsolver.numRow();
    const HighsInt numCol = mipsolver.numCol();
    firstrootbasis.col_status.assign(numCol, HighsBasisStatus::kNonbasic);
    firstrootbasis.row_status.assign(numRow, HighsBasisStatus::kNonbasic);
    firstrootbasis.valid = true;
    firstrootbasis.alien = true;
    firstrootbasis.useful = true;

    for (HighsInt i : postSolveStack.getOrigRows()) {
      HighsBasisStatus status =
          mipsolver.rootbasis->row_status[postSolveStack.getOrigRowIndex(i)];
      firstrootbasis.row_status[i] = status;
    }

    for (HighsInt i : postSolveStack.getOrigCols()) {
      HighsBasisStatus status =
          mipsolver.rootbasis->col_status[postSolveStack.getOrigColIndex(i)];
      firstrootbasis.col_status[i] = status;
    }
  }
}

const std::vector<double>& HighsMipSolverData::getSolution() const {
  return incumbent;
}

void HighsMipSolverData::addRepairedIncumbent(const std::vector<double>& sol) {
  double objective;
  double original_objective;
  HighsSolution original_solution;
  MipViolation violation;
  if (feasibleInOriginalSpace(sol, objective, original_solution,
                              original_objective, violation))
    addIncumbent(sol, objective, kSolutionSourceEvaluateNode);
}

bool HighsMipSolverData::addIncumbent(const std::vector<double>& sol,
                                      double solobj, const int solution_source,
                                      const bool print_display_line,
                                      const bool is_user_solution) {
  assert(!parallelLockActive());
  const bool execute_mip_solution_callback =
      !is_user_solution && !mipsolver.submip &&
      (mipsolver.callback_->user_callback
           ? mipsolver.callback_->active[kCallbackMipSolution]
           : false);
  // Determine whether the potential new incumbent should be
  // transformed
  //
  // Happens if solobj improves on the upper bound or the MIP solution
  // callback is active
  const bool possibly_store_as_new_incumbent = solobj < upper_bound;
  const bool get_transformed_solution =
      possibly_store_as_new_incumbent || execute_mip_solution_callback;
  // Get the objective used by the MIP solver in the reduced space and
  // solution if required
  double room_price = 0;
  const double mipsolver_reduced_objective_value =
      get_transformed_solution
          ? transformNewIntegerFeasibleSolution(
                sol, solobj, possibly_store_as_new_incumbent, &room_price)
          : 0;
  const bool highs_solution_report = false;
  if (solution_source == kSolutionSourceHighsSolution && highs_solution_report
      //&& possibly_store_as_new_incumbent
  ) {
    std::stringstream ss;
    ss.str(std::string());
    ss << highsFormatToString(
        "HighsMipSolverData::addIncumbent HiGHS solution Obj "
        "= %15.8g; UB = %15.8g; Obj-UB = %11.4g; PossAdd = %s",
        solobj, upper_bound, solobj - upper_bound,
        possibly_store_as_new_incumbent ? "T" : "F");
    if (possibly_store_as_new_incumbent)
      ss << highsFormatToString(
          "; TransObj = %15.8g; TransObj-UB = %11.4g; TransSolobj < UB %s",
          mipsolver_reduced_objective_value,
          mipsolver_reduced_objective_value - upper_bound,
          mipsolver_reduced_objective_value < upper_bound ? "T" : "F");
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "%s\n", ss.str().c_str());
    fflush(stdout);
  }
  if (possibly_store_as_new_incumbent) {
    // The bound of a node holds for solutions that its LP solution must not
    // stand for, because it needs the room for rounding errors. Without
    // presolve the search splits the node until such a solution is alone in a
    // leaf, and then settles that
    if (mipsolver.options_mip_->presolve != kHighsOffString &&
        (solution_source == kSolutionSourceEvaluateNode ||
         solution_source == kSolutionSourceBranching) &&
        room_price == kHighsInf)
      unproven_bound =
          std::min(unproven_bound, solobj + mipsolver.model_->offset_);
    solobj = mipsolver_reduced_objective_value;
    if (solobj >= upper_bound) return false;

    double prev_upper_bound = upper_bound;

    upper_bound = solobj;
    for (HighsMipWorker& worker : workers) {
      worker.upper_bound = upper_bound;
    }

    bool bound_change = upper_bound != prev_upper_bound;
    if (!mipsolver.submip && bound_change)
      updatePrimalDualIntegral(lower_bound, lower_bound, prev_upper_bound,
                               upper_bound);

    // Assigning new incumbent
    incumbent = sol;
    double new_upper_limit = computeNewUpperLimit(solobj, 0.0, 0.0);

    if (!is_user_solution && !mipsolver.submip)
      saveReportMipSolution(new_upper_limit);
    if (new_upper_limit < upper_limit) {
      ++numImprovingSols;
      upper_limit = new_upper_limit;
      optimality_limit =
          computeNewUpperLimit(solobj, mipsolver.options_mip_->mip_abs_gap,
                               mipsolver.options_mip_->mip_rel_gap);
      nodequeue.setOptimalityLimit(optimality_limit);
      for (HighsMipWorker& worker : workers) {
        worker.upper_limit = upper_limit;
        worker.optimality_limit = optimality_limit;
      }
      debugSolution.newIncumbentFound(upper_limit);
      getDomain().propagate();
      if (!getDomain().infeasible())
        redcostfixing.propagateRootRedcost(mipsolver);

      // Two calls to printDisplayLine added for completeness,
      // ensuring that when the root node has an integer solution, a
      // logging line is issued

      if (getDomain().infeasible()) {
        pruned_treeweight = 1.0;
        nodequeue.clear();
        if (print_display_line)
          printDisplayLine(solution_source);  // Added for completeness
        return true;
      }
      cliquetable.extractObjCliques(mipsolver);
      if (getDomain().infeasible()) {
        pruned_treeweight = 1.0;
        nodequeue.clear();
        if (print_display_line)
          printDisplayLine(solution_source);  // Added for completeness
        return true;
      }
      pruned_treeweight += nodequeue.performBounding(upper_limit);
      printDisplayLine(solution_source);
    }
  } else if (incumbent.empty())
    // Assigning new incumbent
    incumbent = sol;

  return true;
}

static std::array<char, 22> convertToPrintString(int64_t val) {
  decltype(convertToPrintString(std::declval<int64_t>())) printString = {};
  double l = std::log10(std::max(1.0, double(val)));
  switch (int(l)) {
    case 0:
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
      std::snprintf(printString.data(), printString.size(), "%" PRId64, val);
      break;
    case 6:
    case 7:
    case 8:
      std::snprintf(printString.data(), printString.size(), "%" PRId64 "k",
                    val / 1000);
      break;
    default:
      std::snprintf(printString.data(), printString.size(), "%" PRId64 "m",
                    val / 1000000);
  }

  return printString;
}

static std::array<char, 22> convertToPrintString(double val,
                                                 const char* trailingStr = "") {
  decltype(convertToPrintString(std::declval<double>(),
                                std::declval<char*>())) printString = {};
  double l = std::abs(val) == kHighsInf
                 ? 0.0
                 : std::log10(std::max(1e-6, std::abs(val)));
  switch (int(l)) {
    case 0:
    case 1:
    case 2:
    case 3:
      std::snprintf(printString.data(), printString.size(), "%.10g%s", val,
                    trailingStr);
      break;
    case 4:
      std::snprintf(printString.data(), printString.size(), "%.11g%s", val,
                    trailingStr);
      break;
    case 5:
      std::snprintf(printString.data(), printString.size(), "%.12g%s", val,
                    trailingStr);
      break;
    case 6:
    case 7:
    case 8:
    case 9:
    case 10:
      std::snprintf(printString.data(), printString.size(), "%.13g%s", val,
                    trailingStr);
      break;
    default:
      std::snprintf(printString.data(), printString.size(), "%.9g%s", val,
                    trailingStr);
  }

  return printString;
}

void HighsMipSolverData::printSolutionSourceKey() const {
  std::stringstream ss;
  // Last MipSolutionSource enum is kSolutionSourceCleanup - which is
  // not a solution source, but used to force the last logging line to
  // be printed
  const int last_enum = kSolutionSourceCount - 1;
  // Set the index of the last solution source to be printed in each
  // line of the key. Four or five can be printed, depending on the
  // lengths of the solution source strings in that line
  std::vector<int> limits = {4, 9, 14, last_enum};
  assert(last_enum > limits[limits.size() - 2]);

  ss.str(std::string());
  for (int k = 0; k < limits[0]; k++) {
    if (k == 0) {
      ss << "\nSrc: ";
    } else {
      ss << "; ";
    }
    ss << solutionSourceToString(k) << " => "
       << solutionSourceToString(k, false);
  }
  highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
               "%s;\n", ss.str().c_str());
  int to_line = limits.size() - 1;
  for (int line = 0; line < to_line; line++) {
    ss.str(std::string());
    for (int k = limits[line]; k < limits[line + 1]; k++) {
      if (k == limits[line]) {
        ss << "     ";
      } else {
        ss << "; ";
      }
      ss << solutionSourceToString(k) << " => "
         << solutionSourceToString(k, false);
    }
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "%s%s\n", ss.str().c_str(), line < to_line - 1 ? ";" : "");
  }
}

void HighsMipSolverData::printDisplayLine(const int solution_source) {
  // MIP logging method
  //
  // Note that if the original problem is a maximization, the cost
  // coefficients are negated so that the MIP solver only solves a
  // minimization. Hence, in preparing to print the display line, the
  // dual bound (lb) is always less than the primal bound (ub). When
  // printed, the sense of the optimization is applied so that the
  // values printed correspond to the original objective.

  // No point in computing all the logging values if logging is off
  bool output_flag = *mipsolver.options_mip_->log_options.output_flag;
  if (!output_flag) return;

  bool timeless_log = mipsolver.options_mip_->timeless_log;
  disptime = timeless_log ? disptime + 1 : mipsolver.timer_.read();
  if (solution_source == kSolutionSourceNone &&
      disptime - last_disptime <
          mipsolver.options_mip_->mip_min_logging_interval)
    return;
  last_disptime = disptime;
  std::string time_string =
      timeless_log ? "" : highsFormatToString(" %7.1fs", disptime);

  if (num_disp_lines % 20 == 0) {
    if (num_disp_lines == 0) printSolutionSourceKey();
    std::string work_string0 = timeless_log ? "   Work" : "      Work      ";
    std::string work_string1 = timeless_log ? "LpIters" : "LpIters     Time";
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 // clang-format off
	"\n        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints | %s\n"
	  "Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | %s\n\n",
                 // clang-format on
                 work_string0.c_str(), work_string1.c_str());

    //"   %7s | %10s | %10s | %10s | %10s | %-15s | %-15s | %7s | %7s "
    //"| %8s | %8s\n",
    //"time", "open nodes", "nodes", "leaves", "lpiters", "dual bound",
    //"primal bound", "cutpool", "confl.", "gap", "explored");
  }

  ++num_disp_lines;

  auto print_nodes = convertToPrintString(num_nodes);
  auto queue_nodes = convertToPrintString(nodequeue.numActiveNodes());
  auto print_leaves = convertToPrintString(num_leaves - num_leaves_before_run);

  double explored = 100 * double(pruned_treeweight);

  double lb;
  double ub;
  const double reported_upper_bound = reportedUpperBound();
  double gap = limitsToGap(lower_bound, reported_upper_bound, lb, ub);
  gap *= 1e2;
  if (mipsolver.options_mip_->objective_bound < ub)
    ub = mipsolver.options_mip_->objective_bound;

  auto print_lp_iters = convertToPrintString(total_lp_iterations);
  HighsInt dynamic_constraints_in_lp =
      !lps.empty() && getLp().numRows() > 0
          ? getLp().numRows() - getLp().getNumModelRows()
          : 0;
  if (reported_upper_bound != kHighsInf) {
    std::array<char, 22> gap_string = {};
    if (gap >= 9999.)
      std::strcpy(gap_string.data(), "Large");
    else
      std::snprintf(gap_string.data(), gap_string.size(), "%.2f%%", gap);

    std::array<char, 22> ub_string;
    if (mipsolver.options_mip_->objective_bound < ub) {
      ub_string =
          convertToPrintString((int)mipsolver.orig_model_->sense_ * ub, "*");
    } else
      ub_string = convertToPrintString((int)mipsolver.orig_model_->sense_ * ub);

    auto lb_string =
        convertToPrintString((int)mipsolver.orig_model_->sense_ * lb);

    highsLogUser(
        mipsolver.options_mip_->log_options, HighsLogType::kInfo,
        // clang-format off
                 " %s %7s %7s   %7s %6.2f%%   %-15s %-15s %8s   %6" HIGHSINT_FORMAT " %6" HIGHSINT_FORMAT " %6" HIGHSINT_FORMAT "   %7s%s\n",
        // clang-format on
        solutionSourceToString(solution_source).c_str(), print_nodes.data(),
        queue_nodes.data(), print_leaves.data(), explored, lb_string.data(),
        ub_string.data(), gap_string.data(), getCutPool().getNumCuts(),
        dynamic_constraints_in_lp, getConflictPool().getNumConflicts(),
        print_lp_iters.data(), time_string.c_str());
  } else {
    std::array<char, 22> ub_string;
    if (mipsolver.options_mip_->objective_bound < ub) {
      ub_string =
          convertToPrintString((int)mipsolver.orig_model_->sense_ * ub, "*");
    } else
      ub_string = convertToPrintString((int)mipsolver.orig_model_->sense_ * ub);

    auto lb_string =
        convertToPrintString((int)mipsolver.orig_model_->sense_ * lb);

    highsLogUser(
        mipsolver.options_mip_->log_options, HighsLogType::kInfo,
        // clang-format off
        " %s %7s %7s   %7s %6.2f%%   %-15s %-15s %8.2f   %6" HIGHSINT_FORMAT " %6" HIGHSINT_FORMAT " %6" HIGHSINT_FORMAT "   %7s%s\n",
        // clang-format on
        solutionSourceToString(solution_source).c_str(), print_nodes.data(),
        queue_nodes.data(), print_leaves.data(), explored, lb_string.data(),
        ub_string.data(), gap, getCutPool().getNumCuts(),
        dynamic_constraints_in_lp, getConflictPool().getNumConflicts(),
        print_lp_iters.data(), time_string.c_str());
  }
  // Check that limitsToBounds yields the same values for the
  // dual_bound, primal_bound (modulo optimization sense) and
  // mip_rel_gap
  double dual_bound;
  double primal_bound;
  double mip_rel_gap;
  limitsToBounds(dual_bound, primal_bound, mip_rel_gap);
  mip_rel_gap *= 1e2;
  assert(dual_bound == (int)mipsolver.orig_model_->sense_ * lb);
  assert(primal_bound == (int)mipsolver.orig_model_->sense_ * ub);
  assert(gap == mip_rel_gap);

  // Possibly interrupt from MIP logging callback
  mipsolver.callback_->clearHighsCallbackOutput();
  const bool interrupt = interruptFromCallbackWithData(
      kCallbackMipLogging, mipsolver.solution_objective_, "MIP logging");
  assert(!interrupt);
}

bool HighsMipSolverData::rootSeparationRound(
    HighsMipWorker& worker, HighsSeparation& sepa, HighsInt& ncuts,
    HighsLpRelaxation::Status& status) {
  const int64_t clock = HighsWorkClock::read();
  const double objective = getLp().getObjective();
  int64_t tmpLpIters = -getLp().getNumLpIterations();
  int64_t allLpIters = tmpLpIters;
  ncuts = sepa.separationRound(getDomain(), status);
  tmpLpIters += getLp().getNumLpIterations();
  avgrootlpiters = getLp().getAvgSolveIters();
  total_lp_iterations += tmpLpIters;
  sepa_lp_iterations += tmpLpIters;

  status = evaluateRootLp(worker);
  allLpIters += getLp().getNumLpIterations();
  const double gain =
      getLp().scaledOptimal(status) ? getLp().getObjective() - objective : 0.0;
  worker.payoffs[HighsPayoffs::kRootCuts].add(
      gain > feastol || status == HighsLpRelaxation::Status::kInfeasible, gain,
      allLpIters, HighsWorkClock::read() - clock);
  if (status == HighsLpRelaxation::Status::kInfeasible) return true;

  const std::vector<double>& solvals =
      getLp().getLpSolver().getSolution().col_value;

  if (mipsolver.submip || incumbent.empty()) {
    heuristics.run("randomized_rounding", worker, solvals);
    heuristics.run("shifting", worker, solvals);
    heuristics.flushStatistics(mipsolver, worker);
    status = evaluateRootLp(worker);
    if (status == HighsLpRelaxation::Status::kInfeasible) return true;
  }

  return false;
}

HighsLpRelaxation::Status HighsMipSolverData::evaluateRootLp(
    HighsMipWorker& worker) {
  do {
    getDomain().propagate();

    if (globalOrbits && !getDomain().infeasible())
      globalOrbits->orbitalFixing(getDomain());

    if (getDomain().infeasible()) {
      updateLowerBound(std::min(kHighsInf, upper_bound));
      pruned_treeweight = 1.0;
      num_nodes += 1;
      num_leaves += 1;
      return HighsLpRelaxation::Status::kInfeasible;
    }

    bool lpBoundsChanged = false;
    if (!getDomain().getChangedCols().empty()) {
      lpBoundsChanged = true;
      removeFixedIndices();
      getLp().flushDomain(getDomain());
    }

    bool lpWasSolved = false;
    HighsLpRelaxation::Status status;
    const HighsModelStatus lp_status = getLp().getLpSolver().getModelStatus();
    if (lpBoundsChanged || lp_status == HighsModelStatus::kNotset ||
        lp_status == HighsModelStatus::kSolveError) {
      int64_t lpIters = -getLp().getNumLpIterations();
      status = getLp().resolveLp(&getDomain());
      if (getLp().objectiveUnproven(upper_limit))
        status = getLp().improveDuals(&getDomain());
      if (getLp().solutionViolatesModel())
        status = getLp().improvePrimal(&getDomain());
      lpIters += getLp().getNumLpIterations();
      total_lp_iterations += lpIters;
      avgrootlpiters = getLp().getAvgSolveIters();
      lpWasSolved = true;

      if (status == HighsLpRelaxation::Status::kUnbounded) {
        // A finite global dual bound proves the MIP is not unbounded, and
        // the root LP only gains bounds and valid cuts, so an unbounded
        // resolve here is an LP failure: handle it as one, without a model
        // status
        if (lower_bound > -kHighsInf) {
          highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                      "Root LP resolve unbounded although the dual bound is "
                      "%g: treated as an LP failure\n",
                      lower_bound);
          return HighsLpRelaxation::Status::kError;
        }
        mipsolver.modelstatus_ = getLp().rayProven()
                                     ? mipsolver.statusWithRay()
                                     : HighsModelStatus::kUnknown;
        pruned_treeweight = 1.0;
        num_nodes += 1;
        num_leaves += 1;
        return status;
      }

      // An integral LP solution that violates the model is repaired, which can
      // make it worse. Then the LP does not prove that the incumbent is
      // optimal, and the root node stays open. So it does if the duals do not
      // prove the objective of the LP
      if (status == HighsLpRelaxation::Status::kOptimal &&
          getLp().getFractionalIntegers().empty() &&
          getLp().objectiveProven() &&
          addIncumbent(getLp().getLpSolver().getSolution().col_value,
                       getLp().getObjective(), kSolutionSourceEvaluateNode) &&
          !clearlyBetter(getLp().getObjective(), upper_bound)) {
        // the incumbent can still be worse than the LP by up to the gap
        const double room =
            feastol *
            std::max(std::fabs(upper_bound + mipsolver.model_->offset_), 1.0);
        mipsolver.modelstatus_ = HighsModelStatus::kOptimal;
        updateLowerBound(
            getLp().getObjective() < upper_bound - room
                ? std::max(getLp().getObjectiveBound(), lower_bound)
                : upper_bound);
        pruned_treeweight = 1.0;
        num_nodes += 1;
        num_leaves += 1;
        return HighsLpRelaxation::Status::kInfeasible;
      }

      if (status == HighsLpRelaxation::Status::kOptimal)
        heuristics.run("zi_round", worker,
                       getLp().getLpSolver().getSolution().col_value);

    } else
      status = getLp().getStatus();

    if (status == HighsLpRelaxation::Status::kInfeasible) {
      updateLowerBound(std::min(kHighsInf, upper_bound));
      pruned_treeweight = 1.0;
      num_nodes += 1;
      num_leaves += 1;
      return status;
    }

    if (getLp().unscaledDualFeasible(getLp().getStatus())) {
      updateLowerBound(std::max(getLp().getObjectiveBound(), lower_bound));

      if (lpWasSolved) {
        redcostfixing.addRootRedcost(
            mipsolver, getLp().getLpSolver().getSolution().col_dual,
            getLp().getObjectiveBound());
        if (upper_limit != kHighsInf)
          redcostfixing.propagateRootRedcost(mipsolver);
      }
    }

    if (lower_bound > optimality_limit) {
      pruned_treeweight = 1.0;
      num_nodes += 1;
      num_leaves += 1;
      return HighsLpRelaxation::Status::kInfeasible;
    }

    if (getDomain().getChangedCols().empty()) return status;
  } while (true);
}

bool HighsMipSolverData::checkLimits(int64_t nodeOffset,
                                     const char* message) const {
  const HighsOptions& options = *mipsolver.options_mip_;

  if (!mipsolver.submip && !parallelLockActive())
    mipsolver.reportEarlySolution();

  // This MIP instance may have been terminated
  if (terminatorActive())
    if (this->terminatorTerminated()) return true;

  // The search has shown that the MIP is unbounded
  if (unbounded_node_found.load(std::memory_order_relaxed)) return true;

  // Without a lower bound no search can prove a result
  if (unproven_bound == -kHighsInf) return true;

  // Possible user interrupt
  if (!mipsolver.submip && !parallelLockActive() &&
      mipsolver.callback_->user_callback) {
    mipsolver.callback_->clearHighsCallbackOutput();
    if (interruptFromCallbackWithData(kCallbackMipInterrupt,
                                      mipsolver.solution_objective_, message)) {
      if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
        highsLogDev(options.log_options, HighsLogType::kInfo,
                    "User interrupt\n");
        mipsolver.modelstatus_ = HighsModelStatus::kInterrupt;
      }
      return true;
    }
  }
  // Possible termination due to objective being at least as good as
  // the target value
  if (!mipsolver.submip && options.objective_target > -kHighsInf &&
      mipsolver.haveFeasibleSolution()) {
    // Note:
    //
    // Whether the sense is ObjSense::kMinimize or
    // ObjSense::kMaximize, the undefined value of
    // mipsolver.solution_objective_ is kHighsInf, and the default
    // target value is -kHighsInf, so had to rule out these cases in
    // the conditional statement above. A solution that violates the
    // model does not reach the target.
    //
    // mipsolver.solution_objective_ is the actual objective of the
    // MIP - including the offset, and independent of objective sense
    //
    // The target is reached if the objective is below (above) the
    // target value when minimizing (maximizing).
    const int int_sense = int(this->mipsolver.orig_model_->sense_);
    const bool reached_objective_target =
        int_sense * mipsolver.solution_objective_ <
        int_sense * options.objective_target;
    if (reached_objective_target) {
      if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
        highsLogDev(options.log_options, HighsLogType::kInfo,
                    "Reached objective target\n");
        mipsolver.modelstatus_ = HighsModelStatus::kObjectiveTarget;
      }
      return true;
    }
  }

  // The search branches on after it has dropped an integral LP solution. If the
  // better solutions of the reduced model all violate the model, then it drops
  // them one by one. So give up after 1000, and leave it to solveMip to solve
  // the model again without presolve. That solve drops them as well if they are
  // only integral within the tolerance, so a smaller limit here can end a
  // search that was about to finish
  if (!mipsolver.submip && options.presolve != kHighsOffString &&
      numDroppedSols >= 1000 && mipsolver.droppedBetterSolution()) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset)
      mipsolver.modelstatus_ = HighsModelStatus::kSolveError;
    return true;
  }

  // The result of the last run is in doubt, so only the limits that the user
  // has set end the second solve. But it can drop solutions without end if an
  // integer column has no bound. If it drops them for one value of a column
  // after the other, then a range of 1e7 takes about an hour, so a larger one
  // counts as no bound
  const auto endless = [&](HighsInt col) {
    return getDomain().col_upper_[col] - getDomain().col_lower_[col] > 1e7;
  };
  // With a solution that needs the room for rounding errors there is something
  // to return, and the search has given up the bound of such a node
  const bool unpriced =
      upper_bound == kHighsInf && mipsolver.haveFeasibleSolution();
  if ((unpriced ? numDroppedSols >= 1000
                : mipsolver.solves_again_ && numDroppedSols >= 10000) &&
      std::any_of(integral_cols.begin(), integral_cols.end(), endless)) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset)
      mipsolver.modelstatus_ = HighsModelStatus::kUnknown;
    return true;
  }

  if (options.mip_max_nodes != kHighsIInf &&
      num_nodes + nodeOffset >= options.mip_max_nodes) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
      highsLogDev(options.log_options, HighsLogType::kInfo,
                  "Reached node limit\n");
      mipsolver.modelstatus_ = HighsModelStatus::kSolutionLimit;
    }
    return true;
  }

  if (!mipsolver.submip && num_nodes + nodeOffset >= mipsolver.node_budget_) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset)
      mipsolver.modelstatus_ = HighsModelStatus::kUnknown;
    return true;
  }

  if (options.mip_max_leaves != kHighsIInf &&
      num_leaves >= options.mip_max_leaves) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
      highsLogDev(options.log_options, HighsLogType::kInfo,
                  "Reached leaf node limit\n");
      mipsolver.modelstatus_ = HighsModelStatus::kSolutionLimit;
    }
    return true;
  }

  if (options.mip_max_improving_sols != kHighsIInf &&
      numImprovingSols >= options.mip_max_improving_sols) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
      highsLogDev(options.log_options, HighsLogType::kInfo,
                  "Reached improving solution limit\n");
      mipsolver.modelstatus_ = HighsModelStatus::kSolutionLimit;
    }
    return true;
  }

  //  const double time = mipsolver.timer_.read();
  //  printf("checkLimits: time = %g\n", time);
  if (options.time_limit < kHighsInf &&
      mipsolver.timer_.read() >= options.time_limit) {
    if (mipsolver.modelstatus_ == HighsModelStatus::kNotset) {
      highsLogDev(options.log_options, HighsLogType::kInfo,
                  "Reached time limit\n");
      mipsolver.modelstatus_ = HighsModelStatus::kTimeLimit;
    }
    return true;
  }

  return false;
}

void HighsMipSolverData::checkObjIntegrality() {
  objectiveFunction.checkIntegrality(epsilon, feastol);
  if (objectiveFunction.isIntegral() && numRestarts == 0) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Objective function is integral with scale %g\n",
                 objectiveFunction.integralScale());
  }
}

void HighsMipSolverData::setupDomainPropagation() {
  const HighsLp& model = *mipsolver.model_;
  highsSparseTranspose(model.num_row_, model.num_col_, model.a_matrix_.start_,
                       model.a_matrix_.index_, model.a_matrix_.value_, ARstart_,
                       ARindex_, ARvalue_);

  getPseudoCost() = HighsPseudocost(mipsolver);

  // presolve sets these. without it, only the sides themselves are known
  rowMagnitude.resize(mipsolver.numRow());
  rowSideMagnitude.resize(mipsolver.numRow());
  rowCoefError.resize(mipsolver.numRow());
  rowRounding.resize(mipsolver.numRow());

  // compute the maximal absolute coefficients to filter propagation
  maxAbsRowCoef.resize(mipsolver.numRow());
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    double maxabsval = 0.0;

    HighsInt start = ARstart_[i];
    HighsInt end = ARstart_[i + 1];
    for (HighsInt j = start; j != end; ++j)
      maxabsval = std::max(maxabsval, std::abs(ARvalue_[j]));

    maxAbsRowCoef[i] = maxabsval;
  }

  getDomain() = HighsDomain(mipsolver);
  getDomain().computeRowActivities();
}

void HighsMipSolverData::saveReportMipSolution(const double new_upper_limit) {
  const bool non_improving = new_upper_limit >= upper_limit;
  if (mipsolver.submip) return;
  if (non_improving) return;
  // If the MIP is solved again, the first solve may have reported the solution
  // that the second one starts from
  if (mipsolver.solution_objective_ == mipsolver.reported_objective_) return;
  // The user already has a better one from the search beside presolve
  if (mipsolver.isBetter(mipsolver.early_solution_)) return;
  // or from the solve before
  if (mipsolver.isBetter(mipsolver.start_solution_)) return;
  mipsolver.reported_objective_ = mipsolver.solution_objective_;
  reportImprovingSolution(mipsolver.solution_objective_, mipsolver.solution_);
}

double HighsMipSolverData::reportedUpperBound() const {
  if (!mipsolver.early_solution_.exists()) return upper_bound;
  return std::min(upper_bound, static_cast<int>(mipsolver.orig_model_->sense_) *
                                       mipsolver.early_solution_.objective -
                                   mipsolver.model_->offset_);
}

void HighsMipSolverData::reportImprovingSolution(
    const double objective, const std::vector<double>& solution) {
  if (mipsolver.callback_->user_callback) {
    if (mipsolver.callback_->active[kCallbackMipImprovingSolution]) {
      mipsolver.callback_->clearHighsCallbackOutput();
      mipsolver.callback_->data_out.mip_solution = solution;
      // The user can have asked for an interrupt before the solution came. It
      // stays asked for, but is no answer to this callback
      bool& user_interrupt = mipsolver.callback_->data_in.user_interrupt;
      const bool interrupted = user_interrupt;
      user_interrupt = false;
      const bool interrupt = interruptFromCallbackWithData(
          kCallbackMipImprovingSolution, objective, "Improving solution");
      assert(!interrupt);
      user_interrupt = user_interrupt || interrupted;
    }
  }

  if (mipsolver.options_mip_->mip_improving_solution_save) {
    HighsObjectiveSolution record;
    record.objective = objective;
    record.col_value = solution;
    mipsolver.saved_objective_and_solution_.push_back(record);
  }
  FILE* file = mipsolver.improving_solution_file_;
  if (file) {
    writeLpObjective(file, mipsolver.options_mip_->log_options,
                     *(mipsolver.orig_model_), solution);
    writePrimalSolution(
        file, mipsolver.options_mip_->log_options, *(mipsolver.orig_model_),
        solution, mipsolver.options_mip_->mip_improving_solution_report_sparse);
  }
}

void HighsMipSolverData::limitsToBounds(double& dual_bound,
                                        double& primal_bound,
                                        double& mip_rel_gap) const {
  mip_rel_gap =
      limitsToGap(lower_bound, reportedUpperBound(), dual_bound, primal_bound);
  primal_bound =
      std::min(mipsolver.options_mip_->objective_bound, primal_bound);
  // Adjust objective sense in case of maximization problem
  if (this->mipsolver.orig_model_->sense_ == ObjSense::kMaximize) {
    dual_bound = -dual_bound;
    primal_bound = -primal_bound;
  }
}

void HighsMipSolverData::updateLowerBound(double new_lower_bound,
                                          const bool check_bound_change,
                                          const bool check_prev_data) {
  // Update lower bound
  double prev_lower_bound = lower_bound;
  lower_bound =
      std::min(new_lower_bound, unproven_bound - mipsolver.model_->offset_);
  mipsolver.global_lower_bound_ = std::max(
      mipsolver.global_lower_bound_, lower_bound + mipsolver.model_->offset_);
  if (!mipsolver.submip && lower_bound != prev_lower_bound)
    updatePrimalDualIntegral(prev_lower_bound, lower_bound, upper_bound,
                             upper_bound, check_bound_change, check_prev_data);
}

// Interface to callbackAction, with original_space_objective_value since
// incumbent value (mipsolver.solution_objective_) is not right for
// callback_type = kCallbackMipSolution

void HighsMipSolverData::setCallbackDataOut(
    const double original_space_objective_value) const {
  double dual_bound;
  double primal_bound;
  double mip_rel_gap;
  limitsToBounds(dual_bound, primal_bound, mip_rel_gap);
  mipsolver.callback_->data_out.running_time = mipsolver.timer_.read();
  mipsolver.callback_->data_out.objective_function_value =
      original_space_objective_value;
  mipsolver.callback_->data_out.mip_node_count = mipsolver.mipdata_->num_nodes;
  mipsolver.callback_->data_out.mip_total_lp_iterations =
      mipsolver.mipdata_->total_lp_iterations;
  mipsolver.callback_->data_out.mip_primal_bound = primal_bound;
  mipsolver.callback_->data_out.mip_dual_bound = dual_bound;
  mipsolver.callback_->data_out.mip_gap = mip_rel_gap;
}

bool HighsMipSolverData::interruptFromCallbackWithData(
    const int callback_type, const double original_space_objective_value,
    const std::string& message) const {
  if (!mipsolver.callback_->callbackActive(callback_type)) return false;
  assert(!mipsolver.submip);
  setCallbackDataOut(original_space_objective_value);
  return mipsolver.callback_->callbackAction(callback_type, message);
}

void HighsMipSolverData::queryExternalSolution(
    const double original_space_objective_value,
    const ExternalMipSolutionQueryOrigin external_solution_query_origin) {
  assert(!mipsolver.submip);
  HighsCallback* callback = mipsolver.callback_;
  const bool use_callback =
      callback->user_callback && callback->active[kCallbackMipUserSolution];
  if (use_callback) {
    setCallbackDataOut(original_space_objective_value);
    callback->data_out.external_solution_query_origin =
        external_solution_query_origin;
    callback->clearHighsCallbackInput();

    const bool interrupt =
        callback->callbackAction(kCallbackMipUserSolution, "MIP User solution");
    assert(!interrupt);
    if (callback->data_in.user_has_solution) {
      // Objective is assumed to be original_offset +
      // (original_c)^T(original_x), but MIP solver bounds are based on the
      // reduced objective (reduced_c)^T(reduced_x)
      //
      // Now, original_sense*[reduced_offset + (reduced_c)^T(reduced_x)] is an
      // objective in the original space, so
      //
      // f0 + c0^Tx0 = s*(f1 + c1^Tx1)
      //
      // where 0 => original; 1 => reduced
      //
      // This allows the reduced objective value to be deduced as
      //
      // c1^Tx1 = s*(f0 + c0^Tx0) - f1
      //
      // (reduced_c)^T(reduced_x) = original_sense*[original_offset +
      // (original_c)^T(original_x) - reduced_offset]
      const auto& user_solution = callback->data_in.user_solution;
      MipViolation original_space_violation;
      HighsCDouble user_solution_quad_objective_value = 0;
      const bool feasible = mipsolver.solutionFeasible(
          mipsolver.orig_model_, user_solution, nullptr,
          original_space_violation, user_solution_quad_objective_value);
      double bound_violation_ = 0;
      double row_violation_ = 0;
      double integrality_violation_ = 0;
      original_space_violation.copy(bound_violation_, row_violation_,
                                    integrality_violation_);
      if (!feasible) {
        original_space_violation.log(mipsolver.options_mip_->log_options,
                                     double(user_solution_quad_objective_value),
                                     "User-supplied solution");
        return;
      }
      std::vector<double> reduced_user_solution;
      reduced_user_solution =
          postSolveStack.getReducedPrimalSolution(user_solution);
      const double reduced_user_solution_objective_value =
          double(HighsInt(mipsolver.orig_model_->sense_) *
                     user_solution_quad_objective_value -
                 mipsolver.model_->offset_);
      const bool print_display_line = true;
      const bool is_user_solution = true;
      addIncumbent(reduced_user_solution, reduced_user_solution_objective_value,
                   kSolutionSourceUserSolution, print_display_line,
                   is_user_solution);
    }
  }
}

HighsInt HighsMipSolverData::terminatorConcurrency() const {
  return mipsolver.terminator_.num_instance;
}

HighsInt HighsMipSolverData::terminatorMyInstance() const {
  return mipsolver.terminator_.my_instance;
}

void HighsMipSolverData::terminatorTerminate() {
  assert(terminatorActive());
  mipsolver.terminator_.terminate();
}

bool HighsMipSolverData::terminatorTerminated() const {
  if (this->terminatorActive())
    mipsolver.termination_status_ = mipsolver.terminator_.terminationStatus();
  return mipsolver.termination_status_ != HighsModelStatus::kNotset;
}

void HighsMipSolverData::terminatorReport() const {
  if (this->terminatorActive())
    mipsolver.terminator_.report(mipsolver.options_mip_->log_options);
}

void HighsMipSolverData::reportOriginalPresolvedCol(
    const HighsInt original_col,
    const std::vector<double>& presolved_solution) {
  if (original_col < 0 || original_col >= mipsolver.orig_model_->num_col_)
    return;
  // Find this column in the presolved model
  HighsInt presolved_col = postSolveStack.getPresolvedColumnIndex(original_col);
  printf("Original col = %d (%s) [%g, %g] %s", int(original_col),
         mipsolver.orig_model_->col_names_[original_col].c_str(),
         mipsolver.orig_model_->col_lower_[original_col],
         mipsolver.orig_model_->col_upper_[original_col],
         mipsolver.orig_model_->integrality_[original_col] ==
                 HighsVarType::kContinuous
             ? "Continuous"
             : "Discrete");
  if (presolved_col > 0) {
    printf("; Presolved col = %d (%s) [%g, %g] %s has value %g\n",
           int(presolved_col),
           mipsolver.model_->col_names_[presolved_col].c_str(),
           mipsolver.model_->col_lower_[presolved_col],
           mipsolver.model_->col_upper_[presolved_col],
           mipsolver.model_->integrality_[presolved_col] ==
                   HighsVarType::kContinuous
               ? "Continuous"
               : "Discrete",
           presolved_solution[presolved_col]);
  } else {
    printf("; Not in presolved model\n");
  }
}

static double possInfRelDiff(const double v0, const double v1,
                             const double den) {
  double rel_diff;
  if (std::fabs(v0) == kHighsInf) {
    if (std::fabs(v1) == kHighsInf) {
      rel_diff = 0;
    } else {
      rel_diff = kHighsInf;
    }
  } else {
    if (std::fabs(v1) == kHighsInf) {
      rel_diff = kHighsInf;
    } else {
      rel_diff = std::fabs(v1 - v0) / std::max(1.0, std::fabs(den));
    }
  }
  return rel_diff;
}

void HighsMipSolverData::updatePrimalDualIntegral(const double from_lower_bound,
                                                  const double to_lower_bound,
                                                  const double from_upper_bound,
                                                  const double to_upper_bound,
                                                  const bool check_bound_change,
                                                  const bool check_prev_data) {
  // Parameters to updatePrimalDualIntegral are lower and upper bounds
  // before/after a change
  //
  // updatePrimalDualIntegral should only be called when there is a
  // change in one of the bounds, except when the final update is
  // made, in which case the bounds must NOT have changed. By default,
  // a check for some bound change is made, unless check_bound_change
  // is false, in which case there is a check for unchanged bounds.
  //
  HighsPrimaDualIntegral& pdi = this->primal_dual_integral;
  // HighsPrimaDualIntegral struct contains the following data
  //
  // * value: Current value of the P-D integral
  //
  // * prev_lb: Value of lb that was computed from to_lower_bound in
  //   the previous call. Used as a check that the value of lb
  //   computed from from_lower_bound in this call is equal - to
  //   within bound_change_tolerance. If not true, then a change in lb
  //   has been missed. Only for checking/debugging
  //
  // * prev_ub: Ditto for upper_bound. Only for checking/debugging
  //
  // * prev_gap: Ditto for gap. Only for checking/debugging
  //
  // * prev_time: Used to determine the time spent at the previous gap

  double from_lb;
  double from_ub;
  const double from_gap =
      this->limitsToGap(from_lower_bound, from_upper_bound, from_lb, from_ub);
  double to_lb;
  double to_ub;
  const double to_gap =
      this->limitsToGap(to_lower_bound, to_upper_bound, to_lb, to_ub);

  const double lb_difference = possInfRelDiff(from_lb, to_lb, to_lb);
  const double ub_difference = possInfRelDiff(from_ub, to_ub, to_ub);
  const double bound_change_tolerance = 0;
  const bool bound_change = lb_difference > bound_change_tolerance ||
                            ub_difference > bound_change_tolerance;

  if (check_bound_change) {
    if (!bound_change) {
      if (from_lower_bound == to_lower_bound &&
          from_upper_bound == to_upper_bound) {
        const double lower_bound_difference =
            possInfRelDiff(from_lower_bound, to_lower_bound, to_lower_bound);
        const double upper_bound_difference =
            possInfRelDiff(from_upper_bound, to_upper_bound, to_upper_bound);
        assert(bound_change);
      }
    }
  } else {
    if (bound_change) {
      if (from_lower_bound != to_lower_bound ||
          from_upper_bound != to_upper_bound) {
        const double lower_bound_difference =
            possInfRelDiff(from_lower_bound, to_lower_bound, to_lower_bound);
        const double upper_bound_difference =
            possInfRelDiff(from_upper_bound, to_upper_bound, to_upper_bound);
        assert(!bound_change);
      }
    }
  }
  if (pdi.value <= -kHighsInf) {
    // First call, so zero the P-D integral and no housekeeping to
    // test
    pdi.value = 0;
    pdi.prev_gap = 1.0;
  } else if (check_prev_data) {
    // updatePrimalDualIntegral has been called previously, so can
    // test housekeeping, except after restart
    //
    // These housekeeping tests check that the previous saved
    // lower/upper bounds and gap are very close to the "from"
    // lower/upper bounds and corresponding gap. They are usually
    // identical, but rounding error can occur when passing through
    // reset, when the old/new offsets are added/subtracted from the
    // bounds due to changes in offset during presolve.
    const double lb_inconsistency =
        possInfRelDiff(from_lb, pdi.prev_lb, pdi.prev_lb);
    const bool lb_consistent = lb_inconsistency < 1e-12;
    const double ub_inconsistency =
        possInfRelDiff(from_ub, pdi.prev_ub, pdi.prev_ub);
    const bool ub_consistent = ub_inconsistency < 1e-12;
    const double gap_inconsistency =
        possInfRelDiff(from_gap, pdi.prev_gap, 1.0);
    const bool gap_consistent = gap_inconsistency < 1e-12;
    assert(lb_consistent);
    assert(ub_consistent);
    assert(gap_consistent);
  }
  // Update the P-D integral using the gap capped at 1, so an infinite
  // gap (no incumbent, no lower bound, or gap bigger than 1)
  // contributes 1
  double time = mipsolver.timer_.read();
  double time_diff = time - pdi.prev_time;
  assert(time_diff >= 0);
  pdi.value += time_diff * std::min(pdi.prev_gap, 1.0);
  pdi.prev_time = time;
  pdi.prev_lb = to_lb;
  pdi.prev_ub = to_ub;
  pdi.prev_gap = to_gap;
}

void HighsPrimaDualIntegral::initialise() { this->value = -kHighsInf; }

void HighsTerminator::clear() {
  this->num_instance = 0;
  this->my_instance = kNoThreadInstance;
  this->record = nullptr;
}

void HighsTerminator::initialise(HighsInt num_instance_, HighsInt my_instance_,
                                 HighsModelStatus* record_) {
  this->clear();
  this->num_instance = num_instance_;
  this->my_instance = my_instance_;
  this->record = record_;
}

HighsInt HighsTerminator::concurrency() const { return this->num_instance; }

void HighsTerminator::terminate() {
  assert(this->record);
  assert(this->my_instance < this->num_instance);
  this->record[this->my_instance] = HighsModelStatus::kHighsInterrupt;
}

HighsModelStatus HighsTerminator::terminationStatus() const {
  assert(this->record);
  for (HighsInt instance = 0; instance < this->num_instance; instance++) {
    if (this->record[instance] != HighsModelStatus::kNotset)
      return this->record[instance];
  }
  return HighsModelStatus::kNotset;
}

void HighsTerminator::report(const HighsLogOptions& log_options) const {
  highsLogUser(log_options, HighsLogType::kInfo, "\nTerminator:        ");
  for (HighsInt instance = 0; instance < this->num_instance; instance++)
    highsLogUser(log_options, HighsLogType::kInfo, " %20d",
                 int(this->record[instance]));
  highsLogUser(log_options, HighsLogType::kInfo, "\n");
}
