#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <thread>

#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "mip/HighsBoxSearch.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsConflictPool.h"
#include "mip/HighsDynamicRowMatrix.h"
#include "mip/HighsImplications.h"
#include "mip/HighsLanes.h"
#include "mip/HighsLpProof.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsNodeLp.h"
#include "mip/HighsNodeLpHook.h"
#include "mip/HighsSearchControl.h"
#include "mip/HighsTransformedLp.h"
#include "util/HFactor.h"
#include "util/HighsRandom.h"

const bool dev_run = false;
const double double_equal_tolerance = 1e-5;

bool objectiveOk(const double optimal_objective,
                 const double require_optimal_objective,
                 const bool dev_run = false);

bool solutionOk(const std::vector<double> optimal_solution,
                const std::vector<double> require_optimal_solution,
                const double feasibility_tolerance);

void solve(Highs& highs, const HighsModelStatus require_model_status,
           std::string presolve);
void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const double require_optimal_objective = 0,
           const double require_iteration_count = -1);
void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const std::vector<double> optimal_solution);
void distillationMIP(Highs& highs);
void rowlessMIP(Highs& highs);
void rowlessMIP1(Highs& highs);
void rowlessMIP2(Highs& highs);

TEST_CASE("MIP-distillation", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  distillationMIP(highs);

  highs.resetThreadScheduler(true);
}

// Fails but the cases work separately in
// MIP-rowless-1 and
// MIP-rowless-2 below
// TEST_CASE("MIP-rowless", "[highs_test_mip_solver]") {
//   Highs highs;
//   if (!dev_run) highs.setOptionValue("output_flag", false);
//   rowlessMIP(highs);
// }

TEST_CASE("MIP-rowless-1", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  rowlessMIP1(highs);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-rowless-2", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  rowlessMIP2(highs);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-solution-limit", "[highs_test_mip_solver]") {
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);

  highs.setOptionValue("presolve", kHighsOffString);
  if (dev_run) highs.setOptionValue("log_dev_level", 1);

  // Test for kSolutionLimit with mip_max_nodes
  highs.setOptionValue("mip_max_nodes", 0);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_nodes", kHighsIInf);
  highs.clearSolver();

  // Test for kSolutionLimit with mip_max_leaves
  highs.setOptionValue("mip_max_leaves", 0);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_leaves", kHighsIInf);
  highs.clearSolver();

  // Test for kSolutionLimit with mip_max_improving_sols
  highs.setOptionValue("mip_max_improving_sols", 1);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_improving_sols", kHighsIInf);
  highs.clearSolver();

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-integrality", "[highs_test_mip_solver]") {
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/avgas.mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  highs.run();
  highs.readModel(filename);
  const HighsLp& lp = highs.getLp();
  const HighsInfo& info = highs.getInfo();
  vector<HighsVarType> integrality;
  integrality.resize(lp.num_col_);
  HighsInt from_col0 = 0;
  HighsInt to_col0 = 2;
  HighsInt from_col1 = 5;
  HighsInt to_col1 = 7;
  HighsInt num_set_entries = 6;
  vector<HighsInt> set;
  set.push_back(0);
  set.push_back(7);
  set.push_back(1);
  set.push_back(5);
  set.push_back(2);
  set.push_back(6);
  vector<HighsInt> mask;
  mask.assign(lp.num_col_, 0);
  for (HighsInt ix = 0; ix < num_set_entries; ix++) {
    HighsInt iCol = set[ix];
    mask[iCol] = 1;
    integrality[ix] = HighsVarType::kInteger;
  }
  REQUIRE(highs.changeColsIntegrality(from_col0, to_col0, integrality.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.changeColsIntegrality(from_col1, to_col1, integrality.data()) ==
          HighsStatus::kOk);
  if (dev_run) {
    highs.setOptionValue("log_dev_level", 3);
  } else {
    highs.setOptionValue("output_flag", false);
  }
  if (dev_run) highs.writeModel("");
  highs.setOptionValue("mip_small_tree", false);
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  double optimal_objective = info.objective_function_value;
  if (dev_run) printf("Objective = %g\n", optimal_objective);

  // mip_node_count is always int64_t, so the following should be an
  // error depending on whether HIGHSINT64 is set
  HighsInt mip_node_count_int;
  HighsStatus required_return_status = HighsStatus::kError;
#ifdef HIGHSINT64
  required_return_status = HighsStatus::kOk;
#endif
  REQUIRE(highs.getInfoValue("mip_node_count", mip_node_count_int) ==
          required_return_status);
  int64_t mip_node_count;
  REQUIRE(highs.getInfoValue("mip_gap", mip_node_count) == HighsStatus::kError);
  REQUIRE(highs.getInfoValue("mip_node_count", mip_node_count) ==
          HighsStatus::kOk);
  REQUIRE(mip_node_count == 1);

  highs.clearModel();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  REQUIRE(highs.changeColsIntegrality(num_set_entries, set.data(),
                                      integrality.data()) == HighsStatus::kOk);
  if (dev_run) highs.writeModel("");
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  REQUIRE(info.objective_function_value == optimal_objective);

  integrality.assign(lp.num_col_, HighsVarType::kContinuous);
  for (HighsInt ix = 0; ix < num_set_entries; ix++) {
    HighsInt iCol = set[ix];
    integrality[iCol] = HighsVarType::kInteger;
  }

  highs.clearModel();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  REQUIRE(highs.changeColsIntegrality(mask.data(), integrality.data()) ==
          HighsStatus::kOk);
  if (dev_run) highs.writeModel("");
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  if (dev_run) highs.writeSolution("", kSolutionStyleRaw);
  REQUIRE(info.objective_function_value == optimal_objective);

  REQUIRE(info.mip_node_count == 1);
  REQUIRE(fabs(info.mip_dual_bound + 6) < double_equal_tolerance);
  REQUIRE(std::fabs(info.mip_gap) < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-clear-integrality", "[highs_test_mip_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  REQUIRE(highs.getLp().integrality_.size() > 0);
  highs.clearIntegrality();
  REQUIRE(highs.getLp().integrality_.size() == 0);
}

TEST_CASE("MIP-nmck", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-3, -2, -1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {inf, inf, 1};
  lp.row_lower_ = {-inf, 12};
  lp.row_upper_ = {7, 12};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 4, 1, 2, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.setOptionValue("highs_debug_level", kHighsDebugLevelCheap);
  if (dev_run) highs.setOptionValue("log_dev_level", 2);
  HighsStatus return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);
  if (dev_run) highs.writeInfo("");
  const HighsInfo& info = highs.getInfo();
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.max_primal_infeasibility == 0);
  REQUIRE(info.sum_primal_infeasibilities == 0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-maximize", "[highs_test_mip_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  // Add an offset to make sure this is handled correctly
  double offset = -20;
  lp.offset_ = offset;
  optimal_objective += offset;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();
  const HighsOptions& options = highs.getOptions();
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  // Turn the problem into a maximization
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) lp.col_cost_[iCol] *= -1;
  lp.offset_ *= -1;
  optimal_objective *= -1;
  lp.sense_ = ObjSense::kMaximize;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  highs.setOptionValue("solve_relaxation", true);
  optimal_objective = -11.2;
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  highs.setOptionValue("solve_relaxation", false);

  // Now test with a larger problem
  const bool use_avgas = true;
  const std::string model = use_avgas ? "avgas" : "dcmulti";
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  highs.readModel(filename);
  optimal_objective = use_avgas ? -6.0 : 188182;
  offset = 0;  // 5;
  optimal_objective += offset;
  lp = highs.getLp();
  lp.offset_ = offset;
  // Turn the model into a maximization MIP
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    lp.col_cost_[iCol] *= -1;
    if (use_avgas) lp.integrality_.push_back(HighsVarType::kInteger);
  }
  lp.offset_ *= -1;
  optimal_objective *= -1;
  lp.sense_ = ObjSense::kMaximize;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_rel_gap", 0.0);

  REQUIRE(highs.run() == HighsStatus::kOk);
  if (dev_run) {
    printf("optimal_objective =             %11.4g\n", optimal_objective);
    printf("info.objective_function_value = %11.4g\n",
           info.objective_function_value);
    printf("info.mip_dual_bound =           %11.4g\n", info.mip_dual_bound);
    printf("info.mip_gap =                  %11.4g\n", info.mip_gap);
  }
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-unbounded", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  HighsStatus return_status;
  HighsModelStatus model_status;
  // One-variable unbounded MIP from SciPy HiGHS MIP wrapper #28
  lp.num_col_ = 1;
  lp.num_row_ = 0;
  lp.col_cost_ = {-1};
  lp.col_lower_ = {0};
  lp.col_upper_ = {inf};
  lp.integrality_ = {HighsVarType::kInteger};

  bool use_presolve = false;
  HighsModelStatus require_model_status;
  for (HighsInt k = 0; k < 2; k++) {
    if (use_presolve) {
      // With use_presolve = true, MIP solver returns
      // HighsModelStatus::kUnboundedOrInfeasible from presolve
      highs.setOptionValue("presolve", kHighsOnString);
      require_model_status = HighsModelStatus::kUnboundedOrInfeasible;
    } else {
      // With use_presolve = false, MIP solver returns
      // HighsModelStatus::kUnbounded, because the all-zeros trivial
      // heuristic finds a feasible point
      //
      // Feasibility jump appears to find one before the all-zeros
      // trivial heuristic
      highs.setOptionValue("presolve", kHighsOffString);
      require_model_status = HighsModelStatus::kUnbounded;
    }
    return_status = highs.passModel(lp);
    REQUIRE(return_status == HighsStatus::kOk);

    return_status = highs.run();
    REQUIRE(return_status == HighsStatus::kOk);

    model_status = highs.getModelStatus();
    REQUIRE(model_status == require_model_status);

    // Second time through loop is with presolve
    use_presolve = true;
  }
  // Two-variable problem that is also primal unbounded as an LP, but
  // primal infeasible as a MIP.
  //
  // min -x subject to x+2y>=1, x>=0; 1/4 <= y <= 3/4; y\in{0,1}
  //
  // First the LP - unbounded
  lp.clear();
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 0};
  lp.col_lower_ = {0, 0.25};
  lp.col_upper_ = {inf, 0.75};
  lp.row_lower_ = {1};
  lp.row_upper_ = {inf};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  use_presolve = false;
  for (HighsInt k = 0; k < 2; k++) {
    if (use_presolve) {
      // With use_presolve = true, LP solver returns
      // HighsModelStatus::kUnbounded because it solves the LP after
      // presolve has returned
      highs.setOptionValue("presolve", kHighsOnString);
      require_model_status = HighsModelStatus::kUnbounded;
    } else {
      // With use_presolve = false, LP solver returns
      // HighsModelStatus::kUnbounded
      highs.setOptionValue("presolve", kHighsOffString);
      require_model_status = HighsModelStatus::kUnbounded;
    }

    return_status = highs.passModel(lp);
    REQUIRE(return_status == HighsStatus::kOk);

    return_status = highs.run();
    REQUIRE(return_status == HighsStatus::kOk);

    model_status = highs.getModelStatus();
    REQUIRE(model_status == require_model_status);

    // Second time through loop is with presolve
    use_presolve = true;
  }

  // Now as a MIP - infeasible
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  // With(out) presolve, Highs::processedBoundsFindsInfeasibility()
  // performs inward integer rounding of [0.25, 0.75] to [1, 0] so
  // identifes infeasiblility. Hence MIP solver returns
  // HighsModelStatus::kInfeasible

  return_status = highs.passModel(lp);
  REQUIRE(return_status == HighsStatus::kOk);

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-od", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 0;
  lp.col_cost_ = {-2};
  lp.col_lower_ = {-inf};
  lp.col_upper_ = {1.5};
  lp.integrality_ = {HighsVarType::kInteger};
  double required_objective_value = -2;
  double required_x0_value = 1;

  const HighsInfo& info = highs.getInfo();
  const HighsSolution& solution = highs.getSolution();

  HighsStatus return_status = highs.passModel(lp);
  REQUIRE(return_status == HighsStatus::kOk);

  if (dev_run) {
    printf("One variable unconstrained MIP: model\n");
    highs.writeModel("");
  }

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  const HighsInt style = kSolutionStylePretty;
  if (dev_run) {
    printf("One variable unconstrained MIP: solution\n");
    highs.writeSolution("", style);
  }

  HighsModelStatus model_status = highs.getModelStatus();

  REQUIRE(model_status == HighsModelStatus::kOptimal);
  REQUIRE(fabs(info.objective_function_value - required_objective_value) <
          double_equal_tolerance);
  REQUIRE(fabs(solution.col_value[0] - required_x0_value) <
          double_equal_tolerance);

  highs.changeColBounds(0, -2, 2);

  if (dev_run) {
    printf("After changing bounds: model\n");
    highs.writeModel("");
  }

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  model_status = highs.getModelStatus();

  if (dev_run) {
    printf("After changing bounds: solution\n");
    highs.writeSolution("", style);
  }

  required_objective_value = -4;
  required_x0_value = 2;
  REQUIRE(model_status == HighsModelStatus::kOptimal);
  REQUIRE(fabs(info.objective_function_value - required_objective_value) <
          double_equal_tolerance);
  REQUIRE(fabs(solution.col_value[0] - required_x0_value) <
          double_equal_tolerance);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-infeasible-start", "[highs_test_mip_solver]") {
  HighsSolution sol;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const HighsModelStatus& model_status = highs.getModelStatus();
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1.5, 1.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  const double rhs = 4.0;
  const double delta = 0.99;
  lp.row_lower_ = {rhs - delta, rhs + delta};
  lp.row_upper_ = {rhs - delta, rhs + delta};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 2, 2, 1};

  highs.passModel(lp);

  sol.col_value = {1, 1};
  highs.setSolution(sol);
  //  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
  //  HighsStatus::kOk);
  highs.run();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  // Stefan's example
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/infeasible-mip1.mps";

  highs.readModel(filename);
  sol.col_value = {75, 0, 275, 300, 300, 0, 0, 0, 50, 0, 0,
                   1,  0, 1,   1,   1,   0, 0, 0, 1,  0, 0};
  highs.setSolution(sol);
  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
          HighsStatus::kOk);
  highs.run();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("get-integrality", "[highs_test_mip_solver]") {}

TEST_CASE("MIP-bounds", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string test_mps = test_name + ".mps";
  // Introduced due to #1325 observing that LI and UI are needed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, 2, 2, 2};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  const double rhs = 10.99;
  lp.row_lower_ = {rhs, rhs, rhs};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4, 5, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.passModel(lp);
  highs.run();
  const double obj0 = highs.getObjectiveValue();
  if (dev_run) printf("Optimum at first run: %g\n", obj0);
  // now write out to MPS and load again
  highs.writeModel(test_mps);
  highs.readModel(test_mps);
  highs.run();
  const double obj1 = highs.getObjectiveValue();
  if (dev_run)
    printf("Optimum at second run (after writing and loading again): %g\n",
           obj1);
  REQUIRE(obj0 == obj1);
  std::remove(test_mps.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-get-saved-solutions", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string solution_file = test_name + ".sol";
  const std::string model = "flugpl";
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_improving_solution_save", true);
  highs.setOptionValue("mip_improving_solution_report_sparse", true);
  highs.setOptionValue("mip_improving_solution_file", solution_file);
  highs.readModel(model_file);
  highs.run();
  const std::vector<HighsObjectiveSolution> saved_objective_and_solution =
      highs.getSavedMipSolutions();
  const HighsInt num_saved_solution = saved_objective_and_solution.size();
  REQUIRE(num_saved_solution > 0);
  const HighsInt last_saved_solution = num_saved_solution - 1;
  REQUIRE(saved_objective_and_solution[last_saved_solution].objective ==
          highs.getInfo().objective_function_value);
  for (HighsInt iCol = 0; iCol < highs.getLp().num_col_; iCol++)
    REQUIRE(saved_objective_and_solution[last_saved_solution].col_value[iCol] ==
            highs.getSolution().col_value[iCol]);
  std::remove(solution_file.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-objective-target", "[highs_test_mip_solver]") {
  const double egout_optimal_objective = 568.1007;
  const double egout_objective_target = 610;
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/egout.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("objective_target", egout_objective_target);
  highs.readModel(filename);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kObjectiveTarget);
  REQUIRE(highs.getInfo().objective_function_value > egout_optimal_objective);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-max-offset-test", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/egout.mps";
  const double offset = 100;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.readModel(filename);
  highs.run();
  const double og_optimal_objective = highs.getInfo().objective_function_value;
  HighsLp lp = highs.getLp();
  lp.offset_ = offset;
  highs.passModel(lp);
  highs.run();
  const double offset_optimal_objective =
      highs.getInfo().objective_function_value;
  REQUIRE(objectiveOk(offset + og_optimal_objective, offset_optimal_objective,
                      dev_run));

  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) lp.col_cost_[iCol] *= -1;
  lp.offset_ *= -1;
  lp.sense_ = ObjSense::kMaximize;
  highs.passModel(lp);
  highs.run();
  const double max_offset_optimal_objective =
      highs.getInfo().objective_function_value;
  REQUIRE(objectiveOk(max_offset_optimal_objective, -offset_optimal_objective,
                      dev_run));

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-get-saved-solutions-presolve", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string solution_file = test_name + ".sol";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_improving_solution_save", true);
  highs.setOptionValue("mip_improving_solution_report_sparse", true);
  highs.setOptionValue("mip_improving_solution_file", solution_file);
  // #1724: Add row to the example so that solution is non-zero
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  highs.passModel(lp);
  highs.run();
  const std::vector<HighsObjectiveSolution> saved_objective_and_solution =
      highs.getSavedMipSolutions();
  const HighsInt num_saved_solution = saved_objective_and_solution.size();
  REQUIRE(num_saved_solution == 1);
  const HighsInt last_saved_solution = num_saved_solution - 1;
  REQUIRE(saved_objective_and_solution[last_saved_solution].objective ==
          highs.getInfo().objective_function_value);
  for (HighsInt iCol = 0; iCol < highs.getLp().num_col_; iCol++)
    REQUIRE(saved_objective_and_solution[last_saved_solution].col_value[iCol] ==
            highs.getSolution().col_value[iCol]);
  std::remove(solution_file.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("IP-infeasible-unbounded", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  double delta = 0.2;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {-1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  highs.setOptionValue("presolve", kHighsOffString);
  for (HighsInt k = 0; k < 2; k++) {
    for (HighsInt l = 0; l < 2; l++) {
      if (l == 0) {
        // Infeasible
        lp.col_lower_ = {0, delta};
        lp.col_upper_ = {kHighsInf, 1 - delta};
      } else {
        // Unbounded
        lp.col_lower_ = {0, -delta};
        lp.col_upper_ = {kHighsInf, 1 + delta};
      }
      // Solve
      highs.passModel(lp);
      highs.run();
      HighsModelStatus required_model_status;
      if (k == 0) {
        // Presolve off
        if (l == 0) {
          // MIP solver proves infeasiblilty
          required_model_status = HighsModelStatus::kInfeasible;
        } else {
          // Relaxation is unbounded, but origin is feasible
          required_model_status = HighsModelStatus::kUnbounded;
        }
      } else {
        // Presolve on
        if (l == 0) {
          // Inward integer rounding proves infeasiblilty
          required_model_status = HighsModelStatus::kInfeasible;
        } else {
          // Presolve identifies primal infeasible or unbounded
          required_model_status = HighsModelStatus::kUnboundedOrInfeasible;
        }
      }
      if (dev_run)
        printf(
            "For k = %d and l = %d, original bounds on col 1 are [%g, %g]: "
            "model status is \"%s\" and required status is \"%s\"\n",
            int(k), int(l), lp.col_lower_[1], lp.col_upper_[1],
            highs.modelStatusToString(highs.getModelStatus()).c_str(),
            highs.modelStatusToString(required_model_status).c_str());
      REQUIRE(highs.getModelStatus() == required_model_status);
    }
    highs.setOptionValue("presolve", kHighsOnString);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("IP-with-fract-bounds-no-presolve", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  // No presolve
  highs.setOptionValue("presolve", kHighsOffString);

  // IP without constraints and fractional bounds on variables
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -2, 3};
  lp.col_lower_ = {2.5, 2.5, 2.5};
  lp.col_upper_ = {6.5, 5.5, 7.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};

  // Solve
  highs.passModel(lp);
  highs.run();

  // Check status and optimal objective value
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(objectiveOk(highs.getInfo().objective_function_value, 2.0, dev_run));

  // Fix an integer variable to a fractional value
  lp.col_upper_[0] = 2.5;

  // Solve again
  highs.passModel(lp);
  highs.run();

  // Infeasible
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

/*

TEST_CASE("MIP-2084", "[highs_test_mip_solver]") {
// To be used to debug #2084
  Highs h;
  // No presolve
  h.setOptionValue("output_flag", dev_run);

  // Minimize
  //   3x + y
  // Subject to
  //   47x + 19y = 10000000002226
  //   23x + 57y = 10000000013254
  // General
  //   x y
  // End

  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {3, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {10000000002226, 10000000013254};
  lp.row_upper_ = {10000000002226, 10000000013254};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {47, 23, 19, 57};

  // Solve
  h.passModel(lp);
  h.setOptionValue("presolve", kHighsOffString);
  h.run();
  HighsModelStatus require_model_status = h.getModelStatus();
  if (dev_run)
    printf("Solution is [%24.18g, %24.18g] with status %s\n",
           h.getSolution().col_value[0], h.getSolution().col_value[1],
           h.modelStatusToString(require_model_status).c_str());

  h.clearSolver();

  h.setOptionValue("presolve", "on");
  h.run();
  HighsModelStatus model_status = h.getModelStatus();
  if (dev_run)
    printf("Solution is [%24.18g, %24.18g] with status %s\n",
           h.getSolution().col_value[0], h.getSolution().col_value[1],
           h.modelStatusToString(model_status).c_str());
  REQUIRE(model_status == require_model_status);
}
*/

bool objectiveOk(const double optimal_objective,
                 const double require_optimal_objective, const bool dev_run) {
  double error = std::fabs(optimal_objective - require_optimal_objective) /
                 std::max(1.0, std::fabs(require_optimal_objective));
  bool error_ok = error < 1e-10;
  if (!error_ok && dev_run)
    printf("Objective is %g but require %g (error %g)\n", optimal_objective,
           require_optimal_objective, error);
  return error_ok;
}

bool solutionOk(const std::vector<double> optimal_solution,
                const std::vector<double> require_optimal_solution,
                const double feasibility_tolerance) {
  if (optimal_solution.size() != require_optimal_solution.size()) return false;
  HighsInt num_col = optimal_solution.size();
  for (HighsInt iCol = 0; iCol < num_col; iCol++)
    if (std::fabs(require_optimal_solution[iCol] - optimal_solution[iCol]) >
        feasibility_tolerance)
      return false;
  return true;
}

void solve(Highs& highs, const HighsModelStatus require_model_status,
           std::string presolve) {
  REQUIRE(highs.setOptionValue(kPresolveString, presolve) == HighsStatus::kOk);

  // start from scratch, so that a solution of a previous solve isn't used as a
  // start solution, and the solver data remain available after the solve
  REQUIRE(highs.clearSolver() == HighsStatus::kOk);

  REQUIRE(highs.run() == (require_model_status == HighsModelStatus::kSolveError
                              ? HighsStatus::kError
                              : HighsStatus::kOk));

  REQUIRE(highs.getModelStatus() == require_model_status);

  REQUIRE(highs.resetOptions() == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const double require_optimal_objective,
           const double require_iteration_count) {
  solve(highs, require_model_status, presolve);
  if (require_model_status == HighsModelStatus::kOptimal)
    REQUIRE(objectiveOk(highs.getInfo().objective_function_value,
                        require_optimal_objective, dev_run));
}

void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const std::vector<double> require_optimal_solution) {
  // get the tolerance before solve() resets the options
  const double mip_feasibility_tolerance =
      highs.getOptions().mip_feasibility_tolerance;
  solve(highs, require_model_status, presolve);
  if (require_model_status == HighsModelStatus::kOptimal)
    REQUIRE(solutionOk(highs.getSolution().col_value, require_optimal_solution,
                       mip_feasibility_tolerance));
}

void distillationMIP(Highs& highs) {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve doesn't reduce the LP
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

void rowlessMIP(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

void rowlessMIP1(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  // solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

void rowlessMIP2(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  // solve(highs, kHighsOnString, require_model_status, optimal_objective);
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2122", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/2122.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -187612.944194;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2171", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/2171.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -22375.7585461;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2204", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2204.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 6.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("zi-round-and-shifting-heuristics", "[highs_test_mip_solver]") {
  std::string model_file = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // Enable both heuristics
  highs.setOptionValue("mip_heuristic_run_zi_round", true);
  highs.setOptionValue("mip_heuristic_run_shifting", true);
  highs.readModel(model_file);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 82.19999924;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("no-analytic-centre", "[highs_test_mip_solver]") {
  // Issue #3761: switching off mip_find_analytic_centre means the analytic
  // centre is not computed
  std::string model_file = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_find_analytic_centre", false);
  highs.readModel(model_file);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 82.19999924;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("analytic-centre-error", "[highs_test_mip_solver]") {
  auto checkOptimum = [&](const HighsLp& lp, const double optimum,
                          const double tolerance = 1e-3) {
    for (HighsInt seed = 0; seed < 20; ++seed) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      h.setOptionValue("random_seed", seed);
      h.setOptionValue("mip_rel_gap", 0);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
              tolerance);
    }
  };

  // The only optimum has x5 at -4.4999999125, between its bounds of -4.5 and
  // -4.4999999. The interior point solver puts x5 3.7e-7 below the lower bound.
  // That counted as sitting at the bound, so x5 was fixed there, a cut then
  // rounded off the optimum, and the model ended one unit higher for six of
  // these seeds. The second model is the first with x4 and the sides moved by
  // a whole number. HiGHS 1.16.1 gets that one wrong too
  struct Shifted {
    double lower4;
    double side0;
    double side1;
    double side2;
  };
  for (const Shifted& shifted :
       {Shifted{-730942, 6619144.2697778374, 26224186226.0467509654,
                -44715377.101},
        Shifted{-7309411, 66088504.0297778375, 26251157948.9467509654,
                -447153218.176}}) {
    HighsLp lp;
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = {-1, 0, -1, 2, 0, -1, -23};
    lp.col_lower_ = {0, 0, 0, 0, shifted.lower4, -4.5, 348};
    lp.col_upper_ = {1, 1, 1, 1, shifted.lower4 + 1, -4.4999999, 349};
    lp.integrality_.assign(5, HighsVarType::kInteger);
    lp.integrality_.resize(7, HighsVarType::kContinuous);
    lp.row_lower_ = {shifted.side0, -kHighsInf, shifted.side2};
    lp.row_upper_ = {shifted.side0, shifted.side1, kHighsInf};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 5, 7, 11};
    lp.a_matrix_.index_ = {1, 2, 3, 4, 5, 4, 6, 0, 1, 2, 4};
    lp.a_matrix_.value_ = {8.13,     -0.34, 4.34,  -9.04, -2539, -4.1,
                           75294000, -70,   -58.8, 70,    61.175};
    checkOptimum(lp, -8005.26645508757);
  }

  // min x18 - 35421.466697 with x18 and x19 as slacks of the rows 3 and 4. The
  // sides of up to 9.2e6 allow the interior point solver a large error, and it
  // measures its gap against the constant in the objective. So it puts x0 at
  // -0.03. That counted as sitting at 0, x0 was fixed there, and the model
  // ended as infeasible for most seeds, although x0 = 1 has solutions. HiGHS
  // 1.16.1 has the same error
  HighsLp lp;
  lp.num_col_ = 20;
  lp.num_row_ = 8;
  lp.offset_ = -35421.466697;
  lp.col_cost_.assign(20, 0);
  lp.col_cost_[18] = 1;
  lp.col_lower_.assign(20, 0);
  lp.col_upper_ = {1, 1, 5, 5, 5, 1, 5, 1, 1,         1,
                   1, 1, 1, 1, 1, 1, 1, 1, kHighsInf, kHighsInf};
  lp.integrality_.assign(20, HighsVarType::kInteger);
  for (const HighsInt col : {8, 18, 19})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, 564,     -919992,    677.94,
                   439630.5,   42972.6, -kHighsInf, -9199800.0013};
  lp.row_upper_ = {-459996.53, 564,     kHighsInf, 677.94,
                   439630.5,   42972.6, -919993,   kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 12, 15, 25, 35, 45, 48, 52};
  lp.a_matrix_.index_ = {0, 1,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,
                         2, 8,  2,  3,  4,  6,  7,  8,  11, 14, 16, 18, 2,
                         3, 4,  6,  7,  10, 11, 13, 14, 19, 2,  4,  5,  6,
                         7, 10, 11, 13, 14, 16, 0,  2,  8,  0,  1,  2,  8};
  lp.a_matrix_.value_ = {
      1,     2,     -1e6,   18,    56,   80,      12,    108,   180,
      108,   186,   94,     2,     2,    -2e6,    64,    85,    61,
      65,    21,    -1,     93,    84,   12,      10,    41334, 38730,
      54567, 13845, 8876.8, 89787, 7635, 2046.7,  39393, -10,   648.2,
      9954,  8143,  2139,   1778,  7368, 1408,    2056,  5640,  7849,
      1,     2,     -2e6,   20,    120,  19.9999, -2e7};
  checkOptimum(lp, -35417.026697);

  // min 9 a + 7 b - 8.7 c + 5 e,  6.2e6 a + 9.575e6 c + 9.046e6 d - e = 0
  // The second row is -4 times the first, and the third is the first, apart
  // from terms of 8e-6 and 24e-6. The first and the third row give b >= 1. The
  // interior point solver doesn't see terms that small next to those of 4e7, so
  // it puts b at 0. b was fixed there, and the model ended as infeasible
  lp.clear();
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {9, 7, -8.7, 0, 5};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 1, 1, 1, 49600000};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {0, -8e-6, 8e-6};
  lp.row_upper_ = {0, -8e-6, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 9, 14};
  lp.a_matrix_.index_ = {0, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {
      6.2e6, 9.575e6,          9.046e6,          -1, -24800000.000008,
      8e-6,  -38300000.000008, -36184000.000024, 4,  6.2e6,
      8e-6,  9.575e6,          9.046e6,          -1};
  checkOptimum(lp, 78875007.3);

  // min -x0 - 5 x1. The second row is 7 times the first, apart from the terms
  // 5e-5 x1 and -9e-9 x2, so x1 = -3 + 1.8e-4 x2. With x0 = 1, x2 can be 0.3.
  // The other rows only keep presolve from solving the model. Presolve scales
  // x1 to a range of 9.5e-7. IPX moved it onto its lower bound, as it does with
  // any variable within 1e-9 of a bound. x1 was fixed at -3, and the model
  // ended at 14 for half of the seeds
  lp.clear();
  lp.num_col_ = 14;
  lp.num_row_ = 5;
  lp.col_cost_.assign(14, 0);
  lp.col_cost_[0] = -1;
  lp.col_cost_[1] = -5;
  lp.col_lower_.assign(14, 0);
  lp.col_lower_[1] = -3;
  lp.col_upper_.assign(14, 1);
  lp.integrality_.assign(14, HighsVarType::kInteger);
  for (const HighsInt col : {1, 2, 3})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, -0.00015, 203, 283, 219};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 17, 27, 37};
  lp.a_matrix_.index_ = {0,  2,  3,  0,  1, 2, 3, 4,  5,  6,  7,  8,  9,
                         10, 11, 12, 13, 4, 5, 6, 7,  8,  9,  10, 11, 12,
                         13, 4,  5,  6,  7, 8, 9, 10, 11, 12, 13};
  lp.a_matrix_.value_ = {-9,   30, 8.5, -63, 5e-5, 209.999999991,
                         59.5, 12, 74,  40,  73,   38,
                         98,   37, 42,  88,  59,   77,
                         91,   24, 27,  36,  91,   33,
                         46,   85, 56,  74,  3,    27,
                         46,   19, 56,  50,  73,   15,
                         83};
  checkOptimum(lp, 13.99973, 1e-5);
}

TEST_CASE("issue-2290", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2290.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -1.6666666666;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2409", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {0.1, 0.1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {-1, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 0.1;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  if (dev_run) printf("Testing that presolve reduces the problem to empty\n");
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kReducedToEmpty);

  if (dev_run)
    printf(
        "\nTesting that with presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.clearSolver();
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  if (dev_run)
    printf(
        "\nTesting that without presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2432", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {-93, 25, 17};
  lp.col_lower_ = {-100, -100, -100};
  lp.col_upper_ = {120, 10, 0};
  lp.row_lower_ = {3994.5, -4878.3, -4930};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-89, -0.1, -8.6, -40.7, 77.2, -6.5, -12, -23.7, 72.78};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -3777.57124352;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  if (dev_run) printf("Testing that presolve reduces the problem\n");
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);

  if (dev_run)
    printf(
        "\nTesting that with presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.clearSolver();
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  if (dev_run)
    printf(
        "\nTesting that without presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("mip-lp-solver-string", "[highs_test_mip_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(kMipLpSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kSimplexString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kIpmString) == HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kError);
#endif

  REQUIRE(h.setOptionValue(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kPdlpString) ==
          HighsStatus::kError);

  REQUIRE(h.setOptionValue(kMipIpmSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kSimplexString) ==
          HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpmString) ==
          HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kError);
#endif

  REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpxString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kPdlpString) ==
          HighsStatus::kError);
}

TEST_CASE("mip-lp-solver", "[highs_test_mip_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  const bool just_hipo_test = false;
  if (!just_hipo_test) {
    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue(kMipLpSolverString, kIpxString) ==
            HighsStatus::kOk);
    REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpxString) ==
            HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
#ifdef HIPO
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
#endif
}

/*

TEST_CASE("mip-sub-solver-time", "[highs_test_mip_solver]") {
  const std::string model = "flugpl";  //"rgn"; //
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("highs_analysis_level", kHighsAnalysisLevelMipTime);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
}
*/

TEST_CASE("mip-time-limit-in-randomized-rounding", "[highs_test_mip_solver]") {
  // Randomized rounding fixes one integer column after another, and propagates
  // after each. The first row holds all binaries, and two columns without an
  // upper bound, so for each binary that is fixed the whole row is read again.
  // This used to go on until the last binary, long after the time limit
  const HighsInt num_binary = 30000;
  const HighsInt num_cover = 100;
  HighsRandom random(1);
  HighsLp lp;
  lp.num_col_ = num_binary + 2;
  lp.num_row_ = 1 + num_cover;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0};
  auto add_column = [&](const double cost, const double upper,
                        const HighsVarType type, const double value) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(type);
    lp.a_matrix_.index_.push_back(0);
    lp.a_matrix_.value_.push_back(value);
    if (type == HighsVarType::kInteger) {
      lp.a_matrix_.index_.push_back(1 + random.integer(num_cover));
      lp.a_matrix_.value_.push_back(1 + random.integer(9));
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
  };
  for (HighsInt iCol = 0; iCol < num_binary; iCol++) {
    const double cost = 1 + random.integer(99);
    add_column(cost, 1, HighsVarType::kInteger, 1 + random.integer(99));
  }
  add_column(0.001, kHighsInf, HighsVarType::kContinuous, 1);
  add_column(0.001, kHighsInf, HighsVarType::kContinuous, -1);
  lp.row_lower_.assign(lp.num_row_, 50);
  lp.row_upper_.assign(lp.num_row_, kHighsInf);
  lp.row_lower_[0] = 0;
  lp.row_upper_[0] = 0;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("time_limit", 1.0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.run();
  // This leaves 4 s for a slow machine
  REQUIRE(highs.getRunTime() < 5);
  highs.resetThreadScheduler(true);
}

TEST_CASE("get-fixed-lp", "[highs_test_mip_solver]") {
  std::string model = "avgas";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  HighsLp fixed_lp;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kError);

  model = "flugpl";
  model_file = std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kError);

  REQUIRE(h.run() == HighsStatus::kOk);
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();

  // Transform the incumbent MIP into the fixed LP
  HighsLp mip = h.getLp();
  std::vector<HighsInt> col_set;
  std::vector<double> fixed_value;
  for (HighsInt iCol = 0; iCol < mip.num_col_; iCol++) {
    if (mip.integrality_[iCol] == HighsVarType::kInteger) {
      col_set.push_back(iCol);
      fixed_value.push_back(solution.col_value[iCol]);
    }
  }
  h.clearIntegrality();
  HighsInt num_set_entries = col_set.size();
  h.changeColsBounds(num_set_entries, col_set.data(), fixed_value.data(),
                     fixed_value.data());
  h.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  // In calling changeColsBounds, the incumbent solution was always
  // cleared, so there was no information from which to construct an
  // advanced basis. Hence simplex starts from a logical basis and
  // requires a positive number of iterations (#2556)
  //
  // Before code to retain solution if changing the bounds and
  // solution remains feasible
  //
  //  REQUIRE(h.getInfo().simplex_iteration_count > 0);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  // Now, passing the MIP solution, there is information from which to
  // construct an advanced basis. In the case of flugpl, this is
  // optimal, so no simplex iterations are required
  h.clearSolver();
  h.setSolution(solution);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  // Now re-load the MIP, re-solve, and get the fixed LP
  REQUIRE(h.passModel(mip) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  // REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
  REQUIRE(objectiveOk(mip_optimal_objective,
                      h.getInfo().objective_function_value, dev_run));

  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kOk);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);

  // Now run from saved solution (without presolve)
  h.clearSolver();
  h.setSolution(solution);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  // Perturb one of the integer variables for code coverage of
  // warning: makes fixed LP of flugpl infeasible
  std::vector<HighsVarType> integrality = h.getLp().integrality_;
  for (HighsInt iCol = 0; iCol < fixed_lp.num_col_; iCol++) {
    if (integrality[iCol] != HighsVarType::kContinuous) {
      solution.col_value[iCol] -= 0.01;
      break;
    }
  }

  REQUIRE(h.run() == HighsStatus::kOk);
  h.setSolution(solution);

  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kWarning);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetThreadScheduler(true);
}

TEST_CASE("get-presolved-mip", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {2, 6, 8};
  lp.row_upper_ = {2, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, -1, 2, 1, 3, -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // Code coverage of highsVarTypeToString for all cases
  HighsLogOptions log_options = h.getOptions().log_options;
  for (HighsInt iVarType = -1;
       iVarType < HighsInt(HighsVarType::kImplicitInteger) + 2; iVarType++)
    highsLogUser(log_options, HighsLogType::kInfo, "Variable type %2d is %s\n",
                 int(iVarType), highsVarTypeToString(iVarType).c_str());
  h.passModel(lp);
  h.presolve();
  // Presolved MIP has an implied integer, so this tests passing such
  HighsLp presolved_lp = h.getPresolvedModel().lp_;
  h.run();
  const double lp_objective_value = h.getObjectiveValue();
  h.passModel(presolved_lp);
  h.run();
  const double presolved_lp_objective_value = h.getObjectiveValue();
  REQUIRE(presolved_lp_objective_value == lp_objective_value);
  h.resetThreadScheduler(true);
}

TEST_CASE("get-fixed-lp-semi", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 3, 1, 2};
  lp.col_lower_ = {0, 0, 1, 1};
  lp.col_upper_ = {1, 1, 3, 5};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kSemiContinuous, HighsVarType::kSemiInteger};
  lp.row_lower_ = {4, 10};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 2, 1, 3, 1, 4, 5, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue(kPresolveString, kHighsOffString);
  // Code coverage of highsVarTypeToString for four main types
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++)
    highsLogUser(h.getOptions().log_options, HighsLogType::kInfo,
                 "Column %d is of type %s\n", int(iCol),
                 highsVarTypeToString(lp.integrality_[iCol]).c_str());
  h.passModel(lp);
  h.run();
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();
  HighsLp fixed_lp;
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kOk);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
  h.resetThreadScheduler(true);
}

TEST_CASE("row-fixed-lp", "[highs_test_mip_solver]") {
  std::string model = "flugpl";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();

  HighsLp lp = h.getLp();
  h.clearIntegrality();
  h.changeRowsBounds(0, lp.num_row_ - 1, solution.row_value.data(),
                     solution.row_value.data());
  h.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().objective_function_value <=
          mip_optimal_objective + double_equal_tolerance);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-2585", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2585.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -175.91;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2173", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2173.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -26770.8075489;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("parallel-mip-determinism", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/bell5.mps";
  HighsInt num_runs = 6;
  std::vector<HighsInt> lp_iters(num_runs);
  for (HighsInt i = 0; i < num_runs; i++) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_rel_gap", 0);
    highs.setOptionValue("threads", 2);
    highs.setOptionValue("parallel", kHighsOnString);
    REQUIRE(highs.setOptionValue("mip_search_simulate_concurrency",
                                 i % 2 == 0) == HighsStatus::kOk);
    highs.readModel(filename);
    const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
    const double optimal_objective = 8966406.491519;
    solve(highs, kHighsOffString, require_model_status, optimal_objective);
    lp_iters[i] = highs.getInfo().simplex_iteration_count;
    if (i > 0) {
      REQUIRE(lp_iters[i] == lp_iters[0]);
    }
  }
}

TEST_CASE("issue-2957", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 2};
  lp.col_lower_ = {0, 8};
  lp.col_upper_ = {20, 20};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {20.1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.passModel(lp);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 28.2;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2975", "[highs_test_mip_solver]") {
  //   min  2*b + 99999*y
  //   s.t. a + b = 10
  //        a - 100*y <= 0
  //        a, b >= 0;  y binary
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt a = 0;
  HighsInt b = 1;
  HighsInt y = 2;
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.col_cost_ = {0, 2, 99999};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {10, -kHighsInf};
  lp.row_upper_ = {10, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {a, b, a, y};
  lp.a_matrix_.value_ = {1, 1, 1, -100};
  highs.passModel(lp);
  highs.run();
  REQUIRE(highs.getInfo().objective_function_value == 20);
  REQUIRE(highs.getSolution().col_value[y] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3118", "[highs_test_mip_solver]") {
  const double M = 1e10;
  //   min    x +   y
  //   s.t.   x + M*y = 1
  //        M*x +   y = 1
  //          x, y binary
  //   Initial "solution" x = y = 1/M
  //
  // This problem is infeasible. The point x = y = 1/M is integer to within
  // the tolerances, but with x = y = 0 the rows are off by 1. So it isn't
  // accepted as a solution
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  HighsInt x = 0;
  HighsInt y = 1;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_lower_ = {0., 0.};
  lp.col_upper_ = {1., 1.};
  lp.col_cost_ = {1., 1.};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {1., 1.};
  lp.row_upper_ = {1., 1.};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {x, y, x, y};
  lp.a_matrix_.value_ = {1., M, M, 1};
  highs.passModel(lp);

  std::vector<double> solution_values(lp.num_col_, 1 / M);
  highs.setSolution(2, nullptr, solution_values.data());

  // The reduced MIP has bounds [1, 0] on column 1, so the start
  // solution is trivially infeasible in the presolved space
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3118a", "[highs_test_mip_solver]") {
  const double M = 1e10;
  //   max f = x
  //   s.t.    x - M*y  = -1
  //           x       <=  b
  //           x, y integer in [0, 2]x[0, 1]
  //
  // The MIP is not feasible over the integers for any b
  //
  // With initial "solution" x = 0; y = 1/M
  //
  // For b = 0: (0, 1/M) with f = 0 is the only feasible solution of
  // the relaxation. For b = 1: (1, 2/M) with f = 1 is its optimal
  // solution
  //
  // The initial "solution" is integer to within the tolerances, but
  // with y = 0 the first row is off by 1. So it isn't accepted as a
  // solution of the MIP for either b
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  HighsInt x = 0;
  HighsInt y = 1;
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {2, 1};
  lp.col_cost_ = {1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-1, -kHighsInf};
  lp.row_upper_ = {-1, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {x, y, x};
  lp.a_matrix_.value_ = {1., -M, 1};

  for (HighsInt k = 0; k < 2; k++) {
    HighsInt b = k == 0 ? 0 : 1;
    lp.row_upper_[1] = b;

    highs.passModel(lp);

    // Solve as MIP
    if (dev_run)
      printf("================\nCase b = %d (MIP)\n================\n", int(b));
    highs.setOptionValue("solve_relaxation", false);
    std::vector<double> solution_values = {0, 1 / M};
    highs.setSolution(2, nullptr, solution_values.data());

    // The reduced MIP has bounds [1, 0] on column 1, so the start
    // solution is trivially infeasible in the presolved space
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

    // Solve as LP
    if (dev_run)
      printf("===============\nCase b = %d (LP)\n===============\n", int(b));
    highs.setOptionValue("solve_relaxation", true);
    highs.clearSolver();
    highs.run();
    highs.writeSolution("", 1);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    double lp_objective_value = highs.getInfo().objective_function_value;

    solution_values = highs.getSolution().col_value;
    highs.setSolution(2, nullptr, solution_values.data());

    bool valid, integral, feasible;
    REQUIRE(highs.assessPrimalSolution(valid, integral, feasible) ==
            HighsStatus::kOk);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-equality-clique-fixing", "[highs_test_mip_solver]") {
  // Regression test: when an equality clique has all but one variable fixed,
  // the last active variable must be fixed before the clique is removed.
  const HighsInt ncols = 5;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;
  HighsDomain& domain = mipsolver.mipdata_->getDomain();

  // Add equality clique: x0 + x1 + x2 + x3 + x4 = 1
  HighsCliqueTable::CliqueVar clique[] = {
      {0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}};
  cliquetable.doAddClique(clique, 5, true);

  // Fix x0..x3 = 0 via vertexInfeasible (simulates what cleanupFixed does)
  for (HighsInt i = 0; i < 4; i++) {
    domain.fixCol(i, 0.0);
    cliquetable.vertexInfeasible(domain, i, 1);
  }

  // The last variable x4 must now be fixed to 1
  REQUIRE(domain.isFixed(4));
  REQUIRE(domain.col_lower_[4] == 1.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-inactive-integers-without-integers",
          "[highs_test_mip_solver]") {
  // A restart can leave a model without integer columns. The share of inactive
  // ones was 0/0 then, and the search derived its restart vote from it.
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 0;
  lp.col_cost_.assign(1, 1.0);
  lp.col_lower_.assign(1, 0.0);
  lp.col_upper_.assign(1, 1.0);
  lp.integrality_.assign(1, HighsVarType::kContinuous);
  lp.a_matrix_.start_.assign(2, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));

  REQUIRE(mipsolver.mipdata_->percentageInactiveIntegers() == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-equality-clique-fixing-to-zero", "[highs_test_mip_solver]") {
  // Same as above but with val=0 clique entries: the active value is 0.
  // Fixing all but one variable to 1 (inactive) should fix the last to 0.
  const HighsInt ncols = 5;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;
  HighsDomain& domain = mipsolver.mipdata_->getDomain();

  // Add equality clique with val=0: (1-x0) + (1-x1) + ... + (1-x4) = 1
  HighsCliqueTable::CliqueVar clique[] = {
      {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}};
  cliquetable.doAddClique(clique, 5, true);

  // Fix x0..x3 = 1 via vertexInfeasible (makes their val=0 entry infeasible)
  for (HighsInt i = 0; i < 4; i++) {
    domain.fixCol(i, 1.0);
    cliquetable.vertexInfeasible(domain, i, 0);
  }

  // The last variable x4 must now be fixed to 0
  REQUIRE(domain.isFixed(4));
  REQUIRE(domain.col_upper_[4] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-clique-merging-subset-of-removed-clique",
          "[highs_test_mip_solver]") {
  // Merging skips the search for subsets of a clique that had none, unless one
  // that changed since could be a subset. Here x0 + x1 + x4 <= 1 becomes a
  // subset of x0 + x1 + x2 + x3 <= 1, and so does a copy of it. Merging removes
  // the first, and has to find the copy after that
  const HighsInt ncols = 5;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 2;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_.assign(2, 1.0);
  lp.a_matrix_.num_col_ = ncols;
  lp.a_matrix_.num_row_ = 2;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1, 1, 0};
  lp.a_matrix_.value_.assign(7, 1.0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;
  HighsDomain& domain = mipsolver.mipdata_->getDomain();

  // Neither clique is a subset of the other, and merging finds that out
  HighsCliqueTable::CliqueVar small[] = {{0, 1}, {1, 1}, {4, 1}};
  HighsCliqueTable::CliqueVar large[] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}};
  cliquetable.doAddClique(small, 3, false, 0);
  cliquetable.doAddClique(large, 4, false, 1);
  cliquetable.runCliqueMerging(domain);
  REQUIRE(cliquetable.numCliques() == 2);

  // x4 = x2 makes the first clique x0 + x1 + x2 <= 1
  HighsCliqueTable::CliqueVar atMost[] = {{4, 1}, {2, 0}};
  HighsCliqueTable::CliqueVar atLeast[] = {{4, 0}, {2, 1}};
  cliquetable.addClique(mipsolver, atMost, 2);
  cliquetable.addClique(mipsolver, atLeast, 2);
  REQUIRE(cliquetable.getSubstitution(4) != nullptr);

  // A copy of it that belongs to no row, so merging doesn't start from it
  HighsCliqueTable::CliqueVar copy[] = {{0, 1}, {1, 1}, {2, 1}};
  cliquetable.doAddClique(copy, 3);

  // Both are subsets of the large clique now
  cliquetable.runCliqueMerging(domain);
  REQUIRE(cliquetable.numCliques({0, 1}) == 1);
  REQUIRE(cliquetable.haveCommonClique(large[2], large[3]));

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-clique-table-duplicate-size-two-cliques",
          "[highs_test_mip_solver]") {
  // the clique table may contain several size-two cliques on the same edge;
  // removing one of them must not hide the edge of the others
  HighsCliqueTable::CliqueVar edge[] = {{0, 1}, {1, 1}};
  HighsCliqueTable::CliqueVar otherEdge[] = {{0, 1}, {2, 1}};

  // remove the clique added last
  {
    HighsCliqueTable cliquetable(3);
    cliquetable.doAddClique(edge, 2);
    cliquetable.doAddClique(edge, 2);
    REQUIRE(cliquetable.numCliques() == 2);
    cliquetable.removeClique(1);
    REQUIRE(cliquetable.haveCommonClique(edge[0], edge[1]));
    cliquetable.removeClique(0);
    REQUIRE(!cliquetable.haveCommonClique(edge[0], edge[1]));
  }

  // remove the clique added first
  {
    HighsCliqueTable cliquetable(3);
    cliquetable.doAddClique(edge, 2);
    cliquetable.doAddClique(otherEdge, 2);
    cliquetable.doAddClique(edge, 2);
    cliquetable.removeClique(0);
    REQUIRE(cliquetable.haveCommonClique(edge[0], edge[1]));
    REQUIRE(cliquetable.haveCommonClique(otherEdge[0], otherEdge[1]));
    cliquetable.removeClique(2);
    REQUIRE(!cliquetable.haveCommonClique(edge[0], edge[1]));
    REQUIRE(cliquetable.haveCommonClique(otherEdge[0], otherEdge[1]));
  }
}

TEST_CASE("issue-3170", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3170.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -21446579.3647;
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3171", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3171.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 42215.5250005;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3262", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);

  HighsLp lp;
  lp.sense_ = ObjSense::kMinimize;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.col_cost_ = {0., 0.};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {1., -kHighsInf, 1.};
  lp.row_upper_ = {kHighsInf, 307., kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-100., 1., -1., 1., -1.};

  highs.passModel(lp);
  highs.setOptionValue(kPresolveString, kHighsOffString);

  REQUIRE_NOTHROW(highs.run());

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-2900", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2900.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 294856559.369;
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("redcost-fixing-large-bounds", "[highs_test_mip_solver]") {
  // Regression: addRootRedcost must not stall when an integer variable
  // has a finite bound exceeding kHighsIInf (e.g. 1e19 > 9.2e18), and must
  // not cast bounds outside the range of HighsInt (undefined behaviour)
  auto getLurkingBounds = [&](double lower, double upper, double redcost) {
    HighsLp lp;
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0;
    lp.col_cost_ = {redcost};
    lp.col_lower_ = {lower};
    lp.col_upper_ = {upper};
    lp.integrality_ = {HighsVarType::kInteger};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = {0, 0};

    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->lower_bound = 0.0;
    mipsolver.mipdata_->setupDomainPropagation();
    mipsolver.mipdata_->integral_cols.push_back(0);

    std::vector<double> lpredcost = {redcost};
    double lpobjective = 0.0;

    mipsolver.mipdata_->redcostfixing.addRootRedcost(mipsolver, lpredcost,
                                                     lpobjective);

    return mipsolver.mipdata_->redcostfixing.getLurkingBounds(
        mipsolver, mipsolver.mipdata_->getDomain());
  };

  // 1. finite bounds: lurking bounds lie between the bounds
  auto lurkingBounds = getLurkingBounds(0.0, 10.0, 1.0);
  REQUIRE(!lurkingBounds.empty());
  for (const auto& lurkingBound : lurkingBounds) {
    REQUIRE(lurkingBound.second.boundtype == HighsBoundType::kUpper);
    REQUIRE(lurkingBound.second.boundval >= 0.0);
    REQUIRE(lurkingBound.second.boundval <= 9.0);
  }
  lurkingBounds = getLurkingBounds(-10.0, 0.0, -1.0);
  REQUIRE(!lurkingBounds.empty());
  for (const auto& lurkingBound : lurkingBounds) {
    REQUIRE(lurkingBound.second.boundtype == HighsBoundType::kLower);
    REQUIRE(lurkingBound.second.boundval >= -9.0);
    REQUIRE(lurkingBound.second.boundval <= 0.0);
  }

  // 2. other bound exceeding kHighsIInf: treated as infinite
  REQUIRE(!getLurkingBounds(0.0, 1e19, 1.0).empty());
  REQUIRE(!getLurkingBounds(-1e19, 0.0, -1.0).empty());

  // 3. bound that cannot be handled (too large for HighsInt or for the
  // integer arithmetic, or infinite): no lurking bounds
  REQUIRE(getLurkingBounds(1e16, 1e19, 1.0).empty());
  REQUIRE(getLurkingBounds(-1e19, -1e16, -1.0).empty());
  REQUIRE(getLurkingBounds(-kHighsInf, 0.0, 1.0).empty());
  REQUIRE(getLurkingBounds(0.0, kHighsInf, -1.0).empty());

  // 4. bound close to kHighsIInf and other bound treated as infinite:
  // lurking bounds stay in the range of HighsInt (none for 64-bit HighsInt,
  // since the bound is too large)
  for (const auto& lurkingBound :
       getLurkingBounds(static_cast<double>(kHighsIInf - 10), 1e19, 1.0))
    REQUIRE(lurkingBound.second.boundval <= static_cast<double>(kHighsIInf));
  for (const auto& lurkingBound :
       getLurkingBounds(-1e19, -static_cast<double>(kHighsIInf - 10), -1.0))
    REQUIRE(lurkingBound.second.boundval >= -static_cast<double>(kHighsIInf));
}

TEST_CASE("pr-3261", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {2, 2};
  lp.col_lower_ = {0, 2};
  lp.col_upper_ = {1, 3};
  lp.row_lower_ = {0};
  lp.row_upper_ = {7};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {2, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kSemiContinuous};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 7.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("pr-3260", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, -3};
  lp.col_upper_ = {0, 1, 0};
  lp.row_lower_ = {-1, -1};
  lp.row_upper_ = {-1, -1};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 0.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("dual-fix-probing-nonzero-cost", "[highs_test_mip_solver]") {
  // Probing x=1 makes rows 0,1 redundant, removing all lower locks on y.
  // Since y has positive cost, dual fix probing fixes y=0 during x=1 probe.
  // Probing x=0 propagates y=2 from rows 0,1,2.  Merging gives y=2-2x
  // substitution, incrementing numReductions.
  //
  // Rows:  x + y >= 1    (lower lock on y)
  //       2x + y >= 2    (lower lock on y)
  //      -2x + y <= 2    (upper lock on y)
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 1.0};
  lp.col_lower_ = {0.0, 0.0};
  lp.col_upper_ = {1.0, 10.0};
  lp.row_lower_ = {1.0, 2.0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 2.0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 3;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1.0, 2.0, -2.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // Merging up/down implications yields substitution y = 2 - 2x
  REQUIRE(numBoundChgs > 0);
  REQUIRE(implications.substitutions.size() == 1);
  REQUIRE(implications.substitutions[0].substcol == 1);
  REQUIRE(implications.substitutions[0].staycol == 0);
  REQUIRE(implications.substitutions[0].offset == 2.0);
  REQUIRE(implications.substitutions[0].scale == -2.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-global-fix", "[highs_test_mip_solver]") {
  // Probing x in either direction forces k=0 via propagation.
  // The tentative clique mechanism should detect this and globally fix k=0.
  //
  // Rows:  x + k + z <= 1   (x=1 forces k+z <= 0 => k=0)
  //       -x + k + z <= 0   (x=0 forces k+z <= 0 => k=0)
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 1.0};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {1.0, 0.0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff 1, row 1 coeff -1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (z): row 0 coeff 1, row 1 coeff 1
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1.0, -1.0, 1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) globally fixed to 0 by tentative clique mechanism
  REQUIRE(domain.isFixed(1));
  REQUIRE(domain.col_lower_[1] == 0.0);
  REQUIRE(domain.col_upper_[1] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-clique-complement",
          "[highs_test_mip_solver]") {
  // Complement case: x=1 fixes k=0 via propagation (safe implication),
  // x=0 fixes k=1 via zero-cost lock removal (unsafe, only tentative).
  // The tentative clique mechanism discovers x + k = 1.
  //
  // Cols: x binary (0), k binary (1, cost 0), y continuous [0,10] (2)
  // Rows: x + k <= 1        (upper lock on k; propagation: x=1 => k=0)
  //       k + y >= 0.5      (lower lock on k; not redundant before zero-cost
  //       fix)
  //
  // x=1: propagation from R0 fixes k=0 (safe).
  // x=0: R0 max activity = 0+1 = 1 <= 1 => RHS redundant, upper lock removed.
  //      All upper locks gone, cost=0 => zero-cost fix k=1 (unsafe).
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 10.0};
  lp.row_lower_ = {-kHighsInf, 0.5};
  lp.row_upper_ = {1.0, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff 1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (y): row 1 coeff 1
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) substituted by complement of x: k = 1 - x
  const auto* subst = cliquetable.getSubstitution(1);
  REQUIRE(subst != nullptr);
  REQUIRE(subst->substcol == 1);
  REQUIRE(subst->replace.col == 0);
  REQUIRE(subst->replace.val == 0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-clique-equivalence",
          "[highs_test_mip_solver]") {
  // Equivalence case: x=1 fixes k=1 via propagation (safe implication),
  // x=0 fixes k=0 via zero-cost lock removal (unsafe, only tentative).
  // The tentative clique mechanism discovers x = k.
  //
  // Cols: x binary (0), k binary (1, cost 0), y continuous [0,10] (2)
  // Rows: -x + k >= 0       (lower lock on k; propagation: x=1 => k>=1 => k=1)
  //        k + y <= 10.5    (upper lock on k; not redundant before zero-cost
  //        fix)
  //
  // x=1: propagation from R0 fixes k=1 (safe).
  // x=0: R0 min activity = 0+0 = 0 >= 0 => LHS redundant, lower lock removed.
  //      All lower locks gone, cost=0 => zero-cost fix k=0 (unsafe).
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 10.0};
  lp.row_lower_ = {0.0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 10.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff -1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (y): row 1 coeff 1
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {-1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) substituted by x: k = x
  const auto* subst = cliquetable.getSubstitution(1);
  REQUIRE(subst != nullptr);
  REQUIRE(subst->substcol == 1);
  REQUIRE(subst->replace.col == 0);
  REQUIRE(subst->replace.val == 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-free-integer-column", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.col_cost_ = {-50, 0, 0, -3, 5, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0, 0, -3};
  lp.col_upper_ = {9, kHighsInf, kHighsInf, 6, 1, 6};
  lp.row_lower_ = {-kHighsInf, -2};
  lp.row_upper_ = {-6, -2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 5, 6, 7};
  lp.a_matrix_.index_ = {1, 0, 1, 1, 1, 1, 0};
  lp.a_matrix_.value_ = {-1, -1, -1, -3, 1, 4, -1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -468;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3274-1", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {0, 0, -12};
  lp.row_upper_ = {kHighsInf, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2, 5, 7};
  lp.a_matrix_.index_ = {1, 0, 0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1, 1, -1, 1, -68, -1, -1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, 0.0);
  }
}

TEST_CASE("issue-3274-2", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {1, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {3, 1, kHighsInf};
  lp.row_lower_ = {13, 0};
  lp.row_upper_ = {kHighsInf, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1};
  lp.a_matrix_.value_ = {9, 1, 7, -1, -1};
  lp.integrality_ = {HighsVarType::kSemiContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, 1.0);
  }
}

TEST_CASE("pr-3268", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 0, 0, 0, 0};
  lp.col_lower_ = {-1, -1, -2, 0, 1};
  lp.col_upper_ = {kHighsInf, 0, 0, 1, 2};
  lp.row_lower_ = {-kHighsInf, -4, 2};
  lp.row_upper_ = {-5, -4, 2};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 0, 1, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {2, -2, 1, -6, 3, 2, -1, 1, -2, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kSemiInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOnString, HighsModelStatus::kInfeasible);
}

TEST_CASE("issue-3271", "[highs_test_mip_solver]") {
  // LP is
  //
  // min 3z subject to -15.5 <= x; x <= 4.5, y free z = 0; x, y, z all integer
  //
  // During row pass of HPresolve::initialRowAndColPresolve, singleton
  // row -15.5 <= x is removed, giving x \in [-15.5, 4.5] and, since
  // the colunn is empty, x is fixed to 4.5 - unless bound on x is
  // rounded to 4 first.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0, 0, 3};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {4.5, kHighsInf, 0};
  lp.row_lower_ = {-15.5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOnString, HighsModelStatus::kOptimal);
}

TEST_CASE("issue-3273", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 1, 0, 0};
  lp.col_lower_ = {0, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1, 1};
  lp.row_lower_ = {0, 0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 12};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, 1, 1000, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  std::vector<double> optimal_solution = {1, 11, 1, 1};
  solve(highs, kHighsOffString, require_model_status, optimal_solution);
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  solve(highs, kHighsOnString, require_model_status, optimal_solution);
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);

  // "Ultimate" optimal solution is
  //
  // (1+2*epsilon, 11+epsilon, 1+epsilon, 1)
  //
  // which has objective 12 + 3*epsilon
  //
  // Have to use epsilon = mip_feasibility_tolerance/2 due to rounding
  // in computing 1 + 2 * epsilon
  double epsilon = 0.5 * highs.getOptions().mip_feasibility_tolerance;
  HighsSolution solution;
  solution.col_value = {1 + 2 * epsilon, 11 + epsilon, 1 + epsilon, 1};
  highs.setSolution(solution);
  highs.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(highs.run() == HighsStatus::kOk);

  REQUIRE(highs.getModelStatus() == require_model_status);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dominated-column-double-fixing", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 12;
  lp.num_row_ = 10;
  lp.col_names_ = {"c0", "c1", "c3",  "c4",  "c5", "c6",
                   "c7", "c8", "c10", "c11", "c9", "c2"};
  lp.col_cost_ = {-6, -4, 4, 8, 1, 5, -3, -3, -10, 4, 0, 0};
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf,
                   -2,         -kHighsInf, -kHighsInf, -1,         -kHighsInf};
  lp.row_upper_ = {3, -2, 3, 1, 4, -2, -1, 4, -1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 8, 11, 13, 14, 17, 20, 23, 27, 30, 33, 38};
  lp.a_matrix_.index_ = {5, 9, 1, 3, 4, 5, 6, 8, 1, 4, 5, 5, 8,
                         2, 1, 6, 7, 2, 7, 8, 1, 4, 8, 1, 3, 4,
                         9, 4, 5, 6, 1, 8, 9, 4, 6, 7, 8, 9};
  lp.a_matrix_.value_ = {-4, 1,  -1, -4, -3, 1,  -1, 3,  4,  1,  -4, -1, 1,
                         -1, -2, 1,  -1, -2, -1, -4, -1, -4, -2, -3, 1,  -1,
                         -1, 4,  4,  -1, 1,  4,  -1, -2, -1, 1,  3,  1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOffString, HighsModelStatus::kInfeasible);
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  solve(highs, kHighsOnString, HighsModelStatus::kInfeasible);
}

TEST_CASE("implied-integer-bound-rounding", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = -4;
  lp.col_cost_ = {5, 0, 0, 0, 0, -2.5};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, -kHighsInf, -kHighsInf, -10};
  lp.col_upper_ = {6, 4.5, 1, 6.25, 10, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 40, -30, -kHighsInf, -28.5};
  lp.row_upper_ = {kHighsInf, 2, 40, -30, 0.5, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 7, 10, 13, 15, 19};
  lp.a_matrix_.index_ = {0, 2, 3, 1, 2, 3, 5, 1, 2, 3,
                         2, 3, 5, 1, 3, 1, 2, 3, 5};
  lp.a_matrix_.value_ = {1.5, 7,  1, -1, -1.0 / 3, 2, 0.5, -1.0 / 3, 1,  -5,
                         -1,  -9, 3, 1,  1,        1, -1,  -1,       -20};

  const double optimal_objective = -48401.0 / 1614.0;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, optimal_objective);
  }
}

TEST_CASE("implied-row-dual-bound-invalidation", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0, 4, -2};
  lp.col_lower_ = {-kHighsInf, -5, 0, -5, 0, 0};
  lp.col_upper_ = {-10, kHighsInf, kHighsInf, 5, 7, 2};
  lp.row_lower_ = {-13, 11};
  lp.row_upper_ = {kHighsInf, 11};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-3, 1, -1, -1, -2, -1, -8, 1, -1, 10};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, -4.0);
  }
}

/*

TEST_CASE("unresolved-infeasible-or-unbounded", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_lower_.assign(lp.num_col_, -kHighsInf);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_ = {0, -19};
  lp.row_upper_ = lp.row_lower_;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 2, 0, 2};
  lp.a_matrix_.value_ = {4, -1, 8, 1};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    //    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kInfeasible);
  }
}
*/

TEST_CASE("implied-equation-unbounded", "[highs_test_mip_solver]") {
  // the MIP is unbounded, since x2 can be decreased and x1 increased without
  // bound. with MIP presolve off, the root LP relaxation is still presolved,
  // and the implied bounds on the row duals then point towards infinite row
  // bounds. such rows must not be identified as implied equations
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 2;
  lp.col_cost_ = {-4, -1, 0, 0, 0, 0, -3, -4};
  lp.col_lower_ = {-kHighsInf, 0, -kHighsInf, 0, 4, 0, 0, -10};
  lp.col_upper_ = {5, kHighsInf, 3, 1, 9, 4, 1, 10};
  lp.row_lower_ = {-19, -1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,        HighsVarType::kInteger,
                     HighsVarType::kInteger,        HighsVarType::kInteger,
                     HighsVarType::kSemiContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger,        HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4, 6, 8, 9, 11};
  lp.a_matrix_.index_ = {0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {7, -9, -1, -3, -1, -3, -3, 1, 1, 2, -8};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsModelStatus model_status = highs.getModelStatus();
    REQUIRE((model_status == HighsModelStatus::kUnbounded ||
             model_status == HighsModelStatus::kUnboundedOrInfeasible));
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3389", "[highs_test_mip_solver]") {
  // tol and coeff are powers of 2, so all data below is exact. with y = 1, the
  // rows give 1 <= x <= 2 - 1 / coeff = 2 - tol / 2, and x = 2 - tol / 2 is
  // integral within the MIP feasibility tolerance
  const double tol = 1.0 / (1 << 20);
  const double coeff = 2 / tol;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-0.5 * coeff, -kHighsInf, 1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0.5 * coeff - 1, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-coeff,          -coeff, 1.5 * coeff - 1,
                         1.5 * coeff - 1, 1,      1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_feasibility_tolerance", tol) ==
          HighsStatus::kOk);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE((std::fabs(objective - 1) < 1e-8 ||
             std::fabs(objective - (2 - 0.5 * tol)) < 1e-8));
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3389-binding-row", "[highs_test_mip_solver]") {
  // tol and coeff are powers of 2, so all data below is exact. with y = 1,
  // row 0 gives x <= 2 - tol / 2 and row 1 gives x <= 2 - tol / 8. the
  // smallest worst-case bound on x comes from row 0 (coefficient 1), but row 1
  // (coefficient coeff) is the binding row: each row's bound has to be rounded
  // with its own tolerance. x = 2 - tol / 2 is integral within the MIP
  // feasibility tolerance
  const double tol = 1.0 / (1 << 20);
  const double coeff = 2 / tol;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-(1 - 0.5 * tol), -coeff * (1 - 0.125 * tol), 1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-1, -coeff, 1, coeff, 1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_feasibility_tolerance", tol) ==
          HighsStatus::kOk);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE((std::fabs(objective - 1) < 1e-8 ||
             std::fabs(objective - (2 - 0.5 * tol)) < 1e-8));
  }
  highs.resetThreadScheduler(true);
}

// unstable: with 64-bit HighsInt, the efficacy check in
// cmirCutGenerationHeuristic fails in debug builds, since flipping the
// complementation of integer variables with large bounds does not restore their
// solution values exactly
// TEST_CASE("large-int-bounds", "[highs_test_mip_solver]") {
//   std::string filename =
//       std::string(HIGHS_DIR) + "/check/instances/large-int-bounds.lp";
//   Highs highs;
//   highs.setOptionValue("output_flag", dev_run);
//   highs.setOptionValue("mip_rel_gap", 0);
//   highs.setOptionValue("mip_abs_gap", 0);
//   highs.readModel(filename);
//   const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
//   const double optimal_objective = 9;
//   solve(highs, kHighsOnString, require_model_status, optimal_objective);
//   highs.resetThreadScheduler(true);
// }

TEST_CASE("issue-3433", "[highs_test_mip_solver]") {
  // conflict analysis used to keep the weaker of two relaxed bounds for the
  // same domain change, which led to a wrong optimal objective for some seeds
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3433.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 19;
  for (HighsInt seed : {11, 15, 124, 127, 267}) {
    // solve resets the options
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("random_seed", seed);
    highs.setOptionValue("parallel", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0);
    // the mip solver would otherwise start from the previous solution
    highs.clearSolver();
    solve(highs, kHighsOnString, require_model_status, optimal_objective);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3451", "[highs_test_mip_solver]") {
  // reduced version of the model in issue 3451. IPX stops with "no progress"
  // before centring when computing the analytic centre, but the KKT check
  // reports the solution as optimal. Fixing columns at bounds of this
  // uncentred point used to make the feasible model infeasible. The same
  // cause led to a wrong optimal objective in issue 3452
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3451.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -135.865250363;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3461", "[highs_test_mip_solver]") {
  // model in issue 3461. A row has a coefficient 1.0000010735453797 among
  // coefficients 1. strengthenInequalities removed residual terms with small
  // reduced cost from the cover search without accounting for their maximum
  // contribution, and derived an invalid coefficient, giving the wrong optimal
  // objective 23138
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3461.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 21166;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3478", "[highs_test_mip_solver]") {
  // model tolls.lp in issue 3478. HighsLpAggregator dropped coefficients with
  // |val| <= small_matrix_value without accounting for their contribution
  // |val| * bound to the aggregated row, which led to invalid cuts and the
  // wrong optimal objective -6016.354106
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3478.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0);
  REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -6254.734457;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("conflict-pool-sync-empty-conflict", "[highs_test_mip_solver]") {
  // an empty conflict, which can be derived when a proof is violated by the
  // global bounds alone, is stored at the end of the conflict entries and
  // used to be accessed out of range when synchronising the conflict pools of
  // the parallel mip solver
  HighsConflictPool workerPool(10, 100);
  HighsConflictPool globalPool(10, 100);
  HighsDomainChange domchg{1.0, 0, HighsBoundType::kLower};
  workerPool.addConflictFromOtherPool(&domchg, 1);
  workerPool.addConflictFromOtherPool(nullptr, 0);
  REQUIRE(workerPool.getNumConflicts() == 2);

  workerPool.copyConflictsTo(globalPool);
  workerPool.clear();
  REQUIRE(workerPool.getNumConflicts() == 0);
  REQUIRE(globalPool.getNumConflicts() == 2);

  const auto& ranges = globalPool.getConflictRanges();
  REQUIRE(ranges[0].second - ranges[0].first == 1);
  REQUIRE(ranges[1].second - ranges[1].first == 0);
}

TEST_CASE("pseudocost-flush-conflict-weight", "[highs_test_mip_solver]") {
  // the conflict scores of a worker decay with each conflict it analyses, and
  // flushing the worker has to decay the global scores alike: with one worker
  // both must then agree
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);

  HighsPseudocost global(mipsolver);
  global.increaseConflictWeight();
  global.increaseConflictScoreUp(0);
  global.removeChanged();
  HighsPseudocost worker(mipsolver);

  // 400 conflicts take the weight past the value at which it is rescaled
  for (HighsInt num_conflicts : {1, 50, 400}) {
    global.syncPseudoCost(worker);
    for (HighsInt i = 0; i < num_conflicts; ++i) {
      worker.increaseConflictWeight();
      worker.increaseConflictScoreDown(1);
    }
    const double score_up = worker.getConflictScoreUp(0);
    const double score_down = worker.getConflictScoreDown(1);
    global.flushPseudoCost(worker);
    REQUIRE(fabs(global.getConflictScoreUp(0) - score_up) <= 1e-9 * score_up);
    REQUIRE(fabs(global.getConflictScoreDown(1) - score_down) <=
            1e-9 * score_down);
  }
}

TEST_CASE("issue-3510", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0, 0, 1e6};
  lp.col_lower_ = {0, 0, 0, -0.003, -0.003, 0};
  lp.col_upper_ = {1, 1, 1, 0, 0, inf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {0, -inf, -inf, 0, 0.04};
  lp.row_upper_ = {inf, 0.003, 0.0003, inf, inf};
  lp.a_matrix_.start_ = {0, 4, 8, 9, 11, 15, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 1, 2, 3, 4, 4, 1, 4, 0, 2, 3, 4, 4};
  lp.a_matrix_.value_ = {0.000303,
                         0.00265844244777602,
                         0.0003,
                         0.035,
                         0.00265844244777602,
                         0.0003,
                         0.0003,
                         0.007,
                         0.08,
                         1.0,
                         2.0,
                         1.0,
                         1.0,
                         1.0,
                         -0.04,
                         1.0};
  lp.col_names_ = {"c0", "c1", "c2", "c3", "c4", "c5"};
  lp.row_names_ = {"r0", "r1", "r2", "r3", "r4"};
  std::vector<HighsInt> start_index = {0, 1, 2};
  std::vector<double> start_value = {1, 1, 0};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Fourier-Motzkin off was necessaary to expose the bug
  REQUIRE(
      h.setOptionValue("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin) ==
      HighsStatus::kOk);
  // First pass uses large coefficient for c5, yielding a large
  // objective in the original space, thus stressing its irrelevance
  // to the reduced problem
  for (HighsInt k = 0; k < 2; k++) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setSolution(3, start_index.data(), start_value.data()) ==
            HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getObjectiveValue() == 0);
    lp.col_cost_[5] = 1.0;
  }

  h.resetGlobalScheduler(true);
}

TEST_CASE("issue-3573", "[highs_test_mip_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue(kPresolveString, kHighsOffString);
  double epsilon = 0.5 * h.getOptions().mip_feasibility_tolerance;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {2 + epsilon, 0};
  lp.col_upper_ = {3, 3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {3};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  lp.col_lower_[0] = {2};
  lp.col_upper_[0] = {3 - epsilon};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  lp.col_lower_[0] = {2 + 3 * epsilon};
  lp.col_upper_[0] = {3 - 3 * epsilon};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3618", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Minimize\n obj: x0 + x1\nSubject To\n c1: x0 + x1 >= "
          "2.00000011\nBounds\n 1 <= x0 <= 1.00000007\n 1 <= x1 <= "
          "1.00000005\nEnd\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3726-mip", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= "
          "5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= "
          "2\ny <= 2\nz <= 2\n"
          "General\nx y z\nEnd\n");
  fclose(file);

  Highs h;
  std::string text;
  const bool logging = dev_run;
  auto testObjectiveBound = [&](const double objective_bound,
                                const HighsModelStatus require_model_status) {
    h.clearSolver();
    std::string line =
        highsFormatToString("%s %11.4g", text.c_str(), objective_bound);
    if (logging) highsPrintStringAsHeading(line);
    h.setOptionValue("objective_bound", objective_bound);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == require_model_status);
  };

  h.setOptionValue("output_flag", logging);
  h.setOptionValue("mip_small_tree", false);
  const double default_objective_bound = h.getOptions().objective_bound;
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  // objective_bound is designed for LPs, but (see #3726) solving a
  // MIP with optimal objective 13 when objective_bound = -20 results
  // in it being declared infeasible immediately since
  // HighsMipSolver.cpp:206 mipdata_->getDomain().infeasible() is
  // true!
  //
  // Current fix (in #3787) is just to reset objective_bound to
  // kHighsInf if it's been changed when solving a MIP
  //
  // MIP as a minimization has objective f = -5 x - 4 y - 3 z
  //
  // Its optimal objective value is -13
  //
  // However, when objective_bound = -20, solving the MIP (either
  // minimizing f or maximizing -f) results in it being declared
  // infeasible immediately since HighsMipSolver.cpp:206
  // mipdata_->getDomain().infeasible() is true!
  //
  // This is presumably because
  // mipsolver.options_mip_->objective_bound is being used to set
  // upper_limit and optimality_limit (in HighsMipSolverData::init())
  // - hence it's being interpreted in the context of _primal_ bounds!
  //
  // The following code studies the problem as a minimization of f -
  // because it's easier to think about! - and then the original
  // mazimization of -f (see #3726)
  //
  // Note: objective_bound is designed for LPs where, in the dual
  // simplex solver, it's used to terminate if the dual objective
  // satisfies the bound [When the LP is a minimization, dual simplex
  // maximizes the dual objective, so termination occurs when this
  // exceeds the value of objective_bound - which is why the default
  // value of objective_bound is kHighsInf.] The MIP solver uses this
  // to avoid solving LPs to optimality if they won't yield a better
  // primal solution than the incumbent.
  for (HighsInt k = 0; k < 2; k++) {
    h.clearSolver();
    text = k == 0 ? "Solving min MIP with default objective bound of "
                  : "Solving max MIP with default objective bound of ";
    testObjectiveBound(default_objective_bound, HighsModelStatus::kOptimal);
    const double optimal_objective_value = h.getObjectiveValue();
    const double objective_bound = -20;
    HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
    text = k == 0 ? "Solving min MIP with objective bound of "
                  : "Solving max MIP with objective bound of ";
    testObjectiveBound(objective_bound, require_model_status);

    if (k == 1) break;

    // Now negate the objecive and change the sense to maximization
    const HighsLp& lp = h.getLp();
    std::vector<double> cost = lp.col_cost_;
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) cost[iCol] *= -1;
    REQUIRE(h.changeColsCost(0, lp.num_col_ - 1, cost.data()) ==
            HighsStatus::kOk);
    REQUIRE(h.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
  }

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3742", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\n obj: + 77 x1 + 59 x2 + 49 x3 + 30 x4 + 39 x5 + 76 x6 + "
          "24 x7\nSubject To\n c1: + 76 x1 + 72 x2 + 22 x3 + 29 x4 + 23 x5 + "
          "75 x6 + 18 x7 <= 157\n c2: + 67 x1 + 27 x2 + 87 x3 + 42 x4 + 86 x5 "
          "+ 39 x6 + 21 x7 <= 184\nBinary\n x1 x2 x3 x4 x5 x6 x7\nEnd\n");

  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kPresolveString, kHighsOffString);
  h.setOptionValue("mip_max_nodes", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  // Code coverate for writing objective bound and MIP rel gap
  // whenever a primal solution is available
  h.writeSolution("");
  h.writeSolution("", 1);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3768", "[highs_test_mip_solver]") {
  const std::string model = "3768";
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("clique-fixed-to-one", "[highs_test_mip_solver]") {
  // presolve added an equality clique that held a column and its complement
  // (after resolving a substitution) as a wrong equality clique on the other
  // entries, and declared this model infeasible. its optimum, proven by exact
  // SCIP, is 9581/96
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/clique-fixed-to-one.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 9581.0 / 96) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("strengthen-coefs-fractional-bound", "[highs_test_mip_solver]") {
  // the integer column s48270 in [1, 2] has an implied lower bound of
  // 1.00000075, within the feasibility tolerance of its column bound. presolve
  // strengthened the coefficients of t12882 >= -80 with that bound, which is
  // valid only at integral bounds, cut off the optimum, where s48270 = 2, and
  // declared this model infeasible. it is what the restart of HiGHS was left
  // with on a model of mip-torture (wrong-false-optimal-96ad1462); its optimum
  // without presolve is 239.25
  const std::string model_file =
      std::string(HIGHS_DIR) +
      "/check/instances/strengthen-coefs-fractional-bound.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 239.25) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-cut-infinite-bound", "[highs_test_mip_solver]") {
  // probing finds that a free integer column, which propagation at the root
  // has narrowed to [0, 1], implies an upper bound on a continuous column that
  // has no upper bound. the implied bound cut built from this takes the
  // infinite bound as its big-M and has an infinite coefficient; it used to
  // make the root LP infeasible, so that HiGHS declared this feasible model
  // infeasible, or optimal at 817.5. it is a reduced version of a model of
  // mip-torture (wrong-false-infeasible-db242d40)
  const std::string model_file =
      std::string(HIGHS_DIR) +
      "/check/instances/implied-bound-cut-infinite-bound.mps";
  Highs h;
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (HighsInt seed : {0, 1, 3, 4, 7, 8}) {
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 6305.0 / 6) <
            1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("feasibility-jump-crossed-bounds", "[highs_test_mip_solver]") {
  // Presolve leaves a column with bounds that cross by a rounding error of
  // 1e-13. Feasibility Jump used to call the MIP infeasible because of that.
  // The optimum in exact arithmetic is near (1, 0, 4, 640, 1, 0, 65536, 0).
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, -1e-4, 0.08};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1,         kHighsInf, kHighsInf, 640,
                   kHighsInf, kHighsInf, 65536,     kHighsInf};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 1310800, 131720.99999996647,
                   -kHighsInf, 1469190, 918784.0000000447};
  lp.row_upper_ = {-14336.874991414836, kHighsInf, 131720.99999996647,
                   -4963735.998718172,  kHighsInf, 918784.0000000447};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 8, 14, 21, 28, 32};
  lp.a_matrix_.index_ = {0, 1, 4, 6, 7, 0, 2, 6, 0, 2, 3, 4, 5, 6, 0, 2,
                         3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 6, 7, 1, 3, 5, 6};
  lp.a_matrix_.value_ = {-0.875, 512,    -8192,  -0.09375, 0.094, 10,  20,
                         20,     9,      -64,    2,        -384,  -3,  2,
                         -24,    -57344, -24,    -384,     8,     -72, 60000,
                         18432,  -30000, 262144, 14,       8,     6,   -100000,
                         4,      2,      -2,     14};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 6.553599998291) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("propagation-snap-to-opposite-bound", "[highs_test_mip_solver]") {
  // Propagation gives x2 and x3 lower bounds that are 7e-10 and 2e-11 below
  // their upper bounds. They used to be moved to the upper bounds. The large
  // coefficients of row 3 then leave it violated by at least 1.3e-6, so that
  // the MIP was called infeasible. The optimum is computed in exact arithmetic
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, -0.06, -2, 0, 4e-6, 0};
  lp.col_lower_ = {0, -2, -0.09, -5, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 0, kHighsInf, kHighsInf, kHighsInf, 1, kHighsInf};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[6] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf,          -17625,    8000, 600366,
                   0.18749999987499999, -kHighsInf};
  lp.row_upper_ = {-1.2499999925, kHighsInf, kHighsInf,
                   600366,        kHighsInf, -7.99998};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 10, 11, 13};
  lp.a_matrix_.index_ = {1, 5, 2, 4, 3, 0, 1, 2, 3, 4, 4, 0, 5};
  lp.a_matrix_.value_ = {-8,    -1.25,   -25000, -12500, -3200, 4, 2000,
                         -8000, -240000, 4,      0.125,  30,    -8};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 5.00270399998002) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-cut-unbounded-column", "[highs_test_mip_solver]") {
  // Row 1 gives the cut x0 + x2 >= 9, which closes the gap at the root. It used
  // to be rejected since x2 has no lower bound, although its coefficient is
  // exactly integral. Without the cut, each step of 9, -9 and 4 in the integer
  // columns gives another LP solution of the same value, so that branching never
  // raises the dual bound of -45.1875
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {5, -3, 1, -9, -9};
  lp.col_lower_ = {3, 5.8194444444, -kHighsInf, 1, 3};
  lp.col_upper_ = {kHighsInf, 6, 6, 2.5, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, 23.375};
  lp.row_upper_ = {4.484375, 24.375};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 3, 4, 0, 1, 2};
  lp.a_matrix_.value_ = {-0.5, 1.125, 1.125, 2, 1, 2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Presolve solves the model
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 44.875) < 1e-5);
  REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 44.875) < 1e-5);
  h.resetThreadScheduler(true);
}

TEST_CASE("path-mixing-cut-small-coefficient", "[highs_test_mip_solver]") {
  // Columns 3 to 6 are produced in units of 1.3e-9, so they range beyond
  // 1e10. A path mixing cut used to lose their coefficients of 1e-9 or less
  // without a change of its right-hand side. It then cut off the optimum of 75,
  // which is computed in exact arithmetic, and the MIP was solved to 86.75.
  HighsLp lp;
  lp.num_col_ = 13;
  lp.num_row_ = 9;
  lp.col_cost_ = {34, 44, 58, 0, 2.6e-09, 0, 0, 1, 0, 1, 0, 1, 1};
  lp.col_lower_.assign(13, 0);
  lp.col_upper_ = {6,         6,         6,        kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, 32,       32,        kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(13, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 3; ++i) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -kHighsInf, 1.5,        -kHighsInf, 4.25,
                   0, 6.5,        -kHighsInf, 6.5};
  lp.row_upper_ = {0, 0, 1.5, 0, 4.25, 0, 6.5, 0, 6.5};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 5, 7, 9, 10, 12, 14, 16, 18, 20, 22};
  lp.a_matrix_.index_ = {1, 3, 7, 0, 1, 2, 3, 6, 7, 8, 0,
                         2, 2, 4, 2, 0, 5, 4, 6, 5, 8, 6};
  lp.a_matrix_.value_ = {-7692307692.31,
                         -15384615384.6,
                         -11538461538.5,
                         1.3e-09,
                         1,
                         1.3e-09,
                         1,
                         1.3e-09,
                         1,
                         1.3e-09,
                         -1,
                         1,
                         -1,
                         1,
                         1,
                         -1,
                         1,
                         -1,
                         1,
                         -1,
                         1,
                         -1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 75) < 1e-4);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-scaling-keeps-small-coefficients", "[highs_test_mip_solver]") {
  // min z + 1500 s
  // 1e-6 y + 1000 s - t = 5.5,  y <= 2e7 z,  z binary, s <= 0.02, t <= 10
  // The optimum is 1, with z = 1 and y = 5.5e6. Scaling the first row by its
  // largest coefficient used to push that of y below small_matrix_value. The
  // term was lost, and the MIP was solved to 8.25 without y.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 1500, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, kHighsInf, 0.02, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {5.5, -kHighsInf};
  lp.row_upper_ = {5.5, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 0};
  lp.a_matrix_.value_ = {-2e7, 1e-6, 1, 1000, -1};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("domination-small-coefficient-difference",
          "[highs_test_mip_solver]") {
  // min z1 + 0.375 s0
  // 2e-9 y0 - s0 = 2.3,  2e-9 y1 + s0 - s1 = 5.3,  y0 <= 3.5e9 z0,
  // y1 <= 3.5e9 z1,  z0 and z1 binary
  // s0 is at most 4.7, so the second row needs y1 and z1 = 1. The optimum is 1,
  // with z0 = 1, y0 = 1.15e9 and y1 = 2.65e9. Presolve used to take columns as
  // dominated when their coefficients differ by up to 1e-9. It then fixed a
  // column at the wrong bound, and the MIP was solved to 2.7625.
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 1, 0, 0, 0.375, 0};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 1, kHighsInf, kHighsInf, 13.3333333333, 13.3333333333};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {2.3, -kHighsInf, 5.3, -kHighsInf};
  lp.row_upper_ = {2.3, 0, 5.3, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 4, 6, 8, 9};
  lp.a_matrix_.index_ = {1, 3, 0, 1, 2, 3, 0, 2, 2};
  lp.a_matrix_.value_ = {-3.5e9, -3.5e9, 2e-9, 1, 2e-9, 1, -1, 1, -1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("root-repair-within-gap", "[highs_test_mip_solver]") {
  // The optimum is -4558.3956. It takes x10 = x16 = 5e8: only there does the
  // coefficient of 1.9999999996 count. The solution of the root LP misses a row
  // of the model, and the repaired one is 0.33 worse. That is within the
  // relative gap, so it is optimal, but the dual bound is that of the LP. It
  // used to be the value of the repaired solution.
  // x0, x1, x2, x4, x5, x6, x10, x11, x12, x16, x17
  HighsLp lp;
  lp.num_col_ = 11;
  lp.num_row_ = 8;
  lp.col_cost_ = {0, 0, 7, 25, 0, 5, 29, 29, -7, -29, 0};
  lp.col_lower_ = {0, 0, 0, -179, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 1, kHighsInf, 436, 1,        1,
                   kHighsInf, 1, kHighsInf, 5e8, kHighsInf};
  lp.integrality_.assign(11, HighsVarType::kContinuous);
  for (HighsInt col : {1, 4, 5, 7})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, -535, 0,          -kHighsInf,
                   12,         -159, -kHighsInf, -2315};
  lp.row_upper_ = {1507, kHighsInf, kHighsInf, 0, 12, kHighsInf, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8, 13, 19, 23, 26, 29};
  lp.a_matrix_.index_ = {8, 10, 3, 6,  9, 2, 4, 8,  0, 1, 2, 5, 8, 1, 2,
                         4, 6,  9, 10, 3, 6, 9, 10, 6, 8, 9, 0, 3, 7};
  lp.a_matrix_.value_ = {
      -113, 343,           3,    2,   -2,  22,   3,   -6, 2,   1,
      -2,   -0.1,          0.03, 0.5, 2,   -0.1, -1,  1,  0.2, 1,
      2,    -1.9999999996, 2,    -22, -18, 22,   0.1, 13, 17};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_dual_bound < -4558.35);
  h.resetThreadScheduler(true);
}

TEST_CASE("cut-scaled-with-large-side", "[highs_test_mip_solver]") {
  // min x0 - 5 x1 + 5 x2 + 600000000000508
  // -2 x0 + 7 x1 - x2 <= 900000000000769,  -5 x0 + x1 >= 600000000000523,
  // 3 x0 - x1 - 2 x2 <= -400000000000347
  // x0 in [-100000000000088, -100000000000087],
  // x1 in [100000000000083, 100000000000086], x2 binary, all integer
  // The optimum is 0, at x0 = -100000000000088, x1 = 100000000000084 and
  // x2 = 0. The cut 1353 x0 - 64 x2 <= -135300000000118847 is exact. It is
  // divided by 64, and its coefficients are tightened. Both used to round the
  // side down: 17.765625 x0 - x2 <= -1776562500001563.5 left x2 >= 1 and an
  // optimum of 5.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.offset_ = 600000000000508;
  lp.col_cost_ = {1, -5, 5};
  lp.col_lower_ = {-100000000000088, 100000000000083, 0};
  lp.col_upper_ = {-100000000000087, 100000000000086, 1};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 600000000000523, -kHighsInf};
  lp.row_upper_ = {900000000000769, kHighsInf, -400000000000347};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {-2, -5, 3, 7, 1, -1, -1, -2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(h.getInfo().objective_function_value) < 1e-2);
  h.resetThreadScheduler(true);
}

TEST_CASE("rounded-coefficient-over-large-range", "[highs_test_mip_solver]") {
  // min -6 x1 + 18 x2 + 5 x3
  // x2 <= x1,  0.009000875 x1 + 9e-15 x3 <= 0.009000875,  4 x2 + 6e-12 x3 >= 4
  // x1, x2 binary, x3 integer, 0 <= x3 <= 1e12
  // The optimum is 12, at x1 = x2 = 1 and x3 = 0. Presolve used to round 9e-15
  // to zero and the side of the second row as if nothing was lost, although the
  // term is 0.009 at x3 = 1e12. That left x1 <= 0 and an optimum of 3.3e12.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {-6, 18, 5};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1, 1, 1e12};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 4};
  lp.row_upper_ = {0, 0.009000875, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {-1, 0.009000875, 1, 4, 9e-15, 6e-12};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(h.getInfo().objective_function_value - 12) < 1e-2);
  h.resetThreadScheduler(true);
}

TEST_CASE("equation-left-with-one-column", "[highs_test_mip_solver]") {
  // min -3 x1
  // -1.999999999999996 x2 + 2 x1 >= -7972.999999999984136,  4 x0 >= 4
  // 7 x3 - 9.9999999999 x2 + 10 x1 = -39659.9999996034
  // -6.9999999999993 x2 + 7 x1 = -27761.9999999972238
  // x0 binary, x3 integer, x1 <= 1e6, 0 <= x2 <= 1e4, 0 <= x3 <= 3e9
  // The point x0 = 1, x1 = x3 = 0, x2 = 3966 is exact, so no bound is above 0.
  // Presolve leaves 9.9e-11 x2 = 3.92634e-7 and used to take the value of x2
  // from it, off by 0.012. That gave an optimum of 0.036. Within the tolerance
  // of the equation, x2 can go to 1e4, which is worth -18102.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, -3, 0, 0};
  lp.col_lower_ = {0, -kHighsInf, 0, 0};
  lp.col_upper_ = {1, 1e6, 1e4, 3e9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-7972.999999999984136, 4, -39659.99999960340,
                   -27761.9999999972238};
  lp.row_upper_ = {kHighsInf, kHighsInf, -39659.99999960340,
                   -27761.9999999972238};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 4, 7, 8};
  lp.a_matrix_.index_ = {1, 0, 2, 3, 0, 2, 3, 2};
  lp.a_matrix_.value_ = {
      4, 2, 10, 7, -1.999999999999996, -9.99999999990, -6.9999999999993, 7};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_dual_bound < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("domination-difference-over-large-range", "[highs_test_mip_solver]") {
  // 2 x1 - 2 x2 = -10002,  -4 x1 + 3.999999999997 x2 >= 20004,  x1 free,
  // 0 <= x2 <= 7e8, and an integer column that is fixed
  // The first row gives x1 = x2 - 5001, and that leaves -3e-12 x2 >= 0 of the
  // second. So x2 = 0 is feasible, and x2 = 7e8 misses the row by 2.1e-3.
  // Presolve used to take the difference of 3e-12 as a rounding error. It then
  // fixed x2 at 7e8 as dominated, and the MIP was infeasible.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_.assign(3, 0);
  lp.col_lower_ = {0, -kHighsInf, 0};
  lp.col_upper_ = {0, kHighsInf, 7e8};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-10002, 20004};
  lp.row_upper_ = {-10002, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {2, -4, -2, 3.999999999997};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-keeps-cancelled-coefficients",
          "[highs_test_mip_solver]") {
  // min t - z
  // x - 1000 t = 0,  x - 999.999999 t >= 5e-5,  0 <= t <= 100,  z binary
  // The rows give 1e-6 t >= 5e-5, so the optimum is 49, with t = 50 and
  // x = 50000. Substituting t leaves 1 - 0.999999999 = 1e-9 as the coefficient
  // of x in the second row. The coefficient used to be dropped, although x can
  // be 1e5, and the MIP was declared infeasible.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1, -1};
  lp.col_lower_ = {-kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, 100, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {0, 5e-5};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, -1000, -999.999999};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 49) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-drops-cancellation-noise", "[highs_test_mip_solver]") {
  // min x + 0.5 w
  // y0 = 6.6 x,  y1 = 0.19 x,  -380000 y0 - 52 y1 + 2508009.88 x <= 0,
  // x + w >= -5,  x, y0, y1 free,  w binary
  // The third row cancels to zero, so the optimum is -5.5. Its coefficient of
  // x is left with a rounding error of the size of the largest term, which
  // must not count as a coefficient when the smallest term is added last: the
  // row then became the bound x >= 0 or x <= 0.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 0.5};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0, 0, -kHighsInf, -5};
  lp.row_upper_ = {0, 0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 6, 8, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 2, 1, 2, 3};
  lp.a_matrix_.value_ = {-6.6, -0.19, 2508009.88, 1, 1, -380000, 1, -52, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 5.5) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-integer-bound-from-small-coefficient",
          "[highs_test_mip_solver]") {
  // min t
  // x - 3 t = 0,  3 x - 8.9999999 t >= 5e-5,  0 <= t <= 1000,  t integer
  // The rows give 1e-7 t >= 5e-5, so the optimum is t = 500. The coefficient
  // 9 - 8.9999999 has a rounding error that puts the bound at 500.000003, and
  // it used to be rounded up to 501.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {-kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1000};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0, 5e-5};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 3, -3, -8.9999999};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 500) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-strip-without-integral-point", "[highs_test_mip_solver]") {
  // Some nodes have a feasible LP but no integral point in a strip that is
  // unbounded along two integer columns. Strong branching then closes one side
  // of a column after the other, and the LP solution moves along the strip at
  // the same objective: 66,546 times in one node, with 100,637 simplex
  // iterations in all
  HighsLp lp;
  lp.num_col_ = 17;
  lp.num_row_ = 10;
  lp.col_cost_ = {-24, 16,  22, 5,  4,  16, 1,   18, 18,
                  -6,  -38, 2,  41, 17, 31, -27, 12};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -7, -7.25, 3,          -15,
                   -kHighsInf, -kHighsInf, -1, -9.5,  -kHighsInf, -kHighsInf,
                   -kHighsInf, 3,          -8, -14,   -kHighsInf};
  lp.col_upper_ = {kHighsInf, -2,   kHighsInf, kHighsInf, kHighsInf, -5,
                   kHighsInf, 2.25, 0,         kHighsInf, kHighsInf, kHighsInf,
                   -2,        5,    -2,        kHighsInf, 0};
  lp.integrality_.assign(17, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 10; ++i) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {32,  322,   4,    51.25,   34,
                   -22, -31.5, 49.5, -214.75, -kHighsInf};
  lp.row_upper_ = {32,  322,   4,         58.25,   34,
                   -22, -25.5, kHighsInf, -208.75, -60.75};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0,  1,  2,  4,  6,  7,  8,  9,  10,
                         11, 12, 13, 15, 17, 19, 21, 22, 23};
  lp.a_matrix_.index_ = {5, 8, 0, 6, 2, 7, 4, 1, 0, 7, 4, 4,
                         9, 2, 5, 4, 5, 7, 9, 1, 5, 3, 6};
  lp.a_matrix_.value_ = {4, 14, -10, 8,  -6,  -2, 8,  -16, 2,  8,  -14, -12,
                         2, -2, 2,   12, -10, 10, 10, -18, -6, -6, -4};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // The path depends on the number of threads. Presolve solves the model
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1555.26944444) <
          1e-4);
  REQUIRE(h.getInfo().simplex_iteration_count < 20000);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-forcing-row-against-clique", "[highs_test_mip_solver]") {
  // After the root restart a row forces two binaries to 1, while a clique that
  // follows from the optimal point already found allows only one of them. The
  // first fixing moved the bound of the second, which was then fixed at 0, and
  // HiGHS claimed a dual bound of 107
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {2, 5, 7, -5, 4, 2, 5, -5};
  lp.col_lower_ = {0.75, -2.5, 0, 0, -0.25, 0.5, 2, 0};
  lp.col_upper_ = {3.25, 4.5, 1, 1, kHighsInf, 2.5, 11, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {-13};
  lp.row_upper_ = {-13};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 7};
  lp.a_matrix_.value_ = {-8, -5, -3, 8, -6};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 102) < 1e-6);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 102) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

namespace {
// Passes the model. If it says that its numbers are rounded decimals, then it
// is read from a file with these decimals, because the doubles of a passed
// model are the model itself
HighsStatus passOrRead(Highs& h, const HighsLp& lp) {
  if (!lp.has_rounded_numbers_) return h.passModel(lp);
  // The shortest decimal that the reader rounds to the double
  auto decimal = [](const double value) {
    char text[32];
    for (int digits = 15; digits <= 17; ++digits) {
      snprintf(text, sizeof(text), "%.*g", digits, value);
      if (strtod(text, nullptr) == value) break;
    }
    return std::string(text);
  };
  HighsLp model = lp;
  model.setMatrixDimensions();
  model.ensureColwise();
  const HighsInt num_row = model.num_row_;
  const std::vector<double>& lower = model.row_lower_;
  const std::vector<double>& upper = model.row_upper_;
  REQUIRE(model.sense_ == ObjSense::kMinimize);
  std::string rows = "NAME m\nROWS\n N obj\n";
  std::string rhs = "RHS\n";
  std::string ranges;
  if (model.offset_ != 0) rhs += " RHS obj " + decimal(-model.offset_) + "\n";
  for (HighsInt i = 0; i != num_row; ++i) {
    const std::string name = "r" + std::to_string(i);
    const bool has_lower = lower[i] != -kHighsInf;
    const bool has_upper = upper[i] != kHighsInf;
    rows += lower[i] == upper[i] ? " E "
            : has_upper          ? " L "
            : has_lower          ? " G "
                                 : " N ";
    rows += name + "\n";
    if (has_lower || has_upper)
      rhs += " RHS " + name + " " + decimal(has_upper ? upper[i] : lower[i]) +
             "\n";
    if (has_lower && has_upper && lower[i] != upper[i])
      ranges += " RNG " + name + " " + decimal(upper[i] - lower[i]) + "\n";
  }
  std::string cols = "COLUMNS\n";
  std::string bounds = "BOUNDS\n";
  for (HighsInt i = 0; i != model.num_col_; ++i) {
    const std::string name = "c" + std::to_string(i);
    const bool integer = model.integrality_[i] == HighsVarType::kInteger;
    if (integer) cols += " M 'MARKER' 'INTORG'\n";
    cols += " " + name + " obj " + decimal(model.col_cost_[i]) + "\n";
    for (HighsInt el = model.a_matrix_.start_[i];
         el != model.a_matrix_.start_[i + 1]; ++el)
      cols += " " + name + " r" + std::to_string(model.a_matrix_.index_[el]) +
              " " + decimal(model.a_matrix_.value_[el]) + "\n";
    if (integer) cols += " M 'MARKER' 'INTEND'\n";
    const double col_lower = model.col_lower_[i];
    const double col_upper = model.col_upper_[i];
    bounds += col_lower == -kHighsInf
                  ? " MI BND " + name + "\n"
                  : " LO BND " + name + " " + decimal(col_lower) + "\n";
    bounds += col_upper == kHighsInf
                  ? " PL BND " + name + "\n"
                  : " UP BND " + name + " " + decimal(col_upper) + "\n";
  }
  if (!ranges.empty()) ranges = "RANGES\n" + ranges;
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s%s%s%s%sENDATA\n", rows.c_str(), cols.c_str(), rhs.c_str(),
          ranges.c_str(), bounds.c_str());
  fclose(file);
  const HighsStatus status = h.readModel(filename);
  std::remove(filename.c_str());
  return status;
}

// solves the MIP and checks its optimum. A second solve without presolve would
// hide an error of presolve, so none is allowed unless solved_again is true. If
// the best solution needs the room for the rounding errors of large terms, then
// HiGHS may lack a proof. With may_lack_proof it can end as unknown, but only
// with the value of the optimum, and with a bound that allows it
void checkOptimum(const HighsLp& lp, const std::string& presolve,
                  const double optimum, const bool solved_again = false,
                  const double tolerance = 1e-6,
                  const bool may_lack_proof = false) {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
  const HighsStatus status = h.run();
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
          tolerance);
  if (may_lack_proof && h.getModelStatus() == HighsModelStatus::kUnknown) {
    REQUIRE(status == HighsStatus::kWarning);
    REQUIRE(h.getInfo().mip_dual_bound < optimum + tolerance);
  } else {
    REQUIRE(status == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE((h.getInfo().mip_solved_again == 1) == solved_again);
  }
  h.resetThreadScheduler(true);
}

// the same with presolve on and off
void checkOptimumOfPresolve(const HighsLp& lp, const double optimum,
                            const bool solved_again = false,
                            const double tolerance = 1e-6,
                            const bool may_lack_proof = false) {
  checkOptimum(lp, kHighsOnString, optimum, solved_again, tolerance,
               may_lack_proof);
  checkOptimum(lp, kHighsOffString, optimum, false, tolerance, may_lack_proof);
}

// A solution can violate rows within the feasibility tolerance, and then be
// better than the optimum. relaxed is the best value that such a one can have
void checkOptimumWithinTolerance(const HighsLp& lp, const double optimum,
                                 const double relaxed) {
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > relaxed - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < optimum + 1e-4);
    h.resetThreadScheduler(true);
  }
}
}  // namespace

TEST_CASE("strengthen-coefs-large-coefficient", "[highs_test_mip_solver]") {
  // presolve replaces the coefficient 1e12 by 316.2465. It used to add the
  // difference to 1e12, where doubles are 1.2e-4 apart, and stored
  // 316.24646 in one model and lost the same digits in the activity of the row
  // in the other
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.col_lower_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // min y + 10 b
  // x + 1e12 y >= 316.2465,  x <= 316.2465 b,  x >= 100 b
  // The optimum is 1, with y = 1. It used to be 10: with y = 1 the first row
  // still asked for x >= 4e-5, and so for b = 1.
  lp.col_cost_ = {1, 10, 0};
  lp.col_upper_ = {1, 1, 1000};
  lp.row_lower_ = {316.2465, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1e12, 1, -316.2465, 1, 100, -1};
  checkOptimumOfPresolve(lp, 1);

  // min -y + 10 w
  // x + 1e12 y <= 1e12,  x + 500 w >= 316.2465,  x + w <= 316.2465
  // The optimum is 0, with x = 316.2465. It used to be 9: with y = 0 the first
  // row cut that x off.
  lp.col_cost_ = {-1, 10, 0};
  lp.col_upper_ = {1, 1, 316.2465};
  lp.row_lower_ = {-kHighsInf, 316.2465, -kHighsInf};
  lp.row_upper_ = {1e12, kHighsInf, 316.2465};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1e12, 1, 500, 1, 1, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("strengthen-inequalities-large-coefficient",
          "[highs_test_mip_solver]") {
  // min 0.1 x - y + z - w
  // x - 1e12 z <= 1e12,  -111.43 <= x + 100 y + 100 w <= 457.306,
  // x + 124.386 z + 25.5 w >= -98.886
  // The optimum is -4, with x = 0, y = 2, z = -1 and w = 1. The knapsack
  // strengthening used to add the difference to 1e12, and ended at -3.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0.1, -1, 1, -1};
  lp.col_lower_ = {0, 1, -2, -1};
  lp.col_upper_ = {357.306, 2, 0, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, -111.43, -98.886};
  lp.row_upper_ = {1e12, 457.306, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {1, -1e12, 1, 100, 100, 1, 124.386, 25.5};
  checkOptimumOfPresolve(lp, -4);
}

TEST_CASE("round-row-small-coefficient-difference", "[highs_test_mip_solver]") {
  // min -x + 8 y,  0.999999999 x + 5 y <= -19634.999980365
  // Presolve rounds the row to x + 5 y <= -19635. It used to keep 0.999999999,
  // which is only 1e-9 away, and that row cuts off the optimum x = -19635.
  // With presolve off, the setup of the MIP solver rounded the side alike.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 8};
  lp.col_lower_ = {-30000, 0};
  lp.col_upper_ = {0, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-19634.999980365};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.999999999, 5};
  checkOptimumOfPresolve(lp, 19635);
}

TEST_CASE("integral-row-with-fraction-on-open-column",
          "[highs_test_mip_solver]") {
  // min b
  // (5099 + 2^-38) x - 5099 y + b = 2^-10,  x + c = 2^28 + 4
  // x = y = 2^28 is a solution with b = 0. The fraction 2^-38 is a few last
  // bits of the coefficient, but counts 2^-10 there. The setup of the MIP
  // solver left it out, since x has no bound, and rounded the sides to 1 <= 0
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 10, 10};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {std::ldexp(1.0, -10), std::ldexp(1.0, 28) + 4};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 3};
  lp.a_matrix_.value_ = {5099 + std::ldexp(1.0, -38), -5099, 1, 1, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("scale-row-to-integers", "[highs_test_mip_solver]") {
  // presolve scales a row and rounds its coefficients to integers. What that
  // changes in the activity depends on the bounds of the columns
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};

  SECTION("negative column") {
    // min -7 x + y,  59250000000000 x - 100 y <= -177750000000000
    // The scale 1/100 is not a double. It used to be infeasible, since the
    // side was rounded to one unit below x = -3.
    lp.col_cost_ = {-7, 1};
    lp.col_lower_ = {-3, -2};
    lp.col_upper_ = {0, 0};
    lp.row_upper_ = {-177750000000000};
    lp.a_matrix_.value_ = {59250000000000, -100};
    checkOptimumOfPresolve(lp, 21);
  }

  SECTION("small difference on a wide column") {
    // min -7 x + 8 y,  3.0000000005 x - 2 y <= -21837.0000036395
    // The difference to 3 used to be ignored, though it counts 3.6e-6 at the
    // optimum x = -7279. It used to end at 50960, with presolve off too: the
    // setup of the MIP solver rounded the side alike.
    lp.col_cost_ = {-7, 8};
    lp.col_lower_ = {-10000, 0};
    lp.col_upper_ = {0, 4};
    lp.row_upper_ = {-21837.0000036395};
    lp.a_matrix_.value_ = {3.0000000005, -2};
    checkOptimumOfPresolve(lp, 50953);
  }

  SECTION("multiple of an integral row on unbounded columns") {
    // 15 x + 21 y - 27 z <= 143 is 3 times 5 x + 7 y - 9 z <= 47.67, so the
    // side can be rounded to 47, although the scale 1/3 is not a double and no
    // column has an upper bound. The row x >= 1 only makes presolve return a
    // reduced model.
    lp.num_col_ = 3;
    lp.num_row_ = 5;
    lp.col_cost_ = {3, 4, 6};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 5, 11, 13, 1};
    lp.row_upper_ = {143, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
    lp.a_matrix_.start_ = {0, 3, 6, 9, 12, 13};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0};
    lp.a_matrix_.value_ = {15, 21, -27, 4, -3, 7, -2, 9, 5, 7, 3, -5, 1};

    // 0.5 x + 0.7 y - 0.9 z <= 4.76 gives the same row, although 0.7 and 0.9
    // are not exact as doubles
    for (const bool decimal : {false, true}) {
      if (decimal) {
        lp.row_upper_[0] = 4.76;
        lp.a_matrix_.value_[0] = 0.5;
        lp.a_matrix_.value_[1] = 0.7;
        lp.a_matrix_.value_[2] = -0.9;
      }
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.presolve() == HighsStatus::kOk);
      const std::vector<double>& upper = h.getPresolvedLp().row_upper_;
      REQUIRE(std::count(upper.begin(), upper.end(), 47) == 1);
      h.resetThreadScheduler(true);
    }
  }

  SECTION("integral row beyond the integers of a double") {
    // min -7 x + 10 y + 2 z,  -1e14 y - 480.47 z <= 99999999999519.53
    // Times 100, the side is 9999999999951953. The nearest double is one less,
    // which cut off y = -1 with z = 1. The optimum is -15 and used to be -13.
    lp.num_col_ = 3;
    lp.col_cost_ = {-7, 10, 2};
    lp.col_lower_ = {0, -3, 0};
    lp.col_upper_ = {1, -1, 3};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_upper_ = {99999999999519.53};
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {1, 2};
    lp.a_matrix_.value_ = {-1e14, -480.47};
    checkOptimumOfPresolve(lp, -15);
  }

  SECTION("integral row weaker than the original one") {
    // min -8 x - 3 y,  3.0000000015 x + 2 y <= 161408.000001
    // The row used to become 3 x + 2 y <= 161408, which allows points that
    // violate the original one by 8e-5. It used to end at -430414.
    lp.col_cost_ = {-8, -3};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {100000, 4};
    lp.row_upper_ = {161408.000001};
    lp.a_matrix_.value_ = {3.0000000015, 2};
    checkOptimumOfPresolve(lp, -430416);
  }
}

TEST_CASE("strengthen-inequalities-tiny-cover-ratio",
          "[highs_test_mip_solver]") {
  // The third row is -x - 1e14 y - 100 z <= 99999999999407.75. All other
  // columns together leave 0.0012 of it to y. The ratio 0.0012 / 1e14 used to
  // be rounded up to 0 instead of 1 as the coefficient of y in a cover
  // inequality, and presolve did not stop.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {-0.01, -1, 5, -1};
  lp.col_lower_ = {0, -2, 1, -1};
  lp.col_upper_ = {392.2488, 0, 3, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_.assign(4, -kHighsInf);
  lp.row_upper_ = {2000457.67904, 998.29664, 99999999999407.75, 7430800};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 11};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 2, 0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {0.8, 1e6,   25.5, 0.8,      100, 392.2488,
                         -1,  -1e14, -100, -7431000, -100};
  checkOptimumOfPresolve(lp, 0.077512);
}

TEST_CASE("strengthen-inequalities-unreachable-cover",
          "[highs_test_mip_solver]") {
  // After the root restart the best activity of a row misses its side by 2.1e-7.
  // The right hand side of a cover inequality was rounded up to 2, though its
  // only member reaches 1, and presolve did not stop.
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 1, 5, 3, 9, 7, 6, 9, 3};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {3, 1, 2, 1, 2, 1, 1, 2, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {16, 24, 7.249999999, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 24, kHighsInf, 17.999999997, 29.000014};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 8, 12, 17, 20, 23, 25, 30, 32};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 1, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 3,
                         4, 2, 3, 4, 1, 3, 4, 0, 3, 0, 1, 2, 3, 4, 2, 3};
  lp.a_matrix_.value_ = {
      8,  16,         -1,           4,            9.0000000006, 4,
      -6, 8,          -6,           -11.999999,   3,            2.000007,
      6.9999999992,   13.9999999914, 8.999999991, 4.000000001,  -5,
      -3.000000001,   -9.000000003, 7,            5,            8,
      -4, 4,          4,            2,            4,            3,
      9,  9.000007,   5,            6};
  checkOptimumOfPresolve(lp, 37);
}

TEST_CASE("chvatal-gomory-row-weaker", "[highs_test_mip_solver]") {
  // 2.9999994 x + 5 y <= -79995.98402 was rounded to 3 x + 5 y <= -79996.
  // Next to the side, a coefficient of the new row is weaker by less than 1e-9,
  // but x is about -27000, and the new row allowed points that violate the
  // original one by 2.3e-5. It used to end at 26653.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -6};
  lp.col_lower_ = {-30000, 0};
  lp.col_upper_ = {0, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-79995.98402};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {2.9999994, 5};
  checkOptimumOfPresolve(lp, 26649);
}

TEST_CASE("dual-fixing-worst-case-bound-rounding", "[highs_test_mip_solver]") {
  // Dual fixing rounded the bound 3.0000002 of y to 3 in the first model, and
  // 564.99999928 of x to 565 in the second. The points at these bounds miss the
  // row within the tolerance, and a later reduction cut them off. The optimum,
  // on the other side of the bound, had been given up for them.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};

  // presolve may end at the exact optimum or at a point that is better and
  // feasible within the tolerance
  auto checkRange = [&](const double lower, const double upper) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // min -9 x + 4 y,  3.0000002 x - 2 y <= -2841.0001894.  It used to be 8522
  lp.col_cost_ = {-9, 4};
  lp.col_lower_ = {-1000, 0};
  lp.col_upper_ = {0, 4};
  lp.row_upper_ = {-2841.0001894};
  lp.a_matrix_.value_ = {3.0000002, -2};
  checkRange(8517, 8521);

  // min -2 x + 6 y,  0.99999991 x - 2 y <= 564.99994843.  It used to be -1126
  lp.col_cost_ = {-2, 6};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1000, 4};
  lp.row_upper_ = {564.99994843};
  lp.a_matrix_.value_ = {0.99999991, -2};
  checkRange(-1130, -1128);
}

TEST_CASE("aggregator-side-rounding", "[highs_test_mip_solver]") {
  // The implied integer test rounded the side of the second row from
  // -36.0000007 to -36. That reset the implied bound on the row dual, which the
  // aggregator had tested before. It then used the missing lower side of the
  // row, and the objective became nan with status optimal.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  // min 4 x - 9 y,  2 x - 2 y <= 36.0000006,  -2 x + 8 y <= -36.0000007
  lp.col_cost_ = {4, -9};
  lp.col_lower_ = {0, -1};
  lp.col_upper_ = {30, 0};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {36.0000006, -36.0000007};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {2, -2, -2, 8};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  // the optimum is 69, and 65 is feasible within the tolerance
  REQUIRE(std::isfinite(h.getInfo().objective_function_value));
  REQUIRE(h.getInfo().objective_function_value > 65 - 1e-4);
  REQUIRE(h.getInfo().objective_function_value < 69 + 1e-4);

  h.resetThreadScheduler(true);
}

TEST_CASE("mip-cut-drops-small-coefficient", "[highs_test_mip_solver]") {
  // Written back to the columns of the model, a tableau cut has a coefficient
  // of -9.8e-10. It used to be dropped with an unchanged right hand side, and
  // scaling the cut by 4096 and rounding then made >= 7 of >= 6. That cut off
  // both solutions of value 9, and 10 was called optimal, depending on the seed
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 2;
  lp.col_cost_ = {4, 2, 1, 1, 2, 1, 1, 3, 0};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {2, 1, 1, 1, 1, 1, 1, 1, 9};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.integrality_[8] = HighsVarType::kContinuous;
  lp.row_lower_ = {20.000008, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 8};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 3, 3, 4, 6, 6, 8, 9, 11};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {9, 3, 4, 2, 5, 3, 3, 1, 2, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (HighsInt seed = 0; seed < 20; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 9) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("strengthen-keeps-side-of-row", "[highs_test_mip_solver]") {
  // Strengthening a row stores new coefficients. One that is rounded down, or
  // dropped because it is negligible, makes the row tighter unless the side
  // allows for it. In small models with other tiny coefficients this cut off
  // the optimum.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // a coefficient was rounded down. It used to be 25
  lp.col_cost_ = {4, 5, 4, 2, 7, 5, 4, 9, 9};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 1, 4};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {-0.8599989998, 14.1300000009, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, -15.6600009996};
  lp.a_matrix_.start_ = {0, 9, 16, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 3, 4, 5, 7, 8, 0, 1,
      2, 3, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {-5.6399999998, -8.31, 2.080001, 8.92, 3.95, 7.06,
      3.999999, -8.9199999993, 8.57, 6.21, 6.82, 8.8199999991, 0.54,
      0.5600000009, 5.54, -5.6699999992, -11.2799999996, -16.620001, 8.6, 17.84,
      7.9, -4.51, -0.5500000006, -17.8399999986, 17.14};
  checkRange(20, 20);

  // a term was dropped. It used to be 43
  lp.col_cost_ = {5, 7, 8, 7, 7, 3, 8, 5, 5};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 4, 2, 1, 1, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {36.9999970028, -kHighsInf, 41.9999940028, 6.7499999958,
      -12.000004};
  lp.row_upper_ = {kHighsInf, 74.2500000056, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 7, 14, 20, 23, 27};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 5, 6, 8, 1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 5,
      6, 7, 1, 5, 7, 2, 3, 4, 6};
  lp.a_matrix_.value_ = {1, 7.0000000003, 9, 9.0000000007, 1, 1, 9, 2,
      14.0000000006, 18, 18.0000000014, 2, 2, 6, 7.0000000003, 9, 9.0000000007,
      0.999994, 8, 6, -8, 6.0000000008, 0.999999995, 14.0000000006, 18,
      -3.000001, 1.9999999999};
  checkRange(36, 36);

  // a term was dropped. It used to be 42.6
  lp.col_cost_ = {7, 6, 5, 1, 8, 4};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 3, 9};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-35, 38.5000000004, 10.9804970052, 11.7565000038,
      -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 58.500008};
  lp.a_matrix_.start_ = {0, 3, 6, 11, 14, 17};
  lp.a_matrix_.index_ = {2, 4, 5, 2, 4, 5, 0, 1, 2, 3, 5, 2, 4, 5, 0, 4, 5};
  lp.a_matrix_.value_ = {6, -2.000005, -6, 6.0000000004, 3, 5, 7.0000000004, 6,
      4.999997, 1, -0.0029999993, 12.0000000038, 6, 0.001, 4, -4, 9};
  checkRange(36.9999992, 38);
}

TEST_CASE("small-coefficient-magnifies-side-error", "[highs_test_mip_solver]") {
  // A coefficient near 1e-9 divides the rounding error of the side of its row.
  // The bound of an integer column was then moved past an integer, in presolve
  // or in propagation, and the optimum was cut off.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // it used to be 44
  lp.col_cost_ = {8, 5, 1, 1, 7, 4, 6};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 3, 1, 2, 2, 1, 3};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {17, 13.999992, 3};
  lp.row_upper_ = {kHighsInf, kHighsInf, 3};
  lp.a_matrix_.start_ = {0, 6, 11, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 6, 0, 1, 2, 4, 6, 0, 1, 2, 4, 6};
  lp.a_matrix_.value_ = {2, 7, -5.0000000001, 5, -3.000005, 1, 4, 14,
      -10.0000000002, -6.00001, 2, 1, 3, -19.9999999924, 3, 4};
  checkRange(7, 7);

  // it used to be infeasible
  lp.col_cost_ = {8, 5, 8, 4, 8, 8, 5, 3, 4, 5};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 2, 1, 4, 1};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {17.4999909992, 10.7500000001, -kHighsInf, 16.9999999993, 17};
  lp.row_upper_ = {kHighsInf, kHighsInf, 11.000000005, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 8, 14, 21, 28, 32};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 9, 0, 1, 3, 4,
      6, 7, 8, 2, 4, 5, 6, 7, 8, 9, 0, 5, 8, 9};
  lp.a_matrix_.value_ = {3, 8.9999999996, 2, 3.9999999992, 6, 8, -2.000009, 9,
      2, -7, 5.0000000001, 7, 4, -7, 7.9999999994, 9, -5, 4, 4.000000005, 1, 7,
      -6, 4, 1, 7.9999999993, 4, 6, 1, -8, 9, 8, 9};
  checkRange(40, 40);

  // it used to be infeasible
  lp.col_cost_ = {2, 9, 4, 1, 1, 2, 5, 3, 1, 8};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 4, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 258.9999999706, -kHighsInf};
  lp.row_upper_ = {26.0000049962, 59.9999999882, kHighsInf, 0};
  lp.a_matrix_.start_ = {0, 6, 13, 20, 24};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 7, 9, 0, 2, 4, 5, 6, 7, 9, 0, 2, 4, 5, 6,
      7, 9, 1, 4, 7, 8};
  lp.a_matrix_.value_ = {5, 6.9999999991, 6, 1, 8, -8.0000000002, -3,
      20.9999999973, 6, 3, -7, 24, -24.000000001, -8.999999997, 62.9999999919,
      18, 9, -21.000000005, 71.999999991, 7, 8.9999999999, 3, 3.999993,
      4.9999999997};
  checkRange(24, 28);

  // A column with a large term is fixed. The side of its row falls from 54 to
  // 5.4e-9 and keeps the rounding error of its former size. It used to be
  // infeasible. The optimum is 42, and 31 within the tolerance
  lp.col_cost_ = {3, 4, 7, 9, 9, 8, 3};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 2, 4, 3, 1, 1};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {-1.79992e-05, -1.79983e-05, -3.59975e-05, -0.0001079949,
      -0.0003239847};
  lp.row_upper_ = {-1.79992e-05, kHighsInf, -3.59975e-05, -0.0001079949,
      -0.0003239847};
  lp.a_matrix_.start_ = {0, 6, 12, 18, 24, 29};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
      0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {9, 3.0000000008, 2, 2, -1.000006, -9, 9.0000000003,
      3.0000000008, 2, 2, -1.0000059998, -9, 18.0000000006, 6.0000000016, -4, 9,
      -2.0000119999, -18, 54.0000000018, 18.0000000048, -12, 27.000009,
      -6.0000360005, -54, 162.0000000054, 54.0000000144, -36, -18.0001080015,
      -162};
  checkRange(31, 42);
}

TEST_CASE("substitution-drops-small-coefficient", "[highs_test_mip_solver]") {
  // Probing substitutes a column in the fifth row. The merged coefficient is
  // 6e-10 on a binary column and was dropped, but the side of the row stayed.
  // Another coefficient of the row is 2.6e-9, and its column had to be 1 to
  // make up for the 6e-10. It used to end as optimal at 29.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {6, 9, 8, 4, 4, 4, 1, 6};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 1, 1, 1, 2, 1, 1, 2};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 10.0000069993, 13.000000036, -kHighsInf,
                   77.9999999976};
  lp.row_upper_ = {8.000000012, kHighsInf, kHighsInf, 26.0000029992, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 10, 14, 20, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 0, 2, 3, 4, 5, 6, 0, 1, 2,
                         4, 0, 2, 3, 4, 6, 7, 0, 3, 4, 6, 7};
  lp.a_matrix_.value_ = {6,
                         6,
                         3,
                         1.000000006,
                         -6.999993,
                         2.9999999997,
                         5,
                         8,
                         0.9999999993,
                         0.999999993,
                         7,
                         18,
                         9,
                         3.000000018,
                         7.9999999997,
                         -8,
                         1.999991,
                         5,
                         5,
                         7.9999999995,
                         23.9999999991,
                         5.9999730006,
                         15,
                         14.999999998,
                         23.9999999985};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("tiny-pivot-in-equation", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  SECTION("substitution") {
    // Sparsify leaves -6.62 x1 - 4.3e-10 x2 = -13.24 of the last two rows, and
    // x2 was substituted in the second row with a coefficient of 6e10. The
    // rounding errors made the model infeasible.
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = {9, 3, 6, 7, 7};
    lp.col_lower_.assign(5, 0);
    lp.col_upper_ = {2, 2, 3, 1, 1};
    lp.row_lower_ = {-kHighsInf, 7.9500000014, -5.29};
    lp.row_upper_ = {10.25, 7.9500000014, -5.29};
    lp.a_matrix_.start_ = {0, 4, 8, 12};
    lp.a_matrix_.index_ = {1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {0.98,         2.33,         1.14,  5.96,
                           7.54,         6.0100000007, -4.07, 5.48,
                           7.5399999992, -0.61,        -4.07, 5.48};
    lp.integrality_.assign(5, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 12);
  }

  SECTION("binary column that fixes all others") {
    // Sparsify leaves 5 x1 + 5 x3 + 9e-10 x6 - 10 x8 = 5.0000000009 of the
    // second and third row. Either value of x1 was taken to fix all others,
    // x6 to 0 or 2, but x6 has to be 1. It used to end as infeasible.
    lp.num_col_ = 9;
    lp.num_row_ = 4;
    lp.col_cost_ = {6, 4, 8, 6, 3, 9, 1, 3, 1};
    lp.col_lower_.assign(9, 0);
    lp.col_upper_ = {1, 1, 1, 1, 4, 1, 2, 1, 1};
    lp.row_lower_ = {1, 2.000000005, 7.000000001, -kHighsInf};
    lp.row_upper_ = {1, 2.000000005, 7.000000001, 3};
    lp.a_matrix_.start_ = {0, 4, 9, 15, 21};
    lp.a_matrix_.index_ = {2, 5, 6, 8, 1, 2, 5, 6, 8, 1, 2,
                           3, 5, 6, 8, 0, 1, 4, 6, 7, 8};
    lp.a_matrix_.value_ = {5.0000000007,
                           -9,
                           1,
                           8,
                           5,
                           10.0000000019,
                           -18,
                           2.000000005,
                           6,
                           5,
                           10.0000000019,
                           5,
                           -18,
                           2.000000001,
                           6,
                           4,
                           2.999999997,
                           4,
                           3,
                           2,
                           -4};
    lp.integrality_.assign(9, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 7);
  }
}

TEST_CASE("sparsify-small-coefficient-difference", "[highs_test_mip_solver]") {
  // min 9 x + y + 7 z + 9 w
  // 15.9999999993 x + 13 y + 7.0000000015 z + 16 w  = 60.0000000045
  //             16 x + 14 y +             16 z + 16 w >= 90
  // The optimum is 24, with y = z = 3. Presolve subtracted the first row from
  // the second one to cancel x and w, but kept w with a coefficient of -7e-10.
  // Its bounds then followed from rounding errors, and the optimum became 46.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {9, 1, 7, 9};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, 4, 4, 4};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {60.0000000045, 90};
  lp.row_upper_ = {60.0000000045, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {15.9999999993, 13, 7.0000000015, 16, 16, 14, 16, 16};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("aggregator-magnifies-side-error", "[highs_test_mip_solver]") {
  // min 0,  -1e5 d - f >= -1600036,  0.081 a - 3 d = -48.162
  // b + 4.45 c + 1e6 e - 0.156 f = -560000005.616,  -91 a + 64 c + f = 218
  // a = -2, b = c = 0, d = 16, e = -560, f = 36 is feasible. e is fixed, which
  // leaves a side of -5.616 with the rounding error of 5.6e8. Substituting f
  // with that equation divided the error by 0.156, so that the other rows of f
  // were off by more than the tolerance. HiGHS ended with a solve error, and
  // only found the optimum when it solved the MIP again without presolve
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  // a, b, c, d, e, f
  lp.col_cost_.assign(6, 0);
  lp.col_lower_ = {-kHighsInf, 0, 0, 0, -560, -8};
  lp.col_upper_ = {10, 1, 10, kHighsInf, -560, 1e6};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[1] = HighsVarType::kInteger;
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-1600036, -48.162, -560000005.616, 218};
  lp.row_upper_ = {kHighsInf, -48.162, -560000005.616, 218};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 8, 11};
  lp.a_matrix_.index_ = {3, 5, 0, 3, 1, 2, 4, 5, 0, 2, 5};
  lp.a_matrix_.value_ = {-1e5, -1, 0.081, -3, 1, 4.45, 1e6, -0.156, -91, 64, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("side-error-of-new-bound", "[highs_test_mip_solver]") {
  // min 0,  790 a + 0.001 d <= 27650.0179,  8.781 a >= 307.335
  // -0.003 b - 830 d <= -14858.575,  10 c - 0.006 b = 226.85
  // Only a = 35, b = 525, c = 23 and d = 17.9 is feasible, where a, b and c are
  // integer. With a = 35 the first row gives d a bound with the rounding error
  // of its side, divided by 0.001. The third row multiplies that by 830 and
  // divides it by 0.003, which moved the bound of b past 525. Presolve did not
  // know that the third row is not that exact, and HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  // a, b, d, c
  lp.col_cost_.assign(4, 0);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {100, 1000, 100, 100};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, 226.85, -kHighsInf, 307.335};
  lp.row_upper_ = {27650.0179, 226.85, -14858.575, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 7};
  lp.a_matrix_.index_ = {0, 2, 1, 3, 1, 2, 0};
  lp.a_matrix_.value_ = {790, 0.001, -0.006, 10, -0.003, -830, 8.781};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("bound-error-of-free-column", "[highs_test_mip_solver]") {
  // min 4 a - 5 b + 7 f,  4 a + 7 k + 2 b + 7 f = 177.9
  // 20 a + 34.9999 k + 10.00002 b + 35 f = 889.49882
  // -1e12 <= a <= 1e12 (a row),  f >= -1000,  k <= 18 integer,  b binary
  // The second row less five times the first is -0.0001 k + 0.00002 b =
  // -0.00118, so k = 12 and b = 1. The third row is a bound of a that no other
  // row needs. Its rounding error of about 1e-4 was put on both equations.
  // Presolve then did not subtract them, gave them that much room and returned
  // k = 18. Without presolve, a can be 1e12 in magnitude, where doubles are too
  // coarse to tell the values of k apart
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  // a, k, b, f
  lp.col_cost_ = {4, 0, -5, 7};
  lp.col_lower_ = {-kHighsInf, 0, 0, -1000};
  lp.col_upper_ = {kHighsInf, 18, 1, kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {177.9, 889.49882, -1e12};
  lp.row_upper_ = {177.9, 889.49882, 1e12};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 0};
  lp.a_matrix_.value_ = {4, 7, 2, 7, 20, 34.9999, 10.00002, 35, 1};
  checkOptimum(lp, kHighsOnString, 86.9);
}

TEST_CASE("scaled-column-keeps-exact-sides", "[highs_test_mip_solver]") {
  // min k + x + y + z,  4 x + 7 k + 7 y = 50,  20 x + 9 k + 35 y = 200
  // x + 7 z <= 1e12,  k <= 9 integer,  z <= 2
  // Without presolve, HiGHS still scales the model. It divides the third row by
  // 8 and multiplies x by 2, and its side is exactly 1.25e11. The scaling of x
  // counted as a rounding error of the side, so it got room of 3e-5
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  // x, k, y, z
  lp.col_cost_.assign(4, 1);
  lp.col_lower_ = {-kHighsInf, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 9, kHighsInf, 2};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {50, 200, -kHighsInf};
  lp.row_upper_ = {50, 200, 1e12};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 3};
  lp.a_matrix_.value_ = {4, 7, 7, 20, 9, 35, 1, 7};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(h.getPresolvedLp().row_upper_.back() == 1.25e11);
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-with-room-as-value", "[highs_test_mip_solver]") {
  // min x0,  0.2 x0 + x1 >= 0.1666666666
  // 57393577.9157 x5 - x1 >= 9591901709.1613625,  1.4 x5 <= 233.9750015871
  // 2.25 x5 - 0.8888888888 x2 - 0.7 x3 - 0.2 x4 = 154381.5423611112
  // The second row bounds x5 by 167.125, less room for its rounding error of
  // 2e-12. The equation then forced x5 to that bound, and the second row
  // multiplied the miss by 5.7e7. The model was called infeasible
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, -770032, 144};
  lp.col_upper_ = {1, 1, 1, 1, -770031, 191};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {0.1666666666, 9591901709.1613625, -233.9750015871,
                   154381.5423611112};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 154381.5423611112};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 9};
  lp.a_matrix_.index_ = {0, 1, 1, 5, 5, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {0.2,           1,    -1,   57393577.9157, -1.4,
                         -0.8888888888, -0.7, -0.2, 2.25};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("fixed-at-bound-with-larger-error", "[highs_test_mip_solver]") {
  // min y + x0,  1.4 x0 >= 823.2,  0.1 x0 - 0.8888888888 z = 58.8
  // 447671.8899 x1 + y >= 4434638.7413494,  1.4 x1 >= 13.8684
  // x0 + 0.01 x1 <= 588.09906,  so x0 = 588, x1 = 9.906, y = 1 and z = 0
  // The last row gives x1 an upper bound that is 1e-11 too small, and the third
  // one a lower bound of 9.906, which was moved there. x1 counted with the
  // error of the third row, and presolve called the model infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  // z, y, x0, x1
  lp.col_cost_ = {0, 1, 1, 0};
  lp.col_lower_ = {0, 0, 565, 9};
  lp.col_upper_ = {1, 1, 590, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {823.2, 58.8, 4434638.7413494, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 58.8, kHighsInf, -13.8684, 588.09906};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 6, 8};
  lp.a_matrix_.index_ = {2, 0, 2, 1, 3, 3, 2, 3};
  lp.a_matrix_.value_ = {1.4, -0.8888888888, 0.1, 1, 447671.8899, -1.4, 1,
                         0.01};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(h.getModelPresolveStatus() != HighsPresolveStatus::kInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("fixed-by-equation-at-exact-bound", "[highs_test_mip_solver]") {
  // min y - v,  1.4 x0 >= 455177.8,  0.1 x0 - 0.8888888888 z = 32512.7
  // x0 + 0.01 x1 - q = 325127.0099999999913,  700000 x1 + y <= 699999.9996955
  // y + v <= 1,  q + v <= 1.5,  and v = 1, y = 0 gives the optimum of -1
  // x0 is fixed. The equation that is left gives x1 a lower bound that is a
  // rounding error above its upper bound of 1. That bound is exact, and x1 was
  // fixed there without an error. The fourth row multiplied the miss, and
  // presolve called the feasible model infeasible
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  // z, y, v, x0, x1, q
  lp.col_cost_ = {0, 1, -1, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 305127, 0, 0};
  lp.col_upper_ = {1, 1, 1, 325132, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {455177.8,   32512.7,    325127.0099999999913,
                   -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf,      32512.7, 325127.0099999999913,
                   699999.9996955, 1,       1.5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 6, 8, 10, 12};
  lp.a_matrix_.index_ = {3, 0, 3, 3, 4, 5, 1, 4, 1, 2, 2, 5};
  lp.a_matrix_.value_ = {1.4, -0.8888888888, 0.1, 1, 0.01, -1,
                         1,   700000,        1,   1, 1,    1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 1) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("cover-of-row-with-side-error", "[highs_test_mip_solver]") {
  // min 18 z,  -5 a + 4 b + 3 c + 66520.66 f + 43009.43 g = 109530.09
  // -7.2e-6 y + 152.59 a - 122.072 b - 91.554 c - 0.192 z <= -5.0464152
  // y + 11383 c - 13691 d <= 700891,  -4 d >= 0
  // f and g are fixed at 1, and y = 700891 gives the optimum of 0. Presolve
  // cancels a, b and c in the second row and complements y. The side left is a
  // rounding error, but z had to be 1 to cover it. The optimum became 18
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 4;
  // y, a, d, b, c, z, f, g
  lp.col_cost_ = {0, 0, 0, 0, 0, 18, 0, 0};
  lp.col_lower_ = {687003, 0, 0, 0, 0, 0, 1, 1};
  lp.col_upper_ = {714779, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {109530.09, -kHighsInf, -kHighsInf, 0};
  lp.row_upper_ = {109530.09, -5.0464152, 700891, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 13, 14};
  lp.a_matrix_.index_ = {1, 3, 4, 6, 7, 0, 1, 3, 4, 5, 0, 2, 4, 2};
  lp.a_matrix_.value_ = {-5,      4,      3,        66520.66, 43009.43,
                         -7.2e-6, 152.59, -122.072, -91.554,  -0.192,
                         1,       -13691, 11383,    -4};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("side-size-after-presolve", "[highs_test_mip_solver]") {
  // min 9 z,  a + 6 b - 2 c - 5 d + 45280.045 f + 31285.849 g = 76565.894
  // -4.08e-6 y - 133.824 b + 111.52 d <= -3.46640472
  // y - 316167 a + 86008 b <= 849609,  9 c + 9 e - 2 z >= 0
  // -4 a - e + 4 z >= 0,  -8 a + 7 e <= 0
  // f and g are fixed at 1, and y = 849609 gives the optimum of 0. Presolve
  // substitutes a, which leaves 3.16e-6 y + 6.27 b - 2 c - 5 d = 2.69. This
  // side has the rounding error of the first ones, which is more than 1e-6 of a
  // unit of y. Probing didn't know how large they had been, and moved the bound
  // of y to 849610. The optimum became 9
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 6;
  // y, a, b, c, d, e, z, f, g
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 9, 0, 0};
  lp.col_lower_ = {530982, 0, 0, 0, 0, 0, 0, 1, 1};
  lp.col_upper_ = {1168236, 1, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {76565.894, -kHighsInf, -kHighsInf, 0, 0, -kHighsInf};
  lp.row_upper_ = {76565.894, -3.46640472, 849609, kHighsInf, kHighsInf, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 9, 12, 15, 18, 20};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 7, 8, 0, 2, 4, 0,
                         1, 2, 3, 5, 6, 1, 5, 6, 1, 5};
  lp.a_matrix_.value_ = {1,         6,        -2,       -5,     45280.045,
                         31285.849, -4.08e-6, -133.824, 111.52, 1,
                         -316167,   86008,    9,        9,      -2,
                         -4,        -1,       4,        -8,     7};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("row-with-side-error-is-not-infeasible", "[highs_test_mip_solver]") {
  // min 0,  0.65 d = 524.615,  -3 b - 5 c + 280 d - 2 e = 225149.8
  // -740 e + 0.005 f = -303103.991,  -8 c - 390 f - 970 g = -17208
  // 0.31 a + 6.203 g - 0.17 h = 105.281,  480 a + 3 f - 3 g >= -45.6
  // a = 0, b = 3, c = 2, d = 807.1, e = 409.6, f = 1.8, g = 17, h = 1 is
  // feasible. Each equation gives another column its value, and its rounding
  // error grows on the way. Presolve leaves
  //   48.4765 a - 26.583911 h = -26.583391
  // which this point misses by 5e-4. That is less than the rounding error of
  // the side, but propagation took the row as infeasible
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  // a, b, c, d, e, f, g, h
  lp.col_cost_.assign(8, 0);
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 5, 5, 1000, 1000, 100, 100, 10};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 1, 2, 7})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {524.615, 225149.8, -303103.991, -17208, 105.281, -45.6};
  lp.row_upper_ = {524.615, 225149.8, -303103.991, -17208, 105.281, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 5, 7, 10, 13, 16};
  lp.a_matrix_.index_ = {3, 1, 2, 3, 4, 4, 5, 2, 5, 6, 0, 6, 7, 0, 5, 6};
  lp.a_matrix_.value_ = {0.65, -3,   -5,   280,   -2,    -740, 0.005, -8,
                         -390, -970, 0.31, 6.203, -0.17, 480,  3,     -3};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("cut-of-row-with-large-side-before-presolve",
          "[highs_test_mip_solver]") {
  // min y - 18 u + 8 r + 6 t
  // 0.0001861 x + 3 a + 4 b - c = 51.4449257
  // -0.0059012004 x - 94.992 a - 126.656 b + 31.664 c + 0.718 u
  //     <= -1629.7741349748
  // 0.0008222 y - r + 2 s + 75585.933 f + 46577.35 g = 122326.1262876
  // -0.0276628392 y + 33.636 r - 67.272 s - 1.099 t <= -5478.8466062736
  // f and g are fixed at 1, which leaves a side of 162.8 in the third row with
  // the rounding error of one of 122326. The optimum is 198040, with
  // x = 276437, u = 1 and y = 198058. A cut took this side for exact and cut
  // the optimum off, which became 198046
  HighsLp lp;
  lp.num_col_ = 11;
  lp.num_row_ = 4;
  // x, a, b, c, u, y, r, s, t, f, g
  lp.col_cost_ = {0, 0, 0, 0, -18, 1, 8, 0, 6, 0, 0};
  lp.col_lower_ = {217821, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1};
  lp.col_upper_ = {335053, 1, 1, 1, 1, 396115, 3, 3, 1, 1, 1};
  lp.integrality_.assign(11, HighsVarType::kInteger);
  lp.row_lower_ = {51.4449257, -kHighsInf, 122326.1262876, -kHighsInf};
  lp.row_upper_ = {51.4449257, -1629.7741349748, 122326.1262876,
                   -5478.8466062736};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 9, 14, 18};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {
      0.0001861, 3,        4,         -1,       -0.0059012004,
      -94.992,   -126.656, 31.664,    0.718,    0.0008222,
      -1,        2,        75585.933, 46577.35, -0.0276628392,
      33.636,    -67.272,  -1.099};
  checkOptimumOfPresolve(lp, 198040);
}

TEST_CASE("simple-probing-with-bound-off-its-row", "[highs_test_mip_solver]") {
  // min 9 b1 + b3
  // 2.531847 b1 + 1.371123 b2 + x = 2.845547,  b2 + b3 >= 1
  // -8.45e-6 y + 31.582 x <= 40.802358768,  -20000 b1 + y + 1000 b3 <= 682000
  // The optimum is 0, with b2 = 1, x = 1.474424 and y = 682000. The upper bound
  // of x is 5e-10 above that value. Presolve sees that b1 = 0 puts x at its
  // upper bound, and used that bound as the value. The second row then asked
  // for y = 682000.002, which was rounded to 682001. The optimum became 10
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  // b1, b2, y, b3, x
  lp.col_cost_ = {9, 0, 0, 1, 0};
  lp.col_lower_ = {0, 0, 600000, 0, 0.3137};
  lp.col_upper_ = {1, 1, 700000, 1, 1.4744240005};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {2.845547, -kHighsInf, -kHighsInf, 1};
  lp.row_upper_ = {2.845547, 40.802358768, 682000, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 4, 2, 4, 0, 2, 3, 1, 3};
  lp.a_matrix_.value_ = {2.531847, 1.371123, 1,    -8.45e-6, 31.582,
                         -20000,   1,        1000, 1,        1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("doubleton-equation-magnifies-side-error",
          "[highs_test_mip_solver]") {
  // min 5 c,  -3.4375 a + 2.5 b - 57.50000007 c + 46.25 d = 267.8125
  // -1.375 a - 23 c + 18.499991 d + 13.999998 e = 5099.124265
  // -13.75 a + b - 230 c + 185 d + 140 e = 51081.25
  // The optimum is 0 with a = 1, b = 90, c = 0, d = 1 and e = 363. Presolve
  // almost cancels the coefficients and the side of a row, which leaves an
  // equation in two columns with coefficients of about 1e-6 and the rounding
  // error of the old side. It substituted one of the columns with that
  // equation, so that another row was off by more than the tolerance
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 5, 0, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 1000, 10, 1, 1000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {267.8125, 5099.124265, 51081.25};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 13};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {-3.4375, 2.5,       -57.50000007, 46.25,  -1.375,
                         -23,     18.499991, 13.999998,    -13.75, 1,
                         -230,    185,       140};
  checkOptimumOfPresolve(lp, 0);

  // min 17 d,  -11 a + 0.003 b = -6896.9316,  11 c - 40 d <= -199.1
  // 10 a + 6 d - 9 e = 6300.6,  30 a + 580 b - 0.007 c - 610 e <= 31423.9587
  // The optimum is 112.2 with a = 627, b = 22.8, c = 5.9, d = 6.6 and e = 1.
  // Presolve hasn't changed the first side, so it is exact and b can be
  // substituted. Else propagation fixes b, and a rounding error of 4e-11 there
  // grows until it cuts off e = 1
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 17, 0};
  lp.col_upper_ = {1000, 100, 10, 10, 10};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-6896.9316, -kHighsInf, 6300.6, -kHighsInf};
  lp.row_upper_ = {-6896.9316, -199.1, 6300.6, 31423.9587};
  lp.a_matrix_.start_ = {0, 2, 4, 7, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 3, 4, 0, 1, 2, 4};
  lp.a_matrix_.value_ = {-11, 0.003, 11, -40, 10, 6, -9, 30, 580, -0.007, -610};
  checkOptimumOfPresolve(lp, 112.2);
}

TEST_CASE("side-error-of-substitution-in-objective",
          "[highs_test_mip_solver]") {
  // min e,  30 a - 278 b + 35 c - d - e = -219
  // 100 a - 850 b + 105 c - 3 d - 3 e >= -657.29999999455
  // -5003.9999999994 b + 630.00000001 c - 18 d - 18 e = -5021.9999999994
  // 51 a - 556 b + 75 c - 2 e = -454
  // a <= 3 and b <= 1 integer,  c <= 63,  e <= 4
  // The optimum is 0 with a = 2, b = 1, c = 0 and d = 1. The first and third
  // row give 6e-10 b + 1e-8 c = 6e-10, with the rounding error of sides of
  // 5000. Presolve substituted c with that. The rows of c could take the error,
  // but the objective couldn't: HiGHS ended at 3e-5
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  // a, b, c, d, e
  lp.col_cost_ = {0, 0, 0, 0, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {3, 1, 63, kHighsInf, 4};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-219, -657.29999999455, -5021.9999999994, -454};
  lp.row_upper_ = {-219, kHighsInf, -5021.9999999994, -454};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 14, 18};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 2, 4};
  lp.a_matrix_.value_ = {30,
                         -278,
                         35,
                         -1,
                         -1,
                         100,
                         -850,
                         105,
                         -3,
                         -3,
                         -5003.9999999994,
                         630.00000001,
                         -18,
                         -18,
                         51,
                         -556,
                         75,
                         -2};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("column-singleton-in-row-with-side-error",
          "[highs_test_mip_solver]") {
  // Presolve solves the last row of its second solve for a column that is only
  // in that row, although the side has a large error: the coefficient 7.9e-16
  // has bounded another column before. Without the substitution, presolve fixed
  // the column at a bound with room for the error, the solution violated the
  // model, and the solve without presolve found no dual bound
  HighsLp lp;
  lp.num_col_ = 13;
  lp.num_row_ = 5;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 2;
  // a, b, c, d, e, f, g, h, i, j, k, l, m
  lp.col_cost_ = {1, -28, 4, 28, 5, -12, 5, 0, 0, -1, 6, 15, -3};
  lp.col_lower_.assign(13, 0);
  lp.col_lower_[5] = -11;
  for (const HighsInt col : {6, 7, 8, 10}) lp.col_lower_[col] = -kHighsInf;
  lp.col_lower_[11] = -5000;
  lp.col_upper_ = {15,        8,         1,         7,         1,
                   kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(13, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 1, 2, 4})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {20.81000000000000474, -21.95, 1.14, 67.06, -31.64};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 6, 9, 14, 16};
  lp.a_matrix_.index_ = {5,  9, 11, 12, 9, 10, 10, 11,
                         12, 1, 3,  5,  6, 10, 6,  11};
  lp.a_matrix_.value_ = {7.9e-16, 1,  -1, 1,  -1, 1, -1, 1,
                         -1,      -7, 7,  -3, -4, 2, -7, -4};
  checkOptimum(lp, kHighsOnString, 370.63, true);
}

TEST_CASE("rounded-value-of-substitution-in-objective",
          "[highs_test_mip_solver]") {
  // min y,  0.000001 x - 1.5e-12 y = 0.1,  0.000001 x + 1e-9 y <= 0.6
  // x <= 100000,  y <= 1, and four binary columns
  // The optimum is 0 with x = 100000. Presolve substituted y with the equation,
  // which gave x a cost of 666667. The bound x >= 0.1 / 0.000001 is rounded to
  // the next double above 100000, and HiGHS ended at 3e-6
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  // a, b, c, d, x, y
  lp.col_cost_ = {0, 0, 0, 0, 0, 1};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 1, 1, 1, 100000, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {0.1, -kHighsInf};
  lp.row_upper_ = {0.1, 0.6};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {4, 5, 4, 5};
  lp.a_matrix_.value_ = {0.000001, -1.5e-12, 0.000001, 1e-9};
  checkOptimumOfPresolve(lp, 0);

  // min 10 y,  0.000007201 x - 4.7e-11 y = 0.13847501397
  // 0.000007201 x + a <= 2.27695002794,  x <= 19229.97,  y <= 1 and a binary
  // The optimum is 0 with x = 19229.97. The rounding of x only moves y by
  // 1.4e-7, but that costs more than the tolerance: HiGHS ended at 1.4e-6
  lp.num_col_ = 3;
  // a, x, y
  lp.col_cost_ = {0, 0, 10};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1, 19229.97, 1};
  lp.integrality_.assign(3, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {0.13847501397, -kHighsInf};
  lp.row_upper_ = {0.13847501397, 2.27695002794};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 2, 0, 1};
  lp.a_matrix_.value_ = {0.000007201, -4.7e-11, 1, 0.000007201};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("implied-bound-with-side-error-before-probing",
          "[highs_test_mip_solver]") {
  // min 8 w,  -9 a + 60 w + 10 y = 23110,  -0.008 w + 9 y <= 86.848
  // 6 x + 6.519 d + 0.2 y = 494,  90 b - 0.009 x + 3 c = 10367.262
  // with b, c, d and w integer. The last row only allows x = 82, so y = 10 and
  // d = 0, and the second row asks for w >= 394. The optimum is 3152. Presolve
  // solves for y, and the rounding error of the side makes that 1e-9 too large.
  // This became a bound of y before probing, the second row multiplied its
  // error by 1125, and w >= 394.000002 was rounded up to 395. HiGHS ended at
  // 3160
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  // a, b, x, c, w, d, y
  lp.col_cost_ = {0, 0, 0, 0, 8, 0, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {733, 741, 893, 7, 470, 1, 40};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  for (const HighsInt col : {0, 2, 6})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {23110, -kHighsInf, 494, 10367.262};
  lp.row_upper_ = {23110, 86.848, 494, 10367.262};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 8, 11};
  lp.a_matrix_.index_ = {0, 4, 6, 4, 6, 2, 5, 6, 1, 2, 3};
  lp.a_matrix_.value_ = {-9, 60, 10, -0.008, 9, 6, 6.519, 0.2, 90, -0.009, 3};
  checkOptimumOfPresolve(lp, 3152);
}

TEST_CASE("variable-bound-with-side-error", "[highs_test_mip_solver]") {
  // max x + 2 a + b,  a + b <= 1,  c = 1,  with a, b and c binary, x integer
  // 0.000273 x + 0.002588 a + 93690565.456 c <= 93690568.025476
  // 0.000982 x + 0.020838 b + 75612430.827 c <= 75612440.069584
  // Both rows allow x = 9412 with a = b = 0, and that is the optimum. When
  // presolve removes c, the sides that are left have the rounding errors of the
  // large ones. The small coefficients of x magnify them, and the bounds of x
  // at a = 0 and at b = 0 were rounded down to 9411. HiGHS ended at 9411
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  // x, a, b, c
  lp.col_cost_ = {-1, -2, -1, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {200000, 1, 1, 1};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {1, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {1, 1, 93690568.025476, 75612440.069584};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 6, 9};
  lp.a_matrix_.index_ = {3, 1, 2, 0, 1, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {1,        1,        1,
                         0.000273, 0.002588, 93690565.456,
                         0.000982, 0.020838, 75612430.827};
  checkOptimumOfPresolve(lp, -9412);
}

TEST_CASE("strengthened-row-keeps-error", "[highs_test_mip_solver]") {
  // Presolve strengthens the coefficients of a row to about 1e-6 or less. The
  // side then holds the rounding error of the large coefficient. That is small,
  // but rounding the new row to integers magnified it and cut off the optimum
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  SECTION("coefficients of one row") {
    // min c - e,  2 a + c >= 8000
    // 5 a + 0.0000007 b - 6500.0000009 d + 0.0000009 e <= -0.0000014
    // The optimum is 5399, with a = 1300, b = -2, d = 1 and e = 1. It used to
    // end at 5400
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, 1, 0, -1};
    lp.col_lower_ = {0, -2, 0, 0, 0};
    lp.col_upper_ = {1300, 0, 7000, 1, 1};
    lp.integrality_.assign(5, HighsVarType::kInteger);
    lp.row_lower_ = {8000, -kHighsInf};
    lp.row_upper_ = {kHighsInf, -0.0000014};
    lp.a_matrix_.start_ = {0, 2, 6};
    lp.a_matrix_.index_ = {0, 2, 0, 1, 3, 4};
    lp.a_matrix_.value_ = {2, 1, 5, 0.0000007, -6500.0000009, 0.0000009};
    checkOptimumOfPresolve(lp, 5399);
  }

  SECTION("coefficients of several columns") {
    // min 7 a - 6 b,  -5 e - 9 f <= -837000
    // -372000.0000002 b + c + 0.0000002 e + 4 f >= 0
    // -4 c - 4 d + 3 f >= 278996,  -3 a + b - d <= 0
    // The optimum is -6, with b = d = e = 1 and f = 93000. It used to end at 0
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = {7, -6, 0, 0, 0, 0};
    lp.col_lower_.assign(6, 0);
    lp.col_upper_ = {1, 1, 1, 1, 1, 93000};
    lp.integrality_.assign(6, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 0, 278996, -kHighsInf};
    lp.row_upper_ = {-837000, kHighsInf, kHighsInf, 0};
    lp.a_matrix_.start_ = {0, 2, 6, 9, 12};
    lp.a_matrix_.index_ = {4, 5, 1, 2, 4, 5, 2, 3, 5, 0, 1, 3};
    lp.a_matrix_.value_ = {
        -5, -9, -372000.0000002, 1, 0.0000002, 4, -4, -4, 3, -3, 1, -1};
    checkOptimumOfPresolve(lp, -6);
  }
}

TEST_CASE("strengthened-coefficient-with-side-error",
          "[highs_test_mip_solver]") {
  // min 16 b + 10 n + 4 o,  8.528 j <= 3420.228
  // 12 a + 6 g + 10 h + 10 j <= 9799.5,  6 d - 5 l <= -371,  -9 c = -4680
  // -9 d + 0.07 f = -322.16,  -0.003 k - 2 m = -312.384
  // 10 a + 2 d - 8.701 i + 0.713 m = 4981.826,  a - 6 j - 1.448 n <= -1920.604
  // 0.008 a - 0.04 f + 5 h = -7.632,  12 e + 7 k = 7880,  g + 9 o >= 9.5
  // 5.185 b + 11 f >= 6548.965,  0.02 b - 10 e >= -5812.72
  // 4 c + 0.09 l = 2090.89
  // The optimum is 6198, with g = 1 and o = 1. Presolve strengthens the
  // coefficients of the second row with the bounds that other rows imply for a
  // and j. Those have the rounding errors of their rows, and so had the new
  // coefficients. Later reductions magnified the error until g = 1 was cut off,
  // and HiGHS ended at 6202 with o = 2
  HighsLp lp;
  lp.num_col_ = 15;
  lp.num_row_ = 14;
  // a, b, c, d, e, f, g, h, i, j, k, l, m, n, o
  lp.col_cost_ = {0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 4};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, -3, 0, -3, 0};
  lp.col_upper_ = {996, 434, 646, 669, 701, 560, 1, 1,
                   2,   713, 839, 194, 350, -2,  7};
  lp.integrality_.assign(15, HighsVarType::kContinuous);
  for (const HighsInt col : {6, 7, 8, 10, 13, 14})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -4680,  -322.16,
                   -312.384,   4981.826,   -kHighsInf, -7.632, 7880,
                   9.5,        6548.965,   -5812.72,   2090.89};
  lp.row_upper_ = {3420.228,  9799.5,    -371,      -4680,  -322.16,
                   -312.384,  4981.826,  -1920.604, -7.632, 7880,
                   kHighsInf, kHighsInf, kHighsInf, 2090.89};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 5, 7, 8, 10, 12, 16, 19, 22, 24, 26, 28, 30, 32};
  lp.a_matrix_.index_ = {9, 0, 6,  7, 9, 3, 11, 2,  3, 5,  10, 12, 0, 3, 8, 12,
                         0, 9, 13, 0, 5, 7, 4,  10, 6, 14, 1,  5,  1, 4, 2, 11};
  lp.a_matrix_.value_ = {8.528, 12,   6,      10,    10,    6,   -5,     -9,
                         -9,    0.07, -0.003, -2,    10,    2,   -8.701, 0.713,
                         1,     -6,   -1.448, 0.008, -0.04, 5,   12,     7,
                         1,     9,    5.185,  11,    0.02,  -10, 4,      0.09};
  checkOptimumOfPresolve(lp, 6198);
}

TEST_CASE("side-of-presolved-row-needs-room", "[highs_test_mip_solver]") {
  // min 16 w,  -650 a + 0.001 x = -629199.1952,  4 x - y = 3125.2
  // -10 b - 2 y + 3.184 w = -3743.9904,  8 w + 9 c >= 52.67
  // -3 x + 0.007 w - 0.776 c >= -2415.9212
  // The optimum is 70.4, with a = 968, x = 804.8, y = 94, b = 357, w = 4.4 and
  // c = 2. The last row holds with equality there. Each equation gives another
  // column its value, so the rounding error of the first side grows on the way
  // to that row, and is more than the tolerance there. The search took the side
  // for exact and cut the optimum off, which became 120.65
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  // a, b, x, y, w, c
  lp.col_cost_ = {0, 0, 0, 0, 16, 0};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1000, 1000, 1000, 100, 10, 10};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 1, 5})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {-629199.1952, 3125.2, -3743.9904, 52.67, -2415.9212};
  lp.row_upper_ = {-629199.1952, 3125.2, -3743.9904, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7, 9, 12};
  lp.a_matrix_.index_ = {0, 2, 2, 3, 1, 3, 4, 4, 5, 2, 4, 5};
  lp.a_matrix_.value_ = {-650,  0.001, 4, -1, -10,   -2,
                         3.184, 8,     9, -3, 0.007, -0.776};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    checkOptimum(lp, presolve, 70.4, false, 1e-4);

  // min 6 w,  -10 a - 0.001 x = -4030.1595,  -60 x - 3 y = -10817.4
  // 7 c - 830 y + 1.706 z = -344588.323,  7 b - 570 z - 8 w = -2634.6
  // -0.52 d - 11 w + 2 e = -100.9
  // The optimum is 52.2, with a = 403, x = 159.5, y = 415.8, c = 74, z = 4.5,
  // b = 0, w = 8.7, d = 10 and e = 0. It became 55.04
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  // a, b, c, d, x, y, z, w, e
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 6, 0};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {1000, 1, 100, 10, 1000, 1000, 10, 10, 5};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (const HighsInt col : {4, 5, 6, 7})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-4030.1595, -10817.4, -344588.323, -2634.6, -100.9};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 2, 4, 7, 10, 13};
  lp.a_matrix_.index_ = {0, 4, 4, 5, 2, 5, 6, 1, 6, 7, 3, 7, 8};
  lp.a_matrix_.value_ = {-10, -0.001, -60, -3,    7,   -830, 1.706,
                         7,   -570,   -8,  -0.52, -11, 2};
  checkOptimum(lp, kHighsOnString, 52.2, false, 1e-4);

  // min a + b - x - y,  -5e-7 x + 0.000600002 y = 0.019796066
  // 3e-8 a + 240 b - 3e-8 x >= 11564337600.00000027
  // The optimum is -15951815282, with a = -15999999983, b = 48184742, x = 8 and
  // y = 33. The side of the last row is 1.2e10, and 1e-15 of it is a room of
  // 1e-5. The search used it, the original model refused the solution, and the
  // MIP was solved a second time
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1, -1, -1};
  lp.col_lower_ = {-kHighsInf, 48184738, 0, 0};
  lp.col_upper_ = {kHighsInf, 48184742, 70, 33};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {0.019796066, 11564337600.00000027};
  lp.row_upper_ = {0.019796066, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 2};
  lp.a_matrix_.value_ = {-5e-7, 0.000600002, 3e-8, 240, -3e-8};
  checkOptimum(lp, kHighsOnString, -15951815282.0, false, 1e4);
}

TEST_CASE("singleton-row-with-side-error-above-a-unit",
          "[highs_test_mip_solver]") {
  // min 14 w,  4 a + 0.003 v = 2468.1509,  200 v + 0.28 x = 10081.364
  // -5 x + 0.007 y = -381.1213,  -810 y + 11 z = -43726.4
  // 570 z + 6 w >= 4956,  9 <= w <= 10
  // The optimum is 126, with a = 617, v = 50.3, x = 76.3, y = 54.1, z = 8.6 and
  // w = 9. Each equation gives another column its value, and that leaves a row
  // in w alone, whose side is off by more than one unit in the bound of w.
  // Presolve only had room for a hundredth of a unit and rounded the bound up,
  // and the optimum became 140
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  // a, v, x, y, z, w
  lp.col_cost_ = {0, 0, 0, 0, 0, 14};
  lp.col_lower_ = {0, 0, 0, 0, 0, 9};
  lp.col_upper_ = {1000, 100, 100, 100, 10, 10};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[5] = HighsVarType::kInteger;
  lp.row_lower_ = {2468.1509, 10081.364, -381.1213, -43726.4, 4956};
  lp.row_upper_ = {2468.1509, 10081.364, -381.1213, -43726.4, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
  lp.a_matrix_.value_ = {4, 0.003, 200, 0.28, -5, 0.007, -810, 11, 570, 6};
  checkOptimumOfPresolve(lp, 126);

  // 570 z + w >= 4956 and w >= 54. The room is now more than ten units, and
  // the row must not take w back below the bound that it has
  lp.a_matrix_.value_[9] = 1;
  lp.col_lower_[5] = 54;
  lp.col_upper_[5] = 10000;
  checkOptimum(lp, kHighsOnString, 756);

  // max or min x,  2^-21 x + 3 y = 3e9 + 2^-21 k,  2 y = 2e9
  // 0 <= x <= 100 integer, with k = 99 or 1. That leaves a row in x alone. With
  // such a coefficient the feasibility tolerance alone gives room for more than
  // a unit of x, but it must not take x past the bound that it has. HiGHS would
  // solve the MIP again. The optima are 100 and 0 within the tolerance
  const double small = std::ldexp(1.0, -21);
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {100, 4e9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {0, 1, 1};
  lp.a_matrix_.value_ = {small, 3, 2};
  for (const bool maximize : {true, false}) {
    lp.sense_ = maximize ? ObjSense::kMaximize : ObjSense::kMinimize;
    lp.row_lower_ = {3e9 + small * (maximize ? 99 : 1), 2e9};
    lp.row_upper_ = lp.row_lower_;
    checkOptimum(lp, kHighsOnString, maximize ? 100 : 0);
  }

  // min 28 z,  -67389.261 f + 0.002 x + 81 y = -4891111024.3641
  // 10 x + 0.0092 z >= 79.5,  f = 72580, y and z integer
  // The optimum is 0, with x = 7.95, y = 19 and z = 0. Presolve takes f out of
  // the first row. The side left has the rounding error of 4.9e9, and x gets
  // that error divided by 0.002. The second row then said z >= 0.7. With room
  // for half a unit only, z became 1
  lp.sense_ = ObjSense::kMinimize;
  lp.num_col_ = 4;
  // f, x, z, y
  lp.col_cost_ = {0, 0, 28, 0};
  lp.col_lower_ = {72580, 0, 0, 0};
  lp.col_upper_ = {72580, 10, 1, 40};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-4891111024.3641, 79.5};
  lp.row_upper_ = {-4891111024.3641, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 3, 1, 2};
  lp.a_matrix_.value_ = {-67389.261, 0.002, 81, 10, 0.0092};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("large-terms-that-cancel", "[highs_test_mip_solver]") {
  // Only small coefficients are left in a row once its large terms cancel. The
  // rounding error of the large ones stays, and a small coefficient magnifies
  // it. Presolve looked for that error in the sides and the activity of the
  // row, which are small
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // min 0,  -220000.000003 x + 0.000003 y + 2 w = 0,  2 z + 9 w >= 990010
  // x = 1, y = 1, z = 5 and w = 110000 is feasible. HiGHS returned infeasible:
  // the first row gives y >= 1.000005 as doubles
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  // x, y, z, w
  lp.col_cost_.assign(4, 0);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 1, 6, 110000};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {0, 990010};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 3, 2, 3};
  lp.a_matrix_.value_ = {-220000.000003, 0.000003, 2, 2, 9};
  checkOptimum(lp, kHighsOnString, 0);

  // min 6 z,  5.68e-9 x + 4 z = 54.528,  9.6e9 y - x >= 0
  // The optimum is 0, with x = 9.6e9 and y = 1. In terms of y and z the second
  // row is 9.6e9 y + 4 / 5.68e-9 z >= 9.6e9, and y = 1 misses it by a rounding
  // error. HiGHS returned 6
  lp.num_col_ = 3;
  // x, y, z
  lp.col_cost_ = {0, 0, 6};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {9.6e9, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {54.528, 0};
  lp.row_upper_ = {54.528, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 2, 0, 1};
  lp.a_matrix_.value_ = {5.68e-9, 4, -1, 9.6e9};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("coefficient-left-by-substitution", "[highs_test_mip_solver]") {
  // A substitution would leave a coefficient that is the small difference of two
  // large ones, with their rounding error. The row that is left has another
  // coefficient of that size, so the error took the bound of its column past an
  // integer. Presolve must not do such a substitution
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.num_row_ = 1;

  // min -2 x,  1500000.000001 x - 0.000001 y - 2 z = 0
  // The optimum is -2, with x = 1, y = 1 and z = 750000. It was 0. Probing finds
  // that z is a multiple of x
  lp.num_col_ = 3;
  lp.col_cost_ = {-2, 0, 0};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1, 1, 800000};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {0};
  lp.row_upper_ = {0};
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1500000.000001, -0.000001, -2};
  checkOptimumOfPresolve(lp, -2);

  // min -z,  3 y - 276270 z = 0,  0.000004 x - 4 y + 368360.000004 z = 0.000004
  // The optimum is -1, with x = 0, y = 92090 and z = 1. It was 0. Here the first
  // row gives the substitution of y
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, -1};
  lp.col_upper_ = {1, 400000, 1};
  lp.row_lower_ = {0, 0.000004};
  lp.row_upper_ = {0, 0.000004};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {3, -276270, 0.000004, -4, 368360.000004};
  checkOptimumOfPresolve(lp, -1);
}

TEST_CASE("sparsify-large-side", "[highs_test_mip_solver]") {
  // min 7 b + 3 c
  //           1.7 b         - 8.5 d            + 1e7 z =  4.16e12
  // -7e5 a +      b - 7e5 c -   5 d - 0.7291 y +     z = -284003.28095
  //    2 a +    2 b                 +   1.23 y        <=  7.535
  // with a, b, c and d binary. The optimum is 0, with a = 1, y = 4.5 and
  // z = 416000. Presolve subtracted a multiple of the first row from the second
  // one to cancel b and d. The side of the second row became -2.4e12, where
  // doubles are 4.9e-4 apart. y could then not be 4.5, and the optimum became 3
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  // a, b, c, d, y, z
  lp.col_cost_ = {0, 7, 3, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, 3.5, 415999};
  lp.col_upper_ = {1, 1, 1, 1, 5.5, 416001};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {4.16e12, -284003.28095, -kHighsInf};
  lp.row_upper_ = {4.16e12, -284003.28095, 7.535};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 9, 12};
  lp.a_matrix_.index_ = {1, 3, 5, 0, 1, 2, 3, 4, 5, 0, 1, 4};
  lp.a_matrix_.value_ = {1.7, -8.5,    1e7, -7e5, 1, -7e5,
                         -5,  -0.7291, 1,   2,    2, 1.23};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("sparsify-magnifies-side-error", "[highs_test_mip_solver]") {
  // min 6 x + 3 z + 12 w
  // -4 x    -    0.00366 y +     20 z +      4 w  = -1846.09302
  // 70.302 x + 0.06436608 y - 351.76 z - 70.352 w <= 32466.05765376
  // -5 x                              +      3 w <= 2
  // The optimum is 0, with y = 504397. Presolve added 17.588 times the first
  // row to the second one to cancel z and w. That left -0.05 x - 6e-6 y on the
  // left. The sides, which are 32000 in size, almost cancelled as well, and
  // their rounding error was more than 1e-6 of a unit of y. The bound of y was
  // rounded to 504398, and the optimum became 18.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {6, 0, 3, 12};
  lp.col_lower_ = {0, 503851, 0, 0};
  lp.col_upper_ = {1, 504943, 1, 1};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-1846.09302, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {-1846.09302, 32466.05765376, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 0, 3};
  lp.a_matrix_.value_ = {-4,         -0.00366, 20,      4,  70.302,
                         0.06436608, -351.76,  -70.352, -5, 3};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("sparsify-magnifies-side-error-of-equation",
          "[highs_test_mip_solver]") {
  // min a + b + c + d + z
  // a - 2 b - 5 c + 6 d + 52196.861 f + 86904.825 g = 139101.686
  // -17.12 (a - 2 b - 5 c + 6 d) - 5.97e-5 y - 1.984 z <= -43.0308645
  // y - 9030 b + 3574 d <= 720785
  // f and g are fixed at 1. The optimum is 0, with y = 720785. Without f and g
  // the side of the equation is 0, but -1.5e-11 in doubles. Presolve added the
  // equation 17.12 times to the second row, which holds y with a small
  // coefficient that the equation lacks. That error was more than 1e-6 of a
  // unit of y. The bound of y was rounded to 720786, and the optimum became 1.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 3;
  // a, y, b, c, d, z, f, g
  lp.col_cost_ = {1, 0, 1, 1, 1, 1, 0, 0};
  lp.col_lower_ = {0, 704035, 0, 0, 0, 0, 1, 1};
  lp.col_upper_ = {1, 737535, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {139101.686, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {139101.686, -43.0308645, 720785};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 12, 15};
  lp.a_matrix_.index_ = {0, 2, 3, 4, 6, 7, 0, 1, 2, 3, 4, 5, 1, 2, 4};
  lp.a_matrix_.value_ = {1,         -2,     -5,         6,     52196.861,
                         86904.825, -17.12, -0.0000597, 34.24, 85.6,
                         -102.72,   -1.984, 1,          -9030, 3574};
  checkOptimumOfPresolve(lp, 0);

  // min 3 z - 3 y
  // 3.93748 a + 1.65004 x - 10.5 y + 55.49994 z = -2678462.73666
  // 18.3750006 a + 7.7 x - 49 y + 259.0000006 z = -12499492.774994
  // The optimum is -765384, with a = 3, x = 33, y = 255135 and z = 7. The
  // second row is almost 14 / 3 times the first one. Subtracting that leaves
  // small coefficients and a side with the rounding error of 1.2e7, and HiGHS
  // returned infeasible
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  // a, x, y, z
  lp.col_cost_ = {0, 0, -3, 3};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {10, 100, 1000000, 9};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {-12499492.774994, -2678462.73666};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {18.3750006, 7.7,     -49,   259.0000006,
                         3.93748,    1.65004, -10.5, 55.49994};
  checkOptimumOfPresolve(lp, -765384);
}

TEST_CASE("sparsify-magnifies-side-error-in-probing",
          "[highs_test_mip_solver]") {
  // min -y
  // -5 a + 9 b - 8 c - d + 89431.278 f + 28928.829 g = 118360.107
  // -34.184 (-5 a + 9 b - 8 c - d) - 7.14e-6 y - 1.982 e <= -1.17104568
  // y - 41964 c + 95105 d + 21687 e <= 164012,  17 b + 12 c + 26 h - 9 k <= 31
  // f and g are fixed at 1. The optimum is -164012. As in the case above,
  // presolve added a multiple of the equation to the second row, and the error
  // of its side was more than 1e-6 of a unit of y. Probing then lost all points
  // with e = 0, and the optimum became -142325
  HighsLp lp;
  lp.num_col_ = 10;
  lp.num_row_ = 4;
  // y, a, b, c, d, e, f, g, h, k
  lp.col_cost_ = {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_lower_ = {65973, 0, 0, 0, 0, 0, 1, 1, 0, 0};
  lp.col_upper_ = {262051, 3, 3, 3, 3, 1, 1, 1, 1, 1};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {118360.107, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {118360.107, -1.17104568, 164012, 31};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 12, 16, 20};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 6, 7, 0, 1, 2, 3,
                         4, 5, 0, 3, 4, 5, 2, 3, 8, 9};
  lp.a_matrix_.value_ = {-5,        9,        -8,     -1,       89431.278,
                         28928.829, -7.14e-6, 170.92, -307.656, 273.472,
                         34.184,    -1.982,   1,      -41964,   95105,
                         21687,     17,       12,     26,       -9};
  checkOptimumOfPresolve(lp, -164012);
}

TEST_CASE("sparsify-rounding-error-of-large-coefficients",
          "[highs_test_mip_solver]") {
  // min e,  932535.722 a + 1865071.722 b + 0.278 c + 1865072 d - 0.1 e
  //         = 2040016.122
  // 37301440.278 a + 74602880 b + 0.278 c + 74602880 d - 4 e <= 81600656.556
  // -9325360 a - 18650720 b - 18650720 d + e = -20400164
  // a, b, c, d binary,  e <= 19210241 integer
  // The optimum is 7575916 with a = b = c = 1 and d = 0. Probing turns the
  // first and the last row into multiples of a + b - c = 1. Rounded, one
  // cancels the other in units of 18650720, but not in the units of the model.
  // Sparsify tested the first and did the second, which left coefficients
  // of 3.7e-9 with a side of 2.7e-9, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0, 0, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 1, 1, 1, 19210241};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {2040016.122, -kHighsInf, -20400164};
  lp.row_upper_ = {2040016.122, 81600656.556, -20400164};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 14};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 3, 4};
  lp.a_matrix_.value_ = {932535.722,   1865071.722, 0.278,     1865072,  -0.1,
                         37301440.278, 74602880,    0.278,     74602880, -4,
                         -9325360,     -18650720,   -18650720, 1};
  checkOptimumOfPresolve(lp, 7575916);
}

TEST_CASE("sparsify-magnifies-dropped-term", "[highs_test_mip_solver]") {
  // min -y,  -147199999.999998 x - 0.000002 y + 4 z >= 147200000
  // z - 36800000 x = 36800000,  x and y binary,  z <= 73600000 integer
  // The rows say y <= x, so the optimum is -1. Presolve took 4 times the
  // equation from the first row. That left 5e-14 z, which was dropped although
  // it is worth twice the coefficient of y, and y was fixed at 0
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, -1, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 73600000};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {147200000, 36800000};
  lp.row_upper_ = {kHighsInf, 36800000};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {-147199999.999998, -0.000002, 4, -36800000, 1};
  checkOptimumOfPresolve(lp, -1);
}

TEST_CASE("clique-of-row-within-tolerance", "[highs_test_mip_solver]") {
  // min -2 x + 9 y + 8 z
  //  2 u x - (3 + 0.7 u) y +     (1 + 1.7 u) z <= -3 - 0.7 u
  // -4 u x + (6 + 1.4 u) y -     (2 + 2.4 u) z  =  6 + 1.4 u
  // x <= 1, y <= 2, z <= 3, all integer. The optimum is 9 at y = 1. Within the
  // feasibility tolerance x can also be 1, which gives 7. Probing derived x = 0
  // from the small coefficients of x and stored it as a clique. Presolve then
  // removed both rows as redundant within the tolerance and fixed x at 1. The
  // clique moved y to 2, and the optimum became 40.
  for (const double u : {1e-9, 1e-7}) {
    HighsLp lp;
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {-2, 9, 8};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {1, 2, 3};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 6 + 1.4 * u};
    lp.row_upper_ = {-3 - 0.7 * u, 6 + 1.4 * u};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 3, 6};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
    lp.a_matrix_.value_ = {2 * u,  -3 - 0.7 * u, 1 + 1.7 * u,
                           -4 * u, 6 + 1.4 * u,  -2 - 2.4 * u};
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().mip_solved_again == 0);
      REQUIRE(h.getInfo().objective_function_value > 7 - 1e-4);
      REQUIRE(h.getInfo().objective_function_value < 9 + 1e-4);
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("clique-through-continuous-column", "[highs_test_mip_solver]") {
  // Rows with small coefficients that points miss by less than the feasibility
  // tolerance. A continuous column carries such a miss on to an integer column.
  // Presolve stored the clique or variable bound that follows and removed the
  // row as redundant. What it had stored then cut off the optimum
  auto check = [&](const HighsLp& lp, const double relaxed,
                   const double optimum) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().objective_function_value > relaxed - 1e-6);
      REQUIRE(h.getInfo().objective_function_value < optimum + 1e-6);
    }
  };

  // Probing, min -4 a - b
  // b >= 0,  1.0107e-6 b - 5.51e-8 y <= 0,  2 a + 0.1034482758 y <= 3
  // The optimum is -4, or -5 within the tolerance. It used to be -1
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {-4, -1, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 29};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {0, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5};
  lp.a_matrix_.index_ = {1, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1, 1.0107e-6, -5.51e-8, 2, 0.1034482758};
  check(lp, -5, -4);

  // Enumeration, min -a - 9 i - 7 b
  // 1.0211e-6 a + 4.15e-8 i + 7.6e-8 y <= 1.9e-6,  -2 i + 0.12 y >= 0,
  // b + 0.04 y <= 1,  b - 0.08 y <= 0.5,  6 a - 3 i + 8 b <= 7
  // The optimum is -9, or -10 within the tolerance. It used to be -1
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  lp.col_cost_ = {-1, -9, -7, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, 3, 1, 25};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {-1.9e-6, 0, -1, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 0.5, 7};
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9, 12};
  lp.a_matrix_.index_ = {0, 1, 3, 1, 3, 2, 3, 2, 3, 0, 1, 2};
  lp.a_matrix_.value_ = {-1.0211e-6, -4.15e-8, -7.6e-8, -2, 0.12, -1,
                         -0.04,      1,        -0.08,   6,  -3,   8};
  check(lp, -10, -9);

  // Variable bound of a row, min -a - b - c + y
  // 5e-7 c + 0.3 w - 2e-5 y <= 0,  a + y <= 1,  b <= 2 y,  c + y <= 1
  // The first row gives y >= 0.025 c, which was merged into another row after
  // the first one was removed. The optimum is -1, or -2 within the tolerance.
  // It used to be -0.5
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {-1, -1, -1, 0, 1};
  lp.col_lower_ = {0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 2, 1e5};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_.push_back(HighsVarType::kContinuous);
  lp.row_lower_ = {-kHighsInf, -2, 0, -kHighsInf};
  lp.row_upper_ = {0, kHighsInf, kHighsInf, 1};
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9};
  lp.a_matrix_.index_ = {2, 3, 4, 0, 4, 1, 4, 2, 4};
  lp.a_matrix_.value_ = {5e-7, 0.3, -2e-5, -2, -2, -1, 2, 1, 1};
  check(lp, -2, -1);
}

TEST_CASE("clique-outlives-scaled-row", "[highs_test_mip_solver]") {
  // The first row has coefficients of about one for the binary columns and of
  // 9e7 for a continuous column. Probing found cliques in it, and presolve then
  // scaled it down by 2^26. After a restart it was removed as redundant, since
  // no point missed it by more than 1e-6 any more, which is 67 in the row of
  // the model. The cliques stayed and cut off the optimum
  auto check = [&](const HighsLp& lp, const HighsInt random_seed,
                   const double optimum) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("random_seed", random_seed) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-4);
  };
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;

  // The optima were computed in rational arithmetic
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {3, 0, -1, -5, 0, -1, -1};
  lp.col_lower_ = {0, 0, 0, 0, 0, 1.25, 859.25};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1.250000001, 1720.25};
  lp.integrality_ = {HighsVarType::kInteger,   HighsVarType::kInteger,
                     HighsVarType::kInteger,   HighsVarType::kInteger,
                     HighsVarType::kInteger,   HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-112769926.2613540012, -kHighsInf, 11720265.75,
                   97611211.5554228956};
  lp.row_upper_ = {kHighsInf, 46574607.1397576984, kHighsInf,
                   97611211.5554228956};
  lp.a_matrix_.start_ = {0, 3, 5, 8, 10, 12, 14, 16};
  lp.a_matrix_.index_ = {0, 1, 3, 1, 3, 0, 1, 3, 0, 1, 0, 2, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-1.5,      -7000,     -1,   -8370, 93768500, -1,
                         8000,      0.0000228, -1,   5000,  -0.5,     0.5,
                         -90215939, 37265000,  9089, 2980};
  for (HighsInt seed = 0; seed < 3; seed++) check(lp, seed, -1292.7508575);

  // Here it is the second row, and only few seeds lead to the restart
  lp.num_col_ = 15;
  lp.num_row_ = 5;
  lp.col_cost_ = {3.91, 3, 6,     0, -7, -2,    -5, 8.01,
                  -5,   0, -5.98, 0, -8, -2.12, 6};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -1, 1.25, -2.75, 1};
  lp.col_upper_ = {1, 1, 1,  1, 1,           1,       1, 1,
                   1, 1, -1, 0, 1.250000001, 1720.25, 1};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, -112769925.6184968584, -kHighsInf,
                   11720266.8055555555, 97611212.5554228956};
  lp.row_upper_ = {-80104328528.4076665333, kHighsInf, 46574411.1397576984,
                   kHighsInf, 97611212.5554228956};
  lp.a_matrix_.start_ = {0,  3,  7,  11, 15, 16, 20, 21,
                         23, 26, 28, 29, 32, 34, 37, 37};
  lp.a_matrix_.index_ = {0, 2, 4, 1, 2, 3, 4, 0, 1, 2, 4, 1, 2,
                         3, 4, 0, 0, 1, 2, 4, 3, 2, 3, 0, 1, 2,
                         2, 3, 4, 0, 1, 3, 1, 2, 0, 3, 4};
  lp.a_matrix_.value_ = {-0.3333333333,
                         -8975,
                         1,
                         -1.5,
                         -7419,
                         1.25,
                         -1,
                         0.6666666666,
                         0.1428571428,
                         5288,
                         -1,
                         0.1111111111,
                         -8372,
                         0.5555555555,
                         93768501.5554,
                         0.4,
                         -0.3333333333,
                         -1,
                         8456,
                         0.0000228,
                         1,
                         -5484,
                         0.5555555555,
                         -2,
                         -1,
                         4826,
                         6622,
                         -0.6,
                         -2,
                         -1,
                         -0.5,
                         0.5,
                         -90215938.9476,
                         37265396.8969,
                         -62161238.4158,
                         9089,
                         2980};
  for (HighsInt seed : {0, 191, 196}) check(lp, seed, -2745.76);
}

TEST_CASE("merge-nearly-parallel", "[highs_test_mip_solver]") {
  // Presolve merged two columns or two rows whose coefficients differ by less
  // than 1e-9. The merged row missed by that much, a later step divided the
  // miss by a small coefficient, and both models ended as infeasible.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().mip_solved_again == 0);
      REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
      REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
      h.resetThreadScheduler(true);
    }
  };

  // the first and the last column. The optimum is 9
  lp.col_cost_ = {6, 9, 3, 6};
  lp.col_upper_ = {3, 1, 4, 4};
  lp.row_lower_ = {19.0000000008};
  lp.row_upper_ = {19.0000000008};
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {15.0000000001, -1e-7, 4, 15.0000000008};
  checkRange(9, 9);

  // the two rows. The optimum is 60, or 29 within the feasibility tolerance
  lp.col_cost_ = {6, 7, 9, 8};
  lp.col_upper_ = {3, 2, 3, 3};
  lp.row_lower_ = {33.0000002988, 99.0000008984};
  lp.row_upper_ = {kHighsInf, 99.0000008984};
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {9e-7,   15.9999999991, 0.9999992, 13.9999999997,
                         2.7e-6, 47.9999999973, 2.9999976, 42.0000000011};
  checkRange(29, 60);
}

TEST_CASE("mip-aggregated-row-drops-small-coefficient",
          "[highs_test_mip_solver]") {
  // Aggregated rows lose coefficients whose terms are at most 1e-9. The cuts
  // from them used to allow nothing for that, and one removed the optimum 50.
  // It used to end at 52, depending on the seed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {9, 8, 2, 4, 2, 5};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {4, 3, 3, 4, 2, 3};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {32.9999949967, 12.2450000049, -kHighsInf, 50.9999980131,
                   -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, -4.875, kHighsInf, -3.4099960003};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 11, 15, 21};
  lp.a_matrix_.index_ = {0, 2, 3, 5, 2, 3, 4, 5, 0, 4, 5,
                         0, 1, 3, 5, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {7.9999999993,
                         2,
                         0.9999999993,
                         3.0000000002,
                         5.9999999987,
                         3.0000000031,
                         2.3699999993,
                         9.0000000051,
                         -5.5000099998,
                         -7.999998,
                         3.1250000003,
                         6.000000001,
                         6,
                         7.5000010037,
                         4.9999980021,
                         -7.7500000008,
                         3.9999999994,
                         5.17,
                         -2.9999990005,
                         9.0000009993,
                         -5.749999994};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  for (HighsInt seed = 0; seed < 10; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 50) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-propagate-slightly-violated-cut", "[highs_test_mip_solver]") {
  // The only feasible point is (2, 0, 2, 1, 2, 1). A conflict cut misses it by
  // 3.4e-7, and its coefficient for the second column is 0.113. Propagating the
  // cut used to give x1 >= 3e-6, and so x1 >= 1, and the model was called
  // infeasible, depending on the seed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 3, 3, 3, 2, 4};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {2, 4, 3, 3, 4, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 18.1600240104, 27.9299919935, -kHighsInf,
                   -kHighsInf};
  lp.row_upper_ = {25.5799910019, kHighsInf, kHighsInf, 18.1599980028,
                   39.4200020188};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 11, 16, 21, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 3, 4, 5, 0, 1,
                         2, 4, 5, 0, 1, 3, 4, 5, 0, 2, 3, 4};
  lp.a_matrix_.value_ = {8.980000007,
                         -1.875002,
                         6.8199999999,
                         7.809998989,
                         -7.125,
                         0.4199919991,
                         6.3500000001,
                         8.7599820024,
                         15.6199999998,
                         -5.499987999,
                         0.8400000084,
                         8.9999959998,
                         17.5199660008,
                         1,
                         5.75,
                         4.6799999999,
                         6.35,
                         8.7599820005,
                         15.6199979996,
                         -5.4999999982,
                         0.8399999996,
                         17.9600010059,
                         -8.06,
                         15.620000007,
                         2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  for (HighsInt seed = 0; seed < 10; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 19) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-rounding-error-small-coefficient",
          "[highs_test_mip_solver]") {
  // Presolve leaves 9.0000000007 x + 1.0000018590972104e-09 y >= 9.0000000007
  // with a side that is a rounding error of 1.8e-15 above the coefficient of x.
  // With x = 1 it used to conclude y >= 1.8e-6, which it rounded to 1, and
  // ended at 28
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  lp.col_cost_ = {7, 3, 5, 8, 7, 2, 3, 5, 4};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 4, 1, 1, 1, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {5, 37.9999980071, 32.999994025, 2.9999950008, 10.0000000006};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 11, 14, 19, 23};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 6, 8, 4, 5, 6, 7, 8, 6,
                         7, 8, 2, 3, 4, 6, 7, 0, 2, 4, 7};
  lp.a_matrix_.value_ = {9.000005,
                         -9,
                         9,
                         9,
                         5,
                         4,
                         8.9999999997,
                         9.0000000007,
                         5.000000007,
                         5.999998,
                         2,
                         15.000000021,
                         17.999994004,
                         6,
                         7,
                         3,
                         4,
                         -1,
                         -3.9999999992,
                         -8.0000000009,
                         4,
                         1.0000000003,
                         9};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("mip-integral-row-side-rounding", "[highs_test_mip_solver]") {
  // The equation has the coefficient 8.0000000005 and the side 39.0000000015.
  // The MIP setup used to round the side to 39 and to keep the coefficient. The
  // root LP then had no feasible point by 1.5e-9, and LP presolve, which
  // divides that by 5e-6, called it infeasible. The search ended at 18
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {2, 2, 1, 7, 5, 1, 8};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {4, 1, 4, 1, 1, 1, 1};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {14, 39.0000000015, 5.000005, 7.000015, 39.0000050015};
  lp.row_upper_ = {kHighsInf, 39.0000000015, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 9, 12, 15, 19};
  lp.a_matrix_.index_ = {0, 3, 4, 5, 6, 0, 2, 5, 6, 1,
                         4, 6, 0, 1, 4, 0, 2, 5, 6};
  lp.a_matrix_.value_ = {8,
                         3,
                         5,
                         8,
                         -3.0000000003,
                         7,
                         8.0000000005,
                         8,
                         3,
                         5.000005,
                         8.9999999993,
                         7,
                         -8,
                         15.000015,
                         26.9999999979,
                         7,
                         8.0000000005,
                         8.000005,
                         3.0000000009};
  checkOptimumOfPresolve(lp, 8);
}

TEST_CASE("mip-fresh-lp-reports-to-worker", "[highs_test_mip_solver]") {
  // HighsSearch::branch solves a node whose integer columns are all fixed on a
  // fresh LP when the LP of the worker has failed. If that LP is unbounded, its
  // feasible point is a solution. In a parallel round it belongs to the worker,
  // and it was written to the shared incumbent
  // objective: min -y
  // columns: x (integer, fixed at 1), y >= 0 (continuous)
  // row: y - x >= 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, -1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {1, kHighsInf};
  lp.row_lower_ = {0};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {-1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.postSolveStack.initializeIndexMaps(lp.num_row_, lp.num_col_);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0};
  mipdata.continuous_cols = {1};

  // two workers in a parallel round
  for (HighsInt i = 0; i < 2; ++i)
    mipdata.workers.emplace_back(mipsolver, &mipdata.getLp(),
                                 &mipdata.getDomain(), &mipdata.getCutPool(),
                                 &mipdata.getConflictPool(),
                                 &mipdata.getPseudoCost());
  HighsMipWorker& worker = mipdata.workers[1];
  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.setMipWorker(worker);
  lprelaxation.loadModel();
  mipsolver.setParallelLock(true);
  REQUIRE(mipdata.parallelLockActive());

  // The LP of the worker is not solved, as after a failure
  HighsSearch& search = *worker.search_ptr_;
  search.createNewNode();
  REQUIRE(search.branch() == HighsSearch::NodeResult::kLpInfeasible);
  REQUIRE(mipdata.unbounded_node_found);

  REQUIRE(worker.solutions_.size() == 1);
  REQUIRE(worker.upper_bound < kHighsInf);
  REQUIRE(mipdata.upper_bound == kHighsInf);
  REQUIRE(mipdata.incumbent.empty());

  mipsolver.setParallelLock(false);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-orbitope-rounding", "[highs_test_mip_solver]") {
  // An orbitope can move the branching column of a fractional column to another
  // column of its row. Rounding the LP solution took the moved column, so the
  // fractional one kept its value in the point that was offered
  // objective: min -x0 - x1, binary
  // row: 2 x0 + 2 x1 <= 1
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {2, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.postSolveStack.initializeIndexMaps(lp.num_row_, lp.num_col_);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0, 1};
  mipdata.uplocks = {1, 1};
  mipdata.downlocks = {0, 0};

  // two workers in a parallel round
  for (HighsInt i = 0; i < 2; ++i)
    mipdata.workers.emplace_back(mipsolver, &mipdata.getLp(),
                                 &mipdata.getDomain(), &mipdata.getCutPool(),
                                 &mipdata.getConflictPool(),
                                 &mipdata.getPseudoCost());
  HighsMipWorker& worker = mipdata.workers[1];
  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.setMipWorker(worker);
  lprelaxation.loadModel();
  mipsolver.setParallelLock(true);
  REQUIRE(mipdata.parallelLockActive());

  // The LP solution has one column at 1/2. In one of the two orders of the
  // orbitope the other column comes first
  for (HighsInt first = 0; first < 2; ++first) {
    HighsOrbitopeMatrix orbitope;
    orbitope.rowLength = 2;
    orbitope.numRows = 1;
    orbitope.numSetPackingRows = 1;
    orbitope.rowIsSetPacking = {HighsOrbitopeMatrix::kRowPacking};
    orbitope.matrix = {first, 1 - first};
    mipdata.symmetries.clear();
    for (HighsInt i = 0; i < 2; ++i) {
      orbitope.columnToRow.insert(i, 0);
      mipdata.symmetries.columnToOrbitope.insert(i, 0);
    }
    mipdata.symmetries.orbitopes.push_back(std::move(orbitope));

    worker.solutions_.clear();
    worker.upper_bound = kHighsInf;
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
    // branching is on the first column of the orbitope
    REQUIRE(lprelaxation.getFractionalIntegers().size() == 1);
    REQUIRE(lprelaxation.getFractionalIntegers()[0].first == first);

    REQUIRE(worker.solutions_.size() == 1);
    for (double value : std::get<0>(worker.solutions_[0]))
      REQUIRE(value == std::round(value));
    REQUIRE(worker.upper_bound == 0);
  }

  mipsolver.setParallelLock(false);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-transformed-lp-tightened-bound", "[highs_test_mip_solver]") {
  // The transformed LP measures the distances of the LP solution to the bounds
  // of a column. Cleaning up the variable bounds may tighten those bounds, here
  // from an infinite lower bound of a free integer column to a finite one
  // objective: min x
  // columns: x (free integer), y (binary)
  // row: x >= -5
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {-kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1};
  lp.row_lower_ = {-5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0, 1};

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
  REQUIRE(lprelaxation.getSolution().col_value[0] == -5.0);

  // x >= 100 y - 150 implies x >= -150
  HighsDomain& domain = mipdata.getDomain();
  mipdata.implications.addVLB(0, 1, 100.0, -150.0);
  REQUIRE(domain.col_lower_[0] == -kHighsInf);
  HighsTransformedLp transLp(lprelaxation, mipdata.implications, domain);
  REQUIRE(domain.col_lower_[0] == -150.0);
  REQUIRE(transLp.boundDistance(0) == 145.0);

  // With x = x' - 150 and x' >= 0, the row -x <= 5 is -x' <= -145
  std::vector<double> vals = {-1.0};
  std::vector<double> upper;
  std::vector<double> solval;
  std::vector<HighsInt> inds = {0};
  double rhs = 5.0;
  bool integersPositive = false;
  REQUIRE(transLp.transform(vals, upper, solval, inds, rhs, integersPositive));
  REQUIRE(vals == std::vector<double>{-1.0});
  REQUIRE(solval == std::vector<double>{145.0});
  REQUIRE(rhs == -145.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-transformed-lp-too-long", "[highs_test_mip_solver]") {
  // Cut generation gives a base row up if more than a number of its terms can't
  // be dropped: integers that are not at the bound they are shifted to.
  // isSurelyTooLong() may only say so if it holds for the transformed row,
  // however many terms can be dropped in their place
  const HighsInt num_col = 80;
  const HighsInt num_row = 12;
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_row;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  for (HighsInt col = 0; col != num_col; ++col) {
    lp.col_cost_.push_back(below(41) - 20);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(col % 4 ? 1 : 7);
    lp.integrality_.push_back(col % 8 == 5 ? HighsVarType::kContinuous
                                           : HighsVarType::kInteger);
  }
  for (HighsInt row = 0; row != num_row; ++row) {
    for (HighsInt col = below(5); col < num_col; col += 1 + below(5)) {
      lp.a_matrix_.index_.push_back(col);
      lp.a_matrix_.value_.push_back(1 + below(9));
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    lp.row_lower_.push_back(-kHighsInf);
    lp.row_upper_.push_back(40 + below(20) + 0.5);
  }

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  lp = highs.getLp();
  lp.ensureColwise();

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(num_row, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  for (HighsInt col = 0; col != num_col; ++col)
    if (mipsolver.isColIntegral(col)) mipdata.integral_cols.push_back(col);
  mipdata.uplocks.assign(num_col, 1);
  mipdata.downlocks.assign(num_col, 1);

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
  HighsTransformedLp transLp(lprelaxation, mipdata.implications,
                             mipdata.getDomain());

  HighsInt numLong = 0;
  HighsInt numSure = 0;
  for (HighsInt trial = 0; trial != 2000; ++trial) {
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    for (HighsInt col = below(3); col < num_col + num_row;
         col += 1 + below(3)) {
      inds.push_back(col);
      vals.push_back((1 + below(9)) * (below(2) ? 1.0 : -1.0) *
                     (below(20) ? 1.0 : 1e-6));
    }
    const HighsInt maxTerms = below(30);
    const bool sure = transLp.isSurelyTooLong(inds, vals, maxTerms);

    std::vector<double> upper;
    std::vector<double> solval;
    double rhs = 1.0;
    bool integersPositive = true;
    HighsInt numKept = 0;
    if (transLp.transform(vals, upper, solval, inds, rhs, integersPositive)) {
      for (size_t i = 0; i != inds.size(); ++i) {
        const double slack = vals[i] > 0 ? solval[i] : upper[i] - solval[i];
        if (!lprelaxation.isColIntegral(inds[i]) || std::fabs(vals[i]) < 1e-3)
          --numKept;
        else if (slack > mipdata.feastol)
          ++numKept;
      }
    }
    if (sure) REQUIRE(numKept > maxTerms);
    numSure += sure;
    numLong += numKept > maxTerms;
  }
  REQUIRE(numSure > 200);
  REQUIRE(numSure <= numLong);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dynamic-row-matrix-columns", "[highs_test_mip_solver]") {
  // Rows are added, unlinked from the columns and removed at random. Each
  // column has to give the entries of its linked rows, the latest row first
  const HighsInt num_col = 6;
  struct Row {
    HighsInt index;
    std::vector<double> values;
    bool linked;
  };
  std::vector<Row> rows;  // in the order in which they were added
  HighsDynamicRowMatrix matrix(num_col);
  HighsRandom random(1);
  for (HighsInt step = 0; step < 2000; step++) {
    // many rows at first, then few
    const bool add = random.integer(1000) < (step < 1000 ? 700 : 450);
    if (add || rows.empty()) {
      Row row{0, std::vector<double>(num_col), random.integer(8) != 0};
      std::vector<HighsInt> index;
      std::vector<double> value;
      for (HighsInt col = 0; col < num_col; col++) {
        if (random.integer(3) == 0) continue;
        row.values[col] = random.integer(2) ? step + 1 : -step - 1;
        index.push_back(col);
        value.push_back(row.values[col]);
      }
      row.index =
          matrix.addRow(index.data(), value.data(), index.size(), row.linked);
      rows.push_back(row);
    } else {
      const HighsInt k = random.integer(rows.size());
      if (random.integer(2)) {
        matrix.unlinkColumns(rows[k].index);
        rows[k].linked = false;
      } else {
        matrix.removeRow(rows[k].index);
        rows.erase(rows.begin() + k);
      }
    }
    for (HighsInt col = 0; col < num_col; col++) {
      std::vector<std::pair<HighsInt, double>> positive, negative;
      for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
        if (!row->linked || row->values[col] == 0) continue;
        (row->values[col] > 0 ? positive : negative)
            .emplace_back(row->index, row->values[col]);
      }
      std::vector<std::pair<HighsInt, double>> visited;
      const auto visit = [&](HighsInt row, double value) {
        visited.emplace_back(row, value);
        return true;
      };
      matrix.forEachColumnEntry<true>(col, visit);
      REQUIRE(visited == positive);
      visited.clear();
      matrix.forEachColumnEntry<false>(col, visit);
      REQUIRE(visited == negative);
    }
  }
}

TEST_CASE("mip-conflict-pool-reuses-space", "[highs_test_mip_solver]") {
  // Conflicts of random lengths replace each other in a pool that always has
  // 100 of them. The spaces that they leave used to get ever shorter, since
  // those side by side weren't joined, so that the pool grew without end
  std::mt19937_64 random(1);
  const HighsInt num_conflict = 100;
  const HighsInt max_length = 500;
  HighsConflictPool pool(5, 1000);
  std::vector<std::vector<HighsDomainChange>> conflicts(num_conflict);
  const auto add = [&](HighsInt i) {
    conflicts[i].clear();
    for (HighsInt k = 1 + random() % max_length; k > 0; k--)
      conflicts[i].push_back(
          {static_cast<double>(random() % 1000), i, HighsBoundType::kLower});
    pool.addConflictFromOtherPool(conflicts[i].data(), conflicts[i].size());
  };
  for (HighsInt i = 0; i < num_conflict; i++) add(i);
  for (HighsInt step = 1; step <= 100000; step++) {
    const HighsInt i = random() % num_conflict;
    pool.removeConflict(i);
    add(i);  // takes the index that has just become free
    if (step % 1000) continue;
    const std::vector<HighsDomainChange>& entries =
        pool.getConflictEntryVector();
    for (HighsInt j = 0; j < num_conflict; j++) {
      const std::pair<HighsInt, HighsInt> range = pool.getConflictRanges()[j];
      REQUIRE(range.second - range.first ==
              static_cast<HighsInt>(conflicts[j].size()));
      REQUIRE(std::equal(conflicts[j].begin(), conflicts[j].end(),
                         entries.begin() + range.first));
    }
    REQUIRE(entries.size() < num_conflict * max_length);
  }
}

TEST_CASE("mip-conflict-reason-in-reused-cut-slot", "[highs_test_mip_solver]") {
  // A bound change names the cut that it comes from by the slot of the cut in
  // its pool. The cut can age out while the bound change still stands, and the
  // next cut takes the slot. Conflict analysis then explained x >= 1 with the
  // new cut x + z <= 1, and learned that z = 1 implies x = 1. The point
  // (0, 0, 1) satisfies both cuts
  const HighsInt x = 0;
  const HighsInt y = 1;
  const HighsInt z = 2;
  const std::vector<double> point = {0, 0, 1};
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_.assign(3, 0);
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  // a redundant row
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {3};
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {1, 1, 1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  // the domains refer to the pools until they are destroyed
  HighsCutPool cutpool(3, 5, 100, 0);
  HighsConflictPool conflictpool(5, 100);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();
  mipsolver.mipdata_->nodequeue.setNumCol(3);
  HighsDomain& globaldom = mipsolver.mipdata_->getDomain();
  globaldom.addCutpool(cutpool);
  globaldom.addConflictPool(conflictpool);

  auto addCut = [&](std::vector<HighsInt> inds, std::vector<double> vals,
                    double rhs) {
    return cutpool.addCut(mipsolver, inds.data(), vals.data(), inds.size(),
                          rhs);
  };
  const HighsInt slot = addCut({x, y}, {-1, 1}, 0);

  // the cut y <= x gives x >= 1
  HighsDomain localdom = globaldom;
  localdom.changeBound(HighsBoundType::kLower, z, 1);
  localdom.propagate();
  localdom.changeBound(HighsBoundType::kLower, y, 1);
  localdom.propagate();
  REQUIRE(!localdom.infeasible());
  REQUIRE(localdom.col_lower_[x] == 1);

  while (cutpool.getNumCuts() > 0) cutpool.performAging();
  REQUIRE(addCut({x, z}, {1, 1}, 1) == slot);
  localdom.propagate();
  REQUIRE(localdom.infeasible());

  localdom.conflictAnalysis(conflictpool, globaldom,
                            mipsolver.mipdata_->getPseudoCost());
  REQUIRE(conflictpool.getNumConflicts() > 0);
  // a conflict says that its bound changes cannot all hold
  for (const std::pair<HighsInt, HighsInt>& range :
       conflictpool.getConflictRanges()) {
    bool allHold = true;
    for (HighsInt i = range.first; i < range.second; i++) {
      const HighsDomainChange& domchg =
          conflictpool.getConflictEntryVector()[i];
      allHold = allHold && (domchg.boundtype == HighsBoundType::kLower
                                ? point[domchg.column] >= domchg.boundval
                                : point[domchg.column] <= domchg.boundval);
    }
    REQUIRE(!allHold);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-node-queue-frees-pruned-nodes", "[highs_test_mip_solver]") {
  // A node that is pruned gives its memory back at once. It used to keep it
  // until another node took its slot, and after a better solution thousands of
  // slots can stay empty
  typedef decltype(HighsNodeQueue::OpenNode::warmBasis) BasisPointer;
  typedef std::remove_const<BasisPointer::element_type>::type Basis;
  for (const bool suboptimal : {false, true}) {
    HighsNodeQueue queue;
    queue.setNumCol(1);
    if (suboptimal) queue.setOptimalityLimit(1.5);
    std::vector<std::weak_ptr<const Basis>> bases;
    for (const double lower_bound : {1.0, 2.0, 3.0}) {
      BasisPointer basis = std::make_shared<Basis>();
      bases.push_back(basis);
      queue.emplaceNode({{1.0, 0, HighsBoundType::kLower}}, {0}, lower_bound,
                        lower_bound, 2, std::move(basis));
    }
    // A suboptimal node has given its weight when it was added
    REQUIRE(queue.performBounding(2.0) == (suboptimal ? 0.0 : 1.0));
    REQUIRE(queue.numNodes() == 1);
    REQUIRE(queue.numNodesUp(0) == 1);
    REQUIRE(!bases[0].expired());
    REQUIRE(bases[1].expired());
    REQUIRE(bases[2].expired());
  }
}

TEST_CASE("mip-conflict-length-limit", "[highs_test_mip_solver]") {
  // The limit on the pool counts conflicts. On models with many integer columns
  // thousands of conflicts of thousands of bounds took gigabytes, so that a
  // long one isn't kept. With x_1 + ... + x_n <= length - 1, the conflict of
  // length columns that are fixed at 1 needs all of them
  const HighsInt num_col = 5000;
  for (HighsInt length : {900, 1500}) {
    HighsLp lp;
    lp.num_col_ = num_col;
    lp.num_row_ = 1;
    lp.col_cost_.assign(num_col, 0);
    lp.col_lower_.assign(num_col, 0);
    lp.col_upper_.assign(num_col, 1);
    lp.integrality_.assign(num_col, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf};
    lp.row_upper_ = {static_cast<double>(length - 1)};
    lp.a_matrix_.num_col_ = num_col;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_.resize(num_col + 1);
    std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
    lp.a_matrix_.index_.assign(num_col, 0);
    lp.a_matrix_.value_.assign(num_col, 1);

    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.passModel(lp);

    // the domains refer to the pool until they are destroyed
    HighsConflictPool conflictpool(5, 100);
    HighsCallback callback(&highs);
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->setupDomainPropagation();
    mipsolver.mipdata_->nodequeue.setNumCol(num_col);
    mipsolver.mipdata_->integral_cols.resize(num_col);
    std::iota(mipsolver.mipdata_->integral_cols.begin(),
              mipsolver.mipdata_->integral_cols.end(), 0);
    HighsDomain& globaldom = mipsolver.mipdata_->getDomain();
    globaldom.addConflictPool(conflictpool);

    HighsDomain localdom = globaldom;
    for (HighsInt col = 0; col < length; ++col)
      localdom.changeBound(HighsBoundType::kLower, col, 1);
    localdom.propagate();
    REQUIRE(localdom.infeasible());
    localdom.conflictAnalysis(conflictpool, globaldom,
                              mipsolver.mipdata_->getPseudoCost());
    REQUIRE(conflictpool.getNumConflicts() == (length == 900 ? 1 : 0));

    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-conflict-infinite-term-in-reused-cut-slot",
          "[highs_test_mip_solver]") {
  // As above, but the next cut is z <= x + w, which bounds x on the same side.
  // Nothing bounded w when the cut y <= x gave x >= 1. The slack for rounding
  // errors was then infinite, and conflict analysis explained x >= 1 without
  // any reason. It learned that u = 1 is impossible, but the point
  // (0, 0, 1, 0, 0) satisfies x + u <= 1 and both cuts
  const HighsInt x = 0;
  const HighsInt y = 1;
  const HighsInt u = 2;
  const HighsInt z = 3;
  const HighsInt w = 4;
  const std::vector<double> point = {0, 0, 1, 0, 0};
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 1;
  lp.col_cost_.assign(5, 0);
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 1, 1, 1, kHighsInf};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[w] = HighsVarType::kContinuous;
  // x + u <= 1
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.num_col_ = 5;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 1, 2, 2, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};

  for (const HighsVarType type :
       {HighsVarType::kInteger, HighsVarType::kContinuous}) {
    lp.integrality_[x] = type;
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.passModel(lp);

    // the domains refer to the pools until they are destroyed
    HighsCutPool cutpool(5, 5, 100, 0);
    HighsConflictPool conflictpool(5, 100);
    HighsCallback callback(&highs);
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->epsilon = 1e-9;
    mipsolver.mipdata_->setupDomainPropagation();
    mipsolver.mipdata_->nodequeue.setNumCol(5);
    HighsDomain& globaldom = mipsolver.mipdata_->getDomain();
    globaldom.addCutpool(cutpool);
    globaldom.addConflictPool(conflictpool);

    auto addCut = [&](std::vector<HighsInt> inds, std::vector<double> vals) {
      return cutpool.addCut(mipsolver, inds.data(), vals.data(), inds.size(),
                            0.0);
    };
    const HighsInt slot = addCut({x, y}, {-1, 1});

    HighsDomain localdom = globaldom;
    localdom.changeBound(HighsBoundType::kLower, y, 1);
    localdom.propagate();
    REQUIRE(!localdom.infeasible());
    REQUIRE(localdom.col_lower_[x] == 1);
    REQUIRE(localdom.col_upper_[u] == 0);

    while (cutpool.getNumCuts() > 0) cutpool.performAging();
    globaldom.changeBound(HighsBoundType::kUpper, w, 5);
    REQUIRE(addCut({x, z, w}, {-1, 1, -1}) == slot);
    localdom.changeBound(HighsBoundType::kLower, u, 1);
    REQUIRE(localdom.infeasible());

    localdom.conflictAnalysis(conflictpool, globaldom,
                              mipsolver.mipdata_->getPseudoCost());
    REQUIRE(conflictpool.getNumConflicts() > 0);
    for (const std::pair<HighsInt, HighsInt>& range :
         conflictpool.getConflictRanges()) {
      bool allHold = true;
      for (HighsInt i = range.first; i < range.second; i++) {
        const HighsDomainChange& domchg =
            conflictpool.getConflictEntryVector()[i];
        allHold = allHold && (domchg.boundtype == HighsBoundType::kLower
                                  ? point[domchg.column] >= domchg.boundval
                                  : point[domchg.column] <= domchg.boundval);
      }
      REQUIRE(!allHold);
    }

    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("variable-bound-of-integer-column", "[highs_test_mip_solver]") {
  // Cut generation replaces an integer column x by its distance to a variable
  // bound c + a y and takes that distance for an integer. Bounds such as
  // x >= 1.5 y were stored as they are, and a cut could then remove the
  // optimum. Both values of the bound have to be integers.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {9, 1, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {1, 1, 1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;

  using VarBound = HighsImplications::VarBound;
  // adds one bound of column col on binary column 1 and returns what is stored
  auto store = [&](const bool upper, const HighsInt col, const double coef,
                   const double constant) {
    HighsMipSolver mipsolver(callback, options, lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->setupDomainPropagation();
    HighsImplications& implications = mipsolver.mipdata_->implications;
    const HighsInt row = 0;
    if (upper)
      implications.addVUB(col, 1, coef, constant, row);
    else
      implications.addVLB(col, 1, coef, constant, row);
    std::vector<VarBound> stored;
    (upper ? implications.getVubs(col) : implications.getVlbs(col))
        .for_each([&](HighsInt binCol, const VarBound& bound) {
          REQUIRE(binCol == 1);
          stored.push_back(bound);
        });
    REQUIRE(stored.size() == 1);
    return stored[0];
  };
  auto check = [&](const VarBound& bound, const double coef,
                   const double constant, const HighsInt origin = 0) {
    REQUIRE(bound.coef == coef);
    REQUIRE(bound.constant == constant);
    REQUIRE(bound.origin == origin);
  };

  // an integer constant with a fractional coefficient
  check(store(false, 0, 1.5, 0), 2, 0);
  check(store(false, 0, -1.5, 4), -1, 4);
  check(store(true, 0, 1.5, 4), 1, 4);
  check(store(true, 0, -1.5, 4), -2, 4);
  // both fractional: x <= 4 at y = 0 and x <= 2 at y = 1
  check(store(true, 0, -1.7, 4.5), -2, 4);
  check(store(false, 0, 1.7, 1.5), 2, 2);
  // no finite bound at y = 1
  check(store(true, 0, kHighsInf, 2.5), kHighsInf, 2);
  // rounding errors do not move the bound by a unit. The row does not belong to
  // a bound that allows more than the row
  check(store(true, 0, -2, 5 - 1e-15), -2, 5);
  check(store(true, 0, -2, 5 - 5e-7), -2, 5, -1);
  check(store(false, 0, 2, 5e-7), 2, 0, -1);
  // the bound of a continuous column stays
  check(store(true, 2, -1.7, 4.5), -1.7, 4.5);

  highs.resetThreadScheduler(true);
}

TEST_CASE("variable-bound-cut-removes-optimum", "[highs_test_mip_solver]") {
  // Columns 3 and 5 have no upper bound and get the bounds x3 >= 10/3 x6 and
  // x5 >= 10 x7. A cut that took x3 - 10/3 x6 for an integer removed the
  // optimum, 25, and the solve ended at 26. Probing hides this, since it finds
  // x3 >= 4 x6 and that replaces the fractional bound.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 9;
  lp.col_cost_ = {0, 4, 0, 3, 0, 5, -9, -32};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_.assign(6, kHighsInf);
  lp.col_upper_.resize(8, 1);
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {0, 0, 10};
  lp.row_lower_.resize(9, -kHighsInf);
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1, 2, 2, 2, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
  lp.a_matrix_.index_ = {3, 6, 5, 7, 0, 2, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0};
  lp.a_matrix_.value_ = {3,  -10, 1,  -10, 1,  1, 1,  -1, 1,
                         -1, 1,   -1, 1,   -1, 1, -1, 1,  -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("presolve_rule_off", 1 << kPresolveRuleProbing) ==
          HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 25) < 1e-5);
  h.resetThreadScheduler(true);
}

TEST_CASE("long-implication-chain", "[highs_test_mip_solver]") {
  // Fixing a binary column applies its implications, which fix further ones.
  // Each step used to be a call inside the one before, so that a long chain
  // overflowed the stack. A step fixes the next column of the chain and two
  // more that hang off it, so that several columns wait at the depth limit.
  const HighsInt length = 200000;
  const HighsInt ncols = 3 * length;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  // column "from" at 0 forces column "to" to 0
  auto addImplication = [&](const HighsInt from, const HighsInt to) {
    HighsCliqueTable::CliqueVar clique[] = {{from, 0}, {to, 1}};
    cliquetable.doAddClique(clique, 2);
  };
  for (HighsInt i = 0; i != length; ++i) {
    addImplication(3 * i, 3 * i + 1);
    if (i + 1 != length) addImplication(3 * i, 3 * i + 3);
    addImplication(3 * i + 1, 3 * i + 2);
  }

  HighsDomain domain = mipsolver.mipdata_->getDomain();
  domain.changeBound(HighsBoundType::kUpper, 0, 0.0);
  REQUIRE(!domain.infeasible());
  HighsInt numFixed = 0;
  for (HighsInt i = 0; i != ncols; ++i) numFixed += domain.col_upper_[i] == 0.0;
  REQUIRE(numFixed == ncols);

  // Two columns at the end can't both be 0. The conflict is found, and nothing
  // of it is left after backtracking.
  HighsCliqueTable::CliqueVar clique[] = {{ncols - 1, 0}, {ncols - 4, 0}};
  cliquetable.doAddClique(clique, 2);
  domain.backtrack();
  REQUIRE(domain.col_upper_[ncols - 1] == 1.0);
  domain.changeBound(HighsBoundType::kUpper, 0, 0.0);
  REQUIRE(domain.infeasible());
  domain.backtrack();
  REQUIRE(!domain.infeasible());
  domain.changeBound(HighsBoundType::kUpper, 1, 0.0);
  REQUIRE(!domain.infeasible());
  REQUIRE(domain.col_upper_[2] == 0.0);
  REQUIRE(domain.col_upper_[3] == 1.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("backtrack-to-global-undoes-column-once", "[highs_test_mip_solver]") {
  // A walk of strong branching tightens one column again and again. The way
  // back to the global bounds used to undo each of these changes on its own
  const HighsInt range = 10000;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-3, 1};
  lp.col_upper_ = {range, 7};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {4 * range, 4 * range};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {2, -1, 3, 1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();
  HighsDomain domain = mipsolver.mipdata_->getDomain();

  int64_t clock = HighsWorkClock::read();
  domain.changeBound(HighsBoundType::kLower, 0, -2);
  const int64_t one_change = HighsWorkClock::read() - clock;
  REQUIRE(one_change > 0);
  domain.backtrackToGlobal();

  for (const bool infeasible : {false, true}) {
    for (HighsInt i = 0; i != 1000; ++i) {
      domain.changeBound(HighsBoundType::kLower, 0, i);
      domain.changeBound(HighsBoundType::kUpper, 0, range - 1 - i);
      if (i == 500) domain.changeBound(HighsBoundType::kLower, 1, 5);
    }
    if (infeasible) {
      domain.changeBound(HighsBoundType::kUpper, 0, 0);
      // These no longer reach the activities of the rows
      domain.changeBound(HighsBoundType::kLower, 1, 6);
      domain.changeBound(HighsBoundType::kUpper, 1, 6);
    }
    REQUIRE(domain.infeasible() == infeasible);

    clock = HighsWorkClock::read();
    domain.backtrackToGlobal();
    // Three bounds were changed, by 2,001 changes that reached the rows
    REQUIRE(HighsWorkClock::read() - clock == 3 * one_change);

    REQUIRE(!domain.infeasible());
    REQUIRE(domain.getDomainChangeStack().empty());
    REQUIRE(domain.col_lower_ == lp.col_lower_);
    REQUIRE(domain.col_upper_ == lp.col_upper_);
    REQUIRE(domain.getMinActivity(0) == 2 * -3 + 3 * 1);
    REQUIRE(domain.getMaxActivity(0) == 2 * range + 3 * 7);
    REQUIRE(domain.getMinActivity(1) == -range + 1);
    REQUIRE(domain.getMaxActivity(1) == 3 + 7);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-start-with-integral-objective", "[highs_test_mip_solver]") {
  // Cover three rows with as few columns as possible. The LP needs 4.3, so a
  // start with 5 columns is optimal as soon as the LP is solved. HiGHS used to
  // take the start before it knew that the objective is integral. The cutoff
  // was then 5 - 1e-6 instead of 4, and it took 16 nodes to reach it
  HighsLp lp;
  lp.num_col_ = 14;
  lp.num_row_ = 3;
  lp.col_cost_.assign(14, 1);
  lp.col_lower_.assign(14, 0);
  lp.col_upper_.assign(14, 1);
  lp.integrality_.assign(14, HighsVarType::kInteger);
  lp.row_lower_ = {128, 102, 140};
  lp.row_upper_.assign(3, kHighsInf);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 14, 28, 42};
  for (HighsInt row = 0; row < 3; row++)
    for (HighsInt col = 0; col < 14; col++)
      lp.a_matrix_.index_.push_back(col);
  lp.a_matrix_.value_ = {13, 9,  21, 12, 36, 33, 35, 29, 18, 11, 36, 6,  29, 32,
                         5,  33, 22, 19, 11, 25, 6,  6,  6,  39, 5,  29, 18, 32,
                         6,  38, 19, 33, 36, 40, 19, 27, 19, 19, 34, 23, 6,  31};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  HighsSolution start;
  start.col_value = {0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1};
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 5) < 1e-6);
  REQUIRE(h.getInfo().mip_node_count <= 1);

  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equation-small-coefficient", "[highs_test_mip_solver]") {
  // min y - x,  1.4e-9 x + 0.001 y = 0.0020000014,  x binary,  y <= 4
  // Only x = 1 and y = 2 satisfy the equation. The ratio of the coefficients is
  // 714285.71. Presolve used to take it as an integer, because the row then
  // misses by less than 1e-9, and ended at 2 with x = 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 4};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {0.0020000014};
  lp.row_upper_ = {0.0020000014};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1.4e-9, 0.001};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("substitution-leaves-small-coefficient", "[highs_test_mip_solver]") {
  // min z + v + w
  // 2 x + y = 2
  // 4.0000000008 x + 2 y + 1e-4 z + 3 v + 5 w = 12.0002000008
  // x, v, w binary,  y <= 2,  z <= 4
  // The substitution of y leaves 8e-10 x in the second row. Presolve used to
  // drop that term. The row then asked for z >= 2.000008, which was rounded to
  // 3, and the model ended as infeasible. The only solution has x = 1, z = 2
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1, 1, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 4, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {2, 12.0002000008};
  lp.row_upper_ = {2, 12.0002000008};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {2, 1, 4.0000000008, 2, 1e-4, 3, 5};
  checkOptimumOfPresolve(lp, 4);
}

TEST_CASE("load-small-coefficient", "[highs_test_mip_solver]") {
  // min z + v + w,  8e-10 x + 1e-4 z + 3 v + 5 w = 8.0002000008
  // x, v, w binary,  z <= 4
  // The coefficient 8e-10 used to be dropped when the model was loaded. The row
  // then asked for z >= 2.000008, which was rounded to 3, and the model ended
  // as infeasible, also without presolve. The only solution has x = 1, z = 2
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 1, 1};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 4, 1, 1};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {8.0002000008};
  lp.row_upper_ = {8.0002000008};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {8e-10, 1e-4, 3, 5};
  checkOptimumOfPresolve(lp, 4);

  // min x,  9 x + 2e-12 y + 1e-12 z = 9.0000000000028
  // x binary,  -16 <= y <= 1,  0 <= z <= 1
  // The solutions have x = 1, and y = 1 and z = 0.8 is one of them. The
  // coefficient 1e-12 used to be dropped when the model was loaded. Presolve
  // did not know, and scaled the row by 2^26, also if it was off. Without z,
  // the scaled row misses its side by 5.4e-5, and the model ended as infeasible
  lp.num_col_ = 3;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, -16, 0};
  lp.col_upper_ = {1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {9.0000000000028};
  lp.row_upper_ = {9.0000000000028};
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {9, 2e-12, 1e-12};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("lp-relaxation-small-coefficient", "[highs_test_mip_solver]") {
  // min z
  // 0.6 x + 0.3 y - 1e-10 z <= 1.4999999998
  // 2 x + y - 2 v >= 5
  // 20 x + 10 y + 5e-6 z + 5e-6 w + 14 v = 50.00002
  // x, w <= 2,  y, z <= 3,  v binary
  // The LP relaxation used to drop the coefficient -1e-10 that the MIP keeps.
  // Its first row then missed by 2e-10, which raised the bound on z from 2 to
  // 2.002, and the model ended at 3
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1, 0, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {2, 3, 3, 2, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 5, 50.00002};
  lp.row_upper_ = {1.4999999998, kHighsInf, 50.00002};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {0.6, 0.3, -1e-10, 2, 1, -2, 20, 10, 5e-6, 5e-6, 14};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("simple-probing-small-coefficient", "[highs_test_mip_solver]") {
  // min -x - z,  1e-5 x + 1.0001e-5 y + 1.5e-9 z = 1.00015e-5,  all binary
  // The only solution has x = z = 1. Presolve used to take the row as x + y = 1
  // with z free, because the row misses that by less than 1e-9, and ended at -1
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 0, -1};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {1.00015e-5};
  lp.row_upper_ = {1.00015e-5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1e-5, 1.0001e-5, 1.5e-9};
  checkOptimumOfPresolve(lp, -2);
}

TEST_CASE("scaled-side-rounding-error", "[highs_test_mip_solver]") {
  // min x + y + 3 z
  // w <= z,  2 x + y + 6 z >= 9,  1e-8 x + 1e-6 y + 70 w >= 70.00000101
  // x, y binary,  z, w <= 2
  // With w = 1 the last row asks for x = y = 1. Presolve scales what is left of
  // it by a large factor, and used to round the side past an integer because of
  // its rounding error. It then ended at 6
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 3, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 1, 2, 2};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 9, 70.00000101};
  lp.row_upper_ = {0, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 2, 0, 1, 3};
  lp.a_matrix_.value_ = {-1, 1, 2, 1, 6, 1e-8, 1e-6, 70};
  checkOptimumOfPresolve(lp, 5);

  // min x,  90 z + 0.8 x = 9000.8,  2.83 a + b + 6000 x = 6000
  // a = b = 0,  x <= 500,  z <= 100,  a, b and z integer
  // The only solution is x = 1 and z = 100. Presolve substitutes x, which
  // leaves an error of 1.5e-8 in the side of the second row. A factor of 100
  // makes the coefficients integral. The side was then not integral within the
  // tolerance, and the model ended as infeasible
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_upper_ = {0, 0, 100, 500};
  lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {9000.8, 6000};
  lp.row_upper_ = {9000.8, 6000};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 3};
  lp.a_matrix_.value_ = {90, 0.8, 2.83, 1, 6000};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("integral-row-side-rounding-error", "[highs_test_mip_solver]") {
  // min w,  0.7 x + 9000 y = 2475007,  7000 x - 7 u + d t + w = 70005
  // x <= 53,  y <= 930,  u <= 1,  t <= 3,  2 <= w <= 6,  all but x integer
  // The first row holds for x = 10 and y = 275 only, so w = 5 + 7 u - d t.
  // Presolve substitutes x, which leaves an error of 2e-6 in the side of the
  // second row. That is too much for the test whether the side of an integral
  // equation is integral, and the models ended as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0, 1};
  lp.col_lower_ = {0, 0, 0, 0, 2};
  lp.col_upper_ = {53, 930, 1, 3, 6};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {2475007, 70005};
  lp.row_upper_ = {2475007, 70005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 3, 4};
  lp.a_matrix_.value_ = {0.7, 9000, 7000, -7, 2, 1};
  checkOptimumOfPresolve(lp, 3);
  lp.a_matrix_.value_[4] = 2.5;
  checkOptimumOfPresolve(lp, 5);

  // min -b + 3 y,  5.649 a + 0.08 z - 8000 w = -71993.711
  // 2000 z + 0.5 b - 9 y <= 16000,  z <= 200,  w <= 10 integer,  a, b, y binary
  // The rows ask for a = 1, z = 8 and w = 9, which leaves 0.5 b <= 9 y.
  // Presolve substitutes z, with an error of 1e-7 in the side of the second
  // row, and the row became 0.5 b - 0.5000001 y <= -1e-7. That cuts off
  // b = y = 0, and the model ended at 2. The side must be rounded as in b <= y
  lp.col_cost_ = {0, 0, 0, -1, 3};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 200, 10, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {-71993.711, -kHighsInf};
  lp.row_upper_ = {-71993.711, 16000};
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 3, 4};
  lp.a_matrix_.value_ = {5.649, 0.08, -8000, 2000, 0.5, -9};
  checkOptimumOfPresolve(lp, 0);

  // min x - 2 y + 5 z,  1.75 x + 3.875 y - 16 z = 122500000000007.75
  // 12 x + 4 z <= 8.4e14,  7e13 <= x <= 7e13 + 5,  y <= 5,  z <= 2,  all
  // integer The only solution is x = 7e13, y = 2 and z = 0. The rounding error
  // of such a side can be more than 0.5. If presolve allowed for all of it,
  // rounding both sides would make a range of the equation, and presolve would
  // not end
  lp.num_col_ = 3;
  lp.col_cost_ = {1, -2, 5};
  lp.col_lower_ = {7e13, 0, 0};
  lp.col_upper_ = {7e13 + 5, 5, 2};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {122500000000007.75, -kHighsInf};
  lp.row_upper_ = {122500000000007.75, 8.4e14};
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1.75, 3.875, -16, 12, 4};
  checkOptimumOfPresolve(lp, 7e13 - 4);
}

TEST_CASE("row-missed-by-rounding-error", "[highs_test_mip_solver]") {
  // min c p + d q,  0.7 x + 9000 y = 2475007,  7000 x + p + q = 70005
  // x <= 53,  y <= 930 integer
  // The first row holds for x = 10 and y = 275 only, so p + q = 5. Presolve
  // substitutes x, and then asks for p + q = 5.000004, because the side of the
  // second row was 2.5e10. No test may take that error for a violated row
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.row_lower_ = {2475007, 70005};
  lp.row_upper_ = {2475007, 70005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 3};
  lp.a_matrix_.value_ = {0.7, 9000, 7000, 1, 1};
  const HighsVarType integer = HighsVarType::kInteger;
  const HighsVarType continuous = HighsVarType::kContinuous;

  // p <= 6 integer and q = 0. It used to end as infeasible, like the next two
  lp.col_cost_ = {0, 0, 1, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {53, 930, 6, 0};
  lp.integrality_ = {continuous, integer, integer, integer};
  checkOptimumOfPresolve(lp, 5);
  // p <= 5 continuous and q = 0
  lp.col_upper_[2] = 5;
  lp.integrality_[2] = continuous;
  checkOptimumOfPresolve(lp, 5);
  // p <= 4 and q <= 1 continuous. Presolve gives p >= 4.000004 room for the
  // error of the side. That is more than the tolerance, so the point that it
  // ends at misses the row, and the model is solved again
  lp.col_upper_ = {53, 930, 4, 1};
  lp.integrality_[3] = continuous;
  checkOptimumOfPresolve(lp, 4, true);

  // p <= 5 continuous and q binary with a cost of 10. Presolve used to fix q at
  // 1, because q = 0 leaves p = 5.000004, and ended at 10
  lp.col_cost_ = {0, 0, 0, 10};
  lp.col_upper_ = {53, 930, 5, 1};
  lp.integrality_[3] = integer;
  checkOptimumOfPresolve(lp, 0);

  // p <= 5 integer and q <= 3 continuous. Presolve used to round the bound
  // p >= 2.000004 up to 3
  lp.col_cost_ = {0, 0, 1, 0};
  lp.col_upper_ = {53, 930, 5, 3};
  lp.integrality_ = {continuous, integer, integer, continuous};
  checkOptimumOfPresolve(lp, 2);

  // -7 p + q with p binary and 2 <= q <= 6 integer: the side must be integral
  lp.a_matrix_.value_[3] = -7;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_[3] = 2;
  lp.col_upper_ = {53, 930, 1, 6};
  lp.integrality_[3] = integer;
  checkOptimumOfPresolve(lp, 5);

  // min y + b,  9e-12 x + 60 y = 60.000000000009,  x, y <= 1,  b binary
  // Only x = y = 1 is feasible. The side is stored as 60.000000000009 less
  // 2e-15, which is 2e-4 of x. The bound of y then used to give x >= 1.00002 or
  // so
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 1};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_ = {continuous, continuous, integer};
  lp.row_lower_ = {60.000000000009};
  lp.row_upper_ = {60.000000000009};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {9e-12, 60};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("doubleton-equation-fixes-both-columns", "[highs_test_mip_solver]") {
  // min x,  0.6 x + 10000 y = 1.8,  6000 x + 0.01 y = 18000,  x <= 3,  y binary
  // The second row fixes x at 3 and y at 0. Presolve used to substitute y all
  // the same. The side of the first row then became 1.8 - 1.8e10 and, with x
  // removed, differed from 0 by the rounding error. Divided by the coefficients
  // that was more than the tolerance, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 1};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {1.8, 18000};
  lp.row_upper_ = {1.8, 18000};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {0.6, 10000, 6000, 0.01};
  checkOptimumOfPresolve(lp, 3);

  // min x,  0.3 z + 0.6 w = 3,  4 x - 0.02 y = 3.96,  0.08 b + 200 y <= 400
  // 900 z + 0.7 x = 0.7,  x <= 1,  y <= 2,  z <= 2 and w <= 5 integer,  b
  // binary The only solution is x = 1, y = 2 and w = 5. Once w is fixed, an
  // equation gives y its value, but with a rounding error, as 2.0000000004. If
  // presolve took that, then the third row would leave -8e-8 for 0.08 b, and
  // the model would end as infeasible
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 1, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 5, 1, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {3, 3.96, -kHighsInf, 0.7};
  lp.row_upper_ = {3, 3.96, 400, 0.7};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 0, 4, 1, 3};
  lp.a_matrix_.value_ = {0.3, 0.6, 4, -0.02, 0.08, 200, 900, 0.7};
  checkOptimumOfPresolve(lp, 1);

  // min w,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005,  x <= 53
  // y <= 930 and 2 <= w <= 6 integer
  // The first row holds for x = 17 and y = 275 only. The value of x has the
  // rounding error of the side, and 7000 x misses by more than the tolerance
  // for it. So the second row must know the error
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {0, 0, 2};
  lp.col_upper_ = {53, 930, 6};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {2475015.3, 119005};
  lp.row_upper_ = {2475015.3, 119005};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 2};
  lp.a_matrix_.value_ = {0.9, 9000, 7000, 1};
  checkOptimumOfPresolve(lp, 5);

  // 5 e + 40 f = 19610,  3 c + 3 d - 8.082 g - 2.822 i = 4090.416
  // -3.746 a + 3.726 b - 0.005 d - 6.316 e + 60 g - 3 h - 10 i = -1839.454
  // a = 681,  700 <= d <= 900,  e <= 3,  b <= 6, c <= 700, -1 <= f <= 900,
  // 1 <= g <= 44, h <= 6 and i <= 1 integer
  // The first row holds for e = 2 and f = 490 only. The rounding error of the
  // second side is divided by 0.005 and rounds the bound of an integer column
  lp.num_col_ = 9;
  lp.num_row_ = 3;
  lp.col_cost_.assign(9, 0);
  lp.col_lower_ = {681, 0, 0, 700, 0, -1, 1, 0, 0};
  lp.col_upper_ = {681, 6, 700, 900, 3, 900, 44, 6, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (HighsInt col : {0, 3, 4})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {19610, -1839.454, 4090.416};
  lp.row_upper_ = {19610, -1839.454, 4090.416};
  lp.a_matrix_.start_ = {0, 2, 9, 13};
  lp.a_matrix_.index_ = {4, 5, 0, 1, 3, 4, 6, 7, 8, 2, 3, 6, 8};
  lp.a_matrix_.value_ = {5,  40,  -3.746, 3.726, -0.005, -6.316, 60,
                         -3, -10, 3,      3,     -8.082, -2.822};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("singleton-row-rounding-error", "[highs_test_mip_solver]") {
  // min w,  y + 40 b = 315,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005
  // x <= 53,  y <= 275 integer,  b binary,  2 <= w <= 6 integer
  // The first row fixes y at 275. The second one then gives x the value 17 with
  // the rounding error of its side, and 7000 x misses by more than the
  // tolerance for it. The model used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_ = {0, 0, 0, 2};
  lp.col_upper_ = {53, 275, 1, 6};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {315, 2475015.3, 119005};
  lp.row_upper_ = {315, 2475015.3, 119005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 0, 3};
  lp.a_matrix_.value_ = {1, 40, 0.9, 9000, 7000, 1};
  checkOptimumOfPresolve(lp, 5);

  // min w,  -730 a + 0.003 x = -30659.724,  0.5 a - 10 x + 0.001 z >= -898.995
  // 11 z - w <= 52,  a <= 100 and w <= 10 integer,  x <= 100 and z <= 10
  // The first row gives a = 42 and x = 92, with an error of 5.5e-10 in x. The
  // second row then only holds z and gives it the bound z >= 5. The coefficient
  // 0.001 makes the error 5.5e-6 there. The third row did not know, and HiGHS
  // ended at 4
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {100, 100, 10, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-30659.724, -898.995, -kHighsInf};
  lp.row_upper_ = {-30659.724, kHighsInf, 52};
  lp.a_matrix_.start_ = {0, 2, 5, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 2, 3};
  lp.a_matrix_.value_ = {-730, 0.003, 0.5, -10, 0.001, 11, -1};
  checkOptimumOfPresolve(lp, 3);

  // the same for the bound z <= 5, which 0.5 a + 10 x + 0.001 z <= 941.005
  // gives, and the third row 11 z + w >= 58
  lp.row_lower_ = {-30659.724, -kHighsInf, 58};
  lp.row_upper_ = {-30659.724, 941.005, kHighsInf};
  lp.a_matrix_.value_ = {-730, 0.003, 0.5, 10, 0.001, 11, 1};
  checkOptimumOfPresolve(lp, 3);
}

TEST_CASE("singleton-row-fixes-column-with-side-error",
          "[highs_test_mip_solver]") {
  // min a,  -5 a + 5000 x + 20 y <= 630800,  5e-6 x + 8e5 y >= 232000000.000625
  // a <= 3 integer,  -3 <= x <= 125.00000001,  -3 <= y <= 290
  // The optimum is 0 with x = 125 and y = 290. With y = 290 the second row says
  // 5e-6 x >= 0.000625, and the rounding error of the side is worth 1e-2 of x.
  // That bound came out above 125.00000001 and got no room, because it fixes x.
  // Then the first row asked for a = 1
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  // a, x, y
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, -3, -3};
  lp.col_upper_ = {3, 125.00000001, 290};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-kHighsInf, 232000000.000625};
  lp.row_upper_ = {630800, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {-5, 5000, 20, 5e-6, 8e5};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("propagation-small-coefficient", "[highs_test_mip_solver]") {
  // 1140.12 a + 0.16 x = 1140.232,  -2.1 a - 1.2 b - 2.8 x + 49 y = 43.74
  // 2.7000000006 a + 9e-7 b + 3.6 x - 63 y <= -57.7799990994
  // a, b binary,  x, y <= 1
  // The only solution is a = b = y = 1 and x = 0.7. The rounding error of
  // 1140.232 makes the bound of x 1.4e-12 too large. In the last row that is
  // 6e-6 of b. So propagation used to round the bound of b down to 0, and the
  // model ended as infeasible without presolve
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_.assign(4, 0);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1);
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {1140.232, 43.74, -kHighsInf};
  lp.row_upper_ = {1140.232, 43.74, -57.7799990994};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 6, 10};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {1140.12, 0.16,         -2.1, -1.2, -2.8,
                         49,      2.7000000006, 9e-7, 3.6,  -63};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("implied-bound-small-coefficient", "[highs_test_mip_solver]") {
  // min x,  1.5e-9 x - 870.2 y + 564.3 z + 305.9 w >= 0,  y + z + w >= 3
  // all binary. The second row fixes y, z and w at 1. In doubles the first row
  // then asks for 1.5e-9 x >= 1.1e-13, because its coefficients do not add up
  // to zero. Presolve used to round that bound of x to 1. The optimum is 0
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1);
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {0, 3};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 7};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 2, 3};
  lp.a_matrix_.value_ = {1.5e-9, -870.2, 564.3, 305.9, 1, 1, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("root-lp-implied-bound-small-coefficient",
          "[highs_test_mip_solver]") {
  // min y,  2 x + 2 z + 4 w <= 14,  10 z + 10 w >= 40
  // 4 x + 3.999999999 y + 2 z + 4.0000000015 w = 25.9999999995
  // x, y <= 2,  z, w <= 3
  // The only solution is (2, 2, 3, 1). Presolve of the root LP substitutes w,
  // which leaves 7.5e-10 z in the first row, and a rounding error of 2.7e-15 in
  // its side. It used to conclude z <= 2.9999964, and the MIP was infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {2, 2, 3, 3};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 25.9999999995, 40};
  lp.row_upper_ = {14, 25.9999999995, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 9};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 2, 3, 2, 3};
  lp.a_matrix_.value_ = {2, 2, 4, 4, 3.999999999, 2, 4.0000000015, 10, 10};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("mip-integral-row-coefficient-rounding", "[highs_test_mip_solver]") {
  // min z + v + w
  // -3.0000000001 x + 9 w + 14 b + 5 c = 16.9999999998
  // -9 x + 27 w + 42 b + 15.0000002 c <= 51.0000002
  // 80 u - 100 x + 3e-9 z + 40 v - 2 b = -40
  // u, z, w, c <= 2,  x, v <= 3,  b binary
  // The optimum is 2, with u = x = w = 2 and c = 1. The MIP setup used to round
  // the side of the first row to 17 and to keep the coefficient of x. Three
  // times that row and the second one then left 2e-7 c + 3e-10 x <= 2e-7, which
  // the optimum misses. The search ended at 4
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  // u, x, z, v, w, b, c
  lp.col_cost_ = {0, 0, 1, 1, 1, 0, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {2, 3, 2, 3, 2, 1, 2};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {16.9999999998, -kHighsInf, -40};
  lp.row_upper_ = {16.9999999998, 51.0000002, -40};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 13};
  lp.a_matrix_.index_ = {1, 4, 5, 6, 1, 4, 5, 6, 0, 1, 2, 3, 5};
  lp.a_matrix_.value_ = {-3.0000000001, 9,  14,   5,    -9, 27, 42,
                         15.0000002,    80, -100, 3e-9, 40, -2};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("scaled-continuous-column", "[highs_test_mip_solver]") {
  // min k
  // a = 7,  4000 a + 0.01 y = 28000.83,  12 y - 3 z <= -414
  // 8.933 b - 1.75 k + 10 z = 4694.75
  // a, k <= 10 integer,  b binary,  y <= 102,  z <= 534
  // The first two rows give y = 83, and the third one z >= 470 with a rounding
  // error of 7e-10. In the last row, z is a multiple of 1e-4, and presolve
  // scales it to an integer. It used to round the scaled bound up, because the
  // error is then 7e-6, and the model ended at 4
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 1, 0, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {10, 1, 10, 102, 534};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[3] = lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {7, 28000.83, -kHighsInf, 4694.75};
  lp.row_upper_ = {7, 28000.83, -414, 4694.75};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 8};
  lp.a_matrix_.index_ = {0, 0, 3, 3, 4, 1, 2, 4};
  lp.a_matrix_.value_ = {1, 4000, 0.01, 12, -3, 8.933, -1.75, 10};
  checkOptimumOfPresolve(lp, 3);

  // min k + v - m, with 5 w added to the third row, w + v >= 1 and
  // 2 k + m <= 7,  v, w, m binary
  // The third row now stays, and the bound of z is an implied one. With the
  // error in it, the last row could not be satisfied, and the model ended as
  // infeasible
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, 1, 0, 1, -1, 0, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {10, 1, 10, 1, 1, 1, 102, 534};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[6] = lp.integrality_[7] = HighsVarType::kContinuous;
  lp.row_lower_ = {7, 28000.83, -kHighsInf, 4694.75, 1, -kHighsInf};
  lp.row_upper_ = {7, 28000.83, -414, 4694.75, kHighsInf, 7};
  lp.a_matrix_.start_ = {0, 1, 3, 6, 9, 11, 13};
  lp.a_matrix_.index_ = {0, 0, 6, 3, 6, 7, 1, 2, 7, 3, 4, 2, 5};
  lp.a_matrix_.value_ = {1,     4000, 0.01, 5, 12, -3, 8.933,
                         -1.75, 10,   1,    1, 2,  1};
  checkOptimumOfPresolve(lp, 3);
}

TEST_CASE("propagation-row-misses-by-rounding", "[highs_test_mip_solver]") {
  // min x + w
  // 8 y + 0.01 v >= 0.01,  0.9 x + 0.6 w = 6,  -z + 0.5 v >= -100,  w + v <= 5
  // 0.8 f + 5 w + 0.01 y <= 260,  z - 900 v = -800
  // x <= 4,  f = 300,  w <= 5 integer,  y <= 1,  z <= 500,  v <= 2
  // The only solution is x = w = 4, y = 0, z = 100, v = 1. Presolve leaves a
  // row with a small coefficient that misses its side by a rounding error even
  // with all columns at their best bounds. Propagation used to divide that by
  // the coefficient. The bounds of the column then crossed by more than 1e-6,
  // and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.col_cost_ = {1, 0, 1, 0, 0, 0};
  lp.col_lower_ = {0, 300, 0, 0, 0, 0};
  lp.col_upper_ = {4, 300, 5, 1, 500, 2};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[3] = lp.integrality_[4] = lp.integrality_[5] =
      HighsVarType::kContinuous;
  lp.row_lower_ = {0.01, 6, -100, -kHighsInf, -kHighsInf, -800};
  lp.row_upper_ = {kHighsInf, 6, kHighsInf, 5, 260, -800};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 11, 13};
  lp.a_matrix_.index_ = {3, 5, 0, 2, 4, 5, 2, 5, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {8, 0.01, 0.9, 0.6,  -1, 0.5, 1,
                         1, 0.8,  5,   0.01, 1,  -900};
  checkOptimumOfPresolve(lp, 8);
}

TEST_CASE("implied-bound-of-integer-column-rounding",
          "[highs_test_mip_solver]") {
  // min x,  5 y + 300000 z >= 3299997,  7 y - 80 x - 1000 z = 4198840
  // 200000 x >= 400000,  x <= 2 integer,  y <= 600000,  z binary
  // The only solution is x = 2, y = 600000 and z = 1. Presolve got the upper
  // bound 1.99999999999272 for x from the equation, and the last row multiplies
  // what is missing by 200000. HiGHS used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, 600000, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {3299997, 4198840, 400000};
  lp.row_upper_ = {kHighsInf, 4198840, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 6};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2, 0};
  lp.a_matrix_.value_ = {5, 300000, -80, 7, -1000, 200000};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("bound-from-stored-side", "[highs_test_mip_solver]") {
  // min z,  4.5147949e-6 x - 3937118400 u - 957714119.99999809 v - 12 z
  //         <= -18431352323.999998105  with x, z integer and u, v binary
  // The point x = 0, u = v = 1, z = 1128043317 misses the row by only 1.5e-8.
  // The side is stored as the integer -18431352324, which moves it by 1.9e-6,
  // and the small coefficient makes that 0.42 in the upper bound of x. As
  // integers counted as exact, that bound fell below zero, and the optimum was
  // lost
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file,
            "NAME m\nROWS\n N obj\n L r\nCOLUMNS\n M 'MARKER' 'INTORG'\n"
            " x r 4.5147949e-6\n u r -3937118400\n v r -957714119.99999809\n"
            " z obj 1\n z r -12\n M 'MARKER' 'INTEND'\nRHS\n"
            " RHS r -18431352323.999998105\nBOUNDS\n UP BND x 100\n"
            " UP BND u 1\n UP BND v 1\n UP BND z 2000000000\nENDATA\n");
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0.0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1128043317) <
            1e-4);
    h.resetThreadScheduler(true);
  }

  // A continuous column. min x + 9 y,  1e7 x - 3e-9 y = 19999999.9999999997,
  // 90000 y = 9000  with x integer. The side is stored as 2e7, so x = 2 gave
  // y <= 0, and the model was called infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 9};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {2, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {19999999.9999999997, 9000};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {0, 1, 1};
  lp.a_matrix_.value_ = {1e7, -3e-9, 90000};
  checkOptimumOfPresolve(lp, 2.9);

  // An error far below the tolerance that the next row multiplies by 1e6.
  // min x,  1000 x + 1e-6 y = 1000.00000000000005,  z = 1e6 y,  z >= 4e-5 w
  // with x binary and w = 1. The only point is x = 1, y = 5e-8, z = 0.05
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  // Columns x, w, y, z
  lp.col_cost_ = {1, 0, 0, 0};
  lp.col_lower_ = {0, 1, 0, 0};
  lp.col_upper_ = {1, 1, 1, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {1000.00000000000005, 0, 0};
  lp.row_upper_ = {1000.00000000000005, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 2, 3, 1, 3};
  lp.a_matrix_.value_ = {1000, 1e-6, -1e6, 1, -4e-5, 1};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("lp-proof-stored-side", "[highs_test_mip_solver]") {
  // min -1e6 y,  n x + y + z = n + e,  y <= z  with x binary and y, z <= 1. The
  // side is stored as the integer n. So x = 1 leaves nothing for y instead of
  // e / 2, and the cost makes 0.1 or more of that. An LP proof that takes n as
  // exact shows that no point is better than zero. A solver can't know the
  // optimum, but it must not state a larger dual bound
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  // Columns x, y, z
  lp.col_cost_ = {0, -1e6, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 2};
  double optimum;
  SECTION("proof of a node") {
    lp.row_upper_ = {3000000000.0000002264, 0};
    optimum = -0.1132;
  }
  SECTION("proof of the model itself") {
    lp.row_upper_ = {7000000000.0000004529, 0};
    optimum = -0.22645;
  }
  lp.row_lower_ = {lp.row_upper_[0], -kHighsInf};
  lp.a_matrix_.value_ = {std::round(lp.row_upper_[0]), 1, 1, 1, -1};
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", presolve);
    highs.setOptionValue("mip_rel_gap", 0);
    highs.setOptionValue("mip_abs_gap", 0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() != HighsModelStatus::kInfeasible);
    REQUIRE(highs.getInfo().mip_dual_bound <= optimum + 1e-6);
  }
}

TEST_CASE("bound-from-small-integers", "[highs_test_mip_solver]") {
  // min 4 s + 27 z + 7 k + 34 u,  s <= 1e6 z,  k <= 1e6 u,  s + k >= 4
  // with s <= 3, k <= 2 and z, u binary. s + k >= 4 gives k >= 1, so that u has
  // to be positive. When k was allowed to be 4e-16 less, u could stay at 1e-6,
  // and the search ended at 46.000034 instead of 80
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  // Columns s, z, k, u
  lp.col_cost_ = {4, 27, 7, 34};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {3, 1, 2, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 4};
  lp.row_upper_ = {0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 2};
  lp.a_matrix_.value_ = {1, -1e6, 1, -1e6, 1, 1};
  checkOptimumOfPresolve(lp, 80);
}

TEST_CASE("implied-bound-of-exact-row", "[highs_test_mip_solver]") {
  // min 2 a + 8 b + 7 c + 5 u + 10 v + 9 w,  a + b + c >= 54,  a <= 1e7 u,
  // b <= 1e7 v,  c <= 1e7 w  with a <= 20, b <= 7, c <= 30 and u, v, w binary.
  // Presolve fixes the binaries and a, and moves a to the side of the first
  // row. No number is rounded there, so the bounds that the row implies need no
  // room, and presolve solves the model alone
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {2, 10, 8, 5, 7, 9};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {20, 1, 7, 1, 30, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0, 6.75, 0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 9};
  lp.a_matrix_.index_ = {4, 5, 0, 2, 4, 1, 2, 0, 3};
  lp.a_matrix_.value_ = {-0.0625, 625000, 0.125, 0.125, 0.125,
                         5e6,     -0.5,   8,     -8e7};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kReducedToEmpty);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == Approx(306));
}

TEST_CASE("bound-from-rounded-integer", "[highs_test_mip_solver]") {
  // min x,  1000 x + y = 1000 + 5e-14,  z = 1e8 y,  z >= 4e-6 with x binary and
  // y <= 1. So x = 1 and y = 5e-14. The side is stored as 1000. Taken as exact,
  // it gives y = 0, and then z misses its row by more than the tolerance
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "min\n x\nst\n 1000 x + y = 1000.00000000000005\n z - 1e8 y = 0\n "
          "z - 4e-6 w >= 0\nbounds\n y <= 1\n w = 1\nbinary\n x\nend\n");
  fclose(file);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", presolve);
    REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(1));
  }
  std::remove(filename.c_str());
}

TEST_CASE("bound-from-rounded-integer-in-parts", "[highs_test_mip_solver]") {
  // The model of the case above twice, each with 60 binaries more, so that each
  // is solved alone. The part has to know that its integers can be rounded
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "min\n x0 + x1\nst\n");
  for (int k = 0; k != 2; ++k) {
    fprintf(file,
            " 1000 x%d + y%d = 1000.00000000000005\n z%d - 1e8 y%d = 0\n"
            " z%d - 4e-6 w%d >= 0\n x%d",
            k, k, k, k, k, k, k);
    for (int i = 0; i != 60; ++i) fprintf(file, " + p%d_%d", k, i);
    fprintf(file, " <= 65\n");
  }
  fprintf(file, "bounds\n y0 <= 1\n y1 <= 1\n w0 = 1\n w1 = 1\nbinary\n");
  for (int k = 0; k != 2; ++k) {
    fprintf(file, " x%d\n", k);
    for (int i = 0; i != 60; ++i) fprintf(file, " p%d_%d\n", k, i);
  }
  fprintf(file, "end\n");
  fclose(file);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  // The small tree would solve the model before it is split
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == Approx(2));
  std::remove(filename.c_str());
}

TEST_CASE("doubleton-equation-error-of-other-column",
          "[highs_test_mip_solver]") {
  // the side of the second row is stored as 2000139, so s <= 139 is off by up
  // to 1e-10. y >= 0 gives s >= 139. so presolve fixes s at 139 and y at 0, but
  // y = 9e-11 is right, and z needs it. the numbers of the third row are exact
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "min\n x\nst\n g = 1\n 2000000 g + s <= 2000139.0000000000931\n"
          " y - s = -139\n z - 1e8 y = 0\n z - 7e-3 w >= 0\n"
          " s - 417 x <= 0\n s + 2 x <= 556\n"
          "bounds\n g <= 2\n s <= 278\n y <= 1\n w = 1\nbinary\n x\nend\n");
  fclose(file);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", presolve);
    REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(1));
  }
  std::remove(filename.c_str());
}

TEST_CASE("doubleton-equation-rounded-integer", "[highs_test_mip_solver]") {
  // min x,  S x + y = S + d,  z = F y,  z >= need  with x binary and y <= 1. So
  // x = 1 and y = d. The side is stored as S. Presolve then gives y its lower
  // bound 0, and z misses its row by more than the tolerance unless the error
  // of the equation counts. In the last section y = 1 - d is at its upper bound
  std::string rows;
  SECTION("large factor") {
    rows =
        " 1000 x + y = 1000.00000000000005\n z - 1e10 y = 0\n z - 4e-4 w >= "
        "0\n";
  }
  SECTION("large side") {
    rows =
        " 1e9 x + y = 1000000000.00000005\n z - 1e4 y = 0\n z - 4e-4 w >= 0\n";
  }
  SECTION("decimal side") {
    // no number is rounded to an integer: both are stored as the same double
    rows =
        " 1000.3 x + y = 1000.30000000000001\n z - 1e11 y = 0\n z - 4e-4 w >= "
        "0\n";
  }
  SECTION("lost fraction above the tolerance") {
    // the double nearest to the side is 1.6e-5 below it
    rows =
        " 4e11 x + y = 400000000000.000016\n z - 1e4 y = 0\n z - 0.12 w >= "
        "0\n";
  }
  SECTION("upper bound") {
    rows =
        " 1e9 x + y = 1000000000.99999995\n z + 1e4 y = 10000\n z - 4e-4 w >= "
        "0\n";
  }
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(
      file, "%s",
      ("min\n x\nst\n" + rows + "bounds\n y <= 1\n w = 1\nbinary\n x\nend\n")
          .c_str());
  fclose(file);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", presolve);
    REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(1));
  }
  std::remove(filename.c_str());
}

TEST_CASE("singleton-row-at-other-bound", "[highs_test_mip_solver]") {
  // min x,  S x + y = S + d,  v = F1 y,  z = F2 v,  z >= need  with x binary and
  // 0 <= y <= 1. So x = 1 and y = d, but S + d is stored as S, and presolve
  // fixes y at its lower bound 0. Then v = 0 is a row with one column. It moves
  // the upper bound of v to the lower one, with an error that z needs
  std::string rows;
  SECTION("integer side") {
    rows =
        " 1000 x + y = 1000.00000000000005\n v - 1e3 y = 0\n z - 1e7 v = 0\n";
  }
  SECTION("decimal side") {
    rows =
        " 1000.3 x + y = 1000.30000000000001\n v - 1e4 y = 0\n z - 1e7 v = "
        "0\n";
  }
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          ("min\n x\nst\n" + rows +
           " z - 4e-4 w >= 0\nbounds\n y <= 1\n w = 1\nbinary\n x\nend\n")
              .c_str());
  fclose(file);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", presolve);
    REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(1));
  }
  std::remove(filename.c_str());
}

TEST_CASE("bound-of-continuous-column-rounding", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  double optimum;
  SECTION("magnified by another row") {
    // max w,  8e7 x + 0.7 y = 240000007.14,  1000 y + 0.001 w >= 10200.005
    // with x and w integer up to 5 and 0 <= y <= 100. The only solution is
    // x = 3, y = 10.2 and w = 5. The double next to the side of the first row
    // is 1.4e-8 below it, which moves y by 2e-8. The second row multiplies that
    // by 1e6, and the lower bound of w became 6
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {5, 100, 5};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                       HighsVarType::kInteger};
    lp.row_lower_ = {240000007.14, 10200.005};
    lp.row_upper_ = {240000007.14, kHighsInf};
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 1, 2};
    lp.a_matrix_.value_ = {8e7, 0.7, 1000, 0.001};
    optimum = -5;
  }
  SECTION("above the tolerance") {
    // min x,  100 x - 0.0007 y = 47944700.0098,  x integer,  -14 <= y <= 1
    // The only solution is x = 479447 and y = -14. The row gives y an upper
    // bound that is 2.8e-6 below -14
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = {1, 0};
    lp.col_lower_ = {0, -14};
    lp.col_upper_ = {kHighsInf, 1};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
    lp.row_lower_ = {47944700.0098};
    lp.row_upper_ = {47944700.0098};
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {100, -0.0007};
    optimum = 479447;
  }
  SECTION("multiplied along a chain of rows") {
    // min x,  10 x + 0.001 u = 150.009,  1000 u - v = 8994,  200 v - y = 1193
    // with x and y integer. The only solution is x = 15, u = 9, v = 6, y = 7.
    // The double next to the side of the first row is 1.4e-14 below it, which
    // moves u by 1.4e-11. The other two rows multiply that by 1000 and by 200,
    // and the upper bound of y became 6
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = {1, 0, 0, 0};
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {100, 10, 10, 10};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                       HighsVarType::kContinuous, HighsVarType::kInteger};
    lp.row_lower_ = {150.009, 8994, 1193};
    lp.row_upper_ = {150.009, 8994, 1193};
    lp.a_matrix_.start_ = {0, 2, 4, 6};
    lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3};
    lp.a_matrix_.value_ = {10, 0.001, 1000, -1, 200, -1};
    optimum = 15;
  }
  SECTION("multiplied along six rows") {
    // min w,  730 a - 0.003 x1 = 30659.724,  6 xk - x(k+1) = 460 for k = 1 to 5
    // 6 x6 - w <= 549  with a and w integer. The only solution with w = 3 is
    // a = 42 and xk = 92. The first row gives x1 an error of 5.5e-10, the other
    // rows multiply it by 6^6, and the lower bound of w became 4
    lp.num_col_ = 8;
    lp.num_row_ = 7;
    lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 1};
    lp.col_lower_.assign(8, 0);
    lp.col_upper_ = {100, 100, 100, 100, 100, 100, 100, 10};
    lp.integrality_.assign(8, HighsVarType::kContinuous);
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[7] = HighsVarType::kInteger;
    lp.row_lower_ = {30659.724, 460, 460, 460, 460, 460, -kHighsInf};
    lp.row_upper_ = {30659.724, 460, 460, 460, 460, 460, 549};
    lp.a_matrix_.start_ = {0};
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {i, i + 1});
      lp.a_matrix_.start_.push_back(2 * i + 2);
    }
    lp.a_matrix_.value_ = {730, -0.003};
    for (HighsInt i = 0; i != 6; ++i)
      lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {6, -1});
    optimum = 3;
  }
  SECTION("of terms that cancel") {
    // min w,  988671.9 a - 894925.1 b + 0.001 u = 421.15,  6 u - w <= 297
    // 6 u + w >= 303  with a, b and w integer and b fixed at 9017. The only
    // solution with w = 3 is a = 8162 and u = 50. The first two terms are 8e9.
    // The rounding errors of their coefficients add up to 4e-7, although the
    // sum of the terms is only 421. That moves u by 4e-4, and the lower bound
    // of w became 4
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = {0, 0, 0, 1};
    lp.col_lower_ = {0, 9017, 0, 0};
    lp.col_upper_ = {10000, 9017, 100, 10};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                       HighsVarType::kContinuous, HighsVarType::kInteger};
    lp.row_lower_ = {421.15, -kHighsInf, 303};
    lp.row_upper_ = {421.15, 297, kHighsInf};
    lp.a_matrix_.start_ = {0, 3, 5, 7};
    lp.a_matrix_.index_ = {0, 1, 2, 2, 3, 2, 3};
    lp.a_matrix_.value_ = {988671.9, -894925.1, 0.001, 6, -1, 6, 1};
    optimum = 3;
  }
  // HiGHS used to end as infeasible, or at a worse solution. Feasibility jump
  // could find the optimum before a wrong bound cut it off
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("cut-nearly-fixed-column", "[highs_test_mip_solver]") {
  // max 12 y + 11 z,  7 y + 4 z <= 20.999995 + 10000 x,  6 z <= 4 + 5 y
  // with y and z integer, y <= 3, z <= 8 and 0 <= x <= 5e-10. The optimum is
  // 36, with y = 3, z = 0 and x at its upper bound. Cut generation put x at its
  // lower bound, because the two are less than 1e-9 apart, and rounded
  // 7 y + 4 z <= 20.999995 down to 20. HiGHS then ended at 35
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {12, 11, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {3, 8, 5e-10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {20.999995, 4};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1};
  lp.a_matrix_.value_ = {7, 4, -10000, -5, 6};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 36) < 1e-6);
  REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 36) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("cut-right-hand-side-rounding", "[highs_test_mip_solver]") {
  // The path separator finds the cut
  //   91.7 x2 - 3 x4 - 1.5 x5 - 0.016 x8 <= -93026.95
  // from rows with terms of 1e9, where doubles are 1.2e-7 apart. The optimum
  // satisfies it with equality, but the rounded cut was too tight for it by
  // 6.4e-7. Divided by 0.016 that is 4e-5, so propagation fixed x8 at 1. HiGHS
  // then ended at another point or as infeasible
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, -17, 0, 0, -16, 0, 0};
  lp.col_lower_ = {-959, 0, -1000, 4.75, -46, -kHighsInf, -962, -47, 0};
  lp.col_upper_ = {-957, 6, -999, 10, -45, 963, 99000, 46, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.integrality_[1] = lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {958056809.358, -80552.75, -4980.751, -kHighsInf};
  lp.row_upper_ = {958056809.358, -80552.75, kHighsInf, -670};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 13, 22, 26};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 8, 1, 2, 3, 4, 5, 6, 7, 8,
                         0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 4, 6, 8};
  lp.a_matrix_.value_ = {-1e6, -56, 1,  0.906, 0.001, -1, 80, -13, -34,
                         -3,   -1,  -3, 1,     1,     -2, 2,  3,   3,
                         1,    3,   1,  1,     49,    -1, 1,  3};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed != 10; ++seed) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 587417.0 / 52) <
            1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-row-missed-by-the-tolerance", "[highs_test_mip_solver]") {
  // If the data are rounded to six decimals, a solution can miss a row by
  // exactly the tolerance of 1e-6. In doubles it then seems to miss the row by
  // a little more, and HiGHS used to drop the solution
  HighsLp lp;
  lp.num_row_ = 1;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  auto checkSolution = [&](const std::vector<double>& solution) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getSolution().col_value == solution);
    REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
    REQUIRE(h.getInfo().num_semi_infeasibilities == 0);
    h.resetThreadScheduler(true);
    if (lp.integrality_[0] == HighsVarType::kSemiContinuous) return;
    // The miss is reported as it is, but it is no infeasibility
    REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
    // The solution can be the start of the next solve. For the relaxation it is
    // infeasible as before
    bool valid, integral, feasible;
    REQUIRE(h.assessPrimalSolution(valid, integral, feasible) ==
            HighsStatus::kOk);
    REQUIRE(feasible);
    REQUIRE(h.setOptionValue("solve_relaxation", true) == HighsStatus::kOk);
    h.assessPrimalSolution(valid, integral, feasible);
    REQUIRE(!feasible);
  };

  // min x + y,  2.333333 x + 3.666667 y = 13.333333,  x binary,  y <= 3
  lp.num_col_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {13.333333};
  lp.row_upper_ = {13.333333};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {2.333333, 3.666667};
  checkSolution({1, 3});

  // min y,  4 x - 4 y = 0.079996,  x = 0 or 0.02 <= x <= 10,  y binary
  // The MIP solver has the bounds of a semi-continuous variable as rows
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {0.02, 0};
  lp.col_upper_ = {10, 1};
  lp.integrality_[0] = HighsVarType::kSemiContinuous;
  lp.row_lower_ = {0.079996};
  lp.row_upper_ = {0.079996};
  lp.a_matrix_.value_ = {4, -4};
  checkSolution({0.019999, 0});

  // min 5 x + 6 y,  3.999999 x + y + 9 z >= 13,  x <= 2,  y, z binary
  lp.num_col_ = 3;
  lp.col_cost_ = {5, 6, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, 1, 1};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {13};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {3.999999, 1, 9};
  checkSolution({1, 0, 1});
}

TEST_CASE("mip-objective-with-large-terms", "[highs_test_mip_solver]") {
  // The rows give x2 = side - 13 x1, and x3 to x5 from it. The terms of the
  // objective are 3e4 times the side and cancel, all but 1.33e-11 times it:
  //   min -5 x0 - 4 x1 + 31081.7000000000133 x2 + 262 x3 - 684 x4 + 158.5 x5
  // With a side of -5e12 doubles are 32 apart at the largest term, and presolve
  // had the optimum at -1060. HiGHS returned -1117.94 as optimal, but the
  // optimum is -1126.5
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {-5, -4, 31081.7000000000133, 262, -684, 158.5};
  lp.col_lower_ = {0, 0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1, 2, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 0, 2, 2, -5e6};
  lp.row_upper_ = {9, 0, 2, 2, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 2, 4, 3, 5, 1, 2};
  lp.a_matrix_.value_ = {2, 6, 13, 1, -1.3, 1, -13, 1, 13, 1};
  // An error of 1e-4 doesn't matter with the default gap
  checkOptimumOfPresolve(lp, -1060.0000665, false, 1e-3);

  // The rounding error may be 1.4 here, but the solution meets the rows. The
  // search without presolve finds no proof
  lp.row_lower_[4] = -5e10;
  checkOptimum(lp, kHighsOnString, -1060.665, false, 0.1);

  lp.row_lower_[4] = -5e12;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
    REQUIRE(h.getInfo().mip_dual_bound < -1126.5);
    h.resetThreadScheduler(true);
  }

  // An optimum of 0 is no reason for doubt, however large the terms are, if the
  // solution meets the rows:
  //   min cost (x0 - x1),  x0 >= x1,  x0 + x1 >= 2,  x integer
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {0, 2};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, -1, 1, 1};
  for (const double cost : {1e3, 1e6, 1e10}) {
    lp.col_cost_ = {cost, -cost};
    checkOptimumOfPresolve(lp, 0);
  }
}

TEST_CASE("mip-row-missed-by-rounding-of-large-terms",
          "[highs_test_mip_solver]") {
  // If the terms of a row are large, then a solution can miss the row by more
  // than the tolerance only because its values are rounded to doubles. HiGHS
  // used to drop the solution, although the side of the row can be 0
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // max b,  3.3 y = 90597209841.59999 b,  y >= 0,  b binary
  // With b = 1 every double y misses the row by 4e-6 or more. HiGHS used to
  // return 0
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0};
  lp.row_upper_ = {0};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {3.3, -90597209841.59999};
  checkOptimumOfPresolve(lp, 1);

  // The miss is reported as it is, but it is no infeasibility, and the solution
  // can be the start of the next solve
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
  REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
  bool valid, integral, feasible;
  REQUIRE(h.assessPrimalSolution(valid, integral, feasible) ==
          HighsStatus::kOk);
  REQUIRE(feasible);

  // The room is 2^-51 of the sum of the terms, 8e-5 here, and no more. With y
  // six doubles above 27453699952 the row is missed by 7.98e-5, and with y
  // seven doubles above it by 9.24e-5
  HighsSolution solution;
  solution.col_value = {27453699952, 1};
  for (HighsInt step = 1; step <= 7; step++) {
    solution.col_value[0] = std::nextafter(solution.col_value[0], kHighsInf);
    REQUIRE(h.setSolution(solution) == HighsStatus::kOk);
    h.assessPrimalSolution(valid, integral, feasible);
    REQUIRE(integral);
    REQUIRE(feasible == (step <= 6));
  }
  h.resetThreadScheduler(true);

  // min -x0 - x1 - x2 + x3,  x0 to x3 integer
  // Its solution misses the first row by 7.6e-6, the distance of two doubles
  // there. Without presolve, HiGHS found no solution and no end
  lp.num_col_ = 5;
  lp.num_row_ = 5;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {-1, -1, -1, 1, 0};
  lp.col_lower_ = {-393606679, -kHighsInf, 0, -1e9, -14};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1e9, 61};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {-39486621946.0800798, 146.8653795, -209807.685,
                   -5667936177.6, -1.8};
  lp.row_upper_ = lp.row_lower_;
  lp.row_upper_[4] = kHighsInf;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 8, 9};
  lp.a_matrix_.index_ = {0, 2, 4, 1, 3, 1, 3, 0, 2};
  lp.a_matrix_.value_ = {100.32, 9.12, -0.000006, 0.0000007, -10.75,
                         -0.001, -700, 14.4,      -0.18};
  checkOptimumOfPresolve(lp, 183798984);

  // min 2 x0 + x1 - x2 + 5 x3,  x integer
  // The same with presolve as well. The solution misses the last row by 6.1e-5.
  // Postsolve divides a rounding error by 2e-6, so x3 isn't integral. The LP
  // that repairs the solution allows for the rounding errors of the rows. It used
  // to find no point, and the MIP was solved again
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {2, 1, -1, 5};
  lp.col_lower_ = {-365706203, -1e7, -kHighsInf, -16};
  lp.col_upper_ = {kHighsInf, 1e7, kHighsInf, kHighsInf};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 51381159498, 656079623.099968,
                   -371579637504.383874};
  lp.row_upper_ = {-1192872041.299992, kHighsInf, 656079623.099968, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 7};
  lp.a_matrix_.index_ = {1, 2, 0, 2, 2, 3, 2};
  lp.a_matrix_.value_ = {0.0000004, -2, -72, 42, 1.1, 0.000002, -622.999994};
  // Only the room makes the LP with these integers feasible. So nothing tells
  // what the solution gains from it, and it does not prove the optimum. In
  // doubles all integers miss a row by 3.2e-5 or more, so the search can also
  // prove that there is no solution. That depends on the number of threads
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs solver;
    solver.setOptionValue("output_flag", dev_run);
    REQUIRE(solver.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(solver.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(solver.passModel(lp) == HighsStatus::kOk);
    const HighsStatus status = solver.run();
    if (solver.getModelStatus() == HighsModelStatus::kInfeasible) {
      REQUIRE(status == HighsStatus::kOk);
    } else {
      REQUIRE(status == HighsStatus::kWarning);
      REQUIRE(solver.getModelStatus() == HighsModelStatus::kUnknown);
      REQUIRE(solver.getInfo().objective_function_value == -1337848507);
    }
    solver.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-solution-that-gains-from-rounding", "[highs_test_mip_solver]") {
  // min x0 - 2 x1 - 2 x6, and x0 and x6 are integers without a lower bound.
  // Feasibility jump finds points of 1e17 that miss the first row by 16 and
  // look better than the optimum. They must not cut it off
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, -2, 0, 0, 0, 0, -2};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, 0, 0, 0, -kHighsInf};
  lp.col_upper_ = {0, 0, 1, 1, 0, 2, 0};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  for (HighsInt i : {0, 5, 6}) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {3, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, -1.625, 7.25};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 8};
  lp.a_matrix_.index_ = {0, 1, 6, 3, 6, 0, 3, 6};
  lp.a_matrix_.value_ = {1, -1, -2, -1, 1, 2, 2, -3};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    for (HighsInt seed = 0; seed < 10; seed++) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", false);
      h.setOptionValue("random_seed", seed);
      h.setOptionValue("presolve", presolve);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - 3) < 1e-6);
      h.resetThreadScheduler(true);
    }

  // min 6 b + z,  3 x - 3 y + z / 1024 >= 0,  x - y - b = -4,  b binary
  // x and y are near 1e14, where doubles are 1/64 apart. The objective has
  // small terms, but the rounding of y takes 113.7 from it. With b = 1 the
  // optimum is 9222
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {6, 0, 0, 1};
  lp.col_lower_ = {0, 1e14, 1e14, 0};
  lp.col_upper_ = {1, 1e14 + 1e6, 1e14 + 1e6, 1e6};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -4, 1};
  lp.row_upper_ = {kHighsInf, -4, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 7};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2, 0};
  lp.a_matrix_.value_ = {3, -3, 0.0009765625, -1, 1, -1, 1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", presolve);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    if (h.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(std::fabs(h.getInfo().objective_function_value - 9222) < 1);
    else
      REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
    h.resetThreadScheduler(true);
  }

  // min -5 x1 + 100 x2 + 2 x3 - 0.5 x4
  // 7 x0 - 0.01 x2 - 5 x4 - x5 = -9.28,  x0 >= 7e14 + 50
  // 8 x4 + x5 = 4900000000000362,  9 x1 + 4 x2 + 4 x3 + 6 x4 = 156
  // The sum of the first and the second of the equations gives x2 >= 28, but x5
  // is near 4.9e15, and doubles are 1 apart there. So the first one can miss by
  // 0.28 with x2 = 0. Its dual is 0 in a basis that doesn't stay feasible
  // without the miss. HiGHS returned -77.5, but the optimum is 2780.5
  lp = HighsLp();
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, -5, 100, 2, -0.5, 0};
  lp.col_lower_ = {-1e16, -kHighsInf, 0, 0, 0, -kHighsInf};
  lp.col_upper_ = {1e16, kHighsInf, 100, 100, 1, kHighsInf};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  for (HighsInt i : {0, 1, 4}) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {-9.28, 700000000000050, 4900000000000362, 156};
  lp.row_upper_ = {-9.28, kHighsInf, 4900000000000362, 156};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 5, 7, 11};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 0, 4, 5, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {7, -0.01, -5, -1, 1, 8, 1, 9, 4, 4, 6};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", presolve);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    if (h.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(std::fabs(h.getInfo().objective_function_value - 2780.5) < 1);
    else
      REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("reduced-row-missed-by-rounding-of-large-terms",
          "[highs_test_mip_solver]") {
  // min 3 y,  602.9 x + 0.04 y = -245341870551.1
  // x >= -406936259,  y <= 3,  x and y integer
  // The only solution is x = -406936259, y = 0. In doubles it misses the row by
  // 3e-5, the distance of two doubles there. So the LP of a node ended without
  // a status, and the check in the reduced model refused its point. Without
  // presolve, HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 3};
  lp.col_lower_ = {-406936259, 0};
  lp.col_upper_ = {kHighsInf, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-245341870551.1};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {602.9, 0.04};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  // No double meets the row, so nothing tells what the solution gains from that
  checkOptimumOfPresolve(lp, 0, false, 1e-6, true);
}

TEST_CASE("coefficient-error-of-column-at-zero", "[highs_test_mip_solver]") {
  // min 185 y1 + 317 y2 - 3.328 z1 - 7.983 z2 + 7.967 v
  // 0.555 e1 + 0.918 e2 <= 4545 y1,  v <= 6047 y2
  // 0.569 e1 + 0.408 e2 - 0.973 v + s = 0,  s <= 2633
  // e1 = 0.257 z1,  e2 = 0.511 z2,  y1 and y2 binary
  // The substitution of e1 and e2 leaves coefficients with a rounding error.
  // If y1 is 0, then e1 and e2 are 0 all the same, since the terms of columns
  // at 0 have no error, so y2 is best at 0 too. Probing then finds y2 = y1
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {185, 317, -3.328, 0, -7.983, 0, 7.967, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1,         1,         kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf, 2633};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 0, -kHighsInf, 0, 0};
  lp.row_upper_ = {0, 0, 0, 0, 0};
  lp.a_matrix_.start_ = {0, 1, 2, 3, 6, 7, 10, 12, 13};
  lp.a_matrix_.index_ = {0, 2, 3, 3, 0, 1, 4, 4, 0, 1, 1, 2, 1};
  lp.a_matrix_.value_ = {-4545, -6047, -0.257, 1,     0.555,  0.569, -0.511,
                         1,     0.918, 0.408,  -0.973, 1,     1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.presolve() == HighsStatus::kOk);
  const std::vector<HighsVarType>& integrality =
      h.getPresolvedLp().integrality_;
  REQUIRE(std::count(integrality.begin(), integrality.end(),
                     HighsVarType::kInteger) <= 1);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 67389.653222235) <
          1e-4);
}

TEST_CASE("repair-of-point-with-large-terms", "[highs_test_mip_solver]") {
  // min 2e-5 n + x,  x - 33250 n = -5845227407248.5,  0 <= x <= 87,  n integer
  // The terms of the row are 6e12, where neighbouring doubles are 0.001 apart,
  // so an LP that holds n fixed can miss the row by that. Only n = 175796313
  // and x = 1.5 meet the row, and HiGHS returned a smaller x
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0.00002, 1};
  lp.col_lower_ = {-1000, 0};
  lp.col_upper_ = {1700000000, 87};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {-5845227407248.5};
  lp.row_upper_ = {-5845227407248.5};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {-33250, 1};
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getSolution().col_value[0] == 175796313);
    REQUIRE(std::fabs(h.getSolution().col_value[1] - 1.5) < 1e-6);
  }

  // The point that is repaired here meets the rows within the tolerance, but
  // isn't optimal. A repair that doesn't leave the rows their rounding error
  // makes the objective 0.2 larger, and no point reaches the bound then
  lp = HighsLp();
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 1, 1, 0, 0};
  lp.col_lower_ = {-2, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 36, 7, 10000, 30, kHighsInf};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-244080.1783396157, 394491.125573913575, -88019999.80787057,
                   -kHighsInf};
  lp.row_upper_ = {-244080.1783396157, 394491.125573913575, -88019999.80787057,
                   197.7780683250215};
  lp.a_matrix_.start_ = {0, 3, 4, 5, 6, 9, 11};
  lp.a_matrix_.index_ = {1, 2, 3, 2, 0, 1, 0, 1, 2, 2, 3};
  lp.a_matrix_.value_ = {100,    20000, 0.06,  -8000000, 3, 2000000,
                         -30000, 1,     0.002, 0.08,     90};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  // The optimum is 6.98418
  REQUIRE(h.getInfo().objective_function_value < 6.98419);
}

TEST_CASE("unbounded-only-with-feasible-point", "[highs_test_mip_solver]") {
  // max w,  960.0006 x = 55891782132.342,  200 x + 7.4 y <= b
  // 0 <= w,  58220570 <= x <= 58220573,  -7 <= y <= 3,  w and x integer
  // Only x = 58220570, y = -7 can meet the rows. With b = 11644113948.2 it does
  // so exactly, and the model is unbounded. With 5e-6 less the model is
  // infeasible. The point is then accepted all the same, since the row has
  // terms of 1e10, but HiGHS must not conclude from it that the model is
  // unbounded
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 58220570, -7};
  lp.col_upper_ = {kHighsInf, 58220573, 3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {55891782132.342, -kHighsInf};
  lp.row_upper_ = {55891782132.342, 11644113948.2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {1, 1, 2};
  lp.a_matrix_.value_ = {960.0006, 200, 7.4};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
  REQUIRE(h.changeRowBounds(1, -kHighsInf, 11644113948.199995) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);

  // max w,  1.9997 x = 1523.7714 + d,  x <= 762,  w integer. With d = 0 x is
  // 762. With d = 1e-9 no x meets the row and its bound, although 762 misses
  // the row by less than the tolerance
  lp.num_row_ = 1;
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, 762, 3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {1523.7714};
  lp.row_upper_ = {1523.7714};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {1};
  lp.a_matrix_.value_ = {1.9997};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
  REQUIRE(h.changeRowBounds(0, 1523.771400001, 1523.771400001) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
}

TEST_CASE("node-closed-by-rounding-of-large-terms", "[highs_test_mip_solver]") {
  // min 4 x - y,  x and y integer,  x >= -502096176,  y <= 3
  // 72 x + 0.00004 y = -36150924671.99996,  -85 x + 0.004 y = 42678174960.004
  // The solution is x = -502096176, y = 1. As the sides are rounded to doubles,
  // it seems to miss them by 2e-6. Propagation used to close the root node for
  // that, and HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {4, -1};
  lp.col_lower_ = {-502096176, 0};
  lp.col_upper_ = {kHighsInf, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  // The other side of each row is missed if its signs are changed
  for (const double sign : {1, -1}) {
    lp.a_matrix_.value_ = {sign * 72, sign * 0.00004, sign * -85, sign * 0.004};
    lp.row_lower_ = {sign * -36150924671.99996, sign * 42678174960.004};
    lp.row_upper_ = lp.row_lower_;
    checkOptimumOfPresolve(lp, -2008384705);
  }
}

TEST_CASE("repair-row-missed-by-the-tolerance", "[highs_test_mip_solver]") {
  // min 5 x + 6 y + c w,  3.999999 x + y + 9 z + w >= 13
  // x <= 2 integer,  y, z binary,  w <= 1 continuous
  // With w = 0, x = z = 1 misses the row by the tolerance of 1e-6 and a
  // rounding error. That is allowed, but w = 1e-6 repairs the row, and that
  // solution is preferred unless it is worse
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {2, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {13};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {3.999999, 1, 9, 1};
  const std::vector<double> without_repair = {1, 0, 1, 0};
  for (const double sign : {1.0, -1.0}) {
    lp.sense_ = sign > 0 ? ObjSense::kMinimize : ObjSense::kMaximize;
    for (const double cost : {1.0, 100.0}) {
      lp.col_cost_ = {5 * sign, 6 * sign, 0, cost * sign};
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      const double objective = sign * h.getInfo().objective_function_value;
      if (cost == 1) {
        REQUIRE(h.getInfo().max_primal_infeasibility <= 1e-6);
        REQUIRE(std::fabs(objective - 5.000001) < 1e-9);
      } else {
        // The repair makes the objective worse by 1e-4, so the solution stays
        // as it is
        REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
        REQUIRE(h.getSolution().col_value == without_repair);
        REQUIRE(objective == 5);
      }
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("mip-violating-solution-in-hand", "[highs_test_mip_solver]") {
  // 13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
  // x binary,  y <= 2
  // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
  // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
  // removes the second row as a multiple of the first one, so the MIP solver
  // finds that point and keeps it until it has a feasible one
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.row_lower_ = {13.0000006, 26.0000012};
  lp.row_upper_ = {13.0000006, 26.0000012};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26};
  auto addRow = [&](const double lower, const double upper,
                    const std::vector<HighsInt>& index,
                    const std::vector<double>& value) {
    lp.row_lower_.push_back(lower);
    lp.row_upper_.push_back(upper);
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), index.begin(),
                               index.end());
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), value.begin(),
                               value.end());
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  const HighsLp two_rows = lp;

  // min 4 x + 14 a + 16 b + 19 c
  // a + 4 b + 8 c >= 5,  14 a + 8 b + 14 c >= 21,  a, b, c binary
  // The optimum is 34, so no solution reaches a target of 32. HiGHS used to say
  // that the violating point of objective 30 does
  lp.col_cost_ = {4, 0, 14, 16, 19};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  addRow(5, kHighsInf, {2, 3, 4}, {1, 4, 8});
  addRow(21, kHighsInf, {2, 3, 4}, {14, 8, 14});
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("objective_target", 32) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kObjectiveTarget);

  // min x + a_0 + 2 a_1 + 3 a_2 + 4 a_3 + 5 a_4 - u - v
  // x + a_i + a_j <= 2 for j = i + 1 modulo 5,  a_0 + ... + a_4 >= 3
  // -3 <= u - v <= 3,  a_i binary,  u, v >= 0 integer
  // There is no solution, since x = 1 leaves room for two of the a_i only.
  // HiGHS used to say that the model is unbounded, because it had a violating
  // point
  lp = two_rows;
  lp.num_col_ = 9;
  lp.num_row_ = 9;
  lp.col_cost_ = {1, 0, 1, 2, 3, 4, 5, -1, -1};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1, 1, 1, kHighsInf, kHighsInf};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (HighsInt i = 0; i < 5; i++)
    addRow(-kHighsInf, 2, {0, 2 + i, 2 + (i + 1) % 5}, {1, 1, 1});
  addRow(3, kHighsInf, {2, 3, 4, 5, 6}, {1, 1, 1, 1, 1});
  addRow(-3, 3, {7, 8}, {1, -1});
  REQUIRE(h.setOptionValue("objective_target", -kHighsInf) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-row-dual-with-wrong-sign", "[highs_test_mip_solver]") {
  // min 2^-33 y,  267 <= 7 x + 4 y <= 2^27,  x binary,  y >= 0
  // The dual of the row is 2^-35, so the row is tight at its lower side.
  // Presolve took this as non-positive within the tolerance and used the upper
  // side instead, with y = 2^25 and an objective of 2^-8
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, std::ldexp(1, -33)};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {267};
  lp.row_upper_ = {std::ldexp(1, 27)};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {7, 4};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("integral-objective-with-large-steps", "[highs_test_mip_solver]") {
  // The objective of each solution is a multiple of a step. The search ends
  // once its lower bound exceeds the last multiple before the incumbent
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  auto solve = [&](const HighsInt max_nodes) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_max_nodes", max_nodes) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    h.resetThreadScheduler(true);
    return h.getInfo();
  };
  auto checkOptimum = [&](const double optimum) {
    const HighsInfo info = solve(kHighsIInf);
    REQUIRE(std::fabs(info.objective_function_value - optimum) < 0.5);
    REQUIRE(std::fabs(info.mip_dual_bound - optimum) < 0.5);
  };
  // min 1e8 a x,  a x >= side,  x binary
  auto coverModel = [&](const std::vector<double>& a, const double side) {
    lp.num_col_ = a.size();
    lp.num_row_ = 1;
    lp.a_matrix_.start_ = {0, lp.num_col_};
    lp.a_matrix_.index_.clear();
    lp.a_matrix_.value_ = a;
    lp.col_cost_.clear();
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      lp.a_matrix_.index_.push_back(col);
      lp.col_cost_.push_back(1e8 * a[col]);
    }
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.col_upper_.assign(lp.num_col_, 1);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    lp.row_lower_ = {side};
    lp.row_upper_ = {kHighsInf};
  };

  // Both models have a solution with a x = side. The LP bounds exceed its
  // objective by more than feastol, but only by a rounding error. HiGHS used to
  // return 1.96e10 as optimal for the first one
  coverModel({90, 13, 60, 45, 62, 78, 82}, 195);
  checkOptimum(1.95e10);
  // The error must not raise the dual bound by a step
  coverModel({81, 33, 42, 37, 92, 70, 17, 66, 70, 25}, 385);
  REQUIRE(solve(1).mip_dual_bound < 3.85e10 + 1);

  // min 2 a + 2 b,  9 a + 8 b + s >= 9.000008,  a + s <= 1
  // b + t >= 0.000008,  a + t <= 1,  a and b binary,  s, t >= 0
  // The optimum is 4 and the bound of the root LP is 2.000002. The search used
  // to end at that bound, which is within feastol of 2 after scaling the
  // objective to steps of 1. So HiGHS returned it as the dual bound
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2, 1, 3, 0, 3};
  lp.a_matrix_.value_ = {9, 8, 1, 1, 1, 1, 1, 1, 1};
  lp.col_cost_ = {2, 2, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 1, 9, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {9.000008, -kHighsInf, 0.000008, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 1, kHighsInf, 1};
  checkOptimum(4);
}

TEST_CASE("integral-objective-step-after-restart", "[highs_test_mip_solver]") {
  // The search restarts after reduced costs have fixed some columns. The other
  // costs are multiples of a larger step, so the limit for better solutions
  // needs the larger tolerance of that step
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  // The least value is that of a point which is feasible within the tolerances
  auto checkOptimum = [&](const double optimum, const double least) {
    lp.num_col_ = lp.col_cost_.size();
    lp.num_row_ = lp.row_lower_.size();
    lp.col_lower_.assign(lp.num_col_, 0);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    // With more threads, the search takes another path and avoids the errors
    h.resetThreadScheduler(true);
    REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0.0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double value = h.getInfo().objective_function_value;
    REQUIRE(value < optimum + 0.5);
    REQUIRE(value > least - 0.5);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - value) < 0.5);
    h.resetThreadScheduler(true);
  };

  // min -5 a - 9 b + 6 c + 6 d - 6 e
  // -a - 7 b + 4 c + 5 d - 7 e + s >= -12.999992,  -4 b + 2 s <= 17
  // -8 a - 6 b + 2 d - 4 e + t >= -25.999992,  -b + 2 c + t <= 2
  // The step grows from 1 to 3. The search used to end at a bound that is above
  // the limit, but within the larger tolerance of a multiple. So HiGHS returned
  // it as the dual bound: -28.9999984 for a value of -28, which is the optimum.
  // HiGHS can also return -28.999995 for a = 0.999999, b = 4 and c = d = 1.
  // Some points that are feasible within the tolerances have a value of -32
  lp.col_cost_ = {-5, -9, 6, 6, -6, 0, 0};
  lp.col_upper_ = {8, 9, 1, 1, 8, 9, 9};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_.resize(7, HighsVarType::kContinuous);
  lp.a_matrix_.start_ = {0, 6, 8, 13, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 1, 5, 0, 1, 3, 4, 6, 1, 2, 6};
  lp.a_matrix_.value_ = {-1, -7, 4, 5,  -7, 1,  -4, 2,
                         -8, -6, 2, -4, 1,  -1, 2,  1};
  lp.row_lower_ = {-12.999992, -kHighsInf, -25.999992, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 17, kHighsInf, 2};
  checkOptimum(-28, -32);

  // The step grows from 1 to 1e8. The LP bound of the optimum exceeds it by a
  // rounding error of more than feastol. The search used to drop it, and
  // returned a solution with the last column at 1
  const std::vector<double> size = {39, 83, 9, 40, 51, 97, 18, 62, 90};
  lp.col_cost_.clear();
  lp.a_matrix_.start_ = {0};
  lp.a_matrix_.index_.clear();
  lp.a_matrix_.value_ = size;
  for (HighsInt col = 0; col < 9; ++col) {
    lp.col_cost_.push_back(1e8 * size[col]);
    lp.a_matrix_.index_.push_back(col);
  }
  lp.col_cost_.push_back(1);
  lp.col_upper_.assign(10, 1);
  lp.integrality_.assign(10, HighsVarType::kInteger);
  for (const HighsInt col : {2, 4, 8, 9, 0, 1, 6, 7, 9})
    lp.a_matrix_.index_.push_back(col);
  for (const double value : {1, 1, -1, 1, 1, 1, -1, 1, 2})
    lp.a_matrix_.value_.push_back(value);
  lp.a_matrix_.start_ = {0, 9, 13, 18};
  lp.row_lower_ = {308, 0, 1};
  lp.row_upper_.assign(3, kHighsInf);
  checkOptimum(3.08e10, 3.08e10);
}

TEST_CASE("integral-objective-lp-bound-error", "[highs_test_mip_solver]") {
  // max x1 + x2 - 3 x0 - 3 x3,  x1 + x2 - 2 x3 <= 1e5
  // 2 x0 + x1 + x2 + 2 x3 <= 100001 (twice),  2 x1 + (2 + 2e-9) x2 <= 100002
  // -2 x0 + x1 + x2 <= 1e5,  x integer in [0, 1e5]
  // The optimum is 50001 at x1 = 50001. A basis with x2 = 50001 is optimal for
  // the LP within the dual tolerance, although its objective is 5e-5 less.
  // HiGHS used to take that for a proof that 50001 is out of reach, and
  // returned 50000
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 11, 13, 16};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, -2, 2, 1,           1,  2, 2,
                         1, 1, 2,  2, 2.000000002, -2, 1, 1};
  lp.col_cost_ = {-3, 1, 1, -3};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1e5);
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0, -kHighsInf};
  lp.row_upper_ = {1e5, 100001, 100001, 100002, 1e5};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == 50001);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("small-reduced-costs-of-lp-bound", "[highs_test_mip_solver]") {
  // min 5e-7 x0 - 5.6e-7 x1,  x1 - x2 <= 2e6,  x1 + x2 - x0 <= 1e6
  // 0 <= x0 <= 1.5e6,  x1 >= 0,  0 <= x2 <= 1e6,  y binary
  // The optimum is -0.62, with x0 = 1e6 and x1 = 2e6. At x0 = 0 and x1 = 1e6
  // the reduced cost of x0 is -6e-8, which is within the dual tolerance, so
  // the LP was optimal there. HiGHS took its objective for a lower bound, and
  // returned -0.56 as optimal with no gap
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-1, 1, 1, -1, 1};
  lp.col_cost_ = {5e-7, -5.6e-7, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1.5e6, kHighsInf, 1e6, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {2e6, 1e6};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Approx(-0.62));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("lp-proof-rounding-error", "[highs_test_mip_solver]") {
  // min x0 + 2 x1 + 5 x2 + 2 x3 + 7 x4, x integer
  // The three rows are nearly multiples of each other, so the multipliers that
  // prove an LP infeasible are large. The proof then has an error of 3e-9, and
  // scaling the conflict cut up by 1024 took that past the tolerance. The cut
  // removed the optimum of 35 at x = (2, 4, 0, 2, 3), and HiGHS returned 40
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 15};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {16.0000000011,
                         -6.0000000012,
                         -5,
                         -6.0000000012,
                         12,
                         32.0000000022,
                         -12.000000002,
                         -10.000000001,
                         -12.0000000024,
                         24.0000005,
                         96.0000000066,
                         -36.0000000055,
                         -30.000000003,
                         -36.0000000072,
                         72.0000015};
  lp.col_cost_ = {1, 2, 5, 2, 7};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {2, 4, 2, 4, 4};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 64.0000014916, 192.0000044768};
  lp.row_upper_ = {31.999999995, 64.0000014916, 192.0000044768};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Approx(35));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("lp-proof-rounding-error-small-coefficient",
          "[highs_test_mip_solver]") {
  // As in the case above, but one coefficient of the proof is much larger than
  // the others. The error is small beside it, but tightening shrinks that
  // coefficient and keeps the error. HiGHS returned infeasible, although
  // x = (952621, 0, 1, 1, 1) satisfies each row exactly
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 15};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {-4,          -39,       1.625,  21,       -2.4,
                         -20,         -195.0002, 8.1246, 104.9997, -12,
                         -28.0000005, -273,      11.375, 147,      -9};
  lp.col_cost_.assign(5, 0);
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1000000, 1, 1, 7, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {-3810463.775, -kHighsInf, -26673239.1013105};
  lp.row_upper_ = {-3810463.775, -19052318.8757, -26673239.1013105};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("lp-proof-rounding-error-of-side", "[highs_test_mip_solver]") {
  // As in the cases above, but the coefficient of x0 and the side of the proof
  // are 1.2e8, so rounding them to doubles costs more than the errors of the
  // rows. The proof missed the optimum, x = (1, 1, 9525, 327, 1, 1, 3), by
  // 2e-9. Its coefficient of x1 is 4.9e-5, which gave x1 <= 0, and HiGHS
  // returned infeasible
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 9, 15, 21};
  lp.a_matrix_.index_ = {1, 2, 3, 5, 6, 1, 2, 3, 6, 1, 2,
                         3, 4, 5, 6, 0, 1, 2, 3, 5, 6};
  lp.a_matrix_.value_ = {
      -30, 1.125, -12,          -2.9,      -25, -60,        2.250003,
      -24, -50,   -149.9999995, 5.6250004, -60, 8,          -14.5000008,
      7,   6,     -30,          1.125,     -12, -2.8999997, -25};
  lp.col_cost_ = {6, 0, 3, -8, 10, 1, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {1, 1, 10000, 1000, 1, 1, 4};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 33822.6288097, 6689.7250003};
  lp.row_upper_ = {6683.725034, 13373.278575, 33822.6288097, 6689.7250003};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // With integers that are off by 1e-7 there is a point of 25920, and the
    // node LP kernel finds it for some seeds. With integers that are off by
    // 1e-6 the least value is 24608
    const double tolerance = 1e-6;
    const std::vector<double>& x = h.getSolution().col_value;
    double objective = 0;
    for (HighsInt col = 0; col < lp.num_col_; col++) {
      objective += lp.col_cost_[col] * x[col];
      REQUIRE(x[col] >= lp.col_lower_[col] - tolerance);
      REQUIRE(x[col] <= lp.col_upper_[col] + tolerance);
      REQUIRE(std::fabs(x[col] - std::round(x[col])) <= tolerance);
    }
    for (HighsInt row = 0; row < lp.num_row_; row++) {
      double activity = 0;
      for (HighsInt el = lp.a_matrix_.start_[row];
           el < lp.a_matrix_.start_[row + 1]; el++)
        activity += lp.a_matrix_.value_[el] * x[lp.a_matrix_.index_[el]];
      REQUIRE(activity >= lp.row_lower_[row] - tolerance);
      REQUIRE(activity <= lp.row_upper_[row] + tolerance);
    }
    REQUIRE(objective > 24607.9);
    REQUIRE(objective < 25976.1);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("root-lp-infeasible-in-presolve", "[highs_test_mip_solver]") {
  // min x + 2 y + 3 z,  7 x + 14 y + 3 z >= 49
  // 7 x + 13.9999999999 y + 3.000001 z = 48.9999999997
  // x, y, z <= 4 integer
  // The optimum is 7, with x = 1 and y = 3. Presolve of the root LP merges x
  // and y as if y had the coefficient 14 in the second row as well. The rows
  // then leave -1e-6 z >= 3e-10, which gives z <= -3e-4, and the LP was
  // infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 2, 3};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 4);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {49, 48.9999999997};
  lp.row_upper_ = {kHighsInf, 48.9999999997};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {7, 14, 3, 7, 13.9999999999, 3.000001};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // The root LP has a presolve of its own
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 7) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("lp-proof-magnifies-error-of-cuts", "[highs_test_mip_solver]") {
  // min x - 9 e
  // 0.0008502 x + 5 a + 5 b + 2 c + 60039.399 f + 22356.216 g = 83013.7333554
  // -0.0507035112 x - 297.78 a - 297.78 b - 119.112 c - 0.641 d
  //     <= -36862.8216372024
  // -13061 b + 1378 d <= 0,  12 b - 6 c + 9 e <= 29
  // f and g are fixed at 1. The optimum is 727018, with x = 727027 and e = 1.
  // Two cuts are multiples of the first row, one for each direction, and their
  // sides are off by about 2e-8. That is less than the tolerance, but the proof
  // that an LP is infeasible multiplied them by large numbers and missed the
  // optimum by 0.005. HiGHS ended at 727027
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 4;
  // x, a, b, c, d, f, g, e
  lp.col_cost_ = {1, 0, 0, 0, 0, 0, 0, -9};
  lp.col_lower_ = {711085, 0, 0, 0, 0, 1, 1, 0};
  lp.col_upper_ = {742969, 3, 3, 1, 1, 1, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {83013.7333554, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {83013.7333554, -36862.8216372024, 0, 29};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 11, 13, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 5, 6, 0, 1, 2, 3, 4, 2, 4, 2, 3, 7};
  lp.a_matrix_.value_ = {
      0.0008502,     5,       5,       2,        60039.399, 22356.216,
      -0.0507035112, -297.78, -297.78, -119.112, -0.641,    -13061,
      1378,          12,      -6,      9};
  checkOptimumOfPresolve(lp, 727018);
}

TEST_CASE("root-lp-infeasible-after-presolve", "[highs_test_mip_solver]") {
  // min 0, x integer but for x1. x = (63, 355, 1, 3, 4288) satisfies each row
  // exactly. Presolve of the root LP leaves an LP with x4 <= 4287.9999969,
  // which simplex finds infeasible, and that was the answer for the MIP
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_.assign(5, 0);
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {100, 1000, 1, 3, 10000};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {-18148.45, 50502.997882, -54435.758576, -66692.85};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 9, 13, 17};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 3, 4, 0, 2, 3, 4};
  lp.a_matrix_.value_ = {4.25,       11.5,      -3.2, 5.5,   -5.25, 57.499994,
                         -8,         27.500004, 7,    12.75, 34.5,  16.5,
                         -15.750002, 12.75,     -9.6, 16.5,  -15.75};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // The root LP has a presolve of its own
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("restart-reduces-to-violating-solution", "[highs_test_mip_solver]") {
  // The optimum is 3.7499964. Presolve removes a row that the solution of the
  // reduced model misses by 5e-7, stored at a quarter of its size, so the model
  // misses it by 2e-6. That happens after a restart, where HiGHS used to ignore
  // that the solution violates the model. It then ended as optimal at an
  // incumbent of 4.149996, with a bound of 1.749996
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 2;
  lp.col_cost_ = {2, 7, 4, 1, 2, 7, 9, 7, 3};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {3, 1, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_.push_back(HighsVarType::kContinuous);
  lp.row_lower_ = {7.24999375, 16.7500080001};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 15};
  lp.a_matrix_.index_ = {0, 2, 3, 5, 6, 7, 8, 0, 2, 3, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {-6,         7,  6,  -6, 5, -9, 4.999999,
                         -17.999995, 20.9999999999, 18.0000000002, 2.9999999993,
                         -8,         15, 9,  -5};
  // The second solve can find 1.75 within the tolerances, with an integer
  // column that is off by 7e-7
  {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 1);
    const double tolerance = 1e-6;
    const std::vector<double>& x = h.getSolution().col_value;
    double objective = 0;
    for (HighsInt col = 0; col < lp.num_col_; col++) {
      objective += lp.col_cost_[col] * x[col];
      REQUIRE(x[col] >= lp.col_lower_[col] - tolerance);
      REQUIRE(x[col] <= lp.col_upper_[col] + tolerance);
      if (lp.integrality_[col] == HighsVarType::kInteger)
        REQUIRE(std::fabs(x[col] - std::round(x[col])) <= tolerance);
    }
    for (HighsInt row = 0; row < lp.num_row_; row++) {
      double activity = 0;
      for (HighsInt el = lp.a_matrix_.start_[row];
           el < lp.a_matrix_.start_[row + 1]; el++)
        activity += lp.a_matrix_.value_[el] * x[lp.a_matrix_.index_[el]];
      REQUIRE(activity >= lp.row_lower_[row] - tolerance);
      REQUIRE(activity <= lp.row_upper_[row] + tolerance);
    }
    // No point within the tolerances is below 1.74993
    REQUIRE(objective > 1.7499);
    REQUIRE(objective < 3.7499974);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) < 1e-6);
    h.resetThreadScheduler(true);
  }
  checkOptimum(lp, kHighsOffString, 3.7499964);

  // The bounds are then those from before the restart. The dual bound used to
  // be the zero that presolve sets when it reduces the model to empty
  lp.offset_ = -10;
  Highs h;
  // The callback needs output_flag
  h.setOptionValue("log_to_console", dev_run);
  double largest_dual_bound = -kHighsInf;
  REQUIRE(h.setCallback(
              [&](int, const std::string&, const HighsCallbackOutput* data_out,
                  HighsCallbackInput*, void*) {
                largest_dual_bound =
                    std::max(largest_dual_bound, data_out->mip_dual_bound);
              },
              nullptr) == HighsStatus::kOk);
  REQUIRE(h.startCallback(kCallbackMipLogging) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(largest_dual_bound < -6.2500036 + 1e-6);
}

TEST_CASE("root-lp-solution-repaired", "[highs_test_mip_solver]") {
  // max x + y + z,  z <= 4 x + 12 y,  2 z >= 8.000004 x + 24.000003 y - 6e-6
  // with x binary, y <= 10 and z <= 1000. The rows need 4 x + 3 y <= 6, so the
  // optimum is 26, with x = 0, y = 2 and z = 24. The root LP ends at x = 1,
  // y = 10 and z = 124, because the second row is scaled and misses its side by
  // 9e-7. In the model it misses by 2.8e-5, so HiGHS repaired the solution with
  // x fixed at 1. That gives 13.67, which HiGHS then called optimal
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 10, 1000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-kHighsInf, -6e-6};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-4, -12, 1, -8.000004, -24.000003, 2};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0);
    // Feasibility jump finds the optimum before the root LP
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 26) < 1e-6);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 26) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("repair-lp-small-coefficient", "[highs_test_mip_solver]") {
  // max x,  5e-10 y - 5e-10 z = 1.25,  x <= 2 integer,  y, z <= 6e10
  // Postsolve leaves y or z 2e-5 past its bound of zero. The LP that repairs the
  // point used to drop both coefficients, so it was infeasible, and the model
  // ended with a solve error
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {2, 6e10, 6e10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1.25};
  lp.row_upper_ = {1.25};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {1, 2};
  lp.a_matrix_.value_ = {5e-10, -5e-10};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("repair-lp-rounding-error", "[highs_test_mip_solver]") {
  // min x,  100 x + 0.007 y = 91500.007,  300 y + 7 z = 7118,  600 z <= 584400
  // with x <= 1000 integer, y <= 5 and z <= 1000. The only solution is x = 915,
  // y = 1 and z = 974. The double of the first side is 2.2e-12 too small. The
  // rows multiply this error, so that the third is violated by 8.1e-6. The LP
  // that repairs the solution has no freedom to correct that, and HiGHS ended
  // as infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1000, 5, 1000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {91500.007, 7118, -kHighsInf};
  lp.row_upper_ = {91500.007, 7118, 584400};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2};
  lp.a_matrix_.value_ = {100, 0.007, 300, 7, 600};
  checkOptimumOfPresolve(lp, 915);
}

TEST_CASE("repair-lp-equation-chain", "[highs_test_mip_solver]") {
  // The only cost is 2.4e-10 of x4, and the integer column is in no row. The
  // three equations are 2e5 x0 - 3 x1 = 1.5e6, 4e6 x4 + 5e5 x3 - 0.04 x6 =
  // 4.4e6 and 1e4 x5 - 4000 x0 = 38000. They and the other rows are satisfied
  // by x4 = 0, x6 = 3.70000102, x3 = (4.4e6 + 0.04 x6) / 5e5, x1 = 42.6667137
  // and the x0 and x5 that follow. The LP that repairs a solution ended without
  // an answer though, and without presolve HiGHS ended as infeasible
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 6;
  lp.col_cost_.assign(7, 0);
  lp.col_cost_[4] = 2.4e-10;
  lp.col_lower_.assign(7, 0);
  lp.col_upper_.assign(7, kHighsInf);
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.col_upper_[2] = 1;
  lp.row_lower_ = {4.4e6, 3.2e6 - 4, 7.4e6, 1.5e6, 38000, -4100};
  lp.row_upper_ = {4.4e6, 3.2e6, kHighsInf, 1.5e6, 38000, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9, 11, 12};
  lp.a_matrix_.index_ = {3, 4, 6, 1, 3, 5, 6, 0, 1, 0, 5, 4};
  lp.a_matrix_.value_ = {5e5, 4e6, -0.04, -9e4,  8e5, -0.3,
                         2e6, 2e5, -3,    -4000, 1e4, -9000};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("repair-lp-large-costs", "[highs_test_mip_solver]") {
  // min -1e11 x2 + x7 with x3 + x6 = 27, x3 - x7 = 6.7, x3 + x5 = 36,
  // x1 - 1e5 x2 + x7 >= 6.1, x0 - 1e7 x1 + x7 >= 20 and 1e13 x0 + x5 <= 1e6. At
  // the optimum x3 = 27, so x7 = 20.3 and x5 = 9, and x0, x1 and x2 are as
  // large as the last three rows allow. Dual simplex stops without an answer on
  // the LP that repairs a solution, because the values get too large. Without
  // presolve HiGHS used to end at a point with x2 = 0 and call it optimal.
  // Primal simplex solves that LP. The tolerance can lower the objective by 4
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, -1e11, 0, 0, 0, 0, 1};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_.assign(8, kHighsInf);
  lp.col_upper_[2] = 1e14;
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.col_upper_[4] = 1;
  lp.row_lower_ = {6.1, 27, 20, 6.7, 36, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 27, kHighsInf, 6.7, 36, 1e6};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 8, 10, 12, 14};
  lp.a_matrix_.index_ = {1, 2, 7, 3, 6, 0, 1, 7, 3, 7, 3, 5, 0, 5};
  lp.a_matrix_.value_ = {1, -1e5, 1, 1, 1, 1, -1e7, 1, 1, -1, 1, 1, 1e13, 1};
  const double x0 = (1e6 - 9) / 1e13;
  const double x1 = (x0 + 0.3) / 1e7;
  checkOptimumOfPresolve(lp, -1e6 * (x1 + 14.2) + 20.3, false, 4.5);
}

TEST_CASE("repair-lp-far-point", "[highs_test_mip_solver]") {
  // min -9 x0 + 0.93 x5 with 1e-7 x0 - 1.1e8 x2 + 1.2e-7 x6 = -11 and
  // 7 x2 + 3 x6 <= 18. The other two rows can be satisfied for any x0 and x2.
  // The optimum has x2 = 18 / 7, so x0 = 1e7 (1.1e8 x2 - 11). On the LP that
  // repairs a solution, simplex without scaling ends at x0 = 1e17, far from any
  // feasible point. The next LP has to use scaling and to start from the
  // solution. HiGHS used to end as infeasible without presolve
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {-9, 0, 0, 0, 0, 0.93, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {1e17, kHighsInf, kHighsInf, 10000, 1, kHighsInf, kHighsInf};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, -64, 3, -11};
  lp.row_upper_ = {18, -59, 100000000007, -11};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 10};
  lp.a_matrix_.index_ = {2, 6, 2, 3, 5, 1, 4, 0, 2, 6};
  lp.a_matrix_.value_ = {7, 3, 6, -9e12, -3, 1, 8.4e-15, 1e-7, -1.1e8, 1.2e-7};
  const double optimum = -9e7 * (1.1e8 * 18 / 7 - 11);
  // The solution needs the room for rounding errors, and the LP solver finds no
  // move from it to one that doesn't
  checkOptimumOfPresolve(lp, optimum, false, 1e-6 * std::fabs(optimum), true);
}

namespace {
// Probing and enumeration derive from the rows 13.0000006 x + 13 y = 13.0000006
// and 26.0000012 x + 26 y = 26.0000012 that x = 1. Without them, the MIP solver
// also finds x = 0 and y = 1, which misses the first row by 6e-7 only, and the
// second one, which presolve removes, by more than the tolerance
void keepViolatingSolution(Highs& h) {
  REQUIRE(h.setOptionValue(
              "presolve_rule_off",
              (1 << kPresolveRuleProbing) + (1 << kPresolveRuleEnumeration)) ==
          HighsStatus::kOk);
}
}  // namespace

TEST_CASE("mip-solve-again-without-presolve", "[highs_test_mip_solver]") {
  // min x,  13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
  // x binary,  y <= 2
  // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
  // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
  // removes the second row as a multiple of the first one. The point then
  // violates the model, and HiGHS used to end with a solve error
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 2};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012};
  lp.row_upper_ = {13.0000006, 26.0000012};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26};
  checkOptimumOfPresolve(lp, 1, true);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getOptions().presolve == kHighsChooseString);

  // Add a column, to have a feasible solution that is not optimal. If a limit
  // stops the second solve, then the model status is that of the limit
  REQUIRE(h.addCol(1, 0, 1, 0, nullptr, nullptr) == HighsStatus::kOk);
  REQUIRE(h.changeColIntegrality(2, HighsVarType::kInteger) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);
  // A feasible start solution is not lost
  HighsSolution start;
  start.col_value = {1, 0, 1};
  h.setOptionValue("mip_improving_solution_save", true);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_dual_bound <= 1);
  REQUIRE(h.getSolution().col_value == start.col_value);
  REQUIRE(h.getSavedMipSolutions().size() == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-from-start", "[highs_test_mip_solver]") {
  // The two rows of the last test, and
  // min x + 7 a + 12 b + 6 c + 11 d
  // 6 a + 2 b + 6 c + 2 d >= 8,  3 a + 4 b + 3 c + 9 d >= 9
  // 4 a + 6 b + 9 c + d >= 10,  a, b, c, d binary
  // The optimum is 18, and the start solution has 37. The first solve finds
  // better solutions of the reduced model only with x = 0. They violate the
  // model, and HiGHS used to drop them and end as optimal at 37
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 0, 7, 12, 6, 11};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012, 8, 9, 10};
  lp.row_upper_ = {13.0000006, 26.0000012, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 8, 12, 16};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26, 6, 2, 6, 2,
                         3,          4,  3,          9,  4, 6, 9, 1};
  HighsSolution start;
  start.col_value = {1, 0, 1, 1, 1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_improving_solution_save", true);
  const std::vector<HighsObjectiveSolution>& saved = h.getSavedMipSolutions();
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 18) < 1e-6);
  // Both solves start from that solution, but only the first one reports it
  REQUIRE(saved.size() >= 2);
  REQUIRE(saved[0].objective == 37);
  REQUIRE(saved[1].objective < 37);

  // If a limit stops the first solve, then its dual bound must be no better
  // than the solutions that it dropped. It used to be 25
  REQUIRE(h.setOptionValue("mip_max_nodes", 3) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(h.getInfo().objective_function_value == 37);
  REQUIRE(h.getInfo().mip_dual_bound <= 18);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-dropped-solution-ties", "[highs_test_mip_solver]") {
  // The two rows of the last test, and
  // min x + y + 5 a + b + 3 c
  // x - y + 8 a + 7 b + 3 c >= 9,  -2 x + y + 4 a + 5 b + 7 c >= 8
  // a, b, c binary
  // The solution that violates the model, with x = 0 and y = 1, is no better
  // than the optimum of 5. So the model is not solved again
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 1, 5, 1, 3};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012, 9, 8};
  lp.row_upper_ = {13.0000006, 26.0000012, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 9, 14};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26, 1, -1, 8,
                         7,          3,  -2,         1,  4, 5,  7};
  Highs h;
  h.setOptionValue("log_to_console", dev_run);
  bool dropped = false;
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) {
    if (message.find("untransformed violations") != std::string::npos)
      dropped = true;
  });
  REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().objective_function_value == 5);
  REQUIRE(dropped);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-after-repair", "[highs_test_mip_solver]") {
  // min x + 10000 s,  13.0000006 x + 13 y = 13.0000006
  // 13000.0006 x + 13000 y + s = 13000.0006,  x binary,  y <= 2,  s <= 10
  // The optimum is 1, with x = 1. Presolve subtracts 1000 times the first row
  // from the second one, which fixes s at 0. Then it takes x = 0 and y = 1,
  // because the first row misses by 6e-7 only. The second row now misses by
  // 6e-4, and s = 0.0006 repairs that at a cost of 6. HiGHS used to end as
  // optimal at 6
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 10000};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1, 2, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {13.0000006, 13000.0006};
  lp.row_upper_ = {13.0000006, 13000.0006};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2};
  lp.a_matrix_.value_ = {13.0000006, 13, 13000.0006, 13000, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value <= 1 + 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-gives-up", "[highs_test_mip_solver]") {
  // min 1.005 x + 1.002 y + 400000 z + 10 s,  x + y + 100000 z >= 1.05
  // 2 a b + s = 729,  x, y, s and the 12 columns b binary,  z <= 1
  // The optimum is 11.202, with y = s = 1 and z = 5e-7. Presolve scales the
  // first row, and the search then finds z = 0 as well, which misses the row by
  // 0.05. The repaired solution is optimal, but clearly worse, so the MIP is
  // solved again. Presolve knows that s = 1, because the other coefficients are
  // even. Without it, the search takes thousands of nodes to find that no
  // solution has s = 0. It gave up after 100, so that was not proven
  HighsLp lp;
  lp.num_col_ = 16;
  lp.num_row_ = 2;
  lp.col_cost_.assign(16, 0);
  lp.col_cost_[0] = 1.005;
  lp.col_cost_[1] = 1.002;
  lp.col_cost_[2] = 400000;
  lp.col_cost_[3] = 10;
  lp.col_lower_.assign(16, 0);
  lp.col_upper_.assign(16, 1);
  lp.integrality_.assign(16, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {1.05, 729};
  lp.row_upper_ = {kHighsInf, 729};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  lp.a_matrix_.value_ = {1,  1,   100000, 1,   150, 98,  164, 118,
                         66, 126, 32,     124, 152, 100, 146, 182};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_small_tree", false) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 11.202) < 1e-6);
  REQUIRE(h.getInfo().mip_gap == 0);
  REQUIRE(h.getInfo().mip_solved_again == 1);

  // 3.2 x - 40 y + 35.9 z = -19921.20001,  x integer
  // -19.2 x + 239.99999999998 y - 215.40000000002 z <= 119527.19999998514
  // The second row is -6 times the first one, but for its side, which is 6e-5
  // smaller, so this is infeasible. Presolve finds a solution that violates it,
  // which ends the first solve with an error. The second solve doesn't give up,
  // because there is no result to fall back on. It used to refuse a solution
  // for each value of x, and with x <= 20000 the limit of the user stopped it
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_.assign(3, 0);
  lp.col_lower_ = {-3, 0, 0};
  lp.col_upper_ = {900, 900, kHighsInf};
  lp.integrality_.assign(3, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {-19921.20001, -kHighsInf};
  lp.row_upper_ = {-19921.20001, 119527.19999998514};
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {
      3.2, -40, 35.9, -19.2, 239.99999999998, -215.40000000002};
  REQUIRE(h.setOptionValue("mip_max_nodes", 20000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  lp.col_upper_ = {20000, 20000, kHighsInf};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  // min -t,  45 t - 150 z <= 29.99997,  45 t + 2250 z <= 1710,  0.7 <= z <= 4
  // t = x + w - v <= 3  with x <= 3, w >= 0 and v >= 0 integer
  // The optimum is -2. The LP has a solution with t within the tolerance of 3,
  // and t = 3 violates a row by 3e-5, for each pair of w and v. HiGHS used to
  // drop one after the other and gave up, without a proof that -2 is optimal
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {-1, -1, 1, 0};
  lp.col_lower_ = {0, 0, 0, 0.7};
  lp.col_upper_ = {3, kHighsInf, kHighsInf, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_ = {29.99997, 1710, 3};
  lp.a_matrix_.start_ = {0, 4, 8, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2};
  lp.a_matrix_.value_ = {45, 45, -45, -150, 45, 45, -45, 2250, 1, 1, -1};
  REQUIRE(h.setOptionValue("mip_max_nodes", 2000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().objective_function_value == -2);
  REQUIRE(h.getInfo().mip_dual_bound <= -2);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-after-many-nodes", "[highs_test_mip_solver]") {
  // The second row is 0.6, the third row 0.7 and the last row 8 times the first
  // one, but for the coefficients of the third column and errors of 1e-10. This
  // is infeasible. The first solve drops solutions that violate the rows, and
  // ends as infeasible after a few hundred nodes. That is in doubt. The second
  // solve needs about 1200 nodes to show it. It used to give up before
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, -3, -1, -3, 0, 3, 8};
  lp.col_lower_ = {0, 0, 0, -3, -12, 0, 0};
  lp.col_upper_ = {2, 507, 1, 1, 1, 10, 7};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_.resize(7, HighsVarType::kContinuous);
  lp.row_lower_ = {59753.1, -kHighsInf, -kHighsInf, 478024.500000024};
  lp.row_upper_ = {59753.1, 35693.460000000024, 42687.16999500008, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 13, 20, 27};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 4, 5, 6, 0,
                         1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6};
  lp.a_matrix_.value_ = {77,           320,          -0.6,
                         -38,          -0.3,         9660,
                         240,          46.2,         192,
                         -90.36,       -0.18,        5796.000000000004,
                         144,          53.899999992, 224.000000000005,
                         859.58,       -26.6,        -0.20999999992,
                         6762,         168,          616,
                         2560,         -4.8,         -304,
                         -2.400000004, 77280,        1920.000000004};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-infeasible-large-sides", "[highs_test_mip_solver]") {
  // min x + 8 y,  28 x - 84 y = 1889703228,  25 x + 2388.1 y = 1687461630.19991
  // The first row gives y = 92 for x = 67489677, and the second row misses its
  // side by 9e-5 there. No other x comes as close, so this is infeasible. HiGHS
  // drops this solution. Simplex could not tell the miss from a rounding error
  // of the sides, so HiGHS returned an error
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 8};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, 92};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {1889703228, 1687461630.19991};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {28, -84, 25, 2388.1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-repair-infinite-value", "[highs_test_mip_solver]") {
  // min x,  1e-8 x >= -3e12,  x free and integer
  // The optimum is -3e20. HiGHS takes a value of 1e20 as infinite, so it refuses
  // the LP with x fixed there, which it solves to repair the solution
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 1;
  lp.col_cost_ = {1};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger};
  lp.row_lower_ = {-3e12};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1e-8};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 3e20) < 1e12);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-worker-solution-that-no-real-point-has",
          "[highs_test_mip_solver]") {
  // The optimum is -25. The search finds a solution with -23.00000224 that is
  // only integral within the tolerance: with its integers, a row misses its
  // side by 8e-6. The solver refuses it, but the worker that found it had taken
  // -23.00000224 as its cutoff and closed the nodes of the optimum. So HiGHS
  // returned -29.000008
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {3, 9, 1, 7, 9, 0, -1, 2};
  lp.col_lower_ = {-3, -2, -3, -2, -2, -9, 0, -9};
  lp.col_upper_ = {0, 0, 0, 0, 0, 0, 9, 0};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  for (HighsInt i = 5; i < 8; i++)
    lp.integrality_[i] = HighsVarType::kContinuous;
  lp.row_lower_ = {45.000008,  -kHighsInf, 29.000008,
                   -kHighsInf, 38.000008,  -kHighsInf};
  lp.row_upper_ = {kHighsInf, 10, kHighsInf, 9, kHighsInf, 9};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 12, 18, 20, 26, 31};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
                         4, 6, 1, 6, 0, 1, 2, 3, 4, 7, 0, 2, 3, 4, 7};
  lp.a_matrix_.value_ = {-9, -9, -1, -9, -8, -1, -2, -2, -2, -1, -1,
                         -1, -8, -5, -6, -4, -2, 1,  -1, 1,  -8, -9,
                         -7, -7, -5, -1, -1, -2, -3, -3, -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 2);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (const std::string presolve : {"on", "off"})
    for (HighsInt seed = 0; seed < 4; seed++) {
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value + 25) < 1e-4);
    }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solution-gives-back-its-gain", "[highs_test_mip_solver]") {
  // max -4 a - 3 x - 4 b - 45 y - 27 z,  a <= 1e7 x,  b <= 1e7 y,  c <= 1e7 z
  // a + b + c >= 22,  a <= 42,  b <= 19,  c <= 1  and x, y, z binary
  // The optimum is -91, with a = 22 and x = 1. With z = 1e-7, which is integral
  // within the tolerance, c = 1 gives -87.0000027. The search counted that as
  // -91 and closed there, but HiGHS returned the solution with -87.0000027 and
  // took the gain for an open gap
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  // a, x, b, y, c, z
  lp.col_cost_ = {-4, -3, -4, -45, 0, -27};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {42, 1, 19, 1, 1, 1};
  for (HighsInt i = 0; i < 3; i++) {
    lp.integrality_.push_back(HighsVarType::kContinuous);
    lp.integrality_.push_back(HighsVarType::kInteger);
  }
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 22};
  lp.row_upper_ = {0, 0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 2, 4};
  lp.a_matrix_.value_ = {1, -1e7, 1, -1e7, 1, -1e7, 1, 1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  // A user doesn't see the gain either
  double best_seen = -kHighsInf;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput*, void*) {
    best_seen = std::max(best_seen, out->objective_function_value);
  });
  REQUIRE(h.startCallback(kCallbackMipSolution) == HighsStatus::kOk);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 91) < 1e-6);
    REQUIRE(h.getInfo().mip_gap == 0);
    REQUIRE(std::fabs(best_seen + 91) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-merged-columns", "[highs_test_mip_solver]") {
  // min -5 (y + z) + v - w,  (y + z) / 64 + 5696.864898681641 x - v <= side
  // x = 12124.878021240234 w,  y and z in 0..53, w in 65536..65538, v = 65536
  // The optimum is -75. Presolve can't settle this, and the second solve merges
  // y and z. It gave up the proof from the model itself then, since that has
  // more columns, and ended without a result
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  // y, z, x, w, v
  lp.col_cost_ = {-5, -5, 0, -1, 1};
  lp.col_lower_ = {0, 0, 0, 65536, 65536};
  lp.col_upper_ = {53, 53, 1099511627776, 65538, 65536};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, 0};
  lp.row_upper_ = {4526819966976.242, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 2, 3};
  lp.a_matrix_.value_ = {0.015625, 0.015625, 5696.864898681641,
                         -1,       1,        -12124.878021240234};
  lp.has_rounded_numbers_ = true;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 75) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-violated-row", "[highs_test_mip_solver]") {
  // min -x,  45 x - 150 z <= 29.99997,  45 x + 2250 z <= 1710
  // x <= 3 integer,  0.7 <= z <= 4  and y >= 0 integer in no row
  // The optimum is -2. The LP has a solution with x within the tolerance of 3,
  // and x = 3 violates a row by 3e-5. That used to end the first solve with an
  // error. The second solve branched on y when it dropped the solution, so it
  // dropped it for one value of y after the other, and gave up. Now the first
  // solve goes on from that solution
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 0, 0};
  lp.col_lower_ = {0, 0, 0.7};
  lp.col_upper_ = {3, kHighsInf, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {29.99997, 1710};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 2, 0, 2};
  lp.a_matrix_.value_ = {45, -150, 45, 2250};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 10000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == -2);
  REQUIRE(h.getInfo().mip_gap == 0);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(h.getInfo().mip_node_count < 100);

  // min 14 p + 25 q - t,  p + q >= 1
  // 25 t - 90 z <= -13.0000125,  25 t + 900 z <= 680,  0.7 <= z <= 4
  // t = x + w - v <= 2  with x <= 2, w >= 0 and v >= 0 integer,  p, q binary
  // The optimum is 13, with t = 1. For each pair of w and v there is a t = 2
  // that violates a row by 1.25e-5. So the second solve could drop solutions
  // without end. A solution with t = 2 - 4.5e-7 is feasible within the
  // tolerance, so HiGHS may also end there
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {14, 25, -1, -1, 1, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0.7};
  lp.col_upper_ = {1, 1, 2, kHighsInf, kHighsInf, 4};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 1};
  lp.row_upper_ = {-13.0000125, 680, 2, kHighsInf};
  lp.a_matrix_.start_ = {0, 4, 8, 11, 13};
  lp.a_matrix_.index_ = {2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 0, 1};
  lp.a_matrix_.value_ = {25, 25, -25, -90, 25, 25, -25, 900, 1, 1, -1, 1, 1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().objective_function_value > 12);
  REQUIRE(h.getInfo().objective_function_value <= 13);

  // min x,  x - 1e6 z >= 0,  2000 x + 1000 z = 0.001  with z = 0,  x <= 2
  // integer and y >= 0 integer in no row
  // This is infeasible, but the LP has the solution x = 5e-7, which is integral
  // within the tolerance. With x = 0 the second row misses its side by 0.001,
  // which ends the first solve with an error. The second solve proves for each
  // value of x that there is no solution, but HiGHS returned the error, because
  // it had dropped one
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, kHighsInf, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {0, 0.001};
  lp.row_upper_ = {kHighsInf, 0.001};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 2, 0, 2};
  lp.a_matrix_.value_ = {1, -1e6, 2000, 1000};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-many-dropped-solutions", "[highs_test_mip_solver]") {
  // The second row is 7 times the first one, but for 1e-7 x1 + 5e-7 x4, so x1
  // is 637 or 632 in a feasible point. The optimum is -1642963.75. Rows of
  // size 1e8 allow other values of x1 within the tolerance, and the search
  // drops hundreds of solutions that are only integral within the tolerance.
  // It gave up after 100 of them. Now it finds the optimum, as HiGHS 1.16.1
  // does, and the second solve, without presolve, proves it
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {-3, 6, 5, 17, 15, -4, 18, 4};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {100, 1000, 10000, 1, 1, 1000000, 1000, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {14509240, 101564680.0000637, -kHighsInf, -kHighsInf,
                   72577311.785};
  lp.row_upper_ = {14509240, 101564680.0000637, 29018479.996888, 14513030.73,
                   kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 14, 21, 28, 34};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3,
                         4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 7};
  lp.a_matrix_.value_ = {
      1.625,  9,           27,     31,      34,  -8,     -8, 11.3750001, 63,
      189,    217.0000005, 238,    -56,     -56, 3.25,   18, 54,         62,
      68,     -16.000004,  -16,    1.619,   9,   26.992, 2,  34.009,     -8,
      -8.006, 8.125,       44.999, 134.994, 155, 170,    -40};
  for (int seed = 0; seed < 12; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // a point within the tolerance can be better than the optimum
    REQUIRE(h.getInfo().objective_function_value < -1642963.75 + 1e-3);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-solve-again-many-nodes", "[highs_test_mip_solver]") {
  // The first solve drops solutions that violate the MIP and ends with an error.
  // The second solve, without presolve, needs more than 1000 nodes. It gave up
  // there, so the model ended as unknown, although HiGHS had the optimum. That
  // is 307.061. If each row misses by the tolerance of 1e-6 then it is 224.727
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  lp.col_cost_ = {3, 3, 0, 3, 20, -2, 12};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {100, 1, 100, 1, 10, 1, 10};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {-250.6, -375.8999973, -kHighsInf};
  lp.row_upper_ = {-250.6, -375.8999973, -501.596};
  lp.a_matrix_.start_ = {0, 3, 6, 6, 9, 12, 15, 18};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {
      -5,   -7.5,        -10.007, -13.5, -20.2499993, -26.997,
      -3.1, -4.6500004,  -6.2,    16.5,  24.75,       33,
      -15,  -22.5000004, -30,     5,     7.5000004,   10.007};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value > 224.727);
  REQUIRE(h.getInfo().objective_function_value < 307.0607);

  // Here one solve after the other dropped more than 1000 solutions, and the
  // model ended with an error. The optimum is 78071.158, and the feasibility
  // tolerance allows better solutions
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {20, -6, 1, 1, 4, 8};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1000, 1, 10, 1, 1000, 10000};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {18544.05, 46360.13791, 37088.09986876};
  lp.row_upper_ = {18544.05, 46360.13791, 37088.09986876};
  lp.a_matrix_.start_ = {0, 3, 6, 9, 12, 15, 18};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-2.1,  -5.24999, -4.20000007, -25,          -62.5,
                         -50,   -18,      -44.99999,   -35.99999993, -0.5,
                         -1.25, 1,        -34,         -84.99998,    -68,
                         3.75,  9.375,    7.49999999};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value < 78071.158);

  // Here the second solve had no result after 10000 nodes either. It gave up
  // there, and the model ended as unknown. Now it ends after about 1000 nodes.
  // It returns 643 to 648 with a solution that misses rows by 1e-6 at most, and
  // its bound holds for all exact solutions, which are above 700
  lp.num_col_ = 10;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, -1, 1, 1, 1, 0, 0, 3, -1, 1};
  lp.col_lower_.assign(10, 0);
  lp.col_upper_ = {1000, 1, 1000, 1000, 1, 60, 60, 60, 60, kHighsInf};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  for (const HighsInt col : {0, 2, 3, 9})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-11662.024, -81634.168, -746369.536126, -58294.32,
                   11662023.998149};
  lp.row_upper_ = lp.row_lower_;
  lp.row_upper_[2] = kHighsInf;
  lp.a_matrix_.start_ = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 46};
  lp.a_matrix_.index_.clear();
  for (HighsInt col = 0; col != 9; ++col)
    for (HighsInt row = 0; row != 5; ++row) lp.a_matrix_.index_.push_back(row);
  lp.a_matrix_.index_.push_back(3);
  lp.a_matrix_.value_ = {
      -47.58,  -333.06,     -3045.12,     -237.9,      47579.999998,
      23.9,    167.3,       1529.6,       119.5,       -23900,
      -16,     -112,        -1024,        -80,         16000,
      7,       49,          448,          35,          -7000.000002,
      -42,     -293.999992, -2687.999996, -209.999993, 42000,
      -59.142, -413.994,    -3785.088,    -295.71,     59141.999993,
      59.142,  413.994,     3785.088,     295.71,      -59142,
      15.65,   109.55,      1001.6,       78.25,       -15650,
      -15.65,  -109.55,     -1001.600009, -78.25,      15650,
      1};
  REQUIRE(h.setOptionValue("mip_max_nodes", 11000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value > 640);
  REQUIRE(h.getInfo().objective_function_value < 717);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-many-dropped-solutions", "[highs_test_mip_solver]") {
  // min 11 a - 7 b + 10 c + 19 d,  10 a - 2.5 b + 12 d = -2191072
  // 69.99999991 a - 17.5 b + 84 d = -15337504.00001809
  // 0 <= a, d <= 1000,  0 <= b <= 1000000 integer,  c binary
  // The second row is 7 times the first one, but for errors that need a = 201.
  // The optimum is -6153016.17. The second solve finds it, and then drops more
  // than 10000 solutions that violate the second row. All columns have bounds,
  // so it ends. It gave up instead, and the model ended as unknown
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {11, -7, 10, 19};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1000, 1000000, 1, 1000};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {-2191072, -15337504.00001809};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 2, 4, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {10, 69.99999991, -2.5, -17.5, 12, 84};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value < -6153016.16);

  // The same with b + w - v in place of b, w and v integer from 0 to 1e9. Each
  // pair of w and v gives the search solutions to drop. They have bounds, but
  // it would take days to go through them, and it used to give up. The second
  // row can hold for a = 201 + 89 if both rows miss their sides by the
  // tolerance, which lowers the objective by up to 1512
  lp.num_col_ = 6;
  lp.col_cost_ = {11, -7, 10, 19, -7, 7};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1000, 1000000, 1, 1000, 1e9, 1e9};
  lp.integrality_.resize(6, HighsVarType::kInteger);
  lp.a_matrix_.start_ = {0, 2, 4, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {10, 69.99999991, -2.5,  -17.5, 12,
                         84, -2.5,        -17.5, 2.5,   17.5};
  REQUIRE(h.setOptionValue("mip_max_nodes", 50000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().objective_function_value < -6153016.16);
  REQUIRE(h.getInfo().objective_function_value > -6153016.17 - 1512);
  REQUIRE(h.getInfo().mip_node_count < 50000);

  // This model is infeasible because of a coefficient of 9.951e-4 in a row
  // whose side is -2665600001435003. The third column has no part in that and
  // no upper bound. The second solve dropped a solution for one of its values
  // after the other and found none, so it never ended. Now it has the exact
  // side and proves that there is none
  lp.num_col_ = 9;
  lp.num_row_ = 7;
  lp.col_cost_ = {1, -1, 0, 0, -5, 5, -2, 0, -2.9};
  lp.col_lower_ = {-1, 0, 0, 0, 0, -7e8, 0, 0, 0};
  lp.col_upper_ = {1, 1, kHighsInf, 1, 1, 7e8, 1, 7.8e8, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (const HighsInt col : {0, 5, 7})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-2665600001435003, -4, -5716143, -2, 0, -401996400006.2,
                   -804073803954.47};
  lp.row_upper_ = {-2665600001435003, -3, -5716143, 1, 0, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 5, 6, 11, 14, 16, 18, 20, 24};
  lp.a_matrix_.index_ = {0, 5, 6, 0, 1, 6, 2, 3, 4, 5, 6, 2,
                         3, 4, 0, 6, 1, 3, 5, 6, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {1435000,  5,        10,         -3, 1,        1,
                         11432286, 5,        -1,         18, 36,       -1,
                         8,        -2,       3808000,    -2, 7,        -2,
                         -515.38,  -1030.76, -0.0009951, -3, -5716143, 1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_node_count < 50000);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-scaled-lp", "[highs_test_mip_solver]") {
  // min 2 x - 2 y + 5 z,  0.001 y + 499.99999995 z = 105126955287.61839445
  // 63 z = 13245996393,  -1e7 <= x <= 1e7,  210253911 <= z <= 210253913  and
  // y free, all integer
  // This is infeasible: z = 210253911 gives y = -201868.91. The LP of the
  // second solve takes y = -201869, which misses the first row by 9e-5, more
  // than the tolerance once its scaling is taken back. The search then went
  // through the values of x, which is in no row, until it gave up
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {2, -2, 5};
  lp.col_lower_ = {-1e7, -kHighsInf, 210253911};
  lp.col_upper_ = {1e7, kHighsInf, 210253913};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-105126955287.61839445, 13245996393};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 0, 1, 3};
  lp.a_matrix_.index_ = {0, 0, 1};
  lp.a_matrix_.value_ = {-0.001, -499.99999995, 63};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-undecided-repair", "[highs_test_mip_solver]") {
  // min -2 x,  0.4 x + 803000 y = 750804999.6,  890000 y >= 832150000.000005
  // -1 <= x <= 1 integer,  y >= 0
  // This is infeasible: x = -1 gives y = 935, which misses the last row by 5e-6.
  // The first solve drops that solution and ends with an error, and the second
  // one shows that there is no other. The LP that repairs the solution ends as
  // unknown, so HiGHS returned the error
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-2, 0};
  lp.col_lower_ = {-1, 0};
  lp.col_upper_ = {1, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {750804999.6, 832150000.000005};
  lp.row_upper_ = {750804999.6, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {0, 0, 1};
  lp.a_matrix_.value_ = {0.4, 803000, 890000};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

namespace {
// min -2 y,  x_1 = y,  x_k = step x_(k-1)  for k = 2, ..., num_x - 1  and
// x_num_x = last x_(num_x-1)  with y binary
HighsLp chainOfEquations(const HighsInt num_x, const double step,
                         const double last) {
  HighsLp lp;
  lp.num_col_ = num_x + 1;
  lp.num_row_ = num_x;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_cost_[0] = -2;
  lp.col_lower_.assign(lp.num_col_, -kHighsInf);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.col_lower_[0] = 0;
  lp.col_upper_[0] = 1;
  lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_.assign(num_x, 0);
  lp.row_upper_.assign(num_x, 0);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt k = 0; k != num_x; ++k) {
    const double coefficient = k == 0 ? 1 : k + 1 == num_x ? last : step;
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {k, k + 1});
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {-coefficient, 1});
    lp.a_matrix_.start_.push_back(2 * (k + 1));
  }
  return lp;
}
}  // namespace

TEST_CASE("mip-values-near-largest-double", "[highs_test_mip_solver]") {
  // With y = 1 the last column is 1.34e300. That is a solution, but products
  // with such a value can be undefined in extended precision, and then HiGHS
  // ended as optimal with an undefined objective. With a last column of 1e310
  // y = 1 is a solution that no double holds. So its leaf stays without a proof,
  // and y = 0 must not end as optimal
  for (const double last : {1.34e10, 1e20 / 1e10}) {
    const HighsInt num_x = last == 1.34e10 ? 31 : 32;
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.passModel(chainOfEquations(num_x, 1e10, last)) ==
              HighsStatus::kOk);
      if (num_x == 31) {
        // The solution misses a row by 1e284, a rounding error. Nothing tells
        // what it gains from that, so y = 0 can replace it, without a proof
        if (h.run() == HighsStatus::kOk) {
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          REQUIRE(h.getInfo().objective_function_value == -2);
        } else {
          REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
          REQUIRE(h.getInfo().objective_function_value == 0);
        }
        REQUIRE(h.getInfo().mip_dual_bound == -2);
      } else {
        REQUIRE(h.run() == HighsStatus::kWarning);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
        REQUIRE(h.getInfo().objective_function_value == 0);
        REQUIRE(h.getInfo().mip_dual_bound == -2);
      }
      for (const double value : h.getSolution().col_value)
        REQUIRE(std::isfinite(value));
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("mip-propagated-bound-undefined", "[highs_test_mip_solver]") {
  // With an infinite bound above 1e20 the columns keep bounds up to 2e299, and
  // the products with them pass the largest double. Propagation then set an
  // undefined bound, so that the LP solver refused the LP. HiGHS ended as
  // infeasible with one thread, and crashed with more. All columns can be zero
  HighsLp lp = chainOfEquations(23, -9e14, -9e14);
  double size = 1;
  for (HighsInt i = 1; i != 22; ++i) {
    lp.col_lower_[i] = i % 2 == 1 ? -size : -2 * size;
    lp.col_upper_[i] = i % 2 == 1 ? 2 * size : size;
    size *= 9e14;
  }
  for (const HighsInt threads : {1, 2}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.resetThreadScheduler(true);
    h.setOptionValue("threads", threads);
    REQUIRE(h.setOptionValue("infinite_bound", kHighsInf) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-presolved-value-too-large", "[highs_test_mip_solver]") {
  // Substitutions lead to coefficients of 1e19 or more in the presolved model.
  // The LP solver refuses them. HiGHS went on with an LP that has no rows and
  // no solution, and crashed. The model is feasible: x_7 = -1.6e-5, x_8 = 1e10
  // x_7 and so on along the chain to x_11 = -1.1e35, and all other columns are
  // zero
  HighsLp lp;
  lp.num_col_ = 12;
  lp.num_row_ = 12;
  lp.col_cost_.assign(12, 0);
  lp.col_lower_.assign(12, -kHighsInf);
  lp.col_lower_[0] = 0;
  lp.col_lower_[1] = lp.col_lower_[2] = lp.col_lower_[8] = -1e19;
  lp.col_upper_.assign(12, kHighsInf);
  lp.col_upper_[0] = 1;
  lp.row_lower_ = {
      -5882352941180000, 0,         -kHighsInf, 0, 0, 0, 0, 0, 0, 0,
      0.030517578125,    -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.030517578125, 0};
  lp.integrality_.assign(12, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 10, 12, 14, 15, 17, 20, 22, 24, 25};
  lp.a_matrix_.index_ = {10, 11, 0, 1,  11, 1, 2,  2, 3, 11, 3, 4, 4,
                         5,  5,  6, 10, 6,  7, 11, 7, 8, 8,  9, 9};
  lp.a_matrix_.value_ = {1000,  1,       1.7,     -1e10, 2.5,     1, -1e10,
                         1,     -1.1e10, -1e10,   1,     -1.1e10, 1, -1e10,
                         1,     -1e10,   -1875,   1,     -1e10,   1, 1.7,
                         -1e10, 1,       -1.1e10, 1};
  for (const HighsInt threads : {1, 2}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.resetThreadScheduler(true);
    h.setOptionValue("threads", threads);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-objective-beyond-largest-double", "[highs_test_mip_solver]") {
  // With y = 1 the last column is 1e300 and its cost is -1e9, so the objective
  // is -1e309. HiGHS ended as optimal with an objective of minus infinity
  HighsLp lp = chainOfEquations(31, 1e10, 1e10);
  lp.col_cost_.back() = -1e9;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    for (const bool start : {false, true}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      if (start) {
        HighsSolution solution;
        solution.col_value = {1, 1};
        while (solution.col_value.size() != 32)
          solution.col_value.push_back(1e10 * solution.col_value.back());
        h.setSolution(solution);
      }
      h.run();
      REQUIRE(h.getModelStatus() != HighsModelStatus::kOptimal);
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("mip-infeasible-lp-with-side-in-doubt", "[highs_test_mip_solver]") {
  // min 0,  -0.9 a + 2 b - 20 c - 2.25 d = -10199145.65
  // 2 b - 20 c - 2.25 d = -10198852.25
  // -1.34991 a + 3.00005 b - 29.99996 c - 3.375 d = -15298698.04805
  // a = 326, b = 1, c = 509939, d = 33 is feasible, and b, c and d are integer.
  // Presolve leaves a row whose side has the rounding error of the old ones,
  // and whose coefficients are small. Simplex found the root LP infeasible,
  // because one column had to miss its bound by more than the tolerance, and
  // HiGHS returned that. Its ray proves nothing if a side can have that error,
  // so there is no need for a second solve
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_.assign(4, 0);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1000, 1, 1e6, 100};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {-10199145.65, -10198852.25, -15298698.04805};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 7, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-0.9,  2,        -20,     -2.25,     2,     -20,
                         -2.25, -1.34991, 3.00005, -29.99996, -3.375};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("mip-infeasible-root-lp-is-solved-once", "[highs_test_mip_solver]") {
  // A network with a binary column for each arc. The arcs from the first half of
  // the nodes to the second have room for one unit less than has to cross, so
  // the root LP is infeasible. Presolve of the LP leaves no dual ray, and HiGHS
  // solved the LP again from scratch to get one: 52 iterations instead of 18
  const HighsInt num_node = 8;
  HighsLp lp;
  lp.num_row_ = num_node;
  lp.row_lower_.assign(num_node, 0);
  lp.a_matrix_.start_ = {0};
  auto addCol = [&](const double cost, const double upper,
                    const HighsVarType type) {
    ++lp.num_col_;
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(type);
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  for (HighsInt i = 0; i != num_node; ++i)
    for (HighsInt j = 0; j != num_node; ++j) {
      if (i == j) continue;
      const bool from_first = i < num_node / 2;
      const bool to_first = j < num_node / 2;
      const double flow = !from_first && to_first ? 0 : 1 + (3 * i + 5 * j) % 9;
      const double room =
          from_first && !to_first ? flow : flow + 5 + (7 * i + 2 * j) % 11;
      lp.row_lower_[i] += flow;
      lp.row_lower_[j] -= flow;
      const HighsInt link = lp.num_row_++;
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {i, j, link});
      lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {1, -1, 1});
      addCol(1 + (i + 2 * j) % 5, kHighsInf, HighsVarType::kContinuous);
      lp.a_matrix_.index_.push_back(link);
      lp.a_matrix_.value_.push_back(-room);
      addCol(5 + (4 * i + j) % 7, 1, HighsVarType::kInteger);
    }
  lp.row_upper_ = lp.row_lower_;
  lp.row_lower_.resize(lp.num_row_, -kHighsInf);
  lp.row_upper_.resize(lp.num_row_, 0);
  auto check = [&](const HighsModelStatus status) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == status);
    const HighsInt num_iteration = h.getInfo().simplex_iteration_count;
    h.resetThreadScheduler(true);
    return num_iteration;
  };
  check(HighsModelStatus::kOptimal);
  for (std::vector<double>* side : {&lp.row_lower_, &lp.row_upper_}) {
    ++(*side)[0];
    --(*side)[num_node - 1];
  }
  REQUIRE(check(HighsModelStatus::kInfeasible) < 30);
}

TEST_CASE("infeasible-with-rows-but-no-columns-after-presolve",
          "[highs_test_mip_solver]") {
  // An infeasible model. Presolve can stop at its reduction limit when no
  // column is left, but some rows are, and these say that it is infeasible.
  // The row-wise matrix is then that of an earlier model with more rows. Only a
  // build with a sanitizer shows whether HiGHS reads past the rows that are left
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 4;
  lp.col_cost_.assign(8, 0);
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 9, 1, 1, 1, 9, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {-5, -18, -16, -kHighsInf};
  lp.row_upper_ = {-5, kHighsInf, -16, -39};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 12, 16};
  lp.a_matrix_.index_ = {0, 6, 7, 2, 4, 5, 7, 1, 3, 4, 5, 7, 1, 2, 3, 7};
  lp.a_matrix_.value_ = {-5, 4, -6, -9, 4,  -4, -3, -8,
                         7,  8, 8,  7,  -4, -9, 4,  -4};
  for (HighsInt limit = 0; limit != 20; ++limit) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve_reduction_limit", limit) ==
            HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("restart-with-lp-that-highs-refuses", "[highs_test_mip_solver]") {
  // min x + y,  7 x - 4e-9 y >= 490000000003,  x - y <= 69999999999.5
  // x <= 1e12 integer, y <= 1e6. The optimum is 70000000002.5. HiGHS refuses
  // the LP that a restart takes its model from, so this has no rows, and
  // presolve wrote the sizes of the old ones past its end. This checks only
  // that HiGHS returns
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1e12, 1e6};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {490000000003, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 69999999999.5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {7, -4e-9, 1, -1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("bound-of-lp-with-unknown-status", "[highs_test_mip_solver]") {
  // min -6 b + 9 c + 6 e + 20 f - g
  // -4.375 a - 10 b - 2.5 c - 8.5 d + 10 e - 4.375 f - 0.875 g = -7535706.125
  // -13.1256 a - 30.0007 b - 7.5 c + 30 e - 13.1242 f - 2.625 g
  //                                                    = -22607646.8373
  // and two rows that are nearly multiples of the first one as well
  // The optimum is -4518824 with a = 1007, b = 754083, e = 961 and g = 92. At a
  // basis that is nearly singular, simplex ends with status Unknown and a
  // point that misses the rows. HiGHS took its objective as the bound of the
  // node, which cut off the optimum, and ended at -4518301
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, -6, 9, 0, 6, 20, -1};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {10000, 1e6, 1, 1, 1000, 1000, 100};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-7535706.125, -22607646.8373, -kHighsInf,
                   -75357061.29526179};
  lp.row_upper_ = {-7535706.125, -22607646.8373, -52749935.609, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 13, 19, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 4, 5, 6,
                         0, 1, 2, 4, 5, 6, 0, 1, 2, 4, 5, 6};
  lp.a_matrix_.value_ = {-4.375,       -10,          -2.5,
                         -8.5,         10,           -4.375,
                         -0.875,       -13.1256,     -30.0007,
                         -7.5,         30,           -13.1242,
                         -2.625,       -30.625,      -70,
                         -17.5,        70.008,       -30.626,
                         -6.13,        -43.75000002, -100.00000006,
                         -25.00000007, 100.00000003, -43.75,
                         -8.74999991};
  // The tolerance is relative, since integers may be off by 1e-6
  const double optimum = -4518824;
  checkOptimumOfPresolve(lp, optimum, false, 1e-9 * std::fabs(optimum));
}

TEST_CASE("mip-warns-of-better-dropped-solution", "[highs_test_mip_solver]") {
  // min 1.005 x + 1.002 y + 400000 z,  x + y + 100000 z >= 1.05
  // x and y binary,  z <= 1.  The optimum is 1.202, with y = 1 and z = 5e-7
  // The search scales the row, and finds z = 0 as well, which misses the row by
  // 0.05. That is better by 0.2, so the user has to know that it was dropped
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1.005, 1.002, 400000};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1.05};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 100000};
  Highs h;
  h.setOptionValue("log_to_console", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_small_tree", false) == HighsStatus::kOk);
  HighsInt num_warning = 0;
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) {
    if (message.find("dropped a better solution") != std::string::npos)
      ++num_warning;
  });
  REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
  auto solve = [&](const double optimum) {
    num_warning = 0;
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
    REQUIRE(h.getInfo().mip_gap == 0);
  };
  solve(1.202);
  REQUIRE(num_warning == 1);

  // z = 0 fits here, so nothing is dropped
  lp.row_lower_ = {1};
  solve(1.002);
  REQUIRE(num_warning == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-bound-in-doubt-of-root-lp", "[highs_test_mip_solver]") {
  // Four rows that are nearly multiples of each other. The root LP of the
  // reduced model is integral, and its optimum violates the model, so it is
  // dropped. A worse solution is found and is optimal in the reduced model. The
  // second solve proves the optimum. When it gave up after 100 nodes, HiGHS
  // returned "Optimal" with a bound that was 2800 below the objective
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {-1, 15, 0, 18, 1, 0, 17};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {1000, 1000000, 1, 10, 1000, 10000, 10000};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  for (const HighsInt col : {0, 3, 4})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {78760485.7782, 39380242.12483113, 23632333.1749272,
                   157520968.41648692};
  lp.row_upper_ = {78760485.7782, 39380242.12483113, kHighsInf,
                   157520968.41648692};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 14, 21, 28};
  for (HighsInt row = 0; row != 4; ++row)
    for (HighsInt col = 0; col != 7; ++col) lp.a_matrix_.index_.push_back(col);
  lp.a_matrix_.value_ = {-35,    85,           54.9991,      21.875,
                         15,     31.2506,      -14.5,        -17.49999997,
                         42.5,   27.5,         10.9375,      7.5,
                         15.625, -7.25000006,  -10.5,        25.5,
                         16.5,   6.56249998,   4.49999992,   9.375,
                         -3,     -69.99999995, 169.99999991, 110.00000009,
                         43.75,  30,           62.49999993,  -29};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_gap == 0);
  REQUIRE(h.getInfo().mip_dual_bound ==
          Approx(h.getInfo().objective_function_value));
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-bound-of-repaired-solution", "[highs_test_mip_solver]") {
  // min 11 z,  440 a - 0.003 v = 3519.9721,  -6 v - w = -62.8
  // 9 w - 8 x = -396.2,  10 x + 1.966 y = 581.864,  6 y - 0.001 z = 23.9536
  // z <= 46.4. The rows fix all columns, with z = 46.4 and the objective 510.4.
  // But an error of 1e-6 in the first row grows on the way to z, so that z = 0
  // is feasible within the tolerance. Repairing the solution of the reduced
  // model leads there, and HiGHS returned the objective 0 with a bound of 510.4
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  // a, v, w, x, y, z
  lp.col_cost_ = {0, 0, 0, 0, 0, 11};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {100, 10, 10, 100, 10, 1000};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {3519.9721, -62.8, -396.2, 581.864, 23.9536, -kHighsInf};
  lp.row_upper_ = {3519.9721, -62.8, -396.2, 581.864, 23.9536, 185.6};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 11};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
  lp.a_matrix_.value_ = {440, -0.003, -6, -1, 9, -8, 10, 1.966, 6, -0.001, 4};
  for (const ObjSense sense : {ObjSense::kMinimize, ObjSense::kMaximize}) {
    const double sign = sense == ObjSense::kMinimize ? 1 : -1;
    lp.sense_ = sense;
    lp.col_cost_[5] = 11 * sign;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(sign * h.getInfo().mip_dual_bound <=
            sign * h.getInfo().objective_function_value + 1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-infeasible-by-equation-is-no-doubt",
          "[highs_test_mip_solver]") {
  // min a + b + c,  a + b + c = side,  a, b, c binary
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_.assign(3, 1);
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);

  // The side is 5e-5 from an integer. The tolerances of the row and of three
  // integers add up to 4e-6, so there is no solution. HiGHS used to solve this
  // again without presolve, because presolve at 1e-4 finds nothing
  lp.row_lower_ = {1.00005};
  lp.row_upper_ = {1.00005};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 0);

  // At 1.000003, a = 1.000001 and b = c = 1e-6 is a solution within the
  // tolerances, so the equation proves nothing
  REQUIRE(h.changeRowBounds(0, 1.000003, 1.000003) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
}

TEST_CASE("mip-solve-again-if-infeasible-in-doubt", "[highs_test_mip_solver]") {
  // min x + s,  a + 1000 x >= 1000,  y + x + 3e-4 z = 31
  // y + x - 9e-4 z = 31.000000005
  // a = 0 and y <= 30 integer,  x <= 2,  z <= 5,  s binary
  // With x = 1, y = 30 and z = 0 the last row misses by 5e-9, so the optimum is
  // 1 within the tolerance. Presolve subtracts the two equations, which gives
  // z = -4.2e-6. That misses the bound by more than the tolerance, and HiGHS
  // used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  // y, a, z, x, s
  lp.col_cost_ = {0, 0, 0, 1, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {30, 0, 5, 2, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {1000, 31, 31.000000005};
  lp.row_upper_ = {kHighsInf, 31, 31.000000005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {1, 3, 0, 2, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {1, 1000, 1, 3e-4, 1, 1, -9e-4, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // Several workers explore more nodes before the solve gives up
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getOptions().presolve == kHighsChooseString);

  // The same happens with a smaller tolerance if the last row misses by 5e-10
  REQUIRE(h.setOptionValue("mip_feasibility_tolerance", 1e-9) ==
          HighsStatus::kOk);
  REQUIRE(h.changeRowBounds(2, 31.0000000005, 31.0000000005) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.setOptionValue("mip_feasibility_tolerance", 1e-6) ==
          HighsStatus::kOk);
  REQUIRE(h.changeRowBounds(2, 31.000000005, 31.000000005) == HighsStatus::kOk);

  // If a limit stops the second solve, then the model status is that of the
  // limit. HiGHS used to return the first result, infeasible
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);

  // The second solve starts from a feasible start solution. The first one takes
  // it as optimal, because presolve finds no other
  HighsSolution start;
  start.col_value = {30, 0, 0, 1, 1};
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value == 2);
  REQUIRE(h.getInfo().mip_dual_bound <= 1);
  REQUIRE(h.setOptionValue("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);

  // The start has 5e-7 for a semi-continuous column t in [1, 2], and the row
  // 1000 t + w = 5e-4 holds. For the MIP solver, t is 1 and the row is
  // violated. If the second solve finds nothing, then there is no solution to
  // return
  HighsLp semi = lp;
  semi.num_col_ += 2;
  semi.num_row_ += 1;
  semi.col_cost_.insert(semi.col_cost_.end(), {0, 0});
  semi.col_lower_.insert(semi.col_lower_.end(), {1, 0});
  semi.col_upper_.insert(semi.col_upper_.end(), {2, 5e-4});
  semi.integrality_.push_back(HighsVarType::kSemiContinuous);
  semi.integrality_.push_back(HighsVarType::kContinuous);
  semi.row_lower_.push_back(5e-4);
  semi.row_upper_.push_back(5e-4);
  semi.a_matrix_.start_.push_back(10);
  semi.a_matrix_.index_.insert(semi.a_matrix_.index_.end(), {5, 6});
  semi.a_matrix_.value_.insert(semi.a_matrix_.value_.end(), {1000, 1});
  HighsSolution semi_start = start;
  semi_start.col_value.insert(semi_start.col_value.end(), {5e-7, 0});
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(semi) == HighsStatus::kOk);
  REQUIRE(h.setSolution(semi_start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value == kHighsInf);
  REQUIRE(h.setOptionValue("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);

  // With 0.1 u + 0.1 v - w in the objective, 3 u + 5 v - 7 w >= 0,
  // -2 u + 9 v - 4 w >= -1 and 6 u - v - 3 w >= -2, the MIP is unbounded, since
  // u, v and w can grow together. Without a solution, HiGHS says that it is
  // infeasible or unbounded. That is a result
  HighsLp ray = lp;
  ray.num_col_ += 3;
  ray.num_row_ += 3;
  ray.col_cost_.insert(ray.col_cost_.end(), {0.1, 0.1, -1});
  ray.col_lower_.insert(ray.col_lower_.end(), 3, 0);
  ray.col_upper_.insert(ray.col_upper_.end(), 3, kHighsInf);
  ray.integrality_.insert(ray.integrality_.end(), 3, HighsVarType::kContinuous);
  ray.row_lower_.insert(ray.row_lower_.end(), {0, -1, -2});
  ray.row_upper_.insert(ray.row_upper_.end(), 3, kHighsInf);
  ray.a_matrix_.start_.insert(ray.a_matrix_.start_.end(), {11, 14, 17});
  ray.a_matrix_.index_.insert(ray.a_matrix_.index_.end(),
                              {5, 6, 7, 5, 6, 7, 5, 6, 7});
  ray.a_matrix_.value_.insert(ray.a_matrix_.value_.end(),
                              {3, 5, -7, -2, 9, -4, 6, -1, -3});
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(ray) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", true);

  // With x <= 0.99 the MIP is infeasible with a larger tolerance as well
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.changeColBounds(3, 0, 0.99) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 0);

  // z >= 100 and 100 z <= 9999.99999, with 10 binary columns in no row. That
  // misses by less than the tolerance of the check. Only presolve finds that
  // the row is violated for any value of the binary columns. The second solve
  // proves it in the root node
  HighsLp free;
  free.num_col_ = 11;
  free.num_row_ = 1;
  for (HighsInt col = 0; col < free.num_col_; ++col)
    free.col_cost_.push_back(col + 1);
  free.col_lower_.assign(11, 0);
  free.col_lower_[10] = 100;
  free.col_upper_.assign(11, 1);
  free.col_upper_[10] = kHighsInf;
  free.integrality_.assign(11, HighsVarType::kInteger);
  free.integrality_[10] = HighsVarType::kContinuous;
  free.row_lower_ = {-kHighsInf};
  free.row_upper_ = {9999.99999};
  free.a_matrix_.format_ = MatrixFormat::kRowwise;
  free.a_matrix_.start_ = {0, 1};
  free.a_matrix_.index_ = {10};
  free.a_matrix_.value_ = {100};
  REQUIRE(h.passModel(free) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_node_count < 200);

  // min w,  5 b + 2 c + 8 w <= 55,  4 a + 5 b - 5 c - 9 w = -42,
  // 5 a - 8 w <= -32,  a <= 10, b <= 2, c <= 1 and w <= 8 integer
  // The MIP solver finds w = 6, which is optimal, and restarts. Presolve then
  // finds that there is no better solution, and that is not in doubt
  lp.num_col_ = 4;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {10, 2, 1, 8};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -42, -kHighsInf};
  lp.row_upper_ = {55, -42, -32};
  lp.a_matrix_.start_ = {0, 3, 7, 9};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2, 3, 0, 3};
  lp.a_matrix_.value_ = {5, 2, 8, 4, 5, -5, -9, 5, -8};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 6);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-infeasible-by-propagation", "[highs_test_mip_solver]") {
  // min j,  x + y <= 9.99995,  x >= 5,  y >= 5,  j binary in no row
  // The row misses by 5e-5. Presolve finds that with a tolerance of 1e-6, but
  // not with 1e-4, so HiGHS used to solve the MIP again without presolve. The
  // bounds of x and y prove that it is infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {5, 5, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {9.99995};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  auto solve = [&](const HighsLp& model, const HighsInt solved_again) {
    REQUIRE(h.passModel(model) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    REQUIRE(h.getInfo().mip_solved_again == solved_again);
  };
  SECTION("bounds of the columns") { solve(lp, 0); }
  SECTION("bound that follows from other rows") {
    // Now x >= 5 follows from  x - 5 i >= 0  and  -3 i <= -1  with i integer
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = {0, 0, 1, 0};
    lp.col_lower_ = {0, 5, 0, 0};
    lp.col_upper_.push_back(9);
    lp.integrality_.push_back(HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 0, -kHighsInf};
    lp.row_upper_ = {9.99995, kHighsInf, -1};
    lp.a_matrix_.start_ = {0, 2, 4, 5};
    lp.a_matrix_.index_ = {0, 1, 0, 3, 3};
    lp.a_matrix_.value_ = {1, 1, 1, -5, -3};
    solve(lp, 0);
  }
  // The other models are in doubt, as they have a point within the tolerance
  SECTION("miss of the row and of two bounds") {
    // The row misses by 1.5e-6, but x and y may also miss their bounds
    lp.row_upper_[0] = 9.9999985;
    solve(lp, 1);
  }
  SECTION("miss of a bound and of integrality") {
    // x + y <= 5.4,  x >= 5.0000015 integer,  y >= 0
    // x = 5.0000005 misses the bound by 1e-6 and an integer by 5e-7
    lp.col_lower_ = {5.0000015, 0, 0};
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_upper_[0] = 5.4;
    solve(lp, 1);
  }
  SECTION("bound that is much larger than the tolerance") {
    // 3 x >= 6e10 - 1  with x integer,  y <= 2e10,  x - y <= -1.5e-6
    // So x >= 2e10. The doubles next to 2e10 differ by 4e-6, and the miss of
    // 1e-6 that x and y may have must not be lost in rounding. The second solve
    // finds x = y = 2e10, as the row has room for rounding errors of its terms.
    // No solution meets the row without it, so there may be no proof
    lp.num_row_ = 2;
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_[1] = 2e10;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = {6e10 - 1, -kHighsInf};
    lp.row_upper_ = {kHighsInf, -1.5e-6};
    lp.a_matrix_.start_ = {0, 1, 3};
    lp.a_matrix_.index_ = {0, 0, 1};
    lp.a_matrix_.value_ = {3, 1, -1};
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE((h.getModelStatus() == HighsModelStatus::kOptimal ||
             h.getModelStatus() == HighsModelStatus::kUnknown));
    REQUIRE(h.getInfo().mip_solved_again == 1);
    REQUIRE(h.getInfo().objective_function_value == 0);
    REQUIRE(h.getInfo().mip_dual_bound <= 0);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-row-tiny-coefficient", "[highs_test_mip_solver]") {
  // min x,  100 x + 1e-8 y = 500000000.2
  // x <= 1e7,  19999999 <= y <= 20000001,  x, y integer
  // The only value of x is 5000000. Presolve used to take y as a multiple of
  // 100 x with the factor 0, since 1e-10 is that close to an integer. Then the
  // side had to be a multiple of 100, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 19999999};
  lp.col_upper_ = {1e7, 20000001};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {500000000.2};
  lp.row_upper_ = {500000000.2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {100, 1e-8};
  checkOptimumOfPresolve(lp, 5000000);
}

TEST_CASE("term-within-rounding-error", "[highs_test_mip_solver]") {
  // min x,  993000 x + 6e-12 y >= 993000.000000000078,  y = 13
  // x <= 1,  y <= 14,  and an integer column in no row
  // The optimum is 1. The doubles next to the side are 1.2e-10 apart, and it is
  // rounded to the value that the row has with y = 14. So presolve took x and y
  // as forced to their upper bounds, and the model ended as infeasible.
  // Propagation did the same without presolve
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 14, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {993000.000000000078, 13};
  lp.row_upper_ = {kHighsInf, 13};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {0, 1, 1};
  lp.a_matrix_.value_ = {993000, 6e-12, 1};
  checkOptimumOfPresolve(lp, 1);

  // min y,  x - 2^-35 y = -17 - 82 * 2^-35,  b + 2^-31 x >= 2 - 17 * 2^-31
  // -17 <= x <= 8,  y <= 99 with a row y <= 6050,  b <= 2 integer
  // The optimum is 82, as x >= -17. Presolve substitutes x, and that gives y
  // the coefficient 2^-66 in the second row. That row then seemed to force y to
  // its upper bound. The rounding error of the first side is worth 0.006 of y
  const double a = std::ldexp(1.0, -35);
  const double c = std::ldexp(1.0, -31);
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0};
  lp.col_lower_ = {-17, 0, 0};
  lp.col_upper_ = {8, 99, 2};
  lp.row_lower_ = {-17 - 82 * a, -kHighsInf, 2 - 17 * c};
  lp.row_upper_ = {-17 - 82 * a, 6050, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 1, 0, 2};
  lp.a_matrix_.value_ = {1, -a, 1, c, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value <= 82 + 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("dropped-term-of-equation", "[highs_test_mip_solver]") {
  // min w,  1.00000000000005 y + z - 2e-12 w = 0,  y + z = 0
  // y <= 1e6 and 20000 <= w <= 1e6 integer,  z free
  // The optimum is 20000 with y = 800000 and z = -800000. Presolve substitutes
  // z and drops the 5e-14 y that is left, since 5e-14 can be a rounding error.
  // The row then said that w is 0, so presolve found the model infeasible, and
  // HiGHS had to solve it again without presolve
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  // y, z, w
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {0, -kHighsInf, 20000};
  lp.col_upper_ = {1e6, kHighsInf, 1e6};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {0, 0};
  lp.row_upper_ = {0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1};
  lp.a_matrix_.value_ = {1.00000000000005, 1, -2e-12, 1, 1};
  checkOptimumOfPresolve(lp, 20000);
}

TEST_CASE("integral-scale-rounds-to-zero", "[highs_test_mip_solver]") {
  // min x - y + 2 z - u
  // x + 1.0000000000015 y + 0.5 z + w = 5,  y + w = 0,  x - z + u >= -4
  // x <= 9,  y <= 1e8,  u <= 5,  all integer,  -3 <= z <= 20,  w free
  // The optimum is -100000003.0006, with y = 1e8. Presolve substitutes w, and
  // y keeps the coefficient 1.5e-12 in the first row. A scale that rounded it
  // to zero made z a multiple of 2, and only y = 0 was left. HiGHS returned -3
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, -1, 2, 0, -1};
  lp.col_lower_ = {0, 0, -3, -kHighsInf, 0};
  lp.col_upper_ = {9, 1e8, 20, kHighsInf, 5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {5, 0, -4};
  lp.row_upper_ = {5, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 3, 0, 2, 4};
  lp.a_matrix_.value_ = {1, 1.0000000000015, 0.5, 1, 1, 1, 1, -1, 1};
  // z costs 2 and has the coefficient 0.5, so both equations have a dual of
  // size 4. A point that misses each of them by the feasibility tolerance can
  // be better than the optimum by 8e-6
  checkOptimumOfPresolve(lp, -100000003.0006, false, 8e-6);

  // min x,  x + 0.999999999999 y + 1.0000000000003 w + z + v = 3
  // y + z = 3,  w + v = 0,  -x + 6 y <= 13
  // x <= 9,  y, w <= 1e6,  all integer,  z, v free
  // The optimum is 0. Presolve substitutes z and v, and y and w keep
  // coefficients of 1e-12 and 3e-13. As the scale rounded both to zero, HiGHS
  // took the residue of the side modulo 0, and crashed
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {9, 1e6, 1e6, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {3, 3, 0, -kHighsInf};
  lp.row_upper_ = {3, 3, 0, 13};
  lp.a_matrix_.start_ = {0, 5, 7, 9, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 1, 3, 2, 4, 0, 1};
  lp.a_matrix_.value_ = {
      1, 0.999999999999, 1.0000000000003, 1, 1, 1, 1, 1, 1, -1, 6};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("integral-scale-magnifies-side-error", "[highs_test_mip_solver]") {
  // min b,  29 a - 200 y = -8411,  40 x + 0.9 z >= 13
  // 600 b + 8e-11 x - 4000 y = -168799.999999999992
  // -2 <= a <= 1 and b <= 2 integer,  -15 <= x <= 0.10001,  y <= 43,  z <= 10
  // The optimum is 0 with a = 1, x = 0.1, y = 42.2 and z = 10. Presolve
  // substitutes y, and the last row becomes 600 b - 580 a + 8e-11 x = -580.
  // That made x a multiple of 2.5e11, although no value of x changes the row by
  // more than 2e-9. So x was fixed at 0, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  // a, b, x, y, z
  lp.col_cost_ = {0, 1, 0, 0, 0};
  lp.col_lower_ = {-2, 0, -15, 0, 0};
  lp.col_upper_ = {1, 2, 0.10001, 43, 10};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-8411, 13, -168799.999999999992};
  lp.row_upper_ = {-8411, kHighsInf, -168799.999999999992};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7};
  lp.a_matrix_.index_ = {0, 3, 2, 4, 1, 2, 3};
  lp.a_matrix_.value_ = {29, -200, 40, 0.9, 600, 8e-11, -4000};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("integral-row-large-side", "[highs_test_mip_solver]") {
  // min x + z,  600000 x - 1100000 y + 7 z = 300000000007
  // x, y <= 1e6,  z <= 9,  all integer
  // The optimum is 500001. Presolve substitutes z = 1e5 w + 1. It computed the
  // 1 from a product that no double can hold, and got another value. So the
  // solution of the reduced model violated the row
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1e6, 1e6, 9};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {300000000007};
  lp.row_upper_ = {300000000007};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {600000, -1100000, 7};
  checkOptimumOfPresolve(lp, 500001);

  // min x,  x - 2e7 y + 3e7 z = 0,  5 <= x <= 3e7,  y, z <= 10,  all integer
  // The optimum is 1e7. Presolve substitutes x = 1e7 w, and 5e-7 <= w was
  // rounded to 0 <= w. Without presolve, y = 2.5e-7 passes as an integer
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {5, 0, 0};
  lp.col_upper_ = {3e7, 10, 10};
  lp.row_lower_ = {0};
  lp.row_upper_ = {0};
  lp.a_matrix_.value_ = {1, -2e7, 3e7};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1e7) < 1e-6);
  REQUIRE(h.getInfo().mip_solved_again != 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-integral-side-error", "[highs_test_mip_solver]") {
  // min c,  5.6 a + 8e-7 b = 95111105.6185584,  6.4 b - 1.7 c = 148463.8
  // |a| <= 1e8,  b free,  |c| <= 1e6,  all integer
  // The optimum is 2, with a = 16984126 and b = 23198. The first row is a
  // multiple of 8e-7, but the double next to its side misses that multiple by
  // more than the tolerance after a division by 8e-7. So presolve found that
  // no integral b meets the row, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {-1e8, -kHighsInf, -1e6};
  lp.col_upper_ = {1e8, kHighsInf, 1e6};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {95111105.6185584, 148463.8};
  lp.row_upper_ = {95111105.6185584, 148463.8};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 1, 2};
  lp.a_matrix_.value_ = {5.6, 8e-7, 6.4, -1.7};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("reduced-side-of-decimal-row", "[highs_test_mip_solver]") {
  // min -2 a + 3 b + 9 c
  // 0.0069 a + 0.004 b + 0.0031 c + 90000 d = 358470000.0375
  // a <= 7,  b <= 3,  c <= 15,  d <= 4167,  all integer
  // The optimum is 61, with a = 1, b = 3, c = 6 and d = 3983. Presolve fixes d,
  // and the side 0.0375 that is left had the rounding error of the first one,
  // 2.4e-8. In the units of the coefficients, which are multiples of 1e-4, that
  // is 2.4e-4 from an integer. So the search found no solution
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_cost_ = {-2, 3, 9, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {7, 3, 15, 4167};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {358470000.0375};
  lp.row_upper_ = {358470000.0375};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {0.0069, 0.004, 0.0031, 90000};
  checkOptimumOfPresolve(lp, 61);
}

TEST_CASE("reduced-side-of-small-coefficient", "[highs_test_mip_solver]") {
  // min -y,  72 x + 4e-5 y <= -36150924671.99996,  y <= 3
  // -502096176 <= x <= -502095176,  all integer
  // The optimum is -1, with x at its lower bound. Presolve fixes x there. The
  // side 4e-5 that is left has the rounding error of the first one, 1.9e-6,
  // and that is 0.05 in the units of y. So its bound was rounded down to 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, -1};
  lp.col_lower_ = {-502096176, 0};
  lp.col_upper_ = {-502095176, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-36150924671.99996};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {72, 4e-5};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  checkOptimumOfPresolve(lp, -1);
}

TEST_CASE("side-error-of-singleton-row-near-one", "[highs_test_mip_solver]") {
  // max x,  -0.2 a = -191144,  41 a + 4e-9 x <= 39184521.954253476
  // 4.2 x + 4e-9 y = 2051966149.8000000348
  // |a| <= 1e6 and x integer,  -15 <= y <= 56
  // The optimum is 488563369 with a = 955720 and y = 8.7. The second row then
  // says 4e-9 x <= 1.954253476, and the rounding error of the side is worth
  // 0.93 of x. The bound was rounded down to 488563368, which left no solution
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  // a, x, y
  lp.col_cost_ = {0, 1, 0};
  lp.sense_ = ObjSense::kMaximize;
  lp.col_lower_ = {-1e6, 0, -15};
  lp.col_upper_ = {1e6, kHighsInf, 56};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-191144, -kHighsInf, 2051966149.8000000348};
  lp.row_upper_ = {-191144, 39184521.954253476, 2051966149.8000000348};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5};
  lp.a_matrix_.index_ = {0, 0, 1, 1, 2};
  lp.a_matrix_.value_ = {-0.2, 41, 4e-9, 4.2, 4e-9};
  checkOptimumOfPresolve(lp, 488563369);
}

TEST_CASE("mip-scale-row-of-large-terms", "[highs_test_mip_solver]") {
  // Presolve scaled a row so that its largest coefficient of a continuous
  // column became about one, whatever else the row has
  HighsLp lp;
  lp.num_row_ = 2;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // min x + y,  7 x - 4e-9 y >= 490000000003,  x - y <= 69999999999.5
  // The optimum has x = 70000000001 and y = 1.5. The scaled side was 1.3e20,
  // which counts as infinite, so the LP was refused
  lp.num_col_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1e12, 1e6};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {490000000003, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 69999999999.5};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {7, -4e-9, 1, -1};
  checkOptimumOfPresolve(lp, 70000000002.5);

  // min x + z,  7 x + z + 2 y >= 2016,  3e11 z + 1e-4 y = 0.0999
  // The optimum has x = 3, z = 0 and y = 999. The scaled coefficient of z was
  // 2.5e15, so the LP was refused, and HiGHS crashed without presolve
  lp.num_col_ = 3;
  lp.col_cost_ = {1, 1, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {10, 1, 1000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {2016, 0.0999};
  lp.row_upper_ = {kHighsInf, 0.0999};
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {7, 1, 2, 3e11, 1e-4};
  checkOptimumOfPresolve(lp, 3);
}

TEST_CASE("forcing-row-small-coefficient", "[highs_test_mip_solver]") {
  // min z,  -x + y + 1e-8 z = -999999998.99999,  -x + z = -999999000
  // x >= 1e9,  y <= 1,  z <= 1002
  // The optimum is 1000, with x = 1e9 and y = 1. The upper bounds of y and z
  // take the first row to 2e-8 above its side, where doubles are 1.2e-7 apart.
  // So presolve took the row to force z to 1002, and the model ended as
  // infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {1e9, 0, 0};
  lp.col_upper_ = {kHighsInf, 1, 1002};
  lp.row_lower_ = {-999999998.99999, -999999000};
  lp.row_upper_ = {-999999998.99999, -999999000};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {-1, 1, 1e-8, -1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  checkOptimumOfPresolve(lp, 1000);
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  checkOptimumOfPresolve(lp, 1000);
}

TEST_CASE("mip-scale-up-tiny-coefficient", "[highs_test_mip_solver]") {
  // min x,  0.09 x + 2e-12 y = 0.090000000002,  x binary,  y = 1
  // The optimum is 1. The row was scaled so that the coefficient of the only
  // continuous column is about 1. That multiplied the row by 2^39. The rounding
  // error of the side was then larger than the feasibility tolerance, and
  // without presolve the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 1};
  lp.col_upper_ = {1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {0.090000000002};
  lp.row_upper_ = {0.090000000002};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.09, 2e-12};
  checkOptimumOfPresolve(lp, 1);

  // min x + y,  4e-8 x + 2e-4 w + 5e-8 v = 0.00040008
  //             1e-7 y - 10 v = 84.080774,  z - v = 6
  // |x| <= 1e8, |y| <= 1e9, w <= 3 and z <= 3 integer,  v >= -4
  // Presolve substitutes v = 1e-8 y - 8.4080774. The first row then has the
  // term 5e-16 y, which is worth 12 units of x. The row was scaled up by no
  // more than 2^10, so the coefficient was dropped when the LP was loaded. The
  // LP then gave x >= -4987.5, and HiGHS ended at 440817747. The optimum has x
  // = -4993
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 0, 0, 0};
  lp.col_lower_ = {-1e8, -1e9, 0, 0, -4};
  lp.col_upper_ = {1e8, 1e9, 3, 3, kHighsInf};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {0.00040008, 84.080774, 6};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 3, 5, 7};
  lp.a_matrix_.index_ = {0, 2, 4, 1, 4, 3, 4};
  lp.a_matrix_.value_ = {4e-8, 2e-4, 5e-8, 1e-7, -10, 1, -1};
  checkOptimumOfPresolve(lp, 440802747);
}

TEST_CASE("mip-repair-lp-violated-after-unscaling", "[highs_test_mip_solver]") {
  // With the integer columns fixed, simplex solves the scaled LP that repairs
  // the point. A row is violated after unscaling, and no pivot is large enough
  // to repair it, so the status is unknown. The point was then dropped, and the
  // MIP was declared infeasible.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0, -1e-8, 2e-10, -4e-8, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 4, 3, 5, kHighsInf, kHighsInf, 5, 1};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  for (HighsInt iCol = 0; iCol < 4; iCol++)
    lp.integrality_[iCol] = HighsVarType::kInteger;
  lp.row_lower_ = {200070, -kHighsInf, 19078.9999507, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, -159691, kHighsInf, -112951.5, 500039.5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 8, 14, 19, 22};
  lp.a_matrix_.index_ = {1, 3, 6, 0, 1, 2, 3, 5, 1, 2, 3,
                         5, 6, 7, 0, 3, 4, 6, 7, 4, 6, 7};
  lp.a_matrix_.value_ = {8, 40000, 8,     9, 7000, -70000, -40,   9,
                         5, 9,     5,     7, 300,  7,      -9000, -20000,
                         2, 9,     -4000, 2, 8,    5e5};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-saved-solution-not-feasible", "[highs_test_mip_solver]") {
  // While HiGHS has no feasible solution, it saves one that violates the
  // tolerances. A restart whose presolve finds the MIP infeasible,
  // objective_target and an unbounded root LP took it for a feasible solution
  //
  // The MIP is infeasible: no values of the integer columns x0, ..., x4 and x7
  // leave room for the 8e-6 in rows 0 and 2. The user solution is feasible
  // within the tolerances, but x0 + x7 is 3 + 9e-7. Presolve removes x0, and
  // with x0 = 3 - x7 = 0 the solution violates row 0 by 7.2e-6
  //
  // The user solution is offered once. HiGHS solves the MIP again without
  // presolve as it dropped a solution, and then the user solution is feasible.
  // If it were offered again, kOptimal and kObjectiveTarget would be right
  const double inf = kHighsInf;
  const HighsVarType integer = HighsVarType::kInteger;
  const HighsVarType continuous = HighsVarType::kContinuous;
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {8, 5, 3, 7, 2, 2, 2, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {3, 2, 3, 2, 2, 9, 9, 3};
  lp.integrality_ = {integer, integer,    integer,    integer,
                     integer, continuous, continuous, integer};
  lp.row_lower_ = {5.000008, -inf, 31.000008, -inf, 3};
  lp.row_upper_ = {inf, 6, inf, 3, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 10, 16, 21, 23};
  lp.a_matrix_.index_ = {0, 1, 4, 5,        //
                         1, 2, 3, 4, 5, 7,  //
                         0, 1, 2, 3, 4, 6,  //
                         1, 3, 4, 6, 7,     //
                         0, 7};
  lp.a_matrix_.value_ = {7, 3, 3, 1,          //
                         2, 3, 2, 3, 1,  -3,  //
                         2, 1, 3, 9, 2,  1,   //
                         2, 1, 1, 1, -2,      //
                         1, 1};
  std::vector<double> user_solution = {9e-7, 9e-7,       2 - 9e-7,   2 + 9e-7,
                                       9e-7, 5 - 4.6e-6, 7 - 2.7e-6, 3};

  auto check = [&](const double objective_target,
                   const HighsModelStatus model_status) {
    for (HighsInt seed = 0; seed < 4; seed++) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("random_seed", seed);
      h.setOptionValue("objective_target", objective_target);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      std::vector<double> offer = user_solution;
      h.setCallback(
          [](int, const std::string&, const HighsCallbackOutput*,
             HighsCallbackInput* data_in, void* user_data) {
            std::vector<double>& offer =
                *static_cast<std::vector<double>*>(user_data);
            if (offer.empty()) return;
            data_in->user_has_solution = true;
            data_in->user_solution = offer;
            offer.clear();
          },
          &offer);
      h.startCallback(kCallbackMipUserSolution);
      h.run();
      REQUIRE(offer.empty());
      REQUIRE(h.getModelStatus() == model_status);
      if (model_status == HighsModelStatus::kUnboundedOrInfeasible) {
        // The MIP isn't solved again, so the user solution is still saved, and
        // it violates the tolerances
        REQUIRE(h.getSolution().value_valid);
        REQUIRE(h.getInfo().primal_solution_status ==
                kSolutionStatusInfeasible);
      }
    }
  };
  check(-inf, HighsModelStatus::kInfeasible);
  // The objective of the user solution is 44
  check(45, HighsModelStatus::kInfeasible);

  // Add columns z0, z1 and z2 that can grow together, which presolve misses. An
  // LP that is unbounded doesn't show that the MIP is feasible
  lp.num_col_ += 3;
  lp.num_row_ += 3;
  lp.col_cost_.insert(lp.col_cost_.end(), {-1, 0, 0});
  lp.col_lower_.resize(lp.num_col_, 0);
  lp.col_upper_.resize(lp.num_col_, inf);
  lp.integrality_.resize(lp.num_col_, continuous);
  lp.row_lower_.insert(lp.row_lower_.end(), {-2, -3, -4});
  lp.row_upper_.insert(lp.row_upper_.end(), {3, 2, 1});
  lp.a_matrix_.start_.insert(lp.a_matrix_.start_.end(), {26, 29, 32});
  lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(),
                             {8, 9, 10, 8, 9, 10, 8, 9, 10});
  lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(),
                             {1, 1, -2, 2, -1, -1, -1, 2, -1});
  user_solution.resize(lp.num_col_, 0);
  check(-inf, HighsModelStatus::kUnboundedOrInfeasible);

  Highs::resetThreadScheduler(true);
}

TEST_CASE("network-cut-small-demand", "[highs_test_mip_solver]") {
  // a fixed-charge network where three nodes demand 3e-7, less than the
  // feasibility tolerance. a point that leaves them unserved is accepted, and
  // the optimum is then 1467. a cut-set inequality that forces an arc open for
  // such a demand cuts that point off: HiGHS then returned 1962 with presolve
  // and 2080 without
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/network-cut-small-demand.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsChooseString, kHighsOffString}) {
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1467) < 1e-3);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("cmir-large-side", "[highs_test_mip_solver]") {
  // scaled for a cMIR cut, a side becomes 1.8e15, where doubles are 0.25 apart.
  // rounded to a double it reached the next integer, and the cut removed the
  // optimum of -998. HiGHS then returned 2
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/cmir-large-side.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    for (HighsInt seed = 0; seed != 3; ++seed) {
      h.setOptionValue("presolve", presolve);
      h.setOptionValue("random_seed", seed);
      h.clearSolver();
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value + 998) < 1e-6);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("MIP-best-first-strong-branching", "[highs_test_mip_solver]") {
  // The option only picks other branching columns, so the optimum stays, and
  // the deterministic search stays repeatable
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/dcmulti.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_best_first_strong_branching", true) ==
          HighsStatus::kOk);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (HighsInt threads : {1, 8}) {
    h.resetThreadScheduler(true);
    h.setOptionValue("threads", threads);
    int64_t nodes = -1;
    HighsInt iterations = -1;
    for (HighsInt repeat = 0; repeat < 2; ++repeat) {
      REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      const HighsInfo& info = h.getInfo();
      REQUIRE(std::fabs(info.objective_function_value - 188182) < 1e-3);
      if (repeat > 0) {
        REQUIRE(info.mip_node_count == nodes);
        REQUIRE(info.simplex_iteration_count == iterations);
      }
      nodes = info.mip_node_count;
      iterations = info.simplex_iteration_count;
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("MIP-warm-install", "[highs_test_mip_solver]") {
  // max x + y with x + y <= 2 as the model row; the cut x + y <= 1 lives in
  // the pools of the workers
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1.0, -1.0};
  lp.col_lower_ = {0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {2.0};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1.0, 1.0};
  lp.setMatrixDimensions();

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_warm_install", true) == HighsStatus::kOk);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double feastol = 1e-6;
  mipdata.feastol = feastol;
  mipdata.setupDomainPropagation();
  mipdata.rowintegral = {1};
  mipdata.getLp().loadModel();

  // Two workers, each with its own LP and cut pool, as in a parallel search
  const HighsInt age_limit = options.mip_pool_age_limit;
  for (HighsInt i = 1; i <= 2; i++) {
    mipdata.lps.emplace_back(mipdata.getLp());
    mipdata.domains.emplace_back(mipdata.getDomain());
    mipdata.cutpools.emplace_back(lp.num_col_, age_limit,
                                  options.mip_pool_soft_limit, i);
    mipdata.conflictpools.emplace_back(5 * age_limit,
                                       options.mip_pool_soft_limit);
    mipdata.domains.back().addCutpool(mipdata.cutpools.back());
    mipdata.domains.back().addConflictPool(mipdata.conflictpools.back());
    mipdata.pseudocosts.emplace_back(mipsolver);
    mipdata.workers.emplace_back(
        mipsolver, &mipdata.lps.back(), &mipdata.domains.back(),
        &mipdata.cutpools.back(), &mipdata.conflictpools.back(),
        &mipdata.pseudocosts.back());
    mipdata.lps.back().setMipWorker(mipdata.workers.back());
  }
  HighsLpRelaxation& worker_lp = mipdata.workers[0].getLpRelaxation();
  HighsCutPool& worker_pool = mipdata.workers[0].getCutPool();
  const std::vector<double> violating = {1.0, 1.0};
  const std::vector<double> satisfying = {0.0, 0.0};

  // The first worker finds the cut, from a conflict, and adds it to its LP
  HighsInt cut_index[] = {0, 1};
  double cut_value[] = {1.0, 1.0};
  const HighsInt cut =
      worker_pool.addCut(mipsolver, cut_index, cut_value, 2, 1.0, false, true,
                         true, /* isConflict = */ true);
  REQUIRE(cut >= 0);
  const uint64_t cut_id = worker_pool.getCutId(cut);
  auto separate = [&](HighsCutPool& pool, const std::vector<double>& point,
                      bool thread_safe) {
    HighsCutSet cutset;
    std::vector<HighsCutCandidate> candidates;
    const HighsDomain& domain = mipdata.workers[0].getGlobalDomain();
    // the worker chooses among the cuts that the shared pool offers
    if (thread_safe)
      pool.separate(point, domain, cutset, feastol, mipdata.cutpools,
                    candidates, &worker_lp);
    worker_pool.separate(point, domain, cutset, feastol, mipdata.cutpools,
                         candidates);
    if (cutset.numCuts() > 0) worker_lp.addCuts(cutset);
  };
  separate(worker_pool, violating, false);
  REQUIRE(worker_lp.numRows() == 2);

  const HighsBasisStatus basic = HighsBasisStatus::kBasic;
  const HighsBasisStatus lower = HighsBasisStatus::kLower;
  const HighsBasisStatus upper = HighsBasisStatus::kUpper;
  auto storedBasis = [&](const std::vector<HighsBasisStatus>& row_status) {
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.col_status = {basic, lower};
    basis.row_status = row_status;
    REQUIRE(worker_lp.getLpSolver().setBasis(basis) == HighsStatus::kOk);
    worker_lp.storeBasis();
    return worker_lp.getStoredBasis();
  };

  SECTION("a cut stays in the worker's pool while its LP holds it") {
    const auto parent = storedBasis({basic, upper});
    worker_lp.removeCuts();
    REQUIRE(worker_lp.numRows() == 1);

    mipdata.parallel_lock = true;
    REQUIRE(worker_lp.warmInstall(parent) ==
            HighsLpRelaxation::WarmStart::kFull);
    REQUIRE(worker_lp.numRows() == 2);
    // Points that satisfy the cut age it out of the pool, unless it is in an LP
    for (HighsInt i = 0; i <= age_limit; i++)
      separate(worker_pool, satisfying, false);
    REQUIRE(worker_pool.holdsCut(cut, cut_id));
  }

  SECTION("a cut and its global copy in one LP keep the parent basis") {
    worker_pool.syncCutPool(mipsolver, mipdata.getCutPool());
    REQUIRE(mipdata.getCutPool().cutIsConflict(0));
    separate(mipdata.getCutPool(), violating, true);
    REQUIRE(worker_lp.numRows() == 3);
    // The worker's cut is basic and its global copy is tight
    const auto parent = storedBasis({basic, basic, upper});

    mipdata.parallel_lock = true;
    HighsLpRelaxation& other_lp = mipdata.workers[1].getLpRelaxation();
    REQUIRE(other_lp.warmInstall(parent) ==
            HighsLpRelaxation::WarmStart::kFull);
    const HighsBasis& installed = other_lp.getLpSolver().getBasis();
    REQUIRE(installed.valid);
    REQUIRE(installed.col_status ==
            std::vector<HighsBasisStatus>{basic, lower});
    REQUIRE(installed.row_status ==
            std::vector<HighsBasisStatus>{basic, upper});
  }

  SECTION("an open node keeps its cut when the pool gives the slot away") {
    auto loseCut = [&](const std::vector<double>& point) {
      worker_lp.removeCuts();
      for (HighsInt i = 0; i <= age_limit; i++)
        separate(worker_pool, point, false);
      REQUIRE(!worker_pool.holdsCut(cut, worker_pool.getCutId(cut)));
    };
    const auto first = worker_lp.carryRows(storedBasis({basic, upper}));
    loseCut(satisfying);

    // -x - y <= -1 takes the slot
    double other_value[] = {-1.0, -1.0};
    REQUIRE(worker_pool.addCut(mipsolver, cut_index, other_value, 2, -1.0) ==
            cut);
    separate(worker_pool, satisfying, false);
    REQUIRE(worker_lp.numRows() == 2);
    const auto second = worker_lp.carryRows(storedBasis({basic, upper}));
    loseCut(violating);

    mipdata.parallel_lock = true;
    HighsLpRelaxation& other_lp = mipdata.workers[1].getLpRelaxation();
    for (const double sign : {1.0, -1.0}) {
      other_lp.removeCuts();
      REQUIRE(other_lp.warmInstall(sign > 0 ? first : second) ==
              HighsLpRelaxation::WarmStart::kFull);
      REQUIRE(other_lp.numRows() == 2);
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      other_lp.getRow(1, len, inds, vals);
      REQUIRE(len == 2);
      REQUIRE(vals[0] == sign);
      REQUIRE(vals[1] == sign);
      REQUIRE(other_lp.rowUpper(1) == sign);
      // Only the first of the two cuts came from a conflict
      REQUIRE(mipdata.workers[1].getCutPool().cutIsConflict(
                  sign > 0 ? 0 : 1) == (sign > 0));
    }
  }

  mipdata.parallel_lock = false;
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-cut-selection-by-column", "[highs_test_mip_solver]") {
  // A cut is not chosen if it is nearly parallel to one chosen before it. If
  // there are many, separate() meets only those that share a column with the
  // candidate, and it has to choose as a comparison with all of them does
  const HighsInt num_col = 200;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 1;
  lp.col_cost_.assign(num_col, 0);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 1);
  lp.integrality_.assign(num_col, HighsVarType::kInteger);
  // a redundant row
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {double(num_col)};
  lp.a_matrix_.num_col_ = num_col;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_.resize(num_col + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
  lp.a_matrix_.index_.assign(num_col, 0);
  lp.a_matrix_.value_.assign(num_col, 1);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.setupDomainPropagation();
  mipdata.rowintegral = {1};
  mipdata.getLp().loadModel();
  mipdata.cutpools.emplace_back(num_col, 10, 10000, 1);

  // Cuts of 2 to 8 entries in the shared pool and in one of a worker, all of
  // them violated at the point
  const std::vector<double> point(num_col, 0.5);
  HighsRandom random(1);
  for (HighsInt k = 0; k != 2000; ++k) {
    const HighsInt first = random.integer(num_col);
    const HighsInt step = 1 + random.integer(24);
    std::vector<HighsInt> index(2 + random.integer(7));
    std::vector<double> value;
    double side = -random.real(0.5, 5);
    for (HighsInt i = 0; i != HighsInt(index.size()); ++i) {
      index[i] = (first + i * step) % num_col;
      value.push_back(random.real(1, 9) * (random.bit() ? 1 : -1));
      side += value[i] * point[index[i]];
    }
    mipdata.cutpools[k % 2].addCut(mipsolver, index.data(), value.data(),
                                   index.size(), side, false, false, false);
  }

  HighsCutSet cutset;
  std::vector<HighsCutCandidate> candidates;
  mipdata.cutpools[0].separate(point, mipdata.getDomain(), cutset, 1e-6,
                               mipdata.cutpools, candidates, &mipdata.getLp());
  mipdata.cutpools[1].separate(point, mipdata.getDomain(), cutset, 1e-6,
                               mipdata.cutpools, candidates);

  std::vector<HighsInt> pools;
  std::vector<HighsInt> cuts;
  for (const HighsCutCandidate& c : candidates) {
    bool parallel = false;
    for (size_t i = 0; i != cuts.size(); ++i)
      if (mipdata.cutpools[pools[i]].getParallelism(
              cuts[i], c.cut, mipdata.cutpools[c.pool]) > 0.1)
        parallel = true;
    if (parallel) continue;
    pools.push_back(c.pool);
    cuts.push_back(c.cut);
  }
  REQUIRE(cuts.size() > 50);
  REQUIRE(cutset.cutpools == pools);
  REQUIRE(cutset.cutindices == cuts);
  highs.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-rounding", "[highs_test_mip_solver]") {
  // x1 = 5.4 t and x2 = 2 x1, with 0 <= t <= 1e9. The double nearest to 5.4 is
  // a little larger, so 60 x2 - 648 t is 4.26e-5 at t = 1e9, although the
  // reduced cost of t, 648 - 5.4 * 120, rounds to zero. The node LP kernel used
  // to take that zero for exact
  const double kMostActivity = 4.263256414560601e-05;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.addVar(0, 1e9);
  h.addVar(-kHighsInf, kHighsInf);
  h.addVar(-kHighsInf, kHighsInf);
  const std::vector<HighsInt> first = {0, 1};
  const std::vector<HighsInt> second = {1, 2};
  const std::vector<HighsInt> last = {0, 2};
  const std::vector<double> first_value = {-5.4, 1};
  const std::vector<double> second_value = {-2, 1};
  const std::vector<double> last_value = {-648, 60};
  h.addRow(0, 0, 2, first.data(), first_value.data());
  h.addRow(0, 0, 2, second.data(), second_value.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kLower, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kBasic};
  basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower};
  NodeLpHook kernel;

  SECTION("a feasible LP is not infeasible") {
    // feasible at t = 1e9
    h.addRow(2e-5, kHighsInf, 2, last.data(), last_value.data());
    basis.row_status.push_back(HighsBasisStatus::kBasic);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    const bool solved = kernel.solve(h, 1, false);
    REQUIRE(!(solved && h.getModelStatus() == HighsModelStatus::kInfeasible));
  }

  SECTION("the bound is not above the optimum") {
    h.changeColCost(0, 648);
    h.changeColCost(2, -60);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    if (kernel.solve(h, 1, false)) REQUIRE(kernel.bound <= -kMostActivity);
  }

  SECTION("new costs are seen in the same LP version") {
    // The feasibility pump changes the costs alone
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(kernel.bound == 0);
    h.changeColCost(0, -1);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getInfo().objective_function_value == -1e9);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-near-singular", "[highs_test_mip_solver]") {
  // min z,  x + y >= 1,  x + (1 + 1e-8) y - 1e-8 z <= 1,  x free,  y >= 0,
  // z >= -5. So z >= y, and the optimum is 0. But the multipliers of the rows
  // are 1e8, and z = -0.1 misses the two by 5e-10 each. No solution of a MIP is
  // that exact, so the LP proves only a bound of -0.2
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.addVar(-kHighsInf, kHighsInf);
  h.addVar(0, kHighsInf);
  h.addVar(-5, kHighsInf);
  h.changeColCost(2, 1);
  const std::vector<HighsInt> index = {0, 1, 2};
  const std::vector<double> first = {1, 1};
  const std::vector<double> second = {1, 1 + 1e-8, -1e-8};
  h.addRow(1, kHighsInf, 2, index.data(), first.data());
  h.addRow(-kHighsInf, 1, 3, index.data(), second.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kLower,
                      HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kBasic};
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  NodeLpHook kernel;

  SECTION("the bound pays for the multipliers") {
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);
    REQUIRE(kernel.bound < -0.1);
    REQUIRE(kernel.bound > -0.3);
  }

  SECTION("a limit that the bound does not reach after that is not reached") {
    REQUIRE(h.setOptionValue("objective_bound", -0.1) == HighsStatus::kOk);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(kernel.bound < -0.1);
  }

  SECTION("one that it reaches is") {
    REQUIRE(h.setOptionValue("objective_bound", -1) == HighsStatus::kOk);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getModelStatus() == HighsModelStatus::kObjectiveBound);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-fixed-column", "[highs_test_mip_solver]") {
  // min y,  y + 1e10 x >= 1,  y >= 0,  x continuous and fixed at 0
  // The optimum is 1. But a solution of a MIP can miss the bound of x by 1e-10,
  // and then y = 0 is feasible. The kernel used to skip such a column
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.addVar(0, kHighsInf);
  h.addVar(0, 0);
  h.changeColCost(0, 1);
  const std::vector<HighsInt> index = {0, 1};
  const std::vector<double> value = {1, 1e10};
  h.addRow(1, kHighsInf, 2, index.data(), value.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kBasic};
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("objective_bound", 0.5) == HighsStatus::kOk);
  NodeLpHook kernel;
  if (kernel.solve(h, 1, false)) {
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(kernel.bound < 0);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-large-duals", "[highs_test_mip_solver]") {
  // min 8 a - 3 b + 3 x + 6 y,  3 a + 0.1 x + 90000 y = 31950000.1,
  // -58000 x + 40900000 y >= 14519441998.6,  4 b + 600 x + 62000 y >= 22010592,
  // sum_j w_j z_j = 3000,  a and z binary,  b in {-2, ..., 1},  x <= 1,
  // y <= 355,  x and y >= 0
  // The optimum is 2130 at a = 0, b = x = 1 and y = 355. There the reduced cost
  // of y is -2.7e6. What the certificate of the node LP kernel charges for it
  // kept the bound of each node 0.005 below the optimum. So no node closed, and
  // the search went through the solutions of the last row, which cost nothing
  const std::vector<double> w = {677, 158, 244, 945, 310, 593, 178,
                                 117, 39,  184, 734, 634, 995, 764};
  const HighsInt num_z = static_cast<HighsInt>(w.size());
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.addVar(0, 1);
  h.addVar(-2, 1);
  h.addVar(0, 1);
  h.addVar(0, 355);
  const std::vector<double> cost = {8, -3, 3, 6};
  for (HighsInt col = 0; col < 4; col++) h.changeColCost(col, cost[col]);
  std::vector<HighsInt> z(num_z);
  for (HighsInt j = 0; j < num_z; j++) {
    z[j] = 4 + j;
    h.addVar(0, 1);
  }
  for (HighsInt col = 0; col < 4 + num_z; col++)
    if (col != 2 && col != 3)
      h.changeColIntegrality(col, HighsVarType::kInteger);
  const std::vector<HighsInt> a_x_y = {0, 2, 3};
  const std::vector<HighsInt> b_x_y = {1, 2, 3};
  const std::vector<double> row0 = {3, 0.1, 90000};
  const std::vector<double> row1 = {-58000, 40900000};
  const std::vector<double> row2 = {4, 600, 62000};
  h.addRow(31950000.1, 31950000.1, 3, a_x_y.data(), row0.data());
  h.addRow(14519441998.6, kHighsInf, 2, a_x_y.data() + 1, row1.data());
  h.addRow(22010592, kHighsInf, 3, b_x_y.data(), row2.data());
  h.addRow(3000, 3000, num_z, z.data(), w.data());
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (HighsInt seed = 0; seed < 3; seed++) {
    h.setOptionValue("random_seed", seed);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 2130) < 0.1);
    REQUIRE(h.getInfo().mip_node_count < 100);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-rounded-objective", "[highs_test_mip_solver]") {
  // min 13 x - 0.62 a - 0.17 b + 0.41 c - 0.59 d,
  // 0.01 x + 62 a + 17 b - 41 c + 59 d = 51376204.06,  x >= 0,
  // a, b, c and d integer
  // The integers add up to 51376204 at most, so x is at least 6, and the
  // optimum is 78 - 513762.04. Rounding takes the bound of an LP further below
  // that than the limit is, though by less than the tolerance of an objective
  // of this size. Such a bound has to close the node
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const std::vector<double> cost = {13, -0.62, -0.17, 0.41, -0.59};
  const std::vector<double> lower = {0, 0, 100, -1000000, 100000};
  const std::vector<double> upper = {kHighsInf, 10000, 100100, 0, 200000};
  const std::vector<double> row = {0.01, 62, 17, -41, 59};
  const std::vector<HighsInt> index = {0, 1, 2, 3, 4};
  for (HighsInt col = 0; col < 5; col++) {
    h.addVar(lower[col], upper[col]);
    h.changeColCost(col, cost[col]);
    if (col > 0) h.changeColIntegrality(col, HighsVarType::kInteger);
  }
  h.addRow(51376204.06, 51376204.06, 5, index.data(), row.data());
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  // The test sets the cut rounds of the root itself. With fewer of them one
  // thread needs over 10,000 nodes whatever the bound, and with these the root
  // closes the model if the bound does
  h.setOptionValue("mip_root_sepa_rounds_factor", 2.0);
  h.setOptionValue("mip_max_nodes", 1000);
  for (HighsInt seed = 0; seed < 3; seed++) {
    h.setOptionValue("random_seed", seed);
    h.clearSolver();
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 513684.04) < 1e-3);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-undecided-proof", "[highs_test_mip_solver]") {
  // At the optimum the row duals reach 1e10. Neither the bound of the node LP
  // kernel nor the better one of the proof of HiGHS reaches the objective then.
  // With the better one all integer columns were fixed, so that there was
  // nothing left to branch on and the node was given up. It has to be split
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const HighsInt num_col = 8;
  const std::vector<double> cost = {-6, 20, -9, 13, 13, -1, 0, 0};
  const std::vector<double> upper = {4, 100, 100, 1000, 1, 1000, 60, 60};
  const std::vector<bool> integer = {false, false, false, true,
                                     true,  false, true,  true};
  for (HighsInt col = 0; col < num_col; col++) {
    h.addVar(0, upper[col]);
    h.changeColCost(col, cost[col]);
    if (integer[col]) h.changeColIntegrality(col, HighsVarType::kInteger);
  }
  const std::vector<double> lower_side = {
      60436.7087, 966987.3382105, -kHighsInf, -27090021.37436, -kHighsInf};
  const std::vector<double> upper_side = {60436.7087, kHighsInf, -9030007.1,
                                          kHighsInf, -253892070.9999};
  const std::vector<std::vector<double>> rows = {
      {-2, 3, -37.91, 46, 89, 54.909, 22.6, 37.9},
      {-31.999997, 48, -606.56, 736, 1424, 878.544, 361.6, 606.4},
      {0, -12000.1, 0, 0, 1600, -11000, 0, 0},
      {0, -36000.3, 0, 0, 4800, -33000.0001, 0, 0},
      {0, -120001, 0, 0, 16000.0001, -330000, 0, 0}};
  for (size_t row = 0; row < rows.size(); row++) {
    std::vector<HighsInt> index;
    std::vector<double> value;
    for (HighsInt col = 0; col < num_col; col++) {
      if (rows[row][col] == 0) continue;
      index.push_back(col);
      value.push_back(rows[row][col]);
    }
    h.addRow(lower_side[row], upper_side[row],
             static_cast<HighsInt>(index.size()), index.data(), value.data());
  }
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  // The exact optimum is 1932477307 / 379100 = 5097.5397, and a point within
  // the tolerances is better by 1.2e-3
  const double optimum = 1932477307.0 / 379100.0;
  for (HighsInt seed = 0; seed < 3; seed++) {
    h.setOptionValue("random_seed", seed);
    h.clearSolver();
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 5e-3);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-no-bound-to-pay-with", "[highs_test_mip_solver]") {
  // min 1e-4 x + 9.5e-7 y + 97 b,  100 x + y + z >= 1e8,  x + 100 y <= 2e10,
  // z <= 2e8 b,  x, y and z >= 0,  b binary
  // The optimum is 95 at y = 1e8. The node LP kernel took x = 1e6 or b = 1 for
  // optimal: the reduced cost of y is negative there, but within the dual
  // tolerance. It is worth 2 or more, since y has no upper bound
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1e-4, 9.5e-7, 0, 97};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {1e8, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 2e10, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 7};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {100, 1, 1, 1, 100, 1, -2e8};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_heuristic_effort", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_heuristic_run_feasibility_jump", false) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 95) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-integral-solution", "[highs_test_mip_solver]") {
  // min 2e8 x0 + 1e9 x1 + 1e8 x2 + 1e8 z,  6 x0 + x1 + z >= 14.5,  x2 >= 0.5
  // x0 + 8 x1 >= 17.5,  y >= x0,  0 <= z <= 1.5,  x and y >= 0 integer
  // The optimum is 2.55e9. The certified bound of a node LP allows for rounding
  // errors of more than the 1e-6 by which a solution has to be better at zero
  // gaps. So a node whose LP solution is an optimal one stayed open, and the
  // search branched on y without end
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 4, 2, 0, 1, 0, 3};
  lp.a_matrix_.value_ = {6, 1, 1, 1, 1, 8, -1, 1};
  lp.col_cost_ = {2e8, 1e9, 1e8, 0, 1e8};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.5};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {14.5, 0.5, 17.5, 0};
  lp.row_upper_.assign(4, kHighsInf);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 1000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Approx(2.55e9));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-rounded-rows", "[highs_test_mip_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // as the MIP solver sets it
  h.setOptionValue("primal_feasibility_tolerance", 1e-6);
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.row_status = {HighsBasisStatus::kLower};
  const std::vector<HighsInt> index = {0, 1};

  SECTION("a row may miss its side by the tolerance and its rounding") {
    // min x subject to x - y >= 1, with y fixed. The node LP kernel solves that
    // and then has its answer tested with another side. It may be off by 1e-6
    // and 8 * 1.11e-16 (x + y), whichever way it moves. Without a cost the row
    // has no multiplier, and the basis alone says that the row is at its side
    struct Case {
      double y;
      double move;
      bool accepted;
    };
    for (const Case& test :
         {Case{5, 0.9999e-6, true}, Case{5, 1.0001e-6, false},
          Case{1e10, 1.875e-5, true}, Case{1e10, 1.877e-5, false}}) {
      for (const std::pair<double, double>& way :
           {std::make_pair(1e-3, 1.0), std::make_pair(1e-3, -1.0),
            std::make_pair(0.0, 1.0), std::make_pair(0.0, -1.0)}) {
        const double cost = way.first;
        const double sign = way.second;
        h.clearModel();
        h.addCol(cost, 0, 1e11, 0, {}, {});
        h.addCol(0, test.y, test.y, 0, {}, {});
        const std::vector<double> value = {1, -1};
        h.addRow(1, kHighsInf, 2, index.data(), value.data());
        basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kLower};
        REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
        NodeLpHook kernel;
        REQUIRE(kernel.solve(h, 1, false));
        REQUIRE(h.getSolution().row_value[0] == 1);
        h.changeRowBounds(0, 1 + sign * test.move, kHighsInf);
        INFO(cost << " " << test.y << " " << sign * test.move);
        REQUIRE(kernel.solve(h, 1, false) == test.accepted);
      }
    }
  }

  SECTION("the bound pays for rounding and the gap does not") {
    // min 60000 x + z subject to x + 1e10 z >= 1e10 and z <= 1. The bound is
    // 6e14 from the row and 1 - 6e14 from z
    h.addCol(6e4, 0, kHighsInf, 0, {}, {});
    h.addCol(1, 0, 1, 0, {}, {});
    const std::vector<double> value = {1, 1e10};
    h.addRow(1e10, kHighsInf, 2, index.data(), value.data());
    basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kUpper};
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getInfo().objective_function_value == 1);
    REQUIRE(kernel.bound <= 1 - 1e-15 * 1.1999e15);

    // One step between doubles is a miss that the row may have, but it moves
    // the bound by 60000 times as much
    h.changeRowBounds(0, std::nextafter(1e10, 0.0), kHighsInf);
    REQUIRE(!kernel.solve(h, 1, false));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-big-m-integers", "[highs_test_mip_solver]") {
  // Fixed charges: min c'x + f'y with x <= upper y, each such row scaled, and
  // the sum of x at least a demand. The node LP kernel used to return points
  // with y at 1e-16, which the coefficients turn into violations of up to 1e-7
  const std::vector<double> upper = {37, 25, 42, 27, 11, 17, 7, 38, 30, 28};
  const std::vector<double> cost = {3, 1, 9, 5, 5, 4, 0, 1, 4, 2};
  const std::vector<double> charge = {9, 48, 15, 37, 26, 45, 21, 31, 30, 47};
  const std::vector<double> scale = {
      0.015625, 0.03125, 0.015625, 0.015625, 1, 4, 0.015625, 1, 0.125, 0.5};
  const HighsInt num_pair = 10;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (HighsInt i = 0; i < num_pair; i++)
    h.addCol(cost[i], 0, upper[i], 0, {}, {});
  for (HighsInt i = 0; i < num_pair; i++) {
    h.addCol(charge[i], 0, 1, 0, {}, {});
    h.changeColIntegrality(num_pair + i, HighsVarType::kInteger);
    const std::vector<HighsInt> index = {i, num_pair + i};
    const std::vector<double> value = {scale[i], -1e8 * scale[i]};
    h.addRow(-kHighsInf, 0, 2, index.data(), value.data());
  }
  const std::vector<HighsInt> all = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<double> four(num_pair, 4.0);
  h.addRow(0, kHighsInf, num_pair, all.data(), four.data());
  std::vector<HighsInt> cheapest = all;
  std::sort(cheapest.begin(), cheapest.end(),
            [&](HighsInt a, HighsInt b) { return cost[a] < cost[b]; });
  for (HighsInt demand = 10; demand <= 260; demand += 5) {
    h.changeRowBounds(num_pair, 4.0 * demand, kHighsInf);
    // The optimum, from every choice of y, with the cheapest x filled first
    double optimum = kHighsInf;
    for (HighsInt open = 0; open < 1 << num_pair; open++) {
      double left = demand;
      double objective = 0;
      for (const HighsInt i : cheapest) {
        if (!(open >> i & 1)) continue;
        const double x = std::min(left, upper[i]);
        objective += charge[i] + cost[i] * x;
        left -= x;
      }
      if (left == 0) optimum = std::min(optimum, objective);
    }
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = h.getInfo().objective_function_value;
    double miss = 0;
    for (HighsInt i = 0; i < num_pair; i++) {
      const double y = h.getSolution().col_value[num_pair + i];
      miss = std::max(miss, std::fabs(y - std::round(y)));
    }
    if (demand == 15) {
      // Without presolve, x = 8 with y = 8e-8 is within the tolerances here
      REQUIRE(objective < optimum + 1e-6);
      REQUIRE(miss <= 1e-6);
    } else {
      REQUIRE(std::fabs(objective - optimum) < 1e-6);
      REQUIRE(miss == 0);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-scaled-tolerance", "[highs_test_mip_solver]") {
  // max y subject to 9 x + y = 5, 0 <= x <= 1 and 0 <= y <= 5.000008. With y at
  // its upper bound x is -8.9e-7. That is within the tolerance of 1e-6, but not
  // once the column of x is scaled, so simplex goes on to x = 0. The node LP
  // kernel used to stop
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // as the MIP solver sets it
  h.setOptionValue("primal_feasibility_tolerance", 1e-6);
  h.addCol(0, 0, 1, 0, {}, {});
  h.addCol(-1, 0, 5.000008, 0, {}, {});
  const std::vector<HighsInt> index = {0, 1};
  const std::vector<double> value = {9, 1};
  h.addRow(5, 5, 2, index.data(), value.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kUpper};
  basis.row_status = {HighsBasisStatus::kLower};
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  NodeLpHook kernel;
  REQUIRE(kernel.solve(h, 1, false));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getSolution().col_value[0]) < 1e-9);
  REQUIRE(std::fabs(h.getSolution().col_value[1] - 5) < 1e-9);
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-margin-of-tolerance", "[highs_test_mip_solver]") {
  // min x subject to s x + s a z <= s 1.15, with 0 <= x <= 1 and z fixed at 1.
  // With s = 1 and a margin of 1e-6 in a, as modellers write it, the row misses
  // its side by 1.00000000014e-6 in doubles. With s = 1 / 64 the kernel scales
  // the row, and then it misses its side by more than the tolerance only there.
  // No ray proves these LPs infeasible, so the node LP kernel used to give them
  // back. The last two have a larger tolerance and the miss that goes with it
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const std::vector<HighsInt> index = {0, 1};
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kBasic};
  struct Case {
    double tolerance;
    double scale;
    double coefficient;
    HighsModelStatus status;
  };
  for (const Case& test :
       {Case{1e-6, 1, 1.150001, HighsModelStatus::kOptimal},
        Case{1e-6, 1, 1.1500011, HighsModelStatus::kInfeasible},
        Case{1e-6, 1.0 / 64, 1.15006, HighsModelStatus::kOptimal},
        Case{1e-6, 1.0 / 64, 1.15007, HighsModelStatus::kInfeasible},
        Case{1e-5, 1, 1.15001, HighsModelStatus::kOptimal},
        Case{1e-5, 1, 1.150011, HighsModelStatus::kInfeasible}}) {
    h.setOptionValue("primal_feasibility_tolerance", test.tolerance);
    h.clearModel();
    h.addCol(1, 0, 1, 0, {}, {});
    h.addCol(0, 1, 1, 0, {}, {});
    const std::vector<double> value = {test.scale,
                                       test.scale * test.coefficient};
    h.addRow(-kHighsInf, test.scale * 1.15, 2, index.data(), value.data());
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    INFO(test.tolerance << " " << test.scale << " " << test.coefficient);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getModelStatus() == test.status);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-ray-units", "[highs_test_mip_solver]") {
  // -8 x0 + 86.9 x1 <= 38779238752.1 and x1 >= 446251309, with integers
  // -2 <= x0 <= 0 and x1 >= 0. The point (0, 446251309) has no slack in the
  // first row, and as doubles the row misses it by 4.1e-6. So the LP is
  // infeasible for x0 <= -1, and the proof is x0 >= 5.1e-7, which is within the
  // tolerance of the bound x0 <= 0. The third row is never active, but makes the
  // node LP kernel scale the column of x0. Its proof used to be 64 times this
  // one, which the bound x0 <= 0 seemed to violate: the conflict had no reason,
  // and that closed the whole search
  const double kSide = 38779238752.1;
  const double kLeast = 446251309;
  const double kMiss =
      static_cast<double>(HighsCDouble(86.9) * kLeast - HighsCDouble(kSide)) /
      8;
  REQUIRE(kMiss > 5e-7);
  REQUIRE(kMiss < 6e-7);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {2, 4};
  lp.col_lower_ = {-2, 0};
  lp.col_upper_ = {0, kHighsInf};
  lp.row_lower_ = {-kHighsInf, kLeast, -kHighsInf};
  lp.row_upper_ = {kSide, kHighsInf, 2e8};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-8, -800, 86.9, 1, 0.3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0, 1};
  mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
  mipdata.nodequeue.setNumCol(lp.num_col_);

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

  // The node, whose LP is solved from the basis of the root LP
  HighsDomain& domain = mipdata.getDomain();
  HighsDomain localdom = domain;
  localdom.changeBound({-1.0, 0, HighsBoundType::kUpper});
  REQUIRE(lprelaxation.resolveLp(&localdom) ==
          HighsLpRelaxation::Status::kInfeasible);

  // The proof is -x0 <= -kMiss, with room for the rounding error of kSide
  std::vector<HighsInt> inds;
  std::vector<double> vals;
  double rhs;
  REQUIRE(lprelaxation.computeDualInfProof(domain, inds, vals, rhs));
  REQUIRE(inds == std::vector<HighsInt>{0});
  REQUIRE(vals == std::vector<double>{-1});
  REQUIRE(rhs >= -kMiss);
  REQUIRE(rhs < -kMiss + 2e-15 * kSide / 8);

  // The only reason for the conflict is x0 <= -1. A conflict without a reason
  // closes the whole search
  localdom.conflictAnalysis(inds.data(), vals.data(), 1, rhs,
                            mipdata.getConflictPool(), domain,
                            mipdata.getPseudoCost());
  const HighsConflictPool& pool = mipdata.getConflictPool();
  REQUIRE(pool.getNumConflicts() == 1);
  REQUIRE(pool.getConflictRanges()[0].second ==
          pool.getConflictRanges()[0].first + 1);
  const HighsDomainChange& reason =
      pool.getConflictEntryVector()[pool.getConflictRanges()[0].first];
  REQUIRE(reason.column == 0);
  REQUIRE(reason.boundtype == HighsBoundType::kUpper);
  REQUIRE(reason.boundval == -1);
  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-proof-dropped-terms", "[highs_test_mip_solver]") {
  // In the proof of a node LP the coefficient of the column y in [0, 900]
  // cancels to -9.1e-13. Its term is at least -8.2e-10, which is small, but the
  // other coefficients of the proof are 4.9e-4. So a proof that drops the term
  // and keeps its right-hand side is off by 1.7e-6 of them. In both models the
  // points with y = 900 and one of b and d at 1 are feasible, without slack in
  // the proof
  const double kTiny = std::ldexp(1.0, -40);
  const double kSmall = std::ldexp(1.0, -11);
  const double kTop = 900;

  for (const bool infeasible : {false, true}) {
    // Columns y, b, d and w
    HighsLp lp;
    lp.num_col_ = 4;
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {kTop, 1, 1, 2000};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                       HighsVarType::kInteger, HighsVarType::kContinuous};
    if (infeasible) {
      // y + w + kSmall (b + d) <= 1900 + kSmall and (1 + kTiny) y + w >=
      // 1900 + 900 kTiny. With w eliminated that is b + d <= 1
      lp.num_row_ = 2;
      lp.col_cost_ = {0, 0, 0, 1};
      lp.row_lower_ = {-kHighsInf, kTop + 1000 + kTop * kTiny};
      lp.row_upper_ = {kTop + 1000 + kSmall, kHighsInf};
      lp.a_matrix_.start_ = {0, 2, 3, 4, 6};
      lp.a_matrix_.index_ = {0, 1, 0, 0, 0, 1};
      lp.a_matrix_.value_ = {1, 1 + kTiny, kSmall, kSmall, 1, 1};
    } else {
      // min y + w + kSmall (b + d) for (1 + kTiny) y + w >= 1000. With y at
      // 900 and b + d at 1 the objective is the limit below
      lp.num_row_ = 1;
      lp.col_cost_ = {1, kSmall, kSmall, 1};
      lp.row_lower_ = {1000};
      lp.row_upper_ = {kHighsInf};
      lp.a_matrix_.start_ = {0, 1, 1, 1, 2};
      lp.a_matrix_.index_ = {0, 0};
      lp.a_matrix_.value_ = {1 + kTiny, 1};
    }
    const double limit = 1000 + (kSmall - kTop * kTiny);

    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.rowintegral.assign(lp.num_row_, false);
    highs::parallel::initialize_scheduler(1);
    mipdata.setupDomainPropagation();
    mipdata.integral_cols = {0, 1, 2};
    mipdata.continuous_cols = {3};
    mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
    mipdata.nodequeue.setNumCol(lp.num_col_);

    HighsLpRelaxation& lprelaxation = mipdata.getLp();
    lprelaxation.setProfiling(&profiling);
    lprelaxation.loadModel();
    lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

    HighsDomain& domain = mipdata.getDomain();
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    double rhs;
    if (infeasible) {
      // The node b = d = 1
      HighsDomain localdom = domain;
      localdom.changeBound({1.0, 1, HighsBoundType::kLower});
      localdom.changeBound({1.0, 2, HighsBoundType::kLower});
      REQUIRE(lprelaxation.resolveLp(&localdom) ==
              HighsLpRelaxation::Status::kInfeasible);
      REQUIRE(lprelaxation.computeDualInfProof(domain, inds, vals, rhs));
    } else {
      REQUIRE(
          lprelaxation.computeDualProof(domain, limit, inds, vals, rhs, false));
    }

    // The proof is kSmall (b + d) <= kSmall, or a multiple of it
    REQUIRE(inds == std::vector<HighsInt>{1, 2});
    REQUIRE(vals[0] == vals[1]);
    REQUIRE(vals[0] > 0);
    REQUIRE(rhs >= vals[0] * (1 - 1e-9));
    REQUIRE(rhs <= vals[0] * (1 + 1e-9));
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("degenerate-dual-proof-dropped-terms", "[highs_test_mip_solver]") {
  // The row is x + b + (1 - kSum) d - kTiny (y_1 + ... + y_n) <= 2 - kSum,
  // times kScale. The term of each y in [0, 900] is at least -8.2e-10 in the
  // row of the tableau for x, and all of them together are at least -kSum =
  // -1.34e-5. That is more than the 1e-5 that the analysis of a conflict leaves
  // for rounding. So a proof that drops the terms and keeps its right-hand side
  // says that x is 0 where b is 1. But the point with x and b at 1, d at 0 and
  // each y at 900 is feasible, without slack in the row
  const HighsInt kNumY = 1 << 14;
  const double kTiny = std::ldexp(1.0, -40);
  const double kScale = std::ldexp(1.0, 14);
  const double kTop = 900;
  const double kSum = kNumY * (kTiny * kTop);

  // Columns x, b, d and then the y
  HighsLp lp;
  lp.num_col_ = 3 + kNumY;
  lp.num_row_ = 1;
  lp.col_cost_.assign(lp.num_col_, 1e-3);
  lp.col_cost_[0] = -1;
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kTop);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 3; ++i) {
    lp.col_upper_[i] = 1;
    lp.integrality_[i] = HighsVarType::kInteger;
  }
  // The root LP has x basic, and so has the LP of the node
  lp.col_upper_[0] = 2;
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {kScale * (2 - kSum)};
  lp.a_matrix_.index_.assign(lp.num_col_, 0);
  lp.a_matrix_.value_.assign(lp.num_col_, -kScale * kTiny);
  lp.a_matrix_.value_[0] = kScale;
  lp.a_matrix_.value_[1] = kScale;
  lp.a_matrix_.value_[2] = kScale * (1 - kSum);
  lp.a_matrix_.start_.resize(lp.num_col_ + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  // Locks that keep the fractional point of the root LP from being rounded
  mipdata.uplocks.assign(lp.num_col_, 1);
  mipdata.downlocks.assign(lp.num_col_, 1);
  mipdata.integral_cols = {0, 1, 2};
  mipdata.continuous_cols.resize(kNumY);
  std::iota(mipdata.continuous_cols.begin(), mipdata.continuous_cols.end(), 3);
  mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
  mipdata.nodequeue.setNumCol(lp.num_col_);

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

  // At the node b = d = 1 the LP has x at 0
  HighsDomain& domain = mipdata.getDomain();
  HighsDomain localdom = domain;
  localdom.changeBound({1.0, 1, HighsBoundType::kLower});
  localdom.changeBound({1.0, 2, HighsBoundType::kLower});
  REQUIRE(lprelaxation.resolveLp(&localdom) ==
          HighsLpRelaxation::Status::kOptimal);
  REQUIRE(lprelaxation.hasNodeLpInverse());
  HighsConflictPool& pool = mipdata.getConflictPool();
  REQUIRE(pool.getNumConflicts() == 0);
  lprelaxation.computeBasicDegenerateDuals(kHighsInf, localdom, domain, pool,
                                           mipdata.getPseudoCost(), true);

  // x = 1 needs b = 0 or d = 0. So the conflict names all three columns
  REQUIRE(pool.getNumConflicts() == 1);
  const std::pair<HighsInt, HighsInt> range = pool.getConflictRanges()[0];
  std::set<HighsInt> cols;
  for (HighsInt i = range.first; i < range.second; ++i) {
    const HighsDomainChange& domchg = pool.getConflictEntryVector()[i];
    REQUIRE(domchg.boundtype == HighsBoundType::kLower);
    REQUIRE(domchg.boundval == 1);
    cols.insert(domchg.column);
  }
  REQUIRE(cols == std::set<HighsInt>{0, 1, 2});
  highs.resetThreadScheduler(true);
}

TEST_CASE("degenerate-dual-small-entry", "[highs_test_mip_solver]") {
  // The first row is 9e9 k <= q. In the root LP both columns are at zero, their
  // upper bound, and k is basic. The entry of q in its row of the tableau is
  // 1.1e-10. It used to be taken for zero, although q can move by 1e9 and more,
  // and k got a reduced cost of 2.7e10. Reduced cost fixing kept k at zero then
  // once a solution was found, and that solution was returned as optimal. But
  // every solution has k = -1. HiGHS 1.16.1 has the same fault
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  // Columns a, w, q, k, u
  lp.col_cost_ = {0, 0, 1, -2.7e10, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.col_lower_ = {0, 0, 0, -1, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 1, 2, 4};
  lp.a_matrix_.value_ = {-1, 9e9, -6, 9, -5, 7.6e-9, 9};

  auto check = [&](const double w_upper, const double q_lower,
                   const double u_upper, const double side1, const double side2,
                   const double optimum) {
    lp.col_upper_ = {1, w_upper, 0, 0, u_upper};
    lp.col_lower_[2] = q_lower;
    lp.row_lower_ = {-kHighsInf, side1, side2};
    lp.row_upper_ = {0, side1, side2};
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("random_seed", seed);
        h.setOptionValue("mip_rel_gap", 0);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        // The tolerance of the third row lets q move by 1e-6 / 7.6e-9
        REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
                1e4);
        h.resetThreadScheduler(true);
      }
    }
  };

  // This one went wrong with presolve: a = 0, w = 5 / 3, u = 1
  check(3, -2.25e9, 1, 15, -11.4, 2.7e10 + (-11.4 + 25.0 / 3 - 9) / 7.6e-9);
  // and this one without: a = 1, w = 10 / 3, u = 4
  check(6, -1.125e9, 7, 24, 12.6, 2.7e10 + (12.6 + 50.0 / 3 - 36) / 7.6e-9);
}

TEST_CASE("degenerate-dual-proof-rounding-error", "[highs_test_mip_solver]") {
  // The rows are x + b + d + z <= Z + 2 and q z = q Z. The row of the tableau
  // for x is x + b + d <= 2, and its side is the difference of two terms of
  // 2e12. Products in doubles took 2.4e-4 off the 2 for q = 75. For q = 0.001
  // the side of the second row is rounded, and its multiplier of 1000 magnifies
  // that to 7.7e-5. Both are more than the 1e-5 that the analysis of a conflict
  // leaves for rounding. So the conflict had x and only one of b and d, and
  // removed the point with these two at 1, the other at 0 and z at Z, which
  // satisfies the rows exactly
  struct Row {
    double q, Z, qZ;
  };
  for (const Row& row :
       {Row{75, 2e12, 1.5e14}, Row{0.001, 2000000000051, 2000000000.051}}) {
    // Columns x, b, d and z. The root LP has x basic at 2, and so has the LP of
    // the node at 0
    HighsLp lp;
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = {-1, 1e-3, 1e-3, 0};
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {3, 1, 1, row.Z + 1};
    lp.integrality_.assign(4, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, row.qZ};
    lp.row_upper_ = {row.Z + 2, row.qZ};
    lp.a_matrix_.start_ = {0, 1, 2, 3, 5};
    lp.a_matrix_.index_ = {0, 0, 0, 0, 1};
    lp.a_matrix_.value_ = {1, 1, 1, 1, row.q};

    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.rowintegral.assign(lp.num_row_, false);
    highs::parallel::initialize_scheduler(1);
    mipdata.setupDomainPropagation();
    mipdata.uplocks.assign(lp.num_col_, 1);
    mipdata.downlocks.assign(lp.num_col_, 1);
    mipdata.integral_cols = {0, 1, 2, 3};
    mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
    mipdata.nodequeue.setNumCol(lp.num_col_);

    HighsLpRelaxation& lprelaxation = mipdata.getLp();
    lprelaxation.setProfiling(&profiling);
    lprelaxation.loadModel();
    lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

    HighsDomain& domain = mipdata.getDomain();
    HighsDomain localdom = domain;
    localdom.changeBound({1.0, 1, HighsBoundType::kLower});
    localdom.changeBound({1.0, 2, HighsBoundType::kLower});
    REQUIRE(lprelaxation.resolveLp(&localdom) ==
            HighsLpRelaxation::Status::kOptimal);
    HighsConflictPool& pool = mipdata.getConflictPool();
    lprelaxation.computeBasicDegenerateDuals(kHighsInf, localdom, domain, pool,
                                             mipdata.getPseudoCost(), true);

    // The conflict names x, b and d
    REQUIRE(pool.getNumConflicts() == 1);
    const std::pair<HighsInt, HighsInt> range = pool.getConflictRanges()[0];
    std::set<HighsInt> cols;
    for (HighsInt i = range.first; i < range.second; ++i)
      cols.insert(pool.getConflictEntryVector()[i].column);
    REQUIRE(cols == std::set<HighsInt>{0, 1, 2});
    highs.resetThreadScheduler(true);
  }
}

// The degenerate dual of b, which is basic at 0, in the LP
//   min b_cost b + 1000 z, 3 w = w_side, lower <= w_coef w + coef (b - z) <=
//   upper
// with b and z in {0, 1} and w free. The node LP kernel leaves an LP to HiGHS
// if primal simplex is asked for
static double degenerateDualOfB(const double b_cost, const double w_side,
                                const double w_coef, const double coef,
                                const double lower, const double upper,
                                const bool kernel) {
  // Columns b, z and w
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {b_cost, 1000, 0};
  lp.col_lower_ = {0, 0, -kHighsInf};
  lp.col_upper_ = {1, 1, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {w_side, lower};
  lp.row_upper_ = {w_side, upper};
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {1, 1, 0};
  lp.a_matrix_.value_ = {coef, -coef, 3};
  if (w_coef != 0) {
    lp.a_matrix_.start_[3] = 4;
    lp.a_matrix_.index_.push_back(1);
    lp.a_matrix_.value_.push_back(w_coef);
  }

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  mipdata.uplocks.assign(lp.num_col_, 1);
  mipdata.downlocks.assign(lp.num_col_, 1);
  mipdata.integral_cols = {0, 1};
  mipdata.continuous_cols = {2};
  mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
  mipdata.nodequeue.setNumCol(lp.num_col_);

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  Highs& lpsolver = lprelaxation.getLpSolver();
  lpsolver.setOptionValue("presolve", kHighsOffString);
  HighsBasis basis;
  basis.valid = true;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kLower,
                      HighsBasisStatus::kBasic};
  basis.row_status = {HighsBasisStatus::kLower, lower == -kHighsInf
                                                    ? HighsBasisStatus::kUpper
                                                    : HighsBasisStatus::kLower};
  REQUIRE(lpsolver.setBasis(basis) == HighsStatus::kOk);
  if (!kernel)
    lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
  HighsDomain& domain = mipdata.getDomain();
  HighsDomain localdom = domain;
  REQUIRE(lprelaxation.resolveLp(&localdom) ==
          HighsLpRelaxation::Status::kOptimal);
  REQUIRE(lprelaxation.hasNodeLpInverse() == kernel);
  const HighsSolution& lpsol = lpsolver.getSolution();
  REQUIRE(lpsolver.getBasis().col_status[0] == HighsBasisStatus::kBasic);
  REQUIRE(lpsol.col_value[0] == 0);

  lprelaxation.computeBasicDegenerateDuals(mipdata.feastol, localdom, domain,
                                           mipdata.getConflictPool(),
                                           mipdata.getPseudoCost(), false);
  const double dual = lpsol.col_dual[0];
  highs.resetThreadScheduler(true);
  return dual;
}

TEST_CASE("degenerate-dual-columns-miss-row", "[highs_test_mip_solver]") {
  // The rows are 3 w = 3 W - 1 and w + (b - z) / 4 <= W. The w that solves the
  // first is a third below W, and W as a double. So the LP has b at 0 without
  // slack in the second row, and b = 1 seems to need z = 1. It got a dual of
  // 999. But b = 1 with z = 0 satisfies the rows exactly, and costs -1.
  // The node LP kernel ends at b = 1, so this is about the LPs left to HiGHS
  const double W = 4503599627370497;
  REQUIRE(degenerateDualOfB(-1, 13510798882111490, 1, 0.25, -kHighsInf, W,
                            false) == 0);
  // Here the columns meet both rows. But a side as large as W can be the double
  // nearest to a number that leaves room for b, so there is no dual either
  REQUIRE(degenerateDualOfB(-1, 3 * (W - 1), 1, 0.25, -kHighsInf, W - 1,
                            false) == 0);
  // A smaller side leaves none
  const double dual =
      degenerateDualOfB(-1, 3000, 1, 0.25, -kHighsInf, 1000, false);
  REQUIRE(std::fabs(dual - 999) < 1e-6);
}

TEST_CASE("degenerate-dual-close-sides", "[highs_test_mip_solver]") {
  // The row is 0 <= 1e-7 (b - z) <= 1e-7. Its sides are closer than the
  // feasibility tolerance, and it was taken for an equation. So b got a dual of
  // 1001, for b = z = 1. But b = 1 with z = 0 satisfies the row exactly, and
  // costs 1
  for (const bool kernel : {false, true}) {
    REQUIRE(degenerateDualOfB(1, 0, 0, 1e-7, 0, 1e-7, kernel) == 0);
    const double dual = degenerateDualOfB(1, 0, 0, 1e-7, 0, 0, kernel);
    REQUIRE(std::fabs(dual - 1001) < 1e-6);
  }
}

TEST_CASE("mip-lp-proof", "[highs_test_mip_solver]") {
  // What multipliers of the rows prove about an LP, worked out by hand
  //   min 10 + x + 2 y + z, x + y >= 3, x - z <= 4
  //   x >= 0, 1 <= y <= 5, -2 <= z <= 8
  // y is an integer column, so nothing misses its bounds
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.offset_ = 10;
  lp.col_cost_ = {1, 2, 1};
  lp.col_lower_ = {0, 1, -2};
  lp.col_upper_ = {kHighsInf, 5, 8};
  lp.row_lower_ = {3, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, -1};
  const std::vector<double> row_move = {1e-9, 4e-9};
  std::vector<double> lower_move = {1e-9, 0, 1e-9};
  std::vector<double> upper_move = {0, 0, 0};
  std::vector<double> size = {0, 0, 0};
  auto prove = [&](const std::vector<double>& multipliers, const bool ray) {
    const double* cost = ray ? nullptr : lp.col_cost_.data();
    const HighsLpProofColumns columns{lp.col_lower_.data(),
                                      lp.col_upper_.data(), lower_move.data(),
                                      upper_move.data(), size.data()};
    const HighsLpProof proof =
        proveLp<double>(lp, multipliers, cost, row_move.data(), columns);
    const HighsLpProof exact =
        proveLp<HighsCDouble>(lp, multipliers, cost, row_move.data(), columns);
    // Doubles prove the same or less. Rounding can leave the sign of a reduced
    // cost open there
    REQUIRE(proof.bound <= exact.bound);
    if (proof.bound == -kHighsInf) return exact;
    REQUIRE(proof.bound > exact.bound - 1e-9);
    REQUIRE(std::fabs(proof.charge - exact.charge) < 1e-20);
    return proof;
  };

  // The reduced costs are 0.5, 1 and 0.5, and the terms 3 - 2 + 0 + 1 - 1
  HighsLpProof proof = prove({1, -0.5}, false);
  REQUIRE(proof.bound <= 11);
  REQUIRE(proof.bound > 11 - 1e-13);
  // The rows cost 1 and 0.5 times their moves, x and z 0.5 times theirs
  REQUIRE(std::fabs(proof.charge - 4e-9) < 1e-20);
  // A small charge is left out, and a larger one counts in full
  REQUIRE(proof.lowerBound(5e-9) == proof.bound);
  REQUIRE(proof.lowerBound(3e-9) == proof.bound - proof.charge);

  // The first row has no upper side, so its multiplier does not count. The
  // reduced costs are 1.5, 2 and 0.5, and the terms -2 + 0 + 2 - 1
  proof = prove({-1, -0.5}, false);
  REQUIRE(proof.bound <= 9);
  REQUIRE(proof.bound > 9 - 1e-13);

  // The reduced cost of x is -1e-9, and x has no upper bound: no proof, though
  // that is far below the dual tolerance
  REQUIRE(prove({1 + 1e-9, 0}, false).bound == -kHighsInf);
  // With an upper bound it costs what x can gain
  lp.col_upper_[0] = 1000;
  proof = prove({1 + 1e-9, 0}, false);
  REQUIRE(proof.bound < 12 - 0.99e-6);
  REQUIRE(proof.bound > 12 - 1.01e-6);
  // The first row costs its move and z the one of its lower bound
  REQUIRE(std::fabs(proof.charge - 2e-9) < 1e-17);
  // x is at its upper bound, so the move of that one counts
  upper_move[0] = 1;
  REQUIRE(std::fabs(prove({1 + 1e-9, 0}, false).charge - 3e-9) < 1e-15);
  REQUIRE(prove({1, std::nan("")}, false).bound == -kHighsInf);
  REQUIRE(prove({1, std::nan("")}, false).lowerBound(0) == -kHighsInf);
  lp.col_upper_[0] = kHighsInf;
  // The coefficients of x count at its value in the LP: 1 for its cost, 1 and
  // 0.5 for the rows
  size[0] = 1e6;
  REQUIRE(std::fabs(prove({1, -0.5}, false).charge - 4.3e-9) < 1e-15);
  size[0] = 0;

  // x + y >= 3 and x + y <= 3 - gap exclude each other. The charge decides
  // whether that is more than the errors of the sides
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.value_ = {1, 1, 1, 1};
  lp.row_upper_[1] = 3 - std::ldexp(1.0, -30);
  const double gap = std::ldexp(1.0, -30);  // 9.3e-10
  proof = prove({1e4, -1e4}, true);
  REQUIRE(std::fabs(proof.bound - 1e4 * gap) < 1e-9);
  REQUIRE(proof.bound > 1e-6);
  REQUIRE(std::fabs(proof.charge - 5e-5) < 1e-15);
  REQUIRE(!provesInfeasible(proof, 1e-6));
  lp.row_upper_[1] = 2.9;
  REQUIRE(provesInfeasible(prove({1, -1}, true), 1e-6));

  // min 0.7 x, 0.1 x >= 1, 0.6 x >= 1 with multipliers of one. The reduced cost
  // of x is zero in doubles, and -2.8e-17 for the coefficients that these are.
  // That is a gain, however far x can move, so it needs an upper bound
  lp = HighsLp();
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {0.7};
  lp.col_lower_ = {0};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {1, 1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.1, 0.6};
  REQUIRE(0.7 - 0.1 - 0.6 == 0.0);
  const double zeros[2] = {0, 0};
  auto proveColumn = [&](const std::vector<double>& multipliers,
                         const std::vector<double>& rest) {
    const HighsLpProofColumns columns{
        lp.col_lower_.data(), lp.col_upper_.data(), zeros, zeros, zeros};
    const double* cost = lp.col_cost_.data();
    const double bound =
        proveLp<double>(lp, multipliers, cost, zeros, columns).bound;
    const double exact =
        proveLp<HighsCDouble>(lp, multipliers, cost, zeros, columns, rest)
            .bound;
    REQUIRE(bound <= exact);
    return exact;
  };
  REQUIRE(proveColumn({1, 1}, {}) == -kHighsInf);
  // What a double doesn't hold of a multiplier makes up for it
  REQUIRE(std::fabs(proveColumn({1, 1}, {0, -5e-17}) - 2) < 1e-14);
  REQUIRE(std::fabs(proveColumn({1, 1 - 1e-13}, {}) - 2) < 1e-12);
  // With an upper bound it costs what x can gain
  lp.col_upper_ = {1e16};
  REQUIRE(std::fabs(proveColumn({1, 1}, {}) - (2 - 0.2776)) < 1e-4);

  // min (1 - delta) x, x >= 5, -x <= 48 with multipliers 1 and delta. The
  // second has the wrong sign for the side of its row, so it does not count,
  // and x has the reduced cost -delta
  const double delta = std::ldexp(1.0, -50);
  lp.col_cost_ = {1 - delta};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {5, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 48};
  lp.a_matrix_.value_ = {1, -1};
  REQUIRE(proveColumn({1, delta}, {}) == -kHighsInf);
  REQUIRE(std::fabs(proveColumn({1 - delta, 0}, {}) - 5) < 1e-13);
}

TEST_CASE("mip-lp-quick-proof", "[highs_test_mip_solver]") {
  // The quick proof stands in for the full one if it reaches a limit, so it
  // must never prove more, and should seldom prove much less
  HighsLp lp;
  std::vector<double> row_move;
  std::vector<double> col_move;
  std::vector<double> global_lower;
  std::vector<double> global_upper;
  HighsLpQuickProof quick;
  auto setup = [&]() {
    quick.setup(lp, global_lower.data(), global_upper.data());
    if (!quick.usable()) return;
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      quick.coverMove(i, 1.1 * row_move[i]);
    for (HighsInt j = 0; j != lp.num_col_; ++j) quick.setMove(j, col_move[j]);
  };
  auto quickBound = [&](const std::vector<double>& multipliers,
                        const double negligible) {
    return quick.lowerBound(lp, global_lower.data(), global_upper.data(),
                            multipliers, negligible);
  };
  auto fullBound = [&](const std::vector<double>& multipliers,
                       const double negligible) {
    std::vector<double> lower = lp.col_lower_;
    std::vector<double> upper = lp.col_upper_;
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      if (lower[j] == -kHighsInf) lower[j] = global_lower[j];
      if (upper[j] == kHighsInf) upper[j] = global_upper[j];
    }
    const std::vector<double> size(lp.num_col_, 0.0);
    return proveLp<double>(lp, multipliers, lp.col_cost_.data(),
                           row_move.data(),
                           {lower.data(), upper.data(), col_move.data(),
                            col_move.data(), size.data()})
        .lowerBound(negligible);
  };

  // min 10 + x + 2 y + z, x + y >= 3, x - z <= 4
  // 0 <= x <= 1000, 1 <= y <= 5, -2 <= z <= 8, where the LP lacks the 1000
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.offset_ = 10;
  lp.col_cost_ = {1, 2, 1};
  lp.col_lower_ = {0, 1, -2};
  lp.col_upper_ = {kHighsInf, 5, 8};
  lp.row_lower_ = {3, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, -1};
  global_lower = {0, 1, -2};
  global_upper = {1000, 5, 8};
  row_move = {0, 0};
  col_move = {0, 0, 0};
  setup();
  REQUIRE(quick.usable());
  auto requireNear = [&](const std::vector<double>& multipliers,
                         const double expected) {
    const double bound = quickBound(multipliers, 1e-6);
    REQUIRE(bound <= expected);
    REQUIRE(bound > expected - 1e-9);
    REQUIRE(bound <= fullBound(multipliers, 1e-6));
  };
  requireNear({1, -0.5}, 11);
  // The first row has no upper side, so its multiplier does not count
  requireNear({-1, -0.5}, 9);
  REQUIRE(quickBound({1, std::nan("")}, 1e-6) == -kHighsInf);
  REQUIRE(quickBound({1, -kHighsInf}, 1e-6) == -kHighsInf);
  // The costs can change while the rows stay as they are. The reduced costs are
  // -1e9 and 1, and the terms 10 + 3 - 1e12 + 1 - 2
  lp.col_cost_ = {1 - 1e9, 2, 1};
  double bound = quickBound({1, 0}, 1e-6);
  REQUIRE(bound <= fullBound({1, 0}, 1e-6));
  REQUIRE(bound > 12 - 1e12 - 1);
  lp.col_cost_ = {1, 2, 1};
  // A charge counts in full if it is not negligible: 0.5 for x and z each
  col_move = {1e-3, 0, 1e-3};
  setup();
  REQUIRE(quickBound({1, -0.5}, 1e-2) > 11 - 1e-9);
  REQUIRE(quickBound({1, -0.5}, 1e-4) < 11 - 1e-3);
  REQUIRE(quickBound({1, -0.5}, 1e-4) > 11 - 1.001e-3);
  // The move of a row can be what makes it count
  row_move[0] = 1e-9;
  setup();
  REQUIRE(quickBound({1, -0.5}, 1e-3 + 5e-10) < 11 - 1e-3);
  REQUIRE(quickBound({1, -0.5}, 1e-3 + 5e-10) <=
          fullBound({1, -0.5}, 1e-3 + 5e-10));
  REQUIRE(quickBound({1, -0.5}, 1e-3 + 5e-9) > 11 - 1e-6);
  row_move[0] = 0;
  setup();
  // Another domain can have bounds that the setup does not cover
  global_upper[0] = 2000;
  REQUIRE(quickBound({1, -0.5}, 1e-6) == -kHighsInf);
  setup();
  REQUIRE(quickBound({1, -0.5}, 1e-2) > 11 - 1e-9);
  global_upper[0] = kHighsInf;
  REQUIRE(quickBound({1, -0.5}, 1e-6) == -kHighsInf);
  setup();
  REQUIRE(!quick.usable());
  REQUIRE(quickBound({1, -0.5}, 1e-6) == -kHighsInf);

  // Sizes from 1e-6 to 1e6 in one LP, and terms that cancel
  HighsRandom random(1);
  auto draw = [&]() {
    const double size = std::pow(10.0, random.real(-6, 6));
    return random.integer(2) == 0 ? size : -size;
  };
  for (HighsInt test = 0; test != 300; ++test) {
    lp = HighsLp();
    lp.num_col_ = 1 + random.integer(200);
    lp.num_row_ = 1 + random.integer(30);
    lp.offset_ = draw();
    std::vector<double> multipliers;
    row_move.clear();
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      multipliers.push_back(random.integer(4) == 0 ? 0 : draw());
      const double side = draw();
      const HighsInt kind = random.integer(3);
      lp.row_lower_.push_back(kind == 0 ? -kHighsInf : side);
      lp.row_upper_.push_back(kind == 1 ? kHighsInf : side);
      row_move.push_back(1e-15 * std::fabs(side));
    }
    col_move.clear();
    lp.a_matrix_.start_ = {0};
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      double cost = draw();
      const bool cancels = random.integer(2) == 0;
      if (cancels) cost = 0;
      for (HighsInt i = 0; i != lp.num_row_; ++i) {
        if (random.integer(3) != 0) continue;
        lp.a_matrix_.index_.push_back(i);
        lp.a_matrix_.value_.push_back(draw());
        const double multiplier = multipliers[i];
        const double side =
            multiplier > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
        if (cancels && std::fabs(side) < kHighsInf)
          cost += lp.a_matrix_.value_.back() * multiplier;
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
      lp.col_cost_.push_back(cost);
      const double lower = draw();
      lp.col_lower_.push_back(lower);
      lp.col_upper_.push_back(lower + std::fabs(draw()));
      col_move.push_back(random.integer(2) == 0 ? 0 : 1e-9);
    }
    global_lower = lp.col_lower_;
    global_upper = lp.col_upper_;
    if (random.integer(2) == 0) lp.col_upper_[0] = kHighsInf;
    setup();
    REQUIRE(quick.usable());
    for (const double negligible : {0.0, 1e300}) {
      bound = quickBound(multipliers, negligible);
      const double full = fullBound(multipliers, negligible);
      REQUIRE(bound > -kHighsInf);
      REQUIRE(bound <= full);
    }
  }
}

TEST_CASE("mip-lp-repaired-multipliers", "[highs_test_mip_solver]") {
  // Free columns v, w1 and w2 with w1 = v and w2 = w1, so that v moves both of
  // them. The basis has v at zero
  const double kFree = kHighsInf;
  const HighsBasisStatus at_lower = HighsBasisStatus::kLower;
  const HighsBasisStatus basic = HighsBasisStatus::kBasic;
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {at_lower, HighsBasisStatus::kZero, basic, basic};
  basis.row_status = {at_lower, at_lower, basic};
  auto prove = [&](const HighsLp& lp, const double max_loss,
                   const double time_limit = kHighsInf) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().simplex_iteration_count == 0);
    std::vector<double> lower = lp.col_lower_;
    std::vector<double> upper = lp.col_upper_;
    const std::vector<double> zeros(lp.num_col_);
    const HighsLpProofColumns columns{lower.data(), upper.data(), zeros.data(),
                                      zeros.data(), zeros.data()};
    std::vector<double> multipliers = highs.getSolution().row_dual;
    REQUIRE(proveLp<HighsCDouble>(highs.getLp(), multipliers,
                                  lp.col_cost_.data(), zeros.data(), columns)
                .bound == -kHighsInf);
    // The clock of this MIP stands at zero
    highs.setOptionValue("time_limit", time_limit);
    HighsCallback callback(&highs);
    HighsSolution solution;
    const HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    std::vector<double> row_values;
    std::vector<double> rest = HighsLpRelaxation::repairMultipliers(
        mipsolver, highs, lower, upper, max_loss, false, multipliers,
        row_values);
    return proveLp<HighsCDouble>(highs.getLp(), multipliers,
                                 lp.col_cost_.data(), zeros.data(), columns,
                                 std::move(rest), row_values)
        .bound;
  };
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_lower_ = {1, -kFree, -kFree, -kFree};
  lp.col_upper_ = {1e9, kFree, kFree, kFree};
  lp.row_lower_ = {0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 3, 5, 6};
  lp.a_matrix_.index_ = {2, 0, 2, 0, 1, 1};
  lp.a_matrix_.value_ = {1, -1, 1, 1, -1, 1};
  // Nothing stops v, and the costs of v, w1 and w2 add up to zero but for their
  // rounding to doubles. So the first column alone decides
  const double max_loss = std::numeric_limits<double>::max();
  lp.col_cost_ = {1, -0.3, 1000000.1, -999999.8};
  for (const double loss : {0.0, max_loss})
    REQUIRE(std::fabs(prove(lp, loss) - 1) < 1e-9);
  // A large LP can need many repairs, and none is made after the time limit
  for (const double loss : {0.0, max_loss})
    REQUIRE(prove(lp, loss, 0.0) == -kHighsInf);
  // The same costs with a difference that is no rounding error
  lp.col_cost_[1] = -0.3 + 5e-8;
  for (const double loss : {0.0, max_loss})
    REQUIRE(prove(lp, loss) == -kHighsInf);

  // Now k, the first column, has a cost of -1e-8, which is within the dual
  // tolerance, and -1 <= k + v <= 1000 stops v. Together they move as far as
  // k = 1e9 and v = 1000 - 1e9. So v must not get a bound before k has moved
  lp.col_lower_[0] = 0;
  lp.row_lower_[2] = -1;
  lp.row_upper_[2] = 1000;
  const double slope = std::ldexp(1.0, -40);
  lp.col_cost_ = {-1e-8, -(1 - slope), 1000, -999};
  const double objective = -1e-8 * 1e9 + slope * (1000 - 1e9);
  for (const double loss : {0.0, max_loss}) {
    const double bound = prove(lp, loss);
    REQUIRE(bound <= objective + 1e-6);
    REQUIRE(bound > objective - 1e-3);
  }

  // Now v is basic and k + v <= 1000 is tight. Nothing stops v below that. The
  // multiplier of this row is the sum of the three costs, a rounding error, and
  // it needs the lower side that the row lacks
  lp.col_lower_[0] = 1;
  lp.row_lower_[2] = -kHighsInf;
  lp.col_cost_ = {1, 0.3, -1000000.1, 999999.8};
  basis.col_status = {at_lower, basic, basic, basic};
  basis.row_status = {at_lower, at_lower, HighsBasisStatus::kUpper};
  for (const double loss : {0.0, max_loss})
    REQUIRE(std::fabs(prove(lp, loss) - 1) < 1e-6);
  lp.col_cost_[1] += 5e-8;
  for (const double loss : {0.0, max_loss})
    REQUIRE(prove(lp, loss) == -kHighsInf);

  // w1 = 1000000.1 v, w2 = 999999.8 v and z = w1 - w2, so that z = 0.3 v but
  // for the rounding of the coefficients. That is far above the rounding of the
  // costs, 1 for z and -0.3 for v
  lp = HighsLp();
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, -0.3, 0, 0, 1};
  lp.col_lower_ = {1, -kFree, -kFree, -kFree, -kFree};
  lp.col_upper_ = {1e9, kFree, kFree, kFree, kFree};
  lp.row_lower_ = {0, 0, 0};
  lp.row_upper_ = {0, 0, 0};
  lp.a_matrix_.start_ = {0, 0, 2, 4, 6, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 1, 2, 2};
  lp.a_matrix_.value_ = {-1000000.1, -999999.8, 1, -1, 1, 1, 1};
  basis.col_status = {at_lower, HighsBasisStatus::kZero, basic, basic, basic};
  basis.row_status = {at_lower, at_lower, at_lower};
  for (const double loss : {0.0, max_loss})
    REQUIRE(std::fabs(prove(lp, loss) - 1) < 1e-6);
  lp.col_cost_[1] = -0.3 + 5e-8;
  for (const double loss : {0.0, max_loss})
    REQUIRE(prove(lp, loss) == -kHighsInf);

  // v, k, w1 and w2 with w1 = v, w2 = w1 and v + k <= 1000. The reduced cost of
  // v is a rounding error and nothing stops it on its way down, so its value
  // stands in for a lower bound. Then k, with a cost of -1e-8, moves up to
  // where the row stops it. This gives v a reduced cost of 1e-8, for which its
  // value is no bound: v and k can move on together. Once with v as a column
  // that is not basic, and once with rows that hold v and k at zero from one
  // side
  for (const bool rows : {false, true}) {
    lp = HighsLp();
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.col_cost_ = {-0.7, -1e-8, 1000000.9, -1000000.2};
    lp.col_lower_.assign(4, -kFree);
    lp.col_upper_.assign(4, kFree);
    lp.row_lower_ = {0, 0, -kHighsInf, -kHighsInf, rows ? 0 : -kHighsInf};
    lp.row_upper_ = {0, 0, 1000, rows ? 0 : kHighsInf, kHighsInf};
    lp.a_matrix_.start_ = {0, 3, 5, 7, 8};
    lp.a_matrix_.index_ = {0, 2, 3, 2, 4, 0, 1, 1};
    lp.a_matrix_.value_ = {-1, 1, 1, 1, 1, 1, -1, 1};
    if (rows) {
      basis.col_status = {basic, basic, basic, basic};
      basis.row_status = {at_lower, at_lower, basic, HighsBasisStatus::kUpper,
                          at_lower};
    } else {
      basis.col_status = {HighsBasisStatus::kZero, HighsBasisStatus::kZero,
                          basic, basic};
      basis.row_status = {at_lower, at_lower, basic, basic, basic};
    }
    for (const double loss : {0.0, max_loss})
      REQUIRE(prove(lp, loss) == -kHighsInf);
    // An upper bound of k stops both
    if (!rows) continue;
    lp.col_upper_[1] = 1e6;
    for (const double loss : {0.0, max_loss})
      REQUIRE(std::fabs(prove(lp, loss) + 0.01) < 1e-3);
  }

  // w1 = v, w2 = w1 and k <= v, with k at its upper bound of 1e9 and v there
  // too. The reduced cost of k is about 5e-9, a rounding error of the large
  // costs, and k has no lower bound. All columns at zero are a solution of cost
  // zero. So the value of k can stand in, but its price of about 5 is no part
  // of a lower bound
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {-0.5 + 5e-9, 100000000.5, -100000000, 0};
  lp.col_lower_.assign(4, -kFree);
  lp.col_upper_ = {kFree, kFree, kFree, 1e9};
  lp.row_lower_ = {0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, -1, 1, 1};
  basis.col_status = {basic, basic, basic, HighsBasisStatus::kUpper};
  basis.row_status = {at_lower, at_lower, HighsBasisStatus::kUpper};
  for (const double loss : {0.0, max_loss}) {
    const double bound = prove(lp, loss);
    REQUIRE(bound <= 0);
    REQUIRE(bound > -1e-6);
  }

  // The same with v, w1, w2 and k, and v2, w3 and w4 that move alike, with
  // z + v2 >= 0. The free column z has to enter the basis for that row. The
  // value of k stands in before that. It costs the proof something, and the
  // second look at k must not end the repair
  lp = HighsLp();
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0.6, 9999999.4, -10000000, 0, 5e-9, 10000000, -10000000, 0};
  lp.col_lower_.assign(8, -kFree);
  lp.col_upper_.assign(8, kFree);
  lp.col_upper_[3] = 1e6;
  lp.row_lower_.assign(6, 0);
  lp.row_upper_ = {0, 0, kHighsInf, 0, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6, 8, 10, 11, 12};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2, 3, 5, 3, 4, 4, 5};
  lp.a_matrix_.value_ = {-1, -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1};
  basis.col_status = {basic,
                      basic,
                      basic,
                      HighsBasisStatus::kUpper,
                      basic,
                      basic,
                      HighsBasisStatus::kZero,
                      HighsBasisStatus::kZero};
  basis.row_status = {at_lower, at_lower, at_lower, basic, at_lower, at_lower};
  for (const double loss : {0.0, max_loss}) {
    const double bound = prove(lp, loss);
    REQUIRE(bound <= 0);
    REQUIRE(bound > -1e-6);
  }

  // v again, with q <= 1000 basic and q - v >= 0, whose multiplier of -5e-8
  // needs the upper side that the row lacks. The other columns need an exchange
  // each, and there are at most 50. A proof leaves out the multiplier of the
  // row then, which gives v a reduced cost of 5e-8. The LP is unbounded
  const HighsInt num_exchange = 50;
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {-0.7 + 5e-8, 1000000.9, -1000000.2, -5e-8};
  lp.col_lower_ = {-kFree, -kFree, -kFree, -kFree};
  lp.col_upper_ = {kFree, kFree, kFree, 1000};
  lp.row_lower_ = {0, 0, 0};
  lp.row_upper_ = {0, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, -1, 1, 1};
  basis.col_status = {HighsBasisStatus::kZero, basic, basic, basic};
  basis.row_status = {at_lower, at_lower, at_lower};
  for (HighsInt i = 0; i != num_exchange; ++i) {
    lp.a_matrix_.index_.push_back(lp.num_row_++);
    lp.a_matrix_.value_.push_back(1);
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    ++lp.num_col_;
    lp.col_cost_.push_back(-1e-8);
    lp.col_lower_.push_back(-kFree);
    lp.col_upper_.push_back(kFree);
    lp.row_lower_.push_back(-kHighsInf);
    lp.row_upper_.push_back(1);
    basis.col_status.push_back(HighsBasisStatus::kZero);
    basis.row_status.push_back(basic);
  }
  for (const double loss : {0.0, max_loss})
    REQUIRE(prove(lp, loss) == -kHighsInf);
}

TEST_CASE("mip-final-solution-without-tolerance", "[highs_test_mip_solver]") {
  // The search looks for a solution that is better than the incumbent by 1e-6
  // or more. With the room that bounds have for rounding errors, it found one
  // here that misses a row by 3e-8, and gave 4.250001 and 17.3214275714 as
  // optimal
  auto solve = [](const HighsLp& lp, const std::string& presolve,
                  const HighsInt seed, const double optimum) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", presolve);
    highs.setOptionValue("random_seed", seed);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - optimum) <
            1e-9);
    const HighsSolution& solution = highs.getSolution();
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      REQUIRE(solution.row_value[i] >= lp.row_lower_[i] - 1e-9);
      REQUIRE(solution.row_value[i] <= lp.row_upper_[i] + 1e-9);
    }
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      if (lp.integrality_[i] == HighsVarType::kInteger)
        REQUIRE(fractionality(solution.col_value[i]) < 1e-9);
  };
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = -1;
  lp.col_cost_ = {7, -1};
  lp.col_lower_ = {0, -2};
  lp.col_upper_ = {1, 8};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {0.0078125, -0.1328125};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {-0.109375, -0.1875, 0.09375, 0.03125};
  for (const std::string& presolve : {kHighsOffString, kHighsChooseString})
    for (HighsInt seed = 0; seed != 4; ++seed) solve(lp, presolve, seed, 4.25);

  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  lp.offset_ = -3;
  lp.col_cost_ = {-4, 6, -5, 0};
  lp.col_lower_ = {0, -1, 0, -2};
  lp.col_upper_ = {1, 9, 1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {-0.65625, -kHighsInf, 2.765625, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {-0.28125, -5.5, kHighsInf, -149, 8.5};
  lp.a_matrix_.start_ = {0, 2, 6, 9, 13};
  lp.a_matrix_.index_ = {2, 3, 1, 2, 3, 4, 0, 1, 2, 0, 1, 3, 4};
  lp.a_matrix_.value_ = {0.375, 64,    -4,    0.625, -56, 2, 0.625,
                         8,     -0.75, 1.125, 4,     -56, 7};
  for (const std::string& presolve : {kHighsOffString, kHighsChooseString})
    for (HighsInt seed = 0; seed != 4; ++seed)
      solve(lp, presolve, seed, 485.0 / 28);
}

TEST_CASE("mip-closes-nodes-by-proof", "[highs_test_mip_solver]") {
  // The LPs of these models have bases that are nearly singular. The status and
  // the objective of simplex are then wrong by far more than a tolerance, and
  // HiGHS cut off the optimum
  auto solve = [](const HighsLp& lp, const std::string& presolve,
                  const HighsInt seed, const double optimum,
                  const double tolerance = 1e-6) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("mip_feasibility_tolerance", tolerance);
    highs.setOptionValue("presolve", presolve);
    highs.setOptionValue("random_seed", seed);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    const HighsModelStatus status = highs.getModelStatus();
    const HighsInfo& info = highs.getInfo();
    const double limit = optimum + 1e-5 * std::fabs(optimum);
    REQUIRE((status == HighsModelStatus::kOptimal ||
             status == HighsModelStatus::kUnknown));
    REQUIRE(info.mip_dual_bound <= limit);
    if (status == HighsModelStatus::kOptimal)
      REQUIRE(info.objective_function_value <= limit);
    return status;
  };

  // An equation of the first five columns, and two inequalities almost parallel
  // to it. The optimum is 64, at (0, 3, 3, 2, 1, 2) and zeros. HiGHS ended at
  // 67 or 69 for one random seed in five
  HighsLp lp;
  lp.num_col_ = 10;
  lp.num_row_ = 7;
  lp.col_cost_ = {9, 8, 9, 0, 1, 6, 1, 0, 7, 0};
  lp.col_lower_ = {0, 0,          1,          1,          0,
                   0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {4, 3,         4,         4,         4,
                   4, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(10, HighsVarType::kContinuous);
  std::fill_n(lp.integrality_.begin(), 6, HighsVarType::kInteger);
  lp.row_lower_ = {
      -74.000003202000002, -kHighsInf, -62.500000061900003, 0, 0, 0, 0};
  lp.row_upper_ = {
      -74.000003202000002, -73.999999990000006, kHighsInf, 0, 0, 0, 0};
  lp.a_matrix_.start_ = {0, 3, 6, 9, 12, 15, 16, 18, 20, 22, 24};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
                         0, 1, 2, 2, 3, 4, 3, 4, 5, 6, 5, 6};
  lp.a_matrix_.value_ = {4,     -10,          -10,   -8,          -8,  -7.5,
                         -10,   -9.999999996, -10,   -10.0000016, -10, -10,
                         -2e-9, -2e-9,        -2e-9, 5,           1,   0.6,
                         -1,    0.7,          1,     0.1,         -1,  0.1};
  for (const HighsInt seed : {0, 13})
    REQUIRE(solve(lp, kHighsOffString, seed, 64) == HighsModelStatus::kOptimal);

  // min t - z1 - z2, x = f t, g x >= 0.002 + h t, 3 z1 + 2 z2 <= 4, where h is
  // g f but for a relative difference of 1e-12. The optimum is 4999. The
  // rounding of these numbers to doubles can move it by up to 1, so there can
  // be no proof of an optimum. HiGHS returned 4999.3 as optimal, and the bound
  // of the only node must not get lost
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, -1, -1};
  lp.col_lower_ = {-kHighsInf, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 10000, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {0, 0.0020205, -kHighsInf};
  lp.row_upper_ = {0, kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 2};
  lp.a_matrix_.value_ = {1, 54.168, -7460.563, -404123.7765835959, 3, 2};
  solve(lp, kHighsOffString, 0, 4999);

  // min -z + 7062.87 a - 46.13 b + 7109 c, a + b = 1, c - b = 2, b >= -1e13 and
  // 3 z - a <= 37 with free a, b and c. The costs of a, b and c along the
  // equations add up to 1.1e-13, so the optimum is at b = -1e13, and 1.07 below
  // that of b = -2. In doubles they add up to zero. HiGHS returned 21278.87
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {-1, 7062.87, -46.13, 7109};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {2, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {1, 2, -1e13, -kHighsInf};
  lp.row_upper_ = {1, 2, kHighsInf, 37};
  lp.a_matrix_.start_ = {0, 1, 3, 6, 7};
  lp.a_matrix_.index_ = {3, 0, 3, 0, 1, 2, 1};
  lp.a_matrix_.value_ = {3, 1, -1, 1, -1, 1, 1};
  solve(lp, kHighsOffString, 0, 21277.804185896);

  // The optimum is 2514.32, at (36.12, 81, 57.7, 47, 1, 29). The third row has
  // a range, so its lower side is the upper one less 0.001. That is rounded
  // once more than the upper side, and the multiplier of the row is 1.2e7.
  // HiGHS charged for one rounding and closed the leaf as infeasible. With the
  // default tolerance it finds a point that misses the rows by a little
  lp = HighsLp();
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {6, 19, 8, -1, -4, 12};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {100000, kHighsInf, 1000, 50, 1, 50};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  std::fill_n(lp.integrality_.begin(), 3, HighsVarType::kContinuous);
  lp.row_lower_ = {-kHighsInf, -293671.9201154, 256564.33712 - 0.001,
                   -49378760.0047};
  lp.row_upper_ = {-48945320, -293671.9201154, 256564.33712, kHighsInf};
  lp.a_matrix_.start_ = {0, 4, 7, 10, 14, 15, 19};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 3, 0, 1, 3,
                         0, 1, 2, 3, 2, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-6000,   -36,    0.001, -18000,       -38000,
                         -228,    -38000, 2000,  11.999998,    2000,
                         -954000, -5724,  606.1, -954000.0001, 485.6,
                         -32000,  -192,   7848,  -32000};
  solve(lp, kHighsOffString, 0, 2514.32, 1e-8);

  // min 3.4e7 (1 - x) + z with x, y1 and y2 at most 1, and the row gives
  // z >= 4367 / 1024. Its terms are 4e12, so the LP ends at 4368 / 1024. The
  // errors that do not matter are a part of the objective, and that is 4.26.
  // HiGHS took a part of 3.4e7
  lp = HighsLp();
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.offset_ = 34000000;
  lp.col_cost_ = {0, 0, -34000000, 1};
  lp.col_lower_.assign(4, -kHighsInf);
  lp.col_upper_ = {1, 1, 1, kHighsInf};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.row_lower_ = {8796093023529 + 356.0 / 1024};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {4398046511567 + 1015.0 / 1024,
                         4398046511957 + 94.0 / 1024, 1};
  solve(lp, kHighsOffString, 0, 4367.0 / 1024);
}

TEST_CASE("mip-leaf-lp-fails-without-scaling", "[highs_test_mip_solver]") {
  // The first three rows give v, x and w the value 0 if a = 0, and there is no
  // solution with a = 1. The last row minus 24 times the fourth one is then
  // 0.0000584 d >= 0.0000584 with rounding errors far below that, so d = 1. The
  // LP with a = d = 0 misses the last row by 0.0000584. Simplex can't tell that
  // from an error. It solved this LP again without scaling, and ended with a
  // violation of 1.8e13 that proves nothing
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {6, 0, 0, 0, 2, -6, -6, 1};
  lp.col_lower_ = {0, -897185678027, -235511240482, -30542864001, 0, 0, 0, 0};
  lp.col_upper_ = {1, 897185678027, 235511240482, 30542864001, 1, 1,
                   1, 1075941800};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  for (const HighsInt col : {1, 2, 3, 7})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, 0, 0, -182656568, -4383757631.9999416};
  lp.row_upper_ = {0, 0, 0, -182656568, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 3, 5, 8, 10, 12, 14, 16};
  lp.a_matrix_.index_ = {0, 0, 1, 1, 2, 2, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4};
  lp.a_matrix_.value_ = {-35046315547.9078125,
                         // v, x and w
                         0.078125, -2.1, -8, -16.6, 128, 24.8, 595.2,
                         // b, c, d and y
                         1500695200, 36016684800, 4303767200, 103290412800,
                         -624625040, -14991000959.9999416, -8, -192};
  checkOptimum(lp, kHighsOffString, 132340837);
}

TEST_CASE("mip-solution-of-lp-of-model", "[highs_test_mip_solver]") {
  // -4 z = -26376 - 9 x gives z = 6594 for x = 0. The last row has the side
  // -9432076.10004146 + 9432076.1, whose rounding error is 1e-9. So 0.00000009
  // y
  // >= 0.000000005 z + 0.00004146 leaves an error of 0.01 in y, and no solution
  // of an LP with that row was proven to be optimal
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 8000, 8000};
  lp.integrality_.assign(3, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {-26376, -35258.2646, -9432076.10004146};
  lp.row_upper_ = {-26376, -25571, -9432076.10004146 + 9432076.1};
  lp.a_matrix_.start_ = {0, 2, 4, 7};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {9, -5000, -7, -0.00000009, -4, -3, 0.000000005};
  checkOptimum(lp, kHighsOffString, 827, false, 0.03);

  // -7 a + 1e-11 b = -20.9999999999 and b <= 10, so the optimum is b = 10 with
  // a = 3. An error of 4e-15 in the side changes b by 0.0004
  lp = HighsLp();
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0, 0, -1};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 3, 1, 1, 1, 10};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, -20.9999999999};
  lp.row_upper_ = {0.00001, -20.9999999999};
  lp.a_matrix_.start_ = {0, 0, 1, 1, 1, 1, 3};
  lp.a_matrix_.index_ = {1, 0, 1};
  lp.a_matrix_.value_ = {-7, 0.000001, 1e-11};
  checkOptimum(lp, kHighsOffString, -10);

  // The terms of the first row are 2e8, and their rounding errors are more than
  // the tolerance in the column with the coefficient -0.05. No solution of the
  // LP was good enough, and the search ended with one that is worse by 8
  lp = HighsLp();
  lp.num_col_ = 11;
  lp.num_row_ = 9;
  lp.col_cost_ = {-9, 8, 0, 0, 0, 0, 0, 0, 0, 0, -8};
  lp.col_lower_.assign(11, 0);
  lp.col_lower_[2] = 8974;
  lp.col_upper_ = {2, 10000, 8974, 100, 100, 10, 100, 10, 1000, 100, 50};
  lp.integrality_.assign(11, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 1, 2, 10})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {-270.55, 369.88, -567.4,     26,        -258.9,
                   236.67,  2030,   -kHighsInf, -kHighsInf};
  lp.row_upper_ = {-270.55, 369.88, -567.4, 26,    -258.9,
                   236.67,  2030,   235,    -26892};
  lp.a_matrix_.start_ = {0, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24};
  lp.a_matrix_.index_ = {0, 2, 5, 6, 8, 0, 0, 8, 0, 1, 1, 2,
                         2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8};
  lp.a_matrix_.value_ = {8,     -10.8, 3,   3.7, -9, 42188.9, -24592.2, -3,
                         -0.05, 4,     1.1, -8,  -1, -7,      1,        -8,
                         1,     -0.3,  0.6, 5,   1,  5,       1,        3};
  checkOptimum(lp, kHighsOffString, 41768);

  // This is infeasible: the first row needs y = -1 and z = -1.2e9, and then x
  // is -133333.3335 in the second one. With x = -133334 and z = -1.2e9 + 0.0004
  // the first row is missed by 2e-14 only, so HiGHS can also return that point.
  // The LP proves nothing, and the search went on through the values of x,
  // which has no lower bound
  lp = HighsLp();
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_.assign(3, 0);
  lp.col_lower_ = {-kHighsInf, -1, -1200000000};
  lp.col_upper_ = {50000, 5, 1200000000};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {-2.0594, 60000004.000000005};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 1, 2, 4};
  lp.a_matrix_.index_ = {1, 0, 0, 1};
  lp.a_matrix_.value_ = {-0.00003, 2, 4.95e-11, -0.05};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE((h.getModelStatus() == HighsModelStatus::kInfeasible ||
           h.getModelStatus() == HighsModelStatus::kOptimal));

  // Here simplex ends at an LP solution with an objective of 17763, which
  // misses the first row by 2e-8 only
  lp = HighsLp();
  lp.num_col_ = 9;
  lp.num_row_ = 9;
  lp.col_cost_ = {12, -6, -5, 15, 5, -2, 16, 7, 13};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {1, 100, 1000, 1000, 10, 100, 1000, 1000, 10};
  lp.integrality_.assign(9, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 1, 2, 8})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {10.936,     -3439.1375, -2196.5, 412.573,  4709.94,
                   -kHighsInf, -kHighsInf, -3.386,  -31700.22};
  lp.row_upper_ = {10.936,   -3439.1375, -2196.5,   412.573,  4709.94,
                   2620.612, 1791.33,    kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 9, 11, 13, 15, 18, 21, 23, 25};
  lp.a_matrix_.index_ = {0, 1, 3, 1, 3, 4, 5, 6, 8, 2, 8, 0, 1,
                         1, 2, 2, 3, 7, 3, 4, 6, 4, 5, 5, 7};
  lp.a_matrix_.value_ = {12,    -9.087, -0.47, -10,  4,      2,      5,
                         7,     -690,   -3,    -10,  -0.002, -5.859, 4.925,
                         7,     4,      70,    -1,   -0.009, 6,      2,
                         0.005, 4.499,  350,   0.547};
  checkOptimum(lp, kHighsOffString, 19146.5, false, 0.01);

  // 29 y + 9e-11 z = 8.7 and -56.4 y + 4e-12 z <= -16.92, so y = 0.3 and z = 0.
  // With z = 12 the first row is missed by 1.1e-9 and the objective is -45.9.
  // Simplex can't tell whether the LP of the steps from there is optimal, and
  // so that point did not count, although the duals prove -45.9
  lp = HighsLp();
  lp.num_col_ = 13;
  lp.num_row_ = 4;
  lp.col_cost_.assign(13, 0);
  lp.col_cost_[0] = 7;
  lp.col_cost_[1] = -4;
  lp.col_lower_.assign(13, 0);
  lp.col_upper_.assign(13, 1);
  lp.col_upper_[1] = 40;
  lp.integrality_.assign(13, HighsVarType::kInteger);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {-1.20000000015, -kHighsInf, 8.7, 5582};
  lp.row_upper_ = {kHighsInf, -16.92, 8.7, 5582};
  lp.a_matrix_.start_ = {0, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3};
  lp.a_matrix_.value_ = {-0.0000000005, -56.4, 29,  -0.1, 4e-12, 9e-11,
                         602,           539,   69,  663,  514,   932,
                         535,           828,   448, 238,  749};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value > -45.9 - 1e-4);
  REQUIRE(h.getInfo().objective_function_value < 2.1 + 1e-4);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-unbounded-by-proven-ray", "[highs_test_mip_solver]") {
  // min 7 z + b, a = b, 0.3 a + 0.001 z = 0.299999999998 b with z binary and
  // free a and b. With z = 1 the last two are -0.001 / 2e-12, and nothing else
  // stops them. The basis with a and b is nearly singular, simplex took them
  // for a ray, and HiGHS returned "Unbounded"
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {7, 0, 1};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {0, 0};
  lp.row_upper_ = {0, 0};
  lp.a_matrix_.start_ = {0, 1, 3, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {0.001, 1, 0.3, -1, -0.299999999998};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() != HighsStatus::kError);
  HighsModelStatus status = highs.getModelStatus();
  REQUIRE(status != HighsModelStatus::kUnbounded);
  REQUIRE(status != HighsModelStatus::kUnboundedOrInfeasible);
  REQUIRE(highs.getInfo().mip_dual_bound <= -499997176.088);

  // Rays that keep to the rows but for the rounding errors of simplex. They
  // change the last row by 2e-11, where the terms are 68
  lp.col_cost_ = {9, 1, -5};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {-3, -6, kHighsInf};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.num_row_ = 4;
  lp.row_lower_ = {8331.383, -kHighsInf, 41307.54, -39036.501};
  lp.row_upper_ = {kHighsInf, 70.8465, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 4, 7, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-1831.2, 956.82, -8851.4, -51.264, -94.153, -638.78,
                         9.6595,  63.095, 9.3495,  844.42,  -5596.8};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() != HighsStatus::kError);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);

  // The first column has two bounds and is basic. Its entry in the ray is 1e-15
  // instead of zero
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {-2, -4, -2, -7, -4, 7, 6};
  lp.col_lower_ = {-6.494, -2, -3.835, 8.521, -kHighsInf, -kHighsInf, -9};
  lp.col_upper_ = {-2.494,    kHighsInf, 5.165,    kHighsInf,
                   kHighsInf, -7.13,     kHighsInf};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[1] = lp.integrality_[6] = HighsVarType::kInteger;
  lp.row_lower_ = {-1919.057865, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {-1913.057865, -663.4832235, -100088.5671484, -4047.527334};
  lp.a_matrix_.start_ = {0, 2, 4, 7, 10, 11, 12, 13};
  lp.a_matrix_.index_ = {0, 2, 2, 3, 0, 1, 2, 1, 2, 3, 3, 3, 2};
  lp.a_matrix_.value_ = {310.65, 1.7586, 350.64,  -71.732, -56.841,
                         340.82, 9617.8, -4.7035, -9747.8, 28.426,
                         361.63, 492.46, -148.2};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() != HighsStatus::kError);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);

  // Entries that are zero in the exact ray were left as rounding errors. The
  // correction of the rows balanced them with the large entries, and then they
  // were dropped. HiGHS returned "Unknown"
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.col_cost_ = {-0.000442, 4.61, -9410, -2540, -3.06, -0.0209};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_.assign(6, kHighsInf);
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[2] = lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {20.3, 291, -kHighsInf, -0.535, 0.000209, 0.00182};
  lp.row_upper_ = {kHighsInf, 291, -2910, -0.535, kHighsInf, 0.00182};
  lp.a_matrix_.start_ = {0, 3, 6, 10, 14, 19, 23};
  lp.a_matrix_.index_ = {0, 1, 3, 0, 3, 5, 1, 3, 4, 5, 0, 1,
                         3, 4, 0, 2, 3, 4, 5, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {1.23,
                         0.00616,
                         -17.6,
                         0.246,
                         1360,
                         -729,
                         0.167,
                         35.3,
                         164,
                         0.329,
                         4.63,
                         -0.591,
                         -0.921441260745,
                         0.00422,
                         -1.29,
                         -3.7,
                         -1.53,
                         0.00842,
                         -549,
                         2.3186594564,
                         -0.107,
                         0.425,
                         -0.0339432616082};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() != HighsStatus::kError);
  status = highs.getModelStatus();
  REQUIRE((status == HighsModelStatus::kUnbounded ||
           status == HighsModelStatus::kUnboundedOrInfeasible));

  // Rows without nonzeros. HiGHS solves such an LP without simplex
  for (const double side : {5.0, -5.0}) {
    lp = HighsLp();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = {-1};
    lp.col_lower_ = {0};
    lp.col_upper_ = {kHighsInf};
    lp.integrality_ = {HighsVarType::kInteger};
    lp.row_lower_ = {-kHighsInf};
    lp.row_upper_ = {side};
    lp.a_matrix_.start_ = {0, 0};
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == (side > 0
                                           ? HighsModelStatus::kUnbounded
                                           : HighsModelStatus::kInfeasible));
  }
}

TEST_CASE("side-that-is-no-double-cancels", "[highs_test_mip_solver]") {
  // Presolve allows for the rounding error of sides that are no doubles. Then a
  // redundant row stays, its side of 3e10 cancels when a column is substituted,
  // and coefficients of the size of the rounding error are left. Presolve used
  // to fix integer columns with them
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  SECTION("lost optimum") {
    // at the optimum x1 = 1, x5 = 581.25 and x4 = 0.39125
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = {1, 0, 0, 0, 1, -1};
    lp.col_lower_ = {0, 0, 0, 0, 0, 386.75};
    lp.col_upper_ = {1, 1, 1, 1, 1, 775.75};
    lp.integrality_.assign(6, HighsVarType::kInteger);
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = {6.565, -509.666666615, -kHighsInf};
    lp.row_upper_ = {kHighsInf, -509.666666615, 28777429162.0425};
    lp.a_matrix_.start_ = {0, 3, 6, 8};
    lp.a_matrix_.index_ = {0, 3, 4, 1, 2, 5, 0, 5};
    lp.a_matrix_.value_ = {3, 5, 4, 7, -2, -0.8888888888, -7, 49509555.5476};
    checkOptimumOfPresolve(lp, -580.85875, false, 1e-4);
  }

  SECTION("called infeasible") {
    // x = (1, 0, 0, 1, 1, 1, 1, -2, 431.25) is optimal
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    lp.col_cost_ = {0, 0, 0.02, 0.02, 0.02, 0, 0, 0.03, 7};
    lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, -2, 0};
    lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 4, 1725};
    lp.integrality_.assign(9, HighsVarType::kInteger);
    lp.integrality_[8] = HighsVarType::kContinuous;
    lp.row_lower_ = {-kHighsInf, -kHighsInf, -64706076.26120001,
                     -23370038802.13842, -kHighsInf};
    lp.row_upper_ = {309.41817, -13724481503.923292, -64706076.26120001,
                     kHighsInf, 23360857002.15237};
    lp.a_matrix_.start_ = {0, 4, 9, 15, 18, 24};
    lp.a_matrix_.index_ = {1, 4, 6, 7, 0, 1, 4, 5, 8, 0, 3, 4,
                           5, 6, 8, 3, 7, 8, 1, 3, 4, 5, 7, 8};
    lp.a_matrix_.value_ = {
        85.91,   65.317,         54.681,        15.418,        6.648,
        -1.77,   78.777,         48.949,        -31861012.572, -72.192,
        -13.638, -83.831,        -97.449,       -64706384.1512, 1.3333333333,
        -3.737e-05, 9.142e-05,   -54191394.3238, 1.5,          -1.6,
        0.75,    -7473,          -1.2857142857, 54076575.8934};
    checkOptimumOfPresolve(lp, 3018.73, false, 1e-4);
  }
}

TEST_CASE("mip-restart-bound-near-objective-step", "[highs_test_mip_solver]") {
  // min 1.351 y + 5.7 z + 0.56 b - 56.887708 with 2 y + 1e5 z >= 9.4, almost the
  // same row again, and an equation in b and ten more binary columns. At the
  // optimum b = 0, y = 0 and z = 9.4e-5. After a restart the objective is a
  // multiple of 0.56, and presolve has fixed z a little lower. So the lower
  // bound from before the restart was 5e-15 above the limit for b = 0, and the
  // search ended with b = 1
  HighsLp lp;
  lp.num_col_ = 13;
  lp.num_row_ = 3;
  lp.offset_ = -56.887708;
  lp.col_cost_ = {1.351, 5.7, 0, 0, 0, 0, 0.56, 0, 0, 0, 0, 0, 0};
  lp.col_lower_.assign(13, 0);
  lp.col_upper_ = {5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(13, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {9.4, 838, 9.398995};
  lp.row_upper_ = {kHighsInf, 838, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 13, 15};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1};
  lp.a_matrix_.value_ = {2,   100000, 52, 58,  66,  126,      178,   118,
                         182, 84,     198, 154, 134, 1.999999, 100000};
  for (int seed = 0; seed < 20; seed++) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 56.8871722) <
            1e-5);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-restart-reduces-to-empty-with-open-gap",
          "[highs_test_mip_solver]") {
  // The search gives up leaves with a bound of -32363948, because the LP solver
  // can't solve their LPs. Then it restarts, and presolve reduces what is left
  // to empty. HiGHS returned the optimum of -102013511 as optimal, but with the
  // dual bound of the leaves
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 9;
  lp.num_row_ = 6;
  lp.col_cost_ = {3, 0, 0, 0, 0, 1, -1, -1, -1};
  lp.col_lower_ = {-1, -5508323428, -189348617837, -10603522599, -99408025,
                   -1, 0,           -1,            0};
  lp.col_upper_ = {0, 5508323428, 189348617837, 10603522599, 99408025, 0, 1, 0,
                   942662300};
  lp.integrality_ = {
      HighsVarType::kInteger,    HighsVarType::kContinuous,
      HighsVarType::kContinuous, HighsVarType::kContinuous,
      HighsVarType::kContinuous, HighsVarType::kInteger,
      HighsVarType::kInteger,    HighsVarType::kInteger,
      HighsVarType::kInteger};
  lp.row_lower_ = {0, 0, 0, 0, 1394404.3125, -17134440191.999919744};
  lp.row_upper_ = {0, 0, 0, 0, 1394404.3125, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 13, 18};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {70506539877.904,
                         25.6,
                         -176,
                         5.12,
                         0.448,
                         -8,
                         0.00375,
                         0.4,
                         -0.06875,
                         -58916393.75,
                         -2638363.75,
                         -10408612.5,
                         -0.0625,
                         844.8,
                         723964646400,
                         32420213760,
                         127901030399.999919744,
                         768};
  for (int seed = 0; seed < 10; seed++) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_heuristic_run_feasibility_jump", false) ==
            HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 102013511) < 1);
    // The optimum misses the last row by 4e-6, a rounding error of its terms.
    // The LP solver finds no move to a solution that meets it, so HiGHS may
    // have no proof
    if (h.getModelStatus() == HighsModelStatus::kUnknown) {
      REQUIRE(h.getInfo().mip_dual_bound > -102013512);
    } else {
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 102013511) < 1);
    }
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-restart-keeps-unproven-bound", "[highs_test_mip_solver]") {
  // With s = 1 this is the last model above: its optimum of 4999 has no proof,
  // so the search has to give up leaves. With s = 0 it is three equations of
  // binary columns at a cost of 4998.9, which have no solution, and a tree that
  // is large enough for a restart.
  //
  // Once the leaves with s = 1 are given up, all open nodes have s = 0. That
  // gets into the global domain, and a restart leaves out s = 1. HiGHS then
  // returned 4999.3 as optimal
  const HighsInt num_binary = 17;
  const HighsInt num_equation = 3;
  HighsLp lp;
  lp.num_col_ = 5 + num_binary;
  lp.num_row_ = 6 + num_equation;
  lp.offset_ = 4998.9;
  // Columns s, x, t, z1 and z2, rows x = f t, g x >= 0.0020205 s + h t,
  // 3 z1 + 2 z2 <= 4 s, t <= 10000 s, z1 <= s and z2 <= s
  lp.col_cost_ = {-4998.9, 0, 1, -1, -1};
  lp.col_cost_.resize(lp.num_col_, 0);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_lower_[1] = -kHighsInf;
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.col_upper_[1] = kHighsInf;
  lp.col_upper_[2] = 10000;
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.integrality_[1] = lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, 0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {0, kHighsInf, 0, 0, 0, 0};
  std::vector<std::vector<double>> weights(num_equation);
  std::vector<double> sides;
  HighsInt draw = 1;
  for (std::vector<double>& row : weights) {
    HighsInt sum = 0;
    for (HighsInt j = 0; j != num_binary; ++j) {
      draw = draw * 75 % 65537;
      row.push_back(1 + draw % 99);
      sum += 1 + draw % 99;
    }
    sides.push_back(sum / 2);
  }
  // The equations have the side times 1 - s
  lp.row_lower_.insert(lp.row_lower_.end(), sides.begin(), sides.end());
  lp.row_upper_.insert(lp.row_upper_.end(), sides.begin(), sides.end());
  auto add = [&](const HighsInt row, const double value) {
    lp.a_matrix_.index_.push_back(row);
    lp.a_matrix_.value_.push_back(value);
  };
  auto endCol = [&]() {
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  add(1, -0.0020205);
  add(2, -4);
  add(3, -10000);
  add(4, -1);
  add(5, -1);
  for (HighsInt i = 0; i != num_equation; ++i) add(6 + i, sides[i]);
  endCol();
  add(0, 1);
  add(1, 54.168);
  endCol();
  add(0, -7460.563);
  add(1, -404123.7765835959);
  add(3, 1);
  endCol();
  add(2, 3);
  add(4, 1);
  endCol();
  add(2, 2);
  add(5, 1);
  endCol();
  for (HighsInt j = 0; j != num_binary; ++j) {
    for (HighsInt i = 0; i != num_equation; ++i) add(6 + i, weights[i][j]);
    endCol();
  }
  for (const double min_estimates : {2.0, 3.0, 5.0}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    // Restart once, after some 100 nodes for each estimate
    highs.setOptionValue("mip_restart_tree_size_factor", 0.0);
    highs.setOptionValue("mip_restart_tree_gap_reduction", 1e9);
    highs.setOptionValue("mip_restart_tree_min_estimates", min_estimates);
    highs.setOptionValue("mip_restart_tree_growth", 1000.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    // The rounding errors of f, g, h and the coefficient of x change t by up to
    // 1.6, and the LP of the model itself can have a solution that proves the
    // optimum up to that
    REQUIRE((highs.getModelStatus() == HighsModelStatus::kOptimal ||
             highs.getModelStatus() == HighsModelStatus::kUnknown));
    REQUIRE(highs.getInfo().mip_dual_bound <= 4999 + 0.05);
    if (highs.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(highs.getInfo().objective_function_value >= 4997.3);
  }
}

TEST_CASE("mip-rounded-solution-that-needs-room", "[highs_test_mip_solver]") {
  auto solve = [&](const HighsLp& lp, const double optimum,
                   const HighsInt threads = 0) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString})
      for (HighsInt seed = 0; seed < 3; seed++) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("random_seed", seed);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("mip_rel_gap", 0.0);
        h.setOptionValue("mip_abs_gap", 0.0);
        h.setOptionValue("threads", threads);
        REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        if (optimum == kHighsInf) {
          REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
        } else {
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
                  1e-6 * std::fabs(optimum));
        }
        h.resetThreadScheduler(true);
      }
  };

  // The sides are up to 5e11, and those of the equation in decimals are up to
  // 4e-6 from their doubles. The search finds a solution within the tolerances.
  // With exact integers it is the optimum in decimals, but misses the equation
  // of the doubles by 7.6e-6. HiGHS returned that point as an unknown result.
  // The reader of a file says that it has rounded the decimals
  HighsLp lp;
  lp.has_rounded_numbers_ = true;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.offset_ = -746.1;
  lp.col_cost_ = {-5, -8, -3, -1, -9, -75, 0.4, 0.9};
  lp.col_lower_ = {0, -1, -251, 0, 0, -1, 0, -1000000001};
  lp.col_upper_ = {1, 0, -250, 1, 1, 0, 30000000000, -1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {47194596367.8119999, 56934095785.6000009, -58732009853.52,
                   -18282008893.81, -485032740109.105};
  lp.row_upper_ = {kHighsInf, kHighsInf, -58732009853.52, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 4, 6, 9, 13, 17, 22, 25, 27};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 0, 3, 0, 1, 4, 0, 1, 2, 4, 0,
                         1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {30,     -500000, -9400,  -8200, 0.078,  -1600, 600000,
                         4.4,    9.2,     -0.006, 0.07,  470000, 0.22,  -5.1,
                         -8,     0.08,    -7300,  -0.19, 6,      -5900, -0.19,
                         -0.095, 7.9,     9.5,    -9.8,  98,     2600};
  solve(lp, 2229329263);

  // An LP solution of -49 is integral up to 1.5e-8. With exact integers it
  // misses a row by more than the tolerance, so the optimum is -47. HiGHS found
  // that without presolve, but kept -49 as the dual bound. With more threads the
  // LP solution itself is the answer, since it is within the tolerances
  lp = HighsLp();
  lp.num_col_ = 10;
  lp.num_row_ = 3;
  lp.offset_ = -5263257;
  lp.col_cost_ = {7, 12, 6, -2, 15, 9, 4, -12, -2, -4};
  lp.col_lower_ = {-1, -1, 396273, -1, 0, -7, 0, -1, -1, -721411};
  lp.col_upper_ = {0, 0, 396275, 0, 1, -6, 1, 0, 0, -721410};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {4689173645.80009, -4971936775168.001 - 8700460.5,
                   -157111643.543 - 19251.589};
  lp.row_upper_ = {kHighsInf, -4971936775168.001, -157111643.543};
  lp.a_matrix_.start_ = {0, 3, 5, 8, 10, 12, 14, 16, 19, 22, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2, 0, 1, 2, 0, 1, 0, 1, 0,
                         1, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {5206.2,  -200133,   -3400.969, 535.3,    -700.158,
                         3931.6,  -4900650,  -2400.606, -846.6,   100371,
                         5295.9,  -2400613,  3338.1,    -5800307, 3390.1,
                         3300057, 2358.6,    -4600628,  3300.284, 302.6,
                         -200963, -5500.454, -4340.4,   4200070,  -1100.878};
  solve(lp, -47, 1);

  // No integers meet all rows. The best ones miss a row by 1.8e-6, which is
  // more than the tolerance and what the decimals lose as doubles. HiGHS
  // returned such a point as an unknown result
  lp = HighsLp();
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.offset_ = 50776379;
  lp.col_cost_ = {1, 4, -7, -131, 8};
  lp.col_lower_ = {0, 0, -1, 387606, 0};
  lp.col_upper_ = {1, 3, 0, 387607, 30000000000};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {235906250.4000018, -kHighsInf};
  lp.row_upper_ = {235906250.4000018, -34914125663.2000018};
  lp.a_matrix_.start_ = {0, 1, 3, 3, 3, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-8000, -4.1, 2.8, 0.5, -74};
  solve(lp, kHighsInf);

  // No solution, and only the ray of an LP proves it, because the best integers
  // leave two continuous columns
  lp = HighsLp();
  lp.num_col_ = 6;
  lp.num_row_ = 9;
  lp.col_cost_ = {6, -230, -724, 6, 0.2, -1};
  lp.col_lower_ = {-1, -1, 0, -6, -kHighsInf, -30000000000};
  lp.col_upper_ = {0, 0, 1, 0, kHighsInf, 0};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf,
                   594454529.84,
                   -656217000.0000024,
                   -100000,
                   1226073446266,
                   -kHighsInf,
                   19729917527529,
                   34,
                   0};
  lp.row_upper_ = {-5245389.094,  594454529.84,  -656217000.0000024, kHighsInf,
                   1226073446266, 12683518419.5, 19729917527529,     34,
                   kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 8, 14, 18, 23, 26};
  lp.a_matrix_.index_ = {0, 1, 7, 0, 1, 4, 6, 7, 0, 1, 2, 5, 6,
                         7, 0, 1, 5, 7, 0, 1, 2, 3, 8, 4, 5, 6};
  lp.a_matrix_.value_ = {-4400, 0.83,  -20,  53, 870, 92,    71,    -10,  -30,
                         -570,  5.3,   70,   90, 25,  0.094, -0.67, -8.9, -4,
                         68,    -7700, 8500, 1,  -1,  -87,   -0.9,  -1400};
  solve(lp, kHighsInf);

  // (282869192542, 40409884648) meets all rows in decimals, but misses the
  // doubles. A ray that left out the reading errors of the columns without a
  // bound closed its node. The one solution that was left needs the room and
  // has other integers. That none has those doesn't make the model infeasible.
  // Now the node stays open, and the search goes through its integers without
  // end. The wrong proofs ended it in 11003 nodes
  lp = HighsLp();
  lp.has_rounded_numbers_ = true;
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {4228993959.816, -384.2680449464, -kHighsInf,
                   -2182184.422816};
  lp.row_upper_ = {kHighsInf, -384.2680449464, -2047.608901408,
                   -2182184.422816};
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {758712173,      -68.7591607,     -368.374740,
                         -417577.250,    -5310985211.008, 481.3141249007,
                         2578.623180004, 2923040.750008};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_max_nodes", 12000);
  h.setOptionValue("threads", 1);
  REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  h.resetThreadScheduler(true);

  // (-742430384131, 742430384124) meets all rows in decimals. The solution at
  // -742355456542 meets the doubles only with room for the reading errors, so
  // it is no optimum
  lp.col_cost_ = {1, 0};
  lp.row_lower_ = {5403019.941917116, -kHighsInf, -6776732.569672372,
                   4904254.112512884};
  lp.row_upper_ = {kHighsInf, -4860.862330456496, -6776732.569672372,
                   4904254.112512884};
  lp.a_matrix_.value_ = {-770905.43978,    694.12751556,      967786.46836,
                         -701562.28371,    -770905.439779991, 694.127515559996,
                         967786.468359997, -701562.283710009};
  REQUIRE(passOrRead(h, lp) == HighsStatus::kOk);
  h.run();
  REQUIRE((h.getModelStatus() != HighsModelStatus::kOptimal ||
           h.getInfo().objective_function_value < -742430384130.0));
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-start-over-with-late-solution", "[highs_test_mip_solver]") {
  // Items go into bins with a limit each, and no bin may weigh more than the
  // next. Each item is worth 10, and nine fit. The root restarts before it has
  // a solution of 80. That leaves one objective value to exclude, so the root
  // starts again from the original model, once
  const std::vector<HighsInt> limit = {14, 9, 20, 20, 14, 24};
  const std::vector<std::vector<HighsInt>> weight = {
      {9, 8, 13, 4, 13, 13},  {11, 3, 13, 6, 12, 5}, {11, 3, 13, 11, 4, 8},
      {9, 10, 7, 11, 14, 10}, {9, 13, 7, 14, 5, 4},  {3, 7, 6, 9, 7, 6},
      {7, 11, 9, 13, 6, 5},   {3, 6, 3, 3, 10, 9},   {4, 11, 14, 14, 10, 5}};
  const HighsInt num_item = weight.size();
  const HighsInt num_bin = limit.size();
  HighsLp lp;
  lp.num_col_ = num_item * num_bin;
  lp.num_row_ = num_item + 2 * num_bin - 1;
  lp.col_cost_.assign(lp.num_col_, -10);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_.assign(lp.num_row_, -kHighsInf);
  lp.row_upper_.assign(num_item, 1);
  lp.row_upper_.insert(lp.row_upper_.end(), limit.begin(), limit.end());
  lp.row_upper_.resize(lp.num_row_, 0);
  lp.a_matrix_.start_ = {0};
  for (HighsInt i = 0; i != num_item; ++i)
    for (HighsInt j = 0; j != num_bin; ++j) {
      auto add = [&](const HighsInt row, const HighsInt value) {
        lp.a_matrix_.index_.push_back(row);
        lp.a_matrix_.value_.push_back(value);
      };
      add(i, 1);
      add(num_item + j, weight[i][j]);
      if (j != num_bin - 1) add(num_item + num_bin + j, -weight[i][j]);
      if (j != 0) add(num_item + num_bin + j - 1, weight[i][j]);
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
  // An earlier case can have left its threads running
  Highs::resetThreadScheduler(true);
  for (const HighsInt threads : {1, 8}) {
    Highs h;
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("threads", threads);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("mip_heuristic_effort", 0);
    for (const std::string& heuristic :
         {"feasibility_jump", "rins", "rens", "root_reduced_cost", "zi_round",
          "shifting"})
      h.setOptionValue("mip_heuristic_run_" + heuristic, false);
    HighsInt num_start = 0;
    h.setCallback([&](int, const std::string& message,
                      const HighsCallbackOutput*, HighsCallbackInput*, void*) {
      if (message.find("Starting again from the original model") !=
          std::string::npos)
        ++num_start;
    });
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 90) < 1e-6);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 90) < 1e-6);
    REQUIRE(num_start == 1);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-conflict-of-large-integer-bound", "[highs_test_mip_solver]") {
  // The point (90000000000089, -50, 16, 1, 270000000000269, 810000000000798) is
  // feasible with objective 32. At an integer bound as large as that of x4 the
  // tolerance is lost in rounding. Then the conflict of x4 <= 270000000000269
  // had x4 >= 270000000000269 in place of x4 >= 270000000000270, and it closed
  // the node with this point
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 2, 2, 100, 0, 0};
  lp.col_lower_ = {0, -50, -50, 0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, 100, 1, kHighsInf, kHighsInf};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-2.016, 8.9, 90000000000089, 810000000000802, -kHighsInf};
  lp.row_upper_ = {-2.016, 8.9, kHighsInf, 810000000000802, 161};
  lp.a_matrix_.start_ = {0, 2, 3, 5, 8, 10, 12};
  lp.a_matrix_.index_ = {0, 2, 4, 0, 4, 1, 3, 4, 0, 1, 1, 3};
  lp.a_matrix_.value_ = {3, 1, 8, -0.001, 4, -0.1, 4, 1, -1, 3, -1, 1};
  // With one thread the search meets that conflict. With two and without
  // presolve it met the same loss in the node queue: the node with this point
  // has x4 >= 270000000000269, and once x4 <= 270000000000269 held everywhere,
  // the node was deleted as infeasible
  for (const HighsInt threads : {1, 2}) {
    Highs::resetGlobalScheduler(true);
    for (const char* presolve : {"on", "off"}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs highs;
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("threads", threads);
        highs.setOptionValue("presolve", presolve);
        highs.setOptionValue("random_seed", seed);
        highs.setOptionValue("mip_root_sepa_rounds_factor", 2.0);
        highs.setOptionValue("mip_rel_gap", 0.0);
        highs.setOptionValue("mip_abs_gap", 0.0);
        // The terms are too large for a proof of 32, so the search goes on
        highs.setOptionValue("mip_max_nodes", 150);
        REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
        REQUIRE(highs.run() != HighsStatus::kError);
        REQUIRE(highs.getInfo().mip_dual_bound <= 32 + 1e-3);
      }
    }
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("mip-explanation-of-large-integer-bound", "[highs_test_mip_solver]") {
  // The optimum is 147 at (20000000000009, 25, 22, 0, 140000000000061). A row
  // was infeasible with x4 <= 140000000000060, and its explanation was relaxed
  // to x4 <= 140000000000061, where the row is met. The conflict closed the
  // node with the optimum, and the search ended "Optimal" at 148
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 5, 1, -1, 0};
  lp.col_lower_ = {-1e16, -kHighsInf, -kHighsInf, 0, -kHighsInf};
  lp.col_upper_ = {1e16, 100, 100, 1, kHighsInf};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {-26, 20000000000009, -kHighsInf, 116};
  lp.row_upper_ = {-26, kHighsInf, 140000000000062, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 3, 0, 3, 2, 3, 0, 2};
  lp.a_matrix_.value_ = {7, 1, -2, 2, 1, 3, 2, 1, -1, 1};
  Highs::resetGlobalScheduler(true);
  for (HighsInt seed = 0; seed < 5; ++seed) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("threads", 1);
    highs.setOptionValue("random_seed", seed);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - 147) <= 1e-3);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("mip-unproven-lp-beside-free-column", "[highs_test_mip_solver]") {
  // Each model has a free column without part in the reason why an LP is
  // infeasible. If the search has no proof of that, then it can split this
  // column without end
  double dual_bound;
  auto solve = [&](HighsLp lp, const HighsModelStatus status,
                   const bool may_lack_proof = false) {
    lp.num_col_ = lp.col_cost_.size();
    lp.num_row_ = lp.row_lower_.size();
    lp.integrality_.resize(lp.num_col_, HighsVarType::kInteger);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    highs.setOptionValue("mip_max_nodes", 1000);
    highs.setOptionValue("time_limit", 10.0);
    REQUIRE(passOrRead(highs, lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    REQUIRE((highs.getModelStatus() == status ||
             (may_lack_proof &&
              highs.getModelStatus() == HighsModelStatus::kUnknown)));
    dual_bound = highs.getInfo().mip_dual_bound;
    return highs.getInfo().objective_function_value;
  };
  // 140 x - 420 z = 2780938859.99991 has no integral solution, and its sides
  // are rounded past each other. So the LP is infeasible without a ray
  HighsLp lp;
  lp.col_cost_ = {-2, -2, 0};
  lp.col_lower_ = {0, -kHighsInf, -6621283};
  lp.col_upper_ = {3, kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, 2780938859.99991};
  lp.row_upper_ = {-3178226.84, 2780938859.99991};
  lp.a_matrix_.start_ = {0, 2, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {-0.48, 140, 0.64, 0.48, -420};
  solve(lp, HighsModelStatus::kInfeasible);

  // 8.89 x >= 383059547.57001 needs x > 43088813. The free columns have costs,
  // so the primal simplex solver finds that
  lp = HighsLp();
  lp.col_cost_ = {5, 2, -2};
  lp.col_lower_ = {43088811, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {43088813, kHighsInf, kHighsInf};
  lp.row_lower_ = {383059547.57001};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {8.89};
  solve(lp, HighsModelStatus::kInfeasible);

  // The equations fix the columns at -753109588, 7 and 5. z <= 4 misses the
  // last one by 4e-4, and its side is 4.7e11
  lp = HighsLp();
  lp.col_cost_ = {0, 3, 2};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {-5610666430600, 0.000042, -693, -466927944560.002};
  lp.row_upper_ = {-5610666430600, kHighsInf, -693, -466927944560.002};
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {0, 3, 1, 2, 3};
  lp.a_matrix_.value_ = {7450, 620, 0.000006, -99, -0.0004};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  REQUIRE(solve(lp, HighsModelStatus::kOptimal) == 31);

  // The equation is exact at (-1e7, 2999999999291308), where the LP is optimal.
  // Rounding leaves the bound a few units lower. The search split y at its
  // lower bound then, 3e15 below that point, and each split moved this by one
  lp = HighsLp();
  lp.col_cost_ = {-3, -2};
  lp.col_lower_ = {-10000000, -kHighsInf};
  lp.col_upper_ = {10000000, kHighsInf};
  lp.row_lower_ = {-2.126076, -2763898801.2};
  lp.row_upper_ = {-2.126076, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {900, -8.000000005, 0.000003, 3900};
  REQUIRE(solve(lp, HighsModelStatus::kOptimal) == -5999999968582616);

  // x = z = 2^55, where the integers that a double holds are 8 apart. So there
  // is no split beside this point, and the search used to split z at 0. The last
  // row fixes y at 4367 / 1024, up to a few units of 1 / 1024 that its large
  // terms lose
  const double sum = std::exp2(56);
  const double first = 4398046511567 + 1015.0 / 1024;
  const double second = 4398046511957 + 94.0 / 1024;
  const double side = 8796093023529 + 356.0 / 1024;
  lp = HighsLp();
  lp.col_cost_ = {0, 0, 0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 1, 1, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1, 1, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {sum, 0, side};
  lp.row_upper_ = {sum, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 2, 2};
  lp.a_matrix_.value_ = {1, 1, 1, -1, first, second, 1};
  // What the solution gains from that is more than a gap of zero
  REQUIRE(std::fabs(solve(lp, HighsModelStatus::kOptimal, true) -
                    4367.0 / 1024) < 0.01);
  REQUIRE(dual_bound < 4367.0 / 1024 + 1e-6);

  // -4 x + 5e-6 z = -4 and 0.01 z = 6.1e-6, so x is 1 + 7.6e-10. The row that
  // proves that this is no integer isn't the one of the ray
  lp = HighsLp();
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {-4, 0.0000061};
  lp.row_upper_ = {-4, 0.0000061};
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {0, 0, 1};
  lp.a_matrix_.value_ = {-4, 0.000005, 0.01};
  solve(lp, HighsModelStatus::kInfeasible);

  // 2400.00000006 x = -0.000002 has no solution with x >= 0, but x = 0 misses
  // the scaled row by less than the tolerance. The LP is unbounded in the other
  // column, and that was split without end
  lp = HighsLp();
  lp.col_cost_ = {0, -1};
  lp.col_lower_ = {0, -kHighsInf};
  lp.col_upper_ = {3, kHighsInf};
  lp.row_lower_ = {-0.000002};
  lp.row_upper_ = {-0.000002};
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {2400.00000006};
  solve(lp, HighsModelStatus::kInfeasible);

  // 5 y + z = 47000000.00001 x = 47000000. The binary x would have to be one,
  // which misses the side by 0.00001, but not after scaling. The search went
  // through the values of y and z
  lp = HighsLp();
  lp.col_cost_ = {-7, 0, -2};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 9400000, 9400000};
  lp.row_lower_ = {0, 47000000};
  lp.row_upper_ = {0, 47000000};
  lp.a_matrix_.start_ = {0, 1, 3, 5};
  lp.a_matrix_.index_ = {0, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {47000000.00001, -5, 5, -1, 1};
  solve(lp, HighsModelStatus::kInfeasible);
}

TEST_CASE("mip-proof-with-other-lp-solvers", "[highs_test_mip_solver]") {
  // The proof of an LP that simplex has not solved needs an INVERT all the
  // same. HiGHS used one that wasn't there
  auto solve = [&](HighsLp lp, const std::string& mip_lp_solver) {
    lp.num_col_ = lp.col_cost_.size();
    lp.num_row_ = lp.row_lower_.size();
    lp.integrality_.resize(lp.num_col_, HighsVarType::kContinuous);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("mip_lp_solver", mip_lp_solver);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    return highs.getInfo();
  };
  // y = 52970000 x + 217030000, and the second row is then 0.0054 (1 - x) = 0
  HighsLp lp;
  lp.col_cost_ = {0, 7};
  lp.col_lower_ = {0, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger};
  lp.row_lower_ = {-217030000, 434059999.9946};
  lp.row_upper_ = {-217030000, 434059999.9946};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {52970000, -105940000.0054, -1, 2};
  REQUIRE(solve(lp, kIpxString).objective_function_value == 1890000000);

  // The only coefficient is so small that HiGHS drops it, which leaves an LP
  // without entries. The optimum is 0, at y = 0
  lp = HighsLp();
  lp.col_cost_ = {0, 0, -2.2e-12};
  lp.col_lower_ = {0, 0, -1000000};
  lp.col_upper_ = {1, 1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.start_ = {0, 0, 0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {-6.875e-14};
  solve(lp, kHighsChooseString);
}

TEST_CASE("node-lp-kernel-nearly-singular", "[highs_test_mip_solver]") {
  // x + y = 8 and x + (1 + delta) y = 8 + 5 delta, so that x = 3 and y = 5. The
  // second pivot is delta. HFactor takes a pivot of at least 1e-10, and the
  // node LP kernel has to hand back the LP below that
  for (const int exponent : {-20, -33, -34, -45}) {
    const double delta = std::ldexp(1.0, exponent);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.addCol(1, 0, 10, 0, {}, {});
    h.addCol(1, 0, 10, 0, {}, {});
    const std::vector<HighsInt> index = {0, 1};
    const std::vector<double> first = {1, 1};
    const std::vector<double> second = {1, 1 + delta};
    h.addRow(8, 8, 2, index.data(), first.data());
    h.addRow(8 + 5 * delta, 8 + 5 * delta, 2, index.data(), second.data());
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.useful = true;
    basis.col_status.assign(2, HighsBasisStatus::kBasic);
    basis.row_status.assign(2, HighsBasisStatus::kLower);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false) == (delta >= 1e-10));
    if (delta >= 1e-10) {
      REQUIRE(h.getSolution().col_value[0] == 3);
      REQUIRE(h.getSolution().col_value[1] == 5);
    }
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("node-lp-kernel-badly-scaled-bases", "[highs_test_mip_solver]") {
  // Small bases with entries from 2^-30 to 2^30, half of them with two columns
  // that are nearly the same. The node LP kernel has its own LU: it has to
  // refuse the bases that HFactor finds singular, and to solve with the others
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  int num_solved = 0;
  int num_refused = 0;
  for (int trial = 0; trial < 4000; trial++) {
    const int m = 2 + below(12);
    const int n = 1 + below(m);
    // The slacks of the first n of these rows are not basic
    std::vector<int> row(m);
    for (int i = 0; i < m; i++) {
      const int k = below(i + 1);
      row[i] = row[k];
      row[k] = i;
    }
    const int spread = below(31);
    auto entry = [&]() {
      const int exponent = below(2 * spread + 1) - spread;
      return std::ldexp(1 + below(8) / 8.0, exponent) * (below(2) ? 1 : -1);
    };
    std::vector<std::vector<double>> column(n, std::vector<double>(m, 0.0));
    for (int j = 0; j < n; j++) {
      for (int e = below(5); e > 0; e--) column[j][below(m)] = entry();
      column[j][row[j]] = entry();
    }
    if (n > 1 && below(2)) {
      column[n - 1] = column[below(n - 1)];
      for (double& v : column[n - 1])
        if (below(2)) v *= 1 + std::ldexp(1.0, -20 - below(25));
    }
    std::vector<int> start = {0};
    std::vector<int> index;
    std::vector<double> value;
    for (const std::vector<double>& entries : column) {
      for (int i = 0; i < m; i++)
        if (entries[i] != 0) {
          index.push_back(i);
          value.push_back(entries[i]);
        }
      start.push_back(static_cast<int>(index.size()));
    }
    std::vector<uint8_t> status(n + m, 1);
    for (int k = 0; k < n; k++) status[n + row[k]] = 0;
    std::vector<double> side(m);
    for (double& v : side) v = below(2001) - 1000;
    const std::vector<double> cost(n, 0.0);
    const std::vector<double> lower(n, 0.0);
    const std::vector<double> upper(n, 1.0);
    nodelp::HighsNodeLp kernel;
    kernel.load(n, m, start, index, value, cost, lower, upper, side, side, 0);

    HighsSparseMatrix matrix;
    matrix.num_col_ = n;
    matrix.num_row_ = m;
    matrix.start_.assign(kernel.cs.begin(), kernel.cs.end());
    matrix.index_.assign(kernel.ci.begin(), kernel.ci.end());
    matrix.value_ = kernel.cv;  // as the kernel scales it
    std::vector<HighsInt> basic;
    for (int j = 0; j < n + m; j++)
      if (status[j]) basic.push_back(j);
    HFactor reference;
    reference.setup(matrix, basic);
    const bool singular = reference.build() != 0;

    REQUIRE(kernel.cold(status.data(), lower.data(), upper.data()) ==
            !singular);
    if (singular) {
      num_refused++;
      continue;
    }
    num_solved++;
    std::vector<double> residual(m);
    double largest = 0;
    for (int i = 0; i < m; i++) {
      residual[i] = -side[i] * kernel.srow[i];
      largest = std::max(largest, std::fabs(residual[i]));
    }
    for (int j = 0; j < n; j++)
      for (int e = kernel.cs[j]; e < kernel.cs[j + 1]; e++) {
        const double term = kernel.cv[e] * kernel.xb[kernel.pos[j]];
        residual[kernel.ci[e]] += term;
        largest = std::max(largest, std::fabs(term));
      }
    for (int k = 0; k < n; k++)
      REQUIRE(std::fabs(residual[row[k]]) <= 1e-12 * largest);
  }
  REQUIRE(num_solved > 1000);
  REQUIRE(num_refused > 1000);
}

TEST_CASE("node-lp-snapshots-same-state", "[highs_test_mip_solver]") {
  // The node LP kernel copies its state for a snapshot only once something is
  // about to change it, and leaves out what follows from the rest. A return to
  // the snapshot still has to bring back every bit
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  struct State {
    std::vector<uint8_t> basic;
    std::vector<uint8_t> status;
    std::vector<int> integers;
    std::vector<double> values;
  };
  int num_free = 0;
  int num_wrong_status = 0;
  auto stateOf = [&](const nodelp::HighsNodeLp& kernel) {
    State s;
    s.integers = {kernel.ver, kernel.nup, kernel.na, kernel.nil};
    s.values = {kernel.z};
    for (int j = 0; j < kernel.N; j++) {
      const bool basic = kernel.pos[j] != kernel.Z;
      s.basic.push_back(basic);
      s.integers.push_back(kernel.pos[j]);
      s.integers.push_back(kernel.mv[j]);
      for (const double v : {kernel.d[j], kernel.lo[j], kernel.up[j]})
        s.values.push_back(v);
      if (!basic) s.values.push_back(kernel.x[j]);
      if (j >= kernel.n) continue;
      s.integers.push_back(kernel.nbp[j] >= 0);
      s.values.push_back(kernel.ul[j]);
      s.values.push_back(kernel.uu[j]);
    }
    for (int p = 0; p < kernel.CAP + kernel.m; p++) {
      if (p < kernel.CAP ? p >= kernel.na : kernel.rowpos[p - kernel.CAP] != p)
        continue;
      s.integers.push_back(kernel.bv[p]);
      for (const double v : {kernel.xb[p], kernel.lb[p], kernel.ub[p],
                             kernel.ptb[p], kernel.inf[p], kernel.w[p]})
        s.values.push_back(v);
    }
    s.status.resize(kernel.N);
    kernel.status(s.status.data());
    for (int j = 0; j < kernel.N; j++) {
      const double lower = kernel.lo[j];
      const double upper = kernel.up[j];
      const bool free = lower == -kHighsInf && upper == kHighsInf;
      // The slack of a row is minus its activity
      const bool at_upper = kernel.x[j] == (j < kernel.n ? upper : lower);
      const int status = s.basic[j]       ? 1
                         : lower == upper ? 0
                         : free           ? 3
                         : at_upper       ? 2
                                          : 0;
      num_free += status == 3;
      num_wrong_status += s.status[j] != status;
    }
    return s;
  };
  int num_return = 0;
  int num_infeasible_return = 0;
  for (int trial = 0; trial < 300; trial++) {
    const int n = 2 + below(20);
    const int m = 1 + below(15);
    std::vector<int> start = {0};
    std::vector<int> index;
    std::vector<double> value;
    std::vector<double> cost;
    std::vector<double> lower;
    std::vector<double> upper;
    auto drawBounds = [&](int j) {
      // The cost of a column never falls towards an infinite bound
      const double zero = below(2) ? 0.0 : -0.0;
      lower[j] = cost[j] > 0 || below(4) ? zero - below(3) : -kHighsInf;
      upper[j] = cost[j] < 0 || below(4) ? 0.3 * below(9) : kHighsInf;
      if (below(5) == 0) lower[j] = upper[j] = below(3) ? zero : 1.0;
    };
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < m; i++)
        if (below(3) == 0) {
          index.push_back(i);
          value.push_back((1 + below(9)) * (below(2) ? 0.5 : -1));
        }
      start.push_back(static_cast<int>(index.size()));
      cost.push_back(below(11) - 5);
      lower.push_back(0);
      upper.push_back(0);
      drawBounds(j);
    }
    std::vector<double> row_lower;
    std::vector<double> row_upper;
    for (int i = 0; i < m; i++) {
      row_lower.push_back(below(2) ? -1 - below(9) : -kHighsInf);
      row_upper.push_back(below(4) ? 1 + below(9) : kHighsInf);
    }
    nodelp::HighsNodeLp kernel;
    kernel.maxup = 8;
    kernel.maxSnaps = 5;
    std::vector<State> kept;  // as they were when the snapshots were made
    auto snapshot = [&]() {
      kernel.snapshot(stateOf(kernel).basic.data());
      if (static_cast<int>(kept.size()) == kernel.maxSnaps)
        kept.erase(kept.begin());
      kept.push_back(stateOf(kernel));
      REQUIRE(kernel.snaps.size() == kept.size());
    };
    auto solve = [&]() {
      const int status = kernel.solve(below(6) ? 100 : below(4));
      if (status == nodelp::kOpt && below(4)) snapshot();
      return status != nodelp::kFail;
    };
    bool ok = true;
    for (int step = 0; ok && step < 60; step++) {
      if (step == 0 || below(20) == 0) {
        if (step == 0 || below(4) == 0) {
          kernel.load(n, m, start, index, value, cost, lower, upper, row_lower,
                      row_upper, 0);
          kept.clear();
        }
        // from the basis of the slacks, or from that of a snapshot
        std::vector<uint8_t> status(n + m, 1);
        std::fill_n(status.begin(), n, 0);
        if (!kept.empty()) status = kept[below(kept.size())].status;
        ok = kernel.cold(status.data(), lower.data(), upper.data());
        if (ok) snapshot();
        ok = ok && solve();
      } else if (below(3) == 0) {
        const State& wanted = kept[below(kept.size())];
        const int k = kernel.find(wanted.basic.data());
        REQUIRE(k >= 0);
        REQUIRE(kernel.restore(k));
        kept.resize(k + 1);
        const State now = stateOf(kernel);
        REQUIRE(now.basic == kept[k].basic);
        REQUIRE(now.integers == kept[k].integers);
        REQUIRE(now.values.size() == kept[k].values.size());
        REQUIRE(std::memcmp(now.values.data(), kept[k].values.data(),
                            now.values.size() * sizeof(double)) == 0);
        num_return++;
        num_infeasible_return += kernel.nil > 0;
      } else if (below(12) == 0) {
        ok = kernel.refactorNow();
      } else {
        for (int k = below(4); k > 0; k--) drawBounds(below(n));
        kernel.setBounds(lower.data(), upper.data());
        ok = solve();
      }
    }
  }
  REQUIRE(num_return > 1000);
  REQUIRE(num_infeasible_return > 10);
  REQUIRE(num_free > 10);
  REQUIRE(num_wrong_status == 0);
}

// For tests of the node LP kernel: min cost'x with rows that ask for more than
// x = 0 gives. The slack basis is dual feasible and not optimal
struct CoveringLp {
  int num_row;
  int num_col;
  std::vector<int> start = {0};
  std::vector<int> index;
  std::vector<double> value;
  std::vector<double> cost;
  std::vector<double> least;
  std::vector<double> lower;
  std::vector<uint8_t> slack_basis;

  explicit CoveringLp(std::mt19937_64& random) {
    auto below = [&](int n) { return static_cast<int>(random() % n); };
    num_row = 80 + below(80);
    num_col = 2 * num_row;
    for (int j = 0; j < num_col; j++) {
      const int first = below(num_row);
      for (int k = 0; k < 6; k++) {
        index.push_back((first + 3 * k) % num_row);
        value.push_back(1 + below(9));
      }
      start.push_back(static_cast<int>(index.size()));
      cost.push_back(1 + below(20));
    }
    for (int i = 0; i < num_row; i++) least.push_back(1 + below(12));
    lower.assign(num_col, 0.0);
    slack_basis.assign(num_col + num_row, 0);
    std::fill(slack_basis.begin() + num_col, slack_basis.end(), 1);
  }
  bool load(nodelp::HighsNodeLp& kernel, const std::vector<double>& costs,
            const std::vector<double>& upper,
            const std::vector<uint8_t>& basis) const {
    kernel.load(num_col, num_row, start, index, value, costs, lower, upper,
                least, std::vector<double>(num_row, kHighsInf), 0.0);
    return kernel.cold(basis.data(), lower.data(), upper.data());
  }
  // Returns the slack basis
  HighsBasis pass(Highs& h) const {
    const std::vector<HighsInt> starts(start.begin(), start.end());
    const std::vector<HighsInt> indices(index.begin(), index.end());
    const std::vector<double> upper(num_col, 1.0);
    const std::vector<double> most(num_row, kHighsInf);
    REQUIRE(h.addRows(num_row, least.data(), most.data(), 0, nullptr, nullptr,
                      nullptr) == HighsStatus::kOk);
    REQUIRE(h.addCols(num_col, cost.data(), lower.data(), upper.data(),
                      starts.back(), starts.data(), indices.data(),
                      value.data()) == HighsStatus::kOk);
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.useful = true;
    basis.col_status.assign(num_col, HighsBasisStatus::kLower);
    basis.row_status.assign(num_row, HighsBasisStatus::kBasic);
    return basis;
  }
};

TEST_CASE("node-lp-kernel-shifted-costs", "[highs_test_mip_solver]") {
  // The node LP kernel shifts and perturbs costs, those of slacks too. After an
  // INVERT it used to work out the duals as if a basic slack had no cost. So it
  // went on with another LP, and some solves did not end
  std::mt19937_64 random(1);
  int num_basic_slack = 0;
  for (int trial = 0; trial < 50; trial++) {
    const CoveringLp lp(random);
    const std::vector<double> upper(lp.num_col, 1.0);
    nodelp::HighsNodeLp kernel;
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    // Slacks that have left the basis are perturbed, and some come back. An
    // optimal basis has its true costs again and shows nothing
    if (kernel.solve(lp.num_row / 4) != nodelp::kIter) continue;
    kernel.perturb();
    if (kernel.solve(lp.num_row / 4) != nodelp::kIter) continue;
    for (int j = lp.num_col; j < lp.num_col + lp.num_row; j++)
      num_basic_slack += kernel.pos[j] != kernel.Z && kernel.c[j] != 0;
    const std::vector<double> updated = kernel.d;
    REQUIRE(kernel.refactorNow());
    for (int j = 0; j < lp.num_col + lp.num_row; j++)
      REQUIRE(std::fabs(kernel.d[j] - updated[j]) < 1e-11);
  }
  INFO(num_basic_slack);
  REQUIRE(num_basic_slack > 100);
}

TEST_CASE("node-lp-kernel-store-size", "[highs_test_mip_solver]") {
  // The factors of the snapshots take the memory that the node LP kernel counts
  // for them. Each used to keep room for the slack-row entries of the whole
  // matrix, which the limit on the snapshots left out
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  const int num_row = 60, num_col = 3000, num_entry = 40;
  std::vector<int> start = {0}, index;
  std::vector<double> value, cost;
  for (int j = 0; j < num_col; j++) {
    const int first = below(num_row);
    for (int k = 0; k < num_entry; k++) {
      index.push_back((first + 7 * k) % num_row);
      value.push_back(1 + below(9));
    }
    start.push_back(static_cast<int>(index.size()));
    cost.push_back(1 + below(20));
  }
  const std::vector<double> lower(num_col, 0.0), upper(num_col, 1.0);
  nodelp::HighsNodeLp kernel;
  kernel.load(num_col, num_row, start, index, value, cost, lower, upper,
              std::vector<double>(num_row, 50.0),
              std::vector<double>(num_row, kHighsInf), 0.0);
  std::vector<uint8_t> status(num_col + num_row, 0);
  std::fill(status.begin() + num_col, status.end(), 1);
  REQUIRE(kernel.cold(status.data(), lower.data(), upper.data()));
  REQUIRE(kernel.solve() == nodelp::kOpt);
  kernel.status(status.data());
  for (uint8_t& basic : status) basic = basic == 1;
  for (int k = 0; k < 10; k++) {
    kernel.snapshot(status.data());
    REQUIRE(kernel.refactorNow());
  }
  REQUIRE(kernel.store.size() == 10);
  REQUIRE(kernel.storeBytes() < 2 * kernel.heldBytes());
}

TEST_CASE("node-lp-kernel-ray-without-limit", "[highs_test_mip_solver]") {
  // min -1e-8 x + y, x + y >= 0, 0 <= y <= 1. The dual value of x is within the
  // tolerance. A second try lets x grow, and the only row it changes has no
  // upper bound. The node LP kernel once moved x to infinity then, and gave a
  // free x a side that its next ratio test can't look up
  for (const double lower : {-kHighsInf, 0.0}) {
    const std::vector<double> col_lower = {lower, 0.0};
    const std::vector<double> col_upper = {kHighsInf, 1.0};
    nodelp::HighsNodeLp kernel;
    kernel.load(2, 1, {0, 1, 2}, {0, 0}, {1.0, 1.0}, {-1e-8, 1.0}, col_lower,
                col_upper, {0.0}, {kHighsInf}, 0.0);
    const uint8_t status[] = {0, 0, 1};
    REQUIRE(kernel.cold(status, col_lower.data(), col_upper.data()));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    const int side = kernel.mv[0];
    REQUIRE(kernel.sharpen(1e-9, 1e-7, 1e-12, 100) == nodelp::kIter);
    REQUIRE(kernel.mv[0] == side);
    REQUIRE(std::fabs(kernel.x[0]) < kHighsInf);
  }
}

TEST_CASE("node-lp-kernel-infinite-infeasibility", "[highs_test_mip_solver]") {
  // x_0 = 1, x_i = 1e10 x_{i-1} in 32 rows and 1e-9 x_{i-1} in 20 more. The
  // last x is 1e140, but the chain passes infinity in doubles. That x is at
  // most 100, and its row also has a free f and 0 <= g <= 50. In the ratio test
  // the slope is NaN after f. The node LP kernel once went on to g then, and
  // gave f a side that its next ratio test can't look up
  const HighsInt num_up = 33, num_row = 53, f = num_row, g = num_row + 1;
  for (const double alpha : {-1.0, 1.0}) {
    std::vector<HighsInt> start = {0}, index;
    std::vector<double> value;
    for (HighsInt i = 0; i < num_row; i++) {
      index.push_back(i);
      value.push_back(1.0);
      if (i + 1 < num_row) {
        index.push_back(i + 1);
        value.push_back(i + 1 < num_up ? -1e10 : -1e-9);
      }
      start.push_back(index.size());
    }
    for (const double v : {alpha, 1.0}) {
      index.push_back(num_row - 1);
      value.push_back(v);
      start.push_back(index.size());
    }
    std::vector<double> cost(g + 1, 0.0), col_lower(g + 1, -kHighsInf),
        col_upper(g + 1, kHighsInf), rhs(num_row, 0.0);
    cost[g] = 1e15;
    col_upper[num_row - 1] = 100.0;
    col_lower[g] = 0.0;
    col_upper[g] = 50.0;
    rhs[0] = 1.0;
    nodelp::HighsNodeLp kernel;
    kernel.load(g + 1, num_row, start, index, value, cost, col_lower, col_upper,
                rhs, rhs, 0.0);
    std::vector<uint8_t> status(g + 1 + num_row, 0);
    for (HighsInt i = 0; i < num_row; i++) status[i] = 1;
    REQUIRE(kernel.cold(status.data(), col_lower.data(), col_upper.data()));
    REQUIRE(!(kernel.xb[kernel.pos[num_row - 1]] < kHighsInf));
    // The LP has a solution, and the kernel can't find it
    REQUIRE(kernel.solve() == nodelp::kFail);
    REQUIRE(kernel.mv[f] != -2);
    REQUIRE(std::fabs(kernel.x[g]) <= 50.0);
  }
}

TEST_CASE("node-lp-kernel-wrong-signs", "[highs_test_mip_solver]") {
  // The root LP of a sub-MIP or a restart starts from a basis that has gone
  // through presolve and can have large dual values of the wrong sign. The node
  // LP kernel has to find a basis without them first. It used to shift the
  // costs instead, and could then take many times the iterations of HiGHS
  std::mt19937_64 random(1);
  int num_wrong = 0;
  for (int trial = 0; trial < 50; trial++) {
    const CoveringLp lp(random);
    const std::vector<double> upper(lp.num_col, kHighsInf);
    nodelp::HighsNodeLp kernel;
    auto objective = [&]() {
      double sum = 0;
      for (int j = 0; j < lp.num_col; j++) sum += lp.cost[j] * kernel.ox[j];
      return sum;
    };
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    const double optimum = objective();

    // The optimal basis for other costs
    std::vector<double> other;
    for (int j = 0; j < lp.num_col; j++)
      other.push_back(1 + static_cast<int>(random() % 20));
    REQUIRE(lp.load(kernel, other, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    std::vector<uint8_t> basis(lp.num_col + lp.num_row);
    kernel.status(basis.data());

    const int64_t before = kernel.its;
    REQUIRE(lp.load(kernel, lp.cost, upper, basis));
    num_wrong += kernel.its > before;
    REQUIRE(!kernel.offCost());
    REQUIRE(kernel.solve() == nodelp::kOpt);
    REQUIRE(std::fabs(objective() - optimum) < 1e-9 * optimum);
  }
  REQUIRE(num_wrong > 40);
}

TEST_CASE("node-lp-kernel-infinite-values", "[highs_test_mip_solver]") {
  // A chain of free columns: the first one is start, and each of the others is
  // 1e10 times the one before, so the last one can be beyond the largest
  // double. If only that one has a cost, then the dual values grow like that
  // from the other end. The kernel used to call this optimal. The box search
  // took such points, or tightened bounds with a gap that is not a number, and
  // could go on without end
  const auto chain = [](const HighsInt length, const double start,
                        const double cost) {
    HighsLp lp;
    lp.num_col_ = length;
    lp.num_row_ = length;
    lp.col_cost_.assign(length, 0);
    lp.col_cost_.back() = cost;
    lp.col_lower_.assign(length, -kHighsInf);
    lp.col_upper_.assign(length, kHighsInf);
    lp.row_lower_.assign(length, 0);
    lp.row_lower_[0] = start;
    lp.row_upper_ = lp.row_lower_;
    for (HighsInt i = 0; i < length; i++) {
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(1);
      if (i + 1 < length) {
        lp.a_matrix_.index_.push_back(i + 1);
        lp.a_matrix_.value_.push_back(-1e10);
      }
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    return lp;
  };
  const auto solve = [](const HighsLp& lp, const bool second_try) {
    const int num_col = static_cast<int>(lp.num_col_);
    const int num_row = static_cast<int>(lp.num_row_);
    const HighsSparseMatrix& a = lp.a_matrix_;
    nodelp::HighsNodeLp kernel;
    kernel.load(num_col, num_row,
                std::vector<int>(a.start_.begin(), a.start_.end()),
                std::vector<int>(a.index_.begin(), a.index_.end()), a.value_,
                lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_,
                lp.row_upper_, 0.0);
    std::vector<uint8_t> basis(num_col + num_row, 0);
    std::fill_n(basis.begin(), num_col, 1);
    REQUIRE(
        kernel.cold(basis.data(), lp.col_lower_.data(), lp.col_upper_.data()));
    const int status = kernel.solve();
    return second_try ? kernel.sharpen(1e-9, 1e-9, 1e30, 1000) : status;
  };
  for (const bool second_try : {false, true}) {
    const int none = second_try ? nodelp::kIter : nodelp::kFail;
    REQUIRE(solve(chain(31, 1, 0), second_try) == nodelp::kOpt);
    REQUIRE(solve(chain(33, 1, 0), second_try) == none);
    REQUIRE(solve(chain(31, 0, 1), second_try) == nodelp::kOpt);
    REQUIRE(solve(chain(33, 0, 1), second_try) == none);
  }

  // A box with such a chain and a binary column that costs 1
  HighsBoxSearch search(1e-6);
  HighsLp& lp = search.model().lp;
  lp = chain(33, 1, 0);
  const HighsInt num_col = ++lp.num_col_;
  lp.col_cost_.push_back(1);
  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);
  lp.integrality_.assign(num_col, HighsVarType::kContinuous);
  lp.integrality_.back() = HighsVarType::kInteger;
  lp.a_matrix_.start_.push_back(lp.a_matrix_.start_.back());
  lp.setMatrixDimensions();
  HighsBasis& basis = search.model().basis;
  basis.valid = true;
  basis.col_status.assign(num_col, HighsBasisStatus::kBasic);
  basis.col_status.back() = HighsBasisStatus::kLower;
  basis.row_status.assign(lp.num_row_, HighsBasisStatus::kLower);
  std::vector<HighsInt> cols(num_col);
  std::iota(cols.begin(), cols.end(), 0);
  HighsBranchingCosts costs;
  costs.up.assign(num_col, 1);
  costs.down.assign(num_col, 1);
  costs.numUp.assign(num_col, 0);
  costs.numDown.assign(num_col, 0);
  search.start(cols, costs, 0.5);
  HighsInt num_found = 0;
  const HighsBoxSearch::Status status =
      search.advance([]() { return false; },
                     [&](const std::vector<double>&, double objective) {
                       ++num_found;
                       return objective - 0.5;
                     });
  REQUIRE(status == HighsBoxSearch::Status::kFailed);
  REQUIRE(num_found == 0);
}

TEST_CASE("node-lp-kernel-time-limit", "[highs_test_mip_solver]") {
  // A solve by the node LP kernel can take thousands of iterations. Once the
  // time is up it has to hand the LP back at the next INVERT
  std::mt19937_64 random(1);
  int num_long = 0;
  for (int trial = 0; trial < 20; trial++) {
    const CoveringLp lp(random);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    const HighsBasis basis = lp.pass(h);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false));
    if (kernel.K.its < NodeLpHook::kMaxUpdate) continue;

    num_long++;
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    h.setOptionValue("time_limit", 0.0);
    NodeLpHook late;
    REQUIRE(!late.solve(h, 1, false));
    // and HiGHS starts where the kernel did
    REQUIRE(h.getBasis().col_status == basis.col_status);
    REQUIRE(h.getBasis().row_status == basis.row_status);
  }
  REQUIRE(num_long > 10);
}

TEST_CASE("node-lp-kernel-start-time-limit", "[highs_test_mip_solver]") {
  // A start computes a weight for each row, which can take the node LP kernel
  // seconds in a large LP. It used to go on to the last one after the time was
  // up. If the basis has dual values of the wrong sign, a phase 1 follows
  std::mt19937_64 random(1);
  int num_among = 0;
  int num_wrong = 0;
  for (int trial = 0; trial < 20; trial++) {
    const CoveringLp lp(random);
    const std::vector<double> upper(lp.num_col, kHighsInf);
    nodelp::HighsNodeLp kernel;
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    std::vector<uint8_t> basis(lp.num_col + lp.num_row);
    kernel.status(basis.data());
    std::vector<double> other;
    for (int j = 0; j < lp.num_col; j++)
      other.push_back(1 + static_cast<int>(random() % 20));

    for (const std::vector<double>& cost : {lp.cost, other}) {
      nodelp::HighsNodeLp start;
      REQUIRE(lp.load(start, cost, upper, basis));
      num_wrong += start.its > 0;
      // The time is up before the start, before the first weights, or before
      // some of the others
      for (int num_left = 0; num_left < 3; num_left++) {
        nodelp::HighsNodeLp late;
        int num_asked = 0;
        late.outOfTime = [&]() { return num_asked++ >= num_left; };
        const bool started = lp.load(late, cost, upper, basis);
        REQUIRE(started == (num_asked <= num_left));
        if (num_left < 2) REQUIRE(!started);
        if (started) continue;
        REQUIRE(num_asked == num_left + 1);
        num_among += num_left == 2 && late.its == 0;
        // Nothing of it stays
        late.outOfTime = nullptr;
        REQUIRE(lp.load(late, cost, upper, basis));
        REQUIRE(late.solve() == nodelp::kOpt);
      }
    }
  }
  REQUIRE(num_among > 10);
  REQUIRE(num_wrong > 10);
}

TEST_CASE("node-lp-fixed-start-same-bits", "[highs_test_mip_solver]") {
  // A trial of strong branching starts from a snapshot alone. So it ends with
  // the same bits, and is counted as the same work, whatever the kernel has
  // solved since the snapshot and whichever kernel solves it
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  struct Trial {
    std::vector<double> lower;
    std::vector<double> upper;
  };
  struct Result {
    int status;
    int64_t iterations;
    int64_t work;
    std::vector<double> values;
    std::vector<uint8_t> basis;
  };
  auto solve = [](nodelp::HighsNodeLp& kernel, int snapshot,
                  const Trial& trial) {
    Result result;
    const int64_t iterations = kernel.its;
    const int64_t work = HighsWorkClock::read();
    REQUIRE(kernel.restore(snapshot, true));
    kernel.setBounds(trial.lower.data(), trial.upper.data());
    result.status = kernel.solve(60);
    result.iterations = kernel.its - iterations;
    result.work = HighsWorkClock::read() - work;
    if (result.status == nodelp::kInfeas) {
      // The point and the duals are still those of an LP before this one
      result.values = kernel.ray;
      result.values.push_back(kernel.rayUnit);
    } else {
      result.values = kernel.ox;
      result.values.insert(result.values.end(), kernel.od.begin(),
                           kernel.od.end());
    }
    // An LP that stalls has its costs perturbed at random. None of these does
    result.values.push_back(kernel.rnd());
    result.basis.resize(kernel.N);
    kernel.status(result.basis.data());
    return result;
  };
  auto same = [](const Result& a, const Result& b) {
    return a.status == b.status && a.iterations == b.iterations &&
           a.work == b.work && a.basis == b.basis &&
           a.values.size() == b.values.size() &&
           std::memcmp(a.values.data(), b.values.data(),
                       a.values.size() * sizeof(double)) == 0;
  };
  int num_status[6] = {0};
  int num_factor = 0;
  nodelp::HighsNodeLp other;  // keeps what it has from one LP to the next
  for (int round = 0; round < 20; round++) {
    const CoveringLp lp(random);
    std::vector<double> upper(lp.num_col, 1.0);
    nodelp::HighsNodeLp kernel;
    kernel.maxup = 16;
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    for (int node = 0; node < 3; node++) {
      // The kernel has just solved the LP of a node, whose trials start here
      std::vector<uint8_t> flags(kernel.N);
      for (int j = 0; j < kernel.N; j++) flags[j] = kernel.pos[j] != kernel.Z;
      kernel.snapshot(flags.data());
      const int snapshot = static_cast<int>(kernel.snaps.size()) - 1;
      const std::vector<double> value = kernel.ox;
      const Trial start = {kernel.ul, kernel.uu};
      kernel.cutoff = kernel.z + 1 + below(20);
      std::vector<Trial> trials;
      for (int j = 0; j < lp.num_col; j++) {
        if (value[j] < 1e-6 || value[j] > 1 - 1e-6) continue;
        trials.push_back(start);
        if (below(2))
          trials.back().lower[j] = 1;
        else
          trials.back().upper[j] = 0;
        // Propagation fixes others, and sometimes too many
        for (int k = below(4) ? below(5) : 40; k > 0; k--)
          trials.back().upper[below(lp.num_col)] = 0;
        for (int i = 0; i < lp.num_col; i++)
          trials.back().upper[i] =
              std::max(trials.back().lower[i], trials.back().upper[i]);
      }
      REQUIRE(!trials.empty());
      std::vector<Result> results;
      for (const Trial& trial : trials) {
        const int ver = kernel.ver;
        results.push_back(solve(kernel, snapshot, trial));
        num_factor += kernel.ver != ver;
        num_status[results.back().status]++;
      }
      REQUIRE(kernel.restore(snapshot, true));
      nodelp::HighsNodeLp::Start shared;
      kernel.freeze(shared);
      if (other.loaded != kernel.loaded) {
        // Another thread can copy the LP while the kernel gives one a second
        // try, which has a smaller dual tolerance
        kernel.outOfTime = [&]() {
          other.copyLp(kernel);
          return false;
        };
        kernel.sharpenDual(1e-11, 60);
        kernel.outOfTime = nullptr;
      }
      REQUIRE(other.loaded == kernel.loaded);
      REQUIRE(other.dtol == kernel.dtol);
      other.adopt(shared);
      other.cutoff = kernel.cutoff;
      int num_different = 0;
      for (int k = 2 * static_cast<int>(trials.size()); k > 0; k--) {
        const int t = below(static_cast<int>(trials.size()));
        num_different += !same(solve(kernel, snapshot, trials[t]), results[t]);
        num_different += !same(solve(other, 0, trials[t]), results[t]);
      }
      REQUIRE(num_different == 0);
      // On to a child
      kernel.cutoff = kHighsInf;
      int status = nodelp::kInfeas;
      for (int k = 0; k < 20 && status != nodelp::kOpt; k++) {
        const Trial& child = trials[below(static_cast<int>(trials.size()))];
        REQUIRE(kernel.restore(snapshot));
        kernel.setBounds(child.lower.data(), child.upper.data());
        status = kernel.solve();
      }
      if (status != nodelp::kOpt) break;
    }
  }
  REQUIRE(num_status[nodelp::kOpt] > 100);
  REQUIRE(num_status[nodelp::kInfeas] > 10);
  REQUIRE(num_status[nodelp::kCut] > 10);
  REQUIRE(num_factor > 100);
}

TEST_CASE("node-lp-kernel-hand-back", "[highs_test_mip_solver]") {
  // The node LP kernel solves the LP it has loaded, and its certificate tests
  // the one in Highs. Under one version number the two can be made to differ,
  // which is a fault that the certificate has to find. HiGHS then goes on from
  // the kernel's last basis, unless the basis itself was refused
  std::mt19937_64 random(1);
  HighsInt from_slack = 0;
  HighsInt from_last = 0;
  for (int trial = 0; trial < 20; trial++) {
    const CoveringLp lp(random);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    // as the MIP solver sets it
    h.setOptionValue("primal_feasibility_tolerance", 1e-6);
    const HighsBasis slack = lp.pass(h);
    REQUIRE(h.setBasis(slack) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false));
    if (h.getModelStatus() == HighsModelStatus::kInfeasible) continue;
    const HighsSolution solution = h.getSolution();
    const std::vector<double> most(lp.num_row, kHighsInf);
    auto moveSides = [&](const double by) {
      std::vector<double> least = lp.least;
      for (double& side : least) side += by;
      REQUIRE(h.changeRowsBounds(0, lp.num_row - 1, least.data(),
                                 most.data()) == HighsStatus::kOk);
      REQUIRE(h.setBasis(slack) == HighsStatus::kOk);
    };

    // The rows miss their sides by less than the tolerance, but the bound is
    // too far from the objective
    moveSides(-8e-7);
    REQUIRE(!kernel.solve(h, 1, false));
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    from_last += h.getInfo().simplex_iteration_count;

    // The rows are not at the sides that the basis names
    kernel = NodeLpHook();
    moveSides(0);
    REQUIRE(kernel.solve(h, 1, false));
    moveSides(-1e-3);
    REQUIRE(!kernel.solve(h, 1, false));
    REQUIRE(h.getBasis().col_status == slack.col_status);
    REQUIRE(h.getBasis().row_status == slack.row_status);

    // The reduced cost of a column at zero has the wrong sign
    kernel = NodeLpHook();
    moveSides(0);
    REQUIRE(kernel.solve(h, 1, false));
    for (HighsInt j = 0; j < lp.num_col; j++) {
      if (solution.col_value[j] != 0 || solution.col_dual[j] < 1) continue;
      const HighsInt row = lp.index[lp.start[j]];
      if (solution.row_dual[row] < 0.1) continue;
      const double coefficient =
          (solution.col_dual[j] + 0.1) / solution.row_dual[row];
      REQUIRE(h.changeCoeff(row, j, lp.value[lp.start[j]] + coefficient) ==
              HighsStatus::kOk);
      REQUIRE(h.setBasis(slack) == HighsStatus::kOk);
      REQUIRE(!kernel.solve(h, 1, false));
      REQUIRE(h.run() == HighsStatus::kOk);
      from_last += h.getInfo().simplex_iteration_count;
      const double optimum = h.getInfo().objective_function_value;
      REQUIRE(h.setBasis(slack) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      from_slack += h.getInfo().simplex_iteration_count;
      REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
      break;
    }
  }
  REQUIRE(from_slack > 500);
  REQUIRE(from_last < from_slack / 10);
}

TEST_CASE("node-lp-kernel-second-try", "[highs_test_mip_solver]") {
  // A reduced cost that is wrong by less than the tolerance costs the bound a
  // lot if its column has a wide range. The certificate then refuses the
  // optimum or the cutoff, and the kernel has to go on until it holds
  std::mt19937_64 random(1);
  HighsInt num_optimal = 0;
  HighsInt num_cutoff = 0;
  for (int trial = 0; trial < 20; trial++) {
    const CoveringLp lp(random);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    // as the MIP solver sets it
    h.setOptionValue("primal_feasibility_tolerance", 1e-6);
    HighsBasis basis = lp.pass(h);
    const std::vector<double> upper(lp.num_col, 1e5);
    REQUIRE(h.changeColsBounds(0, lp.num_col - 1, lp.lower.data(),
                               upper.data()) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(NodeLpHook().solve(h, 1, false));
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    basis = h.getBasis();

    // Each column gets a twin that is cheaper by less than the tolerance
    std::vector<double> cost = lp.cost;
    for (double& c : cost) c -= 5e-8;
    const std::vector<HighsInt> start(lp.start.begin(), lp.start.end());
    const std::vector<HighsInt> index(lp.index.begin(), lp.index.end());
    REQUIRE(h.addCols(lp.num_col, cost.data(), lp.lower.data(), upper.data(),
                      start.back(), start.data(), index.data(),
                      lp.value.data()) == HighsStatus::kOk);
    basis.col_status.resize(2 * lp.num_col, HighsBasisStatus::kLower);
    h.setOptionValue("dual_feasibility_tolerance", 1e-10);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double optimum = h.getInfo().objective_function_value;
    h.setOptionValue("dual_feasibility_tolerance", 1e-7);

    // From the optimal basis without the twins, and from the slack basis up to
    // a cutoff just below the optimum
    for (const double cutoff : {kHighsInf, optimum - 1e-3}) {
      if (cutoff < kHighsInf) {
        std::fill(basis.col_status.begin(), basis.col_status.end(),
                  HighsBasisStatus::kLower);
        std::fill(basis.row_status.begin(), basis.row_status.end(),
                  HighsBasisStatus::kBasic);
      }
      h.setOptionValue("objective_bound", cutoff);
      REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
      NodeLpHook once;
      once.second_try = false;
      if (once.solve(h, 1, false)) continue;

      REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
      NodeLpHook twice;
      REQUIRE(twice.solve(h, 1, false));
      REQUIRE(twice.bound <= optimum + 1e-9 * optimum);
      if (cutoff < kHighsInf) {
        // It goes on to the end of the LP, which is above the cutoff
        num_cutoff++;
        REQUIRE(twice.bound > cutoff);
      } else {
        num_optimal++;
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(twice.bound > optimum - 1e-6);
        REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
                1e-6);
      }
    }
  }
  REQUIRE(num_optimal > 0);
  REQUIRE(num_cutoff > 0);
}

TEST_CASE("node-lp-updates-same-bits", "[highs_test_mip_solver]") {
  // The node LP kernel applies its updates column by column. The search path
  // stays the same only if each row gets the bits of its own sum, taken from
  // the first update to the last, and from zero again after a pivot in the row
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  bool few_values = false;
  auto value = [&]() {
    const double sign = below(2) ? 1 : -1;
    // Few values, so that terms cancel, or sizes far apart, so that another
    // order of additions shows
    if (few_values) return sign * (1 + below(3));
    return sign *
           std::ldexp(static_cast<double>(random() >> 11) + 1, below(40) - 72);
  };
  const int max_update = 48;
  for (int trial = 0; trial < 500; trial++) {
    few_values = trial % 4 == 0;
    const int num_row = 1 + (trial < 20 ? trial : below(150));
    nodelp::HighsNodeLp kernel;
#ifdef HIGHS_NODE_LP_WIDE
    if (trial % 3 == 0) kernel.wide = false;  // as without AVX2
#endif
    kernel.maxup = max_update;
    kernel.load(0, num_row + max_update, {0}, {}, {}, {}, {}, {},
                std::vector<double>(num_row + max_update, 0.0),
                std::vector<double>(num_row + max_update, 0.0), 0.0);
    kernel.k0 = kernel.na = num_row;
    // rows from here on have no entry, as many do in practice
    const int num_used = 1 + below(num_row);
    std::vector<std::vector<double>> entry;  // by update, then row
    for (int step = 0; step < 6; step++) {
      // Forget some updates, as a return to a snapshot does, and add others
      int num_update = static_cast<int>(entry.size());
      if (step % 2) {
        num_update = below(num_update + 1);
        kernel.clearE(num_update);
        for (size_t e = num_update; e < entry.size(); e++)
          kernel.na -= kernel.etype[e];
        entry.resize(num_update);
        kernel.er.resize(num_update);
        kernel.einv.resize(num_update);
        kernel.etype.resize(num_update);
        kernel.es.resize(num_update + 1);
        kernel.ei.resize(kernel.es.back());
        kernel.ev.resize(kernel.es.back());
        kernel.ers.resize(num_update + 1);
        kernel.eri.resize(kernel.ers.back());
        kernel.erv.resize(kernel.ers.back());
      } else if (num_update == 0) {
        kernel.ers.assign(1, 0);
      }
      for (int more = below(max_update + 1 - num_update); more > 0; more--) {
        const bool joins = below(3) == 0;
        int pivot = below(num_row);
        if (joins) {
          for (int k = below(5); k > 0; k--) {
            kernel.eri.push_back(below(kernel.na));
            kernel.erv.push_back(value());
          }
          pivot = kernel.na++;
        }
        kernel.er.push_back(pivot);
        kernel.einv.push_back(value());
        kernel.etype.push_back(joins);
        kernel.ers.push_back(static_cast<int>(kernel.eri.size()));
        entry.emplace_back(num_row + max_update, 0.0);
        const int one_in = 1 + below(12);
        const bool backwards = below(4) == 0;
        for (int k = 0; k < kernel.na; k++) {
          const int i = backwards ? kernel.na - 1 - k : k;
          if (i == pivot || (i >= num_used && i < num_row)) continue;
          if (below(one_in)) continue;
          entry.back()[i] = value();
          kernel.ei.push_back(i);
          kernel.ev.push_back(entry.back()[i]);
        }
        kernel.es.push_back(static_cast<int>(kernel.ei.size()));
      }
      if (below(4) == 0) {
        // A solve that overflows leaves nothing behind for the next one
        std::vector<double> broken(kernel.na + 8, kHighsInf);
        kernel.applyUpdates(broken.data());
      }
      for (int solve = 0; solve < 2; solve++) {
        std::vector<double> result(kernel.na + 8);
        const int one_in = 1 + below(6);
        for (double& v : result)
          v = below(one_in) == 0 ? value() : below(2) ? 0.0 : -0.0;
        std::vector<double> expected = result;
        std::vector<double> x;
        std::vector<int> first(kernel.na, 0);
        auto current = [&](int i) {
          double sum = 0;
          for (size_t e = first[i]; e < x.size(); e++)
            sum += entry[e][i] * x[e];
          return expected[i] - sum;
        };
        for (size_t e = 0; e < entry.size(); e++) {
          const int pivot = kernel.er[e];
          double v = kernel.etype[e] ? expected[pivot] : current(pivot);
          for (int k = kernel.ers[e]; k < kernel.ers[e + 1]; k++)
            v -= kernel.erv[k] * current(kernel.eri[k]);
          x.push_back(v * kernel.einv[e]);
          expected[pivot] = x.back();
          first[pivot] = static_cast<int>(e) + 1;
        }
        for (int i = 0; i < kernel.na; i++) expected[i] = current(i);
        kernel.applyUpdates(result.data());
        // The values after the last row have to be untouched too
        REQUIRE(std::memcmp(result.data(), expected.data(),
                            result.size() * sizeof(double)) == 0);
      }
    }
  }
}

TEST_CASE("node-lp-inverse-rows-same-bits", "[highs_test_mip_solver]") {
  // The node LP kernel solves for many rows of the basis inverse at a time, and
  // keeps some for the next list. The search path stays the same only if each
  // row has the bits and the order that inverseRow gives, and if densB, which
  // chooses between two paths through the factor, ends at the same value. The
  // clock that ends parallel rounds has to count the same work, too
  std::mt19937_64 random(1);
  auto below = [&](size_t n) { return static_cast<int>(random() % n); };
  int num_path[] = {0, 0};
  for (int trial = 0; trial < 60; trial++) {
    // Few values in columns that overlap, so that sums cancel to zero or to
    // almost zero
    const std::vector<double> values{0.1, 0.2, 0.3, 0.7, 1, 1, 1, 3};
    const int num_row = 1 + below(trial < 10 ? 10 : 150);
    const int num_col = 2 * num_row;
    const int num_var = num_col + num_row;
    std::vector<int> start(1, 0);
    std::vector<int> index;
    std::vector<double> value;
    for (int col = 0; col < num_col; col++) {
      int row = col / 2;
      for (int k = below(4); k >= 0 && row < num_row; k--) {
        index.push_back(row);
        value.push_back(values[below(8)] * (below(2) ? 1 : -1));
        row += 1 + below(below(4) ? 3 : num_row);
      }
      start.push_back(static_cast<int>(index.size()));
    }
    const std::vector<double> lower(num_col, 0.0);
    const std::vector<double> upper(num_col, 1.0);
    nodelp::HighsNodeLp kernel;
#ifdef HIGHS_NODE_LP_WIDE
    if (trial % 3 == 0) kernel.wide = false;  // as without AVX2
#endif
    kernel.maxup = 48;
    kernel.load(num_col, num_row, start, index, value, lower, lower, upper,
                std::vector<double>(num_row, -1.0),
                std::vector<double>(num_row, 1.0), 0.0);
    std::vector<uint8_t> basic(num_var, 0);
    std::fill(basic.begin() + num_col, basic.end(), 1);
    REQUIRE(kernel.cold(basic.data(), lower.data(), upper.data()));

    // A nonbasic variable enters at a pivot that is not small
    auto pivot = [&]() {
      const int var = below(num_var);
      if (kernel.pos[var] != kernel.Z) return;
      auto& column = kernel.aq;
      column.nz = 0;
      kernel.addTo(column, var, 1.0);
      kernel.ftran(column, kernel.densA);
      kernel.packSlacks(column, kernel.slackRows(column));
      std::vector<int> choice;
      for (int k = 0; k < column.nz; k++)
        if (std::fabs(column.at(k)) > 0.1) choice.push_back(k);
      if (choice.empty()) {
        column.clear();
        return;
      }
      const int k = choice[below(choice.size())];
      kernel.keep();  // solve() does that before it changes a basis
      kernel.basisChange(column.ix[k], var, 0.0, 0.0, column.at(k), 1.0, true);
    };

    nodelp::InverseRows rows;
    bool regular = true;
    for (int step = 0; step < 60 && regular; step++) {
      // Another basis: by pivots, by a new factor, or an earlier one again
      const int kind = below(8);
      if (kind == 0) {
        regular = kernel.refactorNow();
      } else if (kind == 1) {
        for (int var = 0; var < num_var; var++)
          basic[var] = kernel.pos[var] != kernel.Z;
        kernel.snapshot(basic.data());
      } else if (kind == 2 && !kernel.snaps.empty()) {
        const auto& wanted = kernel.snaps[below(kernel.snaps.size())]->stat;
        regular = kernel.restore(kernel.find(wanted.data()));
      } else {
        for (int k = below(kind == 3 ? num_row : 8); k >= 0 && regular; k--) {
          if (static_cast<int>(kernel.er.size()) == kernel.maxup)
            regular = kernel.refactorNow();
          if (regular) pivot();
        }
      }
      if (!regular || kernel.k0 == 0 || below(4) == 0) continue;

      std::vector<int> list;
      for (int var = 0; var < num_var; var++)
        if (kernel.pos[var] != kernel.Z && below(4)) list.push_back(var);
      std::shuffle(list.begin(), list.end(), random);
      // Costs that send some rows of the list down each path
      kernel.pivotCost =
          (kernel.streamCost * (kernel.SL.size() + kernel.SU.size()) +
           kernel.k0) /
          (kernel.k0 * std::max(kernel.densB, 1e-3) * (0.6 + 0.1 * below(9)));

      const double dens = kernel.densB;
      const int64_t clock = HighsWorkClock::read();
      std::vector<std::vector<std::pair<int, double>>> expected(list.size());
      for (size_t k = 0; k < list.size(); k++) {
        num_path[kernel.useStream(kernel.densB)]++;
        kernel.inverseRow(list[k], [&](int row, double v) {
          expected[k].emplace_back(row, v);
        });
      }
      const double expected_dens = kernel.densB;
      const int64_t expected_work = HighsWorkClock::read() - clock;

      kernel.densB = dens;
      rows.start(list);
      for (const auto& entries : expected) {
        size_t num = 0;
        bool same = true;
        rows.next(kernel).read([&](int row, double v) {
          same = same && num < entries.size() && entries[num].first == row &&
                 std::memcmp(&entries[num].second, &v, sizeof(v)) == 0;
          num++;
          return true;
        });
        REQUIRE((same && num == entries.size()));
      }
      REQUIRE(kernel.densB == expected_dens);
      REQUIRE(HighsWorkClock::read() - clock == 2 * expected_work);
    }
  }
  REQUIRE(std::min(num_path[0], num_path[1]) > 10000);
}

TEST_CASE("node-lp-sparse-right-hand-side-same-bits",
          "[highs_test_mip_solver]") {
  // A dense solve of the node LP kernel goes through L by nonzeros if its
  // right-hand side is sparse. The search path stays the same only if that
  // gives the bits of plain loops over all of L and U
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  bool few_values = false;
  auto value = [&]() {
    // Few values, so that terms cancel, or sizes from 1e-9 to 1, so that
    // products are tiny and still count
    const double sign = below(2) ? 1 : -1;
    if (few_values) return sign * (1 + below(2));
    return sign *
           std::ldexp(static_cast<double>(random() >> 11) + 1, -53 - below(30));
  };
  int num_sparse = 0;
  for (int trial = 0; trial < 500; trial++) {
    few_values = trial % 4 == 0;
    const int num_row =
        trial < 100 ? 1 + trial : 64 * (1 + below(4)) - below(3);
    const int num_joined = below(3);
    const int num_slack = 5;
    const int num_all = num_row + num_joined + num_slack;
    nodelp::HighsNodeLp kernel;
#ifdef HIGHS_NODE_LP_WIDE
    if (trial % 3 == 0) kernel.wide = false;  // as without AVX2
#endif
    kernel.load(0, num_all, {0}, {}, {}, {}, {}, {},
                std::vector<double>(num_all, 0.0),
                std::vector<double>(num_all, 0.0), 0.0);
    kernel.k0 = num_row;
    kernel.na = num_row + num_joined;
    const int one_in = 1 + below(num_row);
    kernel.ls.assign(1, 0);
    kernel.us.assign(1, 0);
    for (int t = 0; t < num_row; t++) {
      for (int i = t + 1; i < num_row; i++) {
        if (below(one_in) > 1) continue;
        kernel.li.push_back(i);
        kernel.lv.push_back(value());
        kernel.SL.push_back({i, t, kernel.lv.back()});
        nodelp::HighsNodeLp::setb(kernel.Lm.data(), t);
      }
      for (int i = 0; i < t; i++)
        if (below(one_in) <= 1) kernel.SU.push_back({i, t, value()});
      kernel.ls.push_back(static_cast<int>(kernel.SL.size()));
      kernel.us.push_back(static_cast<int>(kernel.SU.size()));
      kernel.uinv.push_back(std::ldexp(value(), below(30)));
    }
    for (int solve = 0; solve < 8; solve++) {
      nodelp::Vec& v = kernel.aq;
      const int num_entry = below(3) ? below(4) : below(num_row + 1);
      for (int k = 0; k < num_entry; k++) {
        const int p = below(8)   ? below(num_row)
                      : below(2) ? kernel.CAP + below(num_slack)
                                 : below(kernel.na);
        if (v.a[p] == 0) v.ix[v.nz++] = p;
        v.a[p] = value();
      }
      num_sparse += 16 * v.nz < static_cast<int>(kernel.SL.size());
      std::vector<double> expected = v.a;
      for (const auto& e : kernel.SL) expected[e.i] -= e.v * expected[e.t];
      for (size_t k = kernel.SU.size(); k-- > 0;)
        expected[kernel.SU[k].i] -= kernel.SU[k].v * expected[kernel.SU[k].t];
      for (int t = 0; t < num_row; t++) expected[t] *= kernel.uinv[t];
      std::vector<int> index;
      for (int p = 0; p < kernel.na; p++) {
        if (std::fabs(expected[p]) > nodelp::TINY)
          index.push_back(p);
        else
          expected[p] = 0;
      }
      double density = 1e9;  // the solve is dense
      kernel.ftran(v, density);
      REQUIRE(std::memcmp(v.a.data(), expected.data(),
                          expected.size() * sizeof(double)) == 0);
      REQUIRE(std::vector<int>(v.ix.begin(), v.ix.begin() + v.nz) == index);
      // Nothing is left behind for the next solve
      for (const uint64_t word : kernel.B) REQUIRE(word == 0);
      std::fill(v.a.begin(), v.a.end(), 0.0);
      v.nz = v.nk = 0;
    }
  }
  REQUIRE(num_sparse > 1000);
}

TEST_CASE("node-lp-step-same-bits", "[highs_test_mip_solver]") {
  // After a step the node LP kernel updates several positions at a time. The
  // search path stays the same only if that gives the bits of a plain loop, and
  // lists the infeasible positions in its order, since that decides ties
  typedef nodelp::HighsNodeLp Kernel;
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  auto value = [&]() {
    // Few values, so that sides and tolerances are met exactly, or any
    if (below(2)) return 0.5 * (below(9) - 4);
    return std::ldexp(static_cast<double>(random() >> 11) + 1, below(8) - 56) *
           (below(2) ? 1 : -1);
  };
  // NaNs count as equal, as the compiler may swap the terms of a sum
  auto same = [](const std::vector<double>& a, const std::vector<double>& b) {
    for (size_t k = 0; k < a.size(); k++)
      if (std::memcmp(&a[k], &b[k], sizeof(double)) &&
          !(std::isnan(a[k]) && std::isnan(b[k])))
        return false;
    return a.size() == b.size();
  };
  HighsInt num_listed = 0;
  HighsInt num_tail = 0;
  for (int trial = 0; trial < 6000; trial++) {
    const int num_row = 1 + below(trial % 2 ? 12 : 90);
    // 0: every position. 1: positions in a list, with the values there.
    // 2: the same with the values of the column and of tau packed.
    // 3: the values of tau at the positions, without the tiny ones
    const int kind = below(4);
    const bool finite = below(5) > 0;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    auto load = [&](Kernel& kernel) {
      kernel.load(0, num_row, {0}, {}, {}, {}, {}, {},
                  std::vector<double>(num_row, 0.0),
                  std::vector<double>(num_row, 0.0), 0.0);
    };
    Kernel wide;
    load(wide);
    const int size = static_cast<int>(wide.xb.size());
    std::vector<int> order(size);
    for (int p = 0; p < size; p++) order[p] = p;
    std::shuffle(order.begin(), order.end(), random);
    for (int p : order) {
      wide.xb[p] = below(6) ? value() : -0.0;
      wide.lb[p] = below(4) ? value() : -kHighsInf;
      wide.ub[p] = below(4) ? std::max(value(), wide.lb[p]) : kHighsInf;
      wide.ptb[p] = below(2) ? 1e-6 : 0.5;
      wide.least[p] = below(2) ? 1.0 : 0.25;
      wide.w[p] = 0.5 * wide.least[p] + below(3) * std::fabs(value());
      const double q =
          std::max(wide.lb[p] - wide.xb[p], wide.xb[p] - wide.ub[p]);
      const bool is = q > wide.ptb[p];
      wide.inf[p] = is ? q * q : 0.0;
      // A position can stay in the list after it became feasible
      if (is || below(4) == 0) {
        wide.il[wide.nil++] = p;
        wide.inl[p] = 1;
      }
    }

    const int num = kind == 0 ? size : below(size + 1);
    std::vector<double> col(size), tau(size);
    bool has_zero = false;
    for (int k = 0; k < size; k++) {
      do col[k] = value();
      while (col[k] == 0);
      if (kind == 0 && below(3) == 0) {
        col[k] = below(2) ? 0.0 : -0.0;
        has_zero = true;
      }
      const int choice = below(6);
      tau[k] = choice == 0 ? 0.0 : choice == 1 ? 1e-15 * value() : value();
      if (finite) continue;
      if (below(8) == 0) tau[k] = below(2) ? nan : kHighsInf;
      if (below(8) == 0) wide.xb[k] = nan;
    }
    const double thp = value(), nw = std::fabs(value()), kai = value();
    std::shuffle(order.begin(), order.end(), random);

    // the loop that all others have to agree with
    std::vector<double> x = wide.xb, w = wide.w, inf = wide.inf;
    std::vector<uint8_t> listed(wide.inl.begin(), wide.inl.end());
    std::vector<int> list(wide.il.begin(), wide.il.begin() + wide.nil);
    for (int k = 0; k < num; k++) {
      const int p = kind == 0 ? k : order[k];
      const double v = col[kind == 1 ? p : k];
      double t = tau[kind == 1 || kind == 3 ? p : k];
      if (kind == 3 && !(std::fabs(t) > nodelp::TINY)) t = 0;
      if (v == 0) continue;
      x[p] -= thp * v;
      const double weight = w[p] + v * (nw * v + kai * t);
      w[p] = weight < wide.least[p] ? wide.least[p] : weight;
      const double under = wide.lb[p] - x[p], over = x[p] - wide.ub[p];
      const double q = under < over ? over : under;
      inf[p] = q > wide.ptb[p] ? q * q : 0.0;
      if (!(q > wide.ptb[p])) continue;
      if (!listed[p]) list.push_back(p);
      listed[p] = 1;
    }

    auto step = [&](Kernel& kernel) {
      const Kernel::Listed at = {order.data()};
      const Kernel::All all = Kernel::All();
      const double *c = col.data(), *t = tau.data();
      if (kind == 0) kernel.step(num, all, all, c, all, t, thp, nw, kai);
      if (kind == 1) kernel.step(num, at, at, c, at, t, thp, nw, kai);
      if (kind == 2) kernel.step(num, at, all, c, all, t, thp, nw, kai);
      if (kind == 3)
        kernel.step(num, at, all, c, Kernel::NotTiny{at}, t, thp, nw, kai);
    };
    auto agree = [&](const Kernel& kernel) {
      REQUIRE(same(kernel.xb, x));
      REQUIRE(same(kernel.w, w));
      REQUIRE(same(kernel.inf, inf));
      REQUIRE(std::vector<uint8_t>(kernel.inl.begin(), kernel.inl.end()) ==
              listed);
      REQUIRE(std::vector<int>(kernel.il.begin(),
                               kernel.il.begin() + kernel.nil) == list);
    };
    num_listed += static_cast<HighsInt>(list.size()) - wide.nil;
    num_tail += num % 4 != 0;
#ifdef HIGHS_NODE_LP_WIDE
    Kernel narrow;
    load(narrow);
    narrow.xb = wide.xb;
    narrow.lb = wide.lb;
    narrow.ub = wide.ub;
    narrow.ptb = wide.ptb;
    narrow.least = wide.least;
    narrow.w = wide.w;
    narrow.inf = wide.inf;
    narrow.il = wide.il;
    narrow.inl = wide.inl;
    narrow.nil = wide.nil;
    narrow.wide = false;  // as without AVX2
    step(narrow);
    if (!finite && has_zero) {
      // Where the column is zero the loop above does nothing, and the others
      // take in a value that isn't finite. They still have to agree
      x = narrow.xb;
      w = narrow.w;
      inf = narrow.inf;
      listed.assign(narrow.inl.begin(), narrow.inl.end());
      list.assign(narrow.il.begin(), narrow.il.begin() + narrow.nil);
    }
    agree(narrow);
#else
    if (!finite && has_zero) continue;
#endif
    step(wide);
    agree(wide);
  }
  REQUIRE(num_listed > 1000);
  REQUIRE(num_tail > 1000);
}

TEST_CASE("node-lp-not-tiny", "[highs_test_mip_solver]") {
  // The node LP kernel leaves out the tiny entries of a row or column, and a
  // NaN as well. Kept in a weight, a NaN would hide its row from the next LPs
  const double tiny = 1e-14;
  const double less = std::nextafter(tiny, 0.0);
  const double more = std::nextafter(tiny, 1.0);
  std::vector<double> values = {0.0,  1e-320, less,      tiny,
                                more, 1.0,    kHighsInf, std::nan("")};
  std::mt19937_64 random(1);
  for (int k = 0; k < 100000; k++) {
    const uint64_t bits = random();
    double v;
    std::memcpy(&v, &bits, sizeof(double));
    values.push_back(v);
  }
  bool all = true;
  for (double value : values)
    for (double v : {value, -value}) {
      uint64_t bits;
      std::memcpy(&bits, &v, sizeof(double));
      all = all && nodelp::HighsNodeLp::notTiny(bits) == (std::fabs(v) > tiny);
    }
  REQUIRE(all);
}

TEST_CASE("node-lp-nearest-power", "[highs_test_mip_solver]") {
  // The scales of the node LP kernel are powers of two, found from the bits of
  // a number. They have to be those of the library functions, also next to the
  // limit between two powers
  std::mt19937_64 random(1);
  const uint64_t root = 0x6A09E667F3BCD;  // the mantissa of sqrt(2)
  auto check = [](uint64_t bits) {
    double v;
    std::memcpy(&v, &bits, sizeof(double));
    const double power = nodelp::HighsNodeLp::nearestPower(v);
    const double expected = std::exp2(std::round(std::log2(v)));
    return power == expected || (std::isnan(power) && std::isnan(expected));
  };
  // zero, denormal, infinite and negative numbers, and NaN
  const uint64_t sign = uint64_t{1} << 63, inf = uint64_t{2047} << 52;
  bool all = true;
  for (uint64_t bits : {uint64_t{0}, uint64_t{1}, root, inf, inf + 1,
                        inf + root, inf + (uint64_t{1} << 51)})
    all = check(bits) && check(sign + bits) && all;
  all = check(sign + (uint64_t{1023} << 52)) && all;
  for (uint64_t exponent = 1; exponent < 2047; exponent++) {
    const uint64_t power = exponent << 52;
    all = check(power) && check(power + (uint64_t{1} << 52) - 1) && all;
    for (int shift = 0; shift < 51; shift++) {
      const uint64_t off = uint64_t{1} << shift;
      for (uint64_t mantissa : {root - off - 1, root - off, root - off + 1,
                                root + off - 1, root + off, root + off + 1})
        if (mantissa < uint64_t{1} << 52) all = check(power + mantissa) && all;
    }
    for (int k = 0; k < 50; k++) all = check(power + (random() >> 12)) && all;
  }
  REQUIRE(all);
}

TEST_CASE("node-lp-ratio-test-groups", "[highs_test_mip_solver]") {
  // The ratio test of the node LP kernel moves its candidates lazily, and lists
  // only a few if it can. The search path stays the same only if the groups and
  // their order, which decides ties, are those of lists with plain swaps
  typedef nodelp::HighsNodeLp Kernel;
  struct Candidate {
    double alpha, dual;
    int var;
  };
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  HighsInt num_taken = 0;
  HighsInt num_later = 0;  // groups after the first
  HighsInt num_all = 0;    // tests that take every candidate
  for (int trial = 0; trial < 30000; trial++) {
    const int num_var = 1 + below(trial % 2 ? 6 : 40);
    Kernel kernel;
    kernel.load(0, num_var, {0}, {}, {}, {}, {}, {},
                std::vector<double>(num_var, 0.0),
                std::vector<double>(num_var, 0.0), 0.0);
    // Few values, so that there are many ties, or any
    const bool few = below(2) > 0;
    auto size = [&]() {
      return few ? 0.1 * (1 + below(7)) : std::ldexp(1.0 + random() % 1000, -9);
    };
    std::vector<int> order(num_var);
    for (int j = 0; j < num_var; j++) order[j] = j;
    std::shuffle(order.begin(), order.end(), random);
    const bool degenerate = below(4) == 0;
    const bool boxed = below(3) > 0;
    // Next to a large dual value the tolerance is a rounding error, and the
    // candidate that sets the step can end outside it
    const double large = below(2) ? 1 : 1e12;
    kernel.nt = below(num_var + 1);
    for (int k = 0; k < num_var; k++) {
      const int j = order[k];
      kernel.tj[k] = j;
      kernel.ta[k] = (below(2) ? 1 : -1) * size();
      if (below(8) == 0) kernel.ta[k] *= 1e-9;
      const int move = below(12) == 0  ? 2
                       : below(8) == 0 ? 0
                                       : below(2) * 2 - 1;
      kernel.mv[j] = static_cast<int8_t>(move);
      // A dual value can have the wrong sign by less than the tolerance
      const int choice = below(degenerate ? 2 : 8);
      const double dual = choice == 0   ? 0.0
                          : choice == 1 ? -1e-8 * below(10)
                                        : large * size();
      kernel.d[j] =
          move == 2 ? 1e-9 * (below(3) - 1) : (move == 0 ? 1 : move) * dual;
      const bool box = move != 2 && (boxed || below(4) == 0);
      kernel.lo[j] = move == 2 || (!box && move < 0) ? -kHighsInf : 0.0;
      kernel.up[j] = move == 0 ? 0.0 : box || move < 0 ? size() : kHighsInf;
    }
    const double sg = below(2) ? 1 : -1;
    const double least = below(2) ? 1e-9 : 1e-6;
    const double delta = below(12) * size();

    std::vector<Candidate> all;
    for (int k = 0; k < kernel.nt; k++) {
      const int j = kernel.tj[k], move = kernel.mv[j];
      const Candidate c = {
          move == 2 ? std::fabs(kernel.ta[k]) : kernel.ta[k] * sg * move,
          move == 2 ? 0.0 : kernel.d[j] * move, j};
      if (c.alpha > least) all.push_back(c);
    }
    std::vector<int> begin(1, 0);
    double left = delta;
    size_t num = 0;
    for (bool first = true; num < all.size() && !(left < 0); first = false) {
      double step = kHighsInf;
      size_t at = 0;
      for (size_t k = num; k < all.size(); k++)
        if (all[k].dual + kernel.dtol < step * all[k].alpha) {
          step = (all[k].dual + kernel.dtol) / all[k].alpha;
          at = k;
        }
      const size_t num0 = num;
      for (size_t k = num; k < all.size(); k++) {
        if (!(all[k].dual <= step * all[k].alpha) && (first || k != at))
          continue;
        left -= (kernel.up[all[k].var] - kernel.lo[all[k].var]) * all[k].alpha;
        std::swap(all[k], all[num++]);
      }
      if (num > num0) begin.push_back(static_cast<int>(num));
    }

    int num_group = 0;
    for (const bool shortcut : {false, true}) {
      kernel.fewTaken = shortcut;
      double slope = delta;
      num_group = kernel.groups(sg, least, slope);
      REQUIRE(std::vector<int>(kernel.grpv.begin(),
                               kernel.grpv.begin() + num_group + 1) == begin);
      REQUIRE(slope == left);
      for (size_t k = 0; k < num; k++) {
        REQUIRE(kernel.cand[k].j == all[k].var);
        REQUIRE(kernel.cand[k].a == all[k].alpha);
        REQUIRE(kernel.cand[k].dj == all[k].dual);
        REQUIRE(kernel.cand[k].range ==
                kernel.up[all[k].var] - kernel.lo[all[k].var]);
      }
    }
    num_taken += static_cast<HighsInt>(num);
    num_later += num_group > 1;
    num_all += num > 0 && num == all.size();
  }
  REQUIRE(num_taken > 20000);
  REQUIRE(num_later > 1000);
  REQUIRE(num_all > 1000);
}

TEST_CASE("node-lp-misplaced-variables", "[highs_test_mip_solver]") {
  // After a refactorisation the node LP kernel looks only at the nonbasic
  // variables that it lists as misplaced. side() has to leave all others as
  // they are, to the sign of a zero, and to change those that are listed
  typedef nodelp::HighsNodeLp Kernel;
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  const int num_var = 40000;
  Kernel kernel;
  kernel.load(0, num_var, {0}, {}, {}, {}, {}, {},
              std::vector<double>(num_var, 0.0),
              std::vector<double>(num_var, 0.0), 0.0);
  const double duals[] = {0.0,     1e-7,   1.0000001e-7, 0.9999999e-7,
                          2.5e-15, 0.3125, 1e30,         kHighsInf};
  const double bounds[] = {0.0, -0.0, 1.0, -3.0, 1e-300};
  for (int j = 0; j < num_var; j++) {
    double lower = below(3) ? bounds[below(5)] : -kHighsInf;
    double upper = below(3) ? bounds[below(5)] : kHighsInf;
    if (lower > upper) std::swap(lower, upper);
    kernel.lo[j] = lower;
    kernel.up[j] = upper;
    kernel.d[j] = (below(2) ? 1 : -1) * duals[below(8)];
    if (below(50) == 0) kernel.d[j] = std::nan("");
    // as after an earlier look at the variable, or with another zero
    const bool at_upper =
        upper < kHighsInf && (lower == -kHighsInf || below(2));
    kernel.mv[j] = lower == upper                              ? 0
                   : lower == -kHighsInf && upper == kHighsInf ? 2
                   : at_upper                                  ? -1
                                                               : 1;
    kernel.x[j] = kernel.mv[j] == 2 ? 0.0 : kernel.mv[j] < 0 ? upper : lower;
    if (kernel.x[j] == 0 && below(4) == 0) kernel.x[j] = -kernel.x[j];
    if (below(20) == 0 && (lower == -kHighsInf) != (upper == kHighsInf)) {
      // a step from bound to bound over an infinite range
      kernel.mv[j] = lower == -kHighsInf ? 1 : -1;
      kernel.x[j] = lower == -kHighsInf ? lower : upper;
    }
    if (below(10) == 0) kernel.pos[j] = 0;  // basic
  }
  std::vector<int> list(num_var + 1);
  list.resize(kernel.listMisplaced(list.data()));
  std::vector<bool> listed(num_var, false);
  for (int j : list) listed[j] = true;
  REQUIRE(std::is_sorted(list.begin(), list.end()));
  auto same = [](double a, double b) {
    return !std::memcmp(&a, &b, sizeof(double));
  };
  bool all = true;
  HighsInt num_moved = 0;
  for (int j = 0; j < num_var; j++) {
    const double x = kernel.x[j], d = kernel.d[j], c = kernel.c[j];
    const int move = kernel.mv[j];
    if (kernel.pos[j] != kernel.Z) {
      all = all && !listed[j];
      continue;
    }
    const double value = kernel.side(j);
    const bool moved = !same(value, x) || kernel.mv[j] != move ||
                       !same(kernel.d[j], d) || !same(kernel.c[j], c);
    all = all && listed[j] == (moved || move == 2);
    num_moved += moved;
  }
  REQUIRE(all);
  REQUIRE(num_moved > 5000);
}

TEST_CASE("network-cut-dropped-term", "[highs_test_mip_solver]") {
  // a fixed-charge network of five node pairs a, b. a column x runs from b to a
  // with coefficient 1 at a and -0.9999999991 at b, and has a bound of 1e9.
  // summed over the pair it keeps 9e-10, which is worth 0.9 of the demand of 1.
  // the point with every x = 1e9, z = 999999999.1, f = 0.1, y = 1 and the rest
  // zero is exactly feasible at cost 50. a cut-set inequality that drops the
  // 9e-10 cuts it off: HiGHS then returned 30000
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/network-cut-dropped-term.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 50) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("box-search-best-point", "[highs_test_mip_solver]") {
  // Knapsacks with 12 columns, small enough to try every point. The boxes fix
  // the first columns at a point that is not the best one
  const HighsInt num_col = 12;
  const HighsInt num_row = 3;
  std::mt19937 random(1);
  const auto draw = [&](HighsInt from, HighsInt to) {
    return from + static_cast<HighsInt>(random() % (to - from + 1));
  };
  HighsInt num_better = 0;
  for (HighsInt k = 0; k < 60; k++) {
    HighsLp lp;
    lp.num_col_ = num_col;
    lp.num_row_ = num_row;
    lp.col_lower_.assign(num_col, 0);
    lp.col_upper_.assign(num_col, 1);
    lp.integrality_.assign(num_col, HighsVarType::kInteger);
    lp.row_lower_.assign(num_row, -kHighsInf);
    lp.row_upper_.assign(num_row, 0);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    for (HighsInt i = 0; i < num_col; i++) {
      // Costs close to the mean weight, so that bounds are weak
      double cost = -draw(1, 9);
      for (HighsInt r = 0; r < num_row; r++) {
        const HighsInt weight = draw(10, 99);
        lp.a_matrix_.index_.push_back(r);
        lp.a_matrix_.value_.push_back(weight);
        lp.row_upper_[r] += 0.4 * weight;
        cost -= std::floor(weight / 3.0);
      }
      lp.col_cost_.push_back(cost);
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    lp.setMatrixDimensions();
    const auto value = [&](HighsInt set) {
      double objective = 0;
      std::vector<double> activity(num_row, 0);
      for (HighsInt i = 0; i < num_col; i++) {
        if (!(set >> i & 1)) continue;
        objective += lp.col_cost_[i];
        for (HighsInt r = 0; r < num_row; r++)
          activity[r] += lp.a_matrix_.value_[i * num_row + r];
      }
      for (HighsInt r = 0; r < num_row; r++)
        if (activity[r] > lp.row_upper_[r]) return kHighsInf;
      return objective;
    };
    // The point takes the columns in turn while they fit
    HighsInt point = 0;
    for (HighsInt i = 0; i < num_col; i++)
      if (value(point | 1 << i) < kHighsInf) point |= 1 << i;
    const HighsInt num_fixed = draw(0, 6);
    const HighsInt fixed = (1 << num_fixed) - 1;
    double best = value(point);
    for (HighsInt set = 0; set < 1 << num_col; set++)
      if ((set & fixed) == (point & fixed)) best = std::min(best, value(set));
    num_better += best < value(point);

    const HighsBoxModel model(lp, HighsBasis(), 1e-6);
    HighsBranchingCosts costs;
    costs.up.assign(num_col, 1);
    costs.down.assign(num_col, 1);
    costs.numUp.assign(num_col, 0);
    costs.numDown.assign(num_col, 0);
    for (const bool pauses : {false, true}) {
      double found = value(point);
      HighsBox box(model);
      bool open = box.reset(lp.col_lower_, lp.col_upper_, found - 0.5);
      for (HighsInt i = 0; i < num_fixed; i++)
        open = open && box.fix(i, point >> i & 1);
      if (open) {
        HighsBoxSearch search(1e-6);
        std::vector<HighsInt> cols;
        box.extract(search.model().lp, search.model().basis, cols);
        if (cols.empty()) {
          // Propagation has left one point
          found = search.model().lp.offset_;
        } else {
          search.start(cols, costs, found - 0.5);
          HighsInt num_asked = 0;
          HighsBoxSearch::Status status;
          do {
            status = search.advance(
                [&]() { return pauses && ++num_asked % 2 == 1; },
                [&](const std::vector<double>&, double objective) {
                  found = objective;
                  return objective - 0.5;
                });
          } while (status == HighsBoxSearch::Status::kPaused);
          REQUIRE(status == HighsBoxSearch::Status::kFinished);
        }
      }
      REQUIRE(std::fabs(found - best) < 1e-6);
    }
  }
  REQUIRE(num_better > 20);
}

TEST_CASE("box-search-reduced-cost", "[highs_test_mip_solver]") {
  // Twice min -4 x + y with 2 x - 0.125 y <= 1, x binary and y up to 8, and
  // twelve binaries that cost -1 each and of which two can be 1.
  // The LP has both x = 0.5 and costs -6, and each y is 0 with a reduced cost
  // of 0.75. The best point has both x = 0 and costs -2. Below a limit of -1.5
  // the reduced costs keep each y at 6 or less, so each x has to be 0 and
  // nothing is left to branch on. A limit of 5.5 lets y reach 8, and the search
  // has to branch
  const HighsInt num_col = 16;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 3;
  lp.col_cost_.assign(num_col, -1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 1);
  lp.integrality_.assign(num_col, HighsVarType::kInteger);
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_ = {1, 1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_.resize(num_col + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
  lp.a_matrix_.index_.assign(num_col, 2);
  lp.a_matrix_.value_.assign(num_col, 1);
  for (const HighsInt row : {0, 1}) {
    const HighsInt x = 2 * row;
    const HighsInt y = x + 1;
    lp.col_cost_[x] = -4;
    lp.col_cost_[y] = 1;
    lp.col_upper_[y] = 8;
    lp.a_matrix_.index_[x] = lp.a_matrix_.index_[y] = row;
    lp.a_matrix_.value_[x] = 2;
    lp.a_matrix_.value_[y] = -0.125;
  }
  lp.setMatrixDimensions();
  std::vector<HighsInt> cols(num_col);
  std::iota(cols.begin(), cols.end(), 0);
  HighsBranchingCosts costs;
  costs.up.assign(num_col, 1);
  costs.down.assign(num_col, 1);
  costs.numUp.assign(num_col, 0);
  costs.numDown.assign(num_col, 0);
  for (const bool tightens : {true, false}) {
    HighsBoxSearch search(1e-6);
    search.model().lp = lp;
    search.start(cols, costs, tightens ? -1.5 : 5.5);
    double best = kHighsInf;
    // The search asks before every LP: one, and one more in the tighter box
    HighsInt num_lps = 0;
    const HighsBoxSearch::Status status = search.advance(
        [&]() {
          ++num_lps;
          return false;
        },
        [&](const std::vector<double>&, double objective) {
          best = objective;
          return objective - 0.5;
        });
    REQUIRE(status == HighsBoxSearch::Status::kFinished);
    REQUIRE(std::fabs(best + 2) < 1e-6);
    REQUIRE((num_lps == 2) == tightens);
  }
}

TEST_CASE("box-search-time-limit", "[highs_test_mip_solver]") {
  // A single LP of a box can take a lane minutes in a large model. The search
  // used to read no clock before the LP was solved
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_.assign(2, -1);
  lp.col_lower_.assign(2, 0);
  lp.col_upper_.assign(2, 1);
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1.5};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.setMatrixDimensions();
  HighsBranchingCosts costs;
  costs.up = costs.down = {1, 1};
  costs.numUp = costs.numDown = {0, 0};
  for (const bool late : {false, true}) {
    HighsBoxSearch search(1e-6, [&]() { return late; });
    search.model().lp = lp;
    search.start({0, 1}, costs, 0.0);
    const HighsBoxSearch::Status status =
        search.advance([]() { return false; },
                       [](const std::vector<double>&, double objective) {
                         return objective - 0.5;
                       });
    REQUIRE(status == (late ? HighsBoxSearch::Status::kFailed
                            : HighsBoxSearch::Status::kFinished));
  }
}

TEST_CASE("doubleton-equation-ratio", "[highs_test_mip_solver]") {
  // The ratio of the coefficients is next to an integer, and rounding it moves
  // the row by more than the feasibility tolerance over the range of a column
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  SECTION("one side is no multiple after rounding") {
    // x0 = 40000 and x1 = 1271906 are feasible. It used to end at 5
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = {0, 0, 5};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {40000, 4000000, 1};
    lp.row_lower_ = {2463811.99998704};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.start_ = {0, 3};
    lp.a_matrix_.index_ = {0, 1, 2};
    lp.a_matrix_.value_ = {-2.000000000324, 2, -4};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 0);
  }

  SECTION("no value of the binary column is left") {
    // It used to end as infeasible
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = {0, 3, 0};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {24000000, 1, 1};
    lp.row_lower_ = {96000004.0012};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.start_ = {0, 3};
    lp.a_matrix_.index_ = {0, 1, 2};
    lp.a_matrix_.value_ = {4.00000000005, 4, 5};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 3);
  }

  SECTION("column without a lower bound") {
    // It used to end as infeasible
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = {0, -6, 0, 0, 0};
    lp.col_lower_ = {-kHighsInf, -1, 0, -1000, 0};
    lp.col_upper_ = {14000000, 0, 0, kHighsInf, 1};
    lp.row_lower_ = {521500, -kHighsInf, 41999999.98928167};
    lp.row_upper_ = {kHighsInf, -55999997, 41999999.98928167};
    lp.a_matrix_.start_ = {0, 2, 4, 7};
    lp.a_matrix_.index_ = {2, 4, 0, 1, 0, 3, 4};
    lp.a_matrix_.value_ = {-1, 521600, -4, 3, 2.999999999235, -1, -0.00000833};
    lp.integrality_.assign(5, HighsVarType::kInteger);
    lp.integrality_[4] = HighsVarType::kContinuous;
    checkOptimumOfPresolve(lp, 0);
  }

  SECTION("the side misses a multiple by what the rounding hides") {
    // All numbers are exact doubles, and x0 = -x1 = 2^32 - 3 is feasible with
    // (1 + 2^-50) x0 + x1 = 2^-18 up to 3e-15. Presolve used to say infeasible
    const double large = std::ldexp(1.0, 32);
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = {1, 0};
    lp.col_lower_ = {large - 3, -large - 5};
    lp.col_upper_ = {large, 0};
    lp.row_lower_ = {std::ldexp(1.0, -18)};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {1 + std::ldexp(1.0, -50), 1};
    lp.integrality_.assign(2, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, large - 3);
  }

  SECTION("decimals on unbounded columns") {
    // 0.3 is not three times 0.1 in doubles, but this must not keep the row
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = {1, 1};
    lp.col_lower_.assign(2, -kHighsInf);
    lp.col_upper_.assign(2, kHighsInf);
    lp.row_lower_ = {0.7, -50};
    lp.row_upper_ = {0.7, kHighsInf};
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 0, 1};
    lp.a_matrix_.value_ = {0.3, 0.1, 1, 2};
    lp.integrality_.assign(2, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, -17);

    // allow no other rule that can be switched off
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    HighsInt rule_off = 0;
    for (HighsInt rule = 0; rule <= kPresolveRuleLastAllowOff; rule++)
      if (rule != kPresolveRuleDoubletonEquation) rule_off += 1 << rule;
    REQUIRE(h.setOptionValue("presolve_rule_off", rule_off) ==
            HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.presolve() == HighsStatus::kOk);
    REQUIRE(h.getPresolvedLp().num_row_ < 2);
    REQUIRE(h.getPresolvedLp().num_col_ < 2);

    h.resetThreadScheduler(true);
  }
}

TEST_CASE("implied-bound-of-decimal-side", "[highs_test_mip_solver]") {
  // x4 = 1 leaves 1.46e-7 x2 = 1.2556e-6, so x2 = 8.6 and x1 = 0. The side is
  // no double, and the rounding error moves the bound of x2 from the first row
  // by 2.5e-10. The second row multiplies that by 779500. Presolve used to say
  // infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {55000000, 8.6, 1};
  lp.row_lower_ = {-2.9999987444, -6703700};
  lp.row_upper_ = {-2.9999987444, -6703700};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1};
  lp.a_matrix_.value_ = {4e-10, 1.46e-7, -3, 20, -779500};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("doubleton-chain-with-large-bounds", "[highs_test_mip_solver]") {
  // x_k = 1e14 x_(k-1), and x1 has bounds of 1000. Presolve passes them on
  // to x4 as bounds of 1e45. The activity of the last row in probing then lost
  // the term of y, and the solver ended with y = 0
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 6;
  lp.col_cost_ = {-9, 0, 3, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, -kHighsInf, -1000, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1, 10, kHighsInf, 1000, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {0, 0, 0, 0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, 0, 0, 0, 10};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12};
  lp.a_matrix_.index_ = {1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 0, 6};
  lp.a_matrix_.value_ = {-1, 1, -1e14, 1, -1e14, 1, -1e14, 1, -1e14, 1, 2, -3};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  checkOptimumOfPresolve(lp, -9);
}

TEST_CASE("small-coefficient-of-unbounded-column", "[highs_test_mip_solver]") {
  // x0 has no lower bound, so its term of 3.6e-13 x0 can take any value. It
  // used to be dropped, and no integer x1 satisfies the equation without it
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-kHighsInf, 0};
  lp.col_upper_ = {44000000, 4400};
  lp.row_lower_ = {6059.999841599982};
  lp.row_upper_ = {6059.999841599982};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {3.6e-13, 2};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  // The first solve leaves it out, and the second one has it
  checkOptimum(lp, kHighsOnString, 0, true);
  checkOptimum(lp, kHighsOffString, 0, true);
}

TEST_CASE("cancelled-value-of-unbounded-column", "[highs_test_mip_solver]") {
  // The value 8.3e-14 is what a sum left that should be zero. The six equations
  // add up to 8.3e-14 x11 = 0, up to rounding errors. That fixed x11 near zero,
  // and the optimum was 113.81, although x11 = 16.54 misses its row by only
  // 1.4e-12. The first solve leaves the value out. The second has it, so it
  // loses that solution and must return the one that it started from
  HighsLp lp;
  lp.num_col_ = 12;
  lp.num_row_ = 11;
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 6};
  lp.col_lower_ = {26.84, 22.02, 28.24, -5000, -kHighsInf, -5000,
                   -5000, 0,     0,     -5000, -5000,      0};
  lp.col_upper_.assign(12, kHighsInf);
  lp.col_upper_[1] = 67;
  lp.integrality_.assign(12, HighsVarType::kContinuous);
  lp.integrality_[7] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 0,     -kHighsInf, -kHighsInf, 0,    -3.64,
                   -12.58,     29.73, -21.22,     16.54,      -8.83};
  lp.row_upper_ = {0,      kHighsInf, 100000, 0,     kHighsInf, -3.64,
                   -12.58, 29.73,     -21.22, 16.54, -8.83};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 8, 11, 13, 15, 19, 21, 23, 25, 26};
  lp.a_matrix_.index_ = {6, 7,  6, 8, 0, 1, 6, 7, 0, 2,  9, 10, 11,
                         3, 11, 3, 4, 6, 9, 4, 5, 5, 10, 6, 10, 9};
  lp.a_matrix_.value_ = {1,    -5000, -1,     1,  1,
                         -1,   1.6,   100000, -1, 1,
                         -1.6, 1,     1,      -1, 8.326672684688674e-14,
                         1,    -1,    -1,     -1, 1,
                         -1,   1,     1,      1,  -1,
                         1};
  checkOptimum(lp, kHighsOnString, 99.24, true);
  checkOptimum(lp, kHighsOffString, 99.24, true);
}

TEST_CASE("small-value-counts-at-huge-value", "[highs_test_mip_solver]") {
  // At x1 = 5e10 its term of 1e-10 x1 satisfies the first row alone. Without
  // the term, x0 has to be 5
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0.1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {10, kHighsInf, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {5, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 2};
  lp.a_matrix_.value_ = {1, 1e-10, 1, -1};
  // The second solve has the term
  checkOptimum(lp, kHighsOnString, 0, true);
  checkOptimum(lp, kHighsOffString, 0, true);
}

TEST_CASE("small-value-counts-in-small-row", "[highs_test_mip_solver]") {
  // min y - i,  1e-7 y + 9e-10 x >= 2e-6,  x + w <= 1,  w + 2 i <= 3
  // The term of x is below 1e-9, but the coefficient of y is small as well. At
  // x = 1 the term moves y by 0.009. So no size of a term is negligible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 0, -1};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 5};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[3] = HighsVarType::kInteger;
  lp.row_lower_ = {2e-6, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 1, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3};
  lp.a_matrix_.value_ = {1e-7, 9e-10, 1, 1, 1, 2};
  checkOptimum(lp, kHighsOnString, 18.991, true);
  checkOptimum(lp, kHighsOffString, 18.991, true);

  // The same with an integer column z <= 3 of coefficient 1 in the row, and its
  // side at 3 + 2e-6
  HighsLp large = lp;
  large.num_col_ = 5;
  large.col_cost_.push_back(0);
  large.col_lower_.push_back(0);
  large.col_upper_.push_back(3);
  large.integrality_.push_back(HighsVarType::kInteger);
  large.row_lower_[0] = 3 + 2e-6;
  large.a_matrix_.start_ = {0, 3, 5, 7};
  large.a_matrix_.index_ = {0, 1, 4, 1, 2, 2, 3};
  large.a_matrix_.value_ = {1e-7, 9e-10, 1, 1, 1, 1, 2};
  checkOptimum(large, kHighsOnString, 18.991, true);
  checkOptimum(large, kHighsOffString, 18.991, true);

  // The term is in a row of its own, v = 9e-10 x, and the first has v instead
  HighsLp two = lp;
  two.num_col_ = 5;
  two.num_row_ = 4;
  two.col_cost_.push_back(0);
  two.col_lower_.push_back(0);
  two.col_upper_.push_back(kHighsInf);
  two.integrality_.push_back(HighsVarType::kContinuous);
  two.row_lower_.push_back(0);
  two.row_upper_.push_back(0);
  two.a_matrix_.start_ = {0, 2, 4, 6, 8};
  two.a_matrix_.index_ = {0, 4, 1, 2, 2, 3, 1, 4};
  two.a_matrix_.value_ = {1e-7, 1, 1, 1, 1, 2, -9e-10, 1};
  checkOptimum(two, kHighsOnString, 18.991, true);
  checkOptimum(two, kHighsOffString, 18.991, true);
}

TEST_CASE("solve-again-keeps-better-solution", "[highs_test_mip_solver]") {
  // The value 1.5e-14 is what a sum left that should be zero. Without it the
  // optimum is -317.47, and that solution satisfies the model within the
  // tolerance. With it, the equations fix x10 near 1200. The second solve has
  // the value, and presolve reduced it to empty. Its solution of -3954.8
  // replaced the better one
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 1;
  lp.num_col_ = 11;
  lp.num_row_ = 4;
  lp.col_cost_ = {-8, 3, 19, -26, -2, -21, -1, 26, 23, 3, 8};
  lp.col_lower_ = {0,          0,          0, -5000, 0,         0,
                   -kHighsInf, -kHighsInf, 0, -5000, -kHighsInf};
  lp.col_upper_.assign(11, kHighsInf);
  lp.col_upper_[0] = 4;
  lp.col_upper_[1] = 63;
  lp.col_upper_[4] = 4;
  lp.col_upper_[5] = 5000;
  lp.integrality_.assign(11, HighsVarType::kContinuous);
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-37.5, 67.48999999999964, 138.12, -29.99};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 8, 15, 18};
  lp.a_matrix_.index_ = {3, 7, 9, 3, 5, 6,  7, 10, 0,
                         2, 3, 5, 7, 8, 10, 5, 6,  9};
  lp.a_matrix_.value_ = {-1, 1, -1, 1,  1,  1,  -1, 1.5e-14, 2,
                         -5, 7, 5,  -7, -6, -2, -1, -1,      1};
  checkOptimum(lp, kHighsOnString, -317.47, true);
  checkOptimum(lp, kHighsOffString, -317.47, true);
}

TEST_CASE("solve-again-drops-gain-from-tolerance", "[highs_test_mip_solver]") {
  // The optimum is -1464.7652. Without the four small matrix values, the
  // solution of the first solve missed three rows by 9.9e-7 each. The flat
  // coefficients of x1 made it better by 2.8, and it replaced the optimum that
  // the second solve found, for the seeds 0 and 37
  HighsLp lp;
  lp.offset_ = -652.037776;
  lp.num_col_ = 10;
  lp.num_row_ = 5;
  lp.col_cost_ = {0.001800018, -0.00009, 0.000400049, -2.99983,  17.99983,
                  -74,         49.99982, 4.99984,     -86.00024, 9.00011};
  lp.col_lower_.assign(10, 0);
  lp.col_upper_ = {1e7, kHighsInf, 1e7, 1000, kHighsInf,
                   1,   50,        1,   50,   kHighsInf};
  lp.integrality_.assign(10, HighsVarType::kContinuous);
  for (HighsInt col : {5, 6, 7, 8})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {12182.2, -kHighsInf, 1184.99999926976, 391.2379997795,
                   -kHighsInf};
  lp.row_upper_ = {12182.2, 24364.400441, kHighsInf, 391.2379997795,
                   8751.7039997795};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 6, 11, 13, 15, 20, 23, 26, 30, 32};
  lp.a_matrix_.index_ = {3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 0, 1, 0,
                         1, 2, 3, 4, 2, 3, 4, 0, 1, 2, 0, 1, 3, 4, 3, 4};
  lp.a_matrix_.value_ = {8e-14,  -0.00037, -0.0007399999,
                         -9e-14, -5e-14,   -5e-14,
                         0.0004, 0.0008,   -7e-13,
                         -1e-5,  -3e-5,    237,
                         474,    6,        12,
                         697,    1394,     31,
                         73,     656.99,   68,
                         -51,    -153,     9,
                         18,     9,        -83,
                         -166,   85,       765,
                         0.01,   0.03};
  for (const HighsInt seed : {0, 1, 2, 3, 37}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 1);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 1464.7652) < 1e-2);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("solve-again-ends-without-result", "[highs_test_mip_solver]") {
  // The optimum is 0. The second solve keeps the value of 9.8e-16, and then its
  // search branched on x0 without end. Without presolve two nodes are enough.
  // One thread, because on a busy machine others can take most of the time
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {8, -28, 0, 0, 0, 20, 0};
  lp.col_lower_ = {-78, 0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_.assign(7, kHighsInf);
  lp.col_upper_[4] = 0;
  lp.col_upper_[5] = 5000;
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {0, 0, 0, 0, -kHighsInf};
  lp.row_upper_.assign(5, 0);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 10, 12};
  lp.a_matrix_.index_ = {4, 5, 6, 2, 3, 1, 3, 0, 1, 4, 2, 5};
  lp.a_matrix_.value_ = {1, -1, 1, 1, -1, 9.8e-16, 1, -2, 7, -8, 4, -5};
  Highs::resetThreadScheduler(true);
  for (HighsInt seed = 0; seed < 5; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("time_limit", 60);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("solve-again-denies-solution", "[highs_test_mip_solver]") {
  // u + 1e-10 z = 1,  v = 10 u >= 10,  z - w = 9000
  // Without the small value u = 1 is a solution, and it misses the first row by
  // 9e-7. With the value, v is 9e-6 below its bound, so presolve of the second
  // solve finds the MIP infeasible. One of the two has to be wrong, and only a
  // solve without presolve can tell. The solution stands in either case
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 1, 1, -1, 0, 0};
  lp.col_lower_ = {0, 10, 0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 5, 5, kHighsInf, 100};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[2] = lp.integrality_[3] = HighsVarType::kInteger;
  lp.row_lower_ = {1, 0, 9000, -kHighsInf};
  lp.row_upper_ = {1, 0, 9000, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 4, 0, 1, 4, 5, 2, 3};
  lp.a_matrix_.value_ = {1, 1e-10, -10, 1, 1, -1, 1, 1};
  HighsInt num_denied = 0;
  auto log_callback = [](int, const std::string& message,
                         const HighsCallbackOutput*, HighsCallbackInput*,
                         void* data) {
    if (message.find("after it denied the solution") != std::string::npos)
      ++*static_cast<HighsInt*>(data);
  };
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    num_denied = 0;
    Highs h;
    // The logging callback is only called when output_flag is true
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", presolve);
    h.setCallback(log_callback, &num_denied);
    h.startCallback(kCallbackLogging);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(num_denied == (presolve == kHighsOnString ? 1 : 0));
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 7) < 1e-4);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("solve-again-keeps-solution-without-room",
          "[highs_test_mip_solver]") {
  // The first solve finds the optimum of 271.34. With the two small values, the
  // second finds a point with terms of 1e19. It misses a row by 441, which
  // their rounding errors allow for, and its objective of -788.66 replaced the
  // optimum
  HighsLp lp;
  lp.offset_ = 3;
  lp.num_col_ = 9;
  lp.num_row_ = 4;
  lp.col_cost_ = {-7, -32, 4, -4, 16, 8, -2, 0, 2};
  lp.col_lower_ = {-1, -kHighsInf, -15,        -kHighsInf, -kHighsInf,
                   -8, -5000,      -kHighsInf, 0};
  lp.col_upper_ = {0, kHighsInf, 0,    kHighsInf, kHighsInf,
                   0, kHighsInf, 5000, 5000};
  lp.integrality_.assign(9, HighsVarType::kContinuous);
  for (const HighsInt col : {0, 2, 5})
    lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {-76, -18.2899999999999925, 32.959999999999938, -14.67};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 8, 11, 13};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 5, 1, 6, 7, 3, 7, 8, 6, 8};
  lp.a_matrix_.value_ = {3,  8,        1, -4, -2, 2.5e-15, -1,
                         -1, -6.2e-14, 1, 1,  1,  -1};
  for (HighsInt seed = 0; seed < 5; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("threads", 1);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    // The second solve may lack a proof
    if (h.getModelStatus() != HighsModelStatus::kUnknown)
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 271.34) < 1e-4);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("solve-again-passes-over-better-solution",
          "[highs_test_mip_solver]") {
  // The second solve ends with a point that is better than the solution of the
  // first, and needs the room for rounding errors. The solution of the first is
  // kept, but it is not optimal: the first model has an optimum of -30, where
  // it has 0, and the second is unbounded, where it has 48
  for (const bool bounded : {true, false}) {
    HighsLp lp;
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.integrality_.assign(7, HighsVarType::kContinuous);
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    if (bounded) {
      lp.col_cost_ = {-3, 0, 3, 0, 9, 0, -6};
      lp.col_lower_ = {-kHighsInf, 0,          -kHighsInf, -kHighsInf,
                       -5,         -kHighsInf, -5};
      lp.col_upper_ = {kHighsInf, 2, kHighsInf, 1, kHighsInf, kHighsInf, 5};
      lp.integrality_[4] = HighsVarType::kInteger;
      lp.row_lower_ = {0, -kHighsInf, -1.28e-16};
      lp.row_upper_ = {0, 0, -1.28e-16};
      lp.a_matrix_.start_ = {0, 3, 5, 7};
      lp.a_matrix_.index_ = {0, 2, 4, 5, 6, 2, 6};
      lp.a_matrix_.value_ = {1, -1, -3, 2, 1, -3.2e-17, 1};
    } else {
      lp.col_cost_ = {-1, 6, 12.999999999999999724, -5, 12, -9, 5};
      lp.col_lower_ = {0,          3,          -kHighsInf, -kHighsInf,
                       -kHighsInf, -kHighsInf, -1};
      lp.col_upper_ = {0, 13, 5, kHighsInf, kHighsInf, kHighsInf, 1};
      lp.integrality_[1] = HighsVarType::kInteger;
      lp.row_lower_ = {0, 8, 0};
      lp.row_upper_ = lp.row_lower_;
      lp.a_matrix_.start_ = {0, 4, 9, 11};
      lp.a_matrix_.index_ = {2, 3, 5, 6, 0, 1, 2, 4, 5, 2, 4};
      lp.a_matrix_.value_ = {2, -1, -3, 1, -1, 1, -4.6e-17, 2, 1, 1, 8.1e-17};
    }
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    // The solve without presolve may lack a proof
    if (h.getModelStatus() == HighsModelStatus::kOptimal) {
      REQUIRE(bounded);
      REQUIRE(std::fabs(h.getInfo().objective_function_value + 30) < 1e-4);
    }
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("solve-again-has-no-cutoff", "[highs_test_mip_solver]") {
  // min 1 - s,  1e-13 t + p - r = 0,  p = q,  q = s,  r = s,  s <= 0  with an
  // integer column that is in no row. The optimum is 1, and s = 1e-6 is within
  // the tolerance. The solution of the first solve was the cutoff of the
  // second. That fixed s, and the LP bound of 1 - 1e-6 stayed below the
  // objective
  HighsLp lp;
  lp.offset_ = 1;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  // Columns i, t, p, q, s, r
  lp.col_cost_ = {0, 0, 0, 0, -1, 0};
  lp.col_lower_.assign(6, -kHighsInf);
  lp.col_upper_.assign(6, kHighsInf);
  lp.col_lower_[0] = 0;
  lp.col_upper_[0] = 1;
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {0, 0, 0, 0, -kHighsInf};
  lp.row_upper_.assign(5, 0);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9, 10};
  lp.a_matrix_.index_ = {1, 2, 5, 2, 3, 3, 4, 4, 5, 4};
  lp.a_matrix_.value_ = {1e-13, 1, -1, -1, 1, -1, 1, -1, 1, 1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 1);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-5);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("second-solve-drops-no-more-values", "[highs_test_mip_solver]") {
  // The first solve leaves out 6.3e-12 of an unbounded column and 7.2e-12 of
  // a binary one. The second has to keep both. Without the second value an
  // equation became a ranged row, the LPs of nodes failed, and the search did
  // not end
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 9;
  lp.num_row_ = 6;
  lp.col_cost_ = {4, -1, 29, 1, -16, 0, 10, 0, -24};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, 0,  -kHighsInf,
                   0, -kHighsInf, -79,        -39};
  lp.col_upper_ = {kHighsInf, kHighsInf, 0,         5000,     kHighsInf,
                   1,         0,         kHighsInf, kHighsInf};
  lp.integrality_.assign(9, HighsVarType::kContinuous);
  lp.integrality_[5] = HighsVarType::kInteger;
  lp.integrality_[8] = HighsVarType::kInteger;
  lp.row_lower_ = {-4.82, 0, -16.64, 25.38, -7.2400000003339, 3.32};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 7, 9, 12, 15, 19};
  lp.a_matrix_.index_ = {1, 6, 1, 2, 4, 7, 8, 0, 3, 2,
                         3, 6, 0, 4, 7, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {-1, 1,  1, 6, -4,      -1, -6, -1, 1,      -1,
                         -1, -1, 1, 1, 6.3e-12, 1,  1,  -1, 7.2e-12};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 1000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("objective-with-tiny-cost-of-large-column",
          "[highs_test_mip_solver]") {
  // min 2 a + 1e-12 y,  a + 4e-9 x >= 1,  x <= y  with integer columns. The
  // optimum is 0.00025 at x = y = 2.5e8. The tiny cost was taken for zero, so
  // the objective counted as a multiple of 2, and a = 1 as optimal
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {2, 0, 1e-12};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, kHighsInf, kHighsInf};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 1, 2};
  lp.a_matrix_.value_ = {1, 4e-9, 1, -1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 0.00025) < 1e-5);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("small-value-counts-in-presolve-alone", "[highs_test_mip_solver]") {
  // p + 1e-10 q >= 5 with p <= 3 needs q >= 2e10. No solve follows presolve
  // here that could put the value back, so it must not end as infeasible
  HighsLp term;
  term.num_col_ = 2;
  term.num_row_ = 1;
  term.col_cost_ = {0.1, 0};
  term.col_lower_ = {0, 0};
  term.col_upper_ = {3, kHighsInf};
  term.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  term.row_lower_ = {5};
  term.row_upper_ = {kHighsInf};
  term.a_matrix_.format_ = MatrixFormat::kRowwise;
  term.a_matrix_.start_ = {0, 2};
  term.a_matrix_.index_ = {0, 1};
  term.a_matrix_.value_ = {1, 1e-10};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(term) == HighsStatus::kOk);
  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(h.getModelPresolveStatus() == HighsPresolveStatus::kReducedToEmpty);
  h.resetThreadScheduler(true);

  // The same row next to the model of mip-solve-again-if-infeasible-in-doubt.
  // The presolve that checks whether the model is infeasible needs the value
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 1, 1, 0.1, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {30, 0, 5, 2, 1, 3, kHighsInf};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  for (HighsInt col : {2, 3, 6})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {1000, 31, 31.000000005, 5};
  lp.row_upper_ = {kHighsInf, 31, 31.000000005, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8, 10};
  lp.a_matrix_.index_ = {1, 3, 0, 2, 3, 0, 2, 3, 5, 6};
  lp.a_matrix_.value_ = {1, 1000, 1, 3e-4, 1, 1, -9e-4, 1, 1, 1e-10};
  checkOptimum(lp, kHighsOnString, 1, true);
  checkOptimum(lp, kHighsOffString, 1, true);
}

TEST_CASE("cancelled-value-of-bounded-column", "[highs_test_mip_solver]") {
  // The value 1e-11 fixed x0 at zero, so x1 had to be 1. Over the bounds of x0
  // its term is far below the feasibility tolerance
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {10, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, 5};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {0, 0, 1};
  lp.a_matrix_.value_ = {1e-11, 1, 100};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("dropped-value-of-bounded-column", "[highs_test_mip_solver]") {
  // min 7 n,  x - a z = 5,  4e6 x + n >= 20000001,  z <= 1  with n integer.
  // Over the bounds of z its term is within the feasibility tolerance. Without
  // it, the first row had that much room, the second multiplied it by 4e6, and
  // n = 0 was optimal
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  // Columns n, x, z, s
  lp.col_cost_ = {7, 0, 0, 0};
  lp.col_lower_ = {0, -kHighsInf, 0, 0};
  lp.col_upper_ = {20, kHighsInf, 0, 9};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {5, 20000001, -kHighsInf};
  lp.row_upper_ = {5, kHighsInf, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2, 3};
  for (const bool tiny : {false, true}) {
    lp.col_upper_[2] = tiny ? 1e6 : 9000;
    lp.a_matrix_.value_ = {1, tiny ? -9e-13 : -1e-10, 1, 4e6, 1, 1};
    // Without presolve, the LP can use its tolerance in the same way
    checkOptimum(lp, kHighsOnString, 7);
  }
}

TEST_CASE("small-terms-of-equations", "[highs_test_mip_solver]") {
  // The term of the last coefficient of each model is within the feasibility
  // tolerance, so presolve drops it, also if it is off. The equation used to
  // keep its sides then. The LP divided the miss by the other small coefficient
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // 2e-10 x = 0,  2e-10 x + 2e-13 y = 1.5e-7,  and an integer column in no row
  // y = 750000 is feasible. Without y, x had to be 750, and the model ended as
  // infeasible
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1500, 1500000, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {0, 1.5e-7};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {0, 0, 1};
  lp.a_matrix_.value_ = {2e-10, 2e-10, 2e-13};
  checkOptimumOfPresolve(lp, 0);

  // min b,  2 b + 3e-10 x - 1e-12 y = 1.9999994,  b binary
  // The solutions have b = 1. Without y, x had to be -2000, and the model ended
  // as infeasible
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0, 0};
  lp.col_upper_ = {1, 8000, 600000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1.9999994};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {2, 3e-10, -1e-12};
  checkOptimumOfPresolve(lp, 1);

  // min b,  3e-10 x + 5e-13 y = 3.5e-7,  x <= 400000 b,  b binary
  // The optimum is 0, with y = 700000. Without y, x had to be 1167, and the
  // model ended at 1
  lp.num_row_ = 2;
  lp.col_upper_ = {1, 400000, 1400000};
  lp.row_lower_ = {3.5e-7, -kHighsInf};
  lp.row_upper_ = {3.5e-7, 0};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 2, 0, 1};
  lp.a_matrix_.value_ = {3e-10, 5e-13, -400000, 1};
  checkOptimumOfPresolve(lp, 0);

  // min b,  2 b + 3e-10 x - 1e-12 (y1 + y2 + y3) = 1.9999976,  y <= 800000
  // The solutions have b = 1 and all y at their upper bounds. Without the three
  // terms, a solution could miss the equation by 2.4e-6. So presolve drops only
  // one. If it is on, other steps add to the miss, and the MIP is solved again
  lp.num_col_ = 5;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 8000, 800000, 800000, 800000};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {1.9999976};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {2, 3e-10, -1e-12, -1e-12, -1e-12};
  checkOptimum(lp, kHighsOffString, 1);
}

TEST_CASE("side-made-from-a-range", "[highs_test_mip_solver]") {
  // Both sides of a row are finite, and one was read as the other one less or
  // plus a range. It is close to zero and has the rounding error of the larger
  // side. A small coefficient magnifies that, and both models ended as
  // infeasible
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // 1.1e-11 x >= 5.5e-10,  1e-6 x = 5e-5,  and an integer column in no row
  // Only x = 50 is feasible, and the stored side asked for 50.000004
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {100, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0.50000000055 - 0.5, 5e-5};
  lp.row_upper_ = {0.50000000055, 5e-5};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1.1e-11, 1e-6};
  checkOptimumOfPresolve(lp, 0);

  // 1e-11 x - 9e-10 y <= 5e-9,  4e-10 x + 6e-7 y <= 2e-7,  x = 500
  // Only y = 0 is feasible, and the first stored side asked for y >= 0.06.
  // This one ended as infeasible with presolve
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {5, 1000, 8000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-420381.219999995, -1539.3052998, -500};
  lp.row_upper_ = {-420381.219999995 + 420381.22, -1539.3052998 + 1539.3053,
                   -500};
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {1, 2, 1, 2, 1};
  lp.a_matrix_.value_ = {1e-11, -9e-10, 4e-10, 6e-7, -1};
  checkOptimumOfPresolve(lp, 0);
}

namespace {
// appends binary columns that are only in equations of their own
void addBinaryEquations(HighsLp& lp, const std::vector<double>& costs,
                        const std::vector<std::vector<double>>& rows,
                        const std::vector<double>& sides) {
  for (const std::vector<double>& row : rows) {
    for (size_t i = 0; i != row.size(); ++i) {
      lp.a_matrix_.index_.push_back(lp.num_col_ + static_cast<HighsInt>(i));
      lp.a_matrix_.value_.push_back(row[i]);
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
  }
  lp.row_lower_.insert(lp.row_lower_.end(), sides.begin(), sides.end());
  lp.row_upper_.insert(lp.row_upper_.end(), sides.begin(), sides.end());
  lp.num_row_ += static_cast<HighsInt>(rows.size());
  for (const double cost : costs) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(1);
    lp.integrality_.push_back(HighsVarType::kInteger);
  }
  lp.num_col_ += static_cast<HighsInt>(costs.size());
}
}  // namespace

TEST_CASE("small-term-in-scaled-row", "[highs_test_mip_solver]") {
  // 1e-12 x0 + 50 x2 + 3e-12 s x3 = 1e-12 s,  x2 = 0,  0 <= x0 <= s integer
  // x0 = s and x3 = 0 are feasible. Presolve drops the term of x0, also if it
  // is off, and the equation used to keep its sides. Then x3 had to be 1 / 3,
  // but 2.32 / s x0 + 30000 x2 + 30 x3 <= 4.02 allows only 0.134. The path
  // separator scaled the equation by 4.7e8 and cut off every solution. If s is
  // 1, then the term of x3 is dropped as well now. If s is 1000, it stays
  for (const double s : {1.0, 1000.0}) {
    HighsLp lp;
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = {-1 / s, 3, 0, 4};
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {s, 4, 11, 1};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                       HighsVarType::kContinuous, HighsVarType::kContinuous};
    lp.row_lower_ = {1e-12 * s, 21, -kHighsInf, 0};
    lp.row_upper_ = {1e-12 * s, kHighsInf, 4.02, 0};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 3, 5, 8, 9};
    lp.a_matrix_.index_ = {0, 2, 3, 1, 3, 0, 2, 3, 2};
    lp.a_matrix_.value_ = {1e-12,    50,    3e-12 * s, 7,     380000,
                           2.32 / s, 30000, 30,        139000};
    addBinaryEquations(
        lp, {-2, 5, 0, -3, 8, -5, 0, 7, 5, -1, 5, -1, 7},
        {{54, 20, 45, 64, 35, 38, 86, 94, 97, 34, 89, 67, 52},
         {14, 89, 30, 75, 60, 72, 36, 57, 72, 97, 73, 24, 12}},
        {577, 533});
    // The binaries cost 23. If the first row holds exactly, then x1 = 3 for
    // s = 1, and x0 = 999 for s = 1000. Within the tolerance, x0 = s and
    // x3 = 21 / 380000
    checkOptimumWithinTolerance(lp, s == 1.0 ? 31 : 22.0023333,
                                22 + 84.0 / 380000);
  }
}

TEST_CASE("small-term-within-error-of-side", "[highs_test_mip_solver]") {
  // min -x0 + x1,  8e-10 x1 + 4e-9 x2 + 33000 x3 = 461999.9999999208,
  // 0.03 x0 + 0.04 x1 + 36.7 x2 = -734.02,  x2 >= -20,  x3 <= 14
  // The solution is x0 = -2, x1 = 1, x2 = -20 and x3 = 14. The term of x1 is
  // below the bound on the rounding error of the side, so presolve drops it.
  // The side still tells x1 = 0 from x1 = 1, and without room for the term the
  // path separator cut off every solution. The value of x2, which has no upper
  // bound, is above small_matrix_value. So it stays, and one solve is enough
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 1, 0, 0};
  lp.col_lower_ = {-2, 0, -20, 0};
  lp.col_upper_ = {1, 1, kHighsInf, 14};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {461999.9999999208, -734.02};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2};
  lp.a_matrix_.value_ = {8e-10, 4e-9, 33000, 0.03, 0.04, 36.7};
  addBinaryEquations(lp, std::vector<double>(12, 0),
                     {{21, 97, 46, 76, 29, 15, 8, 88, 44, 91, 88, 91},
                      {21, 98, 28, 1, 24, 82, 80, 96, 19, 92, 68, 41}},
                     {441, 429});
  // Within the tolerance, x0 = -1 and x1 = 0 are feasible as well
  checkOptimumWithinTolerance(lp, 3, 1);
}

TEST_CASE("dropped-term-of-large-side", "[highs_test_mip_solver]") {
  // The term of x0 is negligible and is dropped. The side used to get room of
  // 2.7e-5 for that. The solution used all of it and was refused, and the
  // solver ended with another objective or searched on
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0, 1};
  lp.col_lower_ = {0, -kHighsInf, 0};
  lp.col_upper_ = {1, 9100000, 1};
  lp.row_lower_ = {2669999996.98908};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {-2e-11, -1.2e-9, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("implied-integer-of-decimal-side", "[highs_test_mip_solver]") {
  // The second equation is 20 x0 + 22 x1 + 5e-7 x3 = 9614631382.0000002, and
  // x3 = 0.4 at the optimum. The side has no .0000002 as a double, so presolve
  // took x3 for a multiple of 2e6 and fixed it at 0. Then the model looked
  // infeasible. Points within the tolerances reach -480796686
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {-1, -1, 2, -5, 0};
  lp.col_lower_ = {-1e9, -651151, 0, 0, 0};
  lp.col_upper_ = {1e9, -651146, 3, 1, 38};
  lp.row_lower_ = {-28.88686978, 5873663579.68, 9614631382.0000002, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 5873663579.68, 9614631382.0000002, 1278.752167};
  lp.a_matrix_.start_ = {0, 4, 5, 7, 9, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 2, 0, 3, 1, 2, 1, 3};
  lp.a_matrix_.value_ = {-6e-8, 12.2, 20,   -1e-6, 22, 1e-7,
                         880,   42.7, 5e-7, 18.3,  720};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  checkOptimumOfPresolve(lp, -480796684, false, 2.5);
}

TEST_CASE("unbounded-without-dropped-bound", "[highs_test_mip_solver]") {
  // Presolve gives y a bound of at least 1e20, which counts as infinite. The LP
  // of the reduced model then has a ray, and the solver ended with kUnbounded
  HighsLp lp;
  // y = 1000 x passes on the bound of x
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 1, 0, -1, -1};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {5e18, kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1};
  lp.row_lower_ = {0, -18, -kHighsInf, -16, -kHighsInf};
  lp.row_upper_ = {0, kHighsInf, 10, kHighsInf, 9};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7, 10, 12};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 5, 1, 3, 5, 1, 4};
  lp.a_matrix_.value_ = {-1000, 1, -0.5, 1, -1, 1, 2, -0.5, 1, -4, -1, 1};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_.push_back(HighsVarType::kInteger);
  checkOptimumOfPresolve(lp, -2.5e21, true, 1e13);

  // 0.01 y <= 9e19 becomes a bound of y
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, -1, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -5};
  lp.row_upper_ = {9e19, 18, 11, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 3, 5, 7};
  lp.a_matrix_.index_ = {0, 0, 1, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {0.01, -2, 1, -1, 1, -0.5, 1};
  lp.integrality_.erase(lp.integrality_.begin(), lp.integrality_.begin() + 2);
  checkOptimumOfPresolve(lp, -1.8e22, true, 1e14);
}

TEST_CASE("side-of-row-scaled-to-integers", "[highs_test_mip_solver]") {
  // x1 <= 9860000000 / 0.17 x0 = 58000000000 x0. As doubles the quotient is
  // 57999999999.999996. After x0 was fixed at one, presolve counted that as a
  // change of the side of x1 - 58000000000 x0 <= 0, and rounded the side to -1
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {750000000, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 116000000000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {-9860000000, 0.17};
  checkOptimumOfPresolve(lp, -57250000000);
  // the same with a lower side
  lp.row_lower_ = {0};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.value_ = {9860000000, -0.17};
  checkOptimumOfPresolve(lp, -57250000000);
}

TEST_CASE("large-bound-after-division", "[highs_test_mip_solver]") {
  // Presolve or probing divides a side or a bound, and the quotient is an
  // integer above 1e10. Its rounding error is larger than the feasibility
  // tolerance, and the integer used to be rounded away with it
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  const HighsVarType integer = HighsVarType::kInteger;
  const HighsVarType continuous = HighsVarType::kContinuous;

  // solves the model, and again with column col replaced by its negative
  auto check = [&](HighsInt col, double optimum) {
    checkOptimumOfPresolve(lp, optimum);
    lp.col_cost_[col] *= -1;
    std::swap(lp.col_lower_[col], lp.col_upper_[col]);
    lp.col_lower_[col] *= -1;
    lp.col_upper_[col] *= -1;
    for (size_t i = 0; i < lp.a_matrix_.index_.size(); i++)
      if (lp.a_matrix_.index_[i] == col) lp.a_matrix_.value_[i] *= -1;
    checkOptimumOfPresolve(lp, optimum);
  };

  SECTION("scaled column") {
    // x1 = 37800000 is z = 352800000000 in units of the second row
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, 0, -1};
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {1, 37800000, 1, 1};
    lp.integrality_ = {integer, continuous, integer, integer};
    lp.row_lower_ = {-504000000, -882000003};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.start_ = {0, 2, 6};
    lp.a_matrix_.index_ = {1, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {-16, 100800000, -0.063, -28, -2.937, 176400000};
    check(1, -1);
  }

  SECTION("row with one column") {
    // x0 <= 9464000000 / 0.14 = 67600000000
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, -1};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {202800000000, 1};
    lp.integrality_ = {continuous, integer};
    lp.row_lower_ = {-kHighsInf, 1688813100000};
    lp.row_upper_ = {9464000000, 1688813100000};
    lp.a_matrix_.start_ = {0, 1, 3};
    lp.a_matrix_.index_ = {0, 0, 1};
    lp.a_matrix_.value_ = {0.14, 25, -1186900000};
    check(0, -1);
  }

  SECTION("equation with two columns") {
    // x2 = 1000 x1 <= 96200000000
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, 0, 0};
    lp.col_lower_ = {0, 0, 0, 0};
    lp.col_upper_ = {1, 96200000, 97000000000, 1};
    lp.integrality_ = {integer, continuous, integer, integer};
    lp.row_lower_ = {0, 10581999.59103};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.start_ = {0, 2, 5};
    lp.a_matrix_.index_ = {1, 2, 0, 1, 3};
    lp.a_matrix_.value_ = {0.005, -0.000005, -0.409, 0.11, 0.00003};
    // both columns change their sign
    for (const double sign : {1.0, -1.0}) {
      lp.a_matrix_.value_[3] = sign * 0.11;
      lp.col_lower_[1] = sign > 0 ? 0 : -96200000;
      lp.col_upper_[1] = sign > 0 ? 96200000 : 0;
      lp.col_lower_[2] = sign > 0 ? 0 : -97000000000;
      lp.col_upper_[2] = sign > 0 ? 97000000000 : 0;
      checkOptimumOfPresolve(lp, 0);
    }
  }

  SECTION("bound of a dual argument") {
    // x1 <= 691670000000 / 0.041 = 16870000000000
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, -1, 0};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {1, 134960000000000, 1};
    lp.integrality_ = {integer, continuous, integer};
    lp.row_lower_ = {151830000000, -kHighsInf};
    lp.row_upper_ = {151830000000, 691670000000};
    lp.a_matrix_.start_ = {0, 3, 4};
    lp.a_matrix_.index_ = {0, 1, 2, 1};
    lp.a_matrix_.value_ = {-0.007, 0.009, -3038000000, 0.041};
    // The numbers are decimals, as in a file
    lp.has_rounded_numbers_ = true;
    check(1, -16870000000000);
  }

  SECTION("bound that depends on a binary column") {
    // x3 <= 9860000000 / 0.17 x1 = 58000000000 x1
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = {0, 750000000, 900000000, -1, -1, -3};
    lp.col_lower_ = {0, 0, 0, 0, 0, 0};
    lp.col_upper_ = {1, 1, 1, 58000000000, 90600000000, 68600000000};
    lp.integrality_.assign(6, integer);
    lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
    lp.row_upper_ = {0, 0, 195000000000, 0};
    lp.a_matrix_.start_ = {0, 2, 4, 7, 9};
    lp.a_matrix_.index_ = {2, 4, 1, 3, 0, 4, 5, 0, 5};
    lp.a_matrix_.value_ = {-8154000000, 0.09, -9860000000,   0.17, 7300000000,
                           2,           4,    -617400000000, 9};
    check(3, -198025000000);
  }
}

TEST_CASE("clique-with-dual-fix-probing", "[highs_test_mip_solver]") {
  // min -7 a - 5 c - 8 d + 2 e
  // -3e-7 a - 3e-7 e + 1e-8 y >= 0,  2 b - c - 0.03 y >= -1.5
  //  6 a - d - 2 e <= 1,             7 b + 3 d <= 7
  // a, b, c, d binary,  e <= 3 integer,  0 <= y <= 38
  // a = 1 needs y >= 30, and c = 1 needs y <= 16.67, so probing stored the
  // clique a + c <= 1. Dual-fix probing found e = 2 a and y = 38 - 21.33 c.
  // With these, a = c = 1 violates the first row by only 7.3e-7. Presolve
  // removed it as redundant within the feasibility tolerance and fixed c at 1.
  // The clique moved a to 0, and the optimum of -13 became -11.
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {-7, 0, -5, -8, 2, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 3, 38};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, -1.5, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 1, 7};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 11};
  lp.a_matrix_.index_ = {0, 4, 5, 1, 2, 5, 0, 3, 4, 1, 3};
  lp.a_matrix_.value_ = {-3e-7, -3e-7, 1e-8, 2, -1, -0.03, 6, -1, -2, 7, 3};
  checkOptimumWithinTolerance(lp, -13, -16);
}

TEST_CASE("clique-of-row-with-large-term", "[highs_test_mip_solver]") {
  // 548e5 a - 734 b + 17 x + 0.3 c - 9e5 d = 10981999100000.3 holds for a = 0,
  // b = 0, c = 1, d = 1 and x at its upper bound of 646e9. The term of x has a
  // rounding error of 1e-3, and presolve used to conclude that d = 1 needs a =
  // 1
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0, -3, 0, -4.1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 1, 646e9, 1, 1};
  lp.row_lower_ = {10981999100000.3};
  lp.row_upper_ = {10981999100000.3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {548e5, -734, 17, 0.3, -9e5};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  // the solver used to end 158698 above the optimum
  checkOptimumOfPresolve(lp, -1938000000004.1, false, 1e3);
}

TEST_CASE("root-lp-doubleton-equation-rounding", "[highs_test_mip_solver]") {
  // The only solution is x2 = 1, x3 = 15324. Subtracting multiples of the first
  // row leaves coefficients of 2.6e-5 in the others, and sides of 1e-9 that are
  // rounding errors. The presolve of the root LP took such a row for a proof
  // that the model is infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 4, -6.6, -150, 2};
  lp.col_lower_ = {0, 0, 0, 13709, 0};
  lp.col_upper_ = {1, 1, 1, 24718, 1};
  lp.row_lower_ = {13709, -6854500, -12338099.999973999};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 15};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {-1833, -6349, -1615, 1, -1212,
                         // second row
                         916500.00002599997, 3174500.0000260002, 807500,
                         -500.00000000000006, 606000.00002599997,
                         // third row
                         1649699.999974, 5714100, 1453500.000026,
                         -900.00000000000011, 1090800};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  checkOptimumOfPresolve(lp, -2298606.6);
}

TEST_CASE("fourier-motzkin-sides-that-cancel", "[highs_test_mip_solver]") {
  // Presolve eliminates the continuous column x. The sides of the new row are
  // 1e9 to 1e12 and cancel to a small number, with a rounding error that is
  // larger than the feasibility tolerance. The optimum satisfies the row with
  // no slack at all
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};

  // a = 1, b = 0 needs x = 6517000000. The solver used to end with a = 0, and
  // HiGHS 1.16.1 finds the optimum
  lp.col_cost_ = {-5, 5, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 6517000000};
  lp.row_lower_ = {-kHighsInf, 5389558999.927};
  lp.row_upper_ = {599564000000.083, kHighsInf};
  lp.a_matrix_.value_ = {0.083, 2820, 92, -0.073, 4850, 0.827};
  checkOptimumOfPresolve(lp, -5);

  // the only solution is a = b = 1, x = -350299999928. The new row was called
  // infeasible
  lp.col_cost_ = {1, 2, 0};
  lp.col_lower_ = {0, 0, -350300000000};
  lp.col_upper_ = {1, 1, 0};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {-52194699989.213, 318772999455.496};
  lp.a_matrix_.value_ = {-0.004, 0.063, 0.149, 0.016, -479, -0.91};
  // In doubles the rows miss each other by 4e-5 there, and x can't repair that,
  // so a passed model has no solution
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
  // The decimals of a file meet it
  lp.has_rounded_numbers_ = true;
  checkOptimumOfPresolve(lp, 3);
}

TEST_CASE("clique-row-with-side-error", "[highs_test_mip_solver]") {
  // Without x the row is 5820 a + 758 b + 0.061 c <= 758.061. This side is the
  // difference of numbers of 3e10, and has their rounding error. Presolve
  // scales the row by 1000 to look for cliques, and rounded the side to 758060.
  // So b and c could not both be one, but b = 1 needs c = 1
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_cost_ = {7, -7, 0, 0};
  lp.col_lower_ = {0, 0, 0, -154100000000};
  lp.col_upper_ = {1, 1, 1, 0};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {32361000758.061};
  lp.row_upper_ = {32361000758.061};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {5820, 758, 0.061, -0.21};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  checkOptimumOfPresolve(lp, -7);
}

TEST_CASE("integer-bound-with-side-error", "[highs_test_mip_solver]") {
  // The optimum is a = b = 1, x = 385299999640. Presolve substitutes x, and the
  // sides of 1.7e11 cancel to a number of the size of the coefficients of a and
  // b. Its rounding error, divided by 0.03, took the bound of b past one
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-5, -9, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 385300000000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {165293699845.467, 385299999640.39};
  lp.row_upper_ = {kHighsInf, 385299999640.39};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {-0.063, -0.03, 0.429, 0.39, 1};
  // The numbers are decimals, as in a file
  lp.has_rounded_numbers_ = true;
  checkOptimumOfPresolve(lp, -14);
}

TEST_CASE("side-scaled-beyond-its-error", "[highs_test_mip_solver]") {
  // The optimum is a = 1, b = 0, x = 713200000, and the second row then holds
  // with no slack. Presolve cuts the coefficients of b and x there to 2e-6,
  // which is the rounding error of a side of 3e10. Scaled to integers, the side
  // is off by a whole unit, and it was rounded so that x could not reach its
  // upper bound. HiGHS 1.16.1 finds the optimum
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-6, 3, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 713200000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-66327608810, -32094000000.272};
  lp.row_upper_ = {-66327608810, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-8810, -8.47, -93, -0.272, 700, -45};
  checkOptimumOfPresolve(lp, -6);
}

TEST_CASE("binary-moves-column-within-rounding", "[highs_test_mip_solver]") {
  // The equation needs a = c = d = 1 and x = -420100000, its lower bound.
  // Presolve removes the equation and leaves x a range of 1e-6 for the rounding
  // error. b = 1 needs x at its lower bound, but dual fixing replaced x by its
  // lower bound + 1e-6 b, and the second row then forbade b = 1. HiGHS 1.16.1
  // finds the optimum
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, -8, 0, 0, 6, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0, -420100000};
  lp.col_upper_ = {1, 1, 1, 1, 1, 0};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {44951483.508, 30667307526.552, -kHighsInf};
  lp.row_upper_ = {44951483.508, kHighsInf, 31507683.4};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 9, 14};
  lp.a_matrix_.index_ = {0, 2, 3, 5, 0, 1, 2, 4, 5, 0, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {3.42, 780, 0.088, -0.107,
                         // second row
                         7610, -0.248, -83.2, 950, -73,
                         // third row
                         -11.4, 19, 170, 12.6, -0.075};
  checkOptimumOfPresolve(lp, -8);
}

TEST_CASE("large-double-is-not-an-integer", "[highs_test_mip_solver]") {
  // Presolve scaled 30000 x1 + 9e-12 x2 = 30000.0000000000225 by 1 / 9e-12. Any
  // value of the size of 3.3e15 passed as an integer there, so x2 was taken for
  // an integer column. It has to be 2.5, and the model ended as infeasible.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  // x0, x1, x2
  lp.col_cost_ = {8, 4, 1};
  lp.col_lower_ = {0, -1, 0};
  lp.col_upper_ = {1, 1, 80};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-1725, 100000, 30000.0000000000225};
  lp.row_upper_ = {kHighsInf, kHighsInf, 30000.0000000000225};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {-300, -690, 10000, 40000, 30000, 0.000000000009};
  checkOptimumOfPresolve(lp, 6.5);
}

TEST_CASE("row-scaled-to-large-inexact-integers", "[highs_test_mip_solver]") {
  // Presolve scaled a row to coefficients of 5e11 that it took for integers,
  // and its side then missed the optimal point by 7e-3. It used to stop at
  // 287562047.
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  // x0, x1, x2, x3, x4, x5, x6
  lp.col_cost_ = {-7, 0, 0, 0, -3, -6, 1};
  lp.col_lower_ = {0, -62067225602, -3879201602, -30548712602, 0, 0, 0};
  lp.col_upper_ = {5, 62067225602, 3879201602, 30548712602, 1, 1, 1724089600};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {0, 0, 0, -2549055331, -kHighsInf};
  lp.row_upper_ = {0, 0, 0, -2549055331, -7647165993};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 10, 14};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 3, 4, 5, 6};
  lp.a_matrix_.value_ = {
      -7758403200, 1.25,      -0.2, 3.2, -6.3,           -0.8,           0.2,
      -68666780,   862044800, -1,   0.6, -206000337.976, 2586134397.976, -3};
  checkOptimumOfPresolve(lp, 105158295, false, 1e-3);
}

TEST_CASE("side-close-to-an-integer", "[highs_test_mip_solver]") {
  // Row r4 gives x7 = 72866452.00000055 at the optimum. Its side misses an
  // integer by 70 times its rounding error, so x7 is not an integer column.
  // Rounding x7 moves the next row by 12 times as much, and the search then
  // stopped at -68146055.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  // x0, x1, x2, x3, x4, x5, x6, x7
  lp.col_cost_ = {-4, 0, 0, 0, 0, -6, -5, -1};
  lp.col_lower_ = {0, -2, -2, -2, -2, 0, 0, 0};
  lp.col_upper_ = {2, 2, 2, 2, 2, 1, 1, 122205380};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous};
  lp.row_lower_ = {0, 0, 0, 0, -72866451.99999944767333984375, -kHighsInf};
  lp.row_upper_ = {0,
                   0,
                   0,
                   0,
                   -72866451.99999944767333984375,
                   -874397423.999993372080078125};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 12, 16};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 4, 5, 6, 7};
  lp.a_matrix_.value_ = {-0.005,   3.2,    -0.95, -6.4,      -0.72,
                         2.5,      -0.063, -0.16, 0.021,     61102690,
                         -4720410, -1,     0.252, 733232280, -56644920.002139,
                         -12};
  checkOptimumOfPresolve(lp, -72866460, false, 1e-3);
}

TEST_CASE("pivot-next-to-large-coefficient", "[highs_test_mip_solver]") {
  // The first equation gives x1 = -772252600 / 0.8 x0. Presolve kept it, since
  // 0.8 is tiny next to 772252600. The terms of x1 in two nearly parallel rows
  // then missed them by more than the tolerance, and the optimum was lost.
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 6;
  // x0, x1, x2, x3, x4, x5, x6, x7, x8
  lp.col_cost_ = {-1, 0, 0, 0, 0, 2, 7, 9, 1};
  lp.col_lower_ = {
      0, -9653157502, -42232564064, -5015116984, -22254581611, 0, 0, 0, 0};
  lp.col_upper_ = {5, 9653157502, 42232564064, 5015116984, 22254581611,
                   1, 1,          1,           551609000};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {
      0, 0, 0, 0, -21715734311.402099609375, -152010140177.402697265625};
  lp.row_upper_ = {
      0, 0, 0, 0, -21715734311.402099609375, -152010140177.402697265625};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 13, 18};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {-772252600,     -0.8,       -0.7, -0.16, -0.19,
                         -1.6,           -0.71,      0.16, 3.3,   -5904050,
                         551609000,      472597500,  -1,   23.1,  -41328347.588,
                         3861263002.412, 3308182500, -7};
  checkOptimumOfPresolve(lp, 150391976, false, 1e-3);
}

TEST_CASE("small-value-next-to-a-bound", "[highs_test_mip_solver]") {
  // The first two rows give x2 = 3e-8 at x0 = 38, and the other rows multiply
  // that until x7 can be 1. Presolve set x2 to its bound 0, since it took the
  // side of 3458000 to be off by 3.5e-8, and x7 then had to be 4.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 7;
  // x4, x5, x6, x7, x8, x9, x10, x11
  lp.col_cost_ = {16, 0, 0, 0, 0, 0, 0, 14};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {100, 1000, 10, 10, 100, 10, 100, 10};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {
      3457.99999999997, -0.00000006, 0, -kHighsInf, 2694, 304, -10};
  lp.row_upper_ = {3457.99999999997, -0.00000006, 0, 26.9997, 2694, 304,
                   kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
  lp.a_matrix_.value_ = {91, -1,  -1000, -1,  -10, 1,  -1000,
                         1,  100, -2,    100, 1,   -3, 2};
  // without presolve, points within the tolerances are better
  checkOptimum(lp, kHighsOnString, 622);
}

TEST_CASE("value-close-to-a-bound-is-not-at-it", "[highs_test_mip_solver]") {
  // 201 x0 - x1 = 11255.99999999999 gives x1 = 9e-12 at x0 = 56. That is only
  // 4 machine epsilons of the side, but it is what the doubles say, and the
  // other rows multiply it by 50000. Presolve set one of the columns to its
  // bound 0, and the optimum of -397 was lost.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 7;
  lp.col_cost_ = {-7, 0, 0, 0, 0, 0, 0, -5};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {99, 1000, 1000, 1000, 1000, 1000, 1000, 20};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_.front() = HighsVarType::kInteger;
  lp.integrality_.back() = HighsVarType::kInteger;
  lp.row_lower_ = {11255.99999999999, 0, 0, 0, 0, 0, -kHighsInf};
  lp.row_upper_ = {11255.99999999999, 0, 0, 0, 0, 0, 0.99999874};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
  lp.a_matrix_.value_ = {201, -1, -5, 1, -1, 1, -10, 1, -10, 1, -100, 1, -3, 1};
  // without presolve, the tolerances can hide the value
  checkOptimum(lp, kHighsOnString, -397);
}

TEST_CASE("parallel-rows-with-large-sides", "[highs_test_mip_solver]") {
  // the last row is 12 times the one before, up to 0.212 of x5. their sides are
  // near 8e14, and doubles are 0.125 apart there. once the first three columns
  // are substituted, the sides of the parallel rows crossed by such a rounding
  // error, and presolve called the model infeasible.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {6, 0, 0, 0, -7, 6, -6, 1};
  lp.col_lower_ = {0, -27077734752, -1404657490158, -6292865555902, 0, 0, 0, 0};
  lp.col_upper_ = {5, 27077734752, 1404657490158, 6292865555902, 1,
                   1, 1,           3938579600};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  for (HighsInt col : {1, 2, 3})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, 0, 0, 67963830606811, -kHighsInf};
  lp.row_upper_ = {0, 0, 0, 67963830606811, 815565967281736.212};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 11, 16};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7};
  lp.a_matrix_.value_ = {
      -2166218780, 0.8,       -8.3,    0.16, -5.6, 1.25,     27,
      1687125,     984644900, 3418400, -1,   324,  20245500, 11815738804.212,
      41020800,    -12};
  checkOptimum(lp, kHighsOnString, 102041839);
}

TEST_CASE("analytic-centre-next-to-a-bound", "[highs_test_mip_solver]") {
  // x0 = 2 gives x1 = -4, and x0 = 3 gives x1 = 4e13 - 4. The optimum has
  // x0 = 3, x2 = 0 and x3 = 5. The interior point solver stops at x1 = 5000,
  // where x0 is next to 2, the least value that the rows allow. That was taken
  // for the analytic centre, x0 was fixed at 2, and 0 was returned as optimal.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {3, 0, 3, -3};
  lp.col_lower_ = {0, -kHighsInf, 0, 0};
  lp.col_upper_ = {4, kHighsInf, 1, 5};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-1440000000.000072, -kHighsInf};
  lp.row_upper_ = {-1440000000.000072, -4.94};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 3};
  lp.a_matrix_.value_ = {-720000000, 1.8e-5, -10, -45, 0.02};
  // x0 = 2 + 1.2e-13 and x1 = 1 satisfy the first row, and x0 is integral
  // within the tolerance. That gives -9, but no real point has these integers.
  // With several threads the first solve finds it, and another one follows
  auto checkValue = [&](const double optimum) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", presolve);
      h.setOptionValue("mip_rel_gap", 0.0);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-4);
      h.resetThreadScheduler(true);
    }
  };
  checkValue(-6);

  // Every column of this one can move, and all duals of the centre are zero.
  // If x0 and x1 are 1 and x1 may miss that by 1e-9, x3 can be 175630465. If
  // every column may miss its bound by 1e-6, x3 can be 175629984
  lp.col_cost_ = {6, 4, 8, 1};
  lp.num_row_ = 1;
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 951447800};
  lp.row_lower_ = {-651510883.0000001};
  lp.row_upper_ = {-651510882.9999999};
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {-156518.49120768, -475723900, 4666417, -1};
  checkValue(175786987);
}

TEST_CASE("reduced-costs-of-the-bound", "[highs_test_mip_solver]") {
  // The LP of the root ends with a dual of 2e-6 on the last row, for a lower
  // side that this row does not have. The bound left it out, the reduced costs
  // didn't, and that is 1e-5 for x5. So reduced cost fixing raised its lower
  // bound to 1, and -26 was returned. The optimum has x0 = 2, x2 = x4 = 1 and
  // x3 = x5 = 0. HiGHS 1.16.1 returns -25 for most seeds.
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {-7, 0, -7, 9, -6, -1};
  lp.col_lower_ = {0, -kHighsInf, 0, 0, 0, 0};
  lp.col_upper_ = {4, kHighsInf, 1, 1, 1, 5};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {23759998211.249996, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {23759998211.250004, 65119992649.25, -248.80125};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 7, 13};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {7920000000, 9,   37,  32560000000, 32560000000,
                         3,          0.5, -57, -0.001,      -33,
                         -5,         -40, 5};
  for (HighsInt seed = 0; seed != 5; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("mip_rel_gap", 0.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 27) < 1e-4);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-open-nodes-time-limit", "[highs_test_mip_solver]") {
  // At the end of a dive every open node is propagated and goes to the queue.
  // For a deep dive that can take minutes. After the time limit no open node is
  // looked at, and one node stands in for all of them
  const HighsInt num_col = 6;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 1;
  lp.col_cost_.assign(num_col, 1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 1);
  lp.integrality_.assign(num_col, HighsVarType::kInteger);
  // x_0 = 1 needs x_i = 1 for all i
  lp.row_lower_ = {0};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_.resize(num_col + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
  lp.a_matrix_.index_.assign(num_col, 0);
  lp.a_matrix_.value_.assign(num_col, 1);
  lp.a_matrix_.value_[0] = 1 - num_col;

  for (const bool late : {false, true}) {
    // The clock of this MIP stands at zero
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("time_limit", late ? 0.0 : kHighsInf);
    highs.passModel(lp);
    HighsCallback callback(&highs);
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.setupDomainPropagation();
    mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
    mipdata.rowintegral = {1};
    mipdata.getLp().loadModel();
    HighsMipWorker worker(mipsolver, &mipdata.getLp(), &mipdata.getDomain(),
                          &mipdata.getCutPool(), &mipdata.getConflictPool(),
                          &mipdata.getPseudoCost());
    HighsSearch& search = *worker.search_ptr_;
    search.installNode(HighsNodeQueue::OpenNode({}, {}, 2.0, 3.0, 1));
    for (HighsInt col = 0; col < num_col; col++)
      search.branchUpwards(col, 1, 0.5);
    search.cutoffNode();
    search.stashOpenNodes();
    REQUIRE(!search.hasNode());
    REQUIRE(search.getLocalDomain().getDomainChangeStack().empty());
    // Of the other children, all but that of x_0 are infeasible
    REQUIRE(worker.processedNodes.size() == 1);
    const HighsNodeQueue::OpenNode& node = worker.processedNodes[0].first;
    REQUIRE(node.lower_bound == 2);
    REQUIRE(node.domchgstack.size() == (late ? 0 : 1));
    REQUIRE((search.treeweight == 0.0) == late);
  }
}

TEST_CASE("mip-worker-lp-time-limit", "[highs_test_mip_solver]") {
  // A new worker takes the cuts of another worker's pool out of its LP, and
  // solves it before it installs its first node. That solve has the time that
  // the MIP has left, not the limit of the last LP that was solved
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {3};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {2, 2};

  highs::parallel::initialize_scheduler(1);
  for (const bool late : {false, true}) {
    // The clock of this MIP stands at zero
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("time_limit", late ? 0.0 : kHighsInf);
    highs.passModel(lp);
    HighsCallback callback(&highs);
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.setupDomainPropagation();
    mipdata.rowintegral = {1};
    HighsLpRelaxation& first = mipdata.getLp();
    first.loadModel();
    mipdata.firstrootbasis.valid = true;
    mipdata.firstrootbasis.col_status.assign(2, HighsBasisStatus::kLower);
    mipdata.firstrootbasis.row_status.assign(1, HighsBasisStatus::kBasic);
    // x + y <= 1 from the pool of a worker
    mipdata.cutpools.emplace_back(2, 30, 10000, 1);
    HighsInt index[] = {0, 1};
    double value[] = {1, 1};
    HighsCutSet cuts;
    cuts.cutindices = {
        mipdata.cutpools[1].addCut(mipsolver, index, value, 2, 1.0)};
    cuts.cutpools = {1};
    cuts.resize(2);
    cuts.upper_ = {1};
    cuts.ARstart_ = {0, 2};
    cuts.ARindex_ = {0, 1};
    cuts.ARvalue_ = {1, 1};
    first.addCuts(cuts);
    REQUIRE(first.numRows() == 2);
    first.getLpSolver().setOptionValue("time_limit", kHighsInf);

    HighsLpRelaxation second(first);
    second.setProfiling(&profiling);
    second.removeWorkerSpecificRows();
    REQUIRE(second.numRows() == 1);
    second.coldInstall();
    REQUIRE(second.getLpSolver().getModelStatus() ==
            (late ? HighsModelStatus::kTimeLimit : HighsModelStatus::kOptimal));
  }
  Highs::resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-time-limit", "[highs_test_mip_solver]") {
  // The limit is reached in presolve, so the search must not be set up, which
  // takes long for a large model
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("time_limit", 0.0);
  const double inf = highs.getInfinity();
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {10, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};

  SECTION("setup would find that the model is infeasible") {
    // x - y >= 5 and 2x - 3y <= -9: no row shows it alone, propagation does
    lp.a_matrix_.value_ = {1, -1, 2, -3};
    lp.row_lower_ = {5, -inf};
    lp.row_upper_ = {inf, -9};
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
    highs.setOptionValue("time_limit", inf);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  }

  SECTION("a start solution is kept") {
    lp.offset_ = 7;
    lp.a_matrix_.value_ = {1, 1, 1, -1};
    lp.row_lower_ = {3, -inf};
    lp.row_upper_ = {inf, 4};
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    HighsSolution start;
    start.col_value = {4, 1};
    REQUIRE(highs.setSolution(start) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
    REQUIRE(highs.getInfo().primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(highs.getInfo().objective_function_value == 12);
    REQUIRE(highs.getSolution().col_value == start.col_value);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-enumeration-time-limit", "[highs_test_mip_solver]") {
  // Presolve enumerates the solutions of 400 rows of eight binaries each. A
  // binary that is one propagates along a chain of columns. Every solution of a
  // row has its link at one, so presolve never gives up and goes on to the next
  // row. All rows together take much longer than the limit
  const HighsInt num_group = 400;
  const HighsInt num_binary = 8;
  const HighsInt chain_length = 250;
  auto binary = [&](HighsInt group, HighsInt i) {
    return group * num_binary + i;
  };
  auto link = [&](HighsInt group) { return num_group * num_binary + group; };
  auto chain = [&](HighsInt i, HighsInt k) {
    return num_group * (num_binary + 1) + i * chain_length + k;
  };
  HighsLp lp;
  lp.num_col_ = chain(num_binary, 0);
  lp.col_cost_.assign(lp.num_col_, 1);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
  std::fill_n(lp.integrality_.begin(), num_group * num_binary,
              HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  auto add_row = [&](double lower, const std::vector<HighsInt>& index,
                     const std::vector<double>& value) {
    lp.row_lower_.push_back(lower);
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), index.begin(),
                               index.end());
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), value.begin(),
                               value.end());
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  for (HighsInt group = 0; group != num_group; ++group) {
    // At least one of the binaries is zero
    std::vector<HighsInt> index(num_binary);
    std::iota(index.begin(), index.end(), binary(group, 0));
    add_row(1 - num_binary, index, std::vector<double>(num_binary, -1));
    add_row(0, {link(group), index.back()}, {1, -1});
    add_row(1, {link(group), index.back()}, {1, 1});
    for (HighsInt i = 0; i != num_binary; ++i)
      add_row(0, {chain(i, 0), binary(group, i)}, {1, -1});
  }
  for (HighsInt i = 0; i != num_binary; ++i)
    for (HighsInt k = 1; k != chain_length; ++k)
      add_row(0, {chain(i, k), chain(i, k - 1)}, {1, -1});
  lp.num_row_ = lp.row_lower_.size();
  lp.row_upper_.assign(lp.num_row_, kHighsInf);

  const double time_limit = 0.1;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve_rule_test", kPresolveRuleEnumeration);
  highs.setOptionValue("time_limit", time_limit);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kWarning);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
  REQUIRE(highs.getRunTime() < time_limit + 1);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-clique-merging-time-limit", "[highs_test_mip_solver]") {
  // Presolve merges the cliques of set packing rows, which takes much longer
  // than the limit. The enumeration has no row to work on, and goes on to the
  // merging at once
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  SECTION("many merges") {
    // Rows of 40 random columns, each of which can be extended by many columns
    lp.num_col_ = 1000;
    lp.num_row_ = 3000;
    std::vector<HighsInt> cols(lp.num_col_);
    std::iota(cols.begin(), cols.end(), 0);
    HighsRandom random(1);
    for (HighsInt row = 0; row != lp.num_row_; ++row) {
      random.shuffle(cols.data(), lp.num_col_);
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), cols.begin(),
                                 cols.begin() + 40);
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
  }
  SECTION("one long merge") {
    // A row for each pair of blocks of columns, so that the first row can be
    // extended by all other columns, one at a time. Few large blocks make that
    // take many times the limit, and reading the rows only a part of it
    const HighsInt num_block = 40;
    const HighsInt block_size = 1000;
    lp.num_col_ = num_block * block_size;
    for (HighsInt p = 0; p != num_block; ++p)
      for (HighsInt q = 0; q != p; ++q) {
        for (HighsInt block : {q, p})
          for (HighsInt i = 0; i != block_size; ++i)
            lp.a_matrix_.index_.push_back(block * block_size + i);
        lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
        ++lp.num_row_;
      }
  }
  lp.a_matrix_.value_.assign(lp.a_matrix_.index_.size(), 1);
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_.assign(lp.num_col_, 1);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_.assign(lp.num_row_, -kHighsInf);
  lp.row_upper_.assign(lp.num_row_, 1);

  const double time_limit = 1;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve_rule_test", kPresolveRuleEnumeration);
  highs.setOptionValue("time_limit", time_limit);
  // On a busy machine the solve waits for a processor after the limit, so what
  // counts is the processor time of a solve at one thread
  highs.setOptionValue("threads", 1);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const std::clock_t start = std::clock();
  REQUIRE(highs.run() == HighsStatus::kWarning);
  const double seconds =
      static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
  REQUIRE(seconds < time_limit + 1);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-path-separator-time-limit", "[highs_test_mip_solver]") {
  // Lot sizing with a stock after each period, and an equation of all stocks
  // and many other columns. A path of rows from almost any period reaches it,
  // and to go over its entries for each path takes much longer than the limit
  const HighsInt num_period = 2000;
  const HighsInt num_other = 100000;
  const HighsInt long_row = 2 * num_period;
  HighsLp lp;
  lp.num_col_ = 3 * num_period + num_other + 2;
  lp.num_row_ = 2 * num_period + 1;
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
  auto add = [&](const double cost, const std::vector<HighsInt>& index,
                 const std::vector<double>& value) {
    lp.col_cost_.push_back(cost);
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), index.begin(),
                               index.end());
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), value.begin(),
                               value.end());
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  // Production, which is cheap in every tenth period, and the setups for it
  for (HighsInt i = 0; i != num_period; ++i)
    add(i % 10 == 0 ? 1 : 5, {i, num_period + i}, {1, 1});
  for (HighsInt i = 0; i != num_period; ++i) {
    lp.integrality_[lp.col_cost_.size()] = HighsVarType::kInteger;
    lp.col_upper_[lp.col_cost_.size()] = 1;
    add(50 + 7 * i % 31, {num_period + i}, {-100});
    lp.row_lower_.push_back(5 + 13 * i % 7);
  }
  for (HighsInt i = 0; i + 1 != num_period; ++i)
    add(0.01, {i, i + 1, long_row}, {-1, 1, 1});
  add(0.01, {num_period - 1, long_row}, {-1, 1});
  for (HighsInt i = 0; i != num_other; ++i) {
    lp.col_upper_[lp.col_cost_.size()] = 1;
    add(1, {long_row}, {1});
  }
  // The sum of the others. With two such columns the row propagates nothing
  add(0, {long_row}, {-1});
  add(0, {long_row}, {-1});
  lp.row_upper_ = lp.row_lower_;
  lp.row_lower_.resize(long_row, -kHighsInf);
  lp.row_lower_.push_back(0);
  lp.row_upper_.resize(lp.num_row_, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("time_limit", 2.0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kWarning);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
  REQUIRE(highs.getRunTime() < 7);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-lanes-time-limit", "[highs_test_mip_solver]") {
  // The LP of any box leaves room for a better point than the incumbent, but
  // there is none, so a lane has work for long
  const HighsInt num_col = 2001;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 1;
  lp.col_cost_.assign(num_col, -1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 1);
  lp.integrality_.assign(num_col, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {static_cast<double>(num_col)};
  lp.a_matrix_.start_.resize(num_col + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
  lp.a_matrix_.index_.assign(num_col, 0);
  lp.a_matrix_.value_.assign(num_col, 2);

  const double time_limit = 0.1;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("time_limit", time_limit);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.setupDomainPropagation();
  mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
  mipdata.incumbent.assign(num_col, 0);
  std::fill_n(mipdata.incumbent.begin(), num_col / 2, 1);
  mipdata.upper_bound = mipdata.upper_limit = -(num_col / 2);

  // The main thread counts hours of work at once, and then the lanes are due to
  // do a share of it
  highs::parallel::initialize_scheduler(4);
  HighsLanes lanes(mipsolver, 4);
  const int64_t hours = 10000000000000000;
  lanes.count(hours);
  mipsolver.timer_.start();
  const auto start = std::chrono::steady_clock::now();
  lanes.beside(3, [&]() {
    HighsWorkClock::add(HighsWorkClock::kLpEntry, hours / 10000);
  });
  const std::chrono::duration<double> time =
      std::chrono::steady_clock::now() - start;
  REQUIRE(time.count() >= time_limit);
  REQUIRE(time.count() < 10 * time_limit);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-lanes", "[highs_test_mip_solver]") {
  // A knapsack model whose tree has rounds with threads to spare
  const HighsInt num_col = 35;
  const HighsInt num_row = 5;
  std::mt19937 random(1);
  std::vector<HighsInt> index(num_col);
  for (HighsInt i = 0; i < num_col; i++) index[i] = i;
  std::vector<double> cost(num_col, 0);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("threads", 4);
  h.setOptionValue("parallel", kHighsOnString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_small_tree", false);
  for (HighsInt i = 0; i < num_col; i++) {
    h.addVar(0, 1);
    h.changeColIntegrality(i, HighsVarType::kInteger);
  }
  for (HighsInt r = 0; r < num_row; r++) {
    std::vector<double> weight;
    double sum = 0;
    for (HighsInt i = 0; i < num_col; i++) {
      weight.push_back(1 + random() % 1000);
      sum += weight.back();
      cost[i] -= weight.back() / num_row;
    }
    h.addRow(-kHighsInf, std::floor(sum / 2), num_col, index.data(),
             weight.data());
  }
  for (HighsInt i = 0; i < num_col; i++)
    h.changeColCost(i, std::floor(cost[i] - random() % 500));

  SECTION("runs repeat, and lanes don't change the optimum") {
    double objective[2][2];
    int64_t nodes[2][2];
    HighsInt iterations[2][2];
    for (const bool lanes : {false, true}) {
      h.setOptionValue("mip_heuristic_run_lanes", lanes);
      for (HighsInt run = 0; run < 2; run++) {
        h.clearSolver();
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        objective[lanes][run] = h.getInfo().objective_function_value;
        nodes[lanes][run] = h.getInfo().mip_node_count;
        iterations[lanes][run] = h.getInfo().simplex_iteration_count;
      }
      REQUIRE(nodes[lanes][0] == nodes[lanes][1]);
      REQUIRE(iterations[lanes][0] == iterations[lanes][1]);
      REQUIRE(objective[lanes][0] == objective[lanes][1]);
    }
    REQUIRE(std::fabs(objective[0][0] - objective[1][0]) < 1e-6);
  }

  SECTION("a callback that throws ends the solve with an error") {
    // Lanes use what the round owns, so it can't unwind before they end
    HighsInt num_call = 0, throw_at = 0;
    h.setCallback(
        [&](int, const std::string&, const HighsCallbackOutput*,
            HighsCallbackInput*, void*) {
          if (++num_call == throw_at) throw std::runtime_error("test");
        },
        nullptr);
    h.startCallback(kCallbackMipInterrupt);
    REQUIRE(h.run() == HighsStatus::kOk);
    const HighsInt num_all = num_call;
    REQUIRE(num_all > 20);
    for (HighsInt part = 1; part < 10; part++) {
      num_call = 0;
      throw_at = part * num_all / 10;
      h.clearSolver();
      REQUIRE(h.run() == HighsStatus::kError);
      REQUIRE(num_call >= throw_at);
    }
    h.stopCallback(kCallbackMipInterrupt);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-trivial-point-outside-implied-integer-bounds",
          "[highs_test_mip_solver]") {
  // min 20 a + 30 b + 40 c - 3 d - 4 e - 5 f
  // y <= 7 a + 9 b + 11 c,  6 d + 7 e + 8 f <= y,  a + b + c + d + e + f <= 9,
  // 20 <= y <= 30,  a to f integer in [0, 3]
  // Presolve makes y an implied integer. The rows allow the point 0, but y does
  // not. It used to be tried and dropped, and as it looks better than the
  // optimum, the MIP was solved again without presolve.
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  lp.col_cost_ = {20, 30, 40, -3, -4, -5, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 20};
  lp.col_upper_ = {3, 3, 3, 3, 3, 3, 30};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_.push_back(HighsVarType::kContinuous);
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_ = {0, 0, 9};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 14};
  lp.a_matrix_.index_ = {0, 1, 2, 6, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {-7, -9, -11, 1, 6, 7, 8, -1, 1, 1, 1, 1, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 48) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-conflict-needed-reason-near-global-bound",
          "[highs_test_mip_solver]") {
  // min z over 0.16 p = 161817284.1 a,  1.6 q = 0.3 p,  1.6 r = 0.3 q,
  // 0.03 r + 32 s = 0,  0.3 s + 1e5 (b + c) - z = -1000,  a, b, c binary
  // a = 1 gives s = -33333 and needs b or c, so the optimum is a = 0, z = 1000.
  // Propagation made s <= -3333, and at the end p > 0 with a = 0. To explain
  // that, a conflict needed only s <= -5e-10, which the rows between turn into a
  // violation of more than 1e-6 in the first row. But it is within 1e-9 of the
  // global bound 0, so it was left out, and the conflict became q <= 189627733.5
  // alone. It forced a = 1, and 91000 was returned as optimal
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  // Columns a, p, q, r, s, b, c, z
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 1};
  lp.col_lower_ = {0, -2022716052, -379259260, -71111112, -66667, 0, 0, 0};
  lp.col_upper_ = {1, 2022716052, 379259260, 71111112, 66667, 1, 1, 1000000};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger};
  lp.row_lower_ = {0, 0, 0, 0, -1000};
  lp.row_upper_ = {0, 0, 0, 0, -1000};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 12};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7};
  lp.a_matrix_.value_ = {-161817284.1, 0.16, -0.3, 1.6,    -0.3,   1.6,
                         -0.03,        -32,  0.3,  100000, 100000, -1};

  auto check = [&]() {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (const bool jump : {false, true}) {
        for (HighsInt seed = 0; seed < 10; ++seed) {
          Highs h;
          h.setOptionValue("output_flag", dev_run);
          h.setOptionValue("mip_small_tree", false);
          h.setOptionValue("presolve", presolve);
          h.setOptionValue("mip_heuristic_run_feasibility_jump", jump);
          h.setOptionValue("random_seed", seed);
          h.setOptionValue("mip_rel_gap", 0);
          REQUIRE(h.passModel(lp) == HighsStatus::kOk);
          REQUIRE(h.run() == HighsStatus::kOk);
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          REQUIRE(std::fabs(h.getInfo().objective_function_value - 1000) <
                  1e-3);
          h.resetThreadScheduler(true);
        }
      }
    }
  };
  check();

  // Another binary d, and 0.9 s + 300000.001 b + 3e5 c + 3e6 d - 3 z <= -3000.
  // This one went wrong in HiGHS 1.16.1 too
  lp.num_col_ = 9;
  lp.num_row_ = 6;
  lp.col_cost_.push_back(0);
  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);
  lp.integrality_.push_back(HighsVarType::kInteger);
  lp.row_lower_.push_back(-kHighsInf);
  lp.row_upper_.push_back(-3000);
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 13, 18};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 7, 4, 5, 6, 8, 7};
  lp.a_matrix_.value_ = {-161817284.1, 0.16,    -0.3, 1.6, -0.3,
                         1.6,          -0.03,   -32,  0.3, 100000,
                         100000,       1000000, -1,   0.9, 300000.001,
                         300000,       3000000, -3};
  check();
}

TEST_CASE("mip-split-beside-unproven-ray", "[highs_test_mip_solver]") {
  // min costs y,  weights y <= capacity,  x_0 = y_0,  x_i = 1e11 x_(i-1)
  // y_0 = 1 needs values above the largest double, and a ray that shows it is
  // no proof. Nodes were given up if no column of the ray was left to split,
  // even if a split of another column fixes one of them
  //
  // An earlier case can have left a scheduler with more threads
  Highs::resetThreadScheduler(true);
  auto solve = [&](const std::vector<double>& costs,
                   const std::vector<double>& weights, const double capacity,
                   const HighsInt length, const bool wide,
                   const HighsInt threads, Highs& highs) {
    const HighsInt num_y = costs.size();
    HighsLp lp;
    lp.num_col_ = num_y + wide + length;
    lp.num_row_ = length + 1 + wide;
    lp.col_cost_ = costs;
    lp.col_cost_.resize(lp.num_col_);
    lp.col_lower_.assign(lp.num_col_, -kHighsInf);
    lp.col_upper_.assign(lp.num_col_, kHighsInf);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
    lp.row_lower_.assign(lp.num_row_, 0);
    lp.row_upper_.assign(lp.num_row_, 0);
    lp.a_matrix_.start_ = {0};
    auto add = [&](const HighsInt row, const double value) {
      lp.a_matrix_.index_.push_back(row);
      lp.a_matrix_.value_.push_back(value);
    };
    auto end = [&]() {
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    };
    for (HighsInt i = 0; i != num_y + wide; ++i) {
      lp.col_lower_[i] = 0;
      lp.col_upper_[i] = i < num_y ? 1 : 1e9;
      lp.integrality_[i] = HighsVarType::kInteger;
      if (i == 0) add(0, -1);
      // The wide column can have any value, whatever the others are
      add(i < num_y ? length : length + 1, i < num_y ? weights[i] : 1);
      end();
    }
    for (HighsInt i = 0; i != length; ++i) {
      add(i, 1);
      if (i + 1 != length) add(i + 1, -1e11);
      end();
    }
    lp.row_lower_[length] = -kHighsInf;
    lp.row_upper_[length] = capacity;
    if (wide) {
      lp.row_lower_[length + 1] = -kHighsInf;
      lp.row_upper_[length + 1] = 2e9;
    }
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("threads", threads);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    highs.setOptionValue("mip_max_nodes", 1000);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
  };
  for (const HighsInt threads : {1, 2}) {
    // The best solution has y_0 = 0
    Highs highs;
    solve({-4, -5, -4, -8, -5, -5, -7, -7}, {8, 5, 4, 5, 4, 2, 4, 6}, 19.5, 36,
          false, threads, highs);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value + 29) < 1e-6);
    highs.resetThreadScheduler(true);

    // The best solution has y_0 = 1 and no double holds it. The search split
    // the wide column until it reached a limit
    Highs beside;
    solve({-20, -8, -9, -8, -7}, {5, 7, 6, 8, 9}, 17.5, 30, true, threads,
          beside);
    REQUIRE(beside.getModelStatus() == HighsModelStatus::kUnknown);
    REQUIRE(std::fabs(beside.getInfo().objective_function_value + 17) < 1e-6);
    REQUIRE(beside.getInfo().mip_dual_bound < -29 + 1e-6);
    REQUIRE(beside.getInfo().mip_node_count < 100);
    beside.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-point-of-lp-of-model-is-no-bound", "[highs_test_mip_solver]") {
  // A solution has the value 1036179985. Without presolve the LP of the model
  // itself gives a bound of each node that is left without a column to split.
  // Simplex stopped at a point above what its duals prove, and the value of
  // that point was taken as the bound. So the search ended at 1036180010. The
  // columns without entries are needed to see that
  HighsLp lp;
  lp.num_col_ = 20;
  lp.num_row_ = 12;
  lp.col_cost_ = {0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0,      0, -3, 0, 0, 0, 0,
                   0, 0, 0, -13600, 0, 0,  0, 0, 0, -22500000};
  lp.col_upper_ = {1, 1, 1,         1,     1, 4, 1, 36, 34,   1,
                   1, 1, 534000000, 20400, 1, 1, 1, 1,  5600, 15000000};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.integrality_.back() = HighsVarType::kContinuous;
  lp.row_lower_ = {-135120.000019,
                   0,
                   180428820.049,
                   -6766079999.902,
                   0,
                   -45000000,
                   315000000,
                   -65.964085,
                   -33780,
                   0,
                   -2255360000,
                   -202680.000057};
  lp.row_upper_ = {-135120.000019, 0,         kHighsInf,   kHighsInf,
                   kHighsInf,      -45000000, 315000000,   kHighsInf,
                   -33780,         0,         -2255360000, -202680.000057};
  lp.a_matrix_.start_ = {0,  0,  2,  5,  6,  9,  10, 13, 15, 18, 21,
                         21, 23, 26, 29, 32, 32, 32, 35, 37, 39};
  lp.a_matrix_.index_ = {1, 9, 1,  5, 6,  1,  0, 8,  11, 4,  0, 8, 11,
                         2, 4, 0,  8, 11, 3,  4, 10, 3,  10, 2, 3, 10,
                         0, 8, 11, 2, 3,  10, 0, 8,  11, 1,  9, 5, 6};
  lp.a_matrix_.value_ = {-5808.0000291,
                         726,
                         -3,
                         -2285000,
                         15995000,
                         -0.0000097,
                         -27200.000019,
                         -6800,
                         -40800.000019,
                         -7,
                         -28488,
                         -7122,
                         -42732.000057,
                         2,
                         4,
                         -36,
                         -9,
                         -54,
                         238650000,
                         -8,
                         79550000,
                         801000000.049,
                         267000000,
                         0.4,
                         -15,
                         -5,
                         4,
                         1,
                         6,
                         -5447200.049,
                         204270000.049,
                         68090000,
                         -24456,
                         -6114,
                         -36683.999981,
                         8,
                         -1,
                         2,
                         -14};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value < 1036179986);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-lp-of-model-keeps-small-terms", "[highs_test_mip_solver]") {
  // min 100 x_2 + 2 y + 3 z
  // -5e7 x_1 - 7e7 x_2 + 2^-44 y - 2^-38 z = -5e7 - 3461 / 2^27
  // 7 x_1 + 3 / 2^43 y + 5 / 2^37 z <= 7 + 1135455871 / 2^42
  // Only x_1 = 1 and x_2 = 0 keep to the equation. Then z is y / 64 + 7088128,
  // and the optimum is 795634 at y = -1e7. Without presolve, the LP of the
  // model itself had no y in the rows, because its coefficients are below
  // 1e-12. Its bound was too high, and HiGHS returned 797440 as optimal
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 100, 2, 3};
  lp.col_lower_ = {0, 0, -1e7, 0};
  lp.col_upper_ = {5, 1, 1e7, 1e7};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  const double side = -5e7 - std::ldexp(3461.0, -27);
  lp.row_lower_ = {side, -kHighsInf};
  lp.row_upper_ = {side, 7 + std::ldexp(1135455871.0, -42)};
  lp.a_matrix_.start_ = {0, 2, 3, 5, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-5e7,
                         7,
                         -7e7,
                         std::ldexp(1.0, -44),
                         std::ldexp(3.0, -43),
                         -std::ldexp(1.0, -38),
                         std::ldexp(5.0, -37)};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() != HighsStatus::kError);
  REQUIRE(highs.getInfo().mip_dual_bound <= 795634 * (1 + 1e-5));

  // min x_2 + y + z
  // -5e5 x_1 - 7e5 x_2 + 2^-41 y - 2^-36 z = -5e5 + 263469 / 2^33
  // Only x_1 = 1 and x_2 = 0 keep to it. Then y is 67448064 + 32 z. The duals
  // of an LP without the term of y prove less than that, and the result was
  // "Unknown"
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 1, 1};
  lp.col_lower_ = {0, 0, -1e8, 0};
  lp.col_upper_ = {5, 1, 1e8, 1e8};
  lp.row_lower_ = {-5e5 + std::ldexp(263469.0, -33)};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 0, 0};
  lp.a_matrix_.value_ = {-5e5, -7e5, std::ldexp(1.0, -41),
                         -std::ldexp(1.0, -36)};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == Approx(67448064));
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-lp-stand-in-keeps-tiny-steps", "[highs_test_mip_solver]") {
  // min cost c - (k + 1000) v_0 + k v_1 + 1000 v_2
  // v_1 >= v_0, v_1 >= v_2, v_2 >= v_0, a c + small v_1 >= side
  // tiny c + b <= 1
  // The costs of v_0, v_1 and v_2 cancel, so they can grow at no cost until c
  // is zero, and the optimum is zero. Per unit of v_1 the column c moves by
  // less than 1e-14. That step was left out, and with it the bound of c, so the
  // LP seemed to prove that c is large. Without presolve HiGHS returned 500000
  // and 5 as optimal
  struct Numbers {
    double cost, k, a, small, side, tiny;
  };
  for (const Numbers& n :
       {Numbers{1e5, 1e7, 1e6, 1e-9, 5e6, 0.0},
        Numbers{1, 1e5, 1, 2e-12, 5, std::ldexp(1.0, -59)}}) {
    HighsLp lp;
    lp.num_col_ = 5;
    lp.num_row_ = 5;
    lp.col_cost_ = {n.cost, -(n.k + 1000), n.k, 1000, 0};
    lp.col_lower_.assign(5, 0);
    lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1};
    lp.integrality_.assign(5, HighsVarType::kContinuous);
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = {0, 0, 0, n.side, -kHighsInf};
    lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1};
    lp.a_matrix_.start_ = {0, 2, 4, 7, 9, 10};
    lp.a_matrix_.index_ = {3, 4, 0, 2, 0, 1, 3, 1, 2, 4};
    lp.a_matrix_.value_ = {n.a, n.tiny, -1, -1, 1, 1, n.small, -1, 1, 1};
    if (n.tiny == 0.0) {
      // The matrix has no zeros
      lp.a_matrix_.start_ = {0, 1, 3, 6, 8, 9};
      lp.a_matrix_.index_.erase(lp.a_matrix_.index_.begin() + 1);
      lp.a_matrix_.value_.erase(lp.a_matrix_.value_.begin() + 1);
    }
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_small_tree", false);
    highs.setOptionValue("threads", 1);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    REQUIRE(highs.getInfo().mip_dual_bound <= 1e-6);
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-second-run-has-dual-bound", "[highs_test_mip_solver]") {
  // max 18 x - 0.0002 y
  // 2 x <= 20000000 d + b + e - 8807876,  4 x <= 40000000 c,
  // -5 a + b + c + 2 y = 696,  36 c + 21 e <= 510
  // a <= 6, b, d <= 1 and c <= 7 integer, 7 <= e <= 13 integer
  // 0 <= x <= 10000000,  348 <= y <= 30348
  // The second run starts from the solution of the first one. Its cutoff and a
  // variable bound of x leave no better solution, but the room for rounding
  // errors in the bound of x hides that from propagation. The dual bound used
  // to stay infinite, so the MIP was solved again without presolve.
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 0, 0, 18, -0.0002};
  lp.col_lower_ = {0, 0, 0, 0, 7, 0, 348};
  lp.col_upper_ = {6, 1, 7, 1, 13, 10000000, 30348};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_.resize(7, HighsVarType::kContinuous);
  lp.row_lower_ = {0, 8807876, 696, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 696, 510};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 6, 7, 9, 11, 12};
  lp.a_matrix_.index_ = {2, 1, 2, 0, 2, 3, 1, 1, 3, 0, 1, 2};
  lp.a_matrix_.value_ = {-5, 1, 1, 40000000, 1, 36, 20000000, 1, 21, -4, -2, 2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt run = 0; run < 2; run++) {
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const HighsInfo& info = h.getInfo();
    REQUIRE(info.mip_solved_again == 0);
    REQUIRE(std::fabs(info.objective_function_value - 100729241.9304) < 1e-5);
    REQUIRE(std::fabs(info.mip_dual_bound - info.objective_function_value) <
            1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-dual-bound-is-a-number", "[highs_test_mip_solver]") {
  // The multipliers of a root LP leave residuals below 2^-1023. They were
  // scaled up by an infinite factor, which made the dual bound NaN. Every
  // comparison with that is false, so the MIP ended as optimal with any
  // incumbent
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/dual-bound-nan.mps";
  for (int seed = 0; seed < 4; seed++) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("threads", 1);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 573.4921875) <
            1e-5);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 573.4921875) < 1e-5);
    h.resetThreadScheduler(true);
  }
}

namespace {
void addRow(HighsLp& lp, const std::vector<HighsInt>& index,
            const std::vector<double>& value, const double lower,
            const double upper = kHighsInf) {
  HighsSparseMatrix& matrix = lp.a_matrix_;
  matrix.index_.insert(matrix.index_.end(), index.begin(), index.end());
  matrix.value_.insert(matrix.value_.end(), value.begin(), value.end());
  matrix.start_.push_back(static_cast<HighsInt>(matrix.index_.size()));
  lp.row_lower_.push_back(lower);
  lp.row_upper_.push_back(upper);
  ++lp.num_row_;
}

void addColumns(HighsLp& lp, const std::vector<double>& costs,
                const double upper = kHighsInf,
                const HighsVarType type = HighsVarType::kContinuous) {
  lp.num_col_ += static_cast<HighsInt>(costs.size());
  lp.col_cost_.insert(lp.col_cost_.end(), costs.begin(), costs.end());
  lp.col_lower_.resize(lp.num_col_, 0);
  lp.col_upper_.resize(lp.num_col_, upper);
  lp.integrality_.resize(lp.num_col_, type);
}

// Each of these rows needs one of its binary columns. Three columns do for all,
// and 7 / 3 in the LP. So a MIP that has them with other rows and columns needs
// the dual bounds of its LPs
HighsLp sevenRowsToCover() {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  addColumns(lp, std::vector<double>(7, 1), 1, HighsVarType::kInteger);
  for (const std::vector<HighsInt>& row :
       std::vector<std::vector<HighsInt>>{{0, 1, 2},
                                          {0, 3, 4},
                                          {0, 5, 6},
                                          {1, 3, 5},
                                          {1, 4, 6},
                                          {2, 3, 6},
                                          {2, 4, 5}})
    addRow(lp, row, {1, 1, 1}, 1);
  return lp;
}
}  // namespace

TEST_CASE("mip-refined-multipliers-of-zero", "[highs_test_mip_solver]") {
  // Two goods with a price come from the activities one and two. The activity
  // both does as much as these together, at their cost, and makes a third good
  // besides. The price of that is zero, but only as a difference of terms that
  // round. A fourth good can be made from it at no cost, and turned back, so
  // these two activities need a reduced cost that counts as zero. In every
  // other copy the yields are tenths, which don't add up in doubles. That makes
  // the third price about 1e-13, and refinement takes a second step for it.
  // That step, and each one after it, used to put rounding errors where the
  // price is zero. So there was no dual bound, and the MIP ended as unknown
  const HighsInt num_copy = 30;
  HighsLp lp = sevenRowsToCover();
  double optimum = 3;
  for (HighsInt copy = 0; copy != num_copy; ++copy) {
    const HighsInt one = lp.num_col_;
    const HighsInt two = one + 1;
    const HighsInt both = one + 2;
    const HighsInt make = one + 3;
    const HighsInt back = one + 4;
    const double unit = copy % 2 == 0 ? 10 : 1;
    const double cost_one = 1000 + 37 * copy;
    const double cost_two = 2000 - 11 * copy;
    addColumns(lp, {cost_one, cost_two, cost_one + cost_two, 0, 0});
    for (const auto& yield : {std::make_pair(3 + copy % 5, 11 + copy % 7),
                              std::make_pair(7 + copy % 3, 5 + copy % 4)}) {
      const double needed = (5 * yield.first + 4 * yield.second) / unit;
      addRow(lp, {one, two, both},
             {yield.first / unit, yield.second / unit,
              (yield.first + yield.second) / unit},
             needed, needed);
    }
    addRow(lp, {both, make, back}, {1, -3, 3}, 0, 0);
    addRow(lp, {make, back}, {7, -7}, 7, 7);
    // Three of both, for one of the fourth good, and then two of one
    optimum += 5 * cost_one + 4 * cost_two;
  }
  checkOptimum(lp, kHighsOffString, optimum);
}

namespace {
// One unit of a good comes from 0.3 of another at a price of 1 each, or by way
// of a third one from 0.1 and 0.2 of it. Both ways cost the same, so in the LP
// rounding decides the sign of a reduced cost: 0.1 + 0.2 is more than 0.3 in
// doubles, and in every other copy 0.1 + 0.7 is less than 0.8. The good can
// also be turned back at a loss, so no row bounds how much is made. Then a
// wrong sign leaves no dual bound at all. Returns what this adds to the optimum
double addTies(HighsLp& lp, const HighsInt num_copy) {
  for (HighsInt copy = 0; copy != num_copy; ++copy) {
    const HighsInt price = lp.num_col_;
    const HighsInt direct = price + 1;
    const HighsInt first = price + 2;
    const HighsInt second = price + 3;
    const HighsInt back = price + 4;
    const bool odd = copy % 2 == 1;
    addColumns(lp, {1, 0, 0, 0, 0});
    addRow(lp, {price, direct, first, second, back},
           {1, odd ? -0.8 : -0.3, -0.1, odd ? -0.7 : -0.2, 0.2}, 0);
    addRow(lp, {first, second}, {1, -1}, 0);
    addRow(lp, {direct, second, back}, {1, 1, -1}, 1);
  }
  return num_copy / 2 * (0.3 + 0.8);
}
}  // namespace

TEST_CASE("mip-ties-at-columns-without-bounds", "[highs_test_mip_solver]") {
  // There were too many wrong signs to repair one by one, and the MIP ended as
  // unknown
  HighsLp lp = sevenRowsToCover();
  const double cost = addTies(lp, 120);
  checkOptimum(lp, kHighsOffString, 3 + cost);
}

TEST_CASE("mip-step-inside-that-costs-too-much", "[highs_test_mip_solver]") {
  // Any amount can go out at no cost, and half of it come back. Only a limit
  // that stands for none stops this. So the point inside the dual has a much
  // lower bound than the LP, and a step towards it costs 1e-5. The one repair
  // that is needed costs nothing, and then the root node is all
  HighsLp lp = sevenRowsToCover();
  const double cost = addTies(lp, 2);
  const HighsInt out = lp.num_col_;
  const HighsInt back = out + 1;
  addColumns(lp, {0, 0});
  addRow(lp, {out, back}, {1, -1}, -kHighsInf, 1e13);
  addRow(lp, {out, back}, {-1, 2}, -kHighsInf, 0);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 3 - cost) < 1e-6);
  REQUIRE(h.getInfo().mip_node_count <= 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-step-inside-with-a-column-outside", "[highs_test_mip_solver]") {
  // The first column has the wrong sign by one rounding error, so a proof needs
  // a step inside. The point is outside at the second one, as it can be where a
  // multiplier was dropped. A step past the spare reduced cost of that column
  // would leave no dual bound
  for (const double spare : {1e-15, 1e-10}) {
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = {1, 1 + spare};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {1, 1};
    lp.row_upper_ = {1, 1};
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = {0, 1, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {1, 1};
    HighsInnerDuals inner_duals;
    inner_duals.setup(lp, {1 - 1e-7, 1 + 1e-6});
    std::vector<double> multipliers{1 + std::numeric_limits<double>::epsilon(),
                                    1};
    std::vector<double> rest(2);
    const std::vector<double> zeros(2);
    const auto bound = [&]() {
      return proveLp<HighsCDouble>(lp, multipliers, lp.col_cost_.data(),
                                   zeros.data(),
                                   {lp.col_lower_.data(), lp.col_upper_.data(),
                                    zeros.data(), zeros.data(), zeros.data()},
                                   rest)
          .bound;
    };
    REQUIRE(bound() == -kHighsInf);
    const bool stepped = inner_duals.stepInside(
        lp, lp.col_lower_.data(), lp.col_upper_.data(), multipliers, rest);
    REQUIRE(stepped == (spare == 1e-10));
    if (!stepped) continue;
    // The optimum is 2 + spare
    REQUIRE(bound() <= 2 + spare);
    REQUIRE(bound() >= 2 - 1e-12);
  }
}

TEST_CASE("mip-trials-ahead", "[highs_test_mip_solver]") {
  // While a round has fewer workers than threads, the others solve trials of
  // strong branching ahead. The search has to take the same path without them.
  // A covering model whose LPs take long enough for the others to help
  std::mt19937_64 random(5);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  const HighsInt num_row = 50;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("parallel", kHighsOnString);
  h.setOptionValue("mip_root_sepa_rounds_factor", 0.0);
  h.setOptionValue("mip_max_nodes", 30);
  for (HighsInt i = 0; i < num_row; i++)
    h.addRow(4 + below(11), kHighsInf, 0, nullptr, nullptr);
  std::vector<HighsInt> rows(num_row);
  std::iota(rows.begin(), rows.end(), 0);
  for (HighsInt j = 0; j < 2 * num_row; j++) {
    std::vector<double> value;
    for (HighsInt k = 0; k < 6; k++) {
      std::swap(rows[k], rows[k + below(num_row - k)]);
      value.push_back(1 + below(9));
    }
    h.addCol(10 + below(21), 0, 1, 6, rows.data(), value.data());
    h.changeColIntegrality(j, HighsVarType::kInteger);
  }
  HighsInt iterations = 0;
  auto samePath = [&](const HighsInt threads) {
    h.resetThreadScheduler(true);
    h.setOptionValue("threads", threads);
    HighsInfo info[2];
    std::vector<double> value[2];
    for (const bool ahead : {false, true}) {
      h.setOptionValue("mip_search_trials_ahead", ahead);
      h.clearSolver();
      REQUIRE(h.run() == HighsStatus::kWarning);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
      info[ahead] = h.getInfo();
      value[ahead] = h.getSolution().col_value;
    }
    REQUIRE(info[0].mip_node_count == info[1].mip_node_count);
    REQUIRE(info[0].simplex_iteration_count == info[1].simplex_iteration_count);
    REQUIRE(info[0].mip_dual_bound == info[1].mip_dual_bound);
    REQUIRE(value[0] == value[1]);
    iterations = info[0].simplex_iteration_count;
  };
  for (const HighsInt threads : {4, 8}) samePath(threads);

  // Two columns of a wide range whose costs differ by less than the tolerance:
  // some LPs get a second try in the kernel while others solve trials ahead
  h.setOptionValue("presolve", kHighsOffString);  // it would drop one of them
  h.setOptionValue("mip_max_nodes", 8);
  for (HighsInt i = 0; i < num_row; i++) {
    const HighsInt index[] = {i, (i + 1) % num_row};
    const double value[] = {1, 1};
    const double cost = 2 + 0.25 * below(9);
    for (const double less : {0.0, 5e-8})
      h.addCol(cost - less, 0, 1e5, 2, index, value);
  }
  samePath(8);
  const HighsInt twice = iterations;
  samePath(8);
  REQUIRE(iterations == twice);
  h.setOptionValue("mip_node_lp_second_try", false);
  samePath(8);
  REQUIRE(iterations != twice);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-early-search", "[highs_test_mip_solver]") {
  // Generalised assignment: every job goes to one machine with enough room
  const HighsInt num_job = 400, num_machine = 8;
  const HighsInt num_col = num_job * num_machine;
  HighsRandom random(1);
  Highs h;
  h.resetThreadScheduler(true);
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("threads", 4);
  h.setOptionValue("parallel", kHighsOnString);
  std::vector<double> size(num_col);
  double sum = 0;
  for (HighsInt i = 0; i < num_col; i++) {
    h.addVar(0, 1);
    h.changeColIntegrality(i, HighsVarType::kInteger);
    size[i] = random.integer(5, 26);
    h.changeColCost(i, 30 - size[i] + random.integer(0, 10));
    sum += size[i] / num_machine;
  }
  for (HighsInt job = 0; job < num_job; job++) {
    std::vector<HighsInt> index;
    for (HighsInt k = 0; k < num_machine; k++)
      index.push_back(num_machine * job + k);
    h.addRow(1, 1, num_machine, index.data(),
             std::vector<double>(num_machine, 1.0).data());
  }
  for (HighsInt k = 0; k < num_machine; k++) {
    std::vector<HighsInt> index;
    std::vector<double> value;
    for (HighsInt job = 0; job < num_job; job++) {
      index.push_back(num_machine * job + k);
      value.push_back(size[index.back()]);
    }
    h.addRow(-kHighsInf, std::floor(sum / num_machine), num_job, index.data(),
             value.data());
  }
  // The search starts before the first message of presolve, and here has a
  // second alone
  bool waited = false, stop = false;
  std::vector<double> reported;
  h.setCallback(
      [&](int type, const std::string& message,
          const HighsCallbackOutput* data_out, HighsCallbackInput*, void*) {
        if (type == kCallbackMipImprovingSolution)
          reported = data_out->mip_solution;
        if (waited || message.find("Presolving model") == std::string::npos)
          return;
        waited = true;
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stop) throw std::runtime_error("test");
      },
      nullptr);
  h.startCallback(kCallbackLogging);

  SECTION("a limit in presolve returns the solution") {
    h.setOptionValue("time_limit", 0.5);
    for (const bool early : {false, true}) {
      waited = false;
      h.clearSolver();
      h.setOptionValue("mip_heuristic_run_early_search", early);
      REQUIRE(h.run() == HighsStatus::kWarning);
      REQUIRE(waited);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kTimeLimit);
      const HighsInfo& info = h.getInfo();
      REQUIRE(info.primal_solution_status ==
              (early ? kSolutionStatusFeasible : kSolutionStatusNone));
      if (!early) continue;
      double objective = 0;
      for (HighsInt i = 0; i < num_col; i++)
        objective += h.getLp().col_cost_[i] * h.getSolution().col_value[i];
      REQUIRE(std::fabs(info.objective_function_value - objective) < 1e-9);
      REQUIRE(info.max_integrality_violation == 0);
    }
  }

  SECTION("dives and repair chains end feasible, and leave the MIP search") {
    h.setOptionValue("mip_max_nodes", 1);
    enum { kNone, kDives, kChains, kNumRuns };
    HighsInt iterations[kNumRuns];
    double bound[kNumRuns];
    for (const HighsInt run : {kNone, kDives, kChains}) {
      waited = false;
      h.clearSolver();
      h.setOptionValue("mip_heuristic_run_early_search", run != kNone);
      h.setOptionValue("mip_heuristic_run_repair_chains", run == kChains);
      REQUIRE(h.run() != HighsStatus::kError);
      REQUIRE(waited);
      const HighsInfo& info = h.getInfo();
      iterations[run] = info.simplex_iteration_count;
      bound[run] = info.mip_dual_bound;
      if (run == kNone) continue;
      REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
      REQUIRE(info.max_integrality_violation == 0);
      REQUIRE(info.objective_function_value >= info.mip_dual_bound - 1e-6);
      REQUIRE(iterations[run] == iterations[kNone]);
      REQUIRE(bound[run] == bound[kNone]);
    }
  }

  SECTION("an exception ends the search") {
    stop = true;
    h.setOptionValue("mip_heuristic_run_early_search", true);
    REQUIRE(h.run() == HighsStatus::kError);
    REQUIRE(waited);
  }

  SECTION("a limit is no error if HiGHS has bounded a semi-variable") {
    // The best value is the bound of 1e5 that HiGHS sets for the solve, and a
    // solution there is an error
    h.addVar(1, kHighsInf);
    h.changeColCost(num_col, -1);
    h.changeColIntegrality(num_col, HighsVarType::kSemiInteger);
    h.setOptionValue("mip_heuristic_run_early_search", true);
    h.setOptionValue("time_limit", 0.5);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(waited);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kTimeLimit);
  }

  SECTION("the solution returned is the last one reported") {
    // Without costs the MIP search ends with another one that is no better, as
    // presolve leaves out the columns fixed at zero
    for (HighsInt i = 0; i < num_col; i++) h.changeColCost(i, 0);
    for (HighsInt job = 0; job < 50; job++)
      h.changeColBounds(num_machine * job, 0, 0);
    h.startCallback(kCallbackMipImprovingSolution);
    h.setOptionValue("mip_heuristic_run_early_search", true);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(waited);
    const std::vector<double>& returned = h.getSolution().col_value;
    REQUIRE(reported.size() == returned.size());
    double difference = 0;
    for (size_t i = 0; i < returned.size(); i++)
      difference = std::max(std::fabs(reported[i] - returned[i]), difference);
    REQUIRE(difference < 1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-early-solution", "[highs_test_mip_solver]") {
  // min x + y with x >= 1, and an integer y
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {10, 10};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  HighsOptions options;
  options.output_flag = false;
  options.mip_small_tree = false;
  HighsCallback callback(nullptr);
  highs::parallel::initialize_scheduler(1);
  auto early = [&](const double x) {
    HighsEarlySolution solution;
    solution.x = {x, 0};
    solution.objective = x;
    solution.row_violation = std::max(1 - x, 0.0);
    return solution;
  };

  SECTION("is better than an infeasible one") {
    HighsSolution infeasible;
    infeasible.value_valid = true;
    infeasible.col_value = {0, 0};
    infeasible.row_value = {0};
    HighsMipSolver mipsolver(callback, options, lp, infeasible);
    REQUIRE(!mipsolver.haveFeasibleSolution());
    REQUIRE(mipsolver.isBetter(early(2)));
    mipsolver.useSolution(early(2));
    REQUIRE(!mipsolver.isBetter(early(3)));
    REQUIRE(mipsolver.isBetter(early(1)));
  }

  SECTION("enters a second solve only if it denies the result of the first") {
    // One that needs no tolerance denies that the model is infeasible
    for (const bool strict : {false, true}) {
      HighsMipSolver mipsolver(callback, options, lp, HighsSolution());
      HighsProfiling profiling;
      profiling.multi_threaded = false;
      profiling.initialize(mipsolver.timer_, true);
      mipsolver.setProfiling(&profiling);
      mipsolver.modelstatus_ = HighsModelStatus::kInfeasible;
      mipsolver.early_solution_ = early(2);
      if (strict) mipsolver.early_solution_.strict_objective = 2;
      mipsolver.solves_again_ = true;
      mipsolver.run(true);
      REQUIRE(mipsolver.start_solution_.exists() == strict);
      REQUIRE(mipsolver.modelstatus_ == HighsModelStatus::kOptimal);
      REQUIRE(mipsolver.solution_objective_ == 1);
    }
  }

  SECTION("is returned at a limit, but not after an unknown result") {
    // Then the MIP is solved again, and must not start from it. An objective
    // below the optimum of 1 is better than any that the search can find
    options.presolve_reduction_limit = 0;
    for (const bool limit : {false, true}) {
      options.mip_max_nodes = limit ? 0 : kHighsIInf;
      HighsMipSolver mipsolver(callback, options, lp, HighsSolution());
      HighsProfiling profiling;
      profiling.multi_threaded = false;
      profiling.initialize(mipsolver.timer_, true);
      mipsolver.setProfiling(&profiling);
      mipsolver.early_solution_ = early(0.5);
      if (!limit) mipsolver.node_budget_ = 0;
      mipsolver.run();
      REQUIRE(mipsolver.modelstatus_ == (limit
                                             ? HighsModelStatus::kSolutionLimit
                                             : HighsModelStatus::kUnknown));
      REQUIRE((mipsolver.solution_objective_ == 0.5) == limit);
    }
  }

  SECTION("leaves the result open if it denies that of the last solve") {
    // A solution below the optimum of 1 stands for a solve that went wrong
    options.presolve = kHighsOffString;
    for (const bool strict : {false, true}) {
      HighsMipSolver mipsolver(callback, options, lp, HighsSolution());
      HighsProfiling profiling;
      profiling.multi_threaded = false;
      profiling.initialize(mipsolver.timer_, true);
      mipsolver.setProfiling(&profiling);
      mipsolver.early_solution_ = early(0.5);
      if (strict) mipsolver.early_solution_.strict_objective = 0.5;
      mipsolver.run();
      REQUIRE(mipsolver.modelstatus_ == (strict ? HighsModelStatus::kUnknown
                                                : HighsModelStatus::kOptimal));
      REQUIRE(mipsolver.solution_objective_ == (strict ? 0.5 : 1));
      REQUIRE(mipsolver.dual_bound_ == (strict ? -kHighsInf : 1));
    }
  }
}

namespace {

// Counts what it is asked, and refuses or changes what one hook decides
class OneHookPolicy : public HighsSearchPolicy {
 public:
  enum Hook {
    kRootCutRound,
    kRootRestart,
    kNodeCuts,
    kNodeCutRound,
    kHeuristics,
    kSubMipAdded,
    kSubMipRefused,
    kMinReliable,
    kNumHooks
  };
  explicit OneHookPolicy(HighsInt hook) : hook_(hook) {
    for (std::atomic<HighsInt>& num : asked) num = 0;
  }
  // The search stays repeatable, since no answer depends on these
  mutable std::atomic<HighsInt> asked[kNumHooks];

  bool rootCutRound(const View&, HighsInt) const override {
    return !changes(kRootCutRound);
  }
  bool rootRestart(const View&, double) const override {
    return !changes(kRootRestart);
  }
  bool nodeCuts(const View&, HighsInt) const override {
    return !changes(kNodeCuts);
  }
  bool nodeCutRound(const View&, HighsInt) const override {
    return !changes(kNodeCutRound);
  }
  bool heuristics(const View&, bool allowed) const override {
    return changes(kHeuristics) ? !allowed : allowed;
  }
  // Counts a sub-MIP that the search wouldn't start as asked at the first of
  // its two entries, and one that it would start at the second
  bool subMip(const View&, double, bool allowed) const override {
    return changes(allowed ? kSubMipRefused : kSubMipAdded) ? !allowed
                                                            : allowed;
  }
  HighsInt minReliable(const View&, HighsInt num) const override {
    return changes(kMinReliable) ? 1 : num;
  }

 private:
  bool changes(Hook hook) const {
    ++asked[hook];
    return hook == hook_;
  }
  const HighsInt hook_;
};

// Decides at random, by a hash of all that it sees. So the search repeats only
// if nothing of that depends on timing
class HashPolicy : public HighsSearchPolicy {
 public:
  bool rootCutRound(const View& view, HighsInt num_rounds) const override {
    return hash(view, 1, num_rounds) % 8 != 0;
  }
  bool rootRestart(const View& view, double) const override {
    return hash(view, 2, 0) % 2 != 0;
  }
  bool nodeCuts(const View& view, HighsInt depth) const override {
    return hash(view, 3, depth) % 2 != 0;
  }
  bool nodeCutRound(const View& view, HighsInt num_rounds) const override {
    return hash(view, 4, num_rounds) % 2 != 0;
  }
  bool heuristics(const View& view, bool allowed) const override {
    return hash(view, 5, allowed) % 2 != 0;
  }
  bool subMip(const View& view, double, bool allowed) const override {
    return hash(view, 7, allowed) % 2 != 0;
  }
  HighsInt minReliable(const View& view, HighsInt num) const override {
    return static_cast<HighsInt>(hash(view, 6, num) % 100) - 10;
  }

 private:
  static uint64_t hash(const View& view, uint64_t hook, int64_t argument) {
    uint64_t h = hook;
    const auto add = [&](double value) {
      uint64_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      h = (h ^ bits) * 0x9e3779b97f4a7c15u;
      h ^= h >> 32;
    };
    const HighsSearchTelemetry& state = view.state;
    add(argument);
    add(view.submip_level);
    for (const HighsPayoffs* payoffs : {&state.payoffs, &view.own})
      for (const HighsPayoff& part : payoffs->parts)
        for (const double value :
             {double(part.calls), double(part.paid), double(part.streak),
              double(part.lp_iterations), double(part.work), part.gain})
          add(value);
    for (const HighsSearchTelemetry::Bound* bound :
         {&state.lower, &state.upper})
      for (const double value :
           {bound->value, double(bound->num_gains), double(bound->last_gain)})
        add(value);
    for (const int64_t value :
         {state.num_nodes, state.lp_iterations, state.sb_lp_iterations,
          state.path, state.num_rounds, state.work_in_rounds,
          state.wait_in_rounds})
      add(value);
    add(state.root_passes.size());
    return h;
  }
};

struct PolicyRun {
  HighsModelStatus status;
  double objective;
  int64_t nodes;
  int64_t lp_iterations;
  HighsSearchTelemetry telemetry;
};

PolicyRun solveWithPolicy(const std::string& model, HighsInt threads,
                          const HighsSearchPolicy* policy) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_small_tree", false);
  REQUIRE(highs.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                          ".mps") == HighsStatus::kOk);
  highs.setOptionValue("threads", threads);
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("mip_abs_gap", 0.0);
  HighsOptions options = highs.getOptions();
  Highs::resetGlobalScheduler(true);
  highs::parallel::initialize_scheduler(threads);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver solver(callback, options, highs.getLp(), solution);
  HighsProfiling profiling;
  profiling.initialize(solver.timer_, false);
  solver.setProfiling(&profiling);
  solver.search_policy = policy;
  solver.run();
  return {solver.modelstatus_, solver.solution_objective_, solver.node_count_,
          solver.total_lp_iterations_, solver.mipdata_->telemetry};
}

}  // namespace

TEST_CASE("mip-search-policy", "[highs_test_mip_solver]") {
  using Hook = OneHookPolicy::Hook;
  // The model restarts its root, and its search asks at every hook, but never
  // whether to add a sub-MIP
  const std::string model = "lseu";
  const double optimum = 1120;

  SECTION("a policy that changes nothing leaves the path alone") {
    for (const HighsInt threads : {1, 8}) {
      const PolicyRun none = solveWithPolicy(model, threads, nullptr);
      const HighsSearchPolicy nothing;
      const PolicyRun same = solveWithPolicy(model, threads, &nothing);
      REQUIRE(same.nodes == none.nodes);
      REQUIRE(same.lp_iterations == none.lp_iterations);
      REQUIRE(same.objective == none.objective);
    }
  }

  SECTION("each hook changes the search and not the optimum") {
    const PolicyRun none = solveWithPolicy(model, 8, nullptr);
    const PolicyRun noneOfOther = solveWithPolicy("dcmulti", 8, nullptr);
    for (HighsInt hook = 0; hook != Hook::kNumHooks; ++hook) {
      const bool other = hook == Hook::kSubMipAdded;
      const OneHookPolicy policy(hook);
      const PolicyRun run =
          solveWithPolicy(other ? "dcmulti" : model, 8, &policy);
      REQUIRE(policy.asked[hook] > 0);
      REQUIRE(run.lp_iterations != (other ? noneOfOther : none).lp_iterations);
      REQUIRE(run.status == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(run.objective - (other ? 188182 : optimum)) < 1e-6);
      using Payoffs = HighsPayoffs;
      if (hook == Hook::kRootRestart)
        REQUIRE(run.telemetry.root_passes.size() == 1);
      if (hook == Hook::kNodeCuts) {
        REQUIRE(run.telemetry.payoffs[Payoffs::kNodeCuts].calls == 0);
        REQUIRE(run.telemetry.payoffs[Payoffs::kPlungeAfterCuts].calls == 0);
        REQUIRE(run.telemetry.payoffs[Payoffs::kPlungeWithoutCuts].calls > 0);
      }
    }
  }

  SECTION("what a policy sees repeats, whatever the threads do") {
    const HashPolicy policy;
    const PolicyRun first = solveWithPolicy(model, 8, &policy);
    const PolicyRun second = solveWithPolicy(model, 8, &policy);
    REQUIRE(first.status == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(first.objective - optimum) < 1e-6);
    REQUIRE(first.nodes == second.nodes);
    REQUIRE(first.lp_iterations == second.lp_iterations);
    REQUIRE(first.telemetry.num_rounds > 1);
    REQUIRE(first.telemetry.path == second.telemetry.path);
    REQUIRE(first.telemetry.wait_in_rounds == second.telemetry.wait_in_rounds);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("mip-search-policy-bounds", "[highs_test_mip_solver]") {
  struct Policy : HighsSearchPolicy {
    HighsInt observations = 0;
    bool heuristics(const View&, bool) const override { return true; }
    bool subMip(const View&, double, bool) const override { return true; }
    HighsInt minReliable(const View&, HighsInt) const override {
      return observations;
    }
  } policy;
  const HighsSearchTelemetry state;
  const HighsPayoffs own;
  // Where the search would not run heuristics, a policy can't have sub-MIPs
  // that launch each other without end
  for (HighsInt level = 0; level != 6; ++level) {
    const HighsSearchView view{state, own, level};
    REQUIRE(policy.heuristicsWithinBounds(view, true));
    REQUIRE(policy.heuristicsWithinBounds(view, false) == (level < 3));
    REQUIRE(policy.subMipWithinBounds(view, 0.6, true));
    REQUIRE(policy.subMipWithinBounds(view, 0.6, false) == (level < 3));
  }
  const HighsSearchView view{state, own, 0};
  const auto within = [&](HighsInt asked, HighsInt search) {
    policy.observations = asked;
    return policy.minReliableWithinBounds(view, search);
  };
  REQUIRE(within(-5, 8) == 1);
  REQUIRE(within(20, 8) == 20);
  REQUIRE(within(1000, 8) == 64);
  // An option can set more, and then the search's own number is no change
  REQUIRE(within(100, 100) == 100);
  REQUIRE(within(1000, 100) == 100);
}

TEST_CASE("mip-search-payoffs", "[highs_test_mip_solver]") {
  // The state after a round is as if the calls of its workers had come one
  // after the other, in the order of the workers
  HighsPayoffs state, first, second, serial;
  const auto part = HighsPayoffs::kSubMips;
  const auto call = [&](HighsPayoffs& worker, bool pays, double gain) {
    worker[part].add(pays, gain, 10, 100);
    serial[part].add(pays, gain, 10, 100);
  };
  const auto same = [&]() {
    REQUIRE(state[part].calls == serial[part].calls);
    REQUIRE(state[part].paid == serial[part].paid);
    REQUIRE(state[part].streak == serial[part].streak);
    REQUIRE(state[part].lp_iterations == serial[part].lp_iterations);
    REQUIRE(state[part].work == serial[part].work);
    REQUIRE(state[part].gain == serial[part].gain);
  };
  call(first, true, 2.0);
  call(first, false, 0.0);
  call(second, false, 0.0);
  call(second, false, 0.0);
  state.take(first);
  state.take(second);
  same();
  REQUIRE(state[part].streak == 3);
  // What was taken doesn't count again
  state.take(second);
  same();
  call(first, false, 0.0);
  call(second, true, 1.0);
  call(second, false, 0.0);
  state.take(first);
  state.take(second);
  same();
  REQUIRE(state[part].streak == 1);
}

TEST_CASE("mip-conflict-explained-bound-not-relaxed",
          "[highs_test_mip_solver]") {
  // Ten binaries a with two rows that a single a meets, and it has a5 = 1.
  // x >= 0.1 y - 0.1,  x <= 1e-5 z,  z <= 20000 b,  b + a5 <= 1
  // So b = 0, y <= 1, and the optimum is -60. y >= 2 gives x >= 0.1, z >=
  // 10000, b = 1 and a5 = 0. Conflict analysis needs z >= 1 to explain b = 1,
  // and x >= 1e-10 to explain that. It used to explain x >= 1e-10 - 1e-9, which
  // y >= 1 is enough for. The conflict was that y >= 1 and a5 = 1 cannot both
  // hold, and -40 was returned as optimal. HiGHS 1.16.1 returns -40 too
  HighsLp lp;
  lp.num_col_ = 14;
  lp.num_row_ = 6;
  // Columns a0 to a9, y, x, z, b
  const HighsInt x = 11;
  lp.col_cost_ = {0, 0, -40, -20, 0, 0, 0, 0, 0, 0, -20, 0, 0, 0};
  lp.col_lower_.assign(14, 0);
  lp.col_lower_[x] = -1;
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 20000, 1};
  lp.integrality_.assign(14, HighsVarType::kInteger);
  lp.integrality_[x] = HighsVarType::kContinuous;
  lp.row_lower_ = {172, 162, -0.1, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {174, 164, kHighsInf, 0, 0, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 10, 20, 22, 24, 26, 28};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6,  7,  8,  9,  0,  1,  2,  3,
                         4, 5, 6, 7, 8, 9, 11, 10, 11, 12, 12, 13, 13, 5};
  lp.a_matrix_.value_ = {47, 58,   58, 33,    4, 50,     16, 30, 26, 2,
                         14, 22,   15, 44,    7, 45,     31, 32, 13, 59,
                         1,  -0.1, 1,  -1e-5, 1, -20000, 1,  1};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    for (const bool jump : {false, true}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("mip_small_tree", false);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("mip_heuristic_run_feasibility_jump", jump);
        h.setOptionValue("random_seed", seed);
        h.setOptionValue("mip_rel_gap", 0);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(std::fabs(h.getInfo().objective_function_value + 60) < 1e-6);
        h.resetThreadScheduler(true);
      }
    }
  }
}

TEST_CASE("mip-lp-small-coefficient-counts", "[highs_test_mip_solver]") {
  // Presolve keeps a coefficient of 1e-12 or less if its term counts over the
  // range of the column. The LP solver drops it. The LP of the reduced model
  // was then infeasible, or cut off the optimum, and a worse solution of a
  // heuristic was returned as optimal
  HighsLp lp;
  // -2^-52 z is -2.2204e-4 to within 1e-15, and the row allows -2.2192e-4 for
  // all terms with a small coefficient. So x0 = 0, x1 = 2 and x2 = 1 leave them
  // room, and each of the other columns is at the bound that its cost prefers
  lp.num_col_ = 7;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {7, 7, 100, 2, -std::ldexp(1.0, -10), std::ldexp(1.0, -20),
                  -1};
  lp.col_lower_ = {0, 0, 0, 0, -1000, 0, 1e12};
  lp.col_upper_ = {1, 2, 1, 1e7, 1000, 1e5, 1e12 + 1};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  for (HighsInt col = 3; col != 6; ++col)
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-0.0002219163973464777228628008742816746234893798828125};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6};
  lp.a_matrix_.value_ = {5e7,
                         -2e7,
                         -1e7,
                         std::ldexp(5.0, -45),
                         -std::ldexp(1.0, -50),
                         std::ldexp(3.0, -48),
                         -std::ldexp(1.0, -52)};
  auto test = [&](const double optimal_objective) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("random_seed", seed);
        h.setOptionValue("mip_rel_gap", 0);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(std::fabs(h.getInfo().objective_function_value -
                          optimal_objective) < 100);
        h.resetThreadScheduler(true);
      }
    }
  };
  // 14 + 100 + 2e7 + 1000 / 1024 + 1e5 / 2^20 - 1e12
  test(-999979999885);

  // The optimum has x0 = 0, x1 = 4 and the other columns at the bounds that
  // their costs prefer
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0, 2, -std::ldexp(1.0, -10), std::ldexp(1.0, -19), -1, 1};
  lp.col_lower_ = {0, 0, -1e8, -1e6, 0, 1e10};
  lp.col_upper_ = {5, 5, 1e8, 1e6, 1e9, 1e10 + 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  for (HighsInt col = 2; col != 5; ++col)
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {-kHighsInf, 59999.99970265015144832432270050048828125};
  lp.row_upper_ = {419999.9997340884874574840068817138671875, kHighsInf};
  lp.a_matrix_.start_ = {0, 6, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {7e4,
                         7e4,
                         -std::ldexp(1.0, -46),
                         -std::ldexp(5.0, -48),
                         -std::ldexp(1.0, -40),
                         -std::ldexp(3.0, -50),
                         -1e4,
                         2e4,
                         -std::ldexp(5.0, -49),
                         -std::ldexp(5.0, -42),
                         std::ldexp(1.0, -52)};
  // 8 - 1e8 / 1024 - 1e6 / 2^19 - 1e9 + 1e10
  test(8999902349.84);
}

TEST_CASE("mip-ray-of-rounded-costs", "[highs_test_mip_solver]") {
  // The costs are the last row minus seven times the third, so the LP is
  // bounded by zero. Presolve substitutes a free column, and the other costs
  // get rounding errors that are large compared to them. The reduced LP then
  // has a ray that gains 1e-11. HiGHS returned unbounded
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {-35020, 188990, 0, 175000, 195990, 0};
  lp.col_lower_.assign(6, -kHighsInf);
  lp.col_upper_.assign(6, kHighsInf);
  lp.col_lower_[5] = -8;
  lp.col_upper_[5] = -1;
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[5] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -kHighsInf, -kHighsInf, -kHighsInf, 0};
  lp.row_upper_ = {kHighsInf, 0, 0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 10, 13, 16};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 3, 0, 1, 3, 4, 0, 2, 4, 0, 1, 4};
  lp.a_matrix_.value_ = {25,     1,      -22,   -27,  -17,   10,  5000, -27000,
                         -25000, -28000, -9000, 1000, 12000, -20, -10,  -10};
  auto test = [&](const HighsModelStatus status) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("mip_small_tree", false);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("random_seed", seed);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == status);
        if (status == HighsModelStatus::kOptimal)
          REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);
        h.resetThreadScheduler(true);
      }
    }
  };
  test(HighsModelStatus::kOptimal);

  // The first row now has a multiplier of -1e-6, but no upper side. That is
  // much more than the rounding errors
  lp.col_cost_ = {-35020.000025, 188990, -1e-6, 175000.000022, 195990, 0};
  test(HighsModelStatus::kUnbounded);
}

TEST_CASE("mip-implied-integer-misses-row", "[highs_test_mip_solver]") {
  // The second row gives column 3 a value that misses an integer by 2e-7. That
  // is within the storage error of the side, so presolve called the column an
  // implied integer. But the row misses by 2.4e-6 then. Its sides were rounded
  // past each other, and HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, -1, 5};
  lp.col_lower_ = {0, -3, 0, 0, 0};
  lp.col_upper_ = {1, 0, 1e8, 3e8, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {6990, 3300000065.9999978};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {1, 2, 4, 0, 1, 3};
  lp.a_matrix_.value_ = {4, 7e-5, 2, 55, -22, 11};
  for (HighsInt seed = 0; seed < 10; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value +
                      299999998.9999998) < 1e-5);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-pump-without-integer-columns", "[highs_test_mip_solver]") {
  // The root fixes every integer column and keeps an implied integer whose LP
  // value is fractional. The pump took its second round for a cycle and flipped
  // a column of the empty list, which ended in a segmentation fault. The best
  // point misses the third row by 2.7e-6, less than a double can tell at 4e10,
  // so the test asks only that the solve ends
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  lp.col_cost_ = {-15, -15, 0, 13, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, 0, -99022000843.0, 396006263467.0};
  lp.col_upper_ = {1, 1, 1, 1, 1, -98978000843.0, 396006263505.0};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {-297000002529.0, -15840250539600.0, 626011.4000027005};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 2, 5, 1, 3, 6, 4, 5, 6};
  lp.a_matrix_.value_ = {-6, -27, 3, 80, -160, -40, -0.7, 0.4, 0.1};
  for (HighsInt seed = 0; seed < 5; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_root_sepa_rounds_factor", 1.0);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-ray-along-dropped-value", "[highs_test_mip_solver]") {
  // Presolve substitutes x0 and leaves the first row a value of -1.2e-23 for
  // x2, which has no upper bound. The LP solver drops it, so the LP lacks a side
  // of that row, and along it the LP is unbounded. The MIP is not: the row
  // limits x1, and that limits x2. HiGHS returned unbounded
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 8, -4000, 0, 0, -8, 0};
  lp.col_lower_ = {-kHighsInf, 0, 0, 0, 0, -kHighsInf, 0};
  lp.col_upper_.assign(7, kHighsInf);
  lp.col_upper_[5] = 4e9;
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.integrality_[3] = HighsVarType::kInteger;
  lp.row_lower_ = {-3199999920, 8.25, -7959999998};
  lp.row_upper_ = {-3199999920, 8.25, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 10, 17};
  lp.a_matrix_.index_ = {0, 1, 3, 5, 6, 0, 1, 2, 3, 6, 0, 1, 2, 3, 4, 5, 6};
  lp.a_matrix_.value_ = {6e-12, 1,  3,  -8, 8,  5,  6e-11, 1e-11, -5,
                         1,     -6e-12, 8, -4, -3, -9, 1,     9e-10};
  auto test = [&](const HighsModelStatus status) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (HighsInt seed = 0; seed < 10; ++seed) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("random_seed", seed);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        // Presolve doesn't tell the two apart
        if (h.getModelStatus() != HighsModelStatus::kUnboundedOrInfeasible ||
            status == HighsModelStatus::kOptimal)
          REQUIRE(h.getModelStatus() == status);
        if (status == HighsModelStatus::kOptimal)
          REQUIRE(std::fabs(h.getInfo().objective_function_value /
                                -242161600635362 -
                            1) < 1e-6);
        h.resetThreadScheduler(true);
      }
    }
  };
  test(HighsModelStatus::kOptimal);

  // Without the bound of x5 nothing limits x1
  lp.col_upper_[5] = kHighsInf;
  test(HighsModelStatus::kUnbounded);
}

TEST_CASE("mip-ray-needs-feasible-point", "[highs_test_mip_solver]") {
  // min a + 3.6e-9 z,  a + 3.9e-14 y = 6 + 2.184e-10,  5.4 y <= 30240 - 1e-8
  // 2.7e-13 z - 6.1 y <= 200000,  a + b - w = 2,  a and b integer,  z free
  // z has a ray, but there is no solution: a = 6 needs y = 5600, which misses
  // the second row by 1e-8. A rounding error of the first row moves y by more
  // than that, so the point that simplex returned met every row, and HiGHS
  // returned unbounded
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 3.6e-9, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf, 0};
  lp.col_upper_ = {9, 1, kHighsInf, kHighsInf, 5};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 6.0000000002184, 2};
  lp.row_upper_ = {200000, 30240 - 1e-8, 6.0000000002184, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3, 5, 8};
  lp.a_matrix_.index_ = {2, 3, 2, 0, 2, 0, 1, 4};
  lp.a_matrix_.value_ = {-6.1, 2.7e-13, 5.4, 1, 3.9e-14, 1, 1, -1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    for (HighsInt seed = 0; seed < 10; ++seed) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", presolve);
      h.setOptionValue("random_seed", seed);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("ray-denies-optimal-solution", "[highs_test_mip_solver]") {
  // The first solve leaves out the small value, and ends with the optimum. The
  // second keeps it, and errors of presolve then leave the reduced model a ray
  // that the model does not have. HiGHS returned the status of the second solve
  //
  // The last two rows give 3 x1 + 7 x2 = 0 and x5 = x3 + x4, and the first
  // gives x4 = small_value * x1. So the objective is x0 + x3 if x4 costs -1
  HighsLp small;
  small.num_col_ = 6;
  small.num_row_ = 3;
  small.sense_ = ObjSense::kMaximize;
  small.col_cost_ = {1, 3, 7, 0, -1, 1};
  small.col_lower_.assign(6, -kHighsInf);
  small.col_lower_[0] = 0;
  small.col_upper_ = {3, kHighsInf, 0, 5000, kHighsInf, kHighsInf};
  small.integrality_.assign(6, HighsVarType::kContinuous);
  small.integrality_[0] = HighsVarType::kInteger;
  small.row_lower_ = {0, 0, 0};
  small.row_upper_ = {0, 0, 0};
  small.a_matrix_.format_ = MatrixFormat::kRowwise;
  small.a_matrix_.start_ = {0, 2, 5, 7};
  small.a_matrix_.index_ = {1, 4, 3, 4, 5, 1, 2};
  small.a_matrix_.value_ = {1e-16, -1, 1, 1, -1, -3, -7};

  struct Log {
    HighsInt num_ray_in_doubt = 0;
    double sleep = 0;
  };
  auto log_callback = [](int, const std::string& message,
                         const HighsCallbackOutput*, HighsCallbackInput*,
                         void* data) {
    Log& log = *static_cast<Log*>(data);
    if (message.find("after a solve without small matrix values") !=
        std::string::npos) {
      ++log.num_ray_in_doubt;
    } else if (log.num_ray_in_doubt) {
      // The last solve is running, and so is the clock of the MIP solver
      std::this_thread::sleep_for(std::chrono::duration<double>(log.sleep));
      log.sleep = 0;
    }
  };
  auto solve = [&](const HighsLp& lp, const std::string& presolve,
                   const HighsInt seed, const HighsModelStatus status,
                   const double objective, const double time_limit = kHighsInf,
                   const bool presolve_errs = true) {
    INFO("presolve " << presolve << " seed " << seed);
    Log log;
    if (time_limit < kHighsInf) log.sleep = time_limit;
    Highs h;
    // The logging callback is only called when output_flag is true
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("time_limit", time_limit);
    h.setCallback(log_callback, &log);
    h.startCallback(kCallbackLogging);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(h.getModelStatus() == status);
    // Without presolve the second solve has checked the ray already
    REQUIRE(log.num_ray_in_doubt ==
            (presolve_errs && presolve == kHighsOnString ? 1 : 0));
    REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
    if (status != HighsModelStatus::kUnbounded)
      REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <
              1e-6);
    h.resetThreadScheduler(true);
  };

  // Presolve of the second solve claimed the ray
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    for (HighsInt seed = 0; seed < 10; ++seed)
      solve(small, presolve, seed, HighsModelStatus::kOptimal, 5003);

  // The time limit holds for all solves together. If it ends the last one, then
  // the ray is not claimed, and the solution of the first solve is returned
  solve(small, kHighsOnString, 0, HighsModelStatus::kTimeLimit, 5003, 2);

  // The value can also give the model a ray that the first solve does not see:
  // the objective is x0 + x3 + 1e-10 x1 here. Then the last solve confirms it
  HighsLp unbounded = small;
  unbounded.a_matrix_.value_[0] = 1e-10;
  unbounded.col_cost_[4] = 0;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    solve(unbounded, presolve, 0, HighsModelStatus::kUnbounded, 0);

  // The search of the second solve claimed the ray, on a reduced model without
  // integer columns. Presolve had dropped coefficients of columns without a
  // bound. It keeps them now, and the second solve ends with the optimum
  HighsLp search;
  search.num_col_ = 9;
  search.num_row_ = 7;
  search.col_cost_ = {0, 0, 2, -3, 0, -2, -2, -2, 3};
  search.col_lower_ = {-5000, 0, -5000,      -kHighsInf, -kHighsInf,
                       -5000, 0, -kHighsInf, 0};
  search.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf,
                       kHighsInf, 1,         kHighsInf, kHighsInf};
  search.integrality_.assign(9, HighsVarType::kContinuous);
  search.integrality_[6] = HighsVarType::kInteger;
  search.row_lower_ = {1.13,
                       176.55,
                       -7.959999999999766,
                       -33.56,
                       -3.6999999999999984,
                       56.53000000000005,
                       -12.44};
  search.row_upper_ = search.row_lower_;
  search.a_matrix_.format_ = MatrixFormat::kRowwise;
  search.a_matrix_.start_ = {0, 2, 6, 9, 12, 15, 19, 21};
  search.a_matrix_.index_ = {3, 8, 3, 4, 7, 8, 1, 2, 4, 2, 3,
                             7, 0, 4, 5, 0, 1, 4, 7, 5, 8};
  search.a_matrix_.value_ = {1,  -1,      6,  3,       4,  -3, 1,
                             -1, 3.9e-14, 1,  -1,      -1, -1, 2.8e-16,
                             1,  1,       -1, 8.3e-15, 1,  -1, 1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    for (HighsInt seed = 0; seed < 10; ++seed)
      solve(search, presolve, seed, HighsModelStatus::kOptimal, -95.13,
            kHighsInf, false);
}

TEST_CASE("mip-lp-with-bound-beyond-infinite", "[highs_test_mip_solver]") {
  // The equations and x3 >= 0 ask for x1 >= 1.4e13 and x2 >= 1.1e24, so
  // propagation gives x2 a lower bound beyond infinite_bound. The LP solver
  // refuses such an LP, and the MIP solver went on with an empty one. With more
  // than one thread it then read rows that this LP doesn't have
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_.assign(4, 0);
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {0, kHighsInf, kHighsInf, 1};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[3] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -1, -kHighsInf};
  lp.row_upper_ = {0, -1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {4, -5e-11, -4e-21, -7e-14, 1, -2e-13, -9e-12, 1};
  for (const HighsInt threads : {1, 2, 8}) {
    Highs::resetGlobalScheduler(true);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", threads);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    // x3 = 0 is feasible
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("mip-ray-beside-dropped-value", "[highs_test_mip_solver]") {
  // The LP solver drops the value of -1e-23. Its ray then lacks the small move
  // of x1 that keeps to the first row, and HiGHS returned unknown
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, -7, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf};
  lp.col_upper_ = {1, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {45, 0};
  lp.row_upper_ = {45, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 3, 2, 3};
  lp.a_matrix_.value_ = {3, -1e-23, -1, 5};
  auto solve = [&](const std::string& presolve, const HighsInt seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    const HighsModelStatus status = h.getModelStatus();
    h.resetThreadScheduler(true);
    return status;
  };
  auto isUnbounded = [](const HighsModelStatus status) {
    return status == HighsModelStatus::kUnbounded ||
           status == HighsModelStatus::kUnboundedOrInfeasible;
  };
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    for (HighsInt seed = 0; seed < 5; ++seed)
      REQUIRE(isUnbounded(solve(presolve, seed)));

  // With this bound x3 is at most 2.55e25. The ray misses the row by as little
  lp.col_upper_[1] = 100;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString})
    for (HighsInt seed = 0; seed < 5; ++seed)
      REQUIRE(!isUnbounded(solve(presolve, seed)));

  // The LP solver drops no value of this model, but presolve makes values of
  // -2e-16 and -8e-13
  lp = HighsLp();
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {4, -3.2e-05, 0, -0.082, 9.7e-06, -7, 0, 7};
  lp.col_lower_ = {-2,         -kHighsInf, 0,          -kHighsInf,
                   -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1,         kHighsInf, 1,         kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.row_lower_ = {-3.0000000000295, -kHighsInf,   -24,
                   2699940,          -8.003563973, 359960};
  lp.row_upper_ = {-3.0000000000295, -3240000.999999162, -24,
                   2699940,          -8.003563973,       359960};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 8, 10, 13, 15};
  lp.a_matrix_.index_ = {1, 4, 5, 0, 2, 6, 4, 7, 6, 7, 0, 3, 6, 1, 6};
  lp.a_matrix_.value_ = {-0.3,    0.3,      -1.1e-09, 8,  -9,
                         1.1e-09, 4,        -0.4,     6,  1.1e-09,
                         -8,      -1.1e-09, 1.1e-09,  -8, 0.8};
  for (HighsInt seed = 0; seed < 5; ++seed)
    REQUIRE(isUnbounded(solve(kHighsOnString, seed)));
}

TEST_CASE("mip-root-cuts-that-move-nothing", "[highs_test_mip_solver]") {
  // One step of a double at 2.8e16 is 4, so every cut round at the root leaves
  // the LP solution where it was. The progress of such a round was NaN. No
  // round counted as a stall then, and the root only ended at the time limit.
  // The model is what a restart left of a larger one. After a restart the root
  // has no other limit on its rounds, so the factor takes that limit away
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 1, 1, 0, 0};
  lp.col_lower_ = {0, 0, -463, -1, -15, 27999999999999948.0};
  lp.col_upper_ = {1, 1, -407, 0, -12, 3e16};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-2.8e16, -28000000000000064.0, -kHighsInf};
  lp.row_upper_ = {-2.8e16, -28000000000000064.0, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 9};
  lp.a_matrix_.index_ = {2, 4, 5, 0, 1, 4, 5, 1, 3};
  lp.a_matrix_.value_ = {0.125, 1, -1, -1, 1, 9, -1, -5, -5};
  for (HighsInt seed = 0; seed < 3; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_root_sepa_rounds_factor", 1e6);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("time_limit", 30.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(h.getModelStatus() != HighsModelStatus::kTimeLimit);
    h.resetThreadScheduler(true);
  }
}

// Models that fall into independent parts, built one part after another
struct ModelOfParts {
  HighsLp lp;
  std::mt19937 rng{1};

  ModelOfParts() {
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_.assign(1, 0);
  }
  int draw(int from, int to) { return from + int(rng() % (to - from)); }
  void addRow(const double lower, const double upper) {
    lp.row_lower_.push_back(lower);
    lp.row_upper_.push_back(upper);
    lp.num_row_ = lp.a_matrix_.num_row_ = HighsInt(lp.row_lower_.size());
  }
  // Adds an integer column with these values in the last rows
  void addCol(const double cost, const double upper,
              const std::vector<double>& values) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(HighsVarType::kInteger);
    for (size_t k = 0; k != values.size(); ++k) {
      lp.a_matrix_.index_.push_back(lp.num_row_ - HighsInt(values.size() - k));
      lp.a_matrix_.value_.push_back(values[k]);
    }
    lp.a_matrix_.start_.push_back(HighsInt(lp.a_matrix_.index_.size()));
    lp.num_col_ = lp.a_matrix_.num_col_ = HighsInt(lp.col_cost_.size());
  }
  // Adds a cover: binary columns with these costs, and weights that have to sum
  // to the side at least. Returns the least cost, from a table over all sums
  double addCover(const std::vector<int>& weight,
                  const std::vector<double>& cost, const int side) {
    addRow(side, kHighsInf);
    std::vector<double> least(side + 1, kHighsInf);
    least[0] = 0;
    for (size_t j = 0; j != weight.size(); ++j) {
      addCol(cost[j], 1, {double(weight[j])});
      for (int sum = side; sum >= 0; --sum) {
        double& to = least[std::min(side, sum + weight[j])];
        to = std::min(to, least[sum] + cost[j]);
      }
    }
    return least[side];
  }
  double addCover(const int num_cols) {
    std::vector<int> weight;
    std::vector<double> cost;
    int sum = 0;
    for (int j = 0; j != num_cols; ++j) {
      weight.push_back(draw(100, 1000));
      cost.push_back(20 * weight.back() + draw(0, 2000));
      sum += weight.back();
    }
    return addCover(weight, cost, sum / 2);
  }
  // The status and objective. Requires that each part is solved alone or none
  std::pair<HighsModelStatus, double> solve(const bool solve_parts,
                                            const double rel_gap) const {
    Highs h;
    std::string log;
    h.setOptionValue("log_to_console", dev_run);
    h.setCallback([&](int, const std::string& message,
                      const HighsCallbackOutput*, HighsCallbackInput*,
                      void*) { log += message; });
    h.startCallback(kCallbackLogging);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("mip_solve_parts", solve_parts);
    h.setOptionValue("mip_rel_gap", rel_gap);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE((log.find("independent parts") != std::string::npos) ==
            solve_parts);
    REQUIRE(log.find("Solving the MIP again") == std::string::npos);
    return {h.getModelStatus(), h.getInfo().objective_function_value};
  }
};

TEST_CASE("MIP-independent-parts", "[highs_test_mip_solver]") {
  // Covers and a pack at a profit of about the same size, so the objective of
  // the model is small beside those of its parts
  ModelOfParts model;
  double expected = 0;
  for (const int num_cols : {70, 80}) expected += model.addCover(num_cols);
  // The pack is the cover of what it leaves out
  const HighsInt pack_from = model.lp.num_col_;
  double sum = 0;
  double sum_cost = 0;
  const double left_out = model.addCover(120);
  for (HighsInt col = pack_from; col != model.lp.num_col_; ++col) {
    double& cost = model.lp.col_cost_[col];
    sum += model.lp.a_matrix_.value_[col];
    sum_cost += cost;
    cost = -cost;
  }
  expected += left_out - sum_cost;
  model.lp.row_upper_.back() = sum - model.lp.row_lower_.back();
  model.lp.row_lower_.back() = -kHighsInf;

  auto test = [&](const HighsModelStatus status) {
    for (const bool solve_parts : {true, false})
      for (const double rel_gap : {0.0, 1e-4}) {
        const auto result = model.solve(solve_parts, rel_gap);
        REQUIRE(result.first == status);
        if (status == HighsModelStatus::kOptimal)
          REQUIRE(std::fabs(result.second - expected) <=
                  std::max(1e-6, rel_gap * std::fabs(expected)));
      }
  };
  test(HighsModelStatus::kOptimal);

  // A callback sees the counts of the model as a whole. Once each part has had
  // a turn it shows a solution and a bound of the model, and an interrupt
  // leaves both. The interrupt can't wait for a number of nodes, since how many
  // a solve takes depends on the number of threads
  for (const bool interrupt : {false, true}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    int64_t num_nodes = 0;
    h.setCallback([&](int, const std::string&,
                      const HighsCallbackOutput* output,
                      HighsCallbackInput* input, void*) {
      REQUIRE(output->mip_node_count >= num_nodes);
      num_nodes = output->mip_node_count;
      input->user_interrupt = interrupt &&
                              output->mip_primal_bound < kHighsInf &&
                              output->mip_dual_bound > -kHighsInf;
    });
    h.startCallback(kCallbackMipInterrupt);
    h.setOptionValue("mip_rel_gap", 0);
    REQUIRE(h.passModel(model.lp) == HighsStatus::kOk);
    REQUIRE(h.run() == (interrupt ? HighsStatus::kWarning : HighsStatus::kOk));
    REQUIRE(h.getModelStatus() == (interrupt ? HighsModelStatus::kInterrupt
                                             : HighsModelStatus::kOptimal));
    const HighsInfo& info = h.getInfo();
    REQUIRE(info.mip_node_count >= num_nodes);
    REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(info.objective_function_value >= expected - 1e-6);
    REQUIRE(info.mip_dual_bound <= expected + 1e-6);
    REQUIRE(info.mip_dual_bound > -kHighsInf);
  }

  // One part without a solution leaves none for the model: the last one has no
  // point at a sum near the middle
  std::vector<int> weight;
  for (int j = 0; j != 12; ++j) weight.push_back(model.draw(100, 1000));
  std::vector<bool> sum_exists(12000, false);
  for (int point = 0; point != 1 << 12; ++point) {
    int point_sum = 0;
    for (int j = 0; j != 12; ++j)
      if (point >> j & 1) point_sum += weight[j];
    sum_exists[point_sum] = true;
  }
  int missing_sum = 3000;
  while (sum_exists[missing_sum]) ++missing_sum;
  model.addRow(missing_sum, missing_sum);
  for (const int value : weight) model.addCol(value % 7, 1, {double(value)});
  test(HighsModelStatus::kInfeasible);
}

TEST_CASE("MIP-independent-parts-tolerances", "[highs_test_mip_solver]") {
  auto objective = [](const ModelOfParts& model) {
    const auto result = model.solve(true, 0);
    REQUIRE(result.first == HighsModelStatus::kOptimal);
    return result.second;
  };

  // 1820000.000001 x = 2 y + 0.000001 z only has the point 1, 910000, 1 beside
  // zero. Presolve leaves a rounding error in the small coefficient of the
  // reduced model, and the solver of a part has to know that
  ModelOfParts fragile;
  double expected = 0;
  for (HighsInt part = 0; part != 2; ++part) {
    fragile.addRow(0, 0);
    fragile.addCol(-3, 1, {1820000.000001});
    fragile.addCol(-1, 910000, {-2});
    fragile.addCol(-2, 1, {-0.000001});
    expected += -910005 + fragile.addCover(100);
  }
  REQUIRE(std::fabs(objective(fragile) - expected) < 1e-6);

  // Covers whose points of least weight cost the same but for a few 1e-7. The
  // search may miss the best one by 1e-6 in the model, not in each part
  ModelOfParts alike;
  expected = 0;
  for (HighsInt part = 0; part != 30; ++part) {
    std::vector<int> weight;
    std::vector<double> cost;
    for (HighsInt j = 0; j != 10; ++j) {
      weight.push_back(alike.draw(3, 9));
      cost.push_back(weight.back() + 1e-7 * alike.draw(0, 10));
    }
    expected += alike.addCover(weight, cost, 27);
  }
  for (HighsInt part = 0; part != 4; ++part) expected += alike.addCover(400);
  REQUIRE(std::fabs(objective(alike) - expected) <= 1.1e-6);
}

TEST_CASE("MIP-independent-parts-again", "[highs_test_mip_solver]") {
  // The first solve leaves out the small matrix value of the column without a
  // bound, and takes few nodes since it solves each part alone. The second solve
  // gets a number of nodes that depends on that, so it has to do the same
  ModelOfParts model;
  double expected = 0;
  for (const int num_cols : {70, 80, 90}) expected += model.addCover(num_cols);
  model.addCol(1, kHighsInf, {1e-10});
  Highs h;
  std::string log;
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("mip_small_tree", false);
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) { log += message; });
  h.startCallback(kCallbackLogging);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(model.lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - expected) < 1e-6);
  size_t num_solves_by_parts = 0;
  for (size_t at = log.find("independent parts"); at != std::string::npos;
       at = log.find("independent parts", at + 1))
    ++num_solves_by_parts;
  REQUIRE(num_solves_by_parts == 2);
  REQUIRE(log.find("without presolve") == std::string::npos);
}

TEST_CASE("mip-merged-columns-of-huge-range", "[highs_test_mip_solver]") {
  // y is between -5000 and 0, so by the last row the integer column w is
  // between -6.8e16 and -1.4e14, and the row before it fixes x at -5.9e-15 w.
  // The solve with the small values merges an integer and a continuous column.
  // To split the value again, every integer from the lower bound was tried, and
  // adding one to -6.8e16 changes nothing: HiGHS never ended and didn't read
  // the time limit
  //
  // The columns are w, x, a, y, p, q, b
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 1, 0, 0, -1, 0, 0};
  lp.col_lower_ = {-kHighsInf, 0,          -kHighsInf, -5000,
                   -5000,      -kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 0, kHighsInf, 0, 0};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  for (HighsInt col : {0, 5}) lp.integrality_[col] = HighsVarType::kInteger;
  lp.row_lower_ = {0, 0, 0, 0, -10.520000000001406};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 9, 11};
  lp.a_matrix_.index_ = {4, 6, 1, 2, 4, 2, 5, 0, 1, 0, 3};
  lp.a_matrix_.value_ = {-1, 1, -1, -1, 1, 1, -7e-14, 5.9e-15, 1, 7.4e-14, -1};

  // An earlier case can have left its threads running
  Highs::resetThreadScheduler(true);
  for (const HighsInt threads : {1, 4}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", threads);
    h.setOptionValue("time_limit", 60.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // 10.520000000001406 * 5.9 / 74
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 0.8387567565) <
            1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-refused-solution-beside-free-binaries",
          "[highs_test_mip_solver]") {
  // With y = 65537, w = 65536 and z = 1 the second and third row miss each other
  // by 1.8e-4, and other integers miss by more, so the model is infeasible. Beside
  // sides of 4e12 that is within the rounding errors, so presolve can't tell,
  // and the search without presolve gets that point from the LP and refuses it.
  // It went on to split the binary columns of the last row, which have no part
  // in it, and never ended
  //
  // The columns are y, x, w, z, v, t and the binary ones
  const HighsInt num_binary = 40;
  HighsLp lp;
  lp.num_col_ = 6 + num_binary;
  lp.num_row_ = 6;
  lp.col_cost_ = {-2, 0, -1, -1, 0, 0};
  lp.col_lower_ = {65536, 0, 65534, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1099511627776, 65536, 1, kHighsInf, 8};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  for (HighsInt col : {1, 4, 5})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {
      0, 4477504027633, 68320240.00018310546875, -kHighsInf, 0, -kHighsInf};
  lp.row_upper_ = {0, 4477504027633, kHighsInf, 65538, 0, 50};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 9, 11, 11 + num_binary};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 3, 1, 2, 0, 4, 4, 5};
  lp.a_matrix_.value_ = {-21216.287322998046875,
                         1,
                         3220.178863525390625,
                         7,
                         1,
                         3220.178863525390625,
                         -68320240,
                         1,
                         3,
                         1,
                         -0.125};
  for (HighsInt i = 0; i != num_binary; ++i) {
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(1);
    lp.a_matrix_.index_.push_back(6 + i);
    lp.a_matrix_.value_.push_back(2 + i % 3);
  }

  // Splitting columns with a cost raises the bound, but that has no end either
  for (const double cost : {0.0, 1.0}) {
    lp.col_cost_.resize(6);
    lp.col_cost_.resize(lp.num_col_, cost);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_max_nodes", 1000);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("mip-solution-far-from-refused-one", "[highs_test_mip_solver]") {
  // The two coefficients of a row are not quite 2 to -1, so where x and y are
  // near -7e11 and -1.4e12, the best objective is -8.99937. With y >= 0 it is
  // -9. The LP can't tell, and gives a point of the first kind. The search
  // tried the integers next to y one by one, and never got to the other kind
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/mip-solution-far-from-refused-one.mps";
  FILE* file = fopen(filename.c_str(), "w");
  REQUIRE(file);
  fputs(
      "NAME m\nROWS\n N obj\n L r0\n E r1\nCOLUMNS\n"
      " x r0 8.020532706530\n"
      " x r1 835.9637954668\n"
      " M 'MARKER' 'INTORG'\n"
      " y r0 -4.0102663532650005\n"
      " y r1 -417.98189773339996\n"
      " M 'MARKER' 'INTEND'\n"
      " p obj -2\n"
      " p r0 2\n"
      " N 'MARKER' 'INTORG'\n"
      " q obj -1\n"
      " q r1 0.96\n"
      " N 'MARKER' 'INTEND'\n"
      "RHS\n"
      " RHS r0 -66.184435959969817\n"
      " RHS r1 -7520.8228311052146\n"
      "BOUNDS\n"
      " LO BND x -716797600394.0\n"
      " UP BND x 716797600394.0\n"
      " LO BND y -1433595200742\n"
      " UP BND y 1433595200742\n"
      " UP BND p 3\n"
      " LO BND q 0\n"
      " UP BND q 3\n"
      "ENDATA\n",
      file);
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_max_nodes", 1000);
  const HighsStatus read_status = h.readModel(filename);
  std::remove(filename.c_str());
  REQUIRE(read_status != HighsStatus::kError);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 9) < 1e-6);
  REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 9) < 1e-6);
}

TEST_CASE("mip-limit-in-solve-without-small-terms", "[highs_test_mip_solver]") {
  // A cover, and a binary column w of cost 1e6 with w + 1e-10 z >= 1. The
  // integer column z has no upper bound, so z = 1e10 allows w = 0. The first
  // solve leaves 1e-10 out. If a limit ends it, then its bound has the cost of
  // w, but it is no bound of the model
  for (const bool maximize : {false, true}) {
    for (const bool solve_parts : {false, true}) {
      ModelOfParts model;
      const double expected = model.addCover(90);
      model.addRow(1, kHighsInf);
      model.addCol(1e6, 1, {1});
      model.addCol(0, kHighsInf, {1e-10});
      const int sense = maximize ? -1 : 1;
      if (maximize) {
        model.lp.sense_ = ObjSense::kMaximize;
        for (double& cost : model.lp.col_cost_) cost = -cost;
      }
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_solve_parts", solve_parts);
      h.setOptionValue("mip_rel_gap", 0);
      REQUIRE(h.passModel(model.lp) == HighsStatus::kOk);
      h.setOptionValue("mip_max_nodes", 1);
      REQUIRE(h.run() == HighsStatus::kWarning);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
      REQUIRE(sense * h.getInfo().mip_dual_bound <= expected + 1e-6);
      REQUIRE(h.getInfo().mip_gap == kHighsInf);
      REQUIRE(h.clearSolver() == HighsStatus::kOk);
      h.setOptionValue("mip_max_nodes", kHighsIInf);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(sense * h.getInfo().objective_function_value -
                        expected) < 1e-6);
      REQUIRE(std::fabs(sense * h.getInfo().mip_dual_bound - expected) < 1e-6);
      h.resetThreadScheduler(true);
    }
  }
}

// Places in an order that times keep: y_ij = 1 puts place i before place j
// through t_j - t_i >= 1 - n (1 - y_ij). Each vehicle has its own y and t
struct OrderedPlaces {
  HighsLp lp;
  HighsInt n;
  HighsInt vehicles;

  OrderedPlaces(HighsInt n_, HighsInt vehicles_, ObjSense sense)
      : n(n_), vehicles(vehicles_) {
    const HighsInt size = n * n * vehicles;
    lp.sense_ = sense;
    lp.num_col_ = 2 * size;
    lp.num_row_ = 0;
    lp.col_cost_.assign(lp.num_col_, 0);
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.col_upper_.assign(lp.num_col_, 0);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0};
    for (HighsInt k = 0; k < vehicles; ++k)
      for (HighsInt i = 0; i < n; ++i) {
        lp.col_upper_[time(k, i)] = n - 1;
        lp.integrality_[time(k, i)] = HighsVarType::kContinuous;
        for (HighsInt j = 0; j < n; ++j)
          if (i != j) lp.col_upper_[arc(k, i, j)] = 1;
      }
  }
  HighsInt arc(HighsInt k, HighsInt i, HighsInt j) const {
    return (k * n + i) * n + j;
  }
  HighsInt time(HighsInt k, HighsInt i) const {
    return (vehicles + k) * n * n + i;
  }
  void add(const std::vector<std::pair<HighsInt, double>>& entries,
           double lower, double upper) {
    for (const auto& entry : entries) {
      lp.a_matrix_.index_.push_back(entry.first);
      lp.a_matrix_.value_.push_back(entry.second);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    lp.row_lower_.push_back(lower);
    lp.row_upper_.push_back(upper);
    ++lp.num_row_;
  }
  // Orders the places from `first` on
  void order(HighsInt first) {
    for (HighsInt k = 0; k < vehicles; ++k)
      for (HighsInt i = first; i < n; ++i)
        for (HighsInt j = first; j < n; ++j)
          if (i != j)
            add({{time(k, j), 1}, {time(k, i), -1}, {arc(k, i, j), -double(n)}},
                1 - n, kHighsInf);
  }
  void solve(Highs& h, HighsInt max_nodes) const {
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_small_tree", false);
    h.setOptionValue("mip_max_nodes", max_nodes);
    h.setOptionValue("mip_rel_gap", 0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
  }
};

TEST_CASE("mip-subtour-cuts", "[highs_test_mip_solver]") {
  // Four groups of three places, 100 apart. The first place is the depot. A
  // tour goes from one group to another at least four times, but without the
  // subtour rows the LP serves each group by a round of its own, at a cost of 1
  // for each arc
  const HighsInt n = 12;
  for (const HighsInt vehicles : {1, 2}) {
    OrderedPlaces model(n, vehicles, ObjSense::kMinimize);
    for (HighsInt k = 0; k < vehicles; ++k) {
      for (HighsInt i = 0; i < n; ++i)
        for (HighsInt j = 0; j < n; ++j)
          if (i != j)
            model.lp.col_cost_[model.arc(k, i, j)] = i / 3 == j / 3 ? 1 : 100;
      for (HighsInt i = 0; i < n; ++i) {
        // what comes in goes out
        std::vector<std::pair<HighsInt, double>> entries;
        for (HighsInt j = 0; j < n; ++j)
          if (i != j) {
            entries.emplace_back(model.arc(k, i, j), -1);
            entries.emplace_back(model.arc(k, j, i), 1);
          }
        model.add(entries, 0, 0);
      }
    }
    for (HighsInt i = 1; i < n; ++i) {
      std::vector<std::pair<HighsInt, double>> entries;
      for (HighsInt k = 0; k < vehicles; ++k)
        for (HighsInt j = 0; j < n; ++j)
          if (i != j) entries.emplace_back(model.arc(k, j, i), 1);
      model.add(entries, 1, 1);
    }
    model.order(1);
    Highs h;
    model.solve(h, 1);
    REQUIRE(h.getInfo().mip_dual_bound >= 400);
    h.resetThreadScheduler(true);
  }

  // At most one arc enters each of the places 0 to 2 and at most one leaves
  // each of the places 3 to 5. With 0 to 2 first, all nine arcs from there to 3
  // to 5 can be chosen, and two inside each half. No set of all six places may
  // be held to five arcs, although each arc is in a row that allows one arc
  // between two places. Without heuristics, since a row that is wrong does no
  // harm once the optimum is known
  OrderedPlaces model(6, 1, ObjSense::kMaximize);
  for (HighsInt i = 0; i < 6; ++i) {
    std::vector<std::pair<HighsInt, double>> entries;
    for (HighsInt j = 0; j < 6; ++j) {
      if (i == j) continue;
      model.lp.col_cost_[model.arc(0, i, j)] = 1;
      entries.emplace_back(i < 3 ? model.arc(0, j, i) : model.arc(0, i, j), 1);
    }
    model.add(entries, -kHighsInf, 1);
    for (HighsInt j = 0; j < i; ++j)
      model.add({{model.arc(0, i, j), 1}, {model.arc(0, j, i), 1}}, -kHighsInf,
                1);
  }
  model.order(0);
  Highs h;
  h.setOptionValue("mip_heuristic_effort", 0.0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  model.solve(h, kHighsIInf);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 13) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-cut-with-coefficient-rounded-up", "[highs_test_mip_solver]") {
  // x + (1 - 2^-47) y = -4 - 19 / 2^11 holds exactly at y = 19 * 2^36 and
  // x = -y - 4. In a cut of this row the coefficient of a complemented column
  // is just below -1. It was rounded up to -1, which is worth more than one
  // unit over a range of 2^43. Then the cut excluded that solution, and HiGHS
  // called the model infeasible
  const double range = std::ldexp(1.0, 42);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-range, -range};
  lp.col_upper_ = {range, range};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-4 - 19 / 2048.0};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1 - std::ldexp(1.0, -47)};

  for (const std::string presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_max_nodes", 200);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    // The search needs not find the solution within these nodes
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("dual-bound-of-dropped-solution-with-offset",
          "[highs_test_mip_solver]") {
  // The presolve of a restart leaves an objective offset of about 9.4e14,
  // where doubles are 0.125 apart. HiGHS subtracted it before it compared a
  // dropped solution with the incumbent. So their difference was lost, HiGHS
  // did not solve the MIP again, and the dual bound was not the objective of
  // the optimal solution
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {6, 0, -1, 0, -1, 5, -4};
  lp.col_lower_ = {-94, 0, 0, 0, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 19, kHighsInf, kHighsInf, 10, 0, 6};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  std::fill_n(lp.integrality_.begin(), 2, HighsVarType::kInteger);
  lp.row_lower_ = {255, -76.7600000001254, -kHighsInf, -76.76};
  lp.row_upper_ = {255, -76.7600000001254, 258, -76.76};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 10, 13};
  lp.a_matrix_.index_ = {0, 2, 5, 6, 1, 2, 3, 4, 0, 1, 1, 3, 4};
  lp.a_matrix_.value_ = {6,    -1,      5,  -9,    -8.46, -6.6e-12, -9.08,
                         1.33, 1.7e-12, -1, -8.46, -9.08, 1.33};

  for (const HighsInt seed : {0, 1}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = h.getInfo().objective_function_value;
    const double optimum = 285.0;
    REQUIRE(std::fabs(objective - optimum) < 1e-5 * std::fabs(optimum));
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - objective) <
            1e-6 * std::fabs(optimum));
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("dual-bound-with-rounded-upper-bound", "[highs_test_mip_solver]") {
  // The presolve of a restart leaves an objective offset of about 6.6e16,
  // where doubles are 8 apart. The upper bound was better than the objective
  // of the solution only because it was rounded. The dual bound was rounded as
  // well and seemed to meet it, so HiGHS did not solve the MIP again
  HighsLp lp;
  lp.num_col_ = 10;
  lp.num_row_ = 8;
  lp.col_cost_ = {6, -27, 3, 31, 0, 4, -12, 1, 4, -5};
  lp.col_lower_ = {-68,   0,          -kHighsInf, -5000, 0,
                   -5000, -kHighsInf, 0,          -5000, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, 0,         kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf, 0,         5000};
  lp.integrality_.assign(10, HighsVarType::kContinuous);
  std::fill_n(lp.integrality_.begin(), 2, HighsVarType::kInteger);
  lp.row_lower_ = {2.64, 1.51999999998912, 8.66, -26.02, 13.2, 0, -82, 0};
  lp.row_upper_ = {2.64, 1.51999999998912, 8.66, -26.02, 13.2, 0,
                   -81,  kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 13, 16, 21, 23, 25};
  lp.a_matrix_.index_ = {3, 6, 9, 0, 3, 4, 2, 4, 7, 5, 7, 8, 9,
                         5, 6, 8, 0, 1, 2, 3, 6, 1, 8, 1, 4};
  lp.a_matrix_.value_ = {1,  1,  -1, 3.4e-13, -1, 1,  5.9e-13, -1, 1,
                         1,  -1, 1,  1,       -1, -1, -1,      -2, 9,
                         -1, -9, 7,  2e-12,   1,  1,  -1};

  for (const HighsInt seed : {0, 1, 5}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = h.getInfo().objective_function_value;
    const double optimum = -29.42;
    REQUIRE(std::fabs(objective - optimum) < 1e-5 * std::fabs(optimum));
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - objective) <
            1e-6 * std::fabs(optimum));
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("closed-gap-opened-by-offset", "[highs_test_mip_solver]") {
  // The search ends at a bound that is 1e-6 below the incumbent, which counts
  // as a closed gap. The offset rounded the bound, so that the gap was larger
  // by 1.4e-16, and the result was unknown
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.offset_ = -5;
  lp.col_cost_ = {-2, 2, 0, -1};
  lp.col_lower_ = {-kHighsInf, 3, 0, 0};
  lp.col_upper_ = {0, 3, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-0.875, -0.625, 1};
  lp.row_upper_ = {kHighsInf, kHighsInf, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 2, 0, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double optimum = 0.25;
  const double objective = h.getInfo().objective_function_value;
  REQUIRE(std::fabs(objective - optimum) < 1.1e-6);
  REQUIRE(h.getInfo().mip_dual_bound <= objective);
  REQUIRE(h.getInfo().mip_dual_bound >= objective - 1.1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("node-limit-ends-walk-of-strong-branching",
          "[highs_test_mip_solver]") {
  // Strong branching closes one side of an integer column after the other at
  // one node, and the ranges are 3e9 and more. These steps were not counted as
  // nodes, so only the time limit ended them
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1, -2};
  lp.col_lower_ = {-21806450174.0, -1744516022.0, 0, 0};
  lp.col_upper_ = {21806450174.0, 1744516022.0, 10, 10};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-529.8504526024, 4508.915343018};
  lp.row_upper_ = {-529.8504526024, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7};
  lp.a_matrix_.index_ = {0, 1, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-71.3573642,    891.9670524996, -3, 642.528367,
                         -8031.604587497, -3,             0.96};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_max_nodes", 2000);
  h.setOptionValue("time_limit", 20.0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_node_count <= 2001);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-model-changed-after-reading", "[highs_test_mip_solver]") {
  // min -54 b,  0.1 x = side b,  x <= x_upper  with x integer and b binary, so
  // b = 1 needs x = x_upper. The numbers of a file count as it writes them, and
  // those of a model that is passed or was changed as their doubles.
  // The reader notes what it has rounded, and an edit that puts the same double
  // back left that note as it was
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto check = [&](const std::string& side, const double x_upper,
                   const double of_file, const double of_doubles) {
    const std::string upper = std::to_string(static_cast<int64_t>(x_upper));
    const std::vector<HighsInt> rows = {0, 1};
    const std::vector<double> ones = {1, 1};
    const std::vector<double> col = {0.1, 1};
    const std::vector<double> row = {0.1, -strtod(side.c_str(), nullptr)};
    const std::vector<std::function<void(Highs&)>> edits = {
        [&](Highs& h) {
          h.deleteCols(0, 0);
          h.addCol(0, 0, x_upper, 2, rows.data(), col.data());
          h.changeColIntegrality(1, HighsVarType::kInteger);
        },
        [&](Highs& h) {
          h.deleteRows(0, 1);
          h.addRow(0, 0, 2, rows.data(), row.data());
          h.addRow(-kHighsInf, x_upper + 1, 2, rows.data(), ones.data());
        },
        [&](Highs& h) { h.deleteRows(1, 1); },
        [&](Highs& h) { h.addRow(0, 1, 1, &rows[1], ones.data()); },
        [&](Highs& h) {
          h.addCol(1, 0, 1, 0, nullptr, nullptr);
          REQUIRE(!h.getLp().has_rounded_numbers_);
          h.changeColIntegrality(2, HighsVarType::kInteger);
        },
        [&](Highs& h) { h.changeCoeff(0, 0, 0.1); },
        [&](Highs& h) { h.changeColBounds(0, 0, x_upper); },
        [&](Highs& h) { h.changeRowBounds(1, -kHighsInf, x_upper + 2); },
        [&](Highs& h) { h.changeColCost(1, -54); },
        [&](Highs& h) { h.changeColIntegrality(1, HighsVarType::kInteger); },
        [&](Highs& h) { h.changeObjectiveOffset(0); },
        [&](Highs& h) { h.scaleRow(0, 2); },
        [&](Highs& h) {
          const HighsLp lp = h.getLp();
          h.passModel(lp);
        }};
    for (const std::string& presolve : {kHighsOnString, kHighsOffString})
      for (size_t i = 0; i <= edits.size(); ++i) {
        FILE* file = fopen(filename.c_str(), "w");
        fprintf(file,
                "NAME m\nROWS\n N obj\n E r0\n L r1\nCOLUMNS\n"
                " M 'MARKER' 'INTORG'\n x r0 0.1\n x r1 1\n b obj -54\n"
                " b r0 -%s\n b r1 1\n M 'MARKER' 'INTEND'\nRHS\n"
                " RHS r1 %.0f\nBOUNDS\n UP BND x %s\n UP BND b 1\nENDATA\n",
                side.c_str(), x_upper + 1, upper.c_str());
        fclose(file);
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", presolve);
        REQUIRE(h.readModel(filename) == HighsStatus::kOk);
        std::remove(filename.c_str());
        // Last comes the model of the file, without an edit
        if (i != edits.size()) edits[i](h);
        INFO("edit " << i << ", presolve " << presolve << ", side " << side);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        const double optimum = i == edits.size() ? of_file : of_doubles;
        REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
                1e-6);
        h.resetThreadScheduler(true);
      }
  };
  // The side is 2^43 times the double 0.1, and the decimals miss it by 4.9e-5
  check("879609302220.800048828125", 8796093022208, 0, -54);
  // The decimals meet the row, and the doubles miss it by 3.9e-4
  check("3518437209082.8", 35184372090828, -54, 0);
}

TEST_CASE("mip-ray-of-file", "[highs_test_mip_solver]") {
  // A number of a file isn't always a double, and the ray of an unbounded MIP
  // can exist for the numbers of the file alone. HiGHS solved the doubles, and
  // ended "Optimal" with an objective of zero
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".";
  auto check = [&](const std::string& extension, const std::string& text,
                   const HighsModelStatus status) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      FILE* file = fopen((filename + extension).c_str(), "w");
      fprintf(file, "%s", text.c_str());
      fclose(file);
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", presolve);
      REQUIRE(h.readModel(filename + extension) == HighsStatus::kOk);
      std::remove((filename + extension).c_str());
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == status);
      if (status == HighsModelStatus::kOptimal)
        REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);
      h.resetThreadScheduler(true);
    }
  };

  // min 64 x - 168 y,  (88 + e) x = 231 y,  x free,  y >= 0,  x and y integer
  // The objective is -168 e x / 231. With a negative e it gets better for a
  // negative x only, and y ends that. So does another row
  auto two = [](const std::string& number) {
    return "min\n 64 x - 168 y\nst\n c: - " + number +
           " x + 231 y = 0\nbounds\n x free\ngeneral\n x y\nend\n";
  };
  auto two_mps = [](const std::string& number) {
    return "NAME m\nROWS\n N obj\n E c\nCOLUMNS\n M 'MARKER' 'INTORG'\n x obj "
           "64\n x c -" +
           number +
           "\n y obj -168\n y c 231\n M 'MARKER' 'INTEND'\nBOUNDS\n FR BND "
           "x\n PL BND y\nENDATA\n";
  };
  const std::string above = "88.0000000000000000000004";
  const std::string below = "87.9999999999999999999996";
  check("lp", two(above), HighsModelStatus::kUnbounded);
  check("mps", two_mps(above), HighsModelStatus::kUnbounded);
  check("lp", two(below), HighsModelStatus::kOptimal);
  check("mps", two_mps(below), HighsModelStatus::kOptimal);
  check("lp",
        "min\n 64 x - 168 y\nst\n c: - " + above +
            " x + 231 y = 0\n d: x + y <= 100000\nbounds\n x free\ngeneral\n "
            "x y\nend\n",
        HighsModelStatus::kOptimal);

  // y = 3 x and (21 + e) z = 7 y, so z - x is -e x / 21
  check("lp",
        "min\n z - x\nst\n c: 0.3 x - 0.1 y = 0\n"
        " d: 7 y - 21.0000000000000000000002 z = 0\n"
        "bounds\n x free\n y free\n z free\ngeneral\n x y z\nend\n",
        HighsModelStatus::kUnbounded);

  // The terms cancel in the file, though not in its doubles
  check("lp",
        "min\n 7 x - 4 y\nst\n c: 0.021 x - 0.012 y = 0\n"
        "bounds\n x free\ngeneral\n x y\nend\n",
        HighsModelStatus::kOptimal);

  // The first two solves of the LP don't tell that x0 gets slack for x1
  check("lp",
        "max\n - 0.9 x0 + 2.7 x1\nst\n"
        " c: 6 x0 - 17.99999999999999999999995 x1 >= 0\n"
        "general\n x0 x1\nend\n",
        HighsModelStatus::kUnbounded);

  // Doubles have a ray without x0, and the numbers of the file need it too
  check("lp",
        "min\n - 8 x0 + 7 x1 + 8 x2 - 63 x3\nst\n"
        " a: 0.5 x0 + 0.1 x1 + 0.8999999999999999999993 x2 - 6.4 x3 <= 7\n"
        " b: - 0.3 x0 - 0.1 x1 + 0.3 x2 - 2 x3 >= 0\n"
        " c: 0.3 x0 + 0.1 x1 + 0.1 x2 - 0.8 x3 = 0\n"
        "bounds\n x0 free\ngeneral\n x1\nend\n",
        HighsModelStatus::kUnbounded);

  // The LP solution misses the first row by 4e-24, so it has to be refined too
  check("lp",
        "min\n 0.2 x0 + 0.4 x1 + 0.4 x2\nst\n"
        " a: 0.001 x0 - 0.006 x1 + 0.001 x2 + 0.004 x3 >= 0\n"
        " b: 0.006 x0 - 0.006 x1 - 0.000999999999999999998 x2 + 0.009 x3 = 0\n"
        " c: 0.003 x0 + 0.01000000000000000000004 x1 - 0.001 x2 - 0.002 x3 "
        "= 0\n"
        " d: 0.008 x0 + 0.032 x1 - 0.008 x2 - 0.008 x3 <= 0\n"
        "bounds\n x0 free\n x2 free\n x3 free\ngeneral\n x1 x3\nend\n",
        HighsModelStatus::kUnbounded);
}

TEST_CASE("mip-refused-solution-is-no-primal-bound",
          "[highs_test_mip_solver]") {
  // 684.756076 x - 2020.4589907217 y + 2.7 z = -2.7000030675, all integer
  // (0, 0, -1) misses the row by 3.1e-6, so the search doesn't count it. The
  // node limit comes before another solution, and the report had a gap of zero
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-2.7000030675};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {684.756076, -2020.4589907217, 2.7};
  for (const ObjSense sense : {ObjSense::kMinimize, ObjSense::kMaximize}) {
    lp.sense_ = sense;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_max_nodes", 100);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
    REQUIRE(h.getInfo().mip_gap == kHighsInf);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-far-solution-of-file", "[highs_test_mip_solver]") {
  // f = -208332602524, g = -83333041012 and b = 0 meet every row exactly. The
  // rows of the doubles miss that point by up to 0.013, and no point meets them.
  // A proof that charged the reading errors at the size of the LP solution,
  // which is much smaller, closed the half of the range that has this one, and
  // the result was "Infeasible". Without bounds of f and g the errors have no
  // limit, so there the proof needs the numbers of the file
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  const std::string rows =
      "NAME m\nROWS\n N obj\n E r0\n E r1\n L r2\n E r3\nCOLUMNS\n"
      " f r0 315.0350042919\n f r1 -41.03572274625\n"
      " f r2 -666.1506967088\n f r3 34.75325020053\n"
      " M 'MARKER' 'INTORG'\n"
      " g r0 -787.58751072975002\n g r1 102.58930686562503\n"
      " g r2 1665.3767417719991\n g r3 -86.883125501324993\n"
      " b obj 1\n b r0 1\n b r1 2\n b r2 0.96\n"
      " M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 1890.21169241222024\n RHS r1 -246.21683646873036\n"
      " RHS r2 -3996.8291805158892\n RHS r3 208.518917871892916\nBOUNDS\n"
      " UP BND b 3\n";
  const std::string box =
      " LO BND f -416665205058\n UP BND f 416665205058\n"
      " LO BND g -166666082034\n UP BND g 166666082034\n";
  const std::string free = " FR BND f\n FR BND g\n";
  for (const std::string& bounds : {box, free}) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s%sENDATA\n", rows.c_str(), bounds.c_str());
    fclose(file);
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", presolve);
      REQUIRE(h.readModel(filename) == HighsStatus::kOk);
      REQUIRE(h.run() != HighsStatus::kError);
      REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
      h.resetThreadScheduler(true);
    }
  }
  std::remove(filename.c_str());
}

TEST_CASE("mip-far-solution-beyond-range", "[highs_test_mip_solver]") {
  // The moves of the rows leave out a column that has no range. So its errors
  // have to count in a proof even if the node bounds it. In the first model the
  // point f0 = 82152384000 and f1 = 164304767998 is exact, and the dual bound
  // was above its objective. The second one has f0 = 6987842238085 and
  // f1 = -2329280746030, and a ray closed the node that has it
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  const std::string bounded =
      "NAME m\nROWS\n N obj\n E r0\n E r1\n L r2\nCOLUMNS\n"
      " MK 'MARKER' 'INTORG'\n f0 obj 0\n f0 r0 709986923.758\n"
      " f0 r1 -466332.567860\n f0 r2 -653564220.749\n MK 'MARKER' 'INTEND'\n"
      " MK 'MARKER' 'INTORG'\n f1 obj 1\n f1 r0 -354993461.8790000\n"
      " f1 r1 233166.2839299991\n f1 r2 326782110.3744997\n"
      " MK 'MARKER' 'INTEND'\nRHS\n RHS r0 709986923.7580000\n"
      " RHS r1 -466480.4421511982\n RHS r2 -653613511.1793994\nBOUNDS\n"
      " FR BND f0\n FR BND f1\nENDATA\n";
  const std::string unbounded =
      "NAME m\nROWS\n N obj\n G r0\n L r1\n E r2\nCOLUMNS\n"
      " MK 'MARKER' 'INTORG'\n f0 obj 0\n f0 r0 767.9554364874\n"
      " f0 r1 -0.7570789696333\n f0 r2 -85.13901363422\n"
      " MK 'MARKER' 'INTEND'\n MK 'MARKER' 'INTORG'\n f1 obj 0\n"
      " f1 r0 2303.8663094621996\n f1 r1 -2.2712369088998999\n"
      " f1 r2 -255.41704090265996\n MK 'MARKER' 'INTEND'\n b0 obj 1\n"
      " b0 r0 1\n b0 r1 2\n b0 r2 2\n b1 obj 1\n b1 r1 2\n b1 r2 0.96\nRHS\n"
      " RHS r0 -3838.8454701385880\n RHS r1 3.7851619200918970\n"
      " RHS r2 425.60189694125880\nBOUNDS\n FR BND f0\n FR BND f1\n"
      " LO BND b0 0\n UP BND b0 10\n LO BND b1 0\n UP BND b1 3\nENDATA\n";
  const std::vector<std::pair<std::string, double>> models = {
      {bounded, 164304767998.0}, {unbounded, 0.0}};
  for (const auto& model : models) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", model.first.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_max_nodes", 2000);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    REQUIRE(h.getInfo().mip_dual_bound <= model.second * (1 + 1e-9) + 1e-6);
    h.resetThreadScheduler(true);
  }
  std::remove(filename.c_str());
}

TEST_CASE("mip-sparsify-ratio-that-is-rounded", "[highs_test_mip_solver]") {
  // All numbers are exact, and the columns without a bound that a row step
  // cancels are gone in exact arithmetic. Presolve declined the step, since the
  // ratio of the two rows isn't exact as a double. Then the search had no end
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
      "NAME m\nROWS\n N obj\n E r3\n L r5\n L r6\n L r1\n L r4\n L r2\n"
      " L r7\n L r8\n E r0\nCOLUMNS\n MARKER 'MARKER' 'INTORG'\n x4 obj 6.0\n"
      " x4 r2 1.5\n x4 r7 -3.0\n x4 r8 1.0\n MARKER 'MARKER' 'INTEND'\n"
      " MARKER 'MARKER' 'INTORG'\n x3 obj 6.0\n x3 r3 11.5\n x3 r5 -2.0\n"
      " x3 r1 10.5\n x3 r4 3.0\n x3 r2 4.0\n x3 r7 -1.0\n x3 r8 6.0\n"
      " x3 r0 10.5\n MARKER 'MARKER' 'INTEND'\n x5 obj 4.0\n x5 r7 -1.0\n"
      " x6 obj 3.0\n x6 r8 -1.0\n MARKER 'MARKER' 'INTORG'\n x2 obj 21.0\n"
      " x2 r3 23.5\n x2 r5 -4.0\n x2 r6 1.0\n x2 r1 20.5\n x2 r4 6.0\n"
      " x2 r2 8.5\n x2 r7 -2.0\n x2 r8 11.0\n x2 r0 19.0\n"
      " MARKER 'MARKER' 'INTEND'\n MARKER 'MARKER' 'INTORG'\n x1 obj -33.0\n"
      " x1 r3 -3.5\n x1 r5 1.0\n x1 r6 -3.0\n x1 r1 -1.5\n x1 r2 -3.5\n"
      " x1 r7 -1.0\n x1 r0 6.0\n MARKER 'MARKER' 'INTEND'\n"
      " MARKER 'MARKER' 'INTORG'\n x0 obj -2.0\n x0 r3 2.5\n x0 r1 1.5\n"
      " x0 r4 1.0\n x0 r7 -1.0\n x0 r0 3.5\n MARKER 'MARKER' 'INTEND'\nRHS\n"
      " RHS r3 -7.0\n RHS r5 0.0\n RHS r6 -2.0\n RHS r1 4.0\n RHS r4 -1.0\n"
      " RHS r2 0.0\n RHS r7 5.0\n RHS r8 -4.0\n RHS r0 -4.5\nRANGES\n"
      " RNG r5 1.0\n RNG r6 1.0\n RNG r1 4.5\n RNG r4 2.0\n RNG r2 5.5\n"
      "BOUNDS\n LO BND x4 -3\n UP BND x4 -2\n LO BND x3 -1\n PL BND x3\n"
      " LO BND x5 0\n PL BND x5\n LO BND x6 0\n PL BND x6\n MI BND x2\n"
      " UP BND x2 -1\n MI BND x1\n UP BND x1 -3\n LO BND x0 -3\n PL BND x0\n"
      "ENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 17.0) < 1e-6);
  std::remove(filename.c_str());
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-merged-columns-of-file", "[highs_test_mip_solver]") {
  // x0 and x1 are integer and have no bounds. Their coefficients differ only in
  // the sign as doubles, but not in the file. The second solve merged them, and
  // then only their difference counted, which is -1 here. But both are large
  // enough for the rest of a coefficient to matter in r0 and r1:
  // (22166209735, 22166209736, 3, 0, 2) meets the file exactly with 7, and the
  // second solve ended "Infeasible"
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
      "NAME m\nROWS\n N obj\n E r0\n E r1\n E r2\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n x0 obj 0\n x0 r0 8.9999999999999997732\n"
      " x0 r1 -3\n x0 r2 -2\n x1 obj 0\n x1 r0 -9\n"
      " x1 r1 3.0000000000000001104\n x1 r2 2\n x2 obj 7\n x2 r0 -7.5\n"
      " x2 r1 7.3\n x2 r2 -1\n x3 obj -1\n x3 r0 0.7\n x3 r1 7.4\n"
      " x3 r2 -7.2\n x4 obj -7\n x4 r0 4.2\n x4 r1 1.2\n x4 r2 2.5\n"
      " M 'MARKER' 'INTEND'\nRHS\n RHS r0 -23.100005027296367898\n"
      " RHS r1 27.3000024471495548544\n RHS r2 4\nBOUNDS\n FR BND x0\n"
      " FR BND x1\n UP BND x2 3\n UP BND x3 3\n UP BND x4 3\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_max_nodes", 10000);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  if (h.getModelStatus() == HighsModelStatus::kOptimal)
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 7.0) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-ray-of-file-without-point", "[highs_test_mip_solver]") {
  // min 4 x - 6 y,  8.8000000000000007 x = 13.199999999999999 y,
  // 0.2 w - u = side,  -7 <= u <= -4,  x and y >= 0, w free, all integer
  // The doubles have no ray, but the numbers of the file do. With a side of 3.2
  // the file has the point u = w = -4, so it is unbounded. With a digit more it
  // has no point at all, and it ended "Unbounded" too
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".";
  auto check = [&](const std::string& side, const bool unbounded,
                   const bool continuous = false) {
    const std::string mps =
        std::string("NAME m\nROWS\n N obj\n E R0\n E C\nCOLUMNS\n") +
        (continuous ? " z obj 1\n z R0 1\n" : "") +
        " A 'MARKER' 'INTORG'\n"
        " x obj 4\n x R0 8.8000000000000007\n y obj -6\n"
        " y R0 -13.199999999999999\n u C -1\n w C 0.2\n"
        " B 'MARKER' 'INTEND'\nRHS\n RHS C " +
        side +
        "\nBOUNDS\n PL BND x\n PL BND y\n LO BND u -7\n UP BND u -4\n"
        " FR BND w\nENDATA\n";
    const std::string lp =
        std::string("min\n 4 x - 6 y") + (continuous ? " + z" : "") +
        "\nst\n R0: 8.8000000000000007 x "
        "- 13.199999999999999 y" +
        std::string(continuous ? " + z" : "") + " = 0\n C: - u + 0.2 w = " +
        side + "\nbounds\n -7 <= u <= -4\n w free\ngeneral\n x y u w\nend\n";
    for (const std::string extension : {"mps", "lp"}) {
      for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
        FILE* file = fopen((filename + extension).c_str(), "w");
        fprintf(file, "%s", (extension == "mps" ? mps : lp).c_str());
        fclose(file);
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", presolve);
        REQUIRE(h.readModel(filename + extension) == HighsStatus::kOk);
        std::remove((filename + extension).c_str());
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE((h.getModelStatus() == HighsModelStatus::kUnbounded) ==
                unbounded);
        h.resetThreadScheduler(true);
      }
    }
  };
  check("3.2", true);
  check("3.20000000000000000001", false);
  // A continuous column in the row of the ray
  check("3.20000000000000000001", false, true);
}

TEST_CASE("mip-row-of-ray-that-needs-range", "[highs_test_mip_solver]") {
  // min 4 x2,  x0 and x1 >= 0,  0 <= x2 <= 3, all integer
  // (540542980112, 777030533913, 0) meets the file exactly. The rows differ by
  // 5.9 x2 = 0.00104 if the digits of 79.999999999999998656 are lost, so x1
  // cancels and x2 can't be 0. An infeasible LP of a heuristic gave that row to
  // the whole model, and it ended "Infeasible"
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          "NAME m\nROWS\n N obj\n E r0\n E r1\nCOLUMNS\n"
          " M 'MARKER' 'INTORG'\n x0 obj 0\n x0 r0 -115\n x0 r1 -115\n"
          " x1 obj 0\n x1 r0 79.999999999999998656\n x1 r1 80\n x2 obj 4\n"
          " x2 r0 -0.9\n x2 r1 5\n M 'MARKER' 'INTEND'\nRHS\n"
          " RHS r0 159.998955670962420928\n RHS r1 160\nBOUNDS\n PL BND x0\n"
          " PL BND x1\n UP BND x2 3\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-ray-of-file-after-rounded-solution",
          "[highs_test_mip_solver]") {
  // min -0.312 x + 0.144 y,  481 x = 222.000000000000003 y,  x and y >= 0, all
  // integer. (222000000000000003, 481000000000000000) is a ray of the file, and
  // the start solution 0 meets the file, so there is no optimum. (942, 2041) is
  // better than 0 only by a rounding error, and misses the row by 6e-12. Once it
  // had replaced 0, the model ended "Optimal". That takes no search
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s",
            "NAME m\nROWS\n N obj\n E R0\nCOLUMNS\n A 'MARKER' 'INTORG'\n"
            " x obj -0.312\n x R0 -481\n y obj 0.144\n"
            " y R0 222.000000000000003\n B 'MARKER' 'INTEND'\nRHS\n"
            "BOUNDS\n PL BND x\n PL BND y\nENDATA\n");
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("threads", 1);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    HighsSolution start;
    start.col_value = {0, 0};
    REQUIRE(h.setSolution(start) == HighsStatus::kOk);
    bool given = false;
    REQUIRE(h.setCallback([&](int, const std::string&,
                              const HighsCallbackOutput* out,
                              HighsCallbackInput* in, void*) {
      if (out->mip_primal_bound != 0) return;
      given = true;
      in->user_has_solution = true;
      in->user_solution = {942, 2041};
    }) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipUserSolution) == HighsStatus::kOk);
    h.run();
    REQUIRE(given);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-ray-of-file-rounded-point-breaks-bound",
          "[highs_test_mip_solver]") {
  // The file has a ray in x and y, but no point: row d asks for v = 1, which is
  // above the bound by less than the tolerance. The rounded solution has v = 1
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".lp";
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file,
            "min\n 64 x - 168 y\nst\n"
            " c: - 88.0000000000000000000004 x + 231 y = 0\n"
            " d: v + w = 1\nbounds\n x free\n v <= 0.9999999\n w <= 0\n"
            "general\n x y\nend\n");
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    REQUIRE(h.getModelStatus() != HighsModelStatus::kUnbounded);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("mip-ray-of-file-with-rounded-remainders",
          "[highs_test_mip_solver]") {
  // w0 = 8 and y = 609 give a point that meets the file exactly, and ray9 has no
  // bound, so there is no optimum. The remainders of the numbers are rounded as
  // well, and a proof that took them as exact closed the node of this point: it
  // missed by 2.4e-26. The search then ended "Optimal"
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          "NAME m\nROWS\n N obj\n E d2\n E d0\n E l\n E d1\n L r0\n G r2\n"
          " E r1\nCOLUMNS\n x0 obj 1\n x0 d0 1\n x0 r0 -74.751\n"
          " x0 r2 613.04\n x0 r1 4.7762\n x1 d1 -1\n x1 r0 1535\n"
          " x1 r2 -199.65\n x1 r1 -100.41\n M 'MARKER' 'INTORG'\n w0 obj -1\n"
          " w0 d2 14575\n w0 l -1\n w0 d1 278.15\n"
          " w0 r0 -536248.967999999993480741977691650390625\n"
          " w0 r2 29196793.647500000894069671630859375\n"
          " w0 r1 3149438.0885000000707805156707763671875\n"
          " M 'MARKER' 'INTEND'\n M 'MARKER' 'INTORG'\n y obj 1\n y d2 126\n"
          " y d0 93\n y l 1\n y d1 50\n"
          " y r0 -84646.842999999993480741977691650390625\n"
          " y r2 38528307.2199999988079071044921875\n"
          " y r1 32449.4766000000017811544239521026611328125\n"
          " M 'MARKER' 'INTEND'\n x2 d2 2\n x2 r0 -15\n x2 r1 428.33\n"
          " ray9 obj -1\nRHS\n RHS d2 2\n RHS l 601\n"
          " RHS r0 175.256000004022382199764251708984375\n"
          " RHS r2 23656069095.9999992811679840087890625\n"
          " RHS r1 861.7060000016509671695530414581298828125\nBOUNDS\n"
          " LO BND x0 -113274\n UP BND x0 1\n LO BND x1 0\n"
          " UP BND x1 65351.4\n LO BND w0 0\n UP BND w0 100013\n LO BND y 0\n"
          " UP BND y 100609\n LO BND x2 -193332\n UP BND x2 1\n PL BND ray9\n"
          "ENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-sum-with-more-decimals-than-the-file",
          "[highs_test_mip_solver]") {
  // The reader rounds 0.1, 0.3 and 0.7, so the search counts in tenths. But
  // 0.375 is a double and no whole number of tenths. HiGHS refuted the equation
  // with 0.4 instead
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "NAME m\nROWS\n N obj\n E r0\n E r1\n G r2\nCOLUMNS\n"
          " M 'MARKER' 'INTORG'\n"
          " x0 obj 3\n x0 r0 0.375\n x0 r1 2.75\n x0 r2 0.3\n"
          " x1 obj 17\n x1 r0 0.125\n x1 r1 2.25\n x1 r2 0.7\n"
          " x2 obj 11\n x2 r0 0.875\n x2 r1 2.75\n x2 r2 0.3\n"
          " x3 obj 13\n x3 r0 1.375\n x3 r1 0.875\n x3 r2 0.1\n"
          " M 'MARKER' 'INTEND'\nRHS\n"
          " RHS r0 106.5\n RHS r1 294.625\n RHS r2 52.8\nBOUNDS\n"
          " PL BND x0\n PL BND x1\n PL BND x2\n PL BND x3\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  // All solutions: r0 gives x1 and limits x3, and r1 limits x0 and x2. The rows
  // are multiplied by 8, 8 and 10
  HighsInt optimum = kHighsIInf;
  for (HighsInt x0 = 0; x0 <= 107; ++x0)
    for (HighsInt x2 = 0; x2 <= 107; ++x2)
      for (HighsInt x3 = 0; x3 <= 77; ++x3) {
        const HighsInt x1 = 852 - 3 * x0 - 7 * x2 - 11 * x3;
        if (x1 >= 0 && 22 * x0 + 18 * x1 + 22 * x2 + 7 * x3 == 2357 &&
            3 * x0 + 7 * x1 + 3 * x2 + x3 >= 528)
          optimum = std::min(optimum, 3 * x0 + 17 * x1 + 11 * x2 + 13 * x3);
      }
  REQUIRE(optimum == 1794);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == Approx(optimum));
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-infeasible-only-if-file-is", "[highs_test_mip_solver]") {
  // The proofs of the search are about the doubles. If a column has no bound,
  // then a model can have solutions far away that the doubles don't have
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto solve = [&](const std::string& text, const std::string& presolve) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    // The search for a far solution has no end. Its nodes are tiny, and several
    // threads would only wait for each other
    h.setOptionValue("threads", 1);
    h.setOptionValue("mip_max_nodes", 10000);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    const HighsModelStatus status = h.getModelStatus();
    h.resetThreadScheduler(true);
    return status;
  };

  // f0 = -2046858747, f1 = 2046858744 and b0 = 0 meet the first file exactly,
  // and f0 = 663766917, f1 = 2446981434 and b0 = 2 the second
  const std::string solvable[] = {
      "NAME m\nROWS\n N obj\n L r0\n E r1\n L r2\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n"
      " f0 r0 -0.334470941478\n f0 r1 275959.223513\n f0 r2 -89.8468468367\n"
      " f1 r0 -0.3344709414779992\n f1 r1 275959.2235130005\n"
      " f1 r2 -89.84684683669996\n"
      " b0 obj 1\n b0 r0 1\n b0 r2 -3\n"
      " M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 2.0034144619209952\n RHS r1 -827876.6471096280\n"
      " RHS r2 269.54062238444976\nBOUNDS\n"
      " MI BND f0\n UP BND f0 0\n PL BND f1\n UP BND b0 3\nENDATA\n",
      "NAME m\nROWS\n N obj\n E r0\n E r1\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n"
      " f0 obj -1\n f0 r0 217345.915\n f0 r1 162718.666\n"
      " f1 obj -1\n f1 r0 -58957.1403842920\n f1 r1 -44139.02523971110073\n"
      " b0 r1 1\n"
      " M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 -0.0942347280\n RHS r1 -108007255.74101001384682\nBOUNDS\n"
      " PL BND f0\n PL BND f1\n UP BND b0 3\nENDATA\n"};
  for (const std::string& text : solvable)
    for (const std::string& presolve : {kHighsChooseString, kHighsOffString})
      REQUIRE(solve(text, presolve) != HighsModelStatus::kInfeasible);

  // x = 1e19 + 1, w = (x + 1) / 2 and y = (x + 1) / 3 meet this file: the first
  // rows are -1.4 + 3e-20 x = -1.1 there. The search got to a basis whose rows
  // cut that off, see HighsLpRelaxation::computeBasicDegenerateDuals(). Presolve
  // still ends the model as infeasible
  REQUIRE(solve("NAME m\nROWS\n N obj\n G r0G\n L r0L\n E r1\nCOLUMNS\n"
                " M 'MARKER' 'INTORG'\n"
                " x r0G 1.40000000000000000003\n"
                " x r0L 1.40000000000000000003\n x r1 -1\n w r1 2\n"
                " y r0G -4.2\n y r0L -4.2\n v obj 3\n"
                " M 'MARKER' 'INTEND'\nRHS\n RHS r0G -1.1812\n"
                " RHS r0L -0.8312\n RHS r1 1\nBOUNDS\n"
                " PL BND x\n FR BND w\n FR BND y\n UP BND v 1\nENDATA\n",
                kHighsOffString) != HighsModelStatus::kInfeasible);

  // 2.13 c0 + 10.65 c1 is a multiple of 2.13, and no choice of v0 and v1 leaves
  // one between the sides of r0. With a lower side of -2.13 there is a solution
  // at that side: c0 = -7, c1 = 1, c2 = 7, z = 6 and v0 = v1 = 1
  auto multiples = [](const std::string& lower) {
    return "NAME m\nROWS\n N obj\n G r0G\n L r0L\n G r1G\n L r1L\n E r2E\n"
           " L r3L\nCOLUMNS\n M 'MARKER' 'INTORG'\n"
           " c0 obj 3.13\n c0 r0G 2.13\n c0 r0L 2.13\n c0 r2E 1\n"
           " c1 obj 28.65\n c1 r0G 10.65\n c1 r0L 10.65\n c1 r1G 7\n"
           " c1 r1L 7\n c1 r2E -3\n"
           " c2 obj -36\n c2 r1G -12\n c2 r1L -12\n z obj 2\n z r2E 2\n"
           " v0 obj -2\n v0 r0G 0.426\n v0 r0L 0.426\n v0 r3L 6\n"
           " v1 obj 6\n v1 r0G 1.704\n v1 r0L 1.704\n v1 r3L 7\n"
           " v2 obj 5\n v2 r3L 2\n M 'MARKER' 'INTEND'\nRHS\n RHS r0G " +
           lower +
           "\n RHS r0L -0.9585\n RHS r1G -82\n RHS r1L -76.5\n RHS r2E 2\n"
           " RHS r3L 15\nBOUNDS\n FR B c0\n PL B c1\n FR B c2\n FR B z\n"
           " UP B v0 1\n UP B v1 1\n UP B v2 1\nENDATA\n";
  };
  // The two equations leave only zero, but their doubles are multiples of each
  // other
  auto equations = [](const std::string& lower) {
    return "NAME m\nROWS\n N obj\n G r0\n E r1\n E r2\nCOLUMNS\n"
           " M 'MARKER' 'INTORG'\n"
           " x0 obj -1.05\n x0 r0 -2.7\n x0 r1 2.4\n x0 r2 -0.6\n"
           " x1 obj -0.7\n x1 r0 -1.80000000000000000003\n x1 r1 1.6\n"
           " x1 r2 -0.400000000000000000002\n M 'MARKER' 'INTEND'\nRHS\n"
           " RHS r0 " +
           lower + "\nBOUNDS\n FR BND x0\n MI BND x1\n UP BND x1 0\nENDATA\n";
  };
  for (const std::string& presolve : {kHighsChooseString, kHighsOffString}) {
    REQUIRE(solve(multiples("-1.491"), presolve) ==
            HighsModelStatus::kInfeasible);
    REQUIRE(solve(multiples("-2.13"), presolve) !=
            HighsModelStatus::kInfeasible);
    REQUIRE(solve(equations("9"), presolve) == HighsModelStatus::kInfeasible);
    REQUIRE(solve(equations("0"), presolve) != HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("mip-loose-gap-ends-after-root-cuts", "[highs_test_mip_solver]") {
  // The bound after the root cuts proves a solution within 0.1%, and the search
  // for one used to take as long as with gaps of zero
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/gesa2.mps";
  const double optimum = 25779856.3717;
  const double loose_gap = 1e-3;
  const auto iterations = [&](const double gap) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("mip_rel_gap", gap);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const HighsInfo& info = h.getInfo();
    REQUIRE(info.objective_function_value >= optimum * (1 - 1e-6));
    REQUIRE(info.objective_function_value <= optimum * (1 + gap + 1e-6));
    REQUIRE(info.mip_dual_bound <= optimum * (1 + 1e-6));
    REQUIRE(info.mip_gap <= gap + 1e-9);
    const HighsInt count = info.simplex_iteration_count;
    h.resetThreadScheduler(true);
    return count;
  };
  REQUIRE(iterations(loose_gap) < 0.8 * iterations(0.0));
}

TEST_CASE("small-tree-agrees-with-search", "[highs_test_mip_solver]") {
  // A small model is solved in a tree of its own before the root node. The
  // search has to give the same answer without it
  std::mt19937 rng(1);
  auto draw = [&](const int from, const int to) {
    return from + int(rng() % (to - from));
  };
  std::map<HighsModelStatus, int> num_status;
  for (int k = 0; k != 120; ++k) {
    HighsLp lp;
    lp.num_col_ = 12;
    lp.num_row_ = 7;
    lp.sense_ = k % 2 == 0 ? ObjSense::kMinimize : ObjSense::kMaximize;
    lp.offset_ = draw(-100, 100);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_.assign(1, 0);
    // The rows hold near a point, or not at all
    std::vector<double> activity(lp.num_row_, 0.0);
    for (HighsInt col = 0; col != lp.num_col_; ++col) {
      const bool integer = col < 8;
      const double lower = draw(0, 4) == 0 ? -kHighsInf : draw(-3, 1);
      const double upper = draw(0, 4) == 0 ? kHighsInf : draw(1, 6);
      const double value = integer ? draw(0, 2) : draw(0, 100) / 100.0;
      lp.col_lower_.push_back(lower);
      lp.col_upper_.push_back(upper);
      lp.integrality_.push_back(integer ? HighsVarType::kInteger
                                        : HighsVarType::kContinuous);
      lp.col_cost_.push_back(draw(0, 3) == 0 ? 0 : draw(-40, 40) / 4.0);
      for (HighsInt row = 0; row != lp.num_row_; ++row) {
        if (draw(0, 2) == 0) continue;
        const double entry = draw(1, 30) * (draw(0, 3) == 0 ? -0.5 : 1.0);
        lp.a_matrix_.index_.push_back(row);
        lp.a_matrix_.value_.push_back(entry);
        activity[row] += entry * value;
      }
      lp.a_matrix_.start_.push_back(HighsInt(lp.a_matrix_.index_.size()));
    }
    for (HighsInt row = 0; row != lp.num_row_; ++row) {
      const double side = activity[row] + (k % 5 == 0 ? 0.25 : 0.0);
      const bool equation = row == 0 || k % 5 == 0;
      lp.row_lower_.push_back(equation ? side : side - draw(0, 30));
      lp.row_upper_.push_back(equation       ? side
                              : row % 2 == 0 ? kHighsInf
                                             : side + draw(0, 10));
    }

    HighsModelStatus status[2];
    double objective[2];
    for (const bool small_tree : {false, true}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("mip_small_tree", small_tree);
      h.setOptionValue("presolve", k % 3 == 0 ? "off" : "choose");
      h.setOptionValue("mip_rel_gap", 0.0);
      h.setOptionValue("mip_abs_gap", 0.0);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() != HighsStatus::kError);
      status[small_tree] = h.getModelStatus();
      objective[small_tree] = h.getInfo().objective_function_value;
      if (status[small_tree] != HighsModelStatus::kOptimal) continue;
      REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
      REQUIRE(std::fabs(h.getInfo().mip_dual_bound - objective[small_tree]) <
              1e-5);
    }
    REQUIRE(status[true] == status[false]);
    ++num_status[status[true]];
    if (status[true] == HighsModelStatus::kOptimal)
      REQUIRE(std::fabs(objective[true] - objective[false]) < 1e-5);
  }
  if (dev_run)
    for (const auto& status : num_status)
      printf("%d models with status %d\n", status.second, int(status.first));
  REQUIRE(num_status[HighsModelStatus::kOptimal] > 20);
  REQUIRE(num_status[HighsModelStatus::kInfeasible] > 5);
}

TEST_CASE("mip-bound-at-limit-with-rounded-coefficients",
          "[highs_test_mip_solver]") {
  // The only solution of the file has f0 = 4502952072 and f1 = 900590414, and
  // needs the last digits of the coefficients. The doubles of the file don't
  // have it, so a search that stopped at the limit claimed a bound of -9
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          "NAME m\nROWS\n N obj\n E r0\n E r1\n E r2\nCOLUMNS\n"
          " MK 'MARKER' 'INTORG'\n f0 obj 0\n f0 r0 -77.1327861767\n"
          " f0 r1 -2.53993394305\n f0 r2 51.2936698544\n MK 'MARKER' 'INTEND'\n"
          " MK 'MARKER' 'INTORG'\n f1 obj 0\n f1 r0 385.6639308835003\n"
          " f1 r1 12.69966971525004\n f1 r2 -256.4683492720002\n"
          " MK 'MARKER' 'INTEND'\n MK 'MARKER' 'INTORG'\n b0 obj 1\n"
          " b0 r1 0.96\n b0 r2 1\n MK 'MARKER' 'INTEND'\n"
          " MK 'MARKER' 'INTORG'\n b1 obj -1\n b1 r0 0.96\n b1 r1 2\n"
          " b1 r2 0.96\n MK 'MARKER' 'INTEND'\nRHS\n"
          " RHS r0 -144.6653021762758\n RHS r1 14.92016813751656\n"
          " RHS r2 112.1871595907172\nBOUNDS\n FR BND f0\n FR BND f1\n"
          " LO BND b0 0\n UP BND b0 10\n LO BND b1 0\n UP BND b1 10\nENDATA\n");
  fclose(file);
  for (const HighsInt limit : {1, 2, 100}) {
    for (const std::string& presolve : {kHighsChooseString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", presolve);
      h.setOptionValue("mip_max_nodes", limit);
      REQUIRE(h.readModel(filename) == HighsStatus::kOk);
      REQUIRE(h.run() != HighsStatus::kError);
      REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
      // The bounds of the columns alone prove -10
      REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 10.0) < 1e-6);
      h.resetThreadScheduler(true);
    }
  }
  std::remove(filename.c_str());
}

TEST_CASE("mip-substitution-error-times-cost", "[highs_test_mip_solver]") {
  // The restart leaves an equation whose side is the difference of two sides
  // near 39158, so its rounding error is 4e-11. Presolve replaced a column of
  // cost 7e7 by it, which was off by 2e-11 then. The model ended at -234.2184
  HighsLp lp;
  lp.num_col_ = 10;
  lp.num_row_ = 9;
  lp.offset_ = 5;
  lp.col_cost_ = {-2, 0, 1, 0, 0, 0, 0, 0, 0, 4};
  lp.col_lower_ = {-kHighsInf, -5000,      -44,        0,          -kHighsInf,
                   -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -50};
  lp.col_upper_ = {kHighsInf, 0, 0, 5000, kHighsInf, 0, 5000, kHighsInf, 0, 0};
  lp.integrality_.assign(10, HighsVarType::kContinuous);
  lp.integrality_[5] = HighsVarType::kInteger;
  lp.row_lower_ = {-39.45, 7.96,  22.20999999986, -kHighsInf,       358,
                   -35.54, 37.86, -2.38999999955, 9.350000000004268};
  lp.row_upper_ = {-39.45, 7.96,           22.20999999986,
                   789,    kHighsInf,      -35.54,
                   37.86,  -2.38999999955, 9.350000000004268};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7, 9, 11, 13, 15, 18, 21};
  lp.a_matrix_.index_ = {1, 8, 7, 8, 3, 4, 9, 0, 5, 3, 5,
                         0, 6, 1, 6, 0, 3, 9, 2, 4, 7};
  lp.a_matrix_.value_ = {-1, 1, -1, -1, -1, 1, 2.8e-12, 2,        -8, -6, -5,
                         -1, 1, 1,  -1, 1,  1, -9e-12,  -9.7e-14, -1, 1};
  checkOptimumOfPresolve(lp, -234.22);
}

TEST_CASE("mip-substitution-with-large-side", "[highs_test_mip_solver]") {
  // The last row gives x3 its value. The error bound of the side times the cost
  // of x3 is 5e-6, but its rounding is far smaller. Without that substitution
  // x4 has no lower bound, and nothing proves that row 1 is infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, -6, 0, -8, -6};
  lp.col_lower_ = {0, 0, -kHighsInf, 0, -kHighsInf};
  lp.col_upper_ = {1, 1, kHighsInf, kHighsInf, 5260000};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {0, 15, -kHighsInf, -15.006720954, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {0, 15, 38533469.59999411, -15.006720954,
                   0, 286398409.999995784};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 8, 11, 12, 15};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 0, 1, 3, 4, 1, 2, 4, 1, 1, 3, 4};
  lp.a_matrix_.value_ = {-7.0000000000045, 7,  -3,       83e-24, 9,
                         -6,               -95e-15, 8.6, 0.3,    -3,
                         -15e-10,          -1, -6.99999999999933,
                         4.799999999999932, -2.5};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-root-bound-just-above-limit", "[highs_test_mip_solver]") {
  // The objective is a multiple of the step. The bound of the root LP is one
  // rounding error above such a multiple and the tolerance, so it excludes that
  // multiple, and the search ends. But the model ended as "Unknown". With a step
  // of 0.5 the rounding is exact, so there the bound must only not be too high
  struct Case {
    double step;
    double shift;  // of the second integer column, for a negative objective
    double row1;
    double row2;
  };
  for (const Case& c :
       {Case{3, 0, 17.000008, 9.000008}, Case{1.5, 0, 17.000008, 9.000008},
        Case{0.5, 0, 17.000016, 9.000016},
        Case{2.5, 6, -36.99999199999999, -44.99999199999999}}) {
    for (const int sense : {1, -1}) {
      HighsLp lp;
      lp.num_col_ = 4;
      lp.num_row_ = 4;
      lp.sense_ = sense == 1 ? ObjSense::kMinimize : ObjSense::kMaximize;
      lp.col_cost_ = {0, 0, sense * 3 * c.step, sense * c.step};
      lp.col_lower_ = {0, 0, 0, -c.shift};
      lp.col_upper_ = {9, 9, 1, 3 - c.shift};
      lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                         HighsVarType::kInteger, HighsVarType::kInteger};
      lp.row_lower_ = {-kHighsInf, c.row1, c.row2, -kHighsInf};
      lp.row_upper_ = {9 - c.shift, kHighsInf, kHighsInf, 0};
      lp.a_matrix_.format_ = MatrixFormat::kColwise;
      lp.a_matrix_.start_ = {0, 2, 4, 7, 10};
      lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 0, 1, 2};
      lp.a_matrix_.value_ = {1, 1, 1, 1, 2, 6, 7, 1, 9, 9};
      const double optimum = c.step * (2 - c.shift);
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", kHighsOffString);
      h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
      // The small tree solves this model before the root
      h.setOptionValue("mip_small_tree", false);
      h.setOptionValue("mip_rel_gap", 0.0);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      // With the largest gap the search can end at a worse solution
      for (const double steps : {0.0, 0.7, 2.4}) {
        const double gap = steps * c.step;
        h.setOptionValue("mip_abs_gap", gap);
        REQUIRE(h.clearSolver() == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        const double objective = sense * h.getInfo().objective_function_value;
        const double bound = sense * h.getInfo().mip_dual_bound;
        REQUIRE(objective >= optimum - 1e-5);
        REQUIRE(bound <= optimum + 1e-5);
        REQUIRE(objective - bound <= gap + 1e-5);
      }
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("mip-report-has-returned-status", "[highs_test_mip_solver]") {
  // Presolve calls the MIP infeasible, and the solve without presolve finds a
  // solution within the tolerances and the ray of the last column. HiGHS
  // returned "Primal infeasible or unbounded", but had reported "Unbounded"
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, -1, -5, -1};
  lp.col_lower_ = {65536, 0, 65536, 0, 0};
  lp.col_upper_ = {65539, 1099511627776, 65536, 4, kHighsInf};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {0, -257797609.99993896484375, 129128190.000091552734375};
  lp.row_upper_ = {0, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 4, 6, 7, 7};
  lp.a_matrix_.index_ = {0, 0, 1, 2, 1, 2, 2};
  lp.a_matrix_.value_ = {-16852.611419677734375,
                         1,
                         -5108.137359619140625,
                         2554.0686798095703125,
                         86085461,
                         -43042727,
                         9};
  Highs h;
  // The logging callback is only called when output_flag is true
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("threads", 1);
  std::vector<std::string> reported;
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) {
    const std::string status = "  Status            ";
    if (message.compare(0, status.size(), status) == 0)
      reported.push_back(message.substr(status.size()));
  });
  REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(reported.size() == 2);
  REQUIRE(reported[0] == "Infeasible\n");
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
  REQUIRE(reported[1] == h.modelStatusToString(h.getModelStatus()) + "\n");
  h.resetThreadScheduler(true);
}
