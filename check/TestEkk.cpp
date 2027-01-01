#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "lp_data/HConst.h"
#include "parallel/HighsParallel.h"
#include "simplex/HApp.h"
#include "simplex/HEkk.h"
#include "simplex/HEkkDualRow.h"

const bool dev_run = false;

void ekk_solve(Highs& highs, std::string presolve,
               const HighsModelStatus require_model_status,
               const double require_optimal_objective = 0) {
  SpecialLps special_lps;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();

  REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
          HighsStatus::kOk);

  REQUIRE(highs.setOptionValue("presolve", presolve) == HighsStatus::kOk);

  REQUIRE(highs.setBasis() == HighsStatus::kOk);

  REQUIRE(highs.run() == HighsStatus::kOk);

  REQUIRE(highs.getModelStatus() == require_model_status);

  if (require_model_status == HighsModelStatus::kOptimal) {
    REQUIRE(special_lps.objectiveOk(info.objective_function_value,
                                    require_optimal_objective, dev_run));
  }

  REQUIRE(highs.resetOptions() == HighsStatus::kOk);
  highs.setOptionValue("output_flag", dev_run);

  highs.resetThreadScheduler(true);
}

void ekk_distillation(Highs& highs) {
  SpecialLps special_lps;
  special_lps.reportLpName("distillation", dev_run);
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationLp(lp, require_model_status, optimal_objective);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  ekk_solve(highs, "on", require_model_status, optimal_objective);
}

void ekk_blending(Highs& highs) {
  SpecialLps special_lps;
  special_lps.reportLpName("blending", dev_run);
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.blendingLp(lp, require_model_status, optimal_objective);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  ekk_solve(highs, "on", require_model_status, optimal_objective);
}

void ekk_scipLpi3(Highs& highs) {
  SpecialLps special_lps;
  special_lps.reportLpName("scipLpi3", dev_run);
  HighsLp lp;
  HighsModelStatus require_model_status;
  special_lps.scipLpi3Lp(lp, require_model_status);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  ekk_solve(highs, "off", require_model_status);
}

TEST_CASE("Ekk", "[highs_test_ekk]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  const bool from_file = true;
  if (from_file) {
    std::string model_file =
        std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
    // "/check/instances/adlittle.mps";
    REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);

    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    if (dev_run)
      highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    REQUIRE(highs.run() == HighsStatus::kOk);
  } else {
    //    ekk_distillation(highs);
    ekk_blending(highs);
    //    ekk_scipLpi3(highs);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("EkkPrimal-all", "[highs_test_ekk]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  ekk_distillation(highs);
  ekk_blending(highs);
}

TEST_CASE("Ekk-infeasibility-proof-presolve-errors", "[highs_test_ekk]") {
  // 3x - 9y = 0 and 7x - 21y = 1e-6 contradict each other, and x and y have no
  // bounds. The multiplier 7/3 is rounded, so the proof has to be refined. But
  // there is no proof if presolve can have rounded the last coefficient, since
  // the rows may meet at a large y then. Nor is there one if presolve has not
  // recorded all that it rounded
  highs::parallel::initialize_scheduler(1);
  for (HighsInt k = 0; k < 3; k++) {
    const double last_error = k == 1 ? 1e-8 : 0.0;
    const bool complete = k != 2;
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0};
    lp.col_lower_ = {-kHighsInf, -kHighsInf};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {0, 1e-6};
    lp.row_upper_ = {0, 1e-6};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 0, 1};
    lp.a_matrix_.value_ = {3, 7, -9, -21};
    lp.setMatrixDimensions();

    HighsPresolveErrors errors;
    errors.row_side = {0, 0};
    errors.col_lower = {0, 0};
    errors.col_upper = {0, 0};
    errors.matrix = {0, 0, 0, last_error};
    errors.complete = complete;

    HighsBasis basis;
    HighsSolution solution;
    HighsInfo info;
    HEkk ekk;
    HighsCallback callback(nullptr);
    HighsOptions options;
    options.output_flag = dev_run;
    HighsTimer timer;
    ekk.lp_errors_ = &errors;
    HighsLpSolverObject solver_object(lp, basis, solution, info, ekk, callback,
                                      options, timer);
    HighsProfiling profiling;
    profiling.initialize(timer, true, true);
    solver_object.setProfiling(&profiling);
    solveLpSimplex(solver_object);
    REQUIRE((solver_object.model_status_ == HighsModelStatus::kInfeasible) ==
            (last_error == 0.0 && complete));
  }
}

TEST_CASE("Ekk-excessive-primal-value", "[highs_test_ekk]") {
  std::string log;
  Highs highs;
  REQUIRE(highs.setOptionValue("log_to_console", dev_run) == HighsStatus::kOk);
  REQUIRE(highs.setOptionValue("log_dev_level", kHighsLogDevLevelInfo) ==
          HighsStatus::kOk);
  REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
  REQUIRE(highs.setCallback(
              [&log](int callback_type, const std::string& message,
                     const HighsCallbackOutput*, HighsCallbackInput*, void*) {
                if (callback_type == kCallbackLogging) log += message;
              }) == HighsStatus::kOk);
  REQUIRE(highs.startCallback(kCallbackLogging) == HighsStatus::kOk);

  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {0, 0, -1e16};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2};
  lp.a_matrix_.value_ = {1e-6, -1e6, -2, -1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Dual simplex fails, and primal simplex then proves that the LP is
  // infeasible: given the last row, the first one needs a negative value of
  // the first column, and the second a positive one
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(log.find("Excessive primal value") != std::string::npos);

  highs.resetThreadScheduler(true);
}

TEST_CASE("ekk-scaling-changed-between-solves", "[highs_test_ekk]") {
  // A change of simplex_scale_strategy writes new scaling factors into the
  // same LP between solves of one Highs object. Nothing that HEkk keeps
  // from one solve to the next may survive that: built with
  // HIGHS_CHECK_SOLVE_REUSE, a kept row-wise matrix that differs from a
  // fresh one aborts the run
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  Highs fresh;
  fresh.setOptionValue("output_flag", dev_run);
  fresh.setOptionValue("presolve", "off");
  REQUIRE(fresh.readModel(filename) == HighsStatus::kOk);
  fresh.setOptionValue("simplex_scale_strategy",
                       kSimplexScaleStrategyMaxValue);
  REQUIRE(fresh.run() == HighsStatus::kOk);
  const double objective = fresh.getInfo().objective_function_value;

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", "off");
  REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
  highs.setOptionValue("simplex_scale_strategy",
                       kSimplexScaleStrategyEquilibration);
  REQUIRE(highs.run() == HighsStatus::kOk);
  // Solved again unchanged, so the row-wise matrix is as built
  REQUIRE(highs.run() == HighsStatus::kOk);
  highs.setOptionValue("simplex_scale_strategy",
                       kSimplexScaleStrategyMaxValue);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value - objective) <=
          1e-8 * std::max(1.0, std::fabs(objective)));

  highs.resetThreadScheduler(true);
}

TEST_CASE("Ekk-large-alpha-empty-group", "[highs_test_ekk]") {
  // The dual ratio test can end with a group without candidates. The choice of
  // the pivot read the entry before the first candidate there, and has to go
  // on to the group before
  HEkk ekk;
  HEkkDualRow row(ekk);
  const std::vector<std::pair<HighsInt, double>> candidates = {{4, 2.0},
                                                               {7, 3.0}};
  const std::vector<HighsInt> group_start = {0, 2, 2};
  HighsInt break_index = -1;
  HighsInt break_group = -1;
  row.chooseFinalLargeAlpha(break_index, break_group, 2, candidates,
                            group_start);
  REQUIRE(break_index == 1);
  REQUIRE(break_group == 0);
}
