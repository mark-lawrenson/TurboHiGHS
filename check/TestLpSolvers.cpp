#include <chrono>
#include <fstream>
#include <stdexcept>
#include <thread>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "lp_data/HighsSolution.h"

const bool dev_run = false;

void testDualObjective(const std::string model) {
  HighsStatus return_status;

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  highs.readModel(model_file);
  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);
  double dual_objective;
  return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-with-lp-solver", "[highs_lp_solver]") {
  // When solving the relaxation of a MIP. Exposed #1406
  HighsStatus status;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/small_mip.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);
  highs.setOptionValue("solver", kIpmString);
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-upper-bound", "[highs_lp_solver]") {
  std::string filename;
  HighsStatus status;
  HighsModelStatus model_status;
  bool bool_status;
  const double min_objective_function_value = -11.6389290663705;
  const double max_objective_function_value = 111.650960689315;
  const double smaller_min_objective_bound = -110.0;
  const double larger_min_objective_bound = -45.876;
  const double use_max_objective_bound = 150.0;
  double save_objective_bound;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();

  //  status = highs.setOptionValue("log_dev_level",
  //  kHighsLogDevLevelVerbose);
  //  highs.setOptionValue("log_dev_level", 3);
  //  highs.setOptionValue("highs_analysis_level", 4);

  double error;
  filename = std::string(HIGHS_DIR) + "/check/instances/e226.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);

  auto testHeader = [&](const std::string& text,
                        const double* objective_bound = nullptr) {
    std::string line =
        objective_bound
            ? highsFormatToString("%s %11.4g", text.c_str(), *objective_bound)
            : text;
    if (dev_run) highsPrintStringAsHeading(line);
  };

  // Solve vanilla
  testHeader("Solving vanilla LP");
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  error = fabs((info.objective_function_value - min_objective_function_value) /
               min_objective_function_value);
  if (dev_run) printf("\nOptimal objective value error = %g\n", error);
  REQUIRE(error < 1e-14);

  // Set dual objective value upper bound after saving the default value
  status = highs.getOptionValue("objective_bound", save_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setOptionValue("objective_bound", larger_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP with presolve, and larger dual objective value upper bound "
      "of ",
      &larger_min_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  // Switch off presolve
  status = highs.setOptionValue("presolve", "off");
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  // This larger dual objective value upper bound is satisfied during phase 2
  testHeader(
      "Solving LP without presolve, and larger dual objective value upper "
      "bound of ",
      &larger_min_objective_bound);
  status = highs.clearSolver();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve again
  // This smaller dual objective value upper bound is satisfied at the start of
  // phase 2
  testHeader(
      "Solving LP without presolve, and smaller dual objective value upper "
      "bound of ",
      &smaller_min_objective_bound);
  status = highs.setOptionValue("objective_bound", smaller_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve as maximization and ensure that the dual objective value upper bound
  // is used
  bool_status =
      highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk;
  REQUIRE(bool_status);

  status = highs.setOptionValue("objective_bound", use_max_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP as maximization without presolve, and dual objective value "
      "upper bound of ",
      &use_max_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  highs.resetThreadScheduler(true);
}

TEST_CASE("blending-lp-ipm", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-8, -10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.setOptionValue("solver", kIpmString);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.run();
  HighsInfo info = highs.getInfo();
  if (dev_run) {
    printf("Num primal infeasibilities = %d\n",
           int(info.num_primal_infeasibilities));
    printf("Max primal infeasibility   = %g\n", info.max_primal_infeasibility);
    printf("Sum primal infeasibilities = %g\n",
           info.sum_primal_infeasibilities);
    printf("Num   dual infeasibilities = %d\n",
           int(info.num_dual_infeasibilities));
    printf("Max   dual infeasibility   = %g\n", info.max_dual_infeasibility);
    printf("Sum   dual infeasibilities = %g\n", info.sum_dual_infeasibilities);
  }
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-max", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 10;
  lp.col_cost_ = {8, 10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.run();
  double dual_objective;
  HighsStatus return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective", "[highs_lp_solver]") {
  testDualObjective("avgas");
  testDualObjective("adlittle");
  testDualObjective("etamacro");
  testDualObjective("stair");
}

void testStandardForm(const HighsLp& lp) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt sense = HighsInt(lp.sense_);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  //  highs.writeSolution("", kSolutionStylePretty);
  double required_objective_function_value =
      highs.getInfo().objective_function_value;

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);

  std::vector<double> cost(num_col);
  std::vector<double> rhs(num_row);
  std::vector<HighsInt> start(num_col + 1);
  std::vector<HighsInt> index(num_nz);
  std::vector<double> value(num_nz);
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset, cost.data(),
                                  rhs.data(), start.data(), index.data(),
                                  value.data()) == HighsStatus::kOk);

  HighsLp standard_form_lp;
  standard_form_lp.num_col_ = num_col;
  standard_form_lp.num_row_ = num_row;
  standard_form_lp.offset_ = offset;
  standard_form_lp.col_cost_ = cost;
  standard_form_lp.col_lower_.assign(num_col, 0);
  standard_form_lp.col_upper_.assign(num_col, kHighsInf);
  standard_form_lp.row_lower_ = rhs;
  standard_form_lp.row_upper_ = rhs;
  standard_form_lp.a_matrix_.start_ = start;
  standard_form_lp.a_matrix_.index_ = index;
  standard_form_lp.a_matrix_.value_ = value;
  REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
  // highs.writeModel("");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  highs.writeSolution("", kSolutionStylePretty);
  double objective_function_value =
      sense * highs.getInfo().objective_function_value;
  double objective_difference =
      std::fabs(objective_function_value - required_objective_function_value) /
      std::max(1.0, std::fabs(required_objective_function_value));
  REQUIRE(objective_difference < 1e-10);
  const bool look_at_presolved_lp = false;
  if (look_at_presolved_lp) {
    // Strange that presolve doesn't convert the constraints
    //
    // Ax-s = b; s >= 0 into Ax >= b
    REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
    REQUIRE(highs.presolve() == HighsStatus::kOk);
    HighsLp presolved_lp = highs.getPresolvedLp();
    REQUIRE(highs.passModel(presolved_lp) == HighsStatus::kOk);
    highs.writeModel("");
  }

  highs.resetThreadScheduler(true);
}

void testStandardFormModel(const std::string model) {
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  ;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  HighsLp lp = highs.getLp();
  testStandardForm(lp);

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-mps", "[highs_lp_solver]") {
  testStandardFormModel("avgas");
  testStandardFormModel("afiro");
}

TEST_CASE("standard-form-lp", "[highs_lp_solver]") {
  HighsLp lp;
  lp.offset_ = -0.5;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, -1};
  lp.col_lower_ = {1, -kHighsInf, -kHighsInf, -1};
  lp.col_upper_ = {kHighsInf, kHighsInf, 2, 3};
  lp.row_lower_ = {0, 1, -kHighsInf};
  lp.row_upper_ = {4, kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1, 1, 1};

  testStandardForm(lp);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  std::vector<HighsInt> index;
  std::vector<double> value;
  // Add a fixed column and a fixed row, and maximize
  highs.passModel(lp);
  index = {0, 1, 2};
  value = {-1, 1, -1};
  REQUIRE(highs.addCol(-2.0, 1.0, 1.0, 3, index.data(), value.data()) ==
          HighsStatus::kOk);
  index = {0, 1, 2, 3};
  value = {-2, -1, 1, 3};
  REQUIRE(highs.addRow(1.0, 1.0, 4, index.data(), value.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
  if (dev_run)
    printf(
        "\nNow test by adding a fixed column and a fixed row, and "
        "maximizing\n");
  testStandardForm(highs.getLp());

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-empty-lp", "[highs_lp_solver]") {
  // Exposed that standard_form_valid_ was not initialised if a model
  // had not been loaded - ie empty or built
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(h.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);
  REQUIRE(num_col == 0);
  REQUIRE(num_row == 0);
  REQUIRE(num_nz == 0);
}

TEST_CASE("simplex-stats", "[highs_lp_solver]") {
  Highs h;
  const HighsSimplexStats& simplex_stats = h.getSimplexStats();
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count == 0);
  REQUIRE(simplex_stats.num_invert == 1);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density == 0);
  REQUIRE(simplex_stats.row_ep_density == 0);
  REQUIRE(simplex_stats.row_ap_density == 0);
  REQUIRE(simplex_stats.row_DSE_density == 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.clearSolver();
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count > 0);
  REQUIRE(simplex_stats.num_invert > 0);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density > 0);
  REQUIRE(simplex_stats.row_ep_density > 0);
  REQUIRE(simplex_stats.row_ap_density > 0);
  REQUIRE(simplex_stats.row_DSE_density > 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.resetThreadScheduler(true);
}

TEST_CASE("use_warm_start", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.run();
  HighsInt required_iteration_count = h.getInfo().simplex_iteration_count;
  h.setOptionValue("use_warm_start", false);
  h.run();
  HighsInt iteration_count = h.getInfo().simplex_iteration_count;
  REQUIRE(iteration_count == required_iteration_count);

  h.resetThreadScheduler(true);
}

bool fileExists(const std::string& file_name) {
  std::ifstream infile(file_name);
  return static_cast<bool>(infile.good());
}

TEST_CASE("highs-files-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_basis_file", write_basis_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));
  REQUIRE(fileExists(write_basis_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_basis_file", "");
  h.setOptionValue("write_model_file", "");

  h.setOptionValue("read_basis_file", write_basis_file);

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);

  h.run();

  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());
  std::remove(write_basis_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("highs-files-mip", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_model_file", "");

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);
  h.setOptionValue("read_solution_file", write_solution_file);
  HighsStatus run_status = h.run();

  REQUIRE(run_status == HighsStatus::kOk);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());

  h.resetThreadScheduler(true);
}

/*
TEST_CASE("highs-debug-level", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";

  h.readModel(model_file);
  h.setOptionValue("solver", kIpmString);
  h.setOptionValue("highs_debug_level",  1);
  h.run();
  h.setOptionValue("highs_debug_level",  2);
  h.run();
  h.setOptionValue("highs_debug_level",  3);
  h.run();
  h.resetThreadScheduler(true);
}
*/
TEST_CASE("solver-string", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(kSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kSimplexString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kError);
#endif
  REQUIRE(h.setOptionValue(kSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
}

TEST_CASE("choose-lp-solver", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getInfo().pdlp_iteration_count > 0);

  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);
  // h.setOptionValue("output_flag", true);
  h.run();
  REQUIRE(h.getInfo().ipm_iteration_count > 0);

  h.resetThreadScheduler(true);
}

TEST_CASE("releaseMemory", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  // First solve
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double first_objective = h.getInfo().objective_function_value;

  // Release memory and verify we can solve again
  REQUIRE(h.releaseMemory() == HighsStatus::kOk);

  // Second solve on a different model
  std::string model_file2 =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file2) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double second_objective = h.getInfo().objective_function_value;

  // Verify objectives are different (different problems)
  REQUIRE(first_objective != second_objective);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-2300", "[highs_lp_solver]") {
  // After presolve, the only dual infeasibility at the start is that
  // of a free nonbasic variable. Dual phase 2 is forced, hands over to
  // dual phase 1 without iterating, and phase 1 must not then use the
  // list of free variables that phase 2 created
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2300.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  if (dev_run) h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double optimal_objective = 4.0735475989e-04;
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimal_objective) <
          1e-12);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3564", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "min\n obj: +230.9345703125 x12 \nst\n r0: +0.34375 x1 +0.03125 x3 "
          ">= -849.4453125\n r4: +0.015625 x0 +224 x6 = +76.37109375\n r9: "
          "+2.75 x1 +84 x3 -0.0283203125 x6 +72 x12 = -1445.8564453125\n "
          "r17lo: -0.0390625 x0 +452 x3 >= -6094.146484375\n r17up: -0.0390625 "
          "x0 +452 x3 <= -6058.146484375\nbounds\n -2 <= x0\n -inf <= x1 <= "
          "9\n x3 free\n x6 free\n -inf <= x12 <= 39\nend\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3726-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= "
          "5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= "
          "10\ny <= 10\nz <= 10\n"
          "End\n");

  fclose(file);

  Highs h;
  std::string text;
  auto testObjectiveBound = [&](const double objective_bound,
                                const HighsModelStatus require_model_status) {
    h.clearSolver();
    std::string line =
        highsFormatToString("%s %11.4g", text.c_str(), objective_bound);
    if (dev_run) highsPrintStringAsHeading(line);
    h.setOptionValue("objective_bound", objective_bound);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == require_model_status);
  };

  h.setOptionValue("output_flag", dev_run);
  //  h.setOptionValue("log_dev_level", 3);
  //  h.setOptionValue("highs_analysis_level", 4);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  const double optimal_objective_value = h.getObjectiveValue();
  const double attainable_objective_bound = 20;
  const double unattainable_objective_bound = 10;
  REQUIRE(attainable_objective_bound > optimal_objective_value);
  REQUIRE(unattainable_objective_bound < optimal_objective_value);

  text = "Solving max LP with attainable objective bound of ";
  testObjectiveBound(attainable_objective_bound,
                     HighsModelStatus::kObjectiveBound);
  text = "Solving max LP with unattainable objective bound of ";
  testObjectiveBound(unattainable_objective_bound, HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

const std::vector<std::string> solvers{kPdlpString, kHiPdlpString, kIpxString
#ifdef HIPO
                                       ,
                                       kHipoString
#endif
};

TEST_CASE("issue-3715", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".mps";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "NAME small2\nROWS\n N obj\n E s0\n E s1\n E s2\n E d0\n E d1\n E "
          "d2\n E d3\nCOLUMNS\n    f0_0 obj 9\n    f0_0 s0 1\n    f0_0 d0 1\n  "
          "  f0_1 obj 4\n    f0_1 s0 1\n    f0_1 d1 1\n    f0_2 obj 7\n    "
          "f0_2 s0 1\n    f0_2 d2 1\n    f0_3 obj 1\n    f0_3 s0 1\n    f0_3 "
          "d3 1\n    f1_0 obj 8\n    f1_0 s1 1\n    f1_0 d0 1\n    f1_1 obj "
          "8\n    f1_1 s1 1\n    f1_1 d1 1\n    f1_2 obj 8\n    f1_2 s1 1\n    "
          "f1_2 d2 1\n    f1_3 obj 7\n    f1_3 s1 1\n    f1_3 d3 1\n    f2_0 "
          "obj 8\n    f2_0 s2 1\n    f2_0 d0 1\n    f2_1 obj 4\n    f2_1 s2 "
          "1\n    f2_1 d1 1\n    f2_2 obj 7\n    f2_2 s2 1\n    f2_2 d2 1\n    "
          "f2_3 obj 2\n    f2_3 s2 1\n    f2_3 d3 1\nRHS\n    rhs s0 7267\n    "
          "rhs s1 14623\n    rhs s2 6263\n    rhs d0 7615\n    rhs d1 5870\n   "
          " rhs d2 6327\n    rhs d3 8341\n    rhs obj 147155\nENDATA\n");
  fclose(file);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("run_crossover", kHighsOffString);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (auto& solver : solvers) {
    h.setOptionValue("solver", solver);
    std::string line = highsFormatToString("Solving with %s", solver.c_str());
    if (dev_run) highsPrintStringAsHeading(line);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3756", "[highs_lp_solver]") {
  // An LP passed with mods records left from another model (as the
  // MIP solver's LP relaxation inherits them) must not have them
  // undone when the solve makes mods of its own
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {kHighsInf, 1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {3, 4};
  lp.row_lower_ = {2};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  // Stale infinite cost record for column 1
  lp.mods_.save_inf_cost_variable_index = {1};
  lp.mods_.save_inf_cost_variable_cost = {5};
  lp.mods_.save_inf_cost_variable_lower = {-1};
  lp.mods_.save_inf_cost_variable_upper = {-1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const HighsLp& incumbent_lp = h.getLp();
  REQUIRE(incumbent_lp.col_cost_[0] == kHighsInf);
  REQUIRE(incumbent_lp.col_lower_[0] == 1);
  REQUIRE(incumbent_lp.col_upper_[0] == 3);
  REQUIRE(incumbent_lp.col_cost_[1] == 1);
  REQUIRE(incumbent_lp.col_lower_[1] == 0);
  REQUIRE(incumbent_lp.col_upper_[1] == 4);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-cycling-across-phases", "[highs_lp_solver]") {
  // An unbounded LP: x5 >= x1 with x1 <= 0 lets x5 grow without limit. The
  // dual simplex visits a basis in phase 1, the primal simplex undoes a
  // pivot in its own phase 1, and its first pivot of phase 2 returns to the
  // basis of the dual. Two returns in a row looked like cycling, so the only
  // pivot was taboo and the solve ended with status unknown. Under other
  // costs a return to a basis is no cycling.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, 0, 0, 0, -1, -2, 0};
  lp.col_lower_ = {0, -1, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {0, 0, 0, 0, 0, kHighsInf, 1, 0};
  lp.row_lower_ = {-kHighsInf, 0, 0, 0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, kHighsInf, kHighsInf, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 0, 1, 1, 1, 1, 2, 3, 3};
  lp.a_matrix_.index_ = {2, 2, 3};
  lp.a_matrix_.value_ = {-2, 2, 1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-loop-through-both-phases", "[highs_lp_solver]") {
  // The upper bound of 1e15 and the row side of 6e15 are so large that the
  // primal simplex solver goes back to phase 1 from phase 2, and then comes to
  // the same bases again. The record of the bases visited was cleared each time
  // the phase changed, so nothing saw the loop. It ended after 5000 iterations,
  // when the factor was computed afresh, and other LPs never got out
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 1, 0, 0};
  lp.col_lower_ = {0, 0, 16, 0, 0};
  lp.col_upper_ = {1000000000000010, 0, 61, 36, 11};
  lp.row_lower_ = {-kHighsInf, 80, 193, -kHighsInf};
  lp.row_upper_ = {6000000000000050, kHighsInf, 195, 116};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 7, 10, 11};
  lp.a_matrix_.index_ = {0, 0, 3, 0, 1, 2, 3, 0, 2, 3, 3};
  lp.a_matrix_.value_ = {6, 1, 1, 0.1, 5, 2, 4, -0.1, 4, -5, 1};
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower,
                      HighsBasisStatus::kBasic, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kUpper, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kBasic, HighsBasisStatus::kLower};
  basis.valid = true;
  basis.alien = false;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
  h.setOptionValue("random_seed", 1);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  // From rows 1 and 2, with x3 <= 36
  REQUIRE(h.getInfo().objective_function_value == Approx(24.5));
  REQUIRE(h.getInfo().simplex_iteration_count < 1000);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-cycling-other-bounds", "[highs_lp_solver]") {
  // An infeasible LP: y >= 71, but y <= 4. The primal simplex solver returned
  // to two bases in a row, each with another nonbasic variable at its upper
  // bound than before, while the sum of infeasibilities fell. That looked like
  // cycling, so the only pivot was taboo and the status was unknown
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, 4};
  lp.row_lower_ = {-4.75, 1, -kHighsInf};
  lp.row_upper_ = {-3.75, kHighsInf, -71};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 2};
  lp.a_matrix_.value_ = {-2, 1, -1, -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-cycling-basic-or-at-upper", "[highs_lp_solver]") {
  // Here variables enter from their upper bound while others leave at theirs.
  // The set of variables that are basic or at their upper bound is then the
  // same as before, but the state isn't, so that is no cycling
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 6;
  lp.col_cost_ = {1, -3, 0, -2, -2};
  lp.col_lower_ = {0, 0, 0, 0, 0};
  lp.col_upper_ = {3, 4, 3, 3, kHighsInf};
  lp.row_lower_.assign(6, -kHighsInf);
  lp.row_upper_ = {10, 2, 10, 2, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 11, 14};
  lp.a_matrix_.index_ = {0, 2, 3, 1, 2, 3, 0, 1, 2, 0, 1, 0, 2, 3};
  lp.a_matrix_.value_ = {1, -1, -2, 3, 3, 3, -2, -2, -2, 3, -2, 2, 3, -2};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-cycling-true-cycle", "[highs_lp_solver]") {
  // An LP of Kuhn on which Dantzig pricing comes back to the same basis with
  // the same bounds every six iterations, if the bounds aren't perturbed. The
  // test for cycling must end that
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {-2, -3, 1, 12};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, kHighsInf);
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_ = {0, 0, 2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 12};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-2, 1.0 / 3, 2, -9, 1, 3, 1, -1.0 / 3, -1, 9, -2, -12};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  h.setOptionValue("simplex_primal_edge_weight_strategy", 0);
  h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
  h.setOptionValue("primal_simplex_bound_perturbation_multiplier", 0.0);
  h.setOptionValue("simplex_iteration_limit", 1000);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == Approx(-2));

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-backtrack-singular-basis", "[highs_lp_solver]") {
  // Primal simplex meets a singular basis, goes back to the last basis that
  // wasn't, and then has to refuse the singular one. If the state is recorded
  // there instead of the basis alone, the refusal fails and the solve ends in
  // an error
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {3, 0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {10, 20, kHighsInf};
  lp.row_lower_ = {0, 0};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {-100000, 1, 700000, -700000.0000003, 7};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kSolveError);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-ratio-test-large-side", "[highs_lp_solver]") {
  // max x + y,  3 x + 2 y <= 1e12,  x >= 0,  y >= 0
  // The distance of 1e12 to the side doesn't change when the feasibility
  // tolerance is added to it. So the ratio test of the primal simplex solver
  // found no row that limits the step, and HiGHS returned unbounded
  for (const double sign : {1, -1}) {
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = {1, 1};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {sign > 0 ? -kHighsInf : -1e12};
    lp.row_upper_ = {sign > 0 ? 1e12 : kHighsInf};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {3 * sign, 2 * sign};
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(5e11));
  }
}

TEST_CASE("dual-ratio-test-large-cost", "[highs_lp_solver]") {
  // min 1584893192 x,  2.7 x >= 9.2,  x >= 0
  // The dual value of 1.6e9 doesn't change when the feasibility tolerance is
  // added to it, and it exceeds 2.7 times its ratio with 2.7 by one rounding
  // error. So the ratio test of the dual simplex solver found no candidate, and
  // HiGHS returned a solve error
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.addCol(1584893192, 0, kHighsInf, 0, nullptr, nullptr) ==
          HighsStatus::kOk);
  const HighsInt index = 0;
  const double value = 2.7;
  REQUIRE(highs.addRow(9.2, kHighsInf, 1, &index, &value) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value ==
          Approx(1584893192 * 9.2 / 2.7));
}

TEST_CASE("primal-phase-1-large-leaving-value", "[highs_lp_solver]") {
  // max sign * x,  sign * 0.1 x <= -1e12,  sign * x <= 700
  // The row leaves the basis at its side, but its updated value misses the side
  // by a rounding error of 1.2e-4. It kept the phase 1 cost of a violated
  // bound, so its dual value was wrong, and it was then chosen to enter the
  // basis with no row to limit the step. HiGHS returned no model status
  for (const double sign : {1, -1}) {
    const HighsInt index = 0;
    const double value = 0.1;
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) ==
            HighsStatus::kOk);
    REQUIRE(highs.addCol(sign, sign > 0 ? -kHighsInf : -700,
                         sign > 0 ? 700 : kHighsInf, 0, nullptr,
                         nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(sign > 0 ? -kHighsInf : 1e12,
                         sign > 0 ? -1e12 : kHighsInf, 1, &index,
                         &value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(-1e13));
  }
}

TEST_CASE("dual-simplex-no-entering-column", "[highs_lp_solver]") {
  // Rows 3 and 4 are nearly multiples of each other, so the dual simplex gets
  // to a basis that is singular but for rounding. The pivot of the entering
  // column is too small then, and the more accurate row has no entries. The
  // iteration went on with column -1, and wrote before the start of the basis
  // arrays.
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0, 0, 1, 0};
  lp.col_lower_ = {2, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {2, 34795485002, 9325189982, 24618501549, 1, 1, 1855759200};
  lp.row_lower_ = {0, 0, 0, 504214794115.6, 6050577529387.2};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 8, 10, 12, 14};
  lp.a_matrix_.index_ = {0, 0, 1, 1, 2, 2, 3, 4, 3, 4, 3, 4, 3, 4};
  lp.a_matrix_.value_ = {-6959097000, 0.8,      -0.67,     2.5,
                         -3.3,        1.25,     41,        492,
                         2310159,     27721908, 927879600, 11134555200.000002,
                         -1,          -12};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
  h.setOptionValue("primal_feasibility_tolerance", 1e-6);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("limit-basic-point-feasibility", "[highs_lp_solver]") {
  // At a limit the simplex solver reports its basic point. Its row values
  // say x0 + x1 >= 1 holds, but x gives A*x = 0.99999, as error in the solves
  // can leave them on a large LP. The point is not primal feasible.
  HighsOptions options;
  options.output_flag = dev_run;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1e4, 1e4};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kLower};
  basis.valid = true;
  HighsSolution solution;
  solution.col_value = {0.99999, 0};
  solution.row_value = {1};
  solution.col_dual = {0, 0};
  solution.row_dual = {1};
  solution.value_valid = true;
  solution.dual_valid = true;

  HighsInfo info;
  HighsModelStatus model_status = HighsModelStatus::kIterationLimit;
  lpKktCheck(model_status, info, lp, solution, basis, options, "");
  REQUIRE(model_status == HighsModelStatus::kIterationLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // The same point within the tolerance is feasible
  solution.col_value = {1 - 1e-8, 0};
  lpKktCheck(model_status, info, lp, solution, basis, options, "");
  REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
}

TEST_CASE("weak-infeasibility-proof", "[highs_lp_solver]") {
  // The rows x[k+1] = 10 x[k] - 9 multiply any distance of x[0] from 1 by
  // 10^9 at x[9], which is fixed at 1. With x[0] >= 1 + 1e-13 the point of all
  // ones is feasible to 1e-13. At the basis with x[0] nonbasic, x[9] exceeds
  // its bound by 1e-4, and with multipliers of up to 1e9 this gives a
  // "proof" of infeasibility, which must not be believed
  const HighsInt num_row = 9;
  const HighsInt num_col = num_row + 1;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_row;
  lp.col_cost_.assign(num_col, 1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 10);
  lp.col_lower_[num_row] = 1;
  lp.col_upper_[num_row] = 1;
  lp.row_lower_.assign(num_row, -9);
  lp.row_upper_.assign(num_row, -9);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt iRow = 0; iRow < num_row; iRow++) {
    lp.a_matrix_.index_.push_back(iRow);
    lp.a_matrix_.value_.push_back(-10);
    lp.a_matrix_.index_.push_back(iRow + 1);
    lp.a_matrix_.value_.push_back(1);
    lp.a_matrix_.start_.push_back(2 * (iRow + 1));
  }
  HighsBasis basis;
  basis.col_status.assign(num_col, HighsBasisStatus::kBasic);
  basis.col_status[0] = HighsBasisStatus::kLower;
  basis.row_status.assign(num_row, HighsBasisStatus::kLower);

  auto solve = [&](const double lower, const HighsInt simplex_strategy) {
    lp.col_lower_[0] = lower;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.setOptionValue("simplex_strategy", simplex_strategy);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    h.run();
    if (h.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(h.getInfo().objective_function_value ==
              Approx(static_cast<double>(num_col)));
    return h.getModelStatus();
  };
  for (const HighsInt simplex_strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    REQUIRE(solve(1 + 1e-13, simplex_strategy) == HighsModelStatus::kOptimal);
    // Here x[0] would have to violate its bound by 1e-2, so the LP is
    // infeasible, although the multipliers are the same
    REQUIRE(solve(1 + 1e-2, simplex_strategy) == HighsModelStatus::kInfeasible);
  }

  // The first solve is refused without an iteration. If a limit stops the
  // second solve, that is what must be reported
  lp.col_lower_[0] = 1 + 1e-13;
  auto solveAtLimit = [&](const HighsModelStatus limit) {
    Highs h;
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.setOptionValue("simplex_callback_frequency", 1);
    bool solving_again = false;
    h.setCallback([&](int callback_type, const std::string& message,
                      const HighsCallbackOutput* data_out,
                      HighsCallbackInput* data_in, void*) {
      if (callback_type == kCallbackLogging) {
        if (message.find("solve again") == std::string::npos) return;
        solving_again = true;
        // Let the time limit pass between the two solves
        if (limit == HighsModelStatus::kTimeLimit)
          std::this_thread::sleep_for(std::chrono::milliseconds(600));
      } else if (limit == HighsModelStatus::kInterrupt && solving_again) {
        data_in->user_interrupt = true;
      }
    });
    h.startCallback(kCallbackLogging);
    h.startCallback(kCallbackSimplexInterrupt);
    if (limit == HighsModelStatus::kTimeLimit)
      h.setOptionValue("time_limit", 0.5);
    if (limit == HighsModelStatus::kIterationLimit)
      h.setOptionValue("simplex_iteration_limit", 1);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(solving_again);
    REQUIRE(h.getModelStatus() == limit);
  };
  solveAtLimit(HighsModelStatus::kIterationLimit);
  solveAtLimit(HighsModelStatus::kTimeLimit);
  solveAtLimit(HighsModelStatus::kInterrupt);
}

TEST_CASE("infeasibility-proof-rounded-multipliers", "[highs_lp_solver]") {
  // min t with x0 = 2.5 t, x1 = 55.3 x0, 59.2 x1 - 8184.4 t >= 2.7e-5 and
  // t in [0, 1e8]. In exact arithmetic on the stored coefficients the last
  // row is 3.36e-5 at t = 1e8, so the LP is feasible. At the basis with t
  // nonbasic at zero, the true multipliers of the rows give t a positive
  // coefficient, but the rounded ones a negative coefficient, so that they
  // seem to prove infeasibility
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1e8};
  lp.row_lower_ = {0, 0, 2.7e-5};
  lp.row_upper_ = {0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2};
  lp.a_matrix_.value_ = {1, -2.5, -55.3, 1, 59.2, -8184.4};
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower,
                      HighsBasisStatus::kBasic};
  auto requireNotInfeasible = [&]() {
    for (const HighsInt simplex_strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", kHighsOffString);
      h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
      h.setOptionValue("simplex_strategy", simplex_strategy);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
      h.run();
      REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    }
  };
  requireNotInfeasible();
  // The same with the upper bound on t as a row, so that only columns with
  // infinite bounds have rounded coefficients
  lp.num_row_ = 4;
  lp.col_upper_[2] = kHighsInf;
  lp.row_lower_.push_back(-kHighsInf);
  lp.row_upper_.push_back(1e8);
  lp.a_matrix_.start_.push_back(7);
  lp.a_matrix_.index_.push_back(2);
  lp.a_matrix_.value_.push_back(1);
  basis.row_status.push_back(HighsBasisStatus::kBasic);
  requireNotInfeasible();
}

TEST_CASE("infeasibility-proof-perturbed-costs", "[highs_lp_solver]") {
  // The rows x0 - x1 <= -1 and x1 - x0 <= -1 can't both hold, and the cost of
  // x2 makes the LP dual infeasible, so dual simplex passes it to phase 1 of
  // primal simplex. The perturbed costs of phase 1 leave x0 or x1 a small dual
  // value of either sign. If it is within the tolerance phase 1 is optimal, but
  // with an infinite bound it spoiled the proof of infeasibility, and the model
  // status was unknown for about four in ten random seeds
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, -1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {-1, -1};
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, -1, -1, 1};
  for (HighsInt seed = 0; seed < 20; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("solver", kSimplexString);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("kkt-check-wrong-result", "[highs_lp_solver]") {
  // A right LP result with a basis is found optimal, and each result that is
  // wrong in one way is not
  HighsOptions options;
  options.output_flag = dev_run;
  // min -x0 - 2x1 + 10 st x0 + x1 <= 4; 0 <= x0, x1 <= 3
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.offset_ = 10;
  lp.col_cost_ = {-1, -2};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {4};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kUpper};
  basis.row_status = {HighsBasisStatus::kUpper};
  basis.valid = true;
  HighsSolution right;
  right.col_value = {1, 3};
  right.row_value = {4};
  right.col_dual = {0, -1};
  right.row_dual = {-1};
  right.value_valid = true;
  right.dual_valid = true;

  HighsInfo info;
  auto check = [&](const HighsSolution& solution,
                   HighsModelStatus model_status) {
    info.invalidate();
    lpKktCheck(model_status, info, lp, solution, basis, options, "");
    return model_status;
  };
  const HighsModelStatus kUnknown = HighsModelStatus::kUnknown;
  const HighsModelStatus kOptimal = HighsModelStatus::kOptimal;
  const HighsModelStatus kLimit = HighsModelStatus::kIterationLimit;

  REQUIRE(check(right, kUnknown) == kOptimal);
  REQUIRE(check(right, kOptimal) == kOptimal);
  REQUIRE(info.objective_function_value == 3);
  REQUIRE(info.primal_dual_objective_error == 0);
  REQUIRE(info.num_complementarity_violations == 0);

  // Column value above its bound, with a zero dual
  HighsSolution wrong = right;
  wrong.col_value[0] = 5;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_primal_infeasibilities == 1);
  REQUIRE(info.max_primal_infeasibility == 2);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // Row value above its bound
  wrong = right;
  wrong.row_value[0] = 4.5;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.max_primal_infeasibility == 0.5);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // Column dual of the wrong sign for a column at its upper bound
  wrong = right;
  wrong.col_dual[1] = 1;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_dual_infeasibilities == 1);
  REQUIRE(info.max_dual_infeasibility == 1);
  REQUIRE(info.dual_solution_status == kSolutionStatusInfeasible);

  // Row dual of the right sign and wrong size, so that only the dual
  // objective is wrong: 10 - 2*4 - 3 = -1 rather than 3
  wrong = right;
  wrong.row_dual[0] = -2;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.num_dual_infeasibilities == 0);
  REQUIRE(info.primal_dual_objective_error > 0.1);

  // Column dual of the right sign for a value strictly between its bounds
  wrong = right;
  wrong.col_value = {2, 2};
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_complementarity_violations == 1);
  REQUIRE(info.max_complementarity_violation == 1);

  // At a limit, a row value within its bound and an activity that isn't, then
  // a column value that is wrong already
  wrong = right;
  wrong.col_value[0] = 2;
  REQUIRE(check(right, kLimit) == kLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
  check(wrong, kLimit);
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);
  wrong.col_value[0] = -1;
  check(wrong, kLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);
}

TEST_CASE("resolve-reordered-matrix", "[highs_lp_solver]") {
  // A change of matrix format and back sorts the entries of each column, often
  // at the same addresses. A solve after it must not use matrix values that
  // the simplex solver has kept in the old order
  HighsRandom random;
  HighsInt num_reordered = 0;
  for (HighsInt k = 0; k < 200; k++) {
    HighsLp lp;
    lp.num_col_ = random.integer(6, 66);
    lp.num_row_ = random.integer(5, 55);
    std::vector<HighsInt> rows(lp.num_row_);
    for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) rows[iRow] = iRow;
    std::vector<double> activity(lp.num_row_, 0);
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
      random.shuffle(rows.data(), lp.num_row_);
      const double x = random.real(0, 5);
      const HighsInt num_nz =
          random.integer(2, std::min(HighsInt{8}, lp.num_row_));
      for (HighsInt iEl = 0; iEl < num_nz; iEl++) {
        const double value = std::pow(10.0, random.real(-2, 3));
        lp.a_matrix_.index_.push_back(rows[iEl]);
        lp.a_matrix_.value_.push_back(value);
        activity[rows[iEl]] += value * x;
      }
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
      lp.col_cost_.push_back(random.real(-1, 10));
      lp.col_lower_.push_back(0);
      lp.col_upper_.push_back(10);
    }
    for (const double value : activity) {
      lp.row_lower_.push_back(0.9 * value);
      lp.row_upper_.push_back(kHighsInf);
    }
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("simplex_scale_strategy",
                         kSimplexScaleStrategyMaxValue);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    // The second solve uses the scaled values kept by the first
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    if (k % 2) {
      highs.ensureRowwise();
      highs.ensureColwise();
    } else {
      highs.setMatrixFormat(MatrixFormat::kRowwise);
      highs.setMatrixFormat(MatrixFormat::kColwise);
    }
    num_reordered += highs.getLp().a_matrix_.index_ != lp.a_matrix_.index_;
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol += 3) {
      lp.col_upper_[iCol] = 1.5 + iCol % 4;
      highs.changeColBounds(iCol, 0, lp.col_upper_[iCol]);
    }
    highs.run();
    Highs fresh;
    fresh.setOptionValue("output_flag", dev_run);
    fresh.setOptionValue("presolve", kHighsOffString);
    fresh.setOptionValue("solver", kSimplexString);
    REQUIRE(fresh.passModel(lp) == HighsStatus::kOk);
    fresh.run();
    REQUIRE(highs.getModelStatus() == fresh.getModelStatus());
    if (fresh.getModelStatus() != HighsModelStatus::kOptimal) continue;
    const double objective = fresh.getInfo().objective_function_value;
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - objective) <=
            1e-5 * std::max(1.0, std::fabs(objective)));
  }
  REQUIRE(num_reordered == 200);
}

TEST_CASE("status-after-simplex-error", "[highs_lp_solver]") {
  // A bound times a coefficient is 1e32, and the dual simplex solver stops with
  // an error. The model status was still kNotset
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {-1e18, 0};
  lp.col_upper_ = {1e18, kHighsInf};
  lp.row_lower_ = {-kHighsInf, 1};
  lp.row_upper_ = {5, 1};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {-1e14, 1, 1, -1e14};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsStatus status = highs.run();
  REQUIRE(highs.getModelStatus() != HighsModelStatus::kNotset);
  REQUIRE((highs.getModelStatus() == HighsModelStatus::kSolveError) ==
          (status == HighsStatus::kError));
}

TEST_CASE("infeasibility-proof-large-bounds", "[highs_lp_solver]") {
  // Infeasible, also if each row and bound may be violated by 1e-6. Rounding
  // leaves a coefficient of about 1e-17 in the proof for a column with a bound
  // of 1e16, or without one. Its rows limit it to about 10, but the proof was
  // refused, and the status was kUnknown
  auto check = [&](const HighsLp& lp) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("presolve", presolve);
      highs.setOptionValue("solver", kSimplexString);
      REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
    }
  };
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 8;
  lp.col_cost_ = {1, 0, 0, 0, 0, -2};
  lp.col_lower_ = {0, 0, -10, -kHighsInf, -kHighsInf, -1e7};
  lp.col_upper_ = {10, 10, 1e16, kHighsInf, kHighsInf, 1e17};
  lp.row_lower_ = {0, 0, 0, 0, -kHighsInf, 9, -2.5, -kHighsInf};
  lp.row_upper_ = {0, 0, 0, 0, -0.5, kHighsInf, kHighsInf, 1.5};
  lp.a_matrix_.start_ = {0, 2, 5, 9, 11, 13, 16};
  lp.a_matrix_.index_ = {6, 7, 0, 5, 6, 0, 1, 4, 6, 1, 2, 2, 3, 3, 5, 7};
  lp.a_matrix_.value_ = {-2, 2, -1,    2, -2,     1, -2.5e5, 1,
                         2,  1, -1000, 1, -1.1e8, 1, -1,     1};
  check(lp);

  lp.num_col_ = 7;
  lp.num_row_ = 6;
  lp.col_cost_ = {-8, 0, 2, 1, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf, -10, -1e14, -kHighsInf};
  lp.col_upper_ = {1, 10, 10, kHighsInf, 1e6, 10, kHighsInf};
  lp.row_lower_ = {1, 0, 0, 0, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {1, 0, 0, 0, 2.25, 14.5};
  lp.a_matrix_.start_ = {0, 2, 4, 7, 11, 13, 15, 16};
  lp.a_matrix_.index_ = {4, 5, 0, 5, 0, 4, 5, 0, 1, 4, 5, 1, 2, 2, 3, 3};
  lp.a_matrix_.value_ = {-8, 1,    -2, 3,  -0.5, 1,     -2, 1,
                         -1e5, -3, -1, 1, -1000, 1, -1e10, 1};
  check(lp);
}

TEST_CASE("infeasibility-proof-better-than-optimum", "[highs_lp_solver]") {
  // With a row that asks for a solution better than the optimum, the LP is
  // infeasible. The multipliers that prove it are rounded, so columns without
  // an upper bound had a coefficient of about 1e-12 where it is zero. This was
  // charged as if they could reach 1e10, which was more than the gap. So the
  // proof was refused, and the status was kUnknown
  for (const std::string& model : {"bandm", "e226"}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    const std::string filename =
        std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
    REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsLp lp = highs.getLp();
    REQUIRE(lp.sense_ == ObjSense::kMinimize);
    const double optimum = highs.getInfo().objective_function_value;
    std::vector<HighsInt> index;
    std::vector<double> value;
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
      if (!lp.col_cost_[iCol]) continue;
      index.push_back(iCol);
      value.push_back(lp.col_cost_[iCol]);
    }
    for (const double improvement : {1e-4, 1e-5, 1e-6}) {
      const double upper =
          optimum - lp.offset_ - improvement * std::fabs(optimum);
      for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
        REQUIRE(highs.clear() == HighsStatus::kOk);
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("presolve", presolve);
        REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
        REQUIRE(highs.addRow(-kHighsInf, upper,
                             static_cast<HighsInt>(index.size()), index.data(),
                             value.data()) == HighsStatus::kOk);
        REQUIRE(highs.run() == HighsStatus::kOk);
        REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
      }
    }
  }
}

TEST_CASE("infeasibility-proof-exact-coefficients", "[highs_lp_solver]") {
  auto statusFrom = [&](const HighsLp& lp, const HighsBasis& basis) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    highs.run();
    return highs.getModelStatus();
  };
  const HighsBasisStatus basic = HighsBasisStatus::kBasic;
  const HighsBasisStatus at_lower = HighsBasisStatus::kLower;
  const HighsBasisStatus at_upper = HighsBasisStatus::kUpper;
  // Row 0 less row 2 leaves -t - s >= 1.5, and row 1 limits this to 1. x has
  // a coefficient of exactly 7000 - 7000 in the proof. It was charged for
  // rounding at its bound of 5e10, which was 0.62 and more than the gap of 0.5
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 0, 0};
  lp.col_lower_ = {-5e10, -1, -1, -1, -1};
  lp.col_upper_ = {0, 0, 0, 0, 0};
  lp.row_lower_ = {350000000000002.5, 3, 350000000000001, 3};
  lp.row_upper_ = {kHighsInf, 3, 350000000000001, 3};
  lp.a_matrix_.start_ = {0, 2, 4, 7, 10, 12};
  lp.a_matrix_.index_ = {0, 2, 1, 3, 0, 1, 3, 0, 1, 3, 0, 2};
  lp.a_matrix_.value_ = {-7000, -7000, -3, -3, -1, -3,
                         -3,    -1,    -3, -3, -1, -1};
  HighsBasis basis;
  basis.col_status = {basic, basic, at_upper, basic, at_upper};
  basis.row_status = {at_lower, at_lower, at_lower, basic};
  REQUIRE(statusFrom(lp, basis) == HighsModelStatus::kInfeasible);

  // p = 1.3 x and q = 7 x, so 8.3 x - p - q is zero. As doubles, 8.3 is 6.7e-16
  // more than 1.3 + 7, and x = 8.8e14 makes this a gap of 0.59. It is only the
  // rounding of the coefficients, so it proves nothing
  lp.clear();
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {8.8e14, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {8.8e14, kHighsInf, kHighsInf};
  lp.row_lower_ = {0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, 0};
  lp.a_matrix_.start_ = {0, 3, 5, 7};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {1.3, 7, 8.3, -1, -1, -1, -1};
  basis.col_status = {at_lower, basic, basic};
  basis.row_status = {at_lower, at_lower, basic};
  REQUIRE(statusFrom(lp, basis) != HighsModelStatus::kInfeasible);
}

TEST_CASE("infeasibility-proof-infinite-bound", "[highs_lp_solver]") {
  // Dual simplex proves that the LP is infeasible. The multipliers that primal
  // simplex finds leave a coefficient of 1e-7 for a column without an upper
  // bound, so its proof is refused. The LP wasn't solved again by the other
  // algorithm, as after another refusal, and the status was kUnknown
  HighsLp lp;
  lp.num_col_ = 15;
  lp.num_row_ = 14;
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_lower_ = {0, -kHighsInf, 0, -kHighsInf, -kHighsInf, 0, 0, -kHighsInf,
                   0, 0, 0, 0, -kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, 0, kHighsInf, 0, 0, kHighsInf, kHighsInf, 0,
                   kHighsInf, kHighsInf, kHighsInf, kHighsInf, 0, kHighsInf,
                   kHighsInf};
  lp.row_lower_ = {2508, -kHighsInf, -kHighsInf, 1622, 334, 296022, 146,
                   -kHighsInf, 1896534, -kHighsInf, 1095, 1524752, 1729739,
                   -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0, 0, kHighsInf, kHighsInf, kHighsInf, kHighsInf,
                   0, kHighsInf, 0, kHighsInf, kHighsInf, kHighsInf, 43138706};
  lp.a_matrix_.start_ = {0, 1, 3, 10, 17, 24, 31, 38, 45, 52, 55, 57, 60, 62,
                         64, 66};
  lp.a_matrix_.index_ = {13, 0, 13, 1, 2, 3, 4, 5, 6, 13, 1, 2, 3, 4, 5, 6, 13,
                         1, 2, 3, 4, 5, 6, 13, 1, 2, 3, 4, 5, 6, 13, 1, 2, 3, 4,
                         5, 6, 13, 1, 2, 3, 4, 5, 6, 13, 1, 2, 3, 4, 5, 6, 13,
                         7, 8, 13, 7, 13, 9, 10, 13, 9, 13, 11, 13, 12, 13};
  lp.a_matrix_.value_ = {8767907, -771, -858536, 2580, 1591, 1622, 334, 296022,
                         146, 595352, -8427, -8102, -17649, -1686, -1669753,
                         -1861, -3397059, -4698, -2629, -5293, -258, -519396,
                         -516, -1053588, 14359, 9902, 17909, 801, 698954, 940,
                         1443865, 16323, 15229, 19151, 2151, 1993124, 1131,
                         4035295, -7521, -8553, -7587, -508, -450542, -485,
                         -919719, 14702, 8961, 7708, 1009, 1946507, 2045,
                         3915756, 7521, 450542, 4002458, -13286, 199183, 6806,
                         1095, 8656067, 6806, -70108, 1095044, 5440978, 576387,
                         2252526};
  for (const HighsInt strategy :
       {kSimplexStrategyPrimal, kSimplexStrategyDual}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("simplex_strategy", strategy);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("infeasibility-proof-free-basic-columns", "[highs_lp_solver]") {
  // A production plan that can't meet its demand. In the proof one row has a
  // multiplier of 2e-12 towards a side that it doesn't have. Without it 12 free
  // basic columns got coefficients of that size. They were charged more than the
  // gap of 0.03, and the status was Unknown
  const std::string model_file = std::string(HIGHS_DIR) +
                                 "/check/instances/"
                                 "infeasible-free-basic-columns.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  auto testInfeasible = [&]() {
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  };
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    h.setOptionValue("presolve", presolve);
    testInfeasible();
  }
  std::vector<std::string> solvers = {kSimplexString, kIpxString};
#ifdef HIPO
  solvers.push_back(kHipoString);
#endif
  // Simplex gives the answer after IPX and HiPO too, so crossover stays on
  h.setOptionValue("presolve", kHighsChooseString);
  for (const std::string& solver : solvers) {
    h.setOptionValue("solver", solver);
    for (const HighsInt seed : {0, 1, 2}) {
      h.setOptionValue("random_seed", seed);
      testInfeasible();
    }
  }

  h.resetThreadScheduler(true);
}

TEST_CASE("infeasibility-proof-primal-unscaled", "[highs_lp_solver]") {
  // Primal simplex proves that the scaled LP is infeasible. The proof wasn't
  // checked for the unscaled LP, since it has no row index, so dual simplex
  // solved that LP. Its basis was singular after one iteration, and the status
  // was kSolveError
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 38;
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0, 0, -kHighsInf, 0,
                   -kHighsInf, -kHighsInf};
  lp.col_upper_ = {0, 0, 0, kHighsInf, kHighsInf, 0, kHighsInf, 0, 0};
  lp.row_lower_ = {0, 0, -kHighsInf, -kHighsInf, 0, -kHighsInf, -kHighsInf, 0,
                   -kHighsInf, 0, 0, 0, -kHighsInf, 0, -kHighsInf, 0, 64,
                   -kHighsInf, -kHighsInf, 0, 0, 0, -kHighsInf, 0, -kHighsInf,
                   -kHighsInf, 0, -kHighsInf, 0, -kHighsInf, 0, 0, -kHighsInf,
                   0, 0, -kHighsInf, -kHighsInf, 0};
  lp.row_upper_ = {kHighsInf, kHighsInf, 0, 0, kHighsInf, 4, 0, kHighsInf, 0,
                   kHighsInf, kHighsInf, kHighsInf, 0, kHighsInf, 0, kHighsInf,
                   64, 0, 0, kHighsInf, kHighsInf, kHighsInf, 0, kHighsInf, 0,
                   0, kHighsInf, 0, kHighsInf, 0, kHighsInf, kHighsInf, 0,
                   kHighsInf, kHighsInf, 0, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 18, 42, 65, 90, 116, 142, 167, 190, 214};
  lp.a_matrix_.index_ = {1, 3, 6, 7, 8, 9, 14, 15, 18, 19, 21, 22, 24, 25, 27,
                         30, 32, 36, 1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16,
                         18, 19, 21, 22, 24, 25, 26, 27, 30, 32, 33, 36, 1, 3,
                         5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 19, 21, 22, 24,
                         25, 27, 30, 32, 36, 37, 1, 3, 5, 6, 7, 8, 9, 14, 15,
                         16, 17, 18, 19, 21, 22, 24, 25, 26, 27, 28, 30, 31, 32,
                         35, 36, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 18,
                         19, 21, 22, 23, 24, 25, 27, 30, 32, 33, 36, 37, 0, 1,
                         3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21,
                         22, 24, 25, 27, 28, 30, 32, 34, 36, 1, 3, 4, 5, 6, 7,
                         8, 9, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25, 27, 29,
                         30, 31, 32, 35, 36, 1, 3, 5, 6, 7, 8, 9, 13, 14, 15,
                         16, 18, 19, 21, 22, 24, 25, 27, 29, 30, 32, 34, 36, 0,
                         1, 2, 3, 5, 6, 7, 8, 9, 13, 14, 15, 16, 18, 19, 20, 21,
                         22, 24, 25, 27, 30, 32, 36};
  lp.a_matrix_.value_ = {1003, -22042, -2521, 2002, -1002, 7331, -13602,
                         62.6875, -96.3125, 82.671875, 817984, -2521,
                         -18.765625, -4523, -7081, 5801, -65.0625, -2391,
                         -10001, 138002, -993776, 10020, -20002, 25201, -75901,
                         -10, 10, 124222, -625.0625, -7950208, 627.5,
                         -285.953125, -7488064, 10022, 303.328125, 43501, -10,
                         38601, -115001, 1575.0625, 2, 26201, -26601, 144002,
                         -501400, 10001, -30002, 10001, -65587, 1, -1, 62675,
                         -625.0625, -4011200, 1825.0625, -320.34375, -5765568,
                         24601, 187.515625, 50401, 54001, -50001, 625.0625,
                         14513, -0.625, 10001, -79480, 432008, -13001, 30402,
                         -29401, 65511, -54001, 662.5625, 3456064, -0.15625,
                         -962.5625, 528.140625, 5760064, -10801, -471.90625,
                         -43546, -1, -37987, -0.0625, 82022, -1, -1725.0625,
                         -10, -13701, 10001, -10, -220480, 432008, -10001,
                         26002, -10022, 154501, 10, -1, -54001, 625.0625,
                         3456064, -625.0625, 443.765625, 5763392, -10001, 0.625,
                         -498.453125, -95701, -38601, 58001, -625.0625, 20,
                         -33222, -0.0625, -0.15625, -10058, 81002, 1, -440008,
                         25201, -20002, 19401, -120501, 55001, -962.5625,
                         -3520064, -0.015625, 725.0625, -281.265625, 0.0625,
                         -9100864, 22401, 199.015625, 43501, 36501, -0.625,
                         -51001, 625.0625, -10, 34520, 22440, -168002, 10,
                         432008, -14801, 51262, -24601, 65501, -54001, 650.0625,
                         3456064, -1200.0625, 630.5625, 5760064, -10001,
                         -0.0625, -498.453125, -109601, -81701, 1, 75001, 10,
                         -1825.0625, 1, -14501, -18813, 87002, -794560, 27601,
                         -30402, 18401, -69401, -20, 99320, -1405.4375,
                         -6356480, 625.0625, -281.265625, -6566464, 26201,
                         209.390625, 91301, 36501, 10, -50057, 652.5, 1, 13501,
                         0.015625, -22201, -1, 138002, -432008, 10640, -36402,
                         10022, -65501, 2, 54001, -627.5, -3456064, 726.375,
                         -281.265625, -0.625, -8528832, 10601, 188.328125,
                         43501, 54001, -50001, 650.0625, 21501};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  // The proof is the dual ray, for the rows of the unscaled LP
  bool has_dual_ray = false;
  std::vector<double> ray(lp.num_row_);
  REQUIRE(highs.getDualRay(has_dual_ray, ray.data()) == HighsStatus::kOk);
  REQUIRE(has_dual_ray);
}

TEST_CASE("simplex-error-solve-again", "[highs_lp_solver]") {
  // The LP is infeasible. After presolve dual simplex gets to a singular basis
  // after one iteration on the unscaled LP, and the status was kSolveError.
  // Simplex hadn't claimed that the LP is infeasible, so the other algorithm
  // wasn't tried
  HighsLp lp;
  lp.num_col_ = 20;
  lp.num_row_ = 16;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, 0, -kHighsInf, 0, -kHighsInf, 0,
                   -kHighsInf, 0, -kHighsInf, 0, -kHighsInf, -kHighsInf,
                   -kHighsInf, 0, 0, 0, 0, -kHighsInf};
  lp.col_upper_ = {kHighsInf, 0, 0, kHighsInf, 0, kHighsInf, 0, kHighsInf, 0,
                   kHighsInf, 0, kHighsInf, 0, 0, 0, kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, 0};
  lp.row_lower_ = {500200, 1867999.5, 112635.5, -kHighsInf, -kHighsInf, 17510,
                   1005.5, 1000615, 1419, -kHighsInf, -kHighsInf, 15462,
                   1498.25, 2037500, 1401.5, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 14529, 13003.45, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf, 18067.25, 19052.75,
                   kHighsInf, kHighsInf, kHighsInf, kHighsInf, 33352130};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 15, 22, 29, 36, 43, 50, 57, 60, 67, 74,
                         81, 88, 95, 102, 109, 116};
  lp.a_matrix_.index_ = {0, 15, 1, 15, 2, 15, 2, 15, 3, 4, 5, 6, 7, 8, 15, 3, 4,
                         5, 6, 7, 8, 15, 3, 4, 5, 6, 7, 8, 15, 3, 4, 5, 6, 7, 8,
                         15, 3, 4, 5, 6, 7, 8, 15, 3, 4, 5, 6, 7, 8, 15, 3, 4,
                         5, 6, 7, 8, 15, 3, 4, 15, 9, 10, 11, 12, 13, 14, 15, 9,
                         10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9,
                         10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9,
                         10, 11, 12, 13, 14, 15, 9, 10, 11, 12, 13, 14, 15, 9,
                         10, 11, 12, 13, 14, 15};
  lp.a_matrix_.value_ = {1095044, 8767907, -201384, -213546, -1026132, -2096018,
                         1803556, 3654077, -17958, -18657, -10570, -1039,
                         -950385, -2605, -8396590, 2860, 2183, 2324, 175,
                         225372, 118, 2010019, -14699, -16188, -17111, -1210,
                         -1302276, -1898, -11639471, 8427, 8102, 17649, 1686,
                         1669753, 1861, 15043307, -4698, -2629, -5293, -258,
                         -519396, -516, -4659206, 14359, 9902, 17909, 801,
                         698954, 940, 6242231, -4141, -4423, -4610, -371,
                         -277070, -415, -2469935, -13286, -18579, 199183,
                         -13370, -17293, -9953, -891, -1729739, -1075,
                         -15461932, -17958, -18657, -10570, -1039, -950385,
                         -2605, -8424345, -12290, -18512, -25954, -1731,
                         -2076767, -1073, -18629248, 9045, 11233, 12470, 1288,
                         2000800, 1220, 17957313, 9473, 9167, 6184, 660,
                         1308260, 1237, 11708344, 15363, 8254, 11309, 1271,
                         1841991, 813, 16477345, 4698, 2629, 5293, 258, 519396,
                         516, 4648759, -13839, -19455, -13157, -1179, -1082372,
                         -905, -9634440};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kSimplexString);
  highs.setOptionValue("simplex_strategy", kSimplexStrategyDual);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
}

TEST_CASE("infeasibility-proof-perturbed-bounds", "[highs_lp_solver]") {
  // The sums of a 0/1 image along its columns, rows and both diagonals, with
  // one of them moved, so the LP is infeasible. Phase 1 of primal simplex gets
  // to an optimum under perturbed bounds, and its duals prove infeasibility.
  // They weren't tested before the perturbation was removed, which took more
  // iterations here than the limit, and never ended on larger LPs
  const HighsInt n = 7;
  const std::vector<std::string> image = {"1001111", "1110011", "1110110",
                                          "0111111", "1011111", "1100011",
                                          "0111111"};
  const HighsInt num_diagonal = 2 * n - 1;
  HighsLp lp;
  lp.num_col_ = n * n;
  lp.num_row_ = 2 * n + 2 * num_diagonal;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.row_lower_.assign(lp.num_row_, 0);
  for (HighsInt i = 0; i < n; i++) {
    for (HighsInt j = 0; j < n; j++) {
      const HighsInt down = n + i + j;
      const HighsInt up = n + num_diagonal + i - j + n - 1;
      for (const HighsInt row : {j, down, up, n + 2 * num_diagonal + i}) {
        lp.a_matrix_.index_.push_back(row);
        lp.a_matrix_.value_.push_back(1);
        lp.row_lower_[row] += image[i][j] - '0';
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
  }
  lp.row_lower_[2] += 1;
  lp.row_upper_ = lp.row_lower_;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  highs.setOptionValue("simplex_iteration_limit", 60);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
}

TEST_CASE("basis-factor-growth", "[highs_lp_solver]") {
  // Each pivot of these bases passes the threshold, but the entries of the last
  // column grow with each. In the first LP the duals missed the costs by 0.002,
  // and in the second the values of the variables missed the rows by 1
  struct Growth {
    HighsInt n;
    HighsInt coefficient;
    HighsInt tail;
    HighsInt data;
  };
  for (const Growth& growth : {Growth{19, 7, 3, 0}, Growth{20, 9, 2, 4}}) {
    const HighsInt n = growth.n;
    HighsLp lp;
    lp.num_col_ = n;
    lp.num_row_ = n;
    lp.col_lower_.assign(n, -kHighsInf);
    lp.col_upper_.assign(n, kHighsInf);
    lp.row_lower_.assign(n, 0);
    // The solution, and the duals of the rows
    std::vector<double> value(n);
    std::vector<double> dual(n);
    for (HighsInt i = 0; i < n; i++) {
      value[i] = ((7 + growth.data) * i) % 11 - 5;
      dual[i] = ((5 + growth.data) * i) % 13 - 6;
    }
    double objective = 0;
    for (HighsInt iCol = 0; iCol < n; iCol++) {
      double cost = 0;
      for (HighsInt iRow = 0; iRow < n; iRow++) {
        double coefficient = 0;
        if (iRow == iCol || iCol == n - 1) coefficient = 1;
        if (iRow == iCol + 1) coefficient = growth.coefficient;
        if (iRow == n - 1 && iCol == n - 1 - growth.tail) coefficient = 1;
        if (!coefficient) continue;
        lp.a_matrix_.index_.push_back(iRow);
        lp.a_matrix_.value_.push_back(coefficient);
        lp.row_lower_[iRow] += coefficient * value[iCol];
        cost += coefficient * dual[iRow];
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
      lp.col_cost_.push_back(cost);
      objective += cost * value[iCol];
    }
    lp.row_upper_ = lp.row_lower_;
    HighsBasis basis;
    basis.col_status.assign(n, HighsBasisStatus::kBasic);
    basis.row_status.assign(n, HighsBasisStatus::kLower);
    basis.valid = true;
    for (const HighsInt strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("presolve", kHighsOffString);
      highs.setOptionValue("simplex_strategy", strategy);
      REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
      REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(highs.getObjectiveValue() - objective) < 1e-6);
      for (HighsInt i = 0; i < n; i++) {
        REQUIRE(std::fabs(highs.getSolution().col_value[i] - value[i]) < 1e-6);
        REQUIRE(std::fabs(highs.getSolution().row_dual[i] - dual[i]) < 1e-6);
      }
    }
  }
}

TEST_CASE("dual-of-wrong-sign-times-range", "[highs_lp_solver]") {
  // The cost of the first column is within the dual feasibility tolerance of
  // zero, so simplex stopped with the column at zero. Over its range that cost
  // is worth 2e-5, where the objective is zero
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-2e-8, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1000, kHighsInf};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {2000};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  for (const HighsInt strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("simplex_strategy", strategy);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value + 2e-5) < 1e-9);
    // The user's tolerance is back
    REQUIRE(highs.getOptions().dual_feasibility_tolerance == 1e-7);
    REQUIRE(highs.getOptions().simplex_strategy == strategy);

    // The same as a maximisation
    REQUIRE(highs.clearSolver() == HighsStatus::kOk);
    REQUIRE(highs.changeColCost(0, 2e-8) == HighsStatus::kOk);
    REQUIRE(highs.changeColCost(1, -1) == HighsStatus::kOk);
    REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - 2e-5) < 1e-9);

    highs.resetGlobalScheduler(true);
  }
}

TEST_CASE("dual-of-wrong-sign-fallback", "[highs_lp_solver]") {
  // The cost of the first column is within the dual feasibility tolerance of
  // zero, but worth more than the optimality tolerance, so simplex goes on. If
  // that doesn't end optimal, the first solution stands, with the user's
  // options and a factor of its basis
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-2e-8, 1};
  lp.col_lower_ = {100, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {0};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  auto requireFirstSolution = [](Highs& highs, const double x) {
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getSolution().col_value[0] == x);
    REQUIRE(highs.getOptions().dual_feasibility_tolerance == 1e-7);
    HighsRanging ranging;
    REQUIRE(highs.getRanging(ranging) == HighsStatus::kOk);
    double kappa;
    REQUIRE(highs.getKappa(kappa) == HighsStatus::kOk);
  };
  for (const HighsInt strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("simplex_strategy", strategy);
    // Going on finds that the LP is unbounded. With a coefficient of 2^-10 the
    // LP is scaled, and the first solution isn't optimal for the scaled LP
    for (const double coefficient : {std::ldexp(1.0, -10), 1.0}) {
      lp.a_matrix_.value_[0] = coefficient;
      REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      requireFirstSolution(highs, 100);
    }

    // Going on takes a step, and may have none
    REQUIRE(highs.changeColBounds(0, 0, 1000) == HighsStatus::kOk);
    REQUIRE(highs.changeRowBounds(0, -kHighsInf, 2000) == HighsStatus::kOk);
    REQUIRE(highs.clearSolver() == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_iteration_limit", 0) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    requireFirstSolution(highs, 0);

    // A callback throws at each line of the log in turn, once what the solver
    // catches and once what it doesn't. If a solution is called optimal then it
    // is right, and the user's options are back
    highs.setOptionValue("simplex_iteration_limit", kHighsIInf);
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", false);
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelVerbose);
    HighsInt lines_left = kHighsIInf;
    bool thrown = false;
    bool caught_by_solver = false;
    highs.setCallback([&](int, const std::string&, const HighsCallbackOutput*,
                          HighsCallbackInput*, void*) {
      if (lines_left-- != 0) return;
      thrown = true;
      if (caught_by_solver) throw std::runtime_error("callback");
      throw 1;
    });
    highs.startCallback(kCallbackLogging);
    for (const bool unbounded : {false, true}) {
      lp.col_lower_[0] = unbounded ? 100 : 0;
      lp.col_upper_[0] = unbounded ? kHighsInf : 1000;
      const double x = unbounded ? 100 : 1000;
      for (const bool caught : {false, true}) {
        caught_by_solver = caught;
        thrown = true;
        for (HighsInt line = 0; thrown; line++) {
          REQUIRE(line < 1000);
          lines_left = kHighsIInf;
          REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
          lines_left = line;
          thrown = false;
          bool passed_on = false;
          try {
            highs.run();
          } catch (const int) {
            passed_on = true;
          } catch (const std::runtime_error&) {
            // Some lines are logged outside the solver
            passed_on = true;
          }
          lines_left = kHighsIInf;
          REQUIRE(highs.getOptions().dual_feasibility_tolerance == 1e-7);
          REQUIRE(highs.getOptions().simplex_strategy == strategy);
          REQUIRE(highs.getOptions().simplex_iteration_limit == kHighsIInf);
          if (passed_on ||
              highs.getModelStatus() != HighsModelStatus::kOptimal)
            continue;
          // Without the second solve, the first solution is at a lower bound
          const double value = highs.getSolution().col_value[0];
          REQUIRE((value == x || value == lp.col_lower_[0]));
          if (!thrown) REQUIRE(value == x);
        }
      }
    }
    lp.col_lower_[0] = 100;
    lp.col_upper_[0] = kHighsInf;

    highs.resetGlobalScheduler(true);
  }
}

TEST_CASE("dual-of-wrong-sign-without-side", "[highs_lp_solver]") {
  // The cost of x is within the dual feasibility tolerance of zero, and x has no
  // upper bound, so simplex stopped with x at zero. The row lets x rise only as
  // far as y - so by 0 or 1 at first - but y can follow it to 1e6, where the
  // objective is -0.05
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-5e-8, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, 1e6};
  lp.row_lower_ = {-kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, -1};
  for (const double first_step : {0.0, 1.0}) {
    lp.row_upper_ = {first_step};
    for (const HighsInt strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("presolve", kHighsOffString);
      highs.setOptionValue("solver", kSimplexString);
      highs.setOptionValue("simplex_strategy", strategy);
      REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(highs.getInfo().objective_function_value +
                        5e-8 * (1e6 + first_step)) < 1e-9);

      highs.resetGlobalScheduler(true);
    }
  }
}

TEST_CASE("simplex-after-exception", "[highs_lp_solver]") {
  // An exception ends a solve. The next one must still know whether the LP is
  // the user's own, and how far presolve has rounded it
  HighsLp lp;
  double optimum = 0;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kSimplexString);

  SECTION("the user's own LP") {
    // As in dual-of-wrong-sign-without-side. Simplex only goes on from x at
    // zero, where the objective is zero, if the LP is the user's own
    highs.setOptionValue("presolve", kHighsOffString);
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = {-5e-8, 0};
    lp.col_upper_ = {kHighsInf, 1e6};
    lp.row_lower_ = {-kHighsInf};
    lp.row_upper_ = {0};
    lp.a_matrix_.start_ = {0, 1, 2};
    lp.a_matrix_.index_ = {0, 0};
    lp.a_matrix_.value_ = {1, -1};
    optimum = -0.05;
  }

  SECTION("errors of presolve") {
    // As in infeasibility-proof-of-feasible-lp. Without the errors, what
    // presolve has rounded proves that the LP is infeasible
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.col_cost_ = {0, 0, 0, 0};
    lp.col_upper_.assign(4, kHighsInf);
    lp.row_lower_ = {-152, -kHighsInf, -127839.99981689453, -kHighsInf,
                     -kHighsInf};
    lp.row_upper_ = {-152, -4090879.9375, -127839.99981689453, 0, 6291456};
    lp.a_matrix_.start_ = {0, 4, 7, 10, 13};
    lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 1, 2, 4};
    lp.a_matrix_.value_ = {0.125, 48, 1.5, -0.5, 16, 0.5000014305114746, 0.25,
                           -0.15625, 96.00006103515625, 3, -32, -1, 48};
  }

  lp.col_lower_.assign(lp.num_col_, 0.0);
  highs.setOptionValue("simplex_callback_frequency", 1);
  // HiGHS catches the first two kinds of exception. The third leaves run()
  enum class Kind { kMemory, kError, kOther, kNone } kind = Kind::kNone;
  highs.setCallback(
      [](int callback_type, const std::string& message,
         const HighsCallbackOutput* data_out, HighsCallbackInput* data_in,
         void* user_callback_data) {
        Kind& kind = *static_cast<Kind*>(user_callback_data);
        const Kind thrown = kind;
        kind = Kind::kNone;
        if (thrown == Kind::kMemory) throw std::bad_alloc();
        if (thrown == Kind::kError) throw std::runtime_error("callback");
        if (thrown == Kind::kOther) throw 1;
      },
      &kind);
  for (const Kind next : {Kind::kMemory, Kind::kError, Kind::kOther}) {
    INFO("kind of exception " << static_cast<int>(next));
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    kind = next;
    highs.startCallback(kCallbackSimplexInterrupt);
    if (next == Kind::kOther)
      REQUIRE_THROWS_AS(highs.run(), int);
    else
      highs.run();
    REQUIRE(kind == Kind::kNone);
    highs.stopCallback(kCallbackSimplexInterrupt);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - optimum) <
            1e-9);
  }

  highs.resetGlobalScheduler(true);
}

TEST_CASE("dual-of-wrong-sign-on-ray", "[highs_lp_solver]") {
  // As above, but y has no upper bound, so the LP is unbounded. Its ray gains
  // less than the dual feasibility tolerance, and HiGHS still answers with the
  // first solution, x at zero. That is a known limit, so the status isn't
  // checked. Going on must not claim that there is no solution, and it must give
  // the iteration limit back
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-5e-8, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, -1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() != HighsModelStatus::kInfeasible);
  REQUIRE(highs.getOptions().simplex_iteration_limit == kHighsIInf);

  highs.resetGlobalScheduler(true);
}

TEST_CASE("ray-of-rounding", "[highs_lp_solver]") {
  // Nothing limits a step along (-44, 10813440, 5), and its costs of -9.2e9,
  // -5.5e9 and 1.5e10 cancel. In double precision they left a dual of 1.4e-6,
  // so primal simplex called the LP unbounded. HiGHS 1.16.1 does so too
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {209715200, -512, 2952790016.0};
  lp.col_lower_ = {-kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, 0};
  lp.row_upper_ = {0, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1};
  lp.a_matrix_.value_ = {62914560, -10485760, 256, -32, -23068672};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value) < 1e-6);

  // If the first column costs a third more, the LP is unbounded
  REQUIRE(highs.changeColCost(0, 279620266) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);

  // Three columns have to be equal. Together they cost -1/128, a smaller share
  // of their costs than rounding can be worth, but nothing is rounded here
  lp.col_cost_ = {8796093022207.9921875, -4398046511104, -4398046511104};
  lp.col_lower_ = {0, 0, 0};
  lp.row_lower_ = {0, 0};
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {1, -1, 1, -1};
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    highs.setOptionValue("presolve", presolve);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);
  }
  // The MIP solver has no other LP that simplex could judge afterwards
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  highs.setOptionValue("solver", kHighsChooseString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);

  highs.resetGlobalScheduler(true);
}

TEST_CASE("dual-of-wrong-sign-after-folding", "[highs_lp_solver]") {
  // Both LPs fold. The simplex solve from the unfolded solution stopped with a
  // dual of the wrong sign where the side that it needs is missing: at -3.77073
  // for the first LP, and at -37.907 for the second
  const std::vector<std::pair<std::string, double>> models = {
      {"wrong-sign-folded", -3.7705624764}, {"wrong-sign-hipo", -1277.7549496}};
  for (const auto& model : models) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.readModel(std::string(HIGHS_DIR) + "/check/instances/" +
                            model.first + ".mps") == HighsStatus::kOk);
    std::vector<std::string> solvers = {kHighsChooseString, kSimplexString,
                                        kIpxString};
#ifdef HIPO
    solvers.push_back(kHipoString);
#endif
    for (const std::string& solver : solvers) {
      REQUIRE(highs.setOptionValue("solver", solver) == HighsStatus::kOk);
      REQUIRE(highs.clearSolver() == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(highs.getInfo().objective_function_value -
                        model.second) < 1e-6 * std::fabs(model.second));
    }
    highs.resetGlobalScheduler(true);
  }
}

TEST_CASE("dual-of-wrong-sign-with-gap", "[highs_lp_solver]") {
  // Cut down from a gas network, with its optimal basis. Going on for a dual of
  // the wrong sign took no iteration, but gave back less accurate duals. Their
  // signs were fine, but the gap between the objectives of this LP was 3e-5, so
  // it ended "Unknown"
  const std::string file =
      std::string(HIGHS_DIR) + "/check/instances/wrong-sign-gap";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  REQUIRE(highs.readModel(file + ".mps") == HighsStatus::kOk);
  REQUIRE(highs.readBasis(file + ".bas") == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  const HighsInfo& info = highs.getInfo();
  REQUIRE(std::fabs(info.objective_function_value - 60914.55750557) < 1e-3);
  REQUIRE(info.primal_dual_objective_error <= 1e-7);

  highs.resetGlobalScheduler(true);
}

TEST_CASE("basic-slack-large-coefficients", "[highs_lp_solver]") {
  // The slack of the first row enters the basis in the only iteration. The
  // factor is updated for it, and a solve with that left a multiplier of about
  // 1e-13 on the row. The solution has zero there, but the refinement measured
  // the duals with the multiplier of the solve. With coefficients of 6.2e8,
  // they missed the costs by 6e-5
  const std::vector<std::vector<double>> matrix = {{6.2e8, 4.2e8, 1e8, 3.8e8},
                                                   {15, 24, 0, 0},
                                                   {80, 61, 96, 33},
                                                   {86, 94, 0, 30}};
  const HighsInt n = 4;
  HighsLp lp;
  lp.num_col_ = n;
  lp.num_row_ = n;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {6792359, 6952739, 3084272, 2272927};
  lp.col_lower_.assign(n, 0);
  lp.col_upper_.assign(n, kHighsInf);
  lp.row_lower_.assign(n, -kHighsInf);
  lp.row_upper_ = {5.654e10, 2094, 8116, 9676};
  for (HighsInt iCol = 0; iCol < n; iCol++) {
    for (HighsInt iRow = 0; iRow < n; iRow++) {
      if (!matrix[iRow][iCol]) continue;
      lp.a_matrix_.index_.push_back(iRow);
      lp.a_matrix_.value_.push_back(matrix[iRow][iCol]);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  }
  HighsBasis basis;
  basis.col_status.assign(n, HighsBasisStatus::kBasic);
  basis.row_status.assign(n, HighsBasisStatus::kUpper);
  basis.valid = true;
  for (const HighsInt strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("simplex_strategy", strategy);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getBasis().row_status[0] == HighsBasisStatus::kBasic);
    const HighsSolution& solution = highs.getSolution();
    for (HighsInt iCol = 0; iCol < n; iCol++) {
      HighsCDouble dual = lp.col_cost_[iCol];
      for (HighsInt iRow = 0; iRow < n; iRow++)
        dual -= HighsCDouble(matrix[iRow][iCol]) * solution.row_dual[iRow];
      REQUIRE(std::fabs(double(dual) - solution.col_dual[iCol]) < 1e-6);
    }
  }
}

TEST_CASE("objective-bound-nearly-singular-basis", "[highs_lp_solver]") {
  // The last two rows are nearly multiples of the first two. After a new bound
  // of the last column simplex gets to a basis that is nearly singular, where
  // the dual of a basic row was a large rounding error. HiGHS 1.16.1 then
  // claims that the optimum, 3737097, is above 4000000
  const double inf = kHighsInf;
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {-15, 0, -8, 1};
  lp.col_lower_ = {0, 1168, 0, 0};
  lp.col_upper_ = {900, 4000, 6, 5000000};
  lp.row_lower_ = {-262412047, -221340000, -inf, -inf};
  lp.row_upper_ = {inf, inf, -735033400.71514893, 207455315.36560574};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 13};
  lp.a_matrix_.index_ = {0, 1, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {89,
                         10,
                         -70,
                         -99,
                         4,
                         -59,
                         249.29485928821799,
                         28.010658346990787,
                         -196.07460342893552,
                         -70.3608,
                         -7.9057,
                         0.03,
                         55.339959474011501};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.changeColBounds(3, 0, 3750000) == HighsStatus::kOk);
  highs.setOptionValue("objective_bound", 4000000.0);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value - 3737097) < 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("simplex-singular-basis-again", "[highs_lp_solver]") {
  // The third, fourth and seventh equation nearly depend on each other, and one
  // of the bases on the way is singular. The dual simplex solver went back from
  // it, and then to it again, without end. No point violates the rows by less
  // than the tolerance, so any status but a limit will do
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 9;
  lp.col_cost_.assign(7, 0);
  lp.col_lower_ = {0, 0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1, kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1};
  lp.row_lower_ = {-48147663,    -465670, -151852337,   0,
                   -kHighsInf,   5.3e-05, 465670.37725, -kHighsInf,
                   192590652.013};
  lp.row_upper_ = {-48147663, -465670,      -151852337, 0,        11,
                   5.3e-05,   465670.37725, 1,          kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 5, 7, 8, 9, 12, 14};
  lp.a_matrix_.index_ = {3, 4, 5, 0, 8, 0, 2, 6, 1, 3, 5, 6, 0, 8};
  lp.a_matrix_.value_ = {40130,
                         5,
                         -240779.999947,
                         -160000000,
                         640000000.0065,
                         1,
                         -1,
                         1280000.00225,
                         1,
                         21440,
                         -128640,
                         0.375,
                         -40000000,
                         160000000.0065};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  highs.setOptionValue("primal_feasibility_tolerance", 1e-6);
  highs.setOptionValue("simplex_iteration_limit", 2000);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.run();
  REQUIRE(highs.getModelStatus() != HighsModelStatus::kIterationLimit);
}

TEST_CASE("primal-simplex-flips-without-end", "[highs_lp_solver]") {
  // Some columns are near 1e13 to 1e16, where a rounding error can exceed the
  // tolerance. A variable flipped from one bound to the other and back without
  // end, and a flip is neither a basis change nor an iteration
  const double inf = kHighsInf;
  const HighsBasisStatus lower = HighsBasisStatus::kLower;
  const HighsBasisStatus upper = HighsBasisStatus::kUpper;
  const HighsBasisStatus basic = HighsBasisStatus::kBasic;
  const auto solve = [](HighsLp& lp, const HighsBasis& start,
                        const HighsInt scale, const HighsInt seed) {
    lp.num_col_ = lp.col_cost_.size();
    lp.num_row_ = lp.row_lower_.size();
    HighsBasis basis = start;
    basis.valid = true;
    basis.alien = false;
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    highs.setOptionValue("simplex_scale_strategy", scale);
    highs.setOptionValue("random_seed", seed);
    highs.setOptionValue("primal_feasibility_tolerance", 1e-6);
    highs.setOptionValue("time_limit", 10.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    highs.run();
    if (highs.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(highs.getInfo().max_primal_infeasibility <= 1e-6);
    return std::make_pair(highs.getModelStatus(),
                          highs.getInfo().objective_function_value);
  };
  HighsLp lp;
  HighsBasis basis;

  // Once x1 has left the basis by the first row, the updated factor gives x2
  // with an error of 16 or more, and another one at each bound of x1. So x1
  // looked better at the other bound after each rebuild. A new factor gives the
  // right values, and the optimum is at x1 = 17
  lp.col_cost_ = {0, 0, -3};
  lp.col_lower_ = {700000000000050, 17, 23};
  lp.col_upper_ = {700000000000050, 32, 36};
  lp.row_lower_ = {4900000000000347, 97};
  lp.row_upper_ = {inf, 97};
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {7, -0.02, 4, 1};
  basis.col_status = {lower, basic, basic};
  basis.row_status = {upper, lower};
  auto result = solve(lp, basis, 0, 0);
  REQUIRE(result.first == HighsModelStatus::kOptimal);
  REQUIRE(result.second == Approx(-87));

  // Here x1 + x2 = 39 can't hold, and the flips go on with a new factor. So any
  // status without a claim will do as well
  lp.col_cost_ = {0, 3, 2};
  lp.col_lower_ = {700000000000001, 0, 4};
  lp.col_upper_ = {700000000000001, 1, 21};
  lp.row_lower_ = {-inf, 39};
  lp.row_upper_ = {4900000000000006, 39};
  lp.a_matrix_.value_ = {7, -0.02, 1, 1};
  basis.col_status = {lower, basic, lower};
  basis.row_status = {basic, upper};
  result = solve(lp, basis, 2, 0);
  REQUIRE((result.first == HighsModelStatus::kInfeasible ||
           result.first == HighsModelStatus::kUnknown));

  // The activity of the third row is at its side of 32000000000000396, which
  // the sum with the tolerance rounds back to. So the row didn't limit the
  // step, and the variable flipped back and forth without a rebuild. The LP is
  // feasible
  lp.col_cost_ = {0, 0, 1, -5, -2, 0};
  lp.col_lower_ = {8000000000000088, 9, 27, 10, -4, 27};
  lp.col_upper_ = {8000000000000090, 16, 45, 37, 6, 52};
  lp.row_lower_ = {40000000000000448, 81, 32000000000000392, 156};
  lp.row_upper_ = {inf, 94, 32000000000000396, 162};
  lp.a_matrix_.start_ = {0, 2, 6, 9, 10, 11, 12};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 2, 3, 0, 1, 3, 1, 2, 3};
  lp.a_matrix_.value_ = {5, 4, -0.05, -2, 4, 5, 0.01, 2, 2, 1, 1, 1};
  basis.col_status = {upper, lower, basic, lower, lower, upper};
  basis.row_status = {lower, basic, basic, basic};
  result = solve(lp, basis, 0, 25);
  REQUIRE((result.first == HighsModelStatus::kOptimal ||
           result.first == HighsModelStatus::kUnknown));

  // The flips led from phase 1 to phase 2 and back
  lp.col_cost_ = {0, 2, 0, 1, 0, 0, 0};
  lp.col_lower_ = {1000000000000033, 36, 21, 100000000000089, 16, -50, 31};
  lp.col_upper_ = {1000000000000036, 82, 27, 100000000000092, 46, 13, 64};
  lp.row_lower_ = {369, -7000000000000139, 7000000000000229, 9000000000000518};
  lp.row_upper_ = {375, -7000000000000126, inf, 9000000000000533};
  lp.a_matrix_.start_ = {0, 3, 4, 6, 6, 9, 10, 11};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 0, 2, 0, 1, 3, 1, 3};
  lp.a_matrix_.value_ = {-7, 7, 9, 5, -2, -0.007, 5, 3, 0.1, -0.02, 5};
  basis.col_status = {lower, basic, basic, upper, basic, upper, basic};
  basis.row_status = {lower, lower, lower, upper};
  result = solve(lp, basis, 2, 8);
  REQUIRE((result.first == HighsModelStatus::kOptimal ||
           result.first == HighsModelStatus::kUnknown));
}

TEST_CASE("infeasibility-proof-beside-taboo-row", "[highs_lp_solver]") {
  // The second row can't meet its side, and is a proof of that. But the first
  // row, which misses its side by more, claims infeasibility too. That claim has
  // no proof, since the second variable can meet the row, although its pivot is
  // too small. HiGHS 1.16.1 made the first row taboo, found the proof in the
  // second one, and ended with an unknown status all the same
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1, -1, -1};
  lp.col_lower_ = {1, 0, 0, 0};
  lp.col_upper_ = {1, kHighsInf, 1, 1};
  lp.row_lower_ = {1000100, 3};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {1000000, 0.0001, 1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("simplex_strategy", kSimplexStrategyDual);
  highs.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
}

TEST_CASE("infeasibility-proof-of-feasible-lp", "[highs_lp_solver]") {
  // Feasible LPs whose rows a small multiple of rounding errors shows to be
  // infeasible. HiGHS 1.16.1 took each for a proof
  HighsLp lp;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kSimplexString);

  SECTION("errors of presolve") {
    // Presolve leaves two rows, whose sides it has rounded. The gap of the
    // proof is what the rounding is worth
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.col_cost_ = {0, 0, 0, 0};
    lp.row_lower_ = {-152, -kHighsInf, -127839.99981689453, -kHighsInf,
                     -kHighsInf};
    lp.row_upper_ = {-152, -4090879.9375, -127839.99981689453, 0, 6291456};
    lp.a_matrix_.start_ = {0, 4, 7, 10, 13};
    lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 1, 2, 4};
    lp.a_matrix_.value_ = {0.125, 48, 1.5, -0.5, 16, 0.5000014305114746, 0.25,
                           -0.15625, 96.00006103515625, 3, -32, -1, 48};
  }

  SECTION("column that needs more than the large value") {
    // The proof has a coefficient left of a column without an upper bound. It
    // counted at 1e10, but the rows ask for a value of 3e10
    highs.setOptionValue("presolve", kHighsOffString);
    lp.num_col_ = 7;
    lp.num_row_ = 10;
    lp.col_cost_ = {0, 0, 0, 0, -1568.6015625, -193.28125, 0};
    lp.row_lower_ = {-kHighsInf,         11789.296875,  110338386594.89062,
                     -188286357654.0,    216,           63772920,
                     -kHighsInf,         -2324522934.0, 564922988429.9766,
                     -kHighsInf};
    lp.row_upper_ = {-100620144, kHighsInf, kHighsInf, kHighsInf, 216, 63772920,
                     507829292267.90625, kHighsInf, 564922988429.9766,
                     578744169.75};
    lp.a_matrix_.start_ = {0, 2, 4, 6, 11, 13, 16, 20};
    lp.a_matrix_.index_ = {0, 4, 1, 9, 0, 8, 0, 1, 5, 6,
                           9, 2, 6, 7, 8, 9, 2, 3, 6, 8};
    lp.a_matrix_.value_ = {-24,  8,     -6,          2.25, 24,
                           6,    -64,   0.015625,    40,   16,
                           -1.5, 1,     56,          -2,   0.0546875,
                           0.5,  3.515625, -6,       16.15625, 18};
  }

  lp.col_lower_.assign(lp.num_col_, 0.0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
}

TEST_CASE("folded-lp", "[highs_lp_solver]") {
  // Machines that are all alike make four products, and work overtime beyond a
  // capacity of 10. The LP folds to one machine and is solved in that way first
  const HighsInt num_machine = 50;
  const std::vector<double> demand = {100, 90, 80, 70};
  const HighsInt num_product = demand.size();
  HighsLp lp;
  lp.num_col_ = num_machine * (num_product + 1);
  lp.num_row_ = num_machine + num_product;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  for (HighsInt machine = 0; machine < num_machine; machine++) {
    for (HighsInt product = 0; product < num_product; product++) {
      // the work is the number of the product, and so is the cost
      lp.col_cost_.push_back(product + 1);
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(),
                                 {machine, num_machine + product});
      lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(),
                                 {product + 1.0, 1.0});
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
    lp.col_cost_.push_back(3);
    lp.a_matrix_.index_.push_back(machine);
    lp.a_matrix_.value_.push_back(-1);
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  }
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_.assign(num_machine, -kHighsInf);
  lp.row_lower_.insert(lp.row_lower_.end(), demand.begin(), demand.end());
  lp.row_upper_.assign(num_machine, 10);
  lp.row_upper_.insert(lp.row_upper_.end(), num_product, kHighsInf);
  // 800 units of work, of which 300 are overtime
  const double optimal_objective = 800 + 3 * 300;

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const HighsInfo& info = h.getInfo();
  SECTION("optimal") {
    for (const ObjSense sense : {ObjSense::kMinimize, ObjSense::kMaximize}) {
      if (sense == ObjSense::kMaximize)
        for (double& cost : lp.col_cost_) cost = -cost;
      lp.sense_ = sense;
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("solver", kSimplexString) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      const HighsInt num_iteration = info.simplex_iteration_count;

      REQUIRE(h.clearSolver() == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("solver", kHighsChooseString) ==
              HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(info.objective_function_value -
                        HighsInt(sense) * optimal_objective) <= 1e-6);
      REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
      REQUIRE(info.dual_solution_status == kSolutionStatusFeasible);
      REQUIRE(info.primal_dual_objective_error <= 1e-9);
      REQUIRE(10 * info.simplex_iteration_count <= num_iteration);
      // The basis is an optimal one of the LP itself
      REQUIRE(h.getBasis().valid);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(info.simplex_iteration_count == 0);
    }
  }
  SECTION("ipm") {
    // A named IPM solves the folded LP, and without crossover the unfolded
    // point is the solution
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("solver", kIpmString) == HighsStatus::kOk);
    for (const std::string& crossover : {kHighsOnString, kHighsOffString}) {
      REQUIRE(h.setOptionValue("run_crossover", crossover) == HighsStatus::kOk);
      for (const bool folding : {false, true}) {
        REQUIRE(h.clearSolver() == HighsStatus::kOk);
        REQUIRE(h.setOptionValue("lp_folding", folding) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
        REQUIRE(info.dual_solution_status == kSolutionStatusFeasible);
        REQUIRE(h.getBasis().valid == (crossover == kHighsOnString));
        REQUIRE(h.getSolution().col_value.size() == size_t(lp.num_col_));
        REQUIRE(h.getSolution().row_dual.size() == size_t(lp.num_row_));
        REQUIRE(std::fabs(info.objective_function_value - optimal_objective) <=
                1e-6 * optimal_objective);
        if (folding && crossover == kHighsOffString) {
          // Machines that are alike do the same
          const std::vector<double>& x = h.getSolution().col_value;
          for (HighsInt col = num_product + 1; col < lp.num_col_; col++)
            REQUIRE(x[col] == x[col - num_product - 1]);
        }
      }
    }
  }
  SECTION("free rows") {
    lp.row_lower_.assign(lp.num_row_, -kHighsInf);
    lp.row_upper_.assign(lp.num_row_, kHighsInf);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(info.objective_function_value == 0);
    REQUIRE(h.getBasis().valid);
  }
  SECTION("infeasible") {
    for (HighsInt machine = 0; machine < num_machine; machine++)
      lp.col_upper_[machine * (num_product + 1) + num_product] = 1;
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    bool has_ray = false;
    std::vector<double> ray(lp.num_row_);
    REQUIRE(h.getDualRay(has_ray, ray.data()) == HighsStatus::kOk);
    REQUIRE(has_ray);
  }
  SECTION("unbounded") {
    for (HighsInt machine = 0; machine < num_machine; machine++)
      lp.col_cost_[machine * (num_product + 1) + num_product] = -1;
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
    bool has_ray = false;
    std::vector<double> ray(lp.num_col_);
    REQUIRE(h.getPrimalRay(has_ray, ray.data()) == HighsStatus::kOk);
    REQUIRE(has_ray);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("folded-lp-equal-codes", "[highs_lp_solver]") {
  // The search for classes takes 2^-19 and 2^42 as the same number. This LP was
  // folded to one row and one column, and ended as optimal at 0
  const double tiny = std::ldexp(1.0, -19);
  const double huge = std::ldexp(1.0, 42);
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 10;
  lp.col_cost_.assign(5, -2);
  lp.col_lower_.assign(5, 0);
  lp.col_upper_.assign(5, 5);
  lp.row_lower_.assign(10, -kHighsInf);
  lp.row_upper_.assign(10, 1);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  // Five of the rows are empty
  lp.a_matrix_.start_ = {0, 5, 10, 15, 15, 20, 20, 25, 25, 25, 25};
  for (HighsInt row = 0; row < 5; row++)
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {0, 1, 2, 3, 4});
  lp.a_matrix_.value_ = {-tiny, tiny,  tiny,  huge,  tiny,   // row 0
                         huge,  tiny,  tiny,  -tiny, huge,   // row 1
                         tiny,  tiny,  huge,  tiny,  -tiny,  // row 2
                         huge,  -huge, huge,  tiny,  tiny,   // row 4
                         tiny,  tiny,  -tiny, tiny,  tiny};  // row 6
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 10) < 1e-6);
}

TEST_CASE("folded-lp-slightly-infeasible", "[highs_lp_solver]") {
  // Six blocks with x = -3, y <= 0 and -x - y <= 11 share a row
  //   sum x + 64 sum y - 4096 sum z >= -40978 + 2^-15  with five z = 2
  // that misses its side by at least 2^-15. That is above the tolerance, but
  // only 1e-9 of the terms of the row. Presolve sees it in the LP as it is, and
  // the answer has to be the same if the LP folds
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::vector<HighsInt> index;
  std::vector<double> value;
  auto addCol = [&](double cost, double lower, double upper, double entry) {
    index.push_back(h.getNumCol());
    value.push_back(entry);
    REQUIRE(h.addCol(cost, lower, upper, 0, nullptr, nullptr) ==
            HighsStatus::kOk);
  };
  const std::vector<double> ones = {-1, -1};
  for (HighsInt block = 0; block < 6; block++) {
    addCol(0, -3, -3, 1);
    addCol(-1, -kHighsInf, 0, 64);
    REQUIRE(h.addRow(-kHighsInf, 11, 2, index.data() + 2 * block,
                     ones.data()) == HighsStatus::kOk);
  }
  for (HighsInt k = 0; k < 5; k++) addCol(1, 2, 2, -4096);
  REQUIRE(h.addRow(-40978 + std::ldexp(1.0, -15), kHighsInf, index.size(),
                   index.data(), value.data()) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("solver", kIpmString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
          HighsStatus::kOk);
  for (const bool folding : {false, true}) {
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("lp_folding", folding) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    REQUIRE(h.getInfo().objective_function_value == 0);
  }
}

TEST_CASE("folded-lp-bad-finish", "[highs_lp_solver]") {
  // Both LPs fold, and the simplex solve from the unfolded solution went wrong.
  // It ended as optimal at -1.8 for the first and as infeasible for the second,
  // so the LP itself has to be solved. The first has its optimum where every
  // column with a cost is at its bound
  for (const std::string& model :
       {"folded-lp-wrong-optimum", "folded-lp-no-optimum"}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                        ".mps") == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("lp_folding", false) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    const double objective = h.getInfo().objective_function_value;
    if (model == "folded-lp-wrong-optimum")
      REQUIRE(std::fabs(objective + 5) < 1e-6);
    REQUIRE(h.setOptionValue("lp_folding", true) == HighsStatus::kOk);
    for (const std::string& solver : {kHighsChooseString, kIpxString}) {
      REQUIRE(h.setOptionValue("solver", solver) == HighsStatus::kOk);
      REQUIRE(h.clearSolver() == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
              1e-6 * std::fabs(objective));
    }
  }
}

TEST_CASE("folded-lp-after-simplex", "[highs_lp_solver]") {
  // Four copies of an LP that presolve doesn't reduce. Simplex solves the LP
  // itself first. A new solve without a basis folds it, and mustn't start from
  // the factor of the larger LP
  const HighsInt num_copy = 4;
  const std::vector<double> value = {3, 1, 2, 2, 3, 1, 1, 2, 3};
  HighsLp lp;
  for (HighsInt copy = 0; copy < num_copy; copy++) {
    lp.col_cost_.insert(lp.col_cost_.end(), {-4, -5, -6});
    lp.row_upper_.insert(lp.row_upper_.end(), {10, 12, 11});
    for (HighsInt col = 0; col < 3; col++) {
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(),
                                 {3 * copy, 3 * copy + 1, 3 * copy + 2});
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), value.begin(),
                               value.end());
  }
  lp.num_col_ = 3 * num_copy;
  lp.num_row_ = 3 * num_copy;
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_.assign(lp.num_row_, -kHighsInf);
  // Each copy is optimal at (7, 13, 13) / 6
  const double optimal_objective = num_copy * -28.5;
  for (const std::string& solver : {kHighsChooseString, kIpxString}) {
    for (const std::string& crossover : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("run_crossover", crossover) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("solver", kSimplexString) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      // This drops the solution, but not the simplex data
      REQUIRE(h.changeColCost(0, lp.col_cost_[0]) == HighsStatus::kOk);
      REQUIRE(h.setBasis() == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("solver", solver) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        optimal_objective) < 1e-5);
    }
  }
}
