#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "presolve/HPresolve.h"
#include "presolve/HighsColumnMerging.h"
#include "presolve/HighsSymmetry.h"

const bool dev_run = false;

const std::vector<std::string> solvers{kHighsChooseString, kPdlpString,
                                       kHiPdlpString, kIpxString
#ifdef HIPO
                                       ,
                                       kHipoString
#endif
};

void testAllLpSolversCrossoverOption(
    Highs& highs, const HighsModelStatus require_model_status,
    const std::string& run_crossover, const bool write_solution = false) {
  for (auto& solver : solvers) {
    if (dev_run) {
      std::string text = "Running with solver = \"" + solver +
                         "\" and run_crossover = \"" + run_crossover + "\"";
      highsPrintStringAsHeading(text);
    }
    highs.clearSolver();
    highs.setOptionValue(kSolverString, solver);
    highs.setOptionValue("run_crossover", run_crossover);
    HighsStatus status = highs.run();
    REQUIRE(status == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == require_model_status);
    if (dev_run && write_solution) highs.writeSolution("", 1);
  }
}

void testAllLpSolversCrossoverOn(Highs& highs,
                                 const HighsModelStatus require_model_status,
                                 const bool write_solution = false) {
  testAllLpSolversCrossoverOption(highs, require_model_status, kHighsOnString);
}

void testAllLpSolversCrossoverChoose(
    Highs& highs, const HighsModelStatus require_model_status,
    const bool write_solution = false) {
  testAllLpSolversCrossoverOption(highs, require_model_status,
                                  kHighsChooseString);
}

bool hasBasisPostsolve(const std::string& solver) {
  if (solver == kPdlpString || solver == kHiPdlpString) return false;
  return true;
}

bool doubleEqual(const double v0, const double v1) {
  return std::fabs(v0 - v1) < 1e-8;
}

void presolveSolvePostsolve(const std::string& model_file,
                            const bool solve_relaxation = false);

void debugPrimalDualPresolve(const HighsLp& lp, const bool reduces_to_empty,
                             HighsOptions& options);

TEST_CASE("presolve-solve-postsolve-lp", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  presolveSolvePostsolve(model_file);
}

TEST_CASE("postsolve-no-basis", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/afiro.mps";
  highs.readModel(model_file);
  highs.run();
  const double objective_function_value =
      highs.getInfo().objective_function_value;
  highs.clearSolver();
  highs.presolve();
  HighsLp presolved_lp = highs.getPresolvedLp();
  Highs highs1;
  highs1.setOptionValue("output_flag", dev_run);
  if (dev_run)
    printf("presolved_lp.integrality_.size() = %d\n",
           int(presolved_lp.integrality_.size()));
  presolved_lp.integrality_.clear();
  highs1.setOptionValue("presolve", kHighsOffString);
  highs1.passModel(presolved_lp);
  highs1.run();
  HighsSolution solution = highs1.getSolution();
  HighsStatus status;
  for (HighsInt k = 0; k < 2; k++) {
    if (dev_run)
      printf(
          "Calling highs.postsolve(solution) with solution.col_value.size() = "
          "%d solution.col_dual.size() = %d\n",
          int(solution.col_value.size()), int(solution.col_dual.size()));
    status = highs.postsolve(solution);
    if (k == 0) {
      // With dual values, optimality can be identified
      REQUIRE(status == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    } else {
      // Without dual values, optimality can't be identified
      REQUIRE(status == HighsStatus::kWarning);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnknown);
    }
    REQUIRE(std::fabs(highs.getInfo().objective_function_value -
                      objective_function_value) <=
            1e-8 * std::max(1.0, std::fabs(objective_function_value)));
    // Compare the primal solution for the reduced and original problem
    HighsSolution postsolve_solution = highs.getSolution();
    const HighsInt* original_col_indices = highs.getPresolveOrigColsIndex();
    //    const HighsInt* original_row_indices =
    //    highs.getPresolveOrigRowsIndex();
    if (dev_run)
      printf(
          "Presolved model   Original model\n"
          "Col      Primal  Col      Primal\n");
    for (HighsInt iCol = 0; iCol < presolved_lp.num_col_; iCol++) {
      HighsInt original_iCol = original_col_indices[iCol];
      // Skip columns added by presolve (e.g. FME objective reformulation)
      if (original_iCol >= highs.getNumCol()) continue;
      if (dev_run)
        printf("%3d %11.5g  %3d %11.5g\n", int(iCol), solution.col_value[iCol],
               int(original_iCol), postsolve_solution.col_value[original_iCol]);
      REQUIRE(doubleEqual(solution.col_value[iCol],
                          postsolve_solution.col_value[original_iCol]));
    }
    solution.dual_valid = false;
    solution.col_dual.clear();
    solution.row_dual.clear();
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-solve-postsolve-mip", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  presolveSolvePostsolve(model_file);
}

TEST_CASE("presolve-solve-postsolve-relaxation", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  presolveSolvePostsolve(model_file, true);
}

TEST_CASE("presolve", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  // Make sure that an empty LP returns kNotReduced
  const HighsModel& presolved_model = highs.getPresolvedModel();
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kNotReduced);

  std::string model_file;
  model_file = std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);
  REQUIRE(!presolved_model.isEmpty());

  model_file = std::string(HIGHS_DIR) + "/check/instances/gas11.mps";
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kUnboundedOrInfeasible);
  REQUIRE(presolved_model.isEmpty());

  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  SpecialLps special_lps;

  special_lps.scipLpi3Lp(lp, require_model_status);
  highs.passModel(lp);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kInfeasible);
  REQUIRE(highs.getModelStatus() == require_model_status);
  REQUIRE(presolved_model.isEmpty());

  special_lps.distillationLp(lp, require_model_status, optimal_objective);
  // Have to set matrix dimensions to match presolved_model.lp_
  lp.setMatrixDimensions();
  highs.passModel(lp);
  // Disable Fourier-Motzkin so this LP is not reduced
  highs.setOptionValue("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(lp.equalButForNames(presolved_model.lp_));
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kNotReduced);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kNotset);
  REQUIRE(!presolved_model.isEmpty());
  highs.setOptionValue("presolve_rule_off", 0);

  special_lps.primalDualInfeasible1Lp(lp, require_model_status);
  highs.passModel(lp);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kInfeasible);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(presolved_model.isEmpty());
}

TEST_CASE("empty-row", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-7.0, -6.0, -5.0};
  lp.col_lower_ = {-73.0, -83.0, -94.0};
  lp.col_upper_ = {62.0, 96.0, 62.0};
  lp.row_lower_ = {-19.0};
  lp.row_upper_ = {11.0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 0};
  // LP has empty constraint matrix so doesn't need to be presolved,
  // and shouldn't be since this would cause vacuous null pointer
  // operation in util/HighsMatrixSlice.h (see #1531)
  highs.passModel(lp);
  highs.run();
  const HighsSolution& solution = highs.getSolution();
  const HighsBasis& basis = highs.getBasis();
  REQUIRE(HighsInt(solution.row_value.size()) == lp.num_row_);
  REQUIRE(HighsInt(basis.row_status.size()) == lp.num_row_);

  highs.resetThreadScheduler(true);
}

void presolveSolvePostsolve(const std::string& model_file,
                            const bool solve_relaxation) {
  Highs highs0;
  Highs highs1;
  highs0.setOptionValue("output_flag", dev_run);
  highs1.setOptionValue("output_flag", dev_run);
  HighsStatus return_status;
  highs0.readModel(model_file);
  highs0.setOptionValue("solve_relaxation", solve_relaxation);
  return_status = highs0.presolve();
  REQUIRE(return_status == HighsStatus::kOk);
  HighsPresolveStatus model_presolve_status = highs0.getModelPresolveStatus();
  if (model_presolve_status == HighsPresolveStatus::kTimeout) {
    if (dev_run)
      printf("Presolve timeout: return status = %d\n", (int)return_status);
  }
  REQUIRE(model_presolve_status != HighsPresolveStatus::kUnboundedOrInfeasible);
  HighsLp lp = highs0.getPresolvedLp();
  const bool use_mip_solver = lp.isMip() && !solve_relaxation;
  for (auto& solver : solvers) {
    // This tests basis postsolve, so ensure that we skip solvers that
    // don't have crossover
    if (!hasBasisPostsolve(solver)) continue;
    highs1.passModel(lp);
    highs1.setOptionValue("solve_relaxation", solve_relaxation);
    highs1.setOptionValue("presolve", kHighsOffString);
    if (!use_mip_solver) highs1.setOptionValue(kSolverString, solver);
    highs1.run();
    REQUIRE(highs1.getModelStatus() == HighsModelStatus::kOptimal);
    HighsSolution solution = highs1.getSolution();
    const double objective_value = highs1.getInfo().objective_function_value;
    if (use_mip_solver) {
      return_status = highs0.postsolve(solution);
      REQUIRE(return_status == HighsStatus::kWarning);
      HighsModelStatus model_status = highs0.getModelStatus();
      REQUIRE(model_status == HighsModelStatus::kUnknown);
      const double dl_objective_value = std::fabs(
          highs0.getInfo().objective_function_value - objective_value);
      REQUIRE(dl_objective_value < 1e-9);
      REQUIRE(highs0.getInfo().primal_solution_status ==
              kSolutionStatusFeasible);
      double mip_feasibility_tolerance;
      highs0.getOptionValue("mip_feasibility_tolerance",
                            mip_feasibility_tolerance);
      REQUIRE(highs0.getInfo().max_integrality_violation <=
              mip_feasibility_tolerance);
      break;
    } else {
      HighsBasis basis = highs1.getBasis();
      REQUIRE(basis.valid);
      return_status = highs0.postsolve(solution, basis);
      REQUIRE(return_status == HighsStatus::kOk);
      HighsModelStatus model_status = highs0.getModelStatus();
      REQUIRE(model_status == HighsModelStatus::kOptimal);
      REQUIRE(highs0.getInfo().simplex_iteration_count <= 0);
    }
  }

  highs1.resetThreadScheduler(true);
}

HighsStatus zeroCostColSing() {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;

  //  lp.a_matrix_.start_.push_back(0); // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(1);
  lp.a_matrix_.start_.push_back(2);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.value_.push_back(0.5);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.value_.push_back(0.5);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.row_lower_.push_back(0.1);
  lp.row_upper_.push_back(0.9);

  lp.col_cost_.push_back(0);
  lp.col_cost_.push_back(1);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  assert(status == HighsStatus::kOk);

  status = highs.run();

  highs.resetThreadScheduler(true);

  return status;
}

// handled by doubleton equality
HighsStatus colSingDoubletonEquality() {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;

  //  lp.a_matrix_.start_.push_back(0); // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(2);
  lp.a_matrix_.start_.push_back(3);
  lp.a_matrix_.start_.push_back(4);
  lp.a_matrix_.start_.push_back(5);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.index_.push_back(1);

  lp.a_matrix_.value_.push_back(0.5);
  lp.a_matrix_.value_.push_back(0.5);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);
  lp.col_upper_.push_back(1);

  lp.row_lower_.push_back(1);
  lp.row_upper_.push_back(1);

  lp.row_lower_.push_back(0);
  lp.row_upper_.push_back(1);

  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(2);
  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(1);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  assert(status == HighsStatus::kOk);

  status = highs.run();

  highs.resetThreadScheduler(true);

  return status;
}

HighsStatus colSingDoubletonInequality() {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;

  //  lp.a_matrix_.start_.push_back(0); // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(2);
  lp.a_matrix_.start_.push_back(3);
  lp.a_matrix_.start_.push_back(4);
  lp.a_matrix_.start_.push_back(5);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.index_.push_back(1);

  lp.a_matrix_.value_.push_back(0.5);
  lp.a_matrix_.value_.push_back(0.5);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);
  lp.col_upper_.push_back(1);

  lp.row_lower_.push_back(0);
  lp.row_upper_.push_back(1);

  lp.row_lower_.push_back(0);
  lp.row_upper_.push_back(1);

  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(2);
  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(1);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  assert(status == HighsStatus::kOk);

  status = highs.run();

  highs.resetThreadScheduler(true);

  return status;
}

// handled by doubleton equality
HighsStatus twoColSingDoubletonEquality() {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;

  //  lp.a_matrix_.start_.push_back(0); // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(1);
  lp.a_matrix_.start_.push_back(2);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(0);

  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.row_lower_.push_back(1);
  lp.row_upper_.push_back(1);

  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(2);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  assert(status == HighsStatus::kOk);

  status = highs.run();

  highs.resetThreadScheduler(true);

  return status;
}

// handled by special case.
HighsStatus twoColSingDoubletonInequality() {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;

  //  lp.a_matrix_.start_.push_back(0); // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(1);
  lp.a_matrix_.start_.push_back(2);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.index_.push_back(0);

  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.value_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.col_lower_.push_back(0);
  lp.col_upper_.push_back(1);

  lp.row_lower_.push_back(0);
  lp.row_upper_.push_back(1);

  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(2);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  assert(status == HighsStatus::kOk);

  highs.run();
  status = highs.run();

  highs.resetThreadScheduler(true);

  return status;
}

// No commas in test case name.
TEST_CASE("zero-cost", "[highs_test_presolve]") {
  if (dev_run) std::cout << "Presolve 1." << std::endl;
  HighsStatus status = zeroCostColSing();
  std::string str = highsStatusToString(status);
  CHECK(str == "OK");
}

TEST_CASE("col-sing-doubleton-eq", "[highs_test_presolve]") {
  if (dev_run) std::cout << "Presolve 2." << std::endl;
  HighsStatus status = colSingDoubletonEquality();
  std::string str = highsStatusToString(status);
  CHECK(str == "OK");
}

TEST_CASE("col-sing-doubleton-ineq", "[highs_test_presolve]") {
  if (dev_run) std::cout << "Presolve 3." << std::endl;
  HighsStatus status = colSingDoubletonInequality();
  std::string str = highsStatusToString(status);
  CHECK(str == "OK");
}

TEST_CASE("two-col-sing-doubleton-eq", "[highs_test_presolve]") {
  if (dev_run) std::cout << "Presolve 4." << std::endl;
  HighsStatus status = twoColSingDoubletonEquality();
  std::string str = highsStatusToString(status);
  CHECK(str == "OK");
}

TEST_CASE("two-col-sing-doubleton-ineq", "[highs_test_presolve]") {
  if (dev_run) std::cout << "Presolve 5." << std::endl;
  HighsStatus status = twoColSingDoubletonInequality();
  std::string str = highsStatusToString(status);
  REQUIRE(str == "OK");
}

TEST_CASE("presolve-issue-425", "[highs_test_presolve]") {
  if (dev_run) {
    std::cout << std::endl;
    std::cout << "Presolve issue 425." << std::endl;
  }
  // Infeasible LP
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;

  //  lp.a_matrix_.start_.push_back(0);  // NB Initial HighsLp::a_matrix has
  //  start_[0]=0;
  lp.a_matrix_.start_.push_back(3);
  lp.a_matrix_.start_.push_back(5);
  lp.a_matrix_.start_.push_back(6);
  lp.a_matrix_.start_.push_back(7);

  lp.a_matrix_.index_.push_back(0);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.index_.push_back(2);
  lp.a_matrix_.value_.push_back(1);
  lp.a_matrix_.index_.push_back(3);
  lp.a_matrix_.value_.push_back(1);

  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.value_.push_back(2);
  lp.a_matrix_.index_.push_back(3);
  lp.a_matrix_.value_.push_back(1);

  lp.a_matrix_.index_.push_back(3);
  lp.a_matrix_.value_.push_back(1);

  lp.a_matrix_.index_.push_back(3);
  lp.a_matrix_.value_.push_back(1);

  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);

  std::vector<double> b{1, 2, 2, 4};
  lp.row_lower_ = b;
  lp.row_upper_ = b;

  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(1);
  lp.col_cost_.push_back(2);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsStatus status = highs.passModel(lp);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("postsolve-reduced-to-empty", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // Read MIP model "egout"
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/egout.mps";
  highs.readModel(model_file);

  // Turn into LP
  std::vector<HighsInt> vars(highs.getNumCol(), 1);
  std::vector<HighsVarType> integral(highs.getNumCol(),
                                     HighsVarType::kContinuous);
  highs.changeColsIntegrality(vars.data(), integral.data());

  // Presolve
  HighsStatus presolveStatus = highs.presolve();
  REQUIRE(presolveStatus == HighsStatus::kOk);

  // Presolve reduced the problem to empty
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kReducedToEmpty);

  // Set up empty solution
  HighsSolution hsol = HighsSolution();
  hsol.value_valid = true;
  hsol.dual_valid = true;

  // Postsolve solution
  HighsStatus postsolveStatus = highs.postsolve(hsol);
  REQUIRE(postsolveStatus == HighsStatus::kOk);

  // Postsolved solution should be feasible / optimal
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().num_primal_infeasibilities == 0);
  REQUIRE(highs.getInfo().num_dual_infeasibilities == 0);
}

TEST_CASE("write-presolved-model", "[highs_test_presolve]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string presolved_model_file = test_name + ".mps";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/afiro.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);
  highs.presolve();
  highs.writePresolvedModel(presolved_model_file);
  // Read and solve the presolved model using a new Highs instance
  Highs highs1;
  highs1.setOptionValue("output_flag", dev_run);
  highs1.readModel(presolved_model_file);
  highs1.run();
  // Extract the optimal solution and basis
  HighsSolution solution = highs1.getSolution();
  HighsBasis basis = highs1.getBasis();
  // Perform postsolve using the optimal solution and basis for the
  // presolved model
  highs.postsolve(solution, basis);
  // The solution should be optimal, so no solver is run, and
  // simplex_iteration_count is -1
  REQUIRE(highs.getInfo().simplex_iteration_count == -1);
  std::remove(presolved_model_file.c_str());

  highs1.resetThreadScheduler(true);
}

TEST_CASE("presolve-issue-2095", "[highs_test_presolve]") {
  // Exposed a segfault in presolve
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2095.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-only-at-root", "[highs_test_presolve]") {
  std::string model_file = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // Allow only presolve at root node
  highs.setOptionValue("mip_root_presolve_only", true);
  highs.readModel(model_file);
  REQUIRE(highs.run() == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("lifting-for-probing", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/gesa2.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // Enable lifting for probing
  highs.setOptionValue("mip_lifting_for_probing", 1);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
}

TEST_CASE("presolve-issue-2388", "[highs_test_presolve]") {
  // Exposed incorrectly declaring infeasibility in MIP presolve
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2388.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kReducedToEmpty);
}

TEST_CASE("presolve-issue-2402", "[highs_test_presolve]") {
  // Exposed incorrectly declaring optimal when infeasible due to bug
  // in MIP presolve
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2402.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kInfeasible);
}

TEST_CASE("presolve-issue-2446", "[highs_test_presolve]") {
  // Exposed incorrectly declaring infeasibility in MIP presolve
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2446.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);
}

TEST_CASE("presolve-solve-postsolve-no-col-dual", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/afiro.mps";
  highs.readModel(model_file);
  highs.presolve();
  HighsLp presolved_lp = highs.getPresolvedLp();
  Highs highs1;
  highs1.setOptionValue("output_flag", dev_run);
  highs1.setOptionValue("presolve", kHighsOffString);
  highs1.passModel(presolved_lp);
  highs1.run();
  HighsSolution solution = highs1.getSolution();

  // Perform postsolve using the optimal solution and basis for the
  // presolved model
  REQUIRE(highs.postsolve(solution) == HighsStatus::kOk);

  // If row duals are supplied, then column duals must also be suppplied
  solution.col_dual.clear();
  REQUIRE(highs.postsolve(solution) == HighsStatus::kError);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-egout-ac", "[highs_test_presolve]") {
  // Tests the case where, for this model when run_crossover is off,
  // sparsify is used to reduce the LP to empty. However, when
  // starting from an empty LP, basis postsolve is always used
  //
  // Since no longer reducing egout-ac.mps to empty, this test is of
  // no value
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/egout-ac.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve_rule_logging", true) == HighsStatus::kOk);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  // Firstly check that pure presolve reduces the LP to empty
  REQUIRE(h.presolve() == HighsStatus::kOk);
  // Ensure that sparsify isn't called
  REQUIRE(h.getPresolveLog().rule[kPresolveRuleSparsify].call == 0);

  const HighsLp& presolved_lp = h.getPresolvedLp();
  REQUIRE(presolved_lp.num_col_ == 0);
  REQUIRE(presolved_lp.num_row_ == 0);

  HighsSolution solution;
  HighsBasis basis;
  basis.useful = true;
  solution.value_valid = true;
  solution.dual_valid = true;
  // Check that postsolve with the empty solution and basis runs OK -
  // ie doesn't trigger assert due to sparsify having been used
  REQUIRE(h.postsolve(solution, basis) == HighsStatus::kOk);

  // Check that when using IPM with crossover presolve reduces the LP
  // to empty without using sparsify (since basis postsolve may have
  // been required) and postsolve is OK
  REQUIRE(h.setOptionValue("solver", kIpmString) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getPresolveLog().rule[kPresolveRuleSparsify].call == 0);
  REQUIRE(h.getRunData().presolved_model_num_col == 0);
  REQUIRE(h.getRunData().presolved_model_num_row == 0);
  REQUIRE(h.getRunData().presolved_model_num_nz == 0);

  // Check that pure presolve reduces the LP to empty without using
  // sparsify (since options settings are for IPM with crossover) and
  // basis postsolve may have been required
  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(h.getPresolveLog().rule[kPresolveRuleSparsify].call == 0);
  REQUIRE(h.getRunData().presolved_model_num_col == 0);
  REQUIRE(h.getRunData().presolved_model_num_row == 0);
  REQUIRE(h.getRunData().presolved_model_num_nz == 0);

  REQUIRE(h.postsolve(solution, basis) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);

  // Now, with crossover off, check that presolve uses sparsify and
  // postsolve is correct
  REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getPresolveLog().rule[kPresolveRuleSparsify].call > 0);

  h.resetThreadScheduler(true);
}

TEST_CASE("dual-bound-tightening", "[highs_test_presolve]") {
  // MIP
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/gesa2.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);

  // complement variables to get code coverage
  HighsLp lp = highs.getLp();
  std::transform(lp.a_matrix_.value_.begin(), lp.a_matrix_.value_.end(),
                 lp.a_matrix_.value_.begin(), [](double v) { return -v; });
  std::transform(lp.col_cost_.begin(), lp.col_cost_.end(), lp.col_cost_.begin(),
                 [](double v) { return -v; });
  std::transform(lp.col_upper_.begin(), lp.col_upper_.end(),
                 lp.col_upper_.begin(), [](double v) { return -v; });
  std::transform(lp.col_lower_.begin(), lp.col_lower_.end(),
                 lp.col_lower_.begin(), [](double v) { return -v; });
  std::swap(lp.col_lower_, lp.col_upper_);

  highs.passModel(lp);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
}

TEST_CASE("presolve-rule-off", "[highs_test_presolve]") {
  std::string model = "afiro";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.readModel(model_file);
  h.setOptionValue("log_dev_level", 1);
  h.setOptionValue("presolve_rule_logging", true);
  HighsInt full_presolve_num_col, full_presolve_num_row;
  // Run presolve with and without aggregator
  for (HighsInt k = 0; k < 2; k++) {
    h.presolve();
    if (k == 0) {
      full_presolve_num_col = h.getPresolvedLp().num_col_;
      full_presolve_num_row = h.getPresolvedLp().num_row_;
      if (dev_run)
        printf("Presolved %s has num_col = %d; num_row = %d\n", model.c_str(),
               int(full_presolve_num_col), int(full_presolve_num_row));
      HighsPresolveLog presolve_log = h.getPresolveLog();
      REQUIRE(presolve_log.rule[kPresolveRuleAggregator].col_removed > 0);
      HighsInt presolve_rule_off = 1 << kPresolveRuleAggregator;
      h.setOptionValue("presolve_rule_off", presolve_rule_off);
    } else if (k > 0) {
      HighsInt presolve_num_col = h.getPresolvedLp().num_col_;
      HighsInt presolve_num_row = h.getPresolvedLp().num_row_;
      REQUIRE(presolve_num_col > full_presolve_num_col);
      REQUIRE(presolve_num_row > full_presolve_num_row);
      if (dev_run)
        printf("Presolved %s has num_col = %d; num_row = %d\n", model.c_str(),
               int(presolve_num_col), int(presolve_num_row));
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("presolve-issue-2874", "[highs_test_presolve]") {
  // MIP triggered a crash
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2874-3.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-light", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/afiro.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  HighsInt presolved_num_col;
  HighsInt presolved_num_row;
  HighsInt presolved_num_nz;
  for (HighsInt k = 0; k < 2; k++) {
    REQUIRE(highs.presolve() == HighsStatus::kOk);
    REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);
    const HighsLp& presolved_lp = highs.getPresolvedLp();
    if (k == 1) {
      REQUIRE(presolved_lp.num_col_ > presolved_num_col);
      REQUIRE(presolved_lp.num_row_ > presolved_num_row);
      REQUIRE(presolved_lp.numNz() > presolved_num_nz);
    }
    presolved_num_col = presolved_lp.num_col_;
    presolved_num_row = presolved_lp.num_row_;
    presolved_num_nz = presolved_lp.numNz();

    if (dev_run)
      printf("%s presolved LP has %d columns; %d rows and %d nonzeros\n",
             k == 0 ? "Fully" : "Lightly", int(presolved_num_col),
             int(presolved_num_row), int(presolved_num_nz));
    highs.setOptionValue("presolve_mode", kPresolveModeLight);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-initial-sweep-postsolve", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  if (dev_run) {
    highs.setOptionValue("log_dev_level", 1);
    highs.setOptionValue("presolve_rule_logging", true);
  }
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 2};
  lp.col_lower_ = {1, 2, 0};
  lp.col_upper_ = {1, kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {5};
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {3, 2, -1};
  highs.passModel(lp);
  // Presolved to empty, so no simplex iterations if postsolve is correct
  highs.run();
  REQUIRE(highs.getRunData().presolved_model_num_col == 0);
  REQUIRE(highs.getRunData().presolved_model_num_row == 0);
  REQUIRE(highs.getInfo().simplex_iteration_count == 0);
  if (dev_run) highs.writeSolution("", 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-initial-sweep", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  if (dev_run) {
    highs.setOptionValue("log_dev_level", 1);
    highs.setOptionValue("presolve_rule_logging", true);
  }
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {1, kHighsInf};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {5};
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {3};
  HighsStatus pass_model_status = HighsStatus::kOk;
  for (HighsInt k = 0; k < 2; k++) {
    if (dev_run) printf("\nPass k = %d\n==========\n", int(k));
    REQUIRE(highs.passModel(lp) == pass_model_status);
    highs.run();
    REQUIRE(highs.getRunData().presolved_model_num_col == 0);
    REQUIRE(highs.getRunData().presolved_model_num_row == 0);
    if (k == 0) {
      // Remove the empty column
      lp.num_col_ = 1;
      lp.col_cost_ = {-1};
      lp.col_lower_ = {1};
      lp.col_upper_ = {1};
      lp.a_matrix_.start_ = {0, 1};
    } else if (k == 1) {
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    }
    if (dev_run) highs.writeSolution("", 1);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-initial-sweep-all", "[highs_test_presolve]") {
  // Tests all cases in initial sweep
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve_mode", kPresolveModeLight);
  if (dev_run) highs.setOptionValue("presolve_rule_logging", true);
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 1, 1, 1, 1, 1, 1};
  lp.col_lower_ = {0, 1, 0, 1, 1, -kHighsInf, 0};
  lp.col_upper_ = {1, 1, kHighsInf, 3, 1, 1, 1};
  lp.row_lower_ = {2, 8, 10, 13};
  lp.row_upper_ = {4, 9, 16, 26};
  lp.a_matrix_.start_ = {0, 1, 5, 6, 6, 10, 12, 13};
  lp.a_matrix_.index_ = {2, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 2};
  lp.a_matrix_.value_ = {6, 1, 4, 7, 11, 2, 3, 5, 8, 12, 9, 13, 10};
  // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
  //
  // Rows 0 and 3 singletons; row 1 empty
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);

  testAllLpSolversCrossoverChoose(highs, HighsModelStatus::kOptimal);
  if (dev_run) highs.writeSolution("", 1);

  // Add a redundant row
  std::vector<HighsInt> index = {0, 5, 6};
  std::vector<double> value = {1, 1, 1};
  highs.addRow(-kHighsInf, 4, 3, index.data(), value.data());

  testAllLpSolversCrossoverChoose(highs, HighsModelStatus::kOptimal);
  if (dev_run) highs.writeSolution("", 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("bound_implied", "[highs_test_presolve]") {
  // MIP
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/bound_implied.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-2962", "[highs_test_presolve]") {
  // Model that exposes the case where zeroCostSingleton in postsolve
  // requires the column to inherit the basic status of the row
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/p0548.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solve_relaxation", true);
  h.setOptionValue("presolve_rule_logging", true);

  h.readModel(model_file);
  testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("add-to-matrix", "[highs_test_presolve]") {
  // Build a simple LP: min x0 + x1 s.t. x0 + x1 >= 2, 0 <= x0,x1 <= 3
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {2};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};

  HighsOptions options;
  options.output_flag = dev_run;
  presolve::HighsPostsolveStack postsolve_stack;
  postsolve_stack.initializeIndexMaps(lp.num_row_, lp.num_col_);

  presolve::HPresolve hpresolve;
  hpresolve.setInput(lp, options, 0);
  REQUIRE(hpresolve.okSetupPresolveDataStructures());

  // Add a single redundant row: x0 + x1 <= 10
  std::vector<HighsInt> indices = {0, 1};
  std::vector<double> values = {1.0, 1.0};
  REQUIRE(hpresolve.addToMatrix(postsolve_stack, -kHighsInf, 10.0, indices,
                                values));
  REQUIRE(lp.num_row_ == 2);

  // Add multiple redundant rows: x0 <= 5, x1 <= 5
  std::vector<std::vector<HighsInt>> multi_indices = {{0}, {1}};
  std::vector<std::vector<double>> multi_values = {{1.0}, {1.0}};
  std::vector<double> lower = {-kHighsInf, -kHighsInf};
  std::vector<double> upper = {5, 5};
  REQUIRE(hpresolve.addToMatrix(postsolve_stack, lower, upper, multi_indices,
                                multi_values));
  REQUIRE(lp.num_row_ == 4);

  // Rebuild a_matrix_ from internal triplet structure
  hpresolve.shrinkProblem(postsolve_stack);

  // Solve the augmented LP with presolve on and off to verify correctness
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", "off");
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 2.0);

  h.setOptionValue("presolve", "on");
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 2.0);

  h.resetThreadScheduler(true);
}

TEST_CASE("max-lp-dual-postsolve", "[highs_test_presolve]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  // Start with blending problem
  HighsLp lp;
  lp.model_name_ = "blending";
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {8, 10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {inf, inf};
  lp.row_lower_ = {-inf, -inf};
  lp.row_upper_ = {120, 210};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {0.3, 0.7, 0.5, 0.5};
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 0;
  h.passModel(lp);

  REQUIRE(h.setOptionValue("solver", kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
          HighsStatus::kOk);

  h.run();
  if (dev_run) h.writeSolution("", kSolutionStylePretty);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  double optimal_objective = h.getObjectiveValue();
  HighsSolution solution = h.getSolution();

  // Add a redundant constraint that's removed in presolve so that
  // postsolve must be performed
  std::vector<HighsInt> index = {0, 1};
  std::vector<double> value = {1, 1};
  REQUIRE(h.addRow(-inf, 1000, 2, index.data(), value.data()) ==
          HighsStatus::kOk);
  h.clearSolver();

  h.run();
  if (dev_run) h.writeSolution("", kSolutionStylePretty);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  REQUIRE(doubleEqual(optimal_objective, h.getObjectiveValue()));
  // Check that the dual values are unchanged for the original problem
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++)
    REQUIRE(
        doubleEqual(solution.col_dual[iCol], h.getSolution().col_dual[iCol]));
  for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++)
    REQUIRE(
        doubleEqual(solution.row_dual[iRow], h.getSolution().row_dual[iRow]));

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3140", "[highs_test_presolve]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  if (dev_run) {
    highs.setOptionValue("log_dev_level", 1);
    highs.setOptionValue("presolve_rule_logging", true);
  }
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  lp.col_cost_ = {4, 0, 0, -3, -1, 4, -4, 1, -4};
  lp.col_lower_ = {0, 1, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {10, 9, 0, 8, 9, 6, 5, 7, 7};
  lp.row_lower_ = {8, -kHighsInf, -1, 1, -kHighsInf};
  lp.row_upper_ = {8, -3, -1, kHighsInf, 3};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 3, 3, 5, 7, 9, 11, 13, 15};
  lp.a_matrix_.index_ = {1, 2, 0, 0, 3, 3, 4, 0, 3, 2, 3, 2, 4, 0, 1};
  lp.a_matrix_.value_ = {-3, -2, 1, 2, 1, -3, 2, 1, -3, -1, 1, 1, 3, -3, -2};

  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);
  // No longer reduced to empty with dominated column rule off (#3342)
  //
  // HighsPresolveStatus::kReducedToEmpty);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-bound-relaxation-unbounded", "[highs_test_presolve]") {
  // LP: Primal infeasible or unbounded in presolve leads to solving
  // the original LP with primal simplex to determine infeasible or
  // unbounded
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, -5, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {0, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, -1, -1, 1, -1, 1};

  // The feasible ray x0 = x1 = t, x2 = 0 has objective -5*t.
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-light-no-crossover", "[highs_test_presolve]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string source = "instances";  //"miplib2017";
  std::string model = "adlittle";    //"germanrr";  //"neos-2746589-doon";//
  std::string type = "mps";
  std::string filename =
      (source == "instances" ? std::string(HIGHS_DIR) + "/check/instances/"
                             : "/srv/" + source) +
      "/" + model + "." + type + (source == "instances" ? "" : ".gz");

  REQUIRE(h.readModel(filename) == HighsStatus::kOk);

  REQUIRE(h.setOptionValue("presolve_mode", kPresolveModeLight) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("solve_relaxation", true) == HighsStatus::kOk);
  testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("test-non-stop-initial-sweep", "[highs_test_presolve]") {
  // Exposed error if initial sweep is interrupted
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {-kHighsInf, -1, -kHighsInf};
  lp.col_upper_ = {kHighsInf, -1, kHighsInf};
  lp.row_lower_ = {0};
  lp.row_upper_ = {0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  h.setOptionValue("presolve_reduction_limit", 0);
  h.setOptionValue(kSolverString, kIpxString);
  h.setOptionValue("run_crossover", kHighsOffString);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("test-sparsify-primal-dual-postsolve", "[highs_test_presolve]") {
  // LP has an empty first row so, after its removal, the original
  // index of the other two rows is one less than their index in the
  // presolved problem when sparsify takes place. Before #3324, the
  // row indices used in equalityRowAdditions were in the presolved
  // space, rather than the original space, leading to an error in
  // dual postsolve because multiples of the wrong dual were added to
  // the dual of the equation used to sparsify
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1, 1, 1};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {1, 2, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {8, -1, 1, -1, 1, -1};
  lp.row_lower_ = {0, -kHighsInf, 0};
  lp.row_upper_ = {0, 0, 0};
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  if (dev_run) {
    h.setOptionValue("log_dev_level", 1);
    h.setOptionValue("presolve_rule_logging", true);
  }
  testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

  h.setOptionValue(kSolverString, kIpxString);
  h.setOptionValue("run_crossover", kHighsOffString);

  HighsStatus status = h.run();
  if (dev_run) h.writeSolution("", 1);
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("test-duplicate-row-postsolve", "[highs_test_presolve]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {2, -1, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, 2, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve_rule_logging", true);
  h.setOptionValue(kSolverString, kIpxString);

  lp.row_lower_ = {-kHighsInf, -4};
  lp.row_upper_ = {0, 0};
  for (HighsInt bound_flip = 0; bound_flip < 2; bound_flip++) {
    lp.a_matrix_.value_ = {1, -4, -1, 4, 3, -12};
    for (HighsInt lhs_flip = 0; lhs_flip < 2; lhs_flip++) {
      // Base model has parallel rows
      //
      // r0:         x -  y +  3z <= 0
      // r1: -4 <= -4x + 4y - 12z <= 0
      //
      // After x is fixed at 0 (dominated column) these parallel rows
      // are deduced to be the doubleton equation
      //
      // -y + 3z = 0
      //
      // with r1 being removed - presumably because the elimination
      // multiplier (-0.25) is then less than 1 in magnitude.
      //
      // This allows z to be substituted and y is then fixed at 2,
      // reducing the problem to empty
      //
      // In substitution, the row dual for the equation is 1/3
      //
      // * r0 is made basic because its lower bound was tightened, and
      // the sign of the dual means that it can't be nonbasic so it
      // can't be nonbasic
      //
      // * r1 is made nonbasic and the dual is now correctly scaled by
      // _multiplying_ by (-0.25) - since the row values are larger,
      // the dual must be reduced in magnitude - and should be viewed
      // as being at its upper bound
      //
      // However, in DuplicateRow::undo, computeRowDualAndStatus was
      // previously only passed "tightened", and no indication of
      // whether that was at its lower or upper bound. Hence it made
      // r1 nonbasic at its lower bound when it tightens the lower
      // bound of r0, due to the negative sign of the scale factor.
      //
      // However, it's the upper bound on r1 that tightens the lower
      // bound on r0. By passing the direction sign -1 (+1) if r0 is
      // tightened at its lower (upper) bound, r1 is now set to be
      // nonbasic at the correct bound.
      //
      // The spurious lower bound on r1 is necessary to expose the
      // consequences of the error since the simplex solver only needs
      // the basic/nonbasic status to set values of variables to
      // bound, unless they are ranged, in which case the
      // HighsBasisStatus being lower or upper is used.
      //
      // The multiple passes ensure code coverage in
      // DuplicateRow::undo - all four cases are passed to
      // computeRowDualAndStatus - and test the correctness of both
      // primal-dual and basis postsolve.
      //
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      testAllLpSolversCrossoverOn(h, HighsModelStatus::kOptimal);
      testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);
      lp.a_matrix_.value_ = {-1, 4, 1, -4, -3, 12};
    }
    lp.row_lower_ = {0, 0};
    lp.row_upper_ = {kHighsInf, 4};
  }

  h.resetThreadScheduler(true);
}

TEST_CASE("postsolve-no-basis-tiny-dual-side", "[highs_test_presolve]") {
  // Without a basis, a dual inside the dual feasibility tolerance still
  // rests on the side its sign names. Here that side came from the removed
  // row only, so undo must move the dual off the kept row or column.
  HighsOptions options;
  for (const double dual : {4.127280142479038e-8, -4.127280142479038e-8}) {
    const bool lower = dual > 0;
    for (int step = 0; step < 3; step++) {
      presolve::HighsPostsolveStack stack;
      stack.initializeIndexMaps(2, 2);
      HighsSolution solution;
      HighsBasis basis;
      basis.valid = false;
      solution.value_valid = true;
      solution.dual_valid = true;
      solution.col_value = {1, 1};
      solution.row_value = {1, 1};
      solution.col_dual = {0, 0};
      solution.row_dual = {0, 0};
      double* kept = &solution.col_dual[0];
      if (step == 0) {
        stack.duplicateRow(0, !lower, lower, 1, 1.0);
        kept = &solution.row_dual[0];
      } else if (step == 1) {
        stack.singletonRow(1, 0, 1.0, lower, !lower);
      } else {
        // x1 = 2 - x0 gave column 0 the bounds of column 1
        HighsMatrixSlice<HighsEmptySlice> none;
        stack.doubletonEquation(
            1, 1, 0, 1.0, 1.0, 2.0, 0, 5, 0.0, lower, !lower,
            presolve::HighsPostsolveStack::RowType::kEq, none);
      }
      *kept = dual;
      stack.undo(options, solution, basis);
      INFO("step " << step << " dual " << dual);
      REQUIRE(*kept == 0);
      REQUIRE(solution.row_dual[1] != 0);
    }
  }
}

TEST_CASE("test-weakly-dominated-column-primal-dual-postsolve",
          "[highs_test_presolve]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, -1, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, kHighsInf, 6};
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = lp.col_cost_;
  lp.row_lower_ = {6};
  lp.row_upper_ = {kHighsInf};
  // LP is
  //
  // min x-y-z; 6 <= x-y+z; x\in [0, 1]; y >=0; z\in [0, 6]
  //
  // Solution var(pr; du) without presolve is
  //
  // x(1; 0), y(0; 0), z(5; 0), r0(6; 1)
  //
  // With presolve
  //
  // 0. kPresolveRuleWeaklyDominatedCol fixes y at 0
  //
  // 1. kPresolveRuleWeaklyDominatedCol fixes z at 6
  //
  // 2. Problem is min x ; 0 <= x; x \in [0, 1]. When considering
  // singleton row, col bounds not tightened, so row removed as
  // redundant
  //
  // 3. Problem is min x ; x \in [0, 1] so fix x at 0 => EMPTY
  //
  // After undoing 3, solution is x(0; 1)
  //
  // After undoing 2, solution is x(0; 1); r0(0; 0) because undoing
  // redundant row just sets dual to 0
  //
  // Undoing 1, gives z at 6 with uniquely-defined dual of 1 - which
  // is infeasible. Only recovery is a dual step by changing row dual
  // from 0 to 1, so dual of x is 1->0; and z has dual -1 - which is
  // feasible. However, row is not known for this step.
  //
  // With presolve and no weakly dominated column rule
  //
  // 0. ImpliedEquation x-y+z = 6, leads to x = 6 + y - z having
  // implied lower bound of 0, so col_lower[0] is set to -inf
  //
  // 1. y is duplicate of x, so fix y to 0
  //
  // 2. z is duplicate of x, so fix z to 6
  //
  // 3. Problem is min x ; x = 0; x \in (-inf,1]. When considering
  // singleton row, col bounds tightened, so row removed as singleton
  //
  // 4. Problem is min x ; x \in [0, 1] so fix x at 0
  //
  // After undoing 4, solution is x(0; 1)
  //
  // After undoing 3, solution is x(0; 0); r0(0; 1) because undoing
  // singleton row considers tightening and sets dual to 1
  //
  // Undoing 2 gives z at 6 with uniquely-defined dual of 0, and
  // undoing 1 gives y at y with uniquely-defined dual of 0
  //
  // Hence difference without weakly dominated column rule is just
  // that the problem after removing y and z is different, so the
  // constraint is removed as a singleton row, rather than a redundant
  // row. Hence, the row dual is set to 1, rather than 0 in
  // postsolve. This suggests that kPresolveRuleWeaklyDominatedCol may
  // be OK, and that using redundant row rather than singleton row is
  // the issue, as the latter links the row to a column

  Highs h;
  h.setOptionValue("output_flag", dev_run);

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  h.setOptionValue("presolve_rule_logging", true);
  testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("test-dual-fixing-primal-dual-postsolve", "[highs_test_presolve]") {
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, -8, 0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 7, 9, 3, 1};
  lp.a_matrix_.start_ = {0, 2, 4, 5, 7, 8};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 1, 0, 1, 1};
  lp.a_matrix_.value_ = {1, 1, 1, -1, -1, -2, -1, -1};
  lp.row_lower_ = {-kHighsInf, -5, 0};
  lp.row_upper_ = {8, -5, kHighsInf};
  // LP is
  //
  // min -8w +z;
  //
  // v-2z <=8; w-x-y-z = -5; 0 <= v-w;
  //
  // v free, w <= 7, x \in [0, 9], y <= 3, z \in [0, 1]
  //
  // Solution var(pr; du) without presolve is
  //
  // Cols: v(7; 0), w(7; -8), x(9; 0), y(3; 0), z(0; 1)
  //
  // Rows: r0(1; 0), r1(-5; 0), r2(0; 0)
  //
  // With presolve
  //
  // 0. Dual fixing gives z = 0
  //
  // 1. Zero objective singleton continuous column removes x and gives
  //
  // min -8w; v-2y<=8 -5 <= w-y <= 4; 0 <= v-w
  //
  // v free, w <= 7, y <= 3
  //
  // 2. Free column substitution v = 8 + 2y gives
  //
  // min -8w; -5 <= w-y <= 4; 0 <= v-w; w <= 7, y <= 3
  //
  // With crossover, solution is
  //
  // w(7; -8; UB), y(3; 0; UB), r0(4; 0; BS), r1(-1; 0; BS)
  //
  // Without crossover, solution is
  //
  // w(7; -4.8), y(3; -3.2), r0(4; -3.2), r1(-1; 0)
  //
  // After undoing 2, solution is
  //
  // v(14; 0), w(7; -4.8), y(3; -3.2)
  //
  // r0(8; 0), r1(4; -3.2), r2(7; 0)
  //
  // After undoing 1, solution is
  //
  // v(14; 0), w(7; -4.8), x(9; -3.2), y(3; -3.2)
  //
  // r0(8; 0), r1(-5; -3.2), r2(7; 0)
  //
  // After undoing 0, solution is
  //
  // v(14; 0), w(7; -4.8), x(9; -3.2), y(3; -3.2), z(0; -2.2)
  //
  // r0(8; 0), r1(-5; -3.2), r2(7; 0)
  //
  // Hence z is at LB with dual of -2.2, so not feasible
  //
  // Getting a dual feasible solution would require the dual of r1 to
  // be increased to at least -1, giving solution
  //
  // v(14; 0), w(7; -7), x(9; -1), y(3; -1), z(0; 0)
  //
  // r0(8; 0), r1(-5; 0), r2(7; -1)

  Highs h;
  h.setOptionValue("output_flag", dev_run);

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  h.setOptionValue("presolve_rule_logging", true);
  testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}
/*
  TEST_CASE("test-fuzzing", "[highs_test_presolve]") {
  Highs h;
  //  h.setOptionValue("output_flag", dev_run);
  //  if (dev_run) {
  printf("\n====================\nWithout presolve\n====================\n");

  const std::string model = "issue-007";
  const bool reduces_to_empty = true;
  std::string model_file = std::string(HIGHS_DIR) + "/build/OscarFuzzing/" +
                           model + "/" + model + ".mps";

  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue(kPresolveString, kHighsOffString);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.writeModel("");
  h.writeSolution("", 1);
  //  }
  h.clearSolver();

  h.setOptionValue(kPresolveString, kHighsOnString);

  std::string options_file =
      std::string(HIGHS_DIR) + "/build/OscarFuzzing/" + model + "/options.txt";
  REQUIRE(h.readOptions(options_file) == HighsStatus::kOk);
  HighsInt presolve_rule_off = 0;
  //presolve_rule_off += (1 << kPresolveRuleZeroCostSingleton);
  //  presolve_rule_off += (1 << kPresolveRuleAggregator);
  // presolve_rule_off += (1 << kPresolveRuleDualFixing);
  REQUIRE(h.setOptionValue("presolve_rule_off", presolve_rule_off) ==
HighsStatus::kOk);

  HighsOptions options = h.getOptions();

  if (!reduces_to_empty) {
    printf("\n====================\nPresolved LP\n====================\n");

    h.presolve();

    HighsLp lp = h.getPresolvedLp();

    h.clear();
    h.passModel(lp);
    h.writeModel("");

    h.setOptionValue(kPresolveString, kHighsOffString);

    h.run();
    h.writeSolution("", 1);
    h.clear();
  }

  printf(
      "\n====================\nPresolve no crossover\n====================\n");
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  h.passOptions(options);

  h.writeOptions("", true);

  h.run();
  h.writeSolution("", 1);

  printf(
      "\n====================\nPresolve with
crossover\n====================\n"); REQUIRE(h.readModel(model_file) ==
HighsStatus::kOk); options.run_crossover = kHighsOnString;
  h.passOptions(options);

  h.writeOptions("", true);

  h.run();
  h.writeSolution("", 1);

  h.resetThreadScheduler(true);
}
*/

TEST_CASE("presolve-rules-off", "[highs_test_presolve]") {
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 1, 1, 1, 1, 1, 1};
  lp.col_lower_ = {0, 1, 0, 1, 1, -kHighsInf, 0};
  lp.col_upper_ = {1, 1, kHighsInf, 3, 1, 1, 1};
  lp.row_lower_ = {2, 8, 10, 13, -kHighsInf};
  lp.row_upper_ = {4, 9, 16, 26, 4};
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 2, 6, 7, 7, 11, 14, 16};
  lp.a_matrix_.index_ = {2, 4, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 4, 2, 4};
  lp.a_matrix_.value_ = {6, 1, 1, 4, 7, 11, 2, 3, 5, 8, 12, 9, 13, 1, 10, 1};
  // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
  //
  // Rows 0 and 3 singletons; row 1 empty, row 4 redundant
  //
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  if (dev_run) {
    REQUIRE(h.setOptionValue("log_dev_level", 1) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve_rule_logging", true) ==
            HighsStatus::kOk);
  }
  // Only allow initial sweep
  REQUIRE(h.setOptionValue("presolve_reduction_limit", 0) == HighsStatus::kOk);

  HighsInt presolve_rule_off = 0;
  const HighsRunData& run_data = h.getRunData();
  // Loop six times, with all five reductions allowed, reducing to 0
  for (HighsInt k = 0; k < 6; k++) {
    REQUIRE(h.setOptionValue("presolve_rule_off", presolve_rule_off) ==
            HighsStatus::kOk);

    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    testAllLpSolversCrossoverChoose(h, HighsModelStatus::kOptimal);

    if (k == 0) {
      REQUIRE(run_data.presolved_model_num_row == 1);
      REQUIRE(run_data.presolved_model_num_col == 4);
      REQUIRE(run_data.presolved_model_num_nz == 3);
      presolve_rule_off += (1 << kPresolveRuleRedundantRow);
    } else if (k == 1) {
      REQUIRE(run_data.presolved_model_num_row == 2);
      REQUIRE(run_data.presolved_model_num_col == 4);
      REQUIRE(run_data.presolved_model_num_nz == 6);
      presolve_rule_off += (1 << kPresolveRuleSingletonRow);
    } else if (k == 2) {
      REQUIRE(run_data.presolved_model_num_row == 4);
      REQUIRE(run_data.presolved_model_num_col == 4);
      REQUIRE(run_data.presolved_model_num_nz == 8);
      presolve_rule_off += (1 << kPresolveRuleEmptyRow);
    } else if (k == 3) {
      REQUIRE(run_data.presolved_model_num_row == 5);
      REQUIRE(run_data.presolved_model_num_col == 4);
      REQUIRE(run_data.presolved_model_num_nz == 8);
      presolve_rule_off += (1 << kPresolveRuleFixedCol);
    } else if (k == 4) {
      REQUIRE(run_data.presolved_model_num_row == 5);
      REQUIRE(run_data.presolved_model_num_col == 6);
      REQUIRE(run_data.presolved_model_num_nz == 16);
      presolve_rule_off += (1 << kPresolveRuleEmptyCol);
    } else {
      REQUIRE(run_data.presolved_model_num_row == lp.num_row_);
      REQUIRE(run_data.presolved_model_num_col == lp.num_col_);
      REQUIRE(run_data.presolved_model_num_nz == lp.a_matrix_.numNz());
    }
  }

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3342", "[highs_test_presolve]") {
  HighsLp lp;
  lp.model_name_ = "issue-3342";
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {-6, 2, -1, 2};
  lp.col_lower_ = {-6, -4, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {2, kHighsInf, 2, 1};
  lp.row_lower_ = {3, -4};
  lp.row_upper_ = {kHighsInf, 0};
  lp.a_matrix_.start_ = {0, 1, 2, 3, 5};
  lp.a_matrix_.index_ = {1, 0, 0, 0, 1};
  lp.a_matrix_.value_ = {1, 2, 2, -2, -2};
  //
  // LP is
  //
  // min -6w + 2x - y + 2z;
  //
  // 3 <= 2x + 2y - 2z;
  //
  // -4 <= w - 2z <= 0
  //
  // w \in [-6, 2]; -4 <= x; y <= 2; z <= 1
  //
  // Solution vr(Pr; Du; St) without presolve or after 1 simplex
  // iteration after basis postsolve
  //
  // Cols: w(2; -4; UB), x(1/2; 0; BS), y(2; -3; UB), z(1; 0; BS)
  //
  // Rows: r0(3; 1; LB), r1(0; -2; UB)
  //
  // With presolve and dominated column rule allowed
  //
  // 0. Dominated column fixes y at UB
  //
  // 1. Dominated column fixes z at UB
  //
  // 2. Singleton row -2 <= w <= 2 tightens bounds on w to [-2, 2]
  //
  // 3. Empty column fixes w at UB
  //
  // 4. Singleton row 1 <= 2x tightens bounds on x to [1/2, inf)
  //
  // 5. Empty column fixes x at LB: EMPTY
  //
  // Basis and primal-dual postsolve give
  //
  // After undoing 5, solution is
  //
  // x(1/2; 2; LB)
  //
  // After undoing 4, solution is
  //
  // x(1/2; 0; BS), r0(1; 1; LB)
  //
  // After undoing 3, solution is
  //
  // w(2; -6; UB), x(1/2; 0; BS), r0(1; 1; LB)
  //
  // After undoing 2, solution is
  //
  // w(2; -6; UB), x(1/2; 0; BS), r0(1; 1; LB), r1(2; 0; BS)
  //
  // After undoing 1, solution is
  //
  // Cols: w(2; -6; UB), x(1/2; 0; BS), z(1; 4; UB)
  //
  // Rows: r0(-1; 1; LB), r1(0; 0; BS)
  //
  // Hence dual for z is infeasible!
  //
  // Correction is to change dual on r1 to -2, making it UB. This
  // gives zero dual for z, so it can be BS in solution
  //
  // Cols: w(2; -4; UB), x(1/2; 0; BS), z(1; 0; BS)
  //
  // Rows: r0(-1; 1; LB), r1(0; -2; UB)
  //
  // Then, after undoing 1, solution is (as above)
  //
  // Cols: w(2; -4; UB), x(1/2; 0; BS), y(2; -3; UB), z(1; 0; BS)
  //
  // Rows: r0(-1; 1; LB), r1(0; -2; UB)
  //
  const bool reduces_to_empty = true;

  HighsOptions options;
  options.solver = kIpmString;
  options.threads = 1;

  debugPrimalDualPresolve(lp, reduces_to_empty, options);
}

TEST_CASE("issue-3359", "[highs_test_presolve]") {
  const std::string model = "3359";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3391", "[highs_test_presolve]") {
  HighsLp lp;
  lp.model_name_ = "issue-3391";
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1, 0};
  lp.col_lower_.assign(lp.num_col_, -kHighsInf);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_.assign(lp.num_row_, -kHighsInf);
  lp.row_upper_.assign(lp.num_row_, 0);
  lp.a_matrix_.start_ = {0, 2, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 1, 0, 1};
  lp.a_matrix_.value_ = {-1, -1, 1, -1, -2};
  // Second variable is free column singleton with cost 1 in the first
  // row, so dual for the column must be 1-mu = 0, where mu is the
  // dual for the first row. Hence mu = 1. However, the first row has
  // no lower bound, so cannot have a positive dual. Hence the problem
  // is dual infeasible. It is trivially unbounded since the second
  // variable can be arbitrarily negative
  //
  // IPM without crossover is used, since this switches off dual
  // fixing, which may well lead to correct presolve

  Highs h;
  h.setOptionValue("output_flag", dev_run);

  h.setOptionValue(kSolverString, kIpmString);
  h.setOptionValue("run_crossover", kHighsOffString);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  h.resetThreadScheduler(true);
}

void debugPrimalDualPresolve(const HighsLp& lp, const bool reduces_to_empty,
                             HighsOptions& options) {
  const bool debugging = dev_run;  // true;  //
  const bool strict_test = true;
  Highs h;
  options.output_flag = debugging || dev_run;

  options.run_crossover = kHighsOffString;
  options.presolve = kHighsOnString;
  options.presolve_rule_logging = true;
  REQUIRE(h.passOptions(options) == HighsStatus::kOk);

  if (debugging) highsPrintStringAsHeading("Without presolve");

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  REQUIRE(h.setOptionValue(kSolverString, kSimplexString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kPresolveString, kHighsOffString) ==
          HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  if (debugging) {
    h.writeModel("");
    h.writeSolution("", 1);
  }

  if (!reduces_to_empty) {
    if (debugging) highsPrintStringAsHeading("Presolved LP");

    REQUIRE(h.passOptions(options) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue(kSolverString, kIpxString) == HighsStatus::kOk);

    h.presolve();

    HighsLp presolved_lp = h.getPresolvedLp();

    h.passModel(presolved_lp);
    if (debugging) h.writeModel("");

    REQUIRE(h.setOptionValue(kPresolveString, kHighsOffString) ==
            HighsStatus::kOk);

    h.run();
    if (debugging) h.writeSolution("", 1);
  }

  if (debugging) highsPrintStringAsHeading("Presolve no crossover");

  h.passModel(lp);
  REQUIRE(h.passOptions(options) == HighsStatus::kOk);

  if (debugging) h.writeOptions("", true);

  HighsStatus status = h.run();
  HighsModelStatus model_status = h.getModelStatus();

  if (debugging) h.writeSolution("", 1);

  if (strict_test) {
    REQUIRE(model_status == HighsModelStatus::kOptimal);
    REQUIRE(status == HighsStatus::kOk);
  }

  if (debugging) highsPrintStringAsHeading("Presolve with crossover");

  h.passModel(lp);
  REQUIRE(h.passOptions(options) == HighsStatus::kOk);

  h.setOptionValue("run_crossover", kHighsOnString);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  if (debugging) h.writeSolution("", 1);

  if (strict_test) {
    REQUIRE(h.getRunData().num_simplex_iterations_after_postsolve == 0);
  }

  h.resetThreadScheduler(true);
}

TEST_CASE("initial-sweep-empty-fixed-col", "[highs_test_presolve]") {
  // with the empty column rule switched off, the fixed column rule removes
  // the last column, which is fixed and empty, so that its matrix entries
  // start at the end of the matrix, which used to be accessed out of range
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 3};
  lp.col_lower_ = {0, 2};
  lp.col_upper_ = {10, 2};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve_rule_off", 1 << kPresolveRuleEmptyCol) ==
          HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 7);
  REQUIRE(h.getSolution().col_value[1] == 2);

  h.resetThreadScheduler(true);
}

TEST_CASE("dominated-cols-container-overflow", "[highs_test_presolve]") {
  // fixing a column while checking a row for dominated columns led to
  // storeRow being called on a modified row, shrinking the stored row
  // positions that were still being iterated over
  const std::string model = "dominated-cols-container-overflow";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 2);

  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equations-reinserted-row", "[highs_test_presolve]") {
  // model in issue 3557. with the rules for forcing rows and doubleton
  // equations switched off, removeDoubletonEquations calls rowPresolve on the
  // equation, which fixes a column and re-keys the equation in the set of
  // equations, so the iterator was incremented after its entry was erased
  //
  // min -8 x1 + 10 x2
  // s.t. 2 x0 - 5 x1 + 5 x2 = -16
  //      -1 <= x0 <= 2, 0 <= x1 <= 3, -1 <= x2 <= 0, x0, x1, x2 integer
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, -8, 10};
  lp.col_lower_ = {-1, 0, -1};
  lp.col_upper_ = {2, 3, 0};
  lp.row_lower_ = {-16};
  lp.row_upper_ = {-16};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {2, -5, 5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(
      "presolve_rule_off",
      (1 << kPresolveRuleForcingRow) | (1 << kPresolveRuleDoubletonEquation));
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == -34);

  h.resetThreadScheduler(true);
}

#ifdef HIPO
TEST_CASE("hipo-ipx-pdlp-no-crossover", "[highs_test_presolve]") {
  auto setPresolveRuleOff = [&]() {
    // Allows more than one presolve rule to be switched off easily
    HighsInt presolve_rule_off = 0;
    //    presolve_rule_off += 1 << kPresolveRuleFreeColSubstitution;
    //    presolve_rule_off += 1 << kPresolveRuleAggregator;
    return presolve_rule_off;
  };
  const std::string model = "bandm";  //"avgas";//
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  const bool logging = false;  // true;  //
  if (!logging) h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("log_dev_level", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("presolve_rule_logging", true) == HighsStatus::kOk);
  // Solver must be specified before calling pure presolve so that
  // rules are switched off appropriately
  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("run_crossover", kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("presolve_rule_off", setPresolveRuleOff()) ==
          HighsStatus::kOk);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  h.presolve();
  const HighsLp& lp = h.getLp();
  const HighsLp& presolved_lp = h.getPresolvedLp();

  std::string use_pdlp = kPdlpString;
  const bool compare_pdlp = false;

  Highs h1;
  if (!logging) h1.setOptionValue("output_flag", dev_run);
  h1.passModel(presolved_lp);
  REQUIRE(h1.setOptionValue(kPresolveString, kHighsOffString) ==
          HighsStatus::kOk);
  REQUIRE(h1.setOptionValue("run_crossover", kHighsChooseString) ==
          HighsStatus::kOk);

  REQUIRE(h1.setOptionValue(kSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h1.run() == HighsStatus::kOk);
  HighsModelStatus ipx_model_status = h1.getModelStatus();
  HighsInfo ipx_info = h1.getInfo();
  HighsSolution ipx_solution = h1.getSolution();

  h1.clearSolver();
  REQUIRE(h1.setOptionValue(kSolverString, kHipoString) == HighsStatus::kOk);
  REQUIRE(h1.run() == HighsStatus::kOk);
  HighsModelStatus hipo_model_status = h1.getModelStatus();
  HighsInfo hipo_info = h1.getInfo();
  HighsSolution hipo_solution = h1.getSolution();

  HighsModelStatus pdlp_model_status;
  HighsInfo pdlp_info;
  HighsSolution pdlp_solution;
  if (compare_pdlp) {
    h1.clearSolver();
    REQUIRE(h1.setOptionValue(kSolverString, use_pdlp) == HighsStatus::kOk);
    REQUIRE(h1.run() == HighsStatus::kOk);
    pdlp_model_status = h1.getModelStatus();
    pdlp_info = h1.getInfo();
    pdlp_solution = h1.getSolution();
  }

  auto logIntegerInfo = [&](const std::string& name, const HighsInt ipx,
                            const HighsInt hipo) {
    if (!logging) return;
    if ((ipx == 0 && hipo == 0) || ipx == hipo) return;
    printf("%-35s   %9d   %9d   %9d\n", name.c_str(), int(ipx), int(hipo),
           int(ipx - hipo));
  };

  auto logDoubleInfo = [&](const std::string& name, const double ipx,
                           const double hipo) {
    if (!logging) return;
    if ((ipx == 0 && hipo == 0) || ipx == hipo) return;
    printf("%-35s %11.4g %11.4g %11.2f\n", name.c_str(), ipx, hipo, hipo / ipx);
  };

  auto compareSolverInfo = [&](const std::string& solver0,
                               const std::string& solver1,
                               const HighsModelStatus& model_status0,
                               const HighsModelStatus& model_status1,
                               const HighsInfo& info0, const HighsInfo& info1) {
    if (!logging) return;
    printf("\n%-35s   %9s   %9s\n", "Model status",
           h.modelStatusToString(model_status0).c_str(),
           h.modelStatusToString(model_status1).c_str());
    printf(
        "Measure                                  %6s      %6s     Compare\n",
        solver0.c_str(), solver1.c_str());
    logIntegerInfo("simplex_iteration_count", info0.simplex_iteration_count,
                   info1.simplex_iteration_count);
    logIntegerInfo("ipm_iteration_count", info0.ipm_iteration_count,
                   info1.ipm_iteration_count);
    logIntegerInfo("pdlp_iteration_count", info0.pdlp_iteration_count,
                   info1.pdlp_iteration_count);
    logIntegerInfo("crossover_iteration_count", info0.crossover_iteration_count,
                   info1.crossover_iteration_count);
    logIntegerInfo("primal_solution_status", info0.primal_solution_status,
                   info1.primal_solution_status);
    logIntegerInfo("dual_solution_status", info0.dual_solution_status,
                   info1.dual_solution_status);
    logIntegerInfo("centring_status", info0.centring_status,
                   info1.centring_status);
    logDoubleInfo("objective_function_value", info0.objective_function_value,
                  info1.objective_function_value);
    logIntegerInfo("num_primal_infeasibilities",
                   info0.num_primal_infeasibilities,
                   info1.num_primal_infeasibilities);
    logDoubleInfo("max_primal_infeasibility", info0.max_primal_infeasibility,
                  info1.max_primal_infeasibility);
    logDoubleInfo("sum_primal_infeasibilities",
                  info0.sum_primal_infeasibilities,
                  info1.sum_primal_infeasibilities);
    logIntegerInfo("num_dual_infeasibilities", info0.num_dual_infeasibilities,
                   info1.num_dual_infeasibilities);
    logDoubleInfo("max_dual_infeasibility", info0.max_dual_infeasibility,
                  info1.max_dual_infeasibility);
    logDoubleInfo("sum_dual_infeasibilities", info0.sum_dual_infeasibilities,
                  info1.sum_dual_infeasibilities);
    logIntegerInfo("num_relative_primal_infeasibilities",
                   info0.num_relative_primal_infeasibilities,
                   info1.num_relative_primal_infeasibilities);
    logDoubleInfo("max_relative_primal_infeasibility",
                  info0.max_relative_primal_infeasibility,
                  info1.max_relative_primal_infeasibility);
    logIntegerInfo("num_relative_dual_infeasibilities",
                   info0.num_relative_dual_infeasibilities,
                   info1.num_relative_dual_infeasibilities);
    logDoubleInfo("max_relative_dual_infeasibility",
                  info0.max_relative_dual_infeasibility,
                  info1.max_relative_dual_infeasibility);
    logIntegerInfo("num_primal_residual_errors",
                   info0.num_primal_residual_errors,
                   info1.num_primal_residual_errors);
    logDoubleInfo("max_primal_residual_error", info0.max_primal_residual_error,
                  info1.max_primal_residual_error);
    logIntegerInfo("num_dual_residual_errors", info0.num_dual_residual_errors,
                   info1.num_dual_residual_errors);
    logDoubleInfo("max_dual_residual_error", info0.max_dual_residual_error,
                  info1.max_dual_residual_error);
    logIntegerInfo("num_relative_primal_residual_errors",
                   info0.num_relative_primal_residual_errors,
                   info1.num_relative_primal_residual_errors);
    logDoubleInfo("max_relative_primal_residual_error",
                  info0.max_relative_primal_residual_error,
                  info1.max_relative_primal_residual_error);
    logIntegerInfo("num_relative_dual_residual_errors",
                   info0.num_relative_dual_residual_errors,
                   info1.num_relative_dual_residual_errors);
    logDoubleInfo("max_relative_dual_residual_error",
                  info0.max_relative_dual_residual_error,
                  info1.max_relative_dual_residual_error);
    logIntegerInfo("num_complementarity_violations",
                   info0.num_complementarity_violations,
                   info1.num_complementarity_violations);
    logDoubleInfo("max_complementarity_violation",
                  info0.max_complementarity_violation,
                  info1.max_complementarity_violation);
    logDoubleInfo("primal_dual_objective_error",
                  info0.primal_dual_objective_error,
                  info1.primal_dual_objective_error);
    REQUIRE(info0.active_cost_norm == info1.active_cost_norm);
    REQUIRE(info0.active_bound_norm == info1.active_bound_norm);
    printf("\nUsing active_cost_norm = %11.4g and active_bound_norm = %11.4g\n",
           info0.active_cost_norm, info0.active_bound_norm);
  };

  auto compareSolverSolution =
      [&](const HighsLp& lp, const std::string& solver0,
          const std::string& solver1, const HighsSolution& solution0,
          const HighsSolution& solution1) {
        if (!logging) return;
        double col_value_dl = 0;
        double col_dual_dl = 0;
        double row_value_dl = 0;
        double row_dual_dl = 0;
        for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
          col_value_dl +=
              std::fabs(solution0.col_value[iCol] - solution1.col_value[iCol]);
          col_dual_dl +=
              std::fabs(solution0.col_dual[iCol] - solution1.col_dual[iCol]);
        }
        for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) {
          row_value_dl +=
              std::fabs(solution0.row_value[iRow] - solution1.row_value[iRow]);
          row_dual_dl +=
              std::fabs(solution0.row_dual[iRow] - solution1.row_dual[iRow]);
        }
        printf("\ncol_value ||%s-%s|| = %11.4g\n", solver0.c_str(),
               solver1.c_str(), col_value_dl);
        printf("col_dual  ||%s-%s|| = %11.4g\n", solver0.c_str(),
               solver1.c_str(), col_dual_dl);
        printf("row_value ||%s-%s|| = %11.4g\n", solver0.c_str(),
               solver1.c_str(), row_value_dl);
        printf("row_dual  ||%s-%s|| = %11.4g\n", solver0.c_str(),
               solver1.c_str(), row_dual_dl);
      };

  compareSolverInfo(kIpxString, kHipoString, ipx_model_status,
                    hipo_model_status, ipx_info, hipo_info);
  compareSolverSolution(presolved_lp, kIpxString, kHipoString, ipx_solution,
                        hipo_solution);

  if (compare_pdlp) {
    compareSolverInfo(kIpxString, use_pdlp, ipx_model_status, pdlp_model_status,
                      ipx_info, pdlp_info);
    compareSolverSolution(presolved_lp, kIpxString, use_pdlp, ipx_solution,
                          pdlp_solution);
  }

  if (logging) highsPrintStringAsHeading("After postsolve");

  //  h.clearSolver();
  h.postsolve(ipx_solution);
  ipx_model_status = h.getModelStatus();
  ipx_info = h.getInfo();
  ipx_solution = h.getSolution();
  //  h.writeSolution("", 1);

  //  h.clearSolver();
  h.postsolve(hipo_solution);
  hipo_model_status = h.getModelStatus();
  hipo_info = h.getInfo();
  hipo_solution = h.getSolution();

  if (compare_pdlp) {
    //    h.clearSolver();
    h.postsolve(pdlp_solution);
    pdlp_model_status = h.getModelStatus();
    pdlp_info = h.getInfo();
    pdlp_solution = h.getSolution();
  }

  compareSolverInfo(kIpxString, kHipoString, ipx_model_status,
                    hipo_model_status, ipx_info, hipo_info);

  if (compare_pdlp)
    compareSolverInfo(kIpxString, use_pdlp, ipx_model_status, pdlp_model_status,
                      ipx_info, pdlp_info);

  if (logging)
    printf(
        "\nPresolve reductions: rows %d(%d); columns %d(%d); nonzeros %d(%d)\n",
        int(presolved_lp.num_row_), int(presolved_lp.num_row_ - lp.num_row_),
        int(presolved_lp.num_col_), int(presolved_lp.num_col_ - lp.num_col_),
        int(presolved_lp.numNz()), int(presolved_lp.numNz() - lp.numNz()));

  h.resetThreadScheduler(true);
}

#endif

TEST_CASE("presolve-mode", "[highs_test_presolve]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/egout-ac.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve_rule_logging", true) == HighsStatus::kOk);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  std::vector<std::string> presolve_modes = {"default", "initial sweep",
                                             "light", "full"};
  h.setOptionValue("", dev_run);

  HighsInt initial_sweep_num_row = 0;
  HighsInt initial_sweep_num_col = 0;
  HighsInt initial_sweep_num_nz = 0;
  const HighsLp& presolved_lp = h.getPresolvedLp();
  for (HighsInt iMode = kPresolveModeMin; iMode <= kPresolveModeMax; iMode++) {
    if (dev_run) {
      std::string text = "Testing presolve mode " + std::to_string(iMode) +
                         " (" + presolve_modes[iMode] + ")";
      highsPrintStringAsHeading(text);
    }
    REQUIRE(h.setOptionValue("presolve_mode", iMode) == HighsStatus::kOk);
    REQUIRE(h.presolve() == HighsStatus::kOk);
    if (dev_run)
      printf("Presolved LP has %d rows, %d columns and %d nonzeros\n",
             int(presolved_lp.num_row_), int(presolved_lp.num_col_),
             int(presolved_lp.numNz()));
    if (iMode == kPresolveModeDefault || iMode == kPresolveModeFull) {
      REQUIRE(presolved_lp.num_row_ == 0);
      REQUIRE(presolved_lp.num_col_ == 0);
      REQUIRE(presolved_lp.numNz() == 0);
    } else if (iMode == kPresolveModeInitialSweep) {
      initial_sweep_num_row = presolved_lp.num_row_;
      initial_sweep_num_col = presolved_lp.num_col_;
      initial_sweep_num_nz = presolved_lp.numNz();
    } else {
      REQUIRE(initial_sweep_num_row > presolved_lp.num_row_);
      REQUIRE(initial_sweep_num_col > presolved_lp.num_col_);
      REQUIRE(initial_sweep_num_nz > presolved_lp.numNz());
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3545", "[highs_test_presolve]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1, 3};
  lp.col_lower_ = {0, 0, 2};
  lp.col_upper_ = {kHighsInf, kHighsInf, 5};
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0.5};
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, -1};
  HighsInt z = 2;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  // Get the optimal objective value
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double optimal_objective_value = h.getObjectiveValue();
  REQUIRE(h.clearSolver() == HighsStatus::kOk);

  REQUIRE(h.setOptionValue("presolve_mode", kPresolveModeInitialSweep) ==
          HighsStatus::kOk);

  REQUIRE(h.presolve() == HighsStatus::kOk);
  // Presolve with just initial sweep fixes the empty column (z) at
  // its lower bound, so the presolved LP should have an offset of 6 =
  // cost(z)*lower(z)
  HighsLp presolved_lp = h.getPresolvedLp();
  REQUIRE(presolved_lp.offset_ == lp.col_cost_[z] * lp.col_lower_[z]);
  REQUIRE(h.passModel(presolved_lp) == HighsStatus::kOk);
  // The absence of the offset leads to an incorrect optimal objective
  // if the presolved LP is solved
  REQUIRE(h.setOptionValue(kPresolveString, kHighsOffString) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getObjectiveValue() == optimal_objective_value);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3565", "[highs_test_presolve]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "min\n obj: -28 x - y - 2.8 z \nst\n r0: x + y + 0.1 z = "
          "1\nbounds\n -inf <= x <= 1\n -1 <= y\n 1 <= z\nend\n");
  fclose(file);
  // Problem is
  //
  // min -28x - y + 2.8 z; x + y + 0.1 z = 1; x <= 1, y >= -1, z >= 1
  //
  // Presolve reductions
  //
  // 0. x and z are parallel columns: z is deleted and x becomes free
  //
  // min -28x - y; x + y = 1; x <= 1, y >= -1
  //
  // 1. x + y = 1 is a doubleton equation. Substitute y = 1 - x
  //
  // min -27 x; x <= 2
  //
  // 2. Fix x at upper bound of 2
  //
  // LP is reduced to empty
  //
  // Postsolve
  //
  // 2. Restore x = 2 @UB with dual -27
  //
  // 1. Fix y = -1 @LB with dual 27 => x = 2 @BS; row = 1 @NB with dual -28
  //
  // 0. Restore z = 20 @BS => x = 0 @ZE with dual 0 (still y = -1 @LB
  // with dual 27 ; row = 1 @NB with dual -28)
  //
  // Hence x = 0 @ZE with upper bound of 1
  //
  // Why not the following?
  //
  // 0. Restore z = 10 @BS => x = 1 @ZE with dual 0
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("stale-implied-col-bounds-after-relaxation",
          "[highs_test_presolve]") {
  // model from the discussion of #3618 in #3772, together with its variants
  // with the column s, the column x and the row r negated in all
  // combinations. presolve relaxes the bound of the column singleton s (lower
  // or upper bound, positive or negative coefficient), which makes the
  // implied lower or upper bound of x derived from r invalid
  //
  // min 2 s - x + 0.5 y + 0.1 w
  // r: 5 <= s + x + w <= 5 + 5e-8
  // q: x - y <= 1
  // 1 <= s <= 10, x <= 3, y >= 0, 1 <= w <= 1 + 5e-8
  const double range = 5e-8;
  for (HighsInt signS : {1, -1}) {
    for (HighsInt signX : {1, -1}) {
      for (HighsInt signR : {1, -1}) {
        HighsLp lp;
        lp.num_col_ = 4;
        lp.num_row_ = 2;
        lp.col_cost_ = {2.0 * signS, -1.0 * signX, 0.5, 0.1};
        lp.col_lower_ = {signS == 1 ? 1.0 : -10.0,
                         signX == 1 ? -kHighsInf : -3.0, 0.0, 1.0};
        lp.col_upper_ = {signS == 1 ? 10.0 : -1.0, signX == 1 ? 3.0 : kHighsInf,
                         kHighsInf, 1 + range};
        lp.row_lower_ = {signR == 1 ? 5.0 : -5.0 - range, -kHighsInf};
        lp.row_upper_ = {signR == 1 ? 5.0 + range : -5.0, 1.0};
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = {0, 1, 3, 4, 5};
        lp.a_matrix_.index_ = {0, 0, 1, 1, 0};
        lp.a_matrix_.value_ = {static_cast<double>(signS * signR),
                               static_cast<double>(signX * signR),
                               static_cast<double>(signX), -1.0,
                               static_cast<double>(signR)};

        // reference objective without presolve
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        h.setOptionValue("presolve", kHighsOffString);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        const double objective = h.getInfo().objective_function_value;

        h.clearSolver();
        h.setOptionValue("presolve", kHighsOnString);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(std::abs(h.getInfo().objective_function_value - objective) <=
                1e-6);

        h.resetThreadScheduler(true);
      }
    }
  }
}

TEST_CASE("fix-presolve-sense", "[highs_test_presolve]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "max\n 10 table + 25 chairs\nst\n assembly: table + 2 chairs <= 80\n "
          "finishing: table + 4 chairs <= 120\nend\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(h.getModelPresolveStatus() == HighsPresolveStatus::kNotReduced);
  REQUIRE(h.getPresolvedLp().sense_ == h.getLp().sense_);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("propagate-substitutions-before-clique-lifting",
          "[highs_test_presolve]") {
  // Reduced from mip-torture's wrong-false-infeasible-c2d4a351. Enumeration
  // fixes a column whose clique-table substitute is still unfixed. Clique
  // lifting then adds a complemented literal and shifts a row side. Propagating
  // the fixing after that shift uses the old matrix with the new side and
  // incorrectly declares this feasible MIP infeasible.
  HighsLp lp;
  lp.num_col_ = 16;
  lp.num_row_ = 8;
  lp.offset_ = 1;
  lp.col_cost_ = {6, -6, 2, 25, -22, 1, 16, -24,
                  4, -4, 3, 15, 3, 7, -1, -26};
  lp.col_lower_ = {0, -1, 0, 0, -1, 0, 0, -1,
                   0, -3, 0, -1, 0, 0, -2, -3};
  lp.col_upper_ = {1, 0, 1, 1, 0, 1, 1, 0,
                   1, 0, 1, 0, 1, 1, 0, 0};
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0.734375,
                   0.75, 0.078125, -kHighsInf, -1};
  lp.row_upper_ = {-2, -52, -0.625, kHighsInf,
                   kHighsInf, 0.15625, -0.015625, -1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 9, 11, 12, 14, 15,
                         16, 17, 18, 20, 21, 22, 23, 24};
  lp.a_matrix_.index_ = {0, 7, 0, 4, 1, 2, 1, 2, 7, 1, 2, 3,
                         3, 7, 3, 3, 4, 6, 5, 6, 7, 5, 5, 7};
  lp.a_matrix_.value_ = {-3.5, 1.75, 8, 0.625, -44, -1.375,
                         -16, -0.875, -1.25, 80, 0.375, 0.109375,
                         0.28125, -0.5, -0.078125, 0.296875, -0.625,
                         -0.25, 0.03125, 0.28125, -2.25, 0.15625,
                         -0.0625, -0.5};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == 74);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("column-stuffing-slack", "[highs_test_presolve]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  auto check = [&](const HighsLp& lp, const double optimum) {
    for (const std::string presolve : {"off", "on"}) {
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
    }
  };

  // min x, scale * (10000 x + y) >= scale * 1.0001, x and y in [0, 1]. The
  // optimum is 1e-8 at y = 1. Fixing x at 0 misses the row by scale * 1e-4,
  // which is less than the feasibility tolerance, but needs y = 1.0001.
  const double scale = std::ldexp(1.0, -13);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {scale * 1.0001};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {scale * 10000, scale};
  check(lp, 1e-8);

  // min -x + 0.1 v, scale * (x + 1e7 w) <= scale * 5, w + v >= 0.5, all in
  // [0, 1], v binary. The optimum is -0.9 at x = v = 1. The whole term of x is
  // less than the feasibility tolerance, but the row has room for it.
  const double smallScale = std::ldexp(1.0, -24);
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 0, 0.1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, 0.5};
  lp.row_upper_ = {smallScale * 5, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 1, 2};
  lp.a_matrix_.value_ = {smallScale, smallScale * 1e7, 1, 1};
  check(lp, -0.9);

  // min 9 y + x, y + 3 x >= 4.5, y in [0, 1], x in [0, 1e17]. The optimum is
  // 1.5 at x = 1.5. With x at its upper bound the row has room for a move of x
  // to 0 but for 4.5, which rounding to a double loses.
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {9, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1e17};
  lp.integrality_.clear();
  lp.row_lower_ = {4.5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 3};
  check(lp, 1.5);

  // min x, (1 + s) y + 2^-26 x >= 1 / s + 2, y + z <= 1 / s + 51, x and z in
  // [0, 100], y in [0, 1 / s + 1], y and z integer, s = 2^-40. The optimum is 0
  // with y at its upper bound, where the first row has a slack of s. With x at
  // its upper bound its activity exceeds the side by less than the spacing of
  // doubles
  const double s = std::ldexp(1.0, -40);
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {100, 1 / s + 1, 100};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {1 / s + 2, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 1 / s + 51};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 1, 2};
  lp.a_matrix_.value_ = {std::ldexp(1.0, -26), 1 + s, 1, 1};
  check(lp, 0);

  h.resetThreadScheduler(true);
}

TEST_CASE("weakly-dominated-column-small-cost", "[highs_test_presolve]") {
  // min 5e-8 x + 0.001 y, x + 1e5 y >= 1e5, 0 <= x <= 2e5, y binary. The
  // optimum is 0.001 at y = 1. Fixing x at its upper bound because its cost is
  // less than the dual feasibility tolerance costs 0.01.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {5e-8, 0.001};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {2e5, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {1e5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1e5};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 0.001) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-integer-row-side", "[highs_test_presolve]") {
  // 2 x + 100 y + z = 107.9999986, w + z <= 0, x in [0, 4], y binary, w and z
  // non-negative. The only solution is x = 3.9999993, y = 1, so x must not be
  // taken for an integer because it is within the feasibility tolerance of one.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {4, 1, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {107.9999986, -kHighsInf};
  lp.row_upper_ = {107.9999986, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 3, 2, 3};
  lp.a_matrix_.value_ = {2, 100, 1, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getSolution().col_value[0] - 3.9999993) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("singleton-column-implied-bound", "[highs_test_presolve]") {
  // min -9e-8 x - 0.021 y + 2.7e-6 z,
  // -3 x - 700000 y + 90 z = -599820.05599988, -4 n - 3000 y >= -0.00024005,
  // x in [0, 200000], z in [0, 2], y >= 0, n >= 0 and integer. Optimal at
  // n = 0, y = 8.0016...e-8, any z. The implied bound of a singleton column
  // may miss the column's bound by rounding errors only: the dual bound that
  // follows from it fixes other columns.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, -0.00000009, -0.021, 2.7e-06};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 200000, kHighsInf, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {-599820.05599988, -0.00024005};
  lp.row_upper_ = {-599820.05599988, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 2};
  lp.a_matrix_.value_ = {-3, -700000, 90, -4, -3000};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 0.0179946016799) <
            1e-9);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("dual-fixing-slack", "[highs_test_presolve]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  // otherwise the heuristic solves the last model despite the wrong reduction
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  // min -10 x + 10 y, x - y - 0.01 z = -0.0095008, x <= 5e-4, z <= 1
  // with a free-standing integer column. The largest x and the largest z miss
  // the side by 8e-7. Fixing x at its upper bound then needs z = 1.00008. The
  // optimum is -0.004992 at x = 4.992e-4 and z = 1.
  HighsLp equation;
  equation.num_col_ = 4;
  equation.num_row_ = 1;
  equation.col_cost_ = {-10, 10, 0, 0};
  equation.col_lower_ = {0, 0, 0, 0};
  equation.col_upper_ = {5e-4, kHighsInf, 1, kHighsInf};
  equation.integrality_ = {
      HighsVarType::kContinuous, HighsVarType::kContinuous,
      HighsVarType::kContinuous, HighsVarType::kInteger};
  equation.row_lower_ = {-0.0095008};
  equation.row_upper_ = {-0.0095008};
  equation.a_matrix_.format_ = MatrixFormat::kRowwise;
  equation.a_matrix_.start_ = {0, 3};
  equation.a_matrix_.index_ = {0, 1, 2};
  equation.a_matrix_.value_ = {1, -1, -0.01};

  // The same with a column w <= 2^27 in the row, and numbers that are exact in
  // doubles: min -2^-20 (x + w) + 10 y, x - y - 2^-7 z + w = side, x <= 2^-11.
  // The largest activity misses the side by 2^-20, 7e-15 of the
  // side. The optimum is -128 up to 1e-9.
  HighsLp largeTerm = equation;
  largeTerm.col_cost_ = {-std::ldexp(1, -20), 10, 0, -std::ldexp(1, -20)};
  largeTerm.col_upper_ = {std::ldexp(1, -11), kHighsInf, 1, std::ldexp(1, 27)};
  largeTerm.integrality_[3] = HighsVarType::kContinuous;
  largeTerm.num_col_ = 5;
  largeTerm.col_cost_.push_back(0);
  largeTerm.col_lower_.push_back(0);
  largeTerm.col_upper_.push_back(kHighsInf);
  largeTerm.integrality_.push_back(HighsVarType::kInteger);
  largeTerm.row_lower_ = {std::ldexp(1, 27) + std::ldexp(1, -11) -
                          std::ldexp(1, -7) - std::ldexp(1, -20)};
  largeTerm.row_upper_ = largeTerm.row_lower_;
  largeTerm.a_matrix_.start_ = {0, 4};
  largeTerm.a_matrix_.index_ = {0, 1, 2, 3};
  largeTerm.a_matrix_.value_ = {1, -1, -std::ldexp(1, -7), 1};

  // min 1e-6 x - y - 1e-4 z, x + z <= 59999.99999998,
  //   -x + 1e6 y + 100 z <= 940000.00000002, x <= 60000, y binary, z <= 1
  // y = 1 implies x >= 59999.99999998. Substituting x = 60000 y instead
  // violates the first row, which leaves y = 0 and -1e-4. The optimum is -0.94.
  HighsLp substitution;
  substitution.num_col_ = 3;
  substitution.num_row_ = 2;
  substitution.col_cost_ = {1e-6, -1, -1e-4};
  substitution.col_lower_ = {0, 0, 0};
  substitution.col_upper_ = {60000, 1, 1};
  substitution.integrality_ = {HighsVarType::kContinuous,
                               HighsVarType::kInteger,
                               HighsVarType::kContinuous};
  substitution.row_lower_ = {-kHighsInf, -kHighsInf};
  substitution.row_upper_ = {59999.99999998, 940000.00000002};
  substitution.a_matrix_.format_ = MatrixFormat::kRowwise;
  substitution.a_matrix_.start_ = {0, 2, 5};
  substitution.a_matrix_.index_ = {0, 2, 0, 1, 2};
  substitution.a_matrix_.value_ = {1, 1, -1, 1e6, 100};

  // min -1.25 x - 2^-10 y - 2^-16 z - 2^-12 w,
  //   3.5 x - 3.5 y - 1.5 w >= -86016 + 35 * 2^-17,
  //   81920 x - 2 y <= -49145.75, y - 4 z <= 24576 + 5 * 2^-22,
  //   x <= 2, -3 <= z <= 0 integer, w <= 2^-8
  // The third row misses redundancy by 5 * 2^-22 at z = 0.
  HighsLp otherRow;
  otherRow.num_col_ = 4;
  otherRow.num_row_ = 3;
  otherRow.col_cost_ = {-1.25, -std::ldexp(1, -10), -std::ldexp(1, -16),
                        -std::ldexp(1, -12)};
  otherRow.col_lower_ = {0, 0, -3, 0};
  otherRow.col_upper_ = {2, kHighsInf, 0, std::ldexp(1, -8)};
  otherRow.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                           HighsVarType::kInteger, HighsVarType::kContinuous};
  otherRow.row_lower_ = {-86016 + std::ldexp(35, -17), -kHighsInf, -kHighsInf};
  otherRow.row_upper_ = {kHighsInf, -49145.75, 24576 + std::ldexp(5, -22)};
  otherRow.a_matrix_.format_ = MatrixFormat::kRowwise;
  otherRow.a_matrix_.start_ = {0, 3, 5, 7};
  otherRow.a_matrix_.index_ = {0, 1, 3, 0, 1, 1, 2};
  otherRow.a_matrix_.value_ = {3.5, -3.5, -1.5, 81920, -2, 1, -4};

  for (const auto& lpAndOptimum :
       {std::make_pair(equation, -0.004992), std::make_pair(largeTerm, -128.0),
        std::make_pair(substitution, -0.94), std::make_pair(otherRow, -24.00009536743164)}) {
    for (const std::string presolve : {"off", "on"}) {
      REQUIRE(h.passModel(lpAndOptimum.first) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        lpAndOptimum.second) < 2e-5);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("parallel-columns-small-cost-difference", "[highs_test_presolve]") {
  // min 2.05e-7 x + 1.55e-7 y + 0.001 z + 0.017 b
  //   x + y + 1e5 b >= 1e5, x + y + 4e4 z + 9e4 b >= 9e4
  // with y <= 2e5, z <= 2 and b <= 1 integer. The optimum is 0.0155 at y = 1e5.
  // The columns x and y are parallel, and y is cheaper by less than the dual
  // feasibility tolerance. Fixing y at 0 in favour of x gives 0.017.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {2.05e-7, 1.55e-7, 0.001, 0.017};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 2e5, 2, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {1e5, 9e4};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7};
  lp.a_matrix_.index_ = {0, 1, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {1, 1, 1e5, 1, 1, 4e4, 9e4};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 0.0155) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equation-tolerances", "[highs_test_presolve]") {
  // Each model has an integer column of its own, so that it is a MIP.
  // min -15 * 2^-27 x - 191 * 2^-23 y, 5 x + 1024 y = 5 * 2^21, y <= 1
  // Substituting y leaves x a cost of -5.8e-10, which matters at x = 2^21. The
  // optimum is -0.234375.
  HighsLp cost;
  cost.num_col_ = 3;
  cost.num_row_ = 1;
  cost.col_cost_ = {-std::ldexp(15, -27), -std::ldexp(191, -23), 0};
  cost.col_lower_ = {0, 0, 0};
  cost.col_upper_ = {kHighsInf, 1, 1};
  cost.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                       HighsVarType::kInteger};
  cost.row_lower_ = {std::ldexp(5, 21)};
  cost.row_upper_ = cost.row_lower_;
  cost.a_matrix_.format_ = MatrixFormat::kRowwise;
  cost.a_matrix_.start_ = {0, 2};
  cost.a_matrix_.index_ = {0, 1};
  cost.a_matrix_.value_ = {5, 1024};

  // min 2048.75 x + 0.328125 k + 6144 y, x >= 1,
  //   128 x + 56 k + 1048576 y >= 5243231.5625, k <= 4 integer, y <= 5
  // The second row is an equation at the optimum. With k = 4, x >= 1 then
  // implies y <= 5 - 4e-7. At y = 5, x would be 0.9966. The optimum is
  // 32770.0625 - 0.0025634765625.
  HighsLp bound = cost;
  bound.num_row_ = 2;
  bound.col_cost_ = {2048.75, 0.328125, 6144};
  bound.col_upper_ = {32768, 4, 5};
  bound.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                        HighsVarType::kContinuous};
  bound.row_lower_ = {524288, 5243231.5625};
  bound.row_upper_ = {kHighsInf, kHighsInf};
  bound.a_matrix_.start_ = {0, 1, 4};
  bound.a_matrix_.index_ = {0, 0, 1, 2};
  bound.a_matrix_.value_ = {524288, 128, 56, 1048576};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (const auto& lpAndOptimum :
       {std::make_pair(cost, -0.234375),
        std::make_pair(bound, 32770.0625 - 0.0025634765625)}) {
    for (const std::string presolve : {"off", "on"}) {
      REQUIRE(h.passModel(lpAndOptimum.first) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        lpAndOptimum.second) < 1e-4);
      REQUIRE(std::fabs(h.getInfo().mip_dual_bound - lpAndOptimum.second) <
              1e-4);
    }
  }
  h.resetThreadScheduler(true);
}

static void checkOptimum(const HighsLp& lp, const double optimum,
                         const std::vector<std::string>& presolve_options = {
                             kHighsOnString, kHighsOffString}) {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (const std::string& presolve : presolve_options) {
    h.setOptionValue("presolve", presolve);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-4);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equation-rounded-coefficients",
          "[highs_test_presolve]") {
  // With f0 = -165539586841, f1 = -55179862282 and b = 10 all rows hold in the
  // decimals below. As doubles the coefficients of f1 are off by up to 2.3e-13,
  // and at that value a row then misses its side by more than the tolerance. So
  // the equation of f0 and f1 proves nothing, although its side isn't a
  // multiple of the coefficient of f0
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, -1};
  lp.col_lower_ = {-331079173692, -110359724574, 0};
  lp.col_upper_ = {331079173692, 110359724574, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-533.95793357549128, -kHighsInf, 3641.2280279196308,
                   -2392.1479765775000};
  lp.row_upper_ = {kHighsInf, -387.69332684077718, 3641.2280279196308,
                   -2392.1479765775000};
  lp.a_matrix_.start_ = {0, 4, 8, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 3};
  lp.a_matrix_.value_ = {-100.7911452762,     -81.54077572788,
                         728.2522271674,      -482.4295953155,
                         302.37343582860004,  244.62232718363999,
                         -2184.7566815021994, 1447.2887859465000,
                         -3,                  2,
                         2};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  // the search needs about as many nodes as it may have here
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equation-costs-cancel", "[highs_test_presolve]") {
  // The equations leave x2 a cost of -57481.195 - 125 + 57603 + 3.195 = 0. In
  // doubles it is 7.6e-12, and x2 has no bounds: the model looked unbounded
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 5;
  lp.col_cost_ = {-3, -172443.585, -125, 4431, -31.95};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {1, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(5, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 2, 1, 0, -kHighsInf};
  lp.row_upper_ = {4, 2, 1, 0, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 7, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 2, 3, 2, 4, 0, 1};
  lp.a_matrix_.value_ = {2, -3, 1, -13, 1, 0.1, 1, 0.4, 1e-5};
  checkOptimum(lp, 119390.39);

  lp.integrality_.clear();
  checkOptimum(lp, 119390.39);
}

TEST_CASE("lp-small-cost-cancels-last", "[highs_test_presolve]") {
  // As in doubleton-equation-costs-cancel, but the costs of x2 are -57481.195 -
  // 125 + 57603 + 3.19 + 0.005 = 0. If 0.005 is added last, what is left in
  // doubles is more than 1e-9 of it. So try each order of the equations
  std::vector<HighsInt> order = {0, 1, 2, 3};
  const HighsInt other[] = {1, 3, 4, 5};
  const double coef[] = {-3, 1, 1, 1};
  const double coef2[] = {1, -13, 0.1, 0.1};
  const double side[] = {2, 1, 0, 0};
  do {
    HighsLp lp;
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = {-3, -172443.585, -125, 4431, -31.9, -0.05};
    lp.col_lower_.assign(6, -kHighsInf);
    lp.col_upper_.assign(6, kHighsInf);
    lp.col_lower_[0] = 0;
    lp.col_upper_[0] = 1;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0};
    for (const HighsInt i : order) {
      lp.row_lower_.push_back(side[i]);
      lp.row_upper_.push_back(side[i]);
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {2, other[i]});
      lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(),
                                 {coef2[i], coef[i]});
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
    lp.row_lower_.push_back(-kHighsInf);
    lp.row_upper_.push_back(1);
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {0, 1});
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {0.4, 1e-5});
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    checkOptimum(lp, 119390.39);
  } while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("doubleton-equation-small-cost-stays", "[highs_test_presolve]") {
  // x1 = x2 leaves x1 a cost of 5.08e-11, which is no rounding error. Each unit
  // of x3 lets x1 fall by one, and x3 can be 5e9. At the optimum x0 = 1 and
  // x1 = -5000000742
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {-15, -69.1499999999492, 69.15, 5.08e-12};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {1, kHighsInf, kHighsInf, 5e9};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -742};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 2, 1, 3};
  lp.a_matrix_.value_ = {-1, 1, 1, 1};
  checkOptimum(lp, -15.2286000376936);

  // the cost of x1 is within the dual feasibility tolerance, so without presolve
  // simplex may leave x1 where it is
  lp.integrality_.clear();
  checkOptimum(lp, -15.2286000376936, {kHighsOnString});
}

TEST_CASE("aggregator-small-costs", "[highs_test_presolve]") {
  // min -3 * 2^-34 x + 2^-35 y, 7 x + 7 y <= 7 * 2^21, 2 x + y >= 2^22,
  //   x <= 2^21, and an integer column of its own
  // Substituting y leaves x a cost of -7 * 2^-35, which matters at x = 2^21.
  // The optimum is -3 * 2^-13.
  HighsLp cost;
  cost.num_col_ = 3;
  cost.num_row_ = 2;
  cost.col_cost_ = {-std::ldexp(3, -34), std::ldexp(1, -35), 0};
  cost.col_lower_ = {0, 0, 0};
  cost.col_upper_ = {std::ldexp(1, 21), kHighsInf, 2};
  cost.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                       HighsVarType::kInteger};
  cost.row_lower_ = {-kHighsInf, std::ldexp(1, 22)};
  cost.row_upper_ = {std::ldexp(7, 21), kHighsInf};
  cost.a_matrix_.format_ = MatrixFormat::kRowwise;
  cost.a_matrix_.start_ = {0, 2, 4};
  cost.a_matrix_.index_ = {0, 1, 0, 1};
  cost.a_matrix_.value_ = {7, 7, 2, 1};

  // min 3 * 2^-22 x + 0.046875 y + 2^-24 k - 2^-20 u,
  //   1.5 x + 98304 y - 2 u >= 393216, 32 x + 262144 y - 24 v <= 6553600,
  //   524288 y - 6144 k - 128 u >= 524288 - 2^-18,
  //   y <= 1, k <= 3 integer, v <= 12288, u <= 1792
  // The second row is slack at the optimum of 0.1875. It was taken as an
  // equation, since its dual has the wrong sign by less than 1e-7.
  HighsLp dual;
  dual.num_col_ = 5;
  dual.num_row_ = 3;
  dual.col_cost_ = {std::ldexp(3, -22), 0.046875, std::ldexp(1, -24), 0,
                    -std::ldexp(1, -20)};
  dual.col_lower_ = {0, 0, 0, 0, 0};
  dual.col_upper_ = {kHighsInf, 1, 3, 12288, 1792};
  dual.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                       HighsVarType::kInteger, HighsVarType::kContinuous,
                       HighsVarType::kContinuous};
  dual.row_lower_ = {393216, -kHighsInf, 524288 - std::ldexp(1, -18)};
  dual.row_upper_ = {kHighsInf, 6553600, kHighsInf};
  dual.a_matrix_.format_ = MatrixFormat::kRowwise;
  dual.a_matrix_.start_ = {0, 3, 6, 9};
  dual.a_matrix_.index_ = {0, 1, 4, 0, 1, 3, 1, 2, 4};
  dual.a_matrix_.value_ = {1.5, 98304, -2, 32, 262144, -24, 524288, -6144,
                           -128};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (const auto& lpAndOptimum :
       {std::make_pair(cost, -std::ldexp(3, -13)),
        std::make_pair(dual, 0.1875)}) {
    for (const std::string presolve : {"off", "on"}) {
      REQUIRE(h.passModel(lpAndOptimum.first) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        lpAndOptimum.second) < 1e-5);
      REQUIRE(std::fabs(h.getInfo().mip_dual_bound - lpAndOptimum.second) <
              1e-5);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("repair-lp-fresh-factor", "[highs_test_presolve]") {
  // min 0.005 x + 5e-5 y + 2e-8 z, 70000 n + y >= 350000.9999991,
  // 500000 x + 5000 y + z >= 5034.995500004, 9 n - 5 z <= 45,
  // 100 n - 3 y = 497.0000027, n integer, 0 <= x <= 7e-5, 0 <= y <= 1,
  // 0 <= z <= 5e5. The point of the root LP misses a row, and the LP that
  // repairs it used to end with a point that misses a row as well.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0.005, 5e-5, 2e-8};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 7e-5, 1, 500000};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {350000.9999991, 5034.995500004, -kHighsInf, 497.0000027};
  lp.row_upper_ = {kHighsInf, kHighsInf, 45, 497.0000027};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 9};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 3, 0, 3, 0, 2};
  lp.a_matrix_.value_ = {70000, 1, 500000, 5000, 1, 9, -5, 100, -3};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // This heuristic finds a point that is 3.5e-7 worse than the optimum. Then
  // the search only looks for one that is better by more than the tolerance
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 5.0349955e-05) <
            1e-9);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("forcing-column-small-cost", "[highs_test_presolve]") {
  // min -9 c x + 4 c y + c w - z / 4 with c = 2^-29, subject to
  // 9 x - 4 y - 4 w <= -2^32 and w + 2^26 z <= 2^29, where x, y >= 0,
  // 0 <= w <= 2^29 and z is an integer in [0, 8]. The optimum is 5, at
  // x = z = 0 and y = w = 2^29. The cost of y is less than the dual feasibility
  // tolerance. Taking y as a forcing column drops that cost and the first row,
  // so nothing asks for w any more, and the point returned costs 6.
  const double c = std::ldexp(1.0, -29);
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {-9 * c, 4 * c, c, -0.25};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, std::ldexp(1.0, 29), 8};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {-std::ldexp(1.0, 32), std::ldexp(1.0, 29)};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 2, 3};
  lp.a_matrix_.value_ = {9, -4, -4, 1, std::ldexp(1.0, 26)};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // merging parallel columns has a tolerance on costs of its own, which makes
  // the dual bound of this model wrong
  REQUIRE(h.setOptionValue("presolve_rule_off",
                           1 << kPresolveRuleParallelRowsAndCols) ==
          HighsStatus::kOk);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 5) < 1e-5);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 5) < 1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("forcing-row-slack", "[highs_test_presolve]") {
  // Found by mip-torture's wrong-false-infeasible-66be8f80. The rows
  //   scale * x + scale * y >= scale and coef * x + y + w <= 1
  // leave x = 0, y = 1, w = 0 as the only feasible point. The upper bound of x
  // lets the activity of the first row exceed its side by less than the
  // feasibility tolerance. Taking it as a forcing row fixes x at that bound and
  // violates the second row.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const bool mip : {true, false}) {
    const double slack = mip ? 5e-7 : 5e-8;
    for (const auto& scaleAndCoef :
         {std::make_pair(1.0 / 512, 160.0), std::make_pair(1.0, 1000.0)}) {
      // the first row as >= and as <= inequality
      for (const double sign : {1.0, -1.0}) {
        const double scale = sign * scaleAndCoef.first;
        HighsLp lp;
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = {1, 1, -1};
        lp.col_lower_ = {0, 0, 0};
        lp.col_upper_ = {slack / scaleAndCoef.first, 1, 3};
        if (mip)
          lp.integrality_ = {HighsVarType::kContinuous,
                             HighsVarType::kContinuous, HighsVarType::kInteger};
        lp.row_lower_ = {sign > 0 ? scale : -kHighsInf, -kHighsInf};
        lp.row_upper_ = {sign > 0 ? kHighsInf : scale, 1};
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = {0, 2, 5};
        lp.a_matrix_.index_ = {0, 1, 0, 1, 2};
        lp.a_matrix_.value_ = {scale, scale, scaleAndCoef.second, 1, 1};
        for (const std::string presolve : {"off", "on"}) {
          REQUIRE(h.passModel(lp) == HighsStatus::kOk);
          REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
          REQUIRE(h.run() == HighsStatus::kOk);
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-5);
        }
      }
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("repair-lp-without-presolve", "[highs_test_presolve]") {
  // Two feasible MIPs for which the point of the root LP misses a row, and
  // presolve spoils the LP that repairs it. Both used to end as infeasible.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_small_tree", false);
  // MIP presolve would solve them before a repair LP is needed
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  auto solve = [&](HighsLp& lp, const double optimum) {
    lp.sense_ = ObjSense::kMaximize;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) <
            1e-6 * std::fabs(optimum));
  };

  // The repair LP comes back from postsolve with a violated row.
  // n = 4 and x3 = 600000, so x1 = 0.5 and x5 = 300.0625
  HighsLp violated;
  violated.num_col_ = 6;
  violated.num_row_ = 6;
  violated.col_cost_ = {0, -4e-6, 0, 0, 0.04, -8e-10};
  violated.col_lower_ = {0, 0, 0, 0, 0, 0};
  violated.col_upper_ = {4, kHighsInf, 3, 600000, kHighsInf, kHighsInf};
  violated.integrality_.assign(6, HighsVarType::kContinuous);
  violated.integrality_[0] = HighsVarType::kInteger;
  violated.row_lower_ = {2402402, -200, 5399999.999999976, 0, 5154000, 3600013};
  violated.row_upper_ = {kHighsInf, kHighsInf, kHighsInf,
                         0,         kHighsInf, kHighsInf};
  violated.a_matrix_.start_ = {0, 4, 6, 9, 10, 14, 18};
  violated.a_matrix_.index_ = {0, 1, 4, 5, 1, 5, 0, 3, 4,
                               4, 1, 2, 3, 5, 1, 2, 3, 4};
  violated.a_matrix_.value_ = {600000, 3, -400000, 8,  -4000,  6,
                               900000, 3, -70,     -4, 700000, 800,
                               8,      6, 8,       3,  6,      -70000};
  solve(violated, -4e-6 * 0.5 - 8e-10 * 300.0625);

  // Presolve finds the repair LP infeasible.
  // x6 = 1e-4, so x2 = 300000 and x5 = (7 * 300000 + 4e-4 - 2e6) / 3000
  HighsLp infeasible;
  infeasible.num_col_ = 7;
  infeasible.num_row_ = 5;
  infeasible.col_cost_ = {0, 0, 0, 0, 0, 6e-6, 0};
  infeasible.col_lower_.assign(7, 0);
  infeasible.col_upper_.assign(7, kHighsInf);
  infeasible.col_upper_[1] = 1;
  infeasible.integrality_.assign(7, HighsVarType::kContinuous);
  infeasible.integrality_[1] = HighsVarType::kInteger;
  infeasible.row_lower_ = {-2700000.0005, 90, -kHighsInf, 1800000, 2000000};
  infeasible.row_upper_ = {-2700000.0005, kHighsInf, 1e-9, kHighsInf,
                           kHighsInf};
  infeasible.a_matrix_.start_ = {0, 2, 4, 6, 8, 11};
  infeasible.a_matrix_.index_ = {2, 6, 0, 6, 0, 3, 2, 4, 2, 5, 6};
  infeasible.a_matrix_.value_ = {-9, -5,   -50, 900000, 7, 4,
                                 6,  -100, 7,   -3000,  4};
  solve(infeasible, 6e-6 * (7 * 300000 + 4e-4 - 2e6) / 3000);

  h.resetThreadScheduler(true);
}

TEST_CASE("forcing-row-rounding", "[highs_test_presolve]") {
  // Found by mip-torture's incomplete-must-solve-41e2d67f. The only feasible
  // point is (3/8, 3/8, 0, 7/4, 11/8). Presolve divides by 3, so that a row
  // that is forcing misses its side by a rounding error of 4e-16. If it is not
  // taken as a forcing row, a later reduction gives a point that violates rows
  // by 0.5. Simplex or crossover would repair that point, so switch both off.
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 7;
  lp.col_cost_ = {0, 0, 0, 1, 0};
  lp.col_lower_ = {0, 0, 0, 0, 1};
  lp.col_upper_ = {1, 1, 5, 3, 4};
  lp.row_lower_ = {1.75, 5.25, 4.125, -kHighsInf, 0, -1.375, 1.75};
  lp.row_upper_ = {kHighsInf, kHighsInf, 4.625, 3.125, 0, -1.375, 1.75};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8, 11, 12, 14, 16};
  lp.a_matrix_.index_ = {0, 4, 1, 3, 4, 0, 3, 4, 2, 3, 4, 2, 2, 4, 1, 4};
  lp.a_matrix_.value_ = {1, 1, 1, 2, 1, -1, 1, 2, 1, 1, 1, 2, 3, -1, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("solver", kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
          HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1.75) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("crossed-implied-row-dual-bounds", "[highs_test_presolve]") {
  // Columns bound the dual of the ranged row in opposite directions, since the
  // bounds of one are implied by the row and the bounds of the other, and vice
  // versa. The two bounds on the row dual do not hold together.
  auto solve = [&](const HighsLp& lp, bool use_ipm,
                   const std::vector<double>& solution) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    if (use_ipm) {
      // simplex or crossover would repair a wrong point
      REQUIRE(h.setOptionValue("solver", kIpxString) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
              HighsStatus::kOk);
    }
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

    // check the primal values, that the duals add up to the costs, and that a
    // dual is positive only at a lower bound and negative only at an upper one
    const HighsSolution& s = h.getSolution();
    auto checkDual = [](double dual, double value, double lower, double upper) {
      if (dual > 1e-6) REQUIRE(std::fabs(value - lower) < 1e-6);
      if (dual < -1e-6) REQUIRE(std::fabs(value - upper) < 1e-6);
    };
    std::vector<double> cost = s.col_dual;
    for (HighsInt i = 0; i < lp.num_row_; ++i) {
      checkDual(s.row_dual[i], s.row_value[i], lp.row_lower_[i],
                lp.row_upper_[i]);
      for (HighsInt k = lp.a_matrix_.start_[i]; k < lp.a_matrix_.start_[i + 1];
           ++k)
        cost[lp.a_matrix_.index_[k]] += lp.a_matrix_.value_[k] * s.row_dual[i];
    }
    for (HighsInt j = 0; j < lp.num_col_; ++j) {
      REQUIRE(std::fabs(s.col_value[j] - solution[j]) < 1e-6);
      REQUIRE(std::fabs(cost[j] - lp.col_cost_[j]) < 1e-6);
      checkDual(s.col_dual[j], s.col_value[j], lp.col_lower_[j],
                lp.col_upper_[j]);
    }
    h.resetThreadScheduler(true);
  };

  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0.5, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {-1, 1};

  // the first column used to be substituted with the wrong side of the row,
  // which gives -1 for the second
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1.125, 1};
  lp.row_lower_ = {-1};
  lp.row_upper_ = {0};
  solve(lp, true, {0, 0});

  // the row dual used to have the wrong sign
  lp.col_lower_ = {0.875, 0.375};
  lp.col_upper_ = {1.875, kHighsInf};
  lp.row_lower_ = {-1};
  lp.row_upper_ = {-0.5};
  solve(lp, true, {0.875, 0.375});

  // correcting the sign of the row dual must keep the basis consistent
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 1, 0.5};
  lp.col_lower_ = {1.375, 1.75, 1.5};
  lp.col_upper_ = {1.875, 2.25, 2.625};
  lp.row_lower_ = {-kHighsInf, 3.625};
  lp.row_upper_ = {-2, 4.125};
  lp.a_matrix_.start_ = {0, 1, 4};
  lp.a_matrix_.index_ = {2, 0, 1, 2};
  lp.a_matrix_.value_ = {-1, 1, -1, 2};
  solve(lp, false, {1.875, 1.75, 2});

  // bounds on a row dual that cross must be kept if one of them comes from a
  // column without a bound, since they prove that this LP is not bounded:
  // presolve used to reduce it to empty, with the wrong sign for two duals
  HighsLp unbounded;
  unbounded.num_col_ = 3;
  unbounded.num_row_ = 2;
  unbounded.sense_ = ObjSense::kMaximize;
  unbounded.col_cost_ = {0, 1, -1};
  unbounded.col_lower_ = {0, 0, -kHighsInf};
  unbounded.col_upper_.assign(3, kHighsInf);
  unbounded.row_lower_ = {-kHighsInf, 0};
  unbounded.row_upper_ = {0, kHighsInf};
  unbounded.a_matrix_.format_ = MatrixFormat::kRowwise;
  unbounded.a_matrix_.start_ = {0, 3, 5};
  unbounded.a_matrix_.index_ = {0, 1, 2, 0, 1};
  unbounded.a_matrix_.value_ = {1, -2, 1, 2, -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("solver", kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("run_crossover", kHighsOffString) ==
          HighsStatus::kOk);
  REQUIRE(h.passModel(unbounded) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-tolerance", "[highs_test_presolve]") {
  // An implied bound that misses the bound of its column by less than the
  // feasibility tolerance used to count as implying it. Large coefficients in
  // other rows multiply the miss, and the MIP was called infeasible. The
  // optimum is computed in exact arithmetic
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {2, 0.5, 0.19, -2e-5, 0, 1.91e-5, 0.014, 0, 0};
  lp.col_lower_ = {-2, 0, 0, -18432, 0, -131072, 0, 0, -0.0002441};
  lp.col_upper_ = {kHighsInf, 0.0068359375, kHighsInf, 0, 0.0000762939453125,
                   kHighsInf, 0.002,        kHighsInf, 0};
  lp.integrality_.assign(9, HighsVarType::kContinuous);
  lp.integrality_[7] = HighsVarType::kInteger;
  lp.row_lower_ = {0.22974, -kHighsInf, 10000, 393230.975830078125};
  lp.row_upper_ = {0.22974, 300, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 12, 15};
  lp.a_matrix_.index_ = {4, 7, 8, 0, 1, 3, 7, 2, 3, 5, 6, 8, 0, 4, 6};
  lp.a_matrix_.value_ = {-16,   0.078125, 14,      2,      30000,
                         -0.44, 60,       -2000,   0.12,   -0.16,
                         -100,  -40000,   -196608, 197000, -300};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 5.19051759439883) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-slack", "[highs_test_presolve]") {
  // max -6x + 4y - z, x in {0..3}, y in {-3..0}, 0 <= z <= 9. The first row,
  // times 16, is 3x - 2y + z >= 12.000008. Dual-fix probing used to take it as
  // redundant at x = 2, y = -3, z = 0, where it misses its side by 5e-7, and
  // fixed z = 0. Propagating the row then cut off x = 2, which left -26. The
  // optimum is -24.000008, and -24 at z = 0 is within the tolerance
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {-6, 0, 4, -1};
  lp.col_lower_ = {0, -9, -3, 0};
  lp.col_upper_ = {3, 0, 0, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {0.7500005, -kHighsInf, -4, -16};
  lp.row_upper_ = {kHighsInf, -1.06250025, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 12};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 2, 0, 1, 2, 0, 2, 3};
  lp.a_matrix_.value_ = {0.1875, -0.125, 0.0625, -0.25, 0.03125, 0.25,
                         -0.5,   0.5,    1,      -4,    2,       -2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 24.000008) < 1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("fourier-motzkin-postsolve-slack", "[highs_test_presolve]") {
  // Presolve removes a row that Fourier-Motzkin elimination made although it is
  // missed by less than the feasibility tolerance. The limits on the eliminated
  // column then cross. Postsolve used to take the lower one, which violated the
  // other side by 8e-6 in the first MIP and by 6.4e-5 in the second, and both
  // ended in a solve error. The optima without a tolerance are 19.000016 and
  // -13, and points within it have 13.000016 and -9
  HighsLp boundViolated;
  boundViolated.num_col_ = 5;
  boundViolated.num_row_ = 4;
  boundViolated.col_cost_ = {0, 3, 1, 7, 2};
  boundViolated.col_lower_ = {0, 0, 0, 0, 0};
  boundViolated.col_upper_ = {9, 2, 1, 2, 9};
  boundViolated.integrality_ = {
      HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger,
      HighsVarType::kInteger, HighsVarType::kContinuous};
  boundViolated.row_lower_ = {0.156250125, 0.1875005, -4, -kHighsInf};
  boundViolated.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 10};
  boundViolated.a_matrix_.format_ = MatrixFormat::kRowwise;
  boundViolated.a_matrix_.start_ = {0, 3, 5, 7, 10};
  boundViolated.a_matrix_.index_ = {0, 2, 3, 1, 4, 2, 4, 0, 1, 2};
  boundViolated.a_matrix_.value_ = {0.015625, 0.03125, 0.015625, 0.125, 0.0625,
                                    -1,       -1,      1,        1,     3};

  HighsLp rowViolated;
  rowViolated.num_col_ = 5;
  rowViolated.num_row_ = 2;
  rowViolated.sense_ = ObjSense::kMaximize;
  rowViolated.col_cost_ = {-1, -3, 0, -8, -4};
  rowViolated.col_lower_ = {0, 0, 0, 0, 0};
  rowViolated.col_upper_ = {2, 3, 9, 1, 3};
  rowViolated.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                              HighsVarType::kContinuous, HighsVarType::kInteger,
                              HighsVarType::kInteger};
  rowViolated.row_lower_ = {1.4375005, -88};
  rowViolated.row_upper_ = {kHighsInf, kHighsInf};
  rowViolated.a_matrix_.format_ = MatrixFormat::kRowwise;
  rowViolated.a_matrix_.start_ = {0, 3, 8};
  rowViolated.a_matrix_.index_ = {1, 2, 4, 0, 1, 2, 3, 4};
  rowViolated.a_matrix_.value_ = {0.375, 0.0625, 0.125, -8, -16, -8, -16, -8};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (const auto& lpAndOptimum : {std::make_pair(boundViolated, 19.000016),
                                   std::make_pair(rowViolated, -13.0)}) {
    const HighsLp& lp = lpAndOptimum.first;
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // not worse than the optimum without a tolerance
    REQUIRE(static_cast<int>(lp.sense_) *
                (h.getInfo().objective_function_value - lpAndOptimum.second) <
            1e-5);
    const std::vector<double>& x = h.getSolution().col_value;
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      REQUIRE(x[col] >= lp.col_lower_[col] - 1e-6);
      REQUIRE(x[col] <= lp.col_upper_[col] + 1e-6);
    }
    for (HighsInt row = 0; row < lp.num_row_; ++row) {
      double activity = 0;
      for (HighsInt k = lp.a_matrix_.start_[row];
           k < lp.a_matrix_.start_[row + 1]; ++k)
        activity += lp.a_matrix_.value_[k] * x[lp.a_matrix_.index_[k]];
      REQUIRE(activity >= lp.row_lower_[row] - 1e-6);
      REQUIRE(activity <= lp.row_upper_[row] + 1e-6);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("aggregator-keeps-symmetry", "[highs_test_presolve]") {
  // Two identical blocks of a binary and three continuous columns, joined by
  // two equations. The aggregator substitutes a column of one block, and then
  // no symmetry is left, so presolve has to start again without it.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 10;
  lp.col_cost_ = {1, 1, -4, -2, 1, 1, -4, -2};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 1, 2, 5, 1, 1, 2, 5};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_.assign(8, -kHighsInf);
  lp.row_lower_.insert(lp.row_lower_.end(), {7, 9});
  lp.row_upper_ = {6, 0, 1, 1, 6, 0, 1, 1, 7, 9};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 8, 11, 15, 19, 23, 26, 30};
  lp.a_matrix_.index_ = {0, 1, 2, 9, 0, 2, 8, 9, 0, 2, 8, 0, 1, 2, 9,
                         4, 5, 6, 9, 4, 6, 8, 9, 4, 6, 8, 4, 5, 6, 9};
  lp.a_matrix_.value_ = {1, 3, -4, 2, 2, 3, 3, 2, -3, 3, 2, 5, -4, -4, 1,
                         1, 3, -4, 2, 2, 3, 3, 2, -3, 3, 2, 5, -4, -4, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.presolve() == HighsStatus::kOk);
  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(h.getPresolvedLp(), 1e-9);
  REQUIRE(detection.initializeDetection());
  HighsSymmetries symmetries;
  detection.run(symmetries);
  REQUIRE(symmetries.numGenerators > 0);

  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(doubleEqual(h.getInfo().objective_function_value, -55.0 / 7.0));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("aggregator-removes-all-columns", "[highs_test_presolve]") {
  // Columns 0 and 3 are interchangeable, and the aggregator leaves no column at
  // all, so there is no model to look for the remaining symmetry in
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {-2, 2, 2, -2, -3};
  lp.col_lower_ = {1, 1, 1, 1, 0};
  lp.col_upper_ = {2, 8, 8, 2, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 6};
  lp.row_upper_ = {4, 4, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 12};
  lp.a_matrix_.index_ = {0, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 3};
  lp.a_matrix_.value_.assign(12, 1);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 4);
  h.resetThreadScheduler(true);
}

// Items of two kinds go into three bins, which cost something to open. All
// items have to be packed. Columns 0, 1, 2 open the bins, and column 3 + 3 * i
// + b puts item i into bin b. The items 0 and 1 are of the first kind
static HighsLp itemsInBins() {
  const std::vector<double> fixed = {9, 29, 8};
  const std::vector<double> capacity = {28, 34, 27};
  const std::vector<double> size = {11, 10};
  const std::vector<std::vector<double>> cost = {{8, 4, 3}, {6, 9, 5}};
  HighsLp lp;
  lp.num_col_ = 21;
  lp.num_row_ = 9;
  lp.col_cost_ = fixed;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt b = 0; b < 3; b++) {
    lp.a_matrix_.index_.push_back(6 + b);
    lp.a_matrix_.value_.push_back(-capacity[b]);
    lp.a_matrix_.start_.push_back(b + 1);
  }
  for (HighsInt i = 0; i < 6; i++) {
    const HighsInt kind = i < 2 ? 0 : 1;
    for (HighsInt b = 0; b < 3; b++) {
      lp.col_cost_.push_back(cost[kind][b]);
      lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {i, 6 + b});
      lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {1, size[kind]});
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
  }
  lp.col_lower_.assign(21, 0);
  lp.col_upper_.assign(21, 1);
  lp.integrality_.assign(21, HighsVarType::kInteger);
  lp.row_lower_ = {1, 1, 1, 1, 1, 1, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {1, 1, 1, 1, 1, 1, 0, 0, 0};
  lp.setMatrixDimensions();
  return lp;
}

// The violation of the rows, and the objective
static std::pair<double, double> evaluate(const HighsLp& lp,
                                          const std::vector<double>& x) {
  HighsSolution solution;
  solution.col_value = x;
  calculateRowValuesQuad(lp, solution);
  double violation = 0;
  double objective = lp.offset_;
  for (HighsInt row = 0; row < lp.num_row_; row++)
    violation =
        std::max({violation, lp.row_lower_[row] - solution.row_value[row],
                  solution.row_value[row] - lp.row_upper_[row]});
  for (HighsInt col = 0; col < lp.num_col_; col++)
    objective += lp.col_cost_[col] * x[col];
  return {violation, objective};
}

TEST_CASE("merge-columns-model", "[highs_test_presolve]") {
  // The items of a kind are interchangeable, so for each bin and kind there is
  // one column left, the number of items
  const HighsLp lp = itemsInBins();
  HighsLp merged = lp;
  presolve::HighsColumnMerging merging(merged);
  REQUIRE(merging.findClasses(0.5, 1e-9));
  REQUIRE(merging.numClasses() == 6);
  // the largest sides that the rows had: those of the two kinds of items, then
  // those of the bins
  std::vector<double> row_magnitude = {5, 3, 1, 9, 2, 4, 10, 20, 30};
  std::vector<double> cost_error(lp.num_col_);
  std::iota(cost_error.begin(), cost_error.end(), 0.0);
  merging.mergeModel(merged, row_magnitude, cost_error);
  presolve::HighsPostsolveStack stack;
  stack.initializeIndexMaps(lp.num_row_, lp.num_col_);
  merging.addReduction(stack);
  REQUIRE(merged.num_col_ == 9);
  REQUIRE(merged.num_row_ == 5);
  // a row of items is multiplied by the number of items, and a merged row is as
  // exact as the least exact one of its class
  REQUIRE(row_magnitude == std::vector<double>{10, 36, 10, 20, 30});
  // so is the cost of a merged column. the new columns come last
  REQUIRE(cost_error == std::vector<double>{0, 1, 2, 6, 7, 8, 18, 19, 20});
  const std::vector<double> size = {2, 2, 2, 4, 4, 4};
  for (HighsInt col = 3; col < 9; col++) {
    REQUIRE(merged.integrality_[col] == HighsVarType::kInteger);
    REQUIRE(merged.col_upper_[col] == size[col - 3]);
  }

  // a point of the model: items 0, 2 into bin 0, items 1, 3 into bin 1, and
  // items 4, 5 into bin 2
  std::vector<double> x(21, 0);
  x[0] = x[1] = x[2] = 1;
  for (HighsInt col : {3 + 0, 3 + 4, 3 + 6, 3 + 10, 3 + 14, 3 + 17}) x[col] = 1;
  const std::pair<double, double> before = evaluate(lp, x);
  REQUIRE(before.first == 0);
  const std::vector<double> y = stack.getReducedPrimalSolution(x);
  REQUIRE(y == std::vector<double>{1, 1, 1, 1, 1, 0, 1, 1, 2});
  REQUIRE(evaluate(merged, y) == before);

  // the point can come back as another order of the items
  HighsOptions options;
  HighsSolution solution;
  solution.value_valid = true;
  solution.col_value = y;
  solution.row_value.assign(merged.num_row_, 0);
  stack.undoPrimal(options, solution);
  REQUIRE(solution.col_value.size() == 21);
  for (double value : solution.col_value) REQUIRE((value == 0 || value == 1));
  REQUIRE(evaluate(lp, solution.col_value) == before);
  REQUIRE(stack.getReducedPrimalSolution(solution.col_value) == y);
}

TEST_CASE("merge-columns-lp", "[highs_test_presolve]") {
  // The relaxation has the same classes. An optimal solution of the merged LP
  // is one of the LP, with its duals, once it is unfolded
  HighsLp lp = itemsInBins();
  lp.integrality_.clear();
  // 14 columns and rows are left of 30
  REQUIRE(!presolve::HighsColumnMerging(lp, true).findLpClasses(0.4, 1e-9));
  presolve::HighsColumnMerging merging(lp, true);
  REQUIRE(merging.findLpClasses(0.5, 1e-9));
  HighsLp merged = lp;
  std::vector<double> row_magnitude(lp.num_row_);
  std::vector<double> cost_error(lp.num_col_);
  merging.mergeModel(merged, row_magnitude, cost_error);
  REQUIRE(merged.num_col_ == 9);
  REQUIRE(merged.num_row_ == 5);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  merged.integrality_.clear();
  REQUIRE(h.passModel(merged) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  HighsSolution solution = h.getSolution();
  merging.unfold(solution);
  REQUIRE(solution.col_value.size() == 21);
  REQUIRE(solution.row_dual.size() == 9);
  const std::pair<double, double> point = evaluate(lp, solution.col_value);
  REQUIRE(point.first <= 1e-9);
  REQUIRE(doubleEqual(point.second, h.getInfo().objective_function_value));
  double dual_objective = 0;
  for (HighsInt row = 0; row < lp.num_row_; row++) {
    const double dual = solution.row_dual[row];
    if (dual != 0)
      dual_objective +=
          dual * (dual > 0 ? lp.row_lower_[row] : lp.row_upper_[row]);
  }
  for (HighsInt col = 0; col < lp.num_col_; col++) {
    double dual = lp.col_cost_[col];
    for (HighsInt el = lp.a_matrix_.start_[col];
         el < lp.a_matrix_.start_[col + 1]; el++)
      dual -=
          lp.a_matrix_.value_[el] * solution.row_dual[lp.a_matrix_.index_[el]];
    REQUIRE(std::fabs(dual - solution.col_dual[col]) <= 1e-9);
    dual_objective +=
        dual * (dual > 0 ? lp.col_lower_[col] : lp.col_upper_[col]);
  }
  REQUIRE(doubleEqual(dual_objective, point.second));
  h.resetThreadScheduler(true);
}

TEST_CASE("merge-columns-lp-equal-codes", "[highs_test_presolve]") {
  // The classes are found with codes modulo 2^61 - 1, in which 2^-20 and 2^41
  // are the same. Rows or columns that differ in that mustn't be merged
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_.assign(4, 1);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 10);
  lp.row_lower_.assign(4, 1);
  lp.row_upper_.assign(4, kHighsInf);
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_.assign(4, std::ldexp(1.0, -20));
  REQUIRE(presolve::HighsColumnMerging(lp, true).findLpClasses(0.5, 1e-9));
  lp.a_matrix_.value_[3] = std::ldexp(1.0, 41);
  REQUIRE(!presolve::HighsColumnMerging(lp, true).findLpClasses(0.5, 1e-9));

  // Two columns in all rows: the rows are alike, and only the columns differ
  lp.num_col_ = 2;
  lp.col_cost_.resize(2);
  lp.col_lower_.resize(2);
  lp.col_upper_.resize(2);
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_.assign(8, std::ldexp(1.0, -20));
  REQUIRE(presolve::HighsColumnMerging(lp, true).findLpClasses(0.5, 1e-9));
  std::fill(lp.a_matrix_.value_.begin() + 4, lp.a_matrix_.value_.end(),
            std::ldexp(1.0, 41));
  REQUIRE(!presolve::HighsColumnMerging(lp, true).findLpClasses(0.5, 1e-9));

  // Each row and column has the same four numbers, but for one 2^41 that is
  // 2^-20. The sums of the four are too long to be exact, so they can't tell
  const double p = std::ldexp(1.0, 49);
  const double q = std::ldexp(1.0, -4);
  const double s = std::ldexp(1.0 + std::ldexp(1.0, -52), -29);
  const double u = std::ldexp(1.0, 41);
  const double v = std::ldexp(1.0, -20);
  lp.num_col_ = 4;
  lp.col_cost_.assign(4, -1);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 10);
  lp.row_lower_.assign(4, -kHighsInf);
  lp.row_upper_.assign(4, p);
  lp.a_matrix_.start_ = {0, 4, 8, 12, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {u, p, q, s, p, q, s, v, q, s, u, p, s, u, p, q};
  REQUIRE(!presolve::HighsColumnMerging(lp, true).findLpClasses(0.5, 1e-9));
}

TEST_CASE("merge-columns-solve", "[highs_test_presolve]") {
  const HighsLp lp = itemsInBins();
  const double optimal_objective = 76;
  // feasible, and not optimal
  std::vector<double> given(21, 0);
  given[0] = given[1] = given[2] = 1;
  for (HighsInt col : {3 + 0, 3 + 4, 3 + 6, 3 + 10, 3 + 14, 3 + 17})
    given[col] = 1;

  Highs h;
  h.setOptionValue("output_flag", true);
  h.setOptionValue("log_to_console", dev_run);
  bool merged;
  bool restarted;
  bool give_solution = false;
  h.setCallback([&](int type, const std::string& message,
                    const HighsCallbackOutput*, HighsCallbackInput* data_in,
                    void*) {
    if (type == kCallbackMipUserSolution) {
      if (give_solution) data_in->setSolution(given.size(), given.data());
      return;
    }
    if (message.find("Merging 6 classes") == 0) merged = true;
    if (message.find("Model after restart") == 0) restarted = true;
  });
  h.startCallback(kCallbackLogging);
  h.startCallback(kCallbackMipUserSolution);
  auto solve = [&]() {
    merged = false;
    restarted = false;
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == optimal_objective);
    REQUIRE(evaluate(lp, h.getSolution().col_value).first <= 1e-6);
  };

  // it is on by default
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  solve();
  REQUIRE(merged);
  REQUIRE(restarted);

  REQUIRE(h.setOptionValue("mip_merge_columns", false) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  solve();
  REQUIRE(!merged);
  REQUIRE(h.setOptionValue("mip_merge_columns", true) == HighsStatus::kOk);

  // a start solution, and one from the callback
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  HighsSolution start;
  start.col_value = given;
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  solve();
  REQUIRE(merged);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  give_solution = true;
  solve();
  REQUIRE(merged);
  give_solution = false;

  // the rule can be switched off, and Highs::presolve does not merge
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  merged = false;
  REQUIRE(h.presolve() == HighsStatus::kOk);
  REQUIRE(!merged);
  REQUIRE(h.setOptionValue("presolve_rule_off",
                           1 << kPresolveRuleMergeColumns) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  solve();
  REQUIRE(!merged);
  h.resetThreadScheduler(true);
}

TEST_CASE("merge-columns-unsound", "[highs_test_presolve]") {
  // Models with columns that look interchangeable and are not. Merging them
  // would change the optimum
  auto findsClasses = [](HighsLp lp) {
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.setMatrixDimensions();
    lp.a_matrix_.ensureColwise();
    return presolve::HighsColumnMerging(lp).findClasses(0, 1e-9);
  };
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3000, 3000};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {3000, 3000};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 1};
  REQUIRE(findsClasses(lp));
  // The sum of the columns can be 3000 and not be split. The optimum is 2999
  lp.a_matrix_.value_ = {1, 1.0000000009, 1.0000000009, 1};
  REQUIRE(!findsClasses(lp));

  // Columns 2 and 3 are interchangeable, but the sum of their coefficients
  // isn't a double. It is 2^61 - 1 in units of 1e-9, so it was zero for a
  // partition that rounds to nine decimals. Rows 1 and 2 then looked like row 0
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 2, 1e9, 1e9};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {8, 8, 1, 1};
  lp.integrality_.assign(4, HighsVarType::kContinuous);
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_.assign(3, 10);
  lp.a_matrix_.start_ = {0, 2, 6, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {1,           3, 1, 3,           2305843009,
                         0.213693951, 1, 3, 0.213693951, 2305843009};
  REQUIRE(!findsClasses(lp));

  // The columns are the edges of two triangles, and the rows say that each
  // vertex has one of its edges. The sum of all columns has to be 3, but there
  // is no point with integers
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.col_cost_.assign(6, 1);
  lp.col_lower_.assign(6, 0);
  lp.col_upper_.assign(6, 1);
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_.assign(6, 1);
  lp.row_upper_.assign(6, 1);
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3};
  lp.a_matrix_.value_.assign(12, 1);
  REQUIRE(!findsClasses(lp));
  // The edges of two squares can be chosen
  lp.num_col_ = 8;
  lp.num_row_ = 8;
  lp.col_cost_.assign(8, 1);
  lp.col_lower_.assign(8, 0);
  lp.col_upper_.assign(8, 1);
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_.assign(8, 1);
  lp.row_upper_.assign(8, 1);
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14, 16};
  lp.a_matrix_.index_ = {0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4};
  lp.a_matrix_.value_.assign(16, 1);
  REQUIRE(findsClasses(lp));
}

TEST_CASE("strengthen-row-with-large-side", "[highs_test_presolve]") {
  // The row is 0.72012 (9 - u) + 0.63 (11 - v) <= 10.62072 with u = 9 - x and
  // v = 11 - y, but x and the side are larger by 2e9 and 1440240000. So
  // 0.72012 u + 0.63 v >= 2.79036, and (u, v) = (3, 1) meets that exactly. The
  // side is stored with an error of 1e-7. Strengthening the row divided it by
  // 0.0299, rounded 1.000003 up to 2, and cut off this point
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.offset_ = 12000000109;
  lp.col_cost_ = {-6, -5};
  lp.col_lower_ = {2000000005, -3};
  lp.col_upper_ = {2000000009, 11};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1440240010.62072};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.72012, 0.63};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // The row is met only within the tolerances, so the values can be off by
    // them
    REQUIRE(std::round(h.getSolution().col_value[0]) == 2000000006);
    REQUIRE(std::round(h.getSolution().col_value[1]) == 10);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("row-duals-imply-each-other", "[highs_test_presolve]") {
  // Row 3 can be used as an equation to substitute column 0, since its dual is
  // not negative as long as that of row 1 is not positive. The dual of row 1 is
  // not positive as long as that of row 3 is not negative. Presolve took both
  // rows as equations on that ground, and found this LP infeasible
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 7;
  lp.col_cost_ = {20, 0, 0, -4, 0, 0, 0, 35};
  lp.col_lower_.assign(8, -kHighsInf);
  lp.col_lower_[1] = -5;
  lp.col_lower_[3] = 0;
  lp.col_upper_.assign(8, kHighsInf);
  lp.col_upper_[3] = 12;
  lp.row_lower_ = {0, -kHighsInf, 0, 44.625, 0, 0, -kHighsInf};
  lp.row_upper_ = {0, 62.625, 0, kHighsInf, 0, 0, 44.875};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 5, 6, 7, 8, 10, 12, 13};
  lp.a_matrix_.index_ = {2, 3, 6, 1, 6, 4, 4, 0, 1, 3, 2, 5, 2};
  lp.a_matrix_.value_ = {4, -1, 1, -1, -1, 1, -4, -1, -1, -6, -1, 1, 7};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(doubleEqual(h.getInfo().objective_function_value, -48));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("initial-sweep-side-error", "[highs_test_presolve]") {
  // Each LP has a solution, and removing its fixed columns takes a large value
  // from the side of a row. The small side that is left has the rounding error
  // of the large one. The initial sweep of LP presolve took it as exact, and
  // found the LP infeasible
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  auto checkPresolve = [&](const HighsLp& lp) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.presolve() == HighsStatus::kOk);
    REQUIRE(h.getModelPresolveStatus() == HighsPresolveStatus::kReducedToEmpty);
  };

  // 7.8 x + 5e-6 y = 474075084.60002,  y + z >= 5,  x = 60778857,  y <= 4
  // The first row gives y = 4, and y = 4.005 in double precision
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {60778857, 0, 0};
  lp.col_upper_ = {60778857, 4, 9};
  lp.row_lower_ = {474075084.60002, 5};
  lp.row_upper_ = {474075084.60002, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 1, 2};
  lp.a_matrix_.value_ = {7.8, 5e-6, 1, 1};
  checkPresolve(lp);

  // A row says that y <= 4
  lp.num_row_ = 3;
  lp.col_upper_[1] = 9;
  lp.row_lower_.push_back(-kHighsInf);
  lp.row_upper_.push_back(4);
  lp.a_matrix_.start_.push_back(5);
  lp.a_matrix_.index_.push_back(1);
  lp.a_matrix_.value_.push_back(1);
  checkPresolve(lp);

  // 7.8 x + 5.6 y = 26518913236,  x = 189413096,  y = 4471694837
  // In double precision the side that is left is 3.8e-6
  lp.num_row_ = 1;
  lp.col_lower_ = {189413096, 4471694837, 0};
  lp.col_upper_ = {189413096, 4471694837, 9};
  lp.row_lower_ = {26518913236};
  lp.row_upper_ = {26518913236};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {7.8, 5.6};
  checkPresolve(lp);
}

TEST_CASE("equations-beyond-largest-double", "[highs_test_presolve]") {
  // x_1 = 1,  x_k = -1e10 x_(k-1)  for k = 2, ..., 32
  // Presolve fixes one column after the other. The side of the last row is then
  // 1e310, so it becomes undefined. Presolve removed the row, but kept it among
  // the doubleton equations, and came back to it without end
  const HighsInt num_col = 32;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_col;
  lp.col_cost_.assign(num_col, 0);
  lp.col_lower_.assign(num_col, -kHighsInf);
  lp.col_upper_.assign(num_col, kHighsInf);
  lp.row_lower_.assign(num_col, 0);
  lp.row_lower_[0] = 1;
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.a_matrix_.start_ = {0, 1};
  for (HighsInt k = 1; k != num_col; ++k) {
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {k - 1, k});
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {1e10, 1});
    lp.a_matrix_.start_.push_back(2 * k + 1);
  }
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() != HighsStatus::kError);
  REQUIRE(h.getModelStatus() != HighsModelStatus::kOptimal);
}

TEST_CASE("row-activity-after-scaling", "[highs_test_presolve]") {
  // Presolve scales a row or a column, and the scaled coefficients are rounded.
  // The stored activity of the row then missed the sum of the rounded terms,
  // with a large bound by more than the feasibility tolerance
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0);
  auto check = [&](const HighsLp& lp, const double optimum) {
    for (const std::string presolve : {"off", "on"}) {
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
    }
  };

  // the row is scaled: min -8 x + 8 y + 2 z, 21 x - 72 y - 300000 z = -299979,
  // x and y binary, z in [0, 2e7]. The optimum is -6 at x = z = 1, y = 0. HiGHS
  // ended as infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-8, 8, 2};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 2e7};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-299979};
  lp.row_upper_ = {-299979};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {21, -72, -300000};
  check(lp, -6);

  // a column is scaled: min x_4 over six integer columns, one of them fixed.
  // The optimum is 56, and HiGHS ended with 57
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0, 0, 1, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf, 0, 0};
  lp.col_upper_ = {0, 100, 1, 1e6, 80, 3};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {-5862.05, 11800, -11733.09834};
  lp.row_upper_ = {-5862.05, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 8, 12};
  lp.a_matrix_.index_ = {0, 1, 3, 1, 2, 3, 4, 5, 1, 2, 3, 5};
  lp.a_matrix_.value_ = {366.1, -70.56, 43.45,   141,     -1,   -80,
                         2,     3,      -141.12, 0.00166, 86.9, -3};
  check(lp, 56);
  h.resetThreadScheduler(true);
}

TEST_CASE("coefficient-underflow", "[highs_test_presolve]") {
  // min -y,  x_0 = z_0 + z_1,  x_k = 1e14 x_(k-1)  for k = 1, ..., 24,
  // 6 y + 6 z_0 - x_24 <= -16,  y + 2 z_0 <= 0.25,  y in [0, 1]
  // Substituting one x after the other leads to a coefficient of 1e-336 for
  // x_24, which is zero as a double. Presolve counted it among the nonzeros of
  // its row and column, but did not store it, and HiGHS aborted. The optimum is
  // -0.25, with x_24 = 17.5 and z of 2e-335. If y is integer, it is 0
  const HighsInt num_x = 25;
  const HighsInt num_col = 3 + num_x;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_x + 2;
  lp.col_cost_.assign(num_col, 0);
  lp.col_cost_[0] = -1;
  lp.col_lower_.assign(num_col, -kHighsInf);
  lp.col_upper_.assign(num_col, kHighsInf);
  for (HighsInt col = 0; col != 3; ++col) {
    lp.col_lower_[col] = 0;
    lp.col_upper_[col] = col == 1 ? 10 : 1;
  }
  lp.row_lower_.assign(lp.num_row_, 0);
  lp.row_upper_.assign(lp.num_row_, 0);
  lp.row_lower_[num_x] = lp.row_lower_[num_x + 1] = -kHighsInf;
  lp.row_upper_[num_x] = -16;
  lp.row_upper_[num_x + 1] = 0.25;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {1, 2, 3};
  lp.a_matrix_.value_ = {-1, -1, 1};
  auto addRow = [&](const std::vector<HighsInt>& index,
                    const std::vector<double>& value) {
    HighsSparseMatrix& a = lp.a_matrix_;
    a.index_.insert(a.index_.end(), index.begin(), index.end());
    a.value_.insert(a.value_.end(), value.begin(), value.end());
    a.start_.push_back(a.index_.size());
  };
  for (HighsInt k = 1; k != num_x; ++k) addRow({2 + k, 3 + k}, {-1e14, 1});
  addRow({0, 1, 2 + num_x}, {6, 6, -1});
  addRow({0, 1}, {1, 2});
  for (const bool mip : {false, true}) {
    if (mip) {
      lp.integrality_.assign(num_col, HighsVarType::kContinuous);
      lp.integrality_[0] = HighsVarType::kInteger;
    }
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        (mip ? 0 : -0.25)) < 1e-6);
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("optimal-objective-undefined", "[highs_test_presolve]") {
  // min x_31,  x_1 = 1,  x_k = 1e10 x_(k-1)  for k = 2, ..., 30,
  // x_31 = 1e13 x_30
  // The objective is 1e303. Without fused multiply-add a product of that size
  // is undefined in extended precision, and HiGHS ended as optimal with an
  // undefined objective
  const HighsInt num_col = 31;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_col;
  lp.col_cost_.assign(num_col, 0);
  lp.col_cost_.back() = 1;
  lp.col_lower_.assign(num_col, -kHighsInf);
  lp.col_upper_.assign(num_col, kHighsInf);
  lp.row_lower_.assign(num_col, 0);
  lp.row_lower_[0] = 1;
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.a_matrix_.start_ = {0, 1};
  for (HighsInt k = 1; k != num_col; ++k) {
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {k - 1, k});
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(),
                               {k + 1 == num_col ? -1e13 : -1e10, 1});
    lp.a_matrix_.start_.push_back(2 * k + 1);
  }
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  if (h.getModelStatus() == HighsModelStatus::kOptimal)
    REQUIRE(std::isfinite(h.getInfo().objective_function_value));
}

TEST_CASE("column-stuffing-side-error", "[highs_test_presolve]") {
  // min -x + 9 w, 2.5e-9 x + w - 3.01 k <= -171569999.9999999975,
  // x and w binary, k integer in [0, 57000000]
  // At k = 57000000 the row leaves room for x = 1, w = 0 exactly. But the side
  // is rounded by more than the coefficient of x, so stuffing fixed x at 0
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 9, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 1, 57000000};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-171569999.9999999975};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {2.5e-9, 1, -3.01};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  for (const std::string presolve : {"off", "on"}) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 1) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-small-cost-of-unbounded-column", "[highs_test_presolve]") {
  // min -6 x, x - 2e-9 y - 3 z = 7, x and y >= 0, z binary
  // The objective is -42 - 18 z - 1.2e-8 y, so the model is unbounded. Presolve
  // substitutes x. It then took the cost of y as zero, and HiGHS ended as
  // optimal with -60
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-6, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {7};
  lp.row_upper_ = {7};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1, -2e-9, -3};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  const HighsModelStatus status = h.getModelStatus();
  REQUIRE((status == HighsModelStatus::kUnbounded ||
           status == HighsModelStatus::kUnboundedOrInfeasible));
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-dropped-term-in-small-cost", "[highs_test_presolve]") {
  // min 0.5 a + 3 b - 1.50000000000105 c + 10 d + z,
  // b - z <= 34.99, b - 2.1e-13 c + 2 d >= 66.25, a - 3 c = 165.59, z in 1..3
  // The multipliers 2, 5 and 0.5 show that no direction improves the objective.
  // The first solve drops 2.1e-13, and then c has a cost of -1.05e-12 after the
  // substitutions, which is no ray of the model
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0.5, 3, -1.50000000000105, 10, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, 1};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 3};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-34.99, 66.25, 165.59};
  lp.row_upper_ = {kHighsInf, kHighsInf, 165.59};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 7};
  lp.a_matrix_.index_ = {1, 4, 1, 2, 3, 0, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, -2.1e-13, 2, 1, -3};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  // 2 * -34.99 + 5 * 66.25 + 0.5 * 165.59 + 3 * 1
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 347.065) < 1e-4);
  h.resetThreadScheduler(true);
}

TEST_CASE("cliques-hold-within-tolerance", "[highs_test_presolve]") {
  // Presolve removes a row if no point misses it by more than the tolerance,
  // but the cliques and substitutions that follow from it stay. So they must
  // hold for each point within the tolerance, or they force a column away from
  // the optimum when a dual reduction moves another one
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  auto check = [&](const HighsLp& lp, const double optimum) {
    for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      // a point within the tolerance can be better than the optimum
      REQUIRE(h.getInfo().objective_function_value < optimum + 1e-6);
      REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
    }
  };

  // min 6x - 6y + z,  x >= u,  -0.18y - 0.03z + 1e-6u = 1.260001,
  // x and y binary, z in {-48..-42}, u in [0, 1]
  // With u = 0, y = 1 misses the equation by 1e-6. A rounding error made that
  // more than the tolerance and a clique. Then 1e-6x = 1e-6 was left of the
  // equation and removed, and the clique moved y to 0, which gave -42
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {6, -6, 1, 0};
  lp.col_lower_ = {0, 0, -48, 0};
  lp.col_upper_ = {1, 1, -42, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {0, 1.260001};
  lp.row_upper_ = {kHighsInf, 1.260001};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 3, 1, 2, 3};
  lp.a_matrix_.value_ = {1, -1, -0.18, -0.03, 1e-6};
  check(lp, -48);

  // min -5a + 8y - 6z - 7b - 3c,  5a - 4b - 7c >= -5
  // -3e-7a - 2e-6y + z - 61.0039603b = -0.0019803
  // a, b, c binary, y in [-990, 990], z in [0, 61]
  // With a = b = 0, the equation needs y = 990.15, but y = 990 misses it by
  // only 3e-7. Presolve took a + b = 1 from that, and -3e-7a - 3e-7b = -3e-7
  // was left of the equation and removed. That gave 7912
  lp.num_col_ = 5;
  lp.col_cost_ = {-5, 8, -6, -7, -3};
  lp.col_lower_ = {0, -990, 0, 0, 0};
  lp.col_upper_ = {1, 990, 61, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-5, -0.0019803};
  lp.row_upper_ = {kHighsInf, -0.0019803};
  lp.a_matrix_.start_ = {0, 3, 7};
  lp.a_matrix_.index_ = {0, 3, 4, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {5, -4, -7, -3e-7, -2e-6, 1, -61.0039603};
  check(lp, -8293);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-implied-integer-that-misses", "[highs_test_presolve]") {
  // A continuous column y is the sum of integer columns and a number that
  // misses an integer by less than 1e-12. Presolve takes y as an integer. A
  // second equation gives zy or z0 the miss times a large factor, and that is
  // its value. Any dual bound above the optimum is wrong
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto dualBound = [&](const std::string& text) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    const double bound = h.getInfo().mip_dual_bound;
    h.resetThreadScheduler(true);
    return bound;
  };
  // The factor is a coefficient of y in another row. The optimum is -0.1, and
  // presolve ended at -0.086
  REQUIRE(dualBound("NAME a\nROWS\n N obj\n E r2\n E r3\nCOLUMNS\n"
                    " M 'MARKER' 'INTORG'\n x r3 302043\n u0 r2 -1\n u1 r2 -1\n"
                    " M 'MARKER' 'INTEND'\n y r2 1\n y r3 600000\n zy obj -1\n"
                    " zy r3 0.0000018\nRHS\n RHS r2 6.9999999999997\n"
                    " RHS r3 308043000\nBOUNDS\n UP BND u0 6\n UP BND u1 7\n"
                    " LO BND x 991\n UP BND x 1000\n LO BND y 9\n UP BND y 11\n"
                    " UP BND zy 98\nENDATA\n") < -0.0999);
  // The factor is the cost that y has after it replaces z0. The optimum is
  // -1.2, and presolve ended at 0
  REQUIRE(dualBound("NAME w\nROWS\n N obj\n E d0\n E r0\nCOLUMNS\n z0 obj -6\n"
                    " z0 r0 -0.000003\n M 'MARKER' 'INTORG'\n u00 obj 0\n"
                    " u00 d0 -1\n M 'MARKER' 'INTEND'\n y0 obj 0\n y0 d0 1\n"
                    " y0 r0 -999956\n M 'MARKER' 'INTORG'\n u01 obj 0\n"
                    " u01 d0 1\n M 'MARKER' 'INTEND'\nRHS\n"
                    " RHS d0 -2.0000000000006\n RHS r0 0\nBOUNDS\n"
                    " LO BND z0 0\n UP BND z0 1\n LO BND u00 0\n UP BND u00 2\n"
                    " LO BND y0 -3\n UP BND y0 2\n LO BND u01 0\n"
                    " UP BND u01 2\nENDATA\n") < -1.19);
  // y doesn't miss an integer here. The term of v leaves r2, and the small side
  // that is left has the rounding error of the large one. That is no miss, and
  // room for it lost the optimum of -332.5 to a point at -490
  REQUIRE(dualBound("NAME a\nROWS\n N obj\n E r2\n E r3\nCOLUMNS\n"
                    " M 'MARKER' 'INTORG'\n u0 r2 -0.1\n u1 r2 -0.1\n"
                    " u1 obj 1\n v r2 83.78\n M 'MARKER' 'INTEND'\n y r2 0.1\n"
                    " y r3 10000\n zy obj -5\n zy r3 0.0001\nRHS\n"
                    " RHS r2 47922.36\n RHS r3 110000.00665\nBOUNDS\n"
                    " FX BND v 572\n UP BND u0 11\n UP BND u1 4\n UP BND y 13\n"
                    " UP BND zy 98\nENDATA\n") > -332.501);
  // The miss of y is less than the rounding error of the other side of its row,
  // but the cost turns it into 0.009. The optimum is 9.991, and presolve ended
  // at 10
  REQUIRE(dualBound("NAME a\nROWS\n N obj\n L r2\n G r4\nCOLUMNS\n"
                    " M 'MARKER' 'INTORG'\n u0 r2 -1\n u0 obj 1\n u0 r4 1\n"
                    " u1 r2 -1\n u1 obj 1\n u1 r4 1\n M 'MARKER' 'INTEND'\n"
                    " y r2 1\n y obj -10000000000\nRHS\n"
                    " RHS r2 -9.9999999999991\n RHS r4 2\nRANGES\n"
                    " RNG r2 99990.0000000000009\nBOUNDS\n UP BND u0 9\n"
                    " UP BND u1 1\n LO BND y -5\n UP BND y 9\nENDATA\n") <
          9.9915);
}

TEST_CASE("mip-coefficient-that-lost-digits", "[highs_test_presolve]") {
  // Presolve replaces x by a multiple of y. The product of two coefficients is
  // rounded, and the coefficient that y keeps misses its right value by a part
  // that the integer y multiplies. Each model has a point that meets every row
  // exactly, and presolve called it infeasible. Returns the optimum, or else
  // infinity
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto optimum = [&](const std::string& text) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    const double value = h.getModelStatus() == HighsModelStatus::kOptimal
                             ? h.getInfo().objective_function_value
                             : kHighsInf;
    h.resetThreadScheduler(true);
    return value;
  };
  // 2^24 - 2^-32 is stored as 2^24, which has so few digits that it counted as
  // exact. y = 1000 and x = 4095999.9847412109375
  REQUIRE(
      std::fabs(optimum("NAME a\nROWS\n N obj\n E r1\n E r2\nCOLUMNS\n x r1 1\n"
                        " x r2 4096.0000152587890625\n M 'MARKER' 'INTORG'\n"
                        " y obj 1\n y r1 -4095.9999847412109375\n"
                        " y r2 -16777215.9999847412109375\n"
                        " M 'MARKER' 'INTEND'\nRHS\n"
                        " RHS r2 0.01525855623185634613037109375\nBOUNDS\n"
                        " UP BND x 8191999.969482421875\n UP BND y 2000\n"
                        "ENDATA\n") -
                1000) < 1e-6);
  // Here y keeps nothing: its coefficient of about -2^-32 is stored as zero.
  // The error bound shows that it can be one, but the row didn't get it. y =
  // 1000000
  REQUIRE(
      optimum(
          "NAME a\nROWS\n N obj\n E r1\n E r2\nCOLUMNS\n x r1 1\n"
          " x r2 4096.000015266239643096923828125\n M 'MARKER' 'INTORG'\n"
          " y obj 1\n y r1 -4095.999984733760356903076171875\n y r2 -16777216\n"
          " M 'MARKER' 'INTEND'\nRHS\n RHS r2 "
          "-0.000233058072840464092223555780947208404541015625\nBOUNDS\n"
          " UP BND x 8191999969.46752071380615234375\n UP BND y 2000000\n"
          "ENDATA\n") <= 1000000);
  // The coefficient 2^24 of y, which is rounded, gets another 2^24, which is
  // exact, and the sum counted as exact. So the equation 2^25 y - 2^25 w = side
  // of integer columns had no solution. y = w = 1000000 is one
  REQUIRE(optimum(
      "NAME a\nROWS\n N obj\n E r1\n E r2\n E r3\nCOLUMNS\n x r1 1\n"
      " x r2 4096.0000152587890625\n M 'MARKER' 'INTORG'\n y obj 1\n"
      " y r1 -4095.9999847412109375\n y r2 16777216\n y r3 1\n"
      " w r2 -33554432\n w r3 -1\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r2 -0.00023283064365386962890625\nBOUNDS\n"
      " UP BND x 8192000000\n UP BND y 2000000\n UP BND w 2000000\n"
      "ENDATA\n") <
          kHighsInf);
  // Here the product keeps many digits, and the sum with the coefficient of y
  // is an integer without a rounding error of its own. y = w = 100000
  REQUIRE(optimum(
      "NAME a\nROWS\n N obj\n E r1\n E r2\n E r3\nCOLUMNS\n x r1 1\n"
      " x r2 4096.00181293487548828125\n M 'MARKER' 'INTORG'\n y obj 1\n"
      " y r1 -4096.01142787933349609375\n"
      " y r2 0.7656042836606502532958984375\n y r3 1\n w r2 -16777271\n"
      " w r3 -1\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r2 0.00016616468201391398906707763671875\nBOUNDS\n"
      " UP BND x 819202285.57586669921875\n UP BND y 200000\n"
      " UP BND w 200000\nENDATA\n") <
          kHighsInf);
}

TEST_CASE("mip-decimal-coefficient-that-cancels", "[highs_test_presolve]") {
  // max y + z,  x = 1e7 y,  0.3 x - 3000000 y + z = 3 with integer y and z. The
  // coefficient that y keeps is zero. But 0.3 is a decimal, and 1e7 times its
  // double is not 3000000. Presolve kept the difference as an exact coefficient,
  // and then y = 0 was optimal. y = 100000 and z = 3
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "NAME a\nROWS\n N obj\n E r1\n E r2\n L r3\nCOLUMNS\n x r1 1\n"
          " x r2 0.3\n M 'MARKER' 'INTORG'\n y obj -1\n y r1 -10000000\n"
          " y r2 -3000000\n y r3 1\n z obj -1\n z r2 1\n z r3 7\n"
          " M 'MARKER' 'INTEND'\nRHS\n RHS r2 3\n RHS r3 100030\nBOUNDS\n"
          " UP BND x 1000000000000\n UP BND y 100000\n UP BND z 9\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // The proof can take long, but the solution doesn't
  h.setOptionValue("mip_max_nodes", 10);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 100003) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-infeasible-by-a-rounded-coefficient", "[highs_test_presolve]") {
  // Presolve replaces x by -182.05 y and leaves 61301213 y - 61301192 w =
  // 18165.0000028. The coefficient of y is rounded, and y = 865 multiplies that
  // to the 2.8e-6 of the side. So no integers meet the row, and the MIP was
  // infeasible. y = w = 865 meets the rows of the model
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "NAME a\nROWS\n N obj\n E r1\n E r2\nCOLUMNS\n x r1 4\n"
          " x r2 8.9557\n M 'MARKER' 'INTORG'\n w r2 -61301192\n"
          " y r1 728.2\n y r2 61302843.3851850032806396484375\n"
          " M 'MARKER' 'INTEND'\nRHS\n"
          " RHS r2 18165.0000028377532958984375\nBOUNDS\n"
          " LO BND x -314946.5\n UP BND x 1\n UP BND w 940343\n PL BND y\n"
          "ENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-infeasible-by-rounding", "[highs_test_presolve]") {
  // Presolve replaces x0 and rounds the coefficient that it computes for y0,
  // and then finds by itself that no integers meet the row. y0 = w = 65536, z =
  // 3
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          "NAME m\nROWS\n N obj\n E d0\n G r0\nCOLUMNS\n"
          " M 'MARKER' 'INTORG'\n y0 obj 1\n y0 d0 -21628.665191650390625\n"
          " M 'MARKER' 'INTEND'\n x0 d0 1\n x0 r0 -3147.572418212890625\n"
          " M 'MARKER' 'INTORG'\n w r0 68077797\n M 'MARKER' 'INTEND'\n"
          " M 'MARKER' 'INTORG'\n z obj -1\n z r0 0.000003814697265625\n"
          " M 'MARKER' 'INTEND'\nRHS\n RHS r0 458752.00043487548828125\n"
          "BOUNDS\n LO BND y0 65536\n UP BND y0 65538\n LO BND x0 0\n"
          " UP BND x0 1099511627776\n LO BND w 65536\n UP BND w 65536\n"
          " LO BND z 0\n UP BND z 3\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 65533) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-side-rounded-to-the-wrong-integer", "[highs_test_presolve]") {
  // Presolve computes three coefficients that are no doubles, and stores
  // integers. Together the roundings move the row by 0.0186 at y = 1048576.
  // The row is one of multiples of 1 / 32, so its side seemed to belong to the
  // next multiple. That cut off y0 = y1 = y2 = w = 1048576, z = 0
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "NAME m\nROWS\n N obj\n E r\n E d0\n E d2\n E d1\nCOLUMNS\n"
          " M 'MARKER' 'INTORG'\n w r -216897259\n M 'MARKER' 'INTEND'\n"
          " x0 r 13988.736968994140625\n x0 d0 1\n M 'MARKER' 'INTORG'\n"
          " y1 obj 1\n y1 d1 -4866.950897216796875\n M 'MARKER' 'INTEND'\n"
          " M 'MARKER' 'INTORG'\n z obj -1\n z r 0.09375\n"
          " M 'MARKER' 'INTEND'\n x2 r 6254.279693603515625\n x2 d2 1\n"
          " x1 r 14221.032318115234375\n x1 d1 1\n M 'MARKER' 'INTORG'\n"
          " y0 obj -1\n y0 d0 -5083.569671630859375\n"
          " y2 obj -1\n y2 d2 -12243.055755615234375\n"
          " M 'MARKER' 'INTEND'\nRHS\n RHS r 22020096.0185546875\nBOUNDS\n"
          " LO BND w 1048567\n UP BND w 1048585\n UP BND x0 1099511627776\n"
          " LO BND y1 1048572\n UP BND y1 1048580\n UP BND z 1\n"
          " UP BND x2 1099511627776\n UP BND x1 1099511627776\n"
          " LO BND y0 1048572\n UP BND y0 1048580\n"
          " LO BND y2 1048572\n UP BND y2 1048580\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solution-that-no-real-point-has", "[highs_test_presolve]") {
  // Without presolve too, a solution counts only if a real point with its
  // integers meets the rows within the tolerance
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto optimum = [&](const std::string& text, const std::string& presolve) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = h.getInfo().objective_function_value;
    h.resetThreadScheduler(true);
    return objective;
  };
  // An integer that is off by 2e-8 moves the first two rows by more than one
  // unit, and the objective seemed to be -261
  const std::string fraction =
      "NAME m\nROWS\n N obj\n L r0\n E r1\n E d0\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n w obj 1\n w r0 73411482\n w r1 -73411483\n"
      " M 'MARKER' 'INTEND'\n M 'MARKER' 'INTORG'\n z obj -2\n z r0 1\n"
      " z r1 6\n M 'MARKER' 'INTEND'\n x0 r0 -3527.376800537109375\n"
      " x0 r1 3527.376800537109375\n x0 d0 1\n M 'MARKER' 'INTORG'\n"
      " y0 obj -2\n y0 d0 -20811.91949462890625\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 -146822963.500001430511474609375\n"
      " RHS r1 146822710.000001430511474609375\nBOUNDS\n LO BND w 253\n"
      " UP BND w 257\n LO BND z 0\n UP BND z 2\n LO BND x0 0\n"
      " UP BND x0 1099511627776\n LO BND y0 256\n UP BND y0 259\nENDATA\n";
  // The first row has terms of 7e13. A double can't tell its miss from zero,
  // and the objective seemed to be -1049051
  const std::string large =
      "NAME m\nROWS\n N obj\n L r0\n E d0\nCOLUMNS\n M 'MARKER' 'INTORG'\n"
      " z obj -2\n z r0 0.0009765625\n M 'MARKER' 'INTEND'\n"
      " x0 r0 7146.751434326171875\n x0 d0 1\n M 'MARKER' 'INTORG'\n"
      " y0 obj -2\n y0 d0 -9590.622344970703125\n M 'MARKER' 'INTEND'\n"
      " M 'MARKER' 'INTORG'\n w obj 1\n w r0 -68541795\n"
      " M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 136035011.0131836235523223876953125\nBOUNDS\n LO BND z 0\n"
      " UP BND z 235\n LO BND x0 0\n UP BND x0 1099511627776\n"
      " LO BND y0 1048576\n UP BND y0 1048579\n LO BND w 1048574\n"
      " UP BND w 1048579\nENDATA\n";
  // The reader rounds the side of r0 by 1.6e-3. A point at 2441946.4432 meets
  // the doubles within 9.5e-7, but misses the numbers of the file by 1.18e-6
  const std::string rounded =
      "NAME m\nROWS\n N obj\n E r0\n E d0\n E d1\n E d2\nCOLUMNS\n x2 r0 4\n"
      " x2 d2 4\n M 'MARKER' 'INTORG'\n w0 obj 3\n"
      " w0 r0 35298371.79999999701976776123046875\n w0 d1 49\n"
      " M 'MARKER' 'INTEND'\n x1 obj 1\n x1 r0 -6738.8\n x1 d1 1\n x0 obj 1\n"
      " x0 r0 -8.6425\n x0 d0 1\n M 'MARKER' 'INTORG'\n w1 obj 1\n"
      " w1 r0 38.018000000000000682121026329696178436279296875\n"
      " M 'MARKER' 'INTEND'\n M 'MARKER' 'INTORG'\n y obj 1\n"
      " y r0 65830042.0631382465362548828125\n y d0 -3.8889\n y d1 -0.4219\n"
      " y d2 -10.6464\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 31796414788673.416326911322565005320939235389232635498046875\n"
      " RHS d2 4\nBOUNDS\n LO BND x2 0\n UP BND x2 2571257.6496\n LO BND w0 0\n"
      " UP BND w0 100001\n LO BND x1 0\n UP BND x1 407482.0264\n LO BND x0 0\n"
      " UP BND x0 3756896.1784\n LO BND w1 0\n UP BND w1 362801\n LO BND y 0\n"
      " UP BND y 583028\nENDATA\n";
  for (const std::string& presolve : {kHighsChooseString, kHighsOffString}) {
    REQUIRE(std::fabs(optimum(fraction, presolve) + 258) < 1e-3);
    REQUIRE(std::fabs(optimum(large, presolve) + 1049050) < 1e-3);
    REQUIRE(std::fabs(optimum(rounded, presolve) - 2538464.858) < 1e-2);
  }
}

TEST_CASE("mip-solution-within-the-reading-errors", "[highs_test_presolve]") {
  // A solution that meets the decimals of the model can miss the doubles by
  // more than the tolerance. HiGHS must not doubt it
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto solve = [&](const std::string& text, const double optimum) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-3);
    h.resetThreadScheduler(true);
  };
  // The side of 7.7e12 is no double, and is off by 1.1e-5.
  solve(
      "NAME m\nROWS\n N obj\n E d0\n E r0\n E d1\n L k\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n w0 obj 3\n w0 r0 -21850402\n"
      " w0 d1 4.00000286102294921875\n w0 k 1\n M 'MARKER' 'INTEND'\n"
      " x0 d0 4\n x0 r0 -2.000011444091796875\n M 'MARKER' 'INTORG'\n"
      " y d0 -32.046875\n y r0 113582254.02352918684482574462890625\n"
      " y d1 -15.99969482421875\n y k 1\n M 'MARKER' 'INTEND'\n"
      " M 'MARKER' 'INTORG'\n w1 obj 3\n w1 r0 12872126\n w1 k 1\n"
      " M 'MARKER' 'INTEND'\n x1 obj -1\n x1 d1 1\nRHS\n RHS d0 4\n"
      " RHS r0 7747795316403.999988555908203125\n RHS k 600951\nBOUNDS\n"
      " LO BND w0 0\n UP BND w0 100014\n LO BND x0 0\n"
      " UP BND x0 2037.9765625\n LO BND y 0\n UP BND y 100127\n LO BND w1 0\n"
      " UP BND w1 600858\n LO BND x1 0\n UP BND x1 3952.922405242919921875\n"
      "ENDATA\n",
      1800490.0388);
  // The first LP for a move of x0 ends without a point, and the second one must
  // not take over the iteration limit that this leaves
  solve(
      "NAME m\nROWS\n N obj\n E r0\n E d0\n E l\n E r1\nCOLUMNS\n"
      " M 'MARKER' 'INTORG'\n y obj 3\n y r0 25203386.5\n y d0 45\n y l 1\n"
      " y r1 115862152\n M 'MARKER' 'INTEND'\n x0 r0 -8536.3\n x0 d0 -1\n"
      " x0 r1 80\n M 'MARKER' 'INTORG'\n w0 obj 1\n w0 r0 -7542935\n"
      " w0 l -1\n w0 r1 -57425940\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 6260281134579.7\n RHS d0 -1\n RHS r1 21176367156024\nBOUNDS\n"
      " LO BND y 0\n UP BND y 362362\n LO BND x0 0\n UP BND x0 32612583\n"
      " LO BND w0 0\n UP BND w0 362367\nENDATA\n",
      1449448);
  // The point that meets the numbers of the file has x0 at -1.4e-7, and its
  // bound is 0
  solve(
      "NAME m\nROWS\n N obj\n L k\n G r2\n E l\n E d1\n L r1\n E d0\n E r0\n"
      "COLUMNS\n M 'MARKER' 'INTORG'\n y obj 1\n y k 1\n"
      " y r2 64119981.853299997746944427490234375\n y l 1\n y d1 48\n"
      " y r1 14601701.97476099990308284759521484375\n y d0 -3.8071\n"
      " y r0 3674906.534412099979817867279052734375\n M 'MARKER' 'INTEND'\n"
      " x0 r2 77\n x0 r1 406.09\n x0 d0 1\n x0 r0 22.449\n x1 r2 -49\n"
      " x1 d1 -1\n M 'MARKER' 'INTORG'\n w0 obj 3\n w0 k 1\n w0 r2 -64117923\n"
      " w0 l -1\n w0 r1 47117647\n w0 r0 -3674992\n M 'MARKER' 'INTEND'\nRHS\n"
      " RHS k 939152\n RHS r2 -40032281696742.00035462644100189208984375\n"
      " RHS l -624354\n RHS r1 39132836806247.9999847454340457916259765625\n"
      " RHS r0 -2294495955168.00000317662732601165771484375\nBOUNDS\n"
      " LO BND y 0\n UP BND y 157448\n LO BND x0 0\n UP BND x0 1198460.8516\n"
      " LO BND x1 0\n UP BND x1 15110209\n LO BND w0 0\n UP BND w0 881757\n"
      "ENDATA\n",
      1873062);
}

TEST_CASE("sub-mip-cancelled-coefficient-of-free-column",
          "[highs_test_presolve]") {
  // Fourier-Motzkin on f0 leaves a rounding error of f1, which has no bounds. A
  // sub-MIP can drop that, since the MIP checks its solutions. When it didn't,
  // no solution was found within 5,000 nodes
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
      "NAME m\nROWS\n N obj\n L r0\n G r1\n L r2\n G r3\nCOLUMNS\n f0 obj 0\n"
      " f0 r0 5.413682438\n f0 r1 -3.663040727\n f0 r2 0.2990204951\n"
      " f0 r3 0.7304388062\n MK 'MARKER' 'INTORG'\n f1 obj 0\n"
      " f1 r0 -16.241047314006\n f1 r1 10.989122180997\n"
      " f1 r2 -0.89706148530006\n f1 r3 -2.1913164185994\n"
      " MK 'MARKER' 'INTEND'\n MK 'MARKER' 'INTORG'\n b0 obj -1\n b0 r0 1\n"
      " b0 r3 0.96\n MK 'MARKER' 'INTEND'\n MK 'MARKER' 'INTORG'\n b1 obj -1\n"
      " b1 r0 2\n b1 r1 1\n b1 r2 0.96\n b1 r3 2\n MK 'MARKER' 'INTEND'\nRHS\n"
      " RHS r0 23.869475094168\n RHS r1 5.049855601084\n"
      " RHS r2 10.87347842166168\n RHS r3 21.9358595405832\nBOUNDS\n"
      " FR BND f0\n FR BND f1\n LO BND b0 0\n UP BND b0 1\n LO BND b1 0\n"
      " UP BND b1 10\nENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 11) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-infeasible-with-exact-numbers", "[highs_test_presolve]") {
  // Each number of these models is a double, so a miss is no reading error
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  auto solve = [&](const std::string& text, const HighsSolution& start) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%s", text.c_str());
    fclose(file);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    std::remove(filename.c_str());
    if (!start.col_value.empty())
      REQUIRE(h.setSolution(start) == HighsStatus::kOk);
    h.run();
    const HighsModelStatus status = h.getModelStatus();
    h.resetThreadScheduler(true);
    return status;
  };
  // The best of the integers misses the row by 9.8e-4
  REQUIRE(solve("NAME m\nROWS\n N obj\n E r0\nCOLUMNS\n M 'MARKER' 'INTORG'\n"
                " x0 obj 2\n x0 r0 -31694.9970703125\n x1 obj -1\n x1 r0 "
                "1290489.125\n"
                " x2 obj -2\n x2 r0 7749021.09375\n M 'MARKER' 'INTEND'\nRHS\n"
                " RHS r0 9475858965467.419921875\nBOUNDS\n LO BND x0 87150\n"
                " UP BND x0 87153\n LO BND x1 1048576\n UP BND x1 1048577\n"
                " LO BND x2 1048576\n UP BND x2 1048579\nENDATA\n",
                HighsSolution()) == HighsModelStatus::kInfeasible);
  // The start solution misses the row r0 by 1.8e-4. Its value of 4.5e12 as a
  // double doesn't tell that, and it must not overrule presolve
  HighsSolution start;
  start.col_value = {65537, 1390451822.287323, 65536, 1, 0, 0};
  REQUIRE(
      solve(
          "NAME m\nROWS\n N obj\n E d0\n E r0\n G r1\n L b1\n E b2\nCOLUMNS\n"
          " M 'MARKER' 'INTORG'\n y0 obj -2\n y0 d0 -21216.287322998046875\n"
          " y0 b1 1\n M 'MARKER' 'INTEND'\n x0 d0 1\n"
          " x0 r0 3220.178863525390625\n x0 r1 3220.178863525390625\n"
          " M 'MARKER' 'INTORG'\n w obj -1\n w r0 7\n w r1 -68320240\n"
          " M 'MARKER' 'INTEND'\n M 'MARKER' 'INTORG'\n z obj -1\n z r0 1\n"
          " M 'MARKER' 'INTEND'\n v b1 3\n v b2 1\n t b2 -0.125\nRHS\n"
          " RHS r0 4477504027633\n RHS r1 68320240.00018310546875\n"
          " RHS b1 65538\nBOUNDS\n LO BND y0 65536\n PL BND y0\n LO BND x0 0\n"
          " UP BND x0 1099511627776\n LO BND w 65534\n UP BND w 65536\n"
          " LO BND z 0\n UP BND z 1\n FR BND v\n LO BND t 0\n UP BND t 8\n"
          "ENDATA\n",
          start) != HighsModelStatus::kOptimal);
}

TEST_CASE("mip-inequality-side-rounded-past-a-point", "[highs_test_presolve]") {
  // Substituting x0, x1 and x2 gives an inequality with coefficients that are
  // no doubles, and that are stored as integers. Nothing in the row shows their
  // roundings, so the sides were rounded to the next integers. That left no
  // feasible point, and the optimum is 786430
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file, "%s",
          "NAME m\nROWS\n N obj\n E d0\n E d2\n L r0\n G r1\n E d1\n"
          "COLUMNS\n M 'MARKER' 'INTORG'\n z obj -2\n z r0 4\n"
          " M 'MARKER' 'INTEND'\n x2 d2 1\n"
          " x2 r0 -13849.038421630859375\n M 'MARKER' 'INTORG'\n"
          " w r0 -122587807\n w r1 -43087548\n M 'MARKER' 'INTEND'\n"
          " M 'MARKER' 'INTORG'\n y1 obj 2\n"
          " y1 d1 -17291.659210205078125\n M 'MARKER' 'INTEND'\n"
          " x1 r0 2491.8110504150390625\n x1 r1 2491.8110504150390625\n"
          " x1 d1 1\n M 'MARKER' 'INTORG'\n y0 obj 2\n"
          " y0 d0 -15620.64166259765625\n M 'MARKER' 'INTEND'\n"
          " M 'MARKER' 'INTORG'\n y2 obj -1\n"
          " y2 d2 -5856.05877685546875\n M 'MARKER' 'INTEND'\n x0 d0 1\n"
          " x0 r0 5089.436126708984375\nRHS\n RHS r0 -21260199692192\n"
          " RHS r1 129131571.0001220703125\nBOUNDS\n LO BND z 0\n"
          " UP BND z 5\n LO BND x2 0\n UP BND x2 1099511627776\n"
          " LO BND w 262143\n UP BND w 262146\n LO BND y1 262144\n"
          " UP BND y1 262146\n LO BND x1 0\n UP BND x1 1099511627776\n"
          " LO BND y0 262144\n UP BND y0 262147\n LO BND y2 262144\n"
          " UP BND y2 262148\n LO BND x0 0\n UP BND x0 1099511627776\n"
          "ENDATA\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  h.setOptionValue("mip_rel_gap", 0.0);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 786430) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("cancelled-coefficient-of-free-column", "[highs_test_presolve]") {
  // The coefficients of f_1 are a multiple of those of f_0 up to their last
  // digits. Combining two rows cancels f_1 down to these digits. Presolve
  // dropped what was left as a rounding error, but f_1 has no bound, so the
  // term can have any size, and the row said something that the model doesn't
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  h.setOptionValue("mip_max_nodes", 1);
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // f = (834940300918, 278313433640) is feasible, and sparsify made the model
  // infeasible
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {-1262101.243622, 66.891485189508, 1168520.01643964,
                   402.398532046};
  lp.row_upper_ = {kHighsInf, kHighsInf, 1168520.01643964, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {631050.121811,  -1893150.365433, -33.4924896098,
                         100.4774688293997, -584120.851503, 1752362.554509001,
                         -201.699266023, 605.097798069};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);

  // f = (-88830403, 29610135) and b = 0 is optimal. The two equations were
  // taken as parallel, and b became 0.0093
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-kHighsInf, 1271809.5717125595, 177.44031385731215};
  lp.row_upper_ = {5.1022154463891215, 1271809.5717125595, 177.44031385731215};
  lp.a_matrix_.start_ = {0, 3, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1};
  lp.a_matrix_.value_ = {2.55110770987,  7.65332312961,      -3,
                         635904.7902978, 1907714.3708933997, -3,
                         88.7201555962,  266.16046678860009};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE((h.getModelStatus() != HighsModelStatus::kOptimal ||
           h.getInfo().objective_function_value < 1e-5));
  h.resetThreadScheduler(true);
}

TEST_CASE("swamped-coefficient-of-free-column", "[highs_test_presolve]") {
  // f = (-999999876, 999999876) and a = 0 is feasible. Taking the second row
  // from the third cancels a, but it rounds both other coefficients to
  // -99999.9. The 1e-13 between them was lost, and with it every solution
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {-2, 0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 10};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {-kHighsInf, 0, -0.0000999999876};
  lp.row_upper_ = {0.01, 0, -0.0000999999876};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {0.1, 0.1, 1, 100000, 100000, 1, 0.1, 0.0999999999999,
                         1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_max_nodes", 1);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  REQUIRE(h.getModelStatus() != HighsModelStatus::kUnboundedOrInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("cancelled-coefficient-of-far-column", "[highs_test_presolve]") {
  // The coefficients of f_1 are a multiple of those of f_0 up to their last
  // digits, so taking f_0 out of two rows leaves about 1e-13 of f_1. Presolve
  // dropped that, but f_1 can be so large that the term matters
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  double optimum = -3;

  SECTION("substitution") {
    // f = (-93264193264599.88, -18652838652920), b = (3, 0) is optimal
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1, 1};
    lp.col_lower_ = {-kHighsInf, -2e13, 0, 0};
    lp.col_upper_ = {kHighsInf, 2e13, 3, 1};
    lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                       HighsVarType::kInteger, HighsVarType::kContinuous};
    lp.row_lower_ = {1.6640602182419, -kHighsInf};
    lp.row_upper_ = {1.6640602182419, -0.7268258804838};
    lp.a_matrix_.start_ = {0, 3, 7};
    lp.a_matrix_.index_ = {0, 1, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {-1.664130331,     8.3206516549999, 1, 0.7269661060,
                           -3.6348305299998, 0.96,            1};
  }

  SECTION("Fourier-Motzkin") {
    // The same with two inequalities and no bound on f_1
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1, 1};
    lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf, 3, 1};
    lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                       HighsVarType::kInteger, HighsVarType::kContinuous};
    lp.row_lower_ = {-kHighsInf, -kHighsInf};
    lp.row_upper_ = {1.6640602182419, -0.7268258804838};
    lp.a_matrix_.start_ = {0, 3, 7};
    lp.a_matrix_.index_ = {0, 1, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {-1.664130331,     8.3206516549999, 1, 0.7269661060,
                           -3.6348305299998, 0.96,            1};
  }

  SECTION("parallel rows") {
    // About f = (1.2e12, 9.6e10), b = 1 is optimal. The two equations were
    // taken as parallel, and their sides contradicted each other
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1};
    lp.col_lower_ = {-2244844021570, -179587521734, 0};
    lp.col_upper_ = {2244844021570, 179587521734, 1};
    lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                       HighsVarType::kInteger};
    lp.row_lower_ = {-2.167410649912414, 2463.915564484828};
    lp.row_upper_ = {-2.167410649912414, 2463.915564484828};
    lp.a_matrix_.start_ = {0, 3, 6};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
    lp.a_matrix_.value_ = {-0.633536006239, 7.919200077987503,  1,
                           492.690865410,   -6158.635817625006, 1};
    optimum = -1;
  }

  SECTION("Fourier-Motzkin, coefficient kept") {
    // What is left of f_1 is larger than its error, so it stays. The error
    // still counts at 1e13, and the new row looked infeasible
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1};
    lp.col_lower_ = {-kHighsInf, -11112294633697, 3};
    lp.col_upper_ = {kHighsInf, 11112294633697, 6};
    lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                       HighsVarType::kInteger};
    lp.row_lower_ = {-kHighsInf, -kHighsInf};
    lp.row_upper_ = {2.498269, -135.46728819701136};
    lp.a_matrix_.start_ = {0, 3, 5};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1};
    lp.a_matrix_.value_ = {1.1303108441, 2.23287119821, 1, -2.076982345980761,
                           -4.102972278576943};
  }

  SECTION("Fourier-Motzkin, terms that add up") {
    // Taking out g_0, h and g_1 loses a term of each f. Each is below the
    // tolerance, but not their sum, and b has a small coefficient. The columns
    // are g_0, h, g_1, f_0 to f_3 and b
    lp.num_col_ = 8;
    lp.num_row_ = 4;
    lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, -1};
    lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -68093982,
                     -10778565,  -9251839,   -45531407,  0};
    lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 68093982,
                     10778565,  9251839,   45531407,  3};
    lp.integrality_.assign(8, HighsVarType::kContinuous);
    lp.integrality_[7] = HighsVarType::kInteger;
    lp.row_lower_.assign(4, -kHighsInf);
    lp.row_upper_ = {-2.33553, 0, 2.448248, -0.538025176297431};
    lp.a_matrix_.start_ = {0, 4, 8, 12, 15};
    lp.a_matrix_.index_ = {0, 3, 4, 7, 0, 1, 3, 4, 1, 2, 5, 6, 2, 5, 6};
    lp.a_matrix_.value_ = {1.7044622646,
                           -1.614940513566,
                           -7.778896355386,
                           0.001,
                           -1.300973435012565,
                           1,
                           1.2326437204920984,
                           5.937437115657304,
                           -1,
                           2.6761164343,
                           -7.899097405997,
                           4.550984526907,
                           -2.17065423830585,
                           6.40712378704956,
                           -3.691399120449359};
  }

  SECTION("substitution, terms that add up") {
    // The same with an equation, so that a substitution takes out g_0 and h.
    // The terms that a row has lost have to go with it into the next one. The
    // columns are g_0, f_0 to f_2, h, g_1, f_3 to f_5 and b
    lp.num_col_ = 10;
    lp.num_row_ = 4;
    lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, -1};
    lp.col_lower_ = {
        -kHighsInf, -1514536077, -460667625,  -485138484,  -kHighsInf,
        -kHighsInf, -2368501216, -2142250035, -3138395255, 0};
    lp.col_upper_ = {kHighsInf, 1514536077, 460667625,  485138484,  kHighsInf,
                     kHighsInf, 2368501216, 2142250035, 3138395255, 3};
    lp.integrality_.assign(10, HighsVarType::kContinuous);
    lp.integrality_[9] = HighsVarType::kInteger;
    lp.row_lower_ = {-kHighsInf, 0, -kHighsInf, -kHighsInf};
    lp.row_upper_ = {-2.836135, 0, -0.127341, 2.7890615590746566};
    lp.a_matrix_.start_ = {0, 5, 10, 15, 19};
    lp.a_matrix_.index_ = {0, 1, 2, 3, 9, 0, 1, 2, 3, 4,
                           4, 5, 6, 7, 8, 5, 6, 7, 8};
    lp.a_matrix_.value_ = {1.190845634,
                           -2.765392984505,
                           6.060522885082,
                           -7.054434840446,
                           0.0001,
                           -1.773039346851894,
                           4.117368726092696,
                           -9.023457978892795,
                           10.503284544026686,
                           1,
                           -1,
                           2.9167398986,
                           4.617476346367,
                           6.375783352651,
                           -1.317397418348,
                           -1.8701727886237396,
                           -2.9606611886216254,
                           -4.08806302475285,
                           0.8446967810808597};
  }

  SECTION("substitution, lost terms of two rows") {
    // Three steps, each with an equation. The rows of a step lose terms, and
    // what is left of them is added to the next one. The error of its side took
    // the larger one of the two losses, not their sum, and presolve called the
    // model infeasible
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    lp.col_cost_ = {0, 0, 0, 0, 0, 0, 0, 0, -1};
    lp.col_lower_ = {-kHighsInf, -5313358784,  -kHighsInf,
                     -kHighsInf, -2614596990,  -kHighsInf,
                     -kHighsInf, -10722249505, 0};
    lp.col_upper_ = {kHighsInf, 5313358784, kHighsInf,   kHighsInf, 2614596990,
                     kHighsInf, kHighsInf,  10722249505, 3};
    lp.integrality_.assign(9, HighsVarType::kContinuous);
    lp.integrality_[8] = HighsVarType::kInteger;
    lp.row_lower_ = {-2.714227,  -kHighsInf, -2.060103,
                     -kHighsInf, 0.37041,    -kHighsInf};
    lp.row_upper_ = {-2.714227, 0, -2.060103, 0, 0.37041, 11.736428896721062};
    lp.a_matrix_.start_ = {0, 3, 6, 9, 12, 15, 17};
    lp.a_matrix_.index_ = {0, 1, 8, 0, 1, 2, 2, 3, 4, 3, 4, 5, 5, 6, 7, 6, 7};
    lp.a_matrix_.value_ = {1.2908109898,
                           -6.048910243662,
                           0.0001,
                           -1.3264644801492655,
                           6.215987193502326,
                           1,
                           -1,
                           0.5725767165,
                           6.259962311382,
                           -1.1396607045586156,
                           -12.459872804310727,
                           1,
                           -1,
                           2.5290028793,
                           -8.765540811021,
                           -3.1986626097156057,
                           11.086585893452744};
  }

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  h.setOptionValue("mip_max_nodes", 1);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_dual_bound < optimum + 1e-5);
  h.resetThreadScheduler(true);
}

TEST_CASE("presolve-lp-false-infeasible", "[highs_test_presolve]") {
  // Feasible LPs that presolve ended as infeasible. Every number is exact, and
  // so are the points that satisfy them
  HighsLp lp;

  SECTION("lost term of an equation") {
    // An equation loses a term of 8e-10. It then gives a column its value by a
    // coefficient of 4e-6, and other rows magnify what that misses
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.col_cost_ = {0, 0, 0, 0};
    lp.col_lower_.assign(4, 0.0);
    lp.col_upper_.assign(4, kHighsInf);
    lp.row_lower_ = {-kHighsInf, 0.020996153354644775, -kHighsInf, 255.71875,
                     0.33587646484375};
    lp.row_upper_ = {0.5, kHighsInf, 48, 255.71875, 0.33587646484375};
    lp.a_matrix_.start_ = {0, 3, 5, 7, 10};
    lp.a_matrix_.index_ = {1, 3, 4, 1, 4, 2, 4, 0, 1, 3};
    lp.a_matrix_.value_ = {0.00341796875, -0.28125, 0.0546875, 0.00439453125,
                           0.0703125, 3, -3.814697265625e-06, 0.015625,
                           1.862645149230957e-09, 8};
  }

  SECTION("error of an implied bound") {
    // The implied bound of a column is off by 1e-10, which is within the
    // tolerance, but a row has a coefficient of 5e2 to 3e5 there
    lp.num_col_ = 5;
    lp.num_row_ = 7;
    lp.col_cost_ = {0, 0, 0, 16957502.26050403, 4829181.503156818};
    lp.col_lower_.assign(5, -kHighsInf);
    lp.col_upper_.assign(5, kHighsInf);
    lp.row_lower_ = {419345.71875, 0, -kHighsInf, 0, -0.1459980010986328,
                     13464423, 446124672};
    lp.row_upper_ = {419345.71875, 0, 0, kHighsInf, kHighsInf, kHighsInf,
                     kHighsInf};
    lp.a_matrix_.start_ = {0, 2, 4, 8, 11, 14};
    lp.a_matrix_.index_ = {0, 5, 0, 1, 0, 1, 5, 6, 2, 3, 5, 2, 3, 4};
    lp.a_matrix_.value_ = {-2304, -73728, 0.03125, -0.01171875, 256, 0.00390625,
                           8192, 262272, -1536, -0.09375, 9, 512, 0.03125,
                           -9.5367431640625e-06};
  }

  SECTION("error of the old bound of a column") {
    // A row with one column left misses the bound that another row gave the
    // column, but only by the error of that bound
    lp.num_col_ = 5;
    lp.num_row_ = 6;
    lp.col_cost_ = {0, 0, 0, 0, 0};
    lp.col_lower_.assign(5, -kHighsInf);
    lp.col_upper_.assign(5, kHighsInf);
    lp.row_lower_ = {1970.5220260620117, 0, -kHighsInf, 102832809984,
                     18683.47265625, 0};
    lp.row_upper_ = {1970.5220260620117, 0, -1289945520, kHighsInf,
                     18683.47265625, 0};
    lp.a_matrix_.start_ = {0, 2, 4, 6, 9, 11};
    lp.a_matrix_.index_ = {0, 2, 2, 3, 4, 5, 1, 3, 5, 0, 1};
    lp.a_matrix_.value_ = {-6.67572021484375e-06, -6, -8192, -128,
                           0.00048828125, -0.1875, -1536, 896, 0.0625,
                           5.7220458984375e-06, 512};
  }

  SECTION("bounds of an equation that cross each other") {
    // The bounds of column 3 cross by 3e-12, and an equation multiplies that by
    // 3e5 for column 0. The point is (956, 957, 655, 796)
    lp.num_col_ = 4;
    lp.num_row_ = 6;
    lp.col_cost_.assign(4, 0.0);
    lp.col_lower_.assign(4, -kHighsInf);
    lp.col_upper_.assign(4, kHighsInf);
    lp.row_lower_ = {-9369, -26399, -kHighsInf,
                     -1606.125, 19140, -95519.64990234375};
    lp.row_upper_ = {-9369, kHighsInf, -300,
                     -1606.125, 19140, -95519.64990234375};
    lp.a_matrix_.start_ = {0, 1, 3, 7, 11};
    lp.a_matrix_.index_ = {5, 3, 4, 0, 1, 2, 3, 0, 1, 2, 5};
    lp.a_matrix_.value_ = {0.0003662109375, 0.375, 20,  -14,  -40, 36,
                           -3,              -0.25, -0.25, -30, -120};
  }

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // presolve makes more reductions if no basis is needed
  h.setOptionValue("solver", kIpxString);
  h.setOptionValue("run_crossover", kHighsOffString);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
}

TEST_CASE("doubleton-equation-crossing-next-to-large-bound",
          "[highs_test_presolve]") {
  // The point (-1e8, -99999999.75, 0, -1e9) meets the bounds and misses no row
  // by more than 3.1e-7. The implied bound of a merged column crosses its other
  // bound of -1e8 by 1.04e-7, which is far less than its rounding error.
  // Presolve called the LP infeasible, since the tolerance of 1e-7 was rounded
  // when it was added to that bound. With all signs changed, the lower bound
  // crosses the upper one
  for (const double sign : {1.0, -1.0}) {
    HighsLp lp;
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_.assign(4, 0);
    lp.col_lower_ = {-100000000, -99999999.75, 0, -1000000000};
    lp.col_upper_ = {-99999999, -99999998.75, 1, -999999999};
    lp.row_lower_ = {-4302999999.9925, -1100999999.9975};
    lp.row_upper_ = lp.row_lower_;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 4, 8};
    lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {3, 0.03, 4, 4, 1, 0.01, 1, 1};
    if (sign < 0) {
      std::swap(lp.col_lower_, lp.col_upper_);
      for (double& bound : lp.col_lower_) bound = -bound;
      for (double& bound : lp.col_upper_) bound = -bound;
      for (double& value : lp.a_matrix_.value_) value = -value;
    }

    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const std::vector<double>& x = h.getSolution().col_value;
    for (HighsInt i = 0; i < 4; ++i) {
      REQUIRE(x[i] >= lp.col_lower_[i] - 1e-6);
      REQUIRE(x[i] <= lp.col_upper_[i] + 1e-6);
    }
    for (HighsInt r = 0; r < 2; ++r) {
      HighsCDouble miss = -lp.row_lower_[r];
      for (HighsInt i = 0; i < 4; ++i)
        miss += HighsCDouble(lp.a_matrix_.value_[4 * r + i]) * x[i];
      REQUIRE(std::fabs(double(miss)) <= 1e-6);
    }
  }
}

TEST_CASE("doubleton-equation-crossing-of-inexact-bound",
          "[highs_test_presolve]") {
  // (0, 0, 1, 1, 1e10) is feasible. The substitution of column 4 gives row 0 a
  // side of 1.00055 instead of 1, and with it a lower bound of column 1 or 2.
  // Row 1 implies an upper bound of 1. The first bound is known to have an
  // error of 0.1, but presolve called the LP infeasible. With all signs
  // changed, the lower bound crosses the upper one
  for (const double sign : {1.0, -1.0}) {
    HighsLp lp;
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_.assign(5, 0);
    lp.col_lower_.assign(5, 0);
    lp.col_upper_ = {1, 1, 1, 1, 1e10};
    lp.row_lower_ = {10000000000002, 1, 10000000000001, 1};
    lp.row_upper_ = {kHighsInf, 1, 10000000000001, 1};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 4, 7, 9, 12};
    lp.a_matrix_.index_ = {1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2};
    lp.a_matrix_.value_ = {1, 1, 1, 1000, 1, 1, 1, 1, 1000, 1, 1, 1};
    if (sign < 0) {
      std::swap(lp.col_lower_, lp.col_upper_);
      for (double& bound : lp.col_lower_) bound = -bound;
      for (double& bound : lp.col_upper_) bound = -bound;
      for (double& value : lp.a_matrix_.value_) value = -value;
    }

    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const std::vector<double>& x = h.getSolution().col_value;
    REQUIRE(std::fabs(sign * x[1] + sign * x[2] - 1) < 1e-6);
    REQUIRE(std::fabs(sign * x[3] - 1) < 1e-6);
    REQUIRE(std::fabs(sign * x[4] - 1e10) < 1e-4);
  }
}

TEST_CASE("lp-costs-after-many-substitutions", "[highs_test_presolve]") {
  // min 0.039 f; g_i <= a_i f for each hour i; f, g >= 0
  //
  // Presolve puts g_1 / a_1 in the place of f, then g_2 / a_2 in that of g_1,
  // and so on. Its error bounds grow with each step, and it took the costs of
  // the last hours as rounding errors. The interior point methods then found a
  // point with f and g far from zero, which has no duals
  const std::vector<double> a = {0.05, 0.18, 0.36, 0.54, 0.68, 0.76, 0.78,
                                 0.74, 0.63, 0.47, 0.28, 0.1,  0.01};
  const HighsInt num_hour = 60;
  HighsLp lp;
  lp.num_col_ = num_hour + 1;
  lp.num_row_ = num_hour;
  lp.col_cost_.assign(lp.num_col_, 0.0);
  lp.col_cost_[0] = 0.039;
  lp.col_lower_.assign(lp.num_col_, 0.0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_.assign(num_hour, -kHighsInf);
  lp.row_upper_.assign(num_hour, 0.0);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt i = 0; i < num_hour; i++) {
    lp.a_matrix_.index_.push_back(0);
    lp.a_matrix_.value_.push_back(-a[i % a.size()]);
    lp.a_matrix_.index_.push_back(i + 1);
    lp.a_matrix_.value_.push_back(1.0);
    lp.a_matrix_.start_.push_back(2 * (i + 1));
  }

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kSolverString, kIpxString);
  h.setOptionValue("run_crossover", kHighsOffString);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);

  h.resetThreadScheduler(true);
}

TEST_CASE("lp-merged-columns-far-from-zero", "[highs_test_presolve]") {
  // c11 >= 3.8e14 and c12 <= 1.3e14 are parallel columns, and presolve merges
  // them to c11 - 3 c12. Its lower bound is 0.984375, but the sum of the two
  // large terms is rounded to 1. The LP is feasible only below that
  const std::string model =
      std::string(HIGHS_DIR) +
      "/check/instances/merged-columns-far-from-zero.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kSolverString, kSimplexString);
  REQUIRE(h.readModel(model) == HighsStatus::kOk);
  for (const HighsInt strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    h.setOptionValue("simplex_strategy", strategy);
    // At seed 27 only a refined proof took the rounding for a contradiction
    for (const HighsInt seed : {0, 27}) {
      h.setOptionValue("random_seed", seed);
      h.clearSolver();
      h.run();
      REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    }
  }

  h.resetThreadScheduler(true);
}
