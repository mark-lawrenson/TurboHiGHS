#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "interfaces/highs_c_api.h"

const bool dev_run = false;

// Small models with special ordered sets and indicator constraints of all
// kinds: bounds on both sides of zero and away from it, integer, binary and
// continuous columns, sets that share columns, two-sided rows
// If sum is true, a row bounds the sum of the columns of a set of type 2, as in
// a piecewise linear function, and most of them have no upper bound of their
// own
static HighsLp drawModel(std::mt19937& random, const double scale,
                         const bool sum) {
  auto draw = [&](int from, int to) {
    return std::uniform_int_distribution<int>(from, to)(random);
  };
  HighsLp lp;
  lp.num_col_ = sum ? draw(6, 9) : draw(4, 7);
  lp.num_row_ = draw(2, 4);
  lp.sense_ = draw(0, 1) ? ObjSense::kMaximize : ObjSense::kMinimize;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const int kind = i < 2 ? 0 : draw(0, 5);
    double lower = 0;
    double upper = 1;
    if (kind == 1 || kind == 2) upper = scale * draw(1, 5);
    if (kind == 3) {
      lower = -scale * draw(1, 5);
      upper = scale * draw(0, 5);
    }
    if (kind == 4 && draw(0, 2) == 0) lower = upper = draw(1, 3);
    lp.col_lower_.push_back(lower);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(kind == 0 || kind == 1
                                  ? HighsVarType::kInteger
                                  : HighsVarType::kContinuous);
    lp.col_cost_.push_back(draw(-9, 9));
  }
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      const int value = draw(-4, 4);
      if (value == 0 || draw(0, 2) == 0) continue;
      lp.a_matrix_.index_.push_back(j);
      lp.a_matrix_.value_.push_back(value + 0.5 * draw(0, 1));
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    const double side = scale * draw(-2, 6);
    const int kind = draw(0, 3);
    lp.row_lower_.push_back(kind == 0 ? -kHighsInf : side - 2 * scale * kind);
    lp.row_upper_.push_back(kind == 1 ? kHighsInf : side);
  }
  if (sum) {
    HighsSos set;
    set.type = 2;
    const double value = draw(0, 1) ? 1.0 : -0.5 * draw(1, 5);
    for (HighsInt i = 2; i != lp.num_col_; ++i) {
      lp.col_lower_[i] = std::max(lp.col_lower_[i], 0.0);
      if (lp.col_lower_[i] == 0 && draw(0, 3)) lp.col_upper_[i] = kHighsInf;
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(value);
      set.col.push_back(i);
      set.weight.push_back(100 * draw(0, 9) + i);
    }
    // Sometimes a binary column says whether they can be nonzero
    const double most = value * scale * draw(1, 5);
    const bool switched = draw(0, 1);
    if (switched) {
      lp.a_matrix_.index_.push_back(1);
      lp.a_matrix_.value_.push_back(-most);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    const double side = switched ? 0.0 : most;
    const bool equation = draw(0, 1);
    lp.row_lower_.push_back(equation || value < 0 ? side : -kHighsInf);
    lp.row_upper_.push_back(equation || value > 0 ? side : kHighsInf);
    ++lp.num_row_;
    lp.sos_.push_back(set);
  }
  lp.setMatrixDimensions();
  const int num_set = sum ? 0 : draw(0, 2);
  for (int k = 0; k != num_set; ++k) {
    HighsSos set;
    set.type = draw(1, 2);
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (draw(0, 3) == 0) continue;
      set.col.push_back(i);
      set.weight.push_back(100 * draw(0, 9) + i);
    }
    set.name = "set" + std::to_string(k);
    lp.sos_.push_back(set);
  }
  for (HighsInt i = 0; i != lp.num_row_ - sum; ++i)
    if (draw(0, 1) || (num_set == 0 && i == 0))
      lp.indicators_.push_back({i, draw(0, 1), draw(0, 1) == 1});
  return lp;
}

// The optimum without the code under test: a MIP for each choice of the columns
// of the sets that may be nonzero, and of the values of the binary columns.
// Returns whether there is a solution
static bool solveByCases(const HighsLp& lp, double& optimum) {
  HighsLp plain = lp;
  plain.sos_.clear();
  plain.indicators_.clear();
  const double sense = double(lp.sense_);
  optimum = kHighsInf;
  std::function<void(HighsLp, size_t)> choose = [&](HighsLp model, size_t k) {
    if (k < lp.sos_.size()) {
      const HighsSos& set = lp.sos_[k];
      std::vector<std::pair<double, HighsInt>> order;
      for (size_t i = 0; i != set.col.size(); ++i)
        order.emplace_back(set.weight[i], set.col[i]);
      std::sort(order.begin(), order.end());
      const int last = std::max(int(order.size()) - int(set.type), 0);
      for (int first = 0; first <= last; ++first) {
        HighsLp next = model;
        bool possible = true;
        for (int i = 0; i != int(order.size()); ++i) {
          if (i >= first && i < first + set.type) continue;
          const HighsInt col = order[i].second;
          possible = possible && next.col_lower_[col] <= 0 &&
                     next.col_upper_[col] >= 0;
          next.col_lower_[col] = next.col_upper_[col] = 0;
        }
        if (possible) choose(next, k + 1);
      }
      return;
    }
    // Columns 0 and 1 are the only ones that switch rows
    for (int values = 0; values != 4; ++values) {
      HighsLp next = model;
      bool possible = true;
      for (HighsInt col = 0; col != 2; ++col) {
        const double value = (values >> col) & 1;
        possible = possible && value >= next.col_lower_[col] &&
                   value <= next.col_upper_[col];
        next.col_lower_[col] = next.col_upper_[col] = value;
      }
      if (!possible) continue;
      for (const HighsIndicator& i : lp.indicators_)
        if (((values >> i.col) & 1) != int(i.value)) {
          next.row_lower_[i.row] = -kHighsInf;
          next.row_upper_[i.row] = kHighsInf;
        }
      Highs highs;
      highs.setOptionValue("output_flag", false);
      highs.setOptionValue("mip_rel_gap", 0.0);
      highs.setOptionValue("mip_abs_gap", 0.0);
      highs.passModel(next);
      REQUIRE(highs.run() == HighsStatus::kOk);
      if (highs.getModelStatus() == HighsModelStatus::kInfeasible) continue;
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      optimum =
          std::min(optimum, sense * highs.getInfo().objective_function_value);
    }
  };
  choose(plain, 0);
  const bool feasible = optimum < kHighsInf;
  optimum *= sense;
  return feasible;
}

static void checkSolution(const HighsLp& lp, const std::vector<double>& x) {
  REQUIRE(HighsInt(x.size()) == lp.num_col_);
  for (const HighsSos& set : lp.sos_) {
    std::vector<double> weights;
    for (size_t i = 0; i != set.col.size(); ++i)
      if (std::fabs(x[set.col[i]]) > 1e-6) weights.push_back(set.weight[i]);
    REQUIRE(HighsInt(weights.size()) <= set.type);
    if (weights.size() < 2) continue;
    for (const double weight : set.weight)
      REQUIRE(!(weight > std::min(weights[0], weights[1]) &&
                weight < std::max(weights[0], weights[1])));
  }
  for (const HighsIndicator& i : lp.indicators_) {
    if ((x[i.col] > 0.5) != i.value) continue;
    double value = 0;
    for (HighsInt el = lp.a_matrix_.start_[i.row];
         el != lp.a_matrix_.start_[i.row + 1]; ++el)
      value += lp.a_matrix_.value_[el] * x[lp.a_matrix_.index_[el]];
    REQUIRE(value >= lp.row_lower_[i.row] - 2e-6);
    REQUIRE(value <= lp.row_upper_[i.row] + 2e-6);
  }
}

TEST_CASE("special-constraints-drawn", "[highs_special_constraints]") {
  std::mt19937 random(31122026);
  int num_feasible = 0;
  int num_infeasible = 0;
  int num_that_count = 0;
  for (int k = 0; k != 450; ++k) {
    CAPTURE(k);
    const double scale = k % 3 == 2 ? 1000 : 1;
    const HighsLp lp = drawModel(random, scale, k >= 300);
    double optimum;
    const bool feasible = solveByCases(lp, optimum);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", k % 5 == 4 ? "off" : "choose");
    // Models as small as these don't go to the ordinary search otherwise
    highs.setOptionValue("mip_small_tree", k % 2 == 0);
    // By default it can stop at 1e-4 of the optimum
    highs.setOptionValue("mip_rel_gap", 0.0);
    highs.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsInfo& info = highs.getInfo();
    REQUIRE(highs.getNumCol() == lp.num_col_);
    if (!feasible) {
      ++num_infeasible;
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
      continue;
    }
    ++num_feasible;
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double error = 1e-5 * std::max(1.0, std::fabs(optimum));
    REQUIRE(std::fabs(info.objective_function_value - optimum) < error);
    REQUIRE(std::fabs(info.mip_dual_bound - optimum) < error);
    REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(info.num_primal_infeasibilities == 0);
    const HighsSolution solution = highs.getSolution();
    checkSolution(lp, solution.col_value);
    REQUIRE(HighsInt(solution.row_value.size()) == lp.num_row_);
    bool valid, integral, holds;
    highs.assessPrimalSolution(valid, integral, holds);
    REQUIRE(valid);
    REQUIRE(holds);

    // The solution is a start for the next solve
    highs.clearSolver();
    REQUIRE(highs.setSolution(solution) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(std::fabs(info.objective_function_value - optimum) < error);

    // Without the special constraints the optimum is often another one.
    // Otherwise this tests little
    HighsLp plain = lp;
    plain.sos_.clear();
    plain.indicators_.clear();
    highs.passModel(plain);
    highs.run();
    num_that_count +=
        highs.getModelStatus() != HighsModelStatus::kOptimal ||
        std::fabs(info.objective_function_value - optimum) > error;
  }
  REQUIRE(num_feasible > 150);
  REQUIRE(num_infeasible > 5);
  REQUIRE(num_that_count > 100);
}

TEST_CASE("special-constraints-files", "[highs_special_constraints]") {
  std::mt19937 random(7);
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  for (int k = 0; k != 40; ++k) {
    CAPTURE(k);
    const HighsLp lp = drawModel(random, 1, false);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.passModel(lp);
    highs.run();
    const HighsModelStatus status = highs.getModelStatus();
    const double optimum = highs.getInfo().objective_function_value;
    for (const std::string& ending : {".mps", ".lp"}) {
      const std::string file = test_name + ending;
      Highs reader;
      reader.setOptionValue("output_flag", dev_run);
      highs.writeModel(file);
      REQUIRE(reader.readModel(file) == HighsStatus::kOk);
      REQUIRE(reader.getLp().sos_.size() == lp.sos_.size());
      if (ending == ".mps")
        REQUIRE(reader.getLp().indicators_.size() == lp.indicators_.size());
      reader.run();
      REQUIRE(reader.getModelStatus() == status);
      if (status == HighsModelStatus::kOptimal)
        REQUIRE(std::fabs(reader.getInfo().objective_function_value - optimum) <
                1e-5);
      std::remove(file.c_str());
    }
  }
}

// min -x - 2y - 3z with all three in 0 to 4 and x + y + z <= 6
static const std::string kMpsStart =
    "NAME t\nROWS\n N cost\n L sum\nCOLUMNS\n x cost -1 sum 1\n y cost -2 sum "
    "1\n z cost -3 sum 1\n MARK0 'MARKER' 'INTORG'\n b cost 0.5\n MARK1 "
    "'MARKER' 'INTEND'\n n cost 1\nRHS\n RHS sum 6\nBOUNDS\n UP B x 4\n UP B y "
    "4\n UP B z 4\n BV B b\n UP B n 9\n";
static const std::string kLpStart = "min\n -x -2 y -3 z + 0.5 b + n\nst\n ";
static const std::string kLpEnd =
    "bounds\n x <= 4\n y <= 4\n z <= 4\n n <= 9\nbin\n b\n";

static double solveText(const std::string& text, const std::string& ending) {
  const std::string file = "special-constraints-text" + ending;
  FILE* f = fopen(file.c_str(), "w");
  fputs(text.c_str(), f);
  fclose(f);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const HighsStatus status = highs.readModel(file);
  std::remove(file.c_str());
  if (status == HighsStatus::kError) return kHighsInf;
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  return highs.getInfo().objective_function_value;
}

TEST_CASE("special-constraints-text", "[highs_special_constraints]") {
  auto mps = [&](const std::string& end) {
    return solveText(kMpsStart + end + "ENDATA\n", ".mps");
  };
  auto lp = [&](const std::string& rows, const std::string& end) {
    return solveText(kLpStart + rows + kLpEnd + end + "end\n", ".lp");
  };
  const std::string sum = "sum: x + y + z <= 6\n";
  // z = 4 and y = 2
  REQUIRE(mps("") == -16);
  REQUIRE(lp(sum, "") == -16);
  // z = 4 alone
  REQUIRE(mps("SOS\n S1 a\n x 1\n y 2\n z 3\n") == -12);
  REQUIRE(lp(sum, "sos\n a: S1:: x:1 y:2 z:3\n") == -12);
  // z = 4 and x = 2 are neighbours in this order, z and y are not
  REQUIRE(mps("SOS\n S2 a\n y 1\n x 2\n z 3\n") == -14);
  REQUIRE(lp(sum, "sos\n a: S2 :: y:1 x:2\n z:3\n") == -14);
  // Two sets, the second without a name
  REQUIRE(lp(sum, "sos\n a: S1:: x:1 y:2\n S1:: y:1 z:2\n") == -14);
  // Off costs 0.5
  REQUIRE(mps("INDICATORS\n IF sum b 1\n") == -24);
  REQUIRE(mps("INDICATORS\n IF sum b 0\n") == -23.5);
  REQUIRE(lp("b = 1 -> x + y + z <= 6\n", "") == -24);
  REQUIRE(lp("sum: b = 0 -> x + y + z <= 6\n", "") == -23.5);

  // The testbench writes what follows. A binary column can be an integer one
  // with bounds
  auto mpsWithBounds = [&](const std::string& bounds, const std::string& end) {
    std::string start = kMpsStart;
    start.replace(start.find(" BV B b\n"), 8, bounds);
    return solveText(start + end + "ENDATA\n", ".mps");
  };
  const std::string on = "INDICATORS\n IF sum b 1\n";
  REQUIRE(mpsWithBounds(" LO B b 0\n UP B b 1\n", on) == -24);
  REQUIRE(mpsWithBounds(" FX B b 0\n", on) == -24);
  REQUIRE(mpsWithBounds(" FX B b 1\n", on) == -15.5);
  // The set has the column that switches the row, and weights in any sequence
  // that are negative or fractional: b, y, x, z
  REQUIRE(mpsWithBounds(" FX B b 1\n",
                        "SOS\n S2 a\n z 2.5\n b -3\n x 0.5\n y -0.5\n") ==
          -7.5);
  // With a column that has the name of a type, the line " S2 1" can mean two
  // things
  {
    std::string text = kMpsStart + "SOS\n S1 a\n S2 1\n x 2\n z 3\nENDATA\n";
    for (size_t at = text.find(" y "); at != std::string::npos;
         at = text.find(" y "))
      text.replace(at, 3, " S2 ");
    REQUIRE(solveText(text, ".mps") == kHighsInf);
  }

  // Files that say nothing clear
  REQUIRE(mps("SOS\n S2 a\n x 1\n y 1\n") == kHighsInf);
  REQUIRE(mps("SOS\n S1 a\n x 1\n x 2\n") == kHighsInf);
  REQUIRE(mps("SOS\n S1 a\n x 1\n unknown 2\n") == kHighsInf);
  REQUIRE(lp(sum, "sos\n a: S2:: x:1 y:1\n") == kHighsInf);
  REQUIRE(mps("INDICATORS\n IF sum n 1\n") == kHighsInf);
  REQUIRE(mps("INDICATORS\n IF cost b 1\n") == kHighsInf);
  REQUIRE(mps("INDICATORS\n IF sum b 2\n") == kHighsInf);
  REQUIRE(mps("INDICATORS\n IF sum b 1\n IF sum b 0\n") == kHighsInf);
  REQUIRE(lp("n = 1 -> x + y + z <= 6\n", "") == kHighsInf);
}

TEST_CASE("special-constraints-infinite", "[highs_special_constraints]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const std::vector<double> lower = {0, 0, 0};
  const std::vector<double> upper = {1, 4, kHighsInf};
  highs.addVars(3, lower.data(), upper.data());
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  const std::vector<HighsInt> index = {1, 2};
  const std::vector<double> value = {1, 1};
  highs.addRow(1, kHighsInf, 2, index.data(), value.data());
  auto refused = [&]() {
    const HighsStatus status = highs.run();
    return status == HighsStatus::kError &&
           highs.getModelStatus() == HighsModelStatus::kModelError &&
           !highs.getSolution().value_valid;
  };
  // Off, the terms are at least 0
  REQUIRE(highs.addIndicator(0, 0, true) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  // They have no end above
  highs.changeRowBounds(0, 1, 3);
  REQUIRE(refused());
  highs.changeRowBounds(0, 1, kHighsInf);
  REQUIRE(highs.addSos(1, 2, index.data(), value.data()) == HighsStatus::kOk);
  REQUIRE(refused());
  highs.changeColBounds(2, 0, 9);
  REQUIRE(highs.run() == HighsStatus::kOk);
  // The column that switches the row must stay binary
  highs.changeColBounds(0, 0, 2);
  REQUIRE(refused());
}

TEST_CASE("special-constraints-changes", "[highs_special_constraints]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // max a + 2b + 3c + 4d
  const std::vector<double> lower(5, 0);
  const std::vector<double> upper = {1, 1, 1, 1, 1};
  highs.addVars(5, lower.data(), upper.data());
  for (HighsInt i = 0; i != 5; ++i) highs.changeColCost(i, i);
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  highs.changeObjectiveSense(ObjSense::kMaximize);
  const std::vector<HighsInt> index = {1, 2, 3, 4};
  const std::vector<double> value = {4, 3, 2, 1};
  highs.addRow(-kHighsInf, 0, 1, index.data(), value.data());
  highs.addRow(-kHighsInf, 0, 1, index.data() + 3, value.data());
  const HighsInt set_type = 1;
  REQUIRE(highs.addSos(set_type, 3, index.data(), value.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.addIndicator(1, 0, false) == HighsStatus::kOk);
  // Refused, and nothing changes
  REQUIRE(highs.addIndicator(1, 0, true) == HighsStatus::kError);
  REQUIRE(highs.addSos(3, 3, index.data(), value.data()) ==
          HighsStatus::kError);
  REQUIRE(highs.getLp().sos_.size() == 1);
  REQUIRE(highs.getLp().indicators_.size() == 1);
  auto optimum = [&]() {
    REQUIRE(highs.run() == HighsStatus::kOk);
    return highs.getInfo().objective_function_value;
  };
  REQUIRE(std::fabs(optimum() - 7) < 1e-6);  // columns 3 and 4
  // Column 0 switches the row of column 4, so it can't go
  REQUIRE(highs.deleteCols(0, 0) == HighsStatus::kError);
  REQUIRE(highs.getNumCol() == 5);
  // Column 1 is in the set. The set then holds columns 1 and 2 of the rest
  REQUIRE(highs.deleteCols(1, 1) == HighsStatus::kOk);
  REQUIRE(highs.getLp().sos_[0].col == std::vector<HighsInt>{1, 2});
  REQUIRE(std::fabs(optimum() - 7) < 1e-6);
  // The first row goes, and the switched one is row 0
  REQUIRE(highs.deleteRows(0, 0) == HighsStatus::kOk);
  REQUIRE(highs.getLp().indicators_[0].row == 0);
  highs.changeColBounds(0, 0, 0);
  REQUIRE(std::fabs(optimum() - 3) < 1e-6);
  REQUIRE(highs.deleteRows(0, 0) == HighsStatus::kOk);
  REQUIRE(highs.getLp().indicators_.empty());
  REQUIRE(std::fabs(optimum() - 7) < 1e-6);
  // A row that comes later can be switched, once, and so can the one that takes
  // its place
  const HighsInt last_col = 3;
  for (HighsInt k = 0; k != 2; ++k) {
    highs.addRow(-kHighsInf, 9, 1, &last_col, value.data());
    highs.addRow(-kHighsInf, 0, 1, &last_col, value.data());
    REQUIRE(highs.addIndicator(1, 0, false) == HighsStatus::kOk);
    REQUIRE(highs.addIndicator(1, 0, false) == HighsStatus::kError);
    REQUIRE(std::fabs(optimum() - 3) < 1e-6);
    REQUIRE(highs.deleteRows(0, 0) == HighsStatus::kOk);
    REQUIRE(highs.addIndicator(0, 0, false) == HighsStatus::kError);
    REQUIRE(highs.deleteRows(0, 0) == HighsStatus::kOk);
  }
  // Without integer columns it is still a MIP
  REQUIRE(highs.clearIntegrality() == HighsStatus::kOk);
  REQUIRE(std::fabs(optimum() - 7) < 1e-6);
  // What doesn't know them says so
  bool has_ray;
  REQUIRE(highs.getPrimalRay(has_ray) == HighsStatus::kError);
  REQUIRE(highs.getDualRay(has_ray) == HighsStatus::kError);
  HighsInt num_col, num_row, num_nz;
  double offset;
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kError);
  REQUIRE(highs.presolve() == HighsStatus::kError);
  HighsIis iis;
  REQUIRE(highs.getIis(iis) == HighsStatus::kError);
  highs.setOptionValue("solve_relaxation", true);
  REQUIRE(highs.run() == HighsStatus::kError);
}

TEST_CASE("special-constraints-without-rows", "[highs_special_constraints]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const std::vector<double> lower(3, 0);
  const std::vector<double> upper(3, 4);
  highs.addVars(3, lower.data(), upper.data());
  for (HighsInt i = 0; i != 3; ++i) highs.changeColCost(i, -i - 1);
  const std::vector<HighsInt> index = {0, 1, 2};
  const std::vector<double> weight = {2, 1, 3};
  // Columns 0 and 2 are neighbours in this order, 1 and 2 are not
  REQUIRE(highs.addSos(2, 3, index.data(), weight.data()) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getInfo().objective_function_value == -16);
}

TEST_CASE("special-constraints-empty-row", "[highs_special_constraints]") {
  // 0 >= 1 holds only if the column is 0, so its profit is lost
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const double lower = 0;
  const double upper = 1;
  highs.addVars(1, &lower, &upper);
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  highs.changeColCost(0, -5);
  highs.addRow(1, kHighsInf, 0, nullptr, nullptr);
  REQUIRE(highs.addIndicator(0, 0, true) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == 0);
  highs.changeColBounds(0, 1, 1);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
}

TEST_CASE("special-constraints-callbacks", "[highs_special_constraints]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const std::vector<double> lower(3, 0);
  const std::vector<double> upper(3, 4);
  highs.addVars(3, lower.data(), upper.data());
  for (HighsInt i = 0; i != 3; ++i) highs.changeColCost(i, -i - 1);
  const std::vector<HighsInt> index = {0, 1, 2};
  const std::vector<double> value = {1, 2, 3};
  // In C
  REQUIRE(Highs_addSos(&highs, 1, 3, index.data(), value.data()) ==
          kHighsStatusOk);
  REQUIRE(Highs_addIndicator(&highs, 0, 0, 2) == kHighsStatusError);
  int num_calls = 0;
  highs.setCallback([&](int type, const std::string&,
                        const HighsCallbackOutput* out, HighsCallbackInput* in,
                        void*) {
    if (type == kCallbackMipUserSolution) {
      const std::vector<double> x = {0, 4, 0};
      REQUIRE(in->setSolution(3, x.data()) == HighsStatus::kOk);
      return;
    }
    // Only the columns of the model are there
    REQUIRE(out->mip_solution.size() == 3);
    if (type != kCallbackMipDefineLazyConstraints) return;
    ++num_calls;
    const HighsInt col = 2;
    const double one = 1;
    if (out->mip_solution[2] > 2.5)
      in->addLazyRow(-kHighsInf, 2, 1, &col, &one);
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  highs.startCallback(kCallbackMipImprovingSolution);
  highs.startCallback(kCallbackMipSolution);
  highs.startCallback(kCallbackMipUserSolution);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(num_calls == 2);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value + 8) < 1e-6);
}

// max b, where b = 1 puts x between lower and upper, and x is from 0 to most
static HighsModelStatus solveSwitched(const double most, const double lower,
                                      const double upper, double& objective,
                                      const double tolerance = 1e-6) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("mip_feasibility_tolerance", tolerance);
  highs.addVar(0, 1);
  highs.addVar(0, most);
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  highs.changeColCost(0, -1);
  const HighsInt x = 1;
  const double one = 1;
  highs.addRow(lower, upper, 1, &x, &one);
  REQUIRE(highs.addIndicator(0, 0, true) == HighsStatus::kOk);
  highs.run();
  objective = highs.getInfo().objective_function_value;
  return highs.getModelStatus();
}

TEST_CASE("special-constraints-sides", "[highs_special_constraints]") {
  double objective;
  const double third = 5 + 1.0 / 3;
  for (const double most : {1e2, 1e5, 1e8, 1e9}) {
    CAPTURE(most);
    REQUIRE(solveSwitched(most, third, third, objective) ==
            HighsModelStatus::kOptimal);
    REQUIRE(objective == -1);
  }
  // With these numbers a double can't hold the sides, and the answers were
  // wrong
  for (const double most : {1e11, 1e14})
    REQUIRE(solveSwitched(most, third, third, objective) ==
            HighsModelStatus::kModelError);
  // The limit goes with the tolerance
  REQUIRE(solveSwitched(1e6, third, third, objective, 1e-9) ==
          HighsModelStatus::kOptimal);
  REQUIRE(objective == -1);
  REQUIRE(solveSwitched(1e8, third, third, objective, 1e-9) ==
          HighsModelStatus::kModelError);
  // It is off by more than this tolerance, and by less than 1e-9
  REQUIRE(solveSwitched(1, -kHighsInf, 1 - 3e-10, objective, 1e-10) ==
          HighsModelStatus::kOptimal);
  // The row can't hold, so it is off
  REQUIRE(solveSwitched(5, 3, 1, objective) == HighsModelStatus::kOptimal);
  REQUIRE(objective == 0);
  // The row always holds, so it needs nothing to be off
  REQUIRE(solveSwitched(1, -kHighsInf, 2e9, objective) ==
          HighsModelStatus::kOptimal);
  REQUIRE(objective == -1);
}

TEST_CASE("special-constraints-large-coefficient",
          "[highs_special_constraints]") {
  // b = 0 -> a b + y <= a - 1, or the same with all signs changed. With b = 1
  // the row is off, whatever y is, but a coefficient that was rounded inwards
  // cut y off
  const double a = 51481528151;
  const double y = 0.49960706365568025;
  for (const double sign : {1, -1}) {
    CAPTURE(sign);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.addVar(0, 1);
    highs.addVar(y, y);
    highs.changeColIntegrality(0, HighsVarType::kInteger);
    highs.changeColCost(0, -1);
    const std::vector<HighsInt> index = {0, 1};
    const std::vector<double> value = {sign * a, sign};
    highs.addRow(sign > 0 ? -kHighsInf : 1 - a, sign > 0 ? a - 1 : kHighsInf, 2,
                 index.data(), value.data());
    REQUIRE(highs.addIndicator(0, 0, false) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == -1);
  }
}

TEST_CASE("special-constraints-set-tolerance", "[highs_special_constraints]") {
  // The rows of a set are exact, so a small tolerance is no reason to refuse it
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_feasibility_tolerance", 1e-9);
  const std::vector<double> lower(3, 0);
  const std::vector<double> upper(3, 1e8);
  highs.addVars(3, lower.data(), upper.data());
  for (HighsInt i = 0; i != 3; ++i) highs.changeColCost(i, -i - 1);
  const std::vector<HighsInt> index = {0, 1, 2};
  const std::vector<double> weight = {1, 2, 3};
  REQUIRE(highs.addSos(1, 3, index.data(), weight.data()) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getInfo().objective_function_value == -3e8);
  // The first column can't be zero, though it counts as that, and has to be at
  // its upper bound
  const double most = 716174081.30039215;
  highs.changeColBounds(0, 3.1328066761220126e-07, most);
  highs.changeColBounds(1, 0, most);
  highs.changeColBounds(2, 0, most);
  const double one = 1;
  highs.addRow(most, kHighsInf, 1, index.data(), &one);
  highs.setOptionValue("mip_feasibility_tolerance", 1e-8);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
}

TEST_CASE("special-constraints-crossed-sides", "[highs_special_constraints]") {
  // b = 1 -> 3 <= x <= 1 can't hold, so b is 0 and x is 5
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.addVar(0, 1);
  highs.addVar(0, 5);
  highs.changeColIntegrality(0, HighsVarType::kInteger);
  highs.changeColCost(0, -1);
  highs.changeColCost(1, -0.5);
  const HighsInt x = 1;
  const double one = 1;
  highs.addRow(3, 1, 1, &x, &one);
  REQUIRE(highs.addIndicator(0, 0, true) == HighsStatus::kOk);
  // A range in an MPS file would mean 1 <= x <= 3
  REQUIRE(highs.writeModel("special-constraints-crossed.mps") ==
          HighsStatus::kError);
  std::remove("special-constraints-crossed.mps");
  const std::string file = "special-constraints-crossed.lp";
  REQUIRE(highs.writeModel(file) != HighsStatus::kError);
  REQUIRE(highs.readModel(file) == HighsStatus::kOk);
  std::remove(file.c_str());
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getInfo().objective_function_value == -2.5);
}

TEST_CASE("special-constraints-callback-throws",
          "[highs_special_constraints]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const std::vector<double> lower(3, 0);
  const std::vector<double> upper(3, 4);
  highs.addVars(3, lower.data(), upper.data());
  for (HighsInt i = 0; i != 3; ++i) highs.changeColCost(i, -i - 1);
  const std::vector<HighsInt> index = {0, 1, 2};
  const std::vector<double> weight = {1, 2, 3};
  REQUIRE(highs.addSos(1, 3, index.data(), weight.data()) == HighsStatus::kOk);
  // The file would have columns that aren't in the model
  const std::string file = "special-constraints-improving.sol";
  highs.setOptionValue("mip_improving_solution_file", file);
  bool throws = true;
  int num_calls = 0;
  highs.setCallback([&](int, const std::string&, const HighsCallbackOutput*,
                        HighsCallbackInput*, void*) {
    if (throws) throw std::runtime_error("from the user");
    ++num_calls;
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  REQUIRE(highs.run() == HighsStatus::kError);
  throws = false;
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(num_calls == 1);
  REQUIRE(highs.getInfo().objective_function_value == -12);
  REQUIRE(highs.getOptions().mip_improving_solution_file == file);
  REQUIRE(std::remove(file.c_str()) != 0);
}

TEST_CASE("special-constraints-binary-off", "[highs_special_constraints]") {
  // From this start the search ends with a new binary at 6.5e-7, which leaves a
  // column of a set further from zero than the tolerance. The same choices also
  // have a solution without that
  const std::string file =
      std::string(HIGHS_DIR) + "/check/instances/special-binary-off.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(highs.readModel(file) == HighsStatus::kOk);
  HighsSolution start;
  start.col_value = {0, 0, 0, 0, 2, 0, 1.6000000000000001};
  REQUIRE(highs.setSolution(start) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value - 24.4) < 1e-5);
  checkSolution(highs.getLp(), highs.getSolution().col_value);
}

TEST_CASE("special-constraints-bound-above-zero",
          "[highs_special_constraints]") {
  // A column at a lower bound of at most 1e-6 counts as zero. The rows for a
  // set whose sum is bounded must not ask for zero itself
  auto solveSet = [&](const std::vector<double>& cost,
                      const std::vector<double>& lower) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.changeObjectiveSense(ObjSense::kMaximize);
    std::vector<HighsInt> index;
    std::vector<double> weight;
    for (size_t i = 0; i != cost.size(); ++i) {
      highs.addCol(cost[i], lower[i], 1, 0, nullptr, nullptr);
      index.push_back(i);
      weight.push_back(i);
    }
    const std::vector<double> value(cost.size(), 1.0);
    highs.addRow(-kHighsInf, 0.1, index.size(), index.data(), value.data());
    REQUIRE(highs.addSos(2, index.size(), index.data(), weight.data()) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    return highs.getInfo().objective_function_value;
  };
  REQUIRE(std::fabs(solveSet({1, 1, 1, 1, 2}, {1e-7, 1e-7, 1e-7, 1e-7, 1e-7}) -
                    0.1999996) < 1e-5);
  REQUIRE(std::fabs(solveSet({1, 0, 0, 5}, {1e-6, 0, 0, 0}) - 0.499996) < 1e-5);
}

TEST_CASE("special-constraints-objective-target",
          "[highs_special_constraints]") {
  // The solution that reaches the target breaks the set by more than the
  // tolerance. One with the same choices is worse by 3e-5, and still meets it
  const std::string file =
      std::string(HIGHS_DIR) + "/check/instances/special-objective-target.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("objective_target", -97.85);
  REQUIRE(highs.readModel(file) == HighsStatus::kOk);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kObjectiveTarget);
  REQUIRE(highs.getInfo().objective_function_value < -97.85);
  checkSolution(highs.getLp(), highs.getSolution().col_value);
}
