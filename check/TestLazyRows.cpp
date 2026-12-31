#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "interfaces/highs_c_api.h"

const bool dev_run = false;

struct DrawnMip {
  HighsLp all;    // with all rows
  HighsLp known;  // without the lazy ones
  HighsInt first_lazy;
};

// Small enough to be solved at once, and with rows of all kinds: a continuous
// column, both senses, equations and two-sided rows, large and negative sides
static DrawnMip drawMip(std::mt19937& random) {
  auto draw = [&](int from, int to) {
    return std::uniform_int_distribution<int>(from, to)(random);
  };
  DrawnMip mip;
  const HighsInt num_col = draw(4, 9);
  const HighsInt num_row = draw(3, 8);
  mip.first_lazy = draw(0, num_row - 1);
  HighsLp& lp = mip.all;
  lp.num_col_ = num_col;
  lp.num_row_ = num_row;
  lp.sense_ = draw(0, 1) ? ObjSense::kMaximize : ObjSense::kMinimize;
  lp.offset_ = draw(-5, 5);
  // The rows hold at a point, apart from a few models
  std::vector<double> point;
  for (HighsInt i = 0; i != num_col; ++i) {
    const double lower = draw(-3, 0);
    const double upper = lower + draw(1, 6);
    lp.col_lower_.push_back(lower);
    lp.col_upper_.push_back(upper);
    lp.col_cost_.push_back(draw(-9, 9));
    const bool integer = draw(0, 4) != 0;
    lp.integrality_.push_back(integer ? HighsVarType::kInteger
                                      : HighsVarType::kContinuous);
    point.push_back(draw(int(lower), int(upper)));
  }
  const bool any_side = draw(0, 5) == 0;
  std::vector<std::vector<double>> dense(num_row);
  for (HighsInt i = 0; i != num_row; ++i) {
    double value = 0;
    for (HighsInt j = 0; j != num_col; ++j) {
      dense[i].push_back(draw(0, 2) ? draw(-6, 6) : 0);
      value += dense[i][j] * point[j];
    }
    if (any_side) value += draw(-20, 20);
    const int kind = draw(0, 5);
    lp.row_lower_.push_back(kind <= 2 ? -kHighsInf : value - draw(0, 2));
    lp.row_upper_.push_back(kind == 3 ? kHighsInf : value + draw(0, 2));
    if (kind == 5) lp.row_lower_[i] = lp.row_upper_[i] = value;
  }
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (const std::vector<double>& row : dense) {
    for (HighsInt j = 0; j != num_col; ++j) {
      if (row[j] == 0) continue;
      lp.a_matrix_.index_.push_back(j);
      lp.a_matrix_.value_.push_back(row[j]);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  }
  lp.setMatrixDimensions();
  mip.known = lp;
  mip.known.num_row_ = mip.first_lazy;
  mip.known.row_lower_.resize(mip.first_lazy);
  mip.known.row_upper_.resize(mip.first_lazy);
  mip.known.a_matrix_.start_.resize(mip.first_lazy + 1);
  mip.known.a_matrix_.index_.resize(mip.known.a_matrix_.start_.back());
  mip.known.a_matrix_.value_.resize(mip.known.a_matrix_.start_.back());
  mip.known.setMatrixDimensions();
  return mip;
}

static double rowValue(const HighsLp& lp, HighsInt row, const double* point) {
  double value = 0;
  for (HighsInt el = lp.a_matrix_.start_[row];
       el != lp.a_matrix_.start_[row + 1]; ++el)
    value += lp.a_matrix_.value_[el] * point[lp.a_matrix_.index_[el]];
  return value;
}

static bool holds(const HighsLp& lp, HighsInt row, const double* point) {
  const double value = rowValue(lp, row, point);
  return value >= lp.row_lower_[row] - 1e-6 &&
         value <= lp.row_upper_[row] + 1e-6;
}

// Adds the first lazy row that the solution violates, or all of them
struct Owner {
  const DrawnMip& mip;
  bool only_one;
  int num_calls = 0;
  int num_rows = 0;

  Owner(const DrawnMip& mip, bool only_one) : mip(mip), only_one(only_one) {}

  HighsCallbackFunctionType callback() {
    return [this](int type, const std::string&, const HighsCallbackOutput* out,
                  HighsCallbackInput* in, void*) {
      if (type != kCallbackMipDefineLazyConstraints) return;
      ++num_calls;
      const HighsLp& lp = mip.all;
      REQUIRE(HighsInt(out->mip_solution.size()) == lp.num_col_);
      for (HighsInt i = mip.first_lazy; i != lp.num_row_; ++i) {
        if (holds(lp, i, out->mip_solution.data())) continue;
        const HighsInt start = lp.a_matrix_.start_[i];
        REQUIRE(in->addLazyRow(lp.row_lower_[i], lp.row_upper_[i],
                               lp.a_matrix_.start_[i + 1] - start,
                               lp.a_matrix_.index_.data() + start,
                               lp.a_matrix_.value_.data() + start) ==
                HighsStatus::kOk);
        ++num_rows;
        if (only_one) break;
      }
    };
  }
};

TEST_CASE("lazy-rows-same-result", "[highs_lazy_rows]") {
  std::mt19937 random(20261231);
  int num_again = 0;
  int num_infeasible = 0;
  for (int k = 0; k != 300; ++k) {
    const DrawnMip mip = drawMip(random);
    Highs full;
    full.setOptionValue("output_flag", dev_run);
    // By default they can stop at 1e-4 of the optimum
    full.setOptionValue("mip_rel_gap", 0.0);
    full.setOptionValue("mip_abs_gap", 0.0);
    full.passModel(mip.all);
    REQUIRE(full.run() == HighsStatus::kOk);

    Highs lazy;
    lazy.setOptionValue("output_flag", dev_run);
    lazy.setOptionValue("presolve", k % 4 == 3 ? "off" : "choose");
    lazy.setOptionValue("mip_rel_gap", 0.0);
    lazy.setOptionValue("mip_abs_gap", 0.0);
    lazy.passModel(mip.known);
    const HighsLp before = lazy.getLp();
    Owner owner(mip, k % 2 == 0);
    lazy.setCallback(owner.callback());
    lazy.startCallback(kCallbackMipDefineLazyConstraints);
    REQUIRE(lazy.run() == HighsStatus::kOk);
    CAPTURE(k);
    REQUIRE(lazy.getModelStatus() == full.getModelStatus());
    num_again += owner.num_rows > 0;
    // The rows are not in the model
    REQUIRE(lazy.getLp() == before);
    const HighsInfo& info = lazy.getInfo();
    if (full.getModelStatus() != HighsModelStatus::kOptimal) {
      ++num_infeasible;
      REQUIRE(full.getModelStatus() == HighsModelStatus::kInfeasible);
      REQUIRE(!lazy.getSolution().value_valid);
      REQUIRE(info.primal_solution_status == kSolutionStatusNone);
      continue;
    }
    const double optimum = full.getInfo().objective_function_value;
    REQUIRE(std::fabs(info.objective_function_value - optimum) < 1e-5);
    REQUIRE(std::fabs(info.mip_dual_bound - optimum) < 1e-5);
    REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
    const HighsSolution& solution = lazy.getSolution();
    REQUIRE(HighsInt(solution.row_value.size()) == mip.first_lazy);
    for (HighsInt i = 0; i != mip.all.num_row_; ++i)
      REQUIRE(holds(mip.all, i, solution.col_value.data()));
  }
  // Otherwise this compares nothing
  REQUIRE(num_again > 100);
  REQUIRE(num_infeasible > 5);
}

// max x + y over the integers 0 to 4, with the lazy row x + y <= 3
static void passSmallMip(Highs& highs) {
  highs.setOptionValue("output_flag", dev_run);
  highs.addVars(2, std::vector<double>{0, 0}.data(),
                std::vector<double>{4, 4}.data());
  for (HighsInt i = 0; i != 2; ++i) {
    highs.changeColCost(i, 1);
    highs.changeColIntegrality(i, HighsVarType::kInteger);
  }
  highs.changeObjectiveSense(ObjSense::kMaximize);
}

TEST_CASE("lazy-rows-limits", "[highs_lazy_rows]") {
  const std::vector<HighsInt> index = {0, 1};
  const std::vector<double> value = {1, 1};
  int num_calls = 0;
  const HighsCallbackFunctionType at_most_three =
      [&](int, const std::string&, const HighsCallbackOutput* out,
          HighsCallbackInput* in, void*) {
        ++num_calls;
        if (out->mip_solution[0] + out->mip_solution[1] > 3.5)
          in->addLazyRow(-kHighsInf, 3, 2, index.data(), value.data());
      };
  Highs highs;
  passSmallMip(highs);
  highs.setCallback(at_most_three);

  // Without the callback the row is unknown
  highs.run();
  REQUIRE(highs.getInfo().objective_function_value == 8);
  REQUIRE(num_calls == 0);

  highs.startCallback(kCallbackMipDefineLazyConstraints);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == 3);
  REQUIRE(num_calls == 2);

  // A solution that violates a row is no solution, whatever ends the solve. The
  // bound that it proves stands
  highs.setOptionValue("mip_max_nodes", 0);
  highs.setOptionValue("mip_max_improving_sols", 1);
  highs.run();
  REQUIRE(highs.getOptions().mip_max_nodes == 0);
  if (highs.getModelStatus() == HighsModelStatus::kOptimal ||
      highs.getSolution().value_valid)
    REQUIRE(highs.getInfo().objective_function_value <= 3);
  else
    REQUIRE(highs.getInfo().primal_solution_status == kSolutionStatusNone);
  highs.resetOptions();
  highs.setOptionValue("output_flag", dev_run);

  // A target that only refused solutions reach
  highs.setOptionValue("objective_target", 6);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value == 3);
  highs.setOptionValue("objective_target", -kHighsInf);

  // Only the last improving solution was shown to the callback
  highs.setOptionValue("mip_improving_solution_save", true);
  highs.run();
  for (const HighsObjectiveSolution& saved : highs.getSavedMipSolutions())
    REQUIRE(saved.objective <= 3);
}

TEST_CASE("lazy-rows-unbounded", "[highs_lazy_rows]") {
  Highs highs;
  passSmallMip(highs);
  highs.changeColBounds(0, 0, kHighsInf);
  highs.setCallback([](int, const std::string&, const HighsCallbackOutput*,
                       HighsCallbackInput* in, void*) {
    const HighsInt index = 0;
    const double value = 1;
    in->addLazyRow(-kHighsInf, 3, 1, &index, &value);
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  // The row that would bound the MIP isn't there, so nothing is known
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnknown);
}

TEST_CASE("lazy-rows-within-tolerance", "[highs_lazy_rows]") {
  // The callback adds a row each time, but the solution satisfies it within the
  // tolerance. That must end the solve
  Highs highs;
  passSmallMip(highs);
  int num_calls = 0;
  highs.setCallback([&](int, const std::string&, const HighsCallbackOutput*,
                        HighsCallbackInput* in, void*) {
    ++num_calls;
    const std::vector<HighsInt> index = {0, 1};
    const std::vector<double> value = {1, 1};
    in->addLazyRow(-kHighsInf, 8 - 5e-7, 2, index.data(), value.data());
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(num_calls == 1);
  REQUIRE(highs.getInfo().objective_function_value == 8);
}

TEST_CASE("lazy-rows-refused", "[highs_lazy_rows]") {
  Highs highs;
  passSmallMip(highs);
  bool called = false;
  highs.setCallback([&](int, const std::string&, const HighsCallbackOutput*,
                        HighsCallbackInput* in, void*) {
    called = true;
    auto refused = [&](double lower, double upper, std::vector<HighsInt> index,
                       std::vector<double> value) {
      return in->addLazyRow(lower, upper, index.size(), index.data(),
                            value.data()) == HighsStatus::kError;
    };
    REQUIRE(refused(-kHighsInf, 3, {2}, {1}));
    REQUIRE(refused(-kHighsInf, 3, {-1}, {1}));
    REQUIRE(refused(-kHighsInf, 3, {0, 0}, {1, 1}));
    REQUIRE(refused(-kHighsInf, 3, {0}, {1e-12}));
    REQUIRE(refused(-kHighsInf, 3, {0}, {std::nan("")}));
    REQUIRE(refused(-kHighsInf, 3, {0}, {kHighsInf}));
    REQUIRE(refused(-kHighsInf, std::nan(""), {0}, {1}));
    REQUIRE(refused(4, 3, {0}, {1}));
    REQUIRE(refused(kHighsInf, kHighsInf, {0}, {1}));
    REQUIRE(in->addLazyRow(0, 3, 1, nullptr, nullptr) == HighsStatus::kError);
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(called);
  // No row was added
  REQUIRE(highs.getInfo().objective_function_value == 8);
}

TEST_CASE("lazy-rows-with-more-decimals-than-the-file", "[highs_lazy_rows]") {
  // The reader rounds 0.1, 0.3 and 0.7, so the search counts in tenths there.
  // The coefficients of the lazy rows are no whole numbers of tenths, and HiGHS
  // ended "Infeasible". The case mip-sum-with-more-decimals-than-the-file has
  // the same rows, and finds the optimum of 1794 by enumeration
  const std::string filename =
      Catch::getResultCapture().getCurrentTestName() + ".mps";
  FILE* file = fopen(filename.c_str(), "w");
  fprintf(file,
          "NAME m\nROWS\n N obj\n G r2\nCOLUMNS\n M 'MARKER' 'INTORG'\n"
          " x0 obj 3\n x0 r2 0.3\n x1 obj 17\n x1 r2 0.7\n"
          " x2 obj 11\n x2 r2 0.3\n x3 obj 13\n x3 r2 0.1\n"
          " M 'MARKER' 'INTEND'\nRHS\n RHS r2 52.8\nBOUNDS\n"
          " PL BND x0\n PL BND x1\n PL BND x2\n PL BND x3\nENDATA\n");
  fclose(file);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
  std::remove(filename.c_str());
  highs.setCallback([](int type, const std::string&,
                       const HighsCallbackOutput* out, HighsCallbackInput* in,
                       void*) {
    if (type != kCallbackMipDefineLazyConstraints) return;
    const HighsInt index[] = {0, 1, 2, 3};
    const double value[2][4] = {{0.375, 0.125, 0.875, 1.375},
                                {2.75, 2.25, 2.75, 0.875}};
    const double side[] = {106.5, 294.625};
    for (int i = 0; i != 2; ++i) {
      double activity = 0;
      for (int j = 0; j != 4; ++j)
        activity += value[i][j] * out->mip_solution[j];
      if (std::fabs(activity - side[i]) > 1e-6)
        in->addLazyRow(side[i], side[i], 4, index, value[i]);
    }
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value - 1794) < 1e-5);
}

static void atMostThree(int type, const char*, const HighsCallbackDataOut* out,
                        HighsCallbackDataIn* in, void*) {
  const HighsInt index[2] = {0, 1};
  const double value[2] = {1, 1};
  if (type == kHighsCallbackMipDefineLazyConstraints &&
      out->mip_solution[0] + out->mip_solution[1] > 3.5)
    Highs_addCallbackLazyRow(in, -kHighsInf, 3, 2, index, value);
}

TEST_CASE("lazy-rows-c-api", "[highs_lazy_rows]") {
  Highs highs;
  passSmallMip(highs);
  void* c_highs = &highs;
  Highs_setCallback(c_highs, atMostThree, nullptr);
  Highs_startCallback(c_highs, kHighsCallbackMipDefineLazyConstraints);
  REQUIRE(Highs_run(c_highs) == kHighsStatusOk);
  REQUIRE(highs.getInfo().objective_function_value == 3);
  REQUIRE(Highs_addCallbackLazyRow(nullptr, 0, 1, 0, nullptr, nullptr) ==
          kHighsStatusError);
}

TEST_CASE("lazy-rows-callback-throws", "[highs_lazy_rows]") {
  Highs highs;
  passSmallMip(highs);
  highs.setOptionValue("mip_small_tree", false);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_max_nodes", 100);
  int num_calls = 0;
  highs.setCallback([&](int, const std::string&, const HighsCallbackOutput*,
                        HighsCallbackInput* in, void*) {
    if (++num_calls == 2) throw std::runtime_error("from the user");
    const HighsInt index[2] = {0, 1};
    const double value[2] = {1, 1};
    in->addLazyRow(-kHighsInf, 3, 2, index, value);
  });
  highs.startCallback(kCallbackMipDefineLazyConstraints);
  REQUIRE(highs.run() == HighsStatus::kError);
  REQUIRE(num_calls == 2);
  // The nodes of the first solve are no longer taken off
  REQUIRE(highs.getOptions().mip_max_nodes == 100);
}
