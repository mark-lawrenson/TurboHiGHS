#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsPlugins.h"
#include "parallel/HighsParallel.h"
#include "presolve/HPresolve.h"
#include "util/HighsRandom.h"

const bool dev_run = false;

// A small model that has a solution, with all that presolve removes: fixed,
// doubled and interchangeable columns, columns without bounds or in one row
// alone, and equations. It has a block of columns num_copy times, each with
// rows of its own, and all copies share the first rows
static HighsLp drawModel(HighsRandom& random, const HighsInt num_copy) {
  HighsLp lp;
  const HighsInt num_shared = random.integer(1, 5);
  const HighsInt num_own = random.integer(2, 5);
  std::vector<double> activity(num_shared + num_own, 0);
  std::vector<std::vector<double>> block;
  auto addCol = [&](double cost, double upper, bool integral,
                    const std::vector<double>& entries) {
    const double value = random.integer(4);
    for (HighsInt i = 0; i < num_shared + num_own; i++)
      activity[i] += entries[i] * value * (i < num_shared ? num_copy : 1);
    block.push_back(entries);
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(random.integer(6) ? 0 : -kHighsInf);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(integral ? HighsVarType::kInteger
                                       : HighsVarType::kContinuous);
  };
  const HighsInt num_drawn = random.integer(3, 12 / num_copy + 2);
  for (HighsInt j = 0; j < num_drawn; j++) {
    std::vector<double> entries(num_shared + num_own, 0);
    for (HighsInt k = random.integer(1, 4); k > 0; k--) {
      const HighsInt i = random.integer(num_shared + num_own);
      // integer columns are only merged if their own rows are a network
      entries[i] = num_copy == 1 || i < num_shared ? random.integer(-3, 4)
                                                   : 1 - 2 * random.integer(2);
    }
    const double cost = random.integer(-2, 5);
    const double upper = random.integer(3) ? 3 + random.integer(5) : kHighsInf;
    const bool integral = random.integer(2);
    addCol(cost, upper, integral, entries);
    if (random.integer(5) == 0) {
      const double scale = random.integer(1, 3);
      for (double& entry : entries) entry *= scale;
      addCol(scale * cost, upper, integral, entries);
    }
  }

  std::vector<double> lower, upper;
  for (double value : activity) {
    const HighsInt kind = random.integer(3);
    lower.push_back(kind == 0 ? -kHighsInf : value);
    upper.push_back(kind == 1 ? kHighsInf : value);
  }
  const HighsInt num_block = static_cast<HighsInt>(block.size());
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt copy = 0; copy < num_copy; copy++) {
    for (HighsInt i = copy ? num_shared : 0; i < num_shared + num_own; i++) {
      lp.row_lower_.push_back(lower[i]);
      lp.row_upper_.push_back(upper[i]);
    }
    for (HighsInt j = 0; j < num_block; j++) {
      if (copy) {
        lp.col_cost_.push_back(lp.col_cost_[j]);
        lp.col_lower_.push_back(lp.col_lower_[j]);
        lp.col_upper_.push_back(lp.col_upper_[j]);
        lp.integrality_.push_back(lp.integrality_[j]);
      }
      for (HighsInt i = 0; i < num_shared + num_own; i++) {
        if (block[j][i] == 0) continue;
        lp.a_matrix_.index_.push_back(i < num_shared ? i : i + copy * num_own);
        lp.a_matrix_.value_.push_back(block[j][i]);
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    }
  }
  lp.num_col_ = num_copy * num_block;
  lp.num_row_ = num_shared + num_copy * num_own;
  lp.setMatrixDimensions();
  return lp;
}

TEST_CASE("row-to-presolved-space", "[highs_test_plugins]") {
  // A row in the user's columns and its translation have to say the same about
  // every point of the presolved model, whether the point satisfies them or not
  highs::parallel::initialize_scheduler(1);
  HighsRandom random(1);
  HighsInt num_told = 0;
  HighsInt num_untold = 0;
  for (HighsInt draw = 0; draw < 3000; draw++) {
    const HighsInt num_copy = random.integer(2) ? 1 : random.integer(2, 4);
    const HighsLp lp = drawModel(random, num_copy);
    const HighsInt num_block = lp.num_col_ / num_copy;
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution none;
    HighsProfiling profiling;
    HighsMipSolver mipsolver(callback, options, highs.getLp(), none);
    mipsolver.timer_.start();
    profiling.initialize(mipsolver.timer_, true, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_.reset(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->init();
    mipsolver.mipdata_->mergeColumns = true;
    mipsolver.mipdata_->setupDomainPropagation();
    presolve::HighsPostsolveStack& stack = mipsolver.mipdata_->postSolveStack;
    presolve::HPresolve presolve;
    presolve.setInput(mipsolver, -1);
    REQUIRE(presolve.okSetupPresolveDataStructures());
    if (presolve.run(stack) != HighsModelStatus::kNotset) continue;
    // the solver would start again from the original model
    if (presolve.aggregatorLostSymmetry()) continue;
    const HighsLp& presolved = *mipsolver.model_;

    for (HighsInt k = 0; k < 20; k++) {
      std::map<HighsInt, double> row;
      // half of the rows treat all copies alike
      const bool alike = random.integer(2);
      for (HighsInt i = random.integer(1, 4); i > 0; i--) {
        const HighsInt col = random.integer(num_block);
        const HighsInt copy = random.integer(num_copy);
        const double coef = random.integer(1, 8) - 4.5;
        for (HighsInt c = 0; c < num_copy; c++)
          if (alike || c == copy) row[col + c * num_block] = coef;
      }
      std::vector<HighsInt> index;
      std::vector<double> value;
      for (const auto& entry : row) {
        index.push_back(entry.first);
        value.push_back(entry.second);
      }
      const double given = random.integer(-5, 6);
      double upper = given;
      if (!stack.transformRowToPresolvedSpace(index, value, upper)) {
        ++num_untold;
        continue;
      }
      ++num_told;
      std::vector<double> x(presolved.num_col_);
      for (HighsInt col = 0; col < presolved.num_col_; col++) {
        const bool integral =
            presolved.integrality_[col] != HighsVarType::kContinuous;
        const double lower = std::max(presolved.col_lower_[col], -10.0);
        const double most = std::min(presolved.col_upper_[col], lower + 10);
        x[col] = lower + random.fraction() * (most - lower);
        if (integral)
          x[col] = std::min(std::max(std::round(x[col]), lower), most);
      }
      double left = -upper;
      double size = std::fabs(upper);
      for (size_t i = 0; i < index.size(); i++) {
        left += value[i] * x[index[i]];
        size += std::fabs(value[i] * x[index[i]]);
      }
      HighsSolution solution;
      solution.col_value = x;
      solution.value_valid = true;
      stack.undoPrimal(options, solution);
      double expected = -given;
      for (const auto& entry : row)
        expected += entry.second * solution.col_value[entry.first];
      CAPTURE(draw, k, left, expected);
      REQUIRE(std::fabs(left - expected) <= 1e-9 * (1 + size));
    }
  }
  if (dev_run) printf("%d rows told, %d not\n", int(num_told), int(num_untold));
  REQUIRE(num_told > num_untold);
  HighsTaskExecutor::shutdown(true);
}

// Solves the model, and tests the cuts in the log one by one: no solution that
// costs no more than the cutoff may violate one. A solver without cuts looks
// for a solution that does. If a plug-in is given, tests only its cuts, which
// have to hold at any cost. Returns the number of different cuts from each
// source
static std::map<std::string, HighsInt> testCuts(
    const HighsLp& lp, const std::string& plugins, const double objective,
    const std::string& plugin = "") {
  const std::string file_name = "TestPlugins.cuts";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_plugins", plugins);
  highs.setOptionValue("mip_cut_log_file", file_name);
  highs.setOptionValue("mip_small_tree", false);  // it adds no cuts
  if (plugin.empty()) {
    // These can cut off solutions on purpose, as HighsCutLog says
    highs.setOptionValue("presolve_rule_off", 1 << kPresolveRuleDualFixProbing);
    highs.setOptionValue("mip_detect_symmetry", false);
  }
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(highs.getInfo().objective_function_value - objective) <
          1e-6 * (1 + std::fabs(objective)));

  std::map<std::string, HighsInt> num_cut;
  std::set<std::string> seen;
  HighsLp model;
  std::ifstream file(file_name);
  REQUIRE(file.good());
  std::string line;
  auto readEntries = [](std::istream& words, std::vector<HighsInt>& index,
                        std::vector<double>& value) {
    std::string word;
    while (words >> word) {
      const size_t colon = word.find(':');
      index.push_back(std::stoi(word.substr(0, colon)));
      value.push_back(std::stod(word.substr(colon + 1)));
    }
  };
  auto readNumber = [](std::istream& words) {
    std::string word;
    words >> word;
    return std::stod(word);
  };
  while (std::getline(file, line)) {
    std::istringstream words(line);
    char kind;
    words >> kind;
    if (kind == 'M') {
      model.clear();
      model.a_matrix_.format_ = MatrixFormat::kRowwise;
      seen.clear();
      words >> model.num_col_ >> model.num_row_;
    } else if (kind == 'J') {
      model.col_lower_.push_back(readNumber(words));
      model.col_upper_.push_back(readNumber(words));
      model.integrality_.push_back(readNumber(words) != 0
                                       ? HighsVarType::kInteger
                                       : HighsVarType::kContinuous);
      model.col_cost_.push_back(readNumber(words));
    } else if (kind == 'R') {
      model.row_lower_.push_back(readNumber(words));
      model.row_upper_.push_back(readNumber(words));
      readEntries(words, model.a_matrix_.index_, model.a_matrix_.value_);
      model.a_matrix_.start_.push_back(model.a_matrix_.index_.size());
    } else {
      REQUIRE(kind == 'C');
      std::string source;
      words >> source;
      const double cutoff = readNumber(words);
      const double upper = readNumber(words);
      std::vector<HighsInt> index;
      std::vector<double> value;
      readEntries(words, index, value);
      if (!seen.insert(line).second) continue;
      num_cut[source]++;
      if (!plugin.empty() && source != plugin) continue;
      if (!plugin.empty()) REQUIRE(cutoff == kHighsInf);

      HighsLp ask = model;
      ask.setMatrixDimensions();
      ask.sense_ = ObjSense::kMaximize;
      ask.col_cost_.assign(ask.num_col_, 0);
      double size = 1 + std::fabs(upper);
      for (size_t i = 0; i < index.size(); i++) {
        ask.col_cost_[index[i]] = value[i];
        size += std::fabs(value[i]);
      }
      Highs judge;
      judge.setOptionValue("output_flag", dev_run);
      judge.setOptionValue("mip_root_sepa_rounds_factor", 0.0);
      judge.setOptionValue("mip_allow_cut_separation_at_nodes", false);
      REQUIRE(judge.passModel(ask) == HighsStatus::kOk);
      if (cutoff < kHighsInf) {
        std::vector<HighsInt> cost_index;
        std::vector<double> cost_value;
        for (HighsInt col = 0; col < model.num_col_; col++) {
          if (model.col_cost_[col] == 0) continue;
          cost_index.push_back(col);
          cost_value.push_back(model.col_cost_[col]);
        }
        REQUIRE(judge.addRow(-kHighsInf, cutoff,
                             static_cast<HighsInt>(cost_index.size()),
                             cost_index.data(),
                             cost_value.data()) == HighsStatus::kOk);
      }
      REQUIRE(judge.run() == HighsStatus::kOk);
      if (judge.getModelStatus() == HighsModelStatus::kInfeasible) continue;
      CAPTURE(line);
      REQUIRE(judge.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(judge.getInfo().objective_function_value <= upper + 1e-5 * size);
    }
  }
  file.close();
  std::remove(file_name.c_str());
  return num_cut;
}

TEST_CASE("cuts-in-log-hold", "[highs_test_plugins]") {
  // Binary columns in rows of a few kinds, so that all separators for general
  // models find something
  HighsRandom random(1);
  std::map<std::string, HighsInt> num_cut;
  for (HighsInt draw = 0; draw < 6; draw++) {
    HighsLp lp;
    lp.num_col_ = 14;
    lp.num_row_ = 8;
    lp.sense_ = ObjSense::kMaximize;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0};
    for (HighsInt col = 0; col < lp.num_col_; col++)
      lp.col_cost_.push_back(random.integer(5, 30));
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.col_upper_.assign(lp.num_col_, 1);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    for (HighsInt row = 0; row < lp.num_row_; row++) {
      const bool knapsack = row < 3;
      double sum = 0;
      for (HighsInt col = 0; col < lp.num_col_; col++) {
        if (!knapsack && random.integer(3)) continue;
        const double weight = knapsack ? random.integer(5, 40) : 1;
        lp.a_matrix_.index_.push_back(col);
        lp.a_matrix_.value_.push_back(weight);
        sum += weight;
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
      lp.row_lower_.push_back(-kHighsInf);
      lp.row_upper_.push_back(std::floor(knapsack ? sum / 2 : sum / 3 + 1));
    }
    lp.setMatrixDimensions();

    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const double objective = highs.getInfo().objective_function_value;
    for (const auto& source : testCuts(lp, "", objective))
      num_cut[source.first] += source.second;
    // Without two of the separators the log has no cuts of theirs
    const auto fewer = testCuts(lp, "-tableau, -mod_k", objective);
    REQUIRE(fewer.count("tableau") + fewer.count("mod_k") == 0);
  }
  if (dev_run)
    for (const auto& source : num_cut)
      printf("%s: %d cuts\n", source.first.c_str(), int(source.second));
  REQUIRE(num_cut["tableau"] > 0);
  REQUIRE(num_cut["mod_k"] > 0);
  REQUIRE(num_cut["path"] > 0);
}

// Each pair of n places has a binary column for the arc between them, and a
// price. A tour also has a time for each place, which a big-M keeps in order. A
// network has a flow on each arc instead, from the first place to all others
static HighsLp drawArcs(HighsRandom& random, const HighsInt n,
                        const bool tour) {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  auto addCol = [&](double cost, double upper, HighsVarType type) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(type);
    return lp.num_col_++;
  };
  using Entries = std::vector<std::pair<HighsInt, double>>;
  auto addRow = [&](const Entries& entries, double lower, double upper) {
    for (const auto& entry : entries) {
      lp.a_matrix_.index_.push_back(entry.first);
      lp.a_matrix_.value_.push_back(entry.second);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    lp.row_lower_.push_back(lower);
    lp.row_upper_.push_back(upper);
    lp.num_row_++;
  };
  std::vector<HighsInt> time;
  for (HighsInt i = 0; tour && i < n; i++)
    time.push_back(addCol(0, n - 1, HighsVarType::kContinuous));
  std::vector<Entries> in(n), out(n), flow(n);
  for (HighsInt i = 0; i < n; i++) {
    for (HighsInt j = 0; j < n; j++) {
      if (i == j) continue;
      const HighsInt arc =
          addCol(random.integer(1, 400), 1, HighsVarType::kInteger);
      if (tour) {
        out[i].emplace_back(arc, 1);
        in[j].emplace_back(arc, 1);
        if (j != 0)
          addRow({{time[i], 1}, {time[j], -1}, {arc, n}}, -kHighsInf, n - 1);
      } else {
        const HighsInt goods =
            addCol(random.integer(1, 4), kHighsInf, HighsVarType::kContinuous);
        flow[i].emplace_back(goods, -1);
        flow[j].emplace_back(goods, 1);
        addRow({{goods, 1}, {arc, -random.integer(12, 20)}}, -kHighsInf, 0);
      }
    }
  }
  for (HighsInt i = 0; i < n; i++) {
    if (tour) {
      addRow(in[i], 1, 1);
      addRow(out[i], 1, 1);
    } else if (i != 0) {
      const double demand = random.integer(2, 7);
      addRow(flow[i], demand, demand);
    }
  }
  lp.setMatrixDimensions();
  return lp;
}

TEST_CASE("root-separators-without-rounds", "[highs_test_plugins]") {
  // Subtour and network rows are for the root alone. If the option leaves no
  // rounds of cuts there, a single one still follows when a heuristic has
  // tightened bounds. By then the LP solution of the root is stored, which used
  // to keep these two out
  const std::string file_name = "TestPlugins.cuts";
  HighsTaskExecutor::shutdown(true);
  HighsRandom random(1);
  for (const bool tour : {true, false}) {
    HighsInt num_cut = 0;
    for (HighsInt draw = 0; draw < 10; draw++) {
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("threads", 1);
      highs.setOptionValue("mip_root_sepa_rounds_factor", 0.0);
      highs.setOptionValue("mip_cut_log_file", file_name);
      highs.setOptionValue("mip_small_tree", false);
      REQUIRE(highs.passModel(drawArcs(random, 6, tour)) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      std::ifstream file(file_name);
      REQUIRE(file.good());
      std::string line;
      while (std::getline(file, line))
        num_cut += line.find(tour ? "C subtour " : "C network ") == 0;
    }
    CAPTURE(tour);
    REQUIRE(num_cut > 0);
    if (dev_run) printf("%d cuts\n", int(num_cut));
  }
  std::remove(file_name.c_str());
  HighsTaskExecutor::shutdown(true);
}

TEST_CASE("plugin-models", "[highs_test_plugins]") {
  // A plug-in brings small models of all forms that it handles, with numbers
  // from 1. It has to find something in each, and all of it has to be right
  for (const HighsSeparatorInfo& info : highsPlugins().separators) {
    for (HighsInt k = 1;; k++) {
      const std::string file_name = std::string(HIGHS_DIR) + "/plugins/" +
                                    info.name + "/models/" + std::to_string(k) +
                                    ".mps";
      if (!std::ifstream(file_name).good()) break;
      CAPTURE(file_name);
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      REQUIRE(highs.setOptionValue("mip_plugins", "-" + info.name) ==
              HighsStatus::kOk);
      REQUIRE(highs.readModel(file_name) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      auto num_cut =
          testCuts(highs.getLp(), info.name,
                   highs.getInfo().objective_function_value, info.name);
      REQUIRE(num_cut[info.name] > 0);
    }
  }
}

TEST_CASE("plugin-names", "[highs_test_plugins]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_plugins", "path, -mod_k, -rens") ==
          HighsStatus::kOk);
  REQUIRE(highs.setOptionValue("mip_plugins", "path, -modk") ==
          HighsStatus::kError);
  REQUIRE(highs.setOptionValue("mip_plugins", "") == HighsStatus::kOk);
}
