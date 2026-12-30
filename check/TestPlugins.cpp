#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "parallel/HighsParallel.h"
#include "util/HighsRandom.h"

const bool dev_run = false;

// Solves the model, and tests the cuts in the log one by one: no solution that
// costs no more than the cutoff may violate one. A solver without cuts looks
// for a solution that does. Tests only the cuts of one source if it is given.
// Returns the number of different cuts from each source
static std::map<std::string, HighsInt> testCuts(const HighsLp& lp,
                                                const std::string& plugins,
                                                const double objective,
                                                const std::string& only = "") {
  const std::string file_name = "TestPlugins.cuts";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_plugins", plugins);
  highs.setOptionValue("mip_cut_log_file", file_name);
  highs.setOptionValue("mip_small_tree", false);  // it adds no cuts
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
      if (!only.empty() && source != only) continue;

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

TEST_CASE("plugin-names", "[highs_test_plugins]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_plugins", "path, -mod_k") ==
          HighsStatus::kOk);
  REQUIRE(highs.setOptionValue("mip_plugins", "path, -modk") ==
          HighsStatus::kError);
  REQUIRE(highs.setOptionValue("mip_plugins", "") == HighsStatus::kOk);
}
