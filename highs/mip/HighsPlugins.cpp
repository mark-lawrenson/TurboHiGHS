/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsPlugins.h"

#include <algorithm>
#include <sstream>
#include <utility>

#include "mip/HighsMachineSchedSeparator.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsModkSeparator.h"
#include "mip/HighsNetworkCutSeparator.h"
#include "mip/HighsPathSeparator.h"
#include "mip/HighsSubtourSeparator.h"
#include "mip/HighsTableauSeparator.h"
#include "util/stringutil.h"

// cmake writes this list from the folders in plugins/. Other builds have none
#ifdef HIGHS_PLUGIN_LIST_FILE
#include HIGHS_PLUGIN_LIST_FILE
#else
#define HIGHS_PLUGIN_LIST(use)
#endif

#define HIGHS_DECLARE_PLUGIN(name) HIGHS_PLUGIN(name);
HIGHS_PLUGIN_LIST(HIGHS_DECLARE_PLUGIN)

namespace {

using Separator = std::unique_ptr<HighsSeparator>;

template <typename T>
Separator everywhere(const HighsMipSolver& mipsolver, bool) {
  return Separator(new T(mipsolver));
}

// At the root of the main MIP, and not in sub-MIPs
template <typename T>
Separator atMainRoot(const HighsMipSolver& mipsolver, bool atNodes) {
  return Separator(atNodes || mipsolver.submip ? nullptr : new T(mipsolver));
}

// Mod-k cuts change the bound of a node round almost never once the node has
// branching bounds
Separator modk(const HighsMipSolver& mipsolver, bool atNodes) {
  return Separator(atNodes && mipsolver.options_mip_->mip_separation_by_yield
                       ? nullptr
                       : new HighsModkSeparator(mipsolver));
}

}  // namespace

const HighsPlugins& highsPlugins() {
  static const HighsPlugins plugins = [] {
    HighsPlugins list;
    list.separators = {
        {"subtour", true, atMainRoot<HighsSubtourSeparator>, false},
        {"tableau", true, everywhere<HighsTableauSeparator>, false},
        {"path", true, everywhere<HighsPathSeparator>, false},
        {"mod_k", true, modk, false},
        {"machine_scheduling", true, everywhere<HighsMachineSchedSeparator>,
         false},
        {"network", true, atMainRoot<HighsNetworkCutSeparator>, false},
    };
    list.heuristics = {
        {"zi_round", &HighsPrimalHeuristics::ziRound,
         &HighsOptionsStruct::mip_heuristic_run_zi_round},
        {"randomized_rounding", &HighsPrimalHeuristics::randomizedRounding,
         nullptr},
        {"shifting", &HighsPrimalHeuristics::shifting,
         &HighsOptionsStruct::mip_heuristic_run_shifting},
        {"central_rounding", &HighsPrimalHeuristics::centralRounding, nullptr},
        {"root_reduced_cost", &HighsPrimalHeuristics::rootReducedCost,
         &HighsOptionsStruct::mip_heuristic_run_root_reduced_cost},
        {"rens", &HighsPrimalHeuristics::RENS,
         &HighsOptionsStruct::mip_heuristic_run_rens},
        {"rins", &HighsPrimalHeuristics::RINS,
         &HighsOptionsStruct::mip_heuristic_run_rins},
        {"feasibility_pump", &HighsPrimalHeuristics::feasibilityPump, nullptr},
    };
#define HIGHS_ADD_PLUGIN(name) highsPlugin_##name(list);
    HIGHS_PLUGIN_LIST(HIGHS_ADD_PLUGIN)
    return list;
  }();
  return plugins;
}

// The names in the option, and whether each is switched on
static std::vector<std::pair<std::string, bool>> switches(
    const std::string& option) {
  std::vector<std::pair<std::string, bool>> list;
  std::istringstream words(option);
  std::string word;
  while (std::getline(words, word, ',')) {
    trim(word);
    if (word.empty()) continue;
    const bool on = word[0] != '-';
    list.emplace_back(on ? word : word.substr(1), on);
  }
  return list;
}

bool pluginIsOn(const std::string& name, bool on, const std::string& option) {
  for (const auto& named : switches(option))
    if (named.first == name) on = named.second;
  return on;
}

std::vector<std::string> pluginNames() {
  std::vector<std::string> names;
  for (const HighsSeparatorInfo& info : highsPlugins().separators)
    names.push_back(info.name);
  for (const HighsHeuristicInfo& info : highsPlugins().heuristics)
    names.push_back(info.name);
  return names;
}

std::string unknownPlugin(const std::string& option) {
  const std::vector<std::string> known = pluginNames();
  for (const auto& named : switches(option))
    if (std::find(known.begin(), known.end(), named.first) == known.end())
      return named.first;
  return "";
}
