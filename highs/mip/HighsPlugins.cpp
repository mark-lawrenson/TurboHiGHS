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
        {"subtour", true, atMainRoot<HighsSubtourSeparator>},
        {"tableau", true, everywhere<HighsTableauSeparator>},
        {"path", true, everywhere<HighsPathSeparator>},
        {"mod_k", true, modk},
        {"machine_scheduling", true, everywhere<HighsMachineSchedSeparator>},
        {"network", true, atMainRoot<HighsNetworkCutSeparator>},
    };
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

std::string unknownPlugin(const std::string& option) {
  const std::vector<HighsSeparatorInfo>& known = highsPlugins().separators;
  for (const auto& named : switches(option))
    if (std::none_of(known.begin(), known.end(),
                     [&](const HighsSeparatorInfo& info) {
                       return info.name == named.first;
                     }))
      return named.first;
  return "";
}
