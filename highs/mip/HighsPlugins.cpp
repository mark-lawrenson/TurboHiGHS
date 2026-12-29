/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsPlugins.h"

#include "mip/HighsMachineSchedSeparator.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsModkSeparator.h"
#include "mip/HighsNetworkCutSeparator.h"
#include "mip/HighsPathSeparator.h"
#include "mip/HighsSubtourSeparator.h"
#include "mip/HighsTableauSeparator.h"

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
        {"subtour", atMainRoot<HighsSubtourSeparator>},
        {"tableau", everywhere<HighsTableauSeparator>},
        {"path", everywhere<HighsPathSeparator>},
        {"mod_k", modk},
        {"machine_scheduling", everywhere<HighsMachineSchedSeparator>},
        {"network", atMainRoot<HighsNetworkCutSeparator>},
    };
    return list;
  }();
  return plugins;
}
