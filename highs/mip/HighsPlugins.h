/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsPlugins.h
 * @brief The parts of the MIP solver that it finds in a list, by name
 */

#ifndef MIP_HIGHS_PLUGINS_H_
#define MIP_HIGHS_PLUGINS_H_

#include <memory>
#include <string>
#include <vector>

#include "mip/HighsSeparator.h"

struct HighsSeparatorInfo {
  std::string name;
  bool on;  // unless the option mip_plugins says otherwise
  /// Makes one for a root node, or for the nodes that a worker takes from the
  /// queue. Null if the separator doesn't run there
  std::unique_ptr<HighsSeparator> (*make)(const HighsMipSolver& mipsolver,
                                          bool atNodes);
};

struct HighsPlugins {
  std::vector<HighsSeparatorInfo> separators;  // in the order in which they run
};

const HighsPlugins& highsPlugins();

/// Whether a part is on. The option holds names, separated by commas, and a
/// minus sign before one switches it off. The last one that names the part
/// decides
bool pluginIsOn(const std::string& name, bool on, const std::string& option);

/// The first name in the option that no part has, or an empty string
std::string unknownPlugin(const std::string& option);

#endif
