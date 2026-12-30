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

#include "lp_data/HighsOptions.h"
#include "mip/HighsPrimalHeuristics.h"
#include "mip/HighsSeparator.h"

struct HighsSeparatorInfo {
  std::string name;
  bool on;  // unless the option mip_plugins says otherwise
  /// Makes one for a root node, or for the nodes that a worker takes from the
  /// queue. Null if the separator doesn't run there
  std::unique_ptr<HighsSeparator> (*make)(const HighsMipSolver& mipsolver,
                                          bool atNodes);
  /// It needs the model as the user wrote it. So as long as it is on, a model
  /// of independent parts is solved as a whole
  bool whole_model;
};

struct HighsHeuristicInfo {
  std::string name;
  void (HighsPrimalHeuristics::*run)(HighsMipWorker& worker,
                                     const std::vector<double>& relaxationsol);
  /// The option that says whether it is on, unless mip_plugins says otherwise.
  /// One without an option is on
  bool HighsOptionsStruct::*option;
};

struct HighsPlugins {
  std::vector<HighsSeparatorInfo> separators;  // in the order in which they run
  std::vector<HighsHeuristicInfo> heuristics;  // which the search runs by name
};

const HighsPlugins& highsPlugins();

/// Each folder in plugins/ that has a .cpp file defines this function once,
/// with the name of the folder. It adds the parts of the plug-in to the lists
#define HIGHS_PLUGIN(name)                        \
  void highsPlugin_##name(HighsPlugins& plugins); \
  void highsPlugin_##name(HighsPlugins& plugins)

/// Whether a part is on. The option holds names, separated by commas, and a
/// minus sign before one switches it off. The last one that names the part
/// decides
bool pluginIsOn(const std::string& name, bool on, const std::string& option);

std::vector<std::string> pluginNames();

/// The first name in the option that no part has, or an empty string
std::string unknownPlugin(const std::string& option);

#endif
