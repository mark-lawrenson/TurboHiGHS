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
  /// Makes one for a root node, or for the nodes that a worker takes from the
  /// queue. Null if the separator doesn't run there
  std::unique_ptr<HighsSeparator> (*make)(const HighsMipSolver& mipsolver,
                                          bool atNodes);
};

struct HighsPlugins {
  std::vector<HighsSeparatorInfo> separators;  // in the order in which they run
};

const HighsPlugins& highsPlugins();

#endif
