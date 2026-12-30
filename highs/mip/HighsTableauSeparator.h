/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsTableauSeparator.h
 * @brief Class for separating cuts from the LP tableaux rows
 *
 */

#ifndef MIP_HIGHS_TABLEAU_SEPARATOR_H_
#define MIP_HIGHS_TABLEAU_SEPARATOR_H_

#include <array>
#include <cstdint>
#include <vector>

#include "mip/HighsRowTeam.h"
#include "mip/HighsSeparator.h"

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
class HighsTableauSeparator : public HighsSeparator {
 private:
  int64_t numTries;
  HighsRowTeam::Pace pace;

  // What came of the rows that were tried for cuts, by their place in a call:
  // the best row, the second, the next 2, the next 4 and so on
  struct Places {
    int64_t numTried = 0;
    int64_t numTaken = 0;
  };
  std::array<Places, 32> places;
  int64_t numRows = 0;
  int64_t rowWork = 0;
  // The rounds of separation in which rows were tried, with all that they do
  int64_t numRoundCuts = 0;
  int64_t roundWork = 0;

  // The last call: for each row that it tried, the id of the next cut at the
  // time, and the same for the end. And the work of its rows
  std::vector<uint64_t> cutIds;
  int64_t callWork = 0;

  size_t mostRows() const;

 public:
  void separateLpSolution(HighsLpRelaxation& lpRelaxation,
                          HighsLpAggregator& lpAggregator,
                          HighsTransformedLp& transLp,
                          HighsCutPool& cutpool) override;

  void cutsTaken(const HighsCutPool& cutpool,
                 const HighsCutSet& cutset) override;

  void roundEnded(int64_t numCuts, int64_t work) override;

  HighsTableauSeparator(const HighsMipSolver& mipsolver)
      : HighsSeparator(mipsolver, kTableauSepaString), numTries(0) {}
};

#endif
