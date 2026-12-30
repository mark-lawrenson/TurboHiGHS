/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsSeparator.h
 * @brief Base class for separators
 *
 */

#ifndef MIP_HIGHS_SEPARATOR_H_
#define MIP_HIGHS_SEPARATOR_H_

#include <cstdint>
#include <string>

#include "util/HighsType.h"

const std::string kImplboundSepaString = "Separation: Implied bounds";
const std::string kCliqueSepaString = "Separation: Clique";
const std::string kTableauSepaString = "Separation: Tableau";
const std::string kPathAggrSepaString = "Separation: Path aggregation";
const std::string kModKSepaString = "Separation: Mod-k";
const std::string kMachineSchedSepaString =
    "Separation: Single Machine Scheduling";
const std::string kSubtourSepaString = "Separation: Subtour";

class HighsLpRelaxation;
class HighsTransformedLp;
class HighsCutPool;
class HighsLpAggregator;
class HighsMipSolver;
class HighsRowTeam;
struct HighsCutSet;

/// Finds cuts: rows that hold for every solution better than the incumbent and
/// that the LP solution violates. It adds them to the pool, which chooses those
/// that go into the LP.
///
/// HighsPlugins.cpp lists all separators. An object serves one root node, or
/// the nodes that one worker takes from the queue, so it can keep what it
/// learns about the model. A round calls separateFirst and then
/// separateLpSolution, and a separator overrides the one that it needs.
class HighsSeparator {
 private:
  HighsInt numCutsFound;
  HighsInt numCalls;
  int clockIndex;

 protected:
  HighsRowTeam* rowTeam = nullptr;

 public:
  HighsSeparator(const HighsMipSolver& mipsolver, const std::string& name);

  /// For rows that say something about the whole model, which no row of the LP
  /// does. Called again after each solve of the LP with the new rows, up to 100
  /// times, until it returns false because it found no violated row. All other
  /// separators then work on an LP that has these rows
  virtual bool separateFirst(const HighsLpRelaxation& lpRelaxation,
                             HighsCutPool& cutpool) {
    return false;
  }

  /// For rows that follow from those of the LP. Called once a round
  virtual void separateLpSolution(HighsLpRelaxation& lpRelaxation,
                                  HighsLpAggregator& lpAggregator,
                                  HighsTransformedLp& transLp,
                                  HighsCutPool& cutpool) {}

  /// The cuts of all separators that go into the LP, told each time that the
  /// pool has chosen some. With them a separator can learn which of its own are
  /// worth their time
  virtual void cutsTaken(const HighsCutPool& cutpool,
                         const HighsCutSet& cutset) {}

  /// The end of a round: how many cuts went into the LP in it, and what all of
  /// it cost on the work clock
  virtual void roundEnded(int64_t numCuts, int64_t work) {}

  void run(HighsLpRelaxation& lpRelaxation, HighsLpAggregator& lpAggregator,
           HighsTransformedLp& transLp, HighsCutPool& cutpool);

  /// The threads without work that can take rows ahead of it. A separator may
  /// leave them alone
  void setRowTeam(HighsRowTeam* team) { rowTeam = team; }

  HighsInt getNumCutsFound() const { return numCutsFound; }

  HighsInt getNumCalls() const { return numCalls; }

  HighsInt getClockIndex() const { return clockIndex; }

  virtual ~HighsSeparator() {}
};

#endif
