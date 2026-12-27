/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsRootNode.h
 * @brief What the MIP solver does at the root node, as a list of steps
 */
#ifndef MIP_HIGHS_ROOT_NODE_H_
#define MIP_HIGHS_ROOT_NODE_H_

#include <functional>
#include <memory>
#include <vector>

#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsSeparation.h"
#include "mip/MipTimer.h"

class HighsMipWorker;
class HighsSearchPolicy;

// Solves the LP of the root, adds cuts and looks for solutions. In the end the
// root is in the node queue, unless the model is settled or a limit is reached.
// The list of steps is in run(). What the tree search needs from the root is in
// HighsMipSolverData.
class HighsRootNode {
 public:
  HighsRootNode(HighsMipSolver& mipsolver, HighsMipWorker& worker);

  void run();
  // Only the first LP, without cuts. It keeps its solution and its basis
  HighsLpRelaxation::Status runFirstLp();

 private:
  // What follows a step: the next one, the first one again, since the model has
  // been presolved once more, or nothing
  enum class Next { kStep, kRestart, kNothing };
  using Step = Next (HighsRootNode::*)();

  Next begin();
  Next solveFirstLp();
  Next addEarlierCuts();
  Next roundFirstLp();
  Next restartBeforeCuts();
  Next separate();
  Next roundLastLp();
  Next solveProvenSubMip();
  Next roundToCentre();
  Next endCuts();
  Next solveSubMips();
  Next useNewBounds();
  Next restartAfterCuts();
  Next openTree();

  void loadLp();

  HighsMipSolver& mipsolver;
  HighsMipSolverData* const mipdata_;
  const HighsOptions* const options_mip_;
  HighsProfiling* const profiling_;
  HighsMipWorker& worker;
  const HighsSearchPolicy* const policy;

  // What runs beside the steps on other threads. An exception destroys the
  // group first, which waits for the task that writes the symmetries
  std::unique_ptr<HighsMipSolverData::SymmetryDetectionData> symData;
  highs::parallel::TaskGroup tg;
  const bool withCentre;
  const bool withLanes;

  HighsLpRelaxation::Status status = HighsLpRelaxation::Status::kNotSet;

  // The rounds of cuts since the last restart
  std::unique_ptr<HighsSeparation> sepa;
  HighsInt maxSepaRounds;
  HighsInt nseparounds = 0;
  HighsInt stall = 0;  // -1 if they ended for a restart

  // How the rounds move the LP solution away from the first one
  std::vector<double> avgdirection;
  std::vector<double> curdirection;
  double smoothprogress = 0.0;

  // These return false if the root is settled, or if a limit is reached
  bool solveLp(HighsInt clock = kMipClockEvaluateRootLp);
  // With one more round of cuts if there are new global bounds
  bool solveLpAndSeparate(HighsInt clock);
  bool roundOfCuts(HighsInt& ncuts);
  bool roundCentre(HighsInt finish_clock, HighsInt rounding_clock);

  void measureProgress();
  bool centreIsMissing() const {
    return withCentre && !mipdata_->analyticCenterComputed;
  }

  // At a loose gap the bound after the cuts often proves a good solution, and a
  // small sub-MIP can find one, a RENS with more columns fixed. The root only
  // waits for the analytic centre if that has failed
  bool triesProvenSubMip() const;

  // The threads that the main thread and the tasks of the root leave idle
  HighsInt numIdle() const;
  // Does a part of the root's work with lanes on the idle threads. Returns
  // whether they have brought a better incumbent
  bool beside(const std::function<void()>& work);

  // Asked where the search would start the root again
  bool restartAllowed(double fixing_rate) const;
  Next restart(double fixing_rate);
  // Ends the root if the solve has to start over from the original model
  bool startsOver();

  void queryExternalSolution(ExternalMipSolutionQueryOrigin origin) const;
  void stopClock();
};

#endif
