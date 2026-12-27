/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsRootNode.h"

#include <algorithm>
#include <cmath>

#include "mip/HighsLanes.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsSearchControl.h"
#include "mip/MipTimer.h"
#include "util/HighsCDouble.h"

HighsRootNode::HighsRootNode(HighsMipSolver& mipsolver, HighsMipWorker& worker)
    : mipsolver(mipsolver),
      mipdata_(mipsolver.mipdata_.get()),
      options_mip_(mipsolver.options_mip_),
      profiling_(mipsolver.profiling_),
      worker(worker),
      policy(mipsolver.search_policy),
      // The analytic centre helps to find a first solution. With a cutoff that
      // is no longer the aim, so the root goes without it
      withCentre(options_mip_->mip_find_analytic_centre &&
                 mipdata_->upper_limit == kHighsInf),
      withLanes(options_mip_->mip_heuristic_run_lanes &&
                mipsolver.getMaxNumWorkers() > 1 &&
                (mipsolver.ownThreads() || mipsolver.simulatesThreads())),
      maxSepaRounds(mipsolver.submip ? 5 : kHighsIInf) {
  if (mipdata_->numRestarts == 0)
    maxSepaRounds =
        std::min(HighsInt(options_mip_->mip_root_sepa_rounds_factor *
                          std::sqrt(mipdata_->maxTreeSizeLog2)),
                 maxSepaRounds);
}

void HighsRootNode::run() {
  static constexpr Step kSteps[] = {
      &HighsRootNode::begin,              // loads the model
      &HighsRootNode::solveFirstLp,       // without cuts
      &HighsRootNode::addEarlierCuts,     // those from before a restart
      &HighsRootNode::roundFirstLp,       // to a first solution
      &HighsRootNode::restartBeforeCuts,  // if many columns are fixed
      &HighsRootNode::separate,           // rounds of cuts
      &HighsRootNode::roundLastLp,        // if an option asks for it
      &HighsRootNode::solveProvenSubMip,  // at a loose gap
      &HighsRootNode::roundToCentre,      // of all points of the LP
      &HighsRootNode::endCuts,            // hands them to a callback
      &HighsRootNode::solveSubMips,       // for better solutions
      &HighsRootNode::useNewBounds,       // for one more round of cuts
      &HighsRootNode::restartAfterCuts,   // if any column is fixed
      &HighsRootNode::openTree,           // with the root as its node
  };
  Next next;
  do {
    for (const Step step : kSteps) {
      next = (this->*step)();
      if (next != Next::kStep) break;
    }
    stopClock();
  } while (next == Next::kRestart);
  // Tasks that have not started are cancelled, an exception of a started one is
  // thrown here
  tg.cancel();
  tg.taskWait();
}

HighsRootNode::Next HighsRootNode::begin() {
  status = HighsLpRelaxation::Status::kNotSet;
  sepa.reset();
  nseparounds = 0;
  stall = 0;
  mipdata_->updateTelemetry();
  HighsSearchTelemetry& telemetry = mipdata_->telemetry;
  telemetry.root_passes.push_back({telemetry.path, mipdata_->num_nodes,
                                   mipdata_->total_lp_iterations,
                                   mipdata_->numintegercols});
  mipdata_->lanes.reset(
      withLanes ? new HighsLanes(mipsolver, mipsolver.getMaxNumWorkers())
                : nullptr);
  profiling_->start(kMipClockEvaluateRootNode0);

  if (mipdata_->detectSymmetries) {
    profiling_->start(kMipClockStartSymmetryDetection);
    mipdata_->startSymmetryDetection(tg, symData);
    profiling_->stop(kMipClockStartSymmetryDetection);
  }
  if (centreIsMissing()) {
    if (profiling_->mip_)
      highsLogUser(
          options_mip_->log_options, HighsLogType::kInfo,
          "MIP-Timing: %11.2g - starting analytic centre calculation\n",
          mipsolver.timer_.read());
    profiling_->start(kMipClockStartAnalyticCentreComputation);
    mipdata_->startAnalyticCenterComputation(tg);
    profiling_->stop(kMipClockStartAnalyticCentreComputation);
  }
  loadLp();
  return Next::kStep;
}

HighsLpRelaxation::Status HighsRootNode::runFirstLp() {
  loadLp();
  solveFirstLp();
  return status;
}

void HighsRootNode::loadLp() {
  HighsLpRelaxation& lp = mipdata_->getLp();
  lp.setIterationLimit();
  lp.loadModel();
  mipdata_->getDomain().clearChangedCols();
  lp.setObjectiveLimit(mipdata_->upper_limit);

  mipdata_->updateLowerBound(std::max(
      mipdata_->lower_bound, mipdata_->getDomain().getObjectiveLowerBound()));

  mipdata_->printDisplayLine();
  queryExternalSolution(kExternalMipSolutionQueryOriginEvaluateRootNode0);
}

HighsRootNode::Next HighsRootNode::solveFirstLp() {
  HighsLpRelaxation& lp = mipdata_->getLp();
  HighsBasis& firstrootbasis = mipdata_->firstrootbasis;
  // check if only root presolve is allowed
  if (firstrootbasis.valid)
    lp.getLpSolver().setBasis(firstrootbasis, "HighsRootNode::solveFirstLp");
  else if (options_mip_->mip_root_presolve_only)
    lp.getLpSolver().setOptionValue("presolve", kHighsOffString);
  else
    lp.getLpSolver().setOptionValue("presolve", kHighsOnString);
  if (options_mip_->highs_debug_level)
    lp.getLpSolver().setOptionValue("output_flag", options_mip_->output_flag);

  profiling_->start(kMipClockEvaluateRootLp);
  // The early search goes on while it has the only solution, or there is none.
  // The LP can start an interior point solve beside simplex, on one thread
  if (mipsolver.early_search_ &&
      (mipsolver.isBetter(mipsolver.early_solution_) ||
       !mipsolver.haveFeasibleSolution()))
    mipsolver.early_search_->beside(
        numIdle() - 1, [&]() { status = mipdata_->evaluateRootLp(worker); });
  else
    status = mipdata_->evaluateRootLp(worker);
  // From here on lanes can take the idle threads
  mipsolver.endEarlySearch();
  profiling_->stop(kMipClockEvaluateRootLp);
  if (mipdata_->numRestarts == 0)
    mipdata_->firstrootlpiters = mipdata_->total_lp_iterations;

  lp.getLpSolver().setOptionValue("output_flag", false);
  lp.getLpSolver().setOptionValue("presolve", kHighsOffString);
  lp.getLpSolver().setOptionValue("parallel", kHighsOffString);

  if (status == HighsLpRelaxation::Status::kInfeasible ||
      status == HighsLpRelaxation::Status::kUnbounded)
    return Next::kNothing;

  mipdata_->firstlpsol = lp.getSolution().col_value;
  mipdata_->firstlpsolobj = lp.getObjective();
  mipdata_->rootlpsolobj = mipdata_->firstlpsolobj;

  if (lp.getLpSolver().getBasis().valid && lp.numRows() == mipsolver.numRow())
    firstrootbasis = lp.getLpSolver().getBasis();
  else {
    // the root basis is later expected to be consistent for the model without
    // cuts so set it to the slack basis if the current basis already includes
    // cuts, e.g. due to a restart
    firstrootbasis.col_status.assign(mipsolver.numCol(),
                                     HighsBasisStatus::kNonbasic);
    firstrootbasis.row_status.assign(mipsolver.numRow(),
                                     HighsBasisStatus::kBasic);
    firstrootbasis.valid = true;
    firstrootbasis.useful = true;
  }
  return Next::kStep;
}

HighsRootNode::Next HighsRootNode::addEarlierCuts() {
  if (mipdata_->getCutPool().getNumCuts() == 0) return Next::kStep;
  assert(mipdata_->numRestarts != 0);
  HighsCutSet cutset;
  profiling_->start(kMipClockSeparateLpCuts);
  mipdata_->getCutPool().separateLpCutsAfterRestart(cutset);
  profiling_->stop(kMipClockSeparateLpCuts);
#ifdef HIGHS_DEBUGSOL
  for (HighsInt i = 0; i < cutset.numCuts(); ++i) {
    mipdata_->debugSolution.checkCut(
        cutset.ARindex_.data() + cutset.ARstart_[i],
        cutset.ARvalue_.data() + cutset.ARstart_[i],
        cutset.ARstart_[i + 1] - cutset.ARstart_[i], cutset.upper_[i]);
  }
#endif
  mipdata_->getLp().addCuts(cutset);
  const bool open = solveLp();
  mipdata_->getLp().removeObsoleteRows();
  return open ? Next::kStep : Next::kNothing;
}

HighsRootNode::Next HighsRootNode::roundFirstLp() {
  HighsPrimalHeuristics& heuristics = mipdata_->heuristics;
  mipdata_->getLp().setIterationLimit(mipdata_->rootLpIterationLimit());

  // make sure first line after solving root LP is printed
  mipdata_->last_disptime = -kHighsInf;
  mipdata_->disptime = 0;

  heuristics.run("zi_round", worker, mipdata_->firstlpsol);
  profiling_->start(kMipClockRandomizedRounding);
  heuristics.run("randomized_rounding", worker, mipdata_->firstlpsol);
  profiling_->stop(kMipClockRandomizedRounding);
  heuristics.run("shifting", worker, mipdata_->firstlpsol);
  heuristics.flushStatistics(mipsolver, worker);

  return solveLp() ? Next::kStep : Next::kNothing;
}

HighsRootNode::Next HighsRootNode::restartBeforeCuts() {
  mipdata_->rootlpsolobj = mipdata_->firstlpsolobj;
  mipdata_->removeFixedIndices();
  if (startsOver()) return Next::kNothing;
  if (!options_mip_->mip_allow_restart ||
      options_mip_->presolve == kHighsOffString)
    return Next::kStep;
  const double fixing_rate = mipdata_->percentageInactiveIntegers();
  if (fixing_rate >= options_mip_->mip_restart_root_fixing_rate &&
      restartAllowed(fixing_rate))
    return restart(fixing_rate);
  return Next::kStep;
}

HighsRootNode::Next HighsRootNode::separate() {
  HighsLpRelaxation& lp = mipdata_->getLp();
  if (profiling_->mip_) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - starting  separation\n",
                 mipsolver.timer_.read());
    fflush(stdout);
  }
  profiling_->start(kMipClockRootSeparation);
  avgdirection.assign(mipsolver.numCol(), 0.0);
  curdirection.assign(mipsolver.numCol(), 0.0);
  smoothprogress = 0.0;
  sepa.reset(new HighsSeparation(worker, false));
  sepa->setLpRelaxation(&lp);

  // The rounds measure progress from the first root LP solution, which a failed
  // first solve can leave without values
  while (lp.scaledOptimal(status) &&
         mipdata_->firstlpsol.size() ==
             static_cast<size_t>(mipsolver.numCol()) &&
         !lp.getFractionalIntegers().empty() &&
         stall < options_mip_->mip_root_sepa_stall_rounds) {
    mipdata_->printDisplayLine();

    if (mipdata_->checkLimits()) {
      profiling_->stop(kMipClockRootSeparation);
      return Next::kNothing;
    }

    if (nseparounds == maxSepaRounds) break;
    mipdata_->updateTelemetry();
    if (policy && !policy->rootCutRound(worker.searchView(), nseparounds))
      break;

    mipdata_->removeFixedIndices();

    if (!mipsolver.submip && options_mip_->presolve != kHighsOffString) {
      const double fixing_rate = mipdata_->percentageInactiveIntegers();
      if (fixing_rate >= options_mip_->mip_restart_root_fixing_rate &&
          restartAllowed(fixing_rate)) {
        stall = -1;
        break;
      }
    }

    ++nseparounds;
    HighsInt ncuts;
    bool open = roundOfCuts(ncuts);
    if (open && nseparounds >= 5 && !mipsolver.submip && centreIsMissing() &&
        !triesProvenSubMip())
      open = roundCentre(kMipClockRootSeparationFinishAnalyticCentreComputation,
                         kMipClockRootSeparationCentralRounding) &&
             solveLp(kMipClockRootSeparationEvaluateRootLp);
    if (!open) {
      profiling_->stop(kMipClockRootSeparation);
      return Next::kNothing;
    }

    // The progress can't be measured if the LP ended without a solution
    if (!lp.scaledOptimal(status)) break;
    measureProgress();

    mipdata_->rootlpsolobj = lp.getObjective();
    lp.setIterationLimit(mipdata_->rootLpIterationLimit());
    if (ncuts == 0) break;

    queryExternalSolution(kExternalMipSolutionQueryOriginEvaluateRootNode1);
  }
  profiling_->stop(kMipClockRootSeparation);
  if (profiling_->mip_) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed separation\n",
                 mipsolver.timer_.read());
    fflush(stdout);
  }

  lp.setIterationLimit();
  if (!solveLp()) return Next::kNothing;

  mipdata_->rootlpsol = lp.getLpSolver().getSolution().col_value;
  mipdata_->rootlpsolobj = lp.getObjective();
  lp.setIterationLimit(mipdata_->rootLpIterationLimit());
  return Next::kStep;
}

bool HighsRootNode::roundOfCuts(HighsInt& ncuts) {
  profiling_->start(kMipClockRootSeparationRound);
  bool settled = false;
  if (mipdata_->lanes)
    mipdata_->lanes->notePoint(nseparounds % mipsolver.getMaxNumWorkers(),
                               mipdata_->getLp().getSolution().col_value);
  const bool new_incumbent = beside([&]() {
    settled = mipdata_->rootSeparationRound(worker, *sepa, ncuts, status);
  });
  if (new_incumbent && !settled) {
    status = mipdata_->evaluateRootLp(worker);
    settled = status == HighsLpRelaxation::Status::kInfeasible;
  }
  profiling_->stop(kMipClockRootSeparationRound);
  return !settled;
}

// Whether the last round of cuts has moved the LP solution further from the
// first one than the rounds before it, or else one more stall
void HighsRootNode::measureProgress() {
  HighsLpRelaxation& lp = mipdata_->getLp();
  const std::vector<double>& firstlpsol = mipdata_->firstlpsol;
  const std::vector<double>& solvals = lp.getSolution().col_value;
  HighsCDouble sqrnorm = 0.0;
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    curdirection[i] = firstlpsol[i] - solvals[i];
    sqrnorm += curdirection[i] * curdirection[i];
  }
  // The cuts of a round can leave the LP solution where it was. That is no
  // progress, and must not become NaN: every comparison with it is false, so
  // no round would count as a stall any more
  const double scale = sqrnorm > 0 ? double(1.0 / sqrt(sqrnorm)) : 0.0;
  sqrnorm = 0.0;
  HighsCDouble dotproduct = 0.0;
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    avgdirection[i] = (scale * curdirection[i] - avgdirection[i]) / nseparounds;
    sqrnorm += avgdirection[i] * avgdirection[i];
    dotproduct += avgdirection[i] * curdirection[i];
  }
  const double progress =
      sqrnorm > 0 ? double(dotproduct / sqrt(sqrnorm)) : 0.0;

  if (nseparounds == 1) {
    smoothprogress = progress;
    return;
  }
  const double alpha = 1.0 / 3.0;
  const double nextprogress = (1.0 - alpha) * smoothprogress + alpha * progress;
  const double firstlpsolobj = mipdata_->firstlpsolobj;
  const double rootlpsolobj = mipdata_->rootlpsolobj;
  if (nextprogress <= smoothprogress * 1.01 &&
      (lp.getObjective() - firstlpsolobj <=
           (rootlpsolobj - firstlpsolobj) * 1.001 ||
       lp.getObjective() - rootlpsolobj < 0.0001 * mipdata_->feastol))
    ++stall;
  else
    stall = 0;
  smoothprogress = nextprogress;
}

HighsRootNode::Next HighsRootNode::roundLastLp() {
  HighsPrimalHeuristics& heuristics = mipdata_->heuristics;
  heuristics.run("zi_round", worker, mipdata_->firstlpsol);
  heuristics.run("shifting", worker, mipdata_->rootlpsol);
  heuristics.flushStatistics(mipsolver, worker);
  return Next::kStep;
}

bool HighsRootNode::triesProvenSubMip() const {
  return options_mip_->mip_heuristic_run_rens && !mipsolver.submip &&
         mipdata_->gapIsLoose();
}

HighsRootNode::Next HighsRootNode::solveProvenSubMip() {
  if (!triesProvenSubMip() || !mipdata_->getLp().scaledOptimal(status) ||
      mipdata_->total_lp_iterations - mipdata_->heuristic_lp_iterations <
          mipdata_->proven_sub_mip_lp_iterations)
    return Next::kStep;
  if (mipdata_->checkLimits()) return Next::kNothing;
  HighsPrimalHeuristics& heuristics = mipdata_->heuristics;
  const int64_t previous_heuristic_lp_iterations =
      mipdata_->heuristic_lp_iterations;
  profiling_->start(kMipClockRootHeuristicsRens);
  beside([&]() { heuristics.rootProvenSubMip(worker); });
  profiling_->stop(kMipClockRootHeuristicsRens);
  heuristics.flushStatistics(mipsolver, worker);
  // If this fails, the root tries again after a restart, but only once it has
  // done as much work of its own as the attempt has cost
  mipdata_->proven_sub_mip_lp_iterations =
      mipdata_->total_lp_iterations - previous_heuristic_lp_iterations;
  if (mipdata_->lower_bound <= mipdata_->optimality_limit) return Next::kStep;
  mipdata_->pruned_treeweight = 1.0;
  mipdata_->num_nodes += 1;
  mipdata_->num_leaves += 1;
  return Next::kNothing;
}

HighsRootNode::Next HighsRootNode::roundToCentre() {
  if (!centreIsMissing()) return Next::kStep;
  return roundCentre(kMipClockFinishAnalyticCentreComputation,
                     kMipClockRootCentralRounding) &&
                 solveLpAndSeparate(kMipClockRootSeparationRound0)
             ? Next::kStep
             : Next::kNothing;
}

bool HighsRootNode::roundCentre(HighsInt finish_clock,
                                HighsInt rounding_clock) {
  if (mipdata_->checkLimits()) return false;
  profiling_->start(finish_clock);
  mipdata_->finishAnalyticCenterComputation(tg);
  profiling_->stop(finish_clock);

  profiling_->start(rounding_clock);
  mipdata_->heuristics.run("central_rounding", worker, mipdata_->firstlpsol);
  profiling_->stop(rounding_clock);
  mipdata_->heuristics.flushStatistics(mipsolver, worker);
  return !mipdata_->checkLimits();
}

HighsRootNode::Next HighsRootNode::endCuts() {
  mipdata_->printDisplayLine();
  queryExternalSolution(kExternalMipSolutionQueryOriginEvaluateRootNode2);

  // Possible cut extraction callback
  if (!mipsolver.submip && mipsolver.callback_->user_callback &&
      mipsolver.callback_->callbackActive(kCallbackMipGetCutPool))
    mipsolver.callbackGetCutPool();
  if (mipdata_->checkLimits()) return Next::kNothing;

  profiling_->stop(kMipClockEvaluateRootNode0);
  profiling_->start(kMipClockEvaluateRootNode1);
  return Next::kStep;
}

HighsRootNode::Next HighsRootNode::solveSubMips() {
  HighsPrimalHeuristics& heuristics = mipdata_->heuristics;
  if (mipdata_->rootlpsol.empty()) return Next::kStep;
  // Lanes replace the sub-MIPs of a root that has an incumbent by now
  if (mipdata_->upper_limit != kHighsInf &&
      (mipdata_->lanes || !mipdata_->moreHeuristicsAllowed(worker)))
    return Next::kStep;

  const std::vector<double>& rootlpsol = mipdata_->rootlpsol;
  if (heuristics.isOn("root_reduced_cost")) {
    profiling_->start(kMipClockRootHeuristicsReducedCost);
    beside([&]() { heuristics.run("root_reduced_cost", worker, rootlpsol); });
    profiling_->stop(kMipClockRootHeuristicsReducedCost);
    heuristics.flushStatistics(mipsolver, worker);
  }
  if (mipdata_->checkLimits() ||
      !solveLpAndSeparate(kMipClockRootSeparationRound1))
    return Next::kNothing;
  if (mipdata_->upper_limit != kHighsInf &&
      !mipdata_->moreHeuristicsAllowed(worker))
    return Next::kStep;

  if (mipdata_->checkLimits()) return Next::kNothing;
  if (heuristics.isOn("rens")) {
    profiling_->start(kMipClockRootHeuristicsRens);
    beside([&]() { heuristics.run("rens", worker, rootlpsol); });
    profiling_->stop(kMipClockRootHeuristicsRens);
    heuristics.flushStatistics(mipsolver, worker);
  }
  const HighsInt num_rounds = nseparounds;
  if (mipdata_->checkLimits() ||
      !solveLpAndSeparate(kMipClockRootSeparationRound2))
    return Next::kNothing;
  if (nseparounds != num_rounds)
    queryExternalSolution(kExternalMipSolutionQueryOriginEvaluateRootNode3);
  if (mipdata_->upper_limit != kHighsInf || mipsolver.submip)
    return Next::kStep;

  if (mipdata_->checkLimits()) return Next::kNothing;
  profiling_->start(kMipClockRootFeasibilityPump);
  heuristics.run("feasibility_pump", worker, rootlpsol);
  profiling_->stop(kMipClockRootFeasibilityPump);
  heuristics.flushStatistics(mipsolver, worker);
  return !mipdata_->checkLimits() && solveLp() ? Next::kStep : Next::kNothing;
}

HighsRootNode::Next HighsRootNode::useNewBounds() {
  profiling_->stop(kMipClockEvaluateRootNode1);
  profiling_->start(kMipClockEvaluateRootNode2);
  if (mipdata_->lower_bound > mipdata_->upper_limit) {
    mipsolver.modelstatus_ = HighsModelStatus::kOptimal;
    mipdata_->pruned_treeweight = 1.0;
    mipdata_->num_nodes += 1;
    mipdata_->num_leaves += 1;
    return Next::kNothing;
  }
  if (!solveLpAndSeparate(kMipClockRootSeparationRound3)) return Next::kNothing;
  queryExternalSolution(kExternalMipSolutionQueryOriginEvaluateRootNode4);

  HighsLpRelaxation& lp = mipdata_->getLp();
  mipdata_->removeFixedIndices();
  if (lp.getLpSolver().getBasis().valid) lp.removeObsoleteRows();
  mipdata_->rootlpsolobj = lp.getObjective();
  mipdata_->printDisplayLine();
  return Next::kStep;
}

HighsRootNode::Next HighsRootNode::restartAfterCuts() {
  if (startsOver()) return Next::kNothing;
  if (mipdata_->lower_bound > mipdata_->upper_limit) return Next::kNothing;
  if (mipsolver.submip || !options_mip_->mip_allow_restart ||
      options_mip_->presolve == kHighsOffString)
    return Next::kStep;
  const double fixing_rate = mipdata_->percentageInactiveIntegers();
  double least_rate = options_mip_->mip_restart_end_root_fixing_rate;
  // A restart for few inactive columns gives the heuristics another root to
  // find a first solution at. With a cutoff it takes as many as the cut rounds
  // do
  if (mipdata_->upper_limit != kHighsInf)
    least_rate =
        std::max(options_mip_->mip_restart_root_fixing_rate, least_rate);
  else if (options_mip_->mip_restart_end_root_any_fixing && fixing_rate > 0 &&
           mipdata_->numRestarts == 0)
    least_rate = 0;
  const bool enough = fixing_rate >= least_rate;
  if (!enough || !restartAllowed(fixing_rate)) return Next::kStep;
  if (stall != -1) maxSepaRounds = std::min(maxSepaRounds, nseparounds);
  return restart(fixing_rate);
}

HighsRootNode::Next HighsRootNode::openTree() {
  if (mipdata_->detectSymmetries) {
    mipdata_->finishSymmetryDetection(tg, symData);
    if (!solveLp()) return Next::kNothing;
  }

  // add the root node to the nodequeue to initialize the search
  HighsLpRelaxation& lp = mipdata_->getLp();
  const double estimate = lp.scaledOptimal(status)
                              ? lp.computeBestEstimate(worker.getPseudocost())
                              : mipdata_->lower_bound;
  mipdata_->nodequeue.emplaceNode(std::vector<HighsDomainChange>(),
                                  std::vector<HighsInt>(),
                                  mipdata_->lower_bound, estimate, 1);
  return Next::kNothing;
}

bool HighsRootNode::solveLp(HighsInt clock) {
  profiling_->start(clock);
  status = mipdata_->evaluateRootLp(worker);
  profiling_->stop(clock);
  return status != HighsLpRelaxation::Status::kInfeasible;
}

bool HighsRootNode::solveLpAndSeparate(HighsInt clock) {
  const bool separate = !mipdata_->getDomain().getChangedCols().empty();
  if (!solveLp()) return false;
  if (!separate || !mipdata_->getLp().scaledOptimal(status)) return true;
  HighsInt ncuts;
  profiling_->start(clock);
  const bool settled =
      mipdata_->rootSeparationRound(worker, *sepa, ncuts, status);
  profiling_->stop(clock);
  if (settled) return false;
  ++nseparounds;
  mipdata_->printDisplayLine();
  return true;
}

HighsInt HighsRootNode::numIdle() const {
  // The other tasks of the root can take a thread each
  const HighsInt num_busy = 1 +
                            static_cast<HighsInt>(mipdata_->detectSymmetries) +
                            static_cast<HighsInt>(centreIsMissing());
  return mipsolver.getMaxNumWorkers() - num_busy;
}

bool HighsRootNode::beside(const std::function<void()>& work) {
  if (mipdata_->lanes) return mipdata_->lanes->beside(numIdle(), work);
  work();
  return false;
}

bool HighsRootNode::restartAllowed(double fixing_rate) const {
  return !policy || policy->rootRestart(worker.searchView(), fixing_rate);
}

bool HighsRootNode::startsOver() {
  if (!mipdata_->shouldStartOver()) return false;
  mipsolver.starts_over_ = true;
  return true;
}

HighsRootNode::Next HighsRootNode::restart(double fixing_rate) {
  tg.cancel();
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "\n%.1f%% inactive integer columns, restarting\n", fixing_rate);
  tg.taskWait();
  profiling_->start(kMipClockPerformRestart);
  mipdata_->performRestart();
  profiling_->stop(kMipClockPerformRestart);
  if (mipsolver.terminate()) return Next::kNothing;
  ++mipdata_->numRestartsRoot;
  return mipsolver.modelstatus_ == HighsModelStatus::kNotset ? Next::kRestart
                                                             : Next::kNothing;
}

// Possibly query existence of an external solution
void HighsRootNode::queryExternalSolution(
    ExternalMipSolutionQueryOrigin origin) const {
  if (!mipsolver.submip)
    mipdata_->queryExternalSolution(mipsolver.solution_objective_, origin);
}

// One of the three clocks of the root is running
void HighsRootNode::stopClock() {
  if (!profiling_->mip_ || profiling_->isSubMip()) return;
  for (const HighsInt clock :
       {kMipClockEvaluateRootNode0, kMipClockEvaluateRootNode1,
        kMipClockEvaluateRootNode2})
    if (profiling_->running(clock)) profiling_->stop(clock);
}
