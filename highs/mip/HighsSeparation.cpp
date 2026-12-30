/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsSeparation.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <queue>

#include "mip/HighsCliqueTable.h"
#include "mip/HighsDomain.h"
#include "mip/HighsImplications.h"
#include "mip/HighsLpAggregator.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsPlugins.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsRowTeam.h"
#include "mip/HighsTransformedLp.h"
#include "mip/HighsWorkClock.h"

HighsSeparation::HighsSeparation(HighsMipWorker& mipworker, bool atNodes)
    : mipworker_(mipworker) {
  /*
  if (mipworker.mipsolver_.profiling_->mip_) {
    implBoundClock =
        mipworker.mipsolver_.profiling_->getSepaClockIndex(kImplboundSepaString);
    cliqueClock =
        mipworker.mipsolver_.profiling_->getSepaClockIndex(kCliqueSepaString);
  }
  */
  implBoundClock = 990;
  cliqueClock = 991;
  const HighsMipSolver& mipsolver = mipworker.getMipSolver();
  rowTeam.reset(new HighsRowTeam());
  for (const HighsSeparatorInfo& info : highsPlugins().separators) {
    separators.push_back(
        pluginIsOn(info.name, info.on, mipsolver.options_mip_->mip_plugins)
            ? info.make(mipsolver, atNodes)
            : nullptr);
    if (separators.back()) separators.back()->setRowTeam(rowTeam.get());
  }
}

HighsSeparation::~HighsSeparation() = default;

HighsInt HighsSeparation::separationRound(HighsDomain& propdomain,
                                          HighsLpRelaxation::Status& status) {
  const HighsSolution& sol = lp->getLpSolver().getSolution();

  HighsMipSolverData& mipdata = *lp->getMipSolver().mipdata_;
  HighsCutPool& cutpool = mipworker_.getCutPool();
  const int64_t clock = HighsWorkClock::read();

  auto propagateAndResolve = [&]() {
    if (propdomain.infeasible() || mipworker_.getGlobalDomain().infeasible()) {
      status = HighsLpRelaxation::Status::kInfeasible;
      propdomain.clearChangedCols();
      return -1;
    }

    propdomain.propagate();
    if (propdomain.infeasible()) {
      status = HighsLpRelaxation::Status::kInfeasible;
      propdomain.clearChangedCols();
      return -1;
    }

    // only modify cliquetable for master worker.
    if (&propdomain == &mipdata.getDomain())
      mipdata.cliquetable.cleanupFixed(mipdata.getDomain());

    if (mipworker_.getGlobalDomain().infeasible()) {
      status = HighsLpRelaxation::Status::kInfeasible;
      propdomain.clearChangedCols();
      return -1;
    }

    int numBoundChgs = (int)propdomain.getChangedCols().size();

    while (!propdomain.getChangedCols().empty()) {
      lp->setObjectiveLimit(mipworker_.upper_limit);
      status = lp->resolveLp(&propdomain);
      if (!lp->scaledOptimal(status)) return -1;

      if (&propdomain == &mipdata.getDomain() &&
          lp->unscaledDualFeasible(status)) {
        mipdata.redcostfixing.addRootRedcost(mipdata.mipsolver,
                                             lp->getSolution().col_dual,
                                             lp->getObjectiveBound());
        if (mipworker_.upper_limit != kHighsInf)
          mipdata.redcostfixing.propagateRootRedcost(mipdata.mipsolver);
      }
    }

    return numBoundChgs;
  };

  if (!mipdata.parallelLockActive())
    lp->getMipSolver().profiling_->start(implBoundClock);
  cutpool.source = "implied_bounds";
  mipdata.implications.separateImpliedBounds(
      *lp, lp->getSolution().col_value, cutpool, mipdata.feastol,
      mipworker_.getGlobalDomain(), mipdata.parallelLockActive());
  cutpool.source = "other";
  if (!mipdata.parallelLockActive())
    lp->getMipSolver().profiling_->stop(implBoundClock);

  HighsInt ncuts = 0;
  HighsInt numAddedCuts = 0;
  HighsInt numboundchgs = propagateAndResolve();
  if (numboundchgs == -1)
    return 0;
  else
    ncuts += numboundchgs;

  if (!mipdata.parallelLockActive())
    lp->getMipSolver().profiling_->start(cliqueClock);
  cutpool.source = "cliques";
  mipdata.cliquetable.separateCliques(
      lp->getMipSolver(), sol.col_value, cutpool, mipdata.feastol,
      mipdata.parallelLockActive() ? mipworker_.randgen
                                   : mipdata.cliquetable.getRandgen(),
      mipdata.parallelLockActive()
          ? mipworker_.getNumNeighbourhoodQueries()
          : mipdata.cliquetable.getNumNeighbourhoodQueries());
  cutpool.source = "other";
  if (!mipdata.parallelLockActive())
    lp->getMipSolver().profiling_->stop(cliqueClock);

  numboundchgs = propagateAndResolve();
  if (numboundchgs == -1)
    return 0;
  else
    ncuts += numboundchgs;

  // Adds violated cuts of the pools to the LP and solves it again. False if a
  // bound change makes the problem infeasible or the LP can't be solved
  auto addPoolCuts = [&]() {
    const HighsInt changes = propagateAndResolve();
    if (changes == -1) return false;
    ncuts += changes;

    // The violated cuts of the global pool compete with those of the worker's
    std::vector<HighsCutCandidate> candidates;
    if (&cutpool != &mipdata.getCutPool()) {
      mipdata.getCutPool().separate(sol.col_value, propdomain, cutset,
                                    mipdata.feastol, mipdata.cutpools,
                                    candidates, lp);
    }
    cutpool.separate(sol.col_value, propdomain, cutset, mipdata.feastol,
                     mipdata.cutpools, candidates);
    for (const auto& separator : separators)
      if (separator) separator->cutsTaken(cutpool, cutset);

    if (cutset.numCuts() > 0) {
      ncuts += cutset.numCuts();
      numAddedCuts += cutset.numCuts();
      lp->addCuts(cutset);
      status = lp->resolveLp(&propdomain);
      lp->performAging(true);

      // only for the master domain.
      if (&propdomain == &mipdata.getDomain() &&
          lp->unscaledDualFeasible(status)) {
        mipdata.redcostfixing.addRootRedcost(mipdata.mipsolver,
                                             lp->getSolution().col_dual,
                                             lp->getObjectiveBound());
        if (mipdata.upper_limit != kHighsInf)
          mipdata.redcostfixing.propagateRootRedcost(mipdata.mipsolver);
      }
    }
    return true;
  };

  // Around the call of a separator: name it in the log of the cuts, and count
  // what it costs and brings
  using Clock = std::chrono::steady_clock;
  Clock::time_point began;
  HighsInt numCutsBefore = 0;
  auto enter = [&](size_t separator) {
    cutpool.source = highsPlugins().separators[separator].name.c_str();
    numCutsBefore = cutpool.getNumCuts();
    began = Clock::now();
  };
  auto leave = [&](size_t separator, bool counts) {
    cutpool.source = "other";
    if (!counts) return;
    HighsSeparatorCount call;
    call.calls = 1;
    call.cuts = cutpool.getNumCuts() - numCutsBefore;
    call.paid = call.cuts > 0;
    call.seconds = std::chrono::duration<double>(Clock::now() - began).count();
    mipworker_.payoffs.separators[separator].add(call);
  };

  // One LP solution shows few of the rows that say something about the whole
  // model, so each of these separators gets rounds of its own
  const HighsInt maxFirstRounds = 100;
  for (size_t i = 0; i != separators.size(); ++i) {
    if (!separators[i]) continue;
    for (HighsInt round = 0; round < maxFirstRounds; ++round) {
      enter(i);
      const bool found = separators[i]->separateFirst(*lp, cutpool);
      leave(i, found);
      if (!found) break;
      HighsRoundEnd::publishWorkClock();
      const HighsInt before = ncuts;
      if (!addPoolCuts()) return 0;
      if (!lp->scaledOptimal(status) || lp->getFractionalIntegers().empty())
        return ncuts;
      if (ncuts == before) break;
    }
  }

  if (&propdomain != &mipworker_.getGlobalDomain())
    lp->computeBasicDegenerateDuals(
        mipdata.feastol, propdomain, mipworker_.getGlobalDomain(),
        mipworker_.getConflictPool(), mipworker_.getPseudocost(), true);

  HighsTransformedLp transLp(*lp, mipdata.implications,
                             mipworker_.getGlobalDomain());
  if (mipworker_.getGlobalDomain().infeasible()) {
    status = HighsLpRelaxation::Status::kInfeasible;
    return 0;
  }
  HighsLpAggregator lpAggregator(*lp);
  HighsWorkClock::add(HighsWorkClock::kSeparationEntry,
                      lp->getLp().a_matrix_.numNz());

  for (size_t i = 0; i != separators.size(); ++i) {
    if (!separators[i]) continue;
    enter(i);
    separators[i]->run(*lp, lpAggregator, transLp, cutpool);
    leave(i, true);
    HighsRoundEnd::publishWorkClock();
    if (mipworker_.getGlobalDomain().infeasible()) {
      status = HighsLpRelaxation::Status::kInfeasible;
      return 0;
    }
  }

  if (!addPoolCuts()) ncuts = 0;
  const int64_t work = HighsWorkClock::read() - clock;
  for (const auto& separator : separators)
    if (separator) separator->roundEnded(numAddedCuts, work);

  return ncuts;
}

void HighsSeparation::separate(HighsDomain& propdomain) {
  HighsLpRelaxation::Status status = lp->getStatus();
  const HighsMipSolver& mipsolver = lp->getMipSolver();

  if (lp->scaledOptimal(status) && !lp->getFractionalIntegers().empty()) {
    // double firstobj = lp->getObjective();
    double firstobj = mipsolver.mipdata_->rootlpsolobj;
    const HighsSearchPolicy* const policy = mipsolver.search_policy;
    const int64_t clock = HighsWorkClock::read();
    const double nodeobj = lp->getObjective();
    int64_t allLpIters = 0;

    HighsInt nrounds = 0;
    while (lp->getObjective() < mipworker_.optimality_limit &&
           nrounds++ < mipsolver.options_mip_->mip_node_sepa_max_rounds) {
      double lastobj = lp->getObjective();

      int64_t nlpiters = -lp->getNumLpIterations();
      HighsInt ncuts = separationRound(propdomain, status);
      nlpiters += lp->getNumLpIterations();
      allLpIters += nlpiters;

      if (mipsolver.mipdata_->parallelLockActive()) {
        mipworker_.getSepaLpIterations() += nlpiters;
      } else {
        mipsolver.mipdata_->sepa_lp_iterations += nlpiters;
        mipsolver.mipdata_->total_lp_iterations += nlpiters;
      }

      // printf("separated %" HIGHSINT_FORMAT " cuts\n", ncuts);

      // printf(
      //     "separation round %" HIGHSINT_FORMAT " at node %" HIGHSINT_FORMAT "
      //     added %" HIGHSINT_FORMAT " cuts objective changed " "from %g to %g,
      //     first obj is %g\n", nrounds, (HighsInt)nnodes, ncuts, lastobj,
      //     lp->getObjective(), firstobj);
      if (ncuts == 0 || !lp->scaledOptimal(status) ||
          lp->getFractionalIntegers().empty())
        break;

      // if the objective improved considerably we continue
      if ((lp->getObjective() - firstobj) <=
          std::max((lastobj - firstobj), mipsolver.mipdata_->feastol) *
              mipsolver.options_mip_->mip_node_sepa_progress_factor)
        break;
      if (policy && !policy->nodeCutRound(mipworker_.searchView(), nrounds))
        break;
    }

    const double gain =
        lp->scaledOptimal(status) ? lp->getObjective() - nodeobj : 0.0;
    mipworker_.payoffs[HighsPayoffs::kNodeCuts].add(
        gain > mipsolver.mipdata_->feastol ||
            status == HighsLpRelaxation::Status::kInfeasible,
        gain, allLpIters, HighsWorkClock::read() - clock);

    // printf("done separating\n");
  } else {
    // printf("no separation, just aging. status: %" HIGHSINT_FORMAT "\n",
    //        (HighsInt)status);
    lp->performAging(true);

    mipworker_.getCutPool().performAging();
  }
}
