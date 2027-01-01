/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsBranching.cpp
 * @brief How HighsSearch splits a node: branch() and what belongs to it
 */
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "mip/HighsMipSolverData.h"
#include "mip/HighsSearch.h"
#include "mip/HighsSearchControl.h"
#include "mip/HighsTrialsAhead.h"

// Chooses the fractional column on which a node is split: the one that promises
// to raise the bound the most, on both sides. If the pseudocosts of a column
// have too few samples, a trial solves the LP of one side ("strong branching")
class HighsSearch::Trials {
 public:
  Trials(HighsSearch& search, int64_t max_lp_iterations);

  // Returns the place of the column among the fractional ones, and the bounds
  // that its trials have proved for both sides. Returns -1 if a trial has
  // changed the node: either it is closed, or one side of a split is done with,
  // and the search goes on with the other
  HighsInt choose(double& down_bound, double& up_bound);

 private:
  HighsSearch& search;
  HighsLpRelaxation* const lp;
  HighsDomain& localdom;
  HighsPseudocost& pseudocost;
  const HighsNodeQueue& nodequeue;
  const std::vector<std::pair<HighsInt, double>>& fracints;
  const HighsInt numfrac;
  const int64_t max_lp_iterations;
  const double feastol;
  const bool best_first;

  // For both sides of each fractional column: by how much it raises the bound,
  // which is infinite as long as nothing is known, whether that needs no trial,
  // and the bound that a trial has proved
  std::vector<double>& upscore;
  std::vector<double>& downscore;
  std::vector<HighsBool>& upscorereliable;
  std::vector<HighsBool>& downscorereliable;
  std::vector<double>& upbound;
  std::vector<double>& downbound;
  double min_score;

  HighsLpRelaxation::Playground playground;
  const std::shared_ptr<const StabilizerOrbits> orbits;
  // Ends before the playground solves the LP of the node again
  const HighsTrialsAhead::Call ahead;

  void takeKnownScores();
  double expectedGain(HighsInt k, bool up) const;
  void settleHopeless();
  double expectedScore(const HighsPseudocost::ScoreDenominators& denominators,
                       HighsInt k) const;
  HighsInt bestCandidate(bool final_selection);

  static HighsTrialsAhead* makeAhead(HighsSearch& search);
  void poolsChange();
  void askAhead(HighsInt candidate, bool up);

  // These return whether they have changed the node
  bool trySide(HighsInt candidate, bool up);
  bool takeOptimal(HighsInt candidate, bool up,
                   HighsLpRelaxation::Status status);
  HighsLpRelaxation::Status solveLp();
  void takeOtherSide(HighsInt candidate, bool up, uint8_t opensubtrees);
  bool closeEmptyStrip();

  void learnConflict();
  void learnFromSolution(HighsInt col, double gain,
                         const std::vector<double>& sol);
  bool holdsAfter(const HighsDomainChange& change,
                  const std::vector<double>& sol);
};

HighsSearch::Trials::Trials(HighsSearch& search,
                            const int64_t max_lp_iterations)
    : search(search),
      lp(search.lp),
      localdom(search.localdom),
      pseudocost(search.pseudocost),
      nodequeue(search.getNodeQueue()),
      fracints(lp->getFractionalIntegers()),
      numfrac(fracints.size()),
      max_lp_iterations(max_lp_iterations),
      feastol(search.getFeasTol()),
      best_first(
          search.mipsolver.options_mip_->mip_best_first_strong_branching),
      upscore(search.sbBuffers.upscore),
      downscore(search.sbBuffers.downscore),
      upscorereliable(search.sbBuffers.upscorereliable),
      downscorereliable(search.sbBuffers.downscorereliable),
      upbound(search.sbBuffers.upbound),
      downbound(search.sbBuffers.downbound),
      min_score(feastol),
      playground(lp->playground()),
      orbits(search.nodestack.back().stabilizerOrbits),
      ahead(makeAhead(search), *lp, localdom,
            [this](HighsDomain& domain, const HighsTrialsAhead::Trial& trial) {
              this->search.applyBranch(
                  domain, trial.branch,
                  trial.orbital_fixing ? orbits.get() : nullptr);
            }) {
  assert(!fracints.empty());
  upscore.assign(numfrac, kHighsInf);
  downscore.assign(numfrac, kHighsInf);
  upbound.assign(numfrac, search.getCurrentLowerBound());
  downbound.assign(numfrac, search.getCurrentLowerBound());
  upscorereliable.assign(numfrac, false);
  downscorereliable.assign(numfrac, false);
  takeKnownScores();
}

HighsTrialsAhead* HighsSearch::Trials::makeAhead(HighsSearch& search) {
  HighsMipSolverData& mipdata = *search.mipsolver.mipdata_;
  if (!search.trialsAhead && mipdata.trialHelpers)
    search.trialsAhead = std::make_shared<HighsTrialsAhead>(
        mipdata.mipsolver, *mipdata.trialHelpers);
  return search.trialsAhead.get();
}

HighsInt HighsSearch::Trials::choose(double& down_bound, double& up_bound) {
  while (true) {
    const bool must_stop =
        search.getStrongBranchingLpIterations() >= max_lp_iterations ||
        search.checkLimits(search.nnodes);
    if (best_first && !must_stop) settleHopeless();
    const HighsInt candidate = bestCandidate(must_stop);

    if ((upscorereliable[candidate] && downscorereliable[candidate]) ||
        must_stop) {
      down_bound = downbound[candidate];
      up_bound = upbound[candidate];
      return candidate;
    }

    lp->setObjectiveLimit(search.getUpperLimit());

    const HighsInt col = fracints[candidate].first;
    const bool down = !downscorereliable[candidate] &&
                      (upscorereliable[candidate] ||
                       std::make_pair(downscore[candidate],
                                      pseudocost.getAvgInferencesDown(col)) >=
                           std::make_pair(upscore[candidate],
                                          pseudocost.getAvgInferencesUp(col)));
    askAhead(candidate, !down);
    if (trySide(candidate, !down)) return -1;
  }
}

// Sides with enough samples need no trial
void HighsSearch::Trials::takeKnownScores() {
  const HighsLogOptions& log_options =
      search.mipsolver.options_mip_->log_options;
  for (HighsInt k = 0; k != numfrac; ++k) {
    HighsInt col = fracints[k].first;
    double fracval = fracints[k].second;

    const double lower_residual =
        (fracval - localdom.col_lower_[col]) - feastol;
    const bool lower_ok = lower_residual > 0;
    if (!lower_ok)
      highsLogUser(log_options, HighsLogType::kError,
                   "HighsSearch::selectBranchingCandidate Error fracval = %g "
                   "<= %g = %g + %g = "
                   "localdom.col_lower_[col] + getFeasTol(): "
                   "Residual %g\n",
                   fracval, localdom.col_lower_[col] + feastol,
                   localdom.col_lower_[col], feastol, lower_residual);

    const double upper_residual =
        (localdom.col_upper_[col] - fracval) - feastol;
    const bool upper_ok = upper_residual > 0;
    if (!upper_ok)
      highsLogUser(log_options, HighsLogType::kError,
                   "HighsSearch::selectBranchingCandidate Error fracval = %g "
                   ">= %g = %g - %g = "
                   "localdom.col_upper_[col] - getFeasTol(): "
                   "Residual %g\n",
                   fracval, localdom.col_upper_[col] - feastol,
                   localdom.col_upper_[col], feastol, upper_residual);

    assert(lower_residual > -1e-12 && upper_residual > -1e-12);

    if (pseudocost.isReliable(col)) {
      upscore[k] = pseudocost.getPseudocostUp(col, fracval);
      downscore[k] = pseudocost.getPseudocostDown(col, fracval);
      upscorereliable[k] = true;
      downscorereliable[k] = true;
    } else {
      // a direction with enough samples of its own is not tested again because
      // the other one has too few
      int flags = search.branchingVarReliableAtNodeFlags(col);
      if (pseudocost.isReliableUp(col)) flags |= kUpReliable;
      if (pseudocost.isReliableDown(col)) flags |= kDownReliable;
      if (flags & kUpReliable) {
        upscore[k] = pseudocost.getPseudocostUp(col, fracval);
        upscorereliable[k] = true;
      }

      if (flags & kDownReliable) {
        downscore[k] = pseudocost.getPseudocostDown(col, fracval);
        downscorereliable[k] = true;
      }
    }
  }
}

// The gain that the pseudocosts expect on one side of candidate k
double HighsSearch::Trials::expectedGain(const HighsInt k,
                                         const bool up) const {
  const HighsInt col = fracints[k].first;
  const double fracval = fracints[k].second;
  return up ? pseudocost.getPseudocostUp(col, fracval)
            : pseudocost.getPseudocostDown(col, fracval);
}

// With mip_best_first_strong_branching: settles the candidates that would not
// beat the best one known on both sides even with a gain well above what is
// expected of them, by a margin that shrinks with their samples. They keep
// their expected gains and are not tested.
void HighsSearch::Trials::settleHopeless() {
  const HighsPseudocost::ScoreDenominators denominators =
      pseudocost.getScoreDenominators();
  double best = -1.0;
  for (HighsInt k = 0; k != numfrac; ++k) {
    if (!upscorereliable[k] || !downscorereliable[k]) continue;
    if (upscore[k] == kHighsInf || downscore[k] == kHighsInf) continue;
    best = std::max(best, pseudocost.getScore(denominators, fracints[k].first,
                                              upscore[k], downscore[k]));
  }
  if (best < 0.0) return;
  auto hopefulGain = [&](HighsInt k, bool up) {
    const HighsInt col = fracints[k].first;
    const HighsInt n = up ? pseudocost.getNumObservationsUp(col)
                          : pseudocost.getNumObservationsDown(col);
    return (1.0 + 1.0 / std::sqrt(n + 1.0)) * expectedGain(k, up);
  };
  for (HighsInt k = 0; k != numfrac; ++k) {
    if (upscorereliable[k] && downscorereliable[k]) continue;
    // the finite score of an untested side is a bound from another child
    const double up = upscorereliable[k]
                          ? upscore[k]
                          : std::min(upscore[k], hopefulGain(k, true));
    const double down = downscorereliable[k]
                            ? downscore[k]
                            : std::min(downscore[k], hopefulGain(k, false));
    if (pseudocost.getScore(denominators, fracints[k].first, up, down) >= best)
      continue;
    if (!upscorereliable[k]) {
      upscore[k] = std::min(upscore[k], expectedGain(k, true));
      upscorereliable[k] = true;
    }
    if (!downscorereliable[k]) {
      downscore[k] = std::min(downscore[k], expectedGain(k, false));
      downscorereliable[k] = true;
    }
  }
}

// With mip_best_first_strong_branching: the score to expect of a candidate that
// has a side without one
double HighsSearch::Trials::expectedScore(
    const HighsPseudocost::ScoreDenominators& denominators,
    const HighsInt k) const {
  const bool upKnown = upscore[k] != kHighsInf;
  const bool downKnown = downscore[k] != kHighsInf;
  const double expected =
      pseudocost.getScore(denominators, fracints[k].first,
                          upKnown ? upscore[k] : expectedGain(k, true),
                          downKnown ? downscore[k] : expectedGain(k, false));
  // on a tie, finish the candidate that has one side known
  return upKnown || downKnown ? expected : expected - 1e-9;
}

// The candidate with the best score, or the next one to try if there are any
// without a score, unless this is the final selection
HighsInt HighsSearch::Trials::bestCandidate(const bool final_selection) {
  HighsInt best = -1;
  HighsInt bestUntested = -1;
  double bestUntestedScore = -1.0;
  double bestscore = -1.0;
  double bestnodes = -1.0;
  int64_t bestnumnodes = 0;

  const double oldminscore = min_score;
  const HighsPseudocost::ScoreDenominators denominators =
      pseudocost.getScoreDenominators();
  for (HighsInt k = 0; k != numfrac; ++k) {
    double score;

    if (upscore[k] <= oldminscore) upscorereliable[k] = true;
    if (downscore[k] <= oldminscore) downscorereliable[k] = true;

    double s = 1e-3 * std::min(upscorereliable[k] ? upscore[k] : 0,
                               downscorereliable[k] ? downscore[k] : 0);
    min_score = std::max(s, min_score);

    if (upscore[k] <= oldminscore || downscore[k] <= oldminscore)
      score = pseudocost.getScore(denominators, fracints[k].first,
                                  std::min(upscore[k], oldminscore),
                                  std::min(downscore[k], oldminscore));
    else {
      score = upscore[k] == kHighsInf || downscore[k] == kHighsInf
                  ? final_selection ? pseudocost.getScore(fracints[k].first,
                                                          fracints[k].second)
                                    : kHighsInf
                  : pseudocost.getScore(denominators, fracints[k].first,
                                        upscore[k], downscore[k]);
    }

    if (best_first && score == kHighsInf) {
      const double expected = expectedScore(denominators, k);
      if (bestUntested == -1 || expected > bestUntestedScore) {
        bestUntestedScore = expected;
        bestUntested = k;
      }
      continue;
    }

    assert(score >= 0.0);
    int64_t upnodes = nodequeue.numNodesUp(fracints[k].first);
    int64_t downnodes = nodequeue.numNodesDown(fracints[k].first);
    double nodes = 0;
    int64_t numnodes = upnodes + downnodes;
    if (upnodes != 0 || downnodes != 0)
      nodes = (downnodes / (double)(numnodes)) * (upnodes / (double)(numnodes));
    if (score > bestscore || (score > bestscore - feastol &&
                              std::make_pair(nodes, numnodes) >
                                  std::make_pair(bestnodes, bestnumnodes))) {
      bestscore = score;
      best = k;
      bestnodes = nodes;
      bestnumnodes = numnodes;
    }
  }

  return bestUntested != -1 ? bestUntested : best;
}

// To be called before anything that other threads read is written to
void HighsSearch::Trials::poolsChange() {
  if (search.trialsAhead) search.trialsAhead->poolsChange();
}

// Asks other threads for the trials that come next if this one has no effect on
// other scores: every side without a score, in the order in which bestCandidate
// takes the candidates that have one
void HighsSearch::Trials::askAhead(const HighsInt candidate, const bool up) {
  HighsTrialsAhead* const trialsAhead = search.trialsAhead.get();
  if (!trialsAhead || !trialsAhead->hasRoom()) return;
  auto untested = [&](HighsInt k) {
    return (upscore[k] == kHighsInf || downscore[k] == kHighsInf) &&
           upscore[k] > min_score && downscore[k] > min_score;
  };
  // False if no thread is free any more
  auto askFor = [&](HighsInt k) {
    const bool askUp = upscore[k] == kHighsInf;
    const bool askDown = downscore[k] == kHighsInf;
    const HighsInt col = fracints[k].first;
    const bool downFirst =
        askDown && (!askUp || pseudocost.getAvgInferencesDown(col) >=
                                  pseudocost.getAvgInferencesUp(col));
    for (const bool upside : {!downFirst, downFirst}) {
      if (!(upside ? askUp : askDown) || (k == candidate && upside == up))
        continue;
      const double fracval = fracints[k].second;
      const HighsDomainChange branch =
          upside ? HighsDomainChange{std::ceil(fracval), col,
                                     HighsBoundType::kLower}
                 : HighsDomainChange{std::floor(fracval), col,
                                     HighsBoundType::kUpper};
      if (!trialsAhead->ask(branch,
                            orbits && search.orbitsValidInChildNode(branch)))
        return false;
    }
    return true;
  };
  if (!best_first) {
    for (HighsInt k = 0; k != numfrac; ++k)
      if (untested(k) && !askFor(k)) return;
    return;
  }
  // The best expected score first, and the first candidate of those with equal
  // ones. A heap, since few of them find a thread
  const HighsPseudocost::ScoreDenominators denominators =
      pseudocost.getScoreDenominators();
  std::vector<std::pair<double, HighsInt>>& queue = search.sbBuffers.askqueue;
  queue.clear();
  for (HighsInt k = 0; k != numfrac; ++k)
    if (untested(k)) queue.emplace_back(expectedScore(denominators, k), -k);
  std::make_heap(queue.begin(), queue.end());
  while (!queue.empty()) {
    std::pop_heap(queue.begin(), queue.end());
    if (!askFor(-queue.back().second)) return;
    queue.pop_back();
  }
}

bool HighsSearch::Trials::trySide(const HighsInt candidate, const bool up) {
  const HighsInt col = fracints[candidate].first;
  const double fracval = fracints[candidate].second;
  const HighsDomainChange domchg =
      up ? HighsDomainChange{std::ceil(fracval), col, HighsBoundType::kLower}
         : HighsDomainChange{std::floor(fracval), col, HighsBoundType::kUpper};

  int64_t inferences = -(int64_t)localdom.getDomainChangeStack().size() - 1;
  search.applyBranch(
      localdom, domchg,
      orbits && search.orbitsValidInChildNode(domchg) ? orbits.get() : nullptr);
  inferences += localdom.getDomainChangeStack().size();
  if (localdom.infeasible()) {
    learnConflict();
    pseudocost.addCutoffObservation(col, up);
    localdom.backtrack();
    localdom.clearChangedCols();

    if (!search.strip.inds.empty()) {
      // propagation leaves no proof for this side of the strip, so get one
      // from the LP
      localdom.changeBound(domchg);
      const HighsLpRelaxation::Status status = solveLp();
      localdom.backtrack();
      lp->flushDomain(localdom);
      if (status == HighsLpRelaxation::Status::kInfeasible && closeEmptyStrip())
        return true;
    }

    takeOtherSide(candidate, up, 0);
    return true;
  }

  pseudocost.addInferenceObservation(col, inferences, up);

  if (search.trialsAhead) search.trialsAhead->setNext(domchg);
  const HighsLpRelaxation::Status status = solveLp();

  if (lp->scaledOptimal(status)) {
    if (takeOptimal(candidate, up, status)) return true;
  } else if (status == HighsLpRelaxation::Status::kInfeasible) {
    search.mipsolver.mipdata_->debugSolution.nodePruned(
        localdom, search.getCutoffBound());
    poolsChange();
    search.addInfeasibleConflict();
    pseudocost.addCutoffObservation(col, up);
    localdom.backtrack();
    lp->flushDomain(localdom);
    if (!closeEmptyStrip()) takeOtherSide(candidate, up, 0);
    return true;
  } else {
    // in case of an LP error we set the score of this variable to zero to
    // avoid choosing it as branching candidate if possible
    downscore[candidate] = 0.0;
    upscore[candidate] = 0.0;
    downscorereliable[candidate] = true;
    upscorereliable[candidate] = true;
    search.markBranchingVarUpReliableAtNode(col);
    search.markBranchingVarDownReliableAtNode(col);
  }

  localdom.backtrack();
  lp->flushDomain(localdom);
  return false;
}

HighsLpRelaxation::Status HighsSearch::Trials::solveLp() {
  int64_t numiters = lp->getNumLpIterations();
  const HighsLpRelaxation::Status status = playground.solveLp(localdom);
  numiters = lp->getNumLpIterations() - numiters;
  search.lpiterations += numiters;
  search.sblpiterations += numiters;
  return status;
}

// The LP of this side has a solution. It gives a score to this side and perhaps
// to others, and may be a better incumbent. If its bound shows that this side
// is closed, or has to wait, then the search goes on with the other one
bool HighsSearch::Trials::takeOptimal(const HighsInt candidate, const bool up,
                                      const HighsLpRelaxation::Status status) {
  const HighsInt col = fracints[candidate].first;
  const double fracval = fracints[candidate].second;
  lp->performAging();

  double delta = (up ? std::ceil(fracval) : std::floor(fracval)) - fracval;
  bool integerfeasible;
  const std::vector<double>& sol = lp->getSolution().col_value;
  double solobj = search.checkSol(sol, integerfeasible);

  double objdelta = std::max(solobj - lp->getObjective(), 0.0);
  if (objdelta <= search.getEpsilon()) objdelta = 0.0;

  if (up) {
    upscore[candidate] = objdelta;
    upscorereliable[candidate] = true;
    search.markBranchingVarUpReliableAtNode(col);
  } else {
    downscore[candidate] = objdelta;
    downscorereliable[candidate] = true;
    search.markBranchingVarDownReliableAtNode(col);
  }
  pseudocost.addObservation(col, delta, objdelta);
  learnFromSolution(col, objdelta, sol);

  if (lp->unscaledPrimalFeasible(status) && integerfeasible) {
    double cutoffbnd = search.getCutoffBound();
    poolsChange();
    search.addIncumbent(lp->getLpSolver().getSolution().col_value, solobj,
                        search.inheuristic ? kSolutionSourceHeuristic
                                           : kSolutionSourceBranching);

    if (search.getUpperLimit() < cutoffbnd)
      lp->setObjectiveLimit(search.getUpperLimit());
  }

  if (lp->unscaledDualFeasible(status)) {
    const double solbound = lp->computeObjectiveBound(solobj);
    (up ? upbound : downbound)[candidate] = solbound;
    if (!(solbound > search.mipworker.getOptimalityLimit())) return false;

    poolsChange();
    search.addBoundExceedingConflict();
    const bool pruned = solbound > search.getCutoffBound();
    if (pruned)
      search.mipsolver.mipdata_->debugSolution.nodePruned(
          localdom, search.getCutoffBound());
    localdom.backtrack();
    lp->flushDomain(localdom);
    takeOtherSide(candidate, up, pruned ? 0 : 1);
    search.nodestack[search.nodestack.size() - 2].other_child_lb = solbound;
    return true;
  }

  if (solobj > search.getCutoffBound()) {
    poolsChange();
    search.addBoundExceedingConflict();
    localdom.propagate();
    if (localdom.infeasible()) {
      localdom.backtrack();
      lp->flushDomain(localdom);
      takeOtherSide(candidate, up, 0);
      return true;
    }
  }
  return false;
}

// Goes on with the side that was not tried. The parent has as many open
// subtrees left as given
void HighsSearch::Trials::takeOtherSide(const HighsInt candidate, const bool up,
                                        const uint8_t opensubtrees) {
  const HighsInt col = fracints[candidate].first;
  const double fracval = fracints[candidate].second;
  if (up)
    search.branchDownwards(col, std::floor(fracval), fracval);
  else
    search.branchUpwards(col, std::ceil(fracval), fracval);
  NodeData& parent = search.nodestack[search.nodestack.size() - 2];
  parent.opensubtrees = opensubtrees;
  parent.skipDepthCount = 1;
  search.depthoffset -= 1;
}

// Closes the node if the last infeasible LP shows that there is no integral
// point between the sides of the strip
bool HighsSearch::Trials::closeEmptyStrip() {
  if (!search.stripEmpty()) return false;
  search.mipsolver.mipdata_->debugSolution.nodePruned(localdom,
                                                      search.getCutoffBound());
  localdom.clearChangedCols();
  search.treeweight += std::ldexp(1.0, 1 - search.getCurrentDepth());
  search.nodestack.back().opensubtrees = 0;
  return true;
}

void HighsSearch::Trials::learnConflict() {
  poolsChange();
  localdom.conflictAnalysis(search.getConflictPool(),
                            search.mipworker.getGlobalDomain(), pseudocost);
}

// The solution of this LP also is one of a side of each column that it moves
// to an integer or beyond. So that side gains no more than this one
void HighsSearch::Trials::learnFromSolution(const HighsInt col,
                                            const double gain,
                                            const std::vector<double>& sol) {
  for (HighsInt k = 0; k != numfrac; ++k) {
    const HighsInt other = fracints[k].first;
    if (other == col) continue;
    const double fracval = fracints[k].second;
    const double downval = std::floor(fracval);
    const double upval = std::ceil(fracval);
    const bool down = sol[other] <= downval + feastol;
    if (!down && !(sol[other] >= upval - feastol)) continue;
    double& score = down ? downscore[k] : upscore[k];
    // Nothing new: the score cannot improve, or it is zero already and another
    // sample of zero changes little
    if (score <= std::max(gain, feastol)) continue;
    const bool cuts_off = down ? localdom.col_upper_[other] > downval + feastol
                               : localdom.col_lower_[other] < upval - feastol;
    const HighsDomainChange change =
        down ? HighsDomainChange{downval, other, HighsBoundType::kUpper}
             : HighsDomainChange{upval, other, HighsBoundType::kLower};
    if (cuts_off && !holdsAfter(change, sol)) continue;

    if (gain <= feastol) {
      pseudocost.addObservation(other, change.boundval - fracval, gain);
      if (down)
        search.markBranchingVarDownReliableAtNode(other);
      else
        search.markBranchingVarUpReliableAtNode(other);
    }

    score = std::min(score, gain);
  }
}

// Whether propagation leaves the solution within the bounds if this one changes
bool HighsSearch::Trials::holdsAfter(const HighsDomainChange& change,
                                     const std::vector<double>& sol) {
  const size_t num_changed_cols = localdom.getChangedCols().size();
  const auto& domchgstack = localdom.getDomainChangeStack();
  const HighsInt stack_size = domchgstack.size();

  localdom.changeBound(change);
  if (!localdom.infeasible()) localdom.propagate();
  bool holds = !localdom.infeasible();
  if (!holds) learnConflict();
  const HighsInt new_stack_size = domchgstack.size();
  for (HighsInt j = stack_size + 1; holds && j < new_stack_size; ++j)
    holds =
        domchgstack[j].boundtype == HighsBoundType::kLower
            ? domchgstack[j].boundval <= sol[domchgstack[j].column] + feastol
            : domchgstack[j].boundval >= sol[domchgstack[j].column] - feastol;
  localdom.backtrack();
  localdom.clearChangedCols(num_changed_cols);
  return holds;
}

HighsInt HighsSearch::selectBranchingCandidate(int64_t maxSbIters,
                                               double& downNodeLb,
                                               double& upNodeLb) {
  return Trials(*this, maxSbIters).choose(downNodeLb, upNodeLb);
}

int64_t HighsSearch::limitTrials(const HighsInt minrel, HighsInt& own_minrel) {
  // A policy replaces the number that the search would take, not its own last
  // answer
  const HighsSearchPolicy* const policy = mipsolver.search_policy;
  int64_t sbmaxiters = 0;
  if (policy) pseudocost.setMinReliable(own_minrel);
  if (minrel > 0) {
    int64_t sbiters = getStrongBranchingLpIterations();
    sbmaxiters =
        100000 + ((getTotalLpIterations() - getHeuristicLpIterations() -
                   getStrongBranchingLpIterations()) >>
                  1);
    if (mipsolver.mipdata_->numRestarts <= 2) sbmaxiters = sbmaxiters >> 2;
    if (sbiters > sbmaxiters) {
      pseudocost.setMinReliable(0);
    } else if (sbiters > (sbmaxiters >> 1)) {
      double reductionratio = (sbiters - (sbmaxiters >> 1)) /
                              (double)(sbmaxiters - (sbmaxiters >> 1));

      HighsInt minrelreduced = int(minrel - reductionratio * (minrel - 1));
      pseudocost.setMinReliable(std::min(minrel, minrelreduced));
    }
  }

  double degeneracyFac = lp->computeLPDegneracy(localdom);
  pseudocost.setDegeneracyFactor(degeneracyFac);
  if (degeneracyFac >= 10.0) pseudocost.setMinReliable(0);
  if (policy) {
    own_minrel = pseudocost.getMinReliable();
    if (own_minrel > 0)
      pseudocost.setMinReliable(
          policy->minReliableWithinBounds(mipworker.searchView(), own_minrel));
  }
  return sbmaxiters;
}

bool HighsSearch::upSideFirst(const HighsInt col, const double value) {
  switch (childselrule) {
    case ChildSelectionRule::kUp:
      return true;
    case ChildSelectionRule::kDown:
      return false;
    case ChildSelectionRule::kRootSol: {
      double downPrio = pseudocost.getAvgInferencesDown(col) + getEpsilon();
      double upPrio = pseudocost.getAvgInferencesUp(col) + getEpsilon();
      const std::vector<double>* sol = &getRootLpSol();
      if (!subrootsol.empty())
        sol = &subrootsol;
      else if (nodestack.back().lp_objective != -kHighsInf)
        subrootsol = lp->getSolution().col_value;
      if (!sol->empty()) {
        const double rootsol = std::min(
            std::max((*sol)[col], std::floor(value)), std::ceil(value));
        upPrio *= (1.0 + (value - rootsol));
        downPrio *= (1.0 + (rootsol - value));
      }
      return upPrio + getEpsilon() >= downPrio;
    }
    case ChildSelectionRule::kObj:
      return mipsolver.colCost(col) >= 0;
    case ChildSelectionRule::kRandom:
      return random.bit();
    case ChildSelectionRule::kBestCost:
      return !(pseudocost.getPseudocostUp(col, value, getFeasTol()) >
               pseudocost.getPseudocostDown(col, value, getFeasTol()));
    case ChildSelectionRule::kWorstCost:
      return pseudocost.getPseudocostUp(col, value) >=
             pseudocost.getPseudocostDown(col, value);
    case ChildSelectionRule::kDisjunction: {
      const int64_t numnodesup = getNodeQueue().numNodesUp(col);
      const int64_t numnodesdown = getNodeQueue().numNodesDown(col);
      return numnodesup != numnodesdown ? numnodesup > numnodesdown
                                        : mipsolver.colCost(col) >= 0;
    }
    case ChildSelectionRule::kHybridInferenceCost:
      break;
  }
  const double upScore = (1 + pseudocost.getAvgInferencesUp(col)) /
                         pseudocost.getPseudocostUp(col, value, getFeasTol());
  const double downScore =
      (1 + pseudocost.getAvgInferencesDown(col)) /
      pseudocost.getPseudocostDown(col, value, getFeasTol());
  return upScore >= downScore;
}

HighsSearch::NodeResult HighsSearch::splitAtFraction(double& child_bound) {
  inbranching = true;
  strip.numClosed = 0;
  strip.inds.clear();

  const HighsInt minrel = pseudocost.getMinReliable();
  HighsInt own_minrel = minrel;
  NodeResult result = NodeResult::kOpen;
  int64_t num_closed = 0;
  while (nodestack.back().opensubtrees == 2 &&
         lp->scaledOptimal(lp->getStatus()) &&
         !lp->getFractionalIntegers().empty()) {
    const int64_t sbmaxiters = limitTrials(minrel, own_minrel);
    double downNodeLb = getCurrentLowerBound();
    double upNodeLb = getCurrentLowerBound();
    const HighsInt branchcand =
        selectBranchingCandidate(sbmaxiters, downNodeLb, upNodeLb);
    lp->rethrowRestoreException();
    NodeData& currnode = nodestack.back();
    child_bound = currnode.lower_bound;
    if (branchcand != -1) {
      const std::pair<HighsInt, double> branching =
          lp->getFractionalIntegers()[branchcand];
      const HighsInt col = branching.first;
      const double value = branching.second;
      currnode.branching_point = value;
      if (upSideFirst(col, value)) {
        currnode.branchingdecision = {std::ceil(value), col,
                                      HighsBoundType::kLower};
        currnode.other_child_lb = downNodeLb;
        child_bound = upNodeLb;
      } else {
        currnode.branchingdecision = {std::floor(value), col,
                                      HighsBoundType::kUpper};
        currnode.other_child_lb = upNodeLb;
        child_bound = downNodeLb;
      }
      result = NodeResult::kBranched;
      break;
    }

    if (currnode.opensubtrees == 0) {
      result = NodeResult::kLpInfeasible;
      break;
    }

    assert(!localdom.getChangedCols().empty());
    result = evaluateNode();
    if (result == NodeResult::kSubOptimal) break;
    // Each step of such a walk goes to one side of a split, so it counts as a
    // node. Otherwise no node limit would end the walk
    if (++num_closed > HighsDomain::kUsualClosed) ++nnodes;
  }
  inbranching = false;
  pseudocost.setMinReliable(minrel);
  pseudocost.setDegeneracyFactor(1.0);
  return result;
}

double HighsSearch::pointToSplit(const HighsInt col,
                                 const bool at_solution) const {
  const double lower = localdom.col_lower_[col];
  const double upper = localdom.col_upper_[col];
  const double value = at_solution ? lp->getSolution().col_value[col] : 0.0;
  if (at_solution && value >= lower && value <= upper)
    return std::floor(value + 0.5) + (value + 0.5 < upper ? 0.5 : -0.5);
  if (lower != -kHighsInf && upper != kHighsInf)
    return std::floor(0.5 * (lower + upper + 0.5)) + 0.5;
  if (lower != -kHighsInf) return lower + 0.5;
  if (upper != kHighsInf) return upper - 0.5;
  return 0.5;
}

bool HighsSearch::upSideFirstWithoutFraction(const HighsInt col) const {
  const double cost = lp->unscaledDualFeasible(lp->getStatus())
                          ? lp->getSolution().col_dual[col]
                          : mipsolver.colCost(col);
  // branch in direction of worsening cost first in case the column has cost
  // and we do have an upper bound
  if (std::fabs(cost) > getFeasTol() && getCutoffBound() < kHighsInf)
    return cost > 0;
  // column does not have (reduced) cost above tolerance so branch in direction
  // of more inferences
  if (pseudocost.getAvgInferencesUp(col) >
      pseudocost.getAvgInferencesDown(col) + getFeasTol())
    return true;
  if (pseudocost.getAvgInferencesUp(col) <
      pseudocost.getAvgInferencesDown(col) - getFeasTol())
    return false;
  // number of inferences give a tie, so we branch in the direction that does
  // have a less recent domain change to avoid branching the same integer column
  // into the same direction over and over
  HighsInt colLowerPos;
  HighsInt colUpperPos;
  localdom.getColLowerPos(col, localdom.getNumDomainChanges(), colLowerPos);
  localdom.getColUpperPos(col, localdom.getNumDomainChanges(), colUpperPos);
  return colLowerPos <= colUpperPos;
}

void HighsSearch::splitAnyOf(
    const std::vector<HighsInt>& cols,
    const std::function<bool(HighsInt, double)>& helps) {
  NodeData& currnode = nodestack.back();
  double bestscore = -1.0;
  // solution branching failed, so choose any integer variable to branch
  // on in case we have a different solution status could happen due to a
  // fail in the LP solution process
  pseudocost.setDegeneracyFactor(1e6);
  // An LP that is optimal at an integral solution leaves the node open if its
  // duals don't prove the objective. A split anywhere else would leave that
  // LP as it is, and one side of a split beside the solution excludes it
  const bool at_solution =
      lp->getStatus() == HighsLpRelaxation::Status::kOptimal;

  for (HighsInt i : cols) {
    if (localdom.col_upper_[i] - localdom.col_lower_[i] < 0.5) continue;

    const double fracval = pointToSplit(i, at_solution);
    const double upval = std::ceil(fracval);
    const double downval = std::floor(fracval);
    // Integers above 2^53 are not one apart, so there is nothing to split at
    if (downval == upval) continue;

    double score = pseudocost.getScore(i, fracval);
    assert(score >= 0.0);

    if (score > bestscore && helps(i, fracval)) {
      bestscore = score;
      if (upSideFirstWithoutFraction(i)) {
        currnode.branching_point = upval;
        currnode.branchingdecision = {upval, i, HighsBoundType::kLower};
      } else {
        currnode.branching_point = downval;
        currnode.branchingdecision = {downval, i, HighsBoundType::kUpper};
      }
    }
  }

  pseudocost.setDegeneracyFactor(1);
}

bool HighsSearch::splitWithoutFraction(const bool own_model) {
  NodeData& currnode = nodestack.back();
  // Branch where it can lead to a solution that does not violate the model.
  // Otherwise the search can enumerate the values of a column that has no part
  // in it, and never end if that column has no bound. The LP can miss the
  // tolerances once its scaling is taken back
  bool never_met = false;  // whether no split can change the violated rows
  if (own_model && lp->scaledOptimal(lp->getStatus())) {
    // Such a solution was not even tried, but the limit of the dropped
    // solutions has to count it
    if (!lp->unscaledPrimalFeasible(lp->getStatus())) ++ndroppedsols;
    std::vector<HighsInt> rows;
    bool within_room;
    const HighsInt col = selectColOfViolatedRow(rows, within_room);
    never_met = !rows.empty() && col == -1;
    if (never_met && rowsRefuted(rows)) {
      currnode.opensubtrees = 0;
      return true;
    }
    if (col != -1) {
      // Split next to the value of the column in the LP. Its nearest integer
      // goes first, and two such splits fix the column there
      const double lower = localdom.col_lower_[col];
      const double upper = localdom.col_upper_[col];
      const double value = lp->getSolution().col_value[col];
      const double nearest =
          std::min(std::max(std::round(value), lower), upper);
      const bool up = nearest == upper || (value < nearest && nearest > lower);
      currnode.branchingdecision = {
          nearest, col, up ? HighsBoundType::kLower : HighsBoundType::kUpper};
      // The integers next to it need the room as well. If the range is 1e12,
      // the search never gets to one that is far enough away. So halve the
      // range, and take the half without the value first
      const double middle = std::floor(0.5 * lower + 0.5 * upper);
      if (within_room && std::fabs(middle) < kHighsInf && middle + 1 > middle)
        currnode.branchingdecision =
            value <= middle
                ? HighsDomainChange{middle + 1, col, HighsBoundType::kLower}
                : HighsDomainChange{middle, col, HighsBoundType::kUpper};
      currnode.branching_point = currnode.branchingdecision.boundval;
      return true;
    }
  }

  // The LP can be infeasible by less than its errors allow for, or its solution
  // can violate rows that have no column to split. A split can leave that as it
  // is, and such splits could go on without end. So the column needs a part in
  // what the multipliers say, or propagation has to change a bound of another
  // column that has one
  const std::vector<HighsInt>* const ray_cols = lp->getUnprovenRayCols();
  std::vector<bool> in_proof;
  auto changesProof = [&](const HighsDomainChange& split) {
    const size_t num_changes = localdom.getDomainChangeStack().size();
    localdom.changeBound(split);
    localdom.propagate();
    const auto& changes = localdom.getDomainChangeStack();
    const bool changed =
        localdom.infeasible() ||
        std::any_of(changes.begin() + num_changes, changes.end(),
                    [&](const HighsDomainChange& change) {
                      return change.column != split.column &&
                             in_proof[change.column];
                    });
    localdom.backtrack();
    localdom.clearChangedCols();
    return changed;
  };
  auto hasPart = [&](const HighsInt col, const double value) {
    return (!ray_cols && in_proof[col]) ||
           changesProof({std::ceil(value), col, HighsBoundType::kLower}) ||
           changesProof({std::floor(value), col, HighsBoundType::kUpper});
  };
  auto matters = [&](const HighsInt col, double) { return canMatter(col); };
  if (!ray_cols) {
    if (never_met) in_proof = lp->getColsOfProof();
    splitAnyOf(
        getIntegralCols(),
        never_met ? std::function<bool(HighsInt, double)>(hasPart) : matters);
    return true;
  }

  splitAnyOf(*ray_cols, matters);
  if (currnode.branchingdecision.column != -1) return true;
  in_proof = lp->getColsOfProof();
  splitAnyOf(getIntegralCols(), hasPart);
  if (currnode.branchingdecision.column != -1) return true;
  // Splits of a column with a cost raise the bound that the rows beside the ray
  // prove, and a binary column can be split only once
  splitAnyOf(getIntegralCols(), [&](const HighsInt col, double) {
    return canMatter(col) &&
           (mipsolver.colCost(col) != 0 ||
            localdom.col_upper_[col] - localdom.col_lower_[col] == 1);
  });
  return currnode.branchingdecision.column != -1 ||
         std::none_of(getIntegralCols().begin(), getIntegralCols().end(),
                      [&](const HighsInt i) {
                        return !localdom.isFixed(i) && canMatter(i);
                      });
}

// The solve with the small matrix values starts without the solution of the one
// before, and can have a worse incumbent. If the LPs are too inaccurate to
// close the nodes that are no better than that solution, then splitting them
// goes on without end. What is given up here limits the dual bound, so the gap
// at the end still decides whether the solution is optimal. Without an
// incumbent the search has to go on, or it would end as if there were none. A
// solution that violates the model is stored too, but gives no upper bound.
// After presolve it has to go on as well: that can have cut off the solution
// before, and then its objective says nothing about the nodes that are left.
// The same holds if the solve before had no proof of that solution: the model
// can be unbounded, and only a false bound stops there
bool HighsSearch::boundMeetsStartSolution() {
  const HighsEarlySolution& start = mipsolver.start_solution_;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  if (inheuristic || mipsolver.submip || mipsolver.solves_again_ ||
      mipsolver.options_mip_->presolve != kHighsOffString ||
      !mipsolver.start_was_optimal_ || mipdata.upper_bound == kHighsInf)
    return false;
  const double objective =
      static_cast<int>(mipsolver.orig_model_->sense_) * start.objective;
  if (nodestack.back().lower_bound + mipsolver.model_->offset_ <
      objective - mipdata.closedGap(objective))
    return false;
  if (!start_checked) start_needs_room = mipdata.needsRoom(start.x);
  start_checked = true;
  return !start_needs_room;
}

void HighsSearch::giveUpNode() {
  NodeData& currnode = nodestack.back();
  if (!inheuristic && !mipsolver.submip)
    unproven_bound = std::min(unproven_bound,
                              currnode.lower_bound + mipsolver.model_->offset_);
  currnode.opensubtrees = 0;
}

HighsSearch::NodeResult HighsSearch::solveFixedNode(const bool own_model) {
  NodeData& currnode = nodestack.back();
  // With all integer columns fixed, an LP that is unbounded at a
  // primal feasible point gives a feasible point of the MIP and a ray
  // in the continuous columns alone, so the MIP is unbounded. Pruning
  // the node as infeasible instead would discard that proof and could
  // let the search conclude "optimal".
  auto lpUnbounded = [&]() {
    if (lp->getStatus() != HighsLpRelaxation::Status::kUnbounded ||
        lp->getLpSolver().getInfo().primal_solution_status !=
            kSolutionStatusFeasible ||
        !lp->rayProven())
      return false;
    mipsolver.mipdata_->unbounded_node_found.store(true,
                                                   std::memory_order_relaxed);
    currnode.opensubtrees = 0;
    return true;
  };
  // Whether the node is closed or given up. If the LP was solved to
  // optimality, then its point violates the model or is worse there,
  // otherwise the node would not be open. After presolve such a point is
  // counted as dropped, and solveMip looks for a better one. Without presolve
  // the LP of the model itself has not closed the node, so it is given up
  auto settled = [&]() {
    if (lpUnbounded()) return true;
    if (own_model && onlyPointRefuted()) {
      currnode.opensubtrees = 0;
      return true;
    }
    if (lp->getStatus() != HighsLpRelaxation::Status::kOptimal ||
        !(inheuristic || lp->objectiveProven()))
      return false;
    if (own_model) giveUpNode();
    currnode.opensubtrees = 0;
    return true;
  };
  if (settled()) return NodeResult::kLpInfeasible;
  lp->setIterationLimit();

  // create a fresh LP only with model rows since all integer columns are
  // fixed, the cutting planes are not required and the LP could not be solved
  // so we want to make it as easy as possible
  //
  // LP relaxation instantiation
  //
  // It reports to the worker, like the LP it stands in for: in a parallel
  // round no worker may touch the shared incumbent
  HighsLpRelaxation lpCopy(mipsolver);
  lpCopy.setMipWorker(mipworker);
  lpCopy.setProfiling(mipsolver.profiling_);
  lpCopy.loadModel();
  lpCopy.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                        localdom.col_lower_.data(),
                                        localdom.col_upper_.data());
  // temporarily use the fresh LP for the HighsSearch class
  HighsLpRelaxation* tmpLp = &lpCopy;
  std::swap(tmpLp, lp);

  NodeResult result;
  auto reevaluate = [&]() {
    result = evaluateNode();
    if (result == NodeResult::kOpen && settled())
      result = NodeResult::kLpInfeasible;
    return result != NodeResult::kOpen;
  };
  Highs& solver = lp->getLpSolver();
  // reevaluate the node with LP presolve enabled
  solver.setOptionValue("presolve", kHighsOnString);
  if (!reevaluate()) {
    // LP still not solved, reevaluate with primal simplex
    solver.clearSolver();
    solver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    const bool solved = reevaluate();
    solver.setOptionValue("simplex_strategy", kSimplexStrategyDual);
    if (!solved) {
      // LP still not solved, reevaluate with IPM instead of simplex
      solver.clearSolver();
      solver.setOptionValue("solver", "ipm");
      if (!reevaluate()) {
        highsLogUser(mipsolver.options_mip_->log_options,
                     HighsLogType::kWarning,
                     "Failed to solve node with all integer columns fixed. "
                     "Its bound limits the dual bound\n");
        giveUpNode();
        result = NodeResult::kLpInfeasible;
      }
    }
  }

  // restore old lp relaxation
  std::swap(tmpLp, lp);

  return result;
}

HighsSearch::NodeResult HighsSearch::branch() {
  assert(localdom.getChangedCols().empty());

  assert(nodestack.back().opensubtrees == 2);
  nodestack.back().branchingdecision.column = -1;
  // Without presolve the LP relaxation of the model itself can close the node
  const bool own_model = !inheuristic && !mipsolver.submip &&
                         mipsolver.options_mip_->presolve == kHighsOffString;
  bool bounded_by_own_model = false;
  auto closedByOwnModel = [&]() {
    NodeData& currnode = nodestack.back();
    if (!bounded_by_own_model)
      currnode.lower_bound = std::max(currnode.lower_bound, boundOfOwnModel());
    bounded_by_own_model = true;
    if (currnode.lower_bound != kHighsInf &&
        currnode.lower_bound <= getCutoffBound())
      return false;
    currnode.opensubtrees = 0;
    return true;
  };

  // At the root it can settle everything at once. If the LP solution misses the
  // tolerances once its scaling is taken back, then the search could otherwise
  // go through all such points and never end
  if (own_model && mipsolver.mipdata_->num_nodes == 0 &&
      nodestack.size() == 1 && !lp->unscaledPrimalFeasible(lp->getStatus()) &&
      closedByOwnModel())
    return NodeResult::kLpInfeasible;

  // While there is no solution, a ray that needs a column without a bound
  // proves nothing. A sum of the file can, once its other columns are fixed. So
  // split those first, or the search could split the others without end
  HighsInt split_of_sum = -1;
  if (own_model && getCutoffBound() == kHighsInf &&
      (sumOfFileRefuted(split_of_sum) ||
       (mipsolver.mipdata_->num_nodes ==
            mipsolver.mipdata_->num_nodes_before_run &&
        nodestack.size() == 1 && mipsolver.mipdata_->fileLpIsInfeasible(
                                         mipsolver.orig_model_->col_lower_,
                                         mipsolver.orig_model_->col_upper_)))) {
    nodestack.back().opensubtrees = 0;
    return NodeResult::kLpInfeasible;
  }

  double child_bound = getCurrentLowerBound();
  const NodeResult result =
      split_of_sum == -1 ? splitAtFraction(child_bound) : NodeResult::kOpen;
  NodeData& currnode = nodestack.back();
  assert(currnode.opensubtrees == 2 || currnode.opensubtrees == 0);
  if (currnode.opensubtrees != 2 || result == NodeResult::kSubOptimal)
    return result;

  if (split_of_sum != -1) {
    const double middle = std::floor(0.5 * localdom.col_lower_[split_of_sum] +
                                     0.5 * localdom.col_upper_[split_of_sum]);
    currnode.branchingdecision = {middle, split_of_sum, HighsBoundType::kUpper};
    currnode.branching_point = middle;
  }

  if (currnode.branchingdecision.column == -1) {
    // Without a column to split, the search only goes on because the LP
    // solution violates the model, or because the LP has no result with a
    // proof. The errors of the model itself are smaller
    if (own_model && closedByOwnModel()) return NodeResult::kLpInfeasible;
    if (boundMeetsStartSolution() || !splitWithoutFraction(own_model)) {
      giveUpNode();
      return NodeResult::kLpInfeasible;
    }
    if (currnode.opensubtrees == 0) return NodeResult::kLpInfeasible;
    if (currnode.branchingdecision.column == -1)
      return solveFixedNode(own_model);
  }

  // finally open a new node with the branching decision added
  // and remember that we have one open subtree left
  HighsInt domchgPos = localdom.getDomainChangeStack().size();

  bool passStabilizerToChildNode =
      orbitsValidInChildNode(currnode.branchingdecision);
  localdom.changeBound(currnode.branchingdecision);
  currnode.opensubtrees = 1;
  nodestack.emplace_back(
      std::max(child_bound, currnode.lower_bound), currnode.estimate,
      currnode.nodeBasis,
      passStabilizerToChildNode ? currnode.stabilizerOrbits : nullptr);
  nodestack.back().domgchgStackPos = domchgPos;

  return NodeResult::kBranched;
}
