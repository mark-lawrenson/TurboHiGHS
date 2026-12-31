/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsSearch.h"

#include <functional>
#include <numeric>
#include <tuple>

#include "lp_data/HConst.h"
#include "mip/HighsCutGeneration.h"
#include "mip/HighsDomainChange.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsTrialsAhead.h"
#include "mip/HighsWorkClock.h"
#include "util/HighsIntegers.h"

HighsSearch::HighsSearch(HighsMipWorker& mipworker, HighsPseudocost& pseudocost)
    : mipworker(mipworker),
      mipsolver(mipworker.getMipSolver()),
      lp(nullptr),
      localdom(mipworker.getGlobalDomain()),
      pseudocost(pseudocost) {
  nnodes = 0;
  nleaves = 0;
  treeweight = 0.0;
  depthoffset = 0;
  lpiterations = 0;
  heurlpiterations = 0;
  sblpiterations = 0;
  ndroppedsols = 0;
  unproven_bound = kHighsInf;
  upper_limit = kHighsInf;
  inheuristic = false;
  inbranching = false;
  countTreeWeight = true;
  childselrule = mipsolver.submip ? ChildSelectionRule::kHybridInferenceCost
                                  : ChildSelectionRule::kRootSol;
  // the infeasibility flag is overwritten and lost when setDomainChangeStack is
  // called. therefore, assert that localdom is not infeasible here.
  assert(!this->localdom.infeasible());
  this->localdom.setDomainChangeStack(std::vector<HighsDomainChange>());
}

double HighsSearch::checkSol(const std::vector<double>& sol,
                             bool& integerfeasible) const {
  HighsCDouble objval = 0.0;
  integerfeasible = true;
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    objval += static_cast<HighsCDouble>(sol[i]) * mipsolver.colCost(i);
    assert(std::isfinite(sol[i]));

    if (!integerfeasible || !mipsolver.isColInteger(i)) continue;

    if (fractionality(sol[i]) > getFeasTol()) {
      integerfeasible = false;
    }
  }

  return double(objval);
}

bool HighsSearch::orbitsValidInChildNode(
    const HighsDomainChange& branchChg) const {
  HighsInt branchCol = branchChg.column;
  // if the variable is integral or we are in an up branch the stabilizer only
  // stays valid if the column has been stabilized
  const NodeData& currNode = nodestack.back();
  if (!currNode.stabilizerOrbits ||
      currNode.stabilizerOrbits->orbitCols.empty() ||
      currNode.stabilizerOrbits->isStabilized(branchCol))
    return true;

  // a down branch stays valid if the variable is binary
  if (branchChg.boundtype == HighsBoundType::kUpper &&
      localdom.isGlobalBinary(branchChg.column))
    return true;

  return false;
}

void HighsSearch::applyBranch(HighsDomain& domain,
                              const HighsDomainChange& branch,
                              const StabilizerOrbits* orbits) const {
  domain.changeBound(branch);
  domain.propagate();
  if (domain.infeasible()) return;
  if (orbits)
    orbits->orbitalFixing(domain);
  else
    getSymmetries().propagateOrbitopes(domain);
}

double HighsSearch::getCutoffBound() const {
  return std::min(getUpperLimit(), upper_limit);
}

void HighsSearch::setRINSNeighbourhood(const std::vector<double>& basesol,
                                       const std::vector<double>& relaxsol) {
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (!mipsolver.isColInteger(i)) continue;
    if (localdom.col_lower_[i] == localdom.col_upper_[i]) continue;

    double intval = std::floor(basesol[i] + 0.5);
    if (std::abs(relaxsol[i] - intval) < getFeasTol()) {
      if (localdom.col_lower_[i] < intval)
        localdom.changeBound(HighsBoundType::kLower, i,
                             std::min(intval, localdom.col_upper_[i]),
                             HighsDomain::Reason::unspecified());
      if (localdom.col_upper_[i] > intval)
        localdom.changeBound(HighsBoundType::kUpper, i,
                             std::max(intval, localdom.col_lower_[i]),
                             HighsDomain::Reason::unspecified());
    }
  }
}

void HighsSearch::setRENSNeighbourhood(const std::vector<double>& lpsol) {
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (!mipsolver.isColInteger(i)) continue;
    if (localdom.col_lower_[i] == localdom.col_upper_[i]) continue;

    double downval = std::floor(lpsol[i] + getFeasTol());
    double upval = std::ceil(lpsol[i] - getFeasTol());

    if (localdom.col_lower_[i] < downval) {
      localdom.changeBound(HighsBoundType::kLower, i,
                           std::min(downval, localdom.col_upper_[i]),
                           HighsDomain::Reason::unspecified());
      if (localdom.infeasible()) return;
    }
    if (localdom.col_upper_[i] > upval) {
      localdom.changeBound(HighsBoundType::kUpper, i,
                           std::max(upval, localdom.col_lower_[i]),
                           HighsDomain::Reason::unspecified());
      if (localdom.infeasible()) return;
    }
  }
}

void HighsSearch::createNewNode() {
  nodestack.emplace_back();
  nodestack.back().domgchgStackPos = localdom.getDomainChangeStack().size();
}

void HighsSearch::cutoffNode() { nodestack.back().opensubtrees = 0; }

void HighsSearch::setMinReliable(HighsInt minreliable) {
  pseudocost.setMinReliable(minreliable);
}

bool HighsSearch::stripEmpty() {
  // look only at long runs. Large coefficients would magnify the rounding
  // errors of the right hand side
  constexpr double kMaxCoef = 1000;
  if (++strip.numClosed <= HighsDomain::kUsualClosed) return false;

  double rhs;
  if (!lp->computeDualInfProof(getDomain(), inds, vals, rhs)) return false;

  // the proof is a globally valid inequality. Within the bounds of this node,
  // move all columns to the right hand side except for the integral ones that
  // the node does not bound on both sides
  HighsCDouble upper = rhs;
  double magnitude = std::fabs(rhs);
  size_t len = 0;
  for (size_t i = 0; i != inds.size(); ++i) {
    HighsInt col = inds[i];
    double lb = localdom.col_lower_[col];
    double ub = localdom.col_upper_[col];
    if (mipsolver.isColIntegral(col) && (lb == -kHighsInf || ub == kHighsInf)) {
      inds[len] = col;
      vals[len++] = vals[i];
      continue;
    }
    double bound = vals[i] > 0 ? lb : ub;
    if (std::fabs(bound) == kHighsInf) return false;
    upper -= HighsCDouble(vals[i]) * bound;
    magnitude += std::fabs(vals[i] * bound);
  }
  if (len < 2) return false;
  inds.resize(len);
  vals.resize(len);

  // divide by the first coefficient, since a proof comes with any factor, and
  // scale to coprime integers. The columns have no bound, so that an error in
  // the ratio of two coefficients is not covered by any change of the right
  // hand side: accept rounding errors of the proof only
  const double first = std::fabs(vals[0]);
  for (double& val : vals) val /= first;
  double scale = HighsIntegers::integralScale(vals, getEpsilon(), getEpsilon());
  if (scale == 0.0) return false;
  const double int0 = std::round(scale);
  int64_t divisor = 0;
  for (double& val : vals) {
    double intval = std::round(val * scale);
    if (intval == 0.0 || std::fabs(intval) > kMaxCoef ||
        std::fabs(static_cast<double>(HighsCDouble(val) * int0 - intval)) >
            kHighsTiny * std::fabs(intval))
      return false;
    val = intval;
    divisor = HighsIntegers::gcd(divisor, static_cast<int64_t>(intval));
  }
  // the scale can leave a common divisor
  for (double& val : vals) val /= static_cast<double>(divisor);
  // the proof leaves out terms of up to epsilon and its side is rounded. Once
  // scaled, these errors must stay within the tolerance of the rounding below
  const double factor = int0 / (first * static_cast<double>(divisor));
  if (factor * (getEpsilon() + kHighsTiny * magnitude) > getFeasTol())
    return false;
  upper =
      floor(upper / first * int0 / static_cast<double>(divisor) + getFeasTol());

  double sign = vals[0] > 0 ? 1.0 : -1.0;
  for (double& val : vals) val *= sign;
  if (inds != strip.inds || vals != strip.vals) {
    strip.inds = inds;
    strip.vals = vals;
    strip.lower = -kHighsInf;
    strip.upper = kHighsInf;
  }
  if (sign > 0)
    strip.upper = std::min(strip.upper, static_cast<double>(upper));
  else
    strip.lower = std::max(strip.lower, -static_cast<double>(upper));
  return strip.lower > strip.upper;
}

void HighsSearch::branchDownwards(HighsInt col, double newub,
                                  double branchpoint) {
  openChildNode(col, newub, branchpoint, HighsBoundType::kUpper);
}

void HighsSearch::branchUpwards(HighsInt col, double newlb,
                                double branchpoint) {
  openChildNode(col, newlb, branchpoint, HighsBoundType::kLower);
}

void HighsSearch::openChildNode(HighsInt col, double boundval,
                                double branchpoint, HighsBoundType boundtype) {
  NodeData& currnode = nodestack.back();

  assert(currnode.opensubtrees == 2);
  assert(mipsolver.isColIntegral(col));

  currnode.opensubtrees = 1;
  currnode.branching_point = branchpoint;
  currnode.branchingdecision.column = col;
  currnode.branchingdecision.boundval = boundval;
  currnode.branchingdecision.boundtype = boundtype;

  HighsInt domchgPos = localdom.getDomainChangeStack().size();
  bool passStabilizerToChildNode =
      orbitsValidInChildNode(currnode.branchingdecision);
  localdom.changeBound(currnode.branchingdecision);
  nodestack.emplace_back(
      currnode.lower_bound, currnode.estimate, currnode.nodeBasis,
      passStabilizerToChildNode ? currnode.stabilizerOrbits : nullptr);
  nodestack.back().domgchgStackPos = domchgPos;
}

void HighsSearch::flipBranchingDecision(NodeData& currnode) {
  bool fallbackbranch =
      currnode.branchingdecision.boundval == currnode.branching_point;
  if (currnode.branchingdecision.boundtype == HighsBoundType::kLower) {
    currnode.branchingdecision.boundtype = HighsBoundType::kUpper;
    currnode.branchingdecision.boundval =
        std::floor(currnode.branchingdecision.boundval - 0.5);
  } else {
    currnode.branchingdecision.boundtype = HighsBoundType::kLower;
    currnode.branchingdecision.boundval =
        std::ceil(currnode.branchingdecision.boundval + 0.5);
  }

  if (fallbackbranch)
    currnode.branching_point = currnode.branchingdecision.boundval;
}

void HighsSearch::addBoundExceedingConflict() {
  if (getUpperLimit() != kHighsInf) {
    double rhs;
    if (lp->computeDualProof(getDomain(), getUpperLimit(), inds, vals, rhs)) {
      if (getDomain().infeasible()) return;
      localdom.conflictAnalysis(inds.data(), vals.data(), inds.size(), rhs,
                                getConflictPool(), mipworker.getGlobalDomain(),
                                pseudocost);

      HighsCutGeneration cutGen(*lp, getCutPool());
      mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                                 inds.size(), rhs);
      cutGen.generateConflict(localdom, mipworker.getGlobalDomain(), inds, vals,
                              rhs);
    }
  }
}

void HighsSearch::addInfeasibleConflict() {
  double rhs;
  if (lp->getLpSolver().getModelStatus() == HighsModelStatus::kObjectiveBound)
    lp->performAging();

  if (lp->computeDualInfProof(getDomain(), inds, vals, rhs)) {
    if (getDomain().infeasible()) return;
    // double minactlocal = 0.0;
    // double minactglobal = 0.0;
    // for (HighsInt i = 0; i < int(inds.size()); ++i) {
    //  if (vals[i] > 0.0) {
    //    minactlocal += localdom.col_lower_[inds[i]] * vals[i];
    //    minactglobal += globaldom.col_lower_[inds[i]] * vals[i];
    //  } else {
    //    minactlocal += localdom.col_upper_[inds[i]] * vals[i];
    //    minactglobal += globaldom.col_upper_[inds[i]] * vals[i];
    //  }
    //}
    // HighsInt oldnumcuts = cutpool.getNumCuts();
    localdom.conflictAnalysis(inds.data(), vals.data(), inds.size(), rhs,
                              getConflictPool(), mipworker.getGlobalDomain(),
                              pseudocost);

    HighsCutGeneration cutGen(*lp, getCutPool());
    mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                               inds.size(), rhs);
    cutGen.generateConflict(localdom, mipworker.getGlobalDomain(), inds, vals,
                            rhs);

    // if (cutpool.getNumCuts() > oldnumcuts) {
    //  printf(
    //      "added cut from infeasibility proof with local min activity %g, "
    //      "global min activity %g, and rhs %g\n",
    //      minactlocal, minactglobal, rhs);
    //} else {
    //  printf(
    //      "no cut found for infeasibility proof with local min activity %g, "
    //      "global min "
    //      " activity %g, and rhs % g\n ",
    //      minactlocal, minactglobal, rhs);
    //}
    // HighsInt cutind = cutpool.addCut(inds.data(), vals.data(), inds.size(),
    // rhs); localdom.cutAdded(cutind);
  }
}

const HighsSearch::NodeData* HighsSearch::getParentNodeData() const {
  if (nodestack.size() <= 1) return nullptr;

  return &nodestack[nodestack.size() - 2];
}

void HighsSearch::stashNodeToProcessed(double lb, double estimate,
                                       HighsInt depth) {
  std::vector<HighsInt> branchPositions;
  auto domchgStack = localdom.getReducedDomainChangeStack(branchPositions);
  // mip_warm_install: the basis nearest up the stack
  std::shared_ptr<const HighsBasis> warmBasis;
  if (mipsolver.options_mip_->mip_warm_install) {
    for (auto it = nodestack.rbegin(); it != nodestack.rend(); ++it)
      if (it->nodeBasis) {
        warmBasis = it->nodeBasis;
        break;
      }
    if (!warmBasis) warmBasis = stashedBasis;
    // the nodes of one stash share the copy with their basis's rows
    if (warmBasis != carrySource) {
      carrySource = warmBasis;
      carried = lp->carryRows(warmBasis);
    }
    warmBasis = carried;
  }
  mipworker.processedNodes.emplace_back(
      std::piecewise_construct,
      std::forward_as_tuple(std::move(domchgStack), std::move(branchPositions),
                            lb, estimate, depth, std::move(warmBasis)),
      std::forward_as_tuple(countTreeWeight));
}

void HighsSearch::stashCurrentNode() {
  auto oldchangedcols = localdom.getChangedCols().size();
  bool prune = nodestack.back().lower_bound > getCutoffBound();
  if (!prune) {
    localdom.propagate();
    localdom.clearChangedCols(oldchangedcols);
    prune = localdom.infeasible();
    if (prune)
      localdom.conflictAnalysis(getConflictPool(), mipworker.getGlobalDomain(),
                                pseudocost);
  }
  if (!prune) {
    stashNodeToProcessed(std::max(nodestack.back().lower_bound,
                                  localdom.getObjectiveLowerBound()),
                         nodestack.back().estimate, getCurrentDepth());
  } else {
    mipsolver.mipdata_->debugSolution.nodePruned(localdom, getCutoffBound());
    if (countTreeWeight) treeweight += std::ldexp(1.0, 1 - getCurrentDepth());
  }
  nodestack.back().opensubtrees = 0;
}

void HighsSearch::stashOpenNodes() {
  if (nodestack.empty()) return;

  // get the basis of the node highest up in the tree
  std::shared_ptr<const HighsBasis> basis;
  for (NodeData& nodeData : nodestack) {
    if (nodeData.nodeBasis) {
      basis = std::move(nodeData.nodeBasis);
      break;
    }
  }

  // the nodes stashed below still start from the basis moved out above
  if (mipsolver.options_mip_->mip_warm_install) stashedBasis = basis;

  if (nodestack.back().opensubtrees == 0) backtrack(false);

  while (!nodestack.empty() && !outOfTime()) {
    auto oldchangedcols = localdom.getChangedCols().size();
    bool prune = nodestack.back().lower_bound > getCutoffBound();
    if (!prune) {
      localdom.propagate();
      localdom.clearChangedCols(oldchangedcols);
      prune = localdom.infeasible();
      if (prune)
        localdom.conflictAnalysis(getConflictPool(),
                                  mipworker.getGlobalDomain(), pseudocost);
    }
    if (!prune) {
      stashNodeToProcessed(std::max(nodestack.back().lower_bound,
                                    localdom.getObjectiveLowerBound()),
                           nodestack.back().estimate, getCurrentDepth());
    } else {
      mipsolver.mipdata_->debugSolution.nodePruned(localdom, getCutoffBound());
      if (countTreeWeight) treeweight += std::ldexp(1.0, 1 - getCurrentDepth());
    }
    nodestack.back().opensubtrees = 0;
    backtrack(false);
  }

  if (!nodestack.empty()) {
    // The time is up, and to propagate each open node of a deep dive can take
    // much longer than the dive did. The search ends here and needs only a
    // bound for what is left. So one node stands in for all of these: the whole
    // model, with the least of their bounds
    double lb = kHighsInf;
    double estimate = nodestack.back().estimate;
    for (const NodeData& node : nodestack) {
      if (node.opensubtrees == 0) continue;
      lb = std::min(lb, node.opensubtrees == 1
                            ? std::max(node.lower_bound, node.other_child_lb)
                            : node.lower_bound);
      estimate = std::min(estimate, node.estimate);
    }
    nodestack.clear();
    localdom.backtrackToGlobal();
    if (lb < kHighsInf && lb <= getCutoffBound())
      mipworker.processedNodes.emplace_back(
          std::piecewise_construct,
          std::forward_as_tuple(std::vector<HighsDomainChange>(),
                                std::vector<HighsInt>(), lb, estimate, 1),
          std::forward_as_tuple(false));
  }

  stashedBasis = nullptr;
  lp->flushDomain(localdom);
  if (basis) {
    if ((HighsInt)basis->row_status.size() == lp->numRows())
      lp->setStoredBasis(std::move(basis));
    lp->recoverBasis();
  }
}

void HighsSearch::flushStatistics(HighsMipSolver& mipsolver) {
  mipsolver.mipdata_->num_nodes += nnodes;
  mipsolver.mipdata_->num_leaves += nleaves;
  mipsolver.mipdata_->pruned_treeweight += treeweight;
  mipsolver.mipdata_->total_lp_iterations += lpiterations;
  mipsolver.mipdata_->heuristic_lp_iterations += heurlpiterations;
  mipsolver.mipdata_->sb_lp_iterations += sblpiterations;
  mipsolver.mipdata_->numDroppedSols += ndroppedsols;
  mipsolver.mipdata_->unproven_bound =
      std::min(mipsolver.mipdata_->unproven_bound, unproven_bound);
  resetStatistics();
}

void HighsSearch::resetStatistics() {
  nnodes = 0;
  nleaves = 0;
  treeweight = 0;
  lpiterations = 0;
  heurlpiterations = 0;
  sblpiterations = 0;
  ndroppedsols = 0;
  unproven_bound = kHighsInf;
}

int64_t HighsSearch::getHeuristicLpIterations() const {
  return heurlpiterations + mipsolver.mipdata_->heuristic_lp_iterations;
}

int64_t HighsSearch::getTotalLpIterations() const {
  return lpiterations + mipsolver.mipdata_->total_lp_iterations;
}

int64_t HighsSearch::getLocalLpIterations() const { return lpiterations; }

int64_t& HighsSearch::getLocalNodes() { return nnodes; }

int64_t& HighsSearch::getLocalLeaves() { return nleaves; }

int64_t HighsSearch::getStrongBranchingLpIterations() const {
  return sblpiterations + mipsolver.mipdata_->sb_lp_iterations;
}

void HighsSearch::resetLocalDomain() {
  this->lp->resetToGlobalDomain(getDomain());
  localdom = getDomain();

#ifndef NDEBUG
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    assert(lp->getLpSolver().getLp().col_lower_[i] == localdom.col_lower_[i] ||
           mipsolver.isColContinuous(i));
    assert(lp->getLpSolver().getLp().col_upper_[i] == localdom.col_upper_[i] ||
           mipsolver.isColContinuous(i));
  }
#endif
}

void HighsSearch::installNode(HighsNodeQueue::OpenNode&& node) {
  localdom.setDomainChangeStack(node.domchgstack, node.branchings);
  bool globalSymmetriesValid = true;
  if (mipsolver.mipdata_->globalOrbits) {
    // if global orbits have been computed we check whether they are still valid
    // in this node
    const auto& domchgstack = localdom.getDomainChangeStack();
    for (HighsInt i : localdom.getBranchingPositions()) {
      HighsInt col = domchgstack[i].column;
      if (getSymmetries().columnPosition[col] == -1) continue;

      if (!getDomain().isBinary(col) ||
          (domchgstack[i].boundtype == HighsBoundType::kLower &&
           domchgstack[i].boundval == 1.0)) {
        globalSymmetriesValid = false;
        break;
      }
    }
  }
  nodestack.emplace_back(
      node.lower_bound, node.estimate, nullptr,
      globalSymmetriesValid ? mipsolver.mipdata_->globalOrbits : nullptr);
  subrootsol.clear();
  depthoffset = node.depth - 1;
  if (node.warmBasis)
    lp->warmInstall(node.warmBasis);
  else
    lp->coldInstall();
}

HighsSearch::NodeResult HighsSearch::evaluateNode() {
  assert(!nodestack.empty());
  NodeData& currnode = nodestack.back();
  const NodeData* parent = getParentNodeData();

  const auto& domchgstack = localdom.getDomainChangeStack();

  if (!inheuristic && currnode.lower_bound > mipworker.getOptimalityLimit())
    return NodeResult::kSubOptimal;

  localdom.propagate();

  if (!inheuristic && !localdom.infeasible()) {
    if (getSymmetries().numPerms > 0 && !currnode.stabilizerOrbits &&
        (parent == nullptr || !parent->stabilizerOrbits ||
         !parent->stabilizerOrbits->orbitCols.empty())) {
      currnode.stabilizerOrbits = getSymmetries().computeStabilizerOrbits(
          localdom, stabilizerOrbitWorkspace);
    }

    if (currnode.stabilizerOrbits)
      currnode.stabilizerOrbits->orbitalFixing(localdom);
    else
      getSymmetries().propagateOrbitopes(localdom);
  }
  if (parent != nullptr) {
    int64_t inferences = domchgstack.size() - (currnode.domgchgStackPos + 1);

    pseudocost.addInferenceObservation(
        parent->branchingdecision.column, inferences,
        parent->branchingdecision.boundtype == HighsBoundType::kLower);
  }

  NodeResult result = NodeResult::kOpen;

  const bool shiftable = !inheuristic && !localdom.infeasible() &&
                         mipsolver.mipdata_->shiftable(localdom);
  if (shiftable) {
    // an equally good solution lies outside this node, nearer to where the free
    // steps end. There is nothing to learn for a conflict
    result = NodeResult::kDomainInfeasible;
    localdom.clearChangedCols();
  } else if (localdom.infeasible()) {
    result = NodeResult::kDomainInfeasible;
    localdom.clearChangedCols();
    if (parent != nullptr && parent->lp_objective != -kHighsInf &&
        parent->branching_point != parent->branchingdecision.boundval) {
      bool upbranch =
          parent->branchingdecision.boundtype == HighsBoundType::kLower;
      pseudocost.addCutoffObservation(parent->branchingdecision.column,
                                      upbranch);
    }

    localdom.conflictAnalysis(getConflictPool(), mipworker.getGlobalDomain(),
                              pseudocost);
  } else {
    lp->flushDomain(localdom);
    lp->setObjectiveLimit(getUpperLimit());

#ifndef NDEBUG
    for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
      assert(lp->getLpSolver().getLp().col_lower_[i] ==
                 localdom.col_lower_[i] ||
             mipsolver.isColContinuous(i));
      assert(lp->getLpSolver().getLp().col_upper_[i] ==
                 localdom.col_upper_[i] ||
             mipsolver.isColContinuous(i));
    }
#endif
    int64_t oldnumiters = lp->getNumLpIterations();
    HighsLpRelaxation::Status status = lp->resolveLp(&localdom);
    if (!inheuristic && lp->objectiveUnproven(getCutoffBound()))
      status = lp->improveDuals(&localdom);
    if (lp->solutionViolatesModel()) status = lp->improvePrimal(&localdom);
    lpiterations += lp->getNumLpIterations() - oldnumiters;

    currnode.lower_bound =
        std::max(localdom.getObjectiveLowerBound(), currnode.lower_bound);

    if (localdom.infeasible()) {
      result = NodeResult::kDomainInfeasible;
      localdom.clearChangedCols();
      if (parent != nullptr && parent->lp_objective != -kHighsInf &&
          parent->branching_point != parent->branchingdecision.boundval) {
        bool upbranch =
            parent->branchingdecision.boundtype == HighsBoundType::kLower;
        pseudocost.addCutoffObservation(parent->branchingdecision.column,
                                        upbranch);
      }

      localdom.conflictAnalysis(getConflictPool(), mipworker.getGlobalDomain(),
                                pseudocost);
    } else if (lp->scaledOptimal(status)) {
      lp->storeBasis();
      lp->performAging();

      currnode.nodeBasis = lp->getStoredBasis();
      currnode.estimate = lp->computeBestEstimate(pseudocost);
      currnode.lp_objective = lp->getObjective();

      if (parent != nullptr && parent->lp_objective != -kHighsInf &&
          parent->branching_point != parent->branchingdecision.boundval) {
        double delta =
            parent->branchingdecision.boundval - parent->branching_point;
        double objdelta =
            std::max(0.0, currnode.lp_objective - parent->lp_objective);

        pseudocost.addObservation(parent->branchingdecision.column, delta,
                                  objdelta);
      }

      if (lp->unscaledPrimalFeasible(status)) {
        if (lp->getFractionalIntegers().empty()) {
          double cutoffbnd = getCutoffBound();
          addIncumbent(lp->getLpSolver().getSolution().col_value,
                       lp->getObjective(),
                       inheuristic ? kSolutionSourceHeuristic
                                   : kSolutionSourceEvaluateNode);
          if (getUpperLimit() < cutoffbnd)
            lp->setObjectiveLimit(getUpperLimit());
        }
      }

      if (result == NodeResult::kOpen) {
        if (lp->unscaledDualFeasible(status)) {
          currnode.lower_bound =
              std::max(lp->getObjectiveBound(), currnode.lower_bound);

          // The objective at an integral solution may be a rounding error below
          // that of the incumbent. It closes the node as well if the duals
          // prove it: there is nothing to branch on
          if (currnode.lower_bound > getCutoffBound() ||
              (lp->getFractionalIntegers().empty() &&
               (inheuristic || lp->objectiveProven()) &&
               currnode.lp_objective +
                       kHighsTiny * std::fabs(currnode.lp_objective) >
                   getCutoffBound())) {
            result = NodeResult::kBoundExceeding;
            addBoundExceedingConflict();
          } else if (getUpperLimit() != kHighsInf) {
            if (!inheuristic) {
              double gap = getUpperLimit() - lp->getObjectiveBound();
              lp->computeBasicDegenerateDuals(
                  gap + std::max(10 * getFeasTol(), getEpsilon() * gap),
                  localdom, getDomain(), getConflictPool(),
                  mipworker.getPseudocost(), true);
            }
            HighsRedcostFixing::propagateRedCost(
                mipsolver, localdom, mipworker.getGlobalDomain(), *lp,
                getConflictPool(), mipworker.getPseudocost(), getUpperLimit());
            localdom.propagate();
            if (localdom.infeasible()) {
              result = NodeResult::kDomainInfeasible;
              localdom.clearChangedCols();
              if (parent != nullptr && parent->lp_objective != -kHighsInf &&
                  parent->branching_point !=
                      parent->branchingdecision.boundval) {
                bool upbranch = parent->branchingdecision.boundtype ==
                                HighsBoundType::kLower;
                pseudocost.addCutoffObservation(
                    parent->branchingdecision.column, upbranch);
              }

              localdom.conflictAnalysis(
                  getConflictPool(), mipworker.getGlobalDomain(), pseudocost);
            } else if (!localdom.getChangedCols().empty()) {
              return evaluateNode();
            }
          } else {
            if (!inheuristic) {
              lp->computeBasicDegenerateDuals(kHighsInf, localdom, getDomain(),
                                              getConflictPool(),
                                              mipworker.getPseudocost(), true);
              localdom.propagate();
              if (localdom.infeasible()) {
                result = NodeResult::kDomainInfeasible;
                localdom.clearChangedCols();
                if (parent != nullptr && parent->lp_objective != -kHighsInf &&
                    parent->branching_point !=
                        parent->branchingdecision.boundval) {
                  bool upbranch = parent->branchingdecision.boundtype ==
                                  HighsBoundType::kLower;
                  pseudocost.addCutoffObservation(
                      parent->branchingdecision.column, upbranch);
                }

                localdom.conflictAnalysis(
                    getConflictPool(), mipworker.getGlobalDomain(), pseudocost);
              } else if (!localdom.getChangedCols().empty()) {
                return evaluateNode();
              }
            }
          }
        } else if (lp->getObjective() > getCutoffBound()) {
          // the LP is not solved to dual feasibility due to scaling/numerics
          // therefore we compute a conflict constraint as if the LP was bound
          // exceeding and propagate the local domain again. The lp relaxation
          // class will take care to consider the dual multipliers with an
          // increased zero tolerance due to the dual infeasibility when
          // computing the proof conBoundExceedingstraint.
          addBoundExceedingConflict();
          localdom.propagate();
          if (localdom.infeasible()) {
            result = NodeResult::kBoundExceeding;
          }
        }
      }
    } else if (status == HighsLpRelaxation::Status::kInfeasible) {
      if (lp->getLpSolver().getModelStatus() ==
          HighsModelStatus::kObjectiveBound)
        result = NodeResult::kBoundExceeding;
      else
        result = NodeResult::kLpInfeasible;
      addInfeasibleConflict();
      if (parent != nullptr && parent->lp_objective != -kHighsInf &&
          parent->branching_point != parent->branchingdecision.boundval) {
        bool upbranch =
            parent->branchingdecision.boundtype == HighsBoundType::kLower;
        pseudocost.addCutoffObservation(parent->branchingdecision.column,
                                        upbranch);
      }
    }
  }

  if (result != NodeResult::kOpen) {
    // A free step may drop the node of the debug solution, as it keeps another
    // one that is as good
    if (!shiftable)
      mipsolver.mipdata_->debugSolution.nodePruned(localdom, getCutoffBound());
    treeweight += std::ldexp(1.0, 1 - getCurrentDepth());
    currnode.opensubtrees = 0;
  } else if (!inheuristic) {
    if (currnode.lower_bound > mipworker.getOptimalityLimit()) {
      result = NodeResult::kSubOptimal;
      addBoundExceedingConflict();
    }
  }

  return result;
}

bool HighsSearch::canMatter(const HighsInt col) const {
  if (mipsolver.colCost(col) != 0) return true;
  const HighsSparseMatrix& matrix = mipsolver.model_->a_matrix_;
  for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el) {
    const HighsInt row = matrix.index_[el];
    if (localdom.getMinActivity(row) < mipsolver.rowLower(row) ||
        localdom.getMaxActivity(row) > mipsolver.rowUpper(row))
      return true;
  }
  return false;
}

bool HighsSearch::onlyPointRefuted() const {
  HighsSolution solution;
  solution.col_value.resize(mipsolver.numCol());
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (!mipsolver.isColInteger(i) || !localdom.isFixed(i)) return false;
    solution.col_value[i] = localdom.col_lower_[i];
  }
  solution.value_valid = true;
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.postSolveStack.undoPrimal(*mipsolver.options_mip_, solution, -1,
                                    true);
  return mipdata.integersRefuted(solution.col_value);
}

HighsSolution HighsSearch::roundedLpSolution() const {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const std::vector<double>& lp_value = lp->getSolution().col_value;
  HighsSolution solution;
  solution.col_value.assign(lp_value.begin(),
                            lp_value.begin() + mipsolver.numCol());
  for (HighsInt i : mipdata.integer_cols)
    solution.col_value[i] = std::round(solution.col_value[i]);
  solution.value_valid = true;
  mipsolver.mipdata_->postSolveStack.undoPrimal(*mipsolver.options_mip_,
                                                solution, -1, true);
  return solution;
}

bool HighsSearch::rowsRefuted(const std::vector<HighsInt>& rows) const {
  return mipsolver.mipdata_->integersRefuted(roundedLpSolution().col_value,
                                             &rows);
}

HighsInt HighsSearch::selectColOfViolatedRow(
    std::vector<HighsInt>& orig_rows, bool& within_room) const {
  const HighsLp& orig_model = *mipsolver.orig_model_;
  const HighsLp& model = *mipsolver.model_;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const std::vector<double>& lp_value = lp->getSolution().col_value;
  // Presolve scales the rows even if it is off, so that they can be within the
  // tolerance where those of the model are not
  HighsSolution solution = roundedLpSolution();
  calculateRowValuesQuad(orig_model, solution);
  std::vector<double> rounding_errors;
  for (HighsInt i = 0; i != orig_model.num_row_; ++i)
    if (!mipRowFeasible(orig_model, solution.col_value, i,
                        solution.row_value[i],
                        mipsolver.options_mip_->mip_feasibility_tolerance,
                        rounding_errors))
      orig_rows.push_back(i);
  within_room = orig_rows.empty();
  if (within_room) mipdata.needsRoom(solution.col_value, &orig_rows);
  std::vector<HighsBool> missed(orig_model.num_row_, false);
  for (const HighsInt i : orig_rows) missed[i] = true;
  std::vector<HighsInt> rows;
  std::vector<HighsBool> found(model.num_row_, false);
  for (HighsInt i = 0; i != model.num_row_; ++i) {
    const HighsInt orig_row = mipdata.postSolveStack.getOrigRowIndex(i);
    if (orig_row >= orig_model.num_row_ || !missed[orig_row]) continue;
    rows.push_back(i);
    found[i] = true;
  }

  // Take the column whose rounding changes a violated row the most. Go on to
  // further rows only while there is no column
  HighsInt col = -1;
  double max_change = -1.0;
  const size_t num_violated = rows.size();
  for (size_t k = 0; k != rows.size(); ++k) {
    if (k >= num_violated && col != -1) break;
    const HighsInt* inds;
    const double* vals;
    HighsInt len;
    mipdata.getRow(rows[k], len, inds, vals);
    for (HighsInt j = 0; j != len; ++j) {
      const HighsInt i = inds[j];
      if (localdom.isFixed(i)) continue;
      if (mipsolver.isColIntegral(i)) {
        const double change =
            std::fabs(vals[j] * (lp_value[i] - std::round(lp_value[i])));
        if (change > max_change) {
          max_change = change;
          col = i;
        }
        continue;
      }
      for (HighsInt el = model.a_matrix_.start_[i];
           el != model.a_matrix_.start_[i + 1]; ++el) {
        const HighsInt row = model.a_matrix_.index_[el];
        if (found[row]) continue;
        found[row] = true;
        rows.push_back(row);
      }
    }
  }
  orig_rows.clear();
  for (const HighsInt i : rows) {
    const HighsInt orig_row = mipdata.postSolveStack.getOrigRowIndex(i);
    if (orig_row < orig_model.num_row_) orig_rows.push_back(orig_row);
  }
  return col;
}

bool HighsSearch::sumOfFileRefuted(HighsInt& split) const {
  split = -1;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  // As in boundOfOwnModel(), a column that was merged into another one is zero
  std::vector<HighsInt> reduced_col(mipsolver.orig_model_->num_col_, -1);
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
    reduced_col[mipdata.postSolveStack.getOrigColIndex(i)] = i;
  // A solution can miss the sides by the tolerance. That is far more than the
  // rounding errors here
  const double room = mipdata.fileUnits * mipdata.feastol;
  double widest = 0.0;
  for (const HighsMipSolverData::FileSum& sum : mipdata.fileSums) {
    // What is left for the columns without a bound
    HighsCDouble lower = sum.lower - room;
    HighsCDouble upper = sum.upper + room;
    const bool can_refute = static_cast<double>(upper - lower) < sum.divisor;
    for (const std::pair<HighsInt, double>& term : sum.bounded) {
      const HighsInt col = reduced_col[term.first];
      if (col == -1) continue;
      const double value = term.second;
      const double least = localdom.col_lower_[col];
      const double most = localdom.col_upper_[col];
      lower -= HighsCDouble::product(value, value > 0 ? most : least);
      upper -= HighsCDouble::product(value, value > 0 ? least : most);
      const double width = std::fabs(value) * (most - least);
      if (can_refute && width > widest) {
        widest = width;
        split = col;
      }
    }
    // If a bound is infinite, then so are these, and nothing is refuted
    if (floor(upper / sum.divisor) * sum.divisor < lower) return true;
  }
  return false;
}

double HighsSearch::boundOfOwnModel() {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  HighsLp node_lp = *mipsolver.orig_model_;
  node_lp.integrality_.clear();
  if (node_lp.sense_ == ObjSense::kMaximize) {
    node_lp.sense_ = ObjSense::kMinimize;
    node_lp.offset_ = -node_lp.offset_;
    for (double& cost : node_lp.col_cost_) cost = -cost;
  }
  // An integer column that another one has been merged into, see
  // HPresolve::mergeEqualIntegerColumns(), stands for both of them, and the
  // other one is not needed: it is zero here. The other columns are all there
  std::vector<HighsInt> reduced_col(node_lp.num_col_, -1);
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
    reduced_col[mipdata.postSolveStack.getOrigColIndex(i)] = i;
  assert(
      mipsolver.numCol() +
          static_cast<HighsInt>(mipdata.postSolveStack.numDuplicateColumns()) ==
      node_lp.num_col_);
  auto isIntegral = [&](const HighsInt col) {
    return reduced_col[col] == -1 || mipsolver.isColIntegral(reduced_col[col]);
  };
  // Domain propagation can have a bound of a continuous column where the model
  // has none, and the proof can use it. It is in the units of the scaled model,
  // and domain propagation moves such a bound by up to epsilon if that makes no
  // difference to it
  auto propagated = [&](const std::vector<double>& bounds, const double room) {
    HighsSolution solution;
    solution.value_valid = true;
    solution.col_value = bounds;
    // Any value of an integer column will do, but one of a merged column has to
    // be finite to be split
    for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
      solution.col_value[i] =
          mipsolver.isColIntegral(i)
              ? std::min(std::max(0.0, localdom.col_lower_[i]),
                         localdom.col_upper_[i])
              : bounds[i] + room;
    mipsolver.mipdata_->postSolveStack.undoPrimal(*mipsolver.options_mip_,
                                                  solution, -1, true);
    return std::move(solution.col_value);
  };
  std::vector<double> lower = propagated(localdom.col_lower_, -mipdata.epsilon);
  std::vector<double> upper = propagated(localdom.col_upper_, mipdata.epsilon);
  bool is_leaf = true;
  for (HighsInt i = 0; i != node_lp.num_col_; ++i) {
    if (isIntegral(i)) {
      const HighsInt col = reduced_col[i];
      lower[i] = node_lp.col_lower_[i] =
          col == -1 ? 0.0 : localdom.col_lower_[col];
      upper[i] = node_lp.col_upper_[i] =
          col == -1 ? 0.0 : localdom.col_upper_[col];
      is_leaf = is_leaf && (lower[i] == upper[i] || !canMatter(col));
      continue;
    }
    // A scale can be negative
    if (lower[i] > upper[i]) std::swap(lower[i], upper[i]);
    if (node_lp.col_lower_[i] != -kHighsInf) lower[i] = node_lp.col_lower_[i];
    if (node_lp.col_upper_[i] != kHighsInf) upper[i] = node_lp.col_upper_[i];
  }
  // The solver drops coefficients of up to 1e-12. With a large column such a
  // term can be more than all errors. So a power of two scales a continuous
  // column with one, which makes no error. It stops where the other values of
  // the column would get large
  assert(node_lp.a_matrix_.isColwise());
  const int min_exponent =
      std::ilogb(smallMatrixValue(*mipsolver.options_mip_, true)) + 1;
  const int max_exponent = 20;
  std::vector<double> col_scale(node_lp.num_col_, 1.0);
  std::vector<double> value_rest = mipdata.knowsRemainders()
                                       ? mipdata.valueRemainder
                                       : mipdata.unlimitedRemainder;
  for (HighsInt i = 0; i != node_lp.num_col_; ++i) {
    if (isIntegral(i)) continue;
    const HighsInt start = node_lp.a_matrix_.start_[i];
    const HighsInt end = node_lp.a_matrix_.start_[i + 1];
    int smallest = min_exponent;
    int largest = min_exponent;
    if (node_lp.col_cost_[i] != 0.0)
      largest = std::max(largest, std::ilogb(node_lp.col_cost_[i]));
    for (HighsInt el = start; el != end; ++el) {
      if (node_lp.a_matrix_.value_[el] == 0.0) continue;
      const int exponent = std::ilogb(node_lp.a_matrix_.value_[el]);
      smallest = std::min(smallest, exponent);
      largest = std::max(largest, exponent);
    }
    const int shift = std::min(min_exponent - smallest, max_exponent - largest);
    if (shift <= 0) continue;
    col_scale[i] = std::ldexp(1.0, shift);
    for (HighsInt el = start; el != end; ++el)
      node_lp.a_matrix_.value_[el] *= col_scale[i];
    if (!value_rest.empty())
      for (HighsInt el = start; el != end; ++el) value_rest[el] *= col_scale[i];
    node_lp.col_cost_[i] *= col_scale[i];
    for (double* bound :
         {&node_lp.col_lower_[i], &node_lp.col_upper_[i], &lower[i], &upper[i]})
      *bound /= col_scale[i];
  }
  Highs solver;
  lpiterations += mipdata.solveLpOfModel(node_lp, solver, mipdata.feastol);

  // It still drops such a coefficient of an integer column. So the proofs are
  // about the model with all of them
  const HighsLp& lp = node_lp;
  const HighsLp& solved_lp = solver.getLp();
  const bool has_all_terms =
      solved_lp.a_matrix_.numNz() == lp.a_matrix_.numNz();
  const double tolerance = mipsolver.options_mip_->mip_feasibility_tolerance;
  if (!solver.getSolution().value_valid) return -kHighsInf;

  // The rows are what the user gave, up to the rounding of a number like 0.1 to
  // a double. An integer can also be the double nearest to a number that was
  // none. Near a point that moves the side of a row, or the objective, by the
  // sum of the errors of its terms. miss is how far the point misses a row
  // beyond that and beyond the rounding of its largest term
  std::vector<double> point = solver.getSolution().col_value;
  std::vector<double> row_moves(lp.num_row_);
  std::vector<HighsCDouble> activity(lp.num_row_);
  HighsCDouble objective;
  double cost_error;
  double miss;
  auto rounded = [](const double value) {
    const double size = std::fabs(value);
    return size == 0.0 || size >= kHighsInf
               ? 0.0
               : 0.5 * (std::nextafter(size, kHighsInf) - size);
  };
  // An exact cost has no error if the remainders of the costs are known. At a
  // point that is far out, the rounding of a 1 would be more than any gap. A
  // remainder is a double, and rounded as well
  auto costError = [&](const HighsInt col) {
    const double cost = lp.col_cost_[col];
    if (mipdata.costRemainder.empty()) return rounded(cost);
    const double remainder =
        std::nextafter(std::fabs(mipdata.costRemainder[col]), kHighsInf);
    return remainder * col_scale[col] + kFilePrecision * std::fabs(cost);
  };
  auto evaluatePoint = [&]() {
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      const double row_lower = lp.row_lower_[i];
      const double row_upper = lp.row_upper_[i];
      row_moves[i] = std::max(rounded(row_lower), rounded(row_upper));
      // One of two sides can be the other one minus or plus a range. Then it
      // has the errors of both of these numbers, and that of their difference
      if (row_lower != row_upper && row_lower != -kHighsInf &&
          row_upper != kHighsInf)
        row_moves[i] = rounded(row_lower) + rounded(row_upper) +
                       rounded(row_upper - row_lower);
    }
    std::vector<double> largest(lp.num_row_, 1.0);
    activity.assign(lp.num_row_, 0.0);
    objective = lp.offset_;
    cost_error = rounded(lp.offset_);
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      point[i] =
          std::min(std::max(point[i], lp.col_lower_[i]), lp.col_upper_[i]);
      const double size = std::fabs(point[i]);
      objective += HighsCDouble(lp.col_cost_[i]) * point[i];
      cost_error += costError(i) * size;
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el) {
        const HighsInt row = lp.a_matrix_.index_[el];
        const double value = lp.a_matrix_.value_[el];
        activity[row] += HighsCDouble(value) * point[i];
        row_moves[row] += rounded(value) * size;
        largest[row] = std::max(largest[row], std::fabs(value) * size);
      }
    }
    miss = 0.0;
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      const double room = row_moves[i] + 1e-13 * largest[i];
      if (lp.row_lower_[i] != -kHighsInf)
        miss = std::max(miss, double(lp.row_lower_[i] - activity[i]) - room);
      if (lp.row_upper_[i] != kHighsInf)
        miss = std::max(miss, double(activity[i] - lp.row_upper_[i]) - room);
    }
  };

  // A proof is about every solution of the node, and one far from the point can
  // have much larger errors. So a proof is about the coefficients of the file if
  // they are known. Else their errors count at the largest size that the bounds
  // allow. Without a bound that is infinite, and the row proves nothing. If no
  // reader has rounded a number, then the doubles are the model itself, and any
  // charge will do. So row_moves stays, for a caller who has rounded them
  std::vector<double> size(lp.num_col_, 0.0);
  if (value_rest.empty())
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      size[i] =
          std::max(std::fabs(lower[i]), std::fabs(upper[i])) * col_scale[i];
  std::vector<double> proof_moves = mipdata.unknownReadingErrors(size);
  if (mipdata.knowsRemainders())
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      proof_moves[i] = std::max(std::fabs(mipdata.rowLowerRemainder[i]),
                                std::fabs(mipdata.rowUpperRemainder[i]));
  // The remainders are doubles, and so rounded as well. Times a large column
  // that can be more than what is left between a ray and a point of the file
  if (!value_rest.empty()) {
    std::vector<double> terms(lp.num_row_);
    std::vector<HighsInt> num_term(lp.num_row_);
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el) {
        const HighsInt row = lp.a_matrix_.index_[el];
        terms[row] += std::fabs(lp.a_matrix_.value_[el]) *
                      proofSize(lower[i], upper[i], point[i]);
        ++num_term[row];
      }
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      for (const double side : {lp.row_lower_[i], lp.row_upper_[i]})
        if (std::fabs(side) != kHighsInf) terms[i] += std::fabs(side);
      proof_moves[i] += kFilePrecision * (num_term[i] + 2.0) * terms[i];
    }
  }

  // What the best ray would prove if it didn't pay for zeros
  double unpaid_bound = -kHighsInf;

  // What the multipliers of an LP prove as they are is sometimes better. The
  // columns of that LP have the bounds col_lower and col_upper
  const std::vector<double> zeros(lp.num_col_);
  const HighsLpProofColumns columns{lower.data(), upper.data(), zeros.data(),
                                    zeros.data(), zeros.data()};
  auto prove = [&](Highs& solver, std::vector<double> col_lower,
                   std::vector<double> col_upper,
                   std::vector<double> multipliers, const double* cost) {
    const std::vector<double>& moves =
        mipsolver.orig_model_->has_rounded_numbers_ ? proof_moves : row_moves;
    // A column without a bound can be so far out that its reduced cost counts,
    // however small it is
    auto payForZeros = [&](HighsLpProof proof,
                           const std::vector<double>& multipliers,
                           const std::vector<double>& rest) {
      if (proof.bound == -kHighsInf) return proof;
      if (cost == nullptr)
        unpaid_bound = std::max(unpaid_bound, proof.bound - proof.charge);
      proof.bound -= priceOfExactMultipliers(lp, multipliers, rest, cost,
                                             moves.data(), columns, value_rest,
                                             kFilePrecision);
      return proof.bound == -kHighsInf ? HighsLpProof() : proof;
    };
    const HighsLpProof proof = payForZeros(
        proveLp<HighsCDouble>(lp, multipliers, cost, moves.data(), columns, {},
                              {}, value_rest),
        multipliers, {});
    if (cost == nullptr && provesInfeasible(proof, 0.0)) return proof;
    bool needs_exact = false;
    auto repair = [&](std::vector<double> col_lower,
                      std::vector<double> col_upper,
                      std::vector<double> multipliers) {
      std::vector<double> row_values;
      const std::vector<double> rest = HighsLpRelaxation::repairMultipliers(
          mipsolver, solver, col_lower, col_upper, 0.0, cost == nullptr,
          multipliers, row_values, {},
          has_all_terms ? value_rest : std::vector<double>(), {}, &needs_exact);
      // The bounds and sides that it has put where there are none hold only for
      // the LP in doubles
      return payForZeros(
          proveLp<HighsCDouble>(lp, multipliers, cost, moves.data(), columns,
                                rest, {}, value_rest),
          multipliers, rest);
    };
    HighsLpProof repaired = repair(col_lower, col_upper, multipliers);
    if (needs_exact && proof.bound == -kHighsInf &&
        repaired.bound == -kHighsInf) {
      repaired = repair(col_lower, col_upper, multipliers);
      if (needs_exact) repaired = HighsLpProof();
    }
    return repaired.bound - repaired.charge > proof.bound - proof.charge
               ? repaired
               : proof;
  };

  // Whether the node has a point at all, as far as the rays tell
  bool has_point = true;
  bool asked_file = false;
  auto provesNoPoint = [&](Highs& solver, std::vector<double>& col_lower,
                           std::vector<double>& col_upper) {
    HVector ray;
    ray.setup(lp.num_row_);
    auto rayProvesIt = [&](const double sign) {
      std::vector<double> multipliers = ray.array;
      for (double& multiplier : multipliers) multiplier *= sign;
      // These are the rows of the model itself, and a solution can miss each of
      // them by the tolerance. If every integer column is fixed, then the
      // search has already looked for one here. So the node has no point then
      // even if the ray proves that by less, and one within the tolerance can
      // be much too good
      double room = 0.0;
      if (!is_leaf)
        for (const double multiplier : multipliers)
          room += tolerance * std::fabs(multiplier);
      unpaid_bound = -kHighsInf;
      const HighsLpProof proof =
          prove(solver, col_lower, col_upper, multipliers, nullptr);
      has_point = has_point && !provesInfeasible(proof, 0.0);
      if (provesInfeasible(proof, proof.charge + room)) return true;
      // There can be a ray of the file far from this one
      if (unpaid_bound <= room || asked_file) return false;
      asked_file = true;
      std::vector<double> file_lower = lower;
      std::vector<double> file_upper = upper;
      for (HighsInt i = 0; i != lp.num_col_; ++i) {
        file_lower[i] *= col_scale[i];
        file_upper[i] *= col_scale[i];
      }
      return mipdata.fileLpIsInfeasible(file_lower, file_upper);
    };
    bool has_ray = false;
    if (solver.getModelStatus() == HighsModelStatus::kInfeasible)
      solver.getDualRaySparse(has_ray, ray);
    if (has_ray && rayProvesIt(1.0)) return true;
    const HighsSolution& solution = solver.getSolution();
    std::vector<HighsInt> basic_variables(lp.num_row_);
    if (!solution.value_valid ||
        solver.getBasicVariables(basic_variables.data()) != HighsStatus::kOk)
      return false;
    // Simplex gives up on an LP that is infeasible by little more than the
    // tolerance, and accepts a point within it. The row of a basic variable
    // that violates its bounds can still prove that the LP has no point
    const HighsLp& solved = solver.getLp();
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      const HighsInt col = basic_variables[i];
      const HighsInt row = -col - 1;
      const double value =
          col < 0 ? solution.row_value[row] : solution.col_value[col];
      if (value >=
              (col < 0 ? solved.row_lower_[row] : solved.col_lower_[col]) &&
          value <= (col < 0 ? solved.row_upper_[row] : solved.col_upper_[col]))
        continue;
      solver.getBasisInverseRowSparse(i, ray);
      if (rayProvesIt(1.0) || rayProvesIt(-1.0)) return true;
    }
    return false;
  };

  double bound = -kHighsInf;
  // Takes the bound that the duals of an LP prove, and returns whether it
  // settles the node: the point attains it and misses the rows by no more than
  // max_miss. A point that comes near it can be the next incumbent. The search
  // can miss that, because its own LP has scaled rows
  auto settledBy = [&](Highs& solver, std::vector<double>& col_lower,
                       std::vector<double>& col_upper, const double max_miss) {
    if (!solver.getSolution().dual_valid) return false;
    const HighsLpProof proof =
        prove(solver, col_lower, col_upper, solver.getSolution().row_dual,
              lp.col_cost_.data());
    const double value = static_cast<double>(objective);
    const double proven = proof.bound - proof.charge - cost_error;
    // A point that misses its rows by the tolerance can be far below what the
    // duals prove. If its value is above that, then it is no bound: it can come
    // from an LP that simplex didn't solve. The errors of the costs are those
    // of its value too. A point that keeps to all rows is compared with what
    // the duals prove without the moves of the rows
    const bool near = std::fabs(proven - value) <=
                      10 * tolerance * std::max(1.0, std::fabs(value));
    const double lowest = miss > 0.0 ? proof.bound - proof.charge : proof.bound;
    const bool attained =
        near && value - lowest <= this->lp->objectiveTolerance(
                                      value - mipsolver.model_->offset_);
    bound = std::max(bound, attained ? value : proven);
    if (!near || miss > max_miss) return false;
    // If the node has no point, then one that is only within the tolerance is
    // left to the search. But one that misses its rows by no more than rounding
    // errors counts, or the search could go on without end
    if (!has_point && miss > 0.0) return attained;
    std::vector<double> solution = point;
    for (HighsInt i = 0; i != lp.num_col_; ++i) solution[i] *= col_scale[i];
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (!isIntegral(i)) continue;
      if (fractionality(solution[i]) > tolerance) return attained;
      solution[i] = std::round(solution[i]);
    }
    addIncumbent(mipdata.postSolveStack.getReducedPrimalSolution(solution),
                 value - mipsolver.model_->offset_,
                 kSolutionSourceEvaluateNode);
    return attained;
  };

  evaluatePoint();
  if (provesNoPoint(solver, lower, upper)) return kHighsInf;
  if (settledBy(solver, lower, upper, 0.0))
    return bound - mipsolver.model_->offset_;

  // Simplex stops at a point that misses its rows by less than the tolerance.
  // At a basis that is nearly singular that point can be much too good, and the
  // multipliers are so large that the moves of the rows leave the objective
  // open. If each row is widened by its move, then the LP has a solution that
  // attains what its duals prove, and that misses the rows of the model by no
  // more than rounding errors. The moves are far below the tolerance. So the
  // columns of the next LP are the steps from this point, and all its sides are
  // scaled up as far as the misses allow
  const double scale =
      std::ldexp(1.0, miss <= tolerance ? 40 : 20 - std::ilogb(miss));
  HighsLp step_lp = lp;
  step_lp.offset_ = 0.0;
  std::vector<double> step_lower(lp.num_col_);
  std::vector<double> step_upper(lp.num_col_);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    step_lp.col_lower_[i] = (lp.col_lower_[i] - point[i]) * scale;
    step_lp.col_upper_[i] = (lp.col_upper_[i] - point[i]) * scale;
    step_lower[i] = (lower[i] - point[i]) * scale;
    step_upper[i] = (upper[i] - point[i]) * scale;
  }
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    if (lp.row_lower_[i] != -kHighsInf)
      step_lp.row_lower_[i] =
          static_cast<double>(lp.row_lower_[i] - activity[i] - row_moves[i]) *
          scale;
    if (lp.row_upper_[i] != kHighsInf)
      step_lp.row_upper_[i] =
          static_cast<double>(lp.row_upper_[i] - activity[i] + row_moves[i]) *
          scale;
  }
  Highs step_solver;
  lpiterations +=
      mipdata.solveLpOfModel(std::move(step_lp), step_solver, mipdata.feastol);
  const HighsSolution& step = step_solver.getSolution();
  if (step.value_valid) {
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      point[i] += step.col_value[i] / scale;
    evaluatePoint();
    if (provesNoPoint(step_solver, step_lower, step_upper)) return kHighsInf;
    settledBy(step_solver, step_lower, step_upper, tolerance);
  }

  // The rows of a ray without a proof contradict each other by less than their
  // errors, and then the LP has no bound. What the other rows prove holds as
  // well
  HighsLp rest_lp = lp;
  Highs rest_solver;
  auto dropRowsOfRay = [&](Highs& last) {
    HVector ray;
    ray.setup(lp.num_row_);
    bool has_ray = false;
    if (last.getModelStatus() == HighsModelStatus::kInfeasible)
      last.getDualRaySparse(has_ray, ray);
    bool dropped = false;
    for (HighsInt i = 0; has_ray && i != lp.num_row_; ++i) {
      if (ray.array[i] == 0.0 || (rest_lp.row_lower_[i] == -kHighsInf &&
                                  rest_lp.row_upper_[i] == kHighsInf))
        continue;
      rest_lp.row_lower_[i] = -kHighsInf;
      rest_lp.row_upper_[i] = kHighsInf;
      dropped = true;
    }
    if (dropped)
      lpiterations +=
          mipdata.solveLpOfModel(rest_lp, rest_solver, mipdata.feastol);
    return dropped;
  };
  if (dropRowsOfRay(solver)) {
    while (dropRowsOfRay(rest_solver));
    if (rest_solver.getModelStatus() == HighsModelStatus::kOptimal) {
      point = rest_solver.getSolution().col_value;
      evaluatePoint();
      const HighsLpProof proof =
          prove(rest_solver, lower, upper, rest_solver.getSolution().row_dual,
                lp.col_cost_.data());
      bound = std::max(bound, proof.bound - proof.charge - cost_error);
    }
  }
  return bound - mipsolver.model_->offset_;
}

void HighsSearch::evaluateDiveNode() {
  // A dive goes on from the LP solution of each node that stays open. If the LP
  // ends with an error, then there may be none. The dive drops the node then,
  // which claims nothing about it: a dive only looks for solutions
  evaluateNode();
  if (!currentNodePruned() && !lp->getSolution().value_valid) cutoffNode();
}

bool HighsSearch::backtrack(bool recoverBasis) {
  if (nodestack.empty()) return false;
  assert(!nodestack.empty());
  assert(nodestack.back().opensubtrees == 0);
  while (true) {
    while (nodestack.back().opensubtrees == 0) {
      if (!recoverBasis && outOfTime()) return true;
      countTreeWeight = true;
      depthoffset += nodestack.back().skipDepthCount;
      if (nodestack.size() == 1) {
        if (recoverBasis && nodestack.back().nodeBasis)
          lp->setStoredBasis(std::move(nodestack.back().nodeBasis));
        nodestack.pop_back();
        localdom.backtrackToGlobal();
        lp->flushDomain(localdom);
        if (recoverBasis) lp->recoverBasis();
        return false;
      }

      nodestack.pop_back();
#ifndef NDEBUG
      HighsDomainChange branchchg =
#endif
          localdom.backtrack();

      if (nodestack.back().opensubtrees != 0) {
        countTreeWeight = nodestack.back().skipDepthCount == 0;
        // repropagate the node, as it may have become infeasible due to
        // conflicts
        HighsInt oldNumDomchgs = localdom.getNumDomainChanges();
        size_t oldNumChangedCols = localdom.getChangedCols().size();
        localdom.propagate();
        if (!localdom.infeasible() &&
            oldNumDomchgs != localdom.getNumDomainChanges()) {
          if (nodestack.back().stabilizerOrbits)
            nodestack.back().stabilizerOrbits->orbitalFixing(localdom);
          else
            getSymmetries().propagateOrbitopes(localdom);
        }
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(getConflictPool(),
                                    mipworker.getGlobalDomain(), pseudocost);
          localdom.clearChangedCols(oldNumChangedCols);
          if (countTreeWeight)
            treeweight += std::ldexp(1.0, -getCurrentDepth());
          nodestack.back().opensubtrees = 0;
        }
      }

      assert(
          (branchchg.boundtype == HighsBoundType::kLower &&
           branchchg.boundval >= nodestack.back().branchingdecision.boundval) ||
          (branchchg.boundtype == HighsBoundType::kUpper &&
           branchchg.boundval <= nodestack.back().branchingdecision.boundval));
      assert(branchchg.boundtype ==
             nodestack.back().branchingdecision.boundtype);
      assert(branchchg.column == nodestack.back().branchingdecision.column);
    }

    NodeData& currnode = nodestack.back();

    assert(currnode.opensubtrees == 1);
    currnode.opensubtrees = 0;
    flipBranchingDecision(currnode);
    HighsInt domchgPos = localdom.getDomainChangeStack().size();

    size_t numChangedCols = localdom.getChangedCols().size();
    bool passStabilizerToChildNode =
        orbitsValidInChildNode(currnode.branchingdecision);
    localdom.changeBound(currnode.branchingdecision);
    double nodelb = std::max(currnode.lower_bound, currnode.other_child_lb);
    bool prune = nodelb > getCutoffBound() || localdom.infeasible();
    if (!prune) {
      localdom.propagate();
      prune = localdom.infeasible();
      if (prune)
        localdom.conflictAnalysis(getConflictPool(),
                                  mipworker.getGlobalDomain(), pseudocost);
    }
    if (!prune) {
      getSymmetries().propagateOrbitopes(localdom);
      prune = localdom.infeasible();
    }
    if (!prune && passStabilizerToChildNode && currnode.stabilizerOrbits) {
      currnode.stabilizerOrbits->orbitalFixing(localdom);
      prune = localdom.infeasible();
    }
    if (prune) {
      localdom.backtrack();
      localdom.clearChangedCols(numChangedCols);
      if (countTreeWeight) treeweight += std::ldexp(1.0, -getCurrentDepth());
      continue;
    }
    nodestack.emplace_back(
        nodelb, currnode.estimate, currnode.nodeBasis,
        passStabilizerToChildNode ? currnode.stabilizerOrbits : nullptr);

    lp->flushDomain(localdom);
    nodestack.back().domgchgStackPos = domchgPos;
    break;
  }

  if (recoverBasis && nodestack.back().nodeBasis) {
    lp->setStoredBasis(nodestack.back().nodeBasis);
    lp->recoverBasis();
  }

  return true;
}

bool HighsSearch::backtrackPlunge() {
  const std::vector<HighsDomainChange>& domchgstack =
      localdom.getDomainChangeStack();

  if (nodestack.empty()) return false;
  assert(!nodestack.empty());
  assert(nodestack.back().opensubtrees == 0);

  while (true) {
    while (nodestack.back().opensubtrees == 0) {
      countTreeWeight = true;
      depthoffset += nodestack.back().skipDepthCount;

      if (nodestack.size() == 1) {
        if (nodestack.back().nodeBasis)
          lp->setStoredBasis(std::move(nodestack.back().nodeBasis));
        nodestack.pop_back();
        localdom.backtrackToGlobal();
        lp->flushDomain(localdom);
        lp->recoverBasis();
        return false;
      }

      nodestack.pop_back();
#ifndef NDEBUG
      HighsDomainChange branchchg =
#endif
          localdom.backtrack();

      if (nodestack.back().opensubtrees != 0) {
        countTreeWeight = nodestack.back().skipDepthCount == 0;
        // repropagate the node, as it may have become infeasible due to
        // conflicts
        HighsInt oldNumDomchgs = localdom.getNumDomainChanges();
        HighsInt oldNumChangedCols = localdom.getChangedCols().size();
        localdom.propagate();
        if (!localdom.infeasible() &&
            oldNumDomchgs != localdom.getNumDomainChanges()) {
          if (nodestack.back().stabilizerOrbits)
            nodestack.back().stabilizerOrbits->orbitalFixing(localdom);
          else
            getSymmetries().propagateOrbitopes(localdom);
        }
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(getConflictPool(),
                                    mipworker.getGlobalDomain(), pseudocost);
          localdom.clearChangedCols(oldNumChangedCols);
          if (countTreeWeight)
            treeweight += std::ldexp(1.0, -getCurrentDepth());
          nodestack.back().opensubtrees = 0;
        }
      }

      assert(
          (branchchg.boundtype == HighsBoundType::kLower &&
           branchchg.boundval >= nodestack.back().branchingdecision.boundval) ||
          (branchchg.boundtype == HighsBoundType::kUpper &&
           branchchg.boundval <= nodestack.back().branchingdecision.boundval));
      assert(branchchg.boundtype ==
             nodestack.back().branchingdecision.boundtype);
      assert(branchchg.column == nodestack.back().branchingdecision.column);
    }

    NodeData& currnode = nodestack.back();

    assert(currnode.opensubtrees == 1);
    currnode.opensubtrees = 0;
    flipBranchingDecision(currnode);

    HighsInt domchgPos = domchgstack.size();
    size_t numChangedCols = localdom.getChangedCols().size();
    bool passStabilizerToChildNode =
        orbitsValidInChildNode(currnode.branchingdecision);
    localdom.changeBound(currnode.branchingdecision);
    double nodelb = std::max(currnode.lower_bound, currnode.other_child_lb);
    bool prune = nodelb > getCutoffBound() || localdom.infeasible();
    if (!prune) {
      localdom.propagate();
      prune = localdom.infeasible();
      if (prune)
        localdom.conflictAnalysis(getConflictPool(),
                                  mipworker.getGlobalDomain(), pseudocost);
    }
    if (!prune) {
      getSymmetries().propagateOrbitopes(localdom);
      prune = localdom.infeasible();
    }
    if (!prune && passStabilizerToChildNode && currnode.stabilizerOrbits) {
      currnode.stabilizerOrbits->orbitalFixing(localdom);
      prune = localdom.infeasible();
    }
    if (prune) {
      localdom.backtrack();
      localdom.clearChangedCols(numChangedCols);
      if (countTreeWeight) treeweight += std::ldexp(1.0, -getCurrentDepth());
      continue;
    }

    nodelb = std::max(nodelb, localdom.getObjectiveLowerBound());
    bool nodeToQueue = nodelb > mipworker.getOptimalityLimit();

    if (nodeToQueue) {
      // if (!mipsolver.submip) printf("node goes to queue\n");
      stashNodeToProcessed(nodelb, nodestack.back().estimate,
                           getCurrentDepth() + 1);
      localdom.backtrack();
      localdom.clearChangedCols(numChangedCols);
      continue;
    }
    nodestack.emplace_back(
        nodelb, currnode.estimate, currnode.nodeBasis,
        passStabilizerToChildNode ? currnode.stabilizerOrbits : nullptr);

    lp->flushDomain(localdom);
    nodestack.back().domgchgStackPos = domchgPos;
    break;
  }

  if (nodestack.back().nodeBasis) {
    lp->setStoredBasis(nodestack.back().nodeBasis);
    lp->recoverBasis();
  }

  return true;
}

bool HighsSearch::backtrackUntilDepth(HighsInt targetDepth) {
  if (nodestack.empty()) return false;
  assert(!nodestack.empty());
  if (getCurrentDepth() >= targetDepth) nodestack.back().opensubtrees = 0;

  while (nodestack.back().opensubtrees == 0) {
    depthoffset += nodestack.back().skipDepthCount;
    nodestack.pop_back();

#ifndef NDEBUG
    HighsDomainChange branchchg =
#endif
        localdom.backtrack();
    if (nodestack.empty()) {
      lp->flushDomain(localdom);
      return false;
    }
    assert(
        (branchchg.boundtype == HighsBoundType::kLower &&
         branchchg.boundval >= nodestack.back().branchingdecision.boundval) ||
        (branchchg.boundtype == HighsBoundType::kUpper &&
         branchchg.boundval <= nodestack.back().branchingdecision.boundval));
    assert(branchchg.boundtype == nodestack.back().branchingdecision.boundtype);
    assert(branchchg.column == nodestack.back().branchingdecision.column);

    if (getCurrentDepth() >= targetDepth) nodestack.back().opensubtrees = 0;
  }

  NodeData& currnode = nodestack.back();
  assert(currnode.opensubtrees == 1);
  currnode.opensubtrees = 0;
  flipBranchingDecision(currnode);

  HighsInt domchgPos = localdom.getDomainChangeStack().size();
  bool passStabilizerToChildNode =
      orbitsValidInChildNode(currnode.branchingdecision);
  localdom.changeBound(currnode.branchingdecision);
  nodestack.emplace_back(
      currnode.lower_bound, currnode.estimate, currnode.nodeBasis,
      passStabilizerToChildNode ? currnode.stabilizerOrbits : nullptr);

  lp->flushDomain(localdom);
  nodestack.back().domgchgStackPos = domchgPos;
  if (nodestack.back().nodeBasis &&
      (HighsInt)nodestack.back().nodeBasis->row_status.size() ==
          lp->getLp().num_row_)
    lp->setStoredBasis(nodestack.back().nodeBasis);
  lp->recoverBasis();

  return true;
}

HighsSearch::NodeResult HighsSearch::dive(int64_t nodeLim) {
  reliableatnode.clear();

  do {
    ++nnodes;
    NodeResult result = evaluateNode();
    HighsRoundEnd::publishWorkClock();

    if (checkLimits(nnodes)) return result;

    if (result != NodeResult::kOpen) return result;

    result = branch();
    if (result != NodeResult::kBranched) return result;
    if (nnodes >= nodeLim) return result;
  } while (true);
}

void HighsSearch::solveDepthFirst(int64_t maxbacktracks, int64_t maxnodes) {
  do {
    if (maxbacktracks == 0) break;

    NodeResult result = dive(maxnodes);
    // if a limit was reached the result might be open
    if (result == NodeResult::kOpen) break;
    if (nnodes >= maxnodes) break;

    --maxbacktracks;

  } while (backtrack());
}

double HighsSearch::getFeasTol() const { return mipsolver.mipdata_->feastol; }

double HighsSearch::getUpperLimit() const {
  if (!mipsolver.mipdata_->parallelLockActive()) {
    return mipsolver.mipdata_->upper_limit;
  } else {
    return mipworker.upper_limit;
  }
}

double HighsSearch::getEpsilon() const { return mipsolver.mipdata_->epsilon; }

const std::vector<double>& HighsSearch::getRootLpSol() const {
  return mipsolver.mipdata_->rootlpsol;
}

const std::vector<HighsInt>& HighsSearch::getIntegralCols() const {
  return mipsolver.mipdata_->integral_cols;
}

HighsDomain& HighsSearch::getDomain() const {
  return mipworker.getGlobalDomain();
}

HighsConflictPool& HighsSearch::getConflictPool() const {
  return mipworker.getConflictPool();
}

HighsCutPool& HighsSearch::getCutPool() const { return mipworker.getCutPool(); }

const HighsNodeQueue& HighsSearch::getNodeQueue() const {
  return mipsolver.mipdata_->nodequeue;
}

bool HighsSearch::checkLimits(int64_t nodeOffset,
                              const char* message) const {
  if (mipsolver.mipdata_->parallelLockActive()) {
    return checkLocalLimits();
  };
  return mipsolver.mipdata_->checkLimits(nodeOffset, message);
}

bool HighsSearch::checkLocalLimits() const {
  if (mipsolver.mipdata_->terminatorActive())
    if (mipsolver.mipdata_->terminatorTerminated()) return true;

  const int64_t stop =
      mipsolver.mipdata_->worker_clock_stop.load(std::memory_order_relaxed);
  if (stop <= HighsWorkClock::read()) {
    return true;
  }

  if (!mipsolver.submip && mipworker.upper_bound < kHighsInf &&
      mipsolver.options_mip_->objective_target > -kHighsInf) {
    const double internal_target =
        static_cast<HighsInt>(mipsolver.orig_model_->sense_) *
            mipsolver.options_mip_->objective_target -
        mipsolver.model_->offset_;
    if (mipworker.upper_bound < internal_target) {
      return true;
    }
  }

  if (mipsolver.options_mip_->mip_max_nodes != kHighsIInf &&
      mipsolver.mipdata_->num_nodes + nnodes >=
          mipsolver.options_mip_->mip_max_nodes) {
    return true;
  }

  if (mipsolver.options_mip_->mip_max_leaves != kHighsIInf &&
      mipsolver.mipdata_->num_leaves + nleaves >=
          mipsolver.options_mip_->mip_max_leaves) {
    return true;
  }

  if (mipsolver.options_mip_->time_limit < kHighsInf &&
      mipsolver.timer_.read() >= mipsolver.options_mip_->time_limit) {
    return true;
  }

  return false;
}

bool HighsSearch::outOfTime() const {
  return mipsolver.timer_.read() >= mipsolver.options_mip_->time_limit;
}

HighsSymmetries& HighsSearch::getSymmetries() const {
  return mipsolver.mipdata_->symmetries;
}

bool HighsSearch::addIncumbent(const std::vector<double>& sol, double solobj,
                               const int solution_source,
                               const bool print_display_line) {
  if (mipsolver.mipdata_->parallelLockActive()) {
    return mipworker.addIncumbent(sol, solobj, solution_source);
  } else {
    return mipsolver.mipdata_->addIncumbent(sol, solobj, solution_source,
                                            print_display_line);
  }
}
