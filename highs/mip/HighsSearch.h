/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_SEARCH_H_
#define HIGHS_SEARCH_H_

#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

#include "mip/HighsConflictPool.h"
#include "mip/HighsDebugSol.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsNodeQueue.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsSeparation.h"
#include "presolve/HighsSymmetry.h"
#include "util/HighsHash.h"

class HighsMipSolver;
class HighsMipWorker;
class HighsImplications;
class HighsCliqueTable;
class HighsTrialsAhead;

class HighsSearch {
 public:
  HighsMipWorker& mipworker;

  const HighsMipSolver& mipsolver;
  HighsLpRelaxation* lp;
  HighsDomain localdom;
  HighsPseudocost& pseudocost;
  HighsRandom random;
  int64_t nnodes;
  int64_t nleaves;
  int64_t lpiterations;
  int64_t heurlpiterations;
  int64_t sblpiterations;
  HighsInt ndroppedsols;
  // The least bound of the nodes that were given up without a proof, in the
  // space of the model
  double unproven_bound;
  double upper_limit;
  HighsCDouble treeweight;
  std::vector<HighsInt> inds;
  std::vector<double> vals;
  HighsInt depthoffset;
  bool inbranching;
  bool inheuristic;
  bool countTreeWeight;

 public:
  enum class ChildSelectionRule {
    kUp,
    kDown,
    kRootSol,
    kObj,
    kRandom,
    kBestCost,
    kWorstCost,
    kDisjunction,
    kHybridInferenceCost,
  };

  enum class NodeResult {
    kBoundExceeding,
    kDomainInfeasible,
    kLpInfeasible,
    kBranched,
    kSubOptimal,
    kOpen,
  };

 private:
  ChildSelectionRule childselrule;

  struct NodeData {
    double lower_bound;
    double estimate;
    double branching_point;
    // we store the lp objective separately to the lower bound since the lower
    // bound could be above the LP objective when cuts age out or below when the
    // LP is unscaled dual infeasible and it is not set. We still want to use
    // the objective for pseudocost updates and tiebreaking of best bound node
    // selection
    double lp_objective;
    double other_child_lb;
    std::shared_ptr<const HighsBasis> nodeBasis;
    std::shared_ptr<const StabilizerOrbits> stabilizerOrbits;
    HighsDomainChange branchingdecision;
    HighsInt domgchgStackPos;
    uint8_t skipDepthCount;
    uint8_t opensubtrees;

    NodeData(double parentlb = -kHighsInf, double parentestimate = -kHighsInf,
             std::shared_ptr<const HighsBasis> parentBasis = nullptr,
             std::shared_ptr<const StabilizerOrbits> stabilizerOrbits = nullptr)
        : lower_bound(parentlb),
          estimate(parentestimate),
          branching_point(0.0),
          lp_objective(-kHighsInf),
          other_child_lb(parentlb),
          nodeBasis(std::move(parentBasis)),
          stabilizerOrbits(std::move(stabilizerOrbits)),
          branchingdecision{0.0, -1, HighsBoundType::kLower},
          domgchgStackPos(-1),
          skipDepthCount(0),
          opensubtrees(2) {}
  };

  enum ReliableFlags {
    kUpReliable = 1,
    kDownReliable = 2,
    kReliable = kDownReliable | kUpReliable,
  };

  std::vector<double> subrootsol;
  std::vector<NodeData> nodestack;
  // buffers of Trials, kept to reuse their memory
  struct {
    std::vector<double> upscore;
    std::vector<double> downscore;
    std::vector<HighsBool> upscorereliable;
    std::vector<HighsBool> downscorereliable;
    std::vector<double> upbound;
    std::vector<double> downbound;
    std::vector<std::pair<double, HighsInt>> askqueue;
  } sbBuffers;
  // A node can have a feasible LP and no integral point in a strip
  // lower <= sum vals_i * x_inds_i <= upper that is unbounded along its
  // direction. Closing one side of a fractional column at a time then never
  // ends. This is the strip that the infeasible LPs of branch() have proved for
  // the current node, with integral coefficients and sides
  struct {
    int64_t numClosed;
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    double lower;
    double upper;
  } strip;
  StabilizerOrbitWorkspace stabilizerOrbitWorkspace;
  HighsHashTable<HighsInt, int> reliableatnode;
  // Trials that threads without a worker solve
  std::shared_ptr<HighsTrialsAhead> trialsAhead;

  // add the proof of the last infeasible LP to the strip, and return whether
  // the strip has no integral point
  bool stripEmpty();

  int branchingVarReliableAtNodeFlags(HighsInt col) const {
    auto it = reliableatnode.find(col);
    if (it == nullptr) return 0;
    return *it;
  }

  bool branchingVarReliableAtNode(HighsInt col) const {
    auto it = reliableatnode.find(col);
    if (it == nullptr || *it != kReliable) return false;

    return true;
  }

  void markBranchingVarUpReliableAtNode(HighsInt col) {
    reliableatnode[col] |= kUpReliable;
  }

  void markBranchingVarDownReliableAtNode(HighsInt col) {
    reliableatnode[col] |= kDownReliable;
  }

  bool orbitsValidInChildNode(const HighsDomainChange& branchChg) const;

  // Changes a bound of a copy of the node's domain as the search does for a
  // branch, and propagates it. The orbits are those of the node if they are
  // valid in this child, else null
  void applyBranch(HighsDomain& domain, const HighsDomainChange& branch,
                   const StabilizerOrbits* orbits) const;

  void openChildNode(HighsInt col, double boundval, double branchpoint,
                     HighsBoundType boundtype);

  void stashNodeToProcessed(double lb, double estimate, HighsInt depth);

  // The parts of branch(), in HighsBranching.cpp
  class Trials;
  // Splits the node at a fractional column, if there is one. Before that it can
  // close one side after another, which changes the LP solution. Gives the
  // bound of the side that comes first
  NodeResult splitAtFraction(double& child_bound);
  // Says how many samples a pseudocost needs so that nothing is tried. Returns
  // the most LP iterations that all trials may take
  int64_t limitTrials(HighsInt minrel, HighsInt& own_minrel);
  // The place of a column in the list of fractional ones, or -1 if a trial has
  // changed the node
  HighsInt selectBranchingCandidate(int64_t maxSbIters, double& downNodeLb,
                                    double& upNodeLb);
  // Which side of a split comes first
  bool upSideFirst(HighsInt col, double value);

  // Splits the node although no column is fractional. The LP solution violates
  // the model then, or the LP has no result with a proof. It can close the node
  // instead. If there is no split then all integer columns that matter are
  // fixed. If it returns false, some are not, but no split would lead anywhere
  bool splitWithoutFraction(bool own_model);
  // Splits the node at the column with the best score among those that help
  void splitAnyOf(const std::vector<HighsInt>& cols,
                  const std::function<bool(HighsInt, double)>& helps);
  double pointToSplit(HighsInt col, bool at_solution) const;
  bool upSideFirstWithoutFraction(HighsInt col) const;

  // Solves a node without a split once more, in other ways
  NodeResult solveFixedNode(bool own_model);
  // Closes the node without a proof. Its bound stays in the dual bound, because
  // a better solution can be here. That does not matter for a heuristic or a
  // sub-MIP, which prove nothing about the MIP
  void giveUpNode();
  // Whether the bound of the node has reached the solution that a repeated
  // solve has from the one before, if that needs no room for rounding errors
  bool boundMeetsStartSolution();
  // The check takes time, and the solution stays the same for the whole solve
  bool start_checked = false;
  bool start_needs_room = false;

 public:
  HighsSearch(HighsMipWorker& mipworker, HighsPseudocost& pseudocost);

  void setRINSNeighbourhood(const std::vector<double>& basesol,
                            const std::vector<double>& relaxsol);

  void setRENSNeighbourhood(const std::vector<double>& lpsol);

  double getCutoffBound() const;

  void setLpRelaxation(HighsLpRelaxation* lp) { this->lp = lp; }

  double checkSol(const std::vector<double>& sol, bool& integerfeasible) const;

  void createNewNode();

  void cutoffNode();

  void branchDownwards(HighsInt col, double newub, double branchpoint);

  void branchUpwards(HighsInt col, double newlb, double branchpoint);

  void flipBranchingDecision(NodeData& node);

  void setMinReliable(HighsInt minreliable);

  void setHeuristic(bool inheuristic) {
    this->inheuristic = inheuristic;
    if (inheuristic) childselrule = ChildSelectionRule::kHybridInferenceCost;
  }

  void addBoundExceedingConflict();

  void resetLocalDomain();

  int64_t getHeuristicLpIterations() const;

  int64_t getTotalLpIterations() const;

  int64_t getLocalLpIterations() const;

  int64_t getLocalHeuristicLpIterations() const { return heurlpiterations; }

  int64_t& getLocalNodes();

  int64_t& getLocalLeaves();

  int64_t getStrongBranchingLpIterations() const;

  bool hasNode() const { return !nodestack.empty(); }

  bool currentNodePruned() const { return nodestack.back().opensubtrees == 0; }

  double getCurrentEstimate() const { return nodestack.back().estimate; }

  double getCurrentLowerBound() const { return nodestack.back().lower_bound; }

  HighsInt getCurrentDepth() const { return nodestack.size() + depthoffset; }

  void stashOpenNodes();

  // mip_warm_install: the basis stashOpenNodes took off the stack
  std::shared_ptr<const HighsBasis> stashedBasis;
  // mip_warm_install: the last basis stashed and its copy with its rows
  std::shared_ptr<const HighsBasis> carrySource;
  std::shared_ptr<const HighsBasis> carried;

  void stashCurrentNode();

  void flushStatistics(HighsMipSolver& mipsolver);

  void resetStatistics();

  void installNode(HighsNodeQueue::OpenNode&& node);

  void addInfeasibleConflict();

  // The solution of the LP with its integers rounded, as one of the original
  // model
  HighsSolution roundedLpSolution() const;

  // For an integral solution of the LP that violates rows of the model, or that
  // only meets them with the room for rounding errors: only the integer columns
  // that these rows depend on can change that. These are
  // their own, and those of the rows that share a continuous column with them.
  // Returns one that is not fixed, a column of a violated row first, or -1 if
  // there is none. Then rows are all of these rows, as rows of the original
  // model. within_room says that the solution only needs the room
  HighsInt selectColOfViolatedRow(std::vector<HighsInt>& rows,
                                  bool& within_room) const;

  // Whether it is proven that no solution has the integers of these rows, which
  // are all fixed
  bool rowsRefuted(const std::vector<HighsInt>& rows) const;

  // Whether all columns are integers and fixed, and that point misses a row for
  // certain
  bool onlyPointRefuted() const;
  // Whether the value of the column can matter in the current domain. Without a
  // cost and with rows that can't bind it doesn't
  bool canMatter(HighsInt col) const;

  // Without presolve: the proven bound of the LP relaxation of the model
  // itself, with the integer columns in the bounds of this node, in the units
  // of the lower bound. It is infinite if that LP has no point. This LP has no
  // cuts, and it is solved from scratch. If the solution that attains the bound
  // is integral, then it is offered as an incumbent
  double boundOfOwnModel();
  // Whether a sum of the file has no value between its sides at this node.
  // Otherwise split is a column whose splits can show that, or -1
  bool sumOfFileRefuted(HighsInt& split) const;

  void evalUnreliableBranchCands();

  const NodeData* getParentNodeData() const;

  NodeResult evaluateNode();

  void evaluateDiveNode();

  NodeResult branch();

  /// backtrack one level in DFS manner. Without recoverBasis, as in
  /// stashOpenNodes, it goes no further once the time is up
  bool backtrack(bool recoverBasis = true);

  /// backtrack until the next node (DFS manner) that can be worthwhile
  /// to continue the plunge. Put unpromising nodes to workers processedNodes
  bool backtrackPlunge();

  /// for heuristics. Will discard nodes above targetDepth regardless of their
  /// status
  bool backtrackUntilDepth(HighsInt targetDepth);

  void printDisplayLine(char first, bool header = false);

  NodeResult dive(int64_t nodeLim = std::numeric_limits<int64_t>::max());

  HighsDomain& getLocalDomain() { return localdom; }

  const HighsDomain& getLocalDomain() const { return localdom; }

  HighsPseudocost& getPseudoCost() { return pseudocost; }

  const HighsPseudocost& getPseudoCost() const { return pseudocost; }

  void solveDepthFirst(int64_t maxbacktracks = 1,
                       int64_t maxnodes = std::numeric_limits<int64_t>::max());

  double getFeasTol() const;
  double getUpperLimit() const;
  double getEpsilon() const;

  const std::vector<double>& getRootLpSol() const;
  const std::vector<HighsInt>& getIntegralCols() const;

  HighsDomain& getDomain() const;
  HighsConflictPool& getConflictPool() const;
  HighsCutPool& getCutPool() const;

  const HighsNodeQueue& getNodeQueue() const;

  bool checkLimits(int64_t nodeOffset = 0,
                   const char* message = "MIP check limits") const;

  bool checkLocalLimits() const;

  bool outOfTime() const;

  HighsSymmetries& getSymmetries() const;

  bool addIncumbent(const std::vector<double>& sol, double solobj,
                    const int solution_source,
                    const bool print_display_line = true);
};

#endif
