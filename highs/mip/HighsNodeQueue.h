/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#ifndef HIGHS_NODE_QUEUE_H_
#define HIGHS_NODE_QUEUE_H_

#include <cassert>
#include <functional>
#include <memory>
#include <queue>
#include <vector>

#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "mip/HighsDomainChange.h"
#include "util/HighsCDouble.h"
#include "util/HighsRbTree.h"

class HighsDomain;
class HighsLpRelaxation;

class HighsNodeQueue {
 public:
  // The open nodes that change one bound of a column. Which they are is only in
  // the nodes themselves: a list for each column took three times their memory,
  // and more time to keep than the few searches through all nodes take
  struct BoundNodes {
    int64_t numNodes = 0;
    // No open node has a tighter bound: an upper limit of the lower bounds in
    // colLowerNodes, and a lower limit of the upper bounds in colUpperNodes
    double tightest;
    // Where findLoosestBounds last found a change that is no tighter than the
    // global bound, or else the loosest change: an open node and the position
    // in its domchgstack. The next search starts at this node
    int64_t loosestNode = 0;
    HighsInt loosestPos = 0;
    // Whether a search through all nodes looks at this bound. After
    // findLoosestBounds: whether all open nodes have a tighter bound than the
    // global one, and the loosest of them
    bool check = false;
    double loosest = 0.0;

    explicit BoundNodes(double unchanged) : tightest(unchanged) {}
  };

  struct OpenNode {
    std::vector<HighsDomainChange> domchgstack;
    std::vector<HighsInt> branchings;
    double lower_bound;
    double estimate;
    HighsInt depth;
    // mip_warm_install: the basis the node's LP starts from, null otherwise
    std::shared_ptr<const HighsBasis> warmBasis;
    highs::RbTreeLinks<int64_t> lowerLinks;
    highs::RbTreeLinks<int64_t> hybridEstimLinks;

    OpenNode()
        : domchgstack(),
          branchings(),
          lower_bound(-kHighsInf),
          estimate(-kHighsInf),
          depth(0),
          lowerLinks(),
          hybridEstimLinks() {}

    OpenNode(std::vector<HighsDomainChange>&& domchgstack,
             std::vector<HighsInt>&& branchings, double lower_bound,
             double estimate, HighsInt depth,
             std::shared_ptr<const HighsBasis> warmBasis = nullptr)
        : domchgstack(std::move(domchgstack)),
          branchings(std::move(branchings)),
          lower_bound(lower_bound),
          estimate(estimate),
          depth(depth),
          warmBasis(std::move(warmBasis)),
          lowerLinks(),
          hybridEstimLinks() {}

    OpenNode& operator=(OpenNode&& other) = default;
    OpenNode(OpenNode&&) = default;

    OpenNode& operator=(const OpenNode& other) = delete;
    OpenNode(const OpenNode&) = delete;
  };

 private:
  class NodeLowerRbTree;
  class NodeHybridEstimRbTree;
  class SuboptimalNodeRbTree;

  std::vector<OpenNode> nodes;
  std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>
      freeslots;

  std::vector<BoundNodes> colLowerNodes;
  std::vector<BoundNodes> colUpperNodes;
  // By position in nodes: whether an open node is there
  std::vector<HighsBool> isLinked;
  int64_t lowerRoot = -1;
  int64_t lowerMin = -1;
  int64_t hybridEstimRoot = -1;
  int64_t hybridEstimMin = -1;
  int64_t suboptimalRoot = -1;
  int64_t suboptimalMin = -1;
  int64_t numSuboptimal = 0;
  double optimality_limit = kHighsInf;
  HighsInt numCol = 0;
  // For each column, the bound changes in the nodes that the workers took for
  // the round, and the columns that have any
  std::vector<HighsInt> takenUp;
  std::vector<HighsInt> takenDown;
  std::vector<HighsInt> takenCols;

  void link_estim(int64_t node);

  void unlink_estim(int64_t node);

  void link_lower(int64_t node);

  void unlink_lower(int64_t node);

  void link_suboptimal(int64_t node);

  void unlink_suboptimal(int64_t node);

  static double loosestBound(HighsBoundType type) {
    return type == HighsBoundType::kLower ? -kHighsInf : kHighsInf;
  }

  BoundNodes& boundNodes(HighsBoundType type, HighsInt col) {
    return type == HighsBoundType::kLower ? colLowerNodes[col]
                                          : colUpperNodes[col];
  }

  BoundNodes& boundNodes(const HighsDomainChange& domchg) {
    return boundNodes(domchg.boundtype, domchg.column);
  }

  void link_domchgs(int64_t node);

  void unlink_domchgs(int64_t node);

  // Prunes the nodes with a bound beyond the opposite global one
  void pruneNodesBeyond(const HighsDomain& globaldomain, double feastol,
                        HighsCDouble& treeweight);

  // Finds the bounds that are tighter than the global ones in all open nodes
  void findLoosestBounds(const HighsDomain& globaldomain);

  double link(int64_t node);

  void unlink(int64_t node);

 public:
  void setOptimalityLimit(double optimality_limit) {
    this->optimality_limit = optimality_limit;
  }

  double performBounding(double upper_limit);

  void setNumCol(HighsInt numcol);

  double emplaceNode(std::vector<HighsDomainChange>&& domchgs,
                     std::vector<HighsInt>&& branchings, double lower_bound,
                     double estimate, HighsInt depth,
                     std::shared_ptr<const HighsBasis> warmBasis = nullptr);

  OpenNode&& popBestNode();

  OpenNode&& popBestBoundNode();

  // The nodes that the workers take for a round are still open: until
  // clearTaken() the numbers of nodes per column include them
  void countAsTaken(const OpenNode& node);

  void clearTaken();

  int64_t numNodesUp(HighsInt col) const {
    return colLowerNodes[col].numNodes + (takenCols.empty() ? 0 : takenUp[col]);
  }

  int64_t numNodesDown(HighsInt col) const {
    return colUpperNodes[col].numNodes +
           (takenCols.empty() ? 0 : takenDown[col]);
  }

  double pruneInfeasibleNodes(HighsDomain& globaldomain, double feastol);

  double pruneNode(int64_t nodeId);

  double getBestLowerBound() const;

  HighsInt getBestBoundDomchgStackSize() const;

  void clear();

  int64_t numNodes() const { return nodes.size() - freeslots.size(); }

  int64_t numActiveNodes() const {
    return nodes.size() - freeslots.size() - numSuboptimal;
  }

  bool empty() const { return numActiveNodes() == 0; }
};

#endif
