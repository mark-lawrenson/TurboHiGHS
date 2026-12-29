/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsNodeQueue.h"

#include <algorithm>
#include <cmath>
#include <tuple>

#include "lp_data/HConst.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "util/HighsSplay.h"

#define ESTIMATE_WEIGHT .5
#define LOWERBOUND_WEIGHT .5

namespace highs {
template <>
struct RbTreeTraits<HighsNodeQueue::NodeLowerRbTree> {
  using KeyType = std::tuple<double, HighsInt, double, int64_t>;
  using LinkType = int64_t;
};

template <>
struct RbTreeTraits<HighsNodeQueue::NodeHybridEstimRbTree> {
  using KeyType = std::tuple<double, HighsInt, int64_t>;
  using LinkType = int64_t;
};

template <>
struct RbTreeTraits<HighsNodeQueue::SuboptimalNodeRbTree> {
  using KeyType = std::pair<double, int64_t>;
  using LinkType = int64_t;
};
}  // namespace highs

using namespace highs;

class HighsNodeQueue::NodeLowerRbTree : public CacheMinRbTree<NodeLowerRbTree> {
  HighsNodeQueue* nodeQueue;

 public:
  NodeLowerRbTree(HighsNodeQueue* nodeQueue)
      : CacheMinRbTree<NodeLowerRbTree>(nodeQueue->lowerRoot,
                                        nodeQueue->lowerMin),
        nodeQueue(nodeQueue) {}

  RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) {
    return nodeQueue->nodes[node].lowerLinks;
  }
  const RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) const {
    return nodeQueue->nodes[node].lowerLinks;
  }
  std::tuple<double, HighsInt, double, int64_t> getKey(int64_t node) const {
    return std::make_tuple(
        nodeQueue->nodes[node].lower_bound,
        static_cast<HighsInt>(nodeQueue->nodes[node].domchgstack.size()),
        nodeQueue->nodes[node].estimate, node);
  }
};

class HighsNodeQueue::NodeHybridEstimRbTree
    : public CacheMinRbTree<NodeHybridEstimRbTree> {
  HighsNodeQueue* nodeQueue;

 public:
  NodeHybridEstimRbTree(HighsNodeQueue* nodeQueue)
      : CacheMinRbTree<NodeHybridEstimRbTree>(nodeQueue->hybridEstimRoot,
                                              nodeQueue->hybridEstimMin),
        nodeQueue(nodeQueue) {}

  RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) {
    return nodeQueue->nodes[node].hybridEstimLinks;
  }
  const RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) const {
    return nodeQueue->nodes[node].hybridEstimLinks;
  }
  std::tuple<double, HighsInt, int64_t> getKey(int64_t node) const {
    constexpr double kLbWeight = 0.75;
    constexpr double kEstimWeight = 0.25;
    return std::make_tuple(kLbWeight * nodeQueue->nodes[node].lower_bound +
                               kEstimWeight * nodeQueue->nodes[node].estimate,
                           -HighsInt(nodeQueue->nodes[node].domchgstack.size()),
                           node);
  }
};

class HighsNodeQueue::SuboptimalNodeRbTree
    : public CacheMinRbTree<SuboptimalNodeRbTree> {
  HighsNodeQueue* nodeQueue;

 public:
  SuboptimalNodeRbTree(HighsNodeQueue* nodeQueue)
      : CacheMinRbTree<SuboptimalNodeRbTree>(nodeQueue->suboptimalRoot,
                                             nodeQueue->suboptimalMin),
        nodeQueue(nodeQueue) {}

  RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) {
    return nodeQueue->nodes[node].lowerLinks;
  }
  const RbTreeLinks<int64_t>& getRbTreeLinks(int64_t node) const {
    return nodeQueue->nodes[node].lowerLinks;
  }

  std::pair<double, int64_t> getKey(int64_t node) const {
    return std::make_pair(nodeQueue->nodes[node].lower_bound, node);
  }
};

void HighsNodeQueue::link_estim(int64_t node) {
  assert(node != -1);
  NodeHybridEstimRbTree rbTree(this);
  rbTree.link(node);
}

void HighsNodeQueue::unlink_estim(int64_t node) {
  assert(node != -1);
  NodeHybridEstimRbTree rbTree(this);
  rbTree.unlink(node);
}

void HighsNodeQueue::link_lower(int64_t node) {
  assert(node != -1);
  NodeLowerRbTree rbTree(this);
  rbTree.link(node);
}

void HighsNodeQueue::unlink_lower(int64_t node) {
  assert(node != -1);
  NodeLowerRbTree rbTree(this);
  rbTree.unlink(node);
}

void HighsNodeQueue::link_suboptimal(int64_t node) {
  assert(node != -1);
  SuboptimalNodeRbTree rbTree(this);
  rbTree.link(node);
  ++numSuboptimal;
}

void HighsNodeQueue::unlink_suboptimal(int64_t node) {
  assert(node != -1);
  SuboptimalNodeRbTree rbTree(this);
  rbTree.unlink(node);
  --numSuboptimal;
}

void HighsNodeQueue::link_domchgs(int64_t node) {
  assert(node != -1);
  if (static_cast<int64_t>(isLinked.size()) <= node) isLinked.resize(node + 1);
  isLinked[node] = true;

  for (const HighsDomainChange& domchg : nodes[node].domchgstack) {
    BoundNodes& nodesOfBound = boundNodes(domchg);
    ++nodesOfBound.numNodes;
    nodesOfBound.tightest =
        domchg.boundtype == HighsBoundType::kLower
            ? std::max(nodesOfBound.tightest, domchg.boundval)
            : std::min(nodesOfBound.tightest, domchg.boundval);
  }
}

void HighsNodeQueue::unlink_domchgs(int64_t node) {
  assert(node != -1);
  isLinked[node] = false;

  for (const HighsDomainChange& domchg : nodes[node].domchgstack)
    --boundNodes(domchg).numNodes;
}

double HighsNodeQueue::link(int64_t node) {
  if (nodes[node].lower_bound > optimality_limit) {
    assert(nodes[node].estimate != kHighsInf);
    nodes[node].estimate = kHighsInf;
    link_suboptimal(node);
    link_domchgs(node);
    return std::ldexp(1.0, 1 - nodes[node].depth);
  }

  link_estim(node);
  link_lower(node);
  link_domchgs(node);
  return 0.0;
}

void HighsNodeQueue::unlink(int64_t node) {
  if (nodes[node].estimate == kHighsInf) {
    unlink_suboptimal(node);
  } else {
    unlink_estim(node);
    unlink_lower(node);
  }
  unlink_domchgs(node);
  freeslots.push(node);
}

void HighsNodeQueue::setNumCol(HighsInt numCol) {
  if (this->numCol == numCol) return;
  this->numCol = numCol;
  colLowerNodes.assign(numCol, BoundNodes(-kHighsInf));
  colUpperNodes.assign(numCol, BoundNodes(kHighsInf));
}

void HighsNodeQueue::pruneNodesBeyond(const HighsDomain& globaldomain,
                                      double feastol,
                                      HighsCDouble& treeweight) {
  // The tolerance is lost in the rounding of a large bound. A node whose bound
  // is only equal to the global one is not infeasible
  auto isBeyond = [&](HighsBoundType type, HighsInt col, double boundval) {
    if (type == HighsBoundType::kLower) {
      const double ub = globaldomain.col_upper_[col];
      return boundval >=
             std::max(ub + feastol, std::nextafter(ub, kHighsInf));
    }
    const double lb = globaldomain.col_lower_[col];
    return boundval <= std::min(lb - feastol, std::nextafter(lb, -kHighsInf));
  };

  bool anyBeyond = false;
  for (HighsInt i = 0; i < numCol; ++i) {
    for (const HighsBoundType type :
         {HighsBoundType::kLower, HighsBoundType::kUpper}) {
      BoundNodes& nodesOfBound = boundNodes(type, i);
      nodesOfBound.check = isBeyond(type, i, nodesOfBound.tightest);
      if (!nodesOfBound.check) continue;
      nodesOfBound.tightest = loosestBound(type);
      anyBeyond = true;
    }
  }
  if (!anyBeyond) return;

  // The nodes to prune, each with the first column that it is pruned for
  std::vector<std::pair<HighsInt, int64_t>> delnodes;
  for (int64_t node = 0; node != static_cast<int64_t>(nodes.size()); ++node) {
    if (!isLinked[node]) continue;
    HighsInt firstCol = kHighsIInf;
    for (const HighsDomainChange& domchg : nodes[node].domchgstack) {
      BoundNodes& nodesOfBound = boundNodes(domchg);
      if (!nodesOfBound.check) continue;
      if (isBeyond(domchg.boundtype, domchg.column, domchg.boundval))
        firstCol = std::min(firstCol, domchg.column);
      else
        nodesOfBound.tightest =
            domchg.boundtype == HighsBoundType::kLower
                ? std::max(nodesOfBound.tightest, domchg.boundval)
                : std::min(nodesOfBound.tightest, domchg.boundval);
    }
    if (firstCol != kHighsIInf) delnodes.emplace_back(firstCol, node);
  }

  std::sort(delnodes.begin(), delnodes.end());
  for (const std::pair<HighsInt, int64_t>& delnode : delnodes)
    treeweight += pruneNode(delnode.second);
}

void HighsNodeQueue::findLoosestBounds(const HighsDomain& globaldomain) {
  auto isTighter = [&](const HighsDomainChange& domchg) {
    return domchg.boundtype == HighsBoundType::kLower
               ? domchg.boundval > globaldomain.col_lower_[domchg.column]
               : domchg.boundval < globaldomain.col_upper_[domchg.column];
  };
  // Mostly the change that was found last time is still there, and still no
  // tighter than the global bound
  auto lastStillAnswers = [&](const BoundNodes& nodesOfBound,
                              HighsBoundType type, HighsInt col) {
    const int64_t node = nodesOfBound.loosestNode;
    if (node >= static_cast<int64_t>(nodes.size()) || !isLinked[node])
      return false;
    const std::vector<HighsDomainChange>& domchgs = nodes[node].domchgstack;
    if (nodesOfBound.loosestPos >= static_cast<HighsInt>(domchgs.size()))
      return false;
    const HighsDomainChange& domchg = domchgs[nodesOfBound.loosestPos];
    return domchg.column == col && domchg.boundtype == type &&
           !isTighter(domchg);
  };

  // The bounds to look for, each with the node at which its search starts. That
  // is where the last answer was: the nodes before it had none, and a search
  // from the first node would read them again
  std::vector<std::pair<int64_t, BoundNodes*>> searches;
  const int64_t numOpen = numNodes();
  const int64_t numSlots = static_cast<int64_t>(nodes.size());
  for (HighsInt i = 0; i < numCol; ++i) {
    for (const HighsBoundType type :
         {HighsBoundType::kLower, HighsBoundType::kUpper}) {
      BoundNodes& nodesOfBound = boundNodes(type, i);
      nodesOfBound.check = false;
      if (nodesOfBound.numNodes != numOpen ||
          lastStillAnswers(nodesOfBound, type, i))
        continue;
      nodesOfBound.loosest = -loosestBound(type);
      searches.emplace_back(
          nodesOfBound.loosestNode < numSlots ? nodesOfBound.loosestNode : 0,
          &nodesOfBound);
    }
  }
  std::sort(searches.begin(), searches.end(),
            [](const std::pair<int64_t, BoundNodes*>& a,
               const std::pair<int64_t, BoundNodes*>& b) {
              return a.first < b.first;
            });

  int64_t numChecks = 0;
  auto readNode = [&](int64_t node) {
    if (!isLinked[node]) return;
    const std::vector<HighsDomainChange>& domchgs = nodes[node].domchgstack;
    for (size_t pos = 0; pos != domchgs.size(); ++pos) {
      const HighsDomainChange& domchg = domchgs[pos];
      BoundNodes& nodesOfBound = boundNodes(domchg);
      if (!nodesOfBound.check) continue;
      const bool tighter = isTighter(domchg);
      if (tighter && (domchg.boundtype == HighsBoundType::kLower
                          ? domchg.boundval >= nodesOfBound.loosest
                          : domchg.boundval <= nodesOfBound.loosest))
        continue;
      // If all nodes have a tighter bound, then the loosest becomes the global
      // one, and this change answers the next time
      nodesOfBound.loosest = domchg.boundval;
      nodesOfBound.loosestNode = node;
      nodesOfBound.loosestPos = static_cast<HighsInt>(pos);
      if (tighter) continue;
      nodesOfBound.check = false;
      --numChecks;
    }
  };

  auto next = searches.begin();
  for (int64_t node = 0; node != numSlots; ++node) {
    if (numChecks == 0) {
      if (next == searches.end()) return;
      node = next->first;
    }
    for (; next != searches.end() && next->first == node; ++next) {
      next->second->check = true;
      ++numChecks;
    }
    readNode(node);
  }

  // A bound without an answer can have one before the node where its search
  // started
  int64_t end = 0;
  numChecks = 0;
  for (const std::pair<int64_t, BoundNodes*>& search : searches) {
    if (!search.second->check || search.first == 0) continue;
    end = search.first;
    ++numChecks;
  }
  for (int64_t node = 0; node != end && numChecks != 0; ++node) readNode(node);
}

double HighsNodeQueue::pruneInfeasibleNodes(HighsDomain& globaldomain,
                                            double feastol) {
  size_t numchgs;

  HighsCDouble treeweight = 0.0;

  do {
    if (globaldomain.infeasible()) break;

    numchgs = globaldomain.getDomainChangeStack().size();

    assert(numCol == (HighsInt)globaldomain.col_lower_.size());

    pruneNodesBeyond(globaldomain, feastol, treeweight);

    if (numNodes() == 0) break;

    findLoosestBounds(globaldomain);
    // A change can fix other columns through their cliques, so that what was
    // found for them is no longer tighter
    for (HighsInt i = 0; i < numCol; ++i) {
      if (colLowerNodes[i].check &&
          colLowerNodes[i].loosest > globaldomain.col_lower_[i]) {
        globaldomain.changeBound(HighsBoundType::kLower, i,
                                 colLowerNodes[i].loosest,
                                 HighsDomain::Reason::unspecified());
        if (globaldomain.infeasible()) break;
      }

      if (colUpperNodes[i].check &&
          colUpperNodes[i].loosest < globaldomain.col_upper_[i]) {
        globaldomain.changeBound(HighsBoundType::kUpper, i,
                                 colUpperNodes[i].loosest,
                                 HighsDomain::Reason::unspecified());
        if (globaldomain.infeasible()) break;
      }
    }

    globaldomain.propagate();
  } while (numchgs != globaldomain.getDomainChangeStack().size());

  return double(treeweight);
}

double HighsNodeQueue::pruneNode(int64_t nodeId) {
  double treeweight = nodes[nodeId].estimate != kHighsInf
                          ? std::ldexp(1.0, 1 - nodes[nodeId].depth)
                          : 0.0;
  unlink(nodeId);
  // The slot can stay empty for long, and would keep the node's lists and basis
  nodes[nodeId] = OpenNode();
  return treeweight;
}

double HighsNodeQueue::performBounding(double upper_limit) {
  NodeLowerRbTree lowerTree(this);

  if (lowerTree.empty()) return 0.0;

  HighsCDouble treeweight = 0.0;

  int64_t maxLbNode = lowerTree.last();
  while (maxLbNode != -1) {
    if (nodes[maxLbNode].lower_bound < upper_limit) break;
    int64_t next = lowerTree.predecessor(maxLbNode);
    treeweight += pruneNode(maxLbNode);
    maxLbNode = next;
  }

  if (optimality_limit < upper_limit) {
    while (maxLbNode != -1) {
      if (nodes[maxLbNode].lower_bound < optimality_limit) break;
      int64_t next = lowerTree.predecessor(maxLbNode);
      assert(nodes[maxLbNode].estimate != kHighsInf);
      unlink_estim(maxLbNode);
      unlink_lower(maxLbNode);
      treeweight += std::ldexp(1.0, 1 - nodes[maxLbNode].depth);
      nodes[maxLbNode].estimate = kHighsInf;
      link_suboptimal(maxLbNode);
      maxLbNode = next;
    }
  }

  if (numSuboptimal) {
    SuboptimalNodeRbTree suboptimalTree(this);
    maxLbNode = suboptimalTree.last();
    while (maxLbNode != -1) {
      if (nodes[maxLbNode].lower_bound < upper_limit) break;
      int64_t next = suboptimalTree.predecessor(maxLbNode);
      treeweight += pruneNode(maxLbNode);
      maxLbNode = next;
    }
  }

  return double(treeweight);
}

double HighsNodeQueue::emplaceNode(std::vector<HighsDomainChange>&& domchgs,
                                   std::vector<HighsInt>&& branchPositions,
                                   double lower_bound, double estimate,
                                   HighsInt depth,
                                   std::shared_ptr<const HighsBasis> warmBasis) {
  int64_t pos;

  assert(estimate != kHighsInf);

  if (freeslots.empty()) {
    pos = nodes.size();
    nodes.emplace_back(std::move(domchgs), std::move(branchPositions),
                       lower_bound, estimate, depth, std::move(warmBasis));
  } else {
    pos = freeslots.top();
    freeslots.pop();
    nodes[pos] = OpenNode(std::move(domchgs), std::move(branchPositions),
                          lower_bound, estimate, depth, std::move(warmBasis));
  }

  assert(nodes[pos].lower_bound == lower_bound);
  assert(nodes[pos].estimate == estimate);
  assert(nodes[pos].depth == depth);

  return link(pos);
}

HighsNodeQueue::OpenNode&& HighsNodeQueue::popBestNode() {
  int64_t bestNode = hybridEstimMin;

  unlink(bestNode);

  return std::move(nodes[bestNode]);
}

HighsNodeQueue::OpenNode&& HighsNodeQueue::popBestBoundNode() {
  int64_t bestBoundNode = lowerMin;

  unlink(bestBoundNode);

  return std::move(nodes[bestBoundNode]);
}

void HighsNodeQueue::countAsTaken(const OpenNode& node) {
  takenUp.resize(numCol);
  takenDown.resize(numCol);
  for (const HighsDomainChange& domchg : node.domchgstack) {
    ++(domchg.boundtype == HighsBoundType::kLower ? takenUp
                                                  : takenDown)[domchg.column];
    takenCols.push_back(domchg.column);
  }
}

void HighsNodeQueue::clearTaken() {
  for (HighsInt col : takenCols) takenUp[col] = takenDown[col] = 0;
  takenCols.clear();
}

double HighsNodeQueue::getBestLowerBound() const {
  double lb = lowerMin == -1 ? kHighsInf : nodes[lowerMin].lower_bound;

  if (suboptimalMin == -1) return lb;

  return std::min(nodes[suboptimalMin].lower_bound, lb);
}

HighsInt HighsNodeQueue::getBestBoundDomchgStackSize() const {
  HighsInt domchgStackSize = lowerMin == -1
                                 ? kHighsIInf
                                 : HighsInt(nodes[lowerMin].domchgstack.size());
  if (suboptimalMin == -1) return domchgStackSize;

  return std::min(HighsInt(nodes[suboptimalMin].domchgstack.size()),
                  domchgStackSize);
}

void HighsNodeQueue::clear() {
  const bool original = false;
  HighsNodeQueue nodequeue;
  nodequeue.setNumCol(numCol);
  if (original) {
    *this = std::move(nodequeue);
  } else {
    (*this).nodes = std::move(nodequeue.nodes);
    (*this).colLowerNodes = std::move(nodequeue.colLowerNodes);
    (*this).colUpperNodes = std::move(nodequeue.colUpperNodes);
    (*this).isLinked = std::move(nodequeue.isLinked);
    (*this).freeslots = std::move(nodequeue.freeslots);
    (*this).lowerRoot = nodequeue.lowerRoot;
    (*this).lowerMin = nodequeue.lowerMin;
    (*this).hybridEstimRoot = nodequeue.hybridEstimRoot;
    (*this).hybridEstimMin = nodequeue.hybridEstimMin;
    (*this).suboptimalRoot = nodequeue.suboptimalRoot;
    (*this).suboptimalMin = nodequeue.suboptimalMin;
    (*this).numSuboptimal = nodequeue.numSuboptimal;
    (*this).optimality_limit = nodequeue.optimality_limit;
    (*this).numCol = nodequeue.numCol;
  }
}
