/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsMaxFlow.h
 * @brief Maximum flow for the separators that look for minimum cuts
 */

#ifndef MIP_HIGHS_MAX_FLOW_H_
#define MIP_HIGHS_MAX_FLOW_H_

#include <algorithm>
#include <vector>

#include "util/HighsInt.h"

/// Dinic's maximum flow with double capacities, stopped once the flow reaches
/// a limit.
struct HighsMaxFlow {
  static constexpr double kEps = 1e-9;
  std::vector<HighsInt> first, next, to;
  std::vector<double> cap;
  std::vector<HighsInt> level, iter, queue, stack;

  void reset(HighsInt n) {
    first.assign(n, -1);
    next.clear();
    to.clear();
    cap.clear();
  }
  HighsInt addEdge(HighsInt u, HighsInt v, double c) {
    HighsInt e = to.size();
    to.push_back(v);
    cap.push_back(c);
    next.push_back(first[u]);
    first[u] = e;
    to.push_back(u);
    cap.push_back(0.0);
    next.push_back(first[v]);
    first[v] = e + 1;
    return e;
  }
  bool bfs(HighsInt s, HighsInt t) {
    level.assign(first.size(), -1);
    queue.clear();
    queue.push_back(s);
    level[s] = 0;
    for (size_t k = 0; k < queue.size(); ++k) {
      HighsInt u = queue[k];
      for (HighsInt e = first[u]; e != -1; e = next[e])
        if (cap[e] > kEps && level[to[e]] < 0) {
          level[to[e]] = level[u] + 1;
          queue.push_back(to[e]);
        }
    }
    return level[t] >= 0;
  }
  double run(HighsInt s, HighsInt t, double limit) {
    double flow = 0.0;
    while (flow < limit - kEps && bfs(s, t)) {
      iter = first;
      // iterative depth-first search; stack holds the edges of the path
      stack.clear();
      HighsInt u = s;
      while (flow < limit - kEps) {
        if (u == t) {
          double push = limit - flow;
          for (HighsInt e : stack) push = std::min(push, cap[e]);
          for (HighsInt e : stack) {
            cap[e] -= push;
            cap[e ^ 1] += push;
          }
          flow += push;
          // restart from the first saturated edge
          size_t k = 0;
          while (k < stack.size() && cap[stack[k]] > kEps) ++k;
          stack.resize(k);
          u = k == 0 ? s : to[stack[k - 1]];
          continue;
        }
        HighsInt& e = iter[u];
        while (e != -1 && !(cap[e] > kEps && level[to[e]] == level[u] + 1))
          e = next[e];
        if (e != -1) {
          stack.push_back(e);
          u = to[e];
          continue;
        }
        // dead end
        level[u] = -1;
        if (stack.empty()) break;
        HighsInt back = stack.back();
        stack.pop_back();
        u = to[back ^ 1];
        iter[u] = next[iter[u]];
      }
    }
    return flow;
  }
};

#endif
