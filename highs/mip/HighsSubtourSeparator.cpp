/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsSubtourSeparator.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

#include "mip/HighsCutPool.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMaxFlow.h"
#include "mip/HighsMipSolverData.h"

namespace {

// Equations that a set of binaries may pass through to an at-most-one row
constexpr int kMaxBalances = 3;
constexpr double kMinViolation = 1e-4;

// The strong component of each node of a graph, by Tarjan's algorithm
std::vector<HighsInt> strongComponents(
    HighsInt n, const std::vector<std::pair<HighsInt, HighsInt>>& edges) {
  std::vector<HighsInt> start(n + 1, 0), head(edges.size());
  for (const auto& e : edges) ++start[e.first + 1];
  for (HighsInt v = 0; v < n; ++v) start[v + 1] += start[v];
  std::vector<HighsInt> pos(start.begin(), start.end() - 1);
  for (const auto& e : edges) head[pos[e.first]++] = e.second;

  std::vector<HighsInt> component(n, -1), order(n, -1), low(n), stack, path;
  pos.assign(start.begin(), start.end() - 1);
  HighsInt numSeen = 0, numComponents = 0;
  for (HighsInt root = 0; root < n; ++root) {
    if (order[root] != -1) continue;
    path.push_back(root);
    while (!path.empty()) {
      const HighsInt v = path.back();
      if (order[v] == -1) {
        order[v] = low[v] = numSeen++;
        stack.push_back(v);
      }
      if (pos[v] < start[v + 1]) {
        const HighsInt w = head[pos[v]++];
        if (order[w] == -1)
          path.push_back(w);
        else if (component[w] == -1)
          low[v] = std::min(low[v], order[w]);
        continue;
      }
      path.pop_back();
      if (!path.empty()) low[path.back()] = std::min(low[path.back()], low[v]);
      if (low[v] != order[v]) continue;
      HighsInt w;
      do {
        w = stack.back();
        stack.pop_back();
        component[w] = numComponents;
      } while (w != v);
      ++numComponents;
    }
  }
  return component;
}

}  // namespace

void HighsSubtourSeparator::detect(const HighsMipSolver& mipsolver) {
  detected = true;
  numPlaces = 0;
  arcs.clear();
  const HighsLp& model = *mipsolver.model_;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsSparseMatrix& A = model.a_matrix_;
  const HighsInt m = model.num_row_;
  const HighsInt n = model.num_col_;
  if (m == 0 || n == 0 || !A.isColwise()) return;
  if ((HighsInt)mipdata.ARstart_.size() != m + 1) return;
  const auto& start = mipdata.ARstart_;
  const auto& index = mipdata.ARindex_;
  const auto& value = mipdata.ARvalue_;
  auto isBinary = [&](HighsInt j) {
    return model.integrality_[j] != HighsVarType::kContinuous &&
           model.col_lower_[j] >= 0 && model.col_upper_[j] <= 1;
  };

  // Rows of binaries that let at most one of them be 1, equations that balance
  // two sets of binaries, and arcs between times
  enum class Kind : char { kOther, kAtMostOne, kBalance };
  std::vector<Kind> kind(m, Kind::kOther);
  std::vector<Arc> timeArcs;
  for (HighsInt i = 0; i < m; ++i) {
    const HighsInt len = start[i + 1] - start[i];
    if (len < 2) continue;
    HighsInt numTimes = 0;
    HighsInt times[2];
    bool oneSize = true;
    bool oneSign = true;
    for (HighsInt k = start[i]; k < start[i + 1] && numTimes <= 2; ++k) {
      if (!isBinary(index[k])) {
        if (numTimes < 2) times[numTimes] = k;
        ++numTimes;
      }
      oneSize = oneSize && std::fabs(value[k]) == std::fabs(value[start[i]]);
      oneSign = oneSign && (value[k] > 0) == (value[start[i]] > 0);
    }
    const double lower = model.row_lower_[i];
    const double upper = model.row_upper_[i];
    if (numTimes == 0) {
      const double a = value[start[i]];
      const double most = (a > 0 ? upper : -lower) / std::fabs(a);
      if (oneSize && oneSign && most < 1.5)
        kind[i] = Kind::kAtMostOne;
      else if (oneSize && !oneSign && lower == 0 && upper == 0)
        kind[i] = Kind::kBalance;
      continue;
    }
    if (numTimes != 2 || len < 3 || value[times[0]] != -value[times[1]])
      continue;
    for (const int side : {1, -1}) {
      const double rhs = side > 0 ? lower : -upper;
      if (rhs == -kHighsInf) continue;
      // a (t_head - t_tail) >= rhs - sum_k side * value_k * y_k, with a > 0
      const bool firstIsHead = side * value[times[0]] > 0;
      const HighsInt head = index[times[firstIsHead ? 0 : 1]];
      const HighsInt tail = index[times[firstIsHead ? 1 : 0]];
      double most = 0.0;
      double size = 1.0;
      for (HighsInt k = start[i]; k < start[i + 1]; ++k) {
        if (k == times[0] || k == times[1]) continue;
        most += std::max(0.0, side * value[k]);
        size += std::fabs(value[k]);
      }
      // a pair of times that is ordered anyway is no arc
      if (rhs - most > 0) continue;
      for (HighsInt k = start[i]; k < start[i + 1]; ++k) {
        if (k == times[0] || k == times[1]) continue;
        // the weight if this binary is 1 and the others do their worst. It has
        // to be more than the tolerances of the row and its binaries can hide
        const double weight = rhs - most + std::max(0.0, -side * value[k]);
        if (weight > mipdata.feastol * size)
          timeArcs.push_back(Arc{tail, head, index[k]});
      }
    }
  }
  // A binary that no choice bounds says nothing about a place
  timeArcs.erase(std::remove_if(timeArcs.begin(), timeArcs.end(),
                                [&](const Arc& arc) {
                                  for (HighsInt k = A.start_[arc.col];
                                       k < A.start_[arc.col + 1]; ++k)
                                    if (kind[A.index_[k]] != Kind::kOther)
                                      return false;
                                  return true;
                                }),
                 timeArcs.end());
  if (timeArcs.size() < 3) return;

  // The at-most-one rows that bound a set of binaries, each with the part of
  // the row that does
  using Image = std::pair<HighsInt, std::vector<HighsInt>>;
  std::vector<HighsInt> count(2 * (size_t)m, 0), touched;
  std::vector<HighsInt> usedBy(2 * (size_t)m, -1);
  HighsInt call = 0;
  int64_t work = 0;
  const int64_t maxWork = 10000000 + 100 * (int64_t)start[m];
  auto images = [&](const std::vector<HighsInt>& set) {
    std::vector<Image> found;
    std::vector<std::vector<HighsInt>> level{set}, next;
    ++call;
    for (int depth = 0; depth <= kMaxBalances; ++depth) {
      next.clear();
      for (const std::vector<HighsInt>& part : level) {
        for (HighsInt j : part) {
          work += A.start_[j + 1] - A.start_[j];
          for (HighsInt k = A.start_[j]; k < A.start_[j + 1]; ++k) {
            const HighsInt i = A.index_[k];
            if (kind[i] == Kind::kOther) continue;
            const HighsInt key =
                2 * i + (kind[i] == Kind::kBalance && A.value_[k] < 0);
            if (count[key]++ == 0) touched.push_back(key);
          }
        }
        for (HighsInt key : touched) {
          const bool holdsAll = count[key] == (HighsInt)part.size();
          count[key] = 0;
          if (!holdsAll || usedBy[key] == call) continue;
          usedBy[key] = call;
          const HighsInt i = key / 2;
          if (kind[i] == Kind::kAtMostOne) {
            found.emplace_back(i, part);
          } else if (depth < kMaxBalances) {
            std::vector<HighsInt> other;
            for (HighsInt k = start[i]; k < start[i + 1]; ++k)
              if ((value[k] < 0) != (key % 2 == 1)) other.push_back(index[k]);
            work += start[i + 1] - start[i];
            next.push_back(std::move(other));
          }
        }
        touched.clear();
      }
      std::swap(level, next);
    }
    std::sort(found.begin(), found.end());
    return found;
  };

  // The binaries into and out of each time
  std::vector<std::pair<HighsInt, HighsInt>> into, outOf;
  for (const Arc& arc : timeArcs) {
    into.emplace_back(arc.head, arc.col);
    outOf.emplace_back(arc.tail, arc.col);
  }
  for (auto* list : {&into, &outOf}) {
    std::sort(list->begin(), list->end());
    list->erase(std::unique(list->begin(), list->end()), list->end());
  }

  // Places. The flags say whether at most one arc enters, and leaves
  struct Place {
    bool in;
    bool out;
  };
  std::vector<Place> places;
  std::vector<HighsInt> placeOf(n, -1);
  // at-most-one row, the binaries of it that are taken, and the place
  struct Group {
    std::vector<HighsInt> taken;
    HighsInt place;
  };
  std::vector<std::vector<Group>> groups(m);
  std::vector<char> mark(n, 0);
  size_t posIn = 0, posOut = 0;
  while (posIn < into.size() || posOut < outOf.size()) {
    HighsInt t = n;
    if (posIn < into.size()) t = std::min(t, into[posIn].first);
    if (posOut < outOf.size()) t = std::min(t, outOf[posOut].first);
    std::vector<HighsInt> in, out;
    for (; posIn < into.size() && into[posIn].first == t; ++posIn)
      in.push_back(into[posIn].second);
    for (; posOut < outOf.size() && outOf[posOut].first == t; ++posOut)
      out.push_back(outOf[posOut].second);
    std::vector<Image> imagesIn, imagesOut;
    if (!in.empty()) imagesIn = images(in);
    if (!out.empty()) imagesOut = images(out);
    if (work > maxWork) return;

    // the longest row that bounds both sides together
    HighsInt best = -1;
    std::vector<HighsInt> image;
    auto offer = [&](HighsInt i, const std::vector<HighsInt>* a,
                     const std::vector<HighsInt>* b) {
      if (best != -1 &&
          start[i + 1] - start[i] <= start[best + 1] - start[best])
        return;
      best = i;
      image.clear();
      if (a) image = *a;
      if (b) image.insert(image.end(), b->begin(), b->end());
    };
    if (in.empty() || out.empty()) {
      for (const Image& a : in.empty() ? imagesOut : imagesIn)
        offer(a.first, &a.second, nullptr);
    } else {
      auto b = imagesOut.begin();
      for (const Image& a : imagesIn) {
        while (b != imagesOut.end() && b->first < a.first) ++b;
        if (b == imagesOut.end()) break;
        if (b->first == a.first) offer(a.first, &a.second, &b->second);
      }
    }
    if (best == -1) {
      // no common row, so no other time shares the place
      const Place place{in.empty() || !imagesIn.empty(),
                        out.empty() || !imagesOut.empty()};
      if (!place.in && !place.out) continue;
      placeOf[t] = places.size();
      places.push_back(place);
      continue;
    }
    for (HighsInt j : image) mark[j] = 1;
    Group* group = nullptr;
    for (Group& g : groups[best]) {
      work += g.taken.size();
      if (std::none_of(g.taken.begin(), g.taken.end(),
                       [&](HighsInt j) { return mark[j]; })) {
        group = &g;
        break;
      }
    }
    for (HighsInt j : image) mark[j] = 0;
    if (!group) {
      groups[best].push_back(Group{{}, (HighsInt)places.size()});
      group = &groups[best].back();
      places.push_back(Place{true, true});
    }
    group->taken.insert(group->taken.end(), image.begin(), image.end());
    placeOf[t] = group->place;
  }

  // Keep the arcs inside strong components. All places of a component must
  // have the same side bounded, so take the side that keeps more arcs
  for (const bool useIn : {true, false}) {
    std::vector<Arc> kept;
    for (const Arc& arc : timeArcs) {
      const HighsInt tail = placeOf[arc.tail], head = placeOf[arc.head];
      if (tail == -1 || head == -1 || tail == head) continue;
      if (useIn ? !(places[tail].in && places[head].in)
                : !(places[tail].out && places[head].out))
        continue;
      kept.push_back(useIn ? Arc{tail, head, arc.col}
                           : Arc{head, tail, arc.col});
    }
    std::vector<std::pair<HighsInt, HighsInt>> edges;
    for (const Arc& arc : kept) edges.emplace_back(arc.tail, arc.head);
    const std::vector<HighsInt> component =
        strongComponents(places.size(), edges);
    std::vector<HighsInt> size(places.size(), 0);
    for (HighsInt c : component) ++size[c];
    if (size.empty() || *std::max_element(size.begin(), size.end()) < 3)
      continue;
    kept.erase(std::remove_if(kept.begin(), kept.end(),
                              [&](const Arc& arc) {
                                return component[arc.tail] !=
                                       component[arc.head];
                              }),
               kept.end());
    if (kept.size() > arcs.size()) arcs = std::move(kept);
  }
  std::vector<HighsInt> number(places.size(), -1);
  for (Arc& arc : arcs)
    for (HighsInt* v : {&arc.tail, &arc.head}) {
      if (number[*v] == -1) number[*v] = numPlaces++;
      *v = number[*v];
    }
  auto key = [](const Arc& arc) {
    return std::make_tuple(arc.tail, arc.head, arc.col);
  };
  std::sort(arcs.begin(), arcs.end(),
            [&](const Arc& a, const Arc& b) { return key(a) < key(b); });
  arcs.erase(
      std::unique(arcs.begin(), arcs.end(),
                  [&](const Arc& a, const Arc& b) { return key(a) == key(b); }),
      arcs.end());
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Subtour separator: %d places, %d arcs between them\n",
              (int)numPlaces, (int)arcs.size());
}

bool HighsSubtourSeparator::separate(const HighsLpRelaxation& lpRelaxation,
                                     HighsCutPool& cutpool) {
  const HighsMipSolver& mipsolver = lpRelaxation.getMipSolver();
  // Root only, and not in sub-MIPs. The root separates with its own
  // HighsSeparation, whose first call comes before the root LP solution is
  // stored; an instance first called later belongs to a node search and stays
  // off.
  if (!detected) {
    detected = true;
    if (mipsolver.submip || !mipsolver.mipdata_->rootlpsol.empty())
      return false;
    detect(mipsolver);
  }
  if (numPlaces == 0) return false;
  const std::vector<double>& x = lpRelaxation.getSolution().col_value;
  if ((HighsInt)x.size() < mipsolver.model_->num_col_) return false;

  // With at most one arc into each place, a set S of places breaks
  // x(A(S)) <= |S| - 1 if the arcs that enter S and what is missing to one arc
  // into each place of S add up to less than 1. So the set around a place comes
  // from a minimum cut between a source and it, where the source feeds each
  // place with what is missing there.
  const HighsInt source = numPlaces;
  std::vector<double> in(numPlaces, 0.0);
  HighsMaxFlow flow;
  flow.reset(numPlaces + 1);
  for (size_t k = 0; k < arcs.size();) {
    const HighsInt tail = arcs[k].tail, head = arcs[k].head;
    double sum = 0.0;
    for (; k < arcs.size() && arcs[k].tail == tail && arcs[k].head == head; ++k)
      sum += std::max(0.0, x[arcs[k].col]);
    in[head] += sum;
    if (sum > mipsolver.mipdata_->epsilon) flow.addEdge(tail, head, sum);
  }
  const HighsInt numSupport = flow.to.size();
  for (HighsInt v = 0; v < numPlaces; ++v)
    if (in[v] < 1.0) flow.addEdge(source, v, 1.0 - in[v]);
  const std::vector<double> capacity = flow.cap;

  // bounded work: at most about 2e7 visits of an arc
  const HighsInt numTargets = std::min<HighsInt>(
      numPlaces, std::max<HighsInt>(10, 20000000 / (HighsInt)capacity.size()));
  std::set<std::vector<HighsInt>> seen;
  std::vector<char> reached, inSet;
  std::vector<HighsInt> queue, places, cols;
  std::vector<double> vals;
  HighsInt numCuts = 0;
  for (HighsInt q = 0; q < numTargets; ++q) {
    const HighsInt target = (rotation + q) % numPlaces;
    flow.cap = capacity;
    if (flow.run(source, target, 1.0) >= 1.0 - kMinViolation) continue;
    // the largest set and the smallest: what the source can't reach, and what
    // can still reach the target
    for (const bool largest : {true, false}) {
      const HighsInt first = largest ? source : target;
      reached.assign(numPlaces + 1, 0);
      reached[first] = 1;
      queue.assign(1, first);
      for (size_t h = 0; h < queue.size(); ++h)
        for (HighsInt e = flow.first[queue[h]]; e != -1; e = flow.next[e])
          if (flow.cap[largest ? e : e ^ 1] > HighsMaxFlow::kEps &&
              !reached[flow.to[e]]) {
            reached[flow.to[e]] = 1;
            queue.push_back(flow.to[e]);
          }
      if (reached[largest ? target : source]) continue;
      // of the largest set, only the part that hangs together with the target
      inSet.assign(numPlaces, 0);
      inSet[target] = 1;
      places.assign(1, target);
      for (size_t h = 0; h < places.size(); ++h)
        for (HighsInt e = flow.first[places[h]]; e != -1; e = flow.next[e]) {
          const HighsInt v = flow.to[e];
          if (e >= numSupport || inSet[v] || (reached[v] != 0) == largest)
            continue;
          inSet[v] = 1;
          places.push_back(v);
        }
      std::sort(places.begin(), places.end());
      if (places.size() < 2 || !seen.insert(places).second) continue;
      cols.clear();
      for (const Arc& arc : arcs)
        if (inSet[arc.tail] && inSet[arc.head]) cols.push_back(arc.col);
      std::sort(cols.begin(), cols.end());
      cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
      const double rhs = places.size() - 1.0;
      double activity = 0.0;
      for (HighsInt j : cols) activity += x[j];
      if (activity <= rhs + kMinViolation) continue;
      vals.assign(cols.size(), 1.0);
      cutpool.addCut(mipsolver, cols.data(), vals.data(), cols.size(), rhs,
                     true);
      ++numCuts;
    }
  }
  rotation = (rotation + numTargets) % numPlaces;
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Subtour separator: %d rows\n", (int)numCuts);
  return numCuts > 0;
}
