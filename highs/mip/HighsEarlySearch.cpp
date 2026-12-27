/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsEarlySearch.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <tuple>
#include <utility>

#include "Highs.h"
#include "lp_data/HighsLpUtils.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsWorkClock.h"
#include "mip/feasibilityjump.hh"
#include "util/HighsRandom.h"

// Repair chains: improve a solution without an LP. A chain moves one column,
// mends each row that this breaks by moving another column, and never turns a
// column back (Blaise, Artigues and Benoist, 2020, there for rows of two and
// three columns). Then columns nearby move to their cheaper side as far as the
// rows allow. A chain that leaves no better solution is taken back.
//
// Its clock is the number of matrix entries that it reads, so that its limits
// do not depend on the machine.
class HighsEarlySearch::Chains {
 public:
  // Adds what its solutions gain to gain
  Chains(HighsEarlySearch& search, HighsRandom& random, double& gain)
      : search_(search),
        gain_(gain),
        model_(*search.model_),
        lp_(model_.lp),
        random_(random),
        direction_(lp_.num_col_, 0),
        queued_(lp_.num_row_, 0) {
    for (HighsInt col = 0; col != lp_.num_col_; ++col) {
      if (lp_.col_lower_[col] == lp_.col_upper_[col]) continue;
      if (lp_.col_cost_[col] != 0) costed_.push_back(col);
      if (isInteger(col))
        integers_.push_back(col);
      else
        has_continuous_ = true;
    }
  }

  // Without a cost no solution is better than another
  bool canImprove() const { return !costed_.empty(); }

  void start(std::vector<double> x) {
    x_ = std::move(x);
    sumRows();
    best_x_ = x_;
    best_cost_ = cost_;
    offered_cost_ = cost_;
    is_new_ = true;
    last_gain_ = work_;
  }
  const std::vector<double>& best() const { return best_x_; }
  bool isBetter(const double cost) const {
    return best_x_.empty() || isLess(cost, best_cost_);
  }
  // Whether an LP can improve a solution by the continuous columns alone
  bool hasContinuous() const { return has_continuous_; }

  // Whether many chains in a row have not improved the solution
  bool isQuiet() const { return work_ - last_gain_ > kPatience; }

  // Runs chains until enough() or isQuiet(). Returns whether the best solution
  // got better
  template <typename Enough>
  bool descend(const Enough& enough) {
    const double before = best_cost_;
    heat_ = 0;
    if (is_new_) {
      is_new_ = false;
      moveAll();
      keep();
      last_gain_ = work_;
    }
    for (HighsInt num = 1; !search_.stopped(); ++num) {
      if (chain()) last_gain_ = work_;
      if ((num & 15) != 0) continue;
      if (enough() || isQuiet()) break;
      if ((num & 4095) == 0 ||
          (work_ >= next_offer_ && isLess(cost_, best_cost_)))
        keep();
    }
    keep();
    offer(true);
    return isLess(best_cost_, before);
  }

  // One cycle of simulated annealing from the best solution: chains that make
  // it worse are kept too, fewer and fewer of them. Returns whether it found a
  // better one
  template <typename Enough>
  bool anneal(const Enough& enough) {
    if (losses_.size() < 20) return false;
    if (first_heat_ == 0) {
      std::vector<double> losses = losses_;
      const size_t quarter = losses.size() / 4;
      std::nth_element(losses.begin(), losses.begin() + quarter, losses.end());
      first_heat_ = losses[quarter];
    }
    const double before = best_cost_;
    const int64_t began = work_;
    for (HighsInt num = 0; !search_.stopped(); ++num) {
      if ((num & 15) == 0) {
        const double part = static_cast<double>(work_ - began) / cycle_;
        if (part >= 1 || enough()) break;
        heat_ = first_heat_ * std::pow(0.01, part);
      }
      chain();
      // The next chain can lose a better solution
      if (isLess(cost_, best_cost_))
        keep();
      else if ((num & 65535) == 65535)
        sumRows();
    }
    heat_ = 0;
    offer(true);
    const bool better = isLess(best_cost_, before);
    ++num_cycles_;
    if (!better) first_heat_ *= num_cycles_ % 3 == 0 ? 8 : 0.35;
    cycle_ = std::min(int64_t{kLongestCycle}, cycle_ + cycle_ / 2);
    x_ = best_x_;
    sumRows();
    if (better) last_gain_ = work_;
    return better;
  }

 private:
  // How a chain begins
  enum Kind {
    kStepDown,  // a column moves by one unit to its cheaper side
    kFarDown,   // the same as far as its bound
    kAnyStep,   // an integer column moves by one unit to any side
    kStepUp,    // a column moves by one unit to its dearer side
    kNumKinds
  };
  // About 0.1 s
  static constexpr int64_t kPatience = 25000000;
  static constexpr int64_t kFirstCycle = 5 * kPatience;
  static constexpr int64_t kLongestCycle = 40 * kPatience;
  // A chain ends without a repair when it has moved so many columns, or has
  // broken so many rows
  static constexpr size_t kMaxMoved = 200;
  static constexpr size_t kMaxBroken = 1000;

  bool isInteger(const HighsInt col) const {
    return lp_.integrality_[col] == HighsVarType::kInteger;
  }
  static bool isLess(const double cost, const double than) {
    return cost < than - 1e-9 * std::max(1.0, std::fabs(than));
  }
  // Whether a column can take a step of this size
  bool isStep(const HighsInt col, const double size) const {
    return size > (isInteger(col) ? 0.5 : 1e-9);
  }
  // The distance to the bound on the side of dir, 1 or -1
  double space(const HighsInt col, const HighsInt dir) const {
    return dir > 0 ? lp_.col_upper_[col] - x_[col]
                   : x_[col] - lp_.col_lower_[col];
  }
  // By how much an activity breaks the row: above 0 over its upper side, below
  // 0 under its lower side. Half of the tolerance is left for rounding errors
  double excess(const HighsInt row, const double activity) const {
    const double tolerance = 0.5 * model_.feastol;
    if (activity > lp_.row_upper_[row] + tolerance)
      return activity - lp_.row_upper_[row];
    if (activity < lp_.row_lower_[row] - tolerance)
      return activity - lp_.row_lower_[row];
    return 0;
  }

  void sumRows() {
    row_value_.assign(lp_.num_row_, 0.0);
    cost_ = 0;
    for (HighsInt col = 0; col != lp_.num_col_; ++col) {
      if (isInteger(col)) x_[col] = std::round(x_[col]);
      const double value = x_[col];
      if (value == 0) continue;
      cost_ += lp_.col_cost_[col] * value;
      for (HighsInt el = lp_.a_matrix_.start_[col];
           el != lp_.a_matrix_.start_[col + 1]; ++el)
        row_value_[lp_.a_matrix_.index_[el]] +=
            lp_.a_matrix_.value_[el] * value;
    }
    work_ += lp_.a_matrix_.numNz();
  }

  void shift(const HighsInt col, const double step) {
    x_[col] += step;
    cost_ += lp_.col_cost_[col] * step;
    const HighsInt from = lp_.a_matrix_.start_[col];
    const HighsInt to = lp_.a_matrix_.start_[col + 1];
    for (HighsInt el = from; el != to; ++el)
      row_value_[lp_.a_matrix_.index_[el]] += lp_.a_matrix_.value_[el] * step;
    work_ += to - from;
  }

  // The longest step to the side of dir that breaks no row
  double room(const HighsInt col, const HighsInt dir) {
    double most = space(col, dir);
    const HighsInt from = lp_.a_matrix_.start_[col];
    const HighsInt to = lp_.a_matrix_.start_[col + 1];
    for (HighsInt el = from; el != to && most > 0; ++el) {
      const HighsInt row = lp_.a_matrix_.index_[el];
      const double value = lp_.a_matrix_.value_[el] * dir;
      const double side = value > 0 ? lp_.row_upper_[row] : lp_.row_lower_[row];
      if (std::fabs(side) != kHighsInf)
        most = std::min(most, std::max(0.0, (side - row_value_[row]) / value));
    }
    work_ += to - from;
    return isInteger(col) && most != kHighsInf ? std::floor(most + 1e-9) : most;
  }

  void remember(const HighsInt col, const HighsInt dir) {
    if (direction_[col] != 0) return;
    direction_[col] = static_cast<signed char>(dir);
    moved_.emplace_back(col, x_[col]);
  }

  // Moves a column of the chain, and queues the rows that this breaks
  void move(const HighsInt col, const double step) {
    remember(col, step > 0 ? 1 : -1);
    shift(col, step);
    for (HighsInt el = lp_.a_matrix_.start_[col];
         el != lp_.a_matrix_.start_[col + 1]; ++el) {
      const HighsInt row = lp_.a_matrix_.index_[el];
      if (queued_[row] || excess(row, row_value_[row]) == 0) continue;
      queued_[row] = 1;
      broken_.push_back(row);
    }
  }

  // The rows that a step breaks, less those that it mends
  HighsInt harm(const HighsInt col, const double step) {
    HighsInt num = 0;
    const HighsInt from = lp_.a_matrix_.start_[col];
    const HighsInt to = lp_.a_matrix_.start_[col + 1];
    for (HighsInt el = from; el != to; ++el) {
      const HighsInt row = lp_.a_matrix_.index_[el];
      num +=
          excess(row, row_value_[row] + lp_.a_matrix_.value_[el] * step) != 0;
      num -= excess(row, row_value_[row]) != 0;
    }
    work_ += to - from;
    return num;
  }

  // Mends a row, with one column after the other if one is not enough. Looks
  // at some columns and takes the one that breaks the fewest other rows. The
  // cost decides between equals, and matters more once the chain costs more
  // than limit
  bool mend(const HighsInt row, const double limit) {
    const HighsInt from = model_.ARstart[row];
    const HighsInt length = model_.ARstart[row + 1] - from;
    for (HighsInt round = 0; round != 50 && !search_.stopped(); ++round) {
      const double over = excess(row, row_value_[row]);
      if (over == 0) return true;
      HighsInt best_col = -1;
      double best_step = 0;
      double best_score = kHighsInf;
      const HighsInt first = length > 1 ? random_.integer(length) : 0;
      const HighsInt most = std::min(length, HighsInt{2000});
      HighsInt num_seen = 0;
      HighsInt num_read = 0;
      for (; num_read != most && num_seen != 12; ++num_read) {
        const HighsInt place = first + num_read;
        const HighsInt el = from + (place < length ? place : place - length);
        const HighsInt col = model_.ARindex[el];
        const double value = model_.ARvalue[el];
        const HighsInt dir = (over > 0) == (value > 0) ? -1 : 1;
        if (direction_[col] == -dir) continue;
        const double free = space(col, dir);
        if (!isStep(col, free)) continue;
        double size = std::fabs(over / value);
        if (isInteger(col)) size = std::ceil(size - 1e-9);
        const bool enough = size <= free;
        size = std::min(size, free);
        const double cost = lp_.col_cost_[col] * dir * size;
        double score = 3.0 * harm(col, dir * size) + (enough ? 0 : 2) +
                       0.5 * random_.fraction();
        if (cost > 0) score += cost_ + cost < limit ? 1 : 4;
        if (cost < 0) score -= 1;
        if (score < best_score) {
          best_score = score;
          best_col = col;
          best_step = dir * size;
        }
        ++num_seen;
      }
      work_ += num_read;
      if (best_col == -1) return false;
      move(best_col, best_step);
    }
    return false;
  }

  // Moves the column to its cheaper side as far as the rows allow
  void moveDown(const HighsInt col, const bool in_chain) {
    const HighsInt dir = lp_.col_cost_[col] > 0 ? -1 : 1;
    if (in_chain && direction_[col] == -dir) return;
    const double most = room(col, dir);
    if (!isStep(col, most) || most == kHighsInf) return;
    if (in_chain) remember(col, dir);
    shift(col, dir * most);
  }

  void moveAll() {
    for (size_t i = 0; i != costed_.size(); ++i) {
      if ((i & 1023) == 0 && search_.stopped()) return;
      moveDown(costed_[i], false);
    }
  }

  // The rows of a chain may have more room than before. Columns in them move
  // to their cheaper side, the ones with the largest cost first
  void moveNearby() {
    nearby_.clear();
    HighsInt num_read = 0;
    for (size_t i = 0; i != moved_.size() && num_read < 2000; ++i) {
      const HighsInt col = moved_[i].first;
      for (HighsInt el = lp_.a_matrix_.start_[col];
           el != lp_.a_matrix_.start_[col + 1] && num_read < 2000; ++el) {
        const HighsInt row = lp_.a_matrix_.index_[el];
        const HighsInt from = model_.ARstart[row];
        const HighsInt length = model_.ARstart[row + 1] - from;
        const HighsInt most = std::min(length, HighsInt{50});
        const HighsInt first = length > most ? random_.integer(length) : 0;
        for (HighsInt i_row = 0; i_row != most; ++i_row) {
          const HighsInt place = first + i_row;
          const HighsInt other =
              model_.ARindex[from + (place < length ? place : place - length)];
          if (lp_.col_cost_[other] != 0) nearby_.push_back(other);
        }
        num_read += most;
      }
    }
    work_ += num_read;
    std::sort(nearby_.begin(), nearby_.end(), [&](HighsInt a, HighsInt b) {
      return std::make_pair(-std::fabs(lp_.col_cost_[a]), a) <
             std::make_pair(-std::fabs(lp_.col_cost_[b]), b);
    });
    nearby_.erase(std::unique(nearby_.begin(), nearby_.end()), nearby_.end());
    for (const HighsInt col : nearby_) moveDown(col, true);
  }

  // The first step of a chain. Returns no column if none is found
  std::pair<HighsInt, double> firstStep(const Kind kind) {
    const std::vector<HighsInt>& from = kind == kAnyStep ? integers_ : costed_;
    work_ += 30;
    for (HighsInt i = 0; i != 30; ++i) {
      const HighsInt col =
          from[random_.integer(static_cast<HighsInt>(from.size()))];
      HighsInt dir = lp_.col_cost_[col] > 0 ? -1 : 1;
      if (kind == kStepUp) dir = -dir;
      if (kind == kAnyStep) {
        dir = random_.integer(2) == 0 ? 1 : -1;
        if (!isStep(col, space(col, dir))) dir = -dir;
      }
      const double free = space(col, dir);
      if (!isStep(col, free)) continue;
      const bool far = kind == kFarDown && free != kHighsInf;
      double size = 1;
      if (far)
        size = free;
      else if (!isInteger(col))
        size = random_.fraction() *
               (free != kHighsInf ? free : std::max(1.0, std::fabs(x_[col])));
      return std::make_pair(col, dir * size);
    }
    return std::make_pair(HighsInt{-1}, 0.0);
  }

  // Returns whether the solution got better
  bool chain() {
    // A kind is drawn by what it gained for its work of late
    double share[kNumKinds];
    double total = 0;
    for (HighsInt i = 0; i != kNumKinds; ++i) {
      share[i] = i == kAnyStep && integers_.empty()
                     ? 0
                     : std::max(0.02, gained_[i] / spent_[i]);
      total += share[i];
    }
    double draw = random_.fraction() * total;
    HighsInt kind = 0;
    while (kind != kNumKinds - 1 && (draw -= share[kind]) > 0) ++kind;

    const int64_t began = work_;
    const double old_cost = cost_;
    bool better = false;
    const std::pair<HighsInt, double> step = firstStep(static_cast<Kind>(kind));
    if (step.first != -1) {
      const double limit = heat_ > 0
                               ? old_cost - heat_ * std::log(random_.fraction())
                               : old_cost;
      move(step.first, step.second);
      bool whole = true;
      // A row that is mended can be broken again by a later repair. Then it is
      // in the list once more
      for (size_t i = 0; i != broken_.size() && whole; ++i) {
        const HighsInt row = broken_[i];
        queued_[row] = 0;
        whole = mend(row, limit) && moved_.size() <= kMaxMoved &&
                broken_.size() < kMaxBroken;
      }
      if (whole) moveNearby();
      better = whole && isLess(cost_, old_cost);
      const bool worse = whole && isLess(old_cost, cost_);
      if (worse && losses_.size() < 1000) losses_.push_back(cost_ - old_cost);
      // One of the same cost is taken too: it may lead to a better one
      if (!whole || (worse && cost_ > limit)) {
        for (size_t i = moved_.size(); i-- != 0;) {
          const HighsInt col = moved_[i].first;
          shift(col, moved_[i].second - x_[col]);
          x_[col] = moved_[i].second;
        }
        cost_ = old_cost;
      }
      for (const std::pair<HighsInt, double>& entry : moved_)
        direction_[entry.first] = 0;
      moved_.clear();
      for (const HighsInt row : broken_) queued_[row] = 0;
      broken_.clear();
    }
    spent_[kind] =
        0.999 * spent_[kind] + 1e-3 * static_cast<double>(work_ - began);
    gained_[kind] = 0.999 * gained_[kind] + (better ? 1 : 0);
    return better;
  }

  // Sums the rows again, since many steps have added up rounding errors. Keeps
  // the solution if it is still one and is the best, and goes back to the best
  // one if not
  void keep() {
    sumRows();
    bool feasible = true;
    for (HighsInt row = 0; row != lp_.num_row_ && feasible; ++row)
      feasible = excess(row, row_value_[row]) == 0;
    if (!feasible) {
      x_ = best_x_;
      sumRows();
      return;
    }
    if (!isLess(cost_, best_cost_)) return;
    best_x_ = x_;
    best_cost_ = cost_;
    offer(false);
  }

  // Offers the best solution, not too often since that reads the model with
  // more digits. The main thread waits for the end, so then only a model that
  // is read at once is worth it
  void offer(const bool last) {
    if (!isLess(best_cost_, offered_cost_)) return;
    if (last ? search_.stopped() && lp_.a_matrix_.numNz() > 200000
             : work_ < next_offer_)
      return;
    search_.offer(best_x_, kSolutionSourceHeuristic, &gain_);
    offered_cost_ = best_cost_;
    next_offer_ = work_ + kPatience / 10 +
                  20 * static_cast<int64_t>(lp_.a_matrix_.numNz());
  }

  HighsEarlySearch& search_;
  double& gain_;
  const HighsBoxModel& model_;
  const HighsLp& lp_;
  HighsRandom& random_;
  std::vector<HighsInt> costed_, integers_;  // columns that are not fixed
  bool has_continuous_ = false;
  std::vector<double> x_, row_value_;
  double cost_ = 0;
  int64_t work_ = 0;
  // The chain that runs: the side to which a column has moved, and its value
  // before
  std::vector<signed char> direction_;
  std::vector<std::pair<HighsInt, double>> moved_;
  std::vector<char> queued_;
  std::vector<HighsInt> broken_, nearby_;
  double gained_[kNumKinds] = {1, 1, 1, 1};
  double spent_[kNumKinds] = {1, 1, 1, 1};
  bool is_new_ = true;     // the solution, to these chains
  int64_t last_gain_ = 0;  // the work before it
  std::vector<double> best_x_;
  double best_cost_ = kHighsInf;
  double offered_cost_ = kHighsInf;
  int64_t next_offer_ = 0;
  // What chains would have cost that made the solution worse
  std::vector<double> losses_;
  double heat_ = 0;
  double first_heat_ = 0;
  int64_t cycle_ = kFirstCycle;
  HighsInt num_cycles_ = 0;
};

// A lane of dives. Each dive fixes the integer columns one by one, in one of
// several orders and at one of several values, and propagates. If both values
// of a column fail it stays free. An LP finds the best continuous columns, and
// a short Feasibility Jump tries to repair a dive that failed. Once there is a
// solution, dives have to beat it by a part of the way to the bound that
// propagation gives. That part gets smaller when dives fail.
class HighsEarlySearch::Diver {
 public:
  Diver(HighsEarlySearch& search, HighsInt lane, HighsInt num_lanes,
        bool at_root)
      : search_(search),
        model_(*search.model_),
        lp_(model_.lp),
        lane_(lane),
        num_lanes_(num_lanes),
        at_root_(at_root),
        solves_lp_(lane == 0),
        began_(std::chrono::steady_clock::now()),
        time_limit_(std::chrono::seconds(at_root ? 1 : 3)),
        box_(model_) {
    const HighsUInt seed = search.mipsolver_.options_mip_->random_seed;
    random_.initialise(1000 * seed + lane + (at_root ? 500 : 0));
    box_.setStop(&search.stop_);
  }

  void run() {
    if (!box_.reset(lp_.col_lower_, lp_.col_upper_, kHighsInf)) return;
    collect();
    const bool with_chains =
        search_.mipsolver_.options_mip_->mip_heuristic_run_repair_chains;
    std::unique_ptr<Chains> chains;
    // Beside the root LP begin with other dives than beside presolve
    HighsInt round = at_root_;
    while (!timeUp()) {
      gain_ = 0;
      const std::chrono::steady_clock::time_point start =
          std::chrono::steady_clock::now();
      const bool has_solution =
          search_.best_cost_.load(std::memory_order_relaxed) != kHighsInf;
      Kind kind = kDives;
      if (has_solution) {
        if (hunts_) {
          hunts_ = false;
          // One lane beside the root LP is enough to improve the solution
          if (at_root_ && lane_ != 0) return;
          time_limit_ =
              std::max(time_limit_, start - began_ + std::chrono::seconds(1));
        }
        if (with_chains) {
          if (!chains) chains.reset(new Chains(search_, random_, gain_));
          if (chains->canImprove())
            kind = dives_end_ ? kChains : search_.nextKind(lane_, random_);
        }
      }
      if (kind == kChains) {
        const bool is_last = dives_end_ && chains->isQuiet();
        if (!improve(*chains) && is_last) return;
      } else {
        box_.clear();
        if (!setLimit()) {
          if (!chains || !chains->canImprove()) return;
          dives_end_ = true;
          continue;
        }
        dive(round++);
      }
      if (has_solution)
        search_.count(kind, gain_, std::chrono::steady_clock::now() - start);
    }
  }

 private:
  enum Order { kLocks, kInput, kRandom, kEqualities, kConflicts };
  enum Value { kFewLocks, kUp, kCheap, kRandomLocks };
  struct Plan {
    Order order;
    Value value;
  };

  static const Plan& plan(HighsInt i) {
    // The first four together find solutions as early as all of them
    static const Plan plans[] = {{kEqualities, kUp},
                                 {kLocks, kFewLocks},
                                 {kInput, kUp},
                                 {kLocks, kUp},
                                 {kLocks, kCheap},
                                 {kRandom, kRandomLocks},
                                 {kConflicts, kUp},
                                 {kConflicts, kFewLocks},
                                 {kEqualities, kFewLocks},
                                 {kRandom, kCheap},
                                 {kConflicts, kCheap},
                                 {kInput, kFewLocks},
                                 {kConflicts, kRandomLocks},
                                 {kEqualities, kRandomLocks}};
    return plans[i % (sizeof(plans) / sizeof(plans[0]))];
  }

  // While there is no solution, only the main thread ends the lane
  bool timeUp() const {
    return search_.stopped() ||
           (!hunts_ && std::chrono::steady_clock::now() - began_ > time_limit_);
  }

  // Dives have to beat the best solution by a part of the way to the bound that
  // propagation gives, and by a smaller one when they fail. Returns whether
  // such a solution is possible
  bool setLimit() {
    limit_ = kHighsInf;
    const double cost = search_.best_cost_.load(std::memory_order_relaxed);
    if (cost == kHighsInf) return true;
    if (last_cost_ != kHighsInf && cost >= last_cost_) part_ /= 2;
    last_cost_ = cost;
    const double size = std::max(1.0, std::fabs(cost));
    const double way = least_cost_ != -kHighsInf ? cost - least_cost_ : size;
    if (way <= 1e-9 * size) return false;
    // Propagation alone can show that a limit is too low
    for (;; part_ /= 2) {
      if (part_ < 0.002 || timeUp()) return false;
      limit_ = cost - part_ * way;
      box_.setObjLimit(limit_);
      if (box_.settle()) return true;
      box_.clear();
    }
  }

  // What all dives of the lane need
  void collect() {
    up_locks_.assign(lp_.num_col_, 0);
    down_locks_.assign(lp_.num_col_, 0);
    least_cost_ = 0;
    for (HighsInt col = 0; col != lp_.num_col_; ++col) {
      for (HighsInt el = lp_.a_matrix_.start_[col];
           el != lp_.a_matrix_.start_[col + 1]; ++el) {
        const HighsInt row = lp_.a_matrix_.index_[el];
        const bool positive = lp_.a_matrix_.value_[el] > 0;
        if (lp_.row_upper_[row] != kHighsInf)
          ++(positive ? up_locks_ : down_locks_)[col];
        if (lp_.row_lower_[row] != -kHighsInf)
          ++(positive ? down_locks_ : up_locks_)[col];
      }
      const double cost = lp_.col_cost_[col];
      if (cost != 0)
        least_cost_ += cost * (cost > 0 ? box_.lower(col) : box_.upper(col));
    }
    conflicts_.assign(lp_.num_row_ + 1, 0);
  }

  // The integer columns that are not fixed, in the order of the dive
  void sortColumns(const Order order) {
    key_.assign(lp_.num_col_, 0.0);
    if (order == kEqualities) {
      // Column by column of the rows that need some, the shortest ones first
      std::vector<std::pair<double, HighsInt>> rows;
      for (HighsInt row = 0; row != lp_.num_row_; ++row) {
        const HighsInt length = model_.ARstart[row + 1] - model_.ARstart[row];
        if (lp_.row_lower_[row] == lp_.row_upper_[row] || needsMore(row))
          rows.emplace_back(
              length * (0.5 + random_.fraction()) / (1 + conflicts_[row]), row);
      }
      std::sort(rows.begin(), rows.end());
      // The place of the row, and within it cheap columns first
      for (size_t place = rows.size(); place != 0; --place) {
        const HighsInt row = rows[place - 1].second;
        for (HighsInt el = model_.ARstart[row]; el != model_.ARstart[row + 1];
             ++el)
          key_[model_.ARindex[el]] = -static_cast<double>(place);
      }
      for (double& key : key_)
        if (key == 0) key = -kHighsInf;
    }
    order_.clear();
    for (HighsInt col = 0; col != lp_.num_col_; ++col) {
      if (!box_.isInteger(col) || box_.isFixed(col)) continue;
      order_.push_back(col);
      const double num_locks = up_locks_[col] + down_locks_[col];
      switch (order) {
        case kLocks:
          key_[col] = num_locks + 0.5 * random_.fraction();
          break;
        case kInput:
          key_[col] = -static_cast<double>(col);
          break;
        case kRandom:
          key_[col] = random_.fraction();
          break;
        case kEqualities:
          break;
        case kConflicts:
          key_[col] = 1e-3 * (num_locks + random_.fraction());
          for (HighsInt el = lp_.a_matrix_.start_[col];
               el != lp_.a_matrix_.start_[col + 1]; ++el)
            key_[col] += conflicts_[lp_.a_matrix_.index_[el]];
      }
    }
    if (order == kEqualities) {
      cost_key_.resize(lp_.num_col_);
      for (const HighsInt col : order_)
        cost_key_[col] = lp_.col_cost_[col] * (0.8 + 0.4 * random_.fraction());
      std::sort(order_.begin(), order_.end(), [&](HighsInt a, HighsInt b) {
        return std::make_tuple(-key_[a], cost_key_[a], a) <
               std::make_tuple(-key_[b], cost_key_[b], b);
      });
    } else {
      std::sort(order_.begin(), order_.end(), [&](HighsInt a, HighsInt b) {
        return std::make_pair(-key_[a], a) < std::make_pair(-key_[b], b);
      });
    }
  }

  // Whether the row is broken with every column at its cheap side
  bool needsMore(const HighsInt row) const {
    if (lp_.row_lower_[row] == -kHighsInf) return false;
    double least = 0;
    for (HighsInt el = model_.ARstart[row]; el != model_.ARstart[row + 1];
         ++el) {
      const double value = model_.ARvalue[el];
      const HighsInt col = model_.ARindex[el];
      least += value * (value > 0 ? box_.lower(col) : box_.upper(col));
    }
    return least < lp_.row_lower_[row] - model_.feastol;
  }

  double valueFor(const Value value, const HighsInt col) {
    const double cost = lp_.col_cost_[col];
    const HighsInt up = up_locks_[col];
    const HighsInt down = down_locks_[col];
    bool raise = true;
    switch (value) {
      case kFewLocks:
        raise = up < down || (up == down && cost < 0);
        break;
      case kUp:
        break;
      case kCheap:
        raise = cost < 0 || (cost == 0 && up < down);
        break;
      case kRandomLocks:
        raise = random_.fraction() * (up + down + 1) >= up + 0.5;
    }
    const double lower = box_.lower(col);
    const double upper = box_.upper(col);
    if (raise && upper != kHighsInf) return upper;
    if (lower != -kHighsInf) return lower;
    return upper != kHighsInf ? upper : 0.0;
  }

  // Improves the best solution of all lanes by chains, for about 0.1 s or one
  // cycle of annealing. Returns whether it got better
  bool improve(Chains& chains) {
    const std::chrono::steady_clock::time_point start =
        std::chrono::steady_clock::now();
    const auto time_up = [this]() { return timeUp(); };
    const auto enough = [&]() {
      return timeUp() || std::chrono::steady_clock::now() - start >
                             std::chrono::milliseconds(100);
    };
    const auto follow = [&]() {
      if (chains.isBetter(search_.best_cost_.load(std::memory_order_relaxed)))
        chains.start(search_.bestPoint());
    };
    follow();
    if (solves_lp_ && chains.hasContinuous()) solveContinuous(chains.best());
    solves_lp_ = false;
    follow();
    const bool better =
        chains.isQuiet() ? chains.anneal(time_up) : chains.descend(enough);
    solves_lp_ = better && lane_ == 0;
    return better;
  }

  // Finds the best continuous columns for the integer ones of the solution, if
  // that has taken at most a fifth of the time of the lane so far
  void solveContinuous(const std::vector<double>& x) {
    const std::chrono::steady_clock::time_point start =
        std::chrono::steady_clock::now();
    if (5 * lp_time_ > start - began_) return;
    box_.clear();
    bool fixed = true;
    for (HighsInt col = 0; col != lp_.num_col_ && fixed; ++col)
      fixed =
          !box_.isInteger(col) || box_.isFixed(col) || box_.fix(col, x[col]);
    if (fixed) solveRest();
    lp_time_ += std::chrono::steady_clock::now() - start;
  }

  void dive(const HighsInt round) {
    const Plan& how = plan(lane_ + round * num_lanes_);
    sortColumns(how.order);
    HighsInt num_failed = 0;
    HighsInt num_looks = 0;
    for (const HighsInt col : order_) {
      if (box_.isFixed(col)) continue;
      if ((++num_looks & 63) == 0 && timeUp()) return;
      const double value = valueFor(how.value, col);
      if (box_.fix(col, value)) continue;
      ++conflicts_[box_.conflictRow()];
      // The other side, and there the end next to the value that failed
      const size_t mark = box_.mark();
      const bool at_lower = value <= box_.lower(col);
      const bool open = at_lower ? box_.restrict(col, value + 1, kHighsInf)
                                 : box_.restrict(col, -kHighsInf, value - 1);
      if (search_.stopped()) return;
      if (open) {
        const double next = at_lower ? box_.lower(col) : box_.upper(col);
        if (std::fabs(next) == kHighsInf || !box_.fix(col, next)) ++num_failed;
      } else {
        ++conflicts_[box_.conflictRow()];
        box_.undo(mark);
        if (++num_failed > 50 + static_cast<HighsInt>(order_.size()) / 20)
          break;
      }
    }
    if (num_failed == 0 && solveRest()) return;
    if (timeUp()) return;
    // Repair what the dive has left
    std::vector<double> x(lp_.num_col_);
    for (HighsInt col = 0; col != lp_.num_col_; ++col) {
      const double lower = box_.lower(col);
      const double upper = box_.upper(col);
      const bool raise = !box_.isInteger(col) && lp_.col_cost_[col] < 0;
      x[col] = raise && upper != kHighsInf ? upper
               : lower != -kHighsInf       ? lower
               : upper != kHighsInf        ? upper
                                           : 0.0;
    }
    if (!search_.feasibilityJump(x, limit_, 64, 16, random_.integer(),
                                 &gain_) ||
        timeUp())
      return;
    // An LP can improve the continuous columns
    box_.clear();
    for (const HighsInt col : order_)
      if (!box_.isFixed(col) && !box_.fix(col, x[col])) return;
    solveRest();
  }

  // Finds the best values for the columns that are not fixed, all of them
  // continuous, and offers the point. Returns whether it is feasible
  bool solveRest() {
    HighsLp rest;
    HighsBasis no_basis;
    std::vector<HighsInt> cols;
    box_.extract(rest, no_basis, cols);
    if (cols.empty())
      return search_.offer(box_.lower(), kSolutionSourceHeuristic, &gain_);
    rest.integrality_.clear();
    if (!highs_) {
      highs_.reset(new Highs());
      highs_->setOptionValue("output_flag", false);
      highs_->setOptionValue("solver", kSimplexString);
      highs_->setOptionValue("presolve", kHighsOffString);
      // The model may miss a row by the tolerance of the MIP solver, and no
      // more
      highs_->setOptionValue("primal_feasibility_tolerance",
                             std::max(0.1 * model_.feastol, 1e-10));
      highs_->setCallback(
          [this](int, const std::string&, const HighsCallbackOutput*,
                 HighsCallbackInput* data_in,
                 void*) { data_in->user_interrupt = timeUp(); });
      highs_->startCallback(kCallbackSimplexInterrupt);
      // The main thread waits for the end, so look for it in each iteration
      highs_->setOptionValue("simplex_callback_frequency", 1);
    }
    if (highs_->passModel(std::move(rest)) == HighsStatus::kError ||
        highs_->run() == HighsStatus::kError ||
        highs_->getModelStatus() != HighsModelStatus::kOptimal)
      return false;
    std::vector<double> x;
    box_.complete(cols, highs_->getSolution().col_value, x);
    for (const HighsInt col : cols)
      x[col] =
          std::min(std::max(x[col], lp_.col_lower_[col]), lp_.col_upper_[col]);
    return search_.offer(x, kSolutionSourceHeuristic, &gain_);
  }

  HighsEarlySearch& search_;
  const HighsBoxModel& model_;
  const HighsLp& lp_;
  const HighsInt lane_;
  const HighsInt num_lanes_;
  const bool at_root_;      // beside its first LP, and not beside presolve
  bool hunts_ = true;       // there was no solution yet
  bool dives_end_ = false;  // propagation shows that they find nothing better
  bool solves_lp_;          // for the solution that chains have found
  double gain_ = 0;         // of what the lane does now
  double last_cost_ = kHighsInf;
  double part_ = 0.2;
  const std::chrono::steady_clock::time_point began_;
  std::chrono::steady_clock::duration time_limit_;
  HighsBox box_;
  HighsRandom random_;
  std::vector<HighsInt> up_locks_, down_locks_;
  // How often propagation of the row has refuted a fixing
  std::vector<HighsInt> conflicts_;
  std::vector<HighsInt> order_;
  std::vector<double> key_, cost_key_;
  double least_cost_ = 0;
  double limit_ = kHighsInf;  // on the cost of what the dive looks for
  std::unique_ptr<Highs> highs_;
  // Of the LPs for solutions that chains have improved
  std::chrono::steady_clock::duration lp_time_{0};
};

HighsEarlySearch::HighsEarlySearch(const HighsMipSolver& mipsolver)
    : mipsolver_(mipsolver), original_(*mipsolver.orig_model_) {
  tasks_.reset(new highs::parallel::TaskGroup());
  tasks_->spawn([this]() { run(); });
}

void HighsEarlySearch::stop() {
  requestStop();
  if (!tasks_) return;
  tasks_->taskWait();
  tasks_.reset();
}

void HighsEarlySearch::beside(const HighsInt num_free,
                              const std::function<void()>& work) {
  assert(!tasks_);
  // A short presolve can end before there is a model
  if (model_ && num_free > 0) {
    stop_.store(false, std::memory_order_relaxed);
    tasks_.reset(new highs::parallel::TaskGroup());
    // A first solution is worth more lanes than a better one
    const HighsInt num_lanes =
        best_cost_.load(std::memory_order_relaxed) != kHighsInf
            ? 1
            : std::min(num_free, numLanes());
    for (HighsInt lane = 0; lane != num_lanes; ++lane)
      tasks_->spawn(
          [this, lane, num_lanes]() { runLane(lane, num_lanes, true); });
  }
  try {
    work();
  } catch (...) {
    requestStop();
    throw;
  }
  stop();
}

HighsEarlySolution HighsEarlySearch::take() {
  std::lock_guard<std::mutex> lock(best_mutex_);
  news_.store(false, std::memory_order_relaxed);
  return best_;
}

std::vector<double> HighsEarlySearch::bestPoint() {
  std::lock_guard<std::mutex> lock(best_mutex_);
  return best_.x;
}

HighsEarlySearch::Kind HighsEarlySearch::nextKind(const HighsInt lane,
                                                  HighsRandom& random) {
  std::lock_guard<std::mutex> lock(best_mutex_);
  const Payoff& dives = payoffs_[kDives];
  const Payoff& chains = payoffs_[kChains];
  // Half of the lanes each until both have been tried
  if (dives.seconds == 0 || chains.seconds == 0)
    return lane % 2 == 0 ? kChains : kDives;
  const double chains_lead =
      chains.gain * dives.seconds - dives.gain * chains.seconds;
  if (chains_lead == 0) return random.integer(2) == 0 ? kChains : kDives;
  // The other kind now and then, since what pays changes
  return (chains_lead > 0) == (random.integer(8) != 0) ? kChains : kDives;
}

void HighsEarlySearch::count(
    const Kind kind, const double gain,
    const std::chrono::steady_clock::duration duration) {
  std::lock_guard<std::mutex> lock(best_mutex_);
  Payoff& payoff = payoffs_[kind];
  payoff.gain = 0.7 * payoff.gain + gain;
  payoff.seconds =
      0.7 * payoff.seconds +
      std::max(1e-6, std::chrono::duration<double>(duration).count());
}

HighsInt HighsEarlySearch::numLanes() const {
  // With the main thread and the first jump that is half of eight threads, so
  // that none has to share a core where a core has two. More lanes find little
  // more, and slow presolve down. A lane has a copy of the model for its jumps,
  // so a large model gets fewer of them
  const HighsInt num_nz = std::max(HighsInt{1}, original_.a_matrix_.numNz());
  return std::max(HighsInt{1},
                  std::min(HighsInt{highs::parallel::num_threads()} / 4,
                           HighsInt{20000000} / num_nz));
}

void HighsEarlySearch::runLane(const HighsInt lane, const HighsInt num_lanes,
                               const bool at_root) {
  if (stopped()) return;
  HighsWorkClock::Scope apart;
  try {
    Diver(*this, lane, num_lanes, at_root).run();
  } catch (const std::exception&) {
  }
}

void HighsEarlySearch::run() {
  if (stopped()) return;
  // No worker of the search is charged for what runs here. An error here says
  // nothing about the solve beside it: it may still have enough memory
  HighsWorkClock::Scope apart;
  try {
    trivialPoints();
    if (stopped()) return;
    makeModel();
    const HighsInt num_lanes = numLanes();
    highs::parallel::TaskGroup divers;
    for (HighsInt lane = 0; lane != num_lanes; ++lane)
      divers.spawn(
          [this, lane, num_lanes]() { runLane(lane, num_lanes, false); });
    try {
      if (mipsolver_.options_mip_->mip_heuristic_run_feasibility_jump) {
        const HighsLp& lp = model_->lp;
        std::vector<double> x(lp.num_col_);
        for (HighsInt col = 0; col != lp.num_col_; ++col)
          x[col] = lp.col_lower_[col] != -kHighsInf  ? lp.col_lower_[col]
                   : lp.col_upper_[col] != kHighsInf ? lp.col_upper_[col]
                                                     : 0.0;
        // The efforts are those of HighsMipSolverData::feasibilityJump
        feasibilityJump(x, kHighsInf, 1024, 256,
                        mipsolver_.options_mip_->random_seed);
      }
    } catch (const std::exception&) {
    }
    divers.taskWait();
  } catch (const std::exception&) {
  }
}

void HighsEarlySearch::makeModel() {
  const double feastol = mipsolver_.options_mip_->mip_feasibility_tolerance;
  HighsLp lp = original_;
  if (lp.sense_ == ObjSense::kMaximize) {
    lp.sense_ = ObjSense::kMinimize;
    for (double& cost : lp.col_cost_) cost = -cost;
  }
  lp.offset_ = 0;
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    if (lp.integrality_[col] == HighsVarType::kContinuous) continue;
    lp.integrality_[col] = HighsVarType::kInteger;
    lp.col_lower_[col] = std::ceil(lp.col_lower_[col] - feastol);
    lp.col_upper_[col] = std::floor(lp.col_upper_[col] + feastol);
  }
  model_.reset(new HighsBoxModel(std::move(lp), HighsBasis(), feastol));
}

bool HighsEarlySearch::isStrict(const std::vector<double>& x,
                                const std::vector<double>& row_value) const {
  for (HighsInt col = 0; col != original_.num_col_; ++col)
    if (!(x[col] >= original_.col_lower_[col] &&
          x[col] <= original_.col_upper_[col]) ||
        (original_.integrality_[col] != HighsVarType::kContinuous &&
         x[col] != std::round(x[col])))
      return false;
  for (HighsInt row = 0; row != original_.num_row_; ++row)
    if (!(row_value[row] >= original_.row_lower_[row] &&
          row_value[row] <= original_.row_upper_[row]))
      return false;
  return true;
}

bool HighsEarlySearch::offer(const std::vector<double>& x, const int source,
                             double* const gain) {
  MipViolation violation;
  HighsCDouble objective;
  std::vector<double> row_value;
  calculateRowValuesQuad(original_, x, row_value);
  if (!mipsolver_.solutionFeasible(&original_, x, &row_value, violation,
                                   objective))
    return false;
  const bool strict = isStrict(x, row_value);
  const double value = static_cast<double>(objective);
  const double cost = static_cast<double>(static_cast<int>(original_.sense_) *
                                          (objective - original_.offset_));
  std::lock_guard<std::mutex> lock(best_mutex_);
  if (strict && cost < strict_cost_) {
    strict_cost_ = cost;
    best_.strict_objective = value;
    news_.store(true, std::memory_order_relaxed);
  }
  const double last_cost = best_cost_.load(std::memory_order_relaxed);
  if (cost >= last_cost) return true;
  if (gain && last_cost != kHighsInf)
    *gain += (last_cost - cost) /
             std::max({1.0, std::fabs(last_cost), std::fabs(cost)});
  best_.x = x;
  best_.objective = value;
  violation.copy(best_.bound_violation, best_.row_violation,
                 best_.integrality_violation);
  best_.source = source;
  best_cost_.store(cost, std::memory_order_relaxed);
  news_.store(true, std::memory_order_relaxed);
  return true;
}

// The points that HighsMipSolverData::trivialHeuristics tries after presolve
void HighsEarlySearch::trivialPoints() {
  const HighsInt num_col = original_.num_col_;
  const HighsSparseMatrix& matrix = original_.a_matrix_;
  std::vector<double> lower(num_col);
  std::vector<double> upper(num_col);
  std::vector<double> lock_point(num_col);
  bool finite_lower = true;
  bool finite_upper = true;
  bool zero_in_bounds = true;
  for (HighsInt col = 0; col != num_col; ++col) {
    if (original_.integrality_[col] == HighsVarType::kContinuous) return;
    lower[col] = std::ceil(original_.col_lower_[col]);
    upper[col] = std::floor(original_.col_upper_[col]);
    if (!(lower[col] <= upper[col])) return;
    finite_lower = finite_lower && lower[col] > -kHighsInf;
    finite_upper = finite_upper && upper[col] < kHighsInf;
    zero_in_bounds = zero_in_bounds && lower[col] <= 0 && upper[col] >= 0;
    HighsInt num_positive = 0;
    const HighsInt from = matrix.start_[col];
    const HighsInt to = matrix.start_[col + 1];
    for (HighsInt el = from; el != to; ++el)
      num_positive += matrix.value_[el] > 0;
    lock_point[col] =
        num_positive > to - from - num_positive ? lower[col] : upper[col];
  }
  if (zero_in_bounds)
    offer(std::vector<double>(num_col, 0.0), kSolutionSourceTrivialZ);
  if (finite_lower) offer(lower, kSolutionSourceTrivialL);
  if (finite_upper) offer(upper, kSolutionSourceTrivialU);
  if (finite_lower && finite_upper) offer(lock_point, kSolutionSourceTrivialP);
}

bool HighsEarlySearch::feasibilityJump(std::vector<double>& x,
                                       const double limit,
                                       const size_t max_effort,
                                       const size_t max_effort_without_gain,
                                       const HighsUInt seed,
                                       double* const gain) {
  bool found = false;
#ifndef HIGHSINT64
  namespace fj = external_feasibilityjump;
  // The log is for the main thread
  HighsLogOptions log_options;
  bool no_output = false;
  HighsInt no_dev_level = 0;
  log_options.output_flag = &no_output;
  log_options.log_to_console = &no_output;
  log_options.log_dev_level = &no_dev_level;

  const HighsLp& lp = model_->lp;
  fj::FeasibilityJumpSolver solver(log_options, seed, 1e-9, model_->feastol);
  // The main thread waits for the end once presolve is over
  solver.callbackEffort = 10000;
  std::vector<HighsInt> cost_index;
  std::vector<double> cost_value;
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    const double lower = lp.col_lower_[col];
    const double upper = lp.col_upper_[col];
    // Presolve tells the user about illegal bounds
    if (!(lower <= upper) || lower == kHighsInf || upper == -kHighsInf)
      return false;
    solver.addVar(lp.integrality_[col] == HighsVarType::kContinuous
                      ? fj::VarType::Continuous
                      : fj::VarType::Integer,
                  lower, upper, lp.col_cost_[col]);
    if (limit != kHighsInf && lp.col_cost_[col] != 0) {
      cost_index.push_back(col);
      cost_value.push_back(lp.col_cost_[col]);
    }
  }
  // The solver copies the rows, and changes nothing through these pointers
  const auto add = [&](fj::RowType type, double side, HighsInt length,
                       const HighsInt* index, const double* value) {
    solver.addConstraint(type, side, length, const_cast<HighsInt*>(index),
                         const_cast<double*>(value),
                         /* relax_continuous = */ 0);
  };
  for (HighsInt row = 0; row != lp.num_row_; ++row) {
    if ((row & 1023) == 0 && stopped()) return false;
    const HighsInt start = model_->ARstart[row];
    const HighsInt length = model_->ARstart[row + 1] - start;
    const HighsInt* index = model_->ARindex.data() + start;
    const double* value = model_->ARvalue.data() + start;
    if (lp.row_lower_[row] != -kHighsInf)
      add(fj::RowType::Gte, lp.row_lower_[row], length, index, value);
    if (lp.row_upper_[row] != kHighsInf)
      add(fj::RowType::Lte, lp.row_upper_[row], length, index, value);
  }
  if (!cost_index.empty())
    add(fj::RowType::Lte, limit, static_cast<HighsInt>(cost_index.size()),
        cost_index.data(), cost_value.data());

  const size_t num_nz = std::max(size_t{1}, model_->ARvalue.size());
  std::vector<double> start = x;
  solver.solve(start.data(), [&](const fj::FJStatus& status) {
    if (status.solution != nullptr) {
      std::vector<double> point(status.solution,
                                status.solution + status.numVars);
      if (offer(point, kSolutionSourceFeasibilityJump, gain)) {
        found = true;
        x = std::move(point);
      }
    }
    return stopped() || status.totalEffort > max_effort * num_nz ||
                   status.effortSinceLastImprovement >
                       max_effort_without_gain * num_nz
               ? fj::CallbackControlFlow::Terminate
               : fj::CallbackControlFlow::Continue;
  });
#endif
  return found;
}
