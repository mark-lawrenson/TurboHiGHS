/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsSmallTree.h"

#include <algorithm>
#include <cmath>

#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "util/HighsIntegers.h"

namespace {
// The work that the tree may do, in entries of a tableau that a pivot changes.
// It is a few milliseconds. A tenth of it is there at the start, and the rest
// in step with the part of the tree that is closed. So a tree that is too large
// is given up early
constexpr double kBudget = 1e7;
constexpr double kBudgetAtStart = 0.1 * kBudget;
// An entry of the model in a proof takes about as long as this many of those
constexpr double kProofWork = 4;
// Stands in for an infinite side of a row
constexpr double kHuge = 1e30;
// By how much a value may miss a bound or an integer, relative to its size
constexpr double kPrecision = 1e-9;
constexpr double kSmallestPivot = 1e-11;

bool isMissed(const double value, const double lower, const double upper,
              const double size) {
  const double room = kPrecision * std::max(1.0, size);
  return value < lower - room || value > upper + room;
}
}  // namespace

void HighsSmallTree::Tableau::resize(const HighsInt num_row_,
                                     const HighsInt num_col_) {
  num_row = num_row_;
  num_col = num_col_;
  width = (num_col + 3) & ~3;
  const size_t num_entries = size_t(num_row) * width;
  if (matrix.size() < num_entries) matrix.resize(num_entries);
  basic.resize(num_row);
  value.resize(num_row);
  lower.resize(num_row);
  upper.resize(num_row);
  nonbasic.resize(num_col);
  at_upper.resize(num_col);
  cost.assign(width, 0.0);
  col_lower.assign(width, 0.0);
  col_upper.assign(width, 0.0);
}

HighsSmallTree::HighsSmallTree(const HighsMipSolver& mipsolver)
    : mipsolver_(mipsolver),
      lp_(*mipsolver.model_),
      num_col_(lp_.num_col_),
      num_row_(lp_.num_row_),
      feastol_(mipsolver.mipdata_->feastol) {}

HighsSmallTree::Outcome HighsSmallTree::solve() {
  if (!setup()) return Outcome::kGaveUp;
  num_nodes_ = 1;
  closeNode(0, 1.0);
  if (gave_up_) return Outcome::kGaveUp;
  return objective_ == kHighsInf ? Outcome::kInfeasible : Outcome::kOptimal;
}

bool HighsSmallTree::isIntegral(const HighsInt var) const {
  return var < num_col_ && mipsolver_.isColIntegral(var);
}

bool HighsSmallTree::overBudget(const double cells) {
  work_ += cells;
  if (work_ > kBudgetAtStart + kBudget * closed_) giveUp();
  return gave_up_;
}

bool HighsSmallTree::setup() {
  // No tableau if its first pivot would use up the budget
  if (3.0 * num_row_ * num_col_ > kBudgetAtStart) return false;
  const HighsMipSolverData& mipdata = *mipsolver_.mipdata_;
  const HighsDomain& domain = mipdata.getDomain();
  tableaus_.emplace_back();
  Tableau& t = tableaus_[0];
  t.resize(num_row_, num_col_);
  std::fill(t.matrix.begin(), t.matrix.end(), 0.0);
  std::fill(t.value.begin(), t.value.end(), 0.0);
  t.box_lower.resize(num_col_);
  t.box_upper.resize(num_col_);
  row_move_ = mipdata.rowMagnitude;
  lower_move_.assign(num_col_, 0.0);
  upper_move_.assign(num_col_, 0.0);
  left_out_.resize(num_col_);
  ratio_.resize(num_row_ + num_col_);
  slope_.resize(num_row_ + num_col_);
  for (Gains& gains : gains_) {
    gains.sum.assign(num_col_, 0.0);
    gains.num.assign(num_col_, 0);
  }

  double largest_side = 1;
  for (HighsInt i = 0; i != num_row_; ++i) {
    t.basic[i] = num_col_ + i;
    t.lower[i] = std::max(lp_.row_lower_[i], -kHuge);
    t.upper[i] = std::min(lp_.row_upper_[i], kHuge);
    for (const double side : {t.lower[i], t.upper[i]}) {
      if (std::fabs(side) == kHuge) continue;
      row_move_[i] = std::max(row_move_[i], std::fabs(side));
      largest_side = std::max(largest_side, std::fabs(side));
    }
  }
  const double far = 1e3 * largest_side;
  HighsCDouble objective = 0;
  for (HighsInt j = 0; j != num_col_; ++j) {
    double lower = lp_.col_lower_[j];
    double upper = lp_.col_upper_[j];
    if (isIntegral(j)) {
      lower = std::ceil(domain.col_lower_[j] - feastol_);
      upper = std::floor(domain.col_upper_[j] + feastol_);
    } else {
      // As in the LP of the search, a continuous column has a bound of the
      // domain only if the model gives it none
      auto move = [&](double& bound, const double domain_bound) {
        if (std::fabs(bound) == kHighsInf) {
          bound = domain_bound;
          return mipdata.epsilon;
        }
        return HighsIntegers::isInteger(bound) ? 0.0
                                               : kHighsTiny * std::fabs(bound);
      };
      lower_move_[j] = move(lower, domain.col_lower_[j]);
      upper_move_[j] = move(upper, domain.col_upper_[j]);
    }
    if (lower > upper) return false;
    t.box_lower[j] = lower;
    t.box_upper[j] = upper;
    // The simplex needs a point to start from, so a missing bound gets a value.
    // No proof can use it
    left_out_[j] = lower == -kHighsInf || upper == kHighsInf;
    lacks_bound_ = lacks_bound_ || left_out_[j];
    if (lower == -kHighsInf) lower = std::min(-far, upper - far);
    if (upper == kHighsInf) upper = std::max(far, lower + far);
    const double cost = lp_.col_cost_[j];
    t.nonbasic[j] = j;
    t.cost[j] = cost;
    t.col_lower[j] = lower;
    t.col_upper[j] = upper;
    t.at_upper[j] =
        cost < 0 || (cost == 0 && std::fabs(upper) < std::fabs(lower));
    const double value = t.colValue(j);
    const double size = std::max(std::fabs(lower), std::fabs(upper));
    objective += HighsCDouble(cost) * value;
    for (HighsInt el = lp_.a_matrix_.start_[j];
         el != lp_.a_matrix_.start_[j + 1]; ++el) {
      const HighsInt row = lp_.a_matrix_.index_[el];
      const double entry = lp_.a_matrix_.value_[el];
      t.row(row)[j] = entry;
      t.value[row] += entry * value;
      row_move_[row] = std::max(row_move_[row], std::fabs(entry) * size);
    }
  }
  t.objective = double(objective);
  for (double& move : row_move_) move *= 1e-15;
  return true;
}

// Closes a node and all below it. The two sides of a branching get half of the
// share of the node each
void HighsSmallTree::closeNode(const HighsInt depth, double share) {
  // Each level is a frame of the stack
  if (depth > 300) {
    giveUp();
    return;
  }
  while (HighsInt(tableaus_.size()) < depth + 2) tableaus_.emplace_back();
  Tableau& t = tableaus_[depth];
  struct Candidate {
    HighsInt row;
    double down;
    double up;
  };
  std::vector<Candidate> candidates;
  while (!gave_up_) {
    if (solveLp(t)) {
      closed_ += share;
      return;
    }
    if (depth == 0 && objective_ == kHighsInf && needsMissingBound(t)) {
      giveUp();
      return;
    }
    tightenByCost(t);

    // What the first pivot of each side gains. A side that it closes is left
    candidates.clear();
    const double gap = cutoff_ - t.objective;
    bool closed_side = false;
    for (HighsInt i = 0; i != t.num_row && !gave_up_; ++i) {
      if (!isIntegral(t.basic[i])) continue;
      const double value = t.value[i];
      const double fraction = value - std::floor(value + kPrecision);
      if (fraction <= kPrecision) continue;
      if (overBudget(4.0 * (t.width + 4))) return;
      const Step down = dualStep(t, i, -1, fraction);
      const Step up = dualStep(t, i, 1, 1 - fraction);
      const bool no_down = down.gain >= gap && provesSideClosed(t, down);
      const bool no_up = up.gain >= gap && provesSideClosed(t, up);
      if (no_down && no_up) {
        closed_ += share;
        return;
      }
      if (no_down)
        boundIntegral(t, t.basic[i], true, std::ceil(value));
      else if (no_up)
        boundIntegral(t, t.basic[i], false, std::floor(value));
      else
        candidates.push_back({i, down.gain, up.gain});
      closed_side = closed_side || no_down || no_up;
    }
    if (closed_side) continue;
    if (candidates.empty()) {
      acceptSolution(t);
      closed_ += share;
      return;
    }

    // Branch on the column that gains most on both sides. What it gained before
    // tells more than one pivot
    const Candidate* best = nullptr;
    double best_score = -1;
    for (const Candidate& candidate : candidates) {
      const HighsInt col = t.basic[candidate.row];
      const double value = t.value[candidate.row];
      const double fraction = value - std::floor(value);
      auto guess = [&](const bool up, const double gain, const double way) {
        const HighsInt num = gains_[up].num[col];
        if (num == 0) return std::min(gap, gain);
        const double mean = way * gains_[up].sum[col] / num;
        return std::min(gap, std::max(gain, (num * mean + gain) / (num + 1)));
      };
      const double score =
          std::max(guess(false, candidate.down, fraction), 1e-6) *
          std::max(guess(true, candidate.up, 1 - fraction), 1e-6);
      if (score <= best_score) continue;
      best_score = score;
      best = &candidate;
    }
    const HighsInt col = t.basic[best->row];
    const double value = t.value[best->row];
    const double fraction = value - std::floor(value);
    const double objective = t.objective;
    // With a solution the side that closes sooner is first, and before that the
    // other one
    const bool first_up =
        objective_ != kHighsInf ? best->up > best->down : best->up < best->down;
    share /= 2;
    auto branch = [&](Tableau& side, const bool up) {
      ++num_nodes_;
      boundIntegral(side, col, up, up ? std::ceil(value) : std::floor(value));
      const bool closed = solveLp(side);
      // A ray says nothing about the gain
      if (!gave_up_ && (!closed || side.objective >= cutoff_)) {
        gains_[up].sum[col] += (std::min(side.objective, cutoff_) - objective) /
                               (up ? 1 - fraction : fraction);
        ++gains_[up].num[col];
      }
      if (closed) closed_ += share;
      return closed;
    };
    Tableau& child = tableaus_[depth + 1];
    copy(t, child);
    if (!branch(child, first_up)) closeNode(depth + 1, share);
    // This node goes on as its other side
    if (gave_up_ || branch(t, !first_up)) return;
  }
}

// The dual simplex. Returns true if the node is closed, or the tree given up
bool HighsSmallTree::solveLp(Tableau& t) {
  while (true) {
    if (t.objective >= cutoff_) return provesClosed(t, Step()) || giveUp();
    if (overBudget((2.0 * t.num_row + 4) * (t.width + 4))) return true;
    // Dual steepest edge. The rows give the norms
    HighsInt row = -1;
    double sign = 0;
    double distance = 0;
    double best_merit = 0;
    for (HighsInt i = 0; i != t.num_row; ++i) {
      const double value = t.value[i];
      if (!isMissed(value, t.lower[i], t.upper[i], std::fabs(value))) continue;
      const double* entry = t.row(i);
      double norm = 1;
      for (HighsInt j = 0; j != t.width; ++j) norm += entry[j] * entry[j];
      const bool below = value < t.lower[i];
      const double miss = below ? t.lower[i] - value : value - t.upper[i];
      const double merit = miss * miss / norm;
      if (merit <= best_merit) continue;
      best_merit = merit;
      row = i;
      sign = below ? 1 : -1;
      distance = miss;
    }
    if (row < 0) return false;
    flips_.clear();
    const Step step = dualStep(t, row, sign, distance, &flips_);
    if (step.isRay()) return provesClosed(t, step) || giveUp();
    for (const HighsInt j : flips_) flip(t, j);
    pivot(t, step, sign > 0 ? t.lower[row] : t.upper[row]);
  }
}

// The step of the dual simplex that moves a basic variable by this distance. A
// column flips to its other bound if its range can't make up for all of it, and
// the step goes on (long steps)
HighsSmallTree::Step HighsSmallTree::dualStep(const Tableau& t,
                                              const HighsInt row,
                                              const double sign,
                                              const double distance,
                                              std::vector<HighsInt>* flips) {
  Step step;
  step.row = row;
  step.sign = sign;
  const double* entry = t.row(row);
  double* ratio = ratio_.data();
  double* slope = slope_.data();
  HighsInt num_open = 0;
  for (HighsInt j = 0; j != t.num_col; ++j) {
    const double way = t.at_upper[j] ? -sign : sign;
    slope[j] = way * entry[j];
    const bool open =
        slope[j] > kSmallestPivot && t.col_upper[j] > t.col_lower[j];
    const double cost = t.at_upper[j] ? -t.cost[j] : t.cost[j];
    ratio[j] = open ? std::max(cost, 0.0) / slope[j] : kHuge;
    num_open += open;
  }
  for (double left = distance; num_open > 0; --num_open) {
    // The first column that stops the duals, and among equal ones that with
    // the largest entry
    double least = kHuge;
    HighsInt enter = -1;
    for (HighsInt j = 0; j != t.num_col; ++j) {
      const bool is_less = ratio[j] < least - 1e-12;
      const bool is_equal = enter >= 0 && ratio[j] <= least + 1e-12;
      if (!is_less && !(is_equal && slope[j] > slope[enter])) continue;
      least = std::min(least, ratio[j]);
      enter = j;
    }
    if (enter < 0) break;
    step.gain += left * (ratio[enter] - step.length);
    step.length = ratio[enter];
    left -= slope[enter] * (t.col_upper[enter] - t.col_lower[enter]);
    if (left <= 1e-12) {
      step.enter = enter;
      return step;
    }
    if (flips) flips->push_back(enter);
    ratio[enter] = kHuge;
  }
  step.length = 1;
  step.gain = kHighsInf;
  return step;
}

// The basic variable of the row leaves for its bound target
void HighsSmallTree::pivot(Tableau& t, const Step& step, const double target) {
  const HighsInt enter = step.enter;
  const HighsInt width = t.width;
  double* pivot_row = t.row(step.row);
  const double inverse = 1.0 / pivot_row[enter];
  const double move = (target - t.value[step.row]) * inverse;
  const double entering_value = t.colValue(enter) + move;
  for (HighsInt j = 0; j != width; ++j) pivot_row[j] *= -inverse;
  pivot_row[enter] = inverse;
  auto eliminate = [&](double* entry) {
    const double factor = entry[enter];
    entry[enter] = 0;
    if (std::fabs(factor) < 1e-13) return 0.0;
    for (HighsInt j = 0; j != width; ++j) entry[j] += factor * pivot_row[j];
    return factor * move;
  };
  for (HighsInt i = 0; i != t.num_row; ++i)
    if (i != step.row) t.value[i] += eliminate(t.row(i));
  t.objective += eliminate(t.cost.data());

  std::swap(t.basic[step.row], t.nonbasic[enter]);
  std::swap(t.lower[step.row], t.col_lower[enter]);
  std::swap(t.upper[step.row], t.col_upper[enter]);
  t.value[step.row] = entering_value;
  t.at_upper[enter] =
      target == t.col_upper[enter] && t.col_lower[enter] < t.col_upper[enter];
  ++num_pivots_;
}

void HighsSmallTree::flip(Tableau& t, const HighsInt col) {
  const double range = t.col_upper[col] - t.col_lower[col];
  const double move = t.at_upper[col] ? -range : range;
  for (HighsInt i = 0; i != t.num_row; ++i) t.value[i] += t.row(i)[col] * move;
  t.objective += t.cost[col] * move;
  t.at_upper[col] = !t.at_upper[col];
}

// The tableau of a child, without the columns that are fixed and the rows that
// can't bind in any solution that is good enough. The column of a row stays,
// since its reduced cost is the multiplier of that row
void HighsSmallTree::copy(const Tableau& t, Tableau& child) {
  work_ += (t.num_row + 4.0) * (t.width + 4);
  const double gap = std::max(0.0, cutoff_ - t.objective);
  std::vector<HighsInt> cols;
  std::vector<HighsInt> rows;
  double* reach = slope_.data();
  for (HighsInt j = 0; j != t.num_col; ++j) {
    const double range = t.col_upper[j] - t.col_lower[j];
    if (range > 0 || t.nonbasic[j] >= num_col_) cols.push_back(j);
    reach[j] = std::min(range, gap / std::max(std::fabs(t.cost[j]), 1e-12));
    if (t.at_upper[j]) reach[j] = -reach[j];
  }
  for (HighsInt i = 0; i != t.num_row; ++i) {
    double up = 0;
    double down = 0;
    if (t.basic[i] >= num_col_) {
      const double* entry = t.row(i);
      for (HighsInt j = 0; j != t.num_col; ++j) {
        const double move = entry[j] * reach[j];
        up += std::max(move, 0.0);
        down += std::max(-move, 0.0);
      }
      const double value = t.value[i];
      const double room = kPrecision * std::max(1.0, std::fabs(value));
      if (value + up <= t.upper[i] - room && value - down >= t.lower[i] + room)
        continue;
    }
    rows.push_back(i);
  }

  child.resize(rows.size(), cols.size());
  for (HighsInt k = 0; k != child.num_col; ++k) {
    const HighsInt j = cols[k];
    child.nonbasic[k] = t.nonbasic[j];
    child.cost[k] = t.cost[j];
    child.col_lower[k] = t.col_lower[j];
    child.col_upper[k] = t.col_upper[j];
    child.at_upper[k] = t.at_upper[j];
  }
  for (HighsInt k = 0; k != child.num_row; ++k) {
    const HighsInt i = rows[k];
    const double* from = t.row(i);
    double* to = child.row(k);
    for (HighsInt l = 0; l != child.num_col; ++l) to[l] = from[cols[l]];
    std::fill(to + child.num_col, to + child.width, 0.0);
    child.basic[k] = t.basic[i];
    child.value[k] = t.value[i];
    child.lower[k] = t.lower[i];
    child.upper[k] = t.upper[i];
  }
  child.box_lower = t.box_lower;
  child.box_upper = t.box_upper;
  child.objective = t.objective;
}

// A new lower bound (up) or upper bound of a basic integral column
void HighsSmallTree::boundIntegral(Tableau& t, const HighsInt var,
                                   const bool up, const double value) const {
  const HighsInt i =
      std::find(t.basic.begin(), t.basic.end(), var) - t.basic.begin();
  (up ? t.lower[i] : t.upper[i]) = value;
  (up ? t.box_lower[var] : t.box_upper[var]) = value;
}

// Bounds that every better solution meets, because of the reduced costs. Those
// of the tableau only tell which columns to look at
void HighsSmallTree::tightenByCost(Tableau& t) {
  if (upper_limit_ == kHighsInf) return;
  auto costsMore = [&](const HighsInt j, const double gap) {
    return isIntegral(t.nonbasic[j]) &&
           std::fabs(t.cost[j]) * (t.col_upper[j] - t.col_lower[j]) > gap;
  };
  bool any = false;
  for (HighsInt j = 0; j != t.num_col && !any; ++j)
    any = costsMore(j, upper_limit_ - t.objective);
  if (!any) return;
  const double gap =
      upper_limit_ + lp_.offset_ - prove(t, Step()).lowerBound(negligible_);
  if (!(gap > 0 && gap < kHighsInf)) return;
  for (HighsInt j = 0; j != t.num_col; ++j) {
    if (!costsMore(j, gap)) continue;
    const HighsInt col = t.nonbasic[j];
    const double cost = double(reducedCost(col, false));
    // The proof has the other bound for a cost of the other sign
    if (t.at_upper[j] ? cost >= 0 : cost <= 0) continue;
    const double most = std::floor(gap / std::fabs(cost));
    if (t.at_upper[j])
      t.col_lower[j] = t.box_lower[col] =
          std::max(t.col_lower[j], t.col_upper[j] - most);
    else
      t.col_upper[j] = t.box_upper[col] =
          std::min(t.col_upper[j], t.col_lower[j] + most);
  }
}

// Whether the optimum of the LP rests on a bound that the model doesn't have
bool HighsSmallTree::needsMissingBound(const Tableau& t) const {
  if (!lacks_bound_) return false;
  for (HighsInt j = 0; j != t.num_col; ++j) {
    const HighsInt var = t.nonbasic[j];
    if (var >= num_col_ || std::fabs(t.cost[j]) <= kPrecision) continue;
    const double bound = t.at_upper[j] ? t.box_upper[var] : t.box_lower[var];
    if (std::fabs(bound) == kHighsInf) return true;
  }
  return false;
}

// The LP solution of the node is integral. It counts if it meets the model but
// for rounding errors, and the node is closed if it has nothing better
void HighsSmallTree::acceptSolution(const Tableau& t) {
  // A column that is no longer in the tableau is fixed
  std::vector<double> point = t.box_lower;
  for (HighsInt j = 0; j != t.num_col; ++j)
    if (t.nonbasic[j] < num_col_) point[t.nonbasic[j]] = t.colValue(j);
  for (HighsInt i = 0; i != t.num_row; ++i)
    if (t.basic[i] < num_col_) point[t.basic[i]] = t.value[i];

  std::vector<double> activity(num_row_, 0.0);
  std::vector<double> size(num_row_, 0.0);
  HighsCDouble objective = 0;
  bool meets_model = true;
  for (HighsInt j = 0; j != num_col_; ++j) {
    double& value = point[j];
    if (isIntegral(j)) value = std::round(value);
    meets_model = meets_model && !isMissed(value, t.box_lower[j],
                                           t.box_upper[j], std::fabs(value));
    value = std::min(std::max(value, t.box_lower[j]), t.box_upper[j]);
    objective += HighsCDouble(lp_.col_cost_[j]) * value;
    for (HighsInt el = lp_.a_matrix_.start_[j];
         el != lp_.a_matrix_.start_[j + 1]; ++el) {
      const HighsInt row = lp_.a_matrix_.index_[el];
      const double term = lp_.a_matrix_.value_[el] * value;
      activity[row] += term;
      size[row] = std::max(size[row], std::fabs(term));
    }
  }
  for (HighsInt i = 0; i != num_row_; ++i)
    meets_model = meets_model && !isMissed(activity[i], lp_.row_lower_[i],
                                           lp_.row_upper_[i], size[i]);
  if (!meets_model) {
    giveUp();
    return;
  }
  if (double(objective) < objective_) {
    const HighsMipSolverData& mipdata = *mipsolver_.mipdata_;
    const HighsOptions& options = *mipsolver_.options_mip_;
    objective_ = double(objective);
    solution_ = std::move(point);
    // A proof has to reach a little more than the limit, so that rounding
    // errors of the bound don't matter
    const double tolerance = mipdata.getLp().objectiveTolerance(objective_);
    auto setLimit = [&](double& limit, const double abs_gap,
                        const double rel_gap) {
      limit = mipdata.computeNewUpperLimit(objective_, abs_gap, rel_gap);
      const double room = std::min(objective_ - limit, tolerance);
      limit += 0.1 * room;
      return limit + 0.4 * room;
    };
    setLimit(upper_limit_, 0, 0);
    cutoff_ = setLimit(limit_, options.mip_abs_gap, options.mip_rel_gap);
    negligible_ = mipdata.getLp().negligibleCharge(limit_);
  }
  if (!provesClosed(t, Step())) giveUp();
}

// The row multipliers after a step, or as they are if there is none
void HighsSmallTree::setMultipliers(const Tableau& t, const Step& step) {
  multipliers_.assign(num_row_, 0.0);
  const bool is_ray = step.row >= 0 && step.isRay();
  const double move = step.sign * step.length;
  const double* entry = step.row >= 0 ? t.row(step.row) : nullptr;
  for (HighsInt j = 0; j != t.num_col; ++j) {
    if (t.nonbasic[j] < num_col_) continue;
    multipliers_[t.nonbasic[j] - num_col_] =
        (is_ray ? 0.0 : t.cost[j]) - (entry ? move * entry[j] : 0.0);
  }
  if (step.row >= 0 && t.basic[step.row] >= num_col_)
    multipliers_[t.basic[step.row] - num_col_] = move;
  rest_.clear();
  dropMissingSides();
}

// A multiplier can have the sign of a side that its row doesn't have, by a
// rounding error. It doesn't count in a proof
void HighsSmallTree::dropMissingSides() {
  for (HighsInt i = 0; i != num_row_; ++i) {
    const double side =
        multipliers_[i] > 0 ? lp_.row_lower_[i] : lp_.row_upper_[i];
    if (std::fabs(side) == kHighsInf) multipliers_[i] = 0;
  }
}

// The reduced cost of a column for the multipliers of the last proof
HighsCDouble HighsSmallTree::reducedCost(const HighsInt col,
                                         const bool is_ray) const {
  HighsCDouble cost = is_ray ? 0.0 : lp_.col_cost_[col];
  for (HighsInt el = lp_.a_matrix_.start_[col];
       el != lp_.a_matrix_.start_[col + 1]; ++el) {
    const HighsInt row = lp_.a_matrix_.index_[el];
    const HighsCDouble entry = lp_.a_matrix_.value_[el];
    cost -= entry * multipliers_[row];
    if (!rest_.empty()) cost -= entry * rest_[row];
  }
  return cost;
}

HighsLpProof HighsSmallTree::prove(const Tableau& t, const Step& step) {
  setMultipliers(t, step);
  work_ += kProofWork * (lp_.a_matrix_.numNz() + num_row_ + num_col_);
  const bool is_ray = step.row >= 0 && step.isRay();
  const double* cost = is_ray ? nullptr : lp_.col_cost_.data();
  // As in the search, only a column that the model leaves without a bound needs
  // its size. A node can have bounded it since, far beyond what the rows allow
  // for. One that is no longer in the tableau is fixed
  std::vector<double> size(num_col_, 0.0);
  if (lacks_bound_) {
    for (HighsInt j = 0; j != t.num_col; ++j)
      if (t.nonbasic[j] < num_col_) size[t.nonbasic[j]] = t.colValue(j);
    for (HighsInt i = 0; i != t.num_row; ++i)
      if (t.basic[i] < num_col_) size[t.basic[i]] = t.value[i];
    for (HighsInt j = 0; j != num_col_; ++j)
      size[j] = left_out_[j]
                    ? proofSize(t.box_lower[j], t.box_upper[j], size[j])
                    : 0.0;
  }
  const HighsLpProofColumns columns{t.box_lower.data(), t.box_upper.data(),
                                    lower_move_.data(), upper_move_.data(),
                                    size.data()};
  const HighsLpProof proof =
      proveLp<double>(lp_, multipliers_, cost, row_move_.data(), columns);
  if (proof.bound > -kHighsInf || !lacks_bound_) return proof;
  refineMultipliers(t, step);
  return proveLp<HighsCDouble>(lp_, multipliers_, cost, row_move_.data(),
                               columns, rest_);
}

// Nothing is proven if a column that lacks a bound has a reduced cost of the
// wrong sign, however small. That of a basic column is zero but for the
// rounding errors of the multipliers. The tableau tells which multipliers make
// up for these errors, and rest_ gets those
void HighsSmallTree::refineMultipliers(const Tableau& t, const Step& step) {
  // Multipliers that are zero but for rounding go. A column that has only such
  // rows would need a correction that is exact on their scale
  double largest = 0;
  for (const double multiplier : multipliers_)
    largest = std::max(largest, std::fabs(multiplier));
  for (double& multiplier : multipliers_)
    if (std::fabs(multiplier) < 1e-13 * largest) multiplier = 0;

  const bool is_ray = step.row >= 0 && step.isRay();
  std::vector<double> correction(num_row_, 0.0);
  auto correct = [&](const double miss, const double* entry) {
    for (HighsInt j = 0; j != t.num_col; ++j)
      if (t.nonbasic[j] >= num_col_)
        correction[t.nonbasic[j] - num_col_] += miss * entry[j];
  };
  for (HighsInt i = 0; i != t.num_row; ++i) {
    if (t.basic[i] >= num_col_) continue;
    HighsCDouble miss = reducedCost(t.basic[i], is_ray);
    if (i == step.row) miss -= HighsCDouble(step.sign) * step.length;
    correct(double(miss), t.row(i));
  }
  rest_ = correction;
  // The column that enters is basic after the step
  if (step.enter >= 0 && t.nonbasic[step.enter] < num_col_) {
    const double* entry = t.row(step.row);
    const HighsCDouble miss = reducedCost(t.nonbasic[step.enter], is_ray);
    correct(-double(miss) / entry[step.enter], entry);
    rest_ = correction;
  }
  // A row can need a correction that had no multiplier. A proof takes a rest
  // only beside one
  for (HighsInt i = 0; i != num_row_; ++i) {
    if (std::fabs(rest_[i]) < 1e-24 * largest) rest_[i] = 0;
    if (multipliers_[i] == 0) std::swap(multipliers_[i], rest_[i]);
  }
  dropMissingSides();
}

bool HighsSmallTree::provesClosed(const Tableau& t, const Step& step) {
  const HighsLpProof proof = prove(t, step);
  if (step.row >= 0 && step.isRay()) return provesInfeasible(proof, feastol_);
  const double bound = proof.lowerBound(negligible_) - lp_.offset_;
  if (!(bound > limit_)) return false;
  least_bound_ = std::min(least_bound_, bound);
  return true;
}

// The same for the side of a branching that this step belongs to
bool HighsSmallTree::provesSideClosed(Tableau& t, const Step& step) {
  const HighsInt col = t.basic[step.row];
  const double value = t.value[step.row];
  double& bound = step.sign > 0 ? t.box_lower[col] : t.box_upper[col];
  const double before = bound;
  bound = step.sign > 0 ? std::ceil(value) : std::floor(value);
  const bool closed = provesClosed(t, step);
  bound = before;
  return closed;
}
