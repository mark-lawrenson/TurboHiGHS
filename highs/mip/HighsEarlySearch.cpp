/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsEarlySearch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>

#include "Highs.h"
#include "lp_data/HighsLpUtils.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsWorkClock.h"
#include "mip/feasibilityjump.hh"
#include "util/HighsRandom.h"

// A lane of dives. Each dive fixes the integer columns one by one, in one of
// several orders and at one of several values, and propagates. If both values
// of a column fail it stays free. An LP finds the best continuous columns, and
// a short Feasibility Jump tries to repair a dive that failed. Once there is a
// solution, dives have to beat it by a part of the way to the bound that
// propagation gives. That part gets smaller when dives fail.
class HighsEarlySearch::Diver {
 public:
  Diver(HighsEarlySearch& search, HighsInt lane, HighsInt num_lanes)
      : search_(search),
        model_(*search.model_),
        lp_(model_.lp),
        lane_(lane),
        num_lanes_(num_lanes),
        began_(std::chrono::steady_clock::now()),
        box_(model_) {
    const HighsUInt seed = search.mipsolver_.options_mip_->random_seed;
    random_.initialise(1000 * seed + lane);
    box_.setStop(&search.stop_);
  }

  void run() {
    if (!box_.reset(lp_.col_lower_, lp_.col_upper_, kHighsInf)) return;
    collect();
    double part = 0.2;
    double last_cost = kHighsInf;
    for (HighsInt round = 0; !timeUp(); ++round) {
      const double cost = search_.best_cost_.load(std::memory_order_relaxed);
      box_.clear();
      limit_ = kHighsInf;
      if (cost != kHighsInf) {
        if (last_cost != kHighsInf && cost >= last_cost) part /= 2;
        last_cost = cost;
        const double size = std::max(1.0, std::fabs(cost));
        const double way =
            least_cost_ != -kHighsInf ? cost - least_cost_ : size;
        if (way <= 1e-9 * size) return;
        // Propagation alone can show that a limit is too low
        for (;; part /= 2) {
          if (part < 0.002 || timeUp()) return;
          limit_ = cost - part * way;
          box_.setObjLimit(limit_);
          if (box_.settle()) break;
          box_.clear();
        }
      }
      dive(round);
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

  bool timeUp() const {
    return search_.stopped() ||
           std::chrono::steady_clock::now() - began_ > std::chrono::seconds(3);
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
    if (!search_.feasibilityJump(x, limit_, 64, 16, random_.integer()) ||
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
      return search_.offer(box_.lower(), kSolutionSourceHeuristic);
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
    return search_.offer(x, kSolutionSourceHeuristic);
  }

  HighsEarlySearch& search_;
  const HighsBoxModel& model_;
  const HighsLp& lp_;
  const HighsInt lane_;
  const HighsInt num_lanes_;
  const std::chrono::steady_clock::time_point began_;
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
};

HighsEarlySearch::HighsEarlySearch(const HighsMipSolver& mipsolver)
    : mipsolver_(mipsolver), original_(*mipsolver.orig_model_) {
  tasks_.spawn([this]() { run(); });
}

void HighsEarlySearch::stop() {
  requestStop();
  tasks_.taskWait();
}

HighsEarlySolution HighsEarlySearch::take() {
  std::lock_guard<std::mutex> lock(best_mutex_);
  news_.store(false, std::memory_order_relaxed);
  return best_;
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
    // More lanes than half of the threads find little more, and slow presolve
    // down where two threads share a core. A lane has a copy of the model for
    // its jumps, so a large model gets fewer of them
    const HighsInt num_nz = std::max(HighsInt{1}, original_.a_matrix_.numNz());
    const HighsInt num_lanes = std::max(
        HighsInt{1}, std::min(HighsInt{highs::parallel::num_threads()} / 2,
                              HighsInt{20000000} / num_nz));
    highs::parallel::TaskGroup divers;
    for (HighsInt lane = 0; lane != num_lanes; ++lane)
      divers.spawn([this, lane, num_lanes]() {
        if (stopped()) return;
        HighsWorkClock::Scope apart;
        try {
          Diver(*this, lane, num_lanes).run();
        } catch (const std::exception&) {
        }
      });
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

bool HighsEarlySearch::offer(const std::vector<double>& x, const int source) {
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
  if (cost >= best_cost_.load(std::memory_order_relaxed)) return true;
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
                                       const HighsUInt seed) {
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
      if (offer(point, kSolutionSourceFeasibilityJump)) {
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
