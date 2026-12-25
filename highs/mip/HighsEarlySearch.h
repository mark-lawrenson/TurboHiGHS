/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_EARLY_SEARCH_H_
#define HIGHS_EARLY_SEARCH_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "lp_data/HighsLp.h"
#include "mip/HighsBox.h"
#include "parallel/HighsParallel.h"

class HighsMipSolver;

// A solution of the model as the user gave it
struct HighsEarlySolution {
  std::vector<double> x;
  double objective = kHighsInf;  // in the sense of the model
  double bound_violation = 0;
  double integrality_violation = 0;
  double row_violation = 0;
  int source = -1;
  // Of the best solution that needs no tolerance: only that one can show that a
  // result is wrong. One that misses a row by the tolerance can be much better
  // than an optimal solution that does not
  double strict_objective = kHighsInf;

  bool exists() const { return objective != kHighsInf; }
};

// Looks for solutions of the model as the user gave it, on the threads that
// wait while the main thread presolves it. One runs Feasibility Jump, others
// dive: they fix the integer columns one by one and propagate, without
// an LP until only continuous columns are left.
//
// The MIP search never sees what is found here, as it comes at another moment
// in each run: a bound or a node that depended on it could not be repeated.
// The main thread reports the solutions to the user, and returns the best one
// if a limit stops the search before it has a better one. If one shows that the
// result is wrong, solveMip solves the MIP again.
class HighsEarlySearch {
 public:
  // On a smaller model presolve ends before a search beside it can help, and
  // starting and stopping the search takes time from the main thread
  static constexpr HighsInt kMinNonzeros = 5000;

  // Starts the search. The solver must outlive it, and its original model must
  // not change
  explicit HighsEarlySearch(const HighsMipSolver& mipsolver);
  ~HighsEarlySearch() { stop(); }

  // Asks the search to end, without waiting for it
  void requestStop() { stop_.store(true, std::memory_order_relaxed); }
  // Ends the search and waits for it. For the thread that started it, when it
  // has no younger task
  void stop();

  // Whether there is something better than what was taken last
  bool hasNews() const { return news_.load(std::memory_order_relaxed); }
  HighsEarlySolution take();

 private:
  class Diver;

  void run();
  void makeModel();
  void trivialPoints();
  // Feasibility Jump from the given point, for a solution that costs at most
  // limit. The efforts are for each nonzero. Returns whether it finds one, and
  // leaves the last one in x
  bool feasibilityJump(std::vector<double>& x, double limit, size_t max_effort,
                       size_t max_effort_without_gain, HighsUInt seed);
  // Keeps the point if it is feasible and better than the best one, and its
  // objective if that is the best without the tolerance. Returns whether it is
  // feasible
  bool offer(const std::vector<double>& x, int source);
  // Whether the point keeps to the model without any tolerance
  bool isStrict(const std::vector<double>& x,
                const std::vector<double>& row_value) const;
  bool stopped() const { return stop_.load(std::memory_order_relaxed); }

  const HighsMipSolver& mipsolver_;
  const HighsLp& original_;
  // The original model as a minimisation without offset, with the bounds of
  // integer columns rounded
  std::unique_ptr<const HighsBoxModel> model_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> news_{false};
  std::mutex best_mutex_;
  HighsEarlySolution best_;
  std::atomic<double> best_cost_{kHighsInf};  // of best_, in model_
  double strict_cost_ = kHighsInf;            // of its strict objective
  highs::parallel::TaskGroup tasks_;
};

#endif
