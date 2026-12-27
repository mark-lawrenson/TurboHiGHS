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
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "lp_data/HighsLp.h"
#include "mip/HighsBox.h"
#include "parallel/HighsParallel.h"
#include "util/HighsRandom.h"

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
// an LP until only continuous columns are left. Once there is a solution they
// look for a better one: by dives, or by repair chains with the option
// mip_heuristic_run_repair_chains, whichever gains more on this model. The
// search goes on beside the first LP of the root node.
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
  // The jump and each lane have a copy of the model. On a larger one that can
  // take the memory that the solve needs, and a copy takes long to end
  static constexpr HighsInt kMaxNonzeros = 10000000;

  // Starts the search. The solver must outlive it, and its original model must
  // not change
  explicit HighsEarlySearch(const HighsMipSolver& mipsolver);
  ~HighsEarlySearch() { stop(); }

  // Asks the search to end, without waiting for it
  void requestStop() { stop_.store(true, std::memory_order_relaxed); }
  // Ends the search and waits for it. For the thread that started it, when it
  // has no younger task
  void stop();
  // Does work() on the main thread, and goes on with the search on others, of
  // which num_free have to be free: until there is a solution, and for at most
  // a second to improve it. For a search that has been stopped
  void beside(HighsInt num_free, const std::function<void()>& work);

  // Whether there is something better than what was taken last
  bool hasNews() const { return news_.load(std::memory_order_relaxed); }
  HighsEarlySolution take();

 private:
  class Chains;
  class Diver;

  // What a lane can do for a better solution. Which of them pays depends on the
  // model, so the lanes keep a record of it
  enum Kind { kDives, kChains, kNumKinds };
  struct Payoff {
    double gain = 0;  // relative to the cost
    double seconds = 0;
  };
  Kind nextKind(HighsInt lane, HighsRandom& random);
  void count(Kind kind, double gain,
             std::chrono::steady_clock::duration duration);

  void run();
  HighsInt numLanes() const;
  void runLane(HighsInt lane, HighsInt num_lanes, bool at_root);
  void makeModel();
  void trivialPoints();
  // Feasibility Jump from the given point, for a solution that costs at most
  // limit. The efforts are for each nonzero. Returns whether it finds one, and
  // leaves the last one in x
  bool feasibilityJump(std::vector<double>& x, double limit, size_t max_effort,
                       size_t max_effort_without_gain, HighsUInt seed,
                       double* gain = nullptr);
  // Keeps the point if it is feasible and better than the best one, and its
  // objective if that is the best without the tolerance. Returns whether it is
  // feasible, and adds to gain what it improves the best one by
  bool offer(const std::vector<double>& x, int source, double* gain = nullptr);
  // The best solution so far, if there is one
  std::vector<double> bestPoint();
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
  Payoff payoffs_[kNumKinds];                 // of late, under best_mutex_
  // Only while the search runs: a group waits for all tasks that are younger
  // than itself, and the root node has some of its own
  std::unique_ptr<highs::parallel::TaskGroup> tasks_;
};

#endif
