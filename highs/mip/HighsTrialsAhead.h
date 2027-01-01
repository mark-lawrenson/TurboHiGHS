/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsTrialsAhead.h
 * @brief Threads without a worker solve strong branching LPs ahead of the
 * search
 *
 * A trial of strong branching starts from the snapshot of its node's basis
 * alone (HighsNodeLp::restore). So its result follows, bit for bit, from that
 * start, the bounds of the columns, the cutoff and the iteration limit, and any
 * thread can solve it at any time. While the search solves one trial, threads
 * that have no worker solve those that it is likely to ask for next. When it
 * comes to one of these, it takes the result if all of the above is what it
 * would have solved the LP with, and certifies and counts it as its own.
 * Otherwise it solves the LP itself. So the search takes the same path whatever
 * the number of threads and their timing, and whatever goes wrong here.
 *
 * What other threads read of the search, and when:
 * - The LP in its kernel, which stays as it is for as long as a call of strong
 *   branching lasts.
 * - Its domain, only while it is in the kernel for a trial.
 * - Its pools, the clique table and the cutoff, until it is about to write to
 *   one of them (poolsChange). That ends the work ahead for that call, since
 *   the domains that the others have copied don't know of the change.
 */
#ifndef HIGHS_TRIALS_AHEAD_H_
#define HIGHS_TRIALS_AHEAD_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include "lp_data/HighsLp.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsNodeLp.h"
#include "mip/HighsWorkClock.h"
#include "parallel/HighsParallel.h"

// The threads of a parallel round that have no worker, or none that still
// works, and what each of them keeps from one trial to the next
class HighsTrialHelpers {
 public:
  struct Helper {
    int64_t call = 0;  // of strong branching that it is ready for
    nodelp::HighsNodeLp kernel;
    HighsDomain domain;  // of the node
    // Its LPs end at the time limit, as those of the search do, which may be
    // waiting for one of them
    explicit Helper(HighsMipSolver& mipsolver) : domain(mipsolver) {
      kernel.outOfTime = [&mipsolver]() {
        return mipsolver.timer_.read() > mipsolver.options_mip_->time_limit;
      };
    }
  };

  HighsTrialHelpers(int num_threads, bool enabled)
      : helpers_(num_threads), enabled_(enabled) {
#ifndef NDEBUG
    freed_.assign(num_threads, 0);
#endif
  }

  // On the main thread, before a round in which this many threads have no
  // worker, and after it
  void beginRound(int num) {
    any_all_round_ = num > 0;
    free_.store(enabled_ ? num : 0);
  }
  void endRound() { beginRound(0); }
  // A worker has finished, or a task that took a thread
  void release(int num) {
    if (enabled_) free_.fetch_add(num, std::memory_order_relaxed);
  }
  bool take() {
    if (!any()) return false;
    if (free_.fetch_sub(1, std::memory_order_relaxed) > 0) return true;
    release(1);
    return false;
  }
  bool any() const { return free_.load(std::memory_order_relaxed) > 0; }
  bool anyAllRound() const { return any_all_round_; }

  std::unique_ptr<Helper>& ofThisThread() {
    return helpers_[highs::parallel::thread_num()];
  }
  // This thread starts a worker, and solves no trials until that has finished
  void freeOfThisThread() {
    std::unique_ptr<Helper>& helper = ofThisThread();
#ifndef NDEBUG
    if (helper) freed_[highs::parallel::thread_num()] = 1;
#endif
    helper.reset();
  }
#ifndef NDEBUG
  // For a unit test: how often a thread has helped again after it had freed
  // what it kept
  static std::atomic<int>& rebuilds() {
    static std::atomic<int> num{0};
    return num;
  }
  void built() { rebuilds() += freed_[highs::parallel::thread_num()]; }
#endif

 private:
  std::atomic<int> free_{0};
  bool any_all_round_ = false;
  std::vector<std::unique_ptr<Helper>> helpers_;
#ifndef NDEBUG
  std::vector<int> freed_;  // each thread has its own
#endif
  const bool enabled_;
};

// The trials ahead of one search
class HighsTrialsAhead {
  struct Wait {
    int num = 0;
    void operator()() {
      if (++num < 1000)
        HighsSpinMutex::yieldProcessor();
      else
        std::this_thread::yield();
    }
  };

  // Lets other threads read something of the search while it is open, which
  // only the search opens and closes. It is closed at first
  class Gate {
   public:
    void open() {
      is_open_ = true;
      num_.store(0, std::memory_order_release);
    }
    // Waits for those that are inside
    void close() {
      if (!is_open_) return;
      is_open_ = false;
      Wait wait;
      for (int none = 0; !num_.compare_exchange_weak(none, kClosed,
                                                     std::memory_order_acquire);
           none = 0)
        wait();
    }
    bool enter() {
      int num = num_.load(std::memory_order_relaxed);
      while (num >= 0)
        if (num_.compare_exchange_weak(num, num + 1, std::memory_order_acquire))
          return true;
      return false;
    }
    void leave() { num_.fetch_sub(1, std::memory_order_release); }

   private:
    static constexpr int kClosed = -1000000;
    std::atomic<int> num_{kClosed};
    bool is_open_ = false;
  };

 public:
  struct Trial {
    HighsDomainChange branch;
    bool orbital_fixing;  // the orbits of the node hold in this child
    enum State { kFree, kAsked, kBegun, kSolving, kDone, kFailed };
    std::atomic<int> state{kFree};
    // The bounds of the columns, known from kSolving on
    std::vector<double> lower, upper;
    // The result, once kDone: what HighsNodeLp has after a solve
    int status = 0;
    int64_t iterations = 0, work = 0;
    std::vector<double> value, dual, ray;
    double ray_unit = 1;
    std::vector<uint8_t> basis;
  };

  // Changes a domain as the search does for a branch, and propagates
  using Branch = std::function<void(HighsDomain&, const Trial&)>;

  HighsTrialsAhead(HighsMipSolver& mipsolver, HighsTrialHelpers& helpers)
      : mipsolver_(mipsolver), helpers_(helpers) {}

  // One call of strong branching. Its end, however it comes, waits for the
  // threads that still work for it, which stop at their next pivot
  class Call {
   public:
    Call(HighsTrialsAhead* ahead, HighsLpRelaxation& lp,
         const HighsDomain& domain, Branch branch)
        : ahead_(ahead), lp_(lp) {
      if (!ahead_) return;
      ahead_->begin(domain, std::move(branch));
      lp_.setTrialsAhead(ahead_);
    }
    ~Call() {
      if (!ahead_) return;
      lp_.setTrialsAhead(nullptr);
      ahead_->stop();
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;

   private:
    HighsTrialsAhead* const ahead_;
    HighsLpRelaxation& lp_;
  };

  // For the search: is a thread free for a trial, and are the LPs worth it?
  bool hasRoom() const {
    return helpers_.any() && usable_ &&
           (seconds_ < 0 || seconds_ > kLeastSeconds);
  }
  // The search is likely to ask for this trial. False if no thread is free
  bool ask(const HighsDomainChange& branch, bool orbital_fixing) {
    if (find(branch)) return true;
    if (!helpers_.take()) return false;
    Trial* trial = nullptr;
    for (const std::unique_ptr<Trial>& t : trials_)
      if (t->state.load(std::memory_order_acquire) == Trial::kFree)
        trial = t.get();
    if (!trial) {
      trials_.emplace_back(new Trial());
      trial = trials_.back().get();
    }
    trial->branch = branch;
    trial->orbital_fixing = orbital_fixing;
    trial->state.store(Trial::kAsked, std::memory_order_release);
    ++num_tasks_;
    highs::parallel::spawn(deque_, [this, trial]() { run(*trial); });
    return true;
  }
  // The next LP of the search is this trial
  void setNext(const HighsDomainChange& branch) { next_ = find(branch); }

  // The search is about to write to its pools, the clique table or the cutoff.
  // Waits for those that read them
  void poolsChange() {
    giveUp();
    pools_.close();
  }

  // For the kernel of the search, which has just restored the start of all
  // trials of this call. Other threads can begin from now on
  void freeze(nodelp::HighsNodeLp& kernel, int limit) {
    if (num_tasks_ == 0 || !usable_) return;
    if (frozen_.load(std::memory_order_relaxed)) {
      // Loaded again after a failure: the start is another one from here on
      if (start_.snap.serial != kernel.snaps.back()->serial) giveUp();
      return;
    }
    try {
      kernel.freeze(start_);
    } catch (const std::bad_alloc&) {
      return giveUp();
    }
    kernel_ = &kernel;
    cutoff_ = kernel.cutoff;
    row_room_ = kernel.rowRoom;
    limit_ = limit;
    pools_.open();
    frozen_.store(true, std::memory_order_release);
  }
  // The kernel is about to load its LP again
  void lpChanges() {
    if (frozen_.load(std::memory_order_relaxed)) stop();
  }

  // While this lives, neither the domain nor this LP, whose bounds are those of
  // the domain, changes
  class Opening {
   public:
    Opening(HighsTrialsAhead* ahead, const HighsLp& lp) : ahead_(ahead) {
      if (ahead_ && ahead_->frozen_.load(std::memory_order_relaxed) &&
          ahead_->node_state_.load(std::memory_order_relaxed) != kReady) {
        ahead_->lp_ = &lp;
        ahead_->trial_.open();
      } else {
        ahead_ = nullptr;
      }
    }
    ~Opening() {
      if (ahead_) ahead_->trial_.close();
    }
    Opening(const Opening&) = delete;
    Opening& operator=(const Opening&) = delete;

   private:
    HighsTrialsAhead* ahead_;
  };

  // The result for the next LP if another thread has it or is about to, else
  // nullptr. The caller would start from the snapshot with this serial
  Trial* take(int64_t serial, const HighsLp& lp, double cutoff, int limit) {
    Trial* t = next_;
    next_ = nullptr;
    if (!t) return nullptr;
    int state = Trial::kAsked;
    if (t->state.compare_exchange_strong(state, Trial::kFree)) return nullptr;
    // A new incumbent moves the cutoff for the rest of the call
    if (serial != start_.snap.serial || cutoff != cutoff_ || limit != limit_)
      giveUp();
    if (!usable_) return nullptr;
    const auto sameBounds = [&]() {
      const size_t size = lp.num_col_ * sizeof(double);
      return !std::memcmp(t->lower.data(), lp.col_lower_.data(), size) &&
             !std::memcmp(t->upper.data(), lp.col_upper_.data(), size);
    };
    if (state == Trial::kBegun) state = waitWhile(*t, Trial::kBegun);
    if (state == Trial::kSolving && sameBounds())
      state = waitWhile(*t, Trial::kSolving);
    return state == Trial::kDone && sameBounds() ? t : nullptr;
  }
  // The search has no use for a trial any more
  static void give(Trial& trial) { trial.state.store(Trial::kFree); }

  // The search has the result of a trial, which was counted with this work,
  // whoever has solved it. If a thread had no worker for all of the round, it
  // could have been another thread, but for the first trial of a call
  void counted(int64_t work) {
    if (num_trials_++ > 0 && helpers_.anyAllRound())
      HighsWorkClock::share(work - work / 4);
  }

  // How long the search has solved an LP of its own
  void timed(double seconds) {
    seconds_ = seconds_ < 0 ? seconds : 0.9 * seconds_ + 0.1 * seconds;
  }

 private:
  // Shorter LPs are solved before another thread has a copy of their start
  static constexpr double kLeastSeconds = 2e-4;

  // Nothing that other threads still solve in this call is of use
  void giveUp() {
    usable_ = false;
    over_.store(true, std::memory_order_relaxed);
  }

  // Ends the work ahead for this call, and waits until no other thread reads
  // anything of the search any more
  void stop() {
    giveUp();
    pools_.close();
    if (num_tasks_ == 0) return;
    deque_->cancelAndDrain(head_);
    helpers_.release(num_tasks_ - num_ended_.load());
    num_tasks_ = 0;
    num_ended_.store(0);
    for (const std::unique_ptr<Trial>& t : trials_)
      t->state.store(Trial::kFree);
    next_ = nullptr;
  }

  static int waitWhile(const Trial& trial, int busy) {
    Wait wait;
    int state;
    while ((state = trial.state.load(std::memory_order_acquire)) == busy)
      wait();
    return state;
  }

  bool over() const { return over_.load(std::memory_order_relaxed); }

  // On another thread: is inside a gate for as long as it lives, unless the
  // call is over before the gate opens
  class Inside {
   public:
    Inside(Gate& gate, const HighsTrialsAhead& ahead) : gate_(gate) {
      for (Wait wait; !ahead.over(); wait())
        if (gate_.enter()) {
          in_ = true;
          return;
        }
    }
    ~Inside() {
      if (in_) gate_.leave();
    }
    Inside(const Inside&) = delete;
    Inside& operator=(const Inside&) = delete;
    explicit operator bool() const { return in_; }

   private:
    Gate& gate_;
    bool in_ = false;
  };

  static int64_t nextCall() {
    static std::atomic<int64_t> last{0};
    return ++last;
  }

  void begin(const HighsDomain& domain, Branch branch) {
    domain_ = &domain;
    branch_ = std::move(branch);
    call_ = nextCall();
    deque_ = HighsTaskExecutor::getThisWorkerDeque();
    head_ = deque_->getCurrentHead();
    num_trials_ = 0;
    over_.store(false);
    frozen_.store(false);
    node_state_.store(kMissing);
    usable_ = true;
  }

  Trial* find(const HighsDomainChange& branch) const {
    for (const std::unique_ptr<Trial>& t : trials_)
      if (t->state.load(std::memory_order_relaxed) != Trial::kFree &&
          t->branch == branch)
        return t.get();
    return nullptr;
  }

  // On another thread
  void run(Trial& trial) {
    // A full deque runs a task in place, where nothing else goes on
    if (HighsTaskExecutor::getThisWorkerDeque() != deque_) {
      const HighsWorkClock::Scope apart;
      std::unique_ptr<HighsTrialHelpers::Helper>& helper =
          helpers_.ofThisThread();
      try {
        solve(trial, helper);
      } catch (...) {
        // Out of memory: the search solves the LP
        helper.reset();
        int state = trial.state.load(std::memory_order_relaxed);
        if (state == Trial::kBegun || state == Trial::kSolving)
          trial.state.store(Trial::kFailed, std::memory_order_release);
      }
    }
    num_ended_.fetch_add(1);
    helpers_.release(1);
  }

  // The first helper copies the domain of the node, or the next one if that has
  // no memory for it. False if the call ends first
  bool nodeCopied() {
    for (Wait wait; !over(); wait()) {
      int state = node_state_.load(std::memory_order_acquire);
      if (state == kReady) return true;
      if (state == kMissing &&
          node_state_.compare_exchange_strong(state, kCopying))
        copyNode();
    }
    return false;
  }
  void copyNode() {
    try {
      {
        // The search is in the kernel, and its domain stands as in a trial
        const Inside inside(trial_, *this);
        if (!inside) return;
        if (!node_) node_.reset(new HighsDomain(mipsolver_));
        node_->copyApart(*domain_);
        node_lower_ = lp_->col_lower_;
        node_upper_ = lp_->col_upper_;
      }
      // One step back is the node
      const Inside inside(pools_, *this);
      if (!inside) return;
      node_->backtrack();
      flush(*node_, node_lower_, node_upper_);
      node_state_.store(kReady, std::memory_order_release);
    } catch (...) {
      node_.reset();
      node_state_.store(kMissing);
      throw;
    }
  }

  void solve(Trial& trial, std::unique_ptr<HighsTrialHelpers::Helper>& helper) {
    for (Wait wait; !frozen_.load(std::memory_order_acquire); wait())
      if (over()) return;
    if (!helper) {
      helper.reset(new HighsTrialHelpers::Helper(mipsolver_));
#ifndef NDEBUG
      helpers_.built();
#endif
    }
    nodelp::HighsNodeLp& kernel = helper->kernel;
    HighsDomain& domain = helper->domain;
    if (helper->call != call_) {
      helper->call = 0;
      if (!nodeCopied()) return;
      domain.copyApart(*node_);
      if (over()) return;
      if (kernel.loaded != kernel_->loaded) kernel.copyLp(*kernel_);
      if (over()) return;
      kernel.adopt(start_);
      kernel.cutoff = cutoff_;
      kernel.rowRoom = row_room_;
      kernel.stop = &over_;
      helper->call = call_;
    }
    bool infeasible;
    {
      // Changes of bounds, also back, read the pools
      const Inside inside(pools_, *this);
      if (!inside) return;
      // The search may have solved it by now
      int state = Trial::kAsked;
      if (!trial.state.compare_exchange_strong(state, Trial::kBegun)) return;
      branch_(domain, trial);
      infeasible = domain.infeasible();
      if (!infeasible) {
        trial.lower = node_lower_;
        trial.upper = node_upper_;
        flush(domain, trial.lower, trial.upper);
      }
      domain.backtrack();
      domain.clearChangedCols();
    }
    if (infeasible) {
      trial.state.store(Trial::kFailed, std::memory_order_release);
      return;
    }
    trial.state.store(Trial::kSolving, std::memory_order_release);

    const int64_t work = HighsWorkClock::read();
    const int64_t iterations = kernel.its;
    bool ok = kernel.restore(0, true);
    if (ok) {
      kernel.setBounds(trial.lower.data(), trial.upper.data());
      trial.status = kernel.solve(limit_);
      ok = trial.status == nodelp::kOpt || trial.status == nodelp::kInfeas ||
           trial.status == nodelp::kCut;
      // Nothing of the kernel is reused after a failure
      if (trial.status == nodelp::kFail) kernel.loaded = helper->call = 0;
    }
    if (ok) {
      trial.work = HighsWorkClock::read() - work;
      trial.iterations = kernel.its - iterations;
      trial.value.resize(kernel.N);
      trial.dual.resize(kernel.N);
      trial.value.swap(kernel.ox);
      trial.dual.swap(kernel.od);
      trial.ray.swap(kernel.ray);
      trial.ray_unit = kernel.rayUnit;
      trial.basis.resize(kernel.N);
      kernel.status(trial.basis.data());
    }
    trial.state.store(ok ? Trial::kDone : Trial::kFailed,
                      std::memory_order_release);
  }

  // As HighsLpRelaxation::flushDomain
  void flush(HighsDomain& domain, std::vector<double>& lower,
             std::vector<double>& upper) const {
    for (const HighsInt col : domain.getChangedCols()) {
      if (!mipsolver_.isColIntegral(col)) continue;
      lower[col] = domain.col_lower_[col];
      upper[col] = domain.col_upper_[col];
    }
    domain.clearChangedCols();
  }

  HighsMipSolver& mipsolver_;
  HighsTrialHelpers& helpers_;
  // Of the search alone
  std::vector<std::unique_ptr<Trial>> trials_;
  Trial* next_ = nullptr;
  HighsSplitDeque* deque_ = nullptr;
  int head_ = 0;
  int num_tasks_ = 0;    // spawned in this call
  int num_trials_ = 0;   // that the search has the results of
  bool usable_ = false;  // no reason has come up to stop
  double seconds_ = -1;  // of an LP of its own, on average
  // Of the call, set before any other thread reads them
  int64_t call_ = 0;
  const HighsDomain* domain_ = nullptr;
  Branch branch_;
  // Set before frozen_
  nodelp::HighsNodeLp::Start start_;
  const nodelp::HighsNodeLp* kernel_ = nullptr;
  double cutoff_ = 0;
  double row_room_ = 0;
  int limit_ = 0;
  std::atomic<bool> frozen_{false};
  std::atomic<bool> over_{false};
  std::atomic<int> num_ended_{0};  // of the tasks
  Gate pools_, trial_;
  const HighsLp* lp_ = nullptr;  // set before trial_ opens
  // The domain of the node and the bounds in its LP, which stay as they are
  // once the first helper has copied them
  enum { kMissing, kCopying, kReady };
  std::atomic<int> node_state_{kMissing};
  std::unique_ptr<HighsDomain> node_;
  std::vector<double> node_lower_, node_upper_;
};

#endif
