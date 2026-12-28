/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsRowTeam.h
 * @brief Threads without work look for cuts in rows ahead of a separator
 *
 * A separator goes through many aggregated rows, and most of them give no cut.
 * The team works out a window of the next rows at once. Meanwhile the cut pool
 * and the bounds stay as they are, and each thread has its own copies of all
 * that the work writes to, so the cuts found are kept aside. When the window is
 * done, the thread of the separator goes through its rows in their order and
 * adds the cuts. A row counts only if it was worked out from what the separator
 * itself would have had there:
 * - Most cuts change nothing that another row reads. After one that does, the
 *   rest of the window is worked out again.
 * - The search for a cover draws one random number, which matters only if two
 *   columns tie. How many numbers a row draws doesn't depend on them, so a row
 *   with a tie is worked out again once it is known which number it gets.
 * So the separator adds the same cuts whatever the number of threads and their
 * timing.
 */
#ifndef MIP_HIGHS_ROW_TEAM_H_
#define MIP_HIGHS_ROW_TEAM_H_

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include "mip/HighsCutGeneration.h"
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpAggregator.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsTransformedLp.h"
#include "mip/HighsWorkClock.h"
#include "parallel/HighsParallel.h"

class HighsRowTeam {
 public:
  // What a thread works on rows with
  struct Work {
    HighsLpAggregator& aggregator;
    HighsTransformedLp& transLp;
    HighsCutGeneration& cutGen;
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    double rhs;
    std::vector<double> buffer;  // for makeRow() to use
    Work(HighsLpAggregator& aggregator, HighsTransformedLp& transLp,
         HighsCutGeneration& cutGen)
        : aggregator(aggregator), transLp(transLp), cutGen(cutGen), rhs(0) {}
  };

  // Makes a row, or its negation once the row itself has been tried. Returns
  // false if there is nothing to try
  using MakeRow = std::function<bool(HighsInt, bool negation, Work&)>;

  // The seconds that a call of a separator takes for each unit of its work,
  // such as a row, from the calls so far
  class Pace {
   public:
    double expect(size_t work) const { return pace_ * work; }
    void add(size_t work, double seconds) {
      if (work == 0) return;
      const double pace = seconds / work;
      pace_ = known_ ? 0.9 * pace_ + 0.1 * pace : pace;
      known_ = true;
    }

   private:
    bool known_ = false;
    double pace_ = 1e-5;
  };

  // The rows of one call of a separator, with help for as long as this lives if
  // the call is likely to be long enough for that
  class Session {
   public:
    Session(HighsRowTeam* team, Pace& pace, size_t work,
            const HighsLpRelaxation& lp, HighsTransformedLp& transLp,
            HighsCutPool& cutpool)
        : team_(team && worthIt(pace.expect(work)) ? team : nullptr),
          pace_(pace),
          work_(work),
          began_(std::chrono::steady_clock::now()) {
      if (team_) team_->begin(lp, transLp, cutpool);
    }
    ~Session() {
      if (team_) team_->end();
      pace_.add(work_, std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - began_)
                           .count());
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Null if there is no help
    HighsRowTeam* team() const { return team_; }

   private:
    // Shorter calls are over before another thread can help
    static constexpr double kLeastSeconds = 2e-4;
    static bool worthIt(double seconds) {
      return seconds > kLeastSeconds && highs::parallel::num_threads() > 1 &&
             HighsRoundEnd::hasFreeThread(highs::parallel::num_threads());
    }

    HighsRowTeam* const team_;
    Pace& pace_;
    const size_t work_;
    const std::chrono::steady_clock::time_point began_;
  };

  // While this lives, the thread leaves a team it helps once mustLeave() is
  // true, and doesn't join another one until it no longer is. Work of its own
  // waits that others need in time
  class Guest {
   public:
    explicit Guest(const std::function<bool()>& mustLeave) : outer_(current()) {
      current() = &mustLeave;
    }
    ~Guest() { current() = outer_; }
    Guest(const Guest&) = delete;
    Guest& operator=(const Guest&) = delete;

   private:
    friend class HighsRowTeam;
    static const std::function<bool()>*& current() {
      static thread_local const std::function<bool()>* current = nullptr;
      return current;
    }
    const std::function<bool()>* const outer_;
  };

  // Is another thread here to help?
  bool ready() {
    if (num_left_.load(std::memory_order_relaxed) > 0) inviteAgain();
    return num_helpers_.load(std::memory_order_relaxed) > 0 &&
           (prepared_ || firstHelp());
  }

  // How many threads were there to help a moment ago
  int numHelpers() const {
    return num_helpers_.load(std::memory_order_relaxed);
  }

  // Calls f(k, work) for each k < num, on all threads of the team. Nothing that
  // f reads may change meanwhile but for what is in its work
  void forEach(HighsInt num, const std::function<void(HighsInt, Work&)>& f) {
    if (num <= 0) return;
    f_ = &f;
    num_ = num;
    next_.store(0, std::memory_order_relaxed);
    serial_.fetch_add(1, std::memory_order_relaxed);
    struct Closer {
      Gate& gate;
      ~Closer() { gate.close(); }
    } closer{gate_};
    gate_.open();
    pull();
  }

  // Generates cuts from num rows and their negations, in this order, and adds
  // them to the pool. It ends before a row for which stop() is true, or once
  // halt() is after a try. Without a team, this thread does it alone
  static void separate(HighsRowTeam* team, HighsInt num, Work& own,
                       const MakeRow& makeRow, bool onlyInitialScale,
                       const std::function<bool(HighsInt)>& stop,
                       const std::function<bool()>& halt);

  // Has a cut, or what a row did to the transformed LP, changed anything that
  // other rows read since the last call?
  bool moved();

 private:
  // What comes of a row and its negation
  struct Row {
    bool valid;
    bool negated;  // there is something to try
    HighsCutGeneration::Record tries[2];
    HighsLpAggregator::Copy aggregation;  // after the first try, if it has cuts
    HighsRandom randgen;                  // that the row began with
  };

  struct Helper {
    std::unique_ptr<HighsLpAggregator> aggregator;
    std::unique_ptr<HighsTransformedLp> transLp;
    std::unique_ptr<HighsCutGeneration> cutGen;
    int64_t copy = 0;  // the number of the one that it has
  };

  struct Wait {
    int num = 0;
    void operator()() {
      if (++num < 1000)
        HighsSpinMutex::yieldProcessor();
      else
        std::this_thread::yield();
    }
  };

  // Lets the other threads in while it is open
  class Gate {
   public:
    void open() { num_.store(0, std::memory_order_release); }
    // Waits for those that are inside
    void close() {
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
  };

  void begin(const HighsLpRelaxation& lp, HighsTransformedLp& transLp,
             HighsCutPool& cutpool);
  void end();
  void invite(int num);
  void inviteAgain();
  bool firstHelp();
  void help();
  void pull();
  Work& prepare();

  const HighsLpRelaxation* lp_ = nullptr;
  HighsTransformedLp* trans_lp_ = nullptr;
  HighsCutPool* cutpool_ = nullptr;
  std::vector<Helper> helpers_;
  std::vector<std::unique_ptr<Work>> works_;
  std::vector<Row> rows_;
  std::vector<HighsInt> again_;

  bool prepared_ = false;  // for the help in this session
  // Of all that the rows read, the threads have copies only of what a row can
  // change, which is the variable bounds
  int64_t copy_ = 0;
  HighsInt num_var_bound_changes_ = 0;
  HighsInt num_domain_changes_ = 0;
  HighsInt num_lost_activities_ = 0;

  HighsSplitDeque* deque_ = nullptr;
  int head_ = 0;
  std::atomic<int> num_helpers_{0};
  std::atomic<int> num_left_{0};  // of threads that had to leave
  std::chrono::steady_clock::time_point invited_;
  std::atomic<bool> over_{true};
  std::atomic<int64_t> serial_{0};
  Gate gate_;
  const std::function<void(HighsInt, Work&)>* f_ = nullptr;
  HighsInt num_ = 0;
  std::atomic<HighsInt> next_{0};
};

#endif
