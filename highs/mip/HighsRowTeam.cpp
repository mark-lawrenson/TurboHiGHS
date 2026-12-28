/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsRowTeam.cpp
 */

#include "mip/HighsRowTeam.h"

void HighsRowTeam::begin(const HighsLpRelaxation& lp,
                         HighsTransformedLp& transLp, HighsCutPool& cutpool) {
  const int num_threads = highs::parallel::num_threads();
  if (&lp != lp_ || &cutpool != cutpool_ || helpers_.empty()) {
    helpers_.clear();
    helpers_.resize(num_threads);
    works_.clear();
    works_.resize(num_threads);
  }
  lp_ = &lp;
  trans_lp_ = &transLp;
  cutpool_ = &cutpool;
  prepared_ = false;
  over_.store(false);
  deque_ = HighsTaskExecutor::getThisWorkerDeque();
  head_ = deque_->getCurrentHead();
  invite(num_threads - 1);
}

bool HighsRowTeam::firstHelp() {
  // A history of bounds that a column was replaced by can matter
  if (!trans_lp_->rowsAreIndependent()) {
    over_.store(true);
    return false;
  }
  ++copy_;
  moved();
  prepared_ = true;
  return true;
}

void HighsRowTeam::invite(int num) {
  invited_ = std::chrono::steady_clock::now();
  for (int i = 0; i < num; ++i)
    highs::parallel::spawn(deque_, [this]() { help(); });
}

void HighsRowTeam::inviteAgain() {
  // Not too often, since those that left can still have no time
  if (std::chrono::steady_clock::now() - invited_ >=
      std::chrono::microseconds(50))
    invite(num_left_.exchange(0));
}

void HighsRowTeam::end() {
  over_.store(true);
  if (deque_) deque_->cancelAndDrain(head_);
  deque_ = nullptr;
  num_left_.store(0);  // nobody is invited between sessions
}

void HighsRowTeam::help() {
  // A full deque runs a task in place, and so does a sync
  HighsSplitDeque* const deque = HighsTaskExecutor::getThisWorkerDeque();
  if (deque == deque_) return;
  deque->onlyHelps();
  if (over_.load()) return;
  const HighsWorkClock::Scope apart;
  const std::function<bool()>* const mustLeave = Guest::current();
  num_helpers_.fetch_add(1);
  int64_t seen = 0;
  Wait wait;
  while (!over_.load(std::memory_order_relaxed)) {
    if (mustLeave && (*mustLeave)()) {
      num_left_.fetch_add(1);
      break;
    }
    if (serial_.load(std::memory_order_relaxed) != seen && gate_.enter()) {
      seen = serial_.load(std::memory_order_relaxed);
      try {
        pull();
      } catch (...) {
        // Out of memory: the separator does the row itself
        helpers_[highs::parallel::thread_num()] = Helper();
      }
      gate_.leave();
      wait.num = 0;
    } else {
      wait();
    }
  }
  num_helpers_.fetch_sub(1);
}

void HighsRowTeam::pull() {
  Work* work = nullptr;
  for (HighsInt k;
       (k = next_.fetch_add(1, std::memory_order_relaxed)) < num_;) {
    if (!work) work = &prepare();
    (*f_)(k, *work);
  }
}

HighsRowTeam::Work& HighsRowTeam::prepare() {
  const int thread = highs::parallel::thread_num();
  Helper& helper = helpers_[thread];
  if (helper.copy != copy_ ||
      helper.transLp->numVarBoundChanges() != num_var_bound_changes_) {
    helper.copy = 0;
    if (!helper.aggregator) {
      helper.aggregator.reset(new HighsLpAggregator(*lp_));
      helper.transLp.reset(new HighsTransformedLp(*trans_lp_));
      helper.cutGen.reset(new HighsCutGeneration(*lp_, *cutpool_));
      works_[thread].reset(
          new Work(*helper.aggregator, *helper.transLp, *helper.cutGen));
    } else {
      helper.aggregator->reset();
      helper.transLp->copyFrom(*trans_lp_);
    }
    helper.copy = copy_;
  }
  return *works_[thread];
}

bool HighsRowTeam::moved() {
  const HighsDomain& domain = trans_lp_->getGlobaldom();
  // A new cut can take another one out of propagation, and its slack then loses
  // its bound
  const bool same = num_domain_changes_ == domain.getNumDomainChanges() &&
                    num_lost_activities_ == domain.getNumLostCutActivities() &&
                    num_var_bound_changes_ == trans_lp_->numVarBoundChanges();
  if (num_var_bound_changes_ != trans_lp_->numVarBoundChanges()) ++copy_;
  num_domain_changes_ = domain.getNumDomainChanges();
  num_lost_activities_ = domain.getNumLostCutActivities();
  num_var_bound_changes_ = trans_lp_->numVarBoundChanges();
  return !same;
}

void HighsRowTeam::separate(HighsRowTeam* team, HighsInt num, Work& own,
                            const MakeRow& makeRow, bool onlyInitialScale,
                            const std::function<bool(HighsInt)>& stop,
                            const std::function<bool()>& halt) {
  auto generate = [&](Work& work) {
    work.cutGen.generateCut(work.transLp, work.aggregator, work.inds, work.vals,
                            work.rhs, onlyInitialScale);
  };
  // Both return false once halt() is true
  auto tryNegation = [&](HighsInt k) {
    if (makeRow(k, true, own)) {
      generate(own);
      if (halt()) return false;
    }
    own.aggregator.clear();
    return true;
  };
  auto tryRow = [&](HighsInt k) {
    assert(own.aggregator.isEmpty());
    if (!makeRow(k, false, own)) {
      own.aggregator.clear();
      return true;
    }
    generate(own);
    return !halt() && tryNegation(k);
  };

  HighsInt first = 0;
  while (first != num) {
    if (!team || !team->ready()) {
      if (stop(first) || !tryRow(first)) return;
      ++first;
      continue;
    }

    team->moved();
    std::vector<Row>& rows = team->rows_;
    const HighsInt size = std::min(num - first, 6 * (team->numHelpers() + 1));
    if (static_cast<HighsInt>(rows.size()) < size) rows.resize(size);
    auto record = [&](HighsInt i, Work& work) {
      Row& row = rows[i];
      const HighsInt varBoundChanges = work.transLp.numVarBoundChanges();
      work.cutGen.getRandgen() = row.randgen;
      for (HighsCutGeneration::Record& r : row.tries) r.clear();
      row.negated = makeRow(first + i, false, work);
      if (row.negated) {
        work.cutGen.setRecord(&row.tries[0]);
        generate(work);
        if (!row.tries[0].cuts.empty())
          row.aggregation = work.aggregator.copy();
        work.cutGen.setRecord(&row.tries[1]);
        if (makeRow(first + i, true, work)) generate(work);
        work.cutGen.setRecord(nullptr);
      }
      work.aggregator.clear();
      row.valid = varBoundChanges == work.transLp.numVarBoundChanges();
    };
    for (HighsInt i = 0; i != size; ++i) {
      rows[i].valid = false;
      rows[i].randgen = own.cutGen.getRandgen();
    }
    team->forEach(size, record);

    // Now it is known which random numbers the rows get
    std::vector<HighsInt>& again = team->again_;
    again.clear();
    HighsRandom randgen = own.cutGen.getRandgen();
    for (HighsInt i = 0; i != size && rows[i].valid; ++i) {
      Row& row = rows[i];
      if ((row.tries[0].tied || row.tries[1].tied) &&
          !(row.randgen == randgen)) {
        row.valid = false;
        row.randgen = randgen;
        again.push_back(i);
      }
      for (const HighsCutGeneration::Record& r : row.tries)
        for (int draw = 0; draw != r.draws; ++draw) randgen.advance();
    }
    team->forEach(again.size(),
                  [&](HighsInt i, Work& work) { record(again[i], work); });

    for (HighsInt i = 0; i != size; ++i) {
      if (stop(first)) return;
      Row& row = rows[i];
      if (!row.valid) {
        if (!tryRow(first++)) return;
        break;
      }
      bool moved = false;
      for (int t = 0; t != 2 && !moved; ++t) {
        for (int draw = 0; draw != row.tries[t].draws; ++draw)
          own.cutGen.getRandgen().advance();
        if (row.tries[t].cuts.empty()) continue;
        for (HighsCutGeneration::FoundCut& cut : row.tries[t].cuts)
          own.cutGen.addCut(cut);
        if (halt()) return;
        moved = team->moved();
        if (moved && t == 0) {
          own.aggregator.restore(row.aggregation);
          if (!tryNegation(first)) return;
        }
      }
      ++first;
      if (moved) break;
    }
  }
}
