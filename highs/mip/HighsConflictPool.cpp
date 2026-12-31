/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsConflictPool.h"

#include <algorithm>
#include <cassert>

#include "mip/HighsDomain.h"

std::pair<HighsInt, HighsInt> HighsConflictPool::allocateConflict(
    HighsInt conflictLen) {
  HighsInt conflictIndex;
  const HighsInt size = static_cast<HighsInt>(conflictEntries_.size());
  const HighsInt start = freeSpaces_.take(conflictLen, size);
  const HighsInt end = start + conflictLen;
  if (end > size) conflictEntries_.resize(end);

  // register the range of entries for this conflict with a reused or a new
  // index
  if (deletedConflicts_.empty()) {
    conflictIndex = conflictRanges_.size();
    conflictRanges_.emplace_back(start, end);
    ages_.resize(conflictRanges_.size());
    modification_.resize(conflictRanges_.size());
    ageResetWhileLocked_.resize(conflictRanges_.size());
  } else {
    conflictIndex = deletedConflicts_.back();
    deletedConflicts_.pop_back();
    conflictRanges_[conflictIndex].first = start;
    conflictRanges_[conflictIndex].second = end;
  }

  ageResetWhileLocked_[conflictIndex].store(0, std::memory_order_relaxed);
  modification_[conflictIndex] += 1;
  ages_[conflictIndex] = 0;
  ageDistribution_[ages_[conflictIndex]] += 1;
  ++numAdded_;

  return {conflictIndex, start};
}

bool HighsConflictPool::isImplied(
    const HighsDomain& domain,
    const std::set<HighsDomain::ConflictSet::LocalDomChg>& frontier,
    const HighsDomainChange* first) {
  if (!drop_implied_) return false;
  const HighsDomain::ConflictPoolPropagation* watches = nullptr;
  for (const HighsDomain::ConflictPoolPropagation* conflictProp :
       propagationDomains)
    if (conflictProp->domain == &domain) watches = conflictProp;
  if (!watches) return false;
  // The bounds that the new conflict asks for. addConflictCut moves those of
  // continuous columns by the tolerance, so they are moved here too
  std::vector<HighsDomainChange> literals;
  if (first) literals.push_back(*first);
  for (const HighsDomain::ConflictSet::LocalDomChg& domchg : frontier) {
    literals.push_back(domchg.domchg);
    HighsDomainChange& literal = literals.back();
    if (domain.variableType(literal.column) == HighsVarType::kContinuous)
      literal.boundval += literal.boundtype == HighsBoundType::kLower
                              ? domain.feastol()
                              : -domain.feastol();
  }
  auto index = [](const HighsDomainChange& literal) {
    return 2 * static_cast<size_t>(literal.column) +
           (literal.boundtype == HighsBoundType::kUpper);
  };
  auto value = [](const HighsDomainChange& literal) {
    return literal.boundtype == HighsBoundType::kLower ? literal.boundval
                                                       : -literal.boundval;
  };
  HighsInt numBounds = 0;
  for (const HighsDomainChange& literal : literals) {
    if (askedBounds_.size() <= index(literal))
      askedBounds_.resize(index(literal) + 1);
    double& asked = askedBounds_[index(literal)].value;
    numBounds += asked == -kHighsInf;
    asked = std::max(asked, value(literal));
  }
  // Compares a conflict with the new one
  auto implies = [&](HighsInt conflict) {
    const HighsInt start = conflictRanges_[conflict].first;
    const HighsInt end = conflictRanges_[conflict].second;
    // How many literals of this conflict the new one implies, and how many of
    // the new one's bounds this one implies
    HighsInt numImplied = 0;
    HighsInt numImplying = 0;
    for (HighsInt k = start; k != end; ++k) {
      const HighsDomainChange& literal = conflictEntries_[k];
      if (index(literal) < askedBounds_.size() &&
          askedBounds_[index(literal)].value != -kHighsInf) {
        AskedBound& asked = askedBounds_[index(literal)];
        numImplied += asked.value >= value(literal);
        if (value(literal) >= asked.value && asked.conflict != conflict) {
          asked.conflict = conflict;
          ++numImplying;
        }
      }
      // Whether neither can imply all of the other one any more
      if (numImplied <= k - start && numImplying + (end - k - 1) < numBounds)
        return false;
    }
    if (numImplied == end - start) return true;
    if (numImplying == numBounds) implied_.push_back(conflict);
    return false;
  };
  // Each conflict watches two of its literals. One that implies the new one has
  // no other bounds than the new one, so it is in the lists of these bounds, as
  // are nearly all that the new one implies. Propagating the bounds visits the
  // same lists
  bool implied = false;
  for (size_t i = 0; i != literals.size() && !implied; ++i) {
    const auto& lists = literals[i].boundtype == HighsBoundType::kLower
                            ? watches->colLowerWatched_
                            : watches->colUpperWatched_;
    const auto& entries = lists[literals[i].column].entries;
    for (size_t k = entries.size(); k != 0 && !implied; --k) {
      if (entries[k - 1].pos == -1) continue;
      const HighsInt conflict = entries[k - 1].pos / 2;
      implied = implies(conflict);
      if (implied) resetAge(conflict);
    }
  }
  for (const HighsDomainChange& literal : literals)
    askedBounds_[index(literal)] = AskedBound();
  return implied;
}

bool HighsConflictPool::addConflictCut(
    const HighsDomain& domain,
    const std::set<HighsDomain::ConflictSet::LocalDomChg>& reasonSideFrontier) {
  HighsInt conflictLen = reasonSideFrontier.size();
  if (conflictLen > kMaxConflictLen) return false;
  if (isImplied(domain, reasonSideFrontier)) return true;
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  HighsInt i = start;
  const std::vector<HighsDomainChange>& domchgStack_ =
      domain.getDomainChangeStack();
  double feastol = domain.feastol();
  for (const HighsDomain::ConflictSet::LocalDomChg& domchg :
       reasonSideFrontier) {
    assert(i < end);
    assert(domchg.pos >= 0);
    assert(domchg.pos < (HighsInt)domchgStack_.size());
    conflictEntries_[i] = domchg.domchg;
    if (domain.variableType(conflictEntries_[i].column) ==
        HighsVarType::kContinuous) {
      if (conflictEntries_[i].boundtype == HighsBoundType::kLower)
        conflictEntries_[i].boundval += feastol;
      else
        conflictEntries_[i].boundval -= feastol;
    }
    ++i;
  }

  assert(deferredDomains_.empty());
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
  return true;
}

bool HighsConflictPool::addReconvergenceCut(
    const HighsDomain& domain,
    const std::set<HighsDomain::ConflictSet::LocalDomChg>&
        reconvergenceFrontier,
    const HighsDomainChange& reconvergenceDomchg) {
  HighsInt conflictLen = reconvergenceFrontier.size() + 1;
  if (conflictLen > kMaxConflictLen) return false;
  const HighsDomainChange flipped = domain.flip(reconvergenceDomchg);
  if (isImplied(domain, reconvergenceFrontier, &flipped)) return true;
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  HighsInt i = start;
  const std::vector<HighsDomainChange>& domchgStack_ =
      domain.getDomainChangeStack();
  assert(i < end);
  conflictEntries_[i++] = flipped;
  double feastol = domain.feastol();
  for (const HighsDomain::ConflictSet::LocalDomChg& domchg :
       reconvergenceFrontier) {
    assert(i < end);
    assert(domchg.pos >= 0);
    assert(domchg.pos < (HighsInt)domchgStack_.size());
    conflictEntries_[i] = domchg.domchg;
    if (domain.variableType(conflictEntries_[i].column) ==
        HighsVarType::kContinuous) {
      if (conflictEntries_[i].boundtype == HighsBoundType::kLower)
        conflictEntries_[i].boundval += feastol;
      else
        conflictEntries_[i].boundval -= feastol;
    }
    ++i;
  }

  assert(deferredDomains_.empty());
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
  return true;
}

void HighsConflictPool::removeConflict(HighsInt conflict) {
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictDeleted(conflict);
  if (!deferredDomains_.empty())
    deferredChanges_.push_back({conflict, HighsInt{-1}, HighsInt{-1}});

  if (ages_[conflict] >= 0) {
    ageDistribution_[ages_[conflict]] -= 1;
    ages_[conflict] = -1;
  }

  HighsInt start = conflictRanges_[conflict].first;
  HighsInt end = conflictRanges_[conflict].second;

  // register the space of the deleted row and the index so that it can be
  // reused
  deletedConflicts_.push_back(conflict);
  freeSpaces_.give(start, end - start);

  // set the range to -1,-1 to indicate a deleted row
  conflictRanges_[conflict].first = -1;
  conflictRanges_[conflict].second = -1;
  ++modification_[conflict];
}

void HighsConflictPool::DropImplied::deleteImplied() {
  // Other threads may read the conflicts while the pool is locked
  assert(!pool_.age_lock_);
  // One conflict can be there twice
  for (const HighsInt conflict : pool_.implied_)
    if (pool_.ages_[conflict] >= 0) pool_.removeConflict(conflict);
  pool_.implied_.clear();
}

void HighsConflictPool::performAging(const bool thread_safe) {
  if (age_lock_) return;
  HighsInt conflictMaxIndex = conflictRanges_.size();
  HighsInt agelim = agelim_;
  HighsInt numActiveConflicts = getNumConflicts();
  while (agelim > 5 && numActiveConflicts > softlimit_) {
    numActiveConflicts -= ageDistribution_[agelim];
    --agelim;
  }

  // Without a lock since the last aging no age reset can be buffered, so
  // every flag of a live conflict is already clear
  const bool check_buffered = locked_since_aging_;
  locked_since_aging_ = false;
  for (HighsInt i = 0; i != conflictMaxIndex; ++i) {
    if (ages_[i] < 0) continue;
    if (check_buffered) {
      if (thread_safe &&
          ageResetWhileLocked_[i].load(std::memory_order_relaxed) == 1)
        resetAge(i);
      ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
    }

    ageDistribution_[ages_[i]] -= 1;
    ages_[i] += 1;

    if (ages_[i] > agelim) {
      ages_[i] = -1;
      removeConflict(i);
    } else
      ageDistribution_[ages_[i]] += 1;
  }
}

void HighsConflictPool::addConflictFromOtherPool(
    const HighsDomainChange* conflictEntries, const HighsInt conflictLen) {
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  for (HighsInt i = 0; i != conflictLen; ++i) {
    assert(start + i < end);
    conflictEntries_[start + i] = conflictEntries[i];
  }

  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
  if (!deferredDomains_.empty())
    deferredChanges_.push_back({conflictIndex, start, end});
}

void HighsConflictPool::copyConflictsTo(HighsConflictPool& otherpool) const {
  HighsInt conflictMaxIndex = conflictRanges_.size();
  for (HighsInt i = 0; i != conflictMaxIndex; ++i) {
    if (ages_[i] < 0) continue;
    HighsInt start = conflictRanges_[i].first;
    HighsInt end = conflictRanges_[i].second;
    assert(start >= 0 && end >= 0);
    // use pointer arithmetic since start equals the number of entries for an
    // empty conflict at the end of the entries
    otherpool.addConflictFromOtherPool(conflictEntries_.data() + start,
                                       end - start);
  }
}

void HighsConflictPool::clear() {
  assert(deferredDomains_.empty());
  HighsInt conflictMaxIndex = conflictRanges_.size();
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    for (HighsInt i = 0; i != conflictMaxIndex; ++i)
      if (ages_[i] >= 0) conflictProp->conflictDeleted(i);
  std::fill(ageDistribution_.begin(), ageDistribution_.end(), 0);
  deletedConflicts_.clear();
  freeSpaces_.clear();
  conflictRanges_.clear();
  conflictEntries_.clear();
  modification_.clear();
  ages_.clear();
  ageResetWhileLocked_.clear();
  implied_.clear();
}

void HighsConflictPool::beginDeferral(
    const std::vector<const HighsDomain*>& domains) {
  assert(deferredDomains_.empty() && deferredChanges_.empty());
  auto isDeferred =
      [&](const HighsDomain::ConflictPoolPropagation* conflictProp) {
        return std::find(domains.begin(), domains.end(),
                         conflictProp->domain) != domains.end();
      };
  auto firstDeferred = std::stable_partition(
      propagationDomains.begin(), propagationDomains.end(),
      [&](const HighsDomain::ConflictPoolPropagation* conflictProp) {
        return !isDeferred(conflictProp);
      });
  deferredDomains_.assign(firstDeferred, propagationDomains.end());
  propagationDomains.erase(firstDeferred, propagationDomains.end());
}

void HighsConflictPool::tellDeferred(const HighsDomain& domain) const {
  for (HighsDomain::ConflictPoolPropagation* conflictProp : deferredDomains_) {
    if (conflictProp->domain != &domain) continue;
    for (const Change& change : deferredChanges_) {
      if (change.start == -1)
        conflictProp->conflictDeleted(change.conflict);
      else
        conflictProp->conflictAdded(change.conflict, change.start, change.end);
    }
  }
}

void HighsConflictPool::endDeferral() {
  // Runs while an exception passes, so it must not allocate: beginDeferral left
  // the room that these domains had
  assert(propagationDomains.capacity() >=
         propagationDomains.size() + deferredDomains_.size());
  propagationDomains.insert(propagationDomains.end(), deferredDomains_.begin(),
                            deferredDomains_.end());
  deferredDomains_.clear();
  deferredChanges_.clear();
}
