/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_CONFLICTPOOL_H_
#define HIGHS_CONFLICTPOOL_H_

#include <atomic>
#include <set>
#include <vector>

#include "mip/HighsDomain.h"
#include "mip/HighsFreeSpaces.h"
#include "util/HighsType.h"

class HighsConflictPool {
 private:
  HighsInt agelim_;
  HighsInt softlimit_;
  bool age_lock_;
  // whether the pool was locked since the last aging, so that a worker may
  // have buffered an age reset in ageResetWhileLocked_
  bool locked_since_aging_;
  std::vector<HighsInt> ageDistribution_;
  std::vector<int16_t> ages_;
  std::vector<unsigned> modification_;
  std::deque<std::atomic<uint8_t>> ageResetWhileLocked_;

  std::vector<HighsDomainChange> conflictEntries_;
  std::vector<std::pair<HighsInt, HighsInt>> conflictRanges_;

  /// free spaces in conflictEntries_
  HighsFreeSpaces freeSpaces_;

  /// vector of deleted conflicts so that their indices can be reused
  std::vector<HighsInt> deletedConflicts_;

  std::vector<HighsDomain::ConflictPoolPropagation*> propagationDomains;

  // Propagation domains that are told of changes of the pool later, and these
  // changes: a conflict added with its range, or deleted with start -1
  struct Change {
    HighsInt conflict;
    HighsInt start;
    HighsInt end;
  };
  std::vector<HighsDomain::ConflictPoolPropagation*> deferredDomains_;
  std::vector<Change> deferredChanges_;

  void beginDeferral(const std::vector<const HighsDomain*>& domains);
  void endDeferral();

  std::pair<HighsInt, HighsInt> allocateConflict(HighsInt conflictLen);

  // How many conflicts were added so far, deleted ones included
  int64_t numAdded_ = 0;

  // See DropImplied
  bool drop_implied_ = false;
  // Conflicts that a newer one implies
  std::vector<HighsInt> implied_;
  // For isImplied: what the new conflict asks of the lower (even) and upper
  // (odd) bound of each column, the upper one negated, and the last conflict
  // that asks for as much
  struct AskedBound {
    double value = -kHighsInf;
    HighsInt conflict = -1;
  };
  std::vector<AskedBound> askedBounds_;

  // Whether a DropImplied object lives and one of the conflicts is active
  // whenever this new one is. Adds conflicts to implied_ that are active only
  // if the new one is
  bool isImplied(
      const HighsDomain& domain,
      const std::set<HighsDomain::ConflictSet::LocalDomChg>& frontier,
      const HighsDomainChange* first = nullptr);

 public:
  // The pool keeps no longer conflict. Its other limit is on their number, and
  // on a model with 80,000 integer columns they had 4,000 bounds on average and
  // took 4 GB
  static constexpr HighsInt kMaxConflictLen = 1000;

  HighsConflictPool(HighsInt agelim, HighsInt softlimit)
      : agelim_(agelim),
        softlimit_(softlimit),
        age_lock_(false),
        locked_since_aging_(false),
        ageDistribution_(),
        ages_(),
        modification_(),
        ageResetWhileLocked_(),
        conflictEntries_(),
        conflictRanges_(),
        freeSpaces_(),
        deletedConflicts_(),
        propagationDomains(),
        deferredDomains_(),
        deferredChanges_() {
    ageDistribution_.resize(agelim_ + 1);
  }

  // Whether the conflict was short enough. It may be left out as implied, which
  // is the same to the analysis that found it
  bool addConflictCut(const HighsDomain& domain,
                      const std::set<HighsDomain::ConflictSet::LocalDomChg>&
                          reasonSideFrontier);

  // The same
  bool addReconvergenceCut(
      const HighsDomain& domain,
      const std::set<HighsDomain::ConflictSet::LocalDomChg>&
          reconvergenceFrontier,
      const HighsDomainChange& reconvergenceDomchg);

  void removeConflict(HighsInt conflict);

  void performAging(bool thread_safe = false);

  void addConflictFromOtherPool(const HighsDomainChange* conflictEntries,
                                HighsInt conflictLen);

  // Adds all conflicts of this pool to another one
  void copyConflictsTo(HighsConflictPool& otherpool) const;

  // Deletes all conflicts
  void clear();

  // While this object lives, the pool leaves out a new conflict that one of its
  // conflicts implies, and finds those that a new one implies
  class DropImplied {
    HighsConflictPool& pool_;

   public:
    explicit DropImplied(HighsConflictPool& pool) : pool_(pool) {
      pool_.drop_implied_ = true;
    }
    ~DropImplied() {
      deleteImplied();
      pool_.drop_implied_ = false;
    }
    DropImplied(const DropImplied&) = delete;
    DropImplied& operator=(const DropImplied&) = delete;

    // Deletes the conflicts that a newer one implies. Not during a conflict
    // analysis, which may still explain bounds by them
    void deleteImplied();
  };

  // While this object lives, the given domains are not told of changes. Until
  // the first conflict is deleted conflicts can be added, and from then on
  // only deleted, since the added ones have to stay readable. The domains must
  // outlive it: they are back in the pool's list when it ends, also when an
  // exception ends it.
  class Deferral {
    HighsConflictPool& pool_;

   public:
    Deferral(HighsConflictPool& pool,
             const std::vector<const HighsDomain*>& domains)
        : pool_(pool) {
      pool_.beginDeferral(domains);
    }
    ~Deferral() { pool_.endDeferral(); }
    Deferral(const Deferral&) = delete;
    Deferral& operator=(const Deferral&) = delete;
  };

  // Tells one of the deferred domains of all changes so far. Its bounds must be
  // as they were when the deferral began. Can be called for several domains in
  // parallel.
  void tellDeferred(const HighsDomain& domain) const;

  void resetAge(HighsInt conflict) {
    if (ages_[conflict] > 0) {
      if (age_lock_) {
        ageResetWhileLocked_[conflict].store(1, std::memory_order_relaxed);
        return;
      }
      ageDistribution_[ages_[conflict]] -= 1;
      ageDistribution_[0] += 1;
      ages_[conflict] = 0;
    }
  }

  void setAgeLimit(HighsInt agelim) {
    agelim_ = agelim;
    ageDistribution_.resize(agelim_ + 1);
  }

  unsigned getModificationCount(HighsInt cut) const {
    return modification_[cut];
  }

  void addPropagationDomain(HighsDomain::ConflictPoolPropagation* domain) {
    propagationDomains.push_back(domain);
  }

  void removePropagationDomain(HighsDomain::ConflictPoolPropagation* domain) {
    for (HighsInt k = propagationDomains.size() - 1; k >= 0; --k) {
      if (propagationDomains[k] == domain) {
        propagationDomains.erase(propagationDomains.begin() + k);
        return;
      }
    }
  }

  const std::vector<HighsDomainChange>& getConflictEntryVector() const {
    return conflictEntries_;
  }

  const std::vector<std::pair<HighsInt, HighsInt>>& getConflictRanges() const {
    return conflictRanges_;
  }

  HighsInt getNumConflicts() const {
    return conflictRanges_.size() - deletedConflicts_.size();
  }

  int64_t getNumAdded() const { return numAdded_; }

  void setAgeLock(const bool ageLock) {
    age_lock_ = ageLock;
    if (ageLock) locked_since_aging_ = true;
  }
};

#endif
