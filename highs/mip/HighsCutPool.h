/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_CUTPOOL_H_
#define HIGHS_CUTPOOL_H_

#include <atomic>
#include <memory>
#include <unordered_map>
#include <vector>

#include "lp_data/HConst.h"
#include "mip/HighsDomain.h"
#include "mip/HighsDynamicRowMatrix.h"

class HighsLpRelaxation;

struct HighsCutSet {
  std::vector<HighsInt> cutindices;
  std::vector<HighsInt> cutpools;
  std::vector<HighsInt> ARstart_;
  std::vector<HighsInt> ARindex_;
  std::vector<double> ARvalue_;
  std::vector<double> lower_;  // Currently only ever contains -kHighsInf
  std::vector<double> upper_;

  HighsInt numCuts() const { return cutindices.size(); }

  void resize(HighsInt nnz) {
    HighsInt ncuts = numCuts();
    lower_.resize(ncuts, -kHighsInf);
    upper_.resize(ncuts);
    ARstart_.resize(ncuts + 1);
    ARindex_.resize(nnz);
    ARvalue_.resize(nnz);
  }

  void clear() {
    cutindices.clear();
    cutpools.clear();
    upper_.clear();
    ARstart_.clear();
    ARindex_.clear();
    ARvalue_.clear();
  }

  bool empty() const { return cutindices.empty(); }
};

// A cut copied out of its pool, which can outlive it there
struct HighsCutCopy {
  std::vector<HighsInt> index;
  std::vector<double> value;
  double rhs;
  bool integral;
  bool conflict;
};

// A violated cut, for the choice among the cuts of several pools
struct HighsCutCandidate {
  double score;
  HighsInt pool;
  HighsInt cut;
};

class HighsCutPool {
 private:
  HighsDynamicRowMatrix matrix_;
  std::vector<double> rhs_;
  std::vector<int16_t> ages_;
  std::deque<std::atomic<int16_t>> numLps_;
  std::deque<std::atomic<uint8_t>>
      ageResetWhileLocked_;           // Was the cut propagated?
  std::vector<HighsBool> hasSynced_;  // Has the cut been globally synced?
  std::vector<double> rownormalization_;
  std::vector<double> maxabscoef_;
  std::vector<HighsBool> rowintegral;
  std::vector<HighsBool> isConflict_;  // Was the cut derived from a conflict?
  // Id of the cut in a slot, from HighsLpRelaxation::takeRowIds: an LP row
  // added from the slot carries it, and a reused slot gets a new one
  std::vector<uint64_t> ids_;
  // The copy that copyCut has given out of the cut in a slot, or null
  mutable std::vector<std::shared_ptr<const HighsCutCopy>> copies_;
  // With mip_warm_install, in the global pool: the slot holding the cut of
  // an id, which is the slot's own id or that of a worker pool's cut synced
  // into it, with the slot's id when the entry was made to detect reuse
  HighsHashTable<uint64_t, std::pair<HighsInt, uint64_t>> slotOfId_;
  std::vector<std::vector<uint64_t>> aliases_;
  std::unordered_multimap<uint64_t, HighsInt> hashToCutMap;
  std::vector<HighsDomain::CutpoolPropagation*> propagationDomains;
  // The linked rows in the order in which they lose propagation: the oldest
  // first, and of equal age the higher slot. A row's key is the time at which
  // its age was 0, so that aging every row moves none of them.
  std::set<std::pair<HighsInt, HighsInt>> propRows;
  HighsInt ageClock_ = 0;       // passes that aged the pool
  std::vector<uint64_t> hash_;  // key of the cut in hashToCutMap

  double bestObservedScore;
  double minScoreFactor;
  double minDensityLim;

  HighsInt agelim_;
  HighsInt softlimit_;
  HighsInt numLpCuts;
  HighsInt numPropNzs;
  HighsInt numPropRows;
  std::vector<HighsInt> ageDistribution;
  std::vector<std::pair<HighsInt, double>> sortBuffer;

  std::vector<HighsInt> syncedCuts_;  // the cuts that this sync has added

  // Give a cut an age, -1 for one that is in an LP
  void setAge(HighsInt cut, HighsInt age);

  // Rows in an LP, of age -1, come last
  std::pair<HighsInt, HighsInt> propKey(HighsInt cut, HighsInt age) const {
    return std::make_pair(age < 0 ? kHighsIInf : ageClock_ - age, -cut);
  }

  void movePropRow(HighsInt cut, HighsInt oldAge, HighsInt newAge) {
    if (!matrix_.columnsLinked(cut)) return;
    propRows.erase(propKey(cut, oldAge));
    propRows.insert(propKey(cut, newAge));
  }

 public:
  HighsInt index_;
  // For the log of the cuts: who adds them now, and whether they hold for every
  // solution of the model, also for those that cost more than the cutoff. If
  // the source is null the log leaves them out
  const char* source = "other";
  bool holds_at_any_cost = false;

  HighsCutPool(HighsInt ncols, HighsInt agelim, HighsInt softlimit,
               HighsInt index)
      : matrix_(ncols),
        agelim_(agelim),
        softlimit_(softlimit),
        numLpCuts(0),
        numPropNzs(0),
        numPropRows(0),
        index_(index) {
    ageDistribution.resize(std::max(agelim_, HighsInt{1}) + 1);
    minScoreFactor = 0.9;
    bestObservedScore = 0.0;
    minDensityLim = 0.1 * ncols;
  }
  const HighsDynamicRowMatrix& getMatrix() const { return matrix_; }

  const std::vector<double>& getRhs() const { return rhs_; }

  uint64_t getCutId(HighsInt cut) const { return ids_[cut]; }

  // Whether the slot holds the cut with this id
  bool holdsCut(HighsInt cut, uint64_t id) const {
    return cut < (HighsInt)ids_.size() && ids_[cut] == id &&
           rhs_[cut] != kHighsInf;
  }

  // With mip_warm_install, in the global pool: the slot holding the cut with
  // this id, its own or a worker pool's synced into it, or -1
  HighsInt findCut(uint64_t id) const;

  // Book a cut added to an LP outside separate()
  void cutAddedToLp(HighsInt cut, bool thread_safe);

  bool isDuplicate(uint64_t hash, double norm, const HighsInt* Rindex,
                   const double* Rvalue, HighsInt Rlen, double rhs,
                   HighsInt* duplicate = nullptr) const;

  void resetAge(HighsInt cut, bool thread_safe = false) {
    if (ages_[cut] > 0) {
      if (thread_safe) {
        ageResetWhileLocked_[cut].store(1, std::memory_order_relaxed);
        return;
      }
      movePropRow(cut, ages_[cut], 0);
      ageDistribution[ages_[cut]] -= 1;
      ageDistribution[0] += 1;
      ages_[cut] = 0;
      ageResetWhileLocked_[cut].store(0, std::memory_order_relaxed);
    }
  }

  double getParallelism(HighsInt row1, HighsInt row2) const;

  double getParallelism(HighsInt row1, HighsInt row2,
                        const HighsCutPool& pool2) const;

  void performAging();

  void lpCutRemoved(HighsInt cut, bool thread_safe = false);

  void addPropagationDomain(HighsDomain::CutpoolPropagation* domain) {
    propagationDomains.push_back(domain);
  }

  void removePropagationDomain(HighsDomain::CutpoolPropagation* domain) {
    for (HighsInt k = propagationDomains.size() - 1; k >= 0; --k) {
      if (propagationDomains[k] == domain) {
        propagationDomains.erase(propagationDomains.begin() + k);
        return;
      }
    }
  }

  void setAgeLimit(HighsInt agelim) {
    agelim_ = agelim;
    ageDistribution.resize(std::max(agelim_, HighsInt{1}) + 1);
  }

  bool isInLp(HighsInt cut) const {
    return numLps_[cut].load(std::memory_order_relaxed) > 0;
  }

  void increaseNumLps(HighsInt cut, HighsInt n) {
    assert(numLps_[cut] >= 1);
    numLps_[cut].fetch_add(n, std::memory_order_relaxed);
  };

  // Adds the violated cuts of this pool to the candidates. For a pool that
  // other workers read at the same time, pass the LP that the cuts are for: the
  // pool is then left as it is, only the cuts in that LP are skipped, and that
  // is all. Otherwise the cuts for the LP are then chosen among all candidates
  void separate(const std::vector<double>& sol, const HighsDomain& domprop,
                HighsCutSet& cutset, double feastol,
                std::deque<HighsCutPool>& cutpools,
                std::vector<HighsCutCandidate>& candidates,
                const HighsLpRelaxation* worker_lp = nullptr);

  void separateLpCutsAfterRestart(HighsCutSet& cutset);

  bool cutIsIntegral(HighsInt cut) const { return rowintegral[cut]; }

  bool cutIsConflict(HighsInt cut) const { return isConflict_[cut]; }

  void setCutIsConflict(HighsInt cut, bool isConflict) {
    isConflict_[cut] = isConflict;
  }

  HighsInt getNumCuts() const {
    return matrix_.getNumRows() - matrix_.getNumDelRows();
  }

  HighsInt getNumAvailableCuts() const { return getNumCuts() - numLpCuts; }

  double getMaxAbsCutCoef(HighsInt cut) const { return maxabscoef_[cut]; }

  double getRowNormalization(HighsInt cut) const {
    return rownormalization_[cut];
  }

  HighsInt addCut(const HighsMipSolver& mipsolver, HighsInt* Rindex,
                  double* Rvalue, HighsInt Rlen, double rhs,
                  bool integral = false, bool propagate = true,
                  bool extractCliques = true, bool isConflict = false,
                  std::pair<HighsInt, HighsInt>* duplicate = nullptr);

  /// The parts of addCut(), so that the first one, and hasCut() for a first
  /// answer, can be done ahead of it
  struct CutKey {
    uint64_t hash;
    double normalization;
    double maxabscoef;
  };
  static CutKey sortCut(HighsInt* Rindex, double* Rvalue, HighsInt Rlen,
                        std::vector<std::pair<HighsInt, double>>& buffer);
  /// whether the pool would take one of these sorted cuts for the other
  static bool sameCut(const CutKey& key, const std::vector<HighsInt>& inds,
                      const std::vector<double>& vals, const CutKey& otherKey,
                      const std::vector<HighsInt>& otherInds,
                      const std::vector<double>& otherVals);
  HighsInt addSortedCut(const HighsMipSolver& mipsolver, const CutKey& key,
                        HighsInt* Rindex, double* Rvalue, HighsInt Rlen,
                        double rhs, bool integral = false,
                        bool propagate = true, bool extractCliques = true,
                        bool isConflict = false,
                        std::pair<HighsInt, HighsInt>* duplicate = nullptr);
  bool hasCut(const HighsMipSolver& mipsolver, const CutKey& key,
              const HighsInt* Rindex, const double* Rvalue, HighsInt Rlen,
              double rhs,
              std::pair<HighsInt, HighsInt>* duplicate = nullptr) const;

  HighsInt getRowLength(HighsInt row) const {
    return matrix_.getRowEnd(row) - matrix_.getRowStart(row);
  }

  void getCut(HighsInt cut, HighsInt& cutlen, const HighsInt*& cutinds,
              const double*& cutvals) const {
    HighsInt start = matrix_.getRowStart(cut);
    cutlen = matrix_.getRowEnd(cut) - start;
    cutinds = matrix_.getARindex() + start;
    cutvals = matrix_.getARvalue() + start;
  }

  // A copy of the cut in a slot. Every caller gets the same one, so the open
  // nodes that keep a cut share its copy. Workers may call this on one pool at
  // the same time
  std::shared_ptr<const HighsCutCopy> copyCut(HighsInt cut) const;

  // Called on the global pool before and after the workers' cuts are added
  void beginSync();
  void endSync();

  void syncCutPool(const HighsMipSolver& mipsolver, HighsCutPool& syncpool);
};

#endif
