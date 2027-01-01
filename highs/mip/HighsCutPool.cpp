/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsCutPool.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <numeric>
#include <tuple>

#include "../extern/pdqsort/pdqsort.h"
#include "mip/HighsCutLog.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "util/HighsCDouble.h"
#include "util/HighsHash.h"

static uint64_t compute_cut_hash(const HighsInt* Rindex, const double* Rvalue,
                                 double maxabscoef, const HighsInt Rlen) {
  std::vector<uint32_t> valueHashCodes(Rlen);

  double scale = 1.0 / maxabscoef;
  for (HighsInt i = 0; i < Rlen; ++i)
    valueHashCodes[i] = HighsHashHelpers::double_hash_code(scale * Rvalue[i]);

  return HighsHashHelpers::vector_hash(Rindex, Rlen) ^
         (HighsHashHelpers::vector_hash(valueHashCodes.data(), Rlen) >> 32);
}

namespace {

// The cuts that separate() has chosen, by column. Most of them share no column
// with a candidate, and going through its columns finds those that do
class ChosenCuts {
 public:
  explicit ChosenCuts(HighsInt num_col) : entries_(num_col) {}

  void add(const HighsCutPool& pool, HighsInt cut) {
    HighsInt len;
    const HighsInt* index;
    const double* value;
    pool.getCut(cut, len, index, value);
    const HighsInt number = static_cast<HighsInt>(product_.size());
    for (HighsInt i = 0; i != len; ++i)
      entries_[index[i]].emplace_back(number, value[i]);
    normalization_.push_back(pool.getRowNormalization(cut));
    product_.push_back(0.0);
  }

  // The number of entries that the chosen cuts have in the columns of a cut
  int64_t numShared(const HighsCutPool& pool, HighsInt cut) const {
    HighsInt len;
    const HighsInt* index;
    const double* value;
    pool.getCut(cut, len, index, value);
    int64_t num_shared = 0;
    for (HighsInt i = 0; i != len; ++i) num_shared += entries_[index[i]].size();
    return num_shared;
  }

  // Whether getParallelism() of a chosen cut and this one is above the limit.
  // The products are summed up in the same order as there
  bool anyParallel(const HighsCutPool& pool, HighsInt cut, double limit) {
    HighsInt len;
    const HighsInt* index;
    const double* value;
    pool.getCut(cut, len, index, value);
    for (HighsInt i = 0; i != len; ++i)
      for (const std::pair<HighsInt, double>& entry : entries_[index[i]]) {
        double& product = product_[entry.first];
        if (product == 0.0) met_.push_back(entry.first);
        product += entry.second * value[i];
      }
    const double normalization = pool.getRowNormalization(cut);
    bool parallel = false;
    for (const HighsInt number : met_) {
      if (product_[number] * normalization_[number] * normalization > limit)
        parallel = true;
      product_[number] = 0.0;
    }
    met_.clear();
    return parallel;
  }

 private:
  // For each column, the numbers of the chosen cuts and their coefficients
  std::vector<std::vector<std::pair<HighsInt, double>>> entries_;
  std::vector<double> normalization_;
  // Zero for all cuts between two calls of anyParallel()
  std::vector<double> product_;
  std::vector<HighsInt> met_;
};

}  // namespace

#if 0
static void printCut(const HighsInt* Rindex, const double* Rvalue, HighsInt Rlen,
                     double rhs) {
  for (HighsInt i = 0; i != Rlen; ++i) {
    if (Rvalue[i] > 0)
      printf("+%g<x%" HIGHSINT_FORMAT "> ", Rvalue[i], Rindex[i]);
    else
      printf("-%g<x%" HIGHSINT_FORMAT "> ", -Rvalue[i], Rindex[i]);
  }

  printf("<= %g\n", rhs);
}
#endif

bool HighsCutPool::isDuplicate(uint64_t hash, double norm,
                               const HighsInt* Rindex, const double* Rvalue,
                               HighsInt Rlen, double rhs,
                               HighsInt* duplicate) const {
  auto range = hashToCutMap.equal_range(hash);
  const double* ARvalue = matrix_.getARvalue();
  const HighsInt* ARindex = matrix_.getARindex();

  for (auto it = range.first; it != range.second; ++it) {
    HighsInt rowindex = it->second;
    HighsInt start = matrix_.getRowStart(rowindex);
    HighsInt end = matrix_.getRowEnd(rowindex);

    if (end - start != Rlen) continue;
    if (std::equal(Rindex, Rindex + Rlen, &ARindex[start])) {
      double dotprod = 0.0;

      for (HighsInt i = 0; i != Rlen; ++i)
        dotprod += Rvalue[i] * ARvalue[start + i];

      double parallelism = double(dotprod) * rownormalization_[rowindex] * norm;

      // printf("\n\ncuts with same support and parallelism %g:\n",
      // parallelism); printf("CUT1: "); printCut(Rindex, Rvalue, Rlen, rhs);
      // printf("CUT2: ");
      // printCut(Rindex, ARvalue + start, Rlen, rhs_[rowindex]);
      // printf("\n");

      if (parallelism >= 1 - 1e-6) {
        if (duplicate) *duplicate = rowindex;
        return true;
      }

      //{
      //  if (ages_[rowindex] >= 0) {
      //    matrix_.replaceRowValues(rowindex, Rvalue);
      //    return rowindex;
      //  } else
      //    return -2;
      //}
    }
  }

  return false;
}

double HighsCutPool::getParallelism(HighsInt row1, HighsInt row2) const {
  HighsInt i1 = matrix_.getRowStart(row1);
  const HighsInt end1 = matrix_.getRowEnd(row1);

  HighsInt i2 = matrix_.getRowStart(row2);
  const HighsInt end2 = matrix_.getRowEnd(row2);

  const HighsInt* ARindex = matrix_.getARindex();
  const double* ARvalue = matrix_.getARvalue();

  double dotprod = 0.0;
  while (i1 != end1 && i2 != end2) {
    HighsInt col1 = ARindex[i1];
    HighsInt col2 = ARindex[i2];

    if (col1 < col2)
      ++i1;
    else if (col2 < col1)
      ++i2;
    else {
      dotprod += ARvalue[i1] * ARvalue[i2];
      ++i1;
      ++i2;
    }
  }

  return dotprod * rownormalization_[row1] * rownormalization_[row2];
}

double HighsCutPool::getParallelism(HighsInt row1, HighsInt row2,
                                    const HighsCutPool& pool2) const {
  HighsInt i1 = matrix_.getRowStart(row1);
  const HighsInt end1 = matrix_.getRowEnd(row1);

  HighsInt i2 = pool2.matrix_.getRowStart(row2);
  const HighsInt end2 = pool2.matrix_.getRowEnd(row2);

  const HighsInt* ARindex1 = matrix_.getARindex();
  const double* ARvalue1 = matrix_.getARvalue();
  const HighsInt* ARindex2 = pool2.matrix_.getARindex();
  const double* ARvalue2 = pool2.matrix_.getARvalue();

  double dotprod = 0.0;
  while (i1 != end1 && i2 != end2) {
    HighsInt col1 = ARindex1[i1];
    HighsInt col2 = ARindex2[i2];

    if (col1 < col2)
      ++i1;
    else if (col2 < col1)
      ++i2;
    else {
      dotprod += ARvalue1[i1] * ARvalue2[i2];
      ++i1;
      ++i2;
    }
  }

  return dotprod * rownormalization_[row1] * pool2.rownormalization_[row2];
}

HighsInt HighsCutPool::findCut(uint64_t id) const {
  const std::pair<HighsInt, uint64_t>* slot = slotOfId_.find(id);
  if (slot == nullptr || !holdsCut(slot->first, slot->second)) return -1;
  return slot->first;
}

void HighsCutPool::cutAddedToLp(HighsInt cut, bool thread_safe) {
  numLps_[cut].fetch_add(1, std::memory_order_relaxed);
  if (thread_safe || ages_[cut] < 0) return;
  --ageDistribution[ages_[cut]];
  ++numLpCuts;
  movePropRow(cut, ages_[cut], -1);
  ages_[cut] = -1;
}

void HighsCutPool::lpCutRemoved(HighsInt cut, bool thread_safe) {
  const HighsInt n = numLps_[cut].fetch_add(-1, std::memory_order_relaxed);
  if (thread_safe || n > 1) return;
  movePropRow(cut, ages_[cut], 1);
  ages_[cut] = 1;
  --numLpCuts;
  ++ageDistribution[1];
}

void HighsCutPool::performAging() {
  HighsInt cutIndexEnd = matrix_.getNumRows();

  HighsInt agelim = agelim_;
  HighsInt numAvailableCuts = getNumAvailableCuts();
  while (agelim > 5 && numAvailableCuts > softlimit_) {
    numAvailableCuts -= ageDistribution[agelim];
    --agelim;
  }

  for (HighsInt i = 0; i != cutIndexEnd; ++i) {
    // Catch buffered changes (should only occur in parallel case)
    if (numLps_[i] > 0 && ages_[i] >= 0) {
      // Cut has been added to the LP, but age changes haven't been made
      --ageDistribution[ages_[i]];
      movePropRow(i, ages_[i], -1);
      ages_[i] = -1;
      ++numLpCuts;
      ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
    } else if (numLps_[i] == 0 && ages_[i] == -1 && rhs_[i] != kHighsInf) {
      // Cut was removed from the LP, but age changes haven't been made
      movePropRow(i, -1, 0);  // of age 1 once the clock steps below
      ages_[i] = 1;
      --numLpCuts;
      ++ageDistribution[1];
      ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
      continue;
    } else if (ageResetWhileLocked_[i].load(std::memory_order_relaxed) == 1) {
      resetAge(i);
    }
    ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
    if (ages_[i] < 0) continue;

    ageDistribution[ages_[i]] -= 1;
    ages_[i] += 1;

    if (ages_[i] > agelim) {
      for (HighsDomain::CutpoolPropagation* propagationdomain :
           propagationDomains)
        propagationdomain->cutDeleted(i);

      if (matrix_.columnsLinked(i)) {
        propRows.erase(propKey(i, ages_[i] - 1));
        --numPropRows;
        numPropNzs -= getRowLength(i);
      }

      assert(numLps_[i] == 0);
      matrix_.removeRow(i);
      ages_[i] = -1;
      rhs_[i] = kHighsInf;
      hasSynced_[i] = false;
    } else {
      ageDistribution[ages_[i]] += 1;
    }
  }
  ++ageClock_;

  assert((HighsInt)propRows.size() == numPropRows);
}

void HighsCutPool::separate(const std::vector<double>& sol,
                            const HighsDomain& domain, HighsCutSet& cutset,
                            double feastol, std::deque<HighsCutPool>& cutpools,
                            std::vector<HighsCutCandidate>& candidates,
                            const HighsLpRelaxation* worker_lp) {
  HighsInt nrows = matrix_.getNumRows();
  const bool thread_safe = worker_lp != nullptr;
  std::vector<HighsBool> inWorkerLp;
  if (thread_safe) {
    inWorkerLp.resize(nrows);
    worker_lp->markCuts(index_, inWorkerLp);
  }
  const HighsInt* ARindex = matrix_.getARindex();
  const double* ARvalue = matrix_.getARvalue();

  HighsInt agelim = agelim_;

  HighsInt numCuts = getNumCuts() - numLpCuts;
  while (agelim > 1 && numCuts > softlimit_) {
    numCuts -= ageDistribution[agelim];
    --agelim;
  }
  if (!thread_safe) ++ageClock_;

  for (HighsInt i = 0; i < nrows; ++i) {
    // cuts that are already in the LP, with an age of -1, are skipped. In a
    // pool that the workers share, this age only says that the cut was in some
    // LP at the last sync, so the rows of this worker's LP are asked instead
    if (thread_safe ? inWorkerLp[i] || rhs_[i] == kHighsInf : ages_[i] < 0)
      continue;

    HighsInt start = matrix_.getRowStart(i);
    HighsInt end = matrix_.getRowEnd(i);

    double viol(-rhs_[i]);

    for (HighsInt j = start; j != end; ++j) {
      HighsInt col = ARindex[j];
      double solval = sol[col];

      viol += ARvalue[j] * solval;
    }

    // if the cut is not violated more than feasibility tolerance
    // we skip it and increase its age, otherwise we reset its age
    if (!thread_safe) ageDistribution[ages_[i]] -= 1;
    if (double(viol) <= feastol) {
      if (thread_safe) continue;
      ++ages_[i];
      if (ages_[i] >= agelim) {
        const uint64_t h = hash_[i];

        for (HighsDomain::CutpoolPropagation* propagationdomain :
             propagationDomains)
          propagationdomain->cutDeleted(i);

        if (matrix_.columnsLinked(i)) {
          propRows.erase(propKey(i, ages_[i]));
          --numPropRows;
          numPropNzs -= getRowLength(i);
        }

        assert(numLps_[i] == 0);
        matrix_.removeRow(i);
        ages_[i] = -1;
        rhs_[i] = kHighsInf;
        ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
        hasSynced_[i] = false;
        auto range = hashToCutMap.equal_range(h);

        for (auto it = range.first; it != range.second; ++it) {
          if (it->second == i) {
            hashToCutMap.erase(it);
            break;
          }
        }
      } else {
        ageDistribution[ages_[i]] += 1;
      }
      continue;
    }

    // compute the norm only for those entries that do not sit at their minimal
    // activity in the current solution this avoids the phenomenon that the
    // traditional efficacy gets weaker for stronger cuts E.g. when considering
    // a clique cut which has additional entries whose value in the current
    // solution is 0 then the efficacy gets lower for each such entry even
    // though the cut dominates the clique cut where all those entries are
    // relaxed out.
    HighsCDouble rownorm = 0.0;
    HighsInt numActiveNzs = 0;
    for (HighsInt j = start; j != end; ++j) {
      HighsInt col = ARindex[j];
      double solval = sol[col];
      if (ARvalue[j] > 0) {
        if (solval > domain.col_lower_[col] + feastol) {
          rownorm += ARvalue[j] * ARvalue[j];
          numActiveNzs += 1;
        }
      } else {
        if (solval < domain.col_upper_[col] - feastol) {
          rownorm += ARvalue[j] * ARvalue[j];
          numActiveNzs += 1;
        }
      }
    }

    if (!thread_safe) {
      movePropRow(i, ages_[i] + 1, 0);
      ages_[i] = 0;
      ++ageDistribution[0];
    }
    double score = viol / (numActiveNzs * sqrt(double(rownorm)));

    candidates.push_back(HighsCutCandidate{score, index_, i});
  }
  assert((HighsInt)propRows.size() == numPropRows);
  if (thread_safe || candidates.empty()) return;

  pdqsort(
      candidates.begin(), candidates.end(),
      [&candidates](const HighsCutCandidate& a, const HighsCutCandidate& b) {
        if (a.score > b.score) return true;
        if (a.score < b.score) return false;
        return std::make_tuple(HighsHashHelpers::hash((uint64_t(a.cut) << 32) +
                                                      candidates.size()),
                               a.cut, a.pool) >
               std::make_tuple(HighsHashHelpers::hash((uint64_t(b.cut) << 32) +
                                                      candidates.size()),
                               b.cut, b.pool);
      });

  bestObservedScore = std::max(candidates[0].score, bestObservedScore);
  double minScore = minScoreFactor * bestObservedScore;

  HighsInt numefficacious =
      std::upper_bound(candidates.begin(), candidates.end(), minScore,
                       [](double mscore, const HighsCutCandidate& c) {
                         return mscore > c.score;
                       }) -
      candidates.begin();

  HighsInt lowerThreshold = candidates.size() / 20;
  HighsInt upperThreshold = candidates.size() - 1;

  if (numefficacious <= lowerThreshold) {
    numefficacious = std::max(candidates.size() / 2, size_t{1});
    minScoreFactor = candidates[numefficacious - 1].score / bestObservedScore;
  } else if (numefficacious > upperThreshold) {
    minScoreFactor = candidates[upperThreshold].score / bestObservedScore;
  }

  candidates.resize(numefficacious);

  HighsInt orignumcuts = cutset.numCuts();
  HighsInt origselectednnz = cutset.ARindex_.size();
  HighsInt selectednnz = origselectednnz;

  // To compare each candidate with every cut chosen before it can take half a
  // minute if there are 200,000 of them. So once that has gone over more
  // entries than it takes to sort the chosen cuts by column, a candidate is
  // only compared with those that share a column, wherever that is less work
  std::unique_ptr<ChosenCuts> chosen;
  const HighsInt numCol = static_cast<HighsInt>(domain.col_lower_.size());
  int64_t numCompared = 0;

  for (const HighsCutCandidate& c : candidates) {
    HighsCutPool& pool = cutpools[c.pool];
    const HighsInt numChosen = cutset.numCuts();
    if (!chosen && numCompared > 4 * (int64_t{numCol} + selectednnz)) {
      chosen.reset(new ChosenCuts(numCol));
      for (HighsInt i = 0; i != numChosen; ++i)
        chosen->add(cutpools[cutset.cutpools[i]], cutset.cutindices[i]);
    }
    // The entries of the candidate and of an average chosen cut
    const int64_t numEntries = pool.getRowLength(c.cut) +
                               selectednnz / std::max(numChosen, HighsInt{1});
    // The candidate can be parallel to one of the first, so go through as many
    // cuts one by one as take the work of the columns
    HighsInt numFirst = numChosen;
    if (chosen)
      numFirst = static_cast<HighsInt>(std::min(
          int64_t{numChosen}, 1 + chosen->numShared(pool, c.cut) / numEntries));
    bool discard = false;
    double maxpar = 0.1;
    HighsInt i = 0;
    while (i != numFirst && !discard) {
      // Warning: This assumes the cuts in the pool are not changing during,
      // this query, i.e., the worker's pool and the global pool.
      // Currently safe, but doesn't generalise to all designs.
      discard = cutpools[cutset.cutpools[i]].getParallelism(
                    cutset.cutindices[i], c.cut, pool) > maxpar;
      ++i;
    }
    numCompared += i * numEntries;
    if (!discard && i != numChosen)
      discard = chosen->anyParallel(pool, c.cut, maxpar);

    if (discard) continue;

    // a cut of the shared pool gets its age at the next sync
    pool.cutAddedToLp(c.cut, c.pool != index_);
    cutset.cutindices.push_back(c.cut);
    cutset.cutpools.push_back(c.pool);
    selectednnz += pool.getRowLength(c.cut);
    if (chosen) chosen->add(pool, c.cut);
  }

  cutset.resize(selectednnz);

  HighsInt offset = origselectednnz;
  for (HighsInt i = orignumcuts; i != cutset.numCuts(); ++i) {
    const HighsCutPool& pool = cutpools[cutset.cutpools[i]];
    HighsInt len;
    const HighsInt* inds;
    const double* vals;
    pool.getCut(cutset.cutindices[i], len, inds, vals);
    cutset.ARstart_[i] = offset;
    cutset.upper_[i] = pool.rhs_[cutset.cutindices[i]];
    std::copy(inds, inds + len, cutset.ARindex_.begin() + offset);
    std::copy(vals, vals + len, cutset.ARvalue_.begin() + offset);
    offset += len;
  }

  assert((HighsInt)propRows.size() == numPropRows);
  cutset.ARstart_[cutset.numCuts()] = offset;
}

void HighsCutPool::separateLpCutsAfterRestart(HighsCutSet& cutset) {
  // should only be called after a restart with a fresh row matrix right now
  assert(matrix_.getNumDelRows() == 0);
  HighsInt numcuts = matrix_.getNumRows();

  cutset.cutindices.resize(numcuts);
  cutset.cutpools.resize(numcuts, index_);
  std::iota(cutset.cutindices.begin(), cutset.cutindices.end(), 0);
  cutset.resize(matrix_.nonzeroCapacity());

  HighsInt offset = 0;
  const HighsInt* ARindex = matrix_.getARindex();
  const double* ARvalue = matrix_.getARvalue();
  for (HighsInt i = 0; i != cutset.numCuts(); ++i) {
    --ageDistribution[ages_[i]];
    ++numLpCuts;
    movePropRow(i, ages_[i], -1);
    numLps_[i] = 1;
    ages_[i] = -1;
    cutset.ARstart_[i] = offset;
    HighsInt cut = cutset.cutindices[i];
    HighsInt start = matrix_.getRowStart(cut);
    HighsInt end = matrix_.getRowEnd(cut);
    cutset.upper_[i] = rhs_[cut];

    for (HighsInt j = start; j != end; ++j) {
      assert(offset < (HighsInt)matrix_.nonzeroCapacity());
      cutset.ARvalue_[offset] = ARvalue[j];
      cutset.ARindex_[offset] = ARindex[j];
      ++offset;
    }
  }

  cutset.ARstart_[cutset.numCuts()] = offset;

  assert((HighsInt)propRows.size() == numPropRows);
}

HighsCutPool::CutKey HighsCutPool::sortCut(
    HighsInt* Rindex, double* Rvalue, HighsInt Rlen,
    std::vector<std::pair<HighsInt, double>>& buffer) {
  buffer.resize(Rlen);

  // compute 1/||a|| for the cut
  // as it is only computed once
  double norm = 0.0;
  double maxabscoef = 0.0;
  for (HighsInt i = 0; i != Rlen; ++i) {
    norm += Rvalue[i] * Rvalue[i];
    maxabscoef = std::max(maxabscoef, std::abs(Rvalue[i]));
    buffer[i].first = Rindex[i];
    buffer[i].second = Rvalue[i];
  }
  pdqsort_branchless(
      buffer.begin(), buffer.end(),
      [](const std::pair<HighsInt, double>& a,
         const std::pair<HighsInt, double>& b) { return a.first < b.first; });
  for (HighsInt i = 0; i != Rlen; ++i) {
    Rindex[i] = buffer[i].first;
    Rvalue[i] = buffer[i].second;
  }
  return CutKey{compute_cut_hash(Rindex, Rvalue, maxabscoef, Rlen),
                1.0 / double(sqrt(norm)), maxabscoef};
}

bool HighsCutPool::sameCut(const CutKey& key, const std::vector<HighsInt>& inds,
                           const std::vector<double>& vals,
                           const CutKey& otherKey,
                           const std::vector<HighsInt>& otherInds,
                           const std::vector<double>& otherVals) {
  if (key.hash != otherKey.hash || inds != otherInds) return false;
  double dotprod = 0.0;
  for (size_t i = 0; i != inds.size(); ++i) dotprod += otherVals[i] * vals[i];
  return dotprod * key.normalization * otherKey.normalization >= 1 - 1e-6;
}

bool HighsCutPool::hasCut(const HighsMipSolver& mipsolver, const CutKey& key,
                          const HighsInt* Rindex, const double* Rvalue,
                          HighsInt Rlen, double rhs,
                          std::pair<HighsInt, HighsInt>* duplicate) const {
  // Warning: This global duplicate check assumes the global pool doesn't
  // have cuts added or deleted during time when local pools can add a cut.
  HighsInt dupSlot = -1;
  const HighsCutPool& globalPool = mipsolver.mipdata_->getCutPool();
  if (this != &globalPool &&
      globalPool.isDuplicate(key.hash, key.normalization, Rindex, Rvalue, Rlen,
                             rhs, &dupSlot)) {
    if (duplicate) *duplicate = std::make_pair(HighsInt{0}, dupSlot);
    return true;
  }
  if (isDuplicate(key.hash, key.normalization, Rindex, Rvalue, Rlen, rhs,
                  &dupSlot)) {
    if (duplicate) *duplicate = std::make_pair(index_, dupSlot);
    return true;
  }
  return false;
}

HighsInt HighsCutPool::addCut(const HighsMipSolver& mipsolver, HighsInt* Rindex,
                              double* Rvalue, HighsInt Rlen, double rhs,
                              bool integral, bool propagate,
                              bool extractCliques, bool isConflict,
                              std::pair<HighsInt, HighsInt>* duplicate) {
  const CutKey key = sortCut(Rindex, Rvalue, Rlen, sortBuffer);
  return addSortedCut(mipsolver, key, Rindex, Rvalue, Rlen, rhs, integral,
                      propagate, extractCliques, isConflict, duplicate);
}

HighsInt HighsCutPool::addSortedCut(const HighsMipSolver& mipsolver,
                                    const CutKey& key, HighsInt* Rindex,
                                    double* Rvalue, HighsInt Rlen, double rhs,
                                    bool integral, bool propagate,
                                    bool extractCliques, bool isConflict,
                                    std::pair<HighsInt, HighsInt>* duplicate) {
  mipsolver.mipdata_->debugSolution.checkCut(Rindex, Rvalue, Rlen, rhs);
  if (mipsolver.cut_log_ && source)
    mipsolver.cut_log_->add(mipsolver, *this, isConflict ? "conflict" : source,
                            Rindex, Rvalue, Rlen, rhs);

  if (hasCut(mipsolver, key, Rindex, Rvalue, Rlen, rhs, duplicate)) return -1;

  // if (Rlen > 0.15 * matrix_.numCols())
  //   printf("cut with len %d not propagated\n", Rlen);
  if (propagate) {
    HighsInt newPropNzs = numPropNzs + Rlen;

    double avgModelNzs = mipsolver.numNonzero() / (double)mipsolver.numRow();

    double newAvgPropNzs = newPropNzs / (double)(numPropRows + 1);

    constexpr double alpha = 2.0;
    if (isConflict) {
      // for conflicts we allow an increased average propagation density
      if (newAvgPropNzs > std::max(alpha * avgModelNzs, minDensityLim)) {
        propagate = false;
      } else {
        ++numPropRows;
        numPropNzs = newPropNzs;
      }
    } else {
      // for cuts we do not want to accept any dense cuts and don't use the
      // average but its actual length
      if (Rlen >= std::max(alpha * avgModelNzs, minDensityLim)) {
        propagate = false;
      } else {
        ++numPropRows;
        numPropNzs = newPropNzs;
      }
    }
  }

  // if we have more than twice the number of nonzeros of the model in use for
  // propagation we stop propagating the rows with the highest age
  HighsInt propRowExcessNzs = numPropNzs - 2 * mipsolver.numNonzero();
  if (propRowExcessNzs > 0) {
    auto it = propRows.begin();

    while (propRowExcessNzs > 0 && it != propRows.end()) {
      HighsInt len = getRowLength(-it->second);
      propRowExcessNzs -= len;
      numPropNzs -= len;
      --numPropRows;
      ++it;
    }

    for (auto i = propRows.begin(); i != it; ++i) {
      HighsInt row = -i->second;
      matrix_.unlinkColumns(row);
      for (HighsDomain::CutpoolPropagation* propagationdomain :
           propagationDomains)
        propagationdomain->cutDeleted(row, true);
    }

    propRows.erase(propRows.begin(), it);
  }

  // if no such cut exists we append the new cut
  HighsInt rowindex = matrix_.addRow(Rindex, Rvalue, Rlen, propagate);
  hashToCutMap.emplace(key.hash, rowindex);

  if (rowindex == int(rhs_.size())) {
    rhs_.resize(rowindex + 1);
    ages_.resize(rowindex + 1);
    numLps_.resize(rowindex + 1);
    ageResetWhileLocked_.resize(rowindex + 1);
    hasSynced_.resize(rowindex + 1);
    rownormalization_.resize(rowindex + 1);
    maxabscoef_.resize(rowindex + 1);
    rowintegral.resize(rowindex + 1);
    isConflict_.resize(rowindex + 1);
    hash_.resize(rowindex + 1);
    ids_.resize(rowindex + 1);
    copies_.resize(rowindex + 1);
  }
  const bool mapIds = mipsolver.options_mip_->mip_warm_install &&
                      this == &mipsolver.mipdata_->getCutPool();
  if (mapIds) {
    // the slot's earlier cut, if any, can no longer be found by its ids
    if (rowindex < (HighsInt)aliases_.size()) {
      slotOfId_.erase(ids_[rowindex]);
      for (uint64_t id : aliases_[rowindex]) slotOfId_.erase(id);
      aliases_[rowindex].clear();
    }
  }

  // set the right hand side and reset the age
  rhs_[rowindex] = rhs;
  ages_[rowindex] = std::max(HighsInt{0}, agelim_ - 5);
  ++ageDistribution[ages_[rowindex]];
  rowintegral[rowindex] = integral;
  isConflict_[rowindex] = isConflict;
  hash_[rowindex] = key.hash;
  ids_[rowindex] = HighsLpRelaxation::takeRowIds(1);
  copies_[rowindex].reset();
  if (mapIds)
    slotOfId_.insert(ids_[rowindex], std::make_pair(rowindex, ids_[rowindex]));
  numLps_[rowindex] = 0;
  ageResetWhileLocked_[rowindex].store(0, std::memory_order_relaxed);
  hasSynced_[rowindex] = false;
  if (propagate) propRows.insert(propKey(rowindex, ages_[rowindex]));
  assert((HighsInt)propRows.size() == numPropRows);

  rownormalization_[rowindex] = key.normalization;
  maxabscoef_[rowindex] = key.maxabscoef;

  // printf("density: %.2f%%\n", 100.0 * Rlen / (double)matrix_.numCols());
  for (HighsDomain::CutpoolPropagation* propagationdomain : propagationDomains)
    propagationdomain->cutAdded(rowindex, propagate);

  if (extractCliques && this == &mipsolver.mipdata_->getCutPool()) {
    // if this is the global cutpool extract cliques from the cut
    if (Rlen <= 100)
      mipsolver.mipdata_->cliquetable.extractCliquesFromCut(mipsolver, Rindex,
                                                            Rvalue, Rlen, rhs);
  }

  return rowindex;
}

std::shared_ptr<const HighsCutCopy> HighsCutPool::copyCut(HighsInt cut) const {
  std::shared_ptr<const HighsCutCopy> shared = std::atomic_load(&copies_[cut]);
  if (shared) return shared;
  HighsInt len;
  const HighsInt* inds;
  const double* vals;
  getCut(cut, len, inds, vals);
  const std::shared_ptr<const HighsCutCopy> copy(
      new HighsCutCopy{std::vector<HighsInt>(inds, inds + len),
                       std::vector<double>(vals, vals + len), rhs_[cut],
                       cutIsIntegral(cut), cutIsConflict(cut)});
  // another worker's copy, if it came first
  if (std::atomic_compare_exchange_strong(&copies_[cut], &shared, copy))
    return copy;
  return shared;
}

void HighsCutPool::setAge(HighsInt cut, HighsInt age) {
  if (ages_[cut] == age) return;
  movePropRow(cut, ages_[cut], age);
  if (ages_[cut] < 0)
    --numLpCuts;
  else
    --ageDistribution[ages_[cut]];
  if (age < 0)
    ++numLpCuts;
  else
    ++ageDistribution[age];
  ages_[cut] = age;
}

void HighsCutPool::beginSync() {
  // Adding a cut can take the oldest ones out of propagation, so the ages have
  // to show first what the workers did with the cuts since the last sync
  const HighsInt numRows = matrix_.getNumRows();
  for (HighsInt i = 0; i != numRows; ++i) {
    if (rhs_[i] == kHighsInf) continue;
    if (numLps_[i] > 0)
      setAge(i, -1);
    else if (ages_[i] < 0 ||
             ageResetWhileLocked_[i].load(std::memory_order_relaxed) == 1)
      setAge(i, 0);
    ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
  }
}

void HighsCutPool::endSync() {
  // a cut that has propagated since it was added has the age 0 and keeps it
  for (HighsInt cut : syncedCuts_)
    if (ages_[cut] == 1) setAge(cut, std::max(HighsInt{0}, agelim_ - 5));
  syncedCuts_.clear();
}

void HighsCutPool::syncCutPool(const HighsMipSolver& mipsolver,
                               HighsCutPool& syncpool) {
  HighsInt cutIndexEnd = matrix_.getNumRows();
  std::vector<HighsInt> idxs;
  std::vector<double> vals;

  for (HighsInt i = 0; i != cutIndexEnd; ++i) {
    // Only sync cuts in the LP that are not already synced
    if ((numLps_[i] > 0 ||
         ageResetWhileLocked_[i].load(std::memory_order_relaxed) == 1) &&
        !hasSynced_[i]) {
      HighsInt Rlen;
      const HighsInt* Rindex;
      const double* Rvalue;
      getCut(i, Rlen, Rindex, Rvalue);
      // copy cut into something mutable (addCut reorders so can't take const)
      idxs.assign(Rindex, Rindex + Rlen);
      vals.assign(Rvalue, Rvalue + Rlen);
      std::pair<HighsInt, HighsInt> duplicate(-1, -1);
      HighsInt synced =
          syncpool.addCut(mipsolver, idxs.data(), vals.data(), Rlen, rhs_[i],
                          rowintegral[i], true, true, false, &duplicate);
      if (synced != -1) {
        // The copy of a conflict cut needs the same slack in propagation. It is
        // marked here and not by addCut, which would also let denser cuts
        // propagate. A cut that syncpool already has keeps its own mark
        syncpool.isConflict_[synced] = isConflict_[i];
        // The usual age of a new cut is high. Until the sync ends the cut is
        // young, so that the next ones don't take it out of propagation
        if (syncpool.ages_[synced] > 0) syncpool.setAge(synced, 1);
        syncpool.syncedCuts_.push_back(synced);
      } else {
        synced = duplicate.second;
      }
      // a node stashed with this worker's cut finds the global copy by its id
      if (synced != -1 && mipsolver.options_mip_->mip_warm_install) {
        if ((HighsInt)syncpool.aliases_.size() <= synced)
          syncpool.aliases_.resize(synced + 1);
        syncpool.aliases_[synced].push_back(ids_[i]);
        syncpool.slotOfId_.insert(ids_[i],
                                  std::make_pair(synced, syncpool.ids_[synced]));
      }
      hasSynced_[i] = true;
    }
  }

  assert((HighsInt)propRows.size() == numPropRows);
}