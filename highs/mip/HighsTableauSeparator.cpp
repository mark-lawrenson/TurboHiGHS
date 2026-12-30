/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsTableauSeparator.cpp
 */

#include "mip/HighsTableauSeparator.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "../extern/pdqsort/pdqsort.h"
#include "mip/HighsCutGeneration.h"
#include "mip/HighsLpAggregator.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsRowTeam.h"
#include "mip/HighsTransformedLp.h"
#include "mip/HighsWorkClock.h"

struct FractionalInteger {
  double fractionality;
  double row_ep_norm2;
  double score;
  HighsInt basisIndex;
  std::vector<std::pair<HighsInt, double>> row_ep;

  bool operator<(const FractionalInteger& other) const {
    return score > other.score;
  }

  FractionalInteger() = default;

  FractionalInteger(HighsInt basisIndex, double fractionality)
      : fractionality(fractionality), score(-1.0), basisIndex(basisIndex) {}
};

void HighsTableauSeparator::separateLpSolution(HighsLpRelaxation& lpRelaxation,
                                               HighsLpAggregator& lpAggregator,
                                               HighsTransformedLp& transLp,
                                               HighsCutPool& cutpool) {
  cutIds.clear();
  Highs& lpSolver = lpRelaxation.getLpSolver();
  const bool nk = lpRelaxation.hasNodeLpInverse();
  if (!nk && !lpSolver.hasInvert()) return;

  const HighsMipSolver& mip = lpRelaxation.getMipSolver();
  if (cutpool.getNumAvailableCuts() > mip.options_mip_->mip_pool_soft_limit)
    return;

  const HighsInt* basisinds =
      nk ? lpRelaxation.nodeLpBasicVariables()
         : lpRelaxation.getLpSolver().getBasicVariablesArray();
  HighsInt numRow = lpRelaxation.numRows();
  HighsInt numCol = lpRelaxation.numCols();

  HighsCutGeneration cutGen(lpRelaxation, cutpool);

  const HighsSolution& lpSolution = lpRelaxation.getSolution();

  std::vector<FractionalInteger> fractionalBasisvars;
  fractionalBasisvars.reserve(numRow);
  for (HighsInt i = 0; i < numRow; ++i) {
    double my_fractionality;
    if (basisinds[i] >= numCol) {
      HighsInt row = basisinds[i] - numCol;

      if (!lpRelaxation.isRowIntegral(row)) continue;

      my_fractionality = fractionality(lpSolution.row_value[row]);
    } else {
      HighsInt col = basisinds[i];
      if (mip.isColContinuous(col)) continue;

      my_fractionality = fractionality(lpSolution.col_value[col]);
    }

    if (my_fractionality < 1000 * mip.mipdata_->feastol) continue;

    fractionalBasisvars.emplace_back(i, my_fractionality);
  }

  if (fractionalBasisvars.empty()) return;
  int64_t maxTries = 5000 + getNumCalls() * 50 +
                     (mip.mipdata_->total_lp_iterations -
                      mip.mipdata_->heuristic_lp_iterations) /
                         10;
  if (numTries >= maxTries) return;

  maxTries -= numTries;

  maxTries = std::min(
      {maxTries,
       200 + int64_t(0.1 *
                     std::min(numRow,
                              (HighsInt)mip.mipdata_->integral_cols.size()))});

  if ((HighsInt)fractionalBasisvars.size() > maxTries) {
    const double* edgeWt = nk ? lpRelaxation.nodeLpEdgeWeights()
                              : lpRelaxation.getLpSolver().getDualEdgeWeights();
    if (edgeWt) {
      // printf("choosing %ld/%zu with DSE weights\n", maxTries,
      // fractionalBasisvars.size());
      pdqsort(
          fractionalBasisvars.begin(), fractionalBasisvars.end(),
          [&](const FractionalInteger& fracint1,
              const FractionalInteger& fracint2) {
            double score1 = fracint1.fractionality *
                            (1.0 - fracint1.fractionality) /
                            edgeWt[fracint1.basisIndex];
            double score2 = fracint2.fractionality *
                            (1.0 - fracint2.fractionality) /
                            edgeWt[fracint2.basisIndex];
            return std::make_pair(score1, HighsHashHelpers::hash(
                                              numTries + fracint1.basisIndex)) >
                   std::make_pair(score2, HighsHashHelpers::hash(
                                              numTries + fracint2.basisIndex));
          });
    } else {
      // printf("choosing %ld/%zu without DSE weights\n", maxTries,
      // fractionalBasisvars.size());
      pdqsort(
          fractionalBasisvars.begin(), fractionalBasisvars.end(),
          [&](const FractionalInteger& fracint1,
              const FractionalInteger& fracint2) {
            return std::make_pair(
                       fracint1.fractionality,
                       HighsHashHelpers::hash(numTries + fracint1.basisIndex)) >
                   std::make_pair(
                       fracint2.fractionality,
                       HighsHashHelpers::hash(numTries + fracint2.basisIndex));
          });
    }

    fractionalBasisvars.resize(maxTries);
  }

  HVector rowEpBuffer;
  rowEpBuffer.setup(numRow);

  numTries += fractionalBasisvars.size();

  if (nk) {
    std::vector<HighsInt> vars;
    vars.reserve(fractionalBasisvars.size());
    for (const auto& fracvar : fractionalBasisvars)
      vars.push_back(basisinds[fracvar.basisIndex]);
    lpRelaxation.startNodeLpInverseRows(vars);
  }

  for (auto& fracvar : fractionalBasisvars) {
    if (nk)
      lpRelaxation.nextNodeLpInverseRow(rowEpBuffer);
    else if (lpSolver.getBasisInverseRowSparse(fracvar.basisIndex,
                                               rowEpBuffer) != HighsStatus::kOk)
      continue;

    // handled by other separator
    if (rowEpBuffer.count == 1) continue;

    fracvar.row_ep_norm2 = 0.0;
    double minWeight = kHighsInf;
    double maxWeight = 0.0;
    fracvar.row_ep.reserve(rowEpBuffer.count);
    for (HighsInt j = 0; j < rowEpBuffer.count; ++j) {
      HighsInt row = rowEpBuffer.index[j];
      double weight = rowEpBuffer.array[row];
      double maxAbsRowVal = lpRelaxation.getMaxAbsRowVal(row);

      double scaledWeight = maxAbsRowVal * std::abs(weight);
      if (scaledWeight <= mip.mipdata_->feastol) continue;

      minWeight = std::min(minWeight, scaledWeight);
      maxWeight = std::max(maxWeight, scaledWeight);
      fracvar.row_ep_norm2 += scaledWeight * scaledWeight;
      fracvar.row_ep.emplace_back(row, weight);
    }

    if (fracvar.row_ep.size() <= 1) continue;

    if (maxWeight / minWeight <= 1e4) {
      fracvar.score = fracvar.fractionality * (1.0 - fracvar.fractionality) /
                      fracvar.row_ep_norm2;
    }
  }

  fractionalBasisvars.erase(
      std::remove_if(fractionalBasisvars.begin(), fractionalBasisvars.end(),
                     [&](const FractionalInteger& fracInteger) {
                       return fracInteger.score <= mip.mipdata_->feastol;
                     }),
      fractionalBasisvars.end());

  if (fractionalBasisvars.empty()) return;

  pdqsort_branchless(fractionalBasisvars.begin(), fractionalBasisvars.end());
  double bestScore = -1.0;

  HighsInt numCuts = cutpool.getNumCuts();
  const double bestScoreFac[] = {0.0025, 0.01};

  auto tooLong = [&](size_t numNonzeros) {
    return 10 * numNonzeros > 10000 + static_cast<size_t>(mip.numCol());
  };
  // Whether a row of the tableau is certain to be too long. Most are if the LP
  // has long rows, and their first columns show it for a fraction of the work.
  // It isn't worth trying if that takes more than a quarter of the columns at
  // best, nor going on with more than half of them
  const double mostNonzeros = 1000.0 + 0.1 * mip.numCol();
  const double mostCols = 0.5 * numCol;
  auto isSurelyTooLong = [&](const FractionalInteger& fracvar,
                             std::vector<double>& sums) {
    if (mostNonzeros > 0.25 * numCol) return false;
    double work = 0.0;
    double maxTerm = 0.0;
    for (const auto& rowWeight : fracvar.row_ep) {
      work += lpRelaxation.getRowLen(rowWeight.first);
      maxTerm =
          std::max(maxTerm, std::abs(rowWeight.second) *
                                lpRelaxation.getMaxAbsRowVal(rowWeight.first));
    }
    // getCurrentAggregation() keeps an entry above the drop tolerance. The sums
    // here have larger rounding errors
    const double terms = fracvar.row_ep.size() + 1.0;
    const double least = 1.01 * mip.options_mip_->small_matrix_value +
                         1.2e-16 * terms * terms * maxTerm;

    // Take as many columns as are enough if the entries of the LP rows are
    // spread evenly, and then as many as the entries so far ask for
    double endCol = mostNonzeros / (1.0 - std::exp(-work / numCol));
    size_t numNonzeros = 0;
    for (HighsInt from = 0;;) {
      endCol = 1.25 * endCol + 100.0;
      if (!(endCol < mostCols)) return false;
      const HighsInt to = static_cast<HighsInt>(endCol);
      sums.assign(to - from, 0.0);
      for (const auto& rowWeight : fracvar.row_ep) {
        HighsInt len;
        const HighsInt* inds;
        const double* vals;
        lpRelaxation.getRow(rowWeight.first, len, inds, vals);
        HighsInt i = 0;
        // the rows of the model are in the order of their columns
        if (lpRelaxation.isModelRow(rowWeight.first)) {
          i = std::lower_bound(inds, inds + len, from) - inds;
          len = std::lower_bound(inds + i, inds + len, to) - inds;
        }
        for (; i < len; ++i)
          if (inds[i] >= from && inds[i] < to)
            sums[inds[i] - from] += rowWeight.second * vals[i];
      }
      for (const double sum : sums) numNonzeros += std::abs(sum) > least;
      if (tooLong(numNonzeros)) return true;
      from = to;
      endCol = mostNonzeros * to / std::max<double>(numNonzeros, 1.0);
    }
  };

  // The clock has no price of its own for a row of the tableau. Its nonzeros
  // are charged like those of a row that is propagated. This thread is charged
  // for all rows that it tries, also for one that another thread made, so that
  // the clock is the same with help and without
  const HighsInt numRowsToTry =
      static_cast<HighsInt>(std::min(fractionalBasisvars.size(), mostRows()));
  std::vector<int64_t> numRowEntries(numRowsToTry);
  callWork = -HighsWorkClock::read();

  auto makeRow = [&](HighsInt k, bool negation, HighsRowTeam::Work& work) {
    if (negation) {
      work.aggregator.getCurrentAggregation(work.inds, work.vals, work.rhs,
                                            true);
      return true;
    }
    const FractionalInteger& fracvar = fractionalBasisvars[k];
    int64_t numEntries = 0;
    numRowEntries[k] = numEntries;
    if (isSurelyTooLong(fracvar, work.buffer)) return false;

    for (const auto& rowWeight : fracvar.row_ep) {
      work.aggregator.addRow(rowWeight.first, rowWeight.second);
      numEntries += lpRelaxation.getRowLen(rowWeight.first);
    }
    numRowEntries[k] = numEntries;

    const std::vector<HighsInt>& baseRowInds = work.inds;
    const std::vector<double>& baseRowVals = work.vals;
    work.aggregator.getCurrentAggregation(work.inds, work.vals, work.rhs,
                                          false);

    if (tooLong(baseRowInds.size() - fracvar.row_ep.size())) return false;

    HighsInt len = baseRowInds.size();
    if (len > (HighsInt)fracvar.row_ep.size()) {
      double maxAbsVal = 0.0;
      double minAbsVal = kHighsInf;
      for (HighsInt i = 0; i < len; ++i) {
        if (baseRowInds[i] < mip.numCol()) {
          maxAbsVal = std::max(std::abs(baseRowVals[i]), maxAbsVal);
          minAbsVal = std::min(std::abs(baseRowVals[i]), minAbsVal);
        }
      }
      if (maxAbsVal / minAbsVal > 1e6) return false;
    }

    mip.mipdata_->debugSolution.checkRowAggregation(
        lpSolver.getLp(), baseRowInds.data(), baseRowVals.data(),
        baseRowInds.size());
    // once for each of the two signs of the row
    numRowEntries[k] = numEntries + 2 * baseRowInds.size();
    return true;
  };

  auto stop = [&](HighsInt k) {
    const HighsInt numNewCuts = cutpool.getNumCuts() - numCuts;
    // the row before this one gave the first cuts
    if (bestScore == -1.0 && numNewCuts != 0)
      bestScore = fractionalBasisvars[k - 1].score;
    if (numNewCuts >= 1000 || fractionalBasisvars[k].score <
                                  bestScoreFac[numNewCuts >= 50] * bestScore)
      return true;
    cutIds.push_back(HighsLpRelaxation::takeRowIds(0));
    return false;
  };

  HighsRowTeam::Work work(lpAggregator, transLp, cutGen);
  const HighsRowTeam::Session session(rowTeam, pace, numRowsToTry, lpRelaxation,
                                      transLp, cutpool);
  HighsRowTeam::separate(session.team(), numRowsToTry, work, makeRow, false,
                         stop,
                         [&]() { return transLp.getGlobaldom().infeasible(); });
  for (size_t row = 0; row != cutIds.size(); ++row)
    HighsWorkClock::add(HighsWorkClock::kPropagatedEntry, numRowEntries[row]);
  cutIds.push_back(HighsLpRelaxation::takeRowIds(0));
  callWork += HighsWorkClock::read();
}

static size_t placeOf(size_t row) {
  size_t place = 0;
  for (; row != 0; row /= 2) ++place;
  return place;
}

// The best rows are tried first, and most cuts that are added to the LP come
// from the first few: a cut that is nearly parallel to a better one stays out.
// So a call goes down its rows for as long as rows in the same places have
// given as many cuts for their work as whole rounds have. A place counts as
// good until enough of its rows were tried
size_t HighsTableauSeparator::mostRows() const {
  if (numRows == 0) return std::numeric_limits<size_t>::max();
  // The cuts that a row has to give, on average, to be worth its work
  const double least = double(numRoundCuts) / double(roundWork) *
                       double(rowWork) / double(numRows);
  size_t most = 1;
  for (const Places& place : places) {
    if (place.numTaken + 1.0 < least * (place.numTried + 1.0)) break;
    if (&place != &places[0]) most *= 2;
  }
  return most;
}

void HighsTableauSeparator::cutsTaken(const HighsCutPool& cutpool,
                                      const HighsCutSet& cutset) {
  for (HighsInt i = 0; i != cutset.numCuts(); ++i) {
    if (cutset.cutpools[i] != cutpool.index_) continue;
    const auto next =
        std::upper_bound(cutIds.begin(), cutIds.end(),
                         cutpool.getCutId(cutset.cutindices[i]));
    // Other cuts are older or of other separators
    if (next != cutIds.begin() && next != cutIds.end())
      ++places[placeOf(next - cutIds.begin() - 1)].numTaken;
  }
}

void HighsTableauSeparator::roundEnded(int64_t numCuts, int64_t work) {
  if (cutIds.size() > 1) {
    const size_t numTried = cutIds.size() - 1;
    for (size_t row = 0; row != numTried; ++row) ++places[placeOf(row)].numTried;
    numRows += numTried;
    rowWork += callWork;
    numRoundCuts += numCuts;
    roundWork += work;
  }
  cutIds.clear();
}
