/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HPresolve.h"
#include "presolve/HPresolveUtils.h"

namespace presolve {

HPresolve::Result HPresolve::sparsify(HighsPostsolveStack& postsolve_stack) {
  assert(!may_require_basis_postsolve_);
  assert(allow_rule_[kPresolveRuleSparsify]);
  std::vector<HighsPostsolveStack::Nonzero> sparsifyRows;
  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleSparsify);
  HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
  HPRESOLVE_CHECKED_CALL(removeDoubletonEquations(postsolve_stack));
  std::vector<HighsInt> tmpEquations;
  tmpEquations.reserve(equations.size());

  const double minNonzeroVal = std::sqrt(primal_feastol);

  // whether adding scale times the equation leaves a coefficient that
  // addToMatrix takes as zero. a coefficient that is only small would stay in
  // the row, and its column would then have to make up for rounding errors
  auto cancels = [&](HighsInt pos, HighsInt eqPos, double scale) {
    // the row gets its old unit back before the equation is added
    scale *= rowUnit[Arow[pos]];
    const Coefficient coef = getRestoredCoefficient(pos);
    const double error = errorOfMultiple(eqPos, scale);
    const HighsCDouble val = unroundedMultiple(scale, Avalue[eqPos], error);
    return isCancelled(static_cast<double>(coef.first + val), Arow[pos],
                       Acol[eqPos],
                       errorOfSum(coef.first, coef.second, val, error));
  };

  // whether the rounding error of a large side of the equation would be too
  // much for the row. the row would lose digits of its own side
  auto losesSide = [&](HighsInt eqrow, HighsInt row, double scale) {
    return sideError(eqrow) * std::abs(scale) * rowUnit[row] >
           rowTolerance(row);
  };

  // whether adding scale times the equation leaves an integer column with a
  // coefficient so small that the rounding error of the sides can move a bound
  // of the column past an integer. the sides can almost cancel as well, and
  // then only rowMagnitude still tells how large that error is. what is left of
  // a coefficient that cancels is dropped, so its term adds to the error
  auto magnifiesSideError = [&](HighsInt eqrow, HighsInt row, double scale) {
    const double rowError = sideError(row);
    const double eqError = std::abs(scale) * sideError(eqrow);
    double dropped = 0.0;
    for (HighsInt eqPos : rowpositions) {
      const HighsInt pos = findNonzero(row, Acol[eqPos]);
      if (pos != -1 && cancels(pos, eqPos, scale))
        dropped += std::abs(Avalue[pos] + scale * Avalue[eqPos]) *
                   largestValue(Acol[eqPos]);
    }
    const double error = std::max(rowError, eqError) + dropped;
    for (HighsInt eqPos : rowpositions) {
      if (model->integrality_[Acol[eqPos]] == HighsVarType::kContinuous)
        continue;
      double val = scale * Avalue[eqPos];
      const HighsInt pos = findNonzero(row, Acol[eqPos]);
      if (pos != -1) {
        if (cancels(pos, eqPos, scale)) continue;
        val += Avalue[pos];
      }
      if (error > primal_feastol * std::abs(val)) return true;
    }
    // the other columns of the row keep their coefficients, so they are only
    // worse off if the equation has the larger error, or a term is dropped
    if (eqError <= rowError && dropped == 0.0) return false;
    for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
      const HighsInt col = nonzero.index();
      if (model->integrality_[col] == HighsVarType::kContinuous ||
          error <= primal_feastol * std::abs(nonzero.value()))
        continue;
      if (std::none_of(rowpositions.begin(), rowpositions.end(),
                       [&](HighsInt eqPos) { return Acol[eqPos] == col; }))
        return true;
    }
    return false;
  };

  // whether adding scale times the equation leaves a coefficient that isn't
  // accurate. the scale is a ratio of coefficients that cancel, and as a double
  // it is rounded: 49 times the double next to 1 / 49 isn't 1. the row step is
  // the one with the ratio itself. so a column cancels without an error if its
  // coefficients are exact and have exactly the same ratio. all others count
  // the rounding of the scale
  auto losesAccuracy = [&](HighsInt row, double scale) {
    if (mipsolver == nullptr) return false;
    scale *= rowUnit[row];
    double rowPivot = 0.0;
    double eqPivot = 0.0;
    auto cancelsExactly = [&](HighsInt eqPos) {
      const HighsInt pos = findNonzero(row, Acol[eqPos]);
      if (pos == -1) return false;
      const Coefficient old = getRestoredCoefficient(pos);
      const double val = Avalue[eqPos];
      if (!areExact(old.first, old.second, val, Aerror[eqPos]) ||
          std::abs(old.first + scale * val) >
              kCoefficientError * std::abs(old.first))
        return false;
      if (eqPivot == 0.0) {
        rowPivot = old.first;
        eqPivot = val;
      }
      return static_cast<double>(HighsCDouble(old.first) * eqPivot -
                                 HighsCDouble(rowPivot) * val) == 0.0;
    };
    return std::any_of(
        rowpositions.begin(), rowpositions.end(), [&](HighsInt eqPos) {
          if (cancelsExactly(eqPos)) return false;
          const double error = errorOfMultiple(eqPos, scale);
          return !staysAccurate(
              row, Acol[eqPos],
              unroundedMultiple(scale, Avalue[eqPos], error), error);
        });
  };

  for (const auto& eq : equations) tmpEquations.emplace_back(eq.second);
  for (HighsInt eqrow : tmpEquations) {
    if (rowDeleted[eqrow]) continue;
    HPRESOLVE_CHECKED_CALL(checkTimeLimit());

    assert(!rowDeleted[eqrow]);
    assert(isEquation(eqrow));

    // a row plus a multiple of a cut row is weaker once the cut row is gone
    if (isCutRow(eqrow)) continue;

    storeRow(eqrow);

    HighsInt sparsestCol = -1;
    HighsInt secondSparsestCol = -1;
    HighsInt sparsestColLen = kHighsIInf;
    HighsInt secondSparsestColLen = kHighsIInf;
    for (HighsInt nzPos : rowpositions) {
      HighsInt col = Acol[nzPos];
      if (colsize[col] < sparsestColLen) {
        secondSparsestCol = sparsestCol;
        secondSparsestColLen = sparsestColLen;
        sparsestCol = col;
        sparsestColLen = colsize[col];
      } else if (colsize[col] < secondSparsestColLen) {
        secondSparsestCol = col;
        secondSparsestColLen = colsize[col];
      }
    }

    assert(sparsestCol != -1 && secondSparsestCol != -1);
    assert(colsize[sparsestCol] <= colsize[secondSparsestCol]);

    std::map<double, HighsInt> possibleScales;
    sparsifyRows.clear();

    for (HighsInt coliter = colhead[sparsestCol]; coliter != -1;
         coliter = Anext[coliter]) {
      HighsInt candRow = Arow[coliter];
      if (candRow == eqrow) continue;

      possibleScales.clear();

      HighsInt misses = 0;
      // allow no fillin if a completely continuous row is used to cancel a
      // row that has integers as there are instances where this leads to a
      // huge deterioration of cut performance
      HighsInt maxMisses = 1;
      if (rowsizeInteger[eqrow] == 0 && rowsizeInteger[candRow] != 0)
        --maxMisses;
      for (HighsInt eqPos : rowpositions) {
        const HighsInt eqCol = Acol[eqPos];
        HighsInt nzPos = coliter;
        if (eqCol != sparsestCol) {
          nzPos = findNonzero(candRow, eqCol);
          if (nzPos == -1) {
            if (model->integrality_[eqCol] == HighsVarType::kInteger &&
                model->col_upper_[eqCol] - model->col_lower_[eqCol] > 1.5) {
              // do not allow fillin of general integers
              misses = 2;
              break;
            }
            ++misses;
            if (misses > maxMisses) break;
            continue;
          }
        }

        double scale = -Avalue[nzPos] / Avalue[eqPos];
        if (std::abs(scale) > 1e3) continue;

        double scaleTolerance = minNonzeroVal / std::abs(Avalue[eqPos]);
        auto it = possibleScales.lower_bound(scale - scaleTolerance);
        if (it != possibleScales.end() &&
            std::abs(it->first - scale) <= scaleTolerance) {
          // there already is a scale that is very close and could produce
          // a matrix value for this nonzero that is below the allowed
          // threshold. Therefore we check if the matrix value is small enough
          // for this nonzero to be deleted, in which case the number of
          // deleted nonzeros for the other scale is increased. If it is not
          // small enough we do not use this scale or the other one because
          // such small matrix values may lead to numerical troubles.

          // scale is already marked to be numerically bad
          if (it->second == -1) continue;

          if (cancels(nzPos, eqPos, it->first))
            it->second += 1;
          else
            it->second = -1;
        } else
          possibleScales.emplace(scale, 1);
      }

      if (misses > maxMisses || possibleScales.empty()) continue;

      HighsInt numCancel = 0;
      double scale = 0.0;

      for (const auto& s : possibleScales) {
        if (s.second <= misses) continue;

        if (s.second > numCancel ||
            (s.second == numCancel && std::abs(s.first) < std::abs(scale))) {
          scale = s.first;
          numCancel = s.second;
        }
      }

      assert(scale != 0.0 || numCancel == 0);

      // cancels at least one nonzero if the scale cancels more than there is
      // fillin
      if (numCancel > misses && !losesSide(eqrow, candRow, scale))
        sparsifyRows.emplace_back(candRow, scale);
    }

    if (model->integrality_[sparsestCol] != HighsVarType::kInteger ||
        (model->col_upper_[sparsestCol] - model->col_lower_[sparsestCol]) <
            1.5) {
      // now check for rows which do not contain the sparsest column but all
      // other columns by scanning the second sparsest column
      for (HighsInt coliter = colhead[secondSparsestCol]; coliter != -1;
           coliter = Anext[coliter]) {
        HighsInt candRow = Arow[coliter];
        if (candRow == eqrow) continue;

        if (rowsizeInteger[eqrow] == 0 && rowsizeInteger[candRow] != 0)
          continue;

        HighsInt sparsestColPos = findNonzero(candRow, sparsestCol);

        // if the row has a nonzero for the sparsest column we have already
        // checked it
        if (sparsestColPos != -1) continue;

        possibleScales.clear();
        bool skip = false;
        for (HighsInt eqPos : rowpositions) {
          HighsInt nzPos = coliter;
          if (Acol[eqPos] != secondSparsestCol) {
            nzPos = findNonzero(candRow, Acol[eqPos]);
            // we already have a miss for the sparsest column, so with another
            // one we want to skip the row
            skip = nzPos == -1;
            if (skip) break;
          }

          double scale = -Avalue[nzPos] / Avalue[eqPos];
          if (std::abs(scale) > 1e3) continue;

          double scaleTolerance = minNonzeroVal / std::abs(Avalue[eqPos]);
          auto it = possibleScales.lower_bound(scale - scaleTolerance);
          if (it != possibleScales.end() &&
              std::abs(it->first - scale) <= scaleTolerance) {
            // there already is a scale that is very close and could produce
            // a matrix value for this nonzero that is below the allowed
            // threshold. Therefore we check if the matrix value is small
            // enough for this nonzero to be deleted, in which case the number
            // of deleted nonzeros for the other scale is increased. If it is
            // not small enough we do not use this scale or the other one
            // because such small matrix values may lead to numerical
            // troubles.

            // scale is already marked to be numerically bad
            if (it->second == -1) continue;

            if (cancels(nzPos, eqPos, it->first)) {
              it->second += 1;
            } else {
              // mark scale to be numerically bad
              it->second = -1;
              continue;
            }
          } else
            possibleScales.emplace(scale, 1);
        }

        if (skip || possibleScales.empty()) continue;

        HighsInt numCancel = 0;
        double scale = 0.0;

        for (const auto& s : possibleScales) {
          if (s.second <= 1) continue;
          if (s.second > numCancel ||
              (s.second == numCancel && std::abs(s.first) < std::abs(scale))) {
            scale = s.first;
            numCancel = s.second;
          }
        }

        assert(scale != 0.0 || numCancel == 0);

        // cancels at least one nonzero if the scale cancels more than there
        // is fillin
        if (numCancel > 1 && !losesSide(eqrow, candRow, scale))
          sparsifyRows.emplace_back(candRow, scale);
      }
    }

    sparsifyRows.erase(
        std::remove_if(sparsifyRows.begin(), sparsifyRows.end(),
                       [&](const HighsPostsolveStack::Nonzero& sparsifyRow) {
                         return magnifiesSideError(eqrow, sparsifyRow.index,
                                                   sparsifyRow.value) ||
                                losesAccuracy(sparsifyRow.index,
                                              sparsifyRow.value);
                       }),
        sparsifyRows.end());
    if (sparsifyRows.empty()) continue;

    for (auto& sparsifyRow : sparsifyRows)
      sparsifyRow.value *= restoreUnit(sparsifyRow.index);
    postsolve_stack.equalityRowAdditions(eqrow, getStoredRow(), sparsifyRows);
    double rhs = model->row_lower_[eqrow];
    for (const auto& sparsifyRow : sparsifyRows) {
      HighsInt row = sparsifyRow.index;
      double scale = sparsifyRow.value;

      addToRowLower(row, static_cast<HighsCDouble>(scale) * rhs);
      addToRowUpper(row, static_cast<HighsCDouble>(scale) * rhs);
      increaseRowMagnitude(row, scale * rowMagnitude[eqrow], rowRounded[eqrow]);
      inheritLostTerms(row, eqrow, scale);

      for (HighsInt pos : rowpositions) {
        const double error = errorOfMultiple(pos, scale);
        addToMatrix(row, Acol[pos],
                    unroundedMultiple(scale, Avalue[pos], error), error);
      }

      reinsertEquation(row);
    }

    HPRESOLVE_CHECKED_CALL(checkLimits(postsolve_stack));
    HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
    HPRESOLVE_CHECKED_CALL(removeDoubletonEquations(postsolve_stack));
  }

  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleSparsify);

  return Result::kOk;
}

}  // namespace presolve
