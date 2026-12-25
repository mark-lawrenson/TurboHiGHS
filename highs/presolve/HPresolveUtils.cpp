/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HPresolveUtils.h"

#include "mip/HighsCliqueTable.h"

namespace presolve {

PresolveProbingScope::PresolveProbingScope(HighsCliqueTable& cliquetable)
    : cliquetable_(cliquetable) {
  cliquetable_.setinPresolveProbingFlag(true);
}

PresolveProbingScope::~PresolveProbingScope() {
  cliquetable_.setinPresolveProbingFlag(false);
}

SingletonRowResult computeSingletonRowBounds(
    double val, double rowLower, double rowUpper, double colLower,
    double colUpper, double primalFeastol, double redundancyTol,
    bool isIntegral, double& lb, double& ub, bool& lowerTightened,
    bool& upperTightened, double sideError) {
  if (val > 0) {
    if (colUpper * val <= rowUpper + redundancyTol &&
        colLower * val >= rowLower - redundancyTol)
      return SingletonRowResult::kRedundant;
  } else {
    if (colLower * val <= rowUpper + redundancyTol &&
        colUpper * val >= rowLower - redundancyTol)
      return SingletonRowResult::kRedundant;
  }

  double newColUpper = kHighsInf;
  double newColLower = -kHighsInf;
  if (val > 0) {
    if (rowUpper != kHighsInf) newColUpper = rowUpper / val;
    if (rowLower != -kHighsInf) newColLower = rowLower / val;
  } else {
    if (rowUpper != kHighsInf) newColLower = rowUpper / val;
    if (rowLower != -kHighsInf) newColUpper = rowLower / val;
  }

  // use either the primal feasibility tolerance for the bound constraint or
  // for the singleton row including scaling, whichever is tighter.
  const double boundTol = std::max(primalFeastol / std::max(1.0, std::abs(val)),
                                   std::numeric_limits<double>::epsilon());

  // a rounding error in a small coefficient moves the bound by the error
  // divided by the coefficient, so an integer that is this close to the bound
  // and misses the row by at most 1e-9, or the rounding error of its sides if
  // that is larger, must not be cut off. beyond the feasibility tolerance the
  // error gives room for the nearest integer, or a tenth of the error: sideError
  // is a generous bound, and a tenth of it is still several units in the last
  // place of the largest side
  const double integralTol = std::max(
      {boundTol, std::min(1e-9 / std::abs(val), 1e-2),
       std::min(sideError, primalFeastol) / std::abs(val),
       std::min(sideError / std::abs(val), 0.5),
       0.1 * sideError / std::abs(val)});

  // the row is removed, so unless it is redundant, a bound takes its place
  const double tightenTol =
      std::min(boundTol, std::max(redundancyTol / std::abs(val),
                                  std::numeric_limits<double>::epsilon()));
  lowerTightened = newColLower > colLower + tightenTol;
  upperTightened = newColUpper < colUpper - tightenTol;

  if (lowerTightened) {
    if (isIntegral)
      newColLower = std::max(colLower, std::ceil(newColLower - integralTol));
    lowerTightened = newColLower > colLower;
    lb = newColLower;
  } else
    lb = colLower;

  if (upperTightened) {
    if (isIntegral)
      newColUpper = std::min(colUpper, std::floor(newColUpper + integralTol));
    upperTightened = newColUpper < colUpper;
    ub = newColUpper;
  } else
    ub = colUpper;

  // check whether the bounds are equal in tolerances
  if (ub <= lb + primalFeastol) {
    // bounds could be infeasible or equal in tolerances, first check infeasible
    if (ub < lb - std::max(primalFeastol, sideError / std::abs(val)))
      return SingletonRowResult::kPrimalInfeasible;

    // Bounds are equal. To get rid of numerical errors heuristically,
    // we choose the bound that was not tightened, or the midpoint if
    // both where tightened.
    //
    // With reference to #3768, fixing variables by rounding like this
    //
    //    if (ub < lb) ||
    //      (ub > lb &&
    //       (ub - lb) * std::max(std::abs(val), maxAbsColVal) <= primalFeastol)
    // can lead to a feasible MIP being declared infeasible as a
    // near-fixed column removed at a bound moves its rows, and such
    // moves add up
    //
    // Requiring the bound difference to be non-positive cannot be
    // incorrect. It just fixes fewer variables
    //
    // Bounds that are apart stay apart: a column snapped to one bound
    // moves its other rows, and such moves add up
    //
    if (ub < lb) {
      if (lowerTightened && upperTightened) {
        ub = 0.5 * (ub + lb);
        lb = ub;
        lowerTightened = lb > colLower;
        upperTightened = ub < colUpper;
      } else if (lowerTightened) {
        lb = ub;
        lowerTightened = lb > colLower;
      } else {
        ub = lb;
        upperTightened = ub < colUpper;
      }
    }
  }

  return SingletonRowResult::kBoundsTightened;
}

}  // namespace presolve
