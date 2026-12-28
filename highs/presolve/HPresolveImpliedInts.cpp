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

HPresolve::StatusResult HPresolve::isImpliedIntegral(HighsInt col) {
  // check if the integer constraint on a variable is implied by the model
  assert(model->integrality_[col] == HighsVarType::kInteger);

  bool runDualDetection = true;

  for (const HighsSliceNonzero& nz : getColumnVector(col)) {
    // if not all other columns are integer, skip row and also do not try the
    // dual detection in the second loop as it must hold for all rows
    if (rowsize[nz.index()] < 2 ||
        rowsizeInteger[nz.index()] < rowsize[nz.index()]) {
      runDualDetection = false;
      continue;
    }

    double rowLower = isImpliedEquationAtUpper(nz.index())
                          ? model->row_upper_[nz.index()]
                          : model->row_lower_[nz.index()];

    double rowUpper = isImpliedEquationAtLower(nz.index())
                          ? model->row_lower_[nz.index()]
                          : model->row_upper_[nz.index()];

    if (rowUpper == rowLower) {
      // if there is an equation the dual detection does not need to be tried
      runDualDetection = false;
      double scale = 1.0 / nz.value();

      if (!rowCoefficientsIntegral(nz.index(), scale)) continue;

      // the scale magnifies the rounding error of the side. within that error,
      // the row says neither that the model is infeasible nor that the column
      // is integral
      const double sideFraction = fractionality(rowLower * scale);
      if (sideFraction > roundingTolerance(nz.index(), scale))
        return StatusResult(Result::kPrimalInfeasible);
      if (sideFraction > primal_feastol) continue;

      return StatusResult(true);
    }
  }

  if (!runDualDetection) return StatusResult(false);

  for (const HighsSliceNonzero& nz : getColumnVector(col)) {
    double scale = 1.0 / nz.value();
    // if row coefficients are not integral, variable is not (implied) integral
    if (!rowCoefficientsIntegral(nz.index(), scale)) return StatusResult(false);
    if (model->row_upper_[nz.index()] != kHighsInf) {
      // right-hand side: scale, round down and unscale again
      double rUpper =
          std::abs(nz.value()) *
          std::floor(model->row_upper_[nz.index()] * std::abs(scale) +
                     roundingTolerance(nz.index(), scale));
      // check if modification is large enough
      if (std::abs(model->row_upper_[nz.index()] - rUpper) >
          options->small_matrix_value)
        changeRowUpper(nz.index(), rUpper);
    }
    if (model->row_lower_[nz.index()] != -kHighsInf) {
      // left-hand side: scale, round up and unscale again
      double rLower =
          std::abs(nz.value()) *
          std::ceil(model->row_lower_[nz.index()] * std::abs(scale) -
                    roundingTolerance(nz.index(), scale));
      // check if modification is large enough
      if (std::abs(model->row_lower_[nz.index()] - rLower) >
          options->small_matrix_value)
        changeRowLower(nz.index(), rLower);
    }
  }

  return StatusResult(true);
}

HPresolve::StatusResult HPresolve::isImpliedInteger(HighsInt col) const {
  // check if a continuous variable is implied integer
  assert(model->integrality_[col] == HighsVarType::kContinuous);

  // accept only the error of storing a row side: rounding the column moves its
  // rows by the distance to the integer times its coefficients, and another row
  // can have a larger one. a small coefficient magnifies the error of the row
  // in the column, and there it must stay within the tolerance.
  //
  // the storage error of a large side can exceed the tolerance itself. the MIP
  // solver rounds the sides of a row of integer columns with no more room than
  // that, and would round the two sides of an equation past each other. so no
  // row of the column may move by more than the tolerance
  double maxAbsCoef = 0.0;
  for (const HighsSliceNonzero& nz : getColumnVector(col))
    maxAbsCoef = std::max(maxAbsCoef, std::abs(nz.value()));

  auto sideIsIntegral = [&](HighsInt row, double side, double val) {
    const double scale = 1.0 / val;
    const double error =
        std::max(kHighsMacheps * std::abs(side),
                 rowMagnitude[row] == 0.0 ? 0.0 : sideError(row));
    const double value = side * scale;
    const double fraction = fractionality(value);
    const double miss = std::abs(static_cast<double>(
        HighsCDouble(side) - HighsCDouble(val) * std::round(value)));
    return error * std::abs(scale) <= std::max(primal_feastol, error) &&
           fraction <= primal_feastol &&
           (fraction <= 1e-12 ||
            HighsIntegers::isStorageError(fraction, value)) &&
           miss * std::abs(scale) * maxAbsCoef <= primal_feastol &&
           costBearsMiss(col, val, miss);
  };

  bool runDualDetection = true;

  for (const HighsSliceNonzero& nz : getColumnVector(col)) {
    // if not all other columns are integer, skip row and also do not try the
    // dual detection in the second loop as it must hold for all rows
    if (rowsize[nz.index()] < 2 ||
        rowsizeInteger[nz.index()] + rowsizeImplInt[nz.index()] <
            rowsize[nz.index()] - 1) {
      runDualDetection = false;
      continue;
    }

    double rowLower = isImpliedEquationAtUpper(nz.index())
                          ? model->row_upper_[nz.index()]
                          : model->row_lower_[nz.index()];

    double rowUpper = isImpliedEquationAtLower(nz.index())
                          ? model->row_lower_[nz.index()]
                          : model->row_upper_[nz.index()];

    if (rowUpper == rowLower) {
      // if there is an equation the dual detection does not need to be tried
      runDualDetection = false;
      double scale = 1.0 / nz.value();

      if (!sideIsIntegral(nz.index(), rowLower, nz.value())) continue;

      if (!rowCoefficientsIntegral(nz.index(), scale)) continue;

      return StatusResult(true);
    }
  }

  if (!runDualDetection) return StatusResult(false);

  if ((model->col_lower_[col] != -kHighsInf &&
       fractionality(model->col_lower_[col]) > options->small_matrix_value) ||
      (model->col_upper_[col] != kHighsInf &&
       fractionality(model->col_upper_[col]) > options->small_matrix_value))
    return StatusResult(false);

  for (const HighsSliceNonzero& nz : getColumnVector(col)) {
    double scale = 1.0 / nz.value();
    if (model->row_upper_[nz.index()] != kHighsInf &&
        !sideIsIntegral(nz.index(), model->row_upper_[nz.index()], nz.value()))
      return StatusResult(false);

    if (model->row_lower_[nz.index()] != -kHighsInf &&
        !sideIsIntegral(nz.index(), model->row_lower_[nz.index()], nz.value()))
      return StatusResult(false);

    if (!rowCoefficientsIntegral(nz.index(), scale)) return StatusResult(false);
  }

  return StatusResult(true);
}

bool HPresolve::costBearsMiss(HighsInt col, double val, double miss) const {
  // substituting a column with a small coefficient can leave a cost of 1e10 on
  // this one. then a miss that no row notices changes the objective. the
  // rounding error that the side can have as well doesn't count: rounding the
  // column to the integer takes that away
  return mipsolver == nullptr || miss * std::abs(model->col_cost_[col]) <=
                                     primal_feastol * std::abs(val);
}

void HPresolve::recordImpliedIntegerMiss(HighsInt col) {
  // the value of the column will be taken as the integer that its row gives it
  // within a tolerance. what it misses doesn't shrink with the value, so the
  // rows of the column need room for that however small the value is. they have
  // room for the error of storing their numbers already
  double miss = 0.0;
  bool onlyStored = true;
  for (const HighsSliceNonzero& nz : getColumnVector(col)) {
    const HighsInt row = nz.index();
    if (rowsizeInteger[row] + rowsizeImplInt[row] < rowsize[row] - 1) continue;
    const double val = nz.value();
    if (!rowCoefficientsIntegral(row, 1.0 / val)) continue;
    // what a number of the row misses the closest multiple of val by
    auto missOf = [&](double number) {
      const double multiple = std::round(number / val);
      return std::abs(static_cast<double>(
          (number - static_cast<HighsCDouble>(val) * multiple) / val));
    };
    double rowMiss = kHighsInf;
    for (double side : {model->row_lower_[row], model->row_upper_[row]}) {
      if (std::abs(side) == kHighsInf) continue;
      double sideMiss = missOf(side);
      if (sideMiss > primal_feastol) continue;
      // if presolve has changed the side, it has the rounding error of the
      // largest one that the row had, and the column doesn't miss by that
      if (!HighsIntegers::isStorageError(
              sideMiss, std::max(std::abs(side), rowLargestSide[row]) / val))
        onlyStored = false;
      if (!isShort(side)) sideMiss += kHighsMacheps * std::abs(side / val);
      rowMiss = rowMiss == kHighsInf ? sideMiss : std::max(rowMiss, sideMiss);
    }
    if (rowMiss == kHighsInf) continue;
    // as below, a small part of the error of the side covers it
    rowMiss += 0.05 * kHighsTiny * rowMagnitude[row] / std::abs(val);
    // the other coefficients can miss a multiple by the error of storing them
    for (const HighsSliceNonzero& other : getRowVector(row))
      if (other.index() != col)
        rowMiss += missOf(other.value()) * largestValue(other.index());
    miss = std::max(miss, rowMiss);
  }
  if (onlyStored) return;
  // singletonRow takes a small part of the error of a row as room, since that
  // is a multiple of the rounding error. the miss has to fit into that part
  miss /= 0.05;
  for (const HighsSliceNonzero& nz : getColumnVector(col))
    increaseRowMagnitude(nz.index(), nz.value() * (miss / kHighsTiny));
}

HPresolve::StatusResult HPresolve::convertImpliedInteger(HighsInt col,
                                                         HighsInt row,
                                                         bool skipInputChecks) {
  // return if column was deleted
  if (colDeleted[col]) return StatusResult(false);

  // return if column is not continuous or cannot be converted to an implied
  // integer
  if (!skipInputChecks) {
    if (model->integrality_[col] != HighsVarType::kContinuous)
      return StatusResult(false);
    StatusResult impliedInteger = isImpliedInteger(col);
    if (!impliedInteger) return impliedInteger;
  }

  recordImpliedIntegerMiss(col);

  // convert to implied integer
  model->integrality_[col] = HighsVarType::kImplicitInteger;

  if (row != -1) {
    // use row index supplied by caller (e.g. singleton)
    ++rowsizeImplInt[row];
  } else {
    // iterate over rows
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      ++rowsizeImplInt[nonzero.index()];
  }

  // Potentially strengthen existing bound using implied bounds
  // If not done then there may be a stronger fractional
  // implied bound for a non-continuous column, which causes
  // errors in rules downstream that assume integrality.
  // changeColBounds will perform rounding
  double newLower = model->col_lower_[col];
  double newUpper = model->col_upper_[col];
  if (implColLower[col] > newLower + primal_feastol)
    newLower = implColLower[col];
  if (implColUpper[col] < newUpper - primal_feastol)
    newUpper = implColUpper[col];
  // round and update bounds
  return StatusResult(changeColBounds(col, newLower, newUpper));
}

HPresolve::Result HPresolve::detectImpliedIntegers() {
  for (HighsInt col = 0; col != model->num_col_; ++col)
    HPRESOLVE_CHECKED_CALL(static_cast<Result>(convertImpliedInteger(col)));
  return Result::kOk;
}

}  // namespace presolve
