/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HPresolve.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

#include "../extern/pdqsort/pdqsort.h"
#include "Highs.h"
#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsSolution.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsImplications.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsObjectiveFunction.h"
#include "mip/MipTimer.h"
#include "presolve/HPresolveInitialSweep.h"
#include "presolve/HPresolveUtils.h"
#include "presolve/HighsColumnMerging.h"
#include "presolve/HighsPostsolveStack.h"
#include "presolve/PresolveTimer.h"
#include "util/HFactor.h"
#include "util/HighsCDouble.h"
#include "util/HighsIntegers.h"
#include "util/HighsLinearSumBounds.h"
#include "util/HighsMemoryAllocation.h"
#include "util/HighsSplay.h"
#include "util/HighsUtils.h"

namespace presolve {

#ifndef NDEBUG
void HPresolve::debugPrintRow(HighsPostsolveStack& postsolve_stack,
                              HighsInt row) {
  printf("(row %" HIGHSINT_FORMAT ") %.15g (impl: %.15g) <= ",
         postsolve_stack.getOrigRowIndex(row), model->row_lower_[row],
         impliedRowBounds.getSumLower(row));

  for (const HighsSliceNonzero& nonzero : getSortedRowVector(row)) {
    // for (HighsInt rowiter = rowhead[row]; rowiter != -1; rowiter =
    // ARnext[rowiter]) {
    char colchar =
        model->integrality_[nonzero.index()] == HighsVarType::kInteger ? 'y'
                                                                       : 'x';
    char signchar = nonzero.value() < 0 ? '-' : '+';
    printf("%c%g %c%" HIGHSINT_FORMAT " ", signchar, std::abs(nonzero.value()),
           colchar, postsolve_stack.getOrigColIndex(nonzero.index()));
  }

  printf("<= %.15g (impl: %.15g)\n", model->row_upper_[row],
         impliedRowBounds.getSumUpper(row));
}
#endif

void HPresolve::setInput(HighsLp& model_, const HighsOptions& options_,
                         const HighsInt presolve_reduction_limit,
                         HighsTimer* timer) {
  this->model = &model_;
  this->options = &options_;
  this->timer = timer;
  // Set up the logic to allow presolve rules
  this->chooseRules();
  // Set up profiling for presolve rules and logging for their effectiveness
  analysis_.setup(this->model, this->options, this->numDeletedRows,
                  this->numDeletedCols, this->timer);
  analysis_.presolveTimerStart(kPresolveClockPresolve);

  if (mipsolver == nullptr) {
    this->primal_feastol = options->primal_feasibility_tolerance;
    model->integrality_.assign(model->num_col_, HighsVarType::kContinuous);
  } else
    this->primal_feastol = options->mip_feasibility_tolerance;

  // Take value passed in as reduction limit, allowing different
  // values to be used for initial presolve, and after restart
  this->reductionLimit =
      presolve_reduction_limit < 0 ? kHighsSize_tInf : presolve_reduction_limit;
  if (options->presolve != kHighsOffString &&
      reductionLimit < kHighsSize_tInf) {
    highsLogDev(options->log_options, HighsLogType::kInfo,
                "HPresolve::setInput reductionLimit = %d\n",
                static_cast<int>(this->reductionLimit));
  }
  // last_reduction_ is used to identify when HPresolve::checkLimits
  // is called for the first time following a reduction
  this->last_reduction_ = 0;
  this->num_check_limits_ = 0;
}

// for MIP presolve
void HPresolve::setInput(HighsMipSolver& mipsolver,
                         const HighsInt presolve_reduction_limit) {
  this->mipsolver = &mipsolver;
  presolveCliqueTable.rebuild(mipsolver.mipdata_->cliquetable);

  probingContingent = 1000;
  probingNumDelCol = 0;
  numProbed = 0;
  numProbes.assign(mipsolver.numCol(), 0);

  if (mipsolver.model_ != &mipsolver.mipdata_->presolvedModel) {
    mipsolver.mipdata_->presolvedModel = *mipsolver.model_;
    // Presolve rounds the numbers that it computes
    mipsolver.mipdata_->presolvedModel.has_rounded_numbers_ = true;
    mipsolver.model_ = &mipsolver.mipdata_->presolvedModel;
  } else {
    mipsolver.mipdata_->presolvedModel.col_lower_ =
        mipsolver.mipdata_->getDomain().col_lower_;
    mipsolver.mipdata_->presolvedModel.col_upper_ =
        mipsolver.mipdata_->getDomain().col_upper_;
  }

  mipsolver.mipdata_->implications.resize(mipsolver.numCol(),
                                          mipsolver.numRow());

  setInput(mipsolver.mipdata_->presolvedModel, *mipsolver.options_mip_,
           presolve_reduction_limit, &mipsolver.timer_);

  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  if (mipdata.aggregatorLosesSymmetry)
    allow_rule_[kPresolveRuleAggregator] = false;
  checkAggregatorSymmetry = mipdata.detectSymmetries && !mipsolver.submip &&
                            mipdata.numRestarts == 0;
}

bool HPresolve::okSetupPresolveDataStructures() {
  // Lambda for resizing the implied bound data
  auto okResizeImpliedBoundData = [&]() {
    PresolveTimerScope timer(analysis_, kPresolveClockSetupResize);
    if (!okResize(colLowerSource, model->num_col_, HighsInt{-1})) return false;
    if (!okResize(colUpperSource, model->num_col_, HighsInt{-1})) return false;
    if (!okResize(implColLower, model->num_col_, -kHighsInf)) return false;
    if (!okResize(implColUpper, model->num_col_, kHighsInf)) return false;
    if (!okResize(colImplSourceByRow, model->num_row_)) return false;
    if (!okResize(implRowDualSourceByCol, model->num_col_)) return false;
    // the initial sweep has set the values of the rows that it leaves
    if (!okResize(rowMagnitude, model->num_row_, 0.0)) return false;
    if (!okResize(rowUnit, model->num_row_, 1.0)) return false;
    if (!okResize(rowShrinkage, model->num_row_, 1.0)) return false;
    if (!okResize(rowLostTerms, model->num_row_, 0.0)) return false;
    for (HighsInt col = static_cast<HighsInt>(costError.size());
         col < model->num_col_; ++col)
      costError.push_back(kCoefficientError * std::abs(model->col_cost_[col]));
    if (!okResize(colLowerError, model->num_col_, 0.0)) return false;
    if (!okResize(colUpperError, model->num_col_, 0.0)) return false;
    if (!okResize(colLowerValueError, model->num_col_, 0.0)) return false;
    if (!okResize(colUpperValueError, model->num_col_, 0.0)) return false;
    // the initial sweep and the last presolve don't tell whether a side that
    // they changed was rounded
    if (!okResize(rowRounded, model->num_row_, HighsBool{false})) return false;
    if (!okResize(rowLargestSide, model->num_row_, 0.0)) return false;
    auto takeAsRounded = [&](size_t numRow) {
      for (size_t row = 0; row != std::min(numRow, rowRounded.size()); ++row)
        rowRounded[row] = rowMagnitude[row] != 0.0;
    };
    takeAsRounded(rowMagnitude.size());
    // one side of a row can be the other one minus or plus a range. it has the
    // rounding error of the larger side then, and a small coefficient magnifies
    // that in its column. integers have no such error, and a sub-MIP can only
    // lose a solution
    if (mipsolver != nullptr && !mipsolver->submip)
      for (HighsInt row = 0; row != model->num_row_; ++row)
        if (isRanged(row) && !isEquation(row) &&
            (fractionality(model->row_lower_[row]) != 0.0 ||
             fractionality(model->row_upper_[row]) != 0.0)) {
          recordSide(row, model->row_lower_[row]);
          recordSide(row, model->row_upper_[row]);
        }
    // after a restart, the rows of the model come first and the cuts follow. the
    // model has fewer rows than before if the LP was refused
    if (mipsolver != nullptr) {
      auto copyPrevious = [](const std::vector<double>& previous,
                             std::vector<double>& values) {
        std::copy_n(previous.begin(), std::min(previous.size(), values.size()),
                    values.begin());
      };
      copyPrevious(mipsolver->mipdata_->presolveMagnitude, rowMagnitude);
      takeAsRounded(mipsolver->mipdata_->presolveMagnitude.size());
      copyPrevious(mipsolver->mipdata_->rowShrinkage, rowShrinkage);
      copyPrevious(mipsolver->mipdata_->costError, costError);
      copyPrevious(mipsolver->mipdata_->colLowerError, colLowerError);
      copyPrevious(mipsolver->mipdata_->colUpperError, colUpperError);
      copyPrevious(mipsolver->mipdata_->colLowerValueError, colLowerValueError);
      copyPrevious(mipsolver->mipdata_->colUpperValueError, colUpperValueError);
    }
    if (!okResize(rowDualLower, model->num_row_, -kHighsInf)) return false;
    if (!okResize(rowDualUpper, model->num_row_, kHighsInf)) return false;
    if (!okResize(implRowDualLower, model->num_row_, -kHighsInf)) return false;
    if (!okResize(implRowDualUpper, model->num_row_, kHighsInf)) return false;
    if (!okResize(rowDualUpperSource, model->num_row_, HighsInt{-1}))
      return false;
    if (!okResize(rowDualLowerSource, model->num_row_, HighsInt{-1}))
      return false;

    for (HighsInt i = 0; i != model->num_row_; ++i) {
      if (model->row_lower_[i] == -kHighsInf) rowDualUpper[i] = 0;
      if (model->row_upper_[i] == kHighsInf) rowDualLower[i] = 0;
    }
    return true;
  };

  // Lambda for setting up the matrix
  auto okSetupMatrix = [&]() {
    PresolveTimerScope timer(analysis_, kPresolveClockSetupToCsc);
    Aerror.clear();
    if (model->a_matrix_.isRowwise()) {
      // Does this even happen?
      assert(model->a_matrix_.isColwise());
      return okFromCSR(model->a_matrix_.value_, model->a_matrix_.index_,
                       model->a_matrix_.start_);
    }
    return okFromCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                     model->a_matrix_.start_);
  };

  // Lambda for resizing the change tracking data
  auto okResizeChangeData = [&]() {
    PresolveTimerScope timer(analysis_, kPresolveClockSetupResize);
    // initialize everything as changed, but do not add all indices
    // since the first thing presolve will do is a scan for easy reductions
    // of each row and column and set the flag of processed columns to false
    // from then on they are added to the vector whenever there are changes
    if (!okResize(changedRowFlag, model->num_row_, uint8_t{1})) return false;
    if (!okResize(rowDeleted, model->num_row_)) return false;
    if (!okReserve(changedRowIndices, model->num_row_)) return false;
    if (!okResize(changedColFlag, model->num_col_, uint8_t{1})) return false;
    if (!okResize(colDeleted, model->num_col_)) return false;
    if (!okReserve(changedColIndices, model->num_col_)) return false;
    if (!okReserve(liftingOpportunities, model->num_row_)) return false;
    if (!okResize(singleEquationChecked, model->num_row_)) return false;
    if (!okResize(colInCheckedEquation, model->num_col_)) return false;
    return true;
  };

  if (!okResizeImpliedBoundData()) return false;
  if (!okSetupMatrix()) return false;

  // numDeletedCols and numDeletedRows are not cumulative through the
  // whole of presolve, but "since the last time the model had no
  // deleted columns or rows" - ie from initialisation here, or from a
  // call to shrinkProblem
  numDeletedCols = 0;
  numDeletedRows = 0;
  // Need to reset current number of deleted rows and columns in logging
  analysis_.resetNumDeleted();

  return okResizeChangeData();
}

void HPresolve::setupSubstitutionOpportunities() {
  for (HighsInt row = 0; row != model->num_row_; ++row) {
    if (!isDualImpliedFree(row)) continue;
    for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
      if (isImpliedFree(nonzero.index()))
        substitutionOpportunities.emplace_back(row, nonzero.index());
    }
  }
}

bool HPresolve::isIntegral(double coef, double scale) const {
  const double val = coef * scale;
  // a coefficient that would be rounded to zero is not integral: its column can
  // have a large value, and that would be left out of the row
  if (std::abs(val) < 0.5) return false;
  // in a MIP, a reduction that takes the coefficients as integers moves the
  // sides or the columns by what rounding changes, and other rows can multiply
  // that. so only the error of storing them is allowed
  const double change = fractionality(val);
  if (mipsolver == nullptr) return change <= options->small_matrix_value;
  if (!HighsIntegers::isStorageError(change, val)) return false;
  // the scale magnifies that error as well. if it can exceed the tolerance, a
  // double of this size doesn't say whether the value is an integer, unless it
  // is a multiple or a quotient of integers
  if (HighsIntegers::isStorageError(primal_feastol, val)) {
    const double divisor = std::round(1.0 / scale);
    return coef == std::floor(coef) &&
           (scale == std::floor(scale) ||
            (HighsIntegers::isStorageError(divisor * scale - 1.0, 1.0) &&
             std::fmod(coef, divisor) == 0.0));
  }
  return true;
}

bool HPresolve::rowCoefficientsIntegral(HighsInt row, double scale) const {
  for (const HighsSliceNonzero& nz : getRowVector(row))
    if (!isIntegral(nz.value(), scale)) return false;

  return true;
}

bool HPresolve::isLowerImplied(HighsInt col) const {
  return isLowerImplied(col, implColLower[col]);
}

bool HPresolve::isLowerImplied(HighsInt col, double implLower) const {
  // checks whether the given implied lower bound on the column implies the
  // column's lower bound. allow only rounding errors: once the bound is
  // dropped, the column can violate it by the difference, and a row with a
  // large coefficient multiplies that
  const double lower = model->col_lower_[col];
  return (lower == -kHighsInf ||
          implLower >=
              lower - std::min(primal_feastol,
                               kHighsTiny * std::max(1.0, std::abs(lower))));
}

bool HPresolve::isLowerStrictlyImplied(HighsInt col, double* tolerance) const {
  return (model->col_lower_[col] == -kHighsInf ||
          implColLower[col] >
              model->col_lower_[col] +
                  (tolerance != nullptr ? *tolerance : primal_feastol));
}

bool HPresolve::isUpperImplied(HighsInt col) const {
  return isUpperImplied(col, implColUpper[col]);
}

bool HPresolve::isUpperImplied(HighsInt col, double implUpper) const {
  // checks whether the given implied upper bound on the column implies the
  // column's upper bound, up to rounding errors as in isLowerImplied
  const double upper = model->col_upper_[col];
  return (upper == kHighsInf ||
          implUpper <=
              upper + std::min(primal_feastol,
                               kHighsTiny * std::max(1.0, std::abs(upper))));
}

bool HPresolve::isUpperStrictlyImplied(HighsInt col, double* tolerance) const {
  return (model->col_upper_[col] == kHighsInf ||
          implColUpper[col] <
              model->col_upper_[col] -
                  (tolerance != nullptr ? *tolerance : primal_feastol));
}

bool HPresolve::isStrictlyImpliedForDual(HighsInt col,
                                         bool isLowerBound) const {
  // checks whether the lower (upper) bound of a column is strictly implied by
  // the rows; then the bound is never active, the reduced cost of the column
  // cannot be positive (negative), and the dual constraint of the column has
  // the side sum_i a_ij y_i >= (<=) c_j. for singleton columns, a bound that
  // is implied up to rounding errors suffices.
  const double bound =
      isLowerBound ? model->col_lower_[col] : model->col_upper_[col];
  double impliedMargin =
      colsize[col] != 1
          ? primal_feastol
          : -std::min(primal_feastol,
                      kHighsTiny * std::max(1.0, std::abs(bound)));
  return isLowerBound ? isLowerStrictlyImplied(col, &impliedMargin)
                      : isUpperStrictlyImplied(col, &impliedMargin);
}

bool HPresolve::isBinary(HighsInt col) const {
  return model->integrality_[col] == HighsVarType::kInteger &&
         model->col_lower_[col] == 0.0 && model->col_upper_[col] == 1.0;
}

bool HPresolve::isImpliedFree(HighsInt col) const {
  return isLowerImplied(col) && isUpperImplied(col);
}

bool HPresolve::isDualImpliedFree(HighsInt row) const {
  return isEquation(row) || isDualImpliedLeq(row) || isDualImpliedGeq(row);
}

bool HPresolve::isDualImpliedLeq(HighsInt row) const {
  return isDualImpliedLeq(row, implRowDualUpper[row]);
}

bool HPresolve::isDualImpliedLeq(HighsInt row, double implUpper) const {
  // checks whether the row has a finite upper bound and the given implied
  // upper bound implies that the row dual is non-positive
  return (model->row_upper_[row] != kHighsInf &&
          implUpper <= rowDualSignTolerance());
}

bool HPresolve::isDualImpliedGeq(HighsInt row) const {
  return isDualImpliedGeq(row, implRowDualLower[row]);
}

bool HPresolve::isDualImpliedGeq(HighsInt row, double implLower) const {
  // checks whether the row has a finite lower bound and the given implied
  // lower bound implies that the row dual is non-negative
  return (model->row_lower_[row] != -kHighsInf &&
          implLower >= -rowDualSignTolerance());
}

void HPresolve::dualImpliedFreeGetRhsAndRowType(
    HighsInt row, double& rhs, HighsPostsolveStack::RowType& rowType,
    bool relaxRowDualBounds) {
  assert(isDualImpliedFree(row));
  if (isEquation(row)) {
    rowType = HighsPostsolveStack::RowType::kEq;
    rhs = model->row_upper_[row];
  } else if (isDualImpliedLeq(row)) {
    rowType = HighsPostsolveStack::RowType::kLeq;
    rhs = model->row_upper_[row];
    if (relaxRowDualBounds) changeRowDualUpper(row, kHighsInf);
  } else {
    rowType = HighsPostsolveStack::RowType::kGeq;
    rhs = model->row_lower_[row];
    if (relaxRowDualBounds) changeRowDualLower(row, -kHighsInf);
  }
}

bool HPresolve::isEquation(HighsInt row) const {
  return (model->row_lower_[row] == model->row_upper_[row]);
}

bool HPresolve::isCutRow(HighsInt row) const {
  return mipsolver != nullptr &&
         mipsolver->mipdata_->postSolveStack.isCutRow(row);
}

bool HPresolve::isModelEquation(HighsInt row) const {
  return isEquation(row) && !isCutRow(row);
}

bool HPresolve::isRanged(HighsInt row) const {
  return (model->row_lower_[row] != -kHighsInf &&
          model->row_upper_[row] != kHighsInf);
}

bool HPresolve::isRedundant(HighsInt row, double sumLower,
                            double sumUpper) const {
  // an empty row has no column left that could satisfy it. it either makes the
  // model infeasible or goes, so allow as much as the test for infeasibility
  const double tolerance =
      rowsize[row] == 0 ? rowTolerance(row) : redundancyTolerance(row);
  return sumLower >= model->row_lower_[row] - tolerance &&
         sumUpper <= model->row_upper_[row] + tolerance;
}

bool HPresolve::isRedundant(HighsInt row) const {
  return isRedundant(row, impliedRowBounds.getSumLower(row),
                     impliedRowBounds.getSumUpper(row));
}

bool HPresolve::yieldsImpliedLowerBound(HighsInt row, double val) const {
  return ((val < 0 && model->row_upper_[row] != kHighsInf) ||
          (val > 0 && model->row_lower_[row] != -kHighsInf));
}

bool HPresolve::yieldsImpliedUpperBound(HighsInt row, double val) const {
  return yieldsImpliedLowerBound(row, -val);
}

bool HPresolve::isImpliedEquationAtLower(HighsInt row) const {
  return isImpliedEquationAtLower(row, implRowDualLower[row]);
}

bool HPresolve::isImpliedEquationAtLower(HighsInt row,
                                         double implDualLower) const {
  // if the given implied lower bound on a row dual is strictly positive then
  // the row is an implied equation (using its lower bound) due to
  // complementary slackness
  return model->row_lower_[row] != -kHighsInf &&
         implDualLower > options->dual_feasibility_tolerance;
}

bool HPresolve::isImpliedEquationAtUpper(HighsInt row) const {
  return isImpliedEquationAtUpper(row, implRowDualUpper[row]);
}

bool HPresolve::isImpliedEquationAtUpper(HighsInt row,
                                         double implDualUpper) const {
  // if the given implied upper bound on a row dual is strictly negative then
  // the row is an implied equation (using its upper bound) due to
  // complementary slackness
  return model->row_upper_[row] != kHighsInf &&
         implDualUpper < -options->dual_feasibility_tolerance;
}

void HPresolve::chooseRules() {
  const bool silent = silentLog();

  auto setRulesForFullMode = [&]() {
    // All rules on in full mode
    this->allow_rule_.assign(kPresolveRuleCount, true);
  };

  auto setRulesForLightMode = [&]() {
    // All rules on by default
    setRulesForFullMode();
    // Switch off the rules not used in presolve light
    allow_rule_[kPresolveRuleDominatedCol] = false;
    allow_rule_[kPresolveRuleDependentEquations] = false;
    allow_rule_[kPresolveRuleDependentFreeCols] = false;
    allow_rule_[kPresolveRuleAggregator] = false;
    allow_rule_[kPresolveRuleParallelRowsAndCols] = false;
    allow_rule_[kPresolveRuleSparsify] = false;
    allow_rule_[kPresolveRuleProbing] = false;
    allow_rule_[kPresolveRuleEnumeration] = false;
    allow_rule_[kPresolveRuleDualFixing] = false;
    allow_rule_[kPresolveRuleZeroCostSingleton] = false;
    allow_rule_[kPresolveRuleColStuffing] = false;
    allow_rule_[kPresolveRuleFourierMotzkin] = false;
  };

  auto setRulesForInitialSweepMode = [&]() {
    // All rules off by default
    allow_rule_.assign(kPresolveRuleCount, false);
    // Switch on the rules used in initial sweep
    allow_rule_[kPresolveRuleEmptyRow] = true;
    allow_rule_[kPresolveRuleSingletonRow] = true;
    allow_rule_[kPresolveRuleRedundantRow] = true;
    allow_rule_[kPresolveRuleEmptyCol] = true;
    allow_rule_[kPresolveRuleFixedCol] = true;
    // Switch on initial sweep!
    allow_rule_[kPresolveRuleInitialSweep] = true;
  };

  // All rules can be switched off, although the most fundamental can
  // only be switched off in initial sweep
  auto allowedOffInInitialSweep = [&](const HighsInt rule) {
    if (rule == kPresolveRuleEmptyRow) return true;
    if (rule == kPresolveRuleSingletonRow) return true;
    if (rule == kPresolveRuleRedundantRow) return true;
    if (rule == kPresolveRuleEmptyCol) return true;
    if (rule == kPresolveRuleFixedCol) return true;
    return false;
  };

  auto logRule = [&](const HighsInt rule) {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 " %1s Rule %2d (set bit %2d = %7d): %s\n",
                 allowedOffInInitialSweep(rule) ? "*" : " ", int(rule),
                 int(rule), int(1 << rule),
                 utilPresolveRuleTypeToString(rule).c_str());
  };

  auto ruleOffForPostsolve = [&](const std::string& postsolve_type,
                                 const HighsInt rule) {
    // If the rule is already switched off (by user action etc) then
    // no action is needed
    if (!allow_rule_[rule]) return;
    allow_rule_[rule] = false;
    if (!silent && options->log_dev_level)
      highsLogUser(options->log_options, HighsLogType::kWarning,
                   "May require %s postsolve, so switched off \"%s\" rule\n",
                   postsolve_type.c_str(),
                   utilPresolveRuleTypeToString(rule).c_str());
  };

  if (!silent && options->log_dev_level) {
    // State which rules can be off, and what bit to set
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "Permitted suppression of presolve rules via "
                 "presolve_rule_off option:\n");
    for (HighsInt rule = kPresolveRuleMin; rule < kPresolveRuleCount; rule++)
      logRule(rule);
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 " * Only in initial sweep\n");
  }

  // Set the pre-defined rules on/off according to the mode
  if (options->presolve_mode == kPresolveModeDefault) {
    // By default all presolve rules are allowed, but subsets for
    // specific solvers (esp PDLP) can be set
    if (usePdlp(options->solver)) {
      setRulesForLightMode();
    } else {
      setRulesForFullMode();
    }
  } else if (options->presolve_mode == kPresolveModeInitialSweep) {
    setRulesForInitialSweepMode();
  } else if (options->presolve_mode == kPresolveModeLight) {
    setRulesForLightMode();
  } else if (options->presolve_mode == kPresolveModeFull) {
    setRulesForFullMode();
  } else {
    highsLogUser(options->log_options, HighsLogType::kError,
                 "Unrecognised presolve mode %d\n",
                 int(options->presolve_mode));
    assert(1 == 0);
  }
  // Possibly switch off specific rules defined by the user via
  // presolve_rule_off
  if (options->presolve_rule_off) {
    // Transform presolve_rule_off into logical settings in
    // allow_rule_[*], commenting on the rules switched off
    if (!silent)
      highsLogUser(options->log_options, HighsLogType::kInfo,
                   "Presolve rules switched off:\n");
    // Keep track of whether to add the qualifier "* Only in initial
    // sweep" to the logging!
    bool off_in_initial_sweep = false;
    for (HighsInt rule = kPresolveRuleMin; rule < kPresolveRuleCount; rule++) {
      HighsInt bit = 1 << rule;
      if (!(options->presolve_rule_off & bit)) continue;
      off_in_initial_sweep =
          allowedOffInInitialSweep(rule) || off_in_initial_sweep;
      allow_rule_[rule] = false;
      if (!silent) logRule(rule);
    }
    if (!silent && off_in_initial_sweep)
      highsLogUser(options->log_options, HighsLogType::kInfo,
                   " * Only in initial sweep\n");
  }

  // Finally switch off rules that are incompatible with dual or basis
  // postsolve
  may_require_basis_postsolve_ = false;
  may_require_dual_postsolve_ = false;

  if (mipsolver == nullptr) {
    // Record whether one or both of dual and basis postsolve may be
    // required, and switch off rules that are correspondingly
    // incompatible
    if (mayRequireDualPostsolve(options)) {
      may_require_dual_postsolve_ = true;
      // Cannot use weakly dominated column rule (see
      // test-weakly-dominated-column-dual-postsolve)
      ruleOffForPostsolve("dual", kPresolveRuleWeaklyDominatedCol);
      // Cannot use kPresolveRuleDualFixing rule (see
      // test-dual-fixing-dual-postsolve)
      ruleOffForPostsolve("dual", kPresolveRuleDualFixing);
      // Cannot use kPresolveRuleZeroCostSingleton (see
      // hipo-ipx-pdlp-no-crossover)
      ruleOffForPostsolve("dual", kPresolveRuleZeroCostSingleton);
    }
    if (mayRequireBasisPostsolve(options)) {
      may_require_basis_postsolve_ = true;
      // Cannot use sparsify or any parallel row rule using
      // EqualityRowAddition(s). Latter are avoided logically in
      // HPresolve::detectParallelRowsAndCols
      ruleOffForPostsolve("basis", kPresolveRuleSparsify);
    }
    if (may_require_dual_postsolve_ || may_require_basis_postsolve_) {
      // Cannot use dominated column rule for either dual or basis
      // postsolve (see issue-3342)
      ruleOffForPostsolve("dual or basis", kPresolveRuleDominatedCol);
    }
  }
  // If dominated column rule is off, weakly dominated column rule
  // isn't currently considered, because checks for weakly dominated
  // columns are currently only in HPresolve::detectDominatedCol, but
  // this makes it explicit
  if (!allow_rule_[kPresolveRuleDominatedCol])
    allow_rule_[kPresolveRuleWeaklyDominatedCol] = false;
}

void HPresolve::link(HighsInt pos) {
  Anext[pos] = colhead[Acol[pos]];
  Aprev[pos] = -1;
  colhead[Acol[pos]] = pos;
  if (Anext[pos] != -1) Aprev[Anext[pos]] = pos;

  ++colsize[Acol[pos]];

  ARleft[pos] = -1;
  ARright[pos] = -1;
  auto get_row_left = [&](HighsInt pos) -> HighsInt& { return ARleft[pos]; };
  auto get_row_right = [&](HighsInt pos) -> HighsInt& { return ARright[pos]; };
  auto get_row_key = [&](HighsInt pos) { return Acol[pos]; };
  highs_splay_link(pos, rowroot[Arow[pos]], get_row_left, get_row_right,
                   get_row_key);

  ++rowsize[Arow[pos]];
  if (model->integrality_[Acol[pos]] == HighsVarType::kInteger)
    ++rowsizeInteger[Arow[pos]];
  else if (model->integrality_[Acol[pos]] == HighsVarType::kImplicitInteger)
    ++rowsizeImplInt[Arow[pos]];

  if (colsize[Acol[pos]] == 1)
    ++rowsizeSingleton[Arow[pos]];
  else if (colsize[Acol[pos]] == 2)
    --rowsizeSingleton[Arow[Anext[pos]]];
}

void HPresolve::unlink(HighsInt pos) {
  HighsInt next = Anext[pos];
  HighsInt prev = Aprev[pos];

  if (next != -1) Aprev[next] = prev;

  if (prev != -1)
    Anext[prev] = next;
  else
    colhead[Acol[pos]] = next;
  --colsize[Acol[pos]];

  if (!colDeleted[Acol[pos]]) {
    if (colsize[Acol[pos]] == 1)
      singletonColumns.push_back(Acol[pos]);
    else
      markChangedCol(Acol[pos]);
  }

  auto get_row_left = [&](HighsInt pos) -> HighsInt& { return ARleft[pos]; };
  auto get_row_right = [&](HighsInt pos) -> HighsInt& { return ARright[pos]; };
  auto get_row_key = [&](HighsInt pos) { return Acol[pos]; };
  highs_splay_unlink(pos, rowroot[Arow[pos]], get_row_left, get_row_right,
                     get_row_key);
  --rowsize[Arow[pos]];
  if (model->integrality_[Acol[pos]] == HighsVarType::kInteger)
    --rowsizeInteger[Arow[pos]];
  else if (model->integrality_[Acol[pos]] == HighsVarType::kImplicitInteger)
    --rowsizeImplInt[Arow[pos]];

  if (colsize[Acol[pos]] == 0)
    --rowsizeSingleton[Arow[pos]];
  else if (colsize[Acol[pos]] == 1)
    ++rowsizeSingleton[Arow[colhead[Acol[pos]]]];

  if (!rowDeleted[Arow[pos]]) {
    if (rowsize[Arow[pos]] == 1)
      singletonRows.push_back(Arow[pos]);
    else
      markChangedRow(Arow[pos]);
  }

  matrixNonZeroChanged(Arow[pos], Acol[pos], Avalue[pos], 0.0,
                       rowDeleted[Arow[pos]], colDeleted[Acol[pos]]);

  // remove non-zero
  Avalue[pos] = 0;

  freeslots.push_back(pos);
}

void HPresolve::markChangedRow(HighsInt row) {
  if (!changedRowFlag[row]) {
    changedRowIndices.push_back(row);
    changedRowFlag[row] = true;
  }
  singleEquationChecked[row] = false;
}

void HPresolve::markChangedCol(HighsInt col) {
  if (!changedColFlag[col]) {
    changedColIndices.push_back(col);
    changedColFlag[col] = true;
  }
  if (!colInCheckedEquation[col]) return;
  for (const auto& nz : getColumnVector(col))
    singleEquationChecked[nz.index()] = false;
  colInCheckedEquation[col] = false;
}

double HPresolve::getMaxAbsColVal(HighsInt col) const {
  double maxVal = 0.0;
  for (const auto& nz : getColumnVector(col))
    maxVal = std::max(std::abs(nz.value()), maxVal);
  return maxVal;
}

double HPresolve::getMaxAbsRowVal(HighsInt row) const {
  double maxVal = 0.0;

  for (const auto& nz : getRowVector(row))
    maxVal = std::max(std::abs(nz.value()), maxVal);

  return maxVal;
}

bool HPresolve::isTinyInRow(HighsInt row, double val) const {
  // a miss of the feasibility tolerance would move the column by one or more,
  // or by as much against the other terms of a row of small coefficients. a
  // large coefficient of another column doesn't make this one worse known
  return std::abs(val) <= primal_feastol * std::min(1.0, getMaxAbsRowVal(row));
}

bool HPresolve::checkUpdateRowDualImpliedBounds(HighsInt col,
                                                double* dualRowLower,
                                                double* dualRowUpper) const {
  // check if implied bounds of row duals in given column can be updated (i.e.
  // dual row has finite bounds and number of infinite contributions to
  // corresponding activity bounds is at most one)

  // if the column has an infinite lower bound the reduced cost cannot be
  // positive, i.e. the column corresponds to a <= constraint in the dual with
  // right hand side -cost which becomes a >= constraint with side +cost.
  // Furthermore, we can ignore strictly redundant primal
  // column bounds and treat them as if they are infinite
  double myDualRowLower =
      isStrictlyImpliedForDual(col, true) ? model->col_cost_[col] : -kHighsInf;

  double myDualRowUpper =
      isStrictlyImpliedForDual(col, false) ? model->col_cost_[col] : kHighsInf;

  if (dualRowLower != nullptr) *dualRowLower = myDualRowLower;
  if (dualRowUpper != nullptr) *dualRowUpper = myDualRowUpper;

  return (myDualRowLower != -kHighsInf &&
          impliedDualRowBounds.getNumInfSumUpperOrig(col) <= 1) ||
         (myDualRowUpper != kHighsInf &&
          impliedDualRowBounds.getNumInfSumLowerOrig(col) <= 1);
}

void HPresolve::updateRowDualImpliedBounds(HighsInt row, HighsInt col,
                                           double val) {
  // propagate implied row dual bound
  double dualRowLower, dualRowUpper;
  if (!checkUpdateRowDualImpliedBounds(col, &dualRowLower, &dualRowUpper))
    return;

  const double threshold = 1000 * options->dual_feasibility_tolerance;

  // checks whether the column gives the row dual an upper (direction = 1) or
  // lower (direction = -1) bound by relaxing a finite bound that is implied
  auto isRelaxed = [&](HighsInt col, double val, HighsInt direction) {
    return direction * val > 0 ? model->col_upper_[col] != kHighsInf
                               : model->col_lower_[col] != -kHighsInf;
  };

  // two bounds on the row dual that cross prove that the problem has no optimal
  // solution, and must be kept for that. the exception is when both come from
  // relaxing a finite column bound: if the opposite bound makes the row an
  // implied equation, the bound of this column may be implied only by that
  // equation. relaxing it as well would then make the problem unbounded, i.e.
  // the two bounds on the row dual do not hold together
  auto bothRelaxed = [&](HighsInt col, double val, HighsInt oppositeSource,
                         HighsInt direction) {
    if (oppositeSource == -1 || !isRelaxed(col, val, direction)) return false;
    // do not use findNonzero, since it would splay the row
    for (const HighsSliceNonzero& nonzero : getColumnVector(oppositeSource))
      if (nonzero.index() == row)
        return isRelaxed(oppositeSource, nonzero.value(), -direction);
    return false;
  };

  auto checkImpliedBound = [&](HighsInt row, HighsInt col, double val,
                               double dualRowBnd, double residualAct,
                               HighsInt direction) {
    if (direction * residualAct <= -kHighsInf) return;
    double impliedBound = static_cast<double>(
        (static_cast<HighsCDouble>(dualRowBnd) - residualAct) / val);

    if (std::abs(impliedBound) * kHighsTiny >
        options->dual_feasibility_tolerance)
      return;

    // only tighten bound if it is tighter by a wide enough margin
    if (direction * val > 0) {
      if (impliedBound < implRowDualUpper[row] - threshold &&
          (impliedBound >= implRowDualLower[row] ||
           !bothRelaxed(col, val, rowDualLowerSource[row], HighsInt{1})))
        changeImplRowDualUpper(row, impliedBound, col);
    } else {
      if (impliedBound > implRowDualLower[row] + threshold &&
          (impliedBound <= implRowDualUpper[row] ||
           !bothRelaxed(col, val, rowDualUpperSource[row], HighsInt{-1})))
        changeImplRowDualLower(row, impliedBound, col);
    }
  };

  if (dualRowUpper != kHighsInf)
    checkImpliedBound(
        row, col, val, dualRowUpper,
        impliedDualRowBounds.getResidualSumLowerOrig(col, row, val),
        HighsInt{1});

  if (dualRowLower != -kHighsInf)
    checkImpliedBound(
        row, col, val, dualRowLower,
        impliedDualRowBounds.getResidualSumUpperOrig(col, row, val),
        HighsInt{-1});
}

void HPresolve::updateRowDualImpliedBounds(HighsInt col) {
  // update dual implied bounds of all rows in given column
  assert(col >= 0 && col < model->num_col_);
  if (!checkUpdateRowDualImpliedBounds(col)) return;
  for (const HighsSliceNonzero& nonzero : getColumnVector(col))
    updateRowDualImpliedBounds(nonzero.index(), col, nonzero.value());
}

bool HPresolve::checkUpdateColImpliedBounds(HighsInt row, double* rowLower,
                                            double* rowUpper) const {
  // check if implied bounds of columns in given row can be updated (i.e. if
  // row's left-hand or right-hand side is finite and number of infinite
  // contributions to corresponding activity bounds is at most one)
  double myRowLower = isImpliedEquationAtUpper(row) ? model->row_upper_[row]
                                                    : model->row_lower_[row];
  double myRowUpper = isImpliedEquationAtLower(row) ? model->row_lower_[row]
                                                    : model->row_upper_[row];
  assert(myRowLower != kHighsInf);
  assert(myRowUpper != -kHighsInf);

  if (rowLower != nullptr) *rowLower = myRowLower;
  if (rowUpper != nullptr) *rowUpper = myRowUpper;

  return (myRowLower != -kHighsInf &&
          impliedRowBounds.getNumInfSumUpperOrig(row) <= 1) ||
         (myRowUpper != kHighsInf &&
          impliedRowBounds.getNumInfSumLowerOrig(row) <= 1);
}

double HPresolve::largestValue(HighsInt col) const {
  const double lower = model->col_lower_[col] != -kHighsInf
                           ? model->col_lower_[col]
                           : implColLower[col];
  const double upper = model->col_upper_[col] != kHighsInf
                           ? model->col_upper_[col]
                           : implColUpper[col];
  return std::max(lower != -kHighsInf ? std::abs(lower) : 0.0,
                  upper != kHighsInf ? std::abs(upper) : 0.0);
}

bool HPresolve::isAccurate(HighsInt col, double val, double error) const {
  if (error <= 1e-13 * std::abs(val)) return true;
  auto largest = [](double bound, double implBound) {
    return std::min(std::abs(bound), std::abs(implBound));
  };
  return error * std::max(largest(model->col_lower_[col], implColLower[col]),
                          largest(model->col_upper_[col], implColUpper[col])) <=
         0.1 * primal_feastol;
}

bool HPresolve::canLose(HighsInt col, double val, double error) const {
  if (mipsolver != nullptr && mipsolver->submip) return hasBothBounds(col);
  return largestTerm(col, val, error) <= primal_feastol;
}

bool HPresolve::staysAccurate(HighsInt row, HighsInt col, HighsCDouble val,
                              double error) {
  const HighsInt pos = findNonzero(row, col);
  if (pos != -1) {
    const Coefficient old = getRestoredCoefficient(pos);
    // a far larger term rounds away the last digits of the old coefficient. a
    // change of the sum is as good as a change of that one, so the error can't
    // be held against the size of the sum if the column has no bound
    const double product = static_cast<double>(val);
    const bool losesDigits =
        !hasBothBounds(col) &&
        std::numeric_limits<double>::epsilon() * std::abs(product) >
            kCoefficientError * std::abs(old.first) &&
        !(areExact(old.first, old.second, product, error) &&
          old.first + val == static_cast<double>(old.first + val));
    error = errorOfSum(old.first, old.second, val, error);
    if (losesDigits) return isAccurate(col, 0.0, error);
    val += old.first;
  }
  // addToMatrix counts a term that it drops, if the term has a limit
  const double sum = static_cast<double>(val);
  return (hasBothBounds(col) && isCancelled(sum, row, col, error)) ||
         isAccurate(col, sum, error);
}

double HPresolve::substitutionError(HighsInt substcol, HighsInt staycol,
                                    double offset, double scale, HighsInt row) {
  // the scale is the ratio of the coefficients of the row, or a difference of
  // bounds
  const bool integral = scale == std::floor(scale);
  if (row != -1) {
    const HighsInt substpos = findNonzero(row, substcol);
    const HighsInt staypos = findNonzero(row, staycol);
    const bool exact =
        isExactProduct(scale, Avalue[substpos]) &&
        std::abs(scale * Avalue[substpos]) == std::abs(Avalue[staypos]);
    if (exact && integral &&
        isExactInteger(Avalue[substpos], Aerror[substpos]) &&
        isExactInteger(Avalue[staypos], Aerror[staypos]))
      return 0.0;
    if (exact && isShort(scale) &&
        isExactShort(Avalue[substpos], Aerror[substpos]) &&
        isExactShort(Avalue[staypos], Aerror[staypos]))
      return 0.0;
    return kCoefficientError + relativeError(substpos) + relativeError(staypos);
  }
  if ((integral && offset == std::floor(offset)) ||
      (isShort(scale) && isShort(offset)))
    return 0.0;
  return kCoefficientError *
         std::max(1.0, std::max(std::abs(offset), std::abs(offset + scale)) /
                           std::abs(scale));
}

bool HPresolve::substitutionIsAccurate(HighsInt substcol, HighsInt staycol,
                                       double offset, double scale,
                                       HighsInt row) {
  if (mipsolver == nullptr || scale == 0.0) return true;
  const double scaleError =
      substitutionError(substcol, staycol, offset, scale, row);
  for (HighsInt pos = colhead[substcol]; pos != -1; pos = Anext[pos]) {
    if (Arow[pos] == row) continue;
    const Coefficient coef = getRestoredCoefficient(pos);
    const double error = errorOfScaled(coef, scale, scaleError);
    if (!staysAccurate(Arow[pos], staycol,
                       unroundedMultiple(scale, coef.first, error), error))
      return false;
  }
  return true;
}

bool HPresolve::substitutionIsAccurate(HighsInt row, HighsInt col) {
  if (mipsolver == nullptr) return true;
  const HighsInt pivot = findNonzero(row, col);
  const double rowscale = -1.0 / Avalue[pivot];
  for (HighsInt pos = colhead[col]; pos != -1; pos = Anext[pos]) {
    if (pos == pivot) continue;
    const Coefficient coef = getRestoredCoefficient(pos);
    const double scale = coef.first * rowscale;
    for (HighsInt rowiter : rowpositions) {
      if (rowiter == pivot) continue;
      const double error =
          errorOfProduct(coef, getCoefficient(pivot), getCoefficient(rowiter));
      if (!staysAccurate(Arow[pos], Acol[rowiter],
                         unroundedMultiple(scale, Avalue[rowiter], error),
                         error))
        return false;
    }
  }
  return true;
}

double HPresolve::errorOfProduct(const Coefficient& coef,
                                 const Coefficient& pivot,
                                 const Coefficient& other) {
  const double product =
      std::abs(coef.first / pivot.first * other.first);
  if (std::abs(pivot.first) == 1.0 &&
      isExactInteger(pivot.first, pivot.second) &&
      isExactInteger(coef.first, coef.second) &&
      isExactInteger(other.first, other.second))
    return kCoefficientError * product;
  // so is the division by a power of two
  int exponent;
  if (std::abs(std::frexp(pivot.first, &exponent)) == 0.5 &&
      isExactShort(pivot.first, pivot.second) &&
      isExactShort(coef.first, coef.second) &&
      isExactShort(other.first, other.second) &&
      isShort(coef.first / pivot.first) && isShort(product))
    return kCoefficientError * product;
  return product * (coef.second / std::abs(coef.first) +
                    pivot.second / std::abs(pivot.first) +
                    other.second / std::abs(other.first));
}

void HPresolve::addToCost(HighsInt col, const HighsCDouble& val, double error) {
  // an error bound counts kCoefficientError for each rounding. that leaves room
  // for coefficients. a cost that is not zero can add up over the range of its
  // column however small it is, and one that should be zero makes a column
  // without a bound unbounded. so count the size of a rounding here
  double& cost = model->col_cost_[col];
  const double term = static_cast<double>(val);
  const bool exact =
      isExactInteger(cost, costError[col]) && isExactInteger(term, error);
  error = errorOfSum(cost, costError[col], val, error);
  cost = static_cast<double>(cost + val);
  if (!exact) error += kCoefficientError * std::abs(cost);
  costError[col] = error;
  if (std::abs(cost) <= kRoundingShare * error) cost = 0.0;
}

// the error that a new bound of a column has. one that is less than what
// storing the bound can change is none: the right bound gives the same double,
// as for a bound of the model
static double storedBoundError(double bound, double error) {
  const double size = std::abs(bound);
  return error <= 0.5 * (std::nextafter(size, kHighsInf) - size) ? 0.0 : error;
}

double HPresolve::usedBoundError(HighsInt col) const {
  return std::max(
      implColLower[col] > model->col_lower_[col] ? 0.0 : colLowerError[col],
      implColUpper[col] < model->col_upper_[col] ? 0.0 : colUpperError[col]);
}

double HPresolve::impliedBoundError(
    HighsInt row, HighsInt col,
    HighsHashTable<HighsInt, TermErrors>& errors) const {
  if (row == -1 || model->integrality_[col] != HighsVarType::kContinuous)
    return 0.0;
  double val = 0.0;
  for (const HighsSliceNonzero& nonzero : getColumnVector(col))
    if (nonzero.index() == row) val = nonzero.value();
  if (val == 0.0) return 0.0;
  TermErrors& rowErrors = errors[row];
  if (rowErrors.coefficients < 0.0) rowErrors = termErrors(row);
  const double rowTermError = rowErrors.without(col);
  const bool exactSides = rowMagnitude[row] == 0.0 ||
                          (!rowRounded[row] && rowTermError <= sideError(row));
  double error = std::max(sideError(row), rowTermError);
  for (double activity :
       {impliedRowBounds.getResidualSumLowerOrig(row, col, val),
        impliedRowBounds.getResidualSumUpperOrig(row, col, val)})
    if (std::abs(activity) != kHighsInf)
      error = std::max(error, kHighsTiny * std::abs(activity));
  error *= 2.0 / std::abs(val);
  // as in updateColImpliedBounds, the sides of a row that presolve has not
  // rounded are exact but for the rounding of their decimals
  if (exactSides && error * getMaxAbsColVal(col) <= primal_feastol) return 0.0;
  return error;
}

double HPresolve::impliedBoundErrors(HighsInt row) const {
  HighsHashTable<HighsInt, TermErrors> errors;
  double sum = 0.0;
  for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
    const HighsInt col = nonzero.index();
    double error = 0.0;
    if (implColLower[col] > model->col_lower_[col])
      error = impliedBoundError(colLowerSource[col], col, errors);
    if (implColUpper[col] < model->col_upper_[col])
      error = std::max(error,
                       impliedBoundError(colUpperSource[col], col, errors));
    sum += std::abs(nonzero.value()) * error;
  }
  return sum;
}

HPresolve::TermErrors HPresolve::termErrors(HighsInt row) const {
  // the cast is cheaper than std::floor
  auto isInteger = [](double x) {
    return std::abs(x) >= 9007199254740992.0 ||
           x == static_cast<double>(static_cast<int64_t>(x));
  };
  TermErrors errors;
  errors.coefficients = 0.0;
  const auto rowVector = getRowVector(row);
  for (auto it = rowVector.begin(); it != rowVector.end(); ++it) {
    const HighsInt pos = it.position();
    const HighsInt col = Acol[pos];
    // the product of two integers is exact, and an integer column has no error
    // in its bounds. most rows need no more than this
    if (model->integrality_[col] != HighsVarType::kContinuous &&
        !isInexact(pos) && isInteger(Avalue[pos]))
      continue;
    const double boundError = std::abs(Avalue[pos]) * usedBoundError(col);
    if (boundError > errors.bounds) {
      errors.otherBounds = errors.bounds;
      errors.bounds = boundError;
      errors.col = col;
    } else {
      errors.otherBounds = std::max(errors.otherBounds, boundError);
    }
    const double value = largestValue(col);
    const double error = Aerror[pos] * value;
    if (!(error > errors.coefficients)) continue;
    // so is the product with a power of two
    int exponent;
    if (!isInexact(pos) &&
        ((isInteger(Avalue[pos]) && isInteger(value)) ||
         std::abs(std::frexp(Avalue[pos], &exponent)) == 0.5))
      continue;
    errors.coefficients = error;
  }
  return errors;
}

bool HPresolve::isExactRow(HighsInt row) const {
  if (rowRounded[row] || !isShort(model->row_lower_[row]) ||
      !isShort(model->row_upper_[row]))
    return false;
  const auto rowVector = getRowVector(row);
  for (auto it = rowVector.begin(); it != rowVector.end(); ++it) {
    const HighsInt pos = it.position();
    const HighsInt col = Acol[pos];
    if (isInexact(pos) || !isShort(Avalue[pos]) || usedBoundError(col) > 0.0 ||
        !isShort(model->col_lower_[col]) || !isShort(model->col_upper_[col]) ||
        (model->integrality_[col] == HighsVarType::kContinuous &&
         (!isShort(implColLower[col]) || !isShort(implColUpper[col]))))
      return false;
  }
  return true;
}

std::vector<double> HPresolve::rowMagnitudeWithTerms() const {
  std::vector<double> magnitude = rowMagnitude;
  for (size_t pos = 0; pos != Avalue.size(); ++pos)
    if (Avalue[pos] != 0.0 && isInexact(pos))
      magnitude[Arow[pos]] =
          std::max(magnitude[Arow[pos]],
                   Aerror[pos] * largestValue(Acol[pos]) / kHighsTiny);
  return magnitude;
}

std::vector<double> HPresolve::rowRoundings() const {
  std::vector<double> roundings(rowMagnitude.size(), 0.0);
  for (size_t pos = 0; pos != Avalue.size(); ++pos)
    if (Avalue[pos] != 0.0 && isComputed(pos))
      roundings[Arow[pos]] +=
          kRoundingShare * Aerror[pos] * largestValue(Acol[pos]);
  return roundings;
}

void HPresolve::passOnRowErrors() {
  std::vector<double>& sideMagnitudes = mipsolver->mipdata_->rowSideMagnitude;
  std::vector<double>& coefErrors = mipsolver->mipdata_->rowCoefError;
  mipsolver->mipdata_->rowMagnitude = rowMagnitudeWithTerms();
  sideMagnitudes = rowMagnitude;
  coefErrors.assign(rowMagnitude.size(), 0.0);
  mipsolver->mipdata_->rowRounding = rowRoundings();
  for (size_t pos = 0; pos != Avalue.size(); ++pos) {
    if (Avalue[pos] == 0.0 || !isInexact(pos)) continue;
    const HighsInt row = Arow[pos];
    // propagation counts only the error of storing for an integer
    if (Avalue[pos] == std::floor(Avalue[pos]))
      sideMagnitudes[row] =
          std::max(sideMagnitudes[row],
                   Aerror[pos] * largestValue(Acol[pos]) / kHighsTiny);
    else
      coefErrors[row] = std::max(coefErrors[row], relativeError(pos));
  }
}

void HPresolve::passOnBoundError(HighsInt row, HighsInt col, double val) {
  HighsMipSolverData& mipdata = *mipsolver->mipdata_;
  auto passOn = [&](double bound, double error) {
    if (error == 0.0) return;
    const double magnitude = std::abs(val) * error / kHighsTiny;
    mipdata.rowMagnitude[row] = std::max(mipdata.rowMagnitude[row], magnitude);
    // propagation multiplies a relative error by the terms at the bounds that
    // it uses, so the bound has no error where the column is at zero. it takes
    // the largest one of the row for all terms, so a large one would count too
    // much there
    const double relative = error / std::abs(bound);
    if (relative <= kMaxRelativeBoundError)
      mipdata.rowCoefError[row] = std::max(mipdata.rowCoefError[row], relative);
    else
      mipdata.rowSideMagnitude[row] =
          std::max(mipdata.rowSideMagnitude[row], magnitude);
  };
  passOn(model->col_lower_[col], colLowerError[col]);
  passOn(model->col_upper_[col], colUpperError[col]);
}

HPresolve::Result HPresolve::updateColImpliedBounds(HighsInt row, HighsInt col,
                                                    double val,
                                                    TermErrors& errors) {
  // in a MIP, a row says nothing about an integer column if no value of the
  // column changes the activity by more than the tolerance. take the range of a
  // fixed column as 1: with a larger coefficient, its bounds can show that the
  // row misses its side by the tolerance
  if (mipsolver != nullptr &&
      model->integrality_[col] != HighsVarType::kContinuous &&
      std::abs(val) *
              std::max(1.0, model->col_upper_[col] - model->col_lower_[col]) <=
          primal_feastol)
    return Result::kOk;

  // propagate implied column bound upper bound if row has an upper bound
  double rowLower, rowUpper;
  if (!checkUpdateColImpliedBounds(row, &rowLower, &rowUpper))
    return Result::kOk;

  const double threshold = 1000 * primal_feastol;

  auto checkImpliedBound = [&](HighsInt row, HighsInt col, double val,
                               double rowBnd, double residualAct,
                               HighsInt direction) {
    if (direction * residualAct <= -kHighsInf) return Result::kOk;
    const double exactBound = static_cast<double>(
        (static_cast<HighsCDouble>(rowBnd) - residualAct) / val);

    if (std::abs(exactBound) * kHighsTiny > primal_feastol) return Result::kOk;

    const bool isUpper = direction * val > 0;
    const bool isContinuous =
        model->integrality_[col] == HighsVarType::kContinuous;
    const bool tighter = isUpper ? exactBound < implColUpper[col] - threshold
                                 : exactBound > implColLower[col] + threshold;
    // the implied bound with room for an error of the row
    auto computeBound = [&](double error, bool errorOfBounds = false) {
      // a small coefficient magnifies the rounding errors of the row side and
      // the activity. they must not move the bound of an integer column past an
      // integer, or that of any column past a feasible value
      error /= std::abs(val);
      double bound = exactBound;
      // the implied bound of a continuous column can be used in rows that
      // magnify an error of any size. sides that presolve has changed without a
      // rounding, or not at all, are exact but for the rounding of their
      // decimals, so there only a large coefficient in the column counts. skip
      // the search for it if the bound is of no use
      if (error > primal_feastol ||
          (mipsolver != nullptr && isContinuous &&
           (rowRounded[row] || errorOfBounds ||
            (tighter && error * getMaxAbsColVal(col) > primal_feastol))))
        bound += isUpper ? error : -error;

      // do not keep a bound of an integer column that misses an integer by less
      // than the tolerance: another row may multiply what is missing by a large
      // coefficient
      if (mipsolver != nullptr && !isContinuous)
        bound = isUpper ? std::max(bound, std::floor(bound + primal_feastol))
                        : std::min(bound, std::ceil(bound - primal_feastol));
      return bound;
    };

    // do not use the implied bound if this a not a model row, since the
    // row can be removed and should not be used, e.g., to identify a
    // column as implied free
    const bool useImplBound = !isCutRow(row);

    // only tighten bound if it is tighter by a wide enough margin
    auto updateImplBound = [&](double bound) {
      return useImplBound && (isUpper ? bound < implColUpper[col] - threshold
                                      : bound > implColLower[col] + threshold);
    };
    // when solving a MIP, keep (1) tighter bounds on integer variables or (2)
    // implied bound (as column bound)
    auto updateColBound = [&](double bound) {
      auto isTighter = [&](double margin) {
        return isUpper ? bound < model->col_upper_[col] - margin
                       : bound > model->col_lower_[col] + margin;
      };
      return mipsolver != nullptr &&
             ((!isContinuous && isTighter(primal_feastol)) ||
              (!useImplBound && isTighter(threshold)));
    };

    const double error =
        kHighsTiny * std::max({1.0, std::abs(rowBnd), std::abs(residualAct),
                               rowMagnitude[row]});
    double impliedBound = computeBound(error);
    if (!updateImplBound(impliedBound) && !updateColBound(impliedBound))
      return Result::kOk;

    // most bounds are not tighter, so look at the terms of the row only now
    if (errors.coefficients < 0.0) errors = termErrors(row);
    const double rowTermError = errors.without(col);
    const bool errorOfBounds = errors.boundsWithout(col) > 0.0;
    if (rowTermError > error || errorOfBounds)
      impliedBound = computeBound(std::max(error, rowTermError),
                                  errorOfBounds || rowMagnitude[row] != 0.0);
    // the bound has no room for an error that is small
    const double boundError =
        impliedBound == exactBound
            ? std::max(error, rowTermError) / std::abs(val)
            : 0.0;

    const bool newColBound = updateColBound(impliedBound);
    if (updateImplBound(impliedBound)) {
      if (isUpper)
        changeImplColUpper(col, impliedBound, row);
      else
        changeImplColLower(col, impliedBound, row);
    }
    if (newColBound) {
      if (isUpper)
        HPRESOLVE_CHECKED_CALL(changeColUpper(col, impliedBound, boundError));
      else
        HPRESOLVE_CHECKED_CALL(changeColLower(col, impliedBound, boundError));
    }
    return Result::kOk;
  };

  if (rowUpper != kHighsInf)
    HPRESOLVE_CHECKED_CALL(checkImpliedBound(
        row, col, val, rowUpper,
        impliedRowBounds.getResidualSumLowerOrig(row, col, val), HighsInt{1}));

  if (rowLower != -kHighsInf)
    HPRESOLVE_CHECKED_CALL(checkImpliedBound(
        row, col, val, rowLower,
        impliedRowBounds.getResidualSumUpperOrig(row, col, val), HighsInt{-1}));

  return Result::kOk;
}

HPresolve::Result HPresolve::updateColImpliedBounds(HighsInt row) {
  // update implied bounds of all columns in given row
  assert(row >= 0 && row < model->num_row_);
  if (!checkUpdateColImpliedBounds(row)) return Result::kOk;
  TermErrors errors;
  for (const HighsSliceNonzero& nonzero : getRowVector(row))
    HPRESOLVE_CHECKED_CALL(
        updateColImpliedBounds(row, nonzero.index(), nonzero.value(), errors));
  return Result::kOk;
}

void HPresolve::resetColImpliedBounds(HighsInt col, HighsInt row) {
  assert(row == -1 || colLowerSource[col] == row || colUpperSource[col] == row);
  if (!colDeleted[col]) {
    // set implied bounds to infinite values if (1) they were deduced from the
    // given row or (2) no row was given
    if (colLowerSource[col] != -1 && (row == -1 || colLowerSource[col] == row))
      changeImplColLower(col, -kHighsInf, -1);
    if (colUpperSource[col] != -1 && (row == -1 || colUpperSource[col] == row))
      changeImplColUpper(col, kHighsInf, -1);
  } else if (row != -1 && !rowDeleted[row]) {
    // remove column from row-wise implied bound storage
    colImplSourceByRow[row].erase(col);
  }
}

void HPresolve::resetRowDualImpliedBounds(HighsInt row, HighsInt col) {
  assert(col == -1 || rowDualLowerSource[row] == col ||
         rowDualUpperSource[row] == col);
  if (!rowDeleted[row]) {
    // set implied bounds to infinite values if (1) they were deduced from the
    // given column or (2) no column was given
    if (rowDualLowerSource[row] != -1 &&
        (col == -1 || rowDualLowerSource[row] == col))
      changeImplRowDualLower(row, -kHighsInf, -1);
    if (rowDualUpperSource[row] != -1 &&
        (col == -1 || rowDualUpperSource[row] == col))
      changeImplRowDualUpper(row, kHighsInf, -1);
  } else if (col != -1 && !colDeleted[col]) {
    // remove row from column-wise implied bound storage
    implRowDualSourceByCol[col].erase(row);
  }
}

void HPresolve::resetColImpliedBoundsDerivedFromRow(HighsInt row) {
  // reset implied column bounds affected by a modification in a row
  // (removed / added non-zeros, etc.)
  if (colImplSourceByRow[row].empty()) return;
  std::set<HighsInt> affectedCols;
  affectedCols.swap(colImplSourceByRow[row]);
  for (const HighsInt& col : affectedCols) {
    // the implied bounds may already have been reset in a cascade of an
    // earlier reset in this loop
    if (colLowerSource[col] != row && colUpperSource[col] != row) continue;
    // set implied bounds to infinite values if they were deduced from the
    // given row
    resetColImpliedBounds(col, row);
  }
}

void HPresolve::resetColImpliedBoundsDerivedFromRowSide(HighsInt row,
                                                        bool isLowerSide,
                                                        HighsInt skipCol) {
  // the lower (upper) side of a row, row_lower <= sum_j a_ij x_j (sum_j a_ij
  // x_j <= row_upper), yields lower (upper) bounds on x_j for positive
  // coefficients and upper (lower) bounds for negative coefficients, using the
  // maximal (minimal) activity of the other columns. when this activity is
  // relaxed because the bound of the column skipCol is relaxed, the implied
  // column bounds derived from this side are reset. this also holds for an
  // implied equation, which uses the same activity with the other row bound.
  // the implied bounds of skipCol do not depend on its own bound and remain
  // valid. a relaxed row bound is not handled here, since for an implied
  // equation it affects both sides of the row.
  if (colImplSourceByRow[row].empty()) return;
  // walk the row rather than colImplSourceByRow[row], since the sign of the
  // coefficient is needed
  for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
    HighsInt col = nonzero.index();
    if (col == skipCol) continue;
    if ((nonzero.value() > 0) == isLowerSide) {
      if (colLowerSource[col] == row) changeImplColLower(col, -kHighsInf, -1);
    } else {
      if (colUpperSource[col] == row) changeImplColUpper(col, kHighsInf, -1);
    }
  }
}

void HPresolve::resetRowDualImpliedBoundsDerivedFromCol(HighsInt col) {
  // reset implied row dual bounds affected by a modification in a column
  // (removed / added non-zeros, etc.)
  if (implRowDualSourceByCol[col].empty()) return;
  std::set<HighsInt> affectedRows;
  affectedRows.swap(implRowDualSourceByCol[col]);
  for (const HighsInt& row : affectedRows) {
    // the implied bounds may already have been reset in a cascade of an
    // earlier reset in this loop
    if (rowDualLowerSource[row] != col && rowDualUpperSource[row] != col)
      continue;
    // set implied bounds to infinite values if they were deduced from the
    // given column
    resetRowDualImpliedBounds(row, col);
  }
}

void HPresolve::resetRowDualImpliedBoundsIfDualSideLost(HighsInt col,
                                                        bool isLowerBound) {
  // while the column's lower (upper) bound is strictly implied, the dual
  // constraint of the column has the side sum_i a_ij y_i >= (<=) c_j, which
  // yields lower (upper) bounds on y_i for positive coefficients and upper
  // (lower) bounds for negative coefficients. the side >= (<=) is lost when
  // the lower (upper) bound is no longer strictly implied, i.e. when it is
  // tightened such that it may become active, or when the implied lower (upper)
  // bound from the rows is relaxed. then the implied row dual bounds derived
  // from the lost side are reset.
  if (isStrictlyImpliedForDual(col, isLowerBound)) return;
  if (implRowDualSourceByCol[col].empty()) return;
  // walk the column rather than implRowDualSourceByCol[col], since the sign of
  // the coefficient is needed and looking it up with findNonzero would splay
  // the row, which invalidates a traversal of the row by a caller
  for (const HighsSliceNonzero& nonzero : getColumnVector(col)) {
    HighsInt row = nonzero.index();
    if ((nonzero.value() > 0) == isLowerBound) {
      if (rowDualLowerSource[row] == col)
        changeImplRowDualLower(row, -kHighsInf, -1);
    } else {
      if (rowDualUpperSource[row] == col)
        changeImplRowDualUpper(row, kHighsInf, -1);
    }
  }
}

void HPresolve::matrixNonZeroChanged(HighsInt row, HighsInt col, double oldCoef,
                                     double newCoef, bool rowIsDeleted,
                                     bool colIsDeleted) {
  // update the dual and the primal activity first, since the resets below may
  // change implied bounds in a cascade (primal and dual), which requires
  // activities that are consistent with the modified matrix. a deleted column
  // (row) or a relaxed activity bound invalidates all derived implied bounds
  const bool resetAllDerivedFromCol =
      colIsDeleted || !impliedDualRowBounds.implBndsValidAfterCoefChange(
                          col, row, oldCoef, newCoef);
  const bool resetAllDerivedFromRow =
      rowIsDeleted || !impliedRowBounds.implBndsValidAfterCoefChange(
                          row, col, oldCoef, newCoef);

  if (resetAllDerivedFromCol) resetRowDualImpliedBoundsDerivedFromCol(col);
  // not relaxed; only reset if sourced from this column
  else if (rowDualLowerSource[row] == col || rowDualUpperSource[row] == col)
    resetRowDualImpliedBounds(row, col);

  if (resetAllDerivedFromRow) resetColImpliedBoundsDerivedFromRow(row);
  // not relaxed; only reset if sourced from this row
  else if (colLowerSource[col] == row || colUpperSource[col] == row)
    resetColImpliedBounds(col, row);

  // modifications to row invalidate lifting opportunities
  clearLiftingOpportunities(row);

  // inform implication table about row modification
  if (mipsolver != nullptr) mipsolver->mipdata_->implications.rowModified(row);
}

void HPresolve::changeRowLower(HighsInt row, double newLower,
                               bool skipRowDualUpdate) {
  double oldLower = model->row_lower_[row];
  if (oldLower == newLower) return;
  model->row_lower_[row] = newLower;
  recordSide(row, oldLower);
  recordSide(row, newLower);

  if (!skipRowDualUpdate) {
    if (oldLower == -kHighsInf && newLower != -kHighsInf) {
      // row gained a finite lower bound: dual upper bound loosens from 0
      // to kHighsInf, so implied dual bounds derived through columns in
      // this row may be stale (too tight) and must be reset
      changeRowDualUpper(row, kHighsInf);
      for (const HighsSliceNonzero& nz : getRowVector(row))
        resetRowDualImpliedBoundsDerivedFromCol(nz.index());
    } else if (oldLower != -kHighsInf && newLower == -kHighsInf) {
      // row lost its finite lower bound: dual upper bound tightens from
      // kHighsInf to 0; existing implied dual bounds remain valid and new
      // tightening opportunities are picked up by updateRowDualImpliedBounds
      changeRowDualUpper(row, 0.0);
    }
  }

  // tightening preserves validity of column implied bounds; only reset on
  // loosening. all implied bounds derived from the row are reset, since an
  // implied equation uses the lower bound for both sides of the row
  if (newLower < oldLower) resetColImpliedBoundsDerivedFromRow(row);
  if (mipsolver != nullptr) mipsolver->mipdata_->implications.rowModified(row);
  markChangedRow(row);
}

void HPresolve::changeRowUpper(HighsInt row, double newUpper,
                               bool skipRowDualUpdate) {
  double oldUpper = model->row_upper_[row];
  if (oldUpper == newUpper) return;
  model->row_upper_[row] = newUpper;
  recordSide(row, oldUpper);
  recordSide(row, newUpper);

  if (!skipRowDualUpdate) {
    if (oldUpper == kHighsInf && newUpper != kHighsInf) {
      // row gained a finite upper bound: dual lower bound loosens from 0
      // to -kHighsInf, so implied dual bounds derived through columns in
      // this row may be stale (too tight) and must be reset
      changeRowDualLower(row, -kHighsInf);
      for (const HighsSliceNonzero& nz : getRowVector(row))
        resetRowDualImpliedBoundsDerivedFromCol(nz.index());
    } else if (oldUpper != kHighsInf && newUpper == kHighsInf) {
      // row lost its finite upper bound: dual lower bound tightens from
      // -kHighsInf to 0; existing implied dual bounds remain valid and new
      // tightening opportunities are picked up by updateRowDualImpliedBounds
      changeRowDualLower(row, 0.0);
    }
  }

  // tightening preserves validity of column implied bounds; only reset on
  // loosening. all implied bounds derived from the row are reset, since an
  // implied equation uses the upper bound for both sides of the row
  if (newUpper > oldUpper) resetColImpliedBoundsDerivedFromRow(row);
  if (mipsolver != nullptr) mipsolver->mipdata_->implications.rowModified(row);
  markChangedRow(row);
}

void HPresolve::addToRowLower(HighsInt row, const HighsCDouble& delta) {
  if (model->row_lower_[row] == -kHighsInf) return;
  changeRowLower(row, static_cast<double>(model->row_lower_[row] + delta));
}

void HPresolve::addToRowUpper(HighsInt row, const HighsCDouble& delta) {
  if (model->row_upper_[row] == kHighsInf) return;
  changeRowUpper(row, static_cast<double>(model->row_upper_[row] + delta));
}

HighsInt HPresolve::findNonzero(HighsInt row, HighsInt col) {
  if (rowroot[row] == -1) return -1;

  auto get_row_left = [&](HighsInt pos) -> HighsInt& { return ARleft[pos]; };
  auto get_row_right = [&](HighsInt pos) -> HighsInt& { return ARright[pos]; };
  auto get_row_key = [&](HighsInt pos) { return Acol[pos]; };
  rowroot[row] =
      highs_splay(col, rowroot[row], get_row_left, get_row_right, get_row_key);

  if (Acol[rowroot[row]] == col) return rowroot[row];

  return -1;
}

void HPresolve::shrinkProblem(HighsPostsolveStack& postsolve_stack) {
  //  printf("HPresolve::shrinkProblem: numDeletedCols = %d; numDeletedRows =
  //  %d\n",
  //         int(numDeletedCols), int(numDeletedRows));
  // The final call to shrinkProblem, or if it's called on return from
  //  if (numDeletedCols == 0 && numDeletedRows == 0) return;
  HighsInt oldNumCol = model->num_col_;
  HighsInt oldNumRow = model->num_row_;
  // If HPresolve::shrinkProblem has been called before setting up the
  // full presolve data structures - implying that presolve has
  // terminated in HPresolveInitialSweep::run, when the model is
  // up-to-date, so no shrinkage is required
  if (!hasPresolveDataStructures()) return;
  assert(colDeleted.size() == static_cast<size_t>(oldNumCol));
  assert(rowDeleted.size() == static_cast<size_t>(oldNumRow));
#ifndef NDEBUG
  // the clique table has to be up to date: a column in a clique is a binary
  // column of the problem, otherwise a reduction that deleted the column or
  // changed its meaning has not updated the clique table
  if (presolveCliqueTable.isActive()) {
    for (HighsInt col = 0; col != oldNumCol; ++col)
      assert(!presolveCliqueTable.isColInClique(col) ||
             (!colDeleted[col] &&
              model->integrality_[col] != HighsVarType::kContinuous &&
              model->col_lower_[col] == 0.0 && model->col_upper_[col] == 1.0));
  }
#endif
  model->num_col_ = 0;
  model->num_row_ = 0;
  std::vector<HighsInt> newColIndex(oldNumCol);
  std::vector<HighsInt> newRowIndex(oldNumRow);
  const bool have_col_names = model->col_names_.size() > 0;
  const bool have_row_names = model->row_names_.size() > 0;
  assert(!have_col_names ||
         model->col_names_.size() == static_cast<size_t>(oldNumCol));
  assert(!have_row_names ||
         model->row_names_.size() == static_cast<size_t>(oldNumRow));
  // Shrink the col data
  for (HighsInt i = 0; i != oldNumCol; ++i) {
    if (colDeleted[i])
      newColIndex[i] = -1;
    else {
      newColIndex[i] = model->num_col_++;
      if (newColIndex[i] < i) {
        model->col_cost_[newColIndex[i]] = model->col_cost_[i];
        costError[newColIndex[i]] = costError[i];
        colLowerError[newColIndex[i]] = colLowerError[i];
        colUpperError[newColIndex[i]] = colUpperError[i];
        colLowerValueError[newColIndex[i]] = colLowerValueError[i];
        colUpperValueError[newColIndex[i]] = colUpperValueError[i];
        model->col_lower_[newColIndex[i]] = model->col_lower_[i];
        model->col_upper_[newColIndex[i]] = model->col_upper_[i];
        assert(!std::isnan(model->col_lower_[newColIndex[i]]));
        assert(!std::isnan(model->col_upper_[newColIndex[i]]));
        model->integrality_[newColIndex[i]] = model->integrality_[i];
        implColLower[newColIndex[i]] = implColLower[i];
        implColUpper[newColIndex[i]] = implColUpper[i];
        colLowerSource[newColIndex[i]] = colLowerSource[i];
        colUpperSource[newColIndex[i]] = colUpperSource[i];
        implRowDualSourceByCol[newColIndex[i]] = implRowDualSourceByCol[i];
        colhead[newColIndex[i]] = colhead[i];
        colsize[newColIndex[i]] = colsize[i];
        if (have_col_names)
          model->col_names_[newColIndex[i]] = std::move(model->col_names_[i]);
        changedColFlag[newColIndex[i]] = changedColFlag[i];
        colInCheckedEquation[newColIndex[i]] = colInCheckedEquation[i];
      }
    }
  }
  if (model->fme_obj_col_ >= 0)
    model->fme_obj_col_ = newColIndex[model->fme_obj_col_];
  colDeleted.assign(model->num_col_, false);
  model->col_cost_.resize(model->num_col_);
  model->col_lower_.resize(model->num_col_);
  model->col_upper_.resize(model->num_col_);
  model->integrality_.resize(model->num_col_);
  implColLower.resize(model->num_col_);
  implColUpper.resize(model->num_col_);
  colLowerSource.resize(model->num_col_);
  colUpperSource.resize(model->num_col_);
  implRowDualSourceByCol.resize(model->num_col_);
  colhead.resize(model->num_col_);
  colsize.resize(model->num_col_);
  if (have_col_names) model->col_names_.resize(model->num_col_);
  changedColFlag.resize(model->num_col_);
  colInCheckedEquation.resize(model->num_col_);
  numDeletedCols = 0;
  // Shrink the row data
  for (HighsInt i = 0; i != oldNumRow; ++i) {
    if (rowDeleted[i])
      newRowIndex[i] = -1;
    else {
      newRowIndex[i] = model->num_row_++;
      if (newRowIndex[i] < i) {
        model->row_lower_[newRowIndex[i]] = model->row_lower_[i];
        model->row_upper_[newRowIndex[i]] = model->row_upper_[i];
        assert(!std::isnan(model->row_lower_[newRowIndex[i]]));
        assert(!std::isnan(model->row_upper_[newRowIndex[i]]));
        rowMagnitude[newRowIndex[i]] = rowMagnitude[i];
        rowRounded[newRowIndex[i]] = rowRounded[i];
        rowLargestSide[newRowIndex[i]] = rowLargestSide[i];
        rowUnit[newRowIndex[i]] = rowUnit[i];
        rowShrinkage[newRowIndex[i]] = rowShrinkage[i];
        rowLostTerms[newRowIndex[i]] = rowLostTerms[i];
        rowDualLower[newRowIndex[i]] = rowDualLower[i];
        rowDualUpper[newRowIndex[i]] = rowDualUpper[i];
        implRowDualLower[newRowIndex[i]] = implRowDualLower[i];
        implRowDualUpper[newRowIndex[i]] = implRowDualUpper[i];
        rowDualLowerSource[newRowIndex[i]] = rowDualLowerSource[i];
        rowDualUpperSource[newRowIndex[i]] = rowDualUpperSource[i];
        colImplSourceByRow[newRowIndex[i]] = colImplSourceByRow[i];
        rowroot[newRowIndex[i]] = rowroot[i];
        rowsize[newRowIndex[i]] = rowsize[i];
        rowsizeInteger[newRowIndex[i]] = rowsizeInteger[i];
        rowsizeImplInt[newRowIndex[i]] = rowsizeImplInt[i];
        rowsizeSingleton[newRowIndex[i]] = rowsizeSingleton[i];
        if (have_row_names)
          model->row_names_[newRowIndex[i]] = std::move(model->row_names_[i]);
        changedRowFlag[newRowIndex[i]] = changedRowFlag[i];
        singleEquationChecked[newRowIndex[i]] = singleEquationChecked[i];
      }
    }
  }
  for (HighsInt i = 0; i != model->num_col_; ++i) {
    if (colLowerSource[i] != -1)
      colLowerSource[i] = newRowIndex[colLowerSource[i]];
    if (colUpperSource[i] != -1)
      colUpperSource[i] = newRowIndex[colUpperSource[i]];
  }

  for (HighsInt i = 0; i != model->num_row_; ++i) {
    if (rowDualLowerSource[i] != -1)
      rowDualLowerSource[i] = newColIndex[rowDualLowerSource[i]];
    if (rowDualUpperSource[i] != -1)
      rowDualUpperSource[i] = newColIndex[rowDualUpperSource[i]];
  }

  for (HighsInt i = 0; i != model->num_col_; ++i) {
    std::set<HighsInt> newSet;
    std::for_each(implRowDualSourceByCol[i].cbegin(),
                  implRowDualSourceByCol[i].cend(), [&](const HighsInt& row) {
                    if (newRowIndex[row] != -1)
                      newSet.emplace(newRowIndex[row]);
                  });
    implRowDualSourceByCol[i] = std::move(newSet);
  }

  for (HighsInt i = 0; i != model->num_row_; ++i) {
    std::set<HighsInt> newSet;
    std::for_each(colImplSourceByRow[i].cbegin(), colImplSourceByRow[i].cend(),
                  [&](const HighsInt& col) {
                    if (newColIndex[col] != -1)
                      newSet.emplace(newColIndex[col]);
                  });
    colImplSourceByRow[i] = std::move(newSet);
  }
  rowDeleted.assign(model->num_row_, false);
  model->row_lower_.resize(model->num_row_);
  model->row_upper_.resize(model->num_row_);
  costError.resize(model->num_col_);
  colLowerError.resize(model->num_col_);
  colUpperError.resize(model->num_col_);
  colLowerValueError.resize(model->num_col_);
  colUpperValueError.resize(model->num_col_);
  rowMagnitude.resize(model->num_row_);
  rowRounded.resize(model->num_row_);
  rowLargestSide.resize(model->num_row_);
  rowUnit.resize(model->num_row_);
  rowShrinkage.resize(model->num_row_);
  rowLostTerms.resize(model->num_row_);
  rowDualLower.resize(model->num_row_);
  rowDualUpper.resize(model->num_row_);
  implRowDualLower.resize(model->num_row_);
  implRowDualUpper.resize(model->num_row_);
  rowDualLowerSource.resize(model->num_row_);
  rowDualUpperSource.resize(model->num_row_);
  colImplSourceByRow.resize(model->num_row_);
  rowroot.resize(model->num_row_);
  rowsize.resize(model->num_row_);
  rowsizeInteger.resize(model->num_row_);
  rowsizeImplInt.resize(model->num_row_);
  rowsizeSingleton.resize(model->num_row_);
  if (have_row_names) model->row_names_.resize(model->num_row_);
  changedRowFlag.resize(model->num_row_);
  singleEquationChecked.resize(model->num_row_);

  numDeletedRows = 0;
  postsolve_stack.compressIndexMaps(newRowIndex, newColIndex);
  impliedRowBounds.shrink(newRowIndex, model->num_row_);
  impliedDualRowBounds.shrink(newColIndex, model->num_col_);

  for (size_t i = 0; i != Avalue.size(); ++i) {
    if (Avalue[i] == 0) continue;
    assert(newColIndex[Acol[i]] != -1);
    assert(newRowIndex[Arow[i]] != -1);
    Acol[i] = newColIndex[Acol[i]];
    Arow[i] = newRowIndex[Arow[i]];
  }

  // update index sets
  for (HighsInt& singCol : singletonColumns) singCol = newColIndex[singCol];
  singletonColumns.erase(
      std::remove(singletonColumns.begin(), singletonColumns.end(), -1),
      singletonColumns.end());

  for (HighsInt& chgCol : changedColIndices) chgCol = newColIndex[chgCol];
  changedColIndices.erase(
      std::remove(changedColIndices.begin(), changedColIndices.end(), -1),
      changedColIndices.end());

  for (HighsInt& singRow : singletonRows) singRow = newRowIndex[singRow];
  singletonRows.erase(
      std::remove(singletonRows.begin(), singletonRows.end(), -1),
      singletonRows.end());

  for (HighsInt& chgRow : changedRowIndices) chgRow = newRowIndex[chgRow];
  changedRowIndices.erase(
      std::remove(changedRowIndices.begin(), changedRowIndices.end(), -1),
      changedRowIndices.end());

  for (auto& rowColPair : substitutionOpportunities) {
    // skip deleted elements
    if (rowColPair.first == -1) continue;
    rowColPair.first = newRowIndex[rowColPair.first];
    rowColPair.second = newColIndex[rowColPair.second];
  }
  substitutionOpportunities.erase(
      std::remove_if(substitutionOpportunities.begin(),
                     substitutionOpportunities.end(),
                     [&](const std::pair<HighsInt, HighsInt>& p) {
                       return p.first == -1 || p.second == -1;
                     }),
      substitutionOpportunities.end());

  // todo remove equation set and replace with a vector of doubleton eqs
  equations.clear();
  eqiters.assign(model->num_row_, equations.end());
  for (HighsInt i = 0; i != model->num_row_; ++i) {
    if (isEquation(i)) eqiters[i] = equations.emplace(rowsize[i], i).first;
  }

  if (mipsolver != nullptr) {
    rebuildMipData(postsolve_stack, newColIndex, newRowIndex);

    for (HighsInt i = 0; i != oldNumCol; ++i)
      if (newColIndex[i] != -1) numProbes[newColIndex[i]] = numProbes[i];

    mipsolver->mipdata_->debugSolution.shrink(newColIndex);
    numProbes.resize(model->num_col_);
  }
  // Need to set the constraint matrix dimensions
  model->setMatrixDimensions();
  // Need to reset current number of deleted rows and columns in logging
  analysis_.resetNumDeleted();
}

void HPresolve::rebuildMipData(const HighsPostsolveStack& postsolve_stack,
                               const std::vector<HighsInt>& newColIndex,
                               const std::vector<HighsInt>& newRowIndex) {
  mipsolver->mipdata_->rowMatrixSet = false;
  mipsolver->mipdata_->objectiveFunction = HighsObjectiveFunction(*mipsolver);
  mipsolver->mipdata_->getDomain() = HighsDomain(*mipsolver);
  // The solve ends at the time limit without a look at the cliques, and
  // rebuilding a large table takes seconds. The model doesn't need them, so an
  // empty table is valid
  if (mipsolver->mipdata_->getDomain().timeLimitReached())
    mipsolver->mipdata_->cliquetable = HighsCliqueTable(model->num_col_);
  else
    mipsolver->mipdata_->cliquetable.rebuild(model->num_col_, postsolve_stack,
                                             mipsolver->mipdata_->getDomain(),
                                             newColIndex, newRowIndex);
  presolveCliqueTable.rebuild(mipsolver->mipdata_->cliquetable);
  mipsolver->mipdata_->implications.rebuild(model->num_col_, newColIndex,
                                            newRowIndex);
  mipsolver->mipdata_->getCutPool() =
      HighsCutPool(mipsolver->model_->num_col_,
                   mipsolver->options_mip_->mip_pool_age_limit,
                   mipsolver->options_mip_->mip_pool_soft_limit, 0);
  mipsolver->mipdata_->getConflictPool() =
      HighsConflictPool(5 * mipsolver->options_mip_->mip_pool_age_limit,
                        mipsolver->options_mip_->mip_pool_soft_limit);
}

void HPresolve::mergeColumns(HighsPostsolveStack& postsolve_stack) {
  // merging changes the whole search, so it has to remove a good part of the
  // columns
  const double kMinReduction = 0.05;
  const HighsInt num_col = model->num_col_;
  const HighsInt num_row = model->num_row_;
  HighsColumnMerging merging(*model);
  if (!merging.findClasses(kMinReduction, options->small_matrix_value)) return;
  merging.mergeModel(*model, rowMagnitude, costError);
  mipsolver->mipdata_->rowSideMagnitude = rowMagnitude;
  mipsolver->mipdata_->rowCoefError.assign(model->num_row_, 0.0);
  for (HighsInt row = 0; row != num_row; ++row)
    if (merging.newRowIndex()[row] != -1) {
      rowShrinkage[merging.newRowIndex()[row]] = rowShrinkage[row];
      rowLostTerms[merging.newRowIndex()[row]] = rowLostTerms[row];
    }
  rowShrinkage.resize(model->num_row_);
  rowLostTerms.resize(model->num_row_);
  colLowerError = merging.mergeBoundErrors(colLowerError);
  colUpperError = merging.mergeBoundErrors(colUpperError);
  colLowerValueError = merging.mergeBoundErrors(colLowerValueError);
  colUpperValueError = merging.mergeBoundErrors(colUpperValueError);
  merging.addReduction(postsolve_stack);
  rebuildMipData(postsolve_stack, merging.newColIndex(), merging.newRowIndex());
  mipsolver->mipdata_->debugSolution.shrink(merging.newColIndex());
  highsLogUser(options->log_options, HighsLogType::kInfo,
               "Merging %d classes of interchangeable columns: columns %d -> "
               "%d, rows %d -> %d\n",
               int(merging.numClasses()), int(num_col), int(model->num_col_),
               int(num_row), int(model->num_row_));
}

bool HPresolve::isCancelled(double val, HighsInt col, double error,
                            double maxTerm) const {
  // whether the coefficient val of column col can be taken as zero: rounding
  // errors, which error bounds, may have left it, or its term is negligible for
  // every value of the column. a coefficient that is only small in itself can
  // still count over the range of the column
  return std::abs(val) <= options->small_matrix_value &&
         (std::abs(val) <= error ||
          termIsZero(val, model->col_lower_[col], model->col_upper_[col],
                     maxTerm));
}

void HPresolve::relaxRowForTerm(HighsInt row, HighsInt col, double val,
                                double error, bool relax_equation) {
  if (val == 0.0 && error == 0.0) return;
  const double atLower = val * model->col_lower_[col];
  const double atUpper = val * model->col_upper_[col];
  // an infinite bound is left only for a value that is zero up to underflow
  if (!std::isfinite(atLower) || !std::isfinite(atUpper)) return;
  // The coefficient may be a rounding error or not, so the row misses its sides
  // by up to the term. The sides of an equation stay equal as well, since the
  // term would make it a ranged row. Such terms count as an error of the sides,
  // and add up. error is a multiple of the rounding error that val can have. A
  // small part of it covers that. So a val of zero has a term as well, unless
  // it is exact
  if (std::abs(val) <= error || (isEquation(row) && !relax_equation)) {
    const double term = std::max(std::abs(model->col_lower_[col]),
                                 std::abs(model->col_upper_[col])) *
                        (std::abs(val) + 0.05 * error);
    // most coefficients that cancel to zero are zero. one that counts for less
    // than the rounding error of a side doesn't mark the row as rounded. but if
    // the row has lost a term, then its error has that too, and such ones can
    // add up to more
    if (val == 0.0 && rowLostTerms[row] == 0.0 && term <= sideError(row))
      return;
    rowMagnitude[row] = std::max(1.0, sideMagnitude(row)) + term / kHighsTiny;
    rowRounded[row] = true;
    rowLostTerms[row] += term;
    return;
  }
  // a side has a rounding error of its own, which must not outweigh the term.
  // room for more than a small part of the feasibility tolerance would let in
  // points that miss the row by more than the tolerance
  auto sideError = [&](double side) {
    const double size = std::max(1.0, std::abs(side));
    return std::min(kCoefficientError * size,
                    std::max(0.1 * primal_feastol,
                             std::numeric_limits<double>::epsilon() * size));
  };
  addToRowLower(row, -static_cast<HighsCDouble>(std::max(atLower, atUpper)) -
                         sideError(model->row_lower_[row]));
  addToRowUpper(row, -static_cast<HighsCDouble>(std::min(atLower, atUpper)) +
                         sideError(model->row_upper_[row]));
}

void HPresolve::addToMatrix(const HighsInt row, const HighsInt col,
                            const HighsCDouble& val, const double error) {
  HighsInt pos = findNonzero(row, col);

  markChangedRow(row);
  markChangedCol(col);

  if (pos == -1) {
    // the product of two small coefficients can be negligible as well. an LP
    // keeps it as before, unless it is zero. a stored coefficient is never
    // zero: zero marks a free position, and the sizes of rows and columns count
    // the others
    const double value = static_cast<double>(val);
    const double valueError = errorOfStored(val, error);
    if (value == 0.0 ||
        (mipsolver != nullptr && isCancelled(value, row, col, valueError))) {
      relaxRowForTerm(row, col, value, valueError);
      return;
    }
    if (freeslots.empty()) {
      pos = static_cast<HighsInt>(Avalue.size());
      Avalue.push_back(value);
      Aerror.push_back(valueError);
      Arow.push_back(row);
      Acol.push_back(col);
      Anext.push_back(-1);
      Aprev.push_back(-1);
      ARleft.push_back(-1);
      ARright.push_back(-1);
    } else {
      pos = freeslots.back();
      freeslots.pop_back();
      Avalue[pos] = value;
      Aerror[pos] = valueError;
      Arow[pos] = row;
      Acol[pos] = col;
      Aprev[pos] = -1;
    }

    link(pos);
    matrixNonZeroChanged(row, col, 0.0, value, false, false);

  } else {
    const double sum = static_cast<double>(Avalue[pos] + val);
    const double sumError = errorOfSum(Avalue[pos], Aerror[pos], val, error);
    if (isCancelled(sum, row, col, sumError))
      relaxRowForTerm(row, col, sum, sumError);
    setNonzero(pos, sum, sumError);
  }
}

void HPresolve::setNonzero(HighsInt pos, double val, double error) {
  const HighsInt row = Arow[pos];
  const HighsInt col = Acol[pos];

  markChangedRow(row);
  markChangedCol(col);

  Aerror[pos] = error;
  if (isCancelled(val, row, col, error)) {
    unlink(pos);
  } else {
    // store the new coefficient before the activities are updated, since
    // the resets in matrixNonZeroChanged may update implied bounds in a
    // cascade, which requires the modified matrix
    const double oldCoef = Avalue[pos];
    Avalue[pos] = val;
    matrixNonZeroChanged(row, col, oldCoef, val, false, false);
    // Most of a coefficient can cancel, and what is left keeps the error of
    // what was there. Over the range of the column that is an error of the row,
    // like one of its sides. error is a multiple of the rounding errors, and a
    // fifth of it covers them
    const double size =
        std::max(std::abs(std::max(model->col_lower_[col], implColLower[col])),
                 std::abs(std::min(model->col_upper_[col], implColUpper[col])));
    if (error > 10 * kCoefficientError * std::abs(val) && size != kHighsInf)
      increaseRowMagnitude(row, 0.2 * error * size / kHighsTiny);
  }
}

double HPresolve::roundUp(const HighsCDouble& val) {
  const double rounded = static_cast<double>(val);
  // a difference that is much smaller than the spacing of doubles comes from
  // the extended precision itself
  return static_cast<double>(val - rounded) > 1e-22 * std::fabs(rounded)
             ? std::nextafter(rounded, kHighsInf)
             : rounded;
}

bool HPresolve::replaceNonzeros(HighsInt row, bool isUpper,
                                const std::vector<NonzeroChange>& changes,
                                double error) {
  if (changes.empty()) return false;
  auto errorOf = [&](const NonzeroChange& change) {
    return error + kCoefficientError * std::abs(change.val);
  };

  // shift the side by the coefficients as they will be stored, and round it so
  // that the row does not become tighter
  HighsCDouble side = isUpper ? model->row_upper_[row] : model->row_lower_[row];
  for (const NonzeroChange& change : changes) {
    const HighsInt col = Acol[change.pos];
    side += (static_cast<HighsCDouble>(change.val) - Avalue[change.pos]) *
            change.colBound;
    // a negligible term is dropped. the row must still allow for the value of
    // the term that helps most to satisfy it
    if (change.val != 0.0 &&
        isCancelled(change.val, row, col, errorOf(change)))
      side -= static_cast<HighsCDouble>(change.val) *
              (isUpper == (change.val > 0.0) ? model->col_lower_[col]
                                             : model->col_upper_[col]);
  }
  const double newSide = isUpper ? roundUp(side) : -roundUp(-side);
  if (std::fabs(static_cast<double>(side - newSide)) > 0.1 * primal_feastol)
    return false;

  // the side now holds a part of the old terms, with the error that they had.
  // the new coefficients can be far too small to show it
  const bool rounded = std::any_of(
      changes.begin(), changes.end(), [&](const NonzeroChange& change) {
        return !isShort(Avalue[change.pos]) || !isShort(change.val) ||
               !isShort(change.colBound) || isInexact(change.pos) ||
               usedBoundError(Acol[change.pos]) != 0.0;
      });
  increaseRowMagnitude(row, termError(row) / kHighsTiny, rounded);

  for (const NonzeroChange& change : changes)
    setNonzero(change.pos, change.val, errorOf(change));
  if (isUpper)
    changeRowUpper(row, newSide);
  else
    changeRowLower(row, newSide);
  return true;
}

bool HPresolve::addToMatrix(
    HighsPostsolveStack& postsolve_stack, const std::vector<double>& row_lower,
    const std::vector<double>& row_upper,
    const std::vector<std::vector<HighsInt>>& row_indices,
    const std::vector<std::vector<double>>& row_values,
    const std::vector<std::vector<double>>& row_errors) {
  // update number of rows
  HighsInt num_rows = static_cast<HighsInt>(row_indices.size());
  if (num_rows == 0) return true;
  HighsInt oldNumRows = model->num_row_;
  model->num_row_ += num_rows;
  model->a_matrix_.num_row_ += num_rows;

  // resize postsolve vectors
  postsolve_stack.appendRowsToModel(num_rows);

  // add row bounds
  model->row_lower_.insert(model->row_lower_.end(), row_lower.begin(),
                           row_lower.end());
  model->row_upper_.insert(model->row_upper_.end(), row_upper.begin(),
                           row_upper.end());

  // initialise row sizes
  if (!okResize(rowMagnitude, model->num_row_, 0.0)) return false;
  if (!okResize(rowRounded, model->num_row_, HighsBool{false})) return false;
  if (!okResize(rowLargestSide, model->num_row_, 0.0)) return false;
  if (!okResize(rowUnit, model->num_row_, 1.0)) return false;
  if (!okResize(rowShrinkage, model->num_row_, 1.0)) return false;
  if (!okResize(rowLostTerms, model->num_row_, 0.0)) return false;
  if (!okResize(rowroot, model->num_row_, HighsInt{-1})) return false;
  if (!okResize(rowsize, model->num_row_, HighsInt{0})) return false;
  if (!okResize(rowsizeInteger, model->num_row_, HighsInt{0})) return false;
  if (!okResize(rowsizeImplInt, model->num_row_, HighsInt{0})) return false;
  if (!okResize(rowsizeSingleton, model->num_row_, HighsInt{0})) return false;

  // initialise row duals
  if (!okResize(rowDualLower, model->num_row_, -kHighsInf)) return false;
  if (!okResize(rowDualUpper, model->num_row_, kHighsInf)) return false;
  for (HighsInt i = oldNumRows; i < model->num_row_; i++) {
    if (model->row_lower_[i] == -kHighsInf) rowDualUpper[i] = 0;
    if (model->row_upper_[i] == kHighsInf) rowDualLower[i] = 0;
  }

  // initialise implied row duals
  if (!okResize(implRowDualLower, model->num_row_, -kHighsInf)) return false;
  if (!okResize(implRowDualUpper, model->num_row_, kHighsInf)) return false;
  if (!okResize(rowDualLowerSource, model->num_row_, HighsInt{-1}))
    return false;
  if (!okResize(rowDualUpperSource, model->num_row_, HighsInt{-1}))
    return false;
  if (!okResize(colImplSourceByRow, model->num_row_, std::set<HighsInt>{}))
    return false;

  // initialise flags
  if (!okResize(changedRowFlag, model->num_row_, uint8_t{0})) return false;
  if (!okResize(rowDeleted, model->num_row_, uint8_t{0})) return false;
  if (!okResize(singleEquationChecked, model->num_row_, uint8_t{0}))
    return false;

  // initialise row names
  if (!okResize(model->row_names_, model->num_row_, std::string{}))
    return false;

  // resize vector for equations
  if (!okResize(eqiters, model->num_row_, equations.end())) return false;

  // resize vectors for implied row bounds
  impliedRowBounds.setNumSums(model->num_row_);

  // set bound arrays again (pointers may get invalidated by reallocation)
  impliedDualRowBounds.setBoundArrays(
      rowDualLower.data(), rowDualUpper.data(), implRowDualLower.data(),
      implRowDualUpper.data(), rowDualLowerSource.data(),
      rowDualUpperSource.data());

  if (mipsolver != nullptr)
    mipsolver->mipdata_->implications.resize(mipsolver->numCol(),
                                             mipsolver->numRow());

  for (HighsInt i = 0; i < num_rows; i++) {
    // new row index
    HighsInt row = oldNumRows + i;

    // add non-zeros
    for (size_t j = 0; j < row_indices[i].size(); j++)
      addToMatrix(row, row_indices[i][j], row_values[i][j],
                  row_errors.empty()
                      ? kCoefficientError * std::abs(row_values[i][j])
                      : row_errors[i][j]);

    // add row singleton
    if (rowsize[row] == 1) singletonRows.push_back(row);

    // add equation
    if (isEquation(row))
      eqiters[row] = equations.emplace(rowsize[row], row).first;
  }

  return true;
}

bool HPresolve::addToMatrix(HighsPostsolveStack& postsolve_stack,
                            double row_lower, double row_upper,
                            const std::vector<HighsInt>& row_indices,
                            const std::vector<double>& row_values,
                            const std::vector<double>& row_errors) {
  std::vector<std::vector<double>> errors;
  if (!row_errors.empty()) errors.push_back(row_errors);
  return addToMatrix(postsolve_stack, std::vector<double>{row_lower},
                     std::vector<double>{row_upper},
                     std::vector<std::vector<HighsInt>>{row_indices},
                     std::vector<std::vector<double>>{row_values}, errors);
}

HighsTripletListSlice HPresolve::getColumnVector(HighsInt col) const {
  return HighsTripletListSlice(Arow.data(), Avalue.data(), Anext.data(),
                               colhead[col]);
}

HighsTripletTreeSlicePreOrder HPresolve::getRowVector(HighsInt row) const {
  return HighsTripletTreeSlicePreOrder(
      Acol.data(), Avalue.data(), ARleft.data(), ARright.data(), rowroot[row]);
}

HighsTripletTreeSliceInOrder HPresolve::getSortedRowVector(HighsInt row) const {
  return HighsTripletTreeSliceInOrder(Acol.data(), Avalue.data(), ARleft.data(),
                                      ARright.data(), rowroot[row]);
}

void HPresolve::markRowDeleted(HighsInt row) {
  assert(!analysis_.logging_on_);
  assert(!rowDeleted[row]);

  // remove the row from the set of equations. its sides may be undefined, as a
  // term beyond the largest double leaves them, and then they aren't equal
  if (eqiters[row] != equations.end()) {
    equations.erase(eqiters[row]);
    eqiters[row] = equations.end();
  }

  // prevents row from being added to change vector
  changedRowFlag[row] = true;
  rowDeleted[row] = true;
  ++numDeletedRows;
  singleEquationChecked[row] = false;
}

void HPresolve::markColDeleted(HighsInt col) {
  assert(!analysis_.logging_on_);
  assert(!colDeleted[col]);

  // prevents col from being added to change vector
  changedColFlag[col] = true;
  colDeleted[col] = true;
  ++numDeletedCols;
  if (col == model->fme_obj_col_) model->fme_obj_col_ = -1;
  presolveCliqueTable.eliminateCol(col);
}

HPresolve::Result HPresolve::changeColUpper(HighsInt col, double newUpper,
                                            double error, double valueError) {
  // the bound of an integer column is rounded
  const bool isContinuous =
      model->integrality_[col] == HighsVarType::kContinuous;
  colUpperError[col] = isContinuous ? storedBoundError(newUpper, error) : 0.0;
  colUpperValueError[col] = isContinuous ? valueError : 0.0;
  if (!isContinuous) {
    newUpper = std::floor(newUpper + primal_feastol);
    if (newUpper == model->col_upper_[col]) return Result::kOk;
  }

  double oldUpper = model->col_upper_[col];
  model->col_upper_[col] = newUpper;

  HPRESOLVE_CHECKED_CALL(checkColBounds(col));

  for (const HighsSliceNonzero& nonzero : getColumnVector(col)) {
    impliedRowBounds.updatedVarUpper(nonzero.index(), col, nonzero.value(),
                                     oldUpper);
    markChangedRow(nonzero.index());
  }

  // the following resets are done after the primal activities are updated,
  // since they may change the implied bounds of this column in a cascade

  // a relaxed upper bound increases (decreases) the maximal (minimal) activity
  // of the row for a positive (negative) coefficient, which invalidates the
  // implied bounds of the other columns derived from the lower (upper) side of
  // the row
  if (newUpper > oldUpper)
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      resetColImpliedBoundsDerivedFromRowSide(nonzero.index(),
                                              nonzero.value() > 0, col);

  // a tighter upper bound may no longer be strictly implied; then the <= side
  // of the dual constraint is lost
  resetRowDualImpliedBoundsIfDualSideLost(col, false);
  if (mipsolver != nullptr &&
      model->col_lower_[col] == model->col_upper_[col]) {
    HPRESOLVE_CHECKED_CALL(
        updateCliqueTableFixedCol(col, model->col_lower_[col]));
  }
  return Result::kOk;
}

HPresolve::Result HPresolve::changeColLower(HighsInt col, double newLower,
                                            double error, double valueError) {
  // the bound of an integer column is rounded
  const bool isContinuous =
      model->integrality_[col] == HighsVarType::kContinuous;
  colLowerError[col] = isContinuous ? storedBoundError(newLower, error) : 0.0;
  colLowerValueError[col] = isContinuous ? valueError : 0.0;
  if (!isContinuous) {
    newLower = std::ceil(newLower - primal_feastol);
    if (newLower == model->col_lower_[col]) return Result::kOk;
  }

  double oldLower = model->col_lower_[col];
  model->col_lower_[col] = newLower;

  HPRESOLVE_CHECKED_CALL(checkColBounds(col));

  for (const HighsSliceNonzero& nonzero : getColumnVector(col)) {
    impliedRowBounds.updatedVarLower(nonzero.index(), col, nonzero.value(),
                                     oldLower);
    markChangedRow(nonzero.index());
  }

  // the following resets are done after the primal activities are updated,
  // since they may change the implied bounds of this column in a cascade

  // a relaxed lower bound decreases (increases) the minimal (maximal) activity
  // of the row for a positive (negative) coefficient, which invalidates the
  // implied bounds of the other columns derived from the upper (lower) side of
  // the row
  if (newLower < oldLower)
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      resetColImpliedBoundsDerivedFromRowSide(nonzero.index(),
                                              nonzero.value() < 0, col);

  // a tighter lower bound may no longer be strictly implied; then the >= side
  // of the dual constraint is lost
  resetRowDualImpliedBoundsIfDualSideLost(col, true);
  if (mipsolver != nullptr &&
      model->col_lower_[col] == model->col_upper_[col]) {
    HPRESOLVE_CHECKED_CALL(
        updateCliqueTableFixedCol(col, model->col_lower_[col]));
  }
  return Result::kOk;
}

HPresolve::Result HPresolve::changeColBounds(HighsInt col, double newLower,
                                             double newUpper, double lowerError,
                                             double upperError) {
  if (newLower > model->col_upper_[col]) {
    // change upper bound first
    HPRESOLVE_CHECKED_CALL(changeColUpper(col, newUpper, upperError));
    HPRESOLVE_CHECKED_CALL(changeColLower(col, newLower, lowerError));
  } else {
    // change lower bound first
    HPRESOLVE_CHECKED_CALL(changeColLower(col, newLower, lowerError));
    HPRESOLVE_CHECKED_CALL(changeColUpper(col, newUpper, upperError));
  }
  return Result::kOk;
}

HPresolve::Result HPresolve::checkColBounds(HighsInt col, bool* isFixed) {
  assert(!colDeleted[col]);
  double boundDiff = model->col_upper_[col] - model->col_lower_[col];
  if (isFixed != nullptr) *isFixed = false;
  // With reference to #3768, fixing variables by rounding like this
  //
  // if (boundDiff <= primal_feastol &&
  //    (boundDiff <= options->small_matrix_value ||
  //     getMaxAbsColVal(col) * boundDiff <= primal_feastol)) {
  //
  // can lead to a feasible MIP being declared infeasible as a
  // near-fixed column removed at a bound moves its rows, and such
  // moves add up
  //
  // Requiring the bound difference to be non-positive cannot be
  // incorrect. It just fixes fewer variables
  if (boundDiff <= 0) {
    // check for primal infeasibility
    if (boundDiff < -primal_feastol) return Result::kPrimalInfeasible;
    // check for unboundedness
    if (std::abs(model->col_lower_[col]) == kHighsInf)
      return Result::kDualInfeasible;
    // column is fixed
    if (isFixed != nullptr) *isFixed = true;
  }
  return Result::kOk;
}

void HPresolve::changeRowDualUpper(HighsInt row, double newUpper) {
  double oldUpper = rowDualUpper[row];
  rowDualUpper[row] = newUpper;

  // printf("tightening upper bound of column %" HIGHSINT_FORMAT " from %.15g to
  // %.15g\n", col,
  //        oldUpper, newUpper);
  for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
    impliedDualRowBounds.updatedVarUpper(nonzero.index(), row, nonzero.value(),
                                         oldUpper);
    markChangedCol(nonzero.index());
  }
}

void HPresolve::changeRowDualLower(HighsInt row, double newLower) {
  double oldLower = rowDualLower[row];
  rowDualLower[row] = newLower;
  // printf("tightening lower bound of column %" HIGHSINT_FORMAT " from %.15g to
  // %.15g\n", col,
  //        oldLower, newLower);

  for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
    impliedDualRowBounds.updatedVarLower(nonzero.index(), row, nonzero.value(),
                                         oldLower);
    markChangedCol(nonzero.index());
  }
}

void HPresolve::changeImplColUpper(HighsInt col, double newUpper,
                                   HighsInt originRow) {
  double oldImplUpper = implColUpper[col];
  HighsInt oldUpperSource = colUpperSource[col];
  if (oldImplUpper >= model->col_upper_[col] - primal_feastol &&
      newUpper < model->col_upper_[col] - primal_feastol) {
    // the dual constraint can be considered a >= constraint and was free, or a
    // <= constraint before
    markChangedCol(col);
  }
  // the column becomes implied free if its lower bound is implied and the new
  // implied bound implies its upper bound, which was not implied before
  bool newImpliedFree = isLowerImplied(col) && !isUpperImplied(col) &&
                        isUpperImplied(col, newUpper);

  // remember the source of this upper bound, so that we can correctly identify
  // weak domination
  if (oldUpperSource != originRow) {
    if (oldUpperSource != -1 && oldUpperSource != colLowerSource[col])
      colImplSourceByRow[oldUpperSource].erase(col);
    if (originRow != -1) colImplSourceByRow[originRow].emplace(col);

    colUpperSource[col] = originRow;
  }

  // update implied bound
  implColUpper[col] = newUpper;
  ++numImplColBoundChanges;

  // update the primal activities unless the old and the new implied bound are
  // not better than the upper bound
  if (newImpliedFree ||
      std::min(oldImplUpper, newUpper) < model->col_upper_[col]) {
    for (const HighsSliceNonzero& nonzero : getColumnVector(col)) {
      impliedRowBounds.updatedImplVarUpper(
          nonzero.index(), col, nonzero.value(), oldImplUpper, oldUpperSource);
      if (newImpliedFree && isDualImpliedFree(nonzero.index()))
        substitutionOpportunities.emplace_back(nonzero.index(), col);

      markChangedRow(nonzero.index());
    }
  }

  // if the implied upper bound was relaxed, the upper bound may no longer be
  // strictly implied; then the <= side of the dual constraint is lost. this is
  // done after the primal activities are updated, since the reset may change
  // the implied column bounds again
  resetRowDualImpliedBoundsIfDualSideLost(col, false);
}

void HPresolve::changeImplColLower(HighsInt col, double newLower,
                                   HighsInt originRow) {
  double oldImplLower = implColLower[col];
  HighsInt oldLowerSource = colLowerSource[col];
  if (oldImplLower <= model->col_lower_[col] + primal_feastol &&
      newLower > model->col_lower_[col] + primal_feastol) {
    // the dual constraint can additionally be considered a <= constraint and
    // was free, or a >= constraint before
    markChangedCol(col);
  }
  // the column becomes implied free if its upper bound is implied and the new
  // implied bound implies its lower bound, which was not implied before
  bool newImpliedFree = isUpperImplied(col) && !isLowerImplied(col) &&
                        isLowerImplied(col, newLower);

  // remember the source of this lower bound, so that we can correctly identify
  // weak domination
  if (oldLowerSource != originRow) {
    if (oldLowerSource != -1 && oldLowerSource != colUpperSource[col])
      colImplSourceByRow[oldLowerSource].erase(col);
    if (originRow != -1) colImplSourceByRow[originRow].emplace(col);

    colLowerSource[col] = originRow;
  }

  // update implied bound
  implColLower[col] = newLower;
  ++numImplColBoundChanges;

  // update the primal activities unless the old and the new implied bound are
  // not better than the lower bound
  if (newImpliedFree ||
      std::max(oldImplLower, newLower) > model->col_lower_[col]) {
    for (const HighsSliceNonzero& nonzero : getColumnVector(col)) {
      impliedRowBounds.updatedImplVarLower(
          nonzero.index(), col, nonzero.value(), oldImplLower, oldLowerSource);
      if (newImpliedFree && isDualImpliedFree(nonzero.index()))
        substitutionOpportunities.emplace_back(nonzero.index(), col);

      markChangedRow(nonzero.index());
    }
  }

  // if the implied lower bound was relaxed, the lower bound may no longer be
  // strictly implied; then the >= side of the dual constraint is lost. this is
  // done after the primal activities are updated, since the reset may change
  // the implied column bounds again
  resetRowDualImpliedBoundsIfDualSideLost(col, true);
}

void HPresolve::changeImplRowDualUpper(HighsInt row, double newUpper,
                                       HighsInt originCol) {
  double oldImplUpper = implRowDualUpper[row];
  HighsInt oldUpperSource = rowDualUpperSource[row];

  // mark the row as changed if the row dual becomes negative: then the row is
  // an implied equation at its upper bound, or the problem is dual infeasible
  // if the row has no upper bound (see rowPresolve)
  if (oldImplUpper >= -options->dual_feasibility_tolerance &&
      newUpper < -options->dual_feasibility_tolerance)
    markChangedRow(row);

  // the row becomes dual implied free if it was not dual implied free before
  // and the new implied bound implies that the row dual is non-positive; then
  // implied free columns in the row are substitution candidates. note that
  // this includes ranged rows, and never holds for free rows, which cannot be
  // dual implied free
  bool newDualImplied =
      !isDualImpliedFree(row) && isDualImpliedLeq(row, newUpper);

  // while the row is an implied equation at its upper bound, implied column
  // bounds are also derived with the upper bound as the lower side of the row
  // (see checkUpdateColImpliedBounds). when the row is no longer an implied
  // equation, these bounds may be invalid and are reset at the end, after the
  // dual activities are updated, since the reset may change the implied row
  // dual bounds again
  bool lostImpliedEquation = !isEquation(row) &&
                             isImpliedEquationAtUpper(row) &&
                             !isImpliedEquationAtUpper(row, newUpper);

  // remember the source of this upper bound, so that we can correctly identify
  // weak domination
  if (oldUpperSource != originCol) {
    if (oldUpperSource != -1 && oldUpperSource != rowDualLowerSource[row])
      implRowDualSourceByCol[oldUpperSource].erase(row);
    if (originCol != -1) implRowDualSourceByCol[originCol].emplace(row);

    rowDualUpperSource[row] = originCol;
  }

  // update implied bound
  implRowDualUpper[row] = newUpper;

  // update the dual activities unless nothing needs to be updated
  if (newDualImplied || std::min(oldImplUpper, newUpper) < rowDualUpper[row]) {
    for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
      impliedDualRowBounds.updatedImplVarUpper(
          nonzero.index(), row, nonzero.value(), oldImplUpper, oldUpperSource);
      markChangedCol(nonzero.index());

      if (newDualImplied && isImpliedFree(nonzero.index()))
        substitutionOpportunities.emplace_back(row, nonzero.index());
    }
  }

  if (lostImpliedEquation) resetColImpliedBoundsDerivedFromRow(row);
}

void HPresolve::changeImplRowDualLower(HighsInt row, double newLower,
                                       HighsInt originCol) {
  double oldImplLower = implRowDualLower[row];
  HighsInt oldLowerSource = rowDualLowerSource[row];

  // mark the row as changed if the row dual becomes positive: then the row is
  // an implied equation at its lower bound, or the problem is dual infeasible
  // if the row has no lower bound (see rowPresolve)
  if (oldImplLower <= options->dual_feasibility_tolerance &&
      newLower > options->dual_feasibility_tolerance)
    markChangedRow(row);

  // the row becomes dual implied free if it was not dual implied free before
  // and the new implied bound implies that the row dual is non-negative; then
  // implied free columns in the row are substitution candidates. note that
  // this includes ranged rows, and never holds for free rows, which cannot be
  // dual implied free
  bool newDualImplied =
      !isDualImpliedFree(row) && isDualImpliedGeq(row, newLower);

  // while the row is an implied equation at its lower bound, implied column
  // bounds are also derived with the lower bound as the upper side of the row
  // (see checkUpdateColImpliedBounds). when the row is no longer an implied
  // equation, these bounds may be invalid and are reset at the end, after the
  // dual activities are updated, since the reset may change the implied row
  // dual bounds again
  bool lostImpliedEquation = !isEquation(row) &&
                             isImpliedEquationAtLower(row) &&
                             !isImpliedEquationAtLower(row, newLower);

  // remember the source of this lower bound, so that we can correctly identify
  // weak domination
  if (oldLowerSource != originCol) {
    if (oldLowerSource != -1 && oldLowerSource != rowDualUpperSource[row])
      implRowDualSourceByCol[oldLowerSource].erase(row);
    if (originCol != -1) implRowDualSourceByCol[originCol].emplace(row);

    rowDualLowerSource[row] = originCol;
  }

  // update implied bound
  implRowDualLower[row] = newLower;

  // update the dual activities unless nothing needs to be updated
  if (newDualImplied || std::max(oldImplLower, newLower) > rowDualLower[row]) {
    for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
      impliedDualRowBounds.updatedImplVarLower(
          nonzero.index(), row, nonzero.value(), oldImplLower, oldLowerSource);
      markChangedCol(nonzero.index());

      if (newDualImplied && isImpliedFree(nonzero.index()))
        substitutionOpportunities.emplace_back(row, nonzero.index());
    }
  }

  if (lostImpliedEquation) resetColImpliedBoundsDerivedFromRow(row);
}

HPresolve::Result HPresolve::scaleMIP(HighsPostsolveStack& postsolve_stack) {
  // power of two that scales maxAbsVal to about one. A coefficient that is
  // scaled to small_matrix_value or less is dropped, here or when the LP is
  // loaded, and a term that counts over a wide range is lost with it. So scale
  // down only as far as minAbsVal stays above that value.
  auto computeScale = [&](double minAbsVal, double maxAbsVal, double maxScale) {
    double scale =
        std::min(maxScale, std::exp2(std::round(-std::log2(maxAbsVal))));
    while (scale < 1.0 && minAbsVal * scale <= options->small_matrix_value)
      scale *= 2.0;
    return scale;
  };

  // Do not scale a row up so far that magnitude, or one if that is larger,
  // exceeds 2^30. The rounding error of a larger value can exceed the
  // feasibility tolerance, and the LP solver refuses a coefficient of 1e15 and
  // takes a side of 1e20 as infinite. Nor may the error that the row is known
  // to have, such as a term that was dropped, exceed half of that tolerance
  auto maxScaleOfRow = [&](HighsInt row, double magnitude) {
    double maxScale = std::exp2(
        std::max(0.0, 30.0 - std::ceil(std::log2(std::max(1.0, magnitude)))));
    while (maxScale > 1.0 &&
           kHighsTiny * rowMagnitude[row] * maxScale > 0.5 * primal_feastol)
      maxScale *= 0.5;
    return maxScale;
  };

  for (HighsInt i = 0; i < model->num_row_; ++i) {
    if (rowDeleted[i] || rowsize[i] < 1) continue;

    storeRow(i);

    double minAbsVal = kHighsInf;
    double minAbsValKept = kHighsInf;
    double maxAbsVal = 0.0;
    // the largest side or coefficient of an integer column
    double magnitude = sideMagnitude(i);

    for (size_t j = 0; j < rowpositions.size(); ++j) {
      HighsInt nzPos = rowpositions[j];
      minAbsVal = std::min(std::abs(Avalue[nzPos]), minAbsVal);
      if (!isCancelled(Avalue[nzPos], i, Acol[nzPos], Aerror[nzPos]))
        minAbsValKept = std::min(std::abs(Avalue[nzPos]), minAbsValKept);
      if (model->integrality_[Acol[nzPos]] != HighsVarType::kContinuous) {
        magnitude = std::max(std::abs(Avalue[nzPos]), magnitude);
        continue;
      }

      maxAbsVal = std::max(std::abs(Avalue[nzPos]), maxAbsVal);
    }

    // rows without continuous columns are not scaled to one
    const double maxScale = maxScaleOfRow(i, magnitude);
    double scale =
        maxAbsVal == 0.0 ? 1.0 : computeScale(minAbsVal, maxAbsVal, maxScale);

    // the other reductions can leave a coefficient of small_matrix_value or
    // less that still counts over the range of its column. scale the row up, so
    // that it is not dropped when the LP is loaded. losing the term is worse
    // than a rounding error of the row that 2^10 magnifies
    while (minAbsValKept * scale <= options->small_matrix_value &&
           scale < std::max(1024.0, maxScale))
      scale *= 2.0;
    if (scale == 1.0) continue;

    if (model->row_upper_[i] == kHighsInf) scale = -scale;

    scaleStoredRow(i, scale);
    rowShrinkage[i] = std::min(1.0, rowShrinkage[i] * std::abs(scale));
  }

  for (HighsInt i = 0; i < model->num_col_; ++i) {
    if (colDeleted[i] || colsize[i] < 1 ||
        model->integrality_[i] != HighsVarType::kContinuous)
      continue;

    double minAbsVal = kHighsInf;
    double maxAbsVal = 0;

    for (const HighsSliceNonzero& nonz : getColumnVector(i)) {
      minAbsVal = std::min(std::abs(nonz.value()), minAbsVal);
      maxAbsVal = std::max(std::abs(nonz.value()), maxAbsVal);
    }

    double scale = computeScale(minAbsVal, maxAbsVal, 1073741824.0);
    if (scale == 1.0) continue;

    HPRESOLVE_CHECKED_CALL(transformColumn(postsolve_stack, i, scale, 0.0));
  }
  return Result::kOk;
}

void HPresolve::getRowPositions(HighsInt row,
                                std::vector<HighsInt>& myrowpositions) const {
  myrowpositions.clear();

  auto rowvector = getSortedRowVector(row);
  for (auto rowiter = rowvector.begin(); rowiter != rowvector.end(); ++rowiter)
    myrowpositions.push_back(rowiter.position());
}

void HPresolve::storeRow(HighsInt row) { getRowPositions(row, rowpositions); }

HighsTripletPositionSlice HPresolve::getStoredRow() const {
  return HighsTripletPositionSlice(Acol.data(), Avalue.data(),
                                   rowpositions.data(), rowpositions.size());
}

bool HPresolve::okSetupErrors() {
  // toCSC leaves the error bounds in the order of the matrix that it writes
  if (Aerror.size() == Avalue.size()) return true;
  if (!okResize(Aerror, Avalue.size())) return false;
  for (size_t i = 0; i != Avalue.size(); ++i)
    Aerror[i] = kCoefficientError * std::abs(Avalue[i]);
  return true;
}

bool HPresolve::okFromCSC(const std::vector<double>& Aval,
                          const std::vector<HighsInt>& Aindex,
                          const std::vector<HighsInt>& Astart) {
  Avalue.clear();
  Acol.clear();
  Arow.clear();

  freeslots.clear();
  if (!okAssign(colhead, model->num_col_, HighsInt{-1})) return false;
  if (!okAssign(rowroot, model->num_row_, HighsInt{-1})) return false;
  if (!okAssign(colsize, model->num_col_)) return false;
  if (!okAssign(rowsize, model->num_row_)) return false;
  if (!okAssign(rowsizeInteger, model->num_row_)) return false;
  if (!okAssign(rowsizeImplInt, model->num_row_)) return false;
  if (!okAssign(rowsizeSingleton, model->num_row_)) return false;

  impliedRowBounds.setNumSums(0);
  impliedDualRowBounds.setNumSums(0);
  impliedRowBounds.setBoundArrays(
      model->col_lower_.data(), model->col_upper_.data(), implColLower.data(),
      implColUpper.data(), colLowerSource.data(), colUpperSource.data());
  impliedRowBounds.setNumSums(model->num_row_);
  impliedDualRowBounds.setBoundArrays(
      rowDualLower.data(), rowDualUpper.data(), implRowDualLower.data(),
      implRowDualUpper.data(), rowDualLowerSource.data(),
      rowDualUpperSource.data());
  impliedDualRowBounds.setNumSums(model->num_col_);

  HighsInt ncol = static_cast<HighsInt>(Astart.size()) - 1;
  assert(static_cast<size_t>(ncol) == colhead.size());
  HighsInt nnz = static_cast<HighsInt>(Aval.size());

  Avalue = Aval;
  if (!okSetupErrors()) return false;
  if (!okReserve(Acol, nnz)) return false;
  if (!okReserve(Arow, nnz)) return false;

  for (HighsInt i = 0; i != ncol; ++i) {
    HighsInt collen = Astart[i + 1] - Astart[i];
    Acol.insert(Acol.end(), collen, i);
    Arow.insert(Arow.end(), Aindex.begin() + Astart[i],
                Aindex.begin() + Astart[i + 1]);
  }

  if (!okResize(Anext, nnz)) return false;
  if (!okResize(Aprev, nnz)) return false;
  if (!okResize(ARleft, nnz)) return false;
  if (!okResize(ARright, nnz)) return false;
  // matrixNonZeroChanged cannot be used here: after shrinkProblem,
  // implied bound source sets are non-empty and resets would destroy
  // preserved implied bounds
  for (HighsInt pos = 0; pos != nnz; ++pos) {
    link(pos);
    impliedRowBounds.add(Arow[pos], Acol[pos], Avalue[pos]);
    impliedDualRowBounds.add(Acol[pos], Arow[pos], Avalue[pos]);
  }

  if (equations.empty()) {
    try {
      eqiters.assign(model->num_row_, equations.end());
    } catch (const std::bad_alloc& e) {
      printf("HPresolve::okFromCSC eqiters.assign fails with %s\n", e.what());
      return false;
    }
    for (HighsInt i = 0; i != model->num_row_; ++i) {
      // register equation
      if (isEquation(i)) eqiters[i] = equations.emplace(rowsize[i], i).first;
    }
  }
  return true;
}

bool HPresolve::okFromCSR(const std::vector<double>& ARval,
                          const std::vector<HighsInt>& ARindex,
                          const std::vector<HighsInt>& ARstart) {
  Avalue.clear();
  Acol.clear();
  Arow.clear();

  freeslots.clear();
  if (!okAssign(colhead, model->num_col_, HighsInt{-1})) return false;
  if (!okAssign(rowroot, model->num_row_, HighsInt{-1})) return false;
  if (!okAssign(colsize, model->num_col_)) return false;
  if (!okAssign(rowsize, model->num_row_)) return false;
  if (!okAssign(rowsizeInteger, model->num_row_)) return false;
  if (!okAssign(rowsizeImplInt, model->num_row_)) return false;
  if (!okAssign(rowsizeSingleton, model->num_row_)) return false;

  impliedRowBounds.setNumSums(0);
  impliedDualRowBounds.setNumSums(0);
  impliedRowBounds.setBoundArrays(
      model->col_lower_.data(), model->col_upper_.data(), implColLower.data(),
      implColUpper.data(), colLowerSource.data(), colUpperSource.data());
  impliedRowBounds.setNumSums(model->num_row_);
  impliedDualRowBounds.setBoundArrays(
      rowDualLower.data(), rowDualUpper.data(), implRowDualLower.data(),
      implRowDualUpper.data(), rowDualLowerSource.data(),
      rowDualUpperSource.data());
  impliedDualRowBounds.setNumSums(model->num_col_);

  HighsInt nrow = static_cast<HighsInt>(ARstart.size()) - 1;
  assert(static_cast<size_t>(nrow) == rowroot.size());
  HighsInt nnz = static_cast<HighsInt>(ARval.size());

  Avalue = ARval;
  if (!okSetupErrors()) return false;
  if (!okReserve(Acol, nnz)) return false;
  if (!okReserve(Arow, nnz)) return false;
  //  entries.reserve(nnz);

  for (HighsInt i = 0; i != nrow; ++i) {
    Arow.insert(Arow.end(), ARstart[i + 1] - ARstart[i], i);
    Acol.insert(Acol.end(), ARindex.begin() + ARstart[i],
                ARindex.begin() + ARstart[i + 1]);
  }

  if (!okResize(Anext, nnz)) return false;
  if (!okResize(Aprev, nnz)) return false;
  if (!okResize(ARleft, nnz)) return false;
  if (!okResize(ARright, nnz)) return false;
  // matrixNonZeroChanged cannot be used here: after shrinkProblem,
  // implied bound source sets are non-empty and resets would destroy
  // preserved implied bounds
  for (HighsInt pos = 0; pos != nnz; ++pos) {
    link(pos);
    impliedRowBounds.add(Arow[pos], Acol[pos], Avalue[pos]);
    impliedDualRowBounds.add(Acol[pos], Arow[pos], Avalue[pos]);
  }

  if (equations.empty()) {
    try {
      eqiters.assign(nrow, equations.end());
    } catch (const std::bad_alloc& e) {
      printf("HPresolve::okFromCSR eqiters.assign fails with %s\n", e.what());
      return false;
    }
    for (HighsInt i = 0; i != nrow; ++i) {
      // register equation
      if (isEquation(i)) eqiters[i] = equations.emplace(rowsize[i], i).first;
    }
  }
  return true;
}

void HPresolve::reinsertEquation(HighsInt row) {
  // check if this is an equation row and it now has a different size
  if (eqiters[row] != equations.end() && eqiters[row]->first != rowsize[row]) {
    // if that is the case reinsert it into the equation set that is ordered
    // by sparsity
    equations.erase(eqiters[row]);
    eqiters[row] = equations.emplace(rowsize[row], row).first;
  }
}

HPresolve::Result HPresolve::transformColumn(
    HighsPostsolveStack& postsolve_stack, HighsInt col, double scale,
    double constant) {
  // replace column x by x = scale * x' + constant
  if (mipsolver != nullptr)
    mipsolver->mipdata_->implications.columnTransformed(col, scale, constant);

  // entries of a binary x in the clique table would refer to x, not to x'. a
  // non-binary x is kept, since x' may be binary (colPresolve shift)
  if (isBinary(col)) presolveCliqueTable.eliminateCol(col);

  postsolve_stack.linearTransform(col, scale, constant);

  // new variable x' has the following bounds:
  // scale > 0 --> (lb - constant) / scale <= x' <= (ub - constant) / scale
  // scale < 0 --> (ub - constant) / scale <= x' <= (lb - constant) / scale
  // each matrix coefficient a will be replaced by scale * a and, therefore, the
  // contributions to the constraint activities will change as follows:
  // a * lb --> (a * scale) * (lb - constant) / scale = a * (lb - constant)
  // a * ub --> (a * scale) * (ub - constant) / scale = a * (ub - constant).
  // the new coefficients and bounds are rounded, though, and a large bound
  // magnifies that. so take the terms out of the activities here and add the
  // new ones below. the activity of the dual row is added up anew
  for (const HighsSliceNonzero& nonzero : getColumnVector(col))
    impliedRowBounds.remove(nonzero.index(), col, nonzero.value());
  impliedDualRowBounds.clear(col);

  const double boundScale = 1.0 / scale;
  auto transformBound = [&](double& bound) {
    const double shifted = bound - constant;
    bound = removeQuotientError(shifted * boundScale, shifted, scale);
  };
  transformBound(model->col_lower_[col]);
  transformBound(model->col_upper_[col]);
  transformBound(implColLower[col]);
  transformBound(implColUpper[col]);
  colLowerError[col] *= std::abs(boundScale);
  colUpperError[col] *= std::abs(boundScale);
  colLowerValueError[col] *= std::abs(boundScale);
  colUpperValueError[col] *= std::abs(boundScale);

  if (scale < 0) {
    std::swap(colLowerError[col], colUpperError[col]);
    std::swap(colLowerValueError[col], colUpperValueError[col]);
    std::swap(model->col_lower_[col], model->col_upper_[col]);
    std::swap(implColLower[col], implColUpper[col]);
    std::swap(colLowerSource[col], colUpperSource[col]);
  }

  model->offset_ += model->col_cost_[col] * constant;
  const bool exactCost =
      scale == std::floor(scale) &&
      isExactInteger(model->col_cost_[col], costError[col]) &&
      isExactProduct(scale, model->col_cost_[col]);
  model->col_cost_[col] *= scale;
  costError[col] *= std::abs(scale);
  if (!exactCost)
    costError[col] += kCoefficientError * std::abs(model->col_cost_[col]);

  std::vector<HighsInt> vanished;
  for (HighsInt pos = colhead[col]; pos != -1; pos = Anext[pos]) {
    double val = Avalue[pos];
    HighsInt row = Arow[pos];
    double rowConstant = val * constant;
    // the sides stay as exact as they are if the column is only scaled
    if (rowConstant != 0.0) {
      recordSide(row, model->row_lower_[row]);
      recordSide(row, model->row_upper_[row]);
      recordSide(row, rowConstant);
      passOnCoefficientError(pos, constant);
      if (model->row_lower_[row] != -kHighsInf)
        model->row_lower_[row] -= rowConstant;
      if (model->row_upper_[row] != kHighsInf)
        model->row_upper_[row] -= rowConstant;
      if (!isShort(model->row_lower_[row]) || !isShort(model->row_upper_[row]))
        rowRounded[row] = true;
    }
    if (val * scale == 0.0) {
      vanished.push_back(pos);
    } else {
      Avalue[pos] *= scale;
      Aerror[pos] *= std::abs(scale);
    }
    impliedRowBounds.add(row, col, Avalue[pos]);
    impliedDualRowBounds.add(col, row, Avalue[pos]);
  }
  // the product can underflow, and a stored coefficient is never zero
  for (HighsInt pos : vanished) unlink(pos);

  // finally, use utility methods for rounding scaled bounds of
  // integer-constrained variables and updating bounds on constraint activities
  // accordingly. this should not be done before the preceding bound updates
  // (scaling and swaps) and matrix updates. we rely on the integrality status
  // being already updated to the newly scaled column by the caller, if
  // necessary.
  if (model->integrality_[col] != HighsVarType::kContinuous)
    HPRESOLVE_CHECKED_CALL(
        changeColBounds(col, model->col_lower_[col], model->col_upper_[col]));

  markChangedCol(col);
  return Result::kOk;
}

void HPresolve::scaleRow(HighsInt row, double scale, bool integral) {
  storeRow(row);

  scaleStoredRow(row, scale, integral);
}

void HPresolve::roundSidesToMultiples(HighsInt row, double scale) {
  // find the smallest scale that makes the coefficients integral
  constexpr double maxInteger = 9007199254740992.0;
  int64_t gcd = 0;
  for (HighsInt pos : rowpositions) {
    const double val = Avalue[pos] * scale;
    if (std::abs(val) > maxInteger || !isIntegral(Avalue[pos], scale)) return;
    gcd = HighsIntegers::gcd(gcd, static_cast<int64_t>(std::round(val)));
  }
  scale /= static_cast<double>(gcd);
  // the multiple next to a side must be known in spite of the error
  const double error = sideError(row);
  if (error * scale >= 0.1) return;
  double sides[] = {model->row_lower_[row], model->row_upper_[row]};
  for (double& side : sides) {
    if (std::abs(side) == kHighsInf) continue;
    const double multiple = std::round(side * scale) / scale;
    if (std::abs(multiple - side) > error) return;
    side = multiple;
  }
  if (sides[0] != model->row_lower_[row]) changeRowLower(row, sides[0]);
  if (sides[1] != model->row_upper_[row]) changeRowUpper(row, sides[1]);
  // the sides no longer have the error of the ones they were reduced from
  rowMagnitude[row] = 0.0;
  rowLostTerms[row] = 0.0;
  rowLargestSide[row] = 0.0;
  rowRounded[row] = false;
}

void HPresolve::scaleToIntegral(HighsInt row, double scale) {
  assert(isEquation(row));
  scaleStoredRow(row, scale, true);
  if (mipsolver == nullptr) return;
  double unit = std::max(1.0, rowUnit[row] / std::abs(scale));
  if (HighsIntegers::isStorageError(unit - std::round(unit), unit))
    unit = std::round(unit);
  rowUnit[row] = unit;
}

double HPresolve::restoreUnit(HighsInt row) {
  const double unit = rowUnit[row];
  if (unit == 1.0) return 1.0;
  // the caller can hold the positions of another row
  std::vector<HighsInt> positions;
  positions.swap(rowpositions);
  storeRow(row);
  // scaling down has rounded the coefficients, and that must not be magnified
  for (HighsInt pos : rowpositions) {
    const double val = withoutStorageError(Avalue[pos]);
    if (val != Avalue[pos]) setNonzero(pos, val, Aerror[pos]);
  }
  scaleStoredRow(row, unit);
  positions.swap(rowpositions);
  rowUnit[row] = 1.0;
  return unit;
}

void HPresolve::scaleStoredRow(HighsInt row, double scale, bool integral) {
  // the scaled coefficients are rounded, and a large bound magnifies that. so
  // the activity of the row is not scaled but added up anew below. from the
  // activities of the dual rows, take the terms of the row out here
  impliedRowBounds.clear(row);
  for (HighsInt pos : rowpositions)
    impliedDualRowBounds.remove(Acol[pos], row, Avalue[pos]);

  model->row_upper_[row] *= scale;
  model->row_lower_[row] *= scale;
  rowMagnitude[row] *= std::abs(scale);
  rowLostTerms[row] *= std::abs(scale);
  rowLargestSide[row] *= std::abs(scale);
  implRowDualLower[row] /= scale;
  implRowDualUpper[row] /= scale;
  rowDualLower[row] /= std::copysign(1.0, scale);
  rowDualUpper[row] /= std::copysign(1.0, scale);

  for (size_t j = 0; j < rowpositions.size(); ++j) {
    Avalue[rowpositions[j]] *= scale;
    Aerror[rowpositions[j]] *= std::abs(scale);
  }

  if (scale < 0) {
    std::swap(rowDualLower[row], rowDualUpper[row]);
    std::swap(implRowDualLower[row], implRowDualUpper[row]);
    std::swap(rowDualLowerSource[row], rowDualUpperSource[row]);
    std::swap(model->row_lower_[row], model->row_upper_[row]);
  }
  for (HighsInt pos : rowpositions) {
    impliedRowBounds.add(row, Acol[pos], Avalue[pos]);
    impliedDualRowBounds.add(Acol[pos], row, Avalue[pos]);
  }

  // remove tiny coefficients only after the row is completely scaled, since
  // removing a non-zero updates the activities with the scaled coefficient
  for (HighsInt pos : rowpositions)
    if (isCancelled(Avalue[pos], row, Acol[pos], Aerror[pos])) {
      relaxRowForTerm(row, Acol[pos], Avalue[pos], Aerror[pos]);
      unlink(pos);
    }

  // rounding the sides of a row with integral coefficients changes the row
  // bounds of the scaled row (and may relax them within the tolerance), which
  // is done using the utilities to keep the implied bounds consistent
  if (integral) {
    if (isEquation(row)) {
      // the side is integral within its rounding error. both sides must get the
      // same value, since an equation has to stay one
      const double side = std::round(model->row_upper_[row]);
      changeRowUpper(row, side);
      changeRowLower(row, side);
      return;
    }
    const double tolerance = roundingTolerance(row);
    if (model->row_upper_[row] != kHighsInf)
      changeRowUpper(row, std::floor(model->row_upper_[row] + tolerance));
    if (model->row_lower_[row] != -kHighsInf)
      changeRowLower(row, std::ceil(model->row_lower_[row] - tolerance));
  }
}

void HPresolve::toCSC(std::vector<double>& Aval, std::vector<HighsInt>& Aindex,
                      std::vector<HighsInt>& Astart) {
  // set up the column starts using the column size array
  size_t numcol = colsize.size();
  Astart.resize(numcol + 1);
  HighsInt nnz = 0;
  for (size_t i = 0; i != numcol; ++i) {
    Astart[i] = nnz;
    nnz += colsize[i];
  }
  Astart[numcol] = nnz;

  // now setup the entries of the CSC matrix
  // we reuse the colsize array to count down to zero
  // for determining the position of each nonzero
  Aval.resize(nnz);
  std::vector<double> error(nnz);
  Aindex.resize(nnz);
  size_t numslots = Avalue.size();
  assert(numslots - freeslots.size() == static_cast<size_t>(nnz));
  for (size_t i = 0; i != numslots; ++i) {
    if (Avalue[i] == 0.0) continue;
    assert(Acol[i] >= 0 && Acol[i] < model->num_col_);
    HighsInt pos = Astart[Acol[i] + 1] - colsize[Acol[i]];
    --colsize[Acol[i]];
    assert(colsize[Acol[i]] >= 0);
    Aval[pos] = Avalue[i];
    error[pos] = Aerror[i];
    Aindex[pos] = Arow[i];
  }
  Aerror = std::move(error);
}

HighsPresolveErrors HPresolve::getPresolveErrors() const {
  HighsPresolveErrors errors;
  if (!hasPresolveDataStructures()) return errors;
  for (HighsInt row = 0; row != model->num_row_; ++row)
    errors.row_side.push_back(sideError(row));
  for (HighsInt col = 0; col != model->num_col_; ++col) {
    errors.col_lower.push_back(
        std::max(colLowerError[col], colLowerValueError[col]));
    errors.col_upper.push_back(
        std::max(colUpperError[col], colUpperValueError[col]));
  }
  // toCSC has put them in the order of the matrix
  errors.matrix = Aerror;
  return errors;
}

HPresolve::Result HPresolve::doubletonEq(HighsPostsolveStack& postsolve_stack,
                                         HighsInt row,
                                         HighsPostsolveStack::RowType rowType) {
  assert(this->allow_rule_[kPresolveRuleDoubletonEquation]);
  const bool logging_on = analysis_.logging_on_;
  if (logging_on)
    analysis_.startPresolveRuleLog(kPresolveRuleDoubletonEquation);
  assert(!rowDeleted[row]);
  assert(rowsize[row] == 2);
  assert(isEquation(row));

  // printf("doubleton equation: ");
  // debugPrintRow(row);
  HighsInt nzPos1 = rowroot[row];
  HighsInt nzPos2 = ARright[nzPos1] != -1 ? ARright[nzPos1] : ARleft[nzPos1];

  auto colAtPos1Better = [&]() {
    if (model->integrality_[Acol[nzPos1]] == HighsVarType::kInteger) {
      if (model->integrality_[Acol[nzPos2]] == HighsVarType::kInteger) {
        // both columns integer. For substitution choose smaller absolute
        // coefficient value, or sparser column if values are equal
        if (std::fabs(Avalue[nzPos1]) <
            std::fabs(Avalue[nzPos2]) - options->small_matrix_value) {
          return true;
        } else if (std::fabs(Avalue[nzPos2]) <
                   std::fabs(Avalue[nzPos1]) - options->small_matrix_value) {
          return false;
        } else if (colsize[Acol[nzPos1]] < colsize[Acol[nzPos2]]) {
          return true;
        } else {
          return false;
        }
      } else {
        // one col is integral, substitute the continuous one
        return false;
      }
    } else {
      if (model->integrality_[Acol[nzPos2]] == HighsVarType::kInteger) {
        // one col is integral, substitute the continuous one
        return true;
      } else {
        // both columns continuous the one with a larger absolute coefficient
        // value if the difference is more than factor 2, and otherwise the one
        // with fewer nonzeros if those are equal
        HighsInt col1Size = colsize[Acol[nzPos1]];
        if (col1Size == 1)
          return true;
        else {
          HighsInt col2Size = colsize[Acol[nzPos2]];
          if (col2Size == 1)
            return false;
          else {
            double abs1Val = std::fabs(Avalue[nzPos1]);
            double abs2Val = std::fabs(Avalue[nzPos2]);
            if (col1Size != col2Size &&
                std::max(abs1Val, abs2Val) <= 2.0 * std::min(abs1Val, abs2Val))
              return (col1Size < col2Size);
            else if (abs1Val > abs2Val)
              return true;
            else
              return false;
          }
        }
      }
    }
  };

  HighsInt substcol;
  HighsInt staycol;
  double substcoef;
  double staycoef;

  if (colAtPos1Better()) {
    substcol = Acol[nzPos1];
    staycol = Acol[nzPos2];

    substcoef = Avalue[nzPos1];
    staycoef = Avalue[nzPos2];
  } else {
    substcol = Acol[nzPos2];
    staycol = Acol[nzPos1];

    substcoef = Avalue[nzPos2];
    staycoef = Avalue[nzPos1];
  }

  auto keepRow = [&]() {
    analysis_.logging_on_ = logging_on;
    if (logging_on)
      analysis_.stopPresolveRuleLog(kPresolveRuleDoubletonEquation);
    return Result::kOk;
  };

  // else a feasible point can miss a row by more than the tolerance after the
  // substitution
  if (isTinyInRow(row, substcoef) || !rowErrorFits(row, substcol, substcoef))
    return keepRow();

  double rhs = model->row_upper_[row];
  if (model->integrality_[substcol] == HighsVarType::kInteger &&
      model->integrality_[staycol] == HighsVarType::kInteger) {
    // check integrality conditions. the ratio of the coefficients must be
    // integral as well, since any ratio passes a test with a tolerance as large
    // as substcoef
    const double ratio = std::round(staycoef / substcoef);
    const double change = static_cast<double>(
        static_cast<HighsCDouble>(substcoef) * ratio - staycoef);
    if (!isIntegral(staycoef, 1.0 / substcoef)) return keepRow();
    const double roundCoef = ratio * substcoef;

    // the side must be a multiple of substcoef. if it misses one by no more
    // than what rounding the ratio hides over the bounds of the column, a point
    // of the row can still exist. the same goes for the errors of coefficients
    // that presolve has computed
    const double roundRhs = std::round(rhs / substcoef) * substcoef;
    const double miss = std::fabs(rhs - roundRhs);
    const double hidden =
        computedTerms(row) +
        (change == 0.0
             ? 0.0
             : std::fabs(change) *
                   std::max(std::fabs(model->col_lower_[staycol]),
                            std::fabs(model->col_upper_[staycol])));
    if (miss > rowTolerance(row) + hidden) return Result::kPrimalInfeasible;
    if (miss > rowTolerance(row)) return keepRow();
    staycoef = roundCoef;
    rhs = roundRhs;
  }

  if (!substitutionIsAccurate(substcol, staycol, rhs / substcoef,
                              -staycoef / substcoef, row))
    return keepRow();

  double oldStayLower = model->col_lower_[staycol];
  double oldStayUpper = model->col_upper_[staycol];
  double substLower = model->col_lower_[substcol];
  double substUpper = model->col_upper_[substcol];

  double stayImplLower;
  double stayImplUpper;
  if (std::signbit(substcoef) != std::signbit(staycoef)) {
    // coefficients have the opposite sign, therefore the implied lower bound of
    // the stay column is computed from the lower bound of the substituted
    // column:
    // staycol * staycoef + substcol * substcoef = rhs
    // staycol = (rhs - substcol * substcoef) / staycoef
    // staycol >= rhs / staycoef + lower(-substcoef/staycoef * substcol)
    // lower(-substcoef/staycoef * substcol) is (-substcoef/staycoef) *
    // substLower if (-substcoef/staycoef) is positive, i.e. if the coefficients
    // have opposite sign
    stayImplLower = substLower == -kHighsInf
                        ? -kHighsInf
                        : static_cast<double>((static_cast<HighsCDouble>(rhs) -
                                               substcoef * substLower) /
                                              staycoef);
    stayImplUpper = substUpper == kHighsInf
                        ? kHighsInf
                        : static_cast<double>((static_cast<HighsCDouble>(rhs) -
                                               substcoef * substUpper) /
                                              staycoef);
  } else {
    stayImplLower = substUpper == kHighsInf
                        ? -kHighsInf
                        : static_cast<double>((static_cast<HighsCDouble>(rhs) -
                                               substcoef * substUpper) /
                                              staycoef);
    stayImplUpper = substLower == -kHighsInf
                        ? kHighsInf
                        : static_cast<double>((static_cast<HighsCDouble>(rhs) -
                                               substcoef * substLower) /
                                              staycoef);
  }

  const bool oppositeSign = std::signbit(substcoef) != std::signbit(staycoef);
  auto stayNumerator = [&](double substBound) {
    return rhs - static_cast<HighsCDouble>(substcoef) * substBound;
  };
  stayImplLower = removeQuotientError(
      stayImplLower, stayNumerator(oppositeSign ? substLower : substUpper),
      staycoef);
  stayImplUpper = removeQuotientError(
      stayImplUpper, stayNumerator(oppositeSign ? substUpper : substLower),
      staycoef);

  // a small coefficient magnifies the rounding error of the side. it must not
  // round the bound of an integer column past an integer, or move that of any
  // column of a MIP past a feasible value
  const double stayError =
      std::max({sideError(row), termErrors(row).coefficients,
                std::abs(substcoef) * std::max(colLowerError[substcol],
                                               colUpperError[substcol])}) /
      std::abs(staycoef);
  if (model->integrality_[staycol] != HighsVarType::kContinuous) {
    const double tolerance = std::max(primal_feastol, stayError);
    stayImplLower = std::ceil(stayImplLower - tolerance);
    stayImplUpper = std::floor(stayImplUpper + tolerance);
  } else if (mipsolver != nullptr) {
    const double room = stayError > primal_feastol
                            ? stayError
                            : rowLostTerms[row] / std::abs(staycoef);
    stayImplLower -= room;
    stayImplUpper += room;
  } else {
    // an LP uses the bounds as they are, but one that crosses the other bound
    // of the column by no more than the errors of the two doesn't prove
    // infeasibility. the one with the larger error then gives way. compare the
    // difference, as checkColBounds does: next to a large bound, the sum of the
    // bound and the tolerance is rounded
    //
    // the bounds of the substituted column may cross by the tolerance, and the
    // ratio of the coefficients magnifies that. so the bounds that the equation
    // implies can cross each other, each with the error of the equation
    const double ownCrossing = stayImplLower - stayImplUpper;
    if (ownCrossing > primal_feastol && ownCrossing <= 2 * stayError)
      stayImplLower = stayImplUpper;
    const double lowerError = colLowerError[staycol];
    const double upperError = colUpperError[staycol];
    const double lowerCrossing = stayImplLower - oldStayUpper;
    if (lowerCrossing > primal_feastol &&
        lowerCrossing <= stayError + upperError) {
      if (upperError > stayError)
        HPRESOLVE_CHECKED_CALL(
            changeColUpper(staycol, stayImplLower, stayError));
      else
        stayImplLower = oldStayUpper;
    }
    const double upperCrossing = oldStayLower - stayImplUpper;
    if (upperCrossing > primal_feastol &&
        upperCrossing <= stayError + lowerError) {
      if (lowerError > stayError)
        HPRESOLVE_CHECKED_CALL(
            changeColLower(staycol, stayImplUpper, stayError));
      else
        stayImplUpper = oldStayLower;
    }
  }

  // in a MIP, a bound can count as infinite by now. pass it on as such, as when
  // a model is loaded. next to a finite one, the activity of a row would lose
  // all its other terms
  if (mipsolver != nullptr) {
    const bool sameDirection =
        std::signbit(substcoef) != std::signbit(staycoef);
    if (stayImplLower <= -options->infinite_bound) {
      if (std::isfinite(sameDirection ? substLower : substUpper) &&
          oldStayLower == -kHighsInf)
        mipsolver->mipdata_->droppedBound = true;
      stayImplLower = -kHighsInf;
    }
    if (stayImplUpper >= options->infinite_bound) {
      if (std::isfinite(sameDirection ? substUpper : substLower) &&
          oldStayUpper == kHighsInf)
        mipsolver->mipdata_->droppedBound = true;
      stayImplUpper = kHighsInf;
    }
  }

  // possibly tighten bounds of the column that stays. a bound that is not
  // tightened lets the substituted column miss its own bound by the difference
  // times the ratio of the coefficients, so allow the feasibility tolerance
  // for both columns
  const double boundTol =
      primal_feastol * std::min(1.0, std::abs(substcoef / staycoef));
  bool lowerTightened = stayImplLower > oldStayLower + boundTol;
  bool upperTightened = stayImplUpper < oldStayUpper - boundTol;
  const double stayValueError =
      std::abs(substcoef / staycoef) *
      std::max(colLowerValueError[substcol], colUpperValueError[substcol]);
  if (lowerTightened)
    HPRESOLVE_CHECKED_CALL(
        changeColLower(staycol, stayImplLower, stayError, stayValueError));

  if (upperTightened)
    HPRESOLVE_CHECKED_CALL(
        changeColUpper(staycol, stayImplUpper, stayError, stayValueError));

  postsolve_stack.doubletonEquation(
      row, substcol, staycol, substcoef, staycoef, rhs, substLower, substUpper,
      model->col_cost_[substcol], lowerTightened, upperTightened, rowType,
      getColumnVector(substcol));

  // finally modify matrix. if the column that stays is fixed, the equation only
  // gives the other one its value, so remove it at that value. a substitution
  // would move the sides of the other rows by their coefficients times
  // rhs / substcoef, which can be far larger than the value, and removing the
  // fixed column would move them back. the sides would keep the rounding error,
  // and a small coefficient or the scaling of a row to integers can magnify it
  // beyond the tolerance. an LP keeps the substitution, because the dual
  // postsolve of the equation relies on it
  double offset = rhs / substcoef;
  double scale = -staycoef / substcoef;
  if (mipsolver != nullptr &&
      model->col_lower_[staycol] == model->col_upper_[staycol]) {
    offset = static_cast<double>((rhs - static_cast<HighsCDouble>(staycoef) *
                                            model->col_lower_[staycol]) /
                                 substcoef);
    // the value may miss an integer or a bound by the rounding error of the
    // sides. the other rows must not see that. but a value within the bounds
    // can be right however close it is to one, and other rows can multiply it
    // a value that equals a bound can still be off it by the rounding error of
    // the equation. only integers that nothing was rounded to have none
    const double error =
        std::min(primal_feastol, sideError(row) / std::abs(substcoef));
    const bool exact = !model->has_rounded_integer_ &&
                       rowMagnitude[row] == 0.0 && rhs == std::floor(rhs) &&
                       substcoef == std::floor(substcoef) &&
                       staycoef == std::floor(staycoef);
    // the value has the error of the column that stays as well, which can be
    // far larger than that of the equation. the bounds of that column meet, and
    // the value of either can be the wrong one
    const double stayValueMiss =
        std::abs(staycoef / substcoef) *
        std::max(errorAtLower(staycol), errorAtUpper(staycol));
    if (model->integrality_[substcol] != HighsVarType::kContinuous &&
        fractionality(offset) <= primal_feastol)
      offset = std::round(offset);
    else if (offset <= substLower && offset >= substLower - error) {
      offset = substLower;
      if (!exact) passOnSideError(row, substcol, substcoef, true);
      passOnError(substcol, errorAtLower(substcol));
      passOnError(substcol, stayValueMiss);
    } else if (offset >= substUpper && offset <= substUpper + error) {
      offset = substUpper;
      if (!exact) passOnSideError(row, substcol, substcoef, true);
      passOnError(substcol, errorAtUpper(substcol));
      passOnError(substcol, stayValueMiss);
    } else {
      passOnSideError(row, substcol, substcoef, false);
      passOnError(substcol,
                  std::abs(staycoef / substcoef) * largerBoundError(staycol));
    }
    scale = 0.0;
  }
  HPRESOLVE_CHECKED_CALL(substitute(substcol, staycol, offset, scale, row));

  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleDoubletonEquation);

  // since a column was deleted we might have new row singletons which we
  // immediately remove
  HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));

  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::singletonRow(HighsPostsolveStack& postsolve_stack,
                                          HighsInt row) {
  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleSingletonRow);
  assert(!rowDeleted[row]);
  assert(rowsize[row] == 1);

  // the tree of nonzeros of this row should just contain the single nonzero
  HighsInt nzPos = rowroot[row];
  assert(nzPos != -1);
  // nonzero should have the row in the row array
  assert(Arow[nzPos] == row);
  // tree with one element should not have children
  assert(ARleft[nzPos] == -1);
  assert(ARright[nzPos] == -1);

  HighsInt col = Acol[nzPos];
  double val = Avalue[nzPos];

  // printf("singleton row\n");
  // debugPrintRow(row);
  // the row can miss the old bounds of the column by their errors too
  const double rowError = std::max(
      {sideError(row), termError(row, col),
       std::abs(val) * std::max(colLowerError[col], colUpperError[col])});
  const double lostTerms = rowLostTerms[row];
  // delete row singleton nonzero directly, we have all information that we
  // need in local variables
  markRowDeleted(row);
  unlink(nzPos);

  // zeros should not be linked in the matrix
  assert(val != 0.0);

  // check for simple redundancy, compute tightened bounds, and check
  // whether the bounds are equal in tolerances
  double lb, ub;
  bool lowerTightened, upperTightened;
  SingletonRowResult sr = computeSingletonRowBounds(
      val, model->row_lower_[row], model->row_upper_[row],
      model->col_lower_[col], model->col_upper_[col], primal_feastol,
      model->integrality_[col] != HighsVarType::kContinuous, lb, ub,
      lowerTightened, upperTightened, rowError, lostTerms);
  if (sr == SingletonRowResult::kRedundant) {
    postsolve_stack.redundantRow(row);
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleSingletonRow);
    return checkLimits(postsolve_stack);
  }
  if (sr == SingletonRowResult::kPrimalInfeasible)
    return Result::kPrimalInfeasible;

  if (lowerTightened)
    lb = removeQuotientError(
        lb, val > 0 ? model->row_lower_[row] : model->row_upper_[row], val);
  if (upperTightened)
    ub = removeQuotientError(
        ub, val > 0 ? model->row_upper_[row] : model->row_lower_[row], val);

  // a small coefficient magnifies the rounding error of the side. it must not
  // move the bound of a continuous column of a MIP past a feasible value. the
  // row is removed, so a solution may miss it by a small part of the
  // feasibility tolerance only
  const double error = sideError(row) / std::abs(val);
  double boundError = error;
  if (mipsolver != nullptr && (error > primal_feastol || lostTerms != 0.0) &&
      model->integrality_[col] == HighsVarType::kContinuous) {
    // error is a multiple of the rounding error. A small part of it covers
    // that, and if it is more than the tolerance, the solution is dropped
    const double room =
        std::max(lostTerms / std::abs(val),
                 error > primal_feastol
                     ? std::min(error, std::max(0.1 * primal_feastol,
                                                0.05 * sideError(row)) /
                                           std::abs(val))
                     : 0.0);
    boundError = std::max(room, std::min(error, primal_feastol));
    if (lowerTightened) lb = std::max(lb - room, model->col_lower_[col]);
    if (upperTightened) ub = std::min(ub + room, model->col_upper_[col]);
    lowerTightened = lb > model->col_lower_[col];
    upperTightened = ub < model->col_upper_[col];
  }

  postsolve_stack.singletonRow(row, col, val, lowerTightened, upperTightened);

  // just update bounds (and row activities). a new bound comes with the
  // rounding error of the row
  if (lowerTightened)
    HPRESOLVE_CHECKED_CALL(changeColLower(col, lb, boundError));
  // update bounds, or remove as fixed column directly
  if (ub == lb) {
    if (upperTightened) {
      colUpperError[col] = model->integrality_[col] == HighsVarType::kContinuous
                               ? storedBoundError(ub, boundError)
                               : 0.0;
      colUpperValueError[col] = 0.0;
    }
    postsolve_stack.removedFixedCol(col, lb, model->col_cost_[col],
                                    getColumnVector(col));
    HPRESOLVE_CHECKED_CALL(removeFixedCol(col));
  } else if (upperTightened)
    HPRESOLVE_CHECKED_CALL(changeColUpper(col, ub, boundError));

  if (!colDeleted[col] && colsize[col] == 0) {
    Result result = emptyCol(postsolve_stack, col);
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleSingletonRow);
    return result;
  }
  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleSingletonRow);
  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::singletonCol(HighsPostsolveStack& postsolve_stack,
                                          HighsInt col, const bool timing) {
  assert(colsize[col] == 1);
  assert(!colDeleted[col]);
  HighsInt nzPos = colhead[col];
  HighsInt row = Arow[nzPos];
  double colCoef = Avalue[nzPos];

  if (rowsize[row] == 1) {
    PresolveTimerScope timer(analysis_, kPresolveClockSingletonColSingletonRow,
                             timing);
    HPRESOLVE_CHECKED_CALL(singletonRow(postsolve_stack, row););

    if (!colDeleted[col]) {
      assert(colsize[col] == 0);
      return emptyCol(postsolve_stack, col);
    }
    return Result::kOk;
  }

  if (this->allow_rule_[kPresolveRuleDominatedCol]) {
    // detect strong / weak domination
    // Pass handleSingletonRows = false
    HPRESOLVE_TIMED_CHECKED_CALL_IF(
        timing, kPresolveClockSingletonColDominated,
        detectDominatedCol(postsolve_stack, col, false));
    if (colDeleted[col]) return Result::kOk;
  }

  // check if variable is implied integer
  if (mipsolver != nullptr)
    HPRESOLVE_CHECKED_CALL(
        static_cast<Result>(convertImpliedInteger(col, row)));

  // dual fixing
  if (this->allow_rule_[kPresolveRuleDualFixing]) {
    const bool logging_on = analysis_.logging_on_;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleDualFixing);
    HPRESOLVE_TIMED_CHECKED_CALL_IF(timing,
                                    kPresolveClockSingletonColDualFixing,
                                    dualFixing(postsolve_stack, col));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleDualFixing);
    if (colDeleted[col]) return Result::kOk;
  }

  // singleton column stuffing
  if (this->allow_rule_[kPresolveRuleColStuffing]) {
    const bool logging_on = analysis_.logging_on_;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleColStuffing);
    HPRESOLVE_TIMED_CHECKED_CALL_IF(timing, kPresolveClockSingletonColStuffing,
                                    singletonColStuffing(postsolve_stack, col));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleColStuffing);
    if (colDeleted[col]) return Result::kOk;
  };

  // the reductions above can remove the other columns of the row. if its small
  // coefficient then magnifies the rounding error of the side, only the rule
  // for a row with one column has room for that
  if (mipsolver != nullptr && rowsize[row] == 1 &&
      sideError(row) > primal_feastol * std::abs(colCoef))
    return singletonCol(postsolve_stack, col, timing);

  // update column implied bounds
  TermErrors errors;
  HPRESOLVE_TIMED_CHECKED_CALL_IF(
      timing, kPresolveClockSingletonColImpliedBounds,
      updateColImpliedBounds(row, col, colCoef, errors));

  // update row dual implied bounds
  if (model->integrality_[col] != HighsVarType::kInteger) {
    PresolveTimerScope timer(
        analysis_, kPresolveClockSingletonColRowDualImpliedBounds, timing);
    updateRowDualImpliedBounds(row, col, colCoef);
  }
  // now check if column is implied free within an equation and substitute the
  // column if that is the case
  {
    // Scope for timing the dual implied free check
    PresolveTimerScope timer(analysis_,
                             kPresolveClockSingletonColDualImpliedFree, timing);
    if (isDualImpliedFree(row) && isImpliedFree(col) &&
        !isTinyInRow(row, colCoef) &&
        this->allow_rule_[kPresolveRuleFreeColSubstitution]) {
      if (model->integrality_[col] == HighsVarType::kInteger) {
        StatusResult impliedIntegral = isImpliedIntegral(col);
        HPRESOLVE_CHECKED_CALL(static_cast<Result>(impliedIntegral));
        if (!impliedIntegral) return Result::kOk;
        // rounding the side of the row can loosen it, which resets the implied
        // bounds that the test above relied on
        if (!isDualImpliedFree(row) || !isImpliedFree(col)) return Result::kOk;
      }
      const bool logging_on = analysis_.logging_on_;

      if (logging_on)
        analysis_.startPresolveRuleLog(kPresolveRuleFreeColSubstitution);

      // todo, store which side of an implied free dual variable needs to be
      // used for substitution
      storeRow(row);

      substituteFreeCol(postsolve_stack, row, col);

      analysis_.logging_on_ = logging_on;
      if (logging_on)
        analysis_.stopPresolveRuleLog(kPresolveRuleFreeColSubstitution);
      return checkLimits(postsolve_stack);
    }
  }  // End of scope for timing the dual implied free check

  if (this->allow_rule_[kPresolveRuleZeroCostSingleton]) {
    // Remove if col is double-sided finite slack
    HPRESOLVE_CHECKED_CALL(zeroCostSingleton(postsolve_stack, col));
  }

  return Result::kOk;
}

HPresolve::Result HPresolve::emptyRow(HighsPostsolveStack& postsolve_stack,
                                      HighsInt row) {
  // Special case of rowPresolve for rows known to be empty
  //
  // Check that the row is feasible
  if (model->row_upper_[row] < -primal_feastol ||
      model->row_lower_[row] > primal_feastol)
    return Result::kPrimalInfeasible;
  postsolve_stack.redundantRow(row);
  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::rowPresolve(HighsPostsolveStack& postsolve_stack,
                                         HighsInt row) {
  assert(!rowDeleted[row]);

  const bool logging_on = analysis_.logging_on_;

  auto checkRowPrimalInfeasible = [&](HighsInt row) {
    auto missesSides = [&](double tolerance) {
      return impliedRowBounds.getSumLower(row) >
                 model->row_upper_[row] + tolerance ||
             impliedRowBounds.getSumUpper(row) <
                 model->row_lower_[row] - tolerance;
    };
    if (missesSides(rowTolerance(row)) && missesSides(termError(row)) &&
        missesSides(impliedBoundErrors(row)))
      return Result::kPrimalInfeasible;
    return Result::kOk;
  };

  auto checkRowDualInfeasible = [&](HighsInt row) {
    if ((implRowDualLower[row] > options->dual_feasibility_tolerance &&
         model->row_lower_[row] == -kHighsInf) ||
        (implRowDualUpper[row] < -options->dual_feasibility_tolerance &&
         model->row_upper_[row] == kHighsInf))
      return Result::kDualInfeasible;
    return Result::kOk;
  };

  auto checkRowRedundant = [&](HighsInt row) {
    if (isRedundant(row)) {
      // row is redundant
      int presolveRule =
          rowsize[row] != 0 ? kPresolveRuleRedundantRow : kPresolveRuleEmptyRow;
      if (logging_on) analysis_.startPresolveRuleLog(presolveRule);
      postsolve_stack.redundantRow(row);
      removeRow(row);
      analysis_.logging_on_ = logging_on;
      if (logging_on) analysis_.stopPresolveRuleLog(presolveRule);
      return checkLimits(postsolve_stack);
    }
    return Result::kOk;
  };

  // printf("row presolve: ");
  // debugPrintRow(row);

  // check for primal infeasibility
  HPRESOLVE_CHECKED_CALL(checkRowPrimalInfeasible(row));

  // check for dual infeasibility
  HPRESOLVE_CHECKED_CALL(checkRowDualInfeasible(row));

  // handle special cases directly via a call to the specialized procedure
  switch (rowsize[row]) {
    default:
      break;
    case 1:
      return singletonRow(postsolve_stack, row);
  }

  // check for redundancy
  HPRESOLVE_CHECKED_CALL(checkRowRedundant(row));
  if (rowDeleted[row]) return Result::kOk;

  if (rowsizeInteger[row] != 0 || rowsizeImplInt[row] != 0) {
    // check if setting variable to opposite bound (with respect to bound used
    // in calculation of bounds on row activity) makes row infeasible.
    // this is a special case of bound tightening, but only performed once for
    // binary variables here (see Suhl, Szymanski: Supernode processing of
    // mixed-integer models. Comput. Optim. Appl. 3(4): 317-331 (1994)).

    for (const HighsSliceNonzero& nonzero : getRowVector(row)) {
      // get column index and coefficient
      HighsInt col = nonzero.index();
      double val = nonzero.value();

      // skip continuous variables and non-binary variables
      if (model->integrality_[col] == HighsVarType::kContinuous ||
          model->col_upper_[col] != model->col_lower_[col] + 1.0)
        continue;

      // lambda for computing offset
      auto computeOffset = [&](HighsInt col, double val) {
        return std::abs(val) *
               (static_cast<HighsCDouble>(model->col_upper_[col]) -
                static_cast<HighsCDouble>(model->col_lower_[col]));
      };

      auto degree1Tests = [&](HighsInt col, double val, HighsInt direction,
                              double rowActivityBound, double rowBound) {
        // return if row is still feasible
        auto isFeasible = [&](double tolerance) {
          return direction * rowActivityBound >=
                 direction * rowBound - tolerance;
        };
        if (isFeasible(rowTolerance(row)) || isFeasible(termError(row)))
          return Result::kOk;

        // tighten bound
        if (direction * val > 0)
          HPRESOLVE_CHECKED_CALL(
              changeColLower(col, model->col_lower_[col] + 1.0));
        else
          HPRESOLVE_CHECKED_CALL(
              changeColUpper(col, model->col_upper_[col] - 1.0));
        return Result::kOk;
      };

      // perform tests
      HPRESOLVE_CHECKED_CALL(degree1Tests(
          col, val, HighsInt{1},
          impliedRowBounds.getSumUpperOrig(row, -computeOffset(col, val)),
          model->row_lower_[row]));
      HPRESOLVE_CHECKED_CALL(degree1Tests(
          col, val, HighsInt{-1},
          impliedRowBounds.getSumLowerOrig(row, computeOffset(col, val)),
          model->row_upper_[row]));
    }
  }

  // check for redundancy again
  HPRESOLVE_CHECKED_CALL(checkRowRedundant(row));
  if (rowDeleted[row]) return Result::kOk;

  auto checkRedundantBounds = [&](HighsInt col, HighsInt row) {
    // check if column singleton has redundant bounds
    assert(model->col_cost_[col] != 0.0);
    if (colsize[col] != 1) return Result::kOk;
    if (model->col_cost_[col] > 0) {
      assert(model->col_lower_[col] == -kHighsInf || !isLowerImplied(col) ||
             colLowerSource[col] == row);
      if (model->col_lower_[col] > implColLower[col] - primal_feastol)
        HPRESOLVE_CHECKED_CALL(changeColLower(col, -kHighsInf));
    } else {
      assert(model->col_upper_[col] == kHighsInf || !isUpperImplied(col) ||
             colUpperSource[col] == row);
      if (model->col_upper_[col] < implColUpper[col] + primal_feastol)
        HPRESOLVE_CHECKED_CALL(changeColUpper(col, kHighsInf));
    }
    return Result::kOk;
  };

  // Store original bounds
  double origRowUpper = model->row_upper_[row];
  double origRowLower = model->row_lower_[row];

  // Convert to equality constraint and record for dual postsolve
  if (!isEquation(row)) {
    if (isImpliedEquationAtLower(row)) {
      // save source before changeRowUpper resets it
      HighsInt dualLowerSourceCol = rowDualLowerSource[row];
      changeRowUpper(row, model->row_lower_[row]);
      postsolve_stack.impliedEquation(row, true, getRowVector(row));
      if (mipsolver == nullptr)
        HPRESOLVE_CHECKED_CALL(checkRedundantBounds(dualLowerSourceCol, row));
    } else if (isImpliedEquationAtUpper(row)) {
      // save source before changeRowLower resets it
      HighsInt dualUpperSourceCol = rowDualUpperSource[row];
      changeRowLower(row, model->row_upper_[row]);
      postsolve_stack.impliedEquation(row, false, getRowVector(row));
      if (mipsolver == nullptr)
        HPRESOLVE_CHECKED_CALL(checkRedundantBounds(dualUpperSourceCol, row));
    }
  }

  // Get row bounds
  double rowUpper = model->row_upper_[row];
  double rowLower = model->row_lower_[row];

  // Handle doubleton equations
  if (rowsize[row] == 2 && rowLower == rowUpper &&
      this->allow_rule_[kPresolveRuleDoubletonEquation]) {
    HighsPostsolveStack::RowType rowType;
    if (origRowLower == origRowUpper) {
      rowType = HighsPostsolveStack::RowType::kEq;
    } else if (origRowUpper != kHighsInf) {
      rowType = HighsPostsolveStack::RowType::kLeq;
    } else {
      assert(origRowLower != -kHighsInf);
      rowType = HighsPostsolveStack::RowType::kGeq;
    }
    return doubletonEq(postsolve_stack, row, rowType);
  }

  // todo: do additional single row presolve for mip here. It may assume a
  // non-redundant and non-infeasible row when considering variable and implied
  // bounds
  if (rowsizeInteger[row] != 0 || rowsizeImplInt[row] != 0) {
    if (rowLower == rowUpper) {
      // equation
      double impliedRowLower = impliedRowBounds.getSumLower(row);
      double impliedRowUpper = impliedRowBounds.getSumUpper(row);
      // see section 3.6 "Simple probing on a single equation", Achterberg et
      // al., Presolve Reductions in Mixed Integer Programming, INFORMS Journal
      // on Computing 32(2):473-506.
      if (impliedRowLower != -kHighsInf && impliedRowUpper != kHighsInf &&
          std::abs(impliedRowLower + impliedRowUpper - 2 * rowUpper) <=
              options->small_matrix_value) {
        // simple probing on equation case
        HighsInt binCol = -1;
        double binCoef = std::abs(impliedRowUpper - rowUpper);
        // store row
        storeRow(row);
        for (const HighsSliceNonzero& nonz : getStoredRow()) {
          if (std::abs(std::abs(nonz.value()) - binCoef) <=
                  options->small_matrix_value &&
              model->integrality_[nonz.index()] == HighsVarType::kInteger &&
              std::abs(model->col_upper_[nonz.index()] -
                       model->col_lower_[nonz.index()] - 1.0) <=
                  primal_feastol) {
            // found a binary variable that implies all other variables to be
            // fixed when it sits at one of its bounds therefore we can
            // substitute all other variables in the row
            binCol = nonz.index();
            // store the binary coefficient with its actual sign
            binCoef = nonz.value();
            break;
          }
        }

        double miss = 0.0;
        if (binCol != -1) {
          // the row does not fix a column whose coefficient is tiny, or not
          // much larger than what the two tests above let the row miss
          double minCoef = kHighsInf;
          for (const HighsSliceNonzero& nonz : getStoredRow())
            if (model->col_lower_[nonz.index()] !=
                model->col_upper_[nonz.index()])
              minCoef = std::min(minCoef, std::abs(nonz.value()));
          miss = std::abs(impliedRowLower + impliedRowUpper - 2 * rowUpper) +
                 std::abs(std::abs(binCoef) -
                          std::abs(impliedRowUpper - rowUpper));
          if (isTinyInRow(row, minCoef) || miss > primal_feastol * minCoef)
            binCol = -1;
        }

        // the row is removed with the other columns, so either all are
        // substituted or none
        if (binCol != -1 &&
            std::any_of(
                rowpositions.begin(), rowpositions.end(), [&](HighsInt pos) {
                  const HighsInt col = Acol[pos];
                  if (col == binCol ||
                      model->col_lower_[col] == model->col_upper_[col])
                    return false;
                  const double lower =
                      impliedRowBounds.getImplVarLower(row, col);
                  const double upper =
                      impliedRowBounds.getImplVarUpper(row, col);
                  return !substitutionIsAccurate(col, binCol, lower,
                                                 upper - lower);
                }))
          binCol = -1;

        if (binCol != -1) {
          // found binary column for substituting all other columns
          // printf("simple probing case on row of size %" HIGHSINT_FORMAT
          // "\n", rowsize[row]);

          // Snapshot bounds as they may change when removing or substituting
          // a column, which would make future substitutions invalid
          std::vector<std::pair<double, double>> implVarSnapshot;
          implVarSnapshot.reserve(rowpositions.size());
          for (HighsInt rowiter : rowpositions) {
            HighsInt col = Acol[rowiter];
            implVarSnapshot.emplace_back(
                impliedRowBounds.getImplVarLower(row, col),
                impliedRowBounds.getImplVarUpper(row, col));
          }

          // iterate over non-zero positions instead of iterating over the
          // HighsMatrixSlice (provided by HPresolve::getStoredRow) because the
          // latter contains pointers to Acol and Avalue that may be invalidated
          // if these vectors are reallocated (see std::vector::push_back
          // performed in HPresolve::addToMatrix).
          for (size_t i = 0; i < rowpositions.size(); ++i) {
            HighsInt rowiter = rowpositions[i];
            HighsInt col = Acol[rowiter];
            assert(Arow[rowiter] == row);

            // skip binary column
            if (col == binCol) continue;

            // Use eliminateCol rather than substituteCol to avoid
            // cascading clique fixings that could corrupt this loop
            presolveCliqueTable.eliminateCol(col);

            // get column lower and upper bounds used to compute bounds on row
            // activities
            double col_lower = implVarSnapshot[i].first;
            double col_upper = implVarSnapshot[i].second;
            assert(col_lower != -kHighsInf);
            assert(col_upper != kHighsInf);

            if (model->col_lower_[col] == model->col_upper_[col]) {
              postsolve_stack.removedFixedCol(col, model->col_lower_[col], 0.0,
                                              HighsEmptySlice());
              HPRESOLVE_CHECKED_CALL(removeFixedCol(col));
              continue;
            }

            // the column gets the values of its bounds, but the row can ask
            // for values that differ from them by the miss
            if (model->integrality_[col] == HighsVarType::kContinuous)
              passOnError(col, miss / std::abs(Avalue[rowiter]) +
                                   largerBoundError(col));

            auto remDoubletonEq = [&](HighsInt col, HighsInt binCol,
                                      HighsInt direction, double lower,
                                      double upper) {
              double bound = direction >= 0 ? upper : lower;
              double scale = direction * (lower - upper);
              double offset = bound - model->col_lower_[binCol] * scale;
              postsolve_stack.doubletonEquation(
                  -1, col, binCol, 1.0, -scale, offset, lower, upper, 0.0,
                  false, false, HighsPostsolveStack::RowType::kEq,
                  HighsEmptySlice());
              return substitute(col, binCol, offset, scale);
            };

            // 1. binary coefficient is positive:
            // setting the binary to its upper bound
            // increases the minimal activity to be equal to the row upper
            // bound and therefore all other variables are fixed to the
            // bound that contributes to the rows minimal activity, i.e. the
            // lower bound for a positive coefficient
            // This case yields the following implications:
            // binCol = ub -> nonzCol = lb
            // binCol = lb -> nonzCol = ub
            // as linear equation:
            // nonzCol = colUb - (colUb - colLb)(binCol - binLb)
            // nonzCol = colUb + binLb * (colUb - colLb) - (colUb - colLb) *
            // binCol
            // 2. the opposite case yields the following implications:
            // binCol = lb -> nonzCol = lb
            // binCol = ub -> nonzCol = ub
            // as linear equation:
            // nonzCol = colLb + (colUb - colLb)(binCol - binLb)
            // nonzCol =
            //    colLb - binLb*(colUb - colLb) + (colUb - colLb)*binCol
            HPRESOLVE_CHECKED_CALL(remDoubletonEq(
                col, binCol,
                std::signbit(binCoef) == std::signbit(Avalue[rowiter])
                    ? HighsInt{1}
                    : HighsInt{-1},
                col_lower, col_upper));
          }

          removeRow(row);
          HPRESOLVE_CHECKED_CALL(checkLimits(postsolve_stack));
          return removeRowSingletons(postsolve_stack);
        }
      }

      if (rowsizeInteger[row] + rowsizeImplInt[row] >= rowsize[row] - 1) {
        HighsInt continuousCol = -1;
        double continuousCoef = 0.0;
        std::vector<double> rowCoefsInt;
        rowCoefsInt.reserve(rowsize[row]);
        storeRow(row);

        for (const HighsSliceNonzero& nonz : getStoredRow()) {
          if (model->integrality_[nonz.index()] == HighsVarType::kContinuous) {
            assert(continuousCoef == 0.0);
            continuousCoef = nonz.value();
            continuousCol = nonz.index();
            continue;
          }

          rowCoefsInt.push_back(nonz.value());
        }

        auto isIntegralRow = [&](double intScale) {
          return std::all_of(rowpositions.begin(), rowpositions.end(),
                             [&](HighsInt pos) {
                               return Acol[pos] == continuousCol ||
                                      isIntegral(Avalue[pos], intScale);
                             });
        };

        if (continuousCoef != 0.0) {
          rowCoefsInt.push_back(rowUpper);

          double intScale = HighsIntegers::integralScale(
              rowCoefsInt, options->small_matrix_value,
              options->small_matrix_value);

          // the column is a multiple of scale only as far as the side is one of
          // 1 / intScale. integralScale allows for a small miss. a side also has
          // the rounding error of its decimals, and a larger one if presolve
          // has changed it. a small coefficient magnifies them in the column
          auto sideFits = [&]() {
            const double sideMiss =
                fractionality(rowUpper * intScale) / intScale;
            if (!costBearsMiss(continuousCol, continuousCoef, sideMiss))
              return false;
            double miss =
                std::max(sideMiss, kHighsMacheps * std::abs(rowUpper));
            if (rowMagnitude[row] != 0.0) miss = std::max(miss, sideError(row));
            return miss <= primal_feastol * std::abs(continuousCoef);
          };

          if (intScale != 0 && intScale <= 1e3 && isIntegralRow(intScale) &&
              sideFits()) {
            double scale = 1.0 / std::abs(continuousCoef * intScale);
            if (scale != 1.0) {
              // printf(
              //     "transform continuous column x to implicit integer z with x
              //     "
              //     "= %g * z\n",
              //     scale);
              HPRESOLVE_CHECKED_CALL(
                  transformColumn(postsolve_stack, continuousCol, scale, 0.0));

              // a scale below 1 magnifies the rounding errors in the bounds of
              // the column, and they must not round a bound past an integer. so
              // move a bound to an integer that is off by no more than 1e-9 in
              // the units before scaling, unless that changes the activity of
              // the equation by more than the tolerance. do the same for the
              // implied bounds, since the activities of the rows depend on them
              const double integralTol =
                  std::min(1e-9 / scale, primal_feastol * intScale);
              auto isRoundingError = [&](double bound) {
                const double error = fractionality(bound);
                return error > primal_feastol && error <= integralTol;
              };
              if (isRoundingError(implColLower[continuousCol]))
                changeImplColLower(continuousCol,
                                   std::round(implColLower[continuousCol]),
                                   colLowerSource[continuousCol]);
              if (isRoundingError(implColUpper[continuousCol]))
                changeImplColUpper(continuousCol,
                                   std::round(implColUpper[continuousCol]),
                                   colUpperSource[continuousCol]);
              if (isRoundingError(model->col_lower_[continuousCol]))
                HPRESOLVE_CHECKED_CALL(changeColLower(
                    continuousCol,
                    std::round(model->col_lower_[continuousCol])));
              if (isRoundingError(model->col_upper_[continuousCol]))
                HPRESOLVE_CHECKED_CALL(changeColUpper(
                    continuousCol,
                    std::round(model->col_upper_[continuousCol])));

              HPRESOLVE_CHECKED_CALL(static_cast<Result>(
                  convertImpliedInteger(continuousCol, -1, true)));

              if (intScale != 1.0) scaleToIntegral(row, intScale);
            }
          }
        } else {
          double intScale = HighsIntegers::integralScale(
              rowCoefsInt, options->small_matrix_value,
              options->small_matrix_value);

          // the errors of the coefficients can hide that the side is not one of
          // an integral row. the scale multiplies their roundings as well, and
          // they add up, so the integer next to the side can be the wrong one
          auto sideInDoubt = [&]() {
            const double fraction = fractionality(rowUpper * intScale);
            const double terms = computedTerms(row) * intScale;
            const double miss = fraction - roundingTolerance(row, intScale);
            return (miss > 0.0 && miss <= terms) ||
                   (terms != 0.0 && fraction + kRoundingShare * terms >= 0.5);
          };

          if (intScale != 0.0 && intScale <= 1e3 && isIntegralRow(intScale) &&
              !sideInDoubt()) {
            // the scale magnifies the rounding error of the side as well
            double rhs = rowUpper * intScale;
            const double fraction = fractionality(rhs);
            if (fraction > roundingTolerance(row, intScale))
              return Result::kPrimalInfeasible;

            rhs = std::round(rhs);

            HighsInt x1Cand = -1;
            int64_t d = 0;

            for (HighsInt i = 0; i < static_cast<HighsInt>(rowpositions.size());
                 ++i) {
              int64_t newgcd =
                  d == 0 ? int64_t(std::abs(
                               std::round(intScale * Avalue[rowpositions[i]])))
                         : HighsIntegers::gcd(
                               std::abs(std::round(intScale *
                                                   Avalue[rowpositions[i]])),
                               d);
              if (newgcd == 1) {
                // adding this variable would set the gcd to 1, therefore it
                // must be our candidate x1 for substitution. If another
                // candidate already exists no reduction is possible except for
                // scaling the equation
                if (x1Cand != -1) {
                  x1Cand = -1;
                  break;
                }
                x1Cand = i;
              } else {
                d = newgcd;
              }
            }

            // the residue of the right hand side must be known in spite of its
            // rounding error: no other integer is within that error, or the
            // side is an integer below 2^52, where an error would show as a
            // fraction. and a product of two residues must fit into 64 bits
            const bool knownRhs =
                fraction + sideError(row) * intScale < 1.0 ||
                (fraction == 0.0 &&
                 sideMagnitude(row) * intScale < 4503599627370496.0);
            if (!knownRhs || d > std::numeric_limits<int32_t>::max())
              x1Cand = -1;

            if (x1Cand != -1) {
              HighsInt x1Pos = rowpositions[x1Cand];
              HighsInt x1 = Acol[x1Pos];

              // we can substitute x1 = d * z + b, with b = a1^-1 rhs (mod d). a
              // double cannot hold this product if the right hand side is
              // large, so compute b in integers from the residue of rhs
              double b = 0.0;
              const int64_t rhsMod =
                  HighsIntegers::mod(static_cast<int64_t>(rhs), d);
              if (rhsMod != 0) {
                // compute the modular multiplicative inverse a1^-1 (mod d)
                int64_t a1 = std::round(intScale * Avalue[x1Pos]);
                a1 = HighsIntegers::mod(a1, d);
                int64_t a1Inverse = HighsIntegers::modularInverse(a1, d);
                b = static_cast<double>(
                    HighsIntegers::mod(a1Inverse * rhsMod, d));
              }

              // printf(
              //     "substitute integral column x with integral column z with "
              //     "x = %ld * z + %g\n", d, b);

              // round the bounds of z. since x1 is integral, a bound that is
              // not integral is off by at least 1 / d, which can be less than
              // the feasibility tolerance
              const double tolerance = std::min(primal_feastol, 0.5 / d);
              const double zLower =
                  std::ceil((model->col_lower_[x1] - b) / d - tolerance);
              const double zUpper =
                  std::floor((model->col_upper_[x1] - b) / d + tolerance);

              if (zLower == zUpper) {
                // z is fixed, so directly fix x1 instead of first substituting
                // with d * z + b.
                double fixVal = zLower * d + b;
                assert(fixVal > model->col_lower_[x1] - primal_feastol);
                assert(fixVal < model->col_upper_[x1] + primal_feastol);
                // change bounds
                HPRESOLVE_CHECKED_CALL(changeColBounds(x1, fixVal, fixVal));
                // remove column
                postsolve_stack.removedFixedCol(
                    x1, fixVal, model->col_cost_[x1], getColumnVector(x1));
                HPRESOLVE_CHECKED_CALL(removeFixedCol(x1));
                rowpositions.erase(rowpositions.begin() + x1Cand);
              } else {
                HPRESOLVE_CHECKED_CALL(
                    changeColBounds(x1, zLower * d + b, zUpper * d + b));
                HPRESOLVE_CHECKED_CALL(
                    transformColumn(postsolve_stack, x1, d, b));
              }

              intScale /= d;
            }

            // also round the side if it is integral only within its rounding
            // error. integral points would miss it by more than the tolerance
            if (intScale != 1.0 ||
                fractionality(model->row_upper_[row]) > primal_feastol)
              scaleToIntegral(row, intScale);
          } else if (intScale != 0.0) {
            roundSidesToMultiples(row, intScale);
          }
        }
      }
    } else {
      // inequality or ranged row, first store row positions
      storeRow(row);

      if (rowsize[row] == rowsizeInteger[row] + rowsizeImplInt[row]) {
        std::vector<double> rowCoefs;
        std::vector<HighsInt> rowIndex;
        rowCoefs.reserve(rowsize[row]);
        rowIndex.reserve(rowsize[row]);

        for (const HighsSliceNonzero& nonz : getStoredRow()) {
          assert(nonz.value() != 0.0);
          rowCoefs.push_back(nonz.value());
          rowIndex.push_back(nonz.index());
        }

        double intScale = HighsIntegers::integralScale(
            rowCoefs,
            model->row_lower_[row] == -kHighsInf ? primal_feastol
                                                 : options->small_matrix_value,
            model->row_upper_[row] == kHighsInf ? primal_feastol
                                                : options->small_matrix_value);

        // a scale magnifies the rounding error of the sides. if that can be more
        // than half a unit, the integer that a side stands for is unknown
        auto canRoundSides = [&](double scale) {
          return sideError(row) * std::abs(scale) <= 0.5;
        };

        auto roundRhs = [&](HighsCDouble rhs, HighsCDouble& roundedRhs,
                            HighsCDouble& fractionRhs,
                            HighsCDouble minRhsTightening, bool& rhsTightened,
                            HighsInt direction, double tolerance,
                            double roundingTol) {
          // round rhs
          roundedRhs = direction * floor(direction * rhs + roundingTol);
          // compute fractional part
          fractionRhs = direction * (rhs - roundedRhs);
          // check if tightened
          rhsTightened = fractionRhs >= minRhsTightening - tolerance;
        };

        auto checkScaleRow = [&](HighsInt row, HighsCDouble& roundedLhs,
                                 HighsCDouble& roundedRhs,
                                 HighsCDouble& fractionLhs,
                                 HighsCDouble& fractionRhs,
                                 HighsCDouble& minShift, HighsCDouble& maxShift,
                                 double& maxVal, bool& lhsTightened,
                                 bool& rhsTightened, bool& isInfeasible,
                                 double intScale, HighsCDouble& scale) {
          bool lhsFinite = model->row_lower_[row] != -kHighsInf;
          bool rhsFinite = model->row_upper_[row] != kHighsInf;
          roundedLhs = -kHighsInf;
          roundedRhs = kHighsInf;
          fractionLhs = 0.0;
          fractionRhs = 0.0;
          minShift = 0.0;
          maxShift = 0.0;
          maxVal = 0.0;
          lhsTightened = false;
          rhsTightened = false;
          isInfeasible = false;
          // round the scaled coefficients to the nearest integers, and find
          // the one that counts most over the bounds of its column
          std::vector<double> intCoefs(rowCoefs.size());
          size_t ref = 0;
          double refRange = -1.0;
          for (size_t i = 0; i < rowCoefs.size(); ++i) {
            intCoefs[i] = static_cast<double>(
                floor(static_cast<HighsCDouble>(rowCoefs[i]) * intScale + 0.5));
            maxVal = std::max(std::abs(intCoefs[i]), maxVal);
            if (intCoefs[i] == 0.0) continue;
            double range =
                std::abs(intCoefs[i]) * (model->col_upper_[rowIndex[i]] -
                                         model->col_lower_[rowIndex[i]]);
            if (range > refRange) {
              ref = i;
              refRange = range;
            }
          }
          if (refRange < 0.0) return false;
          double storageError = 0.0;
          // intScale is rounded, so measure against the scale that makes
          // this coefficient integral. it leaves no difference at all in a
          // row that is a multiple of the integral one, since the products
          // of two doubles below are exact
          scale = static_cast<HighsCDouble>(intCoefs[ref]) / rowCoefs[ref];
          if (!canRoundSides(static_cast<double>(scale))) return false;
          for (size_t i = 0; i < rowCoefs.size(); ++i) {
            HighsCDouble coefDelta =
                static_cast<HighsCDouble>(intCoefs[i]) * rowCoefs[ref] -
                static_cast<HighsCDouble>(intCoefs[ref]) * rowCoefs[i];
            if (coefDelta == 0.0) continue;
            coefDelta /= rowCoefs[ref];
            // the activity of the row changes by coefDelta * x. add up the
            // smallest and the largest change over the bounds of the
            // columns, however small coefDelta is: a bound can be large
            double lb = model->col_lower_[rowIndex[i]];
            double ub = model->col_upper_[rowIndex[i]];
            const double absDelta = std::abs(static_cast<double>(coefDelta));
            const bool isStorageError =
                HighsIntegers::isStorageError(absDelta, intCoefs[i]);
            if (lb == -kHighsInf || ub == kHighsInf) {
              if (isStorageError &&
                  isIntegral(rowCoefs[i], static_cast<double>(scale)))
                continue;
              return false;
            }
            if (isStorageError)
              storageError += absDelta * std::max(std::abs(lb), std::abs(ub));
            minShift += coefDelta * (coefDelta > 0.0 ? lb : ub);
            maxShift += coefDelta * (coefDelta > 0.0 ? ub : lb);
          }
          rowCoefs = std::move(intCoefs);
          HighsCDouble lhs = model->row_lower_[row];
          HighsCDouble rhs = model->row_upper_[row];
          if (lhsFinite) lhs *= scale;
          if (rhsFinite) rhs *= scale;
          // relax the sides, so that the integral row holds wherever the
          // scaled one does
          if (lhsFinite) lhs += minShift;
          if (rhsFinite) rhs += maxShift;
          // the scaled row holds in turn wherever the integral one does if
          // rounding tightens a side by the whole range of the change. what
          // is missing must be within the feasibility tolerance of the row
          // before scaling, or within the rounding error of its sides if that
          // is larger. such a side would cut off points of the integral row
          const HighsCDouble minTightening = maxShift - minShift;
          const double roundingTol =
              roundingTolerance(row, static_cast<double>(scale));
          const double tolerance = sideError(row) > primal_feastol
                                       ? roundingTol
                                       : std::min(options->small_matrix_value,
                                                  primal_feastol * intScale);
          // round left-hand and right-hand sides
          if (lhsFinite)
            roundRhs(lhs, roundedLhs, fractionLhs, minTightening, lhsTightened,
                     HighsInt{-1}, tolerance, roundingTol);
          if (rhsFinite)
            roundRhs(rhs, roundedRhs, fractionRhs, minTightening, rhsTightened,
                     HighsInt{1}, tolerance, roundingTol);
          // the coefficients may be integral but for the error of storing
          // decimals as doubles. a side that this error alone rounds to the
          // next integer would cut off points with large activities. a
          // coefficient that presolve computed can be an integer by rounding
          // alone, and then only its recorded error tells
          storageError += kRoundingShare * computedTerms(row) *
                          std::abs(static_cast<double>(scale));
          if ((lhsFinite &&
               ceil(lhs - roundingTol - storageError) != roundedLhs) ||
              (rhsFinite &&
               floor(rhs + roundingTol + storageError) != roundedRhs))
            return false;
          // check for infeasibility
          isInfeasible =
              lhsFinite && rhsFinite && roundedRhs < roundedLhs - 0.5;
          if (isInfeasible) return true;
          // beyond 2^53 not every integer is a double, and a side that is off
          // by one cuts off points
          constexpr double maxInteger = 9007199254740992.0;
          return maxVal <= maxInteger &&
                 (!lhsFinite || abs(roundedLhs) <= maxInteger) &&
                 (!rhsFinite || abs(roundedRhs) <= maxInteger);
        };

        auto scaleRow = [&](HighsInt row, HighsCDouble roundedLhs,
                            HighsCDouble roundedRhs, double scalar) {
          // scale the row
          if (roundedLhs != -kHighsInf)
            changeRowLower(row, static_cast<double>(roundedLhs / scalar));
          if (roundedRhs != kHighsInf)
            changeRowUpper(row, static_cast<double>(roundedRhs / scalar));
          // store every coefficient that the sides were computed for: a small
          // difference can count over the range of a column
          for (size_t i = 0; i < rowCoefs.size(); ++i) {
            const double val = static_cast<double>(
                static_cast<HighsCDouble>(rowCoefs[i]) / scalar);
            if (Avalue[rowpositions[i]] != val)
              setNonzero(rowpositions[i], val);
          }
        };

        auto scaleRowIntVals = [&](HighsInt row, HighsCDouble roundedLhs,
                                   HighsCDouble roundedRhs, double intScale,
                                   double maxVal) {
          // return if maximum value in scaled row or scalar are too large
          if (maxVal > 1000.0 && intScale > 100.0) return false;
          // the scale value is reasonably small, change the row values to be
          // integral
          scaleRow(row, roundedLhs, roundedRhs, 1.0);
          return true;
        };

        if (intScale != 0.0) {
          roundSidesToMultiples(row, intScale);
          HighsCDouble roundedLhs;
          HighsCDouble roundedRhs;
          HighsCDouble fractionLhs;
          HighsCDouble fractionRhs;
          HighsCDouble minShift;
          HighsCDouble maxShift;
          HighsCDouble scale;
          double maxVal;
          bool lhsTightened;
          bool rhsTightened;
          bool isInfeasible;
          if (checkScaleRow(row, roundedLhs, roundedRhs, fractionLhs,
                            fractionRhs, minShift, maxShift, maxVal,
                            lhsTightened, rhsTightened, isInfeasible, intScale,
                            scale)) {
            // check for infeasibility
            if (isInfeasible) return Result::kPrimalInfeasible;
            // only accept row whose sides were tightened
            bool rangedOrEquationRow = lhsTightened && rhsTightened;
            if (rangedOrEquationRow ||
                (lhsTightened && model->row_upper_[row] == kHighsInf) ||
                (rhsTightened && model->row_lower_[row] == -kHighsInf)) {
              // check if constraint can be scaled to integral values
              if (!scaleRowIntVals(row, roundedLhs, roundedRhs, intScale,
                                   maxVal)) {
                if (rangedOrEquationRow) {
                  // ranged or equation row
                  // scale value is large, just tighten the sides. the
                  // coefficients stay as they are, so take out the change that
                  // the integral ones made to the activity
                  roundedLhs = (roundedLhs - maxShift) / scale;
                  roundedRhs = (roundedRhs - minShift) / scale;
                  if (roundedRhs < model->row_upper_[row] - primal_feastol)
                    changeRowUpper(row, static_cast<double>(roundedRhs));
                  if (roundedLhs > model->row_lower_[row] + primal_feastol)
                    changeRowLower(row, static_cast<double>(roundedLhs));
                } else if ((rhsTightened && fractionRhs < maxShift - minShift -
                                                              primal_feastol) ||
                           (lhsTightened && fractionLhs < maxShift - minShift -
                                                              primal_feastol)) {
                  // <= or >= inequality
                  // scale value is large, so we scale back the altered
                  // constraint the scaled back constraint must be stronger
                  // than the original constraint for this to make sense with
                  // is checked with the condition above
                  scaleRow(row, roundedLhs, roundedRhs, intScale);
                }
              }
            }
          }
        } else if (!isRanged(row)) {
          // Chvatal-Gomory strengthening
          // See section 3.4 "Chvatal-Gomory strengthening of inequalities",
          // Achterberg et al., Presolve Reductions in Mixed Integer
          // Programming, INFORMS Journal on Computing 32(2):473-506.
          constexpr double maxDynamism = 1e5;
          std::vector<double> roundedRowCoefs;
          roundedRowCoefs.resize(rowsize[row]);
          std::set<double> scalars = {1.0};
          const double rowTermError = termError(row);

          // lambda for reformulating row to only contain variables with lower
          // bounds of zero (if possible)
          auto complementOrShift = [&](HighsInt direction, HighsCDouble& rhs,
                                       double& minAbsCoef, double& maxAbsCoef,
                                       double& dynamism) {
            minAbsCoef = kHighsInf;
            maxAbsCoef = 0.0;
            for (size_t i = 0; i < rowCoefs.size(); ++i) {
              // get column index and (absolute) coefficient
              HighsInt col = rowIndex[i];
              double val = direction * rowCoefs[i];
              double absval = std::abs(val);
              // compute minimum and maximum absolute coefficients along the way
              minAbsCoef = std::min(minAbsCoef, absval);
              maxAbsCoef = std::max(maxAbsCoef, absval);
              if (val < 0.0 && model->col_upper_[col] != kHighsInf) {
                // complement
                rhs -= val * static_cast<HighsCDouble>(model->col_upper_[col]);
              } else if (val > 0.0 && model->col_lower_[col] != -kHighsInf) {
                // shift
                rhs -= val * static_cast<HighsCDouble>(model->col_lower_[col]);
              } else {
                // unbounded variable; cannot shift or complement!
                return false;
              }
            }
            dynamism = maxAbsCoef / minAbsCoef;
            return true;
          };

          // undo shifting and complementation
          auto undoComplementOrShift = [&](HighsInt direction,
                                           HighsCDouble& roundedRhs) {
            for (size_t i = 0; i < rowCoefs.size(); ++i) {
              HighsInt col = rowIndex[i];
              double val = direction * rowCoefs[i];
              if (val < 0.0 && model->col_upper_[col] != kHighsInf) {
                // uncomplement
                roundedRowCoefs[i] = -roundedRowCoefs[i];
                roundedRhs += roundedRowCoefs[i] *
                              static_cast<HighsCDouble>(model->col_upper_[col]);
              } else if (val > 0.0 && model->col_lower_[col] != -kHighsInf) {
                // unshift
                roundedRhs += roundedRowCoefs[i] *
                              static_cast<HighsCDouble>(model->col_lower_[col]);
              }
              // flip coefficient sign for <= inequality
              roundedRowCoefs[i] *= direction;
            }
            // flip rhs sign for <= inequality
            roundedRhs *= direction;
          };

          // round row using given scalar
          auto roundRow = [&](double s, const HighsCDouble& rhs,
                              HighsCDouble& roundedRhs) {
            if (!canRoundSides(s)) return false;
            bool accept = false;
            HighsCDouble scalar = static_cast<HighsCDouble>(s);
            // round coefficients. one that is a little above an integer is
            // rounded down, and what it loses counts over the bounds of its
            // column
            HighsCDouble lost = 0.0;
            for (size_t i = 0; i < rowCoefs.size(); ++i) {
              // coefficient sign has not been flipped for complemented
              // variables; take absolute value of coefficient.
              const HighsCDouble scaledCoef = std::abs(rowCoefs[i]) * scalar;
              roundedRowCoefs[i] =
                  static_cast<double>(ceil(scaledCoef - kHighsTiny));
              const HighsCDouble excess = scaledCoef - roundedRowCoefs[i];
              if (excess <= 0.0) continue;
              const double range = model->col_upper_[rowIndex[i]] -
                                   model->col_lower_[rowIndex[i]];
              if (range != kHighsInf)
                lost += excess * range;
              else if (!HighsIntegers::isStorageError(
                           static_cast<double>(excess),
                           static_cast<double>(scaledCoef)))
                return false;
            }
            // round rhs (using feasibility tolerance)
            roundedRhs =
                ceil(rhs * scalar - lost -
                     std::max(roundingTolerance(row, s),
                              std::min(0.5, rowTermError * s)));
            if (roundedRhs <= primal_feastol) return false;
            HighsCDouble rhsRatio = rhs / roundedRhs;
            // the most that a point of the rounded row can violate the original
            // one by
            HighsCDouble maxViolation = 0.0;

            for (size_t i = 0; i < rowCoefs.size(); ++i) {
              const double absCoef = std::abs(rowCoefs[i]);
              // compare "normalised" coefficients, i.e. coefficients divided by
              // corresponding rhs.
              double threshold =
                  static_cast<double>(roundedRowCoefs[i] * rhsRatio);
              // return if coefficient is weaker
              if (absCoef < threshold - options->small_matrix_value)
                return false;
              // a coefficient that is only a little weaker counts over the
              // bounds of its column
              const HighsCDouble deficit =
                  roundedRowCoefs[i] * rhsRatio - absCoef;
              const double range = model->col_upper_[rowIndex[i]] -
                                   model->col_lower_[rowIndex[i]];
              if (deficit > 0.0 && (range != kHighsInf ||
                                    !HighsIntegers::isStorageError(
                                        static_cast<double>(deficit), absCoef)))
                maxViolation += deficit * range;
              // accept rounding if at least one coefficient is improved
              accept =
                  accept || (absCoef > threshold + options->small_matrix_value);
            }
            return accept && maxViolation <= 0.1 * primal_feastol;
          };

          // set up scalars suggested by Achterberg et al.
          auto setScalars = [&](double minAbsCoef, double maxAbsCoef) {
            for (HighsInt t = 1; t <= 5; t++) {
              scalars.emplace(t / maxAbsCoef);
              scalars.emplace(t / minAbsCoef);
              scalars.emplace((2 * t - 1) / (2 * minAbsCoef));
            }
          };

          // try different scalars and return if an improving one was found
          auto rowCanBeTightened = [&](const HighsCDouble& rhs,
                                       HighsCDouble& roundedRhs) {
            for (double s : scalars) {
              if (roundRow(s, rhs, roundedRhs)) return true;
            }
            return false;
          };

          // replace the model row by the rounded one
          auto updateRow = [&](HighsInt row, HighsInt direction,
                               const HighsCDouble& roundedRhs) {
            if (direction < 0)
              changeRowUpper(row, static_cast<double>(roundedRhs));
            else
              changeRowLower(row, static_cast<double>(roundedRhs));
            // store every coefficient that the side was computed for: a small
            // difference can count over the range of a column
            for (size_t i = 0; i < rowCoefs.size(); ++i)
              if (roundedRowCoefs[i] != rowCoefs[i])
                setNonzero(rowpositions[i], roundedRowCoefs[i]);
          };

          // convert to >= inequality
          // direction = -1: <= constraint, direction = 1: >= constraint
          HighsInt direction =
              model->row_upper_[row] != kHighsInf ? HighsInt{-1} : HighsInt{1};
          // get rhs
          HighsCDouble rhs =
              direction < 0 ? -model->row_upper_[row] : model->row_lower_[row];

          // initialise
          HighsCDouble roundedRhs = 0.0;
          double minAbsCoef = 0.0;
          double maxAbsCoef = 0.0;
          double dynamism = 0.0;

          // complement or shift variables to have lower bounds of zero
          if (complementOrShift(direction, rhs, minAbsCoef, maxAbsCoef,
                                dynamism)) {
            // identify scalars for row
            if (dynamism <= maxDynamism) setScalars(minAbsCoef, maxAbsCoef);
            // find a scalar that produces improved coefficients
            if (rowCanBeTightened(rhs, roundedRhs)) {
              // undo complementation and shifting
              undoComplementOrShift(direction, roundedRhs);
              // replace row by rounded one
              updateRow(row, direction, roundedRhs);
            }
          }
        }
      }

      // check for redundancy again
      HPRESOLVE_CHECKED_CALL(checkRowRedundant(row));
      if (rowDeleted[row]) return Result::kOk;

      // Strengthening the coefficient of an integer column is valid only at
      // integral bounds of the column: it uses that a column below its upper
      // bound is at least one below it. An implied bound of an integer column
      // that is within the feasibility tolerance of its column bound is not
      // rounded into the column bound, so round it here, both in the bound on
      // the activity of the row and where the side of the row is shifted.
      auto integralImplBounds = [&](HighsInt col, double& lower,
                                    double& upper) {
        lower = impliedRowBounds.getImplVarLower(row, col);
        upper = impliedRowBounds.getImplVarUpper(row, col);
        if (model->integrality_[col] == HighsVarType::kContinuous) return;
        lower = std::ceil(lower - primal_feastol);
        upper = std::floor(upper + primal_feastol);
      };

      // the bound on the activity of the row (direction = 1: upper, -1:
      // lower) from the rounded bounds of its integer columns. it is summed up
      // here in extended precision, since the side of the row may cancel most
      // of it
      auto integralActivityBound = [&](HighsInt direction) {
        double sum = direction > 0 ? impliedRowBounds.getSumUpper(row)
                                   : impliedRowBounds.getSumLower(row);
        HighsCDouble bound = sum;
        if (direction * sum == kHighsInf) return bound;
        bound = 0.0;
        for (HighsInt rowiter : rowpositions) {
          double val = Avalue[rowiter];
          if (val == 0.0) continue;
          double lower, upper;
          integralImplBounds(Acol[rowiter], lower, upper);
          bound += static_cast<HighsCDouble>(val) *
                   (direction * val > 0 ? upper : lower);
        }
        return bound;
      };

      auto strengthenCoefs = [&](HighsInt direction,
                                 HighsCDouble maxAbsCoefValue) {
        // max. absolute coefficient should not be negative
        assert(maxAbsCoefValue >= 0);

        // most rows have no coefficient that is larger
        const double maxCoef = static_cast<double>(maxAbsCoefValue);
        if (std::none_of(
                rowpositions.begin(), rowpositions.end(),
                [&](HighsInt pos) { return std::abs(Avalue[pos]) > maxCoef; }))
          return;

        // the new coefficient is what the activity of the row can pass its side
        // by. it has the error of the row, and must not be too small
        const double rowTermError = termError(row);
        const double error = std::max(sideError(row), rowTermError);
        if (maxAbsCoefValue <= error) return;
        // the activity is summed up in extended precision, so it is exact if
        // the sides and the coefficients are
        double rowError = std::max(
            rowMagnitude[row] == 0.0 ? 0.0 : sideError(row), rowTermError);
        if (rowError != 0.0 && isExactRow(row)) rowError = 0.0;
        // a coefficient that is larger by the error is valid, so with that room
        // it is as good as an exact one
        const bool addError =
            error > primal_feastol * min(maxAbsCoefValue, 1.0);
        const bool addRowError =
            !addError &&
            std::any_of(rowpositions.begin(), rowpositions.end(),
                        [&](HighsInt pos) {
                          return std::abs(Avalue[pos]) > maxAbsCoefValue &&
                                 !isAccurate(
                                     Acol[pos],
                                     static_cast<double>(maxAbsCoefValue),
                                     rowError);
                        });
        if (addError || addRowError)
          maxAbsCoefValue += addError ? error : rowError;

        const double newAbsCoef = roundUp(maxAbsCoefValue);
        if (std::fabs(static_cast<double>(maxAbsCoefValue - newAbsCoef)) >
            0.1 * primal_feastol)
          return;

        std::vector<NonzeroChange> changes;
        for (HighsInt rowiter : rowpositions) {
          // get column index and coefficient
          HighsInt col = Acol[rowiter];
          double val = direction * Avalue[rowiter];

          // skip continuous variables
          if (model->integrality_[col] == HighsVarType::kContinuous) continue;

          // get lower and upper bounds
          double col_lower, col_upper;
          integralImplBounds(col, col_lower, col_upper);

          if (val > maxAbsCoefValue + primal_feastol) {
            assert(col_upper != kHighsInf);
            changes.push_back({rowiter, direction * newAbsCoef, col_upper});
          } else if (val < -maxAbsCoefValue - primal_feastol) {
            assert(col_lower != -kHighsInf);
            changes.push_back({rowiter, -direction * newAbsCoef, col_lower});
          }
        }
        replaceNonzeros(row, direction > 0, changes,
                        addError || addRowError ? 0.0 : rowError);
      };

      if (model->row_lower_[row] == -kHighsInf) {
        // <= constraint: try to strengthen coefficients
        HighsCDouble impliedRowUpper = integralActivityBound(HighsInt{1});
        if (impliedRowUpper != kHighsInf)
          strengthenCoefs(HighsInt{1},
                          impliedRowUpper - model->row_upper_[row]);
      }

      if (model->row_upper_[row] == kHighsInf) {
        // >= constraint: try to strengthen coefficients
        HighsCDouble impliedRowLower = integralActivityBound(HighsInt{-1});
        if (impliedRowLower != -kHighsInf)
          strengthenCoefs(HighsInt{-1},
                          model->row_lower_[row] - impliedRowLower);
      }
    }
  }  // if (rowsizeInteger[row] != 0 || rowsizeImplInt[row] != 0) {

  // printf("implied bounds without tightenings: [%g,%g]\n", baseiRLower,
  //        baseiRUpper);

  auto checkForcingRow = [&](HighsInt row, HighsInt direction, double rowSide,
                             double impliedRowBound,
                             const HighsCDouble& dynamism,
                             HighsPostsolveStack::RowType rowType) {
    // 1. direction =  1 (>=): forcing row if upper bound on constraint activity
    //                         is equal to row's lower bound
    // 2. direction = -1 (<=): forcing row if lower bound on constraint activity
    //                         is equal to row's upper bound
    // scale tolerance using dynamism (ratio between absolute largest and
    // smallest coefficients)
    if (direction * rowSide == -kHighsInf ||
        direction * impliedRowBound == kHighsInf)
      return Result::kOk;
    const double slack = static_cast<double>(
        direction * (static_cast<HighsCDouble>(impliedRowBound) -
                     static_cast<HighsCDouble>(rowSide)));
    // a positive slack leaves the columns room to move away from the bounds they
    // would be fixed at, and however small that room is, a fixing can violate
    // other rows with large coefficients. so only allow a rounding error, and do
    // not scale it by the side: a slack of one ulp of a large side can be real
    if (slack > kHighsTiny ||
        -slack > std::max(static_cast<double>(primal_feastol / dynamism),
                          std::numeric_limits<double>::epsilon()))
      return Result::kOk;

    // get stored row
    auto rowVector = getStoredRow();

    // the rounding error of the side can hide that a column with a small
    // coefficient has room to move away from its bound
    const double room =
        std::max(slack, 0.0) + std::max(sideError(row), termError(row));
    for (const HighsSliceNonzero& nonzero : rowVector) {
      const double move =
          model->integrality_[nonzero.index()] == HighsVarType::kContinuous
              ? primal_feastol
              : 1.0;
      if (move * std::abs(nonzero.value()) <= room) return Result::kOk;
    }

    HighsInt nfixings = 0;
    for (const HighsSliceNonzero& nonzero : rowVector) {
      if (direction * nonzero.value() > 0) {
        if (model->col_upper_[nonzero.index()] <= implColUpper[nonzero.index()])
          ++nfixings;
      } else {
        if (model->col_lower_[nonzero.index()] >= implColLower[nonzero.index()])
          ++nfixings;
      }
    }

    if (nfixings != rowsize[row]) return Result::kOk;

    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleForcingRow);
    postsolve_stack.forcingRow(row, rowVector, rowSide, rowType);
    // already mark the row as deleted, since otherwise it would be
    // registered as changed/singleton in the process of fixing and
    // removing the contained columns
    markRowDeleted(row);
    // store the value that the row forces on each column, since fixing one
    // column can change the bounds of the others via the clique table
    std::vector<double> forcedValues;
    forcedValues.reserve(rowsize[row]);
    for (const HighsSliceNonzero& nonzero : rowVector)
      forcedValues.push_back(direction * nonzero.value() > 0
                                 ? model->col_upper_[nonzero.index()]
                                 : model->col_lower_[nonzero.index()]);
    size_t numFixed = 0;
    for (const HighsSliceNonzero& nonzero : rowVector) {
      // fixing a column deletes no other column
      assert(!colDeleted[nonzero.index()]);
      // the row admits no other value. it is deleted by now, so nothing else
      // would notice that fixing the column at a changed bound violates it
      const double forcedValue = forcedValues[numFixed++];
      if (forcedValue < model->col_lower_[nonzero.index()] - primal_feastol ||
          forcedValue > model->col_upper_[nonzero.index()] + primal_feastol)
        return Result::kPrimalInfeasible;
      if (direction * nonzero.value() > 0) {
        // the upper bound of the column is as tight as the implied upper
        // bound or comes from this row, which means it is not used in the
        // rows implied bounds. Therefore we can fix the variable at its
        // upper bound.
        HPRESOLVE_CHECKED_CALL(fixColToUpper(postsolve_stack, nonzero.index()));
      } else {
        HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, nonzero.index()));
      }
    }
    // now the row might be empty, but not necessarily because the implied
    // column bounds might be implied by other rows in which case we
    // cannot fix the column
    postsolve_stack.redundantRow(row);
    // Row removal accounted for above

    // if there are any new row singletons, also remove them immediately
    HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleForcingRow);
    return checkLimits(postsolve_stack);
  };

  if (this->allow_rule_[kPresolveRuleForcingRow]) {
    // Allow rule to consider forcing rows

    // store row and compute dynamism
    storeRow(row);
    HighsCDouble dynamism = computeDynamism(getStoredRow());

    // >= inequality
    HPRESOLVE_CHECKED_CALL(
        checkForcingRow(row, HighsInt{1}, model->row_lower_[row],
                        impliedRowBounds.getSumUpperOrig(row), dynamism,
                        HighsPostsolveStack::RowType::kGeq));
    if (rowDeleted[row]) return Result::kOk;

    // <= inequality
    HPRESOLVE_CHECKED_CALL(
        checkForcingRow(row, HighsInt{-1}, model->row_upper_[row],
                        impliedRowBounds.getSumLowerOrig(row), dynamism,
                        HighsPostsolveStack::RowType::kLeq));
    if (rowDeleted[row]) return Result::kOk;
  }

  // update implied bounds of all columns in given row
  HPRESOLVE_CHECKED_CALL(updateColImpliedBounds(row));

  // extract variable bound constraints
  extractVarBounds(row);

  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::emptyCol(HighsPostsolveStack& postsolve_stack,
                                      HighsInt col) {
  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleEmptyCol);
  if ((model->col_cost_[col] > 0 && model->col_lower_[col] == -kHighsInf) ||
      (model->col_cost_[col] < 0 && model->col_upper_[col] == kHighsInf)) {
    const double cost = std::abs(model->col_cost_[col]);
    if (cost > options->dual_feasibility_tolerance)
      return Result::kDualInfeasible;
    // the column can move without limit, so in a MIP such a cost can count. but
    // it can also be what a coefficient that was dropped has left, or the
    // rounding of a cost in the model. so the MIP is solved again without
    // presolve, and there a ray needs a proof
    if (mipsolver != nullptr && cost > costError[col]) {
      mipsolver->mipdata_->droppedBound = true;
      return Result::kDualInfeasible;
    }
    model->col_cost_[col] = 0;
  }

  if (model->col_cost_[col] > 0) {
    HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, col));
  } else if (model->col_cost_[col] < 0 ||
             std::abs(model->col_upper_[col]) <
                 std::abs(model->col_lower_[col])) {
    HPRESOLVE_CHECKED_CALL(fixColToUpper(postsolve_stack, col));
  } else if (model->col_lower_[col] != -kHighsInf) {
    HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, col));
  } else {
    HPRESOLVE_CHECKED_CALL(fixColToZero(postsolve_stack, col));
  }

  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleEmptyCol);
  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::colPresolve(HighsPostsolveStack& postsolve_stack,
                                         HighsInt col, const bool timing) {
  assert(!colDeleted[col]);
  const bool logging_on = analysis_.logging_on_;

  // check bounds
  bool isFixed;
  HPRESOLVE_CHECKED_CALL(checkColBounds(col, &isFixed));
  if (isFixed) {
    // remove fixed column
    PresolveTimerScope timer(analysis_, kPresolveClockInitialColIsFixed,
                             timing);
    postsolve_stack.removedFixedCol(col, model->col_lower_[col],
                                    model->col_cost_[col],
                                    getColumnVector(col));
    HPRESOLVE_CHECKED_CALL(removeFixedCol(col));
    return checkLimits(postsolve_stack);
  }
  switch (colsize[col]) {
    case 0: {
      PresolveTimerScope timer(analysis_, kPresolveClockInitialColIsEmpty,
                               timing);
      return emptyCol(postsolve_stack, col);
    }
    case 1: {
      PresolveTimerScope timer(analysis_, kPresolveClockInitialColIsSingleton,
                               timing);
      return singletonCol(postsolve_stack, col, timing);
    }
    default:
      break;
  }

  if (this->allow_rule_[kPresolveRuleDominatedCol]) {
    // detect strong / weak domination
    HPRESOLVE_TIMED_CHECKED_CALL_IF(timing, kPresolveClockInitialColDominated,
                                    detectDominatedCol(postsolve_stack, col));
    if (colDeleted[col]) return Result::kOk;
  }

  // column is not (weakly) dominated

  // integer columns cannot be used to tighten bounds on dual multipliers
  if (mipsolver != nullptr) {
    // lambda for changing implied row dual
    auto modifyImpliedRowDualBound = [&](HighsInt col, HighsInt row,
                                         HighsInt direction,
                                         bool isBoundImplied, HighsInt numInf) {
      if (isBoundImplied && row != -1 && numInf == 1 &&
          direction * model->col_cost_[col] >= 0 && !isRanged(row)) {
        HighsInt nzPos = findNonzero(row, col);

        if (model->integrality_[col] != HighsVarType::kInteger ||
            (rowsizeInteger[row] == rowsize[row] &&
             rowCoefficientsIntegral(row, 1.0 / Avalue[nzPos]))) {
          if (direction * Avalue[nzPos] > 0)
            changeImplRowDualLower(row, 0.0, col);
          else
            changeImplRowDualUpper(row, 0.0, col);
        }
      }
    };

    // if there is an infinite or redundant column lower bound, the reduced
    // cost of the column must not be positive (i.e. <= 0; the upper bound on
    // the reduced cost is zero).
    modifyImpliedRowDualBound(col, colLowerSource[col], HighsInt{1},
                              isLowerImplied(col),
                              impliedDualRowBounds.getNumInfSumUpperOrig(col));

    // if there is an infinite or redundant column upper bound, the reduced
    // cost of the column must not be negative (i.e. >= 0; the lower bound on
    // the reduced cost is zero).
    modifyImpliedRowDualBound(col, colUpperSource[col], HighsInt{-1},
                              isUpperImplied(col),
                              impliedDualRowBounds.getNumInfSumLowerOrig(col));

    // check if variable is implied integer
    HPRESOLVE_TIMED_CHECKED_CALL_IF(
        timing, kPresolveClockInitialColImpliedInteger,
        static_cast<Result>(convertImpliedInteger(col)));

    // shift "binary" variables to have a lower bound of zero
    if (model->integrality_[col] != HighsVarType::kContinuous &&
        model->col_lower_[col] != 0.0 &&
        (model->col_lower_[col] != -kHighsInf ||
         model->col_upper_[col] != kHighsInf) &&
        model->col_upper_[col] - model->col_lower_[col] > 0.5 &&
        model->col_upper_[col] - model->col_lower_[col] < 1.5) {
      // substitute with the bound that is smaller in magnitude and only
      // substitute if bound is not large for an integer
      if (std::abs(model->col_upper_[col]) > std::abs(model->col_lower_[col])) {
        if (std::abs(model->col_lower_[col]) < 1000.5)
          HPRESOLVE_CHECKED_CALL(transformColumn(postsolve_stack, col, 1.0,
                                                 model->col_lower_[col]));
      } else {
        if (std::abs(model->col_upper_[col]) < 1000.5)
          HPRESOLVE_CHECKED_CALL(transformColumn(postsolve_stack, col, -1.0,
                                                 model->col_upper_[col]));
      }
    }
  }

  // dual fixing
  if (this->allow_rule_[kPresolveRuleDualFixing]) {
    const bool logging_on = analysis_.logging_on_;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleDualFixing);
    HPRESOLVE_TIMED_CHECKED_CALL_IF(timing, kPresolveClockInitialColDualFixing,
                                    dualFixing(postsolve_stack, col));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleDualFixing);
    if (colDeleted[col]) return Result::kOk;
  }

  // singleton column stuffing
  if (this->allow_rule_[kPresolveRuleColStuffing]) {
    const bool logging_on = analysis_.logging_on_;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleColStuffing);
    HPRESOLVE_TIMED_CHECKED_CALL_IF(timing,
                                    kPresolveClockInitialColSingletonStuffing,
                                    singletonColStuffing(postsolve_stack, col));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleColStuffing);
    if (colDeleted[col]) return Result::kOk;
  }

  // update dual implied bounds of all rows in given column
  if (model->integrality_[col] != HighsVarType::kInteger)
    updateRowDualImpliedBounds(col);

  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::detectDominatedCol(
    HighsPostsolveStack& postsolve_stack, HighsInt col,
    bool handleSingletonRows) {
  assert(allow_rule_[kPresolveRuleDominatedCol]);
  assert(!colDeleted[col]);
  // handleSingletonRows is true by default, but set false when
  // calling detectDominatedCol in HPresolve::singletonCol
  //
  // get bounds on column dual
  double colDualUpper =
      -impliedDualRowBounds.getSumLower(col, -model->col_cost_[col]);
  double colDualLower =
      -impliedDualRowBounds.getSumUpper(col, -model->col_cost_[col]);

  const bool logging_on = analysis_.logging_on_;

  auto dominatedCol = [&](HighsInt col, double dualBound, double bound,
                          HighsInt direction) {
    // column is (strongly) dominated if the bounds on the column dual satisfy:
    // 1. lower bound >  dual feasibility tolerance (direction =  1) or
    // 2. upper bound < -dual feasibility tolerance (direction = -1).
    if (direction * dualBound <= options->dual_feasibility_tolerance)
      return Result::kOk;
    // cannot fix to +-infinity -> infeasible
    if (direction * bound == -kHighsInf) return Result::kDualInfeasible;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleDominatedCol);
    // fix variable
    if (direction > 0)
      HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, col));
    else
      HPRESOLVE_CHECKED_CALL(fixColToUpper(postsolve_stack, col));
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleDominatedCol);
    // handle row singletons (if requested)
    if (handleSingletonRows)
      HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
    return checkLimits(postsolve_stack);
  };

  auto weaklyDominatedCol = [&](HighsInt col, double dualBound, double bound,
                                double otherBound, HighsInt direction) {
    // column is weakly dominated if the bounds on the column dual satisfy:
    // 1. lower bound >= 0 (direction =  1) or
    // 2. upper bound <= 0 (direction = -1).
    // there is no tolerance: a bound with the wrong sign costs its value times
    // the distance the column is moved, which can be large.
    if (direction * dualBound < 0) return Result::kOk;
    if (direction * bound != -kHighsInf) {
      if (logging_on)
        analysis_.startPresolveRuleLog(kPresolveRuleWeaklyDominatedCol);
      // fix variable
      if (direction > 0)
        HPRESOLVE_CHECKED_CALL(fixColToLower(postsolve_stack, col));
      else
        HPRESOLVE_CHECKED_CALL(fixColToUpper(postsolve_stack, col));
      analysis_.logging_on_ = logging_on;
      if (logging_on)
        analysis_.stopPresolveRuleLog(kPresolveRuleWeaklyDominatedCol);
      // handle row singletons (if requested)
      if (handleSingletonRows)
        HPRESOLVE_CHECKED_CALL(removeRowSingletons(postsolve_stack));
      return checkLimits(postsolve_stack);
    } else if (this->allow_rule_[kPresolveRuleForcingCol]) {
      // check for forcing column (see Andersen and Andersen, Presolving in
      // linear programming. Math. Program. 71, 221-245, 1995).
      // the column's lower bound is infinite (direction = 1) or its upper
      // bound is infinite (direction = -1).
      // now get lower bound (direction = 1) or upper bound (direction = -1) on
      // column dual using the original bounds on the row duals.
      double boundOnColDual = direction > 0
                                  ? -impliedDualRowBounds.getSumUpperOrig(
                                        col, -model->col_cost_[col])
                                  : -impliedDualRowBounds.getSumLowerOrig(
                                        col, -model->col_cost_[col]);
      // the bound must be zero up to rounding errors: a column with a small
      // cost can take a large value once its rows are removed, so dropping the
      // cost may cut off the optimal solution
      if (std::abs(boundOnColDual) <= kHighsTiny) {
        // 1. column dual's upper bound is zero (since the column's lower bound
        // is infinite) and column dual's lower bound is zero as well
        // (direction = 1) or
        // 2. column dual's lower bound is zero (since the column's upper bound
        // is infinite) and column dual's upper bound is zero as well
        // (direction = -1).
        // thus, the column dual is zero, and we can remove the column
        // and all its rows
        if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleForcingCol);
        postsolve_stack.forcingColumn(
            col, getColumnVector(col), model->col_cost_[col], otherBound,
            direction < 0, model->integrality_[col] == HighsVarType::kInteger);
        markColDeleted(col);
        HighsInt coliter = colhead[col];
        while (coliter != -1) {
          HighsInt row = Arow[coliter];
          double rhs = direction * Avalue[coliter] > 0.0
                           ? model->row_upper_[row]
                           : model->row_lower_[row];
          coliter = Anext[coliter];

          postsolve_stack.forcingColumnRemovedRow(col, row, rhs,
                                                  getRowVector(row));
          removeRow(row);
        }
        analysis_.logging_on_ = logging_on;
        if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleForcingCol);
        return checkLimits(postsolve_stack);
      }
    }
    return Result::kOk;
  };

  // check for dominated column
  HPRESOLVE_CHECKED_CALL(
      dominatedCol(col, colDualLower, model->col_lower_[col], HighsInt{1}));
  if (colDeleted[col]) return Result::kOk;

  HPRESOLVE_CHECKED_CALL(
      dominatedCol(col, colDualUpper, model->col_upper_[col], HighsInt{-1}));
  if (colDeleted[col]) return Result::kOk;

  if (this->allow_rule_[kPresolveRuleWeaklyDominatedCol]) {
    // check for weakly dominated column
    HPRESOLVE_CHECKED_CALL(
        weaklyDominatedCol(col, colDualLower, model->col_lower_[col],
                           model->col_upper_[col], HighsInt{1}));
    if (colDeleted[col]) return Result::kOk;

    HPRESOLVE_CHECKED_CALL(
        weaklyDominatedCol(col, colDualUpper, model->col_upper_[col],
                           model->col_lower_[col], HighsInt{-1}));
  }
  return Result::kOk;
}

void HPresolve::computeLocks(
    HighsInt col, bool considerObjective,
    const std::function<bool(HighsInt, bool, bool)>& lockCallback) const {
  // if the callback returns true, we stop examining the locks
  if (considerObjective) {
    // consider objective function
    if (model->col_cost_[col] < 0) {
      // downlock
      if (lockCallback(-1, true, false)) return;
    } else if (model->col_cost_[col] > 0) {
      // uplock
      if (lockCallback(-1, false, true)) return;
    }
  }

  // check coefficients
  for (const auto& nz : getColumnVector(col)) {
    // implied lower bound -> downlock
    bool hasDownLock = yieldsImpliedLowerBound(nz.index(), nz.value());
    // implied upper bound -> uplock
    bool hasUpLock = yieldsImpliedUpperBound(nz.index(), nz.value());
    // callback
    if (hasDownLock || hasUpLock) {
      if (lockCallback(nz.index(), hasDownLock, hasUpLock)) break;
    }
  }
}

double HPresolve::computeImpliedLowerBound(HighsInt col, HighsInt boundCol,
                                           double boundColValue,
                                           HighsInt boundColCoeffPattern) {
  double lowerBound;
  computeColBounds(col, boundCol, boundColValue, boundColCoeffPattern,
                   &lowerBound);
  return lowerBound;
}

double HPresolve::computeImpliedUpperBound(HighsInt col, HighsInt boundCol,
                                           double boundColValue,
                                           HighsInt boundColCoeffPattern) {
  double upperBound;
  computeColBounds(col, boundCol, boundColValue, boundColCoeffPattern, nullptr,
                   &upperBound);
  return upperBound;
}

double HPresolve::computeWorstCaseLowerBound(HighsInt col, HighsInt boundCol,
                                             double boundColValue,
                                             HighsInt boundColCoeffPattern,
                                             double stop) {
  double lowerBound;
  computeColBounds(col, boundCol, boundColValue, boundColCoeffPattern, nullptr,
                   nullptr, &lowerBound, nullptr, stop);
  return lowerBound;
}

double HPresolve::computeWorstCaseUpperBound(HighsInt col, HighsInt boundCol,
                                             double boundColValue,
                                             HighsInt boundColCoeffPattern,
                                             double stop) {
  double upperBound;
  computeColBounds(col, boundCol, boundColValue, boundColCoeffPattern, nullptr,
                   nullptr, nullptr, &upperBound, stop);
  return upperBound;
}

HPresolve::Result HPresolve::checkOriginalModelBounds() {
  // Perform integer rounding of bounds on integer variables and check
  // for trivial bound violations. Only called in HPresolve::presolve,
  // and before the call to HPresolveInitialSweep::run and
  // HPresolve::initialRowAndColPresolve
  const bool is_mip = mipsolver != nullptr;
  assert(!is_mip || model->integrality_.size());
  for (HighsInt iCol = 0; iCol < model->num_col_; iCol++) {
    if (is_mip && model->integrality_[iCol] != HighsVarType::kContinuous) {
      // Perform integer rounding of bounds on integer variables
      model->col_lower_[iCol] =
          std::ceil(model->col_lower_[iCol] - primal_feastol);
      model->col_upper_[iCol] =
          std::floor(model->col_upper_[iCol] + primal_feastol);
    }
    // Check for trivial primal infeasibility
    if (model->col_lower_[iCol] > model->col_upper_[iCol])
      return Result::kPrimalInfeasible;
  }
  // Check for trivial primal infeasibility in rows
  for (HighsInt iRow = 0; iRow < model->num_row_; iRow++) {
    if (model->row_lower_[iRow] > model->row_upper_[iRow])
      return Result::kPrimalInfeasible;
  }
  return Result::kOk;
}

HPresolve::Result HPresolve::initialRowAndColPresolve(
    HighsPostsolveStack& postsolve_stack) {
  // Lambda for a full scan over the rows
  auto presolveRows = [&]() {
    PresolveTimerScope timer(analysis_, kPresolveClockInitialRow);
    for (HighsInt row = 0; row != model->num_row_; ++row) {
      if (rowDeleted[row]) continue;
      HPRESOLVE_CHECKED_CALL(rowPresolve(postsolve_stack, row));
      changedRowFlag[row] = false;
    }
    return Result::kOk;
  };

  // Lambda for a full scan over the cols
  auto presolveCols = [&]() {
    PresolveTimerScope timer(analysis_, kPresolveClockInitialCol);
    const bool timing = analysis_.analyse_presolve_time_;
    for (HighsInt col = 0; col != model->num_col_; ++col) {
      if (colDeleted[col]) continue;
      HPRESOLVE_CHECKED_CALL(colPresolve(postsolve_stack, col, timing));
      changedColFlag[col] = false;
    }
    return Result::kOk;
  };

  HPRESOLVE_CHECKED_CALL(presolveRows());
  HPRESOLVE_CHECKED_CALL(presolveCols());

  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::fastPresolveLoop(
    HighsPostsolveStack& postsolve_stack) {
  do {
    storeCurrentProblemSize();

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoopRowSingletons,
                                 removeRowSingletons(postsolve_stack));

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoopChangedRows,
                                 presolveChangedRows(postsolve_stack));

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoopDoubletonEquations,
                                 removeDoubletonEquations(postsolve_stack));

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoopColSingletons,
                                 presolveColSingletons(postsolve_stack));

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoopChangedCols,
                                 presolveChangedCols(postsolve_stack));

  } while (problemSizeReduction() > 0.01);

  return Result::kOk;
}

HPresolve::Result HPresolve::presolve(HighsPostsolveStack& postsolve_stack) {
  // For the innermost loop the rounds are nested with an outer loop
  // that layers the newer presolvers
  //
  //    fast presolve loop
  //        - empty, forcing and dominated rows and row singletons immediately
  //        after each forcing row
  //        - doubleton equations and row singletons immediately after each
  //        successful substitution
  //        - col singletons (can this introduce row singletons? If yes then
  //        immediately remove)
  //        - empty, dominated and weakly dominated columns
  //        - row singletons
  //        - if( !has enough changes ) stop
  // main loop
  //    - fast presolve loop
  //    - parallel rows and columns
  //    - if (changes found) fast presolve loop
  //    - aggregator // add limit that catches many substitutions but stops when
  //    many failures, do not run exhaustively as now
  //    - if (changes found) start main loop from beginning
  //    - primal and dual matrix sparsification
  //    - if (changes found) fast presolve loop
  //    - stop
  //

  auto presolveReturn = [&]() {
    if (mipsolver != nullptr) HPRESOLVE_CHECKED_CALL(scaleMIP(postsolve_stack));

    // analysePresolveRuleLog() should return true - no errors
    assert(analysis_.analysePresolveRuleLog());
    // Possibly report presolve log
    analysis_.analysePresolveRuleLog(true);
    return Result::kOk;
  };

  // convert model to minimization problem
  if (model->sense_ == ObjSense::kMaximize) {
    for (HighsInt i = 0; i != model->num_col_; ++i)
      model->col_cost_[i] = -model->col_cost_[i];

    model->offset_ = -model->offset_;
    assert(std::isfinite(model->offset_));
    model->sense_ = ObjSense::kMinimize;
  }

  // Need to check for time-out in checkLimits, so make sure that
  // the timer is well defined, and that its total time clock is
  // running
  assert(this->timer);
  assert(this->timer->running());

  const bool silent = silentLog();
  double report_frequency = 10;
  double current_time = this->timer->read();
  HighsInt last_report_size = model->num_col_ + model->num_row_;
  double last_report_time = current_time;
  if (options->presolve != kHighsOffString && !silent) {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "Presolving model\n");
    std::string time_str = highsTimeSecondToString(current_time);
    if (options->timeless_log) time_str = "";
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "%" HIGHSINT_FORMAT " rows, %" HIGHSINT_FORMAT
                 " cols, %" HIGHSINT_FORMAT " nonzeros %s\n",
                 model->num_row_, model->num_col_, model->numNz(),
                 time_str.c_str());
  }

  // Perform integer rounding of bounds on integer variables and check
  // for trivial bound violations - which yield
  // Result::kPrimalInfeasible
  HPRESOLVE_CHECKED_CALL(checkOriginalModelBounds());

  if (options->presolve != kHighsOffString && mipsolver == nullptr &&
      !options->presolve_rule_test &&
      this->allow_rule_[kPresolveRuleInitialSweep]) {
    numDeletedCols = 0;
    numDeletedRows = 0;
    analysis_.presolveTimerStart(kPresolveClockInitialSweep);
    const bool logging_on = analysis_.logging_on_;
    if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleInitialSweep);
    HPresolveInitialSweep sweep(*model, *options, allow_rule_, primal_feastol,
                                rowMagnitude);
    auto sweep_result = sweep.run(postsolve_stack);
    numDeletedCols = sweep.numDeletedCols();
    numDeletedRows = sweep.numDeletedRows();
    analysis_.logging_on_ = logging_on;
    if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleInitialSweep);
    analysis_.presolveTimerStop(kPresolveClockInitialSweep);
    if (sweep_result == HPresolveInitialSweep::Result::kPrimalInfeasible)
      return Result::kPrimalInfeasible;
    if (sweep_result == HPresolveInitialSweep::Result::kDualInfeasible)
      return Result::kDualInfeasible;
    // Check that time and reduction limits have not been reached
    //
    // NB Setting presolve_reduction_limit = 0 ensures that presolve
    // returns after initial sweep
    HPRESOLVE_CHECKED_CALL(checkLimits(postsolve_stack));
  }
  if (!okSetupPresolveDataStructures()) {
    highsLogUser(options->log_options, HighsLogType::kError,
                 "Insufficient memory for presolve data structures\n");
    // Memory allocation error
    return Result::kOutOfMemory;
  }

  // the loader keeps the small matrix values of a MIP. remove those that are
  // negligible in their rows. a term within the rounding error of a side must
  // not decide at which bound a row forces a column, or whether the column is
  // integral. also remove the others if the term is at most 1e-12 over the
  // bounds of the column. a larger term must stay, even if it is within the
  // feasibility tolerance: the row is relaxed by it, and another row or a cost
  // can multiply that room, so that a solution within the tolerance is better
  // than the optimum. a restart doesn't know what its rows have lost, so it
  // keeps the rest.
  //
  // the term of a column without a bound has no limit, but a column at a usual
  // value misses the row by far less than the tolerance. such a value is often
  // left of a sum that cancels in the model. if it stayed, a row could fix or
  // bound the column by it alone. so remove it as well, and solve the MIP again
  // with it: see HighsMipSolver::droppedTermsCanCount.
  //
  // the sides are relaxed for the terms, and that can make an equation a ranged
  // row. the LP or a cut would take the sides of an equation as they are and
  // divide the miss by another small coefficient
  if (mipsolver != nullptr) {
    std::vector<double> loss(model->num_row_, 0.0);
    const bool first_presolve = !mipsolver->submip &&
                                !mipsolver->keeps_small_terms_ &&
                                !mipsolver->mipdata_->presolvedBefore();
    HighsInt& num_unbounded = mipsolver->mipdata_->numDroppedUnboundedTerms;
    HighsInt num_bounded = 0;
    for (HighsInt pos = 0; pos != static_cast<HighsInt>(Avalue.size()); ++pos) {
      const double size = std::abs(Avalue[pos]);
      if (size > options->small_matrix_value) continue;
      const HighsInt row = Arow[pos];
      const HighsInt col = Acol[pos];
      if (first_presolve && (model->col_lower_[col] == -kHighsInf ||
                             model->col_upper_[col] == kHighsInf)) {
        unlink(pos);
        reinsertEquation(row);
        ++num_unbounded;
        continue;
      }
      const double miss =
          size * (model->col_upper_[col] - model->col_lower_[col]) +
          std::min(sideError(row), 0.1 * primal_feastol);
      if (!isCancelled(Avalue[pos], row, col, 0.0) &&
          (mipsolver->mipdata_->presolvedBefore() ||
           !isCancelled(Avalue[pos], col, 0.0, kDefaultMipSmallMatrixValue) ||
           loss[row] + miss > primal_feastol))
        continue;
      loss[row] += miss;
      relaxRowForTerm(row, col, Avalue[pos], 0.0, true);
      unlink(pos);
      if (!isEquation(row) && eqiters[row] != equations.end()) {
        equations.erase(eqiters[row]);
        eqiters[row] = equations.end();
      }
      reinsertEquation(row);
      ++num_bounded;
    }
    if (!silentLog() && num_bounded + num_unbounded != 0)
      highsLogUser(options->log_options, HighsLogType::kInfo,
                   "Dropped %d matrix values of at most %g, %d of them of "
                   "columns without a bound\n",
                   int(num_bounded + num_unbounded),
                   options->small_matrix_value, int(num_unbounded));
  }

  // initialize substitution opportunities
  analysis_.presolveTimerStart(kPresolveClockSetupSubstitutionOpportunities);
  setupSubstitutionOpportunities();
  analysis_.presolveTimerStop(kPresolveClockSetupSubstitutionOpportunities);

  // another presolve would add rounding errors that the search of the model as
  // a whole does not have
  if (mipsolver != nullptr && mipsolver->mipdata_->isPresolvedPart())
    return Result::kOk;

  if (options->presolve != kHighsOffString) {
    auto report = [&]() {
      if (!silent) {
        HighsInt numCol = model->num_col_ - numDeletedCols;
        HighsInt numRow = model->num_row_ - numDeletedRows;
        HighsInt numNonz =
            static_cast<HighsInt>(Avalue.size() - freeslots.size());
        std::string time_str = highsTimeSecondToString(current_time);
        if (options->timeless_log) time_str = "";
        highsLogUser(options->log_options, HighsLogType::kInfo,
                     "%" HIGHSINT_FORMAT " rows, %" HIGHSINT_FORMAT
                     " cols, %" HIGHSINT_FORMAT " nonzeros %s\n",
                     numRow, numCol, numNonz, time_str.c_str());
      }
    };

    // Need to check for time-out in checkLimits, so make sure that
    // the timer is well defined, and that its total time clock is
    // running
    assert(this->timer);
    assert(this->timer->running());

    // Possibly just perform a bespoke presolve rule test
    if (options->presolve_rule_test) {
      HPRESOLVE_CHECKED_CALL(presolveRuleTest(postsolve_stack));
      return presolveReturn();
    }

    HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockInitial,
                                 initialRowAndColPresolve(postsolve_stack));

    HighsInt numParallelRowColCalls = 0;
    // ReductionType::kEqualityRowAddition(s) has no basis postsolve,
    // so can only be used when basis postsolve is not required - when
    // the problem is a MIP, IPM is run without crossover, or when
    // PDLP is used. However, if the LP is reduced to empty, the basis
    // must not be formed in the case of IPM without crossover or PDLP
    bool trySparsify = !may_require_basis_postsolve_;
    bool tryProbing = mipsolver != nullptr;
    bool tryFourierMotzkin = mipsolver != nullptr;
    HighsInt numCliquesBeforeProbing = -1;
    bool domcolAfterProbingCalled = false;
    bool dependentEquationsCalled = mipsolver != nullptr;

    // Start of main presolve loop
    //
    while (true) {
      assert(model->num_col_ >= numDeletedCols);
      assert(model->num_row_ >= numDeletedRows);
      HighsInt current_size =
          model->num_col_ - numDeletedCols + model->num_row_ - numDeletedRows;
      if (options->output_flag) {
        current_time = this->timer->read();
        if (current_size < 0.85 * last_report_size ||
            current_time > last_report_time + report_frequency) {
          last_report_size = current_size;
          last_report_time = current_time;
          report();
        }
      }

      HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoop,
                                   fastPresolveLoop(postsolve_stack));

      storeCurrentProblemSize();

      // when presolving after a restart the clique table and implication
      // structure may contain substitutions which we apply directly before
      // running the aggregator as they might lose validity otherwise
      if (mipsolver != nullptr) {
        HighsInt numDelCol = 0;
        HPRESOLVE_CHECKED_CALL(
            applyConflictGraphSubstitutions(postsolve_stack, numDelCol));
      }

      HighsInt numColsEliminatedFourierMotzkin = 0;
      if (tryFourierMotzkin && this->allow_rule_[kPresolveRuleFourierMotzkin]) {
        HPRESOLVE_CHECKED_CALL(
            fourierMotzkin(postsolve_stack, numColsEliminatedFourierMotzkin));
        tryFourierMotzkin = false;
      }

      if (reducedToEmpty()) break;

      if (this->allow_rule_[kPresolveRuleAggregator]) {
        HPRESOLVE_TIMED_CHECKED_CALL(
            kPresolveClockAggregator,
            aggregatorCheckingSymmetry(postsolve_stack));
      }

      if (problemSizeReduction() > 0.05) continue;

      if (trySparsify && this->allow_rule_[kPresolveRuleSparsify]) {
        HighsInt numNz = numNonzeros();
        HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockSparsify,
                                     sparsify(postsolve_stack));
        double nzReduction =
            100.0 * (1.0 - (numNonzeros() / static_cast<double>(numNz)));

        if (nzReduction > 0) {
          highsLogDev(options->log_options, HighsLogType::kInfo,
                      "Sparsify removed %.1f%% of nonzeros\n", nzReduction);

          HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoop,
                                       fastPresolveLoop(postsolve_stack));
        }
        trySparsify = false;
      }

      if (this->allow_rule_[kPresolveRuleParallelRowsAndCols] &&
          numParallelRowColCalls < 5) {
        if (shrinkProblemEnabled && (numDeletedCols >= model->num_col_ / 2 ||
                                     numDeletedRows >= model->num_row_ / 2)) {
          analysis_.presolveTimerStart(kPresolveClockShrinkProblem);
          shrinkProblem(postsolve_stack);
          analysis_.presolveTimerStop(kPresolveClockShrinkProblem);

          toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                model->a_matrix_.start_);
          okFromCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                    model->a_matrix_.start_);
        }
        storeCurrentProblemSize();
        HPRESOLVE_TIMED_CHECKED_CALL(
            kPresolveClockParallelRowsAndCols,
            detectParallelRowsAndCols(postsolve_stack));
        ++numParallelRowColCalls;
        if (problemSizeReduction() > 0.05) continue;
      }

      if (postsolve_stack.numReductions() == 35039) {
      }
      HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoop,
                                   fastPresolveLoop(postsolve_stack));

      if (mipsolver != nullptr) {
        HighsInt num_strengthened = -1;
        HPRESOLVE_CHECKED_CALL(
            strengthenInequalities(postsolve_stack, num_strengthened));
        assert(num_strengthened >= 0);
        if (num_strengthened > 0)
          highsLogDev(options->log_options, HighsLogType::kInfo,
                      "Strengthened %" HIGHSINT_FORMAT " coefficients\n",
                      num_strengthened);
      }

      HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoop,
                                   fastPresolveLoop(postsolve_stack));

      if (mipsolver != nullptr && numCliquesBeforeProbing == -1) {
        numCliquesBeforeProbing = mipsolver->mipdata_->cliquetable.numCliques();
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(dominatedColumns(postsolve_stack));
        if (problemSizeReduction() > 0.0)
          HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      // enumerate solutions
      if (mipsolver != nullptr && this->allow_rule_[kPresolveRuleEnumeration]) {
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(enumerateSolutions(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      if (tryProbing && this->allow_rule_[kPresolveRuleProbing]) {
        HPRESOLVE_CHECKED_CALL(detectImpliedIntegers());
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(runProbing(postsolve_stack));
        tryProbing = probingContingent > numProbed &&
                     (problemSizeReduction() > 1.0 || probingEarlyAbort);
        trySparsify = true;
        if (problemSizeReduction() > 0.05 || tryProbing) continue;
        HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
      }

      if (!dependentEquationsCalled) {
        if (shrinkProblemEnabled && (numDeletedCols >= model->num_col_ / 2 ||
                                     numDeletedRows >= model->num_row_ / 2)) {
          analysis_.presolveTimerStart(kPresolveClockShrinkProblem);
          shrinkProblem(postsolve_stack);
          analysis_.presolveTimerStop(kPresolveClockShrinkProblem);

          toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                model->a_matrix_.start_);
          okFromCSC(model->a_matrix_.value_, model->a_matrix_.index_,
                    model->a_matrix_.start_);
        }
        storeCurrentProblemSize();
        if (this->allow_rule_[kPresolveRuleDependentEquations]) {
          HPRESOLVE_TIMED_CHECKED_CALL(
              kPresolveClockDependentEquations,
              removeDependentEquations(postsolve_stack));
          dependentEquationsCalled = true;
        }
        if (this->allow_rule_[kPresolveRuleDependentFreeCols]) {
          HPRESOLVE_TIMED_CHECKED_CALL(
              kPresolveClockDependentFreeCol,
              removeDependentFreeCols(postsolve_stack));
        }
        if (problemSizeReduction() > 0.05) continue;
      }

      if (mipsolver != nullptr &&
          mipsolver->mipdata_->cliquetable.numCliques() >
              numCliquesBeforeProbing &&
          !domcolAfterProbingCalled) {
        domcolAfterProbingCalled = true;
        storeCurrentProblemSize();
        HPRESOLVE_CHECKED_CALL(dominatedColumns(postsolve_stack));
        if (problemSizeReduction() > 0.0)
          HPRESOLVE_CHECKED_CALL(fastPresolveLoop(postsolve_stack));
        if (problemSizeReduction() > 0.05) continue;
      }

      break;
    }

    if (!reducedToEmpty()) report();
  } else {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "\nPresolve is switched off\n");
    // the solve before had this from its presolve
    if (mipsolver != nullptr && mipsolver->solves_again_ &&
        !mipsolver->mipdata_->presolvedBefore())
      HPRESOLVE_CHECKED_CALL(mergeEqualIntegerColumns(postsolve_stack));
  }

  return presolveReturn();
}

HPresolve::Result HPresolve::checkTimeLimit() {
  assert(timer);
  if (mipsolver != nullptr) mipsolver->reportEarlySolution();
  if (options->time_limit < kHighsInf && timer->read() >= options->time_limit)
    return Result::kStopped;
  return Result::kOk;
}

HPresolve::Result HPresolve::checkLimits(HighsPostsolveStack& postsolve_stack) {
  size_t numreductions = postsolve_stack.numReductions();

  bool debug_report = false;
  HighsInt check_col = debugGetCheckCol();
  HighsInt check_row = debugGetCheckRow();
  bool col_bound_change = false;
  bool row_bound_change = false;
  if (check_col >= 0 || check_row >= 0) {
    if (check_col >= 0) {
      col_bound_change =
          numreductions == 1 ||
          postsolve_stack.debug_prev_col_lower !=
              model->col_lower_[check_col] ||
          postsolve_stack.debug_prev_col_upper != model->col_upper_[check_col];
      postsolve_stack.debug_prev_col_lower = model->col_lower_[check_col];
      postsolve_stack.debug_prev_col_upper = model->col_upper_[check_col];
    }
    if (check_row >= 0) {
      row_bound_change =
          numreductions == 1 ||
          postsolve_stack.debug_prev_row_lower !=
              model->row_lower_[check_row] ||
          postsolve_stack.debug_prev_row_upper != model->row_upper_[check_row];
      postsolve_stack.debug_prev_row_lower = model->row_lower_[check_row];
      postsolve_stack.debug_prev_row_upper = model->row_upper_[check_row];
    }
    debug_report = numreductions > postsolve_stack.debug_prev_numreductions;
  }
  if (check_col >= 0 && col_bound_change && debug_report) {
    printf("After reduction %4d: col = %4d[%s] has bounds [%11.4g, %11.4g]\n",
           static_cast<int>(numreductions - 1), static_cast<int>(check_col),
           model->col_names_[check_col].c_str(), model->col_lower_[check_col],
           model->col_upper_[check_col]);
    postsolve_stack.debug_prev_numreductions = numreductions;
  }
  if (check_row >= 0 && row_bound_change && debug_report) {
    printf("After reduction %4d: row = %4d[%s] has bounds [%11.4g, %11.4g]\n",
           static_cast<int>(numreductions - 1), static_cast<int>(check_row),
           model->row_names_[check_row].c_str(), model->row_lower_[check_row],
           model->row_upper_[check_row]);
    postsolve_stack.debug_prev_numreductions = numreductions;
  }

  // Rows and columns without a reduction take time too
  if ((numreductions & 1023u) == 0 || (++num_check_limits_ & 1023u) == 0)
    HPRESOLVE_CHECKED_CALL(checkTimeLimit());

  // Record the value of numreductions so that the next call with an
  // increase in numreductions can be identified
  this->last_reduction_ = numreductions;
  return numreductions >= this->reductionLimit ? Result::kStopped : Result::kOk;
}

void HPresolve::storeCurrentProblemSize() {
  oldNumCol = model->num_col_ - numDeletedCols;
  oldNumRow = model->num_row_ - numDeletedRows;
}

double HPresolve::problemSizeReduction() const {
  double colReduction =
      100.0 *
      static_cast<double>(oldNumCol - (model->num_col_ - numDeletedCols)) /
      oldNumCol;
  double rowReduction =
      100.0 *
      static_cast<double>(oldNumRow - (model->num_row_ - numDeletedRows)) /
      oldNumRow;

  return std::max(rowReduction, colReduction);
}

void HPresolve::computeColBounds(HighsInt col, HighsInt boundCol,
                                 double boundColValue,
                                 HighsInt boundColCoeffPattern,
                                 double* lowerBound, double* upperBound,
                                 double* worstCaseLowerBound,
                                 double* worstCaseUpperBound,
                                 double worstCaseStop) {
  assert(!colDeleted[col]);
  assert(boundCol == -1 || !colDeleted[boundCol]);
  assert(col != boundCol);

  // return if nothing to do
  if (lowerBound == nullptr && upperBound == nullptr &&
      worstCaseLowerBound == nullptr && worstCaseUpperBound == nullptr)
    return;

  // lambda for skipping non-zeros
  auto skipNonZero = [&](HighsInt row, double val) {
    bool lowerRequested =
        lowerBound != nullptr || worstCaseLowerBound != nullptr;
    bool upperRequested =
        upperBound != nullptr || worstCaseUpperBound != nullptr;
    bool hasLower = yieldsImpliedLowerBound(row, val);
    bool hasUpper = yieldsImpliedUpperBound(row, val);
    return ((!upperRequested && lowerRequested && !hasLower) ||
            (!lowerRequested && upperRequested && !hasUpper) ||
            (upperRequested && lowerRequested && !hasLower && !hasUpper));
  };

  // struct for storing non-zeros
  struct nonZeros {
    HighsInt row;
    double jval;
    double kval;
  };

  std::vector<nonZeros> nzs;
  nzs.reserve(colsize[col]);

  auto storeTriplet = [&](HighsInt row, double jval, double kval) {
    // are coefficients required to have the same or opposite signs?
    // otherColCoeffPattern =  0: accept any coefficient pair
    // otherColCoeffPattern =  1: accept coefficients with same signs
    // otherColCoeffPattern = -1: accept coefficients with opposite signs
    if (boundColCoeffPattern != 0 &&
        std::signbit(jval) != std::signbit(boundColCoeffPattern * kval))
      return;
    nzs.push_back({row, jval, kval});
  };

  // store triplets (row, nonzero, nonzero) in a vector to speed up bound
  // computation
  if (boundCol != -1) {
    if (colsize[col] < colsize[boundCol]) {
      for (const auto& colNz : getColumnVector(col)) {
        // skip non-zero if it does not yield requested bounds
        if (skipNonZero(colNz.index(), colNz.value())) continue;
        HighsInt nzPos = findNonzero(colNz.index(), boundCol);
        if (nzPos == -1) continue;
        storeTriplet(colNz.index(), colNz.value(), Avalue[nzPos]);
      }
    } else {
      for (const auto& colNz : getColumnVector(boundCol)) {
        HighsInt nzPos = findNonzero(colNz.index(), col);
        if (nzPos == -1) continue;
        // skip non-zero if it does not yield requested bounds
        if (skipNonZero(colNz.index(), Avalue[nzPos])) continue;
        storeTriplet(colNz.index(), Avalue[nzPos], colNz.value());
      }
    }
  } else {
    for (const auto& colNz : getColumnVector(col)) {
      // skip non-zero if it does not yield requested bounds
      if (skipNonZero(colNz.index(), colNz.value())) continue;
      nzs.push_back({colNz.index(), colNz.value(), -kHighsInf});
    }
  }

  // initialise bounds
  if (lowerBound != nullptr) *lowerBound = -kHighsInf;
  if (upperBound != nullptr) *upperBound = kHighsInf;
  if (worstCaseLowerBound != nullptr) *worstCaseLowerBound = -kHighsInf;
  if (worstCaseUpperBound != nullptr) *worstCaseUpperBound = kHighsInf;

  // lambda for actual bound computation
  auto computeBound = [&](const nonZeros& triplet, double rhs,
                          HighsInt direction, bool isLowerBound,
                          bool isWorstCaseBound) {
    HighsCDouble residual;
    if ((direction > 0 && !isWorstCaseBound) ||
        (direction < 0 && isWorstCaseBound)) {
      residual = isWorstCaseBound ? impliedRowBounds.getResidualSumLower(
                                        triplet.row, col, triplet.jval,
                                        boundCol, triplet.kval, boundColValue)
                                  : impliedRowBounds.getResidualSumLowerOrig(
                                        triplet.row, col, triplet.jval,
                                        boundCol, triplet.kval, boundColValue);
      if (residual == -kHighsInf) return std::copysign(kHighsInf, triplet.jval);
    } else {
      residual = isWorstCaseBound ? impliedRowBounds.getResidualSumUpper(
                                        triplet.row, col, triplet.jval,
                                        boundCol, triplet.kval, boundColValue)
                                  : impliedRowBounds.getResidualSumUpperOrig(
                                        triplet.row, col, triplet.jval,
                                        boundCol, triplet.kval, boundColValue);
      if (residual == kHighsInf) return -std::copysign(kHighsInf, triplet.jval);
    }
    const HighsCDouble numerator = static_cast<HighsCDouble>(rhs) - residual;
    double bound = removeQuotientError(
        static_cast<double>(numerator / triplet.jval), numerator, triplet.jval);
    // round bounds on integer columns. implied bounds hold for every feasible
    // solution, so they are rounded with the primal feasibility tolerance. a
    // small coefficient magnifies the rounding error of the row, so an integer
    // that misses the row by at most 1e-9 must not be cut off either, as in
    // computeSingletonRowBounds, nor one that misses it by the rounding error
    // of a large side. worst-case bounds are values at which the row is
    // satisfied for any values of the other columns, and solutions beyond them
    // are given up for one at the bound. if that one misses the row, even
    // within the tolerance, a later reduction can cut it off, and then both are
    // lost. so allow for rounding errors only.
    if (model->integrality_[col] != HighsVarType::kContinuous) {
      const double absVal = std::abs(triplet.jval);
      double tol = std::max({primal_feastol, std::min(1e-9 / absVal, 1e-2),
                             sideError(triplet.row) / absVal});
      if (isWorstCaseBound) {
        const double magnitude =
            std::max({1.0, std::abs(rhs), static_cast<double>(abs(residual))});
        tol = std::min(primal_feastol / std::max(1.0, absVal),
                       5e-15 * magnitude / absVal);
      } else {
        const double magnitude = std::max(
            {std::abs(rhs), static_cast<double>(abs(residual)),
             rowMagnitude[triplet.row]});
        tol = std::max(tol, kHighsTiny * magnitude / absVal);
        // a row can have many columns. so look at its terms only if the bound
        // is tighter than that of the column
        if (isLowerBound ? std::ceil(bound - tol) > model->col_lower_[col]
                         : std::floor(bound + tol) < model->col_upper_[col])
          tol = std::max(tol, termError(triplet.row, col) / absVal);
      }
      bound = isLowerBound ? std::ceil(bound - tol) : std::floor(bound + tol);
    }
    return bound;
  };

  // lambda for updating tightest bounds
  auto updateBounds = [&](const nonZeros& triplet, double rhs,
                          HighsInt direction) {
    if (direction * rhs == kHighsInf) return;
    if (direction * triplet.jval < 0) {
      // lower bounds
      if (lowerBound != nullptr)
        *lowerBound = std::max(
            *lowerBound, computeBound(triplet, rhs, direction, true, false));
      if (worstCaseLowerBound != nullptr && *worstCaseLowerBound != kHighsInf)
        *worstCaseLowerBound =
            std::max(*worstCaseLowerBound,
                     computeBound(triplet, rhs, direction, true, true));
    } else {
      // upper bounds
      if (upperBound != nullptr)
        *upperBound = std::min(
            *upperBound, computeBound(triplet, rhs, direction, false, false));
      if (worstCaseUpperBound != nullptr && *worstCaseUpperBound != -kHighsInf)
        *worstCaseUpperBound =
            std::min(*worstCaseUpperBound,
                     computeBound(triplet, rhs, direction, false, true));
    }
  };

  // a worst-case bound requested alone only grows (lower) or shrinks
  // (upper) over the rows, so stop once it is finite on the side of
  // worstCaseStop (lower) or -worstCaseStop (upper) where the caller stops
  const bool onlyWorstCaseLower = lowerBound == nullptr &&
                                  upperBound == nullptr &&
                                  worstCaseUpperBound == nullptr;
  const bool onlyWorstCaseUpper = lowerBound == nullptr &&
                                  upperBound == nullptr &&
                                  worstCaseLowerBound == nullptr;

  // compute bounds
  for (const auto& triplet : nzs) {
    // compute bounds using right-hand side (direction = 1) and left-hand side
    // (direction = -1)
    updateBounds(triplet, model->row_upper_[triplet.row], HighsInt{1});
    updateBounds(triplet, model->row_lower_[triplet.row], HighsInt{-1});
    if ((onlyWorstCaseLower && *worstCaseLowerBound >= worstCaseStop &&
         *worstCaseLowerBound != -kHighsInf) ||
        (onlyWorstCaseUpper && *worstCaseUpperBound <= -worstCaseStop &&
         *worstCaseUpperBound != kHighsInf))
      break;
  }
}

bool HPresolve::silentLog() const {
  return mipsolver && mipsolver->mipdata_->numRestarts > 0;
}

void HPresolve::moveCutsToPool(HighsPostsolveStack& postsolve_stack) {
  if (mipsolver == nullptr) return;
  std::vector<HighsInt> cutinds;
  std::vector<double> cutvals;
  cutinds.reserve(model->num_col_);
  cutvals.reserve(model->num_col_);
  HighsInt numcuts = 0;
  // The matrix of the model and the objective limit are still those of before
  // the restart. HighsMipSolverData::performRestart() logs these cuts later
  HighsCutPool& cutpool = mipsolver->mipdata_->getCutPool();
  cutpool.source = nullptr;
  for (HighsInt i : postsolve_stack.getCutRows()) {
    ++numcuts;
    storeRow(i);
    cutinds.clear();
    cutvals.clear();
    for (HighsInt j : rowpositions) {
      cutinds.push_back(Acol[j]);
      cutvals.push_back(Avalue[j]);
    }

    // the cut pool takes the side as exact, so give it room for its rounding
    // error if presolve has changed it. an integral side stays one
    const bool integral = rowsizeInteger[i] + rowsizeImplInt[i] == rowsize[i] &&
                          rowCoefficientsIntegral(i, 1.0);
    double rhs = model->row_upper_[i];
    if (rowMagnitude[i] != 0.0) {
      rhs += sideError(i);
      if (integral) rhs = std::floor(rhs + primal_feastol);
    }

    cutpool.addCut(*mipsolver, cutinds.data(), cutvals.data(), cutinds.size(),
                   rhs, integral, true, false, false);

    markRowDeleted(i);
    for (HighsInt j : rowpositions) unlink(j);
  }
  cutpool.source = "other";

  if (numcuts == 0) return;

  // Compact deleted cut rows. shrinkProblem must not be used here
  // because it replaces the cutpool with a new empty one, destroying
  // the cuts that were just added above.
  HighsInt oldNumRow = model->num_row_;
  std::vector<HighsInt> newRowIndex(oldNumRow);
  HighsInt newNumRow = 0;
  for (HighsInt i = 0; i < oldNumRow; ++i) {
    if (rowDeleted[i])
      newRowIndex[i] = -1;
    else
      newRowIndex[i] = newNumRow++;
  }
  model->num_row_ = newNumRow;

  // passOnRowErrors() has set these before the cuts left
  std::vector<double>& sideMagnitudes = mipsolver->mipdata_->rowSideMagnitude;
  std::vector<double>& coefErrors = mipsolver->mipdata_->rowCoefError;
  std::vector<double>& roundings = mipsolver->mipdata_->rowRounding;
  sideMagnitudes.resize(oldNumRow);
  coefErrors.resize(oldNumRow);
  roundings.resize(oldNumRow);
  for (HighsInt i = 0; i < oldNumRow; ++i) {
    if (newRowIndex[i] == -1 || newRowIndex[i] == i) continue;
    model->row_lower_[newRowIndex[i]] = model->row_lower_[i];
    model->row_upper_[newRowIndex[i]] = model->row_upper_[i];
    rowMagnitude[newRowIndex[i]] = rowMagnitude[i];
    if (!rowUnit.empty()) rowUnit[newRowIndex[i]] = rowUnit[i];
    if (!rowShrinkage.empty()) rowShrinkage[newRowIndex[i]] = rowShrinkage[i];
    if (!rowLostTerms.empty()) rowLostTerms[newRowIndex[i]] = rowLostTerms[i];
    sideMagnitudes[newRowIndex[i]] = sideMagnitudes[i];
    coefErrors[newRowIndex[i]] = coefErrors[i];
    roundings[newRowIndex[i]] = roundings[i];
  }
  sideMagnitudes.resize(model->num_row_);
  coefErrors.resize(model->num_row_);
  roundings.resize(model->num_row_);
  model->row_lower_.resize(model->num_row_);
  model->row_upper_.resize(model->num_row_);
  rowMagnitude.resize(model->num_row_);
  rowUnit.resize(model->num_row_, 1.0);
  rowShrinkage.resize(model->num_row_, 1.0);
  model->row_names_.resize(model->num_row_);

  for (size_t i = 0; i < Avalue.size(); ++i) {
    if (Avalue[i] == 0) continue;
    assert(newRowIndex[Arow[i]] != -1);
    Arow[i] = newRowIndex[Arow[i]];
  }

  mipsolver->mipdata_->implications.reindexRows(model->num_row_, newRowIndex);
}

bool HPresolve::reducedModelIsAccepted() const {
  // whether HiGHS would accept the reduced model from a user. the values can
  // grow along a chain of substitutions, until they are too large or, beyond
  // the largest double, undefined. no comparison with an undefined value holds.
  // the MIP solver passes the model to an LP solver, which refuses large
  // values. an LP is solved with any that are finite
  const bool is_mip = mipsolver != nullptr;
  const double cost_limit = is_mip ? options->infinite_cost : kHighsInf;
  const double bound_limit = is_mip ? options->infinite_bound : kHighsInf;
  const double matrix_limit = is_mip ? options->large_matrix_value : kHighsInf;
  auto boundsAccepted = [&](const std::vector<double>& lower,
                            const std::vector<double>& upper) {
    for (size_t i = 0; i != lower.size(); ++i)
      if (!(lower[i] < bound_limit && upper[i] > -bound_limit)) return false;
    return true;
  };
  auto valuesAccepted = [](const std::vector<double>& values, double limit) {
    return std::all_of(values.begin(), values.end(),
                       [&](double value) { return std::abs(value) < limit; });
  };
  return std::isfinite(model->offset_) &&
         valuesAccepted(model->col_cost_, cost_limit) &&
         boundsAccepted(model->col_lower_, model->col_upper_) &&
         boundsAccepted(model->row_lower_, model->row_upper_) &&
         valuesAccepted(model->a_matrix_.value_, matrix_limit);
}

HighsModelStatus HPresolve::run(HighsPostsolveStack& postsolve_stack) {
  presolve_status_ = HighsPresolveStatus::kNotSet;
  shrinkProblemEnabled = true;
  postsolve_stack.debug_prev_numreductions = 0;
  postsolve_stack.debug_prev_col_lower = 0;
  postsolve_stack.debug_prev_col_upper = 0;
  postsolve_stack.debug_prev_row_lower = 0;
  postsolve_stack.debug_prev_row_upper = 0;
  // Presolve should only be called with a model that has a non-empty
  // constraint matrix unless it has no rows
  assert(model->numNz() || model->num_row_ == 0);
  auto reportReductions = [&]() {
    if (options->presolve != kHighsOffString &&
        reductionLimit < kHighsSize_tInf) {
      highsLogUser(options->log_options, HighsLogType::kInfo,
                   "Presolve performed %" PRId64 " of %" PRId64
                   " permitted reductions\n",
                   postsolve_stack.numReductions(), reductionLimit);
    }
  };
  auto reportProfiling = [&]() {
    // Presolve profiling not currently enabled for MIP
    this->analysis_.presolveTimerStop(kPresolveClockPresolve);
    this->analysis_.reportPresolveTimer();
  };

  Result result;
  try {
    result = presolve(postsolve_stack);
  } catch (const std::exception& exception) {
    highsLogDev(options->log_options, HighsLogType::kError,
                "Exception %s in Presolve::presolve\n", exception.what());
    result = handleExceptionIsOom(options->log_options, "presolve", exception)
                 ? Result::kOutOfMemory
                 : Result::kException;
  }
  // Stop any presolve rule logging that is currently running, check
  // the presolve rule logging for errors, and analyse it
  analysis_.stopPresolveRuleLog();
  assert(analysis_.analysePresolveRuleLog());
  analysis_.analysePresolveRuleLog(true);

  auto valuesTooLarge = [&]() {
    highsLogUser(options->log_options, HighsLogType::kWarning,
                 "Presolve leads to values that are too large\n");
    presolve_status_ = HighsPresolveStatus::kMatrixValueError;
    return HighsModelStatus::kPresolveError;
  };

  switch (result) {
    case Result::kOk:
    case Result::kStopped:
      break;
    case Result::kPrimalInfeasible:
      presolve_status_ = HighsPresolveStatus::kInfeasible;
      if (mipsolver != nullptr && hasPresolveDataStructures()) {
        std::vector<double> smallest(rowMagnitude.size(), 1.0);
        for (size_t pos = 0; pos != Avalue.size(); ++pos)
          if (Avalue[pos] != 0.0)
            smallest[Arow[pos]] =
                std::min(smallest[Arow[pos]], std::abs(Avalue[pos]));
        const std::vector<double> roundings = rowRoundings();
        for (size_t row = 0; row != roundings.size(); ++row)
          if (roundings[row] > primal_feastol * smallest[row])
            mipsolver->mipdata_->infeasibleByRounding = true;
      }
      reportReductions();
      reportProfiling();
      return HighsModelStatus::kInfeasible;
    case Result::kDualInfeasible:
      // a bound that was dropped can be what limits the objective
      if (mipsolver != nullptr && mipsolver->mipdata_->droppedBound) {
        reportReductions();
        reportProfiling();
        return valuesTooLarge();
      }
      presolve_status_ = HighsPresolveStatus::kUnboundedOrInfeasible;
      reportReductions();
      reportProfiling();
      return HighsModelStatus::kUnboundedOrInfeasible;
    case Result::kOutOfMemory:
      presolve_status_ = HighsPresolveStatus::kOutOfMemory;
      return HighsModelStatus::kMemoryLimit;
    case Result::kException:
      presolve_status_ = HighsPresolveStatus::kException;
      return HighsModelStatus::kSolveError;
    case Result::kSymmetryLost:
      aggregatorLostSymmetry_ = true;
      presolve_status_ = HighsPresolveStatus::kNotPresolved;
      reportProfiling();
      return HighsModelStatus::kNotset;
  }
  assert(result == Result::kOk || result == Result::kStopped);
  // Result::kStopped corresponds to reaching the time or reduction
  // limit, in which case any reductions performed are retained, so
  // complete presolve as if it had run to completion
  reportReductions();
  shrinkProblem(postsolve_stack);

  // Interchangeable columns are merged once, in the main MIP solve. The
  // presolve data structures are not needed any more after that
  const bool allow_merge = mipsolver != nullptr &&
                           mipsolver->mipdata_->mergeColumns &&
                           !mipsolver->mipdata_->presolvedBefore() &&
                           allow_rule_[kPresolveRuleMergeColumns] &&
                           options->presolve != kHighsOffString &&
                           result == Result::kOk && hasPresolveDataStructures();
  // the errors of the coefficients are lost with the presolve data structures
  if (mipsolver != nullptr && hasPresolveDataStructures()) {
    passOnRowErrors();
    rowMagnitude = mipsolver->mipdata_->rowMagnitude;
  } else if (mipsolver != nullptr) {
    mipsolver->mipdata_->rowSideMagnitude = rowMagnitude;
    mipsolver->mipdata_->rowCoefError.assign(model->num_row_, 0.0);
    mipsolver->mipdata_->rowRounding.assign(model->num_row_, 0.0);
  }
  if (allow_merge) {
    toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
          model->a_matrix_.start_);
    mergeColumns(postsolve_stack);
  }

  if (mipsolver != nullptr) {
    mipsolver->mipdata_->cliquetable.setMaxEntries(
        allow_merge ? model->a_matrix_.numNz() : numNonzeros());
    mipsolver->mipdata_->getDomain().addCutpool(
        mipsolver->mipdata_->getCutPool());
    mipsolver->mipdata_->getDomain().addConflictPool(
        mipsolver->mipdata_->getConflictPool());

    if (mipsolver->mipdata_->numRestarts != 0) moveCutsToPool(postsolve_stack);
    // a restart gets the errors of the sides and those of the bounds, and the
    // search both together, see below
    mipsolver->mipdata_->rowMagnitude = rowMagnitude;
    mipsolver->mipdata_->presolveMagnitude = rowMagnitude;
    mipsolver->mipdata_->rowShrinkage = rowShrinkage;
    mipsolver->mipdata_->costError = costError;
    mipsolver->mipdata_->colLowerError = colLowerError;
    mipsolver->mipdata_->colUpperError = colUpperError;
    mipsolver->mipdata_->colLowerValueError = colLowerValueError;
    mipsolver->mipdata_->colUpperValueError = colUpperValueError;
    // The rounding error of a side can be larger than the feasibility
    // tolerance. The side gets room for all of it then, or the search can cut
    // off a point that fits in the rows of the original model. The tolerance
    // can't cover a part: a proof that an LP is infeasible multiplies the miss
    // by the weight of the row. More room than about a unit in the last place
    // lets in points that don't fit in the original rows. The error of a column
    // bound is no error of the side. The bound has room for it if it is larger
    // than the tolerance. The sides of a part have the room already
    for (HighsInt row = 0; row != model->num_row_; ++row) {
      if (mipsolver->mipdata_->isPresolvedPart()) break;
      double room = 2.5e-16 * rowMagnitude[row];
      if (room <= primal_feastol) room = 0.0;
      // what the row has lost is no bound of an error but a part of the row, so
      // a smaller one counts too: a small coefficient of an integer column
      // magnifies it
      if (!rowLostTerms.empty()) room = std::max(room, rowLostTerms[row]);
      if (room == 0.0) continue;
      model->row_lower_[row] -= room;
      model->row_upper_[row] += room;
    }
  }

  // Possibly populate the model matrix from the presolve matrix data
  // structure
  if (hasPresolveDataStructures() && !allow_merge)
    toCSC(model->a_matrix_.value_, model->a_matrix_.index_,
          model->a_matrix_.start_);

  if (mipsolver != nullptr) {
    const HighsSparseMatrix& matrix = model->a_matrix_;
    for (HighsInt col = 0; col != static_cast<HighsInt>(colLowerError.size());
         ++col)
      for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el)
        passOnBoundError(matrix.index_[el], col, matrix.value_[el]);
  }

  reportProfiling();

  if (!reducedModelIsAccepted()) return valuesTooLarge();

  // the LP solver takes a finite bound or side that counts as infinite as such
  if (mipsolver != nullptr) {
    auto dropped = [&](const std::vector<double>& values) {
      return std::any_of(values.begin(), values.end(), [&](double value) {
        return std::isfinite(value) &&
               std::abs(value) >= options->infinite_bound;
      });
    };
    if (dropped(model->col_lower_) || dropped(model->col_upper_) ||
        dropped(model->row_lower_) || dropped(model->row_upper_))
      mipsolver->mipdata_->droppedBound = true;
  }

  if (model->num_col_ == 0) {
    // Reduced to empty
    if (mipsolver) {
      if (model->offset_ > mipsolver->mipdata_->upper_limit) {
        presolve_status_ = HighsPresolveStatus::kInfeasible;
        return HighsModelStatus::kInfeasible;
      }
      mipsolver->mipdata_->lower_bound = 0;
    } else {
      // An LP with no columns must have no rows, unless the reduction
      // limit has been reached. As exposed when studying 2326
      const bool num_row_ok = model->num_row_ == 0 ||
                              postsolve_stack.numReductions() >= reductionLimit;
      assert(num_row_ok);
      if (!num_row_ok) {
        presolve_status_ = HighsPresolveStatus::kNotPresolved;
        return HighsModelStatus::kNotset;
      }
    }
    presolve_status_ = HighsPresolveStatus::kReducedToEmpty;
    // Make sure that zero row activity from the columnless model is
    // consistent with the bounds
    return zeroRowActivityFeasible() ? HighsModelStatus::kOptimal
                                     : HighsModelStatus::kInfeasible;
  } else if (postsolve_stack.numReductions() > 0) {
    // Reductions performed
    presolve_status_ = HighsPresolveStatus::kReduced;
  } else {
    // No reductions performed
    presolve_status_ = HighsPresolveStatus::kNotReduced;
  }

  assert(presolve_status_ != HighsPresolveStatus::kNotSet);
  return HighsModelStatus::kNotset;
}

HPresolve::Result HPresolve::substitute(HighsInt substcol, HighsInt staycol,
                                        double offset, double scale,
                                        HighsInt row) {
  if (scale == 0.0) {
    if (row != -1) removeRow(row);
    return removeFixedCol(substcol, offset);
  }
  HPRESOLVE_CHECKED_CALL(
      updateCliqueTableSubstituteCol(substcol, staycol, offset, scale));
  markColDeleted(substcol);
  const double scaleError =
      substitutionError(substcol, staycol, offset, scale, row);
  double offsetMagnitude = 0.0;
  bool offsetRounded = false;
  double offsetLost = 0.0;
  if (row != -1) {
    // the offset is the side of the row divided by a coefficient
    const HighsInt substpos = findNonzero(row, substcol);
    assert(substpos != -1);
    offsetMagnitude = rowMagnitude[row] / std::abs(Avalue[substpos]);
    offsetRounded = rowRounded[row];
    offsetLost = rowLostTerms[row] / std::abs(Avalue[substpos]);
    removeRow(row);
  }

  // Preserve explicit integrality, i.e., upgrade implied integral
  // column if it is substituting an integral column
  if (model->integrality_[substcol] == HighsVarType::kInteger &&
      model->integrality_[staycol] == HighsVarType::kImplicitInteger) {
    model->integrality_[staycol] = HighsVarType::kInteger;
    for (const HighsSliceNonzero& nonzero : getColumnVector(staycol)) {
      ++rowsizeInteger[nonzero.index()];
      --rowsizeImplInt[nonzero.index()];
    }
  }

  // substitute the column in each row where it occurs
  for (HighsInt coliter = colhead[substcol]; coliter != -1;) {
    HighsInt colrow = Arow[coliter];
    restoreUnit(colrow);
    double colval = Avalue[coliter];
    const double error =
        errorOfScaled(getCoefficient(coliter), scale, scaleError);
    // walk to the next position before doing any modifications, because
    // the current position will be deleted in the loop below
    assert(Acol[coliter] == substcol);
    HighsInt colpos = coliter;
    coliter = Anext[coliter];
    assert(!rowDeleted[colrow]);
    passOnCoefficientError(colpos, offset);
    unlink(colpos);

    // adjust the sides
    addToRowLower(colrow, -static_cast<HighsCDouble>(colval) * offset);
    addToRowUpper(colrow, -static_cast<HighsCDouble>(colval) * offset);
    increaseRowMagnitude(colrow, colval * offsetMagnitude, offsetRounded);
    rowLostTerms[colrow] += std::abs(colval) * offsetLost;

    addToMatrix(colrow, staycol, unroundedMultiple(scale, colval, error),
                error);
    // printf("after substitution: ");
    // debugPrintRow(colrow);

    // check if this is an equation row and it now has a different size
    reinsertEquation(colrow);
  }

  // substitute column in the objective function
  if (model->col_cost_[substcol] != 0.0) {
    model->offset_ += model->col_cost_[substcol] * offset;
    assert(std::isfinite(model->offset_));

    const double cost = model->col_cost_[substcol];
    const double error =
        errorOfScaled({cost, costError[substcol]}, scale, scaleError);
    addToCost(staycol, unroundedMultiple(scale, cost, error), error);
    model->col_cost_[substcol] = 0.0;
  }

  return Result::kOk;
}

HPresolve::Result HPresolve::fixColToLower(HighsPostsolveStack& postsolve_stack,
                                           HighsInt col) {
  double fixval = model->col_lower_[col];
  if (fixval == -kHighsInf) return Result::kDualInfeasible;

  // printf("fixing column %" HIGHSINT_FORMAT " to %.15g\n", col, fixval);

  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleFixedCol);
  postsolve_stack.fixedColAtLower(col, fixval, model->col_cost_[col],
                                  getColumnVector(col));
  Result result = removeFixedCol(col, fixval, errorAtLower(col));
  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleFixedCol);
  return result;
}

HPresolve::Result HPresolve::fixColToUpper(HighsPostsolveStack& postsolve_stack,
                                           HighsInt col) {
  double fixval = model->col_upper_[col];
  if (fixval == kHighsInf) return Result::kDualInfeasible;

  // printf("fixing column %" HIGHSINT_FORMAT " to %.15g\n", col, fixval);

  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleFixedCol);
  postsolve_stack.fixedColAtUpper(col, fixval, model->col_cost_[col],
                                  getColumnVector(col));
  Result result = removeFixedCol(col, fixval, errorAtUpper(col));
  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleFixedCol);
  return result;
}

HPresolve::Result HPresolve::fixColToZero(HighsPostsolveStack& postsolve_stack,
                                          HighsInt col) {
  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleFixedCol);
  postsolve_stack.fixedColAtZero(col, model->col_cost_[col],
                                 getColumnVector(col));
  Result result = removeFixedCol(col, 0.0);
  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleFixedCol);
  return result;
}

void HPresolve::unlinkRow(HighsInt row) {
  assert(row >= 0);
  assert(static_cast<size_t>(row) < rowroot.size());
  storeRow(row);
  for (HighsInt rowiter : rowpositions) {
    assert(Arow[rowiter] == row);
    unlink(rowiter);
  }
}

void HPresolve::removeRow(HighsInt row) {
  assert(row >= 0);
  assert(static_cast<size_t>(row) < rowroot.size());
  // first mark the row as logically deleted, so that it is not register as
  // singleton row upon removing its nonzeros
  markRowDeleted(row);
  unlinkRow(row);
}

HPresolve::Result HPresolve::removeFixedCol(HighsInt col) {
  const bool logging_on = analysis_.logging_on_;
  if (logging_on) analysis_.startPresolveRuleLog(kPresolveRuleFixedCol);
  // the bounds meet, but singletonRow has not set the new one
  const Result result =
      removeFixedCol(col, model->col_lower_[col], largerBoundError(col));
  analysis_.logging_on_ = logging_on;
  if (logging_on) analysis_.stopPresolveRuleLog(kPresolveRuleFixedCol);
  return result;
}

HPresolve::Result HPresolve::removeFixedCol(HighsInt col, double fixval,
                                            double error) {
  passOnError(col, error);
  HPRESOLVE_CHECKED_CALL(updateCliqueTableFixedCol(col, fixval));
  // mark the column as deleted first so that it is not registered as singleton
  // column upon removing its non-zeros
  markColDeleted(col);

  for (HighsInt coliter = colhead[col]; coliter != -1;) {
    HighsInt colrow = Arow[coliter];
    double colval = Avalue[coliter];
    assert(Acol[coliter] == col);

    HighsInt colpos = coliter;
    coliter = Anext[coliter];

    addToRowLower(colrow, -static_cast<HighsCDouble>(colval) * fixval);
    addToRowUpper(colrow, -static_cast<HighsCDouble>(colval) * fixval);
    passOnCoefficientError(colpos, fixval);

    unlink(colpos);

    reinsertEquation(colrow);
  }
  model->offset_ += model->col_cost_[col] * fixval;
  assert(std::isfinite(model->offset_));
  model->col_cost_[col] = 0;
  return Result::kOk;
}

HPresolve::Result HPresolve::removeRowSingletons(
    HighsPostsolveStack& postsolve_stack) {
  for (size_t i = 0; i < singletonRows.size(); ++i) {
    HighsInt row = singletonRows[i];
    if (rowDeleted[row] || rowsize[row] > 1) continue;
    // row presolve will delegate to rowSingleton() if the row size is 1
    // if the singleton row has become empty it will also remove the row
    HPRESOLVE_CHECKED_CALL(rowPresolve(postsolve_stack, row));
  }

  singletonRows.clear();

  return Result::kOk;
}

HPresolve::Result HPresolve::presolveColSingletons(
    HighsPostsolveStack& postsolve_stack) {
  for (size_t i = 0; i < singletonColumns.size(); ++i) {
    HighsInt col = singletonColumns[i];
    if (colDeleted[col]) continue;
    HPRESOLVE_CHECKED_CALL(colPresolve(postsolve_stack, col));
  }
  singletonColumns.erase(
      std::remove_if(
          singletonColumns.begin(), singletonColumns.end(),
          [&](HighsInt col) { return colDeleted[col] || colsize[col] > 1; }),
      singletonColumns.end());

  return Result::kOk;
}

HPresolve::Result HPresolve::presolveChangedRows(
    HighsPostsolveStack& postsolve_stack) {
  std::vector<HighsInt> changedRows;
  changedRows.reserve(model->num_row_ - numDeletedRows);
  changedRows.swap(changedRowIndices);
  for (HighsInt row : changedRows) {
    if (rowDeleted[row]) continue;
    HPRESOLVE_CHECKED_CALL(rowPresolve(postsolve_stack, row));
    changedRowFlag[row] = rowDeleted[row];
  }

  return Result::kOk;
}

HPresolve::Result HPresolve::presolveChangedCols(
    HighsPostsolveStack& postsolve_stack) {
  std::vector<HighsInt> changedCols;
  changedCols.reserve(model->num_col_ - numDeletedCols);
  changedCols.swap(changedColIndices);
  for (HighsInt col : changedCols) {
    if (colDeleted[col]) continue;
    HPRESOLVE_CHECKED_CALL(colPresolve(postsolve_stack, col));
    changedColFlag[col] = colDeleted[col];
  }

  return Result::kOk;
}

HPresolve::Result HPresolve::removeDoubletonEquations(
    HighsPostsolveStack& postsolve_stack) {
  auto eq = equations.begin();
  while (eq != equations.end()) {
    HighsInt eqrow = eq->second;
    assert(!rowDeleted[eqrow]);
    assert(eq->first == rowsize[eqrow]);
    assert(isEquation(eqrow) || std::isnan(model->row_lower_[eqrow]));
    if (rowsize[eqrow] > 2) return Result::kOk;
    // rowPresolve may erase or re-key the entry of eqrow (e.g. removeFixedCol
    // calls reinsertEquation), so continue from a copy of its key
    const auto key = *eq;
    HPRESOLVE_CHECKED_CALL(rowPresolve(postsolve_stack, eqrow));
    eq = rowDeleted[eqrow] ? equations.begin() : equations.upper_bound(key);
  }

  return Result::kOk;
}

HPresolve::Result HPresolve::updateCliqueTableFixedCol(const HighsInt col,
                                                       const double val) {
  if (!presolveCliqueTable.isActive() ||
      model->integrality_[col] == HighsVarType::kContinuous ||
      (val != 0.0 && val != 1.0)) {
    return Result::kOk;
  }
  std::vector<HighsCliqueTable::CliqueVar> impliedFixings;
  if (!presolveCliqueTable.fixCol(col, static_cast<bool>(val),
                                  impliedFixings)) {
    return Result::kPrimalInfeasible;
  }

  for (const HighsCliqueTable::CliqueVar& fixing : impliedFixings) {
    if (colDeleted[fixing.col]) continue;
    if (fixing.val < model->col_lower_[fixing.col] - primal_feastol ||
        fixing.val > model->col_upper_[fixing.col] + primal_feastol) {
      return Result::kPrimalInfeasible;
    }
    HPRESOLVE_CHECKED_CALL(changeColBounds(fixing.col, fixing.val, fixing.val));
  }
  return Result::kOk;
}

HPresolve::Result HPresolve::updateCliqueTableSubstituteCol(
    const HighsInt substCol, const HighsInt stayCol, const double offset,
    const double scale) {
  if (!presolveCliqueTable.isActive()) {
    return Result::kOk;
  }
  bool isBinary =
      model->integrality_[substCol] != HighsVarType::kContinuous &&
      model->integrality_[stayCol] != HighsVarType::kContinuous &&
      model->col_lower_[substCol] == 0.0 && model->col_lower_[stayCol] == 0.0 &&
      model->col_upper_[substCol] == 1.0 && model->col_upper_[stayCol] == 1.0 &&
      ((offset == 0.0 && scale == 1.0) || (offset == 1.0 && scale == -1.0));

  if (!isBinary) return Result::kOk;

  HighsCliqueTable::CliqueVar replacement(
      stayCol, scale == 1.0 ? HighsInt{1} : HighsInt{0});
  std::vector<HighsCliqueTable::CliqueVar> impliedFixings;
  if (!presolveCliqueTable.substituteCol(substCol, replacement, impliedFixings))
    return Result::kPrimalInfeasible;

  for (HighsCliqueTable::CliqueVar& v : impliedFixings) {
    HighsInt col = static_cast<HighsInt>(v.col);
    double val = static_cast<double>(v.val);
    if (colDeleted[col]) continue;
    if (val < model->col_lower_[col] - primal_feastol ||
        val > model->col_upper_[col] + primal_feastol) {
      return Result::kPrimalInfeasible;
    }
    HPRESOLVE_CHECKED_CALL(changeColBounds(col, val, val));
  }
  return Result::kOk;
}

bool HPresolve::zeroRowActivityFeasible() const {
  // Check that zero row activity is feasible - called when reduced model
  // has no columns to assess whether the HighsModelStatus returned is
  // kOptimal or kInfeasible (as was required for 2326)
  for (HighsInt iRow = 0; iRow < model->num_row_; iRow++)
    if (model->row_lower_[iRow] > primal_feastol ||
        model->row_upper_[iRow] < -primal_feastol)
      return false;
  return true;
}

HighsInt HPresolve::debugGetCheckCol() const {
  const std::string check_col_name = "";  // c37";
  HighsInt check_col = -1;
  if (check_col_name == "") return check_col;
  if (model->col_names_.size()) {
    if (model->col_hash_.size() != static_cast<size_t>(model->num_col_))
      model->col_hash_.form(model->col_names_);
    auto search = model->col_hash_.name2index.find(check_col_name);
    if (search != model->col_hash_.name2index.end()) {
      check_col = search->second;
      assert(model->col_names_[check_col] == check_col_name);
    }
  }
  return check_col;
}

HighsInt HPresolve::debugGetCheckRow() const {
  const std::string check_row_name = "";  //"row_ekk_119";
  HighsInt check_row = -1;
  if (check_row_name == "") return check_row;
  if (model->row_names_.size()) {
    if (model->row_hash_.size() != static_cast<size_t>(model->num_row_))
      model->row_hash_.form(model->row_names_);
    auto search = model->row_hash_.name2index.find(check_row_name);
    if (search != model->row_hash_.name2index.end()) {
      check_row = search->second;
      assert(model->row_names_[check_row] == check_row_name);
    }
  }
  return check_row;
}

}  // namespace presolve
