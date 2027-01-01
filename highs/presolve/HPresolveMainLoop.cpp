/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file presolve/HPresolveMainLoop.cpp
 * @brief HPresolve::presolve(), and the order in which the rules run
 */
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "io/HighsIO.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsMipSolverData.h"
#include "presolve/HPresolve.h"
#include "presolve/HPresolveInitialSweep.h"
#include "presolve/HPresolveUtils.h"
#include "presolve/HighsPostsolveStack.h"
#include "presolve/PresolveTimer.h"

namespace presolve {

// The rules that take long, one after the other. Each has the fast loop before
// it. One that makes the model much smaller starts the list again
class HPresolve::MainLoop {
 public:
  MainLoop(HPresolve& presolve, HighsPostsolveStack& postsolve_stack);

  Result run();

  // These report the size of the model, unless the log is off
  void report() const;
  void report(HighsInt num_row, HighsInt num_col, HighsInt num_nz) const;

 private:
  HPresolve& presolve;
  HighsPostsolveStack& postsolve_stack;
  HighsMipSolver* const mipsolver;
  const HighsOptions* const options;
  HPresolveAnalysis& analysis_;  // which the macros for timed calls use
  const bool silent;

  // What a rule wants, apart from its result
  enum class Next { kRule, kFirstRule, kEnd };
  Next next = Next::kRule;

  // sparsify adds an equation to other rows, and that has no basis postsolve,
  // so it can only be used when basis postsolve is not required - when the
  // problem is a MIP, IPM is run without crossover, or when PDLP is used.
  // However, if the LP is reduced to empty, the basis must not be formed in the
  // case of IPM without crossover or PDLP
  bool try_sparsify;
  bool try_fourier_motzkin;
  bool try_enumeration;
  bool try_probing;
  bool try_dependent_equations;
  HighsInt num_parallel_calls = 0;
  HighsInt num_cliques_before_probing = -1;
  bool dominated_after_probing = false;

  double current_time;
  double last_report_time;
  HighsInt last_report_size;

  bool isOn(HighsInt rule) const { return presolve.allow_rule_[rule]; }
  // To be called after a rule. Starts the list again if more than 0.05% of the
  // rows or of the columns are gone since storeCurrentProblemSize()
  bool startAgain();
  void reportNowAndThen();
  Result fastLoop();
  void shrinkIfHalfIsGone();

  Result runFastLoop();
  Result removeByCliques();
  Result eliminateByFourierMotzkin();
  Result aggregate();
  Result sparsify();
  Result mergeParallel();
  Result strengthenRows();
  Result fixDominatedColumns();
  Result enumerateAndProbe();
  Result removeDependent();
  Result fixDominatedColumnsAgain();
};

HPresolve::MainLoop::MainLoop(HPresolve& presolve,
                              HighsPostsolveStack& postsolve_stack)
    : presolve(presolve),
      postsolve_stack(postsolve_stack),
      mipsolver(presolve.mipsolver),
      options(presolve.options),
      analysis_(presolve.analysis_),
      silent(presolve.silentLog()),
      try_sparsify(!presolve.may_require_basis_postsolve_),
      try_fourier_motzkin(mipsolver != nullptr),
      try_enumeration(mipsolver != nullptr),
      try_probing(mipsolver != nullptr),
      try_dependent_equations(mipsolver == nullptr),
      current_time(presolve.timer->read()),
      last_report_time(current_time),
      last_report_size(presolve.model->num_col_ + presolve.model->num_row_) {}

HPresolve::Result HPresolve::MainLoop::run() {
  using Rule = Result (MainLoop::*)();
  static constexpr Rule kRules[] = {
      &MainLoop::runFastLoop,
      &MainLoop::removeByCliques,            // MIP
      &MainLoop::eliminateByFourierMotzkin,  // MIP, once
      &MainLoop::aggregate,
      &MainLoop::sparsify,                  // once, and again after probing
      &MainLoop::mergeParallel,             // rows and columns, up to 5 times
      &MainLoop::strengthenRows,            // MIP
      &MainLoop::fixDominatedColumns,       // MIP, once
      &MainLoop::enumerateAndProbe,         // MIP, as long as each pays
      &MainLoop::removeDependent,           // LP, once
      &MainLoop::fixDominatedColumnsAgain,  // MIP, once, with new cliques
  };
  do {
    next = Next::kRule;
    for (const Rule rule : kRules) {
      HPRESOLVE_CHECKED_CALL((this->*rule)());
      if (next != Next::kRule) break;
    }
  } while (next == Next::kFirstRule);
  return Result::kOk;
}

bool HPresolve::MainLoop::startAgain() {
  if (!(presolve.problemSizeReduction() > 0.05)) return false;
  next = Next::kFirstRule;
  return true;
}

void HPresolve::MainLoop::report() const {
  report(presolve.model->num_row_ - presolve.numDeletedRows,
         presolve.model->num_col_ - presolve.numDeletedCols,
         static_cast<HighsInt>(presolve.Avalue.size() -
                               presolve.freeslots.size()));
}

void HPresolve::MainLoop::report(const HighsInt num_row, const HighsInt num_col,
                                 const HighsInt num_nz) const {
  if (silent) return;
  std::string time_str = highsTimeSecondToString(current_time);
  if (options->timeless_log) time_str = "";
  highsLogUser(options->log_options, HighsLogType::kInfo,
               "%" HIGHSINT_FORMAT " rows, %" HIGHSINT_FORMAT
               " cols, %" HIGHSINT_FORMAT " nonzeros %s\n",
               num_row, num_col, num_nz, time_str.c_str());
}

void HPresolve::MainLoop::reportNowAndThen() {
  constexpr double kReportFrequency = 10;
  const HighsLp& model = *presolve.model;
  assert(model.num_col_ >= presolve.numDeletedCols);
  assert(model.num_row_ >= presolve.numDeletedRows);
  if (!options->output_flag) return;
  const HighsInt current_size = model.num_col_ - presolve.numDeletedCols +
                                model.num_row_ - presolve.numDeletedRows;
  current_time = presolve.timer->read();
  if (current_size < 0.85 * last_report_size ||
      current_time > last_report_time + kReportFrequency) {
    last_report_size = current_size;
    last_report_time = current_time;
    report();
  }
}

HPresolve::Result HPresolve::MainLoop::fastLoop() {
  HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockFastLoop,
                               presolve.fastPresolveLoop(postsolve_stack));
  return Result::kOk;
}

void HPresolve::MainLoop::shrinkIfHalfIsGone() {
  HighsLp& model = *presolve.model;
  if (!presolve.shrinkProblemEnabled ||
      (presolve.numDeletedCols < model.num_col_ / 2 &&
       presolve.numDeletedRows < model.num_row_ / 2))
    return;
  analysis_.presolveTimerStart(kPresolveClockShrinkProblem);
  presolve.shrinkProblem(postsolve_stack);
  analysis_.presolveTimerStop(kPresolveClockShrinkProblem);

  HighsSparseMatrix& matrix = model.a_matrix_;
  presolve.toCSC(matrix.value_, matrix.index_, matrix.start_);
  presolve.okFromCSC(matrix.value_, matrix.index_, matrix.start_);
}

// The fast loop is
//    - empty, forcing and dominated rows and row singletons immediately after
//      each forcing row
//    - doubleton equations and row singletons immediately after each successful
//      substitution
//    - col singletons (can this introduce row singletons? If yes then
//      immediately remove)
//    - empty, dominated and weakly dominated columns
//    - row singletons
//    - if( !has enough changes ) stop
HPresolve::Result HPresolve::MainLoop::runFastLoop() {
  reportNowAndThen();
  HPRESOLVE_CHECKED_CALL(fastLoop());
  presolve.storeCurrentProblemSize();
  return Result::kOk;
}

// when presolving after a restart the clique table and implication structure
// may contain substitutions which we apply directly before running the
// aggregator as they might lose validity otherwise
HPresolve::Result HPresolve::MainLoop::removeByCliques() {
  if (mipsolver == nullptr) return Result::kOk;
  HighsInt numDelCol = 0;
  return presolve.applyConflictGraphSubstitutions(postsolve_stack, numDelCol);
}

HPresolve::Result HPresolve::MainLoop::eliminateByFourierMotzkin() {
  if (try_fourier_motzkin && isOn(kPresolveRuleFourierMotzkin)) {
    HighsInt numColsEliminated = 0;
    HPRESOLVE_CHECKED_CALL(
        presolve.fourierMotzkin(postsolve_stack, numColsEliminated));
    try_fourier_motzkin = false;
  }
  if (presolve.reducedToEmpty()) next = Next::kEnd;
  return Result::kOk;
}

HPresolve::Result HPresolve::MainLoop::aggregate() {
  if (isOn(kPresolveRuleAggregator)) {
    HPRESOLVE_TIMED_CHECKED_CALL(
        kPresolveClockAggregator,
        presolve.aggregatorCheckingSymmetry(postsolve_stack));
  }
  startAgain();
  return Result::kOk;
}

HPresolve::Result HPresolve::MainLoop::sparsify() {
  if (!try_sparsify || !isOn(kPresolveRuleSparsify)) return Result::kOk;
  HighsInt numNz = presolve.numNonzeros();
  HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockSparsify,
                               presolve.sparsify(postsolve_stack));
  double nzReduction =
      100.0 * (1.0 - (presolve.numNonzeros() / static_cast<double>(numNz)));

  if (nzReduction > 0) {
    highsLogDev(options->log_options, HighsLogType::kInfo,
                "Sparsify removed %.1f%% of nonzeros\n", nzReduction);
    HPRESOLVE_CHECKED_CALL(fastLoop());
  }
  try_sparsify = false;
  return Result::kOk;
}

HPresolve::Result HPresolve::MainLoop::mergeParallel() {
  if (!isOn(kPresolveRuleParallelRowsAndCols) || num_parallel_calls >= 5)
    return Result::kOk;
  shrinkIfHalfIsGone();
  presolve.storeCurrentProblemSize();
  HPRESOLVE_TIMED_CHECKED_CALL(
      kPresolveClockParallelRowsAndCols,
      presolve.detectParallelRowsAndCols(postsolve_stack));
  ++num_parallel_calls;
  startAgain();
  return Result::kOk;
}

HPresolve::Result HPresolve::MainLoop::strengthenRows() {
  HPRESOLVE_CHECKED_CALL(fastLoop());
  if (mipsolver != nullptr) {
    HighsInt num_strengthened = -1;
    HPRESOLVE_CHECKED_CALL(
        presolve.strengthenInequalities(postsolve_stack, num_strengthened));
    assert(num_strengthened >= 0);
    if (num_strengthened > 0)
      highsLogDev(options->log_options, HighsLogType::kInfo,
                  "Strengthened %" HIGHSINT_FORMAT " coefficients\n",
                  num_strengthened);
  }
  return fastLoop();
}

HPresolve::Result HPresolve::MainLoop::fixDominatedColumns() {
  if (mipsolver == nullptr || num_cliques_before_probing != -1)
    return Result::kOk;
  num_cliques_before_probing = mipsolver->mipdata_->cliquetable.numCliques();
  presolve.storeCurrentProblemSize();
  HPRESOLVE_CHECKED_CALL(presolve.dominatedColumns(postsolve_stack));
  if (presolve.problemSizeReduction() > 0.0)
    HPRESOLVE_CHECKED_CALL(presolve.fastPresolveLoop(postsolve_stack));
  startAgain();
  return Result::kOk;
}

HPresolve::Result HPresolve::MainLoop::enumerateAndProbe() {
  bool enumerates = try_enumeration && isOn(kPresolveRuleEnumeration);
  const bool probes = try_probing && isOn(kPresolveRuleProbing);
  if (!enumerates && !probes) return Result::kOk;
  if (probes) HPRESOLVE_CHECKED_CALL(presolve.detectImpliedIntegers());
  presolve.storeCurrentProblemSize();
  HPRESOLVE_CHECKED_CALL(
      presolve.enumerateAndProbe(postsolve_stack, enumerates, probes));
  try_enumeration = enumerates;
  if (!probes) {
    startAgain();
    return Result::kOk;
  }
  try_probing =
      presolve.probingContingent > presolve.numProbed &&
      (presolve.problemSizeReduction() > 1.0 || presolve.probingEarlyAbort);
  try_sparsify = true;
  if (startAgain()) return Result::kOk;
  if (try_probing) {
    next = Next::kFirstRule;
    return Result::kOk;
  }
  return presolve.fastPresolveLoop(postsolve_stack);
}

HPresolve::Result HPresolve::MainLoop::removeDependent() {
  if (!try_dependent_equations) return Result::kOk;
  shrinkIfHalfIsGone();
  presolve.storeCurrentProblemSize();
  if (isOn(kPresolveRuleDependentEquations)) {
    HPRESOLVE_TIMED_CHECKED_CALL(
        kPresolveClockDependentEquations,
        presolve.removeDependentEquations(postsolve_stack));
    try_dependent_equations = false;
  }
  if (isOn(kPresolveRuleDependentFreeCols)) {
    HPRESOLVE_TIMED_CHECKED_CALL(
        kPresolveClockDependentFreeCol,
        presolve.removeDependentFreeCols(postsolve_stack));
  }
  startAgain();
  return Result::kOk;
}

// Dominated columns once more, if probing has found new cliques
HPresolve::Result HPresolve::MainLoop::fixDominatedColumnsAgain() {
  next = Next::kEnd;
  if (mipsolver == nullptr || dominated_after_probing ||
      mipsolver->mipdata_->cliquetable.numCliques() <=
          num_cliques_before_probing)
    return Result::kOk;
  dominated_after_probing = true;
  presolve.storeCurrentProblemSize();
  HPRESOLVE_CHECKED_CALL(presolve.dominatedColumns(postsolve_stack));
  if (presolve.problemSizeReduction() > 0.0)
    HPRESOLVE_CHECKED_CALL(presolve.fastPresolveLoop(postsolve_stack));
  startAgain();
  return Result::kOk;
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
void HPresolve::dropSmallTerms() {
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
                 int(num_bounded + num_unbounded), options->small_matrix_value,
                 int(num_unbounded));
}

HPresolve::Result HPresolve::sweepLp(HighsPostsolveStack& postsolve_stack) {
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
  if (sweep.roundedColBound()) hasUnknownError = true;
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
  return checkLimits(postsolve_stack);
}

HPresolve::Result HPresolve::presolve(HighsPostsolveStack& postsolve_stack) {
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

  MainLoop main_loop(*this, postsolve_stack);
  if (options->presolve != kHighsOffString && !silentLog()) {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "Presolving model\n");
    // The data structures of the rules aren't set up yet
    main_loop.report(model->num_row_, model->num_col_, model->numNz());
  }

  // Perform integer rounding of bounds on integer variables and check
  // for trivial bound violations - which yield
  // Result::kPrimalInfeasible
  HPRESOLVE_CHECKED_CALL(checkOriginalModelBounds());

  if (options->presolve != kHighsOffString && mipsolver == nullptr &&
      !options->presolve_rule_test &&
      this->allow_rule_[kPresolveRuleInitialSweep])
    HPRESOLVE_CHECKED_CALL(sweepLp(postsolve_stack));

  if (!okSetupPresolveDataStructures()) {
    highsLogUser(options->log_options, HighsLogType::kError,
                 "Insufficient memory for presolve data structures\n");
    // Memory allocation error
    return Result::kOutOfMemory;
  }

  if (mipsolver != nullptr) dropSmallTerms();

  // initialize substitution opportunities
  analysis_.presolveTimerStart(kPresolveClockSetupSubstitutionOpportunities);
  setupSubstitutionOpportunities();
  analysis_.presolveTimerStop(kPresolveClockSetupSubstitutionOpportunities);

  // another presolve would add rounding errors that the search of the model as
  // a whole does not have
  if (mipsolver != nullptr && mipsolver->mipdata_->isPresolvedPart())
    return Result::kOk;

  if (options->presolve == kHighsOffString) {
    highsLogUser(options->log_options, HighsLogType::kInfo,
                 "\nPresolve is switched off\n");
    // the solve before had this from its presolve
    if (mipsolver != nullptr && mipsolver->solves_again_ &&
        !mipsolver->mipdata_->presolvedBefore())
      HPRESOLVE_CHECKED_CALL(mergeEqualIntegerColumns(postsolve_stack));
    return presolveReturn();
  }

  // Possibly just perform a bespoke presolve rule test
  if (options->presolve_rule_test) {
    HPRESOLVE_CHECKED_CALL(presolveRuleTest(postsolve_stack));
    return presolveReturn();
  }

  HPRESOLVE_TIMED_CHECKED_CALL(kPresolveClockInitial,
                               initialRowAndColPresolve(postsolve_stack));
  HPRESOLVE_CHECKED_CALL(main_loop.run());
  if (!reducedToEmpty()) main_loop.report();
  return presolveReturn();
}

}  // namespace presolve
