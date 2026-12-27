/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsMipSolver.h"

#include <numeric>

#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsCutLog.h"
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsIndependentParts.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsRootNode.h"
#include "mip/HighsSmallTree.h"
#include "mip/HighsTreeSearch.h"
#include "mip/MipTimer.h"
#include "presolve/HPresolve.h"
#include "presolve/HighsPostsolveStack.h"
#include "presolve/PresolveComponent.h"
#include "util/HighsCDouble.h"
#include "util/HighsLinearSumBounds.h"

using std::fabs;

HighsMipSolver::HighsMipSolver(HighsCallback& callback,
                               const HighsOptions& options, const HighsLp& lp,
                               const HighsSolution& solution, bool submip,
                               HighsInt submip_level)
    : callback_(&callback),
      options_mip_(&options),
      model_(&lp),
      orig_model_(&lp),
      solution_objective_(kHighsInf),
      global_lower_bound_(-kHighsInf),
      submip(submip),
      submip_level(submip_level),
      rootbasis(nullptr),
      pscostinit(nullptr),
      clqtableinit(nullptr),
      implicinit(nullptr),
      search_policy(nullptr) {
  timer_.setPrintfFlag(options_mip_->output_flag, options_mip_->log_to_console);
  assert(!submip || submip_level > 0);
  max_submip_level = 0;
  // Initialise empty terminator
  initialiseTerminator();
  assert(termination_status_ == HighsModelStatus::kNotset);
  if (solution.value_valid) {
#ifndef NDEBUG
    // MIP solver doesn't check row residuals, but they should be OK
    // so validate using assert
    bool valid, integral, feasible;
    assessLpPrimalSolution("For debugging: ", options, lp, solution, valid,
                           integral, feasible);
    assert(valid);
#endif
    // Original comment: "Initial solution can be infeasible, but need
    // to set values for violation and objective"
    //
    // The initial solution shouldn't be infeasible in the original
    // space, since it's tested externally, but logging of
    // infeasibility has been added to
    // HighsMipSolverData::checkAddSolution()
    MipViolation violation;
    HighsCDouble quad_solution_objective_;
    solutionFeasible(orig_model_, solution.col_value, &solution.row_value,
                     violation, quad_solution_objective_);
    violation.copy(bound_violation_, row_violation_, integrality_violation_);
    solution_objective_ = double(quad_solution_objective_);
    solution_ = solution.col_value;
  }
}

HighsMipSolver::~HighsMipSolver() = default;

void HighsMipSolver::run(const bool again) {
  // The MIP can also be solved again for another reason, and then takes nothing
  // from the early search: that finds other solutions in each run
  const bool early_denies =
      again && !starts_over_ && earlySolutionDeniesResult();
  const bool was_optimal =
      modelstatus_ == HighsModelStatus::kOptimal && !early_denies;
  modelstatus_ = HighsModelStatus::kNotset;
  max_submip_level = std::max(submip_level, max_submip_level);
  // Start the timer local to HighsMipSolver - independent of the
  // timer passed from Highs as a pointer that's used in
  // HighsProfiling
  this->timer_.start();
  improving_solution_file_ = nullptr;
  if (!submip && options_mip_->mip_improving_solution_file != "")
    improving_solution_file_ = fopen(
        options_mip_->mip_improving_solution_file.c_str(), again ? "a" : "w");
  if (!submip && !again && !options_mip_->mip_cut_log_file.empty()) {
    cut_log_ = std::make_shared<HighsCutLog>(options_mip_->mip_cut_log_file);
    if (!cut_log_->isOpen()) {
      highsLogUser(options_mip_->log_options, HighsLogType::kError,
                   "Cannot open the file %s for the cuts\n",
                   options_mip_->mip_cut_log_file.c_str());
      cut_log_.reset();
    }
  }

  std::unique_ptr<HighsMipSolverData> last_run;
  double proven_bound = -kHighsInf;
  if (starts_over_) {
    proven_bound = std::min(mipdata_->lower_bound + model_->offset_,
                            mipdata_->unproven_bound);
    last_run = std::move(mipdata_);
    model_ = orig_model_;
    rootbasis = nullptr;
    pscostinit = nullptr;
    starts_over_ = false;
  } else if (again) {
    if (!solves_again_ && haveFeasibleSolution()) mipdata_->giveBackTolerance();
    last_run = std::move(mipdata_);
    model_ = orig_model_;
    if (!haveFeasibleSolution()) {
      solution_.clear();
      solution_objective_ = kHighsInf;
    }
    if (early_denies && isBetter(early_solution_)) {
      useSolution(early_solution_);
      reported_objective_ = solution_objective_;
    }
    if (haveFeasibleSolution()) {
      start_solution_.x = solution_;
      start_solution_.objective = solution_objective_;
      start_solution_.bound_violation = bound_violation_;
      start_solution_.integrality_violation = integrality_violation_;
      start_solution_.row_violation = row_violation_;
      start_was_optimal_ = was_optimal;
    }
    // The solve with the small matrix values that the first left out takes no
    // solution over. A cutoff that uses the tolerances could spoil its proof
    if (!solves_again_) {
      solution_.clear();
      solution_objective_ = kHighsInf;
    }
    // A restart that solves the model leaves pointers to its own data
    rootbasis = nullptr;
    pscostinit = nullptr;
  }
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  assert(profiling_);
  // The solve time clock shouldn't be running on entry
  assert(!profiling_->running(kSolveTime));
  profiling_->start(kPresolveTime);
  profiling_->start(kMipClockInit);
  mipdata_->init();
  if (last_run) mipdata_->continueCounts(*last_run);
  last_run.reset();
#ifdef HIGHS_DEBUGSOL
  mipdata_->debugSolution.activate();
  const bool debugSolActive =
      mipdata_->debugSolution.debugSolActive.exchange(false);
#endif
  profiling_->stop(kMipClockInit);
  profiling_->start(kMipClockRunPresolve);
  mipdata_->mergeColumns = !submip && options_mip_->mip_merge_columns;
  if (options_mip_->mip_heuristic_run_early_search && !submip && !again &&
      solution_objective_ == kHighsInf &&
      options_mip_->presolve != kHighsOffString && getMaxNumWorkers() > 1 &&
      orig_model_->a_matrix_.numNz() >= HighsEarlySearch::kMinNonzeros &&
      orig_model_->a_matrix_.numNz() <= HighsEarlySearch::kMaxNonzeros)
    early_search_.reset(new HighsEarlySearch(*this));
  presolveKeepingSymmetry(options_mip_->presolve_reduction_limit);
  profiling_->stop(kMipClockRunPresolve);
  profiling_->stop(kPresolveTime);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed presolve\n", timer_.read());
  if (modelstatus_ == HighsModelStatus::kNotset) {
    // Time limit has been reached (in presolve). Presolve has no status for it,
    // and setting up the search takes long for a large model
    if (timer_.read() >= options_mip_->time_limit) {
      modelstatus_ = HighsModelStatus::kTimeLimit;
    } else if (mipdata_->presolve_status == HighsPresolveStatus::kOutOfMemory ||
               mipdata_->presolve_status == HighsPresolveStatus::kException ||
               mipdata_->presolve_status ==
                   HighsPresolveStatus::kMatrixValueError) {
      // Handle failures in presolve
      if (mipdata_->presolve_status == HighsPresolveStatus::kOutOfMemory) {
        modelstatus_ = HighsModelStatus::kMemoryLimit;
      } else {
        modelstatus_ = HighsModelStatus::kPresolveError;
      }
    }
    // What was proven before the search started over still holds
    if (modelstatus_ != HighsModelStatus::kNotset)
      mipdata_->lower_bound = proven_bound - model_->offset_;
  }
  if (modelstatus_ != HighsModelStatus::kNotset) {
    HighsModelStatus presolveStatus = modelstatus_;
    if (presolveStatus == HighsModelStatus::kInfeasible &&
        solution_objective_ != kHighsInf &&
        bound_violation_ <= options_mip_->mip_feasibility_tolerance &&
        integrality_violation_ <= options_mip_->mip_feasibility_tolerance &&
        row_violation_ <= options_mip_->mip_feasibility_tolerance) {
      // Fix for cases such as #3118(a) when the MIP is found
      // infeasible in presolve, but a start solution is feasible
      // within the tolerances
      presolveStatus = HighsModelStatus::kOptimal;
    }
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "Presolve: %s\n",
                 utilModelStatusToString(presolveStatus).c_str());
    if (modelstatus_ == HighsModelStatus::kOptimal) {
      // Model has been reduced to empty in presolve, so optimality
      // has been deduced
      mipdata_->lower_bound = 0;
      mipdata_->upper_bound = 0;
      double solution_objective = mipdata_->transformNewIntegerFeasibleSolution(
          std::vector<double>(), 0);
      if (solution_objective == kHighsInf) {
        // Solution is not feasible (due to an error in presolve) so
        // don't return a model status of HighsModelStatus::kOptimal!
        modelstatus_ = HighsModelStatus::kSolveError;
      } else {
        // Set solution_objective = -kHighsInf, which ensures that the
        // incumbent is viewed as an improving solution in
        // saveReportMipSolution
        solution_objective = -kHighsInf;
      }
      // Pass solution_objective as new_upper_limit
      mipdata_->saveReportMipSolution(solution_objective);
    }
    cleanupSolve();
    return;
  }

  profiling_->start(kSolveTime);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - starting  setup\n", timer_.read());
  profiling_->start(kMipClockRunSetup);
#ifdef HIGHS_DEBUGSOL
  mipdata_->debugSolution.debugSolActive = debugSolActive;
#endif
  mipdata_->runSetup();
  mipdata_->lower_bound =
      std::max(mipdata_->lower_bound, proven_bound - model_->offset_);
  profiling_->stop(kMipClockRunSetup);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed setup\n", timer_.read());
  if (mipdata_->getDomain().infeasible()) {
    cleanupSolve();
    return;
  }
  if (!submip && !again && !solves_again_ &&
      modelstatus_ == HighsModelStatus::kNotset && solveSmallTree()) {
    cleanupSolve();
    return;
  }
  // Initialise master worker.
  mipdata_->workers.emplace_back(
      *this, &mipdata_->getLp(), &mipdata_->getDomain(),
      &mipdata_->getCutPool(), &mipdata_->getConflictPool(),
      &mipdata_->getPseudoCost());

  if (!submip && !solves_again_ && modelstatus_ == HighsModelStatus::kNotset) {
    const double lower_bound = mipdata_->lower_bound;
    const double global_lower_bound = global_lower_bound_;
    if (solveParts()) {
      cleanupSolve();
      return;
    }
    // The search counts from here on, and not what the parts took. Their bounds
    // are in doubt
    mipdata_->lower_bound = lower_bound;
    global_lower_bound_ = global_lower_bound;
    mipdata_->num_nodes_before_run = mipdata_->num_nodes;
    mipdata_->total_lp_iterations_before_run = mipdata_->total_lp_iterations;
    mipdata_->heuristic_lp_iterations_before_run =
        mipdata_->heuristic_lp_iterations;
    mipdata_->sepa_lp_iterations_before_run = mipdata_->sepa_lp_iterations;
    mipdata_->sb_lp_iterations_before_run = mipdata_->sb_lp_iterations;
  }

  if (solveRoot()) searchTree();
  if (starts_over_) startOver();
}

void HighsMipSolver::startOver() {
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "\nOnly one objective value is left. Starting again from the "
               "original model\n");
  tree_search_.reset();
  profiling_->stop(kSolveTime);
  timer_.stop();
  if (improving_solution_file_) fclose(improving_solution_file_);
  run(true);
}

bool HighsMipSolver::runStartHeuristics() {
  // The user can solve another MIP to find a solution, and that needs a
  // scheduler without open tasks
  if (early_search_ && callback_->user_callback &&
      callback_->active[kCallbackMipUserSolution])
    early_search_->stop();
  // Possibly query existence of an external solution
  if (!submip)
    mipdata_->queryExternalSolution(solution_objective_,
                                    kExternalMipSolutionQueryOriginAfterSetup);

  // Apply the trivial heuristics
  profiling_->start(kMipClockTrivialHeuristics);
  HighsModelStatus returned_model_status = mipdata_->trivialHeuristics();
  profiling_->stop(kMipClockTrivialHeuristics);
  if (modelstatus_ == HighsModelStatus::kNotset &&
      returned_model_status == HighsModelStatus::kInfeasible) {
    // trivialHeuristics can spot trivial infeasibility, so act on it
    modelstatus_ = returned_model_status;
    return false;
  }
  // Apply the feasibility jump heuristic (if enabled). It knows no cutoff, so
  // a sub-MIP that has one goes without
  if (options_mip_->mip_heuristic_run_feasibility_jump &&
      !(submip && mipdata_->upper_limit != kHighsInf)) {
    profiling_->start(kMipClockFeasibilityJump);
    HighsModelStatus returned_model_status = mipdata_->feasibilityJump();
    profiling_->stop(kMipClockFeasibilityJump);
    if (modelstatus_ == HighsModelStatus::kNotset &&
        returned_model_status == HighsModelStatus::kInfeasible) {
      // feasibilityJump can spot trivial infeasibility, so act on it
      modelstatus_ = returned_model_status;
      return false;
    }
  }
  // End of pre-root-node heuristics. The parallel search only gives its tasks
  // threads of their own if no other task is open: see ownThreads
  if (early_search_) {
    early_search_->stop();
    reportEarlySolution();
  }
  return true;
}

bool HighsMipSolver::solveRoot() {
  HighsMipWorker& master_worker = mipdata_->workers[0];

  if (modelstatus_ == HighsModelStatus::kNotset) {
    // Check limits have not been reached before evaluating root node
    if (mipdata_->checkLimits()) {
      cleanupSolve();
      return false;
    }
    if (!runStartHeuristics()) {
      cleanupSolve();
      return false;
    }
    if (profiling_->mip_ && !submip)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "MIP-Timing: %11.2g - starting evaluate root node\n",
                   timer_.read());
    profiling_->start(kMipClockEvaluateRootNode);
    HighsRootNode(*this, master_worker).run();
    profiling_->stop(kMipClockEvaluateRootNode);
    if (starts_over_) return false;
    if (this->terminate()) {
      modelstatus_ = this->terminationStatus();
      cleanupSolve();
      return false;
    }
    if (profiling_->mip_ && !submip)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "MIP-Timing: %11.2g - completed evaluate root node\n",
                   timer_.read());
    // age 5 times to remove stored but never violated cuts after root
    // separation
    profiling_->start(kMipClockPerformAging0);
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    profiling_->stop(kMipClockPerformAging0);
  }
  if (mipdata_->nodequeue.empty() || mipdata_->checkLimits()) {
    cleanupSolve();
    return false;
  }

  mipdata_->updateLowerBound(mipdata_->nodequeue.getBestLowerBound());
  mipdata_->printDisplayLine();
  return true;
}

void HighsMipSolver::searchTree() {
  do {
    if (!tree_search_) tree_search_.reset(new HighsTreeSearch(*this));
    const HighsTreeSearch::Outcome outcome = tree_search_->run();
    if (outcome == HighsTreeSearch::Outcome::kPause) {
      paused_ = true;
      profiling_->stop(kSolveTime);
      timer_.stop();
      return;
    }
    tree_search_.reset();
    if (starts_over_) return;
    if (outcome == HighsTreeSearch::Outcome::kFinished) {
      cleanupSolve();
      return;
    }
  } while (solveRoot());
}

void HighsMipSolver::resume() {
  assert(paused_);
  paused_ = false;
  timer_.start();
  profiling_->start(kSolveTime, true);
  searchTree();
  if (starts_over_) startOver();
}

bool HighsMipSolver::isTimeToPause() const {
  return mipdata_->total_lp_iterations >= pause_at_;
}

bool HighsMipSolver::limitsWholeModel() const {
  const HighsOptions& options = *options_mip_;
  for (const HighsSeparatorInfo& info : highsPlugins().separators)
    if (info.whole_model &&
        pluginIsOn(info.name, info.on, options.mip_plugins))
      return true;
  return options.mip_max_nodes != kHighsIInf ||
         options.mip_max_stall_nodes != kHighsIInf ||
         options.mip_max_leaves != kHighsIInf ||
         options.mip_max_improving_sols != kHighsIInf ||
         options.objective_target > -kHighsInf ||
         (callback_->user_callback &&
          (callback_->active[kCallbackMipGetCutPool] ||
           callback_->active[kCallbackMipDefineLazyConstraints] ||
           callback_->active[kCallbackMipUserSolution]));
}

bool HighsMipSolver::solveSmallTree() {
  // The tree starts without a solution. A part of a model mostly has one from
  // the heuristics before the split, and is solved here all the same
  if (!options_mip_->mip_small_tree || limitsWholeModel() ||
      (!whole_ && mipdata_->upper_limit != kHighsInf))
    return false;
  // Without presolve no other solve follows an infeasible one. If the reading
  // errors can count without a limit, then only the search has the proofs with
  // the numbers of the file
  if (options_mip_->presolve == kHighsOffString &&
      !mipdata_->unlimitedRemainder.empty())
    return false;
  HighsSmallTree tree(*this);
  const HighsSmallTree::Outcome outcome = tree.solve();
  if (outcome == HighsSmallTree::Outcome::kGaveUp) return false;
  double bound = std::min(tree.bound(), tree.objective());
  if (outcome == HighsSmallTree::Outcome::kInfeasible) {
    // With an incumbent this only says that nothing is better
    if (mipdata_->upper_bound == kHighsInf)
      modelstatus_ = HighsModelStatus::kInfeasible;
  } else {
    // Only the search has rules for a solution that the model before presolve
    // makes worse, or that needs the room for rounding errors there. The tree
    // closed nodes by the objective in the reduced model, so a solution between
    // the two can be lost. The room that presolve gave the rows is no excuse for
    // that: it is what makes the difference
    if (!mipdata_->meetsOriginalModel(tree.solution(), tree.objective(), bound))
      return false;
    mipdata_->addIncumbent(tree.solution(), tree.objective(),
                           kSolutionSourceEvaluateNode);
    assert(whole_ || bound <= mipdata_->upper_bound + mipdata_->leastGain());
  }
  mipdata_->num_nodes += tree.numNodes();
  mipdata_->total_lp_iterations += tree.numPivots();
  mipdata_->pruned_treeweight = 1.0;
  mipdata_->updateLowerBound(std::min(bound, mipdata_->upper_bound));
  return true;
}

bool HighsMipSolver::solveParts() {
  const HighsOptions& options = *options_mip_;
  if (!options.mip_solve_parts || limitsWholeModel()) return false;
  const HighsIndependentParts parts(*model_);
  const HighsInt num_parts = parts.numParts();
  // Many small parts take longer alone than together
  if (2 * parts.numCols(0) > numCol() ||
      numCol() / num_parts < HighsIndependentParts::kMinMeanCols ||
      parts.numEmptyRows() > 0)
    return false;
  highsLogUser(options.log_options, HighsLogType::kInfo,
               "\nThe model falls into %d independent parts, the largest with "
               "%d of the %d columns. Solving each alone\n",
               int(num_parts), int(parts.numCols(0)), int(numCol()));

  // A solution and a bound of the model as a whole: its parts have none before
  // each has solved its root
  if (!runStartHeuristics() || mipdata_->checkLimits()) return true;
  const HighsLpRelaxation::Status lp_status =
      HighsRootNode(*this, mipdata_->workers[0]).runFirstLp();
  if (terminate()) {
    modelstatus_ = terminationStatus();
    return true;
  }
  // As after the root of a whole model, cleanupSolve() finds the model status.
  // The LP is also infeasible if nothing is better than the incumbent
  if (lp_status == HighsLpRelaxation::Status::kInfeasible ||
      lp_status == HighsLpRelaxation::Status::kUnbounded ||
      mipdata_->checkLimits())
    return true;

  // Counts of a solver that are also counts of this one
  static constexpr int64_t HighsMipSolverData::*kCounts[] = {
      &HighsMipSolverData::num_nodes, &HighsMipSolverData::total_lp_iterations,
      &HighsMipSolverData::heuristic_lp_iterations,
      &HighsMipSolverData::sepa_lp_iterations,
      &HighsMipSolverData::sb_lp_iterations};
  // The solve of a part, as long as it isn't over
  struct Solve {
    Whole whole;
    HighsLp lp;
    HighsOptions options;
    // Its share of the basis of the first LP
    HighsBasis basis;
    std::unique_ptr<HighsMipSolver> solver;
    // What this solver has counted already
    int64_t counted[sizeof(kCounts) / sizeof(kCounts[0])] = {};

    Solve(const HighsMipSolverData& mipdata, const HighsIndependentParts& parts,
          const HighsInt part, const HighsOptions& part_options)
        : whole{mipdata, parts, part, parts.rows(part), 1.0},
          lp(parts.extract(part, whole.rows)),
          options(part_options) {
      // The tolerances for an objective are absolute, so the errors of many
      // parts add up. With tiny costs that is more than the sum may miss
      double largest = 0;
      for (const double cost : lp.col_cost_)
        largest = std::max(largest, std::fabs(cost));
      while (largest > 0 && whole.cost_scale < parts.numParts() &&
             2 * whole.cost_scale * largest <= 1)
        whole.cost_scale *= 2;
      for (double& cost : lp.col_cost_) cost *= whole.cost_scale;
      options.mip_abs_gap *= whole.cost_scale;
      // The first LP leaves a basis of the model without cuts, or the slack
      // basis
      const HighsBasis& from = mipdata.firstrootbasis;
      assert(from.valid);
      assert(from.col_status.size() == size_t(mipdata.mipsolver.numCol()));
      assert(from.row_status.size() == size_t(mipdata.mipsolver.numRow()));
      for (HighsInt i = 0; i != lp.num_col_; ++i)
        basis.col_status.push_back(from.col_status[parts.col(part, i)]);
      for (const HighsInt row : whole.rows)
        basis.row_status.push_back(from.row_status[row]);
    }
  };
  const Solve* now = nullptr;

  HighsCallback callback = *callback_;
  std::fill(callback.active.begin(), callback.active.end(), false);
  callback.active[kCallbackMipInterrupt] =
      callback_->active[kCallbackMipInterrupt];
  // The user sees the model as a whole
  if (callback_->user_callback)
    callback.user_callback = [&](int type, const std::string& message,
                                 const HighsCallbackOutput* part,
                                 HighsCallbackInput* input, void* user_data) {
      mipdata_->setCallbackDataOut(solution_objective_);
      HighsCallbackOutput& data = callback_->data_out;
      data.mip_node_count += part->mip_node_count - now->counted[0];
      data.mip_total_lp_iterations +=
          part->mip_total_lp_iterations - now->counted[1];
      callback_->user_callback(type, message, &data, input, user_data);
    };
  HighsOptions part_options = options;
  part_options.output_flag = false;
  part_options.mip_improving_solution_file = "";
#ifdef HIGHS_DEBUGSOL
  // The known solution has the names of all columns, and a part has none
  part_options.mip_debug_solution_file = "";
#endif
  part_options.mip_cut_log_file = "";
  part_options.mip_heuristic_run_early_search = false;
  part_options.mip_abs_gap = options.mip_abs_gap / num_parts;
  std::vector<std::unique_ptr<Solve>> solves(num_parts);

  // The best solution of each part, at first its share of the incumbent
  std::vector<double> solution = mipdata_->incumbent;
  const bool has_start = !solution.empty();
  solution.resize(numCol());
  std::vector<double> objective(num_parts, kHighsInf);
  if (has_start && mipdata_->checkSolution(solution))
    for (HighsInt part = 0; part != num_parts; ++part) {
      HighsCDouble total = 0;
      for (HighsInt i = 0; i != parts.numCols(part); ++i) {
        const HighsInt col = parts.col(part, i);
        total += static_cast<HighsCDouble>(colCost(col)) * solution[col];
      }
      objective[part] = double(total);
    }
  std::vector<double> dual_bound(num_parts, -kHighsInf);
  HighsModelStatus status = HighsModelStatus::kNotset;

  auto sum = [](const std::vector<double>& values) {
    HighsCDouble total = 0;
    for (const double value : values) {
      if (std::fabs(value) == kHighsInf) return value;
      total += value;
    }
    return double(total);
  };
  // Whether the gap that is left is one that the model as a whole may keep
  auto gapIsClosed = [&]() {
    const double total = sum(objective);
    return total != kHighsInf &&
           total - sum(dual_bound) <=
               std::max(
                   options.mip_abs_gap,
                   options.mip_rel_gap * std::fabs(total + model_->offset_));
  };
  // The bound of the first LP holds until that of the parts is better
  auto updateBound = [&]() {
    mipdata_->updateLowerBound(
        std::min(std::max(sum(dual_bound), mipdata_->lower_bound),
                 mipdata_->upper_bound));
  };
  // Makes the solutions of the parts one of the model, once each has one. False
  // if it violates the model before presolve
  auto join = [&]() {
    if (sum(objective) == kHighsInf) return true;
    HighsCDouble total = 0;
    for (HighsInt col = 0; col != numCol(); ++col)
      total += static_cast<HighsCDouble>(colCost(col)) * solution[col];
    const HighsInt num_dropped = mipdata_->numDroppedSols;
    const double dropped_objective = mipdata_->dropped_objective;
    mipdata_->addIncumbent(solution, double(total), kSolutionSourceSubMip);
    if (mipdata_->numDroppedSols == num_dropped) return true;
    mipdata_->numDroppedSols = num_dropped;
    mipdata_->dropped_objective = dropped_objective;
    if (!haveFeasibleSolution()) {
      solution_.clear();
      solution_objective_ = kHighsInf;
    }
    return false;
  };

  // The parts take turns, the smallest first. In the first turn each solves its
  // root. Then all have a bound and mostly a solution, and a part that is
  // infeasible need not wait for a hard one. A turn ends after as many LP
  // iterations of the part as that of any part has taken before, and twice as
  // many each time after that
  std::vector<HighsInt> open(num_parts);
  std::iota(open.rbegin(), open.rend(), 0);
  int64_t turn_end = 0;
  while (!open.empty() && status == HighsModelStatus::kNotset) {
    std::vector<HighsInt> unfinished;
    int64_t most_iterations = 1;
    for (const HighsInt part : open) {
      if (timer_.read() >= options.time_limit) {
        status = HighsModelStatus::kTimeLimit;
        break;
      }
      if (!solves[part]) {
        solves[part].reset(new Solve(*mipdata_, parts, part, part_options));
        Solve& solve = *solves[part];
        HighsSolution part_start;
        if (has_start || objective[part] != kHighsInf) {
          for (HighsInt i = 0; i != solve.lp.num_col_; ++i)
            part_start.col_value.push_back(solution[parts.col(part, i)]);
          calculateRowValuesQuad(solve.lp, part_start.col_value,
                                 part_start.row_value);
          part_start.value_valid = true;
        }
        solve.solver.reset(
            new HighsMipSolver(callback, solve.options, solve.lp, part_start));
        solve.solver->whole_ = &solve.whole;
        solve.solver->cut_log_ = cut_log_;
        solve.solver->rootbasis = &solve.basis;
        solve.solver->initialiseTerminator(*this);
        solve.solver->setProfiling(profiling_);
      }
      Solve& solve = *solves[part];
      HighsMipSolver& solver = *solve.solver;
      now = &solve;
      solver.pause_at_ = turn_end;
      // What is left of the budget of the model as a whole
      solver.node_budget_ =
          node_budget_ - (mipdata_->num_nodes - solve.counted[0]);
      solve.options.time_limit =
          options.time_limit - timer_.read() + solver.timer_.read();
      profiling_->stop(kSolveTime);
      if (solver.paused_)
        solver.resume();
      else
        solver.run();
      profiling_->start(kSolveTime, true);

      for (size_t i = 0; i != sizeof(kCounts) / sizeof(kCounts[0]); ++i) {
        const int64_t count = (*solver.mipdata_).*kCounts[i];
        (*mipdata_).*kCounts[i] += count - solve.counted[i];
        solve.counted[i] = count;
      }
      max_submip_level = std::max(max_submip_level, solver.max_submip_level);

      const double scale = solve.whole.cost_scale;
      double bound = solver.dual_bound_;
      if (solver.paused_) {
        unfinished.push_back(part);
        most_iterations = std::max(most_iterations, solve.counted[1]);
        bound = solver.boundLacksTerms()
                    ? -kHighsInf
                    : std::min(solver.mipdata_->lower_bound +
                                   solver.model_->offset_,
                               solver.mipdata_->dropped_objective);
      } else if (solver.terminate()) {
        termination_status_ = solver.termination_status_;
        status = termination_status_;
        break;
      } else if (solver.droppedTermsCanCount() || solver.infeasibleInDoubt() ||
                 solver.resultInDoubt()) {
        return false;
      } else if (solver.modelstatus_ == HighsModelStatus::kInfeasible) {
        // This contradicts the incumbent
        if (has_start) return false;
        modelstatus_ = HighsModelStatus::kInfeasible;
        mipdata_->pruned_treeweight = 1.0;
        mipdata_->updateLowerBound(kHighsInf);
        return true;
      } else if (solver.modelstatus_ == HighsModelStatus::kTimeLimit ||
                 solver.modelstatus_ == HighsModelStatus::kInterrupt) {
        status = solver.modelstatus_;
      } else if (solver.modelstatus_ != HighsModelStatus::kOptimal) {
        return false;
      }

      dual_bound[part] = std::max(dual_bound[part], bound / scale);
      if (solver.haveFeasibleSolution() &&
          solver.solution_objective_ / scale < objective[part]) {
        objective[part] = solver.solution_objective_ / scale;
        for (HighsInt i = 0; i != solve.lp.num_col_; ++i)
          solution[parts.col(part, i)] = solver.solution_[i];
      }
      if (!solver.paused_) solves[part].reset();
      updateBound();
      mipdata_->printDisplayLine();
      if (status != HighsModelStatus::kNotset || gapIsClosed()) break;
    }
    if (status != HighsModelStatus::kNotset || gapIsClosed()) break;
    if (!join()) return false;
    open.swap(unfinished);
    turn_end = std::max(2 * turn_end, most_iterations);
    if (open.empty() && part_options.mip_rel_gap != 0) {
      // Each part ended within a gap of its own, but their objectives cancel.
      // Solve those that left one without it
      part_options.mip_rel_gap = 0;
      for (HighsInt part = num_parts; part-- != 0;)
        if (objective[part] - dual_bound[part] > part_options.mip_abs_gap)
          open.push_back(part);
    }
  }

  // The search starts as if there had been no solution if that of the parts
  // violates the model before presolve
  if (!join() && status == HighsModelStatus::kNotset) return false;
  const double total_bound = sum(dual_bound);
  if (total_bound != -kHighsInf) {
    // The bounds of the parts meet, but their sums need not
    if (status == HighsModelStatus::kNotset &&
        mipdata_->clearlyBetter(total_bound, mipdata_->upper_bound))
      return false;
    updateBound();
  }
  if (status == HighsModelStatus::kNotset) mipdata_->pruned_treeweight = 1.0;
  modelstatus_ = status;
  return true;
}

bool HighsMipSolver::haveFeasibleSolution() const {
  const double tolerance = options_mip_->mip_feasibility_tolerance;
  return solution_objective_ != kHighsInf && bound_violation_ <= tolerance &&
         integrality_violation_ <= tolerance && row_violation_ <= tolerance;
}

HighsModelStatus HighsMipSolver::statusWithRay() const {
  // Presolve may have dropped the bound that limits the objective. The MIP is
  // solved again without presolve then
  if (mipdata_->droppedBound) return HighsModelStatus::kPresolveError;
  // The ray leads from any feasible point to infinity, but a solution within the
  // tolerances does not show that there is one. It has to meet the rows within
  // the tolerance, without the room for large terms. Moved into its bounds and to
  // integers, it has to meet them up to the rounding errors of the solver that
  // computed it. The value of a large row is a double that can hide a miss, so
  // there must be no proof either that no solution has these integers
  bool feasible =
      haveFeasibleSolution() && !mipdata_->integersRefuted(solution_);
  if (feasible) {
    const double precision = 1e-13;
    const double tolerance = options_mip_->mip_feasibility_tolerance;
    const HighsLp& lp = *orig_model_;
    std::vector<double> point = solution_;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (lp.integrality_[i] == HighsVarType::kInteger)
        point[i] = std::round(point[i]);
      point[i] =
          std::min(std::max(point[i], lp.col_lower_[i]), lp.col_upper_[i]);
    }
    std::vector<double> row_value;
    std::vector<double> point_row_value;
    calculateRowValuesQuad(lp, solution_, row_value);
    calculateRowValuesQuad(lp, point, point_row_value);
    const std::vector<double> errors = rowRoundingErrors(lp, point);
    // A small matrix value turns a rounding error of its row into a large move
    // of its column, and that can hide a miss in another row. So the point also
    // has to meet the rows without these values
    std::vector<HighsCDouble> large_terms(point_row_value.begin(),
                                          point_row_value.end());
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el)
        if (std::fabs(lp.a_matrix_.value_[el]) <=
            options_mip_->small_matrix_value)
          large_terms[lp.a_matrix_.index_[el]] -=
              HighsCDouble(lp.a_matrix_.value_[el]) * point[i];
    for (HighsInt i = 0; feasible && i != lp.num_row_; ++i) {
      const double error = errors[i] * precision / kRowRoundingError;
      feasible = mipRowFeasible(lp.row_lower_[i], row_value[i],
                                lp.row_upper_[i], tolerance) &&
                 mipRowFeasible(lp.row_lower_[i], point_row_value[i],
                                lp.row_upper_[i], 0.0, error) &&
                 mipRowFeasible(lp.row_lower_[i], double(large_terms[i]),
                                lp.row_upper_[i], 0.0, error);
    }
  }
  return feasible ? HighsModelStatus::kUnbounded
                  : HighsModelStatus::kUnboundedOrInfeasible;
}

bool HighsMipSolver::droppedBetterSolution() const {
  return mipdata_->clearlyBetterInModel(
      mipdata_->dropped_objective, mipdata_->upper_bound + model_->offset_);
}

bool HighsMipSolver::gaveUpBetterNode() const {
  return mipdata_->clearlyBetterInModel(
      mipdata_->unproven_bound, mipdata_->upper_bound + model_->offset_);
}

bool HighsMipSolver::resultInDoubt() const {
  if (options_mip_->presolve == kHighsOffString) return false;
  // Presolve has no valid result
  if (modelstatus_ == HighsModelStatus::kPresolveError) return true;
  // A part of the search tree is left without a proof
  if (modelstatus_ == HighsModelStatus::kUnknown) return true;
  if (earlySolutionDeniesResult()) return true;
  if (!mipdata_->numDroppedSols) return false;
  return modelstatus_ == HighsModelStatus::kSolveError ||
         modelstatus_ == HighsModelStatus::kInfeasible ||
         (modelstatus_ == HighsModelStatus::kOptimal &&
          droppedBetterSolution());
}

bool propagationProvesInfeasible(const HighsLp& lp, const double tolerance) {
  const HighsInt max_passes = 20;
  auto isInteger = [&](const HighsInt col) {
    return !lp.integrality_.empty() &&
           lp.integrality_[col] == HighsVarType::kInteger;
  };
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  // The tolerance, and the rounding errors of values of this size. The default
  // tolerance alone does not change a double above 2e10
  auto room = [&](const double size) { return tolerance + 1e-14 * size; };
  // The bound of a column that values from `value` on allow. A value of an
  // integer column is within the tolerance of an integer
  auto widestLower = [&](HighsInt col, double value) {
    if (isInteger(col))
      value = std::ceil(value - room(std::fabs(value)));
    return value - room(std::fabs(value));
  };
  auto widestUpper = [&](HighsInt col, double value) {
    if (isInteger(col))
      value = std::floor(value + room(std::fabs(value)));
    return value + room(std::fabs(value));
  };
  std::vector<double> lower(lp.num_col_);
  std::vector<double> upper(lp.num_col_);
  for (HighsInt col = 0; col < lp.num_col_; ++col) {
    lower[col] = widestLower(col, lp.col_lower_[col] - tolerance);
    upper[col] = widestUpper(col, lp.col_upper_[col] + tolerance);
    if (lower[col] > upper[col]) return true;
  }
  const std::vector<double> no_lower(lp.num_col_, -kHighsInf);
  const std::vector<double> no_upper(lp.num_col_, kHighsInf);
  const std::vector<HighsInt> no_source(lp.num_col_, -1);
  HighsLinearSumBounds activity;
  activity.setNumSums(lp.num_row_);
  activity.setBoundArrays(lower.data(), upper.data(), no_lower.data(),
                          no_upper.data(), no_source.data(), no_source.data());
  for (HighsInt col = 0; col < lp.num_col_; ++col)
    for (HighsInt el = matrix.start_[col]; el < matrix.start_[col + 1]; ++el)
      activity.add(matrix.index_[el], col, matrix.value_[el]);
  // The largest activity that the upper side of a row allows, and the smallest
  // that its lower side allows, next to an activity of the given size
  auto widestRowUpper = [&](const HighsInt row, const double value) {
    const double side = lp.row_upper_[row];
    return side + room(std::fabs(side) + std::fabs(value));
  };
  auto widestRowLower = [&](const HighsInt row, const double value) {
    const double side = lp.row_lower_[row];
    return side - room(std::fabs(side) + std::fabs(value));
  };
  auto rowInfeasible = [&](const HighsInt row) {
    const double min_activity = activity.getSumLower(row);
    const double max_activity = activity.getSumUpper(row);
    return min_activity > widestRowUpper(row, min_activity) ||
           max_activity < widestRowLower(row, max_activity);
  };
  for (HighsInt row = 0; row < lp.num_row_; ++row)
    if (rowInfeasible(row)) return true;

  bool changed = true;
  for (HighsInt pass = 0; changed && pass < max_passes; ++pass) {
    changed = false;
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      const HighsInt from_el = matrix.start_[col];
      const HighsInt to_el = matrix.start_[col + 1];
      double new_lower = -kHighsInf;
      double new_upper = kHighsInf;
      for (HighsInt el = from_el; el < to_el; ++el) {
        const HighsInt row = matrix.index_[el];
        const double value = matrix.value_[el];
        const double min_rest = activity.getResidualSumLower(row, col, value);
        const double max_rest = activity.getResidualSumUpper(row, col, value);
        const double at_most =
            (widestRowUpper(row, min_rest) - min_rest) / value;
        const double at_least =
            (widestRowLower(row, max_rest) - max_rest) / value;
        new_lower = std::max(new_lower, std::min(at_least, at_most));
        new_upper = std::min(new_upper, std::max(at_least, at_most));
      }
      new_lower = widestLower(col, new_lower);
      new_upper = widestUpper(col, new_upper);
      if (std::max(new_lower, lower[col]) > std::min(new_upper, upper[col]))
        return true;
      // Leave out small changes
      const double range = upper[col] - lower[col];
      const double min_change =
          range < kHighsInf ? std::max(1e-3 * range, 10 * tolerance) : 0;
      const double old_lower = lower[col];
      const double old_upper = upper[col];
      const bool lower_changed = new_lower > old_lower + min_change;
      const bool upper_changed = new_upper < old_upper - min_change;
      if (lower_changed) {
        lower[col] = new_lower;
        for (HighsInt el = from_el; el < to_el; ++el)
          activity.updatedVarLower(matrix.index_[el], col, matrix.value_[el],
                                   old_lower);
      }
      if (upper_changed) {
        upper[col] = new_upper;
        for (HighsInt el = from_el; el < to_el; ++el)
          activity.updatedVarUpper(matrix.index_[el], col, matrix.value_[el],
                                   old_upper);
      }
      if (!lower_changed && !upper_changed) continue;
      changed = true;
      for (HighsInt el = from_el; el < to_el; ++el)
        if (rowInfeasible(matrix.index_[el])) return true;
    }
  }
  return false;
}

// Whether an equation of integer columns has no solution, even if it and each
// integer value may be missed by the tolerance. If its coefficients are multiples
// of a unit, then so is its activity in integers, and the side can be too far
// from each multiple. This takes the numbers of the model as they are, so
// presolve has rounded nothing
static bool equationProvesInfeasible(const HighsLp& lp,
                                     const double tolerance) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  // The unit is the smallest coefficient, and 0 if the row has another column
  std::vector<double> unit(lp.num_row_, kHighsInf);
  for (HighsInt col = 0; col < lp.num_col_; ++col)
    for (HighsInt el = matrix.start_[col]; el < matrix.start_[col + 1]; ++el) {
      const double size = std::fabs(matrix.value_[el]);
      if (size == 0) continue;
      double& row_unit = unit[matrix.index_[el]];
      row_unit = lp.integrality_[col] == HighsVarType::kInteger
                     ? std::min(row_unit, size)
                     : 0;
    }
  // What the integer values may be off by, what the coefficients miss their
  // multiples by, over the bounds of the columns, and the rounding errors of the
  // terms
  std::vector<double> room(lp.num_row_, tolerance);
  for (HighsInt col = 0; col < lp.num_col_; ++col) {
    const double range =
        std::max(std::fabs(lp.col_lower_[col]), std::fabs(lp.col_upper_[col]));
    for (HighsInt el = matrix.start_[col]; el < matrix.start_[col + 1]; ++el) {
      const HighsInt row = matrix.index_[el];
      const double value = matrix.value_[el];
      if (value == 0 || unit[row] == 0) continue;
      const double miss =
          std::fabs(value - unit[row] * std::round(value / unit[row]));
      room[row] += tolerance * std::fabs(value) +
                   (miss + 1e-14 * std::fabs(value)) * (range + tolerance);
    }
  }
  for (HighsInt row = 0; row < lp.num_row_; ++row) {
    const double side = lp.row_lower_[row];
    if (side != lp.row_upper_[row] || unit[row] == 0 || unit[row] == kHighsInf)
      continue;
    const double miss =
        std::fabs(side - unit[row] * std::round(side / unit[row]));
    if (miss > room[row] + 1e-14 * std::fabs(side)) return true;
  }
  return false;
}

bool HighsMipSolver::boundLacksTerms() const {
  return mipdata_->numDroppedUnboundedTerms != 0;
}

double HighsMipSolver::boundInDoubt() const {
  const std::vector<double>& remainder = mipdata_->unlimitedRemainder;
  if (remainder.empty()) return kHighsInf;
  const HighsLp& lp = *orig_model_;
  const double sense = static_cast<double>(lp.sense_);
  bool in_doubt = false;
  HighsCDouble bound = sense * lp.offset_;
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const double cost = sense * lp.col_cost_[i];
    if (cost != 0.0)
      bound += HighsCDouble::product(
          cost, cost > 0.0 ? lp.col_lower_[i] : lp.col_upper_[i]);
    // Continuous columns are left out. A solution can need the exact numbers
    // there too, but many models have such a column, and nearly all of their
    // bounds are right
    if (lp.integrality_[i] != HighsVarType::kInteger ||
        (lp.col_lower_[i] != -kHighsInf && lp.col_upper_[i] != kHighsInf))
      continue;
    in_doubt = in_doubt ||
               std::any_of(remainder.begin() + lp.a_matrix_.start_[i],
                           remainder.begin() + lp.a_matrix_.start_[i + 1],
                           [](const double value) { return value != 0.0; });
  }
  if (!in_doubt) return kHighsInf;
  // The error terms of an infinite sum are not a number
  return std::isfinite(static_cast<double>(bound)) ? static_cast<double>(bound)
                                                   : -kHighsInf;
}

bool HighsMipSolver::droppedTermsCanCount() const {
  // A limit of the user ends the solve
  return boundLacksTerms() &&
         (modelstatus_ == HighsModelStatus::kOptimal ||
          modelstatus_ == HighsModelStatus::kInfeasible ||
          modelstatus_ == HighsModelStatus::kUnbounded ||
          modelstatus_ == HighsModelStatus::kUnboundedOrInfeasible ||
          modelstatus_ == HighsModelStatus::kSolveError ||
          modelstatus_ == HighsModelStatus::kPresolveError ||
          modelstatus_ == HighsModelStatus::kUnknown);
}

bool HighsMipSolver::infeasibleInDoubt() const {
  assert(!submip && options_mip_->objective_bound == kHighsInf);
  if (options_mip_->presolve == kHighsOffString) return false;
  // After a restart, infeasible can mean that there is no better solution
  const bool presolve_infeasible =
      mipdata_->presolve_status == HighsPresolveStatus::kInfeasible &&
      mipdata_->numRestarts == 0;
  if (presolve_infeasible && haveFeasibleSolution()) return true;
  // Presolve can leave a row whose side is off by more than the tolerance, or
  // by so much that it moves the bound of a column by more. Then the search can
  // cut off every solution as well. If presolve removed every column, then its
  // rows are empty, and the row-wise matrix is that of an earlier model
  auto sideInDoubt = [&](size_t row) {
    double coef = 1.0;
    if (numCol() != 0)
      for (HighsInt i = mipdata_->ARstart_[row];
           i != mipdata_->ARstart_[row + 1]; ++i)
        coef = std::min(coef, std::fabs(mipdata_->ARvalue_[i]));
    return std::max(kHighsTiny * mipdata_->rowMagnitude[row],
                    mipdata_->rowRounding[row]) >
           options_mip_->mip_feasibility_tolerance * coef;
  };
  bool search_in_doubt = false;
  if (modelstatus_ == HighsModelStatus::kInfeasible &&
      !haveFeasibleSolution()) {
    // The proofs of a search after presolve don't count the reading errors of a
    // column without a bound, so they can cut off a solution of the file
    search_in_doubt = !mipdata_->unlimitedRemainder.empty();
    for (size_t row = 0; row != mipdata_->rowMagnitude.size(); ++row)
      search_in_doubt = search_in_doubt || sideInDoubt(row);
  }
  if (!presolve_infeasible && !search_in_doubt) return false;
  // This takes much less time than presolve, and settles most infeasible models
  if (propagationProvesInfeasible(*orig_model_,
                                  options_mip_->mip_feasibility_tolerance) ||
      equationProvesInfeasible(*orig_model_,
                               options_mip_->mip_feasibility_tolerance))
    return false;
  // Another presolve would round the same coefficients
  if (presolve_infeasible && mipdata_->infeasibleByRounding) return true;
  // Nothing but the status of this presolve is used
  HighsOptions options = *options_mip_;
  options.output_flag = false;
  options.mip_feasibility_tolerance =
      std::max(100 * options.mip_feasibility_tolerance, 1e-4);
  options.time_limit -= timer_.read();
  HighsCallback callback(nullptr);
  HighsMipSolver solver(callback, options, *orig_model_, HighsSolution());
  solver.whole_ = whole_;
  solver.setProfiling(profiling_);
  timer_.start();
  solver.timer_.start();
  solver.runMipPresolve(options.presolve_reduction_limit);
  timer_.stop();
  // Without the time to finish it, the doubt remains
  return solver.getPresolveStatus() != HighsPresolveStatus::kInfeasible;
}

bool HighsMipSolver::isBetter(const HighsEarlySolution& solution) const {
  const int sense = static_cast<int>(orig_model_->sense_);
  return solution.exists() &&
         (!haveFeasibleSolution() ||
          sense * solution.objective < sense * solution_objective_);
}

bool HighsMipSolver::earlySolutionDeniesResult() const {
  const double objective = early_solution_.strict_objective;
  if (objective == kHighsInf) return false;
  return modelstatus_ == HighsModelStatus::kInfeasible ||
         (modelstatus_ == HighsModelStatus::kOptimal &&
          mipdata_->clearlyBetter(
              static_cast<int>(orig_model_->sense_) * objective -
                  model_->offset_,
              mipdata_->upper_bound));
}

void HighsMipSolver::useSolution(const HighsEarlySolution& solution) {
  solution_ = solution.x;
  solution_objective_ = solution.objective;
  bound_violation_ = solution.bound_violation;
  integrality_violation_ = solution.integrality_violation;
  row_violation_ = solution.row_violation;
}

void HighsMipSolver::endEarlySearch() {
  if (!early_search_) return;
  early_search_->stop();
  reportEarlySolution();
  early_search_.reset();
}

void HighsMipSolver::reportEarlySolution() {
  if (!early_search_) return;
  const double last_objective = early_solution_.objective;
  if (early_search_->hasNews()) early_solution_ = early_search_->take();
  if (haveFeasibleSolution() && !isBetter(early_solution_))
    early_search_->requestStop();
  if (early_solution_.objective == last_objective || !isBetter(early_solution_))
    return;
  mipdata_->reportImprovingSolution(early_solution_.objective,
                                    early_solution_.x);
  mipdata_->printDisplayLine(early_solution_.source);
}

void HighsMipSolver::cleanupSolve() {
  for (HighsMipWorker& worker : mipdata_->workers) {
    assert(worker.solutions_.empty());
  }
  endEarlySearch();
  if (mipdata_->terminatorActive()) {
    if (mipdata_->terminatorTerminated()) {
      // Indicate that this instance has been interrupted
      modelstatus_ = HighsModelStatus::kHighsInterrupt;
    } else if (!submip) {
      // When sub-MIPs call cleanupSolve(), they generally don't have
      // a termination criterion for the whole MIP solver
      //
      // Possibly allow sub-MIPs to terminate if the time limit is
      // reached
      //
      // No other instance has terminated, so terminate
      mipdata_->terminatorTerminate();
    }
  }

  // What the root did if there was no round after it
  if (!mipdata_->workers.empty())
    mipdata_->telemetry.payoffs.take(mipdata_->workers[0].payoffs);
  mipdata_->updateTelemetry();

  // Force a final logging line
  mipdata_->printDisplayLine(kSolutionSourceCleanup);
  // Stop the solve clock - which won't be running if presolve
  // determines the model status
  if (profiling_->running(kSolveTime)) profiling_->stop(kSolveTime);
  // Need to complete the calculation of P-D integral, checking for NO
  // gap change
  mipdata_->updatePrimalDualIntegral(
      mipdata_->lower_bound, mipdata_->lower_bound, mipdata_->upper_bound,
      mipdata_->upper_bound, false);
  profiling_->start(kPostsolveTime);

  if (mipdata_->unbounded_node_found.load(std::memory_order_relaxed) &&
      (modelstatus_ == HighsModelStatus::kNotset ||
       modelstatus_ == HighsModelStatus::kInfeasible)) {
    modelstatus_ = statusWithRay();
    mipdata_->lower_bound = -kHighsInf;
  }
  // The search has taken the doubles for the model. If a column without a bound
  // has a coefficient that was rounded, then the file can have a ray that they
  // don't have. It leads to infinity only from a point that the file has too.
  // Without a proof of such a point the model can also be infeasible, but it
  // has no optimum
  if (!submip &&
      (modelstatus_ == HighsModelStatus::kNotset ||
       modelstatus_ == HighsModelStatus::kOptimal) &&
      haveFeasibleSolution() && mipdata_->fileHasRay()) {
    modelstatus_ = mipdata_->fileHasPoint || mipdata_->meetsFile(solution_)
                       ? HighsModelStatus::kUnbounded
                       : HighsModelStatus::kUnboundedOrInfeasible;
    mipdata_->lower_bound = -kHighsInf;
  }

  // A limit has stopped the search before it had a better solution. An unknown
  // result is no limit: after it the MIP is solved again, and must not start
  // from what the early search has found in its time
  if (isBetter(early_solution_) && modelstatus_ != HighsModelStatus::kUnknown &&
      (modelstatus_ == HighsModelStatus::kObjectiveTarget ||
       highsStatusFromHighsModelStatus(modelstatus_) ==
           HighsStatus::kWarning)) {
    useSolution(early_solution_);
    mipdata_->upper_bound = mipdata_->reportedUpperBound();
  }
  // The solution of the solve before uses the tolerances, so presolve can cut
  // it off, and what is left can have a worse optimum. The bound holds for the
  // whole model, so the solution before is optimal then: below, the bound is
  // limited by its objective. If it needs the room for rounding errors, then
  // its true objective can be worse by the price of that
  const int sense = static_cast<int>(orig_model_->sense_);
  // A search that gave up a node can confirm the solution before by its bound,
  // if the solve before had proven that solution. Without such a proof the
  // model can be unbounded, and the bound of a node given up can be false. It
  // is false as well, or the solution is, if it excludes the solution
  const bool can_confirm_start =
      start_was_optimal_ &&
      !mipdata_->clearlyBetterInModel(sense * start_solution_.objective,
                                      mipdata_->lower_bound + model_->offset_);
  denies_start_solution_ =
      start_solution_.exists() && solution_objective_ == kHighsInf &&
      (modelstatus_ == HighsModelStatus::kInfeasible ||
       (modelstatus_ == HighsModelStatus::kNotset && !can_confirm_start));
  double passed_over_objective = kHighsInf;
  double passed_over_price = 0.0;
  if (start_solution_.exists() &&
      (solution_objective_ == kHighsInf ||
       sense * start_solution_.objective +
               mipdata_->roomPrice(start_solution_.x) <
           sense * solution_objective_ + mipdata_->roomPrice(solution_))) {
    // A better objective that is passed over for its price still limits the
    // bound: this solve has not proven that the model has nothing better than
    // the solution before
    if (solution_objective_ != kHighsInf && !isBetter(start_solution_)) {
      passed_over_objective = sense * solution_objective_;
      passed_over_price = mipdata_->roomPrice(solution_);
    }
    useSolution(start_solution_);
    // The primal bound is the objective of the solution that is returned
    if (mipdata_->upper_bound != kHighsInf)
      mipdata_->upper_bound = std::max(
          mipdata_->upper_bound, sense * solution_objective_ - model_->offset_);
  }

  // The search has gone through the whole model without presolve, and all it
  // has is a solution that needs the room for rounding errors. If there is none
  // with its integers, then the model has none, as far as the other nodes were
  // closed by proofs that count the reading errors
  if (!submip && options_mip_->presolve == kHighsOffString &&
      (modelstatus_ == HighsModelStatus::kNotset ||
       modelstatus_ == HighsModelStatus::kInfeasible) &&
      solution_objective_ != kHighsInf && mipdata_->upper_bound == kHighsInf &&
      !gaveUpBetterNode() && mipdata_->proofsCountReadingErrors() &&
      mipdata_->integersRefuted(solution_)) {
    solution_.clear();
    solution_objective_ = kHighsInf;
  }

  bool havesolution = solution_objective_ != kHighsInf;
  bool feasible;
  if (havesolution) {
    feasible =
        bound_violation_ <= options_mip_->mip_feasibility_tolerance &&
        integrality_violation_ <= options_mip_->mip_feasibility_tolerance &&
        row_violation_ <= options_mip_->mip_feasibility_tolerance;
    if (feasible && mipdata_->upper_bound == kHighsInf) {
      // Fix for cases such as #3118(a) when the MIP is found
      // infeasible in presolve, but a start solution is feasible
      // within the tolerances
      const bool from_cleanup_solve = true;
      mipdata_->checkAddSolution(from_cleanup_solve);
      if (modelstatus_ == HighsModelStatus::kInfeasible &&
          mipdata_->upper_bound != kHighsInf) {
        mipdata_->lower_bound = std::min(
            mipdata_->upper_bound, mipdata_->unproven_bound - model_->offset_);
      }
    }
  } else {
    feasible = false;
  }

  if (feasible && !submip) mipdata_->polishIncumbent();

  dual_bound_ = mipdata_->lower_bound;
  // After an error in the presolve of a restart, the objective function is that
  // of the model before it, and the lower bound has the offset after it
  if (mipdata_->objectiveFunction.isIntegral() &&
      modelstatus_ != HighsModelStatus::kSolveError &&
      modelstatus_ != HighsModelStatus::kPresolveError) {
    const double scale = mipdata_->objectiveFunction.integralScale();
    const double tolerance = mipdata_->integralObjectiveTolerance();
    double rounded_lower_bound =
        std::ceil((mipdata_->lower_bound - tolerance) * scale) / scale;
    // The search ends if the bound is above a multiple and the tolerance. One
    // rounding error above that, the difference can round to the multiple
    // itself, but the bound has excluded it
    if (mipdata_->lower_bound > rounded_lower_bound + tolerance)
      rounded_lower_bound += 1.0 / scale;
    dual_bound_ = std::max(dual_bound_, rounded_lower_bound);
  }
  dual_bound_ += model_->offset_;
  const bool optimal =
      feasible && (modelstatus_ == HighsModelStatus::kNotset ||
                   modelstatus_ == HighsModelStatus::kInfeasible);
  primal_bound_ = mipdata_->upper_bound + model_->offset_;
  // A solution that is repaired uses the tolerances of the model, and can be
  // better there than in the reduced model. The bounds must not contradict it.
  // With a large offset the sum is rounded, and can be better than the
  // solution. If that hides an open gap, then the MIP is solved again without
  // presolve. Where no such solve follows, a gap that is only due to rounding
  // stays closed
  if (feasible) {
    const double objective =
        static_cast<HighsInt>(orig_model_->sense_) * solution_objective_;
    if (objective < primal_bound_ ||
        (!submip && options_mip_->presolve != kHighsOffString))
      primal_bound_ = objective;
    // The search can end with a bound that is below the incumbent by exactly
    // the gap that counts as closed. Both have no offset there, and adding it
    // rounds the bound. That must not open the gap. If the rounding error is
    // larger than the tolerance, then the bound says too little to close it
    if (optimal || modelstatus_ == HighsModelStatus::kOptimal) {
      const double least_bound = objective - mipdata_->closedGap(objective);
      double rounding_error = 0.0;
      for (const double value : {mipdata_->lower_bound, mipdata_->upper_bound,
                                 model_->offset_, dual_bound_, objective})
        rounding_error +=
            0.5 * std::numeric_limits<double>::epsilon() * std::fabs(value);
      if (rounding_error <= mipdata_->feastol && dual_bound_ < least_bound &&
          dual_bound_ >= least_bound - rounding_error)
        dual_bound_ = least_bound;
    }
  }
  // The lower bound leaves out the part of the reduced model in which a
  // solution was dropped, but the model may have solutions there. They are no
  // better than the dropped one. If that makes it doubtful whether the
  // incumbent is optimal, then solveMip looks for a better one
  if (!submip && options_mip_->presolve != kHighsOffString &&
      !((optimal || modelstatus_ == HighsModelStatus::kOptimal) &&
        droppedBetterSolution()))
    dual_bound_ = std::min(dual_bound_, mipdata_->dropped_objective);
  node_count_ = mipdata_->num_nodes;
  total_lp_iterations_ = mipdata_->total_lp_iterations;
  discarded_nodes_ = mipdata_->discarded_nodes;
  discarded_lp_iterations_ = mipdata_->discarded_lp_iterations;
  discarded_heuristic_lp_iterations_ =
      mipdata_->discarded_heuristic_lp_iterations;
  discarded_sepa_lp_iterations_ = mipdata_->discarded_sepa_lp_iterations;
  // Every comparison with NaN is false, so it would pass for a closed gap
  if (std::isnan(dual_bound_)) dual_bound_ = -kHighsInf;
  dual_bound_ = std::min({dual_bound_, primal_bound_, passed_over_objective});
  primal_dual_integral_ = mipdata_->primal_dual_integral.value;

  // The true objective of a solution that needs the room for rounding errors
  // can be worse by its price. The incumbent is only optimal if that is within
  // the gap that counts as closed
  if (feasible && !submip &&
      (optimal || modelstatus_ == HighsModelStatus::kOptimal))
    dual_bound_ =
        std::min({dual_bound_, primal_bound_ - mipdata_->roomPrice(solution_),
                  passed_over_objective - passed_over_price});

  // However the search ended, the incumbent is optimal only if the bounds meet.
  // They need not if the presolve of a restart reduces the rest of the model to
  // empty, because the bound of a node given up before it stays
  const bool open_gap =
      (optimal || modelstatus_ == HighsModelStatus::kOptimal) &&
      mipdata_->clearlyBetterInModel(dual_bound_, primal_bound_);

  // The solution that is returned can be that of the solve before, and better
  // than the incumbent of this one. If presolve can have cut it off, then a
  // node that was given up is compared with the incumbent, and the MIP is
  // solved again without presolve
  double returned_objective = mipdata_->upper_bound + model_->offset_;
  if (feasible && can_confirm_start &&
      options_mip_->presolve == kHighsOffString)
    returned_objective =
        std::min(returned_objective, sense * solution_objective_);
  const bool gave_up_better_node = mipdata_->clearlyBetterInModel(
      mipdata_->unproven_bound, returned_objective);

  // adjust objective sense in case of maximization problem
  if (orig_model_->sense_ == ObjSense::kMaximize) {
    dual_bound_ = -dual_bound_;
    primal_bound_ = -primal_bound_;
  }

  if (open_gap || ((modelstatus_ == HighsModelStatus::kNotset ||
                    modelstatus_ == HighsModelStatus::kInfeasible) &&
                   gave_up_better_node))
    // Neither the incumbent nor that there is none is proven
    modelstatus_ = HighsModelStatus::kUnknown;
  else if (optimal)
    modelstatus_ = HighsModelStatus::kOptimal;
  else if (modelstatus_ == HighsModelStatus::kNotset)
    modelstatus_ = HighsModelStatus::kInfeasible;

  // No other solve follows one without presolve, and it need not have started
  // from the early solution. If that denies the result, then nothing is proven
  if (options_mip_->presolve == kHighsOffString && isBetter(early_solution_)) {
    const bool denied = earlySolutionDeniesResult();
    if (denied || modelstatus_ == HighsModelStatus::kUnknown) {
      useSolution(early_solution_);
      havesolution = feasible = true;
      modelstatus_ = HighsModelStatus::kUnknown;
      primal_bound_ = solution_objective_;
      dual_bound_ = denied ? -sense * kHighsInf
                           : sense * std::min(sense * dual_bound_,
                                              sense * primal_bound_);
    }
  }

  // A solution without a price has bounded nothing in the search, because no
  // real point with its integers is known. It is returned, but it is no bound
  if (feasible && !submip && modelstatus_ != HighsModelStatus::kOptimal &&
      mipdata_->roomPrice(solution_) == kHighsInf)
    primal_bound_ = sense * kHighsInf;

  // A limit has stopped the first solve, so no other follows that has the
  // values it left out. Its bound may not hold for the model
  if (!submip && boundLacksTerms() && !droppedTermsCanCount())
    dual_bound_ = -sense * kHighsInf;
  // The same holds for a bound that doesn't count rounded coefficients. No
  // solve follows that settles it: one without presolve has the same proofs
  if (!submip && modelstatus_ != HighsModelStatus::kOptimal &&
      modelstatus_ != HighsModelStatus::kInfeasible &&
      modelstatus_ != HighsModelStatus::kUnbounded &&
      modelstatus_ != HighsModelStatus::kUnboundedOrInfeasible)
    dual_bound_ = sense * std::min(sense * dual_bound_, boundInDoubt());

  // An LP without bound does not show whether presolve, which found the MIP
  // infeasible, or a solution within the tolerances is right
  if (was_infeasible_ && modelstatus_ == HighsModelStatus::kUnbounded)
    modelstatus_ = HighsModelStatus::kUnboundedOrInfeasible;

  profiling_->stop(kPostsolveTime);
  timer_.stop();

  computeGap();

  //
  if (options_mip_->output_flag) {
    // solutionstatus is only used in solvingReport, but depends on
    // values of havesolution and feasible that are local to
    // HighsMipSolver::cleanupSolve
    const std::string solutionstatus =
        havesolution ? (feasible ? "feasible" : "infeasible") : "-";
    solvingReport(solutionstatus);
    mipdata_->telemetry.log(options_mip_->log_options);
  }

  assert(modelstatus_ != HighsModelStatus::kNotset);

  // The early search can have reported a solution that is better than this one
  // by the gap or the tolerance. The last one reported is the one returned
  if (modelstatus_ == HighsModelStatus::kOptimal && haveFeasibleSolution() &&
      isBetter(early_solution_) && !resultInDoubt()) {
    reported_objective_ = solution_objective_;
    mipdata_->reportImprovingSolution(solution_objective_, solution_);
  }

  if (improving_solution_file_ != nullptr) fclose(improving_solution_file_);
}

void HighsMipSolver::computeGap() {
  gap_ = fabs(primal_bound_ - dual_bound_);
  if (primal_bound_ == 0.0)
    gap_ = dual_bound_ == 0.0 ? 0.0 : kHighsInf;
  else if (std::fabs(primal_bound_) != kHighsInf)
    gap_ = fabs(primal_bound_ - dual_bound_) / fabs(primal_bound_);
  else
    gap_ = kHighsInf;
}

void HighsMipSolver::returnAfterException() {
  // The exception can have left mipdata_ halfway through any change, so take
  // no bound from it: the incumbent in the original space and
  // global_lower_bound_ are right at all times
  const double tolerance = options_mip_->mip_feasibility_tolerance;
  if (solution_objective_ != kHighsInf &&
      !(bound_violation_ <= tolerance && integrality_violation_ <= tolerance &&
        row_violation_ <= tolerance))
    solution_objective_ = kHighsInf;

  const double sense = static_cast<double>(orig_model_->sense_);
  primal_bound_ = solution_objective_ != kHighsInf ? sense * solution_objective_
                                                   : kHighsInf;
  dual_bound_ = std::min(global_lower_bound_, primal_bound_);
  // As in cleanupSolve, the model may have solutions where presolve led to one
  // that was dropped
  if (mipdata_ && options_mip_->presolve != kHighsOffString)
    dual_bound_ = std::min(dual_bound_, mipdata_->dropped_objective);
  if (mipdata_ && boundLacksTerms()) dual_bound_ = -kHighsInf;
  if (mipdata_) dual_bound_ = std::min(dual_bound_, boundInDoubt());
  if (orig_model_->sense_ == ObjSense::kMaximize) {
    dual_bound_ = -dual_bound_;
    primal_bound_ = -primal_bound_;
  }
  computeGap();

  node_count_ = mipdata_ ? mipdata_->num_nodes : 0;
  total_lp_iterations_ = mipdata_ ? mipdata_->total_lp_iterations : 0;
  discarded_nodes_ = mipdata_ ? mipdata_->discarded_nodes : 0;
  discarded_lp_iterations_ = mipdata_ ? mipdata_->discarded_lp_iterations : 0;
  discarded_heuristic_lp_iterations_ =
      mipdata_ ? mipdata_->discarded_heuristic_lp_iterations : 0;
  discarded_sepa_lp_iterations_ =
      mipdata_ ? mipdata_->discarded_sepa_lp_iterations : 0;
  primal_dual_integral_ = mipdata_ ? mipdata_->primal_dual_integral.value : 0;

  // Waits for the search beside presolve, and drops its solution
  early_search_.reset();
  tree_search_.reset();
  // Returning the solution allocates
  mipdata_.reset();
}

void HighsMipSolver::solvingReport(const std::string& solutionstatus) const {
  std::array<char, 128> gapString =
      getGapString(gap_, primal_bound_, options_mip_);

  bool timeless_log = options_mip_->timeless_log;
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "\nSolving report\n");
  if (this->orig_model_->model_name_.length())
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Model             %s\n",
                 this->orig_model_->model_name_.c_str());
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Status            %s\n",
               utilModelStatusToString(modelstatus_).c_str());
  if (modelstatus_ != HighsModelStatus::kSolveError &&
      modelstatus_ != HighsModelStatus::kMemoryLimit &&
      modelstatus_ != HighsModelStatus::kPresolveError) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Primal bound      %.12g\n"
                 "  Dual bound        %.12g\n"
                 "  Gap               %s\n",
                 primal_bound_, dual_bound_, gapString.data());
    if (!timeless_log)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "  P-D integral      %.2f\n",
                   mipdata_->primal_dual_integral.value);
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Solution status   %s\n", solutionstatus.c_str());
  if (solutionstatus != "-") {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "                    %.12g (objective)\n",
                 solution_objective_);
    if (bound_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (variable bound violation)\n",
                   bound_violation_);
    if (row_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (constraint bound violation)\n",
                   row_violation_);
    if (integrality_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (integrality violation)\n",
                   integrality_violation_);
  }
  if (!timeless_log) {
    auto callRecord = [&](HighsInt clock) {
      double mip_time = profiling_->read(clock, kMipRecord);
      double submip_time = profiling_->read(clock, kSubMipRecord);
      HighsInt mip_calls = profiling_->numCall(clock, kMipRecord);
      HighsInt submip_calls = profiling_->numCall(clock, kSubMipRecord);
      double total_time = mip_time + submip_time;
      // Only log postsolve if it's written as nonzero
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.2f (%s)\n", total_time,
                   profiling_->name[clock].c_str());
      if (mip_calls > 1 || submip_calls > 0) {
        highsLogUser(
            options_mip_->log_options, HighsLogType::kInfo,
            "                        MIP    time [calls] = %.2f [%d]\n",
            mip_time, int(mip_calls));
        if (submip_calls > 0)
          highsLogUser(
              options_mip_->log_options, HighsLogType::kInfo,
              "                        subMIP time [calls] = %.2f [%d]\n",
              submip_time, int(submip_calls));
      }
    };
    double total = timer_.read();
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Timing            %.2f\n", total);
    callRecord(kPresolveTime);
    callRecord(kSolveTime);
    callRecord(kPostsolveTime);
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Max sub-MIP depth %d\n"
               "  Nodes             %llu\n",
               int(max_submip_level), (long long unsigned)mipdata_->num_nodes);
  if (mipdata_->total_repair_lp) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Repair LPs        %llu (%llu feasible; %llu iterations)\n",
                 (long long unsigned)mipdata_->total_repair_lp,
                 (long long unsigned)mipdata_->total_repair_lp_feasible,
                 (long long unsigned)mipdata_->total_repair_lp_iterations);
  } else {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Repair LPs        0\n");
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  LP iterations     %llu\n",
               (long long unsigned)mipdata_->total_lp_iterations);
  if (mipdata_->total_lp_iterations)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "                    %llu (strong br.)\n"
                 "                    %llu (separation)\n"
                 "                    %llu (heuristics)\n",
                 (long long unsigned)mipdata_->sb_lp_iterations,
                 (long long unsigned)mipdata_->sepa_lp_iterations,
                 (long long unsigned)mipdata_->heuristic_lp_iterations);
}

// Only called in Highs::runPresolve and infeasibleInDoubt
void HighsMipSolver::runMipPresolve(const HighsInt presolve_reduction_limit) {
  // No second solve follows that could put the values back
  keeps_small_terms_ = true;
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  mipdata_->init();
  presolveKeepingSymmetry(presolve_reduction_limit);
}

void HighsMipSolver::presolveKeepingSymmetry(
    const HighsInt presolve_reduction_limit) {
  if (mipdata_->runMipPresolve(presolve_reduction_limit)) return;
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "Aggregator loses the symmetry of the model: presolving again "
               "without it\n");
  // Presolve changes the model, clique table, implications and domain, so
  // start from the original model with new data
  model_ = orig_model_;
  const bool merge_columns = mipdata_->mergeColumns;
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  mipdata_->init();
  mipdata_->aggregatorLosesSymmetry = true;
  mipdata_->mergeColumns = merge_columns;
  mipdata_->runMipPresolve(presolve_reduction_limit);
}

const HighsLp& HighsMipSolver::getPresolvedModel() const {
  return mipdata_->presolvedModel;
}

HighsPresolveStatus HighsMipSolver::getPresolveStatus() const {
  return mipdata_->presolve_status;
}

presolve::HighsPostsolveStack HighsMipSolver::getPostsolveStack() const {
  return mipdata_->postSolveStack;
}

void HighsMipSolver::callbackGetCutPool() const {
  assert(callback_->user_callback);
  assert(callback_->callbackActive(kCallbackMipGetCutPool));
  callback_->clearHighsCallbackOutput();
  HighsCallbackOutput& data_out = callback_->data_out;

  HighsSparseMatrix cut_matrix;
  mipdata_->getLp().getCutPool(data_out.cutpool_num_col,
                               data_out.cutpool_num_cut, data_out.cutpool_lower,
                               data_out.cutpool_upper, cut_matrix);

  // take ownership
  data_out.cutpool_start = std::move(cut_matrix.start_);
  data_out.cutpool_index = std::move(cut_matrix.index_);
  data_out.cutpool_value = std::move(cut_matrix.value_);

  const bool interrupt = mipdata_->interruptFromCallbackWithData(
      kCallbackMipGetCutPool, solution_objective_, "MIP cut pool");
  assert(!interrupt);
}

std::array<char, 128> getGapString(const double gap_,
                                   const double primal_bound_,
                                   const HighsOptions* options_mip_) {
  std::array<char, 128> gapString = {};
  if (gap_ == kHighsInf)
    std::strcpy(gapString.data(), "inf");
  else {
    auto gapValString = highsGapToString(gap_);
    double gapTol = options_mip_->mip_rel_gap;

    if (options_mip_->mip_abs_gap > options_mip_->mip_feasibility_tolerance) {
      gapTol = primal_bound_ == 0.0
                   ? kHighsInf
                   : std::max(gapTol,
                              options_mip_->mip_abs_gap / fabs(primal_bound_));
    }

    if (gapTol == 0.0)
      std::snprintf(gapString.data(), gapString.size(), "%s%%",
                    gapValString.data());
    else if (gapTol != kHighsInf) {
      auto gapTolString = highsGapToString(gapTol);
      std::snprintf(gapString.data(), gapString.size(),
                    "%s%% (tolerance: %s%%)", gapValString.data(),
                    gapTolString.data());
    } else
      std::snprintf(gapString.data(), gapString.size(), "%s%% (tolerance: inf)",
                    gapValString.data());
  }

  return gapString;
}

bool HighsMipSolver::solutionFeasible(const HighsLp* lp,
                                      const std::vector<double>& col_value,
                                      const std::vector<double>* pass_row_value,
                                      MipViolation& violation,
                                      HighsCDouble& obj) const {
  violation.clear();
  double& bound_violation = violation.bound_violation;
  double& integrality_violation = violation.integrality_violation;
  double& row_violation = violation.row_violation;
  HighsInt& num_bound_violations = violation.num_bound_violations;
  HighsInt& num_integrality_violations = violation.num_integrality_violations;
  HighsInt& num_row_violations = violation.num_row_violations;
  HighsInt& col_of_max_bound_violation = violation.col_of_max_bound_violation;
  HighsInt& col_of_max_integrality_violation =
      violation.col_of_max_integrality_violation;
  HighsInt& row_of_max_row_violation = violation.row_of_max_row_violation;
  assert(bound_violation == 0);
  assert(integrality_violation == 0);
  assert(row_violation == 0);
  assert(num_bound_violations == 0);
  assert(num_integrality_violations == 0);
  assert(num_row_violations == 0);
  assert(col_of_max_bound_violation == -1);
  assert(col_of_max_integrality_violation == -1);
  assert(row_of_max_row_violation == -1);
  const double mip_feasibility_tolerance =
      options_mip_->mip_feasibility_tolerance;

  obj = lp->offset_;

  if (kAllowDeveloperAssert)
    assert(col_value.size() == static_cast<size_t>(lp->num_col_));

  // Lambda to update violation record
  auto updateViolation = [&](double v, HighsInt index, HighsInt& num,
                             double& max_v, HighsInt& max_index) {
    if (v <= 0) return;
    if (v > mip_feasibility_tolerance) num++;
    if (v > max_v) {
      max_v = v;
      max_index = index;
    }
  };

  auto updatePrimalViolation = [&](double value, double lower, double upper,
                                   HighsInt index, HighsInt& num, double& max_v,
                                   HighsInt& max_index) {
    double primal_infeasibility;
    if (!std::isfinite(value)) {
      primal_infeasibility = kHighsInf;
    } else if (value < lower - mip_feasibility_tolerance) {
      primal_infeasibility = lower - value;
    } else if (value > upper + mip_feasibility_tolerance) {
      primal_infeasibility = value - upper;
    } else {
      return;
    }
    updateViolation(primal_infeasibility, index, num, max_v, max_index);
  };

  auto updatePrimalViolationCol = [&](double value, HighsInt index) {
    updatePrimalViolation(value, lp->col_lower_[index], lp->col_upper_[index],
                          index, num_bound_violations, bound_violation,
                          col_of_max_bound_violation);
  };

  auto updatePrimalViolationRow = [&](double value, HighsInt index) {
    updatePrimalViolation(value, lp->row_lower_[index], lp->row_upper_[index],
                          index, num_row_violations, row_violation,
                          row_of_max_row_violation);
  };

  // Check column integrality and feasibility
  for (HighsInt i = 0; i != lp->num_col_; ++i) {
    const double value = col_value[i];
    obj += static_cast<HighsCDouble>(lp->col_cost_[i]) * value;
    if (lp->integrality_[i] == HighsVarType::kInteger)
      updateViolation(fractionality(value), i, num_integrality_violations,
                      integrality_violation, col_of_max_integrality_violation);
    updatePrimalViolationCol(value, i);
  }

  // The values can be finite and the objective not. It can't be compared with
  // that of another solution or with a bound then
  if (!std::isfinite(static_cast<double>(obj)))
    updateViolation(kHighsInf, -1, num_bound_violations, bound_violation,
                    col_of_max_bound_violation);

  // Check row feasibility if there is a positive number of rows
  //
  // If there are no rows and pass_row_value is nullptr, then
  // row_value_p is also nullptr since row_value is not resized
  if (lp->num_row_ > 0) {
    std::vector<double> row_value;
    if (pass_row_value) {
      if (kAllowDeveloperAssert)
        assert((*pass_row_value).size() == static_cast<size_t>(lp->num_row_));
    } else {
      calculateRowValuesQuad(*lp, col_value, row_value);
    }
    const double* row_value_p =
        pass_row_value ? (*pass_row_value).data() : row_value.data();
    assert(row_value_p);

    std::vector<double> rounding_errors;
    for (HighsInt i = 0; i != lp->num_row_; ++i)
      if (!mipRowFeasible(*lp, col_value, i, row_value_p[i],
                          mip_feasibility_tolerance, rounding_errors))
        updatePrimalViolationRow(row_value_p[i], i);
  }

  const bool feasible = bound_violation <= mip_feasibility_tolerance &&
                        integrality_violation <= mip_feasibility_tolerance &&
                        row_violation <= mip_feasibility_tolerance;
  return feasible;
}

std::vector<HighsModelStatus> HighsMipSolver::initialiseTerminatorRecord(
    HighsInt num_instance) const {
  std::vector<HighsModelStatus> record(num_instance, HighsModelStatus::kNotset);
  return record;
}

void HighsMipSolver::initialiseTerminator(HighsInt num_instance_,
                                          HighsInt my_instance_,
                                          HighsModelStatus* record_) {
  this->termination_status_ = HighsModelStatus::kNotset;
  this->terminator_.clear();
  this->terminator_.initialise(num_instance_, my_instance_, record_);
}

void HighsMipSolver::initialiseTerminator(const HighsMipSolver& mip_solver) {
  this->terminator_.clear();
  if (!mip_solver.mipdata_->terminatorActive()) return;
  assert(mip_solver.mipdata_->terminatorConcurrency() > 0);
  this->initialiseTerminator(mip_solver.mipdata_->terminatorConcurrency(),
                             mip_solver.mipdata_->terminatorMyInstance(),
                             mip_solver.terminator_.record);
}

void HighsMipSolver::setParallelLock(bool lock) const {
  if (!mipdata_->hasMultipleWorkers()) return;
  mipdata_->parallel_lock = lock;
  for (HighsConflictPool& conflictpool : mipdata_->conflictpools) {
    conflictpool.setAgeLock(lock);
  }
}

void HighsMipSolver::setProfiling(HighsProfiling* profiling) {
  assert(profiling);
  this->profiling_ = profiling;
}

void MipViolation::clear() {
  this->bound_violation = 0;
  this->integrality_violation = 0;
  this->row_violation = 0;
  this->num_bound_violations = 0;
  this->num_integrality_violations = 0;
  this->num_row_violations = 0;
  this->col_of_max_bound_violation = -1;
  this->col_of_max_integrality_violation = -1;
  this->row_of_max_row_violation = -1;
}

void MipViolation::copy(double& bound_violation_, double& row_violation_,
                        double& integrality_violation_) const {
  bound_violation_ = this->bound_violation;
  row_violation_ = this->row_violation;
  integrality_violation_ = this->integrality_violation;
}

void MipViolation::log(const HighsLogOptions& log_options,
                       const double objective_value,
                       const std::string& source) const {
  if (*(log_options.log_dev_level) > 0) {
    highsLogDev(log_options, HighsLogType::kWarning,
                "%s with objective %g has untransformed violations:\n",
                source.c_str(), objective_value);
    if (this->num_bound_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   variable bound   (%d) with max of %.4g in column %d\n",
                  int(this->num_bound_violations), this->bound_violation,
                  int(this->col_of_max_bound_violation));
    if (this->num_row_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   constraint bound (%d) with max of %.4g in row %d\n",
                  int(this->num_row_violations), this->row_violation,
                  int(this->row_of_max_row_violation));
    if (this->num_integrality_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   integrality      (%d) with max of %.4g in column %d\n",
                  int(this->num_integrality_violations),
                  this->integrality_violation,
                  int(this->col_of_max_integrality_violation));
  } else {
    highsLogUser(
        log_options, HighsLogType::kWarning,
        "%s with objective %g has untransformed violations: "
        "variable bound = %.4g; constraint bound = %.4g; integrality = %.4g\n",
        source.c_str(), objective_value, this->bound_violation,
        this->row_violation, this->integrality_violation);
  }
}
