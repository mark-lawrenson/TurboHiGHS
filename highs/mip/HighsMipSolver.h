/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef MIP_HIGHS_MIP_SOLVER_H_
#define MIP_HIGHS_MIP_SOLVER_H_

#include <algorithm>
#include <limits>
#include <memory>

#include "Highs.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsOptions.h"
#include "mip/HighsEarlySearch.h"
#include "mip/HighsIndependentParts.h"
#include "parallel/HighsParallel.h"

struct HighsMipSolverData;
class HighsCutPool;
struct HighsPseudocostInitialization;
class HighsCliqueTable;
class HighsImplications;
class HighsCutLog;
class HighsSearchPolicy;
class HighsTreeSearch;

struct HighsTerminator {
  HighsInt num_instance;
  HighsInt my_instance;
  HighsModelStatus* record;
  void clear();
  void initialise(HighsInt num_instance_, HighsInt my_instance_,
                  HighsModelStatus* record_);
  HighsInt concurrency() const;
  void terminate();
  bool terminated() const;
  HighsModelStatus terminationStatus() const;
  void report(const HighsLogOptions& log_options) const;
};

struct MipViolation {
  double bound_violation;
  double integrality_violation;
  double row_violation;
  HighsInt num_bound_violations;
  HighsInt num_integrality_violations;
  HighsInt num_row_violations;
  HighsInt col_of_max_bound_violation;
  HighsInt col_of_max_integrality_violation;
  HighsInt row_of_max_row_violation;
  void clear();
  void copy(double& bound_violation_, double& row_violation_,
            double& integrality_violation_) const;
  void log(const HighsLogOptions& log_options, const double objective_value,
           const std::string& source) const;
};

class HighsMipSolver {
 public:
  HighsCallback* callback_;
  const HighsOptions* options_mip_;
  const HighsLp* model_;
  const HighsLp* orig_model_;
  HighsModelStatus modelstatus_;
  std::vector<double> solution_;
  double solution_objective_;
  double bound_violation_;
  double integrality_violation_;
  double row_violation_;
  // The best lower bound proven for the whole problem, with the offset of the
  // model it was proven on. mipdata_->lower_bound is that of the current model,
  // and a restart shifts it while presolve changes the model
  double global_lower_bound_;
  // The following are only to return data to HiGHS, and are set in
  // HighsMipSolver::cleanupSolve, or in returnAfterException
  double dual_bound_;
  double primal_bound_;
  double gap_;
  int64_t node_count_;
  int64_t total_lp_iterations_;
  int64_t discarded_nodes_;
  int64_t discarded_lp_iterations_;
  int64_t discarded_heuristic_lp_iterations_;
  int64_t discarded_sepa_lp_iterations_;
  double primal_dual_integral_;

  FILE* improving_solution_file_;
  std::shared_ptr<HighsCutLog> cut_log_;  // or null
  std::vector<HighsObjectiveSolution> saved_objective_and_solution_;

  bool submip;
  HighsInt submip_level;
  HighsInt max_submip_level;
  const HighsBasis* rootbasis;
  const HighsPseudocostInitialization* pscostinit;
  const HighsCliqueTable* clqtableinit;
  const HighsImplications* implicinit;
  // Changes decisions of the search, or nullptr
  const HighsSearchPolicy* search_policy;
  // The reduced model that this model is a part of, or nullptr: see solveParts
  struct Whole {
    const HighsMipSolverData& mipdata;
    const HighsIndependentParts& parts;
    HighsInt part;
    // The rows of the part there
    std::vector<HighsInt> rows;
    // What the costs there are multiplied with in the part
    double cost_scale;

    // The row of the part that is this row there, or -1
    HighsInt rowInPart(const HighsInt row) const {
      const auto it = std::lower_bound(rows.begin(), rows.end(), row);
      return it != rows.end() && *it == row ? HighsInt(it - rows.begin()) : -1;
    }
  };
  const Whole* whole_ = nullptr;

  std::unique_ptr<HighsMipSolverData> mipdata_;
  std::unique_ptr<HighsTreeSearch> tree_search_;

  HighsModelStatus termination_status_;
  HighsTerminator terminator_;

  // With again, continue the time and counts of the last run, and start from
  // its solution if that is feasible. Unless the last run ended with an error,
  // give up after 100 nodes, or as many as it took if that is more, without a
  // better solution. The model status is then kUnknown
  void run(const bool again = false);

  // The parts of run() after presolve. solveRoot() returns false if the solve
  // ends there
  bool solveRoot();
  void searchTree();
  // Runs again from the original model, with the solution and the bound so far
  void startOver();
  // The heuristics that need no LP. Returns false, with a model status, if they
  // find the model infeasible
  bool runStartHeuristics();

  // Once a solve has taken this many LP iterations, it stops before the next
  // round of its tree search, and run() or resume() returns without a result.
  // resume() goes on from there as if nothing had been in between
  int64_t pause_at_ = std::numeric_limits<int64_t>::max();
  bool paused_ = false;
  bool isTimeToPause() const;
  void resume();

  // Sets the data to return to HiGHS after an exception ended run(), and frees
  // the memory of the solve. Allocates nothing
  void returnAfterException();

  HighsInt numCol() const { return model_->num_col_; }

  HighsInt numRow() const { return model_->num_row_; }

  HighsInt numNonzero() const { return model_->a_matrix_.numNz(); }

  const double* colCost() const { return model_->col_cost_.data(); }

  double colCost(HighsInt col) const { return model_->col_cost_[col]; }

  const double* rowLower() const { return model_->row_lower_.data(); }

  double rowLower(HighsInt col) const { return model_->row_lower_[col]; }

  const double* rowUpper() const { return model_->row_upper_.data(); }

  double rowUpper(HighsInt col) const { return model_->row_upper_[col]; }

  const HighsVarType* variableType() const {
    return model_->integrality_.data();
  }

  HighsVarType variableType(HighsInt col) const {
    return model_->integrality_[col];
  }

  // Sets gap_ from primal_bound_ and dual_bound_
  void computeGap();

  bool isColIntegral(const HighsInt col) const {
    return variableType(col) != HighsVarType::kContinuous;
  }

  bool isColInteger(const HighsInt col) const {
    return variableType(col) == HighsVarType::kInteger;
  }

  bool isColContinuous(const HighsInt col) const {
    return variableType(col) == HighsVarType::kContinuous;
  }

  HighsMipSolver(HighsCallback& callback, const HighsOptions& options,
                 const HighsLp& lp, const HighsSolution& solution,
                 bool submip = false, HighsInt submip_level = 0);

  ~HighsMipSolver();

  void setModel(const HighsLp& model) {
    model_ = &model;
    solution_objective_ = kHighsInf;
  }

  mutable HighsTimer timer_;
  HighsProfiling* profiling_ = nullptr;
  std::unique_ptr<HighsEarlySearch> early_search_;
  // Objective of the last improving solution that was reported
  double reported_objective_ = kHighsInf;
  // Whether the MIP is solved again without presolve
  bool solves_again_ = false;
  // Whether the solve before that one ended with "Infeasible"
  bool was_infeasible_ = false;
  // Whether the search ends here, to start again from the original model with
  // the solution that it has: see HighsMipSolverData::shouldStartOver()
  bool starts_over_ = false;
  // Whether presolve keeps the small matrix values that the first solve drops
  bool keeps_small_terms_ = false;
  // The number of nodes at which a repeated solve ends without a result. The
  // small matrix values can make the search endless
  int64_t node_budget_ = std::numeric_limits<int64_t>::max();

  // The best solution of the search beside presolve. The MIP search never sees
  // it: see HighsEarlySearch
  HighsEarlySolution early_solution_;
  // The solution that a repeated solve has from the one before
  HighsEarlySolution start_solution_;
  // Whether that solve ended with it as the optimum
  bool start_was_optimal_ = false;
  // Whether this solve claims that the MIP has no solution, although it has
  // that
  bool denies_start_solution_ = false;
  // Reports a new solution of the search beside presolve to the user. For the
  // main thread
  void reportEarlySolution();
  // Ends the search beside presolve and reports what it found last
  void endEarlySearch();
  // Whether the solution is better than the incumbent
  bool isBetter(const HighsEarlySolution& solution) const;
  // Whether it shows that the model status is wrong
  bool earlySolutionDeniesResult() const;
  // Makes the solution the incumbent in the original space
  void useSolution(const HighsEarlySolution& solution);

  void cleanupSolve();
  // Whether the user has set a limit or a callback for the search as a whole,
  // or switched on a plug-in that needs the whole model
  bool limitsWholeModel() const;
  // Solves the reduced model in a small tree before the root node, if that ends
  // within its limit. Otherwise returns false, and nothing has changed
  bool solveSmallTree();
  // Solves each of the independent parts of the reduced model alone, if none
  // has more than half of the columns. Returns false if the search has to solve
  // the model as a whole
  bool solveParts();
  // Whether there is a solution, and it does not violate the model
  bool haveFeasibleSolution() const;
  // The status of a model whose LP relaxation has a ray that improves the
  // objective
  HighsModelStatus statusWithRay() const;
  // Whether a solution of the reduced model that violates the model was
  // dropped, although it is better than the incumbent by more than the gap
  bool droppedBetterSolution() const;
  // Whether the search has given up a node without a proof, and a solution
  // there can be better than the incumbent by more than the gap
  bool gaveUpBetterNode() const;
  // Whether such a node, or such a solution, leaves the result in doubt. An
  // error is in doubt even if the dropped solution is no better
  bool resultInDoubt() const;
  // Whether presolve dropped small matrix values of columns without a bound.
  // The model can have better solutions with them than the bound allows
  bool boundLacksTerms() const;
  // If an integer column without a bound has a coefficient that was rounded on
  // reading, then the proofs of the search can cut off a solution of the file,
  // and a bound from them is in doubt. Returns what the bounds of the columns
  // alone say about the objective to minimize then, and infinity otherwise
  double boundInDoubt() const;
  // Whether the result must not stand because presolve dropped small matrix
  // values of columns without a bound. However small such a term is, it can
  // decide the value of an integer column, or move a column whose coefficient
  // is small as well
  bool droppedTermsCanCount() const;
  // Whether presolve found the model infeasible, or the search did after
  // presolve left a side whose error moves the row or a column by more than the
  // feasibility tolerance, but that can be a rounding error: there is a feasible
  // solution, or presolve does not find the model infeasible with 100 times the
  // tolerance, and at least 1e-4
  bool infeasibleInDoubt() const;
  void solvingReport(const std::string& solutionstatus) const;

  void runMipPresolve(const HighsInt presolve_reduction_limit);

  // presolves, again without the aggregator if that loses the symmetry
  void presolveKeepingSymmetry(const HighsInt presolve_reduction_limit);
  const HighsLp& getPresolvedModel() const;
  HighsPresolveStatus getPresolveStatus() const;
  presolve::HighsPostsolveStack getPostsolveStack() const;

  void callbackGetCutPool() const;
  bool solutionFeasible(const HighsLp* lp, const std::vector<double>& col_value,
                        const std::vector<double>* pass_row_value,
                        MipViolation& violation, HighsCDouble& obj) const;

  std::vector<HighsModelStatus> initialiseTerminatorRecord(
      HighsInt num_instance) const;
  void initialiseTerminator(HighsInt num_instance_ = 0,
                            HighsInt my_instance_ = kNoThreadInstance,
                            HighsModelStatus* record_ = nullptr);
  void initialiseTerminator(const HighsMipSolver& mip_solver);
  bool terminate() const {
    return this->termination_status_ != HighsModelStatus::kNotset;
  }
  HighsModelStatus terminationStatus() const {
    return this->termination_status_;
  }
  void setParallelLock(bool lock) const;
  void setProfiling(HighsProfiling* profiling);
  HighsInt getMaxNumWorkers() const {
    if (options_mip_->parallel == kHighsOffString || submip) {
      return 1;
    }
    return highs::parallel::num_threads();
  }
  // Whether tasks of the deterministic search can wait for each other, because
  // each of them gets a thread of its own: no other task may be open in the
  // scheduler, which holds when its first thread is here with no open task
  bool ownThreads() const {
    return !submip && !options_mip_->mip_opportunistic_search &&
           !options_mip_->mip_search_simulate_concurrency &&
           highs::parallel::thread_num() == 0 &&
           HighsTaskExecutor::getThisWorkerDeque()->getCurrentHead() == 0;
  }
  // Whether this thread does the work of all threads of the deterministic
  // search, one after the other. Nothing may then wait for another thread
  bool simulatesThreads() const {
    return !submip && !options_mip_->mip_opportunistic_search &&
           options_mip_->mip_search_simulate_concurrency;
  }
};

// Whether the bounds that the rows imply leave no point, even if each row, each
// bound and each integer value may be missed by the tolerance
bool propagationProvesInfeasible(const HighsLp& lp, double tolerance);

std::array<char, 128> getGapString(const double gap_,
                                   const double primal_bound_,
                                   const HighsOptions* options_mip_);
#endif
