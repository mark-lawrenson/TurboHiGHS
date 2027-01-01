/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#ifndef HIGHS_MIP_SOLVER_DATA_H_
#define HIGHS_MIP_SOLVER_DATA_H_

#include <atomic>
#include <vector>

#include "mip/HighsCliqueTable.h"
#include "mip/HighsConflictPool.h"
#include "mip/HighsCutPool.h"
#include "mip/HighsDebugSol.h"
#include "mip/HighsDomain.h"
#include "mip/HighsImplications.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsNodeQueue.h"
#include "mip/HighsObjectiveFunction.h"
#include "mip/HighsPrimalHeuristics.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRedcostFixing.h"
#include "mip/HighsSearch.h"
#include "mip/HighsSearchControl.h"
#include "mip/HighsSeparation.h"
#include "mip/HighsWorkClock.h"
#include "parallel/HighsParallel.h"
#include "presolve/HighsPostsolveStack.h"
#include "presolve/HighsSymmetry.h"
#include "util/HighsTimer.h"

struct HighsPrimaDualIntegral {
  double value;
  double prev_lb;
  double prev_ub;
  double prev_gap;
  double prev_time;
  void initialise();
};

enum MipSolutionSource : int {
  kSolutionSourceNone = -1,
  kSolutionSourceMin = kSolutionSourceNone,
  //  kSolutionSourceInitial, // 0
  kSolutionSourceBranching,           // B
  kSolutionSourceCentralRounding,     // C
  kSolutionSourceFeasibilityPump,     // F
  kSolutionSourceHeuristic,           // H
  kSolutionSourceShifting,            // I
  kSolutionSourceFeasibilityJump,     // J
  kSolutionSourceSubMip,              // L
  kSolutionSourceEmptyMip,            // P
  kSolutionSourceRandomizedRounding,  // R
  kSolutionSourceSolveLp,             // S
  kSolutionSourceEvaluateNode,        // T
  kSolutionSourceUnbounded,           // U
  kSolutionSourceUserSolution,        // X
  kSolutionSourceHighsSolution,       // Y
  kSolutionSourceZiRound,             // Z
  kSolutionSourceTrivialL,            // l
  kSolutionSourceTrivialP,            // p
  kSolutionSourceTrivialU,            // u
  kSolutionSourceTrivialZ,            // z
  kSolutionSourceCleanup,
  kSolutionSourceCount
};

class HighsLanes;
class HighsTrialHelpers;

// The rounding errors of a sum in extended precision, for each of its terms and
// as a part of their size. The remainders of a file have errors like that too
const double kFilePrecision = 64 * kHighsMacheps * kHighsMacheps;

struct HighsMipSolverData {
  HighsMipSolver& mipsolver;

  std::deque<HighsLpRelaxation> lps;
  std::deque<HighsCutPool> cutpools;
  std::deque<HighsConflictPool> conflictpools;
  std::deque<HighsDomain> domains;
  std::deque<HighsPseudocost> pseudocosts;
  std::deque<HighsMipWorker> workers;
  // What threads do while the root or a round has no work for them, or nothing
  std::shared_ptr<HighsLanes> lanes;
  // and the threads that then solve trials of strong branching for the others
  std::shared_ptr<HighsTrialHelpers> trialHelpers;
  bool parallel_lock;
  std::atomic<int64_t> worker_clock_stop;
  // Set when the search finds a node whose integer columns are all fixed
  // and whose LP is unbounded at a feasible point: the MIP is unbounded
  std::atomic<bool> unbounded_node_found;

  HighsPrimalHeuristics heuristics;
  HighsCliqueTable cliquetable;
  HighsImplications implications;
  HighsRedcostFixing redcostfixing;
  HighsObjectiveFunction objectiveFunction;
  presolve::HighsPostsolveStack postSolveStack;
  HighsPresolveStatus presolve_status;
  HighsLp presolvedModel;
  bool cliquesExtracted;
  bool rowMatrixSet;
  bool analyticCenterComputed;
  HighsModelStatus analyticCenterStatus;
  bool detectSymmetries;
  // set when presolve found that the aggregator loses the symmetry of the
  // model, and keeps the aggregator off, also after restarts
  bool aggregatorLosesSymmetry = false;
  // whether presolve may merge interchangeable columns: not in a sub-MIP, and
  // not in Highs::presolve, since dual values and a basis can't be postsolved
  bool mergeColumns = false;
  HighsInt numRestarts;
  HighsInt numRestartsRoot;
  HighsInt numCliqueEntriesAfterPresolve;
  HighsInt numCliqueEntriesAfterFirstPresolve;

  std::vector<HighsInt> ARstart_;
  std::vector<HighsInt> ARindex_;
  std::vector<double> ARvalue_;
  std::vector<double> maxAbsRowCoef;
  // The largest side that each row of the model has had in presolve, or before
  // it if the row has a range that is not integral. Sides can almost cancel, and
  // then only this tells how large their rounding error is
  std::vector<double> rowMagnitude;
  // The same without the errors of the coefficients that presolve has changed,
  // and the largest of these errors in each row, relative to the coefficient.
  // Domain propagation multiplies it by the terms at the bounds that it uses,
  // since a column at zero has no error
  std::vector<double> rowSideMagnitude;
  std::vector<double> rowCoefError;
  // How far each row can be off because presolve has rounded a coefficient that
  // it computed. Only the doubt about an infeasible model reads it: the search
  // takes such a coefficient like one of the model
  std::vector<double> rowRounding;
  // Whether presolve has scaled a column without a bound, so that a step of it
  // is another one in the model that was read
  bool scaledUnboundedCol = false;
  // Whether presolve has found the model infeasible while it had a row like
  // that
  bool infeasibleByRounding = false;
  // How far presolve has scaled each row of the model down, see HPresolve
  std::vector<double> rowShrinkage;
  // Bound on the rounding error of each cost of the model, see HPresolve
  std::vector<double> costError;
  // The error of a cost itself. That of a cost that presolve hasn't changed is
  // one rounding
  double costRoundingError(size_t col) const;
  // For a presolve after a restart: rowMagnitude without what it has for the
  // errors of the column bounds, and those errors
  std::vector<double> presolveMagnitude;
  std::vector<double> colLowerError;
  std::vector<double> colUpperError;
  std::vector<double> colLowerValueError;
  std::vector<double> colUpperValueError;
  // Whether this model is a part of one, and was presolved with the rest of it
  // but not since
  bool isPresolvedPart() const {
    return mipsolver.whole_ != nullptr && numRestarts == 0;
  }
  // Whether presolve has worked on the model before. Its numbers have the
  // rounding errors above then, and its rows may have lost small terms
  bool presolvedBefore() const {
    return numRestarts != 0 || mipsolver.whole_ != nullptr;
  }
  std::vector<HighsBool> rowintegral;
  // The most that the numbers of the file can add to a row beyond those of the
  // model. It is zero after presolve
  std::vector<double> hiddenFraction;
  std::vector<HighsInt> uplocks;
  std::vector<HighsInt> downlocks;
  std::vector<HighsInt> integer_cols;
  std::vector<HighsInt> implint_cols;
  /// a column of a free step, turned such that a step increases it
  struct FreeShiftColumn {
    HighsInt col;
    double step;
    /// the global bound that ends the steps back, or -infinity. It is the one
    /// from before the search, as the solution that is kept depends on it
    double end;
    /// how many steps the column can be ahead of the first column of the step
    /// in a solution of the rows, at least and at most
    double minAhead;
    double maxAhead;
  };
  /// integral steps d with A d = 0 and c d = 0, over disjoint sets of columns
  std::vector<std::vector<FreeShiftColumn>> freeShifts;
  std::vector<HighsInt> integral_cols;
  std::vector<HighsInt> continuous_cols;

  HighsSymmetries symmetries;
  std::shared_ptr<const StabilizerOrbits> globalOrbits;

  double feastol;
  double epsilon;
  double heuristic_effort;
  int64_t dispfreq;
  std::vector<double> analyticCenter;
  std::vector<double> analyticCenterRowDual;
  std::vector<double> firstlpsol;
  std::vector<double> rootlpsol;
  double firstlpsolobj;
  HighsBasis firstrootbasis;
  // Sought by the first LP that needs it before there are workers, which only
  // read it
  HighsInnerDuals innerDuals;
  double rootlpsolobj;
  HighsInt numintegercols;
  HighsInt maxTreeSizeLog2;

  HighsCDouble pruned_treeweight;
  double avgrootlpiters;
  double disptime;
  double last_disptime;
  int64_t firstrootlpiters;
  int64_t num_nodes;
  int64_t num_leaves;
  int64_t num_leaves_before_run;
  int64_t num_nodes_before_run;
  int64_t total_repair_lp;
  int64_t total_repair_lp_feasible;
  int64_t total_repair_lp_iterations;
  int64_t total_lp_iterations;
  int64_t heuristic_lp_iterations;
  int64_t sepa_lp_iterations;
  int64_t sb_lp_iterations;
  int64_t total_lp_iterations_before_run;
  int64_t heuristic_lp_iterations_before_run;
  int64_t sepa_lp_iterations_before_run;
  int64_t sb_lp_iterations_before_run;
  // How many LP iterations outside the heuristics there must be before the root
  // looks for a proven solution in a sub-MIP again
  int64_t proven_sub_mip_lp_iterations;
  // Work cleared from the other workers when one ends the search early. It is
  // in none of the totals above, and no search decision may read it.
  int64_t discarded_nodes;
  int64_t discarded_lp_iterations;
  int64_t discarded_heuristic_lp_iterations;
  int64_t discarded_sepa_lp_iterations;
  int64_t num_disp_lines;

  HighsInt numImprovingSols;
  // Solutions of the reduced model that would improve on the incumbent, but
  // violate the model, or are clearly worse once that is repaired: their
  // number, and the best objective of one (including the offset)
  HighsInt numDroppedSols;
  double dropped_objective;
  // Matrix values of at most small_matrix_value that the first presolve dropped
  // although their columns lack a bound
  HighsInt numDroppedUnboundedTerms;
  // Whether the model has a bound that counts as infinite in the reduced model,
  // or the reduced model has a cost whose sign is in doubt. Then a ray of the
  // reduced model does not show that the model is unbounded
  bool droppedBound;
  // The least bound of the nodes that the search has given up without a proof
  // (including the offset). The lower bound never exceeds it
  double unproven_bound;
  double lower_bound;
  double upper_bound;
  double upper_limit;
  double optimality_limit;
  std::vector<double> incumbent;

  HighsNodeQueue nodequeue;

  HighsPrimaDualIntegral primal_dual_integral;

  HighsSearchTelemetry telemetry;

  HighsDebugSol debugSolution;

  HighsMipSolverData(HighsMipSolver& mipsolver);

  bool solutionRowFeasible(const std::vector<double>& solution) const;
  HighsModelStatus feasibilityJump();
  HighsModelStatus trivialHeuristics();

  // Passes an LP that is made from the MIP to a solver. False if it refuses it.
  // The solver can drop small coefficients. If relax is set, then the LP is a
  // relaxation without them: their rows have other sides than in the MIP
  bool passLp(HighsLp lp, Highs& solver, bool relax = true) const;
  // Solves an LP that is made from the model itself, not from the reduced one.
  // If there is no feasible point, and presolve or scaling can be the reason,
  // solves it again without them. Returns the number of simplex iterations
  int64_t solveLpOfModel(HighsLp lp, Highs& solver,
                         double primal_tolerance) const;
  void startAnalyticCenterComputation(
      const highs::parallel::TaskGroup& taskGroup);
  void finishAnalyticCenterComputation(
      const highs::parallel::TaskGroup& taskGroup);

  struct SymmetryDetectionData {
    HighsSymmetryDetection symDetection;
    HighsSymmetries symmetries;
    double detectionTime = 0.0;
  };

  void startSymmetryDetection(const highs::parallel::TaskGroup& taskGroup,
                              std::unique_ptr<SymmetryDetectionData>& symData);
  void finishSymmetryDetection(const highs::parallel::TaskGroup& taskGroup,
                               std::unique_ptr<SymmetryDetectionData>& symData);

  void updatePrimalDualIntegral(const double from_lower_bound,
                                const double to_lower_bound,
                                const double from_upper_bound,
                                const double to_upper_bound,
                                const bool check_bound_change = true,
                                const bool check_prev_data = true);
  double limitsToGap(const double use_lower_bound, const double use_upper_bound,
                     double& lb, double& ub) const;

  // By how much the bound of an LP may exceed a multiple of the step of an
  // integral objective and still stand for that multiple
  double integralObjectiveTolerance() const {
    return feastol * std::max(1.0, 1.0 / objectiveFunction.integralScale());
  }
  // The least gain that counts in an objective that is not integral. The parts
  // of a model share it, because what each misses adds up
  double leastGain() const;
  double computeNewUpperLimit(double upper_bound, double mip_abs_gap,
                              double mip_rel_gap) const;
  // How far above the lower bound an objective can be that the bound proves
  // within the user's gaps
  double roomOfGaps() const;

  // Whether that leaves room to look for such a solution in a sub-MIP. That
  // closes its own gap to a tenth of the room, which must not be less than the
  // tolerances. So never with gaps of zero
  bool gapIsLoose() const;

  // The largest objective of a solution that the lower bound proves within the
  // user's gaps
  double provenObjective() const;

  // Whether the heuristics have effort left, and whether they run: the same,
  // unless a policy decides otherwise
  bool heuristicsWithinEffort() const;
  /// the simplex iterations that one LP may take in the cut loop of the root
  HighsInt rootLpIterationLimit() const {
    return std::max(10000, int(10 * avgrootlpiters));
  }
  bool moreHeuristicsAllowed(const HighsMipWorker& worker) const;
  // Brings the telemetry up to date, on the main thread and between rounds
  void updateTelemetry();
  void removeFixedIndices();
  void init();
  void continueCounts(const HighsMipSolverData& last_run);
  void basisTransfer();
  void checkObjIntegrality();
  // returns false if presolve has to start again from the original model with
  // aggregatorLosesSymmetry set
  bool runMipPresolve(const HighsInt presolve_reduction_limit);
  void setupDomainPropagation();
  void saveReportMipSolution(const double new_upper_limit);
  void checkAddSolution(const bool from_cleanup_solve = false);
  void runSetup();
  /// find integer columns without a bound that can move together by whole steps
  /// without a change of any row or of the objective
  void findFreeShifts();
  /// whether the columns that presolve has removed can move along with a step
  /// such that no row and no cost of the model that was read changes. Each pair
  /// is a column and its step. It is false if the work passes its limit
  bool isStepOfFile(const std::vector<std::pair<HighsInt, int64_t>>& step,
                    const int64_t maxWork, int64_t& work) const;
  /// bound how far the columns of a free step can be apart, counted in steps
  void boundFreeShifts();
  /// whether every solution within the bounds of a node is a free shift away
  /// from an equally good one that is nearer to the end of the steps, or to
  /// zero if they have none
  bool shiftable(const HighsDomain& localdom) const;
  // Looks for a feasible solution of the original model with the same values in
  // the integer columns. If solution is feasible already, then for one that is
  // not worse, and that meets the rows within the tolerance or misses them by
  // less. False if there is none, and then nothing changes
  bool repairSolution(HighsSolution& solution, const bool feasible,
                      const bool polish = false);
  // LP points can use the room for rounding errors that cuts and derived bounds
  // have. If the final incumbent misses the model by more than rounding, take
  // the best point with its integers that doesn't, if it is as good
  void polishIncumbent();
  // The first solve can use the tolerances where small matrix values are
  // missing, and then its solution is better than the optimum. For the solve
  // with these values, replaces the solution by the best one with the same
  // integers that needs no tolerance in the model without them, or else in the
  // model. Nothing changes if the solution needs none, or if there is no other
  void giveBackTolerance();
  bool feasibleInOriginalSpace(const std::vector<double>& reduced_col_value,
                               double& transformed_solobj,
                               HighsSolution& original_space_solution,
                               double& mipsolver_objective_value,
                               MipViolation& violation);
  // Whether a solution of the reduced model meets the model before presolve
  // within the tolerances, without the room for rounding errors, and has an
  // objective there that this bound proves within the user's gaps, or the least
  // gain that counts. If it is better there than this objective in the reduced
  // model, then another solution can be so too, and the bound proves nothing
  bool meetsOriginalModel(const std::vector<double>& reduced_col_value,
                          const double objective, const double bound);
  // Whether an objective value (as used by the MIP solver in the reduced space)
  // is better than another one by more than the gap
  bool clearlyBetter(const double objective, const double other) const {
    return clearlyBetter(objective, other, other + mipsolver.model_->offset_);
  }
  // The same for two values of the whole model. A large offset must not be
  // subtracted from them first: the difference can be lost to rounding
  bool clearlyBetterInModel(const double objective, const double other) const {
    return clearlyBetter(objective, other, other);
  }
  bool clearlyBetter(const double objective, const double other,
                     const double other_in_model) const;
  // The largest gap to an objective value of the whole model that counts as
  // closed
  double closedGap(const double objective_in_model) const;
  // What a solution of the original model can gain because it meets a row only
  // with the room that the check leaves for the rounding errors of large terms.
  // Zero if it does not need the room, or if the gain is within the gap that
  // counts as closed. Infinite if it is not known. If there is a price, then
  // point gets the best solution with the same integers that does without the
  // room. It is worse by the price
  double roomPrice(const std::vector<double>& solution,
                   std::vector<double>* point = nullptr);

  // Whether a solution of the original model needs that room. It also does if
  // it only meets a row because an integer is off by the tolerance, or because
  // a double can't tell. If rows are asked for, they are those that need it
  bool needsRoom(const std::vector<double>& solution,
                 std::vector<HighsInt>* rows = nullptr) const;

  // Whether the original model has this point, with its integers rounded and
  // its other columns moved: it misses no row and no bound by more than the
  // tolerance and the room of the row, whatever the rounding errors of this
  // test are. If rows are asked for, those that it misses are added to them
  bool pointExists(const std::vector<double>& solution,
                   const std::vector<double>& move,
                   const std::vector<double>& row_room,
                   std::vector<HighsInt>* missed_rows = nullptr) const;

  // The LP of the changes of a solution that meet all rows of the original
  // model with the same integers
  HighsLp moveLp(const std::vector<double>& solution) const;

  // Whether it is proven that no solution of the original model has the
  // integers of this one, not even one that misses each row by the tolerance
  // and by the errors of reading its decimals as doubles. If rows are given,
  // then these rows prove it alone, so only the integers in them count
  bool integersRefuted(const std::vector<double>& solution,
                       const std::vector<HighsInt>* rows = nullptr) const;

  // What a ray that refuted the integers of a solution says about others: if
  // bound + sum_k value_k x_k - error_k |x_k| is positive for these integers x,
  // then no point with them counts as feasible, whatever its other columns are
  struct IntegerRay {
    double bound;
    std::vector<HighsInt> index;
    std::vector<double> value;
    std::vector<double> error;
  };
  // The last useful one is first. The search meets the same few contradictions
  // at many of its solutions. There are no more of them than a pool may keep
  std::vector<IntegerRay> integerRays;
  // Whether one of them refutes the integers of this solution of the original
  // model
  bool refutedByRay(const std::vector<double>& solution);
  // The same for the ray of an LP that has the rows of the original model. It
  // is kept if it does
  bool refutedByRayOf(Highs& solver, const std::vector<double>& solution);

  // Whether the proofs of the search count the reading errors of the original
  // model in full. For a column without a bound they only know the size of its
  // value in the LP, and a solution can have a much larger one
  bool proofsCountReadingErrors() const;

  // What the reader of the original model has rounded away from its numbers.
  // With that the checks of a solution measure the numbers of the file. They
  // are empty if a number was changed since, or if the reader doesn't know them
  std::vector<double> rowLowerRemainder;
  std::vector<double> rowUpperRemainder;
  std::vector<double> valueRemainder;
  void takeReadingRemainders();
  // The remainders of the coefficients and costs if a column without a bound
  // has one. Such a remainder can count without a limit, so the search doesn't
  // know what it is worth, and valueRemainder is empty then
  std::vector<double> unlimitedRemainder;
  std::vector<double> costRemainder;
  // The sums of integer columns in the file, if there is an unlimitedRemainder
  // and a column without a bound is among them. Such columns add a multiple of
  // the greatest common divisor of their coefficients. All numbers are whole
  // here: they count units of the last decimal place in the file
  struct FileSum {
    double divisor;
    HighsCDouble lower;
    HighsCDouble upper;
    std::vector<std::pair<HighsInt, double>> bounded;  // the other columns
  };
  std::vector<FileSum> fileSums;
  double fileUnits = 0.0;  // how many of these units make 1
  void setupFileSums();
  // Whether the objective gets better without end in a direction that exists
  // for the numbers of the file, though not for their doubles. This is proven
  bool fileHasRay() const;
  // The same for a ray that doesn't move the columns that are held. Without
  // one, moves has the largest move of each column in the directions that were
  // refuted. It is empty if the duals show that no direction is better than
  // none, or if the first LP has no solution: then nothing is known that a
  // second look could avoid
  bool fileHasRay(const std::vector<HighsBool>& held,
                  std::vector<double>& moves) const;
  // Whether the numbers of the file have no solution even without integrality.
  // This is proven too
  bool fileLpIsInfeasible(const std::vector<double>& col_lower,
                          const std::vector<double>& col_upper) const;
  // Whether pivots in extended precision find such a direction for an LP with
  // these remainders, and whether this basis stands for one
  bool pivotsToRay(const HighsLp& lp,
                   const std::vector<double>& value_remainder,
                   const std::vector<double>& cost_remainder) const;
  bool isRay(const HighsLp& lp, const std::vector<double>& value_remainder,
             const std::vector<double>& cost_remainder, const HighsBasis& basis,
             const std::vector<double>& lp_value) const;
  // Whether a multiple of this direction, rounded to whole numbers, is proven
  // to be one. The rows of such a direction can depend on each other, and then
  // the equations of its basis can't tell which columns don't move
  bool isWholeRay(const std::vector<double>& lp_value) const;
  // Whether it is proven that this solution, with its values rounded, meets
  // the numbers of the file exactly, without any tolerance. Or that a direction
  // does, which must not change a row or a column towards a limit
  bool meetsFile(const std::vector<double>& solution,
                 const bool is_direction = false) const;
  // Whether a solution did that before a better one replaced it. The better one
  // can use the tolerances, but the file still has the point of the other
  bool fileHasPoint = false;
  bool knowsRemainders() const { return !rowLowerRemainder.empty(); }

  // The reading errors of the rows that the checks of a solution don't know
  std::vector<double> unknownReadingErrors(
      const std::vector<double>& col_value) const;
  double transformNewIntegerFeasibleSolution(
      const std::vector<double>& sol, const double solobj,
      const bool possibly_store_as_new_incumbent = true,
      double* room_price = nullptr);
  double percentageInactiveIntegers() const;
  void performRestart();

  // Whether the root should start again from the original model. A restart only
  // presolves the model that is left. If the solution was not known before it,
  // the model has kept rows and columns that a root with the solution removes.
  // That pays if a single objective value is left to exclude, because the
  // objective is an equation then. It happens at most once: a better solution
  // closes the gap
  bool shouldStartOver() const;
  // The bounds of the original model at the first restart, in min-form
  double first_restart_objective = kHighsInf;
  double first_restart_bound = -kHighsInf;
  bool checkSolution(const std::vector<double>& solution) const;
  std::vector<std::tuple<HighsInt, HighsInt, double>> getInfeasibleRows(
      const std::vector<double>& solution) const;
  bool trySolution(const std::vector<double>& solution,
                   const int solution_source = kSolutionSourceNone);
  bool rootSeparationRound(HighsMipWorker& worker, HighsSeparation& sepa,
                           HighsInt& ncuts, HighsLpRelaxation::Status& status);
  HighsLpRelaxation::Status evaluateRootLp(HighsMipWorker& worker);

  bool addIncumbent(const std::vector<double>& sol, double solobj,
                    const int solution_source,
                    const bool print_display_line = true,
                    const bool is_user_solution = false);

  // For an integral solution that violates the model, if the search does not
  // rely on its objective: without a repair it does not count as dropped
  void addRepairedIncumbent(const std::vector<double>& sol);

  const std::vector<double>& getSolution() const;

  std::string solutionSourceToString(const int solution_source,
                                     const bool code = true) const;
  void printSolutionSourceKey() const;
  void printDisplayLine(const int solution_source = kSolutionSourceNone);

  void getRow(HighsInt row, HighsInt& rowlen, const HighsInt*& rowinds,
              const double*& rowvals) const {
    HighsInt start = ARstart_[row];
    rowlen = ARstart_[row + 1] - start;
    rowinds = ARindex_.data() + start;
    rowvals = ARvalue_.data() + start;
  }

  bool checkLimits(int64_t nodeOffset = 0,
                   const char* message = "MIP check limits") const;
  // The upper bound that the user sees: that of the search, or of the solution
  // of the search beside presolve if that is better
  double reportedUpperBound() const;
  // Tells the user about an improving solution
  void reportImprovingSolution(double objective,
                               const std::vector<double>& solution);
  void limitsToBounds(double& dual_bound, double& primal_bound,
                      double& mip_rel_gap) const;
  void updateLowerBound(double new_lower_bound,
                        const bool check_bound_change = true,
                        const bool check_prev_data = true);
  void setCallbackDataOut(const double mipsolver_objective_value) const;
  bool interruptFromCallbackWithData(const int callback_type,
                                     const double mipsolver_objective_value,
                                     const std::string& message = "") const;
  void queryExternalSolution(
      const double mipsolver_objective_value,
      const ExternalMipSolutionQueryOrigin external_solution_query_origin);

  HighsInt terminatorConcurrency() const;
  bool terminatorActive() const { return terminatorConcurrency() > 0; }
  HighsInt terminatorMyInstance() const;
  void terminatorTerminate();
  bool terminatorTerminated() const;
  void terminatorReport() const;

  bool parallelLockActive() const {
    return (parallel_lock && hasMultipleWorkers());
  }

  void updateWorkerEarlyTermination(HighsMipWorker& worker) {
    int64_t current = worker_clock_stop.load(std::memory_order_relaxed);
    const int64_t candidate = HighsWorkClock::read();
    if (!worker.early_termination) worker.early_termination_clock = candidate;
    while (candidate < current &&
           !worker_clock_stop.compare_exchange_weak(
               current, candidate, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
    worker.early_termination = true;
  }

  bool hasMultipleWorkers() const { return workers.size() > 1; }

  HighsDomain& getDomain() { return domains[0]; }
  HighsConflictPool& getConflictPool() { return conflictpools[0]; }
  HighsCutPool& getCutPool() { return cutpools[0]; }
  // The LP relaxation comes with an LP solver, which takes longer to set up
  // than presolve needs for a small model. So the first use creates it. That is
  // in runSetup, before there are other threads
  HighsLpRelaxation& getLp() {
    if (lps.empty()) createLp();
    return lps[0];
  }
  void createLp();
  HighsPseudocost& getPseudoCost() { return pseudocosts[0]; }
  const HighsDomain& getDomain() const { return domains[0]; }
  const HighsConflictPool& getConflictPool() const { return conflictpools[0]; }
  const HighsCutPool& getCutPool() const { return cutpools[0]; }
  const HighsLpRelaxation& getLp() const { return lps[0]; }
  const HighsPseudocost& getPseudoCost() const { return pseudocosts[0]; }
  void reportOriginalPresolvedCol(
      const HighsInt original_col,
      const std::vector<double>& presolved_solution);
};

#endif
