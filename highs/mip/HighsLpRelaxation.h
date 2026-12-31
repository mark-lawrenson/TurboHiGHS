/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_LP_RELAXATION_H_
#define HIGHS_LP_RELAXATION_H_

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <utility>

#include "Highs.h"
#include "mip/HighsConflictPool.h"
#include "mip/HighsLpProof.h"
#include "mip/HighsMipSolver.h"

class HighsDomain;
struct HighsCutCopy;
struct HighsCutSet;
class HighsPseudocost;
class HighsMipWorker;
struct NodeLpHook;
class HighsTrialsAhead;

class HighsLpRelaxation {
 public:
  enum class Status {
    kNotSet,
    kOptimal,
    kInfeasible,
    kUnscaledDualFeasible,
    kUnscaledPrimalFeasible,
    kUnscaledInfeasible,
    kUnbounded,
    kError,
  };

 private:
  struct LpRow {
    enum Origin {
      kModel,
      kCutPool,
    };

    Origin origin;
    HighsInt index;
    HighsInt age;
    HighsInt cutpoolindex;
    // Fixed while the row is in the LP, so kept here for the separators,
    // which ask for them once per row and aggregation
    bool integral;
    double maxAbsVal;
    // Unique to the row's content in this process, kept by copies of the
    // LP. With mip_warm_install a cut row takes the id of its pool slot, so
    // every LP that adds the cut gives it the same id; a reused slot gets a
    // new one
    uint64_t id;

    void get(const HighsMipSolver& mipsolver, HighsInt& len,
             const HighsInt*& inds, const double*& vals) const;

    HighsInt getRowLen(const HighsMipSolver& mipsolver) const;

    bool isIntegral(const HighsMipSolver& mipsolver) const;

    double getMaxAbsVal(const HighsMipSolver& mipsolver) const;

    static LpRow cut(HighsInt index, HighsInt cutpoolindex, uint64_t id) {
      return LpRow{kCutPool, index, 0, cutpoolindex, false, 0.0, id};
    }
    static LpRow model(HighsInt index, uint64_t id) {
      return LpRow{kModel, index, 0, -1, false, 0.0, id};
    }
  };

  const HighsMipSolver& mipsolver;
  Highs lpsolver;

  std::vector<LpRow> lprows;

  std::vector<std::pair<HighsInt, double>> fractionalints;
  std::vector<double> dualproofvals;
  std::vector<HighsInt> dualproofinds;
  std::vector<double> dualproofbuffer;
  std::vector<double> colLbBuffer;
  std::vector<double> colUbBuffer;
  HVector row_ep;
  HighsSparseVectorSum row_ap;
  double dualproofrhs;
  bool hasdualproof;
  bool hasdualray = false;
  // If the last LP is infeasible and its ray doesn't prove that: the integral
  // columns that the ray needs and that are not fixed
  std::vector<HighsInt> unproven_ray_cols;
  bool has_unproven_ray = false;
  double objective;
  double objective_bound;
  // The limit without the room that the LP solver gets
  double objective_limit = kHighsInf;
  // A basis stored by storeBasis with the ids of the rows it was taken
  // on. Search keeps checkpoints as HighsBasis, so recoverBasis knows its
  // own by their deleter
  struct Checkpoint : HighsBasis {
    // The model rows come first, with consecutive ids
    uint64_t firstModelRowId = 0;
    std::vector<uint64_t> cutIds;
    // With mip_warm_install: the pool and slot of each cut row
    std::vector<std::pair<HighsInt, HighsInt>> cutSlots;
    // Set by carryRows: a copy of each nonbasic cut row, so that a worker
    // whose pools no longer hold it can add it back, or null
    std::vector<std::shared_ptr<const HighsCutCopy>> carried;
  };
  struct CheckpointDeleter {
    void operator()(Checkpoint* checkpoint) const { delete checkpoint; }
  };
  std::shared_ptr<const HighsBasis> basischeckpoint;
  bool currentbasisstored;
  int64_t numlpiters;
  int64_t lastAgeCall;
  double avgSolveIters;
  int64_t numSolved;
  size_t epochs;
  HighsInt maxNumFractional;
  Status status;
  bool adjustSymBranchingCol;
  bool solved_first_lp;
  // Whether run() is retrying after an error, when selection mustn't
  // choose IPM again
  bool retrying_after_error = false;
  // Iterations of a root LP hand-off, added to the count of the solve that
  // follows it
  HighsInt handoff_iters = 0;
  HighsMipWorker* worker_;
  // What ~Playground() could not throw
  std::exception_ptr restore_exception;
  // The kernel for warm re-solves, the version of the rows that it must
  // hold, and whether it solved the last LP
  std::shared_ptr<NodeLpHook> nodeLp;
  int64_t nodeLpVersion = 0;
  bool nodeLpSolved = false;
  // How far an integer column may be from an integer, if less than feastol
  double integrality_tolerance = kHighsInf;
  bool inStrongBranching = false;
  // Whether the kernel starts from its snapshot of the basis alone, so that the
  // LP does not depend on those that were solved since
  bool fixedNodeLpStart = false;
  // during a call of strong branching for which threads can solve LPs ahead
  HighsTrialsAhead* trialsAhead = nullptr;
  bool solveNodeLp();
  // Limits the next solve to the time that the MIP has left. The LP solver's
  // clock runs only while it solves, so a limit set earlier is too late
  void passTimeLeft();
  // Whether removeWorkerSpecificRows has left this LP, or the LP that this is a
  // copy of, unsolved. The worker of the LP itself solves it when it installs
  // its first node, beside the other workers. The worker of a copy would only
  // take over the basis, and solves it if the node brings no basis of its own
  enum class PendingSolve { kNone, kOriginal, kCopy };
  PendingSolve pendingSolve = PendingSolve::kNone;
  void solvePendingLp();

  // By how much the values and sides of a row can be off, because they are
  // rounded to doubles, integers excepted. The multiplier of the row in a proof
  // magnifies it
  double rowRoundingError(HighsInt row, const HighsDomain& globaldomain) const;
  // The same for a bound of a column of the global domain, or of the LP. It is
  // zero for an integer column
  double boundRoundingError(HighsInt col, double bound,
                            double model_bound) const;
  double lowerRoundingError(HighsInt col, double bound) const;
  double upperRoundingError(HighsInt col, double bound) const;
  // For HighsLpProof: how far a solution of the MIP can miss the bounds of the
  // columns and then the sides of the rows of the LP
  std::vector<double> proofMoves() const;
  // The value that a ray counts for a column without a range, see proofSize()
  double rayValue() const;
  // Whether rayValue() rules out a proof with this row
  bool rowProvesNothing(HighsInt row, const HighsDomain& globaldomain) const;
  // The columns that rowRoundingError() leaves out, since they lack a bound
  std::vector<uint8_t> columnsWithoutRange(
      const HighsDomain& globaldomain) const;
  // Tightens the coefficients of a proof and returns its new side. That has
  // room for the rounding of the coefficients and the side to doubles, here and
  // by the caller
  double tightenProof(const HighsDomain& globaldomain,
                      std::vector<HighsInt>& inds, std::vector<double>& vals,
                      const HighsCDouble& exactRhs) const;

  // What these multipliers of the rows prove: a bound of the objective, or, as
  // a ray, that the LP has no point. A solution of the MIP can miss a side of a
  // row, or a bound of a continuous column, by a rounding error
  template <typename Real>
  HighsLpProof prove(const std::vector<double>& multipliers, bool ray,
                     std::vector<double> rest = {},
                     const std::vector<double>& row_values = {}) const;
  // The same in extended precision and with repaired multipliers, after a proof
  // in doubles that is not enough. For row_values, see repairMultipliers(). If
  // the bound misses the objective of the LP after a step inside the dual, then
  // a repair without one is tried too, and the better bound counts. has_bound
  // is whether the proof in doubles has a finite one
  HighsLpProof proveAgain(std::vector<double>& multipliers, bool ray,
                          std::vector<double>& row_values, bool has_bound);
  // Whether each coefficient of the LP is the one of the input, but for its
  // sign and for powers of two that scale the columns and rows
  bool hasCoefficientsOfInput() const;
  // Seeks the point inside the dual that such a repair can step to, once for
  // the model, at the first wrong sign in an LP before there are workers. They
  // only read it
  void seekInnerDuals();
  // Gives the LP solution the row duals that its bound has been proven with,
  // and the reduced costs that belong to them. Reduced cost fixing is only
  // right if the bound and the reduced costs come from the same duals
  void setRowDuals(const std::vector<double>& row_dual,
                   const std::vector<double>& row_values);
  // A lower bound that is never above that of prove(), for much less work, or
  // minus infinity. It is all that is needed if it reaches a limit
  double quickBound(double negligible);
  mutable HighsLpQuickProof quick_proof;
  int64_t quick_proof_version = -1;
  // The global bounds can differ between the first quick proof for the current
  // rows and the first full one
  void coverRowMoves() const;
  mutable std::vector<double> proof_row_moves;  // for the current rows
  mutable std::vector<uint8_t> proof_left_out;  // by proof_row_moves
  mutable int64_t proof_rows_version = -1;
  mutable std::vector<double> proof_col_lower;
  mutable std::vector<double> proof_col_upper;
  mutable std::vector<double> proof_lower_moves;
  mutable std::vector<double> proof_upper_moves;
  mutable std::vector<double> proof_sizes;

  // Whether the duals of the last LP prove that its objective exceeds the limit
  // of setObjectiveLimit, and whether its ray proves that it has no point
  bool limitProven();
  bool infeasibilityProven();
  void storeUnprovenRayCols();

  void storeDualInfProof();

  void storeDualUBProof();

  bool checkDualProof() const;

 public:
  // The basis inverse, if the node LP kernel solved the last LP
  bool hasNodeLpInverse() const;
  const HighsInt* nodeLpBasicVariables();
  const double* nodeLpEdgeWeights() const;
  // Its rows for a list of basic variables. The kernel solves for them
  // together, so after the start every row has to be read, in the order of the
  // list
  void startNodeLpInverseRows(const std::vector<HighsInt>& vars);
  void nextNodeLpInverseRow(HVector& row_ep);

  // Makes integer columns of a point from the node LP kernel exact integers, if
  // the point can improve on the incumbent
  void roundNodeLpPoint(std::vector<double>& point, double obj) const;

  HighsLpRelaxation(const HighsMipSolver& mip);

  HighsLpRelaxation(const HighsLpRelaxation& other);

  void setProfiling(HighsProfiling* profiling);

  void getCutPool(HighsInt& num_col, HighsInt& num_cut,
                  std::vector<double>& cut_lower,
                  std::vector<double>& cut_upper,
                  HighsSparseMatrix& cut_matrix) const;

  class Playground {
    friend class HighsLpRelaxation;
    HighsLpRelaxation* lp;
    bool basisStored;
    HighsBasis basis;

    Playground(HighsLpRelaxation* lp) : lp(lp), basisStored(false) {}
    // The node LP kernel also goes back to its snapshot of the basis
    void restoreBasis() {
      lp->lpsolver.setBasis(basis, "HighsLpRelaxation::Playground");
    }

   public:
    Playground(Playground&& other)
        : lp(other.lp), basisStored(other.basisStored), basis(other.basis) {
      other.basisStored = false;
    }

    Playground& operator=(Playground&& other) {
      std::swap(lp, other.lp);
      std::swap(basisStored, other.basisStored);
      std::swap(basis, other.basis);
      return *this;
    }

    HighsLpRelaxation::Status solveLp(HighsDomain& localdom) {
      if (basisStored) {
        lp->flushDomain(localdom);
        restoreBasis();
      } else {
        assert(lp->getLpSolver().getInfo().valid);
        basis = lp->lpsolver.getBasis();
        lp->flushDomain(localdom);
        basisStored = true;
      }

      lp->inStrongBranching = true;
      lp->fixedNodeLpStart = true;
      const HighsLpRelaxation::Status st = lp->run(false);
      lp->fixedNodeLpStart = false;
      lp->inStrongBranching = false;
      return st;
    }

    Playground(const Playground& other) = delete;
    Playground& operator=(const Playground& other) = delete;

    // Restoring the basis can run out of memory. Whether an exception is
    // already on its way doesn't say whether this one may be dropped: the task
    // may have been stolen by a thread that waits while its own exception
    // passes. So keep it for rethrowRestoreException()
    ~Playground() {
      if (!basisStored) return;
      try {
        restoreBasis();
        lp->fixedNodeLpStart = true;
        lp->run();
        lp->fixedNodeLpStart = false;
        // The node LP kernel can end at other duals than before
        if (lp->nodeLpSolved)
          lp->objective_bound = lp->computeObjectiveBound(lp->objective);
      } catch (...) {
        lp->restore_exception = std::current_exception();
      }
    }
  };

  Playground playground() { return Playground(this); }

  void setTrialsAhead(HighsTrialsAhead* ahead) { trialsAhead = ahead; }

  // To be called once a playground is gone: if its iterate was not restored,
  // the LP solver has no valid one
  void rethrowRestoreException() {
    if (!restore_exception) return;
    std::exception_ptr exception;
    std::swap(exception, restore_exception);
    std::rethrow_exception(exception);
  }

  void loadModel();

  void getRow(HighsInt row, HighsInt& len, const HighsInt*& inds,
              const double*& vals) const {
    if (row < mipsolver.numRow())
      assert(lprows[row].origin == LpRow::Origin::kModel);
    else
      assert(lprows[row].origin == LpRow::Origin::kCutPool);
    lprows[row].get(mipsolver, len, inds, vals);
  }

  bool isRowIntegral(HighsInt row) const {
    assert(row < (HighsInt)lprows.size());
    assert(lprows[row].integral == lprows[row].isIntegral(mipsolver));
    return lprows[row].integral;
  }

  bool isModelRow(HighsInt row) const {
    return lprows[row].origin == LpRow::kModel;
  }

  void setAdjustSymmetricBranchingCol(bool adjustSymBranchingCol) {
    this->adjustSymBranchingCol = adjustSymBranchingCol;
  }

  void resetToGlobalDomain(const HighsDomain& globaldom);

  void computeBasicDegenerateDuals(double threshold, HighsDomain& localdom,
                                   HighsDomain& globaldom,
                                   HighsConflictPool& conflictpol,
                                   HighsPseudocost& pseudocost,
                                   bool getdualproof);

  double getAvgSolveIters() { return avgSolveIters; }

  HighsInt getRowLen(HighsInt row) const {
    return lprows[row].getRowLen(mipsolver);
  }

  double getMaxAbsRowVal(HighsInt row) const {
    assert(lprows[row].maxAbsVal == lprows[row].getMaxAbsVal(mipsolver));
    return lprows[row].maxAbsVal;
  }

  const HighsLp& getLp() const { return lpsolver.getLp(); }

  const HighsSolution& getSolution() const { return lpsolver.getSolution(); }

  // A cut's slack is bounded above by its right-hand side, and below by
  // its minimal activity; a model row's by its sides, or its activity
  // bounds where a side is infinite
  double slackUpper(HighsInt row, const HighsDomain& globaldom) const {
    const double rowupper = rowUpper(row);
    if (rowupper != kHighsInf || lprows[row].origin == LpRow::kCutPool)
      return rowupper;
    return maxRowActivity(row, globaldom);
  }

  double slackLower(HighsInt row, const HighsDomain& globaldom) const {
    if (lprows[row].origin == LpRow::kModel) {
      const double rowlower = rowLower(row);
      if (rowlower != -kHighsInf) return rowlower;
    }
    return minRowActivity(row, globaldom);
  }

  double minRowActivity(HighsInt row, const HighsDomain& globaldom) const;

  double maxRowActivity(HighsInt row, const HighsDomain& globaldom) const;

  // The sides that go with getRow(). Those of the LP go with its own matrix,
  // which lacks the coefficients that the LP solver drops: see passLp()
  double rowLower(HighsInt row) const {
    return row < getNumModelRows() ? mipsolver.rowLower(row)
                                   : lpsolver.getLp().row_lower_[row];
  }

  double rowUpper(HighsInt row) const {
    return row < getNumModelRows() ? mipsolver.rowUpper(row)
                                   : lpsolver.getLp().row_upper_[row];
  }

  double colLower(HighsInt col, const HighsDomain& globaldom) const {
    return col < lpsolver.getLp().num_col_
               ? lpsolver.getLp().col_lower_[col]
               : slackLower(col - lpsolver.getLp().num_col_, globaldom);
  }

  double colUpper(HighsInt col, const HighsDomain& globaldom) const {
    return col < lpsolver.getLp().num_col_
               ? lpsolver.getLp().col_upper_[col]
               : slackUpper(col - lpsolver.getLp().num_col_, globaldom);
  }

  bool isColIntegral(HighsInt col) const {
    return col < lpsolver.getLp().num_col_
               ? mipsolver.isColIntegral(col)
               : isRowIntegral(col - lpsolver.getLp().num_col_);
  }

  double solutionValue(HighsInt col) const {
    return col < lpsolver.getLp().num_col_
               ? getSolution().col_value[col]
               : getSolution().row_value[col - lpsolver.getLp().num_col_];
  }

  Status getStatus() const { return status; }

  // Null unless the last LP is infeasible and its ray doesn't prove that
  const std::vector<HighsInt>* getUnprovenRayCols() const {
    return has_unproven_ray ? &unproven_ray_cols : nullptr;
  }

  // Which columns that are not fixed have a part in what that ray says, or
  // otherwise in what the duals of the last LP say
  std::vector<bool> getColsOfProof() const;

  const HighsInfo& getSolverInfo() const { return lpsolver.getInfo(); }

  int64_t getNumLpIterations() const { return numlpiters; }

  // The bound that the row duals of the last LP prove, or its objective if they
  // prove that within the tolerance that the search allows for
  double computeObjectiveBound(double lp_objective);

  // Repairs the multipliers of the last basis of a solver, or a row of its
  // inverse as a ray, if they prove nothing or too little. Any multipliers are
  // valid, so this needs no care about its own errors.
  //
  // First come steps of iterative refinement. A free column that depends on
  // the basic ones can still have a reduced cost of 1e-14, because the
  // coefficients of the model are rounded to doubles, and a column without a
  // bound has no finite price for it. So an exchange with a basic variable
  // moves the reduced cost to that one, where its bound is the price. An
  // exchange also makes up for a pivot that simplex found too small. It is made
  // for each variable that costs the proof more than max_loss.
  //
  // If no basic variable has a bound that stops the column, then it moves along
  // a ray of the LP. This is checked for the ray itself. If its slope is not
  // more than the rounding errors of the reduced costs, then a model within
  // these errors has a reduced cost of zero there, and needs no bound. So the
  // value of the column in the LP becomes its bound, or zero where that value
  // would raise the bound of the LP. The same holds for a row whose multiplier
  // needs a side that it lacks. Its activity in the LP is then in row_values,
  // which is infinite for every other row. Such a value counts only while the
  // reduced cost is a rounding error, and not if a later exchange gives the
  // column or the row another one.
  //
  // There can be many exchanges, and in a large LP one can take a tenth of a
  // second. So there are none after the time limit of mip. What the multipliers
  // prove then still holds.
  //
  // Where only rounding decides the sign of a reduced cost, there can be too
  // many exchanges to make. A step to a point inside the dual makes up for all
  // of these at once, after the other exchanges. inner_duals is asked for that
  // point when it is first needed, and returns null if there is none
  //
  // value_rest is what the coefficients of the LP lack of those of the model
  //
  // A basis solve returns an entry below kHighsTiny as zero, and it can be the
  // only pivot that leads to a proof. If needs_exact is given and false, then
  // it is set to whether nothing could leave in favour of a variable without a
  // bound. A caller without any bound can then start again with it true: the
  // columns are refined in extended precision, and small entries count. Then it
  // is set to whether the rounding of the numbers can change the sign of a
  // reduced cost, in which case the multipliers prove nothing
  //
  // Returns what a double doesn't hold of each multiplier, or nothing if there
  // is no basis
  using InnerDuals = std::function<const HighsInnerDuals*()>;
  static std::vector<double> repairMultipliers(
      const HighsMipSolver& mip, Highs& solver, std::vector<double>& col_lower,
      std::vector<double>& col_upper, double max_loss, bool ray,
      std::vector<double>& multipliers, std::vector<double>& row_values,
      const std::vector<double>& cost_errors = {},
      const std::vector<double>& value_rest = {},
      const InnerDuals& inner_duals = {}, bool* needs_exact = nullptr);

  // The part of an objective of this size that doesn't matter
  double objectiveTolerance(double obj) const;
  // The charge of a proof that doesn't matter for an objective of this size
  double negligibleCharge(double obj) const;

  // Whether the duals prove the objective of the last LP, up to that tolerance
  bool objectiveProven() const {
    return getObjectiveBound() >= objective - objectiveTolerance(objective);
  }

  // Whether a ray improves the objective and keeps to every row and bound of
  // the MIP, up to rounding errors: that of the unbounded LP, or else another
  bool rayProven();

  // Whether the ray of the unbounded LP does. At a basis that is nearly
  // singular simplex can take a ray that leaves a row slowly
  bool lpRayProven();

  // Whether the MIP itself has such a ray, found by an LP of its own
  bool mipHasRay() const;

  // Whether the objective of the last LP exceeds a limit that the bound which
  // its duals prove does not exceed
  bool objectiveUnproven(double limit) const;

  // Go on from the optimal basis of the last LP for more accurate duals
  Status improveDuals(HighsDomain* domain);

  // Whether the last LP ends at an integral solution that is better than the
  // incumbent, but violates the model
  bool solutionViolatesModel() const;

  // Go on from the optimal basis of the last LP for a more accurate solution
  Status improvePrimal(HighsDomain* domain);

  bool integerFeasible() const {
    if ((status == Status::kOptimal ||
         status == Status::kUnscaledPrimalFeasible) &&
        fractionalints.empty())
      return true;

    return false;
  }

  void setMipWorker(HighsMipWorker& worker) { worker_ = &worker; };

  double computeBestEstimate(const HighsPseudocost& ps) const;

  double computeLPDegneracy(const HighsDomain& localdomain) const;

  static bool scaledOptimal(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledDualFeasible:
      case Status::kUnscaledPrimalFeasible:
      case Status::kUnscaledInfeasible:
        return true;
      default:
        return false;
    }
  }

  static bool unscaledPrimalFeasible(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledPrimalFeasible:
        return true;
      default:
        return false;
    }
  }

  static bool unscaledDualFeasible(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledDualFeasible:
        return true;
      default:
        return false;
    }
  }

  void recoverBasis();

  void setObjectiveLimit(double objlim = kHighsInf);

  void storeBasis();

  // Takes n consecutive row ids, unique in the process
  static uint64_t takeRowIds(uint64_t n);

  // Maps a basis stored on rows with the ids storedIds onto the current LP:
  // a kept row takes its stored status, a new row enters basic, and a
  // removed row drops out. Returns true when the result is a basis: every
  // removed row was basic and as many variables are basic as there are rows
  bool mapBasis(const HighsBasis& stored,
                const std::vector<uint64_t>& storedIds, HighsBasis& out) const;

  // How warmInstall started the LP
  enum class WarmStart { kCold, kPartial, kFull };

  // mip_warm_install: starts the LP from a basis stored by storeBasis,
  // adding the nonbasic cut rows of the basis that the LP lacks from the
  // global pool or this worker's own. kFull when every one could be added,
  // kPartial when some are gone and the basis left without them is repaired,
  // kCold (LP unchanged) when the basis is not a stored checkpoint
  WarmStart warmInstall(const std::shared_ptr<const HighsBasis>& basis);

  // mip_warm_install: a copy of a basis stored by storeBasis, with copies of
  // its nonbasic cut rows that the pools still hold, for a node stashed to
  // the queue. Any other basis is returned as it is
  std::shared_ptr<const HighsBasis> carryRows(
      const std::shared_ptr<const HighsBasis>& basis) const;

  std::shared_ptr<const HighsBasis> getStoredBasis() const {
    return basischeckpoint;
  }

  void setStoredBasis(std::shared_ptr<const HighsBasis> basis) {
    basischeckpoint = std::move(basis);
    currentbasisstored = false;
  }

  const HighsMipSolver& getMipSolver() const { return mipsolver; }

  HighsInt getNumModelRows() const { return mipsolver.numRow(); }

  HighsInt numRows() const { return lpsolver.getNumRow(); }

  HighsInt numCols() const { return lpsolver.getNumCol(); }

  HighsInt numNonzeros() const { return lpsolver.getNumNz(); }

  void addCuts(HighsCutSet& cutset);

  // Marks the cuts of a pool that are rows of this LP
  void markCuts(HighsInt cutpoolindex, std::vector<HighsBool>& inLp) const;

  void performAging(bool deleteRows = false);

  void resetAges();

  void notifyCutPoolsLpCopied(HighsInt n);

  void removeObsoleteRows(bool notifyPool = true);

  void removeWorkerSpecificRows();

  void removeCuts(HighsInt ndelcuts, std::vector<HighsInt>& deletemask,
                  bool solve = true);

  // For a node without a basis to start from
  void coldInstall() { solvePendingLp(); }

  void removeCuts();

  void flushDomain(HighsDomain& domain, bool continuous = false);

  void getDualProof(const HighsInt*& inds, const double*& vals, double& rhs,
                    HighsInt& len) {
    inds = dualproofinds.data();
    vals = dualproofvals.data();
    rhs = dualproofrhs;
    len = dualproofinds.size();
  }

  bool computeDualProof(const HighsDomain& globaldomain, double upperbound,
                        std::vector<HighsInt>& inds, std::vector<double>& vals,
                        double& rhs, bool extractCliques = true) const;

  bool computeDualInfProof(const HighsDomain& globaldomain,
                           std::vector<HighsInt>& inds,
                           std::vector<double>& vals, double& rhs) const;

  Status resolveLp(HighsDomain* domain = nullptr);

  Status run(bool resolve_on_error = true);

  bool setupIpm(Highs& ipm, const bool root_handoff,
                const HighsInt simplex_iteration_count);
  void optimizeIpm(Highs& ipm, const bool use_hipo,
                   const std::atomic<bool>* stop_ipm = nullptr);

  Highs& getLpSolver() { return lpsolver; }
  const Highs& getLpSolver() const { return lpsolver; }

  const std::vector<std::pair<HighsInt, double>>& getFractionalIntegers()
      const {
    return fractionalints;
  }

  std::vector<std::pair<HighsInt, double>>& getFractionalIntegers() {
    return fractionalints;
  }

  double getObjective() const { return objective; }

  // What the last LP gives as a lower bound, if it is dual feasible
  double getObjectiveBound() const { return objective_bound; }

  void setIterationLimit(HighsInt limit = kHighsIInf) {
    lpsolver.setOptionValue("simplex_iteration_limit", limit);
  }
  void setSolvedFirstLp(const bool solved_first_lp_) {
    this->solved_first_lp = solved_first_lp_;
  }
};

#endif
