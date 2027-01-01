/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file presolve/HPresolve.h
 * @brief
 */
#ifndef PRESOLVE_HIGHS_PRESOLVE_H_
#define PRESOLVE_HIGHS_PRESOLVE_H_
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <list>
#include <queue>
#include <set>
#include <unordered_map>
#include <vector>

#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"
#include "mip/HighsMipSolver.h"
#include "presolve/HPresolveAnalysis.h"
#include "presolve/HPresolveCliqueTable.h"
#include "util/HighsCDouble.h"
#include "util/HighsHash.h"
#include "util/HighsHashTree.h"
#include "util/HighsIntegers.h"
#include "util/HighsLinearSumBounds.h"
#include "util/HighsMatrixSlice.h"

namespace presolve {

class HighsPostsolveStack;

class HPresolve {
  // pointer to model and options that where presolved
  HighsLp* model;
  const HighsOptions* options;
  HighsTimer* timer;
  HighsMipSolver* mipsolver = nullptr;
  HPresolveCliqueTable presolveCliqueTable;
  double primal_feastol;
  bool may_require_basis_postsolve_;
  bool may_require_dual_postsolve_;
  std::vector<HighsBool> allow_rule_;

  // triplet storage
  std::vector<double> Avalue;
  // bound on the absolute error of each value, from the rounding of the input
  // and of the reductions that computed the value
  std::vector<double> Aerror;
  // largest absolute value that the sides of each row have had, in the scale of
  // the row. A side keeps the rounding error of its former values, also when a
  // large term has moved to it and left a small one
  std::vector<double> rowMagnitude;
  // whether the sides of each row can have a rounding error from presolve. a
  // side can change without one, for example by integers
  std::vector<HighsBool> rowRounded;
  // the largest side that presolve has given a row or taken from it, without
  // the errors that other rows and columns passed on to rowMagnitude
  std::vector<double> rowLargestSide;
  // the sum of the terms that each row has lost since the start of this
  // presolve: a point of the model can miss the row by that. rowMagnitude has
  // these too, as a part of an error bound that is far larger for a row whose
  // sides were large
  std::vector<double> rowLostTerms;
  // what a value of one in the row was before the row was scaled down to
  // integers, or one. as long as the row is integral, such a scale hides nothing
  std::vector<double> rowUnit;
  // one, or what is left of a value of one in a row that scaleMIP has scaled
  // down since the start of the MIP solve, also before a restart. a clique can
  // follow from a row before that and outlive it, see redundancyTolerance
  std::vector<double> rowShrinkage;
  // bound on the absolute error of the cost of each column, as in Aerror
  std::vector<double> costError;
  // the largest absolute value among the terms that the cost of each column has
  // been summed from, also in the columns that were substituted. valid only for
  // an LP: unlike costError, a restart of the MIP solver doesn't keep it
  std::vector<double> costMagnitude;
  // bounds on the absolute errors of the bounds of each column. such an error
  // counts in a row only where the bound is used there, see termErrors. a row
  // takes it for good if the column is fixed at the bound
  std::vector<double> colLowerError;
  std::vector<double> colUpperError;
  // the same for a bound that has room for its error. it is valid, so the other
  // rows need no room for it, or the bounds of a chain of columns grow without
  // end. but it is off as a value, if the column is fixed there
  std::vector<double> colLowerValueError;
  std::vector<double> colUpperValueError;
  // whether the errors miss a change that can have rounded the LP: a bound from
  // the initial sweep, a dropped coefficient whose term has no largest value or
  // is not counted, or a difference between two rows or columns that are merged
  bool hasUnknownError = false;
  std::vector<HighsInt> Arow;
  std::vector<HighsInt> Acol;

  // linked list links for column based links for each nonzero
  std::vector<HighsInt> colhead;
  std::vector<HighsInt> Anext;
  std::vector<HighsInt> Aprev;

  // splay tree links for row based iteration and nonzero lookup
  std::vector<HighsInt> rowroot;
  std::vector<HighsInt> ARleft;
  std::vector<HighsInt> ARright;

  // length of rows and columns
  std::vector<HighsInt> rowsize;
  std::vector<HighsInt> rowsizeInteger;
  std::vector<HighsInt> rowsizeImplInt;
  // number of singleton columns in a row
  std::vector<HighsInt> rowsizeSingleton;
  std::vector<HighsInt> colsize;

  // vector to store the nonzero positions of a row
  std::vector<HighsInt> rowpositions;

  // stack to reuse free slots
  std::vector<HighsInt> freeslots;

  // vectors holding implied bounds on primal and dual variables as well as
  // their origins
  std::vector<double> implColLower;
  std::vector<double> implColUpper;
  // how often one of these two has changed
  int64_t numImplColBoundChanges = 0;
  std::vector<HighsInt> colLowerSource;
  std::vector<HighsInt> colUpperSource;
  std::vector<double> rowDualLower;
  std::vector<double> rowDualUpper;
  std::vector<double> implRowDualLower;
  std::vector<double> implRowDualUpper;
  std::vector<HighsInt> rowDualLowerSource;
  std::vector<HighsInt> rowDualUpperSource;
  std::vector<std::set<HighsInt>> colImplSourceByRow;
  std::vector<std::set<HighsInt>> implRowDualSourceByCol;

  // implied bounds on values of primal and dual rows computed from the bounds
  // of primal and dual variables
  HighsLinearSumBounds impliedRowBounds;
  HighsLinearSumBounds impliedDualRowBounds;

  std::vector<HighsInt> changedRowIndices;
  std::vector<HighsBool> changedRowFlag;
  std::vector<HighsInt> changedColIndices;
  std::vector<HighsBool> changedColFlag;

  std::vector<std::pair<HighsInt, HighsInt>> substitutionOpportunities;

  std::unordered_map<HighsInt,
                     HighsHashTree<std::pair<HighsInt, HighsInt>, double>>
      liftingOpportunities;

  // set with the sizes and indices of equation rows sorted by the size and a
  // vector to access there iterator positions in the set by index for quick
  // removal
  std::set<std::pair<HighsInt, HighsInt>> equations;
  std::vector<std::set<std::pair<HighsInt, HighsInt>>::iterator> eqiters;

  bool shrinkProblemEnabled;
  size_t reductionLimit;
  size_t last_reduction_;
  size_t num_check_limits_;

  // vectors storing singleton rows and columns
  std::vector<HighsInt> singletonRows;
  std::vector<HighsInt> singletonColumns;

  // flags to mark rows/columns as deleted
  std::vector<HighsBool> rowDeleted;
  std::vector<HighsBool> colDeleted;

  // flags to skip repeated single-equation handling (dual fixing) on unchanged
  // rows
  std::vector<HighsBool> singleEquationChecked;
  // whether a column may be in a row with that flag. A change of a column
  // without this mark need not walk the column to clear the flags of its rows.
  // The mark can be out of date, but is never missing: a row that gets another
  // column is changed itself, and loses its flag
  std::vector<HighsBool> colInCheckedEquation;

  // HighsHashHelpers::sparse_monomial of each index, computed once for the
  // hashes of parallel row and column detection
  std::vector<std::uint64_t> sparseMonomials;

  std::vector<uint16_t> numProbes;

  int64_t probingContingent;
  HighsInt probingNumDelCol;
  HighsInt numProbed;

  // counters for number of deleted rows and columns
  HighsInt numDeletedRows;
  HighsInt numDeletedCols;

  // store old problem sizes to compute percentage reductions in
  // presolve loop
  HighsInt oldNumCol;
  HighsInt oldNumRow;
  bool probingEarlyAbort;

  // whether to check that the aggregator does not lose the symmetry of the
  // model, the work spent on that so far, and whether it did
  bool checkAggregatorSymmetry = false;
  int64_t aggregatorSymmetryWork = 0;
  bool aggregatorLostSymmetry_ = false;

  enum class Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
    kStopped,
    kOutOfMemory,
    kException,
    kSymmetryLost
  };

  struct StatusResult {
   private:
    bool my_flag;
    Result my_result;

   public:
    // clang-format off
    StatusResult(bool flag) : my_flag(flag), my_result(Result::kOk) {};
    // clang-format on
    StatusResult(Result result) : my_result(result) {
      my_flag = (result == Result::kOk);
    };
    explicit operator bool() const { return my_flag; };
    explicit operator Result() const { return my_result; };
  };

  HighsPresolveStatus presolve_status_;
  HPresolveAnalysis analysis_;

  // private functions for different shared functionality and matrix
  // modification

  bool reducedToEmpty() const {
    return numDeletedCols == model->num_col_ &&
           numDeletedRows == model->num_row_;
  }

  bool hasPresolveDataStructures() const { return colDeleted.size() > 0; }

  void chooseRules();

  void link(HighsInt pos);

  void unlink(HighsInt pos);

  void markChangedRow(HighsInt row);

  void markChangedCol(HighsInt col);

  double getMaxAbsColVal(HighsInt col) const;

  double getMaxAbsRowVal(HighsInt row) const;

  // whether the row cannot determine a column with this coefficient. A miss of
  // the feasibility tolerance in the row then moves the column by one or more,
  // and substituting the column magnifies the rounding errors of the row
  bool isTinyInRow(HighsInt row, double val) const;

  bool checkUpdateColImpliedBounds(HighsInt row, double* rowLower = nullptr,
                                   double* rowUpper = nullptr) const;

  // bounds on the errors of the terms of a row
  struct TermErrors {
    // from the coefficients, or negative if they are not known yet
    double coefficients = -1.0;
    // from the bounds of the columns: the largest, that of its column, and the
    // largest of the other columns
    double bounds = 0.0;
    double otherBounds = 0.0;
    HighsInt col = -1;

    // from the bounds of all columns but this one
    double boundsWithout(HighsInt skipCol) const {
      return col == skipCol ? otherBounds : bounds;
    }
    double without(HighsInt skipCol) const {
      return std::max(coefficients, boundsWithout(skipCol));
    }
  };

  // errors are those of the row, or not known yet
  Result updateColImpliedBounds(HighsInt row, HighsInt col, double val,
                                TermErrors& errors);

  Result updateColImpliedBounds(HighsInt row);

  bool checkUpdateRowDualImpliedBounds(HighsInt col,
                                       double* dualRowLower = nullptr,
                                       double* dualRowUpper = nullptr) const;

  void updateRowDualImpliedBounds(HighsInt row, HighsInt col, double val);

  void updateRowDualImpliedBounds(HighsInt col);

  void resetColImpliedBounds(HighsInt col, HighsInt row = -1);

  void resetRowDualImpliedBounds(HighsInt row, HighsInt col = -1);

  void resetColImpliedBoundsDerivedFromRow(HighsInt row);

  void resetColImpliedBoundsDerivedFromRowSide(HighsInt row, bool isLowerSide,
                                               HighsInt skipCol = -1);

  void resetRowDualImpliedBoundsDerivedFromCol(HighsInt col);

  void resetRowDualImpliedBoundsIfDualSideLost(HighsInt col, bool isLowerBound);

  void matrixNonZeroChanged(HighsInt row, HighsInt col, double oldCoef,
                            double newCoef, bool rowIsDeleted,
                            bool colIsDeleted);

  void changeRowLower(HighsInt row, double newLower,
                      bool skipRowDualUpdate = false);

  void changeRowUpper(HighsInt row, double newUpper,
                      bool skipRowDualUpdate = false);

  void addToRowLower(HighsInt row, const HighsCDouble& delta);

  void addToRowUpper(HighsInt row, const HighsCDouble& delta);

  // whether coef * scale can be taken as an integer
  bool isIntegral(double coef, double scale) const;

  bool rowCoefficientsIntegral(HighsInt row, double scale) const;

  bool isBinary(HighsInt col) const;

  bool isImpliedFree(HighsInt col) const;

  bool isDualImpliedFree(HighsInt row) const;

  bool isDualImpliedLeq(HighsInt row) const;

  bool isDualImpliedLeq(HighsInt row, double implUpper) const;

  bool isDualImpliedGeq(HighsInt row) const;

  bool isDualImpliedGeq(HighsInt row, double implLower) const;

  void dualImpliedFreeGetRhsAndRowType(HighsInt row, double& rhs,
                                       HighsPostsolveStack::RowType& rowType,
                                       bool relaxRowDualBounds = false);

  bool isEquation(HighsInt row) const;

  bool reducedModelIsAccepted() const;

  // Is the row a cut? After a root restart the cuts of the LP are rows of the
  // model until presolve is done, when they move back to the cut pool. A cut
  // can be valid only because of a row of the model, so no such row may be
  // weakened or removed because of a cut row.
  bool isCutRow(HighsInt row) const;

  // Is the row an equation that holds in the model without its cut rows?
  bool isModelEquation(HighsInt row) const;

  bool isRanged(HighsInt row) const;

  bool isRedundant(HighsInt row, double sumLower, double sumUpper) const;

  bool isRedundant(HighsInt row) const;

  bool yieldsImpliedLowerBound(HighsInt row, double val) const;

  bool yieldsImpliedUpperBound(HighsInt row, double val) const;

  bool isImpliedEquationAtLower(HighsInt row) const;

  bool isImpliedEquationAtLower(HighsInt row, double implDualLower) const;

  bool isImpliedEquationAtUpper(HighsInt row) const;

  bool isImpliedEquationAtUpper(HighsInt row, double implDualUpper) const;

  StatusResult isImpliedIntegral(HighsInt col);

  StatusResult isImpliedInteger(HighsInt col) const;

  // whether the cost of column col can bear that its value is rounded to an
  // integer. val is its coefficient in the row that gives the value, and miss
  // is how far the side is from one that gives an integer
  bool costBearsMiss(HighsInt col, double val, double miss) const;

  // give the rows of a column that becomes an implied integer room for what its
  // value can miss the integer by
  void recordImpliedIntegerMiss(HighsInt col);

  StatusResult convertImpliedInteger(HighsInt col, HighsInt row = -1,
                                     bool skipInputChecks = false);

  bool isLowerImplied(HighsInt col) const;

  bool isLowerImplied(HighsInt col, double implLower) const;

  bool isLowerStrictlyImplied(HighsInt col, double* tolerance = nullptr) const;

  bool isUpperImplied(HighsInt col) const;

  bool isUpperImplied(HighsInt col, double implUpper) const;

  bool isUpperStrictlyImplied(HighsInt col, double* tolerance = nullptr) const;

  bool isStrictlyImpliedForDual(HighsInt col, bool isLowerBound) const;

  HighsInt countFillin(HighsInt row);

  void reinsertEquation(HighsInt row);

  void clearLiftingOpportunities(HighsInt row) {
    auto search = liftingOpportunities.find(row);
    if (search != liftingOpportunities.end()) search->second.clear();
  };

#ifndef NDEBUG
  void debugPrintRow(HighsPostsolveStack& postsolve_stack, HighsInt row);
#endif

  HighsInt findNonzero(HighsInt row, HighsInt col);

  bool okSetupErrors();

  bool okFromCSC(const std::vector<double>& Aval,
                 const std::vector<HighsInt>& Aindex,
                 const std::vector<HighsInt>& Astart);

  bool okFromCSR(const std::vector<double>& ARval,
                 const std::vector<HighsInt>& ARindex,
                 const std::vector<HighsInt>& ARstart);

  void toCSC(std::vector<double>& Aval, std::vector<HighsInt>& Aindex,
             std::vector<HighsInt>& Astart);

  void getRowPositions(HighsInt row,
                       std::vector<HighsInt>& myrowpositions) const;

  void storeRow(HighsInt row);

  HighsTripletPositionSlice getStoredRow() const;

  HighsTripletListSlice getColumnVector(HighsInt col) const;

  HighsTripletTreeSlicePreOrder getRowVector(HighsInt row) const;

  HighsTripletTreeSliceInOrder getSortedRowVector(HighsInt row) const;

  void markRowDeleted(HighsInt row);

  void markColDeleted(HighsInt col);

  Result fixColToLower(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result fixColToUpper(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result fixColToZero(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result transformColumn(HighsPostsolveStack& postsolve_stack, HighsInt col,
                         double scale, double constant);

  void scaleRow(HighsInt row, double scale, bool integral = false);

  void scaleStoredRow(HighsInt row, double scale, bool integral = false);

  // makes the coefficients and the side of an equation integral
  void scaleToIntegral(HighsInt row, double scale);

  // takes back the scales below 1 that made the row integral, since a reduction
  // is about to add to it. what that leaves could be within the tolerances of
  // the scaled row, but not within those of the row before. if the row is
  // integral afterwards, it is scaled again. returns the factor
  double restoreUnit(HighsInt row);

  // if every coefficient of the stored row is a multiple of 1 / scale, then so
  // is its activity at integral points. rounds each side that is within its
  // rounding error of such a multiple. cuts and propagation in the search do
  // not know that error, and a large scale magnifies it
  void roundSidesToMultiples(HighsInt row, double scale);

  void substitute(HighsInt row, HighsInt col, double rhs,
                  bool rowDualBoundRelaxed);

  // the errors are those of the new bounds
  Result changeColUpper(HighsInt col, double newUpper, double error = 0.0,
                        double valueError = 0.0);

  Result changeColLower(HighsInt col, double newLower, double error = 0.0,
                        double valueError = 0.0);

  Result changeColBounds(HighsInt col, double newLower, double newUpper,
                         double lowerError = 0.0, double upperError = 0.0);

  Result checkColBounds(HighsInt col, bool* isFixed = nullptr);

  void changeRowDualUpper(HighsInt row, double newUpper);

  void changeRowDualLower(HighsInt row, double newLower);

  void changeImplColUpper(HighsInt col, double newUpper, HighsInt originRow);

  void changeImplColLower(HighsInt col, double newLower, HighsInt originRow);

  void changeImplRowDualUpper(HighsInt row, double newUpper,
                              HighsInt originCol);

  void changeImplRowDualLower(HighsInt row, double newLower,
                              HighsInt originCol);

  void moveCutsToPool(HighsPostsolveStack& postsolve_stack);

  Result scaleMIP(HighsPostsolveStack& postsolve_stack);

  Result applyConflictGraphSubstitutions(HighsPostsolveStack& postsolve_stack,
                                         HighsInt& numDelCol,
                                         HighsDomain* domain = nullptr);

  Result fastPresolveLoop(HighsPostsolveStack& postsolve_stack);

  // In HPresolveMainLoop.cpp, with the list of the rules that take long
  class MainLoop;
  Result presolve(HighsPostsolveStack& postsolve_stack);
  // For an LP, before the data structures of the rules are set up
  Result sweepLp(HighsPostsolveStack& postsolve_stack);
  void dropSmallTerms();

  Result checkTimeLimit();

  Result checkLimits(HighsPostsolveStack& postsolve_stack);

  void storeCurrentProblemSize();

  double problemSizeReduction() const;

  void computeColBounds(
      HighsInt col, HighsInt boundCol = -1, double boundColValue = -kHighsInf,
      HighsInt boundColCoeffPattern = 0, double* lowerBound = nullptr,
      double* upperBound = nullptr, double* worstCaseLowerBound = nullptr,
      double* worstCaseUpperBound = nullptr, double worstCaseStop = kHighsInf);

  template <typename storageFormat>
  HighsCDouble computeDynamism(const HighsMatrixSlice<storageFormat>& vector) {
    double minAbsCoef = kHighsInf;
    double maxAbsCoef = -kHighsInf;
    for (const auto& nonzero : vector) {
      double absCoef = std::abs(nonzero.value());
      minAbsCoef = std::min(minAbsCoef, absCoef);
      maxAbsCoef = std::max(maxAbsCoef, absCoef);
    }
    return static_cast<HighsCDouble>(maxAbsCoef) /
           static_cast<HighsCDouble>(minAbsCoef);
  }

  bool silentLog() const;

 public:
  /// the entries that a search through a matrix may look at, in proportion to
  /// the number of its nonzeros
  static int64_t baseWorkLimit(int64_t numNonzeros) {
    return std::max(int64_t{10} * numNonzeros, int64_t{10000000});
  }

  // for LP presolve
  void setInput(HighsLp& model_, const HighsOptions& options_,
                const HighsInt presolve_reduction_limit,
                HighsTimer* timer = nullptr);

  // for MIP presolve
  void setInput(HighsMipSolver& mipsolver,
                const HighsInt presolve_reduction_limit);

  bool okSetupPresolveDataStructures();
  void setupSubstitutionOpportunities();

  HighsInt numNonzeros() const { return int(Avalue.size() - freeslots.size()); }

  void shrinkProblem(HighsPostsolveStack& postsolve_stack);

  // set up the data of the MIP solver for the model again, after its rows and
  // columns have been renumbered
  void rebuildMipData(const HighsPostsolveStack& postsolve_stack,
                      const std::vector<HighsInt>& newColIndex,
                      const std::vector<HighsInt>& newRowIndex);

  // merge each class of interchangeable columns into one column. the model has
  // to have its matrix, and the presolve data structures are not updated
  void mergeColumns(HighsPostsolveStack& postsolve_stack);

  // relative error that is assumed for a value that is not computed from other
  // coefficients. it is a multiple of the rounding error of a double, so that a
  // coefficient that is kept although it is close to its error bound is still
  // accurate to a few percent
  static constexpr double kCoefficientError = 1e-14;

  // up to this the error of a column bound goes to the search relative to the
  // bound, see passOnBoundError. it is that of a hundred values
  static constexpr double kMaxRelativeBoundError = 100 * kCoefficientError;

  // the size of a rounding, for each kCoefficientError in an error bound
  static constexpr double kRoundingShare = 2.220446049250313e-16 / 1e-14;

  // what is left of a sum in an LP can be a rounding error only up to this share
  // of the largest term that cancelled. this assumes that the costs of an LP are
  // accurate to nine digits, so a cost that is smaller than that beside the ones
  // that cancel is lost
  static constexpr double kCancelledShare = 1e-9;

  // rounded is whether value stands for a rounding error of the sides
  void increaseRowMagnitude(HighsInt row, double value, bool rounded = true) {
    if (std::abs(value) == kHighsInf) return;
    rowMagnitude[row] = std::max(rowMagnitude[row], std::abs(value));
    if (rounded && value != 0.0) rowRounded[row] = true;
  }

  // a row gets a multiple of another one, and with it what that one has lost
  void inheritLostTerms(HighsInt row, HighsInt from, double scale) {
    if (rowLostTerms[from] != 0.0)
      rowLostTerms[row] += std::abs(scale) * rowLostTerms[from];
  }

  // whether a value has so few binary digits that no rounding has reached it. a
  // rounded result has all 53 of them, unless the exact one is as short. so if
  // values are short and so is their sum or product, then that is exact
  static bool isShort(double val) {
    constexpr double kDigits = 1048576.0;
    constexpr double kLargest = 8589934592.0;
    if (std::abs(val) == kHighsInf) return true;
    if (std::abs(val) > kLargest || val * kDigits != std::floor(val * kDigits))
      return false;
    // what is left of val with 40 binary digits
    const double shifted = val * 8193.0;
    return shifted - (shifted - val) == val;
  }

  // a side of the row has had this value
  void recordSide(HighsInt row, double side) {
    increaseRowMagnitude(row, side, !isShort(side));
    if (std::abs(side) != kHighsInf)
      rowLargestSide[row] = std::max(rowLargestSide[row], std::abs(side));
  }

  // the largest side that a row has had
  double sideMagnitude(HighsInt row) const {
    double magnitude = rowMagnitude[row];
    if (model->row_lower_[row] != -kHighsInf)
      magnitude = std::max(magnitude, std::abs(model->row_lower_[row]));
    if (model->row_upper_[row] != kHighsInf)
      magnitude = std::max(magnitude, std::abs(model->row_upper_[row]));
    return magnitude;
  }

  // bound on the rounding error of the sides of a row. a row that is added to
  // another one leaves the larger error of the two there, but what they have
  // lost adds up
  double sideError(HighsInt row) const {
    return std::max(kHighsTiny * std::max(1.0, sideMagnitude(row)),
                    rowLostTerms[row]);
  }

  // whether the coefficient at pos has a larger error than one of the model,
  // because it is what is left of others
  bool isInexact(HighsInt pos) const {
    return Aerror[pos] > 2.0 * kCoefficientError * std::abs(Avalue[pos]);
  }

  // whether presolve has computed the coefficient at pos and has rounded it
  bool isComputed(HighsInt pos) const {
    return Aerror[pos] > 1.5 * kCoefficientError * std::abs(Avalue[pos]);
  }

  // how far each row can be off because presolve has rounded the coefficients
  // that it computed
  std::vector<double> rowRoundings() const;

  // whether a coefficient is an integer that no rounding has touched. sums and
  // products of such integers are exact, so their errors don't add up
  static bool isExactInteger(double val, double error) {
    return val == std::floor(val) && std::abs(val) <= 9007199254740992.0 &&
           error <= 1.5 * kCoefficientError * std::abs(val);
  }

  // the same for one with few binary digits, see isShort
  static bool isExactShort(double val, double error) {
    return error <= 1.5 * kCoefficientError * std::abs(val) && isShort(val);
  }

  // whether a product is stored without a rounding error. that it is an integer
  // or short doesn't show that: 2^24 - 2^-32 is stored as 2^24
  static bool isExactProduct(double val1, double val2) {
    return static_cast<double>(static_cast<HighsCDouble>(val1) * val2 -
                               val1 * val2) == 0.0;
  }

  // the error bound of a value that isn't exact. one that is an integer or short
  // would count as exact with the error of a coefficient of the model. the bound
  // is between the limits of isExactInteger and isInexact, so that the rounding
  // of a later scaling doesn't take it past either
  static double errorOfInexact(double val, double error) {
    return val == std::floor(val) || isShort(val)
               ? std::max(error, 1.75 * kCoefficientError * std::abs(val))
               : error;
  }

  // the error bound of a result once it is stored as a double
  static double errorOfStored(const HighsCDouble& val, double error) {
    const double stored = static_cast<double>(val);
    return static_cast<double>(val - stored) != 0.0
               ? errorOfInexact(stored, error)
               : error;
  }

  // error bound of scale times the coefficient at pos. a product of integers is
  // exact, and so is a short one of short values, see unroundedMultiple. any
  // other is rounded, also if it looks like an integer
  double errorOfMultiple(HighsInt pos, double scale) const {
    const double error = std::abs(scale) * Aerror[pos];
    return (scale == std::floor(scale) &&
            isExactInteger(Avalue[pos], Aerror[pos])) ||
                   (isShort(scale) && isExactShort(Avalue[pos], Aerror[pos]) &&
                    isShort(scale * Avalue[pos]))
               ? error
               : error + kCoefficientError * std::abs(scale * Avalue[pos]);
  }

  // scale times a coefficient. the error bound is that of errorOfMultiple or
  // errorOfProduct, which show whether both are exact. their product is then
  // not rounded before it goes into a sum: if most of the sum cancels, what is
  // left would miss its right value by the digits that rounding took away
  static HighsCDouble unroundedMultiple(double scale, double val,
                                        double error) {
    const double product = scale * val;
    return isExactInteger(product, error) || isExactShort(product, error)
               ? static_cast<HighsCDouble>(scale) * val
               : HighsCDouble(product);
  }

  // whether two coefficients are exact and their sum in extended precision too
  static bool areExact(double val1, double error1, double val2, double error2) {
    return (isExactInteger(val1, error1) && isExactInteger(val2, error2)) ||
           (isExactShort(val1, error1) && isExactShort(val2, error2));
  }

  // error bound of the sum of two coefficients
  static double errorOfSum(const HighsCDouble& val1, double error1,
                           const HighsCDouble& val2, double error2) {
    const double rounded1 = static_cast<double>(val1);
    const double rounded2 = static_cast<double>(val2);
    const double sum = static_cast<double>(val1 + val2);
    const bool exact = areExact(rounded1, error1, rounded2, error2);
    // the sum of a rounded value and another can be an integer without a rounding
    // error of its own
    return exact ? errorOfStored(val1 + val2, kCoefficientError * std::abs(sum))
                 : errorOfInexact(sum, error1 + error2);
  }

  // adds a term with an error bound to the cost of a column. what may only be
  // the rounding error of the costs that cancelled is dropped
  // magnitude is the costMagnitude of the column that val comes from, scaled
  void addToCost(HighsInt col, const HighsCDouble& val, double error,
                 double magnitude);

  // a coefficient and its error bound
  using Coefficient = std::pair<double, double>;
  Coefficient getCoefficient(HighsInt pos) const {
    return {Avalue[pos], Aerror[pos]};
  }

  // the integer that val misses only because it was stored, or else val
  static double withoutStorageError(double val) {
    const double integer = std::round(val);
    return HighsIntegers::isStorageError(integer - val, integer) ? integer
                                                                 : val;
  }

  // the coefficient that restoreUnit gives the nonzero at pos
  Coefficient getRestoredCoefficient(HighsInt pos) const {
    const double unit = rowUnit[Arow[pos]];
    if (unit == 1.0) return getCoefficient(pos);
    return {withoutStorageError(Avalue[pos]) * unit, Aerror[pos] * unit};
  }

  // error bound of scale times coef, where scale has the relative error that
  // substitutionError gives. a decimal isn't exact: 1e7 times 0.3 is 3e6, but
  // 1e7 times the double next to 0.3 is not
  static double errorOfScaled(const Coefficient& coef, double scale,
                              double scaleError) {
    const double error =
        std::abs(scale) * (coef.second + std::abs(coef.first) * scaleError);
    const bool exact =
        scaleError == 0.0 && (isExactInteger(coef.first, coef.second) ||
                              isExactShort(coef.first, coef.second));
    return exact ? error : errorOfInexact(scale * coef.first, error);
  }

  // error bound of what the substitution of a column adds to a row: coef is the
  // coefficient of the column there, pivot that in the equation, and other that
  // of another column in the equation
  static double errorOfProduct(const Coefficient& coef,
                               const Coefficient& pivot,
                               const Coefficient& other);

  // whether a reduction may leave the coefficient val in a column, given the
  // error that it has at most. each later reduction reads it as exact. so it
  // must be known about as well as a coefficient of the model, or its error
  // must not count over the bounds of the column. else the reduction isn't done
  bool isAccurate(HighsInt col, double val, double error) const;

  // whether a term of the column has a limit
  bool hasBothBounds(HighsInt col) const {
    return model->col_lower_[col] != -kHighsInf &&
           model->col_upper_[col] != kHighsInf;
  }

  // the largest term of the column with the coefficient val. a small part of
  // the error bound covers the rounding error of val
  double largestTerm(HighsInt col, double val, double error) const {
    const double size = std::abs(val) + 0.05 * error;
    return size == 0.0 ? 0.0
                       : size * std::max(std::abs(model->col_lower_[col]),
                                         std::abs(model->col_upper_[col]));
  }

  // whether a row still holds within the feasibility tolerance, at each value
  // of the column, if it loses the coefficient val. however small that is, its
  // term can have any size if the column has no bound, and counts if a bound is
  // far out. a sub-MIP needs only bounds: the MIP checks each point it gets
  // from there, and trusts nothing else of it
  bool canLose(HighsInt col, double val, double error = 0.0) const;

  // whether the coefficient stays accurate if val is added to it once the row
  // has its old unit back. val has to be computed as the reduction does it: a
  // rounding error of a large coefficient that the reduction leaves, but this
  // test doesn't see, would stay in the row as a tiny coefficient
  bool staysAccurate(HighsInt row, HighsInt col, HighsCDouble val,
                     double error);

  // relative error of the factor in substcol = scale * staycol + offset. row is
  // the equation that it comes from, or -1 if the bounds of substcol are the
  // values of the two sides
  double substitutionError(HighsInt substcol, HighsInt staycol, double offset,
                           double scale, HighsInt row = -1);

  // whether the substitution leaves accurate coefficients only
  bool substitutionIsAccurate(HighsInt substcol, HighsInt staycol,
                              double offset, double scale, HighsInt row = -1);

  // the same for a free column that is substituted by the stored row
  bool substitutionIsAccurate(HighsInt row, HighsInt col);

  // a term of a row moves to its sides, with the error of the coefficient
  void passOnCoefficientError(HighsInt pos, double value) {
    if (isInexact(pos))
      increaseRowMagnitude(Arow[pos], Aerror[pos] * value / kHighsTiny);
  }

  // largest value of a column that is known, or zero. as long as a column has
  // no bound, a row that holds it can only give this column one
  double largestValue(HighsInt col) const;

  // error of the bounds of a column that the activities of its rows use. an
  // implied bound that is tighter has room for its error already
  double usedBoundError(HighsInt col) const;

  // error of the value that a column has if it is fixed at the bound. if the
  // bounds meet, one of them can have been moved to the other, or have met it
  // by its own error. the right value can then be off by the error of either
  double errorAtLower(HighsInt col) const {
    return boundsMeet(col)
               ? largerBoundError(col)
               : std::max(colLowerError[col], colLowerValueError[col]);
  }
  double errorAtUpper(HighsInt col) const {
    return boundsMeet(col)
               ? largerBoundError(col)
               : std::max(colUpperError[col], colUpperValueError[col]);
  }
  bool boundsMeet(HighsInt col) const {
    return model->col_lower_[col] >= model->col_upper_[col];
  }
  double largerBoundError(HighsInt col) const {
    return std::max({colLowerError[col], colLowerValueError[col],
                     colUpperError[col], colUpperValueError[col]});
  }

  // how far a bound that the row implies for the column can be off as a value.
  // it has moved by the error of the row, to be valid, and the right one can be
  // as far again. errors has the term errors of the rows that are known
  double impliedBoundError(HighsInt row, HighsInt col,
                           HighsHashTable<HighsInt, TermErrors>& errors) const;

  // how far the activity of a row can be off by the errors of the implied
  // bounds that it uses
  double impliedBoundErrors(HighsInt row) const;

  // bounds on the rounding errors of the terms of a row: the error of a
  // coefficient counts over the bounds of its column, and that of a bound times
  // the coefficient. if large terms cancel, then neither the sides nor the
  // activity of the row show it
  TermErrors termErrors(HighsInt row) const;

  // the largest of them. a new bound of skipCol doesn't depend on the old one
  double termError(HighsInt row, HighsInt skipCol = -1) const {
    return termErrors(row).without(skipCol);
  }

  // whether the sides, the coefficients and the bounds of the columns of a row
  // are exact and short. so is what the sides leave of the activity then
  bool isExactRow(HighsInt row) const;

  // the error that a row has, with that of its coefficients
  std::vector<double> rowMagnitudeWithTerms() const;
  void passOnRowErrors();

  // a value of the search in this row can be off by the error of the bounds of
  // the column. the search knows the bounds, but not their errors
  void passOnBoundError(HighsInt row, HighsInt col, double val);

  // how far a row may miss its sides: the feasibility tolerance, or the
  // rounding error of the sides if that is larger
  double rowTolerance(HighsInt row) const {
    return std::max(primal_feastol, sideError(row));
  }

  // how far points may miss a row that goes as redundant: the feasibility
  // tolerance, but not in the scale of a row that was scaled down. 1e-6 there
  // can be a violation of 100 in the original row. a clique that follows from
  // the original row would then cut off points that the row no longer does
  double redundancyTolerance(HighsInt row) const {
    if (rowShrinkage[row] == 1.0) return primal_feastol;
    return std::min(primal_feastol, std::max(primal_feastol * rowShrinkage[row],
                                             sideError(row)));
  }

  // a row that holds scale times row from takes its place
  void inheritShrinkage(HighsInt row, HighsInt from, double scale) {
    if (rowShrinkage[from] != 1.0)
      rowShrinkage[row] =
          std::min(rowShrinkage[row], rowShrinkage[from] * std::abs(scale));
  }

  // how far the implied bound of a row dual may have the wrong sign if the row
  // is then used as an equation at one of its sides. this costs the value of
  // the dual times the slack of the row, which can be large, so a MIP allows
  // none
  double rowDualSignTolerance() const {
    return mipsolver == nullptr ? options->dual_feasibility_tolerance : 0.0;
  }

  // tolerance for rounding a side of a row to an integer after multiplying it
  // by scale, which magnifies the rounding error of the side. it moves a side
  // to the nearest integer at most
  double roundingTolerance(HighsInt row, double scale = 1.0) const {
    return std::min(0.5,
                    std::max(primal_feastol, sideError(row) * std::abs(scale)));
  }

  // how far a row can be off by the errors of the coefficients that presolve has
  // computed. a row of integer columns can miss an integer by that. a column
  // without a bound doesn't count: its term would hide any miss, and the search
  // need not end if the row has no solution
  double computedTerms(HighsInt row) const {
    double miss = 0.0;
    const auto rowVector = getRowVector(row);
    for (auto it = rowVector.begin(); it != rowVector.end(); ++it) {
      const HighsInt pos = it.position();
      const HighsInt col = Acol[pos];
      if (!isComputed(pos) || model->col_lower_[col] == -kHighsInf ||
          model->col_upper_[col] == kHighsInf)
        continue;
      miss += Aerror[pos] * std::max(std::abs(model->col_lower_[col]),
                                     std::abs(model->col_upper_[col]));
    }
    return miss;
  }

  // whether the rounding error of a row stays within the tolerance of the other
  // rows of column col, and in a MIP of the objective, if the row is used to
  // substitute the column there. val is the coefficient of the column in the
  // row. sides that presolve has not changed are exact, but the values of the
  // other columns are rounded. if val is small, the objective can multiply that
  // beyond the tolerance
  bool rowErrorFits(HighsInt row, HighsInt col, double val) const {
    if (rowMagnitude[row] == 0.0) {
      if (mipsolver == nullptr || model->col_cost_[col] == 0.0) return true;
      const double rounding =
          std::numeric_limits<double>::epsilon() *
          std::max(sideMagnitude(row),
                   termErrors(row).coefficients / kCoefficientError) /
          std::abs(val);
      return std::abs(model->col_cost_[col]) * rounding <= primal_feastol;
    }
    const double error = sideError(row) / std::abs(val);
    // against the cost, an error within the tolerance counts as the size of a
    // rounding. the bound itself would also refuse rows with large sides, which
    // a proof of infeasibility can need
    const double share = error > primal_feastol ? 1.0 : kRoundingShare;
    if (mipsolver != nullptr &&
        std::abs(model->col_cost_[col]) * share * error > primal_feastol)
      return false;
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      if (nonzero.index() != row &&
          std::abs(nonzero.value()) * rowUnit[nonzero.index()] * error >
              rowTolerance(nonzero.index()))
        return false;
    return true;
  }

  // a row that gives a column its value passes its rounding error on to the
  // other rows of the column. val is the coefficient of the column in the row.
  // rounded is whether the value differs from what the row gives
  void passOnSideError(HighsInt row, HighsInt col, double val, bool rounded) {
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      increaseRowMagnitude(nonzero.index(),
                           nonzero.value() * (sideMagnitude(row) / val),
                           rounded || rowRounded[row]);
    if (rowLostTerms[row] != 0.0)
      for (const HighsSliceNonzero& nonzero : getColumnVector(col))
        if (nonzero.index() != row)
          inheritLostTerms(nonzero.index(), row, nonzero.value() / val);
  }

  // the value of column col can be off by this error. its rows get as much room
  void passOnError(HighsInt col, double error) {
    if (error == 0.0) return;
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      increaseRowMagnitude(nonzero.index(),
                           nonzero.value() * (error / kHighsTiny));
  }

  double relativeError(HighsInt pos) const {
    return pos == -1 ? kCoefficientError : Aerror[pos] / std::abs(Avalue[pos]);
  }

  // returns the bound num / den of a column without the rounding error of the
  // division, if that error alone can keep it from being an integer. from 1e9
  // on a few units in the last place are more than the feasibility tolerance,
  // and rounding the bound of an integer column would cut the integer off. a
  // bound that the division gives exactly keeps its fraction
  double removeQuotientError(double bound, const HighsCDouble& num,
                             double den) const {
    const double integer = std::round(bound);
    const double error = std::abs(bound - integer);
    if (mipsolver == nullptr || !(error > primal_feastol) ||
        error > std::min(0.25, 4 * std::numeric_limits<double>::epsilon() *
                                   std::abs(bound)) ||
        static_cast<HighsCDouble>(bound) * den - num == 0.0)
      return bound;
    return integer;
  }

  // whether the coefficient val of column col can be dropped from a row. the
  // sides of an inequality are relaxed for the term, but not those of an
  // equation (row = -1: of the rows that Fourier-Motzkin makes). such a row
  // then misses by the term, and a later reduction can divide that by a small
  // coefficient: it moves the value of a column by far more, or rounds the
  // bound of an integer column past an integer. so in an equation only a term
  // within the rounding error of the sides is negligible. half of the bound on
  // that error remains for the sides
  bool isCancelled(double val, HighsInt row, HighsInt col, double error) const {
    double maxTerm = options->small_matrix_value;
    if (mipsolver != nullptr && row == -1)
      maxTerm = kHighsTiny;
    else if (isEquation(row))
      maxTerm = std::min(primal_feastol, 0.5 * sideError(row));
    return isCancelled(val, col, error, maxTerm);
  }

  // maxTerm is the largest term val * col that is negligible
  bool isCancelled(double val, HighsInt col, double error,
                   double maxTerm) const;

  // relaxes the sides of a row by what the term val * col can contribute, so
  // that dropping the term does not cut off a point. The row would be too tight
  // by at most small_matrix_value, but if it holds another coefficient of that
  // size, an integer column can have to move by one to make up for it
  // An equation keeps equal sides, unless relax_equation is set
  void relaxRowForTerm(HighsInt row, HighsInt col, double val, double error,
                       bool relax_equation = false);

  void addToMatrix(const HighsInt row, const HighsInt col, const double val) {
    addToMatrix(row, col, val, kCoefficientError * std::abs(val));
  }

  void addToMatrix(const HighsInt row, const HighsInt col,
                   const HighsCDouble& val, const double error);

  // replaces the value of an existing nonzero. If the new value is known, use
  // this instead of adding the difference to the old value: the sum has the
  // rounding error of the old value, which can be far larger than the new one.
  // A new value that the reduction chooses does not inherit the error bound of
  // the old one
  void setNonzero(HighsInt pos, double val) {
    setNonzero(pos, val, kCoefficientError * std::abs(val));
  }

  void setNonzero(HighsInt pos, double val, double error);

  // rounds to the nearest double, or to the next one if that is smaller
  static double roundUp(const HighsCDouble& val);

  // replaces nonzeros of a row and shifts the given row side, so that nothing
  // changes for a column at the given bound. Leaves the row alone and returns
  // false if the shifted side cannot be stored accurately.
  struct NonzeroChange {
    HighsInt pos;
    double val;
    double colBound;
  };
  // error is that of the new values, in addition to that of storing them.
  bool replaceNonzeros(HighsInt row, bool isUpper,
                       const std::vector<NonzeroChange>& changes, double error);

  bool addToMatrix(HighsPostsolveStack& postsolve_stack,
                   const std::vector<double>& row_lower,
                   const std::vector<double>& row_upper,
                   const std::vector<std::vector<HighsInt>>& row_indices,
                   const std::vector<std::vector<double>>& row_values,
                   const std::vector<std::vector<double>>& row_errors = {});

  bool addToMatrix(HighsPostsolveStack& postsolve_stack, double row_lower,
                   double row_upper, const std::vector<HighsInt>& row_indices,
                   const std::vector<double>& row_values,
                   const std::vector<double>& row_errors = {});

  Result normaliseCliqueRows(HighsPostsolveStack& postsolve_stack);

  Result prepareProbing(HighsPostsolveStack& postsolve_stack, bool& firstCall);

  Result finaliseProbing(HighsPostsolveStack& postsolve_stack, bool firstCall,
                         HighsInt& numVarsFixed, HighsInt& numBndsTightened,
                         HighsInt& numVarsSubstituted,
                         HighsInt& liftedNonZeros);

  std::pair<int64_t, HighsInt> computeProbingScore(HighsInt col) const;

  Result enumerateAndProbe(HighsPostsolveStack& postsolve_stack,
                           bool& enumerates, bool probes);

  Result enumerateSolutions(bool& found);

  Result runProbing();

  Result liftingForProbing(HighsPostsolveStack& postsolve_stack);

  Result dominatedColumns(HighsPostsolveStack& postsolve_stack);

  Result doubletonEq(HighsPostsolveStack& postsolve_stack, HighsInt row,
                     HighsPostsolveStack::RowType rowType);

  Result singletonRow(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result emptyCol(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result singletonCol(HighsPostsolveStack& postsolve_stack, HighsInt col,
                      const bool timing = false);

  void substituteFreeCol(HighsPostsolveStack& postsolve_stack, HighsInt row,
                         HighsInt col, bool relaxRowDualBounds = false);

  Result emptyRow(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result rowPresolve(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result colPresolve(HighsPostsolveStack& postsolve_stack, HighsInt col,
                     const bool timing = false);

  Result detectDominatedCol(HighsPostsolveStack& postsolve_stack, HighsInt col,
                            bool handleSingletonRows = true);

  void computeLocks(
      HighsInt col, bool considerObjective,
      const std::function<bool(HighsInt, bool, bool)>& lockCallback) const;

  Result dualFixing(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result singletonColStuffing(HighsPostsolveStack& postsolve_stack,
                              HighsInt col);

  Result zeroCostSingleton(HighsPostsolveStack& postsolve_stack, HighsInt col);

  double computeImpliedLowerBound(HighsInt col, HighsInt boundCol = -1,
                                  double boundColValue = kHighsInf,
                                  HighsInt boundColCoeffPattern = 0);

  double computeImpliedUpperBound(HighsInt col, HighsInt boundCol = -1,
                                  double boundColValue = kHighsInf,
                                  HighsInt boundColCoeffPattern = 0);

  // the worst-case bounds alone; once the lower bound is at least stop or
  // the upper bound at most -stop, and not infinite in the direction of
  // the stop, any such value may be returned
  double computeWorstCaseLowerBound(HighsInt col, HighsInt boundCol = -1,
                                    double boundColValue = kHighsInf,
                                    HighsInt boundColCoeffPattern = 0,
                                    double stop = kHighsInf);

  double computeWorstCaseUpperBound(HighsInt col, HighsInt boundCol = -1,
                                    double boundColValue = kHighsInf,
                                    HighsInt boundColCoeffPattern = 0,
                                    double stop = kHighsInf);

  Result checkOriginalModelBounds();

  Result initialRowAndColPresolve(HighsPostsolveStack& postsolve_stack);

  HighsModelStatus run(HighsPostsolveStack& postsolve_stack);

  Result substitute(HighsInt substcol, HighsInt staycol, double offset,
                    double scale, HighsInt row = -1);

  Result removeFixedCol(HighsInt col);

  // error is that of the value
  Result removeFixedCol(HighsInt col, double fixval, double error = 0.0);

  void unlinkRow(HighsInt row);

  void removeRow(HighsInt row);

  Result removeDependentEquations(HighsPostsolveStack& postsolve_stack);

  Result removeDependentFreeCols(HighsPostsolveStack& postsolve_stack);

  Result aggregator(HighsPostsolveStack& postsolve_stack);

  // the model without the rows and columns deleted so far
  HighsLp getCurrentModel() const;

  // runs the aggregator, and returns kSymmetryLost if the model had
  // interchangeable binary columns before it and has none after it
  Result aggregatorCheckingSymmetry(HighsPostsolveStack& postsolve_stack);

  Result fourierMotzkin(HighsPostsolveStack& postsolve_stack,
                        HighsInt& numColsEliminated);

  Result removeRowSingletons(HighsPostsolveStack& postsolve_stack);

  Result presolveColSingletons(HighsPostsolveStack& postsolve_stack);

  Result presolveChangedRows(HighsPostsolveStack& postsolve_stack);

  Result presolveChangedCols(HighsPostsolveStack& postsolve_stack);

  Result removeDoubletonEquations(HighsPostsolveStack& postsolve_stack);

  Result strengthenInequalities(HighsPostsolveStack& postsolve_stack,
                                HighsInt& num_strengthened);

  Result detectImpliedIntegers();

  Result detectParallelRowsAndCols(HighsPostsolveStack& postsolve_stack);

  // Integer columns whose costs and coefficients are equal, or equal but for
  // the sign, become one column. No number is rounded. Without that the search
  // can go through the values of one column after the other while their sum
  // stays the same, and never end if they have no bounds
  Result mergeEqualIntegerColumns(HighsPostsolveStack& postsolve_stack);

  template <typename RowStorageFormat>
  Result equalityRowAddition(HighsPostsolveStack& postsolve_stack,
                             HighsInt stayrow, HighsInt removerow, double scale,
                             const HighsMatrixSlice<RowStorageFormat>& vector);

  void extractVarBounds(HighsInt row);

  Result updateCliqueTableFixedCol(HighsInt col, double val);

  Result updateCliqueTableSubstituteCol(HighsInt substCol, HighsInt stayCol,
                                        double offset, double scale);

  void aggregateVarBounds();

  Result sparsify(HighsPostsolveStack& postsolve_stack);

  const HighsPresolveLog& getPresolveLog() const {
    return analysis_.presolve_log_;
  }

  // the errors of the reduced LP, once presolve has returned it
  HighsPresolveErrors getPresolveErrors() const;

  HighsPresolveStatus getPresolveStatus() const { return presolve_status_; }

  /// whether presolve stopped because the aggregator lost all symmetry of the
  /// binary columns. The model must then be presolved again without it.
  bool aggregatorLostSymmetry() const { return aggregatorLostSymmetry_; }

  bool failed() const {
    return presolve_status_ == HighsPresolveStatus::kOutOfMemory ||
           presolve_status_ == HighsPresolveStatus::kException ||
           presolve_status_ == HighsPresolveStatus::kMatrixValueError;
  }

  bool zeroRowActivityFeasible() const;

  HighsInt debugGetCheckCol() const;
  HighsInt debugGetCheckRow() const;

  Result presolveRuleTest(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestColStuffing(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestParallelRowsAndCols(
      HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestProbing(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestEnumeration(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestFourierMotzkin(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestAggregator(HighsPostsolveStack& postsolve_stack);
  Result presolveTestTransformColumn(HighsPostsolveStack& postsolve_stack,
                                     HighsInt col, double scale,
                                     double constant);
  Result presolveTestSubstitute(HighsPostsolveStack& postsolve_stack,
                                HighsInt substcol, HighsInt staycol,
                                double offset, double scale);

  /*
  // Methods defined and used in HPresolveDebug, and only executed if
  // HPresolve::debug is called. This hasn't been used for ages, and
  // this comment is retained in case it's useful in future
  static void debug(const HighsLp& lp, const HighsOptions& options);
  void computeIntermediateMatrix(std::vector<HighsInt>& flagRow,
                                 std::vector<HighsInt>& flagCol,
                                 size_t& numreductions);
  void setReductionLimit(size_t reductionLimit) {
    this->reductionLimit = reductionLimit;
  }
  */
};

}  // namespace presolve
#endif
