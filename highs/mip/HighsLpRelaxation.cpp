/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsLpRelaxation.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "HighsExternalApi.h"
#include "lp_data/HighsSolve.h"  // For useIpm()
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsNodeLpHook.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsTrialsAhead.h"
#include "mip/HighsWorkClock.h"
#include "mip/MipTimer.h"
#include "util/HighsCDouble.h"
#include "util/HighsHash.h"
#include "util/HighsIntegers.h"
#include "util/HighsSolverSelect.h"

// Cap on IPM iterations in MIP LP solves. Of 1309 IPM solves on the benchmark
// sets, 3 needed more than this
const HighsInt kMipIpmIterationLimit = 200;

// Ids of LP rows, unique in the process
static std::atomic<uint64_t> nextLpRowId{0};

uint64_t HighsLpRelaxation::takeRowIds(uint64_t n) {
  return nextLpRowId.fetch_add(n, std::memory_order_relaxed);
}

void HighsLpRelaxation::setProfiling(HighsProfiling* profiling) {
  assert(profiling);
  lpsolver.setProfiling(profiling);
}

void HighsLpRelaxation::getCutPool(HighsInt& num_col, HighsInt& num_cut,
                                   std::vector<double>& cut_lower,
                                   std::vector<double>& cut_upper,
                                   HighsSparseMatrix& cut_matrix) const {
  const HighsLp& lp = lpsolver.getLp();
  num_col = lp.num_col_;
  HighsInt num_lp_row = lp.num_row_;
  HighsInt num_model_row = mipsolver.numRow();
  num_cut = num_lp_row - num_model_row;
  cut_lower.resize(num_cut);
  cut_upper.resize(num_cut);
  // Get a map from row index to cut row index
  std::vector<HighsInt> cut_row_index;
  cut_row_index.assign(num_lp_row, -1);
  HighsInt cut_num = 0;
  for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) {
    if (lprows[iRow].origin != LpRow::Origin::kCutPool) continue;
    cut_row_index[iRow] = cut_num;
    cut_lower[cut_num] = lp.row_lower_[iRow];
    cut_upper[cut_num] = lp.row_upper_[iRow];
    cut_num++;
  }
  assert(cut_num == num_cut);

  cut_matrix.num_col_ = lp.num_col_;
  cut_matrix.num_row_ = num_cut;
  cut_matrix.format_ = MatrixFormat::kRowwise;

  std::vector<HighsInt> cut_matrix_length;
  cut_matrix_length.assign(num_cut, 0);
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    for (HighsInt iEl = lp.a_matrix_.start_[iCol];
         iEl < lp.a_matrix_.start_[iCol + 1]; iEl++) {
      HighsInt iCut = cut_row_index[lp.a_matrix_.index_[iEl]];
      if (iCut >= 0) cut_matrix_length[iCut]++;
    }
  }
  cut_matrix.start_.resize(num_cut + 1);
  cut_matrix.start_[0] = 0;
  HighsInt num_cut_nz = 0;
  for (HighsInt iCut = 0; iCut < num_cut; iCut++) {
    HighsInt length = cut_matrix_length[iCut];
    cut_matrix_length[iCut] = cut_matrix.start_[iCut];
    num_cut_nz += length;
    cut_matrix.start_[iCut + 1] = num_cut_nz;
  }
  cut_matrix.index_.resize(num_cut_nz);
  cut_matrix.value_.resize(num_cut_nz);
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    for (HighsInt iEl = lp.a_matrix_.start_[iCol];
         iEl < lp.a_matrix_.start_[iCol + 1]; iEl++) {
      HighsInt iCut = cut_row_index[lp.a_matrix_.index_[iEl]];
      if (iCut >= 0) {
        cut_matrix.index_[cut_matrix_length[iCut]] = iCol;
        cut_matrix.value_[cut_matrix_length[iCut]] = lp.a_matrix_.value_[iEl];
        cut_matrix_length[iCut]++;
      }
    }
  }
}

void HighsLpRelaxation::LpRow::get(const HighsMipSolver& mipsolver,
                                   HighsInt& len, const HighsInt*& inds,
                                   const double*& vals) const {
  switch (origin) {
    case kCutPool:
#ifdef HIGHS_DEBUGSOL
      if (mipsolver.options_mip_->mip_warm_install &&
          !mipsolver.mipdata_->cutpools[cutpoolindex].holdsCut(index, id)) {
        fprintf(stderr, "STALE-LP-ROW pool=%d slot=%d id=%llu current=%llu\n",
                int(cutpoolindex), int(index), (unsigned long long)id,
                (unsigned long long)mipsolver.mipdata_->cutpools[cutpoolindex]
                    .getCutId(index));
        assert(false);
      }
#endif
      mipsolver.mipdata_->cutpools[cutpoolindex].getCut(index, len, inds, vals);
      break;
    case kModel:
      mipsolver.mipdata_->getRow(index, len, inds, vals);
  };
}

HighsInt HighsLpRelaxation::LpRow::getRowLen(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].getRowLength(index);
    case kModel:
      return mipsolver.mipdata_->ARstart_[index + 1] -
             mipsolver.mipdata_->ARstart_[index];
  };

  assert(false);
  return -1;
}

bool HighsLpRelaxation::LpRow::isIntegral(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].cutIsIntegral(index);
    case kModel:
      return mipsolver.mipdata_->rowintegral[index];
  };

  assert(false);
  return false;
}

double HighsLpRelaxation::LpRow::getMaxAbsVal(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].getMaxAbsCutCoef(index);
    case kModel:
      return mipsolver.mipdata_->maxAbsRowCoef[index];
  };

  assert(false);
  return 0.0;
}

double HighsLpRelaxation::minRowActivity(HighsInt row,
                                         const HighsDomain& globaldom) const {
  if (lprows[row].origin == LpRow::kCutPool)
    return globaldom.getMinCutActivity(
        mipsolver.mipdata_->cutpools[lprows[row].cutpoolindex],
        lprows[row].index);
  return globaldom.getMinActivity(lprows[row].index);
}

double HighsLpRelaxation::maxRowActivity(HighsInt row,
                                         const HighsDomain& globaldom) const {
  assert(lprows[row].origin == LpRow::kModel);
  return globaldom.getMaxActivity(lprows[row].index);
}

// Used when creating the instance of HighsMipSolverData in
// HighsMipSolver::run()
//
// Parameter creating_mip_solver_data is false by default, and is only
// set true when the HighsLpRelaxation instance is created as part of
// a new HighsMipSolverData instance
HighsLpRelaxation::HighsLpRelaxation(const HighsMipSolver& mipsolver)
    : mipsolver(mipsolver), worker_(nullptr) {
  lpsolver.setOptionValue("output_flag", false);
  lpsolver.setOptionValue("lp_folding", false);
  lpsolver.setOptionValue("random_seed", mipsolver.options_mip_->random_seed);
  lpsolver.setOptionValue("simplex_update_limit",
                          mipsolver.options_mip_->simplex_update_limit);
  // Set primal feasibility tolerance for LP solves according to
  // mip_feasibility_tolerance, and smaller tolerance for dual
  // feasibility
  lpsolver.setOptionValue(
      "primal_feasibility_tolerance",
      mipsolver.options_mip_->getMipPrimalFeasibilityTolerance());
  lpsolver.setOptionValue(
      "dual_feasibility_tolerance",
      mipsolver.options_mip_->getMipDualFeasibilityTolerance());
  status = Status::kNotSet;
  numlpiters = 0;
  avgSolveIters = 0;
  numSolved = 0;
  epochs = 0;
  maxNumFractional = 0;
  lastAgeCall = 0;
  objective = -kHighsInf;
  objective_bound = -kHighsInf;
  currentbasisstored = false;
  adjustSymBranchingCol = true;
  solved_first_lp = true;
  row_ep.size = 0;
}

// Used in LP-based primal heuristics (RINS, RENS, tryRoundedPoint,
// randomizedRounding, shifting, feasibilityPump) to create a local LP
// relaxation using the MIP solver's LP relaxation
HighsLpRelaxation::HighsLpRelaxation(const HighsLpRelaxation& other)
    : mipsolver(other.mipsolver),
      lprows(other.lprows),
      fractionalints(other.fractionalints),
      objective(other.objective),
      objective_limit(other.objective_limit),
      basischeckpoint(other.basischeckpoint),
      currentbasisstored(other.currentbasisstored),
      adjustSymBranchingCol(other.adjustSymBranchingCol),
      worker_(nullptr),
      pendingSolve(other.pendingSolve == PendingSolve::kNone
                       ? PendingSolve::kNone
                       : PendingSolve::kCopy) {
  lpsolver.setOptionValue("output_flag", false);
  lpsolver.passOptions(other.lpsolver.getOptions());
  lpsolver.passModel(other.lpsolver.getLp());
  lpsolver.setBasis(other.lpsolver.getBasis());
  colLbBuffer.resize(mipsolver.numCol());
  colUbBuffer.resize(mipsolver.numCol());
  status = Status::kNotSet;
  numlpiters = 0;
  avgSolveIters = 0;
  numSolved = 0;
  epochs = 0;
  maxNumFractional = 0;
  lastAgeCall = 0;
  objective = -kHighsInf;
  objective_bound = -kHighsInf;
  solved_first_lp = true;
  row_ep.size = 0;
}

#ifdef HIGHS_NODE_LP_STATS
NodeLpStats gNodeLpStats;
#endif

bool HighsLpRelaxation::solveNodeLp() {
  nodeLpSolved = false;
  if (lpsolver.getOptions().presolve == kHighsOnString ||
      lpsolver.getOptions().simplex_strategy == kSimplexStrategyPrimal ||
      !lpsolver.getBasis().valid)
    return false;
  // An exception, such as std::bad_alloc, can leave the kernel half changed,
  // and ~Playground solves the LP again while it passes. So the kernel is put
  // back only after a solve that ends
  std::shared_ptr<NodeLpHook> kernel = std::move(nodeLp);
  if (!kernel) kernel = std::make_shared<NodeLpHook>();
  kernel->second_try = mipsolver.options_mip_->mip_node_lp_second_try;
  kernel->mip_tolerance = mipsolver.mipdata_->feastol;
  kernel->mip_offset = mipsolver.model_->offset_;
  kernel->integral_objective =
      mipsolver.mipdata_->objectiveFunction.isIntegral();
  kernel->ray_value = rayValue();
  if (kernel->version != nodeLpVersion) {
    kernel->moves = proofMoves();
    kernel->left_out = columnsWithoutRange(
        worker_ && mipsolver.mipdata_->parallelLockActive()
            ? worker_->getGlobalDomain()
            : mipsolver.mipdata_->getDomain());
  }
  kernel->inner_duals = &mipsolver.mipdata_->innerDuals;
  try {
    nodeLpSolved = kernel->solve(lpsolver, nodeLpVersion, inStrongBranching,
                                 fixedNodeLpStart, trialsAhead);
  } catch (...) {
    // Other threads may be copying its LP
    if (trialsAhead) trialsAhead->lpChanges();
    throw;
  }
  nodeLp = std::move(kernel);
  return nodeLpSolved;
}

std::vector<double> HighsLpRelaxation::proofMoves() const {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsDomain& globaldomain = worker_ && mipdata.parallelLockActive()
                                        ? worker_->getGlobalDomain()
                                        : mipsolver.mipdata_->getDomain();
  const HighsInt num_col = lpsolver.getNumCol();
  const HighsInt num_row = lpsolver.getNumRow();
  const double least = kInfeasibilityProofMargin * mipdata.feastol;
  std::vector<double> moves(static_cast<size_t>(num_col) + num_row, least);
  // Integers are exact, and so is a row that has nothing else
  for (HighsInt i = 0; i != num_col; ++i)
    if (mipsolver.isColIntegral(i)) moves[i] = 0.0;
  for (HighsInt i = 0; i != num_row; ++i) {
    const double error = rowRoundingError(i, globaldomain);
    moves[num_col + i] = lprows[i].integral ? error : std::max(least, error);
  }
  return moves;
}

double HighsLpRelaxation::rayValue() const {
  // The errors of the coefficients can count without a limit in such a column.
  // While there is no solution, rays that leave that out can end a feasible
  // model as infeasible. So a ray that needs the column proves nothing then, if
  // the search has a proof with the numbers of the file that decides instead.
  // Any finite value does that, if it is large enough, and a column that the
  // ray doesn't have stays free
  const bool file_decides =
      !mipsolver.submip &&
      mipsolver.options_mip_->presolve == kHighsOffString &&
      !mipsolver.mipdata_->unlimitedRemainder.empty() &&
      mipsolver.mipdata_->upper_bound == kHighsInf;
  return file_decides ? std::numeric_limits<double>::max() : 0.0;
}

bool HighsLpRelaxation::rowProvesNothing(
    const HighsInt row, const HighsDomain& globaldomain) const {
  if (rayValue() == 0.0) return false;
  HighsInt len = 0;
  const HighsInt* inds = nullptr;
  const double* vals = nullptr;
  getRow(row, len, inds, vals);
  return std::any_of(inds, inds + len, [&](const HighsInt col) {
    return globaldomain.col_lower_[col] == -kHighsInf ||
           globaldomain.col_upper_[col] == kHighsInf;
  });
}

std::vector<uint8_t> HighsLpRelaxation::columnsWithoutRange(
    const HighsDomain& globaldomain) const {
  std::vector<uint8_t> without(lpsolver.getNumCol());
  for (size_t i = 0; i != without.size(); ++i)
    without[i] = globaldomain.col_lower_[i] == -kHighsInf ||
                 globaldomain.col_upper_[i] == kHighsInf;
  return without;
}

// Simplex ends with values from a fresh factor, where an integer column is
// mostly an exact integer. The kernel ends with updated values, which can be a
// few units of rounding off, and a big-M coefficient turns 1e-16 into a visible
// violation of a row. Larger misses are the LP's own and stay.
void HighsLpRelaxation::roundNodeLpPoint(std::vector<double>& point,
                                         const double obj) const {
  if (!nodeLpSolved) return;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double upper_bound = mipdata.parallelLockActive() && worker_
                                 ? worker_->upper_bound
                                 : mipdata.upper_bound;
  if (obj >= upper_bound) return;

  std::vector<double> rounded = point;
  // Not over integral_cols, which leaves out the columns fixed since
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (!mipsolver.isColIntegral(i)) continue;
    const double nearest = std::round(point[i]);
    if (std::fabs(point[i] - nearest) <= mipdata.epsilon) rounded[i] = nearest;
  }
  if (rounded == point) return;

  // A continuous column can lean on the error, as x <= M y does: no row may
  // become violated, or more violated than it was
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    HighsCDouble before = 0.0;
    HighsCDouble after = 0.0;
    for (HighsInt j = mipdata.ARstart_[i]; j != mipdata.ARstart_[i + 1]; ++j) {
      const HighsCDouble value = mipdata.ARvalue_[j];
      before += value * point[mipdata.ARindex_[j]];
      after += value * rounded[mipdata.ARindex_[j]];
    }
    auto violation = [&](const HighsCDouble& activity) {
      double worst = 0.0;
      if (mipsolver.rowLower(i) != -kHighsInf)
        worst = static_cast<double>(mipsolver.rowLower(i) - activity);
      if (mipsolver.rowUpper(i) != kHighsInf)
        worst = std::max(worst,
                         static_cast<double>(activity - mipsolver.rowUpper(i)));
      return worst;
    };
    if (violation(after) > std::max(violation(before), mipdata.epsilon)) return;
  }
  point = std::move(rounded);
}

bool HighsLpRelaxation::hasNodeLpInverse() const {
  return nodeLpSolved && nodeLp->live && nodeLp->version == nodeLpVersion;
}

const HighsInt* HighsLpRelaxation::nodeLpBasicVariables() {
  return nodeLp->basicVariables();
}

const double* HighsLpRelaxation::nodeLpEdgeWeights() const {
  return nodeLp->edgeWeights();
}

void HighsLpRelaxation::startNodeLpInverseRows(
    const std::vector<HighsInt>& vars) {
  nodeLp->rows.start(vars);
}

static void copyInverseRow(const nodelp::InverseRows::Row& row,
                           HVector& row_ep) {
  row_ep.clear();
  row_ep.count = 0;
  row.read([&](int i, double v) {
    row_ep.array[i] = v;
    row_ep.index[row_ep.count++] = i;
    return true;
  });
}

void HighsLpRelaxation::nextNodeLpInverseRow(HVector& row_ep) {
  copyInverseRow(nodeLp->rows.next(nodeLp->K), row_ep);
}

void HighsLpRelaxation::loadModel() {
  nodeLpVersion++;
  HighsLp lpmodel = *mipsolver.model_;
  lpmodel.col_lower_ = worker_ ? worker_->getGlobalDomain().col_lower_
                               : mipsolver.mipdata_->getDomain().col_lower_;
  lpmodel.col_upper_ = worker_ ? worker_->getGlobalDomain().col_upper_
                               : mipsolver.mipdata_->getDomain().col_upper_;
  lpmodel.offset_ = 0;
  lprows.clear();
  lprows.reserve(lpmodel.num_row_);
  const uint64_t firstId = takeRowIds(lpmodel.num_row_);
  for (HighsInt i = 0; i != lpmodel.num_row_; ++i) {
    lprows.push_back(LpRow::model(i, firstId + i));
    lprows.back().integral = lprows.back().isIntegral(mipsolver);
    lprows.back().maxAbsVal = lprows.back().getMaxAbsVal(mipsolver);
  }
  lpmodel.integrality_.clear();
  HighsInt num_col = lpmodel.num_col_;
  lpsolver.clearSolver();
  lpsolver.clearModel();
  if (!mipsolver.mipdata_->passLp(std::move(lpmodel), lpsolver)) {
    // Propagation can move a bound beyond what counts as infinite, and the LP
    // solver refuses such an LP. With the bounds of the model it is still a
    // relaxation. It must not stay empty: the search relies on its rows
    lpmodel = *mipsolver.model_;
    lpmodel.offset_ = 0;
    lpmodel.integrality_.clear();
    if (!mipsolver.mipdata_->passLp(std::move(lpmodel), lpsolver))
      throw std::runtime_error("The LP solver refuses the LP relaxation");
  }
  colLbBuffer.resize(num_col);
  colUbBuffer.resize(num_col);
}

void HighsLpRelaxation::resetToGlobalDomain(const HighsDomain& globaldom) {
  solvePendingLp();
  lpsolver.changeColsBounds(0, mipsolver.numCol() - 1,
                            globaldom.col_lower_.data(),
                            globaldom.col_upper_.data());
}

void HighsLpRelaxation::computeBasicDegenerateDuals(
    double threshold, HighsDomain& localdom, HighsDomain& globaldom,
    HighsConflictPool& conflictpool, HighsPseudocost& pseudocost,
    bool getdualproof) {
  const bool nk = hasNodeLpInverse();
  if (!nk && !lpsolver.hasInvert()) return;

  HighsInt k = 0;
  const HighsLp& lp = lpsolver.getLp();
  const HighsBasis& basis = lpsolver.getBasis();
  HighsSolution& solution = const_cast<HighsSolution&>(lpsolver.getSolution());
  for (HighsInt col : mipsolver.mipdata_->integral_cols) {
    if (basis.col_status[col] != HighsBasisStatus::kBasic) continue;
    const double lb = lp.col_lower_[col];
    const double ub = lp.col_upper_[col];
    if (ub - lb < mipsolver.mipdata_->feastol) continue;

    if (solution.col_value[col] - lb < ub - solution.col_value[col]) {
      if (solution.col_value[col] > lb + mipsolver.mipdata_->feastol) continue;

      solution.col_dual[col] = 1.0;
      ++k;
    } else {
      if (solution.col_value[col] < ub - mipsolver.mipdata_->feastol) continue;

      solution.col_dual[col] = -1.0;
      ++k;
    }
  }

  if (k == 0) return;

  const HighsInt num_row = lp.num_row_;
  const HighsInt num_col = lp.num_col_;

  if (row_ep.size < num_row) {
    row_ep.setup(num_row);

    if ((HighsInt)row_ap.values.size() < num_col) {
      row_ap.setDimension(num_col);
      dualproofvals.reserve(num_col);
      dualproofinds.reserve(num_col);
    }
  }

  const HighsInt* basicIndex = nk ? mipsolver.mipdata_->integral_cols.data()
                                  : lpsolver.getBasicVariablesArray();
  auto isMarked = [&](HighsInt var) {
    return var < num_col &&
           (!nk || basis.col_status[var] == HighsBasisStatus::kBasic) &&
           std::fabs(solution.col_dual[var]) == 1.0;
  };

  if (nk) {
    std::vector<HighsInt> vars;
    vars.reserve(k);
    for (HighsInt row = 0; (HighsInt)vars.size() < k; row++)
      if (isMarked(basicIndex[row])) vars.push_back(basicIndex[row]);
    startNodeLpInverseRows(vars);
  }

  // What the columns give for a row, and the rounding error of the row. The
  // value of a nonbasic row is the side that it is at, whatever the columns
  // give. Many rows of the inverse have entries in the same rows
  std::vector<std::pair<HighsCDouble, double>> rowActivities;
  auto rowActivity =
      [&](HighsInt row) -> const std::pair<HighsCDouble, double>& {
    if (rowActivities.empty())
      rowActivities.assign(num_row, {HighsCDouble(0.0), -1.0});
    std::pair<HighsCDouble, double>& activity = rowActivities[row];
    if (activity.second < 0.0) {
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      getRow(row, len, inds, vals);
      HighsCDouble sum = 0.0;
      for (HighsInt j = 0; j < len; ++j)
        sum += HighsCDouble::product(vals[j], solution.col_value[inds[j]]);
      activity = {sum, rowRoundingError(row, globaldom)};
    }
    return activity;
  };

  for (HighsInt row = 0; k > 0; row++) {
    HighsInt var = basicIndex[row];
    if (!isMarked(var)) continue;

    --k;
    double sign = solution.col_dual[var];
    solution.col_dual[var] = 0.0;
    double degenerateColDual = kHighsInf;
    // Takes in an entry of the row of the inverse, and returns whether the next
    // one can still matter
    auto addEntry = [&](HighsInt iRow, double value) {
      const double lb = lp.row_lower_[iRow];
      const double ub = lp.row_upper_[iRow];
      if (lb == ub) return true;

      double val = -sign * value;
      const double slack = val > 0 ? solution.row_value[iRow] - lb
                                   : ub - solution.row_value[iRow];
      if (slack > mipsolver.mipdata_->feastol)
        degenerateColDual =
            std::min(degenerateColDual, -solution.row_dual[iRow] / val);
      return !(degenerateColDual < threshold);
    };
    if (nk) {
      // Most rows are given up after a few entries, and need no copy
      const nodelp::InverseRows::Row ep = nodeLp->rows.next(nodeLp->K);
      ep.read(addEntry);
      if (degenerateColDual < threshold) continue;
      copyInverseRow(ep, row_ep);
    } else {
      lpsolver.getBasisInverseRowSparse(row, row_ep);
      for (HighsInt i = 0; i < row_ep.count; ++i) {
        const HighsInt iRow = row_ep.index[i];
        if (!addEntry(iRow, row_ep.array[iRow])) break;
      }
      if (degenerateColDual < threshold) continue;
    }

    // The tableau row, of every column for a dual proof, and otherwise of
    // the columns the scan below reads: each column's entry is its own
    // sum, so leaving out fixed columns changes no other entry
    const double eps = mipsolver.mipdata_->epsilon;
    auto computeRowAp = [&](bool fixedCols) {
      row_ap.clear();
      for (HighsInt i = 0; i < row_ep.count; ++i) {
        HighsInt iRow = row_ep.index[i];

        HighsInt len;
        const HighsInt* inds;
        const double* vals;
        getRow(iRow, len, inds, vals);

        if (fixedCols) {
          for (HighsInt j = 0; j < len; ++j)
            row_ap.add(inds[j],
                       HighsCDouble::product(row_ep.array[iRow], vals[j]));
        } else {
          for (HighsInt j = 0; j < len; ++j) {
            const HighsInt col = inds[j];
            if (lp.col_lower_[col] == lp.col_upper_[col]) continue;
            row_ap.add(col, row_ep.array[iRow] * vals[j]);
          }
        }
      }
    };
    computeRowAp(false);
    // The degenerate dual moves the row duals by a multiple of the row of the
    // inverse. The bound then changes by this multiple times the entry of var,
    // which is one, but for these errors: small entries, that are taken for
    // zero, times the range of their columns, and entries of columns and rows
    // that are not exactly at the bound that is meant, var among them
    double error =
        std::fabs(solution.col_value[var] -
                  (sign > 0 ? lp.col_lower_[var] : lp.col_upper_[var]));
    row_ap.cleanup([&](HighsInt col, double val) {
      if (std::fabs(val) > eps) return false;
      const double range = lp.col_upper_[col] - lp.col_lower_[col];
      if (range < kHighsInf)
        error += std::fabs(val) * range;
      else if (std::fabs(val) > kHighsTiny)
        error = kHighsInf;
      return true;
    });

    for (HighsInt iCol : row_ap.nonzeroinds) {
      if (iCol == var) continue;

      const double lb = lp.col_lower_[iCol];
      const double ub = lp.col_upper_[iCol];
      if (lb == ub) continue;
      const double dual = solution.col_dual[iCol];

      double val = sign * row_ap.getValue(iCol);
      if (val > mipsolver.mipdata_->epsilon) {
        double distance = solution.col_value[iCol] - lb;
        if (distance > mipsolver.mipdata_->feastol) {
          degenerateColDual = std::min(degenerateColDual, -dual / val);
          if (degenerateColDual < threshold) break;
          distance = ub - solution.col_value[iCol];
        }
        error += val * std::fabs(distance);
      } else if (val < -mipsolver.mipdata_->epsilon) {
        double distance = ub - solution.col_value[iCol];
        if (distance > mipsolver.mipdata_->feastol) {
          degenerateColDual = std::min(degenerateColDual, -dual / val);
          if (degenerateColDual < threshold) break;
          distance = solution.col_value[iCol] - lb;
        }
        error -= val * std::fabs(distance);
      }
    }

    if (degenerateColDual < threshold) continue;

    if (degenerateColDual == kHighsInf && getdualproof) {
      computeRowAp(true);

      // small coefficients are dropped. the least value of the term over the
      // range of its column relaxes the right-hand side of the proof below, and
      // there is no proof if that is infinite. as in computeDualProof, only a
      // sum that cancelled is no term
      HighsCDouble droppedActivity = 0.0;
      bool validProof = true;
      row_ap.cleanup([&](HighsInt col, double val) {
        if (std::fabs(val) > eps) return false;
        if (std::fabs(val) > std::numeric_limits<double>::min()) {
          const double bound = sign * val > 0 ? globaldom.col_lower_[col]
                                              : globaldom.col_upper_[col];
          if (std::fabs(bound) == kHighsInf)
            validProof = false;
          else
            droppedActivity += static_cast<HighsCDouble>(sign * val) * bound;
        }
        return true;
      });

      HighsCDouble rhs = -droppedActivity;
      double roundingError = 0.0;
      for (HighsInt i = 0; validProof && i < row_ep.count; ++i) {
        HighsInt iRow = row_ep.index[i];
        const double val = sign * row_ep.array[iRow];
        if (val == 0) continue;
        // only this side proves a bound, however small the multiplier is
        const double side = val > 0 ? rowUpper(iRow) : rowLower(iRow);
        // the row counts for the whole model, as in storeDualInfProof
        if (std::fabs(side) == kHighsInf || rowProvesNothing(iRow, globaldom))
          validProof = false;
        rhs += static_cast<HighsCDouble>(val) * side;
        roundingError += std::fabs(val) * rowRoundingError(iRow, globaldom);
      }

      if (!validProof) continue;

      dualproofvals.resize(row_ap.nonzeroinds.size());
      for (HighsInt i = 0; i < (HighsInt)row_ap.nonzeroinds.size(); ++i)
        dualproofvals[i] = sign * row_ap.getValue(row_ap.nonzeroinds[i]);
      const double proofrhs = tightenProof(globaldom, row_ap.nonzeroinds,
                                           dualproofvals, rhs + roundingError);

      HighsDomainChange domchg;
      domchg.column = var;
      if (sign == 1.0) {
        domchg.boundtype = HighsBoundType::kUpper;
        domchg.boundval = lp.col_lower_[var];
      } else {
        domchg.boundtype = HighsBoundType::kLower;
        domchg.boundval = lp.col_upper_[var];
      }

      localdom.conflictAnalyzeReconvergence(
          domchg, row_ap.nonzeroinds.data(), dualproofvals.data(),
          static_cast<HighsInt>(row_ap.nonzeroinds.size()), proofrhs,
          conflictpool, globaldom, pseudocost);

      continue;
    }

    // The errors of the rows. At a basis that is nearly singular the row of the
    // inverse can be off by any amount, or large
    error += std::fabs(1.0 - row_ap.getValue(var));
    for (HighsInt i = 0; i < row_ep.count; ++i) {
      const HighsInt iRow = row_ep.index[i];
      const double val = -sign * row_ep.array[iRow];
      if (val == 0) continue;
      // The bound uses the side that the entry moves the row dual to, unless
      // the row is a limit of the degenerate dual. Then it stays at the other
      // one. The sides can be closer than the tolerance, and the entry large
      const double lb = lp.row_lower_[iRow];
      const double ub = lp.row_upper_[iRow];
      const double slack = val > 0 ? solution.row_value[iRow] - lb
                                   : ub - solution.row_value[iRow];
      const bool isLimit = slack > mipsolver.mipdata_->feastol;
      const double side =
          (val > 0) != isLimit ? rowLower(iRow) : rowUpper(iRow);
      const std::pair<HighsCDouble, double>& activity = rowActivity(iRow);
      const double miss = static_cast<double>(activity.first - side);
      error += std::fabs(val) * (std::fabs(miss) + activity.second);
    }
    // All of it is in units of var. If var, which is integral, leaves its bound
    // by d >= 1, then the bound rises by the dual times d - error, and so by at
    // least the dual times 1 - error for each unit
    if (!(error < 1.0)) continue;

    solution.col_dual[var] = sign * double(degenerateColDual * (1.0 - error));
  }
}

double HighsLpRelaxation::computeBestEstimate(const HighsPseudocost& ps) const {
  HighsCDouble estimate = objective;

  if (!fractionalints.empty()) {
    // because the pseudocost may be zero, we add an offset to the pseudocost so
    // that we always have some part of the estimate depending on the
    // fractionality.

    HighsCDouble increase = 0.0;
    double offset =
        mipsolver.mipdata_->feastol * std::max(std::abs(objective), 1.0) /
        static_cast<double>(mipsolver.mipdata_->integral_cols.size());

    for (const std::pair<HighsInt, double>& f : fractionalints) {
      increase += std::min(ps.getPseudocostUp(f.first, f.second, offset),
                           ps.getPseudocostDown(f.first, f.second, offset));
    }

    estimate += double(increase);
  }

  return static_cast<double>(estimate);
}

double HighsLpRelaxation::computeLPDegneracy(
    const HighsDomain& localdomain) const {
  if (!lpsolver.getSolution().dual_valid || !lpsolver.getBasis().valid) {
    return 1.0;
  }

  double dualFeasTol = lpsolver.getInfo().max_dual_infeasibility;

  const HighsBasis& basis = lpsolver.getBasis();
  const HighsSolution& sol = lpsolver.getSolution();

  HighsInt numFixedRows = 0;
  HighsInt numInequalities = 0;
  HighsInt numBasicEqualities = 0;

  for (HighsInt i = 0; i < numRows(); ++i) {
    if (lpsolver.getLp().row_lower_[i] != lpsolver.getLp().row_upper_[i]) {
      ++numInequalities;

      if (basis.row_status[i] != HighsBasisStatus::kBasic) {
        if (std::abs(sol.row_dual[i]) > dualFeasTol) ++numFixedRows;
      }
    } else
      numBasicEqualities += basis.row_status[i] == HighsBasisStatus::kBasic;
  }

  HighsInt numAlreadyFixedCols = 0;
  HighsInt numFixedCols = 0;
  for (HighsInt i = 0; i < numCols(); ++i) {
    if (basis.col_status[i] != HighsBasisStatus::kBasic) {
      if (std::abs(sol.col_dual[i]) > dualFeasTol)
        ++numFixedCols;
      else if (localdomain.col_lower_[i] == localdomain.col_upper_[i])
        ++numAlreadyFixedCols;
    }
  }

  HighsInt base = numCols() - numAlreadyFixedCols + numInequalities +
                  numBasicEqualities - numRows();

  double degenerateColumnShare =
      base > 0 ? 1.0 - double(numFixedCols + numFixedRows) / base : 0.0;

  double varConsRatio =
      numRows() > 0
          ? double(numCols() + numInequalities + numBasicEqualities -
                   numFixedCols - numFixedRows - numAlreadyFixedCols) /
                numRows()
          : 1.0;
  double fac1 = degenerateColumnShare < 0.8
                    ? 1.0
                    : std::pow(10.0, 10 * (degenerateColumnShare - 0.7));
  double fac2 = varConsRatio < 2.0 ? 1.0 : 10.0 * varConsRatio;

  return fac1 * fac2;
}

void HighsLpRelaxation::addCuts(HighsCutSet& cutset) {
  HighsInt numcuts = cutset.numCuts();
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  assert(lpsolver.getLp().num_row_ == (HighsInt)lprows.size());
  if (numcuts > 0) {
    status = Status::kNotSet;
    nodeLpVersion++;
    currentbasisstored = false;
    basischeckpoint.reset();

    lprows.reserve(lprows.size() + numcuts);
    // with mip_warm_install a cut row takes the id of its pool slot, so a
    // cut has the same id in every LP; otherwise every row gets its own
    const bool slotIds = mipsolver.options_mip_->mip_warm_install;
    const uint64_t firstId = slotIds ? 0 : takeRowIds(numcuts);
    for (HighsInt i = 0; i != numcuts; ++i) {
      lprows.push_back(LpRow::cut(
          cutset.cutindices[i], cutset.cutpools[i],
          slotIds ? mipsolver.mipdata_->cutpools[cutset.cutpools[i]].getCutId(
                        cutset.cutindices[i])
                  : firstId + i));
      lprows.back().integral = lprows.back().isIntegral(mipsolver);
      lprows.back().maxAbsVal = lprows.back().getMaxAbsVal(mipsolver);
    }

    bool success =
        lpsolver.addRows(numcuts, cutset.lower_.data(), cutset.upper_.data(),
                         cutset.ARvalue_.size(), cutset.ARstart_.data(),
                         cutset.ARindex_.data(),
                         cutset.ARvalue_.data()) == HighsStatus::kOk;
    assert(success);
    (void)success;
    assert(lpsolver.getLp().num_row_ ==
           (HighsInt)lpsolver.getLp().row_lower_.size());
    cutset.clear();
  }
}

void HighsLpRelaxation::markCuts(HighsInt cutpoolindex,
                                 std::vector<HighsBool>& inLp) const {
  for (HighsInt i = getNumModelRows(); i != numRows(); ++i)
    if (lprows[i].cutpoolindex == cutpoolindex) inLp[lprows[i].index] = true;
}

void HighsLpRelaxation::removeObsoleteRows(bool notifyPool) {
  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] == HighsBasisStatus::kBasic) {
      if (ndelcuts == 0) deletemask.resize(nlprows);
      ++ndelcuts;
      deletemask[i] = 1;
      if (notifyPool) {
        mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
            lprows[i].index, mipsolver.mipdata_->parallelLockActive());
      }
    }
  }

  removeCuts(ndelcuts, deletemask);
}

void HighsLpRelaxation::removeWorkerSpecificRows() {
  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lprows[i].cutpoolindex > 0) {
      if (ndelcuts == 0) deletemask.resize(nlprows);
      ++ndelcuts;
      deletemask[i] = 1;
    }
  }

  if (ndelcuts > 0) {
    HighsBasis root_basis = mipsolver.mipdata_->firstrootbasis;
    root_basis.row_status.resize(numRows(), HighsBasisStatus::kBasic);
    getLpSolver().setBasis(root_basis);
    pendingSolve = PendingSolve::kOriginal;
  }

  removeCuts(ndelcuts, deletemask, false);
}

// Solves the LP if removeWorkerSpecificRows has put that off
void HighsLpRelaxation::solvePendingLp() {
  if (pendingSolve == PendingSolve::kNone) return;
  const bool isCopy = pendingSolve == PendingSolve::kCopy;
  pendingSolve = PendingSolve::kNone;
  // The clock of the round leaves this solve out, as it is not for a node
  HighsWorkClock::Scope uncounted;
  mipsolver.profiling_->solveCall("LP0", mipsolver.submip);
  passTimeLeft();
  if (!solveNodeLp()) lpsolver.optimizeLp();
  if (!isCopy) return;
  // As a copy of the solved LP: it has the basis and nothing else
  const HighsBasis basis = lpsolver.getBasis();
  nodeLp.reset();
  lpsolver.clearSolver();
  lpsolver.setBasis(basis);
}

void HighsLpRelaxation::removeCuts(HighsInt ndelcuts,
                                   std::vector<HighsInt>& deletemask,
                                   const bool solve) {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  if (ndelcuts > 0) {
    HighsBasis basis = lpsolver.getBasis();
    HighsInt nlprows = lpsolver.getNumRow();
    lpsolver.deleteRows(deletemask.data());
    nodeLpVersion++;
    for (HighsInt i = mipsolver.numRow(); i != nlprows; ++i) {
      if (deletemask[i] >= 0) {
        lprows[deletemask[i]] = lprows[i];
        basis.row_status[deletemask[i]] = basis.row_status[i];
      }
    }

    assert(lpsolver.getLp().num_row_ ==
           (HighsInt)lpsolver.getLp().row_lower_.size());

    basis.row_status.resize(basis.row_status.size() - ndelcuts);
    lprows.resize(lprows.size() - ndelcuts);

    assert(lpsolver.getLp().num_row_ == (HighsInt)lprows.size());
    basis.debug_origin_name = "HighsLpRelaxation::removeCuts";
    lpsolver.setBasis(basis);
    if (!solve) return;
    mipsolver.profiling_->solveCall("LP0", mipsolver.submip);
    if (!solveNodeLp()) lpsolver.optimizeLp();
  }
}

void HighsLpRelaxation::removeCuts() {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  HighsInt nlprows = lpsolver.getNumRow();
  HighsInt modelrows = mipsolver.numRow();

  lpsolver.deleteRows(modelrows, nlprows - 1);
  nodeLpVersion++;
  for (HighsInt i = modelrows; i != nlprows; ++i) {
    if (lprows[i].origin == LpRow::Origin::kCutPool) {
      mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
          lprows[i].index, mipsolver.mipdata_->parallelLockActive());
    }
  }
  lprows.resize(modelrows);
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
}

void HighsLpRelaxation::performAging(bool deleteRows) {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  HighsInt agelimit;

  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid ||
      lpsolver.getInfo().max_dual_infeasibility > mipsolver.mipdata_->feastol ||
      !lpsolver.getSolution().dual_valid)
    return;

  if (deleteRows) {
    agelimit = mipsolver.options_mip_->mip_lp_age_limit;

    ++epochs;
    if (epochs % std::max(agelimit >> 1, HighsInt{2}) != 0)
      agelimit = kHighsIInf;
    else if ((HighsInt)epochs < agelimit)
      agelimit = epochs;
  } else {
    if (lastAgeCall == numlpiters) return;
    agelimit = kHighsIInf;
  }

  lastAgeCall = numlpiters;

  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] == HighsBasisStatus::kBasic) {
      lprows[i].age += (deleteRows || lprows[i].age != 0);
      if (lprows[i].age > agelimit) {
        if (ndelcuts == 0) deletemask.resize(nlprows);
        ++ndelcuts;
        deletemask[i] = 1;
        mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
            lprows[i].index, mipsolver.mipdata_->parallelLockActive());
      }
    } else if (std::abs(lpsolver.getSolution().row_dual[i]) >
               lpsolver.getOptions().dual_feasibility_tolerance) {
      lprows[i].age = 0;
    }
  }

  removeCuts(ndelcuts, deletemask);
}

void HighsLpRelaxation::resetAges() {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());

  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid ||
      lpsolver.getInfo().max_dual_infeasibility > mipsolver.mipdata_->feastol ||
      !lpsolver.getSolution().dual_valid)
    return;

  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();

  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] != HighsBasisStatus::kBasic &&
        std::abs(lpsolver.getSolution().row_dual[i]) >
            lpsolver.getOptions().dual_feasibility_tolerance)
      lprows[i].age = 0;
  }
}

void HighsLpRelaxation::notifyCutPoolsLpCopied(HighsInt n) {
  HighsInt nlprows = numRows();
  HighsInt modelrows = mipsolver.numRow();
  for (HighsInt i = modelrows; i != nlprows; ++i) {
    if (lprows[i].origin == LpRow::Origin::kCutPool) {
      mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].increaseNumLps(
          lprows[i].index, n);
    }
  }
}

void HighsLpRelaxation::flushDomain(HighsDomain& domain, bool continuous) {
  if (!domain.getChangedCols().empty()) {
    if (&domain == &mipsolver.mipdata_->getDomain()) continuous = true;
    currentbasisstored = false;
    if (!continuous) domain.removeContinuousChangedCols();
    HighsInt numChgCols = domain.getChangedCols().size();
    if (numChgCols == 0) return;
    const HighsInt* chgCols = domain.getChangedCols().data();
    for (HighsInt i = 0; i < numChgCols; ++i) {
      HighsInt col = chgCols[i];
      colLbBuffer[i] = domain.col_lower_[col];
      colUbBuffer[i] = domain.col_upper_[col];
    }

    lpsolver.changeColsBounds(numChgCols, domain.getChangedCols().data(),
                              colLbBuffer.data(), colUbBuffer.data());

    domain.clearChangedCols();
  }
}

bool HighsLpRelaxation::computeDualProof(const HighsDomain& globaldomain,
                                         double upperbound,
                                         std::vector<HighsInt>& inds,
                                         std::vector<double>& vals, double& rhs,
                                         bool extractCliques) const {
#if 0
  const HighsBasis& basis = lpsolver.getBasis();
  const HighsSolution& sol = lpsolver.getSolution();
  HighsCDouble proofRhs = upperbound;
  assert(lpsolver.getInfo().max_dual_infeasibility <=
         mipsolver.mipdata_->feastol);

  proofRhs -= lpsolver.getInfo().objective_function_value;
  inds.clear();
  vals.clear();
  double maxVal = 0.0;
  double maxValGlb = 0.0;
  double sumLocal = 0.0;
  HighsInt numLocalCols = 0;
  const HighsInt numCol = lpsolver.getNumCol();
  for (HighsInt i : mipsolver.mipdata_->integral_cols) {
    if (basis.col_status[i] == HighsBasisStatus::kBasic) continue;

    if (sol.col_dual[i] > kHighsTiny) {
      if (sol.col_value[i] != globaldomain.col_lower_[i]) {
        maxVal = std::max(sol.col_dual[i], maxVal);
        sumLocal += sol.col_dual[i];
        ++numLocalCols;
      }
    } else if (sol.col_dual[i] < -kHighsTiny) {
      if (sol.col_value[i] != globaldomain.col_upper_[i]) {
        maxVal = std::max(-sol.col_dual[i], maxVal);
        sumLocal += -sol.col_dual[i];
        ++numLocalCols;
      }
    } else
      continue;

    proofRhs += sol.col_value[i] * sol.col_dual[i];

    vals.push_back(sol.col_dual[i]);
    inds.push_back(i);
  }

  int expShift;
  std::frexp(maxVal - mipsolver.mipdata_->epsilon, &expShift);
  expShift = -expShift;

  HighsInt len = vals.size();

  double minGlbVal = numLocalCols == 0
                         ? 0.0
                         : std::ldexp(sumLocal / numLocalCols, expShift) -
                               mipsolver.mipdata_->feastol;

  for (HighsInt i = len - 1; i >= 0; --i) {
    HighsInt iCol = inds[i];
    double val = std::ldexp(vals[i], expShift);

    bool remove = false;

    double absVal = std::fabs(val);
    if (absVal <= mipsolver.mipdata_->feastol || globaldomain.isFixed(iCol)) {
      if (vals[i] > 0) {
        if (globaldomain.col_lower_[iCol] == -kHighsInf) return false;
        proofRhs -= vals[i] * globaldomain.col_lower_[iCol];
      } else {
        if (globaldomain.col_upper_[iCol] == kHighsInf) return false;
        proofRhs -= vals[i] * globaldomain.col_upper_[iCol];
      }

      remove = true;
    } else if (absVal < minGlbVal) {
      if (vals[i] > 0)
        remove = sol.col_value[iCol] == globaldomain.col_lower_[iCol];
      else
        remove = sol.col_value[iCol] == globaldomain.col_upper_[iCol];

      if (remove) proofRhs -= vals[i] * sol.col_value[iCol];
    }

    if (remove) {
      --len;
      vals[i] = vals[len];
      inds[i] = inds[len];
    } else {
      vals[i] = val;
    }
  }

  vals.resize(len);
  inds.resize(len);

  rhs = std::ldexp(static_cast<double>(proofRhs), expShift);

  HighsCDouble side = rhs;
  globaldomain.tightenCoefficients(inds.data(), vals.data(), inds.size(), side);
  rhs = static_cast<double>(side);

  mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                             inds.size(), rhs);
  if (extractCliques)
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, inds.data(), vals.data(), inds.size(), rhs);

  return true;
#else
  std::vector<double> row_dual = lpsolver.getSolution().row_dual;

  const HighsLp& lp = lpsolver.getLp();

  assert(std::isfinite(upperbound));
  HighsCDouble upper = upperbound;
  double roundingError = 0.0;

  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    // @FlipRowDual row_dual[i] < 0 became row_dual[i] > 0
    if (row_dual[i] > 0) {
      if (lp.row_lower_[i] != -kHighsInf)
        // @FlipRowDual += became -=
        upper -= HighsCDouble::product(row_dual[i], lp.row_lower_[i]);
      else
        row_dual[i] = 0;
      // @FlipRowDual row_dual[i] > 0 became row_dual[i] < 0
    } else if (row_dual[i] < 0) {
      if (lp.row_upper_[i] != kHighsInf)
        // @FlipRowDual += became -=
        upper -= HighsCDouble::product(row_dual[i], lp.row_upper_[i]);
      else
        row_dual[i] = 0;
    }
    if (row_dual[i] != 0)
      roundingError +=
          std::fabs(row_dual[i]) * rowRoundingError(i, globaldomain);
  }

  inds.clear();
  vals.clear();
  inds.reserve(lp.num_col_);
  vals.reserve(lp.num_col_);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    HighsInt start = lp.a_matrix_.start_[i];
    HighsInt end = lp.a_matrix_.start_[i + 1];

    HighsCDouble exactVal = lp.col_cost_[i];

    for (HighsInt j = start; j != end; ++j) {
      const double dual = row_dual[lp.a_matrix_.index_[j]];
      if (dual == 0) continue;
      // @FlipRowDual += became -=
      exactVal -= HighsCDouble::product(lp.a_matrix_.value_[j], dual);
    }

    double val = static_cast<double>(exactVal);

    // A value this small marks a sum that cancelled, so there is no term. Any
    // other small coefficient relaxes the right-hand side below, however small
    // its term is: all coefficients of a proof can be small, and then an error
    // of 1e-9 removes feasible points when the proof is scaled up.
    if (std::fabs(val) <= std::numeric_limits<double>::min()) continue;

    bool removeValue = std::fabs(val) <= mipsolver.mipdata_->feastol;

    if (!removeValue &&
        (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] ||
         mipsolver.isColContinuous(i))) {
      if (val > 0)
        removeValue =
            lpsolver.getSolution().col_value[i] - globaldomain.col_lower_[i] <=
            mipsolver.mipdata_->feastol;
      else
        removeValue =
            globaldomain.col_upper_[i] - lpsolver.getSolution().col_value[i] <=
            mipsolver.mipdata_->feastol;
    }

    if (removeValue) {
      if (val < 0) {
        const double bound = globaldomain.col_upper_[i];
        if (bound == kHighsInf) return false;
        upper -= exactVal * bound;
        roundingError -= val * upperRoundingError(i, bound);
      } else {
        const double bound = globaldomain.col_lower_[i];
        if (bound == -kHighsInf) return false;
        upper -= exactVal * bound;
        roundingError += val * lowerRoundingError(i, bound);
      }

      continue;
    }

    vals.push_back(val);
    inds.push_back(i);
  }

  rhs = tightenProof(globaldomain, inds, vals, upper + roundingError);
  assert(std::isfinite(rhs));

  mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                             inds.size(), rhs);
  if (extractCliques && !mipsolver.mipdata_->parallelLockActive())
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, inds.data(), vals.data(), inds.size(), rhs);

  return true;
#endif
}

double HighsLpRelaxation::rowRoundingError(
    HighsInt row, const HighsDomain& globaldomain) const {
  const HighsLp& lp = lpsolver.getLp();
  double largest = 0.0;
  auto add = [&](const double value, const double factor) {
    double term = std::fabs(value * factor);
    // most terms are smaller than one before them, whatever part of them counts
    if (!(term > largest)) return;
    // an integer can be the double nearest to a number that was none
    if (HighsIntegers::isInteger(value)) term *= 0.25;
    if (term > largest && term < kHighsInf) largest = term;
  };
  // a side of the model has the rounding error of the largest side before it
  const double magnitude =
      row < getNumModelRows() ? mipsolver.mipdata_->rowMagnitude[row] : 0.0;
  add(magnitude, 1.0);
  for (const double side : {lp.row_lower_[row], lp.row_upper_[row]})
    if (side != 0.0) add(side, std::max(1.0, magnitude / std::fabs(side)));
  HighsInt len;
  const HighsInt* inds;
  const double* vals;
  getRow(row, len, inds, vals);
  for (HighsInt i = 0; i != len; ++i) {
    add(vals[i], globaldomain.col_lower_[inds[i]]);
    add(vals[i], globaldomain.col_upper_[inds[i]]);
  }
  return 1e-15 * largest;
}

double HighsLpRelaxation::boundRoundingError(const HighsInt col,
                                             const double bound,
                                             const double model_bound) const {
  if (mipsolver.isColInteger(col)) return 0.0;
  // Domain propagation moves a bound of a continuous column if that makes no
  // difference to it
  if (bound != model_bound) return mipsolver.mipdata_->epsilon;
  return HighsIntegers::isInteger(bound) ? 0.0 : kHighsTiny * std::fabs(bound);
}

double HighsLpRelaxation::lowerRoundingError(const HighsInt col,
                                             const double bound) const {
  return boundRoundingError(col, bound, mipsolver.model_->col_lower_[col]);
}

double HighsLpRelaxation::upperRoundingError(const HighsInt col,
                                             const double bound) const {
  return boundRoundingError(col, bound, mipsolver.model_->col_upper_[col]);
}

double HighsLpRelaxation::tightenProof(const HighsDomain& globaldomain,
                                       std::vector<HighsInt>& inds,
                                       std::vector<double>& vals,
                                       const HighsCDouble& exactRhs) const {
  double rhs = static_cast<double>(exactRhs);
  double terms = std::fabs(rhs);
  for (size_t i = 0; i != inds.size(); ++i)
    terms += largestTerm(vals[i], globaldomain.col_lower_[inds[i]],
                         globaldomain.col_upper_[inds[i]]);
  HighsCDouble side = rhs;
  globaldomain.tightenCoefficients(inds.data(), vals.data(), inds.size(), side);
  rhs = static_cast<double>(side);
  return rhs + 1e-15 * terms;
}

void HighsLpRelaxation::storeDualInfProof() {
  assert(lpsolver.getModelStatus() == HighsModelStatus::kInfeasible);
  hasdualproof = false;
  hasdualray = false;
  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid) return;
  HighsInt num_row = lpsolver.getNumRow();
  HighsInt num_col = lpsolver.getNumCol();

  if (row_ep.size < num_row) {
    row_ep.setup(num_row);

    if (static_cast<HighsInt>(row_ap.values.size()) < num_col) {
      row_ap.setDimension(num_col);
      dualproofvals.reserve(num_col);
      dualproofinds.reserve(num_col);
    }
  }

  if (nodeLpSolved) {
    const std::vector<double>& ray = nodeLp->rowMultipliers();
    row_ep.clear();
    row_ep.count = 0;
    for (HighsInt i = 0; i < num_row; i++)
      if (ray[i] != 0) {
        row_ep.array[i] = ray[i];
        row_ep.index[row_ep.count++] = i;
      }
    hasdualproof = true;
  } else
    lpsolver.getDualRaySparse(hasdualproof, row_ep);

  hasdualray = hasdualproof;
  if (!hasdualproof) {
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kVerbose,
                "no dual ray stored\n");
    return;
  }

  dualproofinds.clear();
  dualproofvals.clear();
  dualproofrhs = kHighsInf;
  const HighsLp& lp = lpsolver.getLp();

  assert(hasdualproof);

  HighsCDouble upper = 0.0;
  row_ap.clear();

  const HighsDomain& globaldomain =
      (worker_ && mipsolver.mipdata_->parallelLockActive())
          ? worker_->getGlobalDomain()
          : mipsolver.mipdata_->getDomain();

  // The row that the ray adds up to counts for the whole model. If a ray that
  // needs a column without a range proves nothing, then neither does its row
  double roundingError = 0.0;

  for (HighsInt i = 0; i < row_ep.count; ++i) {
    HighsInt iRow = row_ep.index[i];
    const double weight = -row_ep.array[iRow];
    if (std::fabs(weight) * getMaxAbsRowVal(iRow) <=
        mipsolver.mipdata_->epsilon)
      continue;
    else if (weight > 0) {
      if (rowUpper(iRow) == kHighsInf) continue;
      upper += static_cast<HighsCDouble>(weight) * rowUpper(iRow);
    } else {
      if (rowLower(iRow) == -kHighsInf) continue;
      upper += static_cast<HighsCDouble>(weight) * rowLower(iRow);
    }

    if (rowProvesNothing(iRow, globaldomain)) {
      hasdualproof = false;
      return;
    }
    HighsInt len;
    const HighsInt* inds;
    const double* vals;
    getRow(iRow, len, inds, vals);

    for (HighsInt j = 0; j < len; ++j)
      row_ap.add(inds[j], HighsCDouble::product(weight, vals[j]));
    roundingError += std::fabs(weight) * rowRoundingError(iRow, globaldomain);
  }

  for (HighsInt i : row_ap.getNonzeros()) {
    const HighsCDouble exactVal = row_ap.getValue<HighsCDouble>(i);
    double val = static_cast<double>(exactVal);

    // As in computeDualProof, only a sum that cancelled is no term
    if (std::abs(val) <= std::numeric_limits<double>::min()) continue;

    bool removeValue = std::abs(val) <= mipsolver.mipdata_->feastol;

    if (!removeValue &&
        (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] ||
         mipsolver.isColContinuous(i))) {
      // remove continuous entries and globally fixed entries whenever the
      // local LP's bound is not tighter than the global bound
      if (val > 0)
        removeValue = lp.col_lower_[i] - globaldomain.col_lower_[i] <=
                      mipsolver.mipdata_->feastol;
      else
        removeValue = globaldomain.col_upper_[i] - lp.col_upper_[i] <=
                      mipsolver.mipdata_->feastol;
    }

    if (removeValue) {
      const double bound =
          val < 0 ? globaldomain.col_upper_[i] : globaldomain.col_lower_[i];
      if (std::fabs(bound) == kHighsInf) {
        hasdualproof = false;
        return;
      }
      upper -= exactVal * bound;
      roundingError +=
          std::fabs(val) * (val < 0 ? upperRoundingError(i, bound)
                                    : lowerRoundingError(i, bound));

      continue;
    }

    dualproofvals.push_back(val);
    dualproofinds.push_back(i);
  }

  dualproofrhs = tightenProof(globaldomain, dualproofinds, dualproofvals,
                              upper + roundingError);

  mipsolver.mipdata_->debugSolution.checkCut(
      dualproofinds.data(), dualproofvals.data(), dualproofinds.size(),
      dualproofrhs);

  if (!mipsolver.mipdata_->parallelLockActive()) {
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, dualproofinds.data(), dualproofvals.data(),
        dualproofinds.size(), dualproofrhs);
  }
}

void HighsLpRelaxation::storeDualUBProof() {
  assert(lpsolver.getModelStatus() == HighsModelStatus::kObjectiveBound);

  dualproofinds.clear();
  dualproofvals.clear();

  if (lpsolver.getSolution().dual_valid) {
    bool use_worker_info = worker_ && mipsolver.mipdata_->parallelLockActive();
    hasdualproof =
        computeDualProof(use_worker_info ? worker_->getGlobalDomain()
                                         : mipsolver.mipdata_->getDomain(),
                         use_worker_info ? worker_->upper_limit
                                         : mipsolver.mipdata_->upper_limit,
                         dualproofinds, dualproofvals, dualproofrhs);
  } else {
    hasdualproof = false;
  }

  if (!hasdualproof) dualproofrhs = kHighsInf;
}

bool HighsLpRelaxation::checkDualProof() const {
  if (!hasdualproof) return true;
  if (dualproofrhs == kHighsInf) return false;

  HighsInt len = dualproofinds.size();

  HighsCDouble viol = -dualproofrhs;

  const HighsLp& lp = lpsolver.getLp();

  for (HighsInt i = 0; i != len; ++i) {
    HighsInt col = dualproofinds[i];
    if (dualproofvals[i] > 0) {
      if (lp.col_lower_[col] == -kHighsInf) return false;
      viol += dualproofvals[i] * lp.col_lower_[col];
    } else {
      assert(dualproofvals[i] < 0);
      if (lp.col_upper_[col] == kHighsInf) return false;
      viol += dualproofvals[i] * lp.col_upper_[col];
    }
  }

  return viol > mipsolver.mipdata_->feastol;
}

bool HighsLpRelaxation::computeDualInfProof(const HighsDomain& globaldomain,
                                            std::vector<HighsInt>& inds,
                                            std::vector<double>& vals,
                                            double& rhs) const {
  if (!hasdualproof) return false;

  assert(std::isfinite(dualproofrhs));

  inds = dualproofinds;
  vals = dualproofvals;
  rhs = dualproofrhs;
  return true;
}

void HighsLpRelaxation::storeBasis() {
  if (currentbasisstored || !lpsolver.getBasis().valid) return;
  std::shared_ptr<Checkpoint> checkpoint(new Checkpoint(),
                                         CheckpointDeleter());
  static_cast<HighsBasis&>(*checkpoint) = lpsolver.getBasis();
  const size_t numModelRows = getNumModelRows();
  if (numModelRows > 0) checkpoint->firstModelRowId = lprows[0].id;
  checkpoint->cutIds.reserve(lprows.size() - numModelRows);
  for (size_t k = numModelRows; k != lprows.size(); ++k)
    checkpoint->cutIds.push_back(lprows[k].id);
  if (mipsolver.options_mip_->mip_warm_install) {
    checkpoint->cutSlots.reserve(lprows.size() - numModelRows);
    for (size_t k = numModelRows; k != lprows.size(); ++k)
      checkpoint->cutSlots.emplace_back(lprows[k].cutpoolindex,
                                        lprows[k].index);
  }
  basischeckpoint = std::move(checkpoint);
  currentbasisstored = true;
}

bool HighsLpRelaxation::mapBasis(const HighsBasis& stored,
                                 const std::vector<uint64_t>& storedIds,
                                 HighsBasis& out) const {
  const HighsInt numCol = lpsolver.getLp().num_col_;
  const HighsInt numRow = lprows.size();
  assert(stored.row_status.size() == storedIds.size());
  out.clear();
  out.col_status = stored.col_status;
  out.row_status.assign(numRow, HighsBasisStatus::kBasic);
  bool clean = (HighsInt)stored.col_status.size() == numCol;

  HighsHashTable<uint64_t, HighsInt> storedRow;
  for (size_t i = 0; i != storedIds.size(); ++i) {
    // An LP can hold a worker's cut and its copy in the global pool, which are
    // one row here. Of a basic and a nonbasic row the nonbasic one stays: that
    // drops a row and a basic variable
    if (storedRow.insert(storedIds[i], (HighsInt)i)) continue;
    HighsInt& j = storedRow[storedIds[i]];
    if (stored.row_status[j] == HighsBasisStatus::kBasic) j = i;
  }
  std::vector<uint8_t> kept(storedIds.size(), 0);
  for (HighsInt i = 0; i != numRow; ++i) {
    const HighsInt* j = storedRow.find(lprows[i].id);
    if (j == nullptr) continue;
    out.row_status[i] = stored.row_status[*j];
    kept[*j] = 1;
  }

  for (size_t i = 0; i != storedIds.size(); ++i)
    if (!kept[i] && stored.row_status[i] != HighsBasisStatus::kBasic)
      clean = false;

  HighsInt numBasic = 0;
  for (HighsBasisStatus status : out.col_status)
    numBasic += status == HighsBasisStatus::kBasic;
  for (HighsBasisStatus status : out.row_status)
    numBasic += status == HighsBasisStatus::kBasic;
  clean = clean && numBasic == numRow;

  out.valid = false;
  out.alien = !clean;
  out.useful = true;
  return clean;
}

HighsLpRelaxation::WarmStart HighsLpRelaxation::warmInstall(
    const std::shared_ptr<const HighsBasis>& basis) {
  if (!basis || !std::get_deleter<CheckpointDeleter>(basis)) {
    solvePendingLp();
    return WarmStart::kCold;
  }
  // Its later solves can start from where this one ends
  if (pendingSolve == PendingSolve::kOriginal) solvePendingLp();
  const Checkpoint& stored = static_cast<const Checkpoint&>(*basis);
  const size_t numModelRows = getNumModelRows();
  if (stored.cutSlots.size() != stored.cutIds.size() ||
      stored.row_status.size() != numModelRows + stored.cutIds.size() ||
      (HighsInt)stored.col_status.size() != lpsolver.getNumCol()) {
    solvePendingLp();
    return WarmStart::kCold;
  }

  auto& pools = mipsolver.mipdata_->cutpools;
  const HighsCutPool& global = mipsolver.mipdata_->getCutPool();
  HighsCutPool& ownPool =
      worker_ ? worker_->getCutPool() : mipsolver.mipdata_->getCutPool();
  const HighsInt own = ownPool.index_;
  const bool carried = !stored.carried.empty();
  std::vector<HighsInt> inds;
  std::vector<double> vals;
  const bool threadSafe = mipsolver.mipdata_->parallelLockActive();

  HighsHashTable<uint64_t> inLp;
  for (const LpRow& row : lprows) inLp.insert(row.id);

  // The stored rows' ids, with a cut synced from another worker's pool taking
  // the id of its copy in the global pool
  std::vector<uint64_t> ids(numModelRows);
  std::iota(ids.begin(), ids.end(), stored.firstModelRowId);
  ids.insert(ids.end(), stored.cutIds.begin(), stored.cutIds.end());
  HighsCutSet cutset;
  HighsInt nnz = 0;
  bool missing = false;
  HighsHashTable<uint64_t> tight;
  bool twice = false;
  for (size_t k = numModelRows; k != ids.size(); ++k) {
    const HighsInt pool = stored.cutSlots[k - numModelRows].first;
    HighsInt from = -1;
    HighsInt cut = stored.cutSlots[k - numModelRows].second;
    if (pool == own && pools[own].holdsCut(cut, ids[k])) {
      from = own;
    } else {
      cut = global.findCut(ids[k]);
      if (cut != -1) {
        from = 0;
        ids[k] = global.getCutId(cut);
      }
    }
    if (stored.row_status[k] == HighsBasisStatus::kBasic) continue;
    if (from == -1 && carried && stored.carried[k - numModelRows]) {
      // gone from the pools this worker can read: add the copy to its own
      const HighsCutCopy& copy = *stored.carried[k - numModelRows];
      inds = copy.index;
      vals = copy.value;
      std::pair<HighsInt, HighsInt> duplicate(-1, -1);
      cut = ownPool.addCut(mipsolver, inds.data(), vals.data(), inds.size(),
                           copy.rhs, copy.integral, true, false, false,
                           &duplicate);
      from = own;
      // the copy of a conflict cut needs its slack in propagation again
      if (cut != -1)
        ownPool.setCutIsConflict(cut, copy.conflict);
      else
        std::tie(from, cut) = duplicate;
      if (cut != -1) ids[k] = pools[from].getCutId(cut);
      else from = -1;
    }
    if (from == -1) {
      missing = true;
      continue;
    }
    twice = !tight.insert(ids[k]) || twice;
    if (inLp.find(ids[k])) continue;
    inLp.insert(ids[k]);
    cutset.cutindices.push_back(cut);
    cutset.cutpools.push_back(from);
    nnz += pools[from].getRowLength(cut);
  }

  // a basis without some of its tight rows is no start, and neither is one with
  // two nonbasic copies of a cut: the LP keeps its own
  if (missing || twice) solvePendingLp();
  pendingSolve = PendingSolve::kNone;
  if (missing) return WarmStart::kPartial;

  if (cutset.numCuts() > 0) {
    cutset.resize(nnz);
    HighsInt pos = 0;
    for (HighsInt j = 0; j != cutset.numCuts(); ++j) {
      HighsCutPool& pool = pools[cutset.cutpools[j]];
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      pool.getCut(cutset.cutindices[j], len, inds, vals);
      cutset.ARstart_[j] = pos;
      std::copy(inds, inds + len, cutset.ARindex_.begin() + pos);
      std::copy(vals, vals + len, cutset.ARvalue_.begin() + pos);
      pos += len;
      cutset.lower_[j] = -kHighsInf;
      cutset.upper_[j] = pool.getRhs()[cutset.cutindices[j]];
      // A worker separates its own pool with thread_safe = false, which ages
      // and deletes every cut not marked as in an LP: only a cut of the global
      // pool can wait for performAging to mark it
      const bool ownCut = own != 0 && cutset.cutpools[j] == own;
      pool.cutAddedToLp(cutset.cutindices[j], threadSafe && !ownCut);
    }
    cutset.ARstart_[cutset.numCuts()] = pos;
    addCuts(cutset);
  }

  HighsBasis mapped;
  const bool clean = mapBasis(stored, ids, mapped);
  assert(clean || twice);
  if (!clean) return WarmStart::kPartial;
  lpsolver.setBasis(mapped, "HighsLpRelaxation::warmInstall");
  return WarmStart::kFull;
}

std::shared_ptr<const HighsBasis> HighsLpRelaxation::carryRows(
    const std::shared_ptr<const HighsBasis>& basis) const {
  if (!basis || !std::get_deleter<CheckpointDeleter>(basis)) return basis;
  const Checkpoint& stored = static_cast<const Checkpoint&>(*basis);
  const size_t numCuts = stored.cutSlots.size();
  if (numCuts != stored.cutIds.size()) return basis;
  const size_t numModelRows = stored.row_status.size() - numCuts;
  std::shared_ptr<Checkpoint> copy(new Checkpoint(stored), CheckpointDeleter());
  copy->carried.resize(numCuts);
  for (size_t i = 0; i != numCuts; ++i) {
    const HighsInt cut = stored.cutSlots[i].second;
    const HighsCutPool& pool =
        mipsolver.mipdata_->cutpools[stored.cutSlots[i].first];
    if (stored.row_status[numModelRows + i] != HighsBasisStatus::kBasic &&
        pool.holdsCut(cut, stored.cutIds[i]))
      copy->carried[i] = pool.copyCut(cut);
  }
  return copy;
}

template <typename Real>
HighsLpProof HighsLpRelaxation::prove(
    const std::vector<double>& multipliers, const bool ray,
    std::vector<double> rest, const std::vector<double>& row_values) const {
  const HighsLp& lp = lpsolver.getLp();
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsDomain& globaldomain = (worker_ && mipdata.parallelLockActive())
                                        ? worker_->getGlobalDomain()
                                        : mipdata.getDomain();
  if (proof_rows_version != nodeLpVersion) {
    proof_row_moves.resize(lp.num_row_);
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      proof_row_moves[i] = rowRoundingError(i, globaldomain);
    // The global domain can get their bounds before the rows change
    proof_left_out = columnsWithoutRange(globaldomain);
    // No bound is equal to this, so the first proof sets them all
    const double unset = std::numeric_limits<double>::quiet_NaN();
    proof_col_lower.assign(lp.num_col_, unset);
    proof_col_upper.assign(lp.num_col_, unset);
    proof_lower_moves.resize(lp.num_col_);
    proof_upper_moves.resize(lp.num_col_);
    proof_sizes.resize(lp.num_col_);
    proof_rows_version = nodeLpVersion;
    if (quick_proof_version == nodeLpVersion && quick_proof.usable())
      coverRowMoves();
  }
  // Those of a repair are for the bounds that it has set. Most bounds are the
  // same as for the last proof
  std::vector<double>& lower = proof_col_lower;
  std::vector<double>& upper = proof_col_upper;
  if (rest.empty()) {
    const HighsSolution& solution = lpsolver.getSolution();
    const double ray_value = ray ? rayValue() : 0.0;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      double bound = lp.col_lower_[i];
      if (bound == -kHighsInf) bound = globaldomain.col_lower_[i];
      if (lower[i] != bound) {
        lower[i] = bound;
        proof_lower_moves[i] = lowerRoundingError(i, bound);
      }
      bound = lp.col_upper_[i];
      if (bound == kHighsInf) bound = globaldomain.col_upper_[i];
      if (upper[i] != bound) {
        upper[i] = bound;
        proof_upper_moves[i] = upperRoundingError(i, bound);
      }
      const double value =
          solution.value_valid ? std::fabs(solution.col_value[i]) : 0.0;
      proof_sizes[i] = proof_left_out[i]
                           ? proofSize(lower[i], upper[i],
                                       std::max(value, ray_value))
                           : 0.0;
    }
  }
  return proveLp<Real>(lp, multipliers, ray ? nullptr : lp.col_cost_.data(),
                       proof_row_moves.data(),
                       {lower.data(), upper.data(), proof_lower_moves.data(),
                        proof_upper_moves.data(), proof_sizes.data()},
                       std::move(rest), row_values);
}

double HighsLpRelaxation::quickBound(const double negligible) {
  const HighsLp& lp = lpsolver.getLp();
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsDomain& globaldomain = (worker_ && mipdata.parallelLockActive())
                                        ? worker_->getGlobalDomain()
                                        : mipdata.getDomain();
  if (quick_proof_version != nodeLpVersion) {
    quick_proof.setup(lp, globaldomain.col_lower_.data(),
                      globaldomain.col_upper_.data());
    quick_proof_version = nodeLpVersion;
    if (!quick_proof.usable()) return -kHighsInf;
    // At least rowRoundingError() and boundRoundingError()
    for (HighsInt i = 0; i != getNumModelRows(); ++i)
      quick_proof.coverMove(i, 1.1e-15 * mipdata.rowMagnitude[i]);
    if (proof_rows_version == nodeLpVersion) coverRowMoves();
    for (HighsInt i = 0; i != lp.num_col_; ++i)
      if (!mipsolver.isColInteger(i))
        quick_proof.setMove(
            i, std::max(mipdata.epsilon, kHighsTiny * quick_proof.largest(i)));
  }
  return quick_proof.lowerBound(lp, globaldomain.col_lower_.data(),
                                globaldomain.col_upper_.data(),
                                lpsolver.getSolution().row_dual, negligible);
}

void HighsLpRelaxation::coverRowMoves() const {
  for (size_t i = 0; i != proof_row_moves.size(); ++i)
    quick_proof.coverMove(i, 1.1 * proof_row_moves[i]);
}

bool HighsLpRelaxation::rayProven() {
  // Where the LP solver has dropped a value, the ray of the LP can miss a row
  // of the MIP although the MIP has a ray too
  return lpRayProven() || mipHasRay();
}

bool HighsLpRelaxation::lpRayProven() {
  const HighsLp& lp = lpsolver.getLp();
  // Without nonzeros no simplex runs, and there is no ray to ask for. Then any
  // column without a bound on the side of its cost is one, unless the LP solver
  // has dropped the coefficients of the MIP
  if (lp.num_row_ == 0 || lp.numNz() == 0)
    return mipsolver.model_->a_matrix_.numNz() == 0;
  std::vector<double> ray(lp.num_col_);
  std::vector<HighsInt> basic_variables(lp.num_row_);
  bool has_ray = false;
  lpsolver.getPrimalRay(has_ray, ray.data());
  if (!has_ray ||
      lpsolver.getBasicVariables(basic_variables.data()) != HighsStatus::kOk)
    return false;
  std::vector<HighsCDouble> activity(lp.num_row_);
  std::vector<double> activity_size(lp.num_row_);
  // The ray has to keep to the rows of the MIP. Where the LP solver has dropped
  // a coefficient, the row of the LP can lack a side, see passLp()
  auto computeActivity = [&]() {
    std::fill(activity.begin(), activity.end(), 0.0);
    std::fill(activity_size.begin(), activity_size.end(), 0.0);
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      getRow(i, len, inds, vals);
      for (HighsInt j = 0; j != len; ++j) {
        activity[i] += HighsCDouble(vals[j]) * ray[inds[j]];
        activity_size[i] += std::fabs(vals[j] * ray[inds[j]]);
      }
    }
  };
  auto keeps = [](const double lower, const double upper, const double change,
                  const double error) {
    return (lower == -kHighsInf || change >= -error) &&
           (upper == kHighsInf || change <= error);
  };

  // Each entry is rounded to a double, and presolve has left errors in the
  // costs. A ray that gains no more than these can be one along which the
  // objective of the model doesn't change
  const double rounding = std::numeric_limits<double>::epsilon();
  auto isRay = [&]() {
    HighsCDouble objective = 0.0;
    double objective_size = 0.0;
    double objective_error = 0.0;
    for (HighsInt i = 0; i != lp.num_col_; ++i) {
      if (!keeps(lp.col_lower_[i], lp.col_upper_[i], ray[i], 0.0)) return false;
      objective += HighsCDouble(ray[i]) * lp.col_cost_[i];
      objective_size += std::fabs(ray[i] * lp.col_cost_[i]);
      objective_error +=
          std::fabs(ray[i]) * mipsolver.mipdata_->costRoundingError(i);
    }
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      if (!keeps(rowLower(i), rowUpper(i), static_cast<double>(activity[i]),
                 rounding * activity_size[i]))
        return false;
    return static_cast<double>(objective) <
           -(rounding * objective_size + objective_error);
  };

  // The ray has the rounding errors of simplex. What is left of an entry that
  // is zero in the exact ray is an error. One nonbasic variable changes along
  // the exact ray, and if it is a column then its entry is exact. So a change
  // of any other nonbasic row is an error too, and the basic columns can take
  // it back. This has to be without the first errors, or it would only balance
  // them
  std::vector<bool> nonbasic(lp.num_row_, true);
  std::vector<bool> nonbasic_col(lp.num_col_, true);
  for (const HighsInt var : basic_variables)
    if (var < 0)
      nonbasic[-var - 1] = false;
    else
      nonbasic_col[var] = false;
  bool col_enters = false;
  for (HighsInt i = 0; i != lp.num_col_; ++i)
    if (nonbasic_col[i] && ray[i] != 0) col_enters = true;
  std::vector<double> rhs(lp.num_row_);
  std::vector<double> change(lp.num_row_);
  for (int step = 0;; ++step) {
    double largest = 0.0;
    for (const double entry : ray)
      largest = std::max(largest, std::fabs(entry));
    for (const HighsInt var : basic_variables)
      if (var >= 0 && std::fabs(ray[var]) <= kHighsTiny * largest)
        ray[var] = 0.0;
    computeActivity();
    if (isRay()) return true;
    if (step == 3) return false;
    HighsInt entering_row = -1;
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      rhs[i] = nonbasic[i] ? -static_cast<double>(activity[i]) : 0.0;
      if (!col_enters && rhs[i] != 0 &&
          (entering_row == -1 ||
           std::fabs(rhs[i]) > std::fabs(rhs[entering_row])))
        entering_row = i;
    }
    if (entering_row != -1) rhs[entering_row] = 0.0;
    double largest_miss = 0.0;
    for (const double miss : rhs)
      largest_miss = std::max(largest_miss, std::fabs(miss));
    if (largest_miss == 0.0) return false;
    // The solve takes values below kHighsTiny as zero, so scale them up
    const double scale = std::exp2(-std::ilogb(largest_miss));
    for (double& miss : rhs) miss *= scale;
    if (lpsolver.getBasisSolve(rhs.data(), change.data()) != HighsStatus::kOk)
      return false;
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      if (basic_variables[i] >= 0) ray[basic_variables[i]] += change[i] / scale;
  }
}

bool HighsLpRelaxation::mipHasRay() const {
  const HighsLp& model = *mipsolver.model_;
  const HighsSparseMatrix& matrix = model.a_matrix_;
  const HighsInt num_row = model.num_row_;
  // The LP for the shortest ray that keeps to every row and bound of the MIP
  // and gains 1. A column can go up or down if it has no bound there, and its
  // two directions are columns of their own. So no column moves without need.
  // The last row is the objective
  std::vector<HighsInt> cols;
  std::vector<double> directions;
  for (HighsInt i = 0; i != model.num_col_; ++i)
    for (const double direction : {1.0, -1.0})
      if ((direction > 0 ? model.col_upper_[i] : -model.col_lower_[i]) ==
          kHighsInf) {
        cols.push_back(i);
        directions.push_back(direction);
      }
  const HighsInt num_col = cols.size();
  // The LP solver drops small values. Scale them up by powers of two, which
  // change neither a sign nor a relative error
  std::vector<int> col_scale(num_col);
  std::vector<int> row_scale(num_row + 1);
  auto forEachEntry =
      [&](const std::function<void(HighsInt, HighsInt, double)>& apply) {
        for (HighsInt i = 0; i != num_col; ++i) {
          const HighsInt col = cols[i];
          for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1];
               ++el)
            if (matrix.value_[el] != 0)
              apply(i, matrix.index_[el], directions[i] * matrix.value_[el]);
          if (model.col_cost_[col] != 0)
            apply(i, num_row, directions[i] * model.col_cost_[col]);
        }
      };
  auto fitScale = [&](std::vector<int>& scale, const bool of_rows) {
    std::vector<int> smallest(scale.size(), std::numeric_limits<int>::max());
    std::vector<int> largest(scale.size(), std::numeric_limits<int>::min());
    forEachEntry([&](const HighsInt col, const HighsInt row, double value) {
      const HighsInt i = of_rows ? row : col;
      const int size =
          std::ilogb(value) + (of_rows ? col_scale[col] : row_scale[row]);
      smallest[i] = std::min(smallest[i], size);
      largest[i] = std::max(largest[i], size);
    });
    for (size_t i = 0; i != scale.size(); ++i)
      if (smallest[i] <= largest[i]) scale[i] = -(smallest[i] + largest[i]) / 2;
  };
  for (int pass = 0; pass != 20; ++pass) {
    fitScale(row_scale, true);
    fitScale(col_scale, false);
  }

  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_row + 1;
  lp.col_cost_.assign(num_col, 1.0);
  lp.col_lower_.assign(num_col, 0.0);
  lp.col_upper_.assign(num_col, kHighsInf);
  for (HighsInt i = 0; i != num_row; ++i) {
    lp.row_lower_.push_back(mipsolver.rowLower(i) == -kHighsInf ? -kHighsInf
                                                                : 0.0);
    lp.row_upper_.push_back(mipsolver.rowUpper(i) == kHighsInf ? kHighsInf
                                                               : 0.0);
  }
  lp.row_lower_.push_back(-1.0);
  lp.row_upper_.push_back(-1.0);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_.assign(num_col + 1, 0);
  forEachEntry([&](const HighsInt col, const HighsInt row, double value) {
    lp.a_matrix_.index_.push_back(row);
    lp.a_matrix_.value_.push_back(
        std::ldexp(value, row_scale[row] + col_scale[col]));
    lp.a_matrix_.start_[col + 1] = lp.a_matrix_.index_.size();
  });
  for (HighsInt i = 0; i != num_col; ++i)
    lp.a_matrix_.start_[i + 1] =
        std::max(lp.a_matrix_.start_[i], lp.a_matrix_.start_[i + 1]);

  Highs solver;
  solver.setProfiling(mipsolver.profiling_);
  solver.setOptionValue("output_flag", false);
  solver.setOptionValue("presolve", kHighsOffString);
  solver.setOptionValue("solver", kSimplexString);
  solver.setOptionValue("primal_feasibility_tolerance", kMinimumKktTolerance);
  solver.setOptionValue(
      "time_limit",
      std::max(mipsolver.options_mip_->time_limit - mipsolver.timer_.read(),
               0.0));
  if (!mipsolver.mipdata_->passLp(lp, solver, false)) return false;

  // The ray can be small, or have entries of very different size, so the
  // tolerance of the LP solver says little. What the ray still misses the rows
  // and bounds by is scaled up for the next solve, which corrects the ray. It
  // counts only if it keeps to all of them up to the rounding of its entries
  std::vector<double> ray(num_col);
  double scale = 1.0;
  for (int step = 0; step != 8; ++step) {
    if (solver.optimizeLp() == HighsStatus::kError ||
        solver.getModelStatus() != HighsModelStatus::kOptimal)
      return false;
    double largest_miss = 0.0;
    std::vector<HighsCDouble> activity(lp.num_row_, 0.0);
    std::vector<double> activity_size(lp.num_row_, 0.0);
    double cost_error = 0.0;
    for (HighsInt i = 0; i != num_col; ++i) {
      ray[i] += solver.getSolution().col_value[i] / scale;
      largest_miss = std::max(largest_miss, -ray[i]);
      cost_error += std::ldexp(
          std::fabs(ray[i]) * mipsolver.mipdata_->costRoundingError(cols[i]),
          row_scale[num_row] + col_scale[i]);
      for (HighsInt el = lp.a_matrix_.start_[i];
           el != lp.a_matrix_.start_[i + 1]; ++el) {
        const HighsInt row = lp.a_matrix_.index_[el];
        activity[row] += HighsCDouble(lp.a_matrix_.value_[el]) * ray[i];
        activity_size[row] += std::fabs(lp.a_matrix_.value_[el] * ray[i]);
      }
    }
    const double rounding = std::numeric_limits<double>::epsilon();
    if (!(static_cast<double>(activity[num_row]) <
          -(rounding * activity_size[num_row] + cost_error)))
      return false;
    for (HighsInt i = 0; i != num_row; ++i) {
      const double value = static_cast<double>(activity[i]);
      if (!std::isfinite(value)) return false;
      if ((lp.row_lower_[i] == 0 && value < -rounding * activity_size[i]) ||
          (lp.row_upper_[i] == 0 && value > rounding * activity_size[i]))
        largest_miss = std::max(largest_miss, std::fabs(value));
    }
    if (largest_miss == 0.0) return true;
    scale = std::exp2(-std::ilogb(largest_miss));
    if (!std::isfinite(scale)) return false;
    // A larger bound could count as infinite
    std::vector<double> lower(num_col);
    for (HighsInt i = 0; i != num_col; ++i)
      lower[i] = std::max(-ray[i] * scale, -1e15);
    std::vector<double> row_lower(lp.row_lower_);
    std::vector<double> row_upper(lp.row_upper_);
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      for (double* side : {&row_lower[i], &row_upper[i]})
        if (std::fabs(*side) != kHighsInf)
          *side = static_cast<double>(*side - activity[i]) * scale;
    if (solver.changeColsBounds(0, num_col - 1, lower.data(),
                                lp.col_upper_.data()) == HighsStatus::kError ||
        solver.changeRowsBounds(0, num_row, row_lower.data(),
                                row_upper.data()) == HighsStatus::kError)
      return false;
  }
  return false;
}

double HighsLpRelaxation::objectiveTolerance(const double obj) const {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  return mipdata.objectiveFunction.isIntegral()
             ? mipdata.integralObjectiveTolerance()
             : std::max(mipdata.feastol,
                        1e-9 * std::fabs(obj + mipsolver.model_->offset_));
}

double HighsLpRelaxation::negligibleCharge(const double obj) const {
  // An integral objective has no ties that the charge could keep open: the
  // limit is a step below the incumbent
  if (mipsolver.mipdata_->objectiveFunction.isIntegral()) return 0.0;
  return mipsolver.options_mip_->mip_feasibility_tolerance *
         std::max(1.0, std::fabs(obj + mipsolver.model_->offset_));
}

// Solves a system for the variables that have entered a basis, or for their
// steps. Variable k of them has columns[k] in terms of that basis, and takes
// the place leaving[k]
template <typename Real>
static bool solveForEntered(
    const std::vector<std::vector<HighsCDouble>>& columns,
    const std::vector<HighsInt>& leaving, const bool transpose,
    std::vector<Real>& x) {
  const size_t num = columns.size();
  auto size = [](const Real& v) { return std::fabs(static_cast<double>(v)); };
  std::vector<std::vector<Real>> system(num, std::vector<Real>(num));
  for (size_t i = 0; i != num; ++i)
    for (size_t k = 0; k != num; ++k)
      system[i][k] = static_cast<Real>(transpose ? columns[i][leaving[k]]
                                                 : columns[k][leaving[i]]);
  for (size_t k = 0; k != num; ++k) {
    size_t pivot = k;
    for (size_t i = k + 1; i != num; ++i)
      if (size(system[i][k]) > size(system[pivot][k])) pivot = i;
    if (size(system[pivot][k]) == 0.0) return false;
    std::swap(system[k], system[pivot]);
    std::swap(x[k], x[pivot]);
    for (size_t i = 0; i != num; ++i) {
      const Real factor = system[i][k] / system[k][k];
      if (i == k || size(factor) == 0.0) continue;
      for (size_t l = k; l != num; ++l) system[i][l] -= factor * system[k][l];
      x[i] -= factor * x[k];
    }
  }
  for (size_t k = 0; k != num; ++k) x[k] /= system[k][k];
  return true;
}

std::vector<double> HighsLpRelaxation::repairMultipliers(
    const HighsMipSolver& mip, Highs& solver, std::vector<double>& col_lower,
    std::vector<double>& col_upper, const double max_loss, const bool ray,
    std::vector<double>& multipliers, std::vector<double>& row_values,
    const std::vector<double>& cost_errors,
    const std::vector<double>& value_rest, const InnerDuals& inner_duals,
    bool* needs_exact) {
  const HighsLp& lp = solver.getLp();
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  const HighsSolution& solution = solver.getSolution();
  const HighsInt num_row = lp.num_row_;
  const HighsInt num_var = lp.num_col_ + num_row;
  std::vector<HighsInt> basic(num_row);
  if (!solver.getBasis().valid || !solution.value_valid ||
      solver.getBasicVariables(basic.data()) != HighsStatus::kOk)
    return {};
  // Variable num_col + i is what is subtracted from row i to make it zero
  for (HighsInt& var : basic)
    if (var < 0) var = lp.num_col_ - var - 1;
  auto isCol = [&](const HighsInt var) { return var < lp.num_col_; };
  row_values.assign(num_row, kHighsInf);
  auto sideOrValue = [&](const double side, const HighsInt row) {
    return std::fabs(side) < kHighsInf || row_values[row] == kHighsInf
               ? side
               : row_values[row];
  };
  auto lower = [&](const HighsInt var) {
    const HighsInt row = var - lp.num_col_;
    return isCol(var) ? col_lower[var] : sideOrValue(lp.row_lower_[row], row);
  };
  auto upper = [&](const HighsInt var) {
    const HighsInt row = var - lp.num_col_;
    return isCol(var) ? col_upper[var] : sideOrValue(lp.row_upper_[row], row);
  };
  auto value = [&](const HighsInt var) {
    return isCol(var) ? solution.col_value[var]
                      : solution.row_value[var - lp.num_col_];
  };
  std::vector<double> rest(num_row);
  bool has_rest = false;
  auto reducedCost = [&](const HighsInt var) -> HighsCDouble {
    if (!isCol(var))
      return HighsCDouble(multipliers[var - lp.num_col_]) +
             rest[var - lp.num_col_];
    HighsCDouble d = ray ? 0.0 : lp.col_cost_[var];
    for (HighsInt el = matrix.start_[var]; el != matrix.start_[var + 1]; ++el) {
      HighsCDouble coefficient = matrix.value_[el];
      if (!value_rest.empty()) coefficient += value_rest[el];
      const HighsInt row = matrix.index_[el];
      d -= coefficient * multipliers[row];
      if (has_rest) d -= coefficient * rest[row];
    }
    return d;
  };
  // How far the rounding of the coefficients can put a reduced cost off, and
  // how large it can be if it is zero for the exact multipliers
  auto error = [&](const HighsInt var) {
    if (!isCol(var))
      return HighsLpProofSum::reducedCostError(
          0, std::fabs(multipliers[var - lp.num_col_]));
    double spread = ray ? 0.0 : std::fabs(lp.col_cost_[var]);
    const HighsInt start = matrix.start_[var];
    const HighsInt end = matrix.start_[var + 1];
    for (HighsInt el = start; el != end; ++el)
      spread += std::fabs(matrix.value_[el] * multipliers[matrix.index_[el]]);
    return HighsLpProofSum::reducedCostError(end - start, spread);
  };
  auto negligible = [&](const HighsInt var) {
    return HighsLpProofSum::kSecondOrder * error(var);
  };

  // Variable entering[k] is now basic instead of basic[leaving[k]]. Its column
  // in terms of the basis of the solver is columns[k]
  const HighsInt max_exchanges = 50;
  std::vector<HighsInt> entering;
  std::vector<HighsInt> leaving;
  std::vector<std::vector<HighsCDouble>> columns;
  std::vector<bool> left(num_row);
  std::vector<bool> is_basic(num_var);
  for (const HighsInt var : basic) is_basic[var] = true;
  // The infeasible variable of a ray keeps its place, and its reduced cost of
  // one or minus one
  HighsInt infeasible = -1;
  const bool exact = needs_exact && *needs_exact;
  if (needs_exact) *needs_exact = false;
  // The sign of a row variable's column in the basis is that of a column
  auto sign = [&](const HighsInt var) { return isCol(var) ? 1.0 : -1.0; };
  // Steps of iterative refinement, until the basic variables have reduced costs
  // of zero up to an error of the second order. One that has is not corrected.
  // Its rounding error would spread to rows whose multiplier is zero, and then
  // a column with no other rows has a reduced cost as large as its terms
  std::vector<double> rhs(num_row);
  std::vector<double> change(num_row);
  auto refine = [&]() {
    for (int step = 0; step != 4; ++step) {
      bool done = true;
      auto residual = [&](const HighsInt var, const double wanted) {
        const double d = static_cast<double>(reducedCost(var) - wanted);
        if (std::fabs(d) <= negligible(var)) return 0.0;
        done = false;
        return d * sign(var);
      };
      for (HighsInt i = 0; i != num_row; ++i)
        rhs[i] = left[i]
                     ? 0.0
                     : residual(basic[i], i == infeasible
                                              ? std::round(static_cast<double>(
                                                    reducedCost(basic[i])))
                                              : 0.0);
      std::vector<double> steps(entering.size());
      std::vector<HighsCDouble> exact_steps(exact ? entering.size() : 0);
      for (size_t k = 0; k != entering.size(); ++k) {
        steps[k] = residual(entering[k], 0.0);
        if (exact) exact_steps[k] = steps[k];
        for (HighsInt i = 0; i != num_row; ++i) {
          if (left[i]) continue;
          if (exact)
            exact_steps[k] -= columns[k][i] * rhs[i];
          else
            steps[k] -= static_cast<double>(columns[k][i]) * rhs[i];
        }
      }
      if (done) return true;
      if (!(exact ? solveForEntered(columns, leaving, true, exact_steps)
                  : solveForEntered(columns, leaving, true, steps)))
        return false;
      for (size_t k = 0; k != exact_steps.size(); ++k)
        steps[k] = static_cast<double>(exact_steps[k]);
      double largest = 0.0;
      for (size_t k = 0; k != entering.size(); ++k) rhs[leaving[k]] = steps[k];
      for (const double entry : rhs) {
        if (exact && !std::isfinite(entry)) return false;
        largest = std::max(largest, std::fabs(entry));
      }
      if (largest == 0.0 || !std::isfinite(largest)) return false;
      // The solve takes values below kHighsTiny as zero, so scale them up. The
      // scale of a denormal value would be infinite
      const double scale = std::exp2(std::min(-std::ilogb(largest), 1023));
      for (double& entry : rhs) entry *= scale;
      if (solver.getBasisTransposeSolve(rhs.data(), change.data()) !=
          HighsStatus::kOk)
        return false;
      for (HighsInt i = 0; i != num_row; ++i) {
        const double step = change[i] / scale;
        HighsCDouble sum = HighsCDouble(multipliers[i]) + rest[i] + step;
        // What is left is the error of the step, and the exact multiplier is
        // zero or much smaller. Without this a multiplier of zero would only
        // get smaller with each step, and its sign would decide whether a
        // column without a bound has to enter the basis. The next step corrects
        // it if it isn't zero
        if (std::fabs(static_cast<double>(sum)) <= 1e-9 * std::fabs(step))
          sum = 0.0;
        multipliers[i] = static_cast<double>(sum);
        rest[i] = static_cast<double>(sum - multipliers[i]);
      }
      has_rest = true;
      // A basic row has a multiplier of zero
      for (HighsInt i = 0; i != num_row; ++i)
        if (is_basic[lp.num_col_ + i] &&
            (infeasible == -1 || basic[infeasible] != lp.num_col_ + i))
          multipliers[i] = rest[i] = 0.0;
    }
    return true;
  };
  if (ray)
    for (HighsInt i = 0; i != num_row; ++i)
      if (std::fabs(static_cast<double>(reducedCost(basic[i]))) > 0.5)
        infeasible = i;
  if (!refine()) {
    // The signs of these multipliers were not checked
    if (exact) *needs_exact = true;
    return {};
  }

  // The largest reduced cost with which a variable can move without end against
  // its sign, together with the basic variables, in a model whose numbers are
  // those of the LP up to their rounding, and at no cost there. The reduced
  // cost is the slope of the objective. The errors of the coefficients of each
  // column that moves count in it as much as those of the costs. Those that
  // presolve has left in the costs can be larger than the costs show. Negative
  // if a bound or a side is in the way
  auto freeSlope = [&](const HighsInt entry, const double reduced_cost,
                       const std::vector<double>& column,
                       const std::vector<double>& entered) {
    std::vector<HighsCDouble> activity(num_row);
    std::vector<double> size(num_row);
    std::vector<HighsInt> num_term(num_row);
    double slope_error = 0.0;
    auto move = [&](const HighsInt var, const double step) {
      if (!isCol(var) || std::fabs(step) <= kHighsTiny) return true;
      if (std::fabs(step > 0 ? col_upper[var] : col_lower[var]) < kHighsInf)
        return false;
      double spread = std::fabs(lp.col_cost_[var]);
      const HighsInt start = matrix.start_[var];
      const HighsInt end = matrix.start_[var + 1];
      for (HighsInt el = start; el != end; ++el) {
        const HighsInt row = matrix.index_[el];
        spread += std::fabs(matrix.value_[el] * multipliers[row]);
        activity[row] += HighsCDouble(matrix.value_[el]) * step;
        size[row] += std::fabs(matrix.value_[el] * step);
        ++num_term[row];
      }
      slope_error += std::fabs(step) *
                     (HighsLpProofSum::reducedCostError(end - start, spread) +
                      (cost_errors.empty() ? 0.0 : cost_errors[var]));
      return true;
    };
    const double direction = reduced_cost > 0 ? -1.0 : 1.0;
    if (!move(entry, direction)) return -1.0;
    const double back = -direction * sign(entry);
    for (HighsInt i = 0; i != num_row; ++i)
      if (!left[i] && !move(basic[i], back * column[i])) return -1.0;
    for (size_t k = 0; k != entering.size(); ++k)
      if (!move(entering[k], back * entered[k])) return -1.0;
    for (HighsInt row = 0; row != num_row; ++row) {
      const double step = static_cast<double>(activity[row]);
      if (std::fabs(step) <=
          HighsLpProofSum::reducedCostError(num_term[row], size[row]))
        continue;
      // A nonbasic row stays where it is. If it moves, then the step of a
      // column was left out above, and a bound can stop that column
      if (multipliers[row] != 0.0 && entry != lp.num_col_ + row) return -1.0;
      if (std::fabs(step > 0 ? lp.row_upper_[row] : lp.row_lower_[row]) <
          kHighsInf)
        return -1.0;
    }
    return slope_error;
  };

  // Whether the reduced cost has a finite bound on its side for sure. Most have
  // one, and then its value is not needed
  auto isBounded = [&](const HighsInt var) {
    const bool has_lower = lower(var) > -kHighsInf;
    const bool has_upper = upper(var) < kHighsInf;
    if (has_lower && has_upper) return true;
    if (!isCol(var) || !(has_lower || has_upper)) return false;
    double d = ray ? 0.0 : lp.col_cost_[var];
    double spread = std::fabs(d);
    const HighsInt start = matrix.start_[var];
    const HighsInt end = matrix.start_[var + 1];
    for (HighsInt el = start; el != end; ++el) {
      const double term = matrix.value_[el] * multipliers[matrix.index_[el]];
      d -= term;
      spread += std::fabs(term);
    }
    // Twice the error, for the rests of the multipliers
    const double error =
        2 * HighsLpProofSum::reducedCostError(end - start, spread);
    return has_lower ? d > error : d < -error;
  };

  // A variable that moves freely has a reduced cost of zero but for errors, and
  // its value stands in for the bound that it lacks. A later pivot can give it
  // another reduced cost, and then the value is no bound
  struct StandIn {
    HighsInt var;
    double largest;  // reduced cost for which the value stands in
    double lower;    // bounds of a column without it
    double upper;
  };
  std::vector<StandIn> stand_ins;
  auto findStandIn = [&](const HighsInt var) {
    return std::find_if(stand_ins.begin(), stand_ins.end(),
                        [&](const StandIn& s) { return s.var == var; });
  };
  auto addStandIn = [&](const HighsInt var, const double reduced_cost,
                        const double largest) {
    // Without two bounds a column can have a stand-in for each
    auto s = findStandIn(var);
    if (s != stand_ins.end())
      s->largest = std::min(s->largest, largest);
    else
      stand_ins.push_back({var, largest, isCol(var) ? col_lower[var] : 0.0,
                           isCol(var) ? col_upper[var] : 0.0});
    // The reduced cost is zero but for errors, so its term is no gain
    const double stand_in = reduced_cost > 0 ? std::min(value(var), 0.0)
                                             : std::max(value(var), 0.0);
    if (isCol(var))
      (reduced_cost > 0 ? col_lower : col_upper)[var] = stand_in;
    else
      row_values[var - lp.num_col_] = stand_in;
  };
  auto dropStandIns = [&]() {
    for (size_t k = 0; k != stand_ins.size();) {
      const StandIn& s = stand_ins[k];
      if (std::fabs(static_cast<double>(reducedCost(s.var))) <= s.largest) {
        ++k;
        continue;
      }
      if (isCol(s.var)) {
        col_lower[s.var] = s.lower;
        col_upper[s.var] = s.upper;
      } else {
        row_values[s.var - lp.num_col_] = kHighsInf;
      }
      stand_ins[k] = stand_ins.back();
      stand_ins.pop_back();
    }
  };

  // Whether a short step inside the dual makes up for the wrong sign of a
  // reduced cost, as seekInnerDuals() sees to it. A row has a multiplier
  // instead, which the step leaves out. Then the reduced costs of the columns
  // in the row change
  const double tolerance = solver.getOptions().dual_feasibility_tolerance;
  const double least_room = tolerance * tolerance;
  std::vector<double> row_room;
  auto isTie = [&](const HighsInt var, const double reduced_cost) {
    if (isCol(var))
      return std::fabs(reduced_cost) <= std::max(least_room, error(var));
    if (row_room.empty()) {
      row_room.assign(num_row, kHighsInf);
      for (HighsInt col = 0; col != lp.num_col_; ++col) {
        if (col_lower[col] > -kHighsInf && col_upper[col] < kHighsInf) continue;
        const double room = std::max(least_room, error(col));
        for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1];
             ++el) {
          double& least = row_room[matrix.index_[el]];
          least = std::min(least, room / std::fabs(matrix.value_[el]));
        }
      }
    }
    return std::fabs(reduced_cost) <= row_room[var - lp.num_col_];
  };
  // These are left to a step inside the dual. Without a point to step to, their
  // variables have to enter like all others. The first one that would have to
  // asks for the point
  bool seek = static_cast<bool>(inner_duals);
  const HighsInnerDuals* point = nullptr;

  // Set below, since it needs the columns in the basis
  std::function<bool()> hasClearSigns;

  // The proof leaves out a multiplier on a side that is not there. This changes
  // the reduced costs of the columns in the row, and a row that loses its value
  // can have such a multiplier
  auto finish = [&]() {
    if (point) {
      point->stepInside(lp, col_lower.data(), col_upper.data(), multipliers,
                        rest);
      has_rest = true;
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (HighsInt i = 0; i != num_row; ++i) {
        if (multipliers[i] == 0.0 && rest[i] == 0.0) continue;
        const HighsInt var = lp.num_col_ + i;
        const double side = multipliers[i] > 0 ? lower(var) : upper(var);
        if (multipliers[i] != 0.0 && std::fabs(side) < kHighsInf) continue;
        multipliers[i] = rest[i] = 0.0;
        changed = true;
      }
      const size_t num_stand_in = stand_ins.size();
      dropStandIns();
      changed = changed || stand_ins.size() != num_stand_in;
    }
    // With value_rest the numbers are those of the model
    if (exact && value_rest.empty() && !hasClearSigns()) *needs_exact = true;
    return rest;
  };

  // Refines a variable's column in terms of the basis of the solver, until it
  // misses the column of the LP by an error of the second order
  auto refineColumn = [&](const HighsInt var, std::vector<HighsCDouble>& x) {
    std::vector<double> step(num_row);
    for (int round = 0; round != 5; ++round) {
      std::vector<HighsCDouble> miss(num_row);
      std::vector<double> size(num_row);
      std::vector<HighsInt> num_term(num_row);
      auto add = [&](const HighsInt v, const HighsCDouble& factor) {
        const double factor_size = std::fabs(static_cast<double>(factor));
        if (factor_size == 0.0) return;
        auto addTerm = [&](const HighsInt row, const HighsCDouble& entry) {
          miss[row] += entry * factor;
          size[row] += std::fabs(static_cast<double>(entry)) * factor_size;
          ++num_term[row];
        };
        if (!isCol(v)) return addTerm(v - lp.num_col_, 1.0);
        for (HighsInt el = matrix.start_[v]; el != matrix.start_[v + 1]; ++el) {
          HighsCDouble coefficient = matrix.value_[el];
          if (!value_rest.empty()) coefficient += value_rest[el];
          addTerm(matrix.index_[el], coefficient);
        }
      };
      add(var, 1.0);
      for (HighsInt i = 0; i != num_row; ++i) add(basic[i], -x[i]);
      double largest = 0.0;
      for (HighsInt i = 0; i != num_row; ++i) {
        rhs[i] = static_cast<double>(miss[i]);
        if (!std::isfinite(rhs[i])) return false;
        if (std::fabs(rhs[i]) <=
            HighsLpProofSum::kSecondOrder *
                HighsLpProofSum::reducedCostError(num_term[i], size[i]))
          rhs[i] = 0.0;
        largest = std::max(largest, std::fabs(rhs[i]));
      }
      if (largest == 0.0) return true;
      const double scale = std::exp2(std::min(-std::ilogb(largest), 1023));
      for (double& entry : rhs) entry *= scale;
      if (solver.getBasisSolve(rhs.data(), step.data()) != HighsStatus::kOk)
        return false;
      for (HighsInt i = 0; i != num_row; ++i) x[i] += step[i] / scale;
    }
    return false;
  };

  // Whether the entry for a basic variable, in the column of one that is to
  // enter, can be an error of the numbers of the LP. The closest double to 0.2
  // misses it by 1e-17, and a ray of the model then has an entry of that size
  // where it has none. A pivot on it would prove a bound of an unbounded model.
  // The row of the inverse of the current basis says how much the errors of
  // each row count
  auto canBeError = [&](const HighsInt var, const HighsInt place,
                        const std::vector<double>& column,
                        const std::vector<double>& entered) {
    const size_t num = entering.size();
    std::vector<HighsCDouble> steps(num);
    for (size_t k = 0; k != num; ++k)
      if (place < num_row)
        steps[k] = -columns[k][place];
      else if (place == num_row + static_cast<HighsInt>(k))
        steps[k] = 1.0;
    if (!solveForEntered(columns, leaving, true, steps)) return true;
    std::vector<HighsCDouble> target(num_row);
    if (place < num_row) target[place] = 1.0;
    for (size_t k = 0; k != num; ++k) target[leaving[k]] = steps[k];
    // One solve can make the weights far too small if the basis is close to
    // singular. So they are refined until no double changes
    std::vector<HighsCDouble> weight(num_row);
    std::vector<double> step(num_row);
    for (int round = 0;; ++round) {
      double largest = 0.0;
      for (HighsInt i = 0; i != num_row; ++i) {
        HighsCDouble miss = target[i];
        const HighsInt v = basic[i];
        if (!isCol(v))
          miss -= weight[v - lp.num_col_];
        else
          for (HighsInt el = matrix.start_[v]; el != matrix.start_[v + 1]; ++el)
            miss -= weight[matrix.index_[el]] * matrix.value_[el];
        rhs[i] = static_cast<double>(miss);
        if (!std::isfinite(rhs[i])) return true;
        largest = std::max(largest, std::fabs(rhs[i]));
      }
      if (largest == 0.0) break;
      // For the scale, see refine()
      const double scale = std::exp2(std::min(-std::ilogb(largest), 1023));
      for (double& entry : rhs) entry *= scale;
      if (round == 5 ||
          solver.getBasisTransposeSolve(rhs.data(), step.data()) !=
              HighsStatus::kOk)
        return true;
      bool changed = false;
      for (HighsInt i = 0; i != num_row; ++i) {
        const double last = static_cast<double>(weight[i]);
        weight[i] += step[i] / scale;
        changed = changed || static_cast<double>(weight[i]) != last;
      }
      if (!changed) break;
    }
    std::vector<double> size(num_row);
    std::vector<HighsInt> num_term(num_row);
    auto add = [&](const HighsInt v, const double factor) {
      if (!isCol(v) || factor == 0.0) return;
      for (HighsInt el = matrix.start_[v]; el != matrix.start_[v + 1]; ++el) {
        size[matrix.index_[el]] += std::fabs(matrix.value_[el] * factor);
        ++num_term[matrix.index_[el]];
      }
    };
    add(var, 1.0);
    for (HighsInt i = 0; i != num_row; ++i)
      if (!left[i]) add(basic[i], column[i]);
    for (size_t k = 0; k != num; ++k) add(entering[k], entered[k]);
    double error = 0.0;
    for (HighsInt i = 0; i != num_row; ++i)
      error += std::fabs(static_cast<double>(weight[i])) *
               HighsLpProofSum::reducedCostError(num_term[i], size[i]);
    const double entry =
        place < num_row ? column[place] : entered[place - num_row];
    return !(std::fabs(entry) > error);
  };

  // Whether the reduced costs of the variables with one bound have their signs
  // also in a model whose numbers are those of the LP up to their rounding. A
  // small pivot can make the multipliers 1e9 and more, and the rounding of 1.05
  // times that hides the gain of a ray. A reduced cost of zero is a tie of the
  // model, as elsewhere. At a basis the reduced costs of the basic variables
  // stay zero, so their errors count as well, by their entries in the column
  hasClearSigns = [&]() {
    auto modelError = [&](const HighsInt var) {
      const bool has_cost = !ray && isCol(var) && !cost_errors.empty();
      return error(var) + (has_cost ? cost_errors[var] : 0.0);
    };
    auto isZero = [&](const HighsInt var, const double d) {
      return std::fabs(d) <= negligible(var);
    };
    std::vector<HighsInt> unsure;
    for (HighsInt var = 0; var != num_var; ++var) {
      const bool has_lower = lower(var) > -kHighsInf;
      const bool has_upper = upper(var) < kHighsInf;
      if (is_basic[var] || (has_lower && has_upper)) continue;
      const double d = static_cast<double>(reducedCost(var));
      if (isZero(var, d)) continue;
      // There is no proof anyway
      if (d > 0 ? !has_lower : !has_upper) return true;
      if (std::fabs(d) <= modelError(var)) return false;
      unsure.push_back(var);
    }
    std::vector<double> solved(num_row);
    for (const HighsInt var : unsure) {
      if (mip.timer_.read() >= mip.options_mip_->time_limit ||
          (isCol(var) ? solver.getReducedColumn(var, solved.data())
                      : solver.getBasisInverseCol(var - lp.num_col_,
                                                  solved.data())) !=
              HighsStatus::kOk)
        return false;
      std::vector<HighsCDouble> column(solved.begin(), solved.end());
      if (!refineColumn(var, column)) return false;
      std::vector<HighsCDouble> entered(entering.size());
      for (size_t k = 0; k != entering.size(); ++k)
        entered[k] = column[leaving[k]];
      if (!solveForEntered(columns, leaving, false, entered)) return false;
      double limit = modelError(var);
      for (size_t k = 0; k != entering.size(); ++k) {
        limit += std::fabs(static_cast<double>(entered[k])) *
                 modelError(entering[k]);
        for (HighsInt i = 0; i != num_row; ++i)
          column[i] -= entered[k] * columns[k][i];
      }
      for (HighsInt i = 0; i != num_row; ++i)
        if (!left[i])
          limit += std::fabs(static_cast<double>(column[i])) *
                   modelError(basic[i]);
      if (!(std::fabs(static_cast<double>(reducedCost(var))) > limit))
        return false;
    }
    return true;
  };

  // A variable that has left has a price that was accepted, unless its bound
  // turns out to be the infinite one
  std::vector<bool> accepted(num_var);
  std::vector<double> column(num_row);
  for (int round = 0; round != 5; ++round) {
    bool changed = false;
    for (HighsInt var = 0; var != num_var; ++var) {
      if (is_basic[var] || lower(var) == upper(var)) continue;
      if ((accepted[var] || max_loss == std::numeric_limits<double>::max()) &&
          isBounded(var))
        continue;
      const double d = static_cast<double>(reducedCost(var));
      const double bound = d > 0 ? lower(var) : upper(var);
      // Nothing stops a variable with a stand-in, whatever it costs the proof
      if (d == 0.0 || (std::fabs(bound) < kHighsInf &&
                       (accepted[var] || d * (value(var) - bound) <= max_loss ||
                        findStandIn(var) != stand_ins.end())))
        continue;
      if (std::fabs(d) <= negligible(var)) continue;
      if (seek) point = inner_duals();
      seek = false;
      if (point && isTie(var, d)) continue;
      if (static_cast<HighsInt>(entering.size()) == max_exchanges ||
          mip.timer_.read() >= mip.options_mip_->time_limit ||
          (isCol(var)
               ? solver.getReducedColumn(var, column.data())
               : solver.getBasisInverseCol(var - lp.num_col_, column.data())) !=
              HighsStatus::kOk)
        return finish();
      // In terms of the current basis
      std::vector<HighsCDouble> full_column(column.begin(), column.end());
      std::vector<double> entered(entering.size());
      double least_pivot = kHighsTiny;
      if (exact) {
        if (!refineColumn(var, full_column)) return finish();
        std::vector<HighsCDouble> current = full_column;
        std::vector<HighsCDouble> exact_entered(entering.size());
        for (size_t k = 0; k != entering.size(); ++k)
          exact_entered[k] = current[leaving[k]];
        if (!solveForEntered(columns, leaving, false, exact_entered))
          return finish();
        double largest = 0.0;
        for (size_t k = 0; k != entering.size(); ++k) {
          for (HighsInt i = 0; i != num_row; ++i)
            current[i] -= exact_entered[k] * columns[k][i];
          entered[k] = static_cast<double>(exact_entered[k]);
        }
        for (HighsInt i = 0; i != num_row; ++i) {
          column[i] = static_cast<double>(current[i]);
          largest = std::max(largest,
                             std::fabs(static_cast<double>(full_column[i])));
        }
        least_pivot = HighsLpProofSum::kSecondOrder *
                      HighsLpProofSum::reducedCostError(num_row, largest);
      } else {
        for (size_t k = 0; k != entering.size(); ++k)
          entered[k] = column[leaving[k]];
        if (!solveForEntered(columns, leaving, false, entered)) return finish();
        for (size_t k = 0; k != entering.size(); ++k)
          for (HighsInt i = 0; i != num_row; ++i)
            column[i] -= entered[k] * static_cast<double>(columns[k][i]);
      }
      // Take the basic variable whose bound costs least. One that violates its
      // bound even helps
      double least;
      HighsInt best;
      std::vector<bool> is_error(num_row + entering.size());
      auto consider = [&](const HighsInt basic_var, const double entry,
                          const HighsInt place) {
        if (std::fabs(entry) <= least_pivot || is_error[place]) return;
        const double step = -d * sign(var) / entry * sign(basic_var);
        const double limit = step > 0 ? lower(basic_var) : upper(basic_var);
        const double loss = step * (value(basic_var) - limit);
        if (std::fabs(limit) >= kHighsInf || !(loss < least)) return;
        least = loss;
        best = place;
      };
      while (true) {
        least = kHighsInf;
        best = -1;
        for (HighsInt i = 0; i != num_row; ++i)
          if (!left[i] && i != infeasible) consider(basic[i], column[i], i);
        for (size_t k = 0; k != entering.size(); ++k)
          consider(entering[k], entered[k], num_row + static_cast<HighsInt>(k));
        // With value_rest the numbers are those of the model
        if (best == -1 || !exact || !value_rest.empty() ||
            !canBeError(var, best, column, entered))
          break;
        is_error[best] = true;
      }
      if (best == -1) {
        // After an exchange on a small pivot the multipliers can be 1e14. Their
        // rounding then hides a real gain, so there is no stand-in
        const double largest =
            ray || exact ? -1.0 : freeSlope(var, d, column, entered);
        if (!(std::fabs(d) <= largest)) {
          if (needs_exact && !exact && std::fabs(bound) >= kHighsInf)
            *needs_exact = true;
          return finish();
        }
        addStandIn(var, d, largest);
        continue;
      }
      changed = true;
      const HighsInt leaves =
          best < num_row ? basic[best] : entering[best - num_row];
      is_basic[leaves] = false;
      accepted[leaves] = true;
      is_basic[var] = true;
      if (best < num_row) {
        left[best] = true;
        entering.push_back(var);
        leaving.push_back(best);
        columns.push_back(std::move(full_column));
      } else {
        entering[best - num_row] = var;
        columns[best - num_row] = std::move(full_column);
      }
      if (!refine()) return finish();
      dropStandIns();
    }
    if (!changed) break;
  }
  return finish();
}

bool HighsLpRelaxation::hasCoefficientsOfInput() const {
  const HighsLp& lp = lpsolver.getLp();
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  const HighsSparseMatrix& input = mipsolver.orig_model_->a_matrix_;
  assert(matrix.isColwise() && input.isColwise());
  if (lp.num_row_ != mipsolver.numRow()) return false;
  const presolve::HighsPostsolveStack& stack =
      mipsolver.mipdata_->postSolveStack;
  std::vector<HighsInt> reduced_row(mipsolver.orig_model_->num_row_, -1);
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    const HighsInt row = stack.getOrigRowIndex(i);
    if (row >= mipsolver.orig_model_->num_row_) return false;
    reduced_row[row] = i;
  }
  // The scales of the columns and rows are powers of two. Each entry ties that
  // of its column to that of its row. parent leads to the representative of all
  // that are tied, and exponent is the scale in terms of that of the parent. It
  // is negated for a row, so that an entry is scaled by the difference
  const HighsInt num_scale = lp.num_col_ + lp.num_row_;
  std::vector<HighsInt> parent(num_scale);
  std::iota(parent.begin(), parent.end(), 0);
  std::vector<int> exponent(num_scale);
  auto find = [&](HighsInt k, int& sum) {
    sum = 0;
    while (parent[k] != k) {
      const HighsInt next = parent[k];
      exponent[k] += exponent[next];
      parent[k] = parent[next];
      sum += exponent[k];
      k = parent[k];
    }
    return k;
  };
  std::vector<double> value(lp.num_row_);
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    const HighsInt input_col = stack.getOrigColIndex(col);
    if (input_col >= mipsolver.orig_model_->num_col_) return false;
    HighsInt num_entry = 0;
    for (HighsInt el = input.start_[input_col];
         el != input.start_[input_col + 1]; ++el) {
      const HighsInt row = reduced_row[input.index_[el]];
      if (row == -1 || input.value_[el] == 0.0) continue;
      value[row] = input.value_[el];
      ++num_entry;
    }
    for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1]; ++el) {
      if (matrix.value_[el] == 0.0) continue;
      const HighsInt row = matrix.index_[el];
      int input_exponent;
      int lp_exponent;
      if (std::fabs(std::frexp(value[row], &input_exponent)) !=
          std::fabs(std::frexp(matrix.value_[el], &lp_exponent)))
        return false;
      value[row] = 0.0;
      --num_entry;
      int col_scale;
      int row_scale;
      const HighsInt col_root = find(col, col_scale);
      const HighsInt row_root = find(lp.num_col_ + row, row_scale);
      const int scale = lp_exponent - input_exponent;
      if (col_root != row_root) {
        parent[col_root] = row_root;
        exponent[col_root] = scale + row_scale - col_scale;
      } else if (col_scale - row_scale != scale) {
        return false;
      }
    }
    if (num_entry != 0) return false;
  }
  return true;
}

HighsLpProof HighsLpRelaxation::proveAgain(std::vector<double>& multipliers,
                                           const bool ray,
                                           std::vector<double>& row_values,
                                           const bool has_bound) {
  std::vector<double> cost_errors(lpsolver.getNumCol());
  for (size_t i = 0; i != cost_errors.size(); ++i)
    cost_errors[i] = mipsolver.mipdata_->costRoundingError(i);
  bool needs_exact = false;
  auto repair = [&](const InnerDuals& inner_duals) {
    std::vector<double> rest =
        repairMultipliers(mipsolver, lpsolver, proof_col_lower, proof_col_upper,
                          std::numeric_limits<double>::max(), ray, multipliers,
                          row_values, cost_errors, {}, inner_duals,
                          &needs_exact);
    return prove<HighsCDouble>(multipliers, ray, std::move(rest), row_values);
  };
  const std::vector<double> unrepaired = multipliers;
  // Only where no other proof has a bound, that of the kernel included. And
  // only if presolve has computed no coefficient: a zero can then be 1e-17, and
  // its size doesn't show that it is an error. The proof in doubles is for the
  // bounds of the columns, which a repair replaces
  auto repairExactly = [&](const HighsLpProof& proof) {
    if (!needs_exact || has_bound || proof.bound != -kHighsInf ||
        (!ray && nodeLpSolved && nodeLp->bound != -kHighsInf) ||
        !hasCoefficientsOfInput())
      return proof;
    std::vector<double> last = multipliers;
    std::vector<double> last_values = row_values;
    multipliers = unrepaired;
    prove<double>(multipliers, ray);
    const HighsLpProof exact = repair({});
    if (exact.bound != -kHighsInf && !needs_exact) return exact;
    multipliers = std::move(last);
    row_values = std::move(last_values);
    return proof;
  };
  // The point is one for the costs of the model. A ray has none, and an LP of
  // the feasibility pump has others
  if (ray || lpsolver.getLp().col_cost_ != mipsolver.model_->col_cost_)
    return repairExactly(repair({}));
  bool has_point = false;
  const HighsLpProof proof = repair([&]() {
    seekInnerDuals();
    const HighsInnerDuals& point = mipsolver.mipdata_->innerDuals;
    has_point = point.found();
    return has_point ? &point : nullptr;
  });
  const double objective = lpsolver.getInfo().objective_function_value;
  if (!has_point) return repairExactly(proof);
  if (proof.bound >= objective - objectiveTolerance(objective)) return proof;
  // The bound pays for the step. Where that is too much, exchanges alone can
  // still reach the objective, or end without a bound. The proof in doubles is
  // for the bounds of the columns, which the first repair may have replaced
  std::vector<double> stepped = std::move(multipliers);
  std::vector<double> stepped_values = std::move(row_values);
  multipliers = unrepaired;
  prove<double>(multipliers, false);
  const bool stepped_needs_exact = needs_exact;
  needs_exact = false;
  const HighsLpProof exchanged = repair({});
  if (exchanged.bound >= proof.bound) {
    needs_exact = needs_exact || stepped_needs_exact;
    return repairExactly(exchanged);
  }
  multipliers = std::move(stepped);
  row_values = std::move(stepped_values);
  return proof;
}

void HighsLpRelaxation::seekInnerDuals() {
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  // The basis of an LP with cuts does not fit, but that of the first root LP
  const bool has_cuts = lpsolver.getNumRow() != mipsolver.numRow();
  const HighsSolution& solution = lpsolver.getSolution();
  const HighsBasis& basis =
      has_cuts ? mipdata.firstrootbasis : lpsolver.getBasis();
  const std::vector<double>& col_value =
      has_cuts ? mipdata.firstlpsol : solution.col_value;
  if (mipdata.innerDuals.sought || mipdata.hasMultipleWorkers() ||
      lpsolver.getModelStatus() != HighsModelStatus::kOptimal ||
      col_value.size() != static_cast<size_t>(mipsolver.numCol()))
    return;
  mipdata.innerDuals.sought = true;

  // An optimum of the LP of the model with other costs has reduced costs of the
  // right sign for these. If the cost of a column that lacks a bound has moved
  // against that sign, then for the costs of the model its reduced cost is
  // inside by as much. The LP solver can miss a sign by its tolerance, so the
  // move is that much larger. A step as long as that tolerance then makes up
  // for the rounding of the coefficients. A proof takes any sign of a column or
  // row with two bounds. So one that isn't basic stays where it is, which saves
  // most of the iterations. A bound that is tighter by now makes way, so that
  // the basis is optimal but for the moves
  HighsLp lp(*mipsolver.model_);
  lp.integrality_.clear();
  lp.a_matrix_.ensureColwise();
  lp.col_lower_ = mipdata.getDomain().col_lower_;
  lp.col_upper_ = mipdata.getDomain().col_upper_;
  std::vector<double> row_value;
  lp.a_matrix_.product(row_value, col_value);
  const double tolerance = lpsolver.getOptions().dual_feasibility_tolerance;
  const std::vector<double> rest(lp.num_row_);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    const bool has_lower = lp.col_lower_[i] > -kHighsInf;
    const bool has_upper = lp.col_upper_[i] < kHighsInf;
    lp.col_lower_[i] = std::min(lp.col_lower_[i], col_value[i]);
    lp.col_upper_[i] = std::max(lp.col_upper_[i], col_value[i]);
    if (has_lower && has_upper) {
      if (basis.col_status[i] != HighsBasisStatus::kBasic)
        lp.col_lower_[i] = lp.col_upper_[i] = col_value[i];
    } else if (has_lower || has_upper) {
      double error;
      HighsInnerDuals::reducedCost(lp, solution.row_dual, rest, i, error);
      const double move = tolerance + std::max(tolerance, error / tolerance);
      lp.col_cost_[i] += has_lower ? -move : move;
    } else {
      return;
    }
  }
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    if (lp.row_lower_[i] > -kHighsInf && lp.row_upper_[i] < kHighsInf &&
        basis.row_status[i] != HighsBasisStatus::kBasic)
      lp.row_lower_[i] = lp.row_upper_[i] = row_value[i];

  Highs solver;
  solver.setProfiling(mipsolver.profiling_);
  solver.setOptionValue("output_flag", false);
  solver.setOptionValue("presolve", kHighsOffString);
  solver.setOptionValue("solver", kSimplexString);
  // The basis is mostly primal feasible. It isn't where the first root LP after
  // a restart had cuts, nor where an open column is at a bound of a node
  solver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  solver.setOptionValue("primal_feasibility_tolerance",
                        lpsolver.getOptions().primal_feasibility_tolerance);
  solver.setOptionValue("dual_feasibility_tolerance", tolerance);
  solver.setOptionValue(
      "time_limit",
      std::max(mipsolver.options_mip_->time_limit - mipsolver.timer_.read(),
               0.0));
  if (!mipdata.passLp(std::move(lp), solver)) return;
  solver.setBasis(basis, "HighsLpRelaxation::seekInnerDuals");
  const HighsStatus call_status = solver.optimizeLp();
  const HighsInt num_iteration =
      std::max(HighsInt{0}, solver.getInfo().simplex_iteration_count);
  numlpiters += num_iteration;
  HighsWorkClock::add(HighsWorkClock::kSimplexRow,
                      int64_t{num_iteration} * mipsolver.numRow());
  if (call_status != HighsStatus::kError &&
      solver.getModelStatus() == HighsModelStatus::kOptimal &&
      solver.getSolution().dual_valid)
    mipdata.innerDuals.setup(lpsolver.getLp(), solver.getSolution().row_dual);
}

void HighsLpRelaxation::setRowDuals(const std::vector<double>& row_dual,
                                    const std::vector<double>& row_values) {
  const HighsLp& lp = lpsolver.getLp();
  HighsSolution& solution = const_cast<HighsSolution&>(lpsolver.getSolution());
  const double smallest = lpsolver.getOptions().small_matrix_value;
  for (HighsInt row = 0; row != lp.num_row_; ++row) {
    // a proof leaves out a dual on an infinite side, unless a value stands in
    double side = row_dual[row] > 0 ? lp.row_lower_[row] : lp.row_upper_[row];
    if (std::fabs(side) == kHighsInf && !row_values.empty())
      side = row_values[row];
    const double dual = std::fabs(side) == kHighsInf ? 0.0 : row_dual[row];
    const double change = solution.row_dual[row] - dual;
    if (change == 0.0) continue;
    solution.row_dual[row] = dual;
    HighsInt len;
    const HighsInt* inds;
    const double* vals;
    getRow(row, len, inds, vals);
    // the LP solver has dropped the smaller ones
    for (HighsInt j = 0; j != len; ++j)
      if (std::fabs(vals[j]) > smallest)
        solution.col_dual[inds[j]] += change * vals[j];
  }
}

double HighsLpRelaxation::computeObjectiveBound(const double lp_objective) {
  // The node LP kernel has a certified bound. It charges every row and every
  // continuous column alike, and has only doubles. So if that alone keeps the
  // bound from the limit, the proofs here have to decide
  double known = -kHighsInf;
  if (nodeLpSolved) {
    known = std::min(lp_objective, nodeLp->bound);
    if (known > objective_limit || lp_objective <= objective_limit)
      return known;
  }
  const HighsSolution& solution = lpsolver.getSolution();
  if (!solution.dual_valid) return known;
  const double tolerance = objectiveTolerance(lp_objective);
  const double negligible = negligibleCharge(lp_objective);
  if (quickBound(negligible) >= lp_objective - tolerance) {
    // It leaves out the same duals as the full proof
    setRowDuals(solution.row_dual, {});
    return lp_objective;
  }
  const HighsLpProof proof = prove<double>(solution.row_dual, false);
  double bound = proof.lowerBound(negligible);
  std::vector<double> multipliers = solution.row_dual;
  std::vector<double> row_values;
  if (bound < lp_objective - tolerance &&
      (bound == -kHighsInf || proof.rounding > tolerance))
    bound = proveAgain(multipliers, false, row_values,
                       proof.bound != -kHighsInf)
                .lowerBound(negligible);
  const bool reached = bound >= lp_objective - tolerance;
  // A bound that decides nothing stays that of the kernel, with its duals
  if (nodeLpSolved && !reached && !(bound > objective_limit)) return known;
  setRowDuals(multipliers, row_values);
  return reached ? lp_objective : bound;
}

bool HighsLpRelaxation::limitProven() {
  const HighsSolution& solution = lpsolver.getSolution();
  if (!solution.dual_valid) return false;
  const double negligible = negligibleCharge(objective_limit);
  if (quickBound(negligible) > objective_limit) return true;
  const HighsLpProof proof = prove<double>(solution.row_dual, false);
  if (proof.lowerBound(negligible) > objective_limit) return true;
  if (proof.bound != -kHighsInf &&
      proof.lowerBound(negligible) + proof.rounding <= objective_limit)
    return false;
  std::vector<double> multipliers = solution.row_dual;
  std::vector<double> row_values;
  return proveAgain(multipliers, false, row_values, proof.bound != -kHighsInf)
             .lowerBound(negligible) > objective_limit;
}

bool HighsLpRelaxation::infeasibilityProven() {
  // That of the LP can be smaller than that of the MIP
  const double tolerance = lpsolver.getOptions().primal_feasibility_tolerance;
  if (!hasdualray) {
    // Presolve can round the sides of an integral row past each other. Highs
    // finds that before it calls simplex, so there is no ray, and no multiplier
    // could use both sides
    const HighsLp& lp = lpsolver.getLp();
    const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    const HighsDomain& globaldomain = (worker_ && mipdata.parallelLockActive())
                                          ? worker_->getGlobalDomain()
                                          : mipdata.getDomain();
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      if (lp.row_lower_[i] > lp.row_upper_[i] &&
          sidesExclude(lp.row_lower_[i], lp.row_upper_[i],
                       rowRoundingError(i, globaldomain), tolerance))
        return true;
    return false;
  }
  std::vector<double> ray(lpsolver.getNumRow());
  for (HighsInt i = 0; i != row_ep.count; ++i)
    ray[row_ep.index[i]] = row_ep.array[row_ep.index[i]];
  const HighsLpProof proof = prove<double>(ray, true);
  if (provesInfeasible(proof, tolerance)) return true;
  std::vector<double> row_values;
  return provesInfeasible(
      proveAgain(ray, true, row_values, proof.bound != -kHighsInf), tolerance);
}

void HighsLpRelaxation::storeUnprovenRayCols() {
  const HighsLp& lp = lpsolver.getLp();
  has_unproven_ray = true;
  unproven_ray_cols.clear();
  std::vector<double> ray(lp.num_row_);
  for (HighsInt i = 0; i != row_ep.count; ++i)
    ray[row_ep.index[i]] = row_ep.array[row_ep.index[i]];
  for (const HighsInt col : mipsolver.mipdata_->integral_cols) {
    if (lp.col_lower_[col] == lp.col_upper_[col]) continue;
    const HighsInt start = lp.a_matrix_.start_[col];
    const HighsInt end = lp.a_matrix_.start_[col + 1];
    double sum = 0.0;
    double size = 0.0;
    for (HighsInt el = start; el != end; ++el) {
      const double term =
          lp.a_matrix_.value_[el] * ray[lp.a_matrix_.index_[el]];
      sum += term;
      size += std::fabs(term);
    }
    if (std::fabs(sum) > HighsLpProofSum::reducedCostError(end - start, size))
      unproven_ray_cols.push_back(col);
  }
}

std::vector<bool> HighsLpRelaxation::getColsOfProof() const {
  const HighsLp& lp = lpsolver.getLp();
  std::vector<double> multipliers(lp.num_row_);
  if (has_unproven_ray)
    for (HighsInt i = 0; i != row_ep.count; ++i)
      multipliers[row_ep.index[i]] = row_ep.array[row_ep.index[i]];
  else
    multipliers = lpsolver.getSolution().row_dual;
  std::vector<bool> in_proof(lp.num_col_);
  for (HighsInt col = 0; col != lp.num_col_; ++col) {
    if (lp.col_lower_[col] == lp.col_upper_[col]) continue;
    in_proof[col] = !has_unproven_ray && lp.col_cost_[col] != 0;
    for (HighsInt el = lp.a_matrix_.start_[col];
         el != lp.a_matrix_.start_[col + 1]; ++el)
      if (multipliers[lp.a_matrix_.index_[el]] != 0) in_proof[col] = true;
  }
  return in_proof;
}

bool HighsLpRelaxation::objectiveUnproven(double limit) const {
  // The node LP kernel would only give the same certified bound again
  if (nodeLpSolved || !unscaledDualFeasible(status) ||
      objective_bound == objective)
    return false;
  // No other LP solution takes the place of a missing bound
  if (objective_bound == -kHighsInf) return true;
  // An integral solution closes the node, because only better ones are of
  // interest then
  if (fractionalints.empty())
    limit = std::min(
        limit, mipsolver.mipdata_->computeNewUpperLimit(objective, 0.0, 0.0));
  return objective > limit && objective_bound <= limit;
}

HighsLpRelaxation::Status HighsLpRelaxation::improveDuals(HighsDomain* domain) {
  const HighsBasis basis = lpsolver.getBasis();
  const double dual_tolerance =
      lpsolver.getOptions().dual_feasibility_tolerance;
  lpsolver.setOptionValue("dual_feasibility_tolerance", kMinimumKktTolerance);
  resolveLp(domain);
  lpsolver.setOptionValue("dual_feasibility_tolerance", dual_tolerance);
  if (status == Status::kError) {
    // No result, such as at an iteration limit, so return to the first one
    lpsolver.setBasis(basis, "HighsLpRelaxation::improveDuals");
    resolveLp(domain);
  }
  return status;
}

// Presolve scales rows down, and the LP keeps its tolerance for them. An
// integer column can also miss its value by the tolerance, and a row by much
// more. So the solution can violate the model, and be better than any that does
// not
bool HighsLpRelaxation::solutionViolatesModel() const {
  if (!unscaledPrimalFeasible(status) || !fractionalints.empty()) return false;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double upper_bound = mipdata.parallelLockActive() && worker_
                                 ? worker_->upper_bound
                                 : mipdata.upper_bound;
  return objective < upper_bound && !mipdata.workers[0]
                                         .transformNewIntegerFeasibleSolution(
                                             lpsolver.getSolution().col_value)
                                         .first;
}

HighsLpRelaxation::Status HighsLpRelaxation::improvePrimal(
    HighsDomain* domain) {
  const HighsBasis basis = lpsolver.getBasis();
  const std::vector<double> solution = lpsolver.getSolution().col_value;
  const double primal_tolerance =
      lpsolver.getOptions().primal_feasibility_tolerance;
  lpsolver.setOptionValue("primal_feasibility_tolerance", kMinimumKktTolerance);
  integrality_tolerance = mipsolver.mipdata_->epsilon;
  resolveLp(domain);
  integrality_tolerance = kHighsInf;
  lpsolver.setOptionValue("primal_feasibility_tolerance", primal_tolerance);
  // The smaller tolerance can make rows contradict each other that only differ
  // by rounding errors. So without a proof return to the first solution
  if (!scaledOptimal(status) && status != Status::kInfeasible) {
    lpsolver.setBasis(basis, "HighsLpRelaxation::improvePrimal");
    resolveLp(domain);
  }
  // The callers only take an integral solution that is feasible in the unscaled
  // LP, and else the search branches. So the first solution has to become an
  // incumbent here, if it can be repaired
  if (scaledOptimal(status) &&
      (!unscaledPrimalFeasible(status) || !fractionalints.empty())) {
    if (!mipsolver.mipdata_->parallelLockActive() || !worker_)
      mipsolver.mipdata_->addRepairedIncumbent(solution);
    else
      worker_->solutions_to_repair_.push_back(solution);
  }
  return status;
}

void HighsLpRelaxation::recoverBasis() {
  if (basischeckpoint) {
    lpsolver.setBasis(*basischeckpoint, "HighsLpRelaxation::recoverBasis");
    currentbasisstored = true;
  }
}

void HighsLpRelaxation::setObjectiveLimit(double objlim) {
  double offset;
  if (mipsolver.mipdata_->objectiveFunction.isIntegral())
    offset = 0.5 / mipsolver.mipdata_->objectiveFunction.integralScale();
  else
    offset = std::max(1000.0 * mipsolver.mipdata_->feastol,
                      std::abs(objlim) * kHighsTiny);

  objective_limit = objlim;
  lpsolver.setOptionValue("objective_bound", objlim + offset);
}

// Sets up ipm to solve the LP of lpsolver with IPM and crossover, as after
// simplex has reached an iteration limit, and for the hand-off of the
// first root LP (see mip_root_lp_handoff). Returns whether it uses HiPO
bool HighsLpRelaxation::setupIpm(Highs& ipm, const bool root_handoff,
                                 const HighsInt simplex_iteration_count) {
  ipm.setProfiling(mipsolver.profiling_);
  ipm.setOptionValue("output_flag", false);
  ipm.setOptionValue("lp_folding", false);
  // check if only root presolve is allowed
  const bool use_presolve = !mipsolver.options_mip_->mip_root_presolve_only;
  const std::string presolve =
      use_presolve ? kHighsChooseString : kHighsOffString;
  ipm.setOptionValue("presolve", presolve);
  // Determine the solver
  const std::string mip_ipm_solver = mipsolver.options_mip_->mip_ipm_solver;
  // Currently use HiPO by default and take action on failure
  // here. Later pass mip_ipm_solver and take action on failure in
  // solveLp
  bool use_hipo =
      /*
#ifdef HIPO
      // Later use HiPO by default
      mip_ipm_solver == kHighsChooseString ||
#endif
      */
      mip_ipm_solver == kHipoString ||
      // The hand-off of the first root LP uses HiPO by default, when it is
      // in the build: on the energy MIPs that reach the budget it beat IPX
      // on 9 of 10. Asked for HiPO without it, ipm would keep its default
      // solver and could repeat with simplex the LP simplex has given up
      (root_handoff && mip_ipm_solver == kHighsChooseString &&
       HighsExternalApi::isAvailable<HighsExtras::hipo>());
  // Later still, pass mip_ipm_solver and take action on failure in
  // solveLp
  const std::string ipm_solver = use_hipo ? kHipoString : kIpxString;
  ipm.setOptionValue("solver", ipm_solver);
  ipm.setOptionValue("ipm_iteration_limit", kMipIpmIterationLimit);
  const bool accepted = mipsolver.mipdata_->passLp(lpsolver.getLp(), ipm);
  assert(accepted);
  (void)accepted;
  // todo @ Julian : If you remove this you can see the looping on
  // istanbul-no-cutoff
  if (!root_handoff)
    ipm.setOptionValue("simplex_iteration_limit", simplex_iteration_count);
  // IPM, crossover and the simplex clean-up after it can each be long, so
  // they get the time the MIP has left
  ipm.setOptionValue(
      "time_limit",
      std::max(ipm.getRunTime() + mipsolver.options_mip_->time_limit -
                   mipsolver.timer_.read(),
               0.0));
  return use_hipo;
}

// Solves the LP set up by setupIpm. A stop requested through stop_ipm
// interrupts IPM and skips the IPX fallback
void HighsLpRelaxation::optimizeIpm(Highs& ipm, const bool use_hipo,
                                    const std::atomic<bool>* stop_ipm) {
  const bool ipm_logging = false;
  if (ipm_logging) {
    std::string presolve;
    ipm.getOptionValue("presolve", presolve);
    printf(
        "HighsLpRelaxation::run After lpsolver reached iteration limit, "
        "solving with IPM, using presolve = %s\n",
        presolve.c_str());
    bool output_flag;
    ipm.getOptionValue("output_flag", output_flag);
    assert(output_flag == false);
    (void)output_flag;
    ipm.setOptionValue("output_flag", !mipsolver.submip);
  }
  mipsolver.profiling_->solveCall("LP3", mipsolver.submip);
  ipm.optimizeLp();
  if (ipm_logging) ipm.setOptionValue("output_flag", false);
  if (use_hipo && !ipm.getBasis().valid && !(stop_ipm && *stop_ipm)) {
    // HiPO has failed to get a solution, so try IPX
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "HighsLpRelaxation::run HiPO has failed to get a valid "
                "basis: status = %s Try IPX\n",
                ipm.modelStatusToString(ipm.getModelStatus()).c_str());
    ipm.setOptionValue("solver", kIpxString);
    mipsolver.profiling_->solveCall("LP4", mipsolver.submip);
    ipm.optimizeLp();
  }
}

void HighsLpRelaxation::passTimeLeft() {
  lpsolver.setOptionValue(
      "time_limit",
      std::max(lpsolver.getRunTime() + mipsolver.options_mip_->time_limit -
                   mipsolver.timer_.read(),
               0.0));
}

HighsLpRelaxation::Status HighsLpRelaxation::run(bool resolve_on_error) {
  assert(pendingSolve == PendingSolve::kNone);
  has_unproven_ray = false;
  const HighsInfo& info = lpsolver.getInfo();
  passTimeLeft();
  // lpsolver.setOptionValue("output_flag", true);
  const bool valid_basis = lpsolver.getBasis().valid;

  if (mipsolver.profiling_->mip_ && !mipsolver.submip &&
      !this->solved_first_lp) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - start first LP solve (with%s basis)\n",
                 mipsolver.timer_.read(), valid_basis ? "" : "out");
  }
  // Determine the solver: simplex if there is a basis, otherwise
  // mip_lp_solver, or solver selection if that is "choose"
  std::string solver;
  lpsolver.getOptionValue("solver", solver);
  // Options that selection changes, which other solves of lpsolver, such as
  // after removing cuts, must see unchanged
  const HighsInt ipm_iteration_limit =
      lpsolver.getOptions().ipm_iteration_limit;
  const HighsInt solver_select_strategy =
      lpsolver.getOptions().solver_select_strategy;
  const bool solver_select_require_basis =
      lpsolver.getOptions().solver_select_require_basis;
  std::string use_solver;
  if (valid_basis) {
    use_solver = kSimplexString;
  } else if (useIpm(solver)) {
    // The last resort at a node with every integer column fixed
    use_solver = solver;
  } else {
    const std::string mip_lp_solver = mipsolver.options_mip_->mip_lp_solver;
    if (useIpm(mip_lp_solver)) {
      bool use_hipo = mip_lp_solver == kHipoString;
      use_solver = use_hipo ? kHipoString : kIpxString;
    } else if (mip_lp_solver == kHighsChooseString && !retrying_after_error &&
               useSolverSelection(
                   mipsolver.options_mip_->solver_select_strategy) &&
               lpsolver.getOptions().simplex_strategy !=
                   kSimplexStrategyPrimal) {
      // Defer the choice of simplex, IPX or HiPO to solveLp, so that it
      // is made using the LP after any presolve by lpsolver. The MIP
      // solver requires a basis. Primal simplex is only set when the
      // MIP solver must have it
      use_solver = kHighsChooseString;
      lpsolver.setOptionValue("solver_select_strategy",
                              mipsolver.options_mip_->solver_select_strategy);
      lpsolver.setOptionValue("solver_select_require_basis", true);
      // LPs with a simplex iteration limit, such as those in heuristics,
      // have a budget that selected IPM must also respect
      lpsolver.setOptionValue(
          "ipm_iteration_limit",
          lpsolver.getOptions().simplex_iteration_limit < kHighsIInf
              ? kMipIpmIterationLimit
              : kHighsIInf);
    } else {
      use_solver = kSimplexString;
    }
  }
  // The first root LP of the MIP, without a basis and without an iteration
  // limit of its own, gets a simplex budget of mip_root_lp_handoff_work
  // synthetic ticks. If simplex reaches it, the iteration limit case below
  // solves the LP with IPM and crossover. The budget is a count, so the
  // choice is deterministic
  const HighsInt simplex_iteration_limit =
      lpsolver.getOptions().simplex_iteration_limit;
  const bool first_root_lp = !solved_first_lp && !mipsolver.submip &&
                             mipsolver.mipdata_->numRestarts == 0;
  const bool root_handoff =
      use_solver == kSimplexString && !valid_basis && first_root_lp &&
      !retrying_after_error && resolve_on_error &&
      mipsolver.options_mip_->mip_root_lp_handoff &&
      mipsolver.options_mip_->mip_lp_solver == kHighsChooseString &&
      simplex_iteration_limit == kHighsIInf &&
      lpsolver.getOptions().simplex_strategy != kSimplexStrategyPrimal;
  const double handoff_work = mipsolver.options_mip_->mip_root_lp_handoff_work;
  // With more than one thread, IPM starts at once on a copy of the LP and
  // runs beside simplex. The budget still decides which answer is used, so
  // the result is that of the serial hand-off. A small LP finishes inside
  // the budget, and starting and stopping IPM beside it costs more than the
  // LP, so it is started only for LPs of kHandoffConcurrentNz nonzeros or
  // more. This changes only when IPM runs, not which answer is used
  const HighsInt kHandoffConcurrentNz = 10000;
  std::unique_ptr<Highs> handoff_ipm;
  std::atomic<bool> stop_ipm{false};
  highs::parallel::TaskGroup handoff_group;
  if (root_handoff) {
    lpsolver.setOptionValue("simplex_work_limit", handoff_work);
    if (highs::parallel::num_threads() > 1 &&
        lpsolver.getLp().a_matrix_.numNz() >= kHandoffConcurrentNz) {
      handoff_ipm.reset(new Highs);
      const bool use_hipo = setupIpm(*handoff_ipm, true, 0);
      handoff_ipm->setCallback(
          [](int, const std::string&, const HighsCallbackOutput*,
             HighsCallbackInput* data_in, void* data) {
            if (*static_cast<std::atomic<bool>*>(data))
              data_in->user_interrupt = true;
          },
          &stop_ipm);
      handoff_ipm->startCallback(kCallbackIpmInterrupt);
      Highs* ipm = handoff_ipm.get();
      handoff_group.spawn([this, ipm, use_hipo, &stop_ipm]() {
        optimizeIpm(*ipm, use_hipo, &stop_ipm);
      });
    }
  }
  HighsStatus callstatus;
  nodeLpSolved = false;
  // Now allowing the use of IPM at the root node
  lpsolver.setOptionValue("solver", use_solver);
  const bool use_choose = use_solver == kHighsChooseString;
  // Selection falls back to simplex itself if IPM fails, in solveLp
  bool use_ipm = useIpm(use_solver);
  bool use_simplex = !use_ipm;
  if (use_ipm) {
    assert(!valid_basis);
    const bool ipm_logging = false;
    if (ipm_logging) {
      std::string presolve;
      lpsolver.getOptionValue("presolve", presolve);
      printf(
          "HighsLpRelaxation::run Solving the root node with IPM, using "
          "presolve = %s\n",
          presolve.c_str());
      bool output_flag;
      lpsolver.getOptionValue("output_flag", output_flag);
      assert(output_flag == false);
      (void)output_flag;
      lpsolver.setOptionValue("output_flag", !mipsolver.submip);
    }
    const bool dump_ipm_lp = false;
    if (dump_ipm_lp && !mipsolver.submip) {
      const std::string file_name = mipsolver.model_->model_name_ + "_root.mps";
      printf("HighsMipSolverData::run Calling lpsolver.writeModel(%s)\n",
             file_name.c_str());
      lpsolver.writeModel(file_name);
      fflush(stdout);
      exit(1);
    }
    mipsolver.profiling_->solveCall("LP1", mipsolver.submip);
    callstatus = lpsolver.optimizeLp();
    if (ipm_logging) lpsolver.setOptionValue("output_flag", false);
    if (callstatus == HighsStatus::kError) {
      highsLogDev(
          mipsolver.options_mip_->log_options, HighsLogType::kInfo,
          "HighsLpRelaxation::run Solver \"%s\" has failed: status = %s, so "
          "use simplex\n",
          use_solver.c_str(),
          lpsolver.modelStatusToString(lpsolver.getModelStatus()).c_str());
      lpsolver.setOptionValue("solver", kSimplexString);
      use_simplex = true;
    }
  }
  if (use_simplex) {
    const bool profiling_submip = mipsolver.profiling_->isSubMip();
    mipsolver.profiling_->setSubMip(mipsolver.submip);
    if (mipsolver.profiling_->running(kSubSolverSubMip))
      printf(
          "HighsLpRelaxation::run Sub-MIP sub-solver clock running on thread "
          "%2d and this is %sMIP\n",
          int(mipsolver.profiling_->myThread()),
          mipsolver.submip ? "sub-" : "");
    mipsolver.profiling_->setSubMip(profiling_submip);
    mipsolver.profiling_->solveCall("LP2", mipsolver.submip);
    const HighsLp& lp = lpsolver.getLp();
    HighsWorkClock::add(
        HighsWorkClock::kLpEntry,
        int64_t{lp.num_col_} + lp.num_row_ + lp.a_matrix_.numNz());
    if (solveNodeLp())
      callstatus = HighsStatus::kOk;
    else {
      // Other threads would go on waiting for a start from the kernel
      if (trialsAhead) trialsAhead->poolsChange();
      NODE_LP_STAT(NodeLpStats::Timer timer);
      callstatus = lpsolver.optimizeLp();
      HighsWorkClock::add(
          HighsWorkClock::kSimplexRow,
          int64_t{std::max(HighsInt{0}, info.simplex_iteration_count)} *
              lp.num_row_);
      NODE_LP_STAT(gNodeLpStats.highs++);
      NODE_LP_STAT(gNodeLpStats.highs_iterations +=
                   std::max(HighsInt{0}, info.simplex_iteration_count));
      NODE_LP_STAT(gNodeLpStats.highs_ticks += timer.read());
    }
  }
  if (root_handoff) {
    // No later solve of this LP, at a node or after a restart, may inherit
    // the budget
    lpsolver.setOptionValue("simplex_work_limit", kHighsInf);
    // Simplex finished inside its budget or failed: the concurrent IPM is
    // not used
    if (handoff_ipm &&
        (callstatus == HighsStatus::kError ||
         lpsolver.getModelStatus() != HighsModelStatus::kIterationLimit)) {
      stop_ipm = true;
      handoff_group.taskWait();
      handoff_ipm.reset();
    }
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "Root LP hand-off: %d rows, %d columns, %d nonzeros, "
                "work limit %.4g, work %.4g, %d iterations, status %s, "
                "%.2fs\n",
                int(lpsolver.getLp().num_row_), int(lpsolver.getLp().num_col_),
                int(lpsolver.getLp().a_matrix_.value_.size()), handoff_work,
                lpsolver.getSimplexWork(), int(info.simplex_iteration_count),
                lpsolver.modelStatusToString(lpsolver.getModelStatus()).c_str(),
                mipsolver.timer_.read());
  }
  if (use_choose)
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "HighsLpRelaxation::run Solver selection: %d IPM and %d "
                "simplex iterations\n",
                int(info.ipm_iteration_count),
                int(info.simplex_iteration_count));
  // Revert the value of lpsolver.options_.solver
  lpsolver.setOptionValue("solver", solver);
  if (use_choose) {
    lpsolver.setOptionValue("solver_select_strategy", solver_select_strategy);
    lpsolver.setOptionValue("solver_select_require_basis",
                            solver_select_require_basis);
    lpsolver.setOptionValue("ipm_iteration_limit", ipm_iteration_limit);
  }
  if (mipsolver.profiling_->mip_ && !mipsolver.submip &&
      !this->solved_first_lp) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - finish first LP solve\n",
                 mipsolver.timer_.read());
  }
  this->solved_first_lp = true;
  HighsInt itercount = -1;
  if (use_simplex) {
    itercount = std::max(HighsInt{0}, info.simplex_iteration_count);
    // Iteration limits are multiples of the root LP's count, so must not
    // be left at zero if selection chose IPM
    if (use_choose)
      itercount += std::max(HighsInt{0}, info.ipm_iteration_count) +
                   std::max(HighsInt{0}, info.crossover_iteration_count);
    // After a hand-off, the root LP's count is that of the whole solve:
    // the budget, IPM and crossover, as if one solver had done it
    itercount += handoff_iters;
    handoff_iters = 0;
    numlpiters += itercount;
    HighsRoundEnd::publishWorkClock();
  }

  if (callstatus == HighsStatus::kError) {
    lpsolver.clearSolver();
#if 0
    // first try to use the primal simplex solver starting from the last basis
    if (lpsolver.getOptions().simplex_strategy == kSimplexStrategyDual) {
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
      recoverBasis();
      auto retval = run(resolve_on_error);
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyDual);

      return retval;
    }
#endif

    if (resolve_on_error) {
      // still an error: now try to solve with presolve from scratch
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyDual);
      lpsolver.setOptionValue("presolve", kHighsOnString);
      retrying_after_error = true;
      auto retval = run(false);
      retrying_after_error = false;
      lpsolver.setOptionValue("presolve", kHighsOffString);

      return retval;
    }

    recoverBasis();

    return Status::kError;
  }

  HighsModelStatus model_status = lpsolver.getModelStatus();
  // While there is one worker, a proof adds cliques to the table that all
  // threads read
  if (trialsAhead && model_status != HighsModelStatus::kOptimal)
    trialsAhead->poolsChange();
  switch (model_status) {
    case HighsModelStatus::kObjectiveBound:
      if (!nodeLpSolved && !limitProven()) {
        // Only errors have reached the limit. So solve the LP to the end, and
        // the bound that its duals prove decides
        const double limit = lpsolver.getOptions().objective_bound;
        lpsolver.setOptionValue("objective_bound", kHighsInf);
        const Status status_without_limit = run(resolve_on_error);
        lpsolver.setOptionValue("objective_bound", limit);
        return status_without_limit;
      }
      ++numSolved;
      if (itercount >= 0)
        avgSolveIters +=
            (itercount - avgSolveIters) / static_cast<double>(numSolved);

      storeDualUBProof();
      return Status::kInfeasible;
    case HighsModelStatus::kInfeasible: {
      storeDualInfProof();
      if (nodeLpSolved || infeasibilityProven()) {
        ++numSolved;
        if (itercount >= 0)
          avgSolveIters +=
              (itercount - avgSolveIters) / static_cast<double>(numSolved);
        return Status::kInfeasible;
      }
      hasdualproof = false;
      // Presolve of the LP leaves no ray. Simplex finds one if it goes on
      // without presolve from the basis where it stopped. Without a proof
      // after that, rounding errors can be the reason for the result of
      // presolve, or for the one of simplex. So solve the LP from scratch then
      if (resolve_on_error ||
          lpsolver.getOptions().presolve != kHighsOffString) {
        const std::string presolve = lpsolver.getOptions().presolve;
        lpsolver.setOptionValue("presolve", kHighsOffString);
        const bool was_retrying = retrying_after_error;
        retrying_after_error = true;
        Status status_with_ray = Status::kError;
        if (!hasdualray && lpsolver.setBasisOfInfeasiblePresolvedLp())
          status_with_ray = run(false);
        if (status_with_ray == Status::kError) {
          lpsolver.clearSolver();
          status_with_ray = run(false);
        }
        retrying_after_error = was_retrying;
        lpsolver.setOptionValue("presolve", presolve);
        return status_with_ray;
      }
      // Without a proof the LP says nothing
      if (hasdualray) storeUnprovenRayCols();
      recoverBasis();
      return Status::kError;
    }
    case HighsModelStatus::kUnbounded:
      // Presolve of the LP can drop an equation as dependent although a small
      // entry of it fixes a column. Then only the presolved LP is unbounded,
      // and without a basis there is no ray to check. So solve the LP from
      // scratch without presolve
      if (info.basis_validity == kBasisValidityInvalid &&
          lpsolver.getOptions().presolve != kHighsOffString) {
        const std::string presolve = lpsolver.getOptions().presolve;
        const bool was_retrying = retrying_after_error;
        lpsolver.setOptionValue("presolve", kHighsOffString);
        retrying_after_error = true;
        lpsolver.clearSolver();
        const Status status_without_presolve = run(false);
        retrying_after_error = was_retrying;
        lpsolver.setOptionValue("presolve", presolve);
        // An error, such as at a limit, says nothing: the first result stands
        if (status_without_presolve != Status::kError)
          return status_without_presolve;
      }
      // If unboundedness is detected in the presolved LP, then
      // postsolve cannot be run, so there is no basis. Returning
      // Status::kError as a result yielded #1962, where the root node
      // is unbounded.
      if (info.basis_validity == kBasisValidityInvalid)
        highsLogUser(mipsolver.options_mip_->log_options,
                     HighsLogType::kWarning,
                     "HighsLpRelaxation::run LP is unbounded with no basis, "
                     "but not returning Status::kError\n");
      if (info.primal_solution_status == kSolutionStatusFeasible) {
        if (!mipsolver.mipdata_->parallelLockActive() || !worker_) {
          mipsolver.mipdata_->trySolution(lpsolver.getSolution().col_value,
                                          kSolutionSourceUnbounded);
        } else {
          worker_->trySolution(lpsolver.getSolution().col_value,
                               kSolutionSourceUnbounded);
        }
      }

      return Status::kUnbounded;
    case HighsModelStatus::kUnknown:
      if (info.basis_validity == kBasisValidityInvalid ||
          !std::isfinite(info.objective_function_value))
        return Status::kError;
      // fall through
    case HighsModelStatus::kOptimal:
      assert(info.max_primal_infeasibility >= 0);
      assert(info.max_dual_infeasibility >= 0);
      ++numSolved;
      if (itercount >= 0)
        avgSolveIters +=
            (itercount - avgSolveIters) / static_cast<double>(numSolved);
      if (info.max_primal_infeasibility <= mipsolver.mipdata_->feastol &&
          info.max_dual_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kOptimal;

      if (info.max_primal_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kUnscaledPrimalFeasible;

      if (info.max_dual_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kUnscaledDualFeasible;

      if (model_status == HighsModelStatus::kOptimal)
        return Status::kUnscaledInfeasible;

      return Status::kError;
    case HighsModelStatus::kIterationLimit: {
      if (!mipsolver.submip && resolve_on_error) {
        Highs local_ipm;
        if (!handoff_ipm)
          optimizeIpm(local_ipm, setupIpm(local_ipm, root_handoff,
                                          info.simplex_iteration_count));
        // A concurrent hand-off has solved the same LP with the same
        // options, so the result does not depend on the thread count
        if (handoff_ipm) handoff_group.taskWait();
        Highs& ipm = handoff_ipm ? *handoff_ipm : local_ipm;
        if (root_handoff)
          highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                      "Root LP hand-off: IPM %s, %d IPM and %d crossover "
                      "iterations, basis %s, %.2fs\n",
                      ipm.modelStatusToString(ipm.getModelStatus()).c_str(),
                      int(ipm.getInfo().ipm_iteration_count),
                      int(ipm.getInfo().crossover_iteration_count),
                      ipm.getBasis().valid ? "valid" : "invalid",
                      mipsolver.timer_.read());
        if (root_handoff) {
          numlpiters -= itercount;
          handoff_iters =
              itercount +
              std::max(HighsInt{0}, ipm.getInfo().ipm_iteration_count) +
              std::max(HighsInt{0}, ipm.getInfo().crossover_iteration_count);
        }
        lpsolver.setBasis(ipm.getBasis(), "HighsLpRelaxation::run IPM basis");
        handoff_ipm.reset();
        return run(false);
      }

      // printf("error: lpsolver reached iteration limit\n");
      return Status::kError;
    }
    case HighsModelStatus::kTimeLimit:
      return Status::kError;
    default:
      // printf("error: lpsolver stopped with unexpected status %"
      // HIGHSINT_FORMAT "\n",
      //        (HighsInt)model_status);
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kWarning,
                   "LP solved to unexpected status: %s\n",
                   lpsolver.modelStatusToString(model_status).c_str());
      return Status::kError;
  }
}

HighsLpRelaxation::Status HighsLpRelaxation::resolveLp(HighsDomain* domain) {
  fractionalints.clear();

  bool solveagain;
  do {
    solveagain = false;
    if (domain) flushDomain(*domain);
    status = run();

    switch (status) {
      case Status::kUnscaledInfeasible:
      case Status::kUnscaledDualFeasible:
      case Status::kUnscaledPrimalFeasible:
      case Status::kOptimal: {
        HighsHashTable<HighsInt, std::pair<double, int>> fracints(
            maxNumFractional);
        std::unique_ptr<HighsHashTable<HighsInt, std::pair<double, int>>>
            roundints;
        const bool symBranchingCol =
            adjustSymBranchingCol &&
            mipsolver.mipdata_->symmetries.columnToOrbitope.size() != 0;
        const HighsSolution& sol = lpsolver.getSolution();

        HighsCDouble objsum = 0;
        bool roundable = true;
        const double max_fractionality =
            std::min(mipsolver.mipdata_->feastol, integrality_tolerance);
        const HighsDomain& globaldom =
            (worker_ && mipsolver.mipdata_->parallelLockActive())
                ? worker_->getGlobalDomain()
                : mipsolver.mipdata_->getDomain();

        for (HighsInt i : mipsolver.mipdata_->integral_cols) {
          // for the fractionality we assume that LP bounds are not violated
          // bounds that are violated by the unscaled LP are indicated by the
          // return status already
          double val = std::max(
              std::min(sol.col_value[i], lpsolver.getLp().col_upper_[i]),
              lpsolver.getLp().col_lower_[i]);

          if (fractionality(val) > max_fractionality) {
            HighsInt col = i;
            roundable = roundable && (mipsolver.mipdata_->uplocks[col] == 0 ||
                                      mipsolver.mipdata_->downlocks[col] == 0);

            const HighsCliqueTable::Substitution* subst =
                mipsolver.mipdata_->cliquetable.getSubstitution(col);
            while (subst != nullptr) {
              if (lpsolver.getLp().col_lower_[subst->replace.col] ==
                  lpsolver.getLp().col_upper_[subst->replace.col]) {
                if (domain) {
                  domain->fixCol(
                      col, subst->replace.weight(lpsolver.getLp().col_lower_));
                  if (domain->infeasible()) {
                    objective = kHighsInf;
                    status = Status::kInfeasible;
                    return status;
                  }
                } else
                  break;
              }

              // Spot cases where a global domain change during the search has
              // led to a clique and the local domain has branched into a state
              // where the clique subst. would be invalid for the local domain.
              // TODO: Turn into assert when search becomes parallel
              if (domain) {
                double replace_val = subst->replace.val == 0 ? 1.0 - val : val;
                double replace_lb = domain->col_lower_[subst->replace.col];
                double replace_ub = domain->col_upper_[subst->replace.col];
                double feastol = mipsolver.mipdata_->feastol;
                if ((replace_val < replace_lb - feastol) ||
                    (replace_val > replace_ub + feastol)) {
                  break;
                }
              }

              col = subst->replace.col;
              if (subst->replace.val == 0) val = 1.0 - val;

              subst = mipsolver.mipdata_->cliquetable.getSubstitution(col);
            }

            if (symBranchingCol) {
              const HighsInt roundCol = col;
              col = mipsolver.mipdata_->symmetries.getBranchingColumn(
                  getLp().col_lower_, getLp().col_upper_, col);
              if (roundable && (roundints || col != roundCol)) {
                if (!roundints) {
                  // Initialise the data structure with previous
                  // entries that require no symmetry
                  roundints.reset(
                      new HighsHashTable<HighsInt, std::pair<double, int>>(
                          maxNumFractional));
                  for (const auto& entry : fracints) {
                    roundints->insert(entry.key(), entry.value());
                  }
                }
                auto& pair = (*roundints)[roundCol];
                pair.first += val;
                pair.second += 1;
              }
            }

            auto& pair = fracints[col];
            pair.first += val;
            pair.second += 1;
          } else {
            if (lpsolver.getBasis().col_status[i] == HighsBasisStatus::kBasic)
              continue;

            const double glb = globaldom.col_lower_[i];
            const double gub = globaldom.col_upper_[i];

            if (std::min(gub - sol.col_value[i], sol.col_value[i] - glb) <=
                mipsolver.mipdata_->feastol)
              continue;

            const auto& matrix = lpsolver.getLp().a_matrix_;
            const HighsInt colStart =
                matrix.start_[i] + (mipsolver.model_->a_matrix_.start_[i + 1] -
                                    mipsolver.model_->a_matrix_.start_[i]);
            const HighsInt colEnd = matrix.start_[i + 1];

            // skip further checks if the column has no entry in any cut
            if (colStart == colEnd) continue;

            for (HighsInt j = colStart; j < colEnd; ++j) {
              HighsInt row = matrix.index_[j];
              assert(row >= mipsolver.numRow());

              // age is already zero, so irrelevant whether we reset it
              if (lprows[row].age == 0) continue;

              // check that row has no slack in the current solution
              if (sol.row_value[row] <
                  getLp().row_upper_[row] - mipsolver.mipdata_->feastol)
                continue;

              lprows[row].age = 0;
            }
          }
        }

        maxNumFractional =
            std::max((HighsInt)fracints.size(), maxNumFractional);

        if (domain && !domain->getChangedCols().empty()) {
          // printf("resolving due to fixings of substituted columns\n");
          solveagain = true;
          continue;
        }

        for (const auto& it : fracints) {
          fractionalints.emplace_back(
              it.key(), it.value().first / (double)it.value().second);
        }

        if (roundable && !fractionalints.empty()) {
          std::vector<double> roundsol = sol.col_value;

          auto roundColumn = [&](HighsInt col, double val) {
            // round based on locks and sign of objective coefficient
            if (mipsolver.mipdata_->uplocks[col] == 0 &&
                (mipsolver.colCost(col) < 0 ||
                 mipsolver.mipdata_->downlocks[col] != 0)) {
              // round up
              roundsol[col] =
                  std::min(std::ceil(val - mipsolver.mipdata_->feastol),
                           lpsolver.getLp().col_upper_[col] == kHighsInf
                               ? kHighsInf
                               : std::floor(lpsolver.getLp().col_upper_[col] +
                                            mipsolver.mipdata_->feastol));
            } else {
              // round down
              roundsol[col] =
                  std::max(std::floor(val + mipsolver.mipdata_->feastol),
                           lpsolver.getLp().col_lower_[col] == -kHighsInf
                               ? -kHighsInf
                               : std::ceil(lpsolver.getLp().col_lower_[col] -
                                           mipsolver.mipdata_->feastol));
            }
          };

          if (roundints) {
            for (const auto& entry : *roundints) {
              roundColumn(entry.key(),
                          entry.value().first /
                              static_cast<double>(entry.value().second));
            }
          } else {
            for (const auto& fracint : fractionalints) {
              roundColumn(fracint.first, fracint.second);
            }
          }

          const auto& cliquesubst =
              mipsolver.mipdata_->cliquetable.getSubstitutions();
          for (HighsInt k = cliquesubst.size() - 1; k >= 0; --k) {
            if (cliquesubst[k].replace.val == 0)
              roundsol[cliquesubst[k].substcol] =
                  1 - roundsol[cliquesubst[k].replace.col];
            else
              roundsol[cliquesubst[k].substcol] =
                  roundsol[cliquesubst[k].replace.col];
          }

          for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
            objsum += HighsCDouble::product(roundsol[i], mipsolver.colCost(i));

          roundNodeLpPoint(roundsol, static_cast<double>(objsum));
          if (!mipsolver.mipdata_->parallelLockActive() || !worker_) {
            mipsolver.mipdata_->addIncumbent(
                roundsol, static_cast<double>(objsum), kSolutionSourceSolveLp);
          } else {
            worker_->addIncumbent(roundsol, static_cast<double>(objsum),
                                  kSolutionSourceSolveLp);
          }
          objsum = 0;
        }

        for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
          objsum +=
              HighsCDouble::product(sol.col_value[i], mipsolver.colCost(i));

        if (fractionalints.empty() && unscaledPrimalFeasible(status))
          roundNodeLpPoint(const_cast<std::vector<double>&>(sol.col_value),
                           static_cast<double>(objsum));

        if (fractionalints.empty() && !unscaledPrimalFeasible(status)) {
          std::vector<double> fixSol = sol.col_value;
          for (HighsInt i = 0; i < mipsolver.numCol(); ++i) {
            if (fixSol[i] < lpsolver.getLp().col_lower_[i])
              fixSol[i] = lpsolver.getLp().col_lower_[i];
            else if (fixSol[i] > lpsolver.getLp().col_upper_[i])
              fixSol[i] = lpsolver.getLp().col_upper_[i];
            else if (mipsolver.isColIntegral(i))
              fixSol[i] = std::round(fixSol[i]);
          }

          if (mipsolver.mipdata_->checkSolution(fixSol)) {
            const_cast<std::vector<double>&>(sol.col_value) = std::move(fixSol);
            if (unscaledDualFeasible(status))
              status = Status::kOptimal;
            else
              status = Status::kUnscaledPrimalFeasible;
          }
        }

        objective = static_cast<double>(objsum);
        objective_bound = unscaledDualFeasible(status)
                              ? computeObjectiveBound(objective)
                              : -kHighsInf;
        break;
      }
      case Status::kInfeasible:
        objective = kHighsInf;
        objective_bound = kHighsInf;
        break;
      default:
        break;
    }
  } while (solveagain);

  return status;
}
