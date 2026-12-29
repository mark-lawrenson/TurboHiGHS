/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_BOX_H_
#define HIGHS_BOX_H_

#include <atomic>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "mip/HighsWorkClock.h"
#include "parallel/HighsCacheAlign.h"
#include "util/HighsUtils.h"

// What the boxes are taken from: the presolved model, which may carry cuts as
// further rows, with a basis of its relaxation. Nothing changes it once it is
// made, so threads can share it.
struct HighsBoxModel {
  HighsLp lp;  // integrality included
  HighsBasis basis;
  std::vector<HighsInt> ARstart, ARindex;
  std::vector<double> ARvalue;
  // The columns with a cost, which are the entries of the objective row
  std::vector<HighsInt> costIndex;
  std::vector<double> costValue;
  double feastol;

  HighsBoxModel(HighsLp lp_, HighsBasis basis_, double feastol)
      : lp(std::move(lp_)), basis(std::move(basis_)), feastol(feastol) {
    addRowwise();
  }
  // For a model that is filled by HighsBox::extract, again and again
  explicit HighsBoxModel(double feastol) : feastol(feastol) {}

  void addRowwise() {
    highsSparseTranspose(lp.num_row_, lp.num_col_, lp.a_matrix_.start_,
                         lp.a_matrix_.index_, lp.a_matrix_.value_, ARstart,
                         ARindex, ARvalue);
    costIndex.clear();
    costValue.clear();
    for (HighsInt c = 0; c != lp.num_col_; ++c) {
      if (lp.col_cost_[c] == 0.0) continue;
      costIndex.push_back(c);
      costValue.push_back(lp.col_cost_[c]);
    }
  }
};

// A box around a point: some integer columns are fixed at its values, rows
// are propagated, and what stays free becomes a model of its own that holds
// only the free columns and the rows that can still bind.
//
// It reads nothing but the rows and columns of the presolved model, which stay
// as they are until a restart, so it can be used beside a search that changes
// the cut and conflict pools, the cliques and the domains.
class HighsBox {
 public:
  explicit HighsBox(const HighsBoxModel& model)
      : data_(model), model_(model.lp), feastol_(model.feastol) {}

  // Starts over with the model as it is now and these bounds, whatever was left
  // unfinished. Points of interest cost at most objLimit. Returns false if the
  // bounds leave no such point.
  bool reset(const std::vector<double>& lower, const std::vector<double>& upper,
             double objLimit) {
    numRow_ = model_.num_row_;
    rowmap_.assign(numRow_ + 1, -1);
    queue_.clear();
    touched_.clear();
    baseLower_ = lower;
    baseUpper_ = upper;
    lower_ = lower;
    upper_ = upper;
    base_.assign(numRow_ + 1, Activity());
    for (HighsInt c = 0; c != model_.num_col_; ++c) {
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p)
        base_[model_.a_matrix_.index_[p]].add(model_.a_matrix_.value_[p],
                                              lower_[c], upper_[c]);
      if (model_.col_cost_[c] != 0.0)
        base_[numRow_].add(model_.col_cost_[c], lower_[c], upper_[c]);
    }
    HighsWorkClock::add(HighsWorkClock::kBoxEntry,
                        model_.a_matrix_.numNz() + model_.num_col_);
    if (numRow_ >= rowCapacity_) {
      row_ = highs::cache_aligned::make_unique_array<Row>(numRow_ + 1);
      rowCapacity_ = numRow_ + 1;
    }
    for (HighsInt r = 0; r != numRow_; ++r)
      new (&row_[r])
          Row(base_[r], model_.row_lower_[r], model_.row_upper_[r],
              data_.ARstart[r], data_.ARstart[r + 1] - data_.ARstart[r]);
    new (&row_[numRow_]) Row(base_[numRow_], -kHighsInf, objLimit, 0,
                             static_cast<HighsInt>(data_.costIndex.size()));
    trail_.clear();
    infeasible_ = false;
    integralBounds_ = true;
    numFree_ = 0;
    fixed_.resize(model_.num_col_);
    range_.resize(model_.num_col_);
    for (HighsInt c = 0; c != model_.num_col_; ++c) {
      fixed_[c] = lower_[c] == upper_[c];
      range_[c] = Range(lower_[c], upper_[c]);
      numFree_ += isInteger(c) && !isFixed(c);
      if (model_.integrality_[c] != HighsVarType::kContinuous &&
          (lower_[c] != std::floor(lower_[c]) ||
           upper_[c] != std::floor(upper_[c])))
        integralBounds_ = false;
    }
    baseFixed_ = fixed_;
    baseRange_ = range_;
    for (HighsInt r = 0; r <= numRow_; ++r) queueRow(r);
    return settleBase();
  }

  // Takes back all fixings and lowers the limit for every box from now on.
  // Returns false if that leaves no point.
  bool lowerObjLimit(double objLimit) {
    clear();
    setObjLimit(objLimit);
    return settleBase();
  }

  // Takes back all fixings
  void clear() {
    if (isLong(trail_.size(), lower_.size())) {
      lower_ = baseLower_;
      upper_ = baseUpper_;
      fixed_ = baseFixed_;
      range_ = baseRange_;
    } else {
      for (const Change& change : trail_) {
        lower_[change.col] = baseLower_[change.col];
        upper_[change.col] = baseUpper_[change.col];
        fixed_[change.col] = baseFixed_[change.col];
        range_[change.col] = baseRange_[change.col];
      }
    }
    trail_.clear();
    forTouched([&](HighsInt r) { row_[r].act = base_[r]; });
    numFree_ = baseFree_;
    infeasible_ = false;
  }

  // Fixes the column and propagates. A fixing that leaves no point is taken
  // back, and false is returned.
  bool fix(HighsInt col, double value) {
    if (value < lower_[col] || value > upper_[col]) return false;
    const size_t mark = trail_.size();
    if (lower_[col] < value) tighten(col, value, upper_[col]);
    if (upper_[col] > value) tighten(col, lower_[col], value);
    propagate();
    if (!infeasible_) return true;
    undo(mark);
    return false;
  }

  // A mark to go back to with undo
  size_t mark() const { return trail_.size(); }
  void undo(size_t mark) {
    while (trail_.size() > mark) {
      const Change change = trail_.back();
      trail_.pop_back();
      setBounds<false>(change.col, change.lower, change.upper);
    }
    infeasible_ = false;
  }

  // Sets tighter bounds and propagates. Returns false if they leave no point;
  // the caller goes back to a mark then. The bounds of an integer column must be
  // integral: propagateRow() relies on it.
  bool restrict(HighsInt col, double lower, double upper) {
    lower = std::max(lower, lower_[col]);
    upper = std::min(upper, upper_[col]);
    if (lower > upper) return false;
    if (lower != lower_[col] || upper != upper_[col])
      tighten(col, lower, upper);
    propagate();
    return !infeasible_;
  }

  // Propagates what is pending. False if the bounds leave no point.
  bool settle() {
    propagate();
    return !infeasible_;
  }

  // Points of interest cost at most this from now on
  void setObjLimit(double objLimit) {
    row_[numRow_].upper = objLimit;
    queueRow(numRow_);
  }

  // Propagation ends, as if no point were left, once this is true
  void setStop(const std::atomic<bool>* stop) { stop_ = stop; }
  // The row in which propagation last found that no point is left. The
  // objective is the row after the last one
  HighsInt conflictRow() const { return conflictRow_; }

  bool isFixed(HighsInt col) const { return fixed_[col]; }
  bool isInteger(HighsInt col) const {
    return model_.integrality_[col] == HighsVarType::kInteger;
  }
  // The integer columns that are not fixed
  HighsInt numFree() const { return numFree_; }
  double lower(HighsInt col) const { return lower_[col]; }
  double upper(HighsInt col) const { return upper_[col]; }
  const std::vector<double>& lower() const { return lower_; }
  const std::vector<double>& upper() const { return upper_; }

  // Writes the model of the box. A point of it plus the fixed values is a
  // point of the full model, and its objective, offset included, is the
  // objective of that point.
  void extract(HighsLp& box, HighsBasis& basis, std::vector<HighsInt>& cols) {
    box.clear();
    box.has_rounded_integer_ = model_.has_rounded_integer_;
    // The sides are computed below
    box.has_rounded_numbers_ = true;
    const bool withBasis = data_.basis.valid;
    basis.col_status.clear();
    basis.row_status.clear();
    basis.valid = withBasis;
    cols.clear();
    rows_.clear();
    double offset = 0.0;
    for (HighsInt c = 0; c != model_.num_col_; ++c) {
      if (isFixed(c)) {
        offset += model_.col_cost_[c] * lower_[c];
        continue;
      }
      cols.push_back(c);
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p) {
        const HighsInt r = model_.a_matrix_.index_[p];
        if (rowmap_[r] != -1) continue;
        rowmap_[r] = -2;
        rows_.push_back(r);
      }
    }
    int64_t work = 0;
    HighsInt numKept = 0;
    for (HighsInt r : rows_) {
      const Activity& act = row_[r].act;
      const bool lowerBinds =
          model_.row_lower_[r] != -kHighsInf &&
          (act.inf[0] > 0 || act.sum[0] < model_.row_lower_[r] - 1e-9);
      const bool upperBinds =
          model_.row_upper_[r] != kHighsInf &&
          (act.inf[1] > 0 || act.sum[1] > model_.row_upper_[r] + 1e-9);
      if (!lowerBinds && !upperBinds) continue;
      double fixed = 0.0;
      for (HighsInt e = data_.ARstart[r]; e != data_.ARstart[r + 1]; ++e)
        if (isFixed(data_.ARindex[e]))
          fixed += data_.ARvalue[e] * lower_[data_.ARindex[e]];
      work += data_.ARstart[r + 1] - data_.ARstart[r];
      box.row_lower_.push_back(lowerBinds ? model_.row_lower_[r] - fixed
                                          : -kHighsInf);
      box.row_upper_.push_back(upperBinds ? model_.row_upper_[r] - fixed
                                          : kHighsInf);
      rowmap_[r] = numKept++;
      if (withBasis) basis.row_status.push_back(data_.basis.row_status[r]);
    }
    box.num_col_ = static_cast<HighsInt>(cols.size());
    box.num_row_ = numKept;
    box.offset_ = offset;
    box.sense_ = ObjSense::kMinimize;
    box.a_matrix_.format_ = MatrixFormat::kColwise;
    box.a_matrix_.num_col_ = box.num_col_;
    box.a_matrix_.num_row_ = box.num_row_;
    box.a_matrix_.start_.assign(1, 0);
    for (HighsInt c : cols) {
      box.col_cost_.push_back(model_.col_cost_[c]);
      box.col_lower_.push_back(lower_[c]);
      box.col_upper_.push_back(upper_[c]);
      box.integrality_.push_back(model_.integrality_[c]);
      if (withBasis) basis.col_status.push_back(data_.basis.col_status[c]);
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p) {
        const HighsInt r = rowmap_[model_.a_matrix_.index_[p]];
        if (r < 0) continue;
        box.a_matrix_.index_.push_back(r);
        box.a_matrix_.value_.push_back(model_.a_matrix_.value_[p]);
      }
      box.a_matrix_.start_.push_back(
          static_cast<HighsInt>(box.a_matrix_.index_.size()));
    }
    for (HighsInt r : rows_) rowmap_[r] = -1;
    HighsWorkClock::add(HighsWorkClock::kBoxEntry,
                        work + box.a_matrix_.start_.back() + model_.num_col_);
  }

  // The point of the full model that belongs to a point of the box
  void complete(const std::vector<HighsInt>& cols,
                const std::vector<double>& point,
                std::vector<double>& full) const {
    full = lower_;
    for (size_t k = 0; k != cols.size(); ++k) full[cols[k]] = point[k];
  }

  static void prefetch(const void* data) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(data);
#endif
  }

  // Ask for what fix() reads. Each of the three reads what the one before has
  // asked for
  void prefetchColumn(HighsInt col) const {
    prefetch(fixed_.data() + col);
    prefetch(range_.data() + col);
    prefetch(lower_.data() + col);
    prefetch(upper_.data() + col);
    prefetch(model_.a_matrix_.start_.data() + col);
  }
  void prefetchEntries(HighsInt col) const {
    if (isFixed(col)) return;
    const HighsInt start = model_.a_matrix_.start_[col];
    prefetch(model_.a_matrix_.index_.data() + start);
    prefetch(model_.a_matrix_.value_.data() + start);
  }
  void prefetchRows(HighsInt col) const {
    if (isFixed(col)) return;
    const HighsInt start = model_.a_matrix_.start_[col];
    const HighsInt end = model_.a_matrix_.start_[col + 1];
    for (HighsInt p = start; p != std::min(start + kAhead, end); ++p)
      prefetch(&row_[model_.a_matrix_.index_[p]]);
  }

 private:
  // The least (0) and the largest (1) activity of a row, each as a finite part
  // and the number of infinite terms, and the largest |a| (upper - lower) of a
  // column in it, or more: a row with more room than that tightens nothing.
  struct Activity {
    double sum[2] = {0.0, 0.0};
    double capacity = 0.0;
    HighsInt inf[2] = {0, 0};
    void add(double a, double lower, double upper) {
      const double at[2] = {a > 0 ? lower : upper, a > 0 ? upper : lower};
      for (int side = 0; side != 2; ++side) {
        if (std::fabs(at[side]) == kHighsInf)
          ++inf[side];
        else
          sum[side] += a * at[side];
      }
      capacity = std::max(capacity, std::fabs(a) * (upper - lower));
    }
  };
  // All that a change of a bound reads and writes in a row. A box of a large
  // model touches its rows in random order, and nearly each of them is a cache
  // miss, so this has a cache line to itself.
  struct alignas(64) Row {
    Activity act;
    double lower, upper;
    HighsInt start, len;  // of the entries
    bool queued = false;
    bool touched = false;
    Row(const Activity& act, double lower, double upper, HighsInt start,
        HighsInt len)
        : act(act), lower(lower), upper(upper), start(start), len(len) {}
  };
  static_assert(sizeof(Row) == 64 || sizeof(HighsInt) != 4,
                "a row fills one cache line");
  // What a row asks first about a column: how far apart its bounds are, and the
  // same with a margin that is far above all rounding errors. Any room rules
  // out a fixed column
  struct Range {
    double exact = 0.0, reach = 0.0;
    Range() = default;
    Range(double lower, double upper)
        : exact(upper - lower),
          reach(lower == upper ? -kHighsInf
                               : exact + kMargin * (std::fabs(lower) +
                                                    std::fabs(upper))) {}
  };
  static_assert(sizeof(Range) == 2 * sizeof(double),
                "mostOfFour() loads a range as two doubles");
  static constexpr double kMargin = 1e-11;
  struct Change {
    HighsInt col;
    double lower, upper;
  };

  // How many rows ahead of its work a loop asks for their data
  static constexpr HighsInt kAhead = 8;

  // Whether a list of changed columns or rows, which is in random order, is so
  // long that it takes less time to go through all of them in order
  static bool isLong(size_t list, size_t all) { return list > all / 8; }

  // Calls f(row) for each touched row, and then no row is touched
  template <class F>
  void forTouched(F&& f) {
    if (isLong(touched_.size(), numRow_)) {
      for (HighsInt r = 0; r <= numRow_; ++r) {
        if (!row_[r].touched) continue;
        f(r);
        row_[r].touched = false;
      }
    } else {
      for (HighsInt r : touched_) {
        f(r);
        row_[r].touched = false;
      }
    }
    touched_.clear();
  }

  // What holds for the bounds alone holds for every box in them
  bool settleBase() {
    propagate();
    if (infeasible_) return false;
    baseLower_ = lower_;
    baseUpper_ = upper_;
    baseFixed_ = fixed_;
    baseRange_ = range_;
    trail_.clear();
    forTouched([&](HighsInt r) { base_[r] = row_[r].act; });
    baseFree_ = numFree_;
    return true;
  }

  const HighsInt* rowIndex(HighsInt r) const {
    return r == numRow_ ? data_.costIndex.data() : data_.ARindex.data();
  }
  const double* rowValue(HighsInt r) const {
    return r == numRow_ ? data_.costValue.data() : data_.ARvalue.data();
  }

  void queueRow(HighsInt r) {
    Row& row = row_[r];
    if (row.queued) return;
    const Activity& act = row.act;
    const bool up =
        row.upper != kHighsInf && act.inf[0] <= 1 &&
        (act.inf[0] == 1 || row.upper - act.sum[0] < act.capacity - feastol_);
    const bool low =
        row.lower != -kHighsInf && act.inf[1] <= 1 &&
        (act.inf[1] == 1 || act.sum[1] - row.lower < act.capacity - feastol_);
    if (!up && !low) return;
    row.queued = true;
    queue_.push_back(r);
    prefetch(rowIndex(r) + row.start);
    prefetch(rowValue(r) + row.start);
  }

  void touch(HighsInt r) {
    if (row_[r].touched) return;
    row_[r].touched = true;
    touched_.push_back(r);
  }

  static void shift(Activity& act, int side, double a, double from, double to) {
    if (std::fabs(from) == kHighsInf)
      --act.inf[side];
    else
      act.sum[side] -= a * from;
    if (std::fabs(to) == kHighsInf)
      ++act.inf[side];
    else
      act.sum[side] += a * to;
  }

  // Sets the bounds of the column, and queues its rows if Queue is true
  template <bool Queue>
  void setBounds(HighsInt col, double lower, double upper) {
    const double oldLower = lower_[col], oldUpper = upper_[col];
    const bool wider = lower < oldLower || upper > oldUpper;
    const auto moveRow = [&](HighsInt r, double a) {
      touch(r);
      Activity& act = row_[r].act;
      if (wider)
        act.capacity = std::max(act.capacity, std::fabs(a) * (upper - lower));
      const int negative = !(a > 0);
      if (lower != oldLower) shift(act, negative, a, oldLower, lower);
      if (upper != oldUpper) shift(act, 1 - negative, a, oldUpper, upper);
      if (Queue) queueRow(r);
    };
    const HighsInt start = model_.a_matrix_.start_[col];
    const HighsInt end = model_.a_matrix_.start_[col + 1];
    const HighsInt* index = model_.a_matrix_.index_.data();
    const double* value = model_.a_matrix_.value_.data();
    for (HighsInt p = start; p != std::min(start + kAhead, end); ++p)
      prefetch(&row_[index[p]]);
    for (HighsInt p = start; p != end; ++p) {
      if (end - p > kAhead) prefetch(&row_[index[p + kAhead]]);
      moveRow(index[p], value[p]);
    }
    if (model_.col_cost_[col] != 0.0) moveRow(numRow_, model_.col_cost_[col]);
    const bool fixed = lower == upper;
    if (isInteger(col))
      numFree_ +=
          static_cast<HighsInt>(isFixed(col)) - static_cast<HighsInt>(fixed);
    lower_[col] = lower;
    upper_[col] = upper;
    fixed_[col] = fixed;
    range_[col] = Range(lower, upper);
    HighsWorkClock::add(HighsWorkClock::kBoxEntry, (end - start + 4) / 2);
  }

  void tighten(HighsInt col, double lower, double upper) {
    trail_.push_back({col, lower_[col], upper_[col]});
    setBounds<true>(col, lower, upper);
  }

  // Takes a bound that a row implies, if it is worth taking
  void implied(HighsInt col, double value, bool isUpper) {
    if (std::fabs(value) > 1e15) return;
    double lower = lower_[col], upper = upper_[col];
    if (model_.integrality_[col] != HighsVarType::kContinuous) {
      value =
          isUpper ? std::floor(value + feastol_) : std::ceil(value - feastol_);
    }
    // As HighsDomain does: small steps aren't worth their work, and two rows
    // could chase each other with them for ever on columns without a bound
    const double gain = isUpper ? upper - value : value - lower;
    if (model_.integrality_[col] != HighsVarType::kContinuous) {
      if (gain <= 1000 * feastol_ * std::fabs(value)) return;
    } else if (gain != kHighsInf) {
      const double range = upper - lower;
      const double scale =
          range != kHighsInf
              ? range
              : std::max(std::fabs(isUpper ? upper : lower), std::fabs(value));
      if (gain <= 1000 * feastol_ || gain < 0.3 * scale) return;
    }
    (isUpper ? upper : lower) = value;
    if (lower > upper) {
      if (lower - upper > feastol_) {
        infeasible_ = true;
        return;
      }
      // Within the tolerance: keep the bound that was there
      if (isUpper)
        upper = lower;
      else
        lower = upper;
    }
    if (lower == lower_[col] && upper == upper_[col]) return;
    tighten(col, lower, upper);
  }

  // The largest |a| times range of four entries. An entry that is zero can give
  // NaN, which is left out: it neither tightens a column nor adds capacity
  Range mostOfFour(const HighsInt* index, const double* value) const {
    Range most;
    most.reach = -kHighsInf;
#if defined(__SSE2__)
    const __m128d sign = _mm_set1_pd(-0.0);
    __m128d both = _mm_loadu_pd(&most.exact);
    for (int k = 0; k != 4; ++k)
      both = _mm_max_pd(
          _mm_mul_pd(_mm_andnot_pd(sign, _mm_load1_pd(value + k)),
                     _mm_loadu_pd(&range_[index[k]].exact)),
          both);
    _mm_storeu_pd(&most.exact, both);
#else
    for (int k = 0; k != 4; ++k) {
      const Range& range = range_[index[k]];
      const double a = std::fabs(value[k]);
      most.exact = std::max(most.exact, a * range.exact);
      most.reach = std::max(most.reach, a * range.reach);
    }
#endif
    return most;
  }

  void propagateRow(HighsInt r) {
    const HighsInt* index = rowIndex(r) + row_[r].start;
    const double* value = rowValue(r) + row_[r].start;
    const HighsInt len = row_[r].len;
    // implied() moves the row, but what the row says now holds for all of it
    const Activity act = row_[r].act;
    const double rowLower = row_[r].lower, rowUpper = row_[r].upper;
    const double tol = feastol_ * std::max(1.0, std::fabs(act.sum[0]));
    const bool up = rowUpper != kHighsInf && act.inf[0] <= 1;
    const bool low = rowLower != -kHighsInf && act.inf[1] <= 1;
    if ((up && act.inf[0] == 0 && act.sum[0] > rowUpper + tol) ||
        (low && act.inf[1] == 0 && act.sum[1] < rowLower - tol)) {
      infeasible_ = true;
      return;
    }
    // A side with this much room beyond the range of a column says nothing about
    // it. Few columns are near that, so this spares most of them a division. The
    // margins are far above the rounding errors of what implied() would get. The
    // bound of an integer column is rounded after that, which changes nothing
    // here if the bound that the column has is integral.
    // A side with an infinite term can tighten the column of that term only. The
    // range of that column is infinite, so a finite room never rules it out.
    double room = integralBounds_ ? std::numeric_limits<double>::max()
                                  : -kHighsInf;
    if (up && act.inf[0] == 0)
      room = std::min(room, rowUpper - act.sum[0] -
                                kMargin * (std::fabs(rowUpper) +
                                           std::fabs(act.sum[0])));
    if (low && act.inf[1] == 0)
      room = std::min(room, act.sum[1] - rowLower -
                                kMargin * (std::fabs(rowLower) +
                                           std::fabs(act.sum[1])));
    double capacity = 0.0;
    for (HighsInt from = 0; from < len; from += 4) {
      const HighsInt to = std::min(from + 4, len);
      // Mostly all four are ruled out, and one branch says so
      if (to - from == 4) {
        const Range most = mostOfFour(index + from, value + from);
        if (most.reach <= room) {
          capacity = std::max(capacity, most.exact);
          continue;
        }
      }
      for (HighsInt e = from; e != to; ++e) {
        const HighsInt c = index[e];
        const double a = value[e];
        const double most = std::fabs(a) * range_[c].exact;
        if (std::fabs(a) * range_[c].reach <= room) {
          capacity = std::max(capacity, most);
          continue;
        }
        if (a == 0.0) continue;
        if (up) {
          // the least that the others can add
          const double at = a > 0 ? lower_[c] : upper_[c];
          const bool alone = std::fabs(at) == kHighsInf;
          if (act.inf[0] == (alone ? 1 : 0)) {
            const double rest = alone ? act.sum[0] : act.sum[0] - a * at;
            implied(c, (rowUpper - rest) / a, a > 0);
            if (infeasible_) return;
          }
        }
        if (low && !isFixed(c)) {
          const double at = a > 0 ? upper_[c] : lower_[c];
          const bool alone = std::fabs(at) == kHighsInf;
          if (act.inf[1] == (alone ? 1 : 0)) {
            const double rest = alone ? act.sum[1] : act.sum[1] - a * at;
            implied(c, (rowLower - rest) / a, a < 0);
            if (infeasible_) return;
          }
        }
        capacity = std::max(capacity, std::fabs(a) * (upper_[c] - lower_[c]));
      }
    }
    touch(r);
    row_[r].act.capacity = capacity;
    // The objective counts as if it had an entry for every column
    HighsWorkClock::add(HighsWorkClock::kBoxEntry,
                        (r == numRow_ ? model_.num_col_ : len) + 4);
  }

  void propagate() {
    for (size_t q = 0; q != queue_.size(); ++q) {
      const HighsInt r = queue_[q];
      row_[r].queued = false;
      if (infeasible_) continue;
      propagateRow(r);
      if (infeasible_) conflictRow_ = r;
      if (stop_ && stop_->load(std::memory_order_relaxed)) infeasible_ = true;
    }
    queue_.clear();
  }

  const HighsBoxModel& data_;
  const HighsLp& model_;
  const double feastol_;
  HighsInt numRow_ = 0;  // the objective is row numRow_
  bool infeasible_ = false;
  bool integralBounds_ = true;  // those of the integer columns at reset()
  HighsInt conflictRow_ = 0;
  const std::atomic<bool>* stop_ = nullptr;
  HighsInt numFree_ = 0, baseFree_ = 0;
  std::vector<double> baseLower_, baseUpper_, lower_, upper_;
  // Whether the bounds of a column are equal
  std::vector<uint8_t> baseFixed_, fixed_;
  std::vector<Range> baseRange_, range_;
  std::vector<Activity> base_;
  HighsInt rowCapacity_ = 0;
  highs::cache_aligned::unique_ptr<Row[]> row_;
  std::vector<Change> trail_;
  std::vector<HighsInt> rows_, rowmap_, queue_, touched_;
};

#endif
