/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsSpecialConstraints.cpp
 * @brief Solves a MIP with special ordered sets or indicator constraints as one
 * with more binary columns and rows
 */
#include "lp_data/HighsSpecialConstraints.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "Highs.h"
#include "io/HighsIO.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsSolution.h"
#include "lp_data/HighsSolve.h"
#include "util/HighsCDouble.h"
#include "util/HighsUndoStack.h"

namespace {

std::string setName(const HighsLp& lp, const size_t k) {
  return lp.sos_[k].name.empty() ? "set " + std::to_string(k)
                                 : "set " + lp.sos_[k].name;
}

std::string colName(const HighsLp& lp, const HighsInt col) {
  return lp.col_names_.size() == static_cast<size_t>(lp.num_col_)
             ? "column " + lp.col_names_[col]
             : "column " + std::to_string(col);
}

std::string rowName(const HighsLp& lp, const HighsInt row) {
  return lp.row_names_.size() == static_cast<size_t>(lp.num_row_)
             ? "row " + lp.row_names_[row]
             : "row " + std::to_string(row);
}

// How far a constraint that is switched off can be from holding
const double kMaxReach = 1e9;

// The double next to the value that is not below it, or not above it
double roundOutwards(const HighsCDouble& value, const bool up) {
  const double nearest = static_cast<double>(value);
  const double rest = static_cast<double>(value - nearest);
  if (up ? rest <= 0 : rest >= 0) return nearest;
  return std::nextafter(nearest, up ? kHighsInf : -kHighsInf);
}

// What is wrong with the bounds of the columns, as a constraint that is off can
// be this far from holding
std::string needsBounds(const std::string& cols, const double reach,
                        const double max_reach) {
  if (std::fabs(reach) < kHighsInf)
    return "needs tighter bounds on " + cols + ": it can be violated by " +
           highsFormatToString("%g", std::fabs(reach)) +
           " when it is off, and the limit is " +
           highsFormatToString("%g", max_reach);
  return "needs finite bounds on " + cols;
}

bool isNonzero(const double value) {
  return std::fabs(value) > kSpecialNonzero;
}

bool isBinary(const HighsLp& lp, const HighsInt col) {
  return lp.integrality_[col] == HighsVarType::kInteger &&
         lp.col_lower_[col] >= 0 && lp.col_upper_[col] <= 1;
}

// The values that a column can have. A semi-variable can also be zero
std::pair<double, double> range(const HighsLp& lp, const HighsInt col) {
  const bool semi = lp.integrality_[col] == HighsVarType::kSemiContinuous ||
                    lp.integrality_[col] == HighsVarType::kSemiInteger;
  return {semi ? std::min(0.0, lp.col_lower_[col]) : lp.col_lower_[col],
          semi ? std::max(0.0, lp.col_upper_[col]) : lp.col_upper_[col]};
}

// The places of the columns of a set in the order of their weights
std::vector<HighsInt> orderedCols(const HighsSos& set) {
  std::vector<HighsInt> place(set.col.size());
  std::iota(place.begin(), place.end(), 0);
  std::stable_sort(place.begin(), place.end(), [&](HighsInt a, HighsInt b) {
    return set.weight[a] < set.weight[b];
  });
  for (HighsInt& p : place) p = set.col[p];
  return place;
}

// Gray code: the codes of neighbours differ in one digit
HighsInt codeOfPair(const HighsInt pair) { return pair ^ (pair >> 1); }

HighsInt numDigits(const HighsInt num_pair) {
  HighsInt num_digit = 0;
  while ((HighsInt{1} << num_digit) < num_pair) ++num_digit;
  return num_digit;
}

// The model with binary columns and rows in the place of the special
// constraints. The columns and rows of the user come first
class PlainModel {
 public:
  PlainModel(const HighsLp& user_lp, const double tolerance)
      : user_lp_(user_lp), tolerance_(tolerance) {}

  // False if a bound that it needs is infinite or too large, with the reason in
  // error
  bool build(std::string& error);

  HighsLp lp;

  // The values of the new columns that go with those of the user's columns
  void addNewValues(std::vector<double>& col_value) const;

 private:
  const HighsLp& user_lp_;
  const double tolerance_;
  // Its matrix by rows: a look for a row in the columns would read all of them,
  // and there can be an indicator for each row
  HighsSparseMatrix by_row_;
  // The values that each column can have in a solution, by its bounds and the
  // rows that always hold
  std::vector<std::pair<double, double>> range_;
  // The new binary that says that a column of a set of type 1 is nonzero, or -1
  std::vector<HighsInt> nonzero_col_;
  struct Pairs {
    std::vector<HighsInt> col;  // in their order
    HighsInt first_pair;  // the binary for the first two of them, and so on
    // The binaries are the digits of the code of the pair instead
    bool coded;
  };
  std::vector<Pairs> pairs_;
  // The rows of the model, with those of the user first
  struct Row {
    std::vector<HighsInt> col;
    std::vector<double> value;
    double lower;
    double upper;
  };
  std::vector<Row> new_rows_;
  HighsInt num_new_col_ = 0;

  void findRanges();
  // What each row leaves of its upper and of its lower side for some of its
  // columns, if the others take the least that they can and these can be zero.
  // Infinite if that has no limit
  std::vector<double> rest_upper_;
  std::vector<double> rest_lower_;
  // The matrix with the rows of each column in order
  HighsSparseMatrix by_col_;
  void findRests();
  bool addCodedSet(const std::vector<HighsInt>& cols);
  HighsInt addBinary() { return user_lp_.num_col_ + num_new_col_++; }
  // col is only nonzero if the sum of the binaries is one, and not zero
  void linkToBinaries(HighsInt col, const std::vector<HighsInt>& binaries);
  void addSetOfTypeOne(const std::vector<HighsInt>& cols);
  void addSetOfTypeTwo(const std::vector<HighsInt>& cols);
  bool switchRow(const HighsIndicator& indicator, std::string& error);
};

void PlainModel::findRanges() {
  range_.resize(user_lp_.num_col_);
  for (HighsInt col = 0; col != user_lp_.num_col_; ++col)
    range_[col] = range(user_lp_, col);
  // A round costs one look at the matrix. Two rows that push each other could
  // go on for ever
  const HighsInt max_round = 10;
  bool changed = true;
  for (HighsInt round = 0; changed && round != max_round; ++round) {
    changed = false;
    for (HighsInt row = 0; row != user_lp_.num_row_; ++row) {
      if (user_lp_.hasIndicator(row)) continue;
      const HighsInt begin = by_row_.start_[row];
      const HighsInt end = by_row_.start_[row + 1];
      for (const bool is_upper : {true, false}) {
        // For a lower side all signs change, so that it is an upper one
        const double sign = is_upper ? 1.0 : -1.0;
        const double side =
            sign * (is_upper ? user_lp_.row_upper_ : user_lp_.row_lower_)[row];
        if (side >= kHighsInf) continue;
        // The least that the terms with a finite end add up to
        double least = 0.0;
        double size = std::fabs(side);
        HighsInt num_infinite = 0;
        auto leastOfTerm = [&](const HighsInt el) {
          const double value = sign * by_row_.value_[el];
          const std::pair<double, double>& bounds = range_[by_row_.index_[el]];
          return value == 0
                     ? 0.0
                     : value * (value > 0 ? bounds.first : bounds.second);
        };
        for (HighsInt el = begin; el != end; ++el) {
          const double term = leastOfTerm(el);
          if (term <= -kHighsInf) {
            ++num_infinite;
          } else {
            least += term;
            size += std::fabs(term);
          }
        }
        if (num_infinite > 1) continue;
        for (HighsInt el = begin; el != end; ++el) {
          const HighsInt col = by_row_.index_[el];
          const double value = sign * by_row_.value_[el];
          const HighsVarType type = user_lp_.integrality_[col];
          if (std::fabs(value) < 1e-6 ||
              type == HighsVarType::kSemiContinuous ||
              type == HighsVarType::kSemiInteger)
            continue;
          const double term = leastOfTerm(el);
          const bool infinite = term <= -kHighsInf;
          if (num_infinite != HighsInt{infinite}) continue;
          // A solution can miss the row by the tolerance, and the sum is
          // rounded once for each term
          const double room = 2 * tolerance_ + 1e-15 * (end - begin + 9) * size;
          double bound =
              (side - (infinite ? least : least - term) + room) / value;
          if (type == HighsVarType::kInteger)
            bound = value > 0 ? std::floor(bound) : std::ceil(bound);
          std::pair<double, double>& own = range_[col];
          double& old = value > 0 ? own.second : own.first;
          // If the row allows no value there is no solution. Any range is right
          // then, and a finite one lets the solver find that out
          bound = value > 0 ? std::max(bound, own.first)
                            : std::min(bound, own.second);
          const double gain = value > 0 ? old - bound : bound - old;
          const bool enough =
              std::fabs(old) == kHighsInf
                  ? std::fabs(bound) < 1e15
                  : gain > std::max(1e-6, 1e-3 * std::fabs(old));
          if (!enough) continue;
          // The sum is out of date from here on, but no larger than it can be
          old = bound;
          changed = true;
        }
      }
    }
  }
}

void PlainModel::findRests() {
  by_col_.createColwise(by_row_);
  for (const bool is_upper : {true, false}) {
    std::vector<double>& rests = is_upper ? rest_upper_ : rest_lower_;
    rests.assign(user_lp_.num_row_, kHighsInf);
    for (HighsInt row = 0; row != user_lp_.num_row_; ++row) {
      const double side =
          (is_upper ? user_lp_.row_upper_ : user_lp_.row_lower_)[row];
      bool finite = std::fabs(side) < kHighsInf && !user_lp_.hasIndicator(row);
      HighsCDouble rest = side;
      for (HighsInt el = by_row_.start_[row];
           finite && el != by_row_.start_[row + 1]; ++el) {
        const double value = by_row_.value_[el];
        if (value == 0) continue;
        const std::pair<double, double>& bounds = range_[by_row_.index_[el]];
        const double bound =
            (value > 0) == is_upper ? bounds.first : bounds.second;
        finite = std::fabs(bound) < kHighsInf;
        if (finite) rest -= HighsCDouble::product(value, bound);
      }
      if (finite) rests[row] = roundOutwards(rest, is_upper);
    }
  }
}

// The usual set of a piecewise linear function: a row bounds the sum of its
// columns, and none can be negative. A binary for each digit of the code of the
// pair that can be nonzero is enough then. For each digit, the columns whose
// pairs all have it at 1 are zero if the binary is 0, and the other way round.
// This has fewer binaries than one for each pair, and its relaxation is as
// tight as it can be: Vielma and Nemhauser, Mathematical Programming 128 (2011)
bool PlainModel::addCodedSet(const std::vector<HighsInt>& cols) {
  // The rows add these up to zero, so a bound just above zero, which counts as
  // zero, would leave no solution
  for (const HighsInt col : cols)
    if (range_[col].first != 0) return false;
  // Only a row of the shortest column can have them all
  const std::vector<HighsInt>& start = by_col_.start_;
  const HighsInt shortest = *std::min_element(
      cols.begin(), cols.end(), [&](const HighsInt a, const HighsInt b) {
        return start[a + 1] - start[a] < start[b + 1] - start[b];
      });
  auto hasEntry = [&](const HighsInt col, const HighsInt row,
                      const double value) {
    const auto first = by_col_.index_.begin() + start[col];
    const auto last = by_col_.index_.begin() + start[col + 1];
    const auto at = std::lower_bound(first, last, row);
    return at != last && *at == row &&
           by_col_.value_[at - by_col_.index_.begin()] == value;
  };
  // The most that the columns can add up to
  double most = kHighsInf;
  for (HighsInt el = start[shortest]; el != start[shortest + 1]; ++el) {
    const HighsInt row = by_col_.index_[el];
    const double value = by_col_.value_[el];
    if (value == 0) continue;
    const double rest = (value > 0 ? rest_upper_ : rest_lower_)[row];
    if (rest < kHighsInf &&
        std::all_of(cols.begin(), cols.end(), [&](const HighsInt col) {
          return hasEntry(col, row, value);
        }))
      most = std::min(most, roundOutwards(HighsCDouble(rest) / value, true));
  }
  if (!(most > kSpecialNonzero && most <= kMaxReach)) return false;
  const HighsInt num_pair = static_cast<HighsInt>(cols.size()) - 1;
  pairs_.push_back({cols, user_lp_.num_col_ + num_new_col_, true});
  for (HighsInt digit = 0; digit != numDigits(num_pair); ++digit) {
    const HighsInt binary = addBinary();
    for (const HighsInt value : {0, 1}) {
      auto hasValue = [&](const HighsInt pair) {
        return pair < 0 || pair >= num_pair ||
               (codeOfPair(pair) >> digit & 1) == value;
      };
      // These add up to zero unless the binary has the value
      Row row{{}, {}, -kHighsInf, value ? 0.0 : most};
      for (HighsInt k = 0; k <= num_pair; ++k) {
        if (!hasValue(k - 1) || !hasValue(k)) continue;
        row.col.push_back(cols[k]);
        row.value.push_back(1.0);
      }
      row.col.push_back(binary);
      row.value.push_back(value ? -most : most);
      new_rows_.push_back(std::move(row));
    }
  }
  return true;
}

void PlainModel::linkToBinaries(const HighsInt col,
                                const std::vector<HighsInt>& binaries) {
  const std::pair<double, double> bounds = range_[col];
  // Its value if it counts as zero
  const double zero = std::min(std::max(0.0, bounds.first), bounds.second);
  for (const bool is_upper : {true, false}) {
    // is_upper: x <= zero + (bound - zero) * sum of the binaries
    // Rounded so that the row cuts off nothing when a binary is 1
    const double reach = roundOutwards(
        HighsCDouble(is_upper ? bounds.second : bounds.first) - zero, is_upper);
    if (std::fabs(reach) <= 1e-9) continue;
    Row row{{col}, {1.0}, -kHighsInf, kHighsInf};
    for (const HighsInt binary : binaries) {
      row.col.push_back(binary);
      row.value.push_back(-reach);
    }
    (is_upper ? row.upper : row.lower) = zero;
    new_rows_.push_back(std::move(row));
  }
}

void PlainModel::addSetOfTypeOne(const std::vector<HighsInt>& cols) {
  // At most one of the columns that can be nonzero
  Row row{{}, {}, -kHighsInf, 1.0};
  for (const HighsInt col : cols) {
    const std::pair<double, double> bounds = range_[col];
    if (!isNonzero(bounds.first) && !isNonzero(bounds.second)) continue;
    if (bounds.first > kSpecialNonzero || bounds.second < -kSpecialNonzero) {
      row.upper -= 1.0;  // it always is
      continue;
    }
    HighsInt binary = col;
    if (!isBinary(user_lp_, col)) {
      if (nonzero_col_[col] == -1) {
        nonzero_col_[col] = addBinary();
        linkToBinaries(col, {nonzero_col_[col]});
      }
      binary = nonzero_col_[col];
    }
    row.col.push_back(binary);
    row.value.push_back(1.0);
  }
  new_rows_.push_back(std::move(row));
}

void PlainModel::addSetOfTypeTwo(const std::vector<HighsInt>& cols) {
  // One pair of neighbours can be nonzero, and there is a binary for each pair
  const HighsInt num_pair = static_cast<HighsInt>(cols.size()) - 1;
  if (num_pair < 2 || addCodedSet(cols)) return;
  Pairs pairs{cols, user_lp_.num_col_ + num_new_col_, false};
  Row row{{}, {}, 1.0, 1.0};
  for (HighsInt k = 0; k != num_pair; ++k) {
    row.col.push_back(addBinary());
    row.value.push_back(1.0);
  }
  new_rows_.push_back(row);
  for (HighsInt k = 0; k <= num_pair; ++k) {
    std::vector<HighsInt> own;
    if (k > 0) own.push_back(row.col[k - 1]);
    if (k < num_pair) own.push_back(row.col[k]);
    const std::pair<double, double> bounds = range_[cols[k]];
    if (bounds.first > kSpecialNonzero || bounds.second < -kSpecialNonzero)
      // It always is nonzero
      new_rows_.push_back(
          {own, std::vector<double>(own.size(), 1.0), 1.0, kHighsInf});
    else
      linkToBinaries(cols[k], own);
  }
  pairs_.push_back(std::move(pairs));
}

bool PlainModel::switchRow(const HighsIndicator& indicator,
                           std::string& error) {
  const HighsInt row = indicator.row;
  Row terms{{}, {}, -kHighsInf, kHighsInf};
  // The least and the most that the terms can add up to while the row is off
  HighsCDouble least = 0.0;
  HighsCDouble most = 0.0;
  double own_value = 0.0;
  for (HighsInt el = by_row_.start_[row]; el != by_row_.start_[row + 1]; ++el) {
    const HighsInt col = by_row_.index_[el];
    const double value = by_row_.value_[el];
    if (value == 0) continue;
    std::pair<double, double> bounds = range_[col];
    if (col == indicator.col) {
      bounds.first = bounds.second = indicator.value ? 0.0 : 1.0;
      own_value = value;
    } else {
      terms.col.push_back(col);
      terms.value.push_back(value);
    }
    least +=
        HighsCDouble::product(value, value > 0 ? bounds.first : bounds.second);
    most +=
        HighsCDouble::product(value, value > 0 ? bounds.second : bounds.first);
  }
  terms.col.push_back(indicator.col);
  terms.value.push_back(own_value);
  // If 1 switches the row on, its new side has the reach in it. A double must
  // still hold the row to the tolerance then
  const double max_reach =
      indicator.value ? std::min(kMaxReach, 1e15 * tolerance_) : kMaxReach;
  // Less than this is no violation
  const double no_reach = std::min(1e-9, 0.1 * tolerance_);

  for (const bool is_upper : {true, false}) {
    const double side =
        (is_upper ? user_lp_.row_upper_ : user_lp_.row_lower_)[row];
    if (std::fabs(side) == kHighsInf) continue;
    const HighsCDouble& extreme = is_upper ? most : least;
    const double reach = static_cast<double>(extreme - side);
    // This also refuses a NaN
    if (!((is_upper ? reach : -reach) <= max_reach)) {
      error = rowName(user_lp_, row) + ", which " +
              colName(user_lp_, indicator.col) + " switches, " +
              needsBounds("its columns", reach, max_reach);
      return false;
    }
    Row new_row = terms;
    double& new_side = is_upper ? new_row.upper : new_row.lower;
    new_side = side;
    // Without this it holds anyway when it is off
    if (is_upper ? reach > no_reach : reach < -no_reach) {
      // Off is 0: terms <= side + reach * (1 - column), else the column itself
      if (indicator.value) {
        // Rounded so that the row cuts off nothing when it is off
        new_side = roundOutwards(extreme, is_upper);
        // The difference of the two sides, so that the row is right when it is
        // on
        const HighsCDouble coefficient =
            HighsCDouble(new_side) - side + own_value;
        new_row.value.back() = static_cast<double>(coefficient);
        if (std::fabs(static_cast<double>(coefficient - new_row.value.back())) >
            0.125 * tolerance_) {
          error = rowName(user_lp_, row) + " needs a smaller coefficient for " +
                  colName(user_lp_, indicator.col) + ", which switches it";
          return false;
        }
      } else {
        // It only counts when the row is off, and must cut off nothing then
        new_row.value.back() = roundOutwards(
            HighsCDouble(own_value) - (extreme - side), !is_upper);
      }
    }
    if (new_row.value.back() == 0) {
      new_row.col.pop_back();
      new_row.value.pop_back();
    }
    new_rows_.push_back(std::move(new_row));
  }
  // The new rows stand for it
  lp.row_lower_[row] = -kHighsInf;
  lp.row_upper_[row] = kHighsInf;
  return true;
}

bool PlainModel::build(std::string& error) {
  lp = user_lp_;
  lp.sos_.clear();
  lp.indicators_.clear();
  // The remainders say what the reader has rounded away from the sides
  if (!user_lp_.indicators_.empty()) lp.forgetReading();
  by_row_.createRowwise(user_lp_.a_matrix_);
  findRanges();
  findRests();
  nonzero_col_.assign(user_lp_.num_col_, -1);
  for (size_t k = 0; k != user_lp_.sos_.size(); ++k) {
    const HighsSos& set = user_lp_.sos_[k];
    for (const HighsInt col : set.col) {
      const std::pair<double, double> bounds = range_[col];
      const double reach = std::max(bounds.second, -bounds.first);
      if (reach <= kMaxReach) continue;
      error = setName(user_lp_, k) + " " +
              needsBounds(colName(user_lp_, col), reach, kMaxReach);
      return false;
    }
    if (set.type == 1)
      addSetOfTypeOne(set.col);
    else
      addSetOfTypeTwo(orderedCols(set));
  }
  for (const HighsIndicator& indicator : user_lp_.indicators_) {
    if (!isBinary(user_lp_, indicator.col)) {
      error = colName(user_lp_, indicator.col) + " switches " +
              rowName(user_lp_, indicator.row) + ", but is not binary";
      return false;
    }
    if (!switchRow(indicator, error)) return false;
  }

  for (HighsInt k = 0; k != num_new_col_; ++k) {
    lp.col_cost_.push_back(0.0);
    lp.col_lower_.push_back(0.0);
    lp.col_upper_.push_back(1.0);
    lp.integrality_.push_back(HighsVarType::kInteger);
    lp.a_matrix_.start_.push_back(lp.a_matrix_.start_.back());
  }
  lp.num_col_ += num_new_col_;
  lp.a_matrix_.num_col_ = lp.num_col_;
  HighsSparseMatrix matrix;
  matrix.format_ = MatrixFormat::kRowwise;
  matrix.num_col_ = lp.num_col_;
  matrix.num_row_ = new_rows_.size();
  matrix.start_ = {0};
  for (const Row& row : new_rows_) {
    lp.row_lower_.push_back(row.lower);
    lp.row_upper_.push_back(row.upper);
    matrix.index_.insert(matrix.index_.end(), row.col.begin(), row.col.end());
    matrix.value_.insert(matrix.value_.end(), row.value.begin(),
                         row.value.end());
    matrix.start_.push_back(matrix.index_.size());
  }
  lp.a_matrix_.addRows(matrix);
  // Rows that are added to a matrix without entries make it row-wise
  lp.a_matrix_.ensureColwise();
  lp.num_row_ += matrix.num_row_;
  lp.setMatrixDimensions();
  lp.col_names_.clear();
  lp.row_names_.clear();
  return true;
}

void PlainModel::addNewValues(std::vector<double>& col_value) const {
  col_value.resize(lp.num_col_, 0.0);
  for (HighsInt col = 0; col != user_lp_.num_col_; ++col)
    if (nonzero_col_[col] != -1 && isNonzero(col_value[col]))
      col_value[nonzero_col_[col]] = 1.0;
  for (const Pairs& pairs : pairs_) {
    const HighsInt num_pair = static_cast<HighsInt>(pairs.col.size()) - 1;
    HighsInt first = 0;
    while (first < num_pair - 1 && !isNonzero(col_value[pairs.col[first]]))
      ++first;
    if (pairs.coded)
      for (HighsInt digit = 0; digit != numDigits(num_pair); ++digit)
        col_value[pairs.first_pair + digit] = codeOfPair(first) >> digit & 1;
    else
      col_value[pairs.first_pair + first] = 1.0;
  }
}

// Adds the columns that a set leaves at zero in this solution. Returns whether
// the solution satisfies the set
bool columnsAtZero(const HighsSos& set, const std::vector<double>& col_value,
                   std::vector<HighsInt>& at_zero) {
  const std::vector<HighsInt> cols = orderedCols(set);
  HighsInt first = -1;
  HighsInt last = -1;
  for (HighsInt k = 0; k != static_cast<HighsInt>(cols.size()); ++k) {
    if (!isNonzero(col_value[cols[k]])) {
      at_zero.push_back(cols[k]);
      continue;
    }
    if (first == -1) first = k;
    last = k;
  }
  return last - first < set.type;
}

}  // namespace

std::string sosName(const std::vector<HighsSos>& sos, const size_t k) {
  const std::string& name = sos[k].name;
  return name.empty() || name.find_first_of(" \t:") != std::string::npos
             ? "SOS_" + std::to_string(k)
             : name;
}

HighsLp withRowsInForce(const HighsLp& lp,
                        const std::vector<double>& col_value) {
  HighsLp in_force = lp;
  for (const HighsIndicator& indicator : lp.indicators_) {
    if ((col_value[indicator.col] > 0.5) == indicator.value) continue;
    in_force.row_lower_[indicator.row] = -kHighsInf;
    in_force.row_upper_[indicator.row] = kHighsInf;
  }
  in_force.sos_.clear();
  in_force.indicators_.clear();
  return in_force;
}

bool satisfiesSets(const HighsLp& lp, const std::vector<double>& col_value) {
  std::vector<HighsInt> at_zero;
  return std::all_of(lp.sos_.begin(), lp.sos_.end(), [&](const HighsSos& set) {
    return columnsAtZero(set, col_value, at_zero);
  });
}

// Whether the rows, the bounds and the types of the columns hold. The sets
// don't count here
static bool satisfiesRows(const HighsLp& in_force, const double tolerance,
                          const std::vector<double>& col_value,
                          std::vector<double>& row_value) {
  in_force.a_matrix_.productQuad(row_value, col_value);
  for (HighsInt col = 0; col != in_force.num_col_; ++col) {
    const std::pair<double, double> bounds = range(in_force, col);
    if (col_value[col] < bounds.first - tolerance ||
        col_value[col] > bounds.second + tolerance)
      return false;
  }
  std::vector<double> rounding_errors;
  for (HighsInt row = 0; row != in_force.num_row_; ++row)
    if (!mipRowFeasible(in_force, col_value, row, row_value[row], tolerance,
                        rounding_errors))
      return false;
  return true;
}

namespace {

// The best solution with the choices of this one: the values of the integer
// columns, and the columns of each set that can be nonzero. False if there is
// none, or no LP solution of it
bool solveWithSameChoices(const HighsLp& user_lp, const HighsOptions& options,
                          const double time_limit,
                          const std::vector<double>& col_value,
                          HighsSolution& solution) {
  HighsLp fixed = withRowsInForce(user_lp, col_value);
  for (HighsInt col = 0; col != fixed.num_col_; ++col) {
    double& lower = fixed.col_lower_[col];
    double& upper = fixed.col_upper_[col];
    const HighsVarType type = fixed.integrality_[col];
    const bool semi = type == HighsVarType::kSemiContinuous ||
                      type == HighsVarType::kSemiInteger;
    if (semi && !isNonzero(col_value[col])) {
      lower = upper = 0.0;
    } else if (type == HighsVarType::kInteger ||
               type == HighsVarType::kSemiInteger) {
      const double value = std::round(col_value[col]);
      if (value < lower || value > upper) return false;
      lower = upper = value;
    }
  }
  fixed.integrality_.clear();
  for (const HighsSos& set : user_lp.sos_) {
    // The neighbours that are the furthest from zero together
    const std::vector<HighsInt> cols = orderedCols(set);
    const HighsInt num_col = cols.size();
    HighsInt first = 0;
    double largest = -1.0;
    for (HighsInt k = 0; k == 0 || k + set.type <= num_col; ++k) {
      double sum = 0.0;
      for (HighsInt i = k; i != std::min(k + set.type, num_col); ++i)
        sum += std::fabs(col_value[cols[i]]);
      if (sum <= largest) continue;
      largest = sum;
      first = k;
    }
    for (HighsInt k = 0; k != num_col; ++k) {
      if (k >= first && k < first + set.type) continue;
      const HighsInt col = cols[k];
      const std::pair<double, double> bounds = range(user_lp, col);
      const double zero = std::min(std::max(0.0, bounds.first), bounds.second);
      if (isNonzero(zero)) return false;
      fixed.col_lower_[col] = fixed.col_upper_[col] = zero;
    }
  }
  Highs solver;
  solver.setOptionValue("output_flag", false);
  solver.setOptionValue("solver", kSimplexString);
  solver.setOptionValue("time_limit", time_limit);
  solver.setOptionValue("primal_feasibility_tolerance",
                        options.mip_feasibility_tolerance);
  if (solver.passModel(std::move(fixed)) == HighsStatus::kError ||
      solver.run() != HighsStatus::kOk ||
      solver.getModelStatus() != HighsModelStatus::kOptimal)
    return false;
  solution.col_value = solver.getSolution().col_value;
  return true;
}

// Gives the user's callback back, and leaves only the user's columns and rows
// in the solutions, once it goes out of scope. The callback can throw
struct UserView {
  HighsCallback& callback;
  std::vector<HighsObjectiveSolution>& saved;
  HighsSolution& solution;
  const size_t num_col;
  const size_t num_row;
  HighsCallbackFunctionType user_callback;

  ~UserView() {
    // Can't throw, unlike a copy
    callback.user_callback.swap(user_callback);
    keepUserCols(solution.col_value);
    if (solution.row_value.size() > num_row) solution.row_value.resize(num_row);
    for (HighsObjectiveSolution& one : saved) keepUserCols(one.col_value);
  }
  void keepUserCols(std::vector<double>& col_value) const {
    if (col_value.size() > num_col) col_value.resize(num_col);
  }
};

}  // namespace

HighsStatus solveMipWithSpecialConstraints(HighsMipSolverObject& solver_object,
                                           const std::string& message,
                                           const HighsMipSolve solve) {
  const HighsLp& user_lp = solver_object.lp_;
  HighsOptions& options = solver_object.options_;
  HighsInfo& info = solver_object.highs_info_;
  HighsSolution& solution = solver_object.solution_;
  HighsCallback& callback = solver_object.callback_;
  const HighsLogOptions& log_options = options.log_options;
  PlainModel plain(user_lp, options.mip_feasibility_tolerance);
  std::string error;
  if (!plain.build(error)) {
    highsLogUser(log_options, HighsLogType::kError,
                 "Can't solve the model: %s\n", error.c_str());
    solution.clear();
    solver_object.model_status_ = HighsModelStatus::kModelError;
    return HighsStatus::kError;
  }
  highsLogUser(log_options, HighsLogType::kInfo,
               "Writing %d special ordered sets and %d indicator constraints "
               "with %d more binary columns and %d more rows\n",
               int(user_lp.sos_.size()), int(user_lp.indicators_.size()),
               int(plain.lp.num_col_ - user_lp.num_col_),
               int(plain.lp.num_row_ - user_lp.num_row_));
  // Its file would have the binary columns, and no names
  HighsUndoStack options_undo;
  if (!options.mip_improving_solution_file.empty()) {
    highsLogUser(log_options, HighsLogType::kWarning,
                 "mip_improving_solution_file is ignored for a model with "
                 "special ordered sets or indicator constraints\n");
    options_undo.set(options.mip_improving_solution_file, std::string());
  }

  HighsStatus status;
  {
    UserView user{callback,
                  solver_object.saved_objective_and_solution_,
                  solution,
                  static_cast<size_t>(user_lp.num_col_),
                  static_cast<size_t>(user_lp.num_row_),
                  callback.user_callback};
    if (solution.value_valid) {
      plain.addNewValues(solution.col_value);
      plain.lp.a_matrix_.productQuad(solution.row_value, solution.col_value);
    }

    // The user only sees columns of the model
    if (user.user_callback) {
      if (callback.active[kCallbackMipGetCutPool])
        highsLogUser(log_options, HighsLogType::kWarning,
                     "The cut pool is not reported, because its cuts can have "
                     "columns that aren't in the model\n");
      callback.user_callback = [&](int type, const std::string& text,
                                   const HighsCallbackOutput* data_out,
                                   HighsCallbackInput* data_in, void* data) {
        if (type == kCallbackMipGetCutPool) return;
        user.keepUserCols(callback.data_out.mip_solution);
        user.user_callback(type, text, data_out, data_in, data);
        if (type == kCallbackMipUserSolution && data_in->user_has_solution)
          plain.addNewValues(data_in->user_solution);
      };
    }
    HighsMipSolverObject plain_object(
        plain.lp, solution, solver_object.saved_objective_and_solution_, info,
        callback, options, solver_object.timer_);
    plain_object.setProfiling(solver_object.profiling_);
    status = solve(plain_object, message);
    solver_object.model_status_ = plain_object.model_status_;
  }
  if (!solution.value_valid) return status;

  // A column that a set leaves at zero can be off by the tolerance. Make it
  // zero if the rows still hold then. Nobody can say whether lazy rows do
  const double tolerance = options.mip_feasibility_tolerance;
  const bool lazy = callback.callbackActive(kCallbackMipDefineLazyConstraints);
  HighsLp in_force = withRowsInForce(user_lp, solution.col_value);
  auto setsAndRowsHold = [&]() {
    std::vector<double> at_zero_value = solution.col_value;
    std::vector<HighsInt> at_zero;
    bool sets_hold = true;
    for (const HighsSos& set : user_lp.sos_)
      sets_hold = columnsAtZero(set, solution.col_value, at_zero) && sets_hold;
    for (const HighsInt col : at_zero) at_zero_value[col] = 0.0;
    if (sets_hold && !lazy &&
        satisfiesRows(in_force, tolerance, at_zero_value, solution.row_value)) {
      solution.col_value = std::move(at_zero_value);
      return true;
    }
    return satisfiesRows(in_force, tolerance, solution.col_value,
                         solution.row_value) &&
           sets_hold;
  };
  bool holds = setsAndRowsHold();
  bool repaired = false;
  if (!holds && !lazy) {
    // A binary was off by the tolerance, and so a constraint by more
    HighsSolution exact = solution;
    const double time_limit =
        std::max(options.time_limit - solver_object.timer_.read(), 0.1);
    if (solveWithSameChoices(user_lp, options, time_limit, solution.col_value,
                             exact)) {
      std::swap(solution, exact);
      in_force = withRowsInForce(user_lp, solution.col_value);
      const double sense = double(user_lp.sense_);
      const double old_objective =
          sense * user_lp.objectiveValue(exact.col_value);
      const double objective =
          sense * user_lp.objectiveValue(solution.col_value);
      // It has to be as good as the status says
      const HighsModelStatus model_status = solver_object.model_status_;
      const bool good_enough =
          model_status == HighsModelStatus::kOptimal
              ? objective - old_objective <=
                    tolerance * std::max(1.0, std::fabs(old_objective))
          : model_status == HighsModelStatus::kObjectiveTarget
              ? objective < sense * options.objective_target
              : true;
      holds = setsAndRowsHold() && good_enough;
      repaired = holds;
      if (!holds) {
        std::swap(solution, exact);
        in_force = withRowsInForce(user_lp, solution.col_value);
      }
    }
  }
  info.objective_function_value = user_lp.objectiveValue(solution.col_value);
  if (repaired) {
    const double primal = std::fabs(info.objective_function_value);
    const double gap =
        std::fabs(info.objective_function_value - info.mip_dual_bound);
    info.mip_gap = primal > 0 ? gap / primal : gap > 0 ? kHighsInf : 0.0;
  }
  const double max_integrality_violation = info.max_integrality_violation;
  options_undo.set(options.primal_feasibility_tolerance, tolerance);
  getLpKktFailures(options, in_force, solution, HighsBasis(), info);
  options_undo.reset();
  info.max_integrality_violation = max_integrality_violation;
  if (!holds) {
    highsLogUser(log_options, HighsLogType::kError,
                 "The solution violates a special ordered set or an indicator "
                 "constraint, as a binary can be off by the tolerance. Tighter "
                 "bounds can prevent that\n");
    info.primal_solution_status = kSolutionStatusInfeasible;
    solver_object.model_status_ = HighsModelStatus::kSolveError;
    return HighsStatus::kError;
  }
  return status;
}
