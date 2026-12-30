/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsLpProof.h
 * @brief What multipliers of the rows prove about an LP, whatever solver they
 * come from
 *
 * For any row multipliers y, with d = c - A'y,
 *   offset + sum_i min(y_i r_i) + sum_j min(d_j x_j)
 * over the row sides and column bounds is a lower bound on the optimum of an LP
 * in min-form. With zero costs and no offset it is at most zero if the LP has a
 * point, so a positive one proves that it has none.
 *
 * Three errors can make this too good:
 *
 * - Rounding here. The sum is compensated, so what it loses is a few units of
 *   rounding of the sizes of its terms. The error of a computed d_j is larger
 *   when its terms cancel: up to (terms + 1) units of |c_j| + sum_i |a_ij y_i|,
 *   and a bound of x_j multiplies it. Whatever the sign of the error, it costs
 *   no more than that times the larger bound. The bound has paid for this.
 * - A d_j of the wrong sign on a column without a bound. No finite price covers
 *   it, and no tolerance forgives it: even 1e-13 can be the truth, and the
 * column may move by 1e13. So nothing is proven if rounding leaves the sign of
 * a d_j open that such a column needs. That of a basic column always is open,
 * since the exact multipliers of the basis make its d_j zero. The multipliers
 * have to be refined then, until they miss that by an error of the second
 * order.
 * - Rounding in the LP itself. A solution of the MIP can miss a side of a row,
 *   or a bound of a continuous column, by a small move. Its multiplier is the
 *   price of that. The multipliers are huge if the basis is nearly singular,
 *   and then an LP can exclude a point that misses each row by much less than
 *   any tolerance. This is the charge. It is kept apart, because it matters in
 *   another way for each use.
 *
 * The status, the objective and the duals of an LP solver can be off by any
 * amount at such a basis. So a node of the MIP is closed only by a bound that
 * comes from here.
 */
#ifndef HIGHS_MIP_LP_PROOF_H_
#define HIGHS_MIP_LP_PROOF_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "lp_data/HighsLp.h"
#include "util/HighsCDouble.h"

struct HighsLpProof {
  double bound = -kHighsInf;  // -infinity without a proof
  double charge = 0;
  double rounding = 0;  // what the bound has paid for rounding here

  // The bound that a node of the MIP may keep. The charge counts in full if it
  // is more than the part of the objective that does not matter. A smaller one
  // is left out, or no node would close whose LP ends at the objective of the
  // incumbent. The bound of the tree is the least one of its leaves, so what is
  // left out does not add up: the tree is off by at most `negligible`, however
  // many nodes it has
  double lowerBound(const double negligible) const {
    return charge <= negligible ? bound : bound - charge;
  }
};

// Whether a ray shows that an LP has no point, although a solution of the MIP
// can miss a bound by the tolerance. The ray is in units of its infeasible
// basic variable
inline bool provesInfeasible(const HighsLpProof& proof,
                             const double tolerance) {
  return proof.bound > std::max(tolerance, proof.charge);
}

// Whether no solution of the MIP is between the sides of this row, although
// each of them can be missed by move and by the tolerance
inline bool sidesExclude(const double lower, const double upper,
                         const double move, const double tolerance) {
  return lower - upper > tolerance + 2 * move;
}

// The bounds of the columns that a proof can use, and how far a solution of the
// MIP can miss each of them. The errors of the coefficients of a column count
// over its range. The moves of the rows cover them if the MIP bounds it, and
// then `size` is zero. For any other column it is that of proofSize()
struct HighsLpProofColumns {
  const double* lower;
  const double* upper;
  const double* lower_move;
  const double* upper_move;
  const double* size;
};

// How far from zero a column can be that the moves of the rows leave out. Its
// bounds here say so, such as those of a node. If it lacks one, then that isn't
// known, and its value in the LP stands in
inline double proofSize(const double lower, const double upper,
                        const double value) {
  const double size = std::max(std::fabs(lower), std::fabs(upper));
  return size < kHighsInf ? size : std::fabs(value);
}

// The terms of the bound and the charge
class HighsLpProofSum {
 public:
  // Columns are added in blocks of at most this many. The terms of a block are
  // worked out side by side, in a loop without branches that the compiler
  // vectorises. Their sum is still taken term by term
  static constexpr HighsInt kBlock = 64;
  // A little more than 2^-53, by which a double is off at most
  static constexpr double kRounding = 1.2e-16;
  // An error of the second order, as a part of one of the first. That is what a
  // d_j can miss zero by after a refinement in extended precision. If its terms
  // add up to s, a column would have to move by 1e25 / s to gain one from it
  static constexpr double kSecondOrder = 1e-9;

  explicit HighsLpProofSum(const double offset)
      : sum_(offset), magnitude_(std::fabs(offset)) {}

  // move is how far a solution of the MIP can miss a side. Returns the
  // multiplier that counts, with which the reduced costs have to be computed:
  // it is zero on an infinite side. The product is exact if Real is
  // HighsCDouble
  template <typename Real = double>
  double addRow(const double multiplier, const double lower, const double upper,
                const double move) {
    if (multiplier == 0) return 0;
    const double side = multiplier > 0 ? lower : upper;
    if (std::fabs(side) >= kHighsInf) return 0;
    add(static_cast<Real>(multiplier) * side);
    charge_ += std::fabs(multiplier) * move;
    return multiplier;
  }

  // For num columns, from column `from` on: where their entries start, the
  // reduced costs d, and spread as |c_j| + sum_i |a_ij y_i|
  void addColumns(const HighsInt num, const HighsInt* start, const double* d,
                  const double* spread, const HighsLpProofColumns& columns,
                  const HighsInt from) {
    const double* lower = columns.lower + from;
    const double* upper = columns.upper + from;
    const double* lower_move = columns.lower_move + from;
    const double* upper_move = columns.upper_move + from;
    const double* size = columns.size + from;
    double term[kBlock];
    double rounded[kBlock];
    double charge[kBlock];
    uint64_t endless = 0;
    for (HighsInt k = 0; k < num; k++) {
      const double error = reducedCostError(start[k + 1] - start[k], spread[k]);
      const bool has_lower = !(lower[k] <= -kHighsInf);
      const bool has_upper = !(upper[k] >= kHighsInf);
      const double low = has_lower ? lower[k] : 0;
      const double up = has_upper ? upper[k] : 0;
      const double low_size = std::fabs(low);
      const double up_size = std::fabs(up);
      term[k] = d[k] * (d[k] > 0 ? low : up);
      rounded[k] = error * (low_size < up_size ? up_size : low_size);
      charge[k] = std::fabs(d[k]) * (d[k] > 0 ? lower_move[k] : upper_move[k]) +
                  kRounding * spread[k] * size[k];
      // As masks of the width of a double, which can be joined for several
      // columns at once
      endless |= mask(!has_lower & (d[k] > -error)) |
                 mask(!has_upper & (d[k] < error));
    }
    // A d_j that is infinite or NaN spoils the sum
    for (HighsInt k = 0; k < num; k++) {
      add(term[k]);
      rounded_ += rounded[k];
      charge_ += charge[k];
    }
    endless_ |= endless;
  }

  // The same for reduced costs that are exact for these multipliers. One that
  // is zero for exact multipliers can still have an error of the second order
  void addColumns(const HighsInt num, const HighsInt* start,
                  const HighsCDouble* d, const double* spread,
                  const HighsLpProofColumns& columns, const HighsInt from) {
    for (HighsInt k = 0; k < num; k++) {
      const HighsInt j = from + k;
      const double value = static_cast<double>(d[k]);
      charge_ += kRounding * spread[k] * columns.size[j];
      const double side = value > 0 ? columns.lower[j] : columns.upper[j];
      if (std::fabs(side) < kHighsInf) {
        add(d[k] * side);
        charge_ += std::fabs(value) *
                   (value > 0 ? columns.lower_move[j] : columns.upper_move[j]);
        continue;
      }
      if (!(std::fabs(value) <=
            kSecondOrder *
                reducedCostError(start[k + 1] - start[k], spread[k])))
        endless_ = 1;
    }
  }

  // Written so that a NaN proves nothing
  HighsLpProof proof() const {
    HighsLpProof proof;
    const double rounding =
        1e-15 * std::max(magnitude_, std::fabs(sum())) + rounded_;
    const double bound = sum() - rounding;
    // Without a proof there is no charge either: -infinity minus NaN is NaN
    if (endless_ || !std::isfinite(bound) || !std::isfinite(charge_))
      return proof;
    proof.bound = bound;
    proof.charge = charge_;
    proof.rounding = rounding;
    return proof;
  }

  // The sum of the terms as it is, and that of their sizes
  double sum() const { return sum_ + lost_; }
  double magnitude() const { return magnitude_; }

  // Of a computed d_j: up to a unit of rounding, 1.11e-16, of its spread for
  // each operation
  static double reducedCostError(const HighsInt num_term, const double spread) {
    return kRounding * (num_term + 2) * spread;
  }

  // As wide as a double, so that a loop over doubles can still be vectorised
  static uint64_t mask(const bool test) { return test ? ~uint64_t{0} : 0; }

 private:
  double sum_;
  double lost_ = 0;  // by the additions
  double magnitude_;
  double rounded_ = 0;  // the errors of the d_j, times the bounds
  double charge_ = 0;
  uint64_t endless_ = 0;  // whether a d_j can need a bound that is not there

  void add(const double term) {
    // Exact, whichever of the two is larger
    const double sum = sum_ + term;
    const double moved = sum - sum_;
    lost_ += (sum_ - (sum - moved)) + (term - moved);
    sum_ = sum;
    magnitude_ += std::fabs(term);
  }

  void add(const HighsCDouble& term) {
    const double rounded = static_cast<double>(term);
    const double magnitude = magnitude_ + 1e-15 * std::fabs(rounded);
    add(rounded);
    lost_ += static_cast<double>(term - rounded);
    magnitude_ = magnitude;
  }
};

// What the multipliers y of the rows prove about a column-wise LP with these
// bounds of its columns. The costs are null for a ray. A solution of the MIP
// can miss a side of each row by row_move. With HighsCDouble for Real, a proof
// is lost only to the rounding errors of the multipliers. The part of them that
// a double doesn't hold can be passed as rest, and an activity that stands in
// for an infinite side of a row in row_values. That is infinite for a row
// without one. value_rest is what the coefficients of the LP lack of those that
// the proof is about. All reduced costs go to col_dual, if it is given
template <typename Real>
HighsLpProof proveLp(const HighsLp& lp, std::vector<double> y,
                     const double* cost, const double* row_move,
                     const HighsLpProofColumns& columns,
                     std::vector<double> rest = {},
                     const std::vector<double>& row_values = {},
                     const std::vector<double>& value_rest = {},
                     double* col_dual = nullptr) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  HighsLpProofSum sum(cost ? lp.offset_ : 0);
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    double side = y[i] > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
    if (std::fabs(side) >= kHighsInf && !row_values.empty())
      side = row_values[i];
    y[i] = sum.addRow<Real>(y[i], side, side, row_move[i]);
    if (rest.empty()) continue;
    rest[i] = y[i] == 0 ? 0 : sum.addRow<Real>(rest[i], side, side, 0);
  }
  Real d[HighsLpProofSum::kBlock];
  double spread[HighsLpProofSum::kBlock];
  for (HighsInt from = 0; from < lp.num_col_; from += HighsLpProofSum::kBlock) {
    const HighsInt left = lp.num_col_ - from;
    const HighsInt num =
        left < HighsLpProofSum::kBlock ? left : HighsLpProofSum::kBlock;
    for (HighsInt k = 0; k != num; ++k) {
      const HighsInt j = from + k;
      d[k] = 0.0;
      spread[k] = 0.0;
      // Such as a binary column that is fixed
      if (!col_dual && columns.lower[j] == 0 && columns.upper[j] == 0 &&
          columns.lower_move[j] == 0 && columns.upper_move[j] == 0)
        continue;
      Real reduced_cost = cost ? cost[j] : 0.0;
      double size = std::fabs(static_cast<double>(reduced_cost));
      for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el) {
        const double multiplier = y[matrix.index_[el]];
        if (multiplier == 0) continue;
        const Real term = static_cast<Real>(matrix.value_[el]) * multiplier;
        reduced_cost -= term;
        if (!rest.empty())
          reduced_cost -=
              static_cast<Real>(matrix.value_[el]) * rest[matrix.index_[el]];
        size += std::fabs(static_cast<double>(term));
      }
      if (!value_rest.empty())
        for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el)
          reduced_cost -=
              static_cast<Real>(value_rest[el]) * y[matrix.index_[el]];
      d[k] = reduced_cost;
      spread[k] = size;
      if (col_dual) col_dual[j] = static_cast<double>(reduced_cost);
    }
    sum.addColumns(num, matrix.start_.data() + from, d, spread, columns, from);
  }
  return sum.proof();
}

// Whether the sum of these products is zero, without any rounding. The sum is
// kept as doubles whose digits don't overlap, so it is zero if none is left. A
// HighsCDouble holds the sum and the product of two doubles exactly
inline bool isExactlyZero(
    const std::vector<std::pair<double, double>>& products) {
  std::vector<double> parts;
  auto add = [&](double value) {
    size_t num = 0;
    for (const double part : parts) {
      const HighsCDouble sum = HighsCDouble(value) + part;
      value = static_cast<double>(sum);
      const double error = static_cast<double>(sum - value);
      if (error != 0.0) parts[num++] = error;
    }
    parts.resize(num);
    if (value != 0.0) parts.push_back(value);
  };
  for (const std::pair<double, double>& factors : products) {
    if (factors.first == 0.0 || factors.second == 0.0) continue;
    const HighsCDouble product = HighsCDouble(factors.first) * factors.second;
    const double rounded = static_cast<double>(product);
    // The error of a product near the smallest double is not a double. That of
    // a larger one is at least the product times the squared precision
    if (std::fabs(rounded) * kHighsMacheps * kHighsMacheps <
        std::numeric_limits<double>::min())
      return false;
    add(rounded);
    add(static_cast<double>(product - rounded));
  }
  return parts.empty();
}

// The smallest whole number that makes this value a whole number too, up to the
// error, by its continued fraction. One if the value is a double, and infinite
// if the number wouldn't be exact as a double
inline double denominatorOf(const HighsCDouble& value, const double error) {
  auto misses = [&](const HighsCDouble& number, const double room) {
    return std::fabs(static_cast<double>(number)) > room;
  };
  if (!misses(value - static_cast<double>(value), error)) return 1.0;
  const double largest = 1.0 / kHighsMacheps;
  double last = 0.0;
  double number = 1.0;
  HighsCDouble rest = value - floor(value);
  while (static_cast<double>(rest) > 0.0) {
    rest = 1.0 / rest;
    const double next = static_cast<double>(floor(rest)) * number + last;
    if (!(next <= largest)) break;
    last = number;
    number = next;
    const HighsCDouble product = value * number;
    if (!misses(product - round(product), error * number)) return number;
    rest -= floor(rest);
  }
  return kHighsInf;
}

// What a proof has to pay because a column without a bound needs a reduced cost
// of exactly zero, or of one sign, and the multipliers y + rest only come near
// that. However small its reduced cost is, the column can lie so far out that
// the product counts. So the proof is about other multipliers, for which those
// reduced costs are zero. They exist if the rows that can take the step to them
// have a nonsingular matrix in these columns, and an approximate inverse shows
// that and bounds the step. A column that is a sum of multiples of the others
// needs no row of its own, because its reduced cost is that sum of theirs.
// Infinite if no such rows are found. The arguments are those of proveLp(), and
// precision is the relative error of a sum of products in HighsCDouble
inline double priceOfExactMultipliers(
    const HighsLp& lp, const std::vector<double>& y,
    const std::vector<double>& rest, const double* cost, const double* row_move,
    const HighsLpProofColumns& columns, const std::vector<double>& value_rest,
    const double precision) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  auto coefficient = [&](const HighsInt el) {
    HighsCDouble value = matrix.value_[el];
    if (!value_rest.empty()) value += value_rest[el];
    return value;
  };
  auto absolute = [](const HighsCDouble& value) {
    return std::fabs(static_cast<double>(value));
  };
  // The side that a multiplier takes, and zero for one that takes none
  auto side = [&](const HighsInt row) {
    return y[row] > 0 ? lp.row_lower_[row] : lp.row_upper_[row];
  };
  std::vector<bool> counts(lp.num_row_);
  double largest = 0.0;
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    counts[i] = y[i] != 0 && std::fabs(side(i)) < kHighsInf;
    if (counts[i]) largest = std::max(largest, std::fabs(y[i]));
  }
  if (largest == 0.0) largest = 1.0;

  std::vector<HighsCDouble> dual(lp.num_col_);
  std::vector<double> spread(lp.num_col_);
  std::vector<double> error(lp.num_col_);
  std::vector<std::pair<double, double>> products;
  for (HighsInt j = 0; j != lp.num_col_; ++j) {
    dual[j] = cost ? cost[j] : 0.0;
    spread[j] = absolute(dual[j]);
    HighsInt num_term = 2;
    bool is_known = true;
    products.assign(1, {cost ? cost[j] : 0.0, 1.0});
    for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el) {
      const HighsInt row = matrix.index_[el];
      if (!counts[row]) continue;
      // What a coefficient lacks is rounded as well
      if (!value_rest.empty() && value_rest[el] != 0.0) is_known = false;
      products.emplace_back(matrix.value_[el], -y[row]);
      if (!rest.empty()) products.emplace_back(matrix.value_[el], -rest[row]);
      HighsCDouble multiplier = y[row];
      if (!rest.empty()) multiplier += rest[row];
      const HighsCDouble term = coefficient(el) * multiplier;
      dual[j] -= term;
      spread[j] += absolute(term);
      ++num_term;
    }
    error[j] = precision * num_term * spread[j];
    // A column that has its zero already needs no step
    if (is_known && absolute(dual[j]) <= error[j] && isExactlyZero(products)) {
      dual[j] = 0.0;
      error[j] = 0.0;
    }
  }

  // The columns that need a zero. A step can also spoil the sign of others
  std::vector<double> step(lp.num_row_);
  std::vector<double> change(lp.num_col_);
  std::vector<bool> is_zero(lp.num_col_);
  std::vector<HighsInt> cols;
  while (true) {
    const size_t num_before = cols.size();
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      if (is_zero[j]) continue;
      const double value = static_cast<double>(dual[j]);
      const double room = error[j] + change[j];
      if ((columns.lower[j] == -kHighsInf && value > -room &&
           room + value > 0) ||
          (columns.upper[j] == kHighsInf && value < room && room - value > 0)) {
        is_zero[j] = true;
        cols.push_back(j);
      }
    }
    if (cols.size() == num_before) break;

    // Gauss-Jordan elimination of the transposed matrix in these columns, with
    // the largest pivot of all rows that can take a step. That is each
    // equation, and any other row as long as its multiplier keeps its sign. A
    // unit of a row is what its multiplier can move by, and one of a column is
    // the spread of its reduced cost. The inverse is dense, and must not have
    // more numbers than the model
    size_t dim = cols.size();
    if (dim * dim >
        2 * matrix.value_.size() + 3 * lp.num_col_ + 2 * lp.num_row_)
      return kHighsInf;
    std::vector<HighsInt> rows;
    std::vector<HighsInt> place(lp.num_row_, -1);
    std::vector<double> unit;
    for (const HighsInt j : cols)
      for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el) {
        const HighsInt row = matrix.index_[el];
        const bool is_equation = lp.row_lower_[row] == lp.row_upper_[row];
        if (place[row] != -1 || matrix.value_[el] == 0.0 ||
            (!is_equation && !counts[row]))
          continue;
        place[row] = static_cast<HighsInt>(rows.size());
        rows.push_back(row);
        unit.push_back(is_equation ? largest : std::fabs(y[row]));
      }
    const size_t num_row = rows.size();
    auto scale = [&](const size_t k) {
      return spread[cols[k]] == 0.0 ? 1.0 : spread[cols[k]];
    };
    std::vector<HighsCDouble> system(dim * num_row, 0.0);
    for (size_t k = 0; k != dim; ++k)
      for (HighsInt el = matrix.start_[cols[k]];
           el != matrix.start_[cols[k] + 1]; ++el) {
        const HighsInt i = place[matrix.index_[el]];
        if (i != -1)
          system[k * num_row + i] = coefficient(el) * unit[i] / scale(k);
      }
    std::vector<HighsCDouble> left = system;
    std::vector<HighsCDouble> inverse(dim * dim, 0.0);
    for (size_t k = 0; k != dim; ++k) inverse[k * dim + k] = 1.0;
    std::vector<size_t> pivot_col(dim);
    std::vector<bool> has_pivot(dim);
    // Whether column k is exactly a sum of multiples of those with a pivot, in
    // the cost and in each of the rows, as the elimination says. A factor like
    // 15/7 is no double, so all are multiplied by their common denominator
    auto isSumOfOthers = [&](const size_t k) {
      double size = 0.0;
      for (size_t i = 0; i != dim; ++i) size += absolute(inverse[k * dim + i]);
      const double room = precision * (dim + 2) * size;
      std::vector<HighsCDouble> factor(dim, 0.0);
      double multiple = 1.0;
      for (size_t i = 0; i != dim; ++i) {
        if (absolute(inverse[k * dim + i]) <= room) continue;
        const double ratio = scale(k) / scale(i);
        factor[i] = inverse[k * dim + i] * scale(k) / scale(i);
        multiple *=
            denominatorOf(factor[i] * multiple, room * ratio * multiple);
        if (!(multiple <= 1.0 / kHighsMacheps)) return false;
      }
      std::vector<std::vector<std::pair<double, double>>> terms(num_row + 1);
      for (size_t i = 0; i != dim; ++i) {
        const double whole = static_cast<double>(factor[i] * multiple);
        if (whole == 0.0) continue;
        const HighsInt col = cols[i];
        terms[num_row].emplace_back(cost ? cost[col] : 0.0, whole);
        for (HighsInt el = matrix.start_[col]; el != matrix.start_[col + 1];
             ++el) {
          const HighsInt row = place[matrix.index_[el]];
          if (row == -1) continue;
          // What a coefficient lacks is rounded as well
          if (!value_rest.empty() && value_rest[el] != 0.0) return false;
          terms[row].emplace_back(matrix.value_[el], whole);
        }
      }
      return std::all_of(terms.begin(), terms.end(), isExactlyZero);
    };
    for (size_t step_num = 0; step_num != dim; ++step_num) {
      size_t best = 0;
      size_t best_col = 0;
      double best_value = 0.0;
      for (size_t k = 0; k != dim; ++k)
        for (size_t i = 0; !has_pivot[k] && i != num_row; ++i)
          if (absolute(left[k * num_row + i]) > best_value) {
            best_value = absolute(left[k * num_row + i]);
            best = k;
            best_col = i;
          }
      // If only rounding errors are left, the other columns need to be sums
      double size = 0.0;
      for (size_t i = 0; i != dim; ++i)
        size += absolute(inverse[best * dim + i]);
      if (best_value <= precision * (dim + 2) * size) {
        for (size_t k = 0; k != dim; ++k)
          if (!has_pivot[k] && !isSumOfOthers(k)) return kHighsInf;
        break;
      }
      has_pivot[best] = true;
      pivot_col[best] = best_col;
      const HighsCDouble pivot = left[best * num_row + best_col];
      for (size_t i = 0; i != num_row; ++i) left[best * num_row + i] /= pivot;
      for (size_t i = 0; i != dim; ++i) inverse[best * dim + i] /= pivot;
      for (size_t k = 0; k != dim; ++k) {
        const HighsCDouble factor = left[k * num_row + best_col];
        if (k == best || static_cast<double>(factor) == 0.0) continue;
        for (size_t i = 0; i != num_row; ++i) {
          left[k * num_row + i] -= factor * left[best * num_row + i];
          left[k * num_row + i].renormalize();
        }
        for (size_t i = 0; i != dim; ++i) {
          inverse[k * dim + i] -= factor * inverse[best * dim + i];
          inverse[k * dim + i].renormalize();
        }
      }
    }

    // From here on without the sums
    std::vector<size_t> kept;
    for (size_t k = 0; k != dim; ++k)
      if (has_pivot[k]) kept.push_back(k);
    const size_t old_dim = dim;
    dim = kept.size();
    for (size_t k = 0; k != dim; ++k) {
      for (size_t i = 0; i != dim; ++i)
        inverse[k * dim + i] = inverse[kept[k] * old_dim + kept[i]];
      for (size_t i = 0; i != num_row; ++i)
        system[k * num_row + i] = system[kept[k] * num_row + i];
      pivot_col[k] = pivot_col[kept[k]];
    }

    // How far the product of the two is from the unit matrix, at most. If that
    // is less than one, then the matrix has an inverse
    double miss = 0.0;
    double largest_step = 0.0;
    std::vector<double> first(dim);
    for (size_t k = 0; k != dim; ++k) {
      double row_miss = 0.0;
      for (size_t l = 0; l != dim; ++l) {
        HighsCDouble sum = k == l ? -1.0 : 0.0;
        double size = 1.0;
        for (size_t i = 0; i != dim; ++i) {
          const HighsCDouble term =
              inverse[k * dim + i] * system[i * num_row + pivot_col[l]];
          sum += term;
          size += absolute(term);
        }
        row_miss += absolute(sum) + precision * (dim + 2) * size;
      }
      miss = std::max(miss, row_miss);
      for (size_t i = 0; i != dim; ++i)
        first[k] += absolute(inverse[k * dim + i]) *
                    (absolute(dual[cols[kept[i]]]) + error[cols[kept[i]]]) /
                    scale(kept[i]);
      largest_step = std::max(largest_step, first[k]);
    }
    if (!(miss < 0.5)) return kHighsInf;
    std::fill(step.begin(), step.end(), 0.0);
    std::fill(change.begin(), change.end(), 0.0);
    for (size_t k = 0; k != dim; ++k) {
      const HighsInt row = rows[pivot_col[k]];
      // The factor is for the rounding of this sum of doubles
      step[row] = (1.0 + 1e-9) * unit[pivot_col[k]] *
                  (first[k] + 2.0 * miss * largest_step);
      if (!std::isfinite(step[row]) ||
          (lp.row_lower_[row] != lp.row_upper_[row] &&
           step[row] >= std::fabs(y[row])))
        return kHighsInf;
    }
    for (HighsInt j = 0; j != lp.num_col_; ++j)
      for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el)
        change[j] += std::fabs(matrix.value_[el]) * step[matrix.index_[el]];
  }

  double price = 0.0;
  for (HighsInt i = 0; i != lp.num_row_; ++i)
    if (step[i] != 0.0)
      price += step[i] * (std::fabs(side(i)) + row_move[i]);
  for (HighsInt j = 0; j != lp.num_col_; ++j) {
    const double moves = is_zero[j] ? absolute(dual[j]) + error[j] : change[j];
    if (moves == 0.0) continue;
    double reach = 0.0;
    for (const double bound : {columns.lower[j], columns.upper[j]})
      if (std::fabs(bound) < kHighsInf)
        reach = std::max(reach, std::fabs(bound));
    price += moves * reach;
  }
  return price;
}

// A weaker bound than that of proveLp, for much less work. Most proofs only
// have to reach a limit, and this one reaches it nearly always. It has a single
// price for all errors, a part of
//   size = |offset| + sum_j |c_j| B_j + sum_i |y_i| R_i
// with B_j the largest size that a bound of column j can have while the rows
// stay as they are, and R_i = |side_i| + sum_j |a_ij| B_j. That is at least the
// sum of the sizes of all terms. The parts are those of the worst case for all
// that the full proof pays and for all that the two can differ by, so this
// bound is never above that of the full proof. If a bound of a column is beyond
// B_j, or is not there at all, it proves nothing
class HighsLpQuickProof {
 public:
  // The bounds given here are those that stand in for infinite ones of the LP
  void setup(const HighsLp& lp, const double* lower, const double* upper) {
    const HighsSparseMatrix& matrix = lp.a_matrix_;
    assert(matrix.isColwise());
    largest_.resize(lp.num_col_);
    move_.assign(lp.num_col_, 0.0);
    row_size_.assign(lp.num_row_, 0.0);
    usable_ = true;
    HighsInt max_len = 0;
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      double size = std::max(std::fabs(lower[j]), std::fabs(upper[j]));
      for (const double bound : {lp.col_lower_[j], lp.col_upper_[j]})
        if (std::fabs(bound) < kHighsInf)
          size = std::max(size, std::fabs(bound));
      usable_ = usable_ && size < kHighsInf;
      if (!usable_) return;
      largest_[j] = size;
      for (HighsInt el = matrix.start_[j]; el != matrix.start_[j + 1]; ++el)
        row_size_[matrix.index_[el]] += std::fabs(matrix.value_[el]) * size;
      max_len = std::max(max_len, matrix.start_[j + 1] - matrix.start_[j]);
    }
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      for (const double side : {lp.row_lower_[i], lp.row_upper_[i]})
        if (std::fabs(side) < kHighsInf) row_size_[i] += std::fabs(side);
    // The full proof pays for the error of each reduced cost, and they can
    // differ by two such errors. Here a term goes through the sum over the
    // rows, or through that of its block and of the blocks. The rest is what
    // the full proof pays for its own sum
    const double num_add = lp.num_row_ + HighsLpProofSum::kBlock +
                           lp.num_col_ / HighsLpProofSum::kBlock + 2.0;
    error_ = 3 * HighsLpProofSum::kRounding * (max_len + 2.0 + num_add) + 2e-15;
    // For the sums of the charges and sizes, which have no terms that cancel
    growth_ = 1 + 1e-12 +
              4 * HighsLpProofSum::kRounding *
                  (static_cast<double>(lp.num_col_) + lp.num_row_ + max_len);
  }

  bool usable() const { return usable_; }
  double largest(const HighsInt col) const { return largest_[col]; }
  // The most by which a solution of the MIP can miss any bound of the column
  void setMove(const HighsInt col, const double move) { move_[col] = move; }
  // Makes the price of a row cover this move of its sides
  void coverMove(const HighsInt row, const double move) {
    row_size_[row] = std::max(row_size_[row], move / kCharge);
  }

  // Minus infinity without a proof. A NaN anywhere ends up in the bound or in
  // the charge
  double lowerBound(const HighsLp& lp, const double* lower, const double* upper,
                    const std::vector<double>& multipliers,
                    const double negligible) {
    if (!usable_) return -kHighsInf;
    y_.resize(lp.num_row_);
    double sum = lp.offset_;
    double size = std::fabs(lp.offset_);
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      // As in the full proof, a multiplier does not count on an infinite side
      const double multiplier = multipliers[i];
      const double side = multiplier > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
      y_[i] = 0.0;
      if (multiplier == 0 || std::fabs(side) >= kHighsInf) continue;
      y_[i] = multiplier;
      sum += multiplier * side;
      size += std::fabs(multiplier) * row_size_[i];
    }
    const double* y = y_.data();
    const HighsInt* start = lp.a_matrix_.start_.data();
    const HighsInt* index = lp.a_matrix_.index_.data();
    const double* value = lp.a_matrix_.value_.data();
    constexpr HighsInt kBlock = HighsLpProofSum::kBlock;
    double charge = 0.0;
    double d[kBlock];
    double term[kBlock];
    double term_size[kBlock];
    double term_charge[kBlock];
    for (HighsInt from = 0; from < lp.num_col_; from += kBlock) {
      const HighsInt left = lp.num_col_ - from;
      const HighsInt num = left < kBlock ? left : kBlock;
      const double* cost = lp.col_cost_.data() + from;
      const double* lp_lower = lp.col_lower_.data() + from;
      const double* lp_upper = lp.col_upper_.data() + from;
      const double* other_lower = lower + from;
      const double* other_upper = upper + from;
      const double* largest = largest_.data() + from;
      const double* move = move_.data() + from;
      for (HighsInt k = 0; k != num; ++k) {
        d[k] = 0.0;
        // Such as a binary column that is fixed
        if (lp_lower[k] == 0 && lp_upper[k] == 0 && move[k] == 0) continue;
        double reduced_cost = cost[k];
        for (HighsInt el = start[from + k]; el != start[from + k + 1]; ++el)
          reduced_cost -= value[el] * y[index[el]];
        d[k] = reduced_cost;
      }
      // Side by side, and then the sums
      uint64_t beyond = 0;
      for (HighsInt k = 0; k < num; ++k) {
        const double low =
            lp_lower[k] <= -kHighsInf ? other_lower[k] : lp_lower[k];
        const double up =
            lp_upper[k] >= kHighsInf ? other_upper[k] : lp_upper[k];
        term[k] = d[k] * (d[k] > 0 ? low : up);
        term_size[k] = std::fabs(cost[k]) * largest[k];
        term_charge[k] = std::fabs(d[k]) * move[k];
        beyond |= HighsLpProofSum::mask(!(std::fabs(low) <= largest[k])) |
                  HighsLpProofSum::mask(!(std::fabs(up) <= largest[k]));
      }
      if (beyond) return -kHighsInf;
      double block_sum = 0.0;
      for (HighsInt k = 0; k < num; ++k) {
        block_sum += term[k];
        size += term_size[k];
        charge += term_charge[k];
      }
      sum += block_sum;
    }
    size *= growth_;
    charge = growth_ * (charge + kCharge * size);
    const double bound = sum - error_ * size;
    if (!std::isfinite(bound) || !std::isfinite(charge)) return -kHighsInf;
    return charge <= negligible ? bound : bound - charge;
  }

 private:
  // The part of its size by which a side of a row can be off
  static constexpr double kCharge = 1e-15;
  std::vector<double> largest_;
  std::vector<double> move_;
  std::vector<double> row_size_;
  std::vector<double> y_;
  double error_ = 0;
  double growth_ = 1;
  bool usable_ = false;
};

// A point inside the dual of the LP of a model: multipliers of its rows with
// which each column that lacks a bound has a reduced cost of the sign that a
// proof needs. At a vertex many such columns can tie at zero, and then the
// rounding of the coefficients decides their signs. A short step towards this
// point gives them all their sign at once. The bound loses the length of the
// step times what it is above that of the point. So the step is one from
// refined multipliers, in extended precision, and no longer than those columns
// need. There is no such point if a column has no bound at all, or if columns
// can move without end at no cost
class HighsInnerDuals {
 public:
  bool sought = false;

  bool found() const { return !multipliers_.empty(); }

  // For an LP that starts with the rows of the model
  void setup(const HighsLp& lp, std::vector<double> multipliers) {
    multipliers_ = std::move(multipliers);
    multipliers_.resize(lp.num_row_);
    std::vector<double> rest(lp.num_row_);
    dropUnused(lp, multipliers_, rest);
    reduced_cost_.resize(lp.num_col_);
    double error;
    for (HighsInt j = 0; j != lp.num_col_; ++j)
      reduced_cost_[j] = reducedCost(lp, multipliers_, rest, j, error);
  }

  // Takes the shortest step after which no sign is wrong, from multipliers of
  // an LP that starts with the rows of the model. Its columns have the bounds
  // lower and upper, and rest is what a double doesn't hold of each multiplier.
  // Returns whether there is such a step. Multipliers that don't count in a
  // proof are dropped in any case
  bool stepInside(const HighsLp& lp, const double* lower, const double* upper,
                  std::vector<double>& multipliers,
                  std::vector<double>& rest) const {
    if (!found()) return false;
    dropUnused(lp, multipliers, rest);
    double step = 0;
    double longest = 1;
    for (HighsInt j = 0; j != lp.num_col_; ++j) {
      const bool has_lower = lower[j] > -kHighsInf;
      const bool has_upper = upper[j] < kHighsInf;
      if (has_lower && has_upper) continue;
      if (!has_lower && !has_upper) return false;
      const double sign = has_lower ? 1 : -1;
      double error;
      const double d = sign * reducedCost(lp, multipliers, rest, j, error);
      const double depth = sign * reduced_cost_[j];
      // A proof takes one of the second order for zero
      if (d < -HighsLpProofSum::kSecondOrder * error) {
        if (!(depth > 0)) return false;
        step = std::max(step, -d / depth);
      } else if (depth < 0) {
        // A multiplier that the point has dropped can leave it outside here
        const double room = std::max(d, 0.0);
        longest = std::min(longest, room / (room - depth));
      }
    }
    if (step == 0) return true;
    // One reduced cost would be zero but for rounding, so go twice as far
    step *= 2;
    if (!(step < longest)) return false;
    // A cut has a multiplier of zero in the point
    const HighsInt num_row = multipliers_.size();
    for (HighsInt i = 0; i != lp.num_row_; ++i) {
      HighsCDouble multiplier = HighsCDouble(multipliers[i]) + rest[i];
      multiplier += ((i < num_row ? multipliers_[i] : 0.0) - multiplier) * step;
      multipliers[i] = static_cast<double>(multiplier);
      rest[i] = static_cast<double>(multiplier - multipliers[i]);
    }
    return true;
  }

  // Worked out in extended precision. error is how far the rounding of the
  // coefficients can put it off
  static double reducedCost(const HighsLp& lp,
                            const std::vector<double>& multipliers,
                            const std::vector<double>& rest, const HighsInt col,
                            double& error) {
    const HighsSparseMatrix& matrix = lp.a_matrix_;
    assert(matrix.isColwise());
    HighsCDouble d = lp.col_cost_[col];
    double spread = std::fabs(lp.col_cost_[col]);
    const HighsInt start = matrix.start_[col];
    const HighsInt end = matrix.start_[col + 1];
    for (HighsInt el = start; el != end; ++el) {
      const HighsInt row = matrix.index_[el];
      const HighsCDouble coefficient = matrix.value_[el];
      d -= coefficient * multipliers[row];
      d -= coefficient * rest[row];
      spread += std::fabs(matrix.value_[el] * multipliers[row]);
    }
    error = HighsLpProofSum::reducedCostError(end - start, spread);
    return static_cast<double>(d);
  }

 private:
  std::vector<double> multipliers_;
  std::vector<double> reduced_cost_;

  // As in a proof, a multiplier does not count on an infinite side
  static void dropUnused(const HighsLp& lp, std::vector<double>& multipliers,
                         std::vector<double>& rest) {
    for (HighsInt i = 0; i != lp.num_row_; ++i)
      if (std::fabs(multipliers[i] > 0 ? lp.row_lower_[i] : lp.row_upper_[i]) >=
          kHighsInf)
        multipliers[i] = rest[i] = 0;
  }
};

#endif
