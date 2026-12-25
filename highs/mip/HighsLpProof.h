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
// over its range, and that is not known for a column that lacks a bound. Then
// `size` is that of its value in the LP, and zero for any other column
struct HighsLpProofColumns {
  const double* lower;
  const double* upper;
  const double* lower_move;
  const double* upper_move;
  const double* size;
};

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

 private:
  double sum_;
  double lost_ = 0;  // by the additions
  double magnitude_;
  double rounded_ = 0;  // the errors of the d_j, times the bounds
  double charge_ = 0;
  uint64_t endless_ = 0;  // whether a d_j can need a bound that is not there

  static uint64_t mask(const bool test) { return test ? ~uint64_t{0} : 0; }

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
// a double doesn't hold can be passed as rest
template <typename Real>
HighsLpProof proveLp(const HighsLp& lp, std::vector<double> y,
                     const double* cost, const double* row_move,
                     const HighsLpProofColumns& columns,
                     std::vector<double> rest = {}) {
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  HighsLpProofSum sum(cost ? lp.offset_ : 0);
  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    y[i] =
        sum.addRow<Real>(y[i], lp.row_lower_[i], lp.row_upper_[i], row_move[i]);
    if (rest.empty()) continue;
    const double side = y[i] > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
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
      if (columns.lower[j] == 0 && columns.upper[j] == 0 &&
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
      d[k] = reduced_cost;
      spread[k] = size;
    }
    sum.addColumns(num, matrix.start_.data() + from, d, spread, columns, from);
  }
  return sum.proof();
}

#endif
