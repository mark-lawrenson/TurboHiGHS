/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsLpAggregator.h
 * @brief Class to aggregate rows of the LP
 *
 *
 */

#ifndef MIP_HIGHS_LP_AGGREGATOR_H_
#define MIP_HIGHS_LP_AGGREGATOR_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "util/HighsSparseVectorSum.h"

class HighsLpRelaxation;

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
class HighsLpAggregator {
 private:
  const HighsLpRelaxation& lprelaxation;

  HighsSparseVectorSum vectorsum;
  /// the most that the terms dropped since the last clear() can add to the
  /// right-hand side of the aggregation, and to that of its negation
  double dropped;
  double droppedNegated;
  /// the rows added since the last clear(), and their weights
  std::vector<std::pair<HighsInt, double>> rows;

 public:
  HighsLpAggregator(const HighsLpRelaxation& lprelaxation);

  /// follows the size of the LP, with an empty aggregation
  void reset();

  /// what is needed to get a current aggregation back
  struct Copy {
    std::vector<std::pair<HighsInt, double>> rows;
    std::vector<HighsInt> inds;
    double dropped;
    double droppedNegated;
  };
  Copy copy() const {
    return Copy{rows, vectorsum.nonzeroinds, dropped, droppedNegated};
  }

  /// takes the place of an empty aggregation
  void restore(const Copy& copy);

  /// add an LP row to the aggregation using the given weight
  void addRow(HighsInt row, double weight);

  /// returns the current aggregation of LP rows, or its negation, as an
  /// inequality with an upper side of rhs. The aggregation includes slack
  /// variables, so it is an equation with right hand side 0 until terms that
  /// are almost zero are dropped. rhs makes up for those.
  void getCurrentAggregation(std::vector<HighsInt>& inds,
                             std::vector<double>& vals, double& rhs,
                             bool negate);

  /// returns the rows of the current aggregation and their weights
  const std::vector<std::pair<HighsInt, double>>& getRows() const {
    return rows;
  }

  /// turns the current aggregation, as the last call gave it, into its negation
  void negateCurrentAggregation(std::vector<double>& vals, double& rhs) const {
    for (double& val : vals) val = -val;
    rhs = droppedNegated;
  }

  /// clear the current aggregation
  void clear();

  /// checks whether the current aggregation is empty
  bool isEmpty() { return vectorsum.nonzeroinds.empty(); }
};

#endif
