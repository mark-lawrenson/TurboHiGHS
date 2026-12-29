/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsSubtourSeparator.h
 * @brief Subtour rows for tours and routes that the model orders by times
 */

#ifndef MIP_HIGHS_SUBTOUR_SEPARATOR_H_
#define MIP_HIGHS_SUBTOUR_SEPARATOR_H_

#include <vector>

#include "mip/HighsSeparator.h"

/// Models of tours and vehicle routes often order the places by times: a
/// binary y switches on t_j >= t_i + w, w > 0, through a big-M (Miller, Tucker
/// and Zemlin). The chosen arcs then form no cycle. If at most one of them
/// enters each place, a set S of places holds at most |S| - 1 of them, and this
/// says far more to the LP than the big-M rows.
///
/// A place is one time, or several of which one at most is used, such as the
/// arrivals of the vehicles that could serve a customer. An at-most-one row
/// shows this if it holds disjoint sets of binaries, one for each time, that
/// bound the binaries into and out of it. A set of binaries is bounded by any
/// set it is part of, and by the other side of an equation that balances such
/// a set (what comes in goes out).
///
/// The structure is looked for once, on the presolved model. The sets come from
/// minimum cuts. Nothing happens if no strong component of the arcs has three
/// places.
class HighsSubtourSeparator : public HighsSeparator {
 public:
  HighsSubtourSeparator(const HighsMipSolver& mipsolver)
      : HighsSeparator(mipsolver, kSubtourSepaString) {}

  bool separateFirst(const HighsLpRelaxation& lpRelaxation,
                     HighsCutPool& cutpool) override;

 private:
  // y = 1 puts one place before another. At most one arc with y = 1 enters a
  // place. Where this holds for the arcs that leave, all arcs are turned round
  struct Arc {
    HighsInt tail;
    HighsInt head;
    HighsInt col;
  };

  void detect(const HighsMipSolver& mipsolver);

  bool detected = false;
  HighsInt numPlaces = 0;  // 0 if there is no such structure
  std::vector<Arc> arcs;   // sorted by tail, head and column
  HighsInt rotation = 0;
};

#endif
