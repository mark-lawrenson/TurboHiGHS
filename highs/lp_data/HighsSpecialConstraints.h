/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsSpecialConstraints.h
 * @brief Constraints of a model that are no rows: special ordered sets, and
 * rows that a binary column switches on
 */
#ifndef LP_DATA_HIGHSSPECIALCONSTRAINTS_H_
#define LP_DATA_HIGHSSPECIALCONSTRAINTS_H_

#include <string>
#include <vector>

#include "util/HighsInt.h"

// A value counts as nonzero if it is further from zero than this
const double kSpecialNonzero = 1e-6;

// Type 1: at most one of the columns is nonzero. Type 2: at most two are, and
// those are next to each other in the order of the weights
struct HighsSos {
  HighsInt type;
  std::vector<HighsInt> col;
  std::vector<double> weight;
  std::string name;
  bool operator==(const HighsSos& other) const {
    return type == other.type && col == other.col && weight == other.weight &&
           name == other.name;
  }
};

// The name of a set for a file: its own if a reader can read it
std::string sosName(const std::vector<HighsSos>& sos, size_t k);

// The row only has to hold if the binary column has the value
struct HighsIndicator {
  HighsInt row;
  HighsInt col;
  bool value;
  bool operator==(const HighsIndicator& other) const {
    return row == other.row && col == other.col && value == other.value;
  }
};

#endif
