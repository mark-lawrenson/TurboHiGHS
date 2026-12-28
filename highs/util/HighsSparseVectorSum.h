/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_SPARSE_VECTOR_SUM_H_
#define HIGHS_SPARSE_VECTOR_SUM_H_

#include <algorithm>
#include <cassert>
#include <limits>
#include <vector>

#include "util/HighsCDouble.h"
#include "util/HighsType.h"

class HighsSparseVectorSum {
 public:
  std::vector<HighsCDouble> values;
  std::vector<HighsInt> nonzeroinds;
  std::vector<HighsInt> touched;
  HighsSparseVectorSum() = default;

  HighsSparseVectorSum(HighsInt dimension) { setDimension(dimension); }

  void setDimension(HighsInt dimension) {
    values.resize(dimension);
    nonzeroinds.reserve(dimension);
  }

  void add(HighsInt index, double value) {
    assert(index >= 0 && index < (HighsInt)values.size());
    if (values[index] != 0.0) {
      values[index] += value;
    } else {
      values[index] = value;
      nonzeroinds.push_back(index);
    }

    if (values[index] == 0.0)
      values[index] = (std::numeric_limits<double>::min)();
  }

  void add(HighsInt index, HighsCDouble value) {
    if (values[index] != 0.0) {
      values[index] += value;
    } else {
      values[index] = value;
      nonzeroinds.push_back(index);
    }

    if (values[index] == 0.0)
      values[index] = (std::numeric_limits<double>::min)();
  }

  // Adds scale times each value to the sum of its index. The indices are all
  // different. With kAssign an infinite value is taken as add() above takes it,
  // and otherwise it gives a sum that is not a number
  template <bool kAssign>
  void add(const HighsInt* indices, const double* vals, HighsInt num,
           double scale) {
    // The indices whose sums were zero are recorded without a branch, in
    // scratch that only grows, and are appended to the nonzeros afterwards
    if (touched.size() < static_cast<size_t>(num)) touched.resize(num);
    HighsInt* const added = touched.data();
    HighsCDouble* const sums = values.data();
    const double cancelled = (std::numeric_limits<double>::min)();
    size_t count = 0;
    HighsInt k = 0;
#ifdef __SSE2__
    const __m128d scales = _mm_set1_pd(scale);
    for (; k + 1 < num; k += 2) {
      HighsCDouble& first = sums[indices[k]];
      HighsCDouble& second = sums[indices[k + 1]];
      const int zeros = HighsCDouble::addToBoth<kAssign>(
          first, second, _mm_mul_pd(scales, _mm_loadu_pd(vals + k)));
      added[count] = indices[k];
      count += zeros & 1;
      added[count] = indices[k + 1];
      count += zeros >> 1 & 1;
      if (zeros >> 2 == 0) continue;
      if (first == 0.0) first = cancelled;
      if (second == 0.0) second = cancelled;
    }
#endif
    for (; k != num; ++k) {
      HighsCDouble& sum = sums[indices[k]];
      added[count] = indices[k];
      const bool isZero = sum == 0.0;
      count += isZero;
      if (kAssign && isZero)
        sum = scale * vals[k];
      else
        sum += scale * vals[k];
      if (sum == 0.0) sum = cancelled;
    }
    nonzeroinds.insert(nonzeroinds.end(), added, added + count);
  }

  const std::vector<HighsInt>& getNonzeros() const { return nonzeroinds; }

  template <typename T = double>
  T getValue(HighsInt index) const {
    return static_cast<T>(values[index]);
  }

  void clear() {
    if (10 * nonzeroinds.size() < 3 * values.size())
      for (HighsInt i : nonzeroinds) values[i] = 0.0;
    else
      values.assign(values.size(), false);

    nonzeroinds.clear();
  }

  template <typename Pred>
  HighsInt partition(Pred&& pred) {
    return std::partition(nonzeroinds.begin(), nonzeroinds.end(), pred) -
           nonzeroinds.begin();
  }

  template <typename IsZero>
  void cleanup(IsZero&& isZero) {
    HighsInt numNz = static_cast<HighsInt>(nonzeroinds.size());

    for (HighsInt i = numNz - 1; i >= 0; --i) {
      HighsInt pos = nonzeroinds[i];
      double val = double(values[pos]);

      if (isZero(pos, val)) {
        values[pos] = 0.0;
        --numNz;
        std::swap(nonzeroinds[numNz], nonzeroinds[i]);
      }
    }

    nonzeroinds.resize(numNz);
  }
};

#endif
