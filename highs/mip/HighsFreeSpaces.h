/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_FREE_SPACES_H_
#define HIGHS_FREE_SPACES_H_

#include <iterator>
#include <map>
#include <set>
#include <utility>

#include "util/HighsType.h"

/// The free spaces of an array that holds rows of different lengths. Spaces
/// side by side are joined. Otherwise they get shorter with each use, until no
/// row fits in them and the array grows without end
class HighsFreeSpaces {
  std::map<HighsInt, HighsInt> lengths_;               // by start
  std::set<std::pair<HighsInt, HighsInt>> by_length_;  // and then by start

  void add(HighsInt start, HighsInt length) {
    lengths_.emplace(start, length);
    by_length_.emplace(length, start);
  }

  void remove(std::map<HighsInt, HighsInt>::iterator space) {
    by_length_.erase({space->second, space->first});
    lengths_.erase(space);
  }

 public:
  /// Returns the start of a space for a row in an array of the given size: the
  /// shortest that is long enough, or else one that goes beyond the array's end
  HighsInt take(HighsInt length, HighsInt size) {
    if (length == 0) return size;
    auto it = by_length_.lower_bound({length, HighsInt{-1}});
    if (it != by_length_.end()) {
      const HighsInt start = it->second;
      const HighsInt rest = it->first - length;
      remove(lengths_.find(start));
      if (rest > 0) add(start + length, rest);
      return start;
    }
    if (lengths_.empty()) return size;
    auto last = std::prev(lengths_.end());
    if (last->first + last->second != size) return size;
    const HighsInt start = last->first;
    remove(last);
    return start;
  }

  void give(HighsInt start, HighsInt length) {
    if (length == 0) return;
    auto next = lengths_.lower_bound(start);
    if (next != lengths_.begin()) {
      auto previous = std::prev(next);
      if (previous->first + previous->second == start) {
        start = previous->first;
        length += previous->second;
        remove(previous);
      }
    }
    if (next != lengths_.end() && next->first == start + length) {
      length += next->second;
      remove(next);
    }
    add(start, length);
  }

  void clear() {
    lengths_.clear();
    by_length_.clear();
  }
};

#endif
