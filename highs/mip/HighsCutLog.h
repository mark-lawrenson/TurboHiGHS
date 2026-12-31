/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsCutLog.h
 * @brief All cuts that the MIP solver derives, in a file for a judge outside
 */

#ifndef MIP_HIGHS_CUT_LOG_H_
#define MIP_HIGHS_CUT_LOG_H_

#include <cstdio>
#include <mutex>
#include <string>

#include "lp_data/HighsLp.h"

class HighsCutPool;
class HighsMipSolver;

/// A wrong cut often leaves the answer right, so tests of answers miss it. This
/// file has what it takes to test each cut on its own, a line for each item:
///  - `M columns rows restarts`: a model, for all cuts up to the next one
///  - `J lower upper integral cost`: a column of it
///  - `R lower upper column:value ...`: a row of it
///  - `C source cutoff upper column:value ...`: a cut that a pool was offered
///
/// Every solution of the model that costs no more than the cutoff has to
/// satisfy the cut, if kPresolveRuleDualFixProbing and symmetry detection are
/// off (`presolve_rule_off = 1048576`, `mip_detect_symmetry = false`). With
/// them the solver keeps one best solution and can cut off others on purpose. A
/// cut of a HighsModelSeparator has to hold at any cost and with any options,
/// so its cutoff is always `inf`.
/// The model is the presolved one, without its offset. A column is its number,
/// and doubles have all their digits. The same cut can come more than once.
/// Cuts of sub-MIPs are left out.
class HighsCutLog {
 public:
  explicit HighsCutLog(const std::string& file_name)
      : file_(fopen(file_name.c_str(), "w")) {}
  ~HighsCutLog() {
    if (file_) fclose(file_);
  }
  HighsCutLog(const HighsCutLog&) = delete;
  HighsCutLog& operator=(const HighsCutLog&) = delete;

  bool isOpen() const { return file_ != nullptr; }

  void add(const HighsMipSolver& mipsolver, const HighsCutPool& cutpool,
           const char* source, const HighsInt* index, const double* value,
           HighsInt len, double upper);

 private:
  void writeModel(const HighsLp& lp, HighsInt num_restarts);

  FILE* file_;
  std::mutex mutex_;  // workers find cuts at the same time
  HighsLp model_;     // the last one written
};

#endif
