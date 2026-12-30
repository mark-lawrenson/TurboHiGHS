/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsModelSeparator.h
 * @brief Separators that know the model only as the user wrote it
 */

#ifndef MIP_HIGHS_MODEL_SEPARATOR_H_
#define MIP_HIGHS_MODEL_SEPARATOR_H_

#include <memory>
#include <vector>

#include "mip/HighsPlugins.h"
#include "mip/HighsSeparator.h"

class HighsLp;

/// The rows that a HighsModelSeparator offers. Each has to hold for every
/// solution of the user's model, and not only for the best ones. If all columns
/// of a row are integer and all coefficients whole, the solver rounds its side
class HighsModelRows {
 public:
  void addAtMost(std::vector<HighsInt> col, std::vector<double> value,
                 double upper) {
    rows_.push_back({std::move(col), std::move(value), upper});
  }
  void addAtLeast(std::vector<HighsInt> col, std::vector<double> value,
                  double lower) {
    for (double& v : value) v = -v;
    addAtMost(std::move(col), std::move(value), -lower);
  }

 private:
  friend class HighsModelSeparatorRunner;
  struct Row {
    std::vector<HighsInt> col;
    std::vector<double> value;
    double upper;
  };
  std::vector<Row> rows_;
};

/// The simplest way to add cuts: see plugins/README.md. Presolve and the
/// scaling of the model don't show, because the solver translates the LP
/// solution and the rows. It can't translate a row with a column that presolve
/// has made part of another, unless the row treats both alike, and leaves such
/// a row out.
class HighsModelSeparator {
 public:
  virtual ~HighsModelSeparator() = default;

  /// Looks for the structure in the user's model, whose matrix is stored by
  /// columns. Called once for each object. Each root node gets a new one, also
  /// after a restart. If it returns false, separate isn't called
  virtual bool start(const HighsLp& model) = 0;

  /// Offers rows that x violates: the solution of the LP, with a value for each
  /// column of the user's model. Called again with the new LP solution, until
  /// no row is violated any more. It doesn't matter if some rows aren't
  /// violated or come twice
  virtual void separate(const std::vector<double>& x, HighsModelRows& rows) = 0;
};

/// Runs a HighsModelSeparator among the other separators
class HighsModelSeparatorRunner : public HighsSeparator {
 public:
  HighsModelSeparatorRunner(const HighsMipSolver& mipsolver,
                            std::unique_ptr<HighsModelSeparator> separator)
      : HighsSeparator(mipsolver, "Separation: Plug-in"),
        separator_(std::move(separator)) {}

  bool separateFirst(const HighsLpRelaxation& lpRelaxation,
                     HighsCutPool& cutpool) override;

  static bool runsHere(const HighsMipSolver& mipsolver, bool atNodes);

 private:
  std::unique_ptr<HighsModelSeparator> separator_;
  bool started_ = false;
  bool found_structure_ = false;
};

/// For the list of plug-ins: a separator that runs at the root of the main MIP
template <typename T>
std::unique_ptr<HighsSeparator> makeModelSeparator(
    const HighsMipSolver& mipsolver, bool atNodes) {
  if (!HighsModelSeparatorRunner::runsHere(mipsolver, atNodes)) return nullptr;
  return std::unique_ptr<HighsSeparator>(new HighsModelSeparatorRunner(
      mipsolver, std::unique_ptr<HighsModelSeparator>(new T)));
}

#endif
