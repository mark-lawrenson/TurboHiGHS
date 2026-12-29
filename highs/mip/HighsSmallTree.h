/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsSmallTree.h
 * @brief A branch and bound for small models over one dense tableau
 *
 * Most small models are solved within a few dozen pivots, but the root node of
 * the search costs a hundred times that: it sets up an LP solver, heuristics
 * and cuts first. So this tree comes before it, with a limit on its work. The
 * search solves what the tree can't end as if it had not been tried.
 *
 * The LP starts from the basis of the row activities, with each column at the
 * bound that its cost asks for. That is dual feasible, so the dual simplex
 * needs no first phase. A child has a copy of the tableau without the columns
 * that are fixed and the rows that can't bind.
 *
 * Nothing that the tableau says is believed. A node is closed only by row
 * multipliers that prove it on the model (HighsLpProof.h), by the same rules as
 * in the search. A solution counts only if it meets each row but for rounding
 * errors. The tree gives up if one of these checks fails.
 */
#ifndef MIP_HIGHS_SMALL_TREE_H_
#define MIP_HIGHS_SMALL_TREE_H_

#include <cstdint>
#include <deque>
#include <vector>

#include "lp_data/HighsLp.h"
#include "mip/HighsLpProof.h"
#include "util/HighsCDouble.h"

class HighsMipSolver;

class HighsSmallTree {
 public:
  enum class Outcome { kGaveUp, kOptimal, kInfeasible };

  explicit HighsSmallTree(const HighsMipSolver& mipsolver);
  Outcome solve();

  // An optimal solution of the reduced model and its objective without the
  // offset
  const std::vector<double>& solution() const { return solution_; }
  double objective() const { return objective_; }
  // The least bound of the nodes that only the gap has closed, or infinity
  double bound() const {
    return least_bound_ > upper_limit_ ? kHighsInf : least_bound_;
  }
  int64_t numNodes() const { return num_nodes_; }
  int64_t numPivots() const { return num_pivots_; }

 private:
  // The LP of a node. Each basic variable is a constant plus a row of the
  // matrix times the nonbasic variables. Variable j is column j of the model,
  // and variable num_col_ + i the activity of row i
  struct Tableau {
    HighsInt num_row = 0;
    HighsInt num_col = 0;
    // num_col, filled up with zeros to whole vectors
    HighsInt width = 0;
    std::vector<double> matrix;
    // The basic variable of each row, its value and its bounds
    std::vector<HighsInt> basic;
    std::vector<double> value;
    std::vector<double> lower;
    std::vector<double> upper;
    // The nonbasic variable of each column, its reduced cost and its bounds
    std::vector<HighsInt> nonbasic;
    std::vector<double> cost;
    std::vector<double> col_lower;
    std::vector<double> col_upper;
    std::vector<uint8_t> at_upper;
    // The bounds of the columns of the model at this node, for its proofs
    std::vector<double> box_lower;
    std::vector<double> box_upper;
    double objective = 0;

    void resize(HighsInt num_row_, HighsInt num_col_);
    double* row(const HighsInt i) { return matrix.data() + size_t(i) * width; }
    const double* row(const HighsInt i) const {
      return matrix.data() + size_t(i) * width;
    }
    double colValue(const HighsInt j) const {
      return at_upper[j] ? col_upper[j] : col_lower[j];
    }
  };
  // A step of the dual simplex: the basic variable of a row moves up (sign 1)
  // or down (sign -1) to its bound. The column that enters is -1 if no column
  // stops the duals. They are a ray then
  struct Step {
    HighsInt row = -1;
    double sign = 0;
    HighsInt enter = -1;
    double length = 0;
    double gain = 0;
    bool isRay() const { return enter < 0; }
  };
  // What one side of each branching gained per unit of the way, by column
  struct Gains {
    std::vector<double> sum;
    std::vector<HighsInt> num;
  };

  const HighsMipSolver& mipsolver_;
  const HighsLp& lp_;
  const HighsInt num_col_;
  const HighsInt num_row_;
  const double feastol_;

  // How far a solution can miss a side of a row or a bound because of rounding
  std::vector<double> row_move_;
  std::vector<double> lower_move_;
  std::vector<double> upper_move_;
  // The columns that lack a bound in the model, and whether there are any
  std::vector<uint8_t> left_out_;
  bool lacks_bound_ = false;

  std::vector<double> solution_;
  double objective_ = kHighsInf;
  // No better solution has an objective above upper_limit_. A node is closed if
  // its bound is proven to be above limit_, which leaves the gap out. The
  // tableau tries that once its objective is at cutoff_, which is a little more
  double upper_limit_ = kHighsInf;
  double limit_ = kHighsInf;
  double cutoff_ = kHighsInf;
  double negligible_ = 0;
  double least_bound_ = kHighsInf;  // of the nodes closed by their bound

  int64_t num_nodes_ = 0;
  int64_t num_pivots_ = 0;
  double work_ = 0;
  // The part of the tree that is closed. The two sides of a branching share it
  double closed_ = 0;
  bool gave_up_ = false;

  std::deque<Tableau> tableaus_;
  // Those of the last proof, and the part of them that a double doesn't hold
  std::vector<double> multipliers_;
  std::vector<double> rest_;
  std::vector<double> ratio_;
  std::vector<double> slope_;
  std::vector<HighsInt> flips_;
  Gains gains_[2];

  bool isIntegral(const HighsInt var) const;
  bool giveUp() { return gave_up_ = true; }
  bool overBudget(const double cells);

  bool setup();
  void closeNode(HighsInt depth, double share);
  bool solveLp(Tableau& t);
  Step dualStep(const Tableau& t, HighsInt row, double sign, double distance,
                std::vector<HighsInt>* flips = nullptr);
  void pivot(Tableau& t, const Step& step, double target);
  void flip(Tableau& t, HighsInt col);
  void copy(const Tableau& t, Tableau& child);
  void boundIntegral(Tableau& t, HighsInt var, bool up, double value) const;
  void tightenByCost(Tableau& t);
  bool needsMissingBound(const Tableau& t) const;
  void acceptSolution(const Tableau& t);

  void setMultipliers(const Tableau& t, const Step& step);
  void dropMissingSides();
  HighsCDouble reducedCost(HighsInt col, bool is_ray) const;
  HighsLpProof prove(const Tableau& t, const Step& step);
  void refineMultipliers(const Tableau& t, const Step& step);
  bool provesClosed(const Tableau& t, const Step& step);
  bool provesSideClosed(Tableau& t, const Step& step);
};

#endif
