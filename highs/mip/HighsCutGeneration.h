/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsCutGeneration.h
 * @brief Class that generates cuts from single row relaxations
 *
 *
 */

#ifndef MIP_HIGHS_CUT_GENERATION_H_
#define MIP_HIGHS_CUT_GENERATION_H_

#include <cstdint>
#include <vector>

#include "mip/HighsCutPool.h"
#include "util/HighsCDouble.h"
#include "util/HighsRandom.h"
#include "util/HighsType.h"

class HighsLpRelaxation;
class HighsLpAggregator;
class HighsTransformedLp;
class HighsDomain;

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
class HighsCutGeneration {
 public:
  /// a cut as the pool takes it
  struct FoundCut {
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    double rhs;
    bool integral;
    HighsCutPool::CutKey key;
  };

  /// what cut generation did instead of adding cuts to the pool
  struct Record {
    std::vector<FoundCut> cuts;
    int draws = 0;      // of random numbers
    bool tied = false;  // the random numbers mattered
    void clear() {
      cuts.clear();
      draws = 0;
      tied = false;
    }
  };

 private:
  const HighsLpRelaxation& lpRelaxation;
  HighsCutPool& cutpool;
  HighsRandom randgen;
  std::vector<HighsInt> cover;
  HighsCDouble coverweight;
  HighsCDouble lambda;
  std::vector<double> upper;
  std::vector<double> solval;
  std::vector<HighsBool> complementation;
  std::vector<HighsBool> isintegral;
  const double feastol;
  const double epsilon;

  double* vals;
  HighsInt* inds;
  HighsCDouble rhs;
  // How far rounding can have moved the right hand side, in the scale of vals
  double rhsError;
  bool integralSupport;
  bool integralCoefficients;
  HighsInt rowlen;
  double initialScale;

  std::vector<HighsInt> integerinds;
  std::vector<double> deltas;

  // An integer column, as cMIR cuts need it
  struct CmirColumn {
    double coef;
    double down;  // the scaled coefficient, rounded down
    double frac;  // what rounding down takes off
    double sol;
    // The column leaves the norm alone if its rounded coefficient is above
    // maxCoef or below minCoef. These are zero if it lies at its lower or upper
    // bound, and infinite if not
    double maxCoef;
    double minCoef;

    void setSolution(double solval, double upper, double feastol);
  };
  // Several cMIR cuts of a row, whose violations and squared norms are added up
  // side by side. The terms of each cut come in the order of the columns, so
  // that its sums have the same bits as if it was the only one
  struct CmirCuts {
    static constexpr HighsInt kNum = 4;
    HighsInt num;
    double delta[kNum];
    double scale[kNum];
    double f0[kNum];
    double oneoveroneminusf0[kNum];
    double violation[kNum];
    double sqrnorm[kNum];
    // The columns that differ between the cuts, in their order. There are num
    struct Column {
      size_t pos;
      double down[kNum];
      double frac[kNum];
      double sol[kNum];
      double maxCoef[kNum];
      double minCoef[kNum];
    };
    Column columns[kNum];
  };
  std::vector<CmirColumn> cmirColumns;  // by position in integerinds
  CmirCuts cmirCuts{};

  template <int kBytes, bool kRound>
  static void addCmirColumns(const std::vector<CmirColumn>& columns,
                             bool isSmall, CmirCuts& cuts);
  template <bool kRound>
  static void addCmirColumnsWide(const std::vector<CmirColumn>& columns,
                                 bool isSmall, CmirCuts& cuts);
  template <bool kRound>
  void addCmirColumns(bool isSmall);

  std::vector<double> tmpVals;
  std::vector<HighsInt> tmpInds;
  std::vector<HighsBool> tmpComplementation;
  std::vector<double> tmpSolval;

  Record* record = nullptr;
  std::vector<std::pair<HighsInt, double>> sortBuffer;

  bool addCut(std::vector<HighsInt>& inds, std::vector<double>& vals,
              double rhs);

  bool determineCover(bool lpSol = true);

  void separateLiftedKnapsackCover();

  bool separateLiftedMixedBinaryCover();

  bool separateLiftedMixedIntegerCover();

  bool cmirCutGenerationHeuristic(double minEfficacy,
                                  bool onlyInitialCMIRScale = false);

  double scale(double val);

  bool postprocessCut(const HighsDomain& globaldom);

  double tightenCut(const HighsDomain& globaldom);
  // the most terms that preprocessBaseInequality() leaves in a row
  HighsInt maxRowLen() const;

  bool preprocessBaseInequality(bool& hasUnboundedInts, bool& hasGeneralInts,
                                bool& hasContinuous);

  void flipComplementation(HighsInt index);

  void removeComplementation();

  void updateViolationAndNorm(HighsInt index, double aj, double& violation,
                              double& norm) const {
    // update violation
    violation += aj * solval[index];

    // update norm
    if (aj > 0 && solval[index] <= feastol) return;
    if (aj < 0 && solval[index] >= upper[index] - feastol) return;
    norm += aj * aj;
  }

  bool tryGenerateCut(std::vector<HighsInt>& inds, std::vector<double>& vals,
                      bool hasUnboundedInts, bool hasGeneralInts,
                      bool hasContinuous, double minEfficacy,
                      bool onlyInitialCMIRScale = false,
                      bool allowRejectCut = true, bool lpSol = true);

 public:
  /// from now on, cuts that the pool doesn't have are kept in the record, if
  /// there is one
  void setRecord(Record* record_) { record = record_; }

  HighsRandom& getRandgen() { return randgen; }

  /// adds a cut from a record to the pool. Returns false if it has it already
  bool addCut(FoundCut& cut);

  HighsCutGeneration(const HighsLpRelaxation& lpRelaxation,
                     HighsCutPool& cutpool);

  /// checks whether it is clear that generateCut() gives no cut for this row,
  /// which costs far less than the call. If so, nothing else is left to do.
  bool rulesOutCut(HighsTransformedLp& transLp,
                   const std::vector<HighsInt>& inds,
                   const std::vector<double>& vals, double rhs);

  /// separates the LP solution for the given single row relaxation, which is
  /// the current aggregation of the given aggregator or its negation
  bool generateCut(HighsTransformedLp& transLp,
                   const HighsLpAggregator& lpAggregator,
                   std::vector<HighsInt>& inds, std::vector<double>& vals,
                   double& rhs, bool onlyInitialCMIRScale = false);

  /// generate a conflict from the given proof constraint which cuts of the
  /// given local domain
  bool generateConflict(const HighsDomain& localdom,
                        const HighsDomain& globaldom,
                        std::vector<HighsInt>& proofinds,
                        std::vector<double>& proofvals, double& proofrhs);

  /// applies postprocessing to an externally generated cut and adds it to the
  /// cutpool if it is violated enough. rowTerms is the largest
  /// HighsTransformedLp::getTerms of the aggregations that the cut comes from
  bool finalizeAndAddCut(const HighsDomain& globaldom,
                         std::vector<HighsInt>& inds, std::vector<double>& vals,
                         double& rhs, double rowTerms);
};

#endif
