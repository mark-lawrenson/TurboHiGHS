/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsLp.h
 * @brief
 */
#ifndef LP_DATA_HIGHS_LP_H_
#define LP_DATA_HIGHS_LP_H_

#include <string>

#include "lp_data/HStruct.h"
#include "lp_data/HighsSpecialConstraints.h"
#include "util/HighsSparseMatrix.h"

struct HighsIndexCollection;
// Where each column or row is once those of the collection are deleted, or -1
std::vector<HighsInt> indicesAfterDeletion(
    HighsInt dimension, const HighsIndexCollection& index_collection);

class HighsLp {
 public:
  HighsLp() {
    clear();
    a_matrix_.name_ = "HighsLp::a_matrix_";
  }
  // Model data
  HighsInt num_col_;
  HighsInt num_row_;

  std::vector<double> col_cost_;
  std::vector<double> col_lower_;
  std::vector<double> col_upper_;
  std::vector<double> row_lower_;
  std::vector<double> row_upper_;

  HighsSparseMatrix a_matrix_;

  ObjSense sense_;
  double offset_;

  std::string model_name_;
  std::string origin_name_;
  std::string objective_name_;

  std::string col_name_prefix_ = "";
  std::string row_name_prefix_ = "";
  HighsInt col_name_suffix_ = 0;
  HighsInt row_name_suffix_ = 0;
  std::vector<std::string> col_names_;
  std::vector<std::string> row_names_;

  std::vector<HighsVarType> integrality_;

  HighsNameHash col_hash_;
  HighsNameHash row_hash_;

  HighsScale scale_;
  bool is_scaled_;
  bool is_moved_;
  HighsInt cost_row_location_;
  bool has_infinite_cost_;
  HighsInt fme_obj_col_ = -1;
  // Whether the file of the model has a number that is no integer but was
  // rounded to one, as 1000.00000000000005 is. Otherwise the integers of the
  // model are exact
  bool has_rounded_integer_ = false;
  // Whether the reader of a file, or presolve, has rounded a number of the
  // model to a double. The doubles that a model is passed with are the model
  // itself
  bool has_rounded_numbers_ = false;
  // What the reader of a file has rounded away from the coefficients, the costs
  // and the sides of the rows. With the flag, the checks of a solution and the
  // proofs measure the rows with it
  struct ReadingRemainder {
    HighsInt row;
    // The column of a coefficient, or which side of the row it is
    HighsInt col;
    // The double. If the model has another one there now, then HiGHS has scaled
    // it
    double value;
    double remainder;
  };
  static constexpr HighsInt kLowerSide = -1;
  static constexpr HighsInt kUpperSide = -2;
  // Stands for the row of a cost
  static constexpr HighsInt kObjectiveRow = -1;
  bool has_reading_remainders_ = false;
  std::vector<ReadingRemainder> reading_remainders_;
  // The most digits after the decimal point that such a number has in the file.
  // It is kHighsIInf if a remainder is a sum that was rounded
  HighsInt reading_decimals_ = 0;
  // Whether the reader has rounded a bound of a column
  bool has_rounded_bounds_ = false;
  // The doubles are the model itself from now on, whatever a reader has rounded
  void forgetReading();
  // This model is made from the numbers of the other one
  void copyReading(const HighsLp& other);
  HighsLpMods mods_;
  // Constraints that are no rows. A row in indicators_ is one of the rows, but
  // doesn't always have to hold
  std::vector<HighsSos> sos_;
  std::vector<HighsIndicator> indicators_;
  bool hasSpecialConstraints() const {
    return !sos_.empty() || !indicators_.empty();
  }
  // Whether they are about columns and rows that the model has. A model with
  // them is a MIP, so it has a type for each column from then on
  bool okSpecialConstraints(const HighsLogOptions& log_options);
  // Add one if it is right, as a user can add many
  bool addSos(const HighsLogOptions& log_options, HighsSos set);
  bool addIndicator(const HighsLogOptions& log_options,
                    HighsIndicator indicator);
  // All columns are continuous. A model with special constraints still has a
  // type for each
  void clearIntegrality();
  bool hasIndicator(const HighsInt row) const {
    return static_cast<size_t>(row) < has_indicator_.size() &&
           has_indicator_[row];
  }
  // For each row whether it is in indicators_. Rows that aren't here are not
  std::vector<bool> has_indicator_;

  bool operator==(const HighsLp& lp) const;
  bool equalButForNames(const HighsLp& lp) const;
  bool equalButForScalingAndNames(const HighsLp& lp) const;
  bool equalVectors(const HighsLp& lp) const;
  bool equalNames(const HighsLp& lp) const;
  bool equalScaling(const HighsLp& lp) const;
  bool isMip() const;
  HighsInt numNz() const { return this->a_matrix_.numNz(); }
  bool isEmpty() const { return this->num_col_ <= 0 && this->num_row_ <= 0; }
  bool hasSemiVariables() const;
  bool hasInfiniteCost(const double infinite_cost) const;
  bool hasMods() const;
  bool needsMods(const double infinite_cost) const;
  double objectiveValue(const std::vector<double>& solution) const;
  HighsCDouble objectiveCDoubleValue(const std::vector<double>& solution) const;
  void setMatrixDimensions();
  void setFormat(const MatrixFormat format);
  void setEmptyColwise(const HighsInt num_col) {
    this->a_matrix_.setEmptyColwise(num_col);
  }
  void flipObjectiveAndSense();
  bool isColwise() const { return this->a_matrix_.isColwise(); };
  bool isRowwise() const { return this->a_matrix_.isRowwise(); };
  void ensureColwise() { this->a_matrix_.ensureColwise(); };
  void ensureRowwise() { this->a_matrix_.ensureRowwise(); };
  void clearScaling();
  void resetScale();
  void clearScale();
  void applyScale();
  void unapplyScale();
  // The same for the costs and bounds alone, and the record of whether the
  // LP is scaled. The caller must deal with the matrix
  void applyScaleToCostsAndBounds();
  void unapplyScaleToCostsAndBounds();
  void moveBackLpAndUnapplyScaling(HighsLp& lp);
  void exactResize();
  bool okNames() const;
  void addColNames(const std::string& name, const HighsInt num_new_col = 1);
  void addRowNames(const std::string& name, const HighsInt num_new_row = 1);
  void deleteColsFromVectors(HighsInt& new_num_col,
                             const HighsIndexCollection& index_collection);
  void deleteRowsFromVectors(HighsInt& new_num_row,
                             const HighsIndexCollection& index_collection);
  void deleteCols(const HighsIndexCollection& index_collection);
  void deleteRows(const HighsIndexCollection& index_collection);
  void truncateRows(const HighsInt new_num_row);
  void unapplyMods();
  void clearAllNameHash() {
    this->col_hash_.clear();
    this->row_hash_.clear();
  }

  bool legalDimensions(const std::string& message,
                       const HighsLogOptions& log_options) const;
  HighsStatus trimDimensions(const HighsLogOptions& log_options);
  HighsStatus assess(const HighsOptions& options);
  void clear();
};

#endif
