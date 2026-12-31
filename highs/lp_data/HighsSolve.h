/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsSolve.h
 * @brief Class-independent utilities for HiGHS
 */
#ifndef LP_DATA_HIGHSSOLVE_H_
#define LP_DATA_HIGHSSOLVE_H_

#include "lp_data/HighsMipSolverObject.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsQpSolverObject.h"

HighsStatus solveLp(HighsLpSolverObject& solver_object,
                    const std::string& message);
HighsStatus solveMip(HighsMipSolverObject& solver_object,
                     const std::string& message);
// Asks the user about each solution before it counts, with
// kCallbackMipDefineLazyConstraints, and solves the MIP again with the rows
// that the solution violates. All rows of a solve are there from its start, so
// every reduction of the MIP solver stays valid
HighsStatus solveMipWithLazyRows(HighsMipSolverObject& solver_object,
                                 const std::string& message);
// Solves a MIP with special ordered sets or indicator constraints as one with
// more binary columns and rows, which it passes to solve
typedef HighsStatus (*HighsMipSolve)(HighsMipSolverObject&, const std::string&);
HighsStatus solveMipWithSpecialConstraints(HighsMipSolverObject& solver_object,
                                           const std::string& message,
                                           HighsMipSolve solve);
// The model without the sets and with the rows that no indicator switches off
// in this solution
HighsLp withRowsInForce(const HighsLp& lp,
                        const std::vector<double>& col_value);
bool satisfiesSets(const HighsLp& lp, const std::vector<double>& col_value);
HighsStatus solveQp(HighsQpSolverObject& solver_object,
                    const std::string& message);

bool lpIsUnconstrained(const HighsLp& lp);
HighsStatus solveUnconstrainedLp(HighsLpSolverObject& solver_object);
HighsStatus solveUnconstrainedLp(const HighsOptions& options, const HighsLp& lp,
                                 HighsModelStatus& model_status,
                                 HighsInfo& highs_info, HighsSolution& solution,
                                 HighsBasis& basis);
void assessExcessiveObjectiveBoundScaling(const HighsOptions& options,
                                          const HighsModel& model,
                                          HighsUserScaleData& user_scale_data);
bool useHipo(const HighsOptions& options,
             const std::string& specific_solver_option, const HighsLp& lp,
             const bool logging = false);

HighsStatus checkOptimality(const std::string& solver_type,
                            const HighsOptions& options_,
                            const HighsInfo& info_,
                            HighsModelStatus& model_status_);
#endif  // LP_DATA_HIGHSSOLVE_H_
