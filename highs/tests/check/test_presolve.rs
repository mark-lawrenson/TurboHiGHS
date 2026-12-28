//! Port of `check/TestPresolve.cpp`.
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::*;
use highs::io::highs_io::*;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_callback::*;
use highs::lp_data::highs_lp_utils::calculate_row_values_quad;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_solution::*;
use highs::lp_data::highs_status::*;
use highs::presolve::h_presolve::*;
use highs::presolve::highs_column_merging::HighsColumnMerging;
use highs::presolve::highs_postsolve_stack::*;
use highs::presolve::highs_symmetry::*;
use highs::util::highs_int::*;

const dev_run: bool = false;

#[test]
fn dependent_equations_include_the_right_hand_side() {
    // The third left side is the sum of the first two. No pair is parallel.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1., 0., 0., 0.];
    lp.col_lower_ = vec![0.; 4];
    lp.col_upper_ = vec![6.; 4];
    lp.row_lower_ = vec![10., 25., 35.];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1., 1., 2., 1., 2., 3., 1., 3., 4., 1., 4., 5.];

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", false);
    assert_eq!(highs.pass_model(lp.clone()), HighsStatus::kOk);
    highs.set_option_value("presolve_rule_off", 1 << kPresolveRuleDependentEquations);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 3);
    highs.clear_solver();
    highs.set_option_value("presolve_rule_off", 0);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 2);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert!(highs.get_objective_value().abs() < 1e-8);
    assert_eq!(highs.get_solution().row_value, [10., 25., 35.]);
    assert!(highs.get_basis().valid);

    lp.row_lower_[2] = 36.;
    lp.row_upper_[2] = 36.;
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(highs.get_presolved_lp().num_row_, 3);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kInfeasible);
}

#[cfg(not(feature = "hipo"))]
fn solvers() -> Vec<&'static str> {
    vec![kHighsChooseString, kPdlpString, kHiPdlpString, kIpxString]
}
#[cfg(feature = "hipo")]
fn solvers() -> Vec<&'static str> {
    vec![kHighsChooseString, kPdlpString, kHiPdlpString, kIpxString, kHipoString]
}

fn test_all_lp_solvers_crossover_option(
    highs: &mut Highs,
    require_model_status: HighsModelStatus,
    run_crossover: &str,
    write_solution: bool,
) {
    for solver in solvers() {
        if dev_run {
            let text = format!("Running with solver = \"{solver}\" and run_crossover = \"{run_crossover}\"");
            highs_print_string_as_heading(&text);
        }
        highs.clear_solver();
        highs.set_option_value(kSolverString, solver);
        highs.set_option_value("run_crossover", run_crossover);
        let status = highs.run();
        assert_eq!(status, HighsStatus::kOk);
        assert_eq!(*highs.get_model_status(), require_model_status);
        if dev_run && write_solution {
            highs.write_solution("", 1);
        }
    }
}

fn test_all_lp_solvers_crossover_on(highs: &mut Highs, require_model_status: HighsModelStatus, write_solution: bool) {
    test_all_lp_solvers_crossover_option(highs, require_model_status, kHighsOnString, false);
}

fn test_all_lp_solvers_crossover_choose(highs: &mut Highs, require_model_status: HighsModelStatus, write_solution: bool) {
    test_all_lp_solvers_crossover_option(highs, require_model_status, kHighsChooseString, false);
}

fn has_basis_postsolve(solver: &str) -> bool {
    if solver == kPdlpString || solver == kHiPdlpString {
        return false;
    }
    true
}

fn double_equal(v0: f64, v1: f64) -> bool {
    (v0 - v1).abs() < 1e-8
}

#[test]
fn presolve_solve_postsolve_lp() {
    let model_file = crate::instance("25fv47.mps");
    presolve_solve_postsolve(&model_file, false);
}

#[test]
fn postsolve_no_basis() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("afiro.mps");
    highs.read_model(&model_file);
    highs.run();
    let objective_function_value = highs.get_info().objective_function_value;
    highs.clear_solver();
    highs.presolve();
    let mut presolved_lp = highs.get_presolved_lp().clone();
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    if dev_run {
        println!("presolved_lp.integrality_.size() = {}", presolved_lp.integrality_.len());
    }
    presolved_lp.integrality_.clear();
    highs1.set_option_value("presolve", kHighsOffString);
    highs1.pass_model(presolved_lp.clone());
    highs1.run();
    let mut solution = highs1.get_solution().clone();
    for k in 0..2 {
        if dev_run {
            println!(
                "Calling highs.postsolve(solution) with solution.col_value.size() = {} solution.col_dual.size() = {}",
                solution.col_value.len(),
                solution.col_dual.len()
            );
        }
        let status = highs.postsolve(&solution);
        if k == 0 {
            // With dual values, optimality can be identified
            assert_eq!(status, HighsStatus::kOk);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        } else {
            // Without dual values, optimality can't be identified
            assert_eq!(status, HighsStatus::kWarning);
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnknown);
        }
        assert!(
            (highs.get_info().objective_function_value - objective_function_value).abs()
                <= 1e-8 * f64::max(1.0, objective_function_value.abs())
        );
        // Compare the primal solution for the reduced and original problem
        let postsolve_solution = highs.get_solution().clone();
        let original_col_indices = highs.get_presolve_orig_cols_index().to_vec();
        if dev_run {
            println!("Presolved model   Original model\nCol      Primal  Col      Primal");
        }
        for i_col in 0..presolved_lp.num_col_ as usize {
            let original_i_col = original_col_indices[i_col];
            // Skip columns added by presolve (e.g. FME objective reformulation)
            if original_i_col >= highs.get_num_col() {
                continue;
            }
            if dev_run {
                println!(
                    "{:3} {:11.5}  {:3} {:11.5}",
                    i_col, solution.col_value[i_col], original_i_col, postsolve_solution.col_value[original_i_col as usize]
                );
            }
            assert!(double_equal(solution.col_value[i_col], postsolve_solution.col_value[original_i_col as usize]));
        }
        solution.dual_valid = false;
        solution.col_dual.clear();
        solution.row_dual.clear();
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_solve_postsolve_mip() {
    let model_file = crate::instance("flugpl.mps");
    presolve_solve_postsolve(&model_file, false);
}

#[test]
fn presolve_solve_postsolve_relaxation() {
    let model_file = crate::instance("flugpl.mps");
    presolve_solve_postsolve(&model_file, true);
}

#[test]
fn presolve() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    // Make sure that an empty LP returns kNotReduced
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);

    let model_file = crate::instance("adlittle.mps");
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    assert!(!highs.get_presolved_model().is_empty());

    let model_file = crate::instance("gas11.mps");
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kUnboundedOrInfeasible);
    assert!(highs.get_presolved_model().is_empty());

    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective = 0.0;
    let special_lps = SpecialLps::default();

    special_lps.scip_lpi3_lp(&mut lp, &mut require_model_status);
    highs.pass_model(lp.clone());
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kInfeasible);
    assert_eq!(*highs.get_model_status(), require_model_status);
    assert!(highs.get_presolved_model().is_empty());

    special_lps.distillation_lp(&mut lp, &mut require_model_status, &mut optimal_objective);
    // Have to set matrix dimensions to match presolved_model.lp_
    lp.set_matrix_dimensions();
    highs.pass_model(lp.clone());
    // Disable Fourier-Motzkin so this LP is not reduced
    highs.set_option_value("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert!(lp.equal_but_for_names(&highs.get_presolved_model().lp_));
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kNotset);
    assert!(!highs.get_presolved_model().is_empty());
    highs.set_option_value("presolve_rule_off", 0);

    special_lps.primal_dual_infeasible1_lp(&mut lp, &mut require_model_status);
    highs.pass_model(lp.clone());
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kInfeasible);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kInfeasible);
    assert!(highs.get_presolved_model().is_empty());
}

#[test]
fn empty_row() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-7.0, -6.0, -5.0];
    lp.col_lower_ = vec![-73.0, -83.0, -94.0];
    lp.col_upper_ = vec![62.0, 96.0, 62.0];
    lp.row_lower_ = vec![-19.0];
    lp.row_upper_ = vec![11.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 0];
    // LP has empty constraint matrix so doesn't need to be presolved,
    // and shouldn't be since this would cause vacuous null pointer
    // operation in util/HighsMatrixSlice.h (see #1531)
    highs.pass_model(lp.clone());
    highs.run();
    let solution = highs.get_solution();
    assert_eq!(solution.row_value.len() as HighsInt, lp.num_row_);
    let basis = highs.get_basis();
    assert_eq!(basis.row_status.len() as HighsInt, lp.num_row_);

    Highs::reset_thread_scheduler(true);
}

fn presolve_solve_postsolve(model_file: &str, solve_relaxation: bool) {
    let mut highs0 = Highs::default();
    let mut highs1 = Highs::default();
    highs0.set_option_value("output_flag", dev_run);
    highs1.set_option_value("output_flag", dev_run);
    highs0.read_model(model_file);
    highs0.set_option_value("solve_relaxation", solve_relaxation);
    let return_status = highs0.presolve();
    assert_eq!(return_status, HighsStatus::kOk);
    let model_presolve_status = *highs0.get_model_presolve_status();
    if model_presolve_status == HighsPresolveStatus::kTimeout {
        if dev_run {
            println!("Presolve timeout: return status = {}", return_status as i32);
        }
    }
    assert_ne!(model_presolve_status, HighsPresolveStatus::kUnboundedOrInfeasible);
    let lp = highs0.get_presolved_lp().clone();
    let use_mip_solver = lp.is_mip() && !solve_relaxation;
    for solver in solvers() {
        // This tests basis postsolve, so ensure that we skip solvers that
        // don't have crossover
        if !has_basis_postsolve(solver) {
            continue;
        }
        highs1.pass_model(lp.clone());
        highs1.set_option_value("solve_relaxation", solve_relaxation);
        highs1.set_option_value("presolve", kHighsOffString);
        if !use_mip_solver {
            highs1.set_option_value(kSolverString, solver);
        }
        highs1.run();
        assert_eq!(*highs1.get_model_status(), HighsModelStatus::kOptimal);
        let solution = highs1.get_solution().clone();
        let objective_value = highs1.get_info().objective_function_value;
        if use_mip_solver {
            let return_status = highs0.postsolve(&solution);
            assert_eq!(return_status, HighsStatus::kWarning);
            let model_status = *highs0.get_model_status();
            assert_eq!(model_status, HighsModelStatus::kUnknown);
            let dl_objective_value = (highs0.get_info().objective_function_value - objective_value).abs();
            assert!(dl_objective_value < 1e-9);
            assert_eq!(highs0.get_info().primal_solution_status, kSolutionStatusFeasible);
            let mut mip_feasibility_tolerance = 0.0;
            highs0.get_option_value("mip_feasibility_tolerance", &mut mip_feasibility_tolerance);
            assert!(highs0.get_info().max_integrality_violation <= mip_feasibility_tolerance);
            break;
        } else {
            let basis = highs1.get_basis().clone();
            assert!(basis.valid);
            let return_status = highs0.postsolve_with_basis(&solution, &basis);
            assert_eq!(return_status, HighsStatus::kOk);
            let model_status = *highs0.get_model_status();
            assert_eq!(model_status, HighsModelStatus::kOptimal);
            assert!(highs0.get_info().simplex_iteration_count <= 0);
        }
    }

    Highs::reset_thread_scheduler(true);
}

/// The LP of the small presolve tests: columns given by their starts after
/// the first (the C++ pushes them onto the initial start of 0).
fn small_lp(
    num_col: HighsInt,
    num_row: HighsInt,
    starts: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
    col_cost: &[f64],
) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = num_row;
    // NB Initial HighsLp::a_matrix has start_[0]=0;
    lp.a_matrix_.start_.extend_from_slice(starts);
    lp.a_matrix_.index_.extend_from_slice(index);
    lp.a_matrix_.value_.extend_from_slice(value);
    lp.col_lower_.extend_from_slice(col_lower);
    lp.col_upper_.extend_from_slice(col_upper);
    lp.row_lower_.extend_from_slice(row_lower);
    lp.row_upper_.extend_from_slice(row_upper);
    lp.col_cost_.extend_from_slice(col_cost);
    lp
}

fn run_small_lp(lp: HighsLp, run_twice: bool) -> HighsStatus {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let status = highs.pass_model(lp);
    assert_eq!(status, HighsStatus::kOk);

    if run_twice {
        highs.run();
    }
    let status = highs.run();

    Highs::reset_thread_scheduler(true);

    status
}

fn zero_cost_col_sing() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[0.5, 0.5], &[0.0, 0.0], &[1.0, 1.0], &[0.1], &[0.9], &[0.0, 1.0]);
    run_small_lp(lp, false)
}

// handled by doubleton equality
fn col_sing_doubleton_equality() -> HighsStatus {
    let lp = small_lp(
        4,
        2,
        &[2, 3, 4, 5],
        &[0, 1, 0, 1, 1],
        &[0.5, 0.5, 1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        &[1.0, 0.0],
        &[1.0, 1.0],
        &[1.0, 2.0, 1.0, 1.0],
    );
    run_small_lp(lp, false)
}

fn col_sing_doubleton_inequality() -> HighsStatus {
    let lp = small_lp(
        4,
        2,
        &[2, 3, 4, 5],
        &[0, 1, 0, 1, 1],
        &[0.5, 0.5, 1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0, 1.0],
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[1.0, 2.0, 1.0, 1.0],
    );
    run_small_lp(lp, false)
}

// handled by doubleton equality
fn two_col_sing_doubleton_equality() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[1.0], &[1.0], &[1.0, 2.0]);
    run_small_lp(lp, false)
}

// handled by special case.
fn two_col_sing_doubleton_inequality() -> HighsStatus {
    let lp = small_lp(2, 1, &[1, 2], &[0, 0], &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[0.0], &[1.0], &[1.0, 2.0]);
    run_small_lp(lp, true)
}

#[test]
fn zero_cost() {
    let status = zero_cost_col_sing();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn col_sing_doubleton_eq() {
    let status = col_sing_doubleton_equality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn col_sing_doubleton_ineq() {
    let status = col_sing_doubleton_inequality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn two_col_sing_doubleton_eq() {
    let status = two_col_sing_doubleton_equality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn two_col_sing_doubleton_ineq() {
    let status = two_col_sing_doubleton_inequality();
    assert_eq!(highs_status_to_string(status), "OK");
}

#[test]
fn presolve_issue_425() {
    // Infeasible LP
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.a_matrix_.start_.extend_from_slice(&[3, 5, 6, 7]);
    lp.a_matrix_.index_.extend_from_slice(&[0, 2, 3, 1, 3, 3, 3]);
    lp.a_matrix_.value_.extend_from_slice(&[1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]);
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
    let b = vec![1.0, 2.0, 2.0, 4.0];
    lp.row_lower_ = b.clone();
    lp.row_upper_ = b;
    lp.col_cost_.extend_from_slice(&[1.0, 1.0, 1.0, 2.0]);

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let status = highs.pass_model(lp);
    assert_eq!(status, HighsStatus::kOk);

    let status = highs.run();
    assert_eq!(status, HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn postsolve_reduced_to_empty() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Read MIP model "egout"
    let model_file = crate::instance("egout.mps");
    highs.read_model(&model_file);

    // Turn into LP
    let vars: Vec<HighsInt> = vec![1; highs.get_num_col() as usize];
    let integral = vec![HighsVarType::kContinuous; highs.get_num_col() as usize];
    highs.change_cols_integrality_by_mask(&vars, &integral);

    // Presolve
    let presolve_status = highs.presolve();
    assert_eq!(presolve_status, HighsStatus::kOk);

    // Presolve reduced the problem to empty
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReducedToEmpty);

    // Set up empty solution
    let mut hsol = HighsSolution::default();
    hsol.value_valid = true;
    hsol.dual_valid = true;

    // Postsolve solution
    let postsolve_status = highs.postsolve(&hsol);
    assert_eq!(postsolve_status, HighsStatus::kOk);

    // Postsolved solution should be feasible / optimal
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_info().num_primal_infeasibilities, 0);
    assert_eq!(highs.get_info().num_dual_infeasibilities, 0);
}

#[test]
fn write_presolved_model() {
    let test_name = "write-presolved-model";
    let presolved_model_file = format!("{test_name}.mps");
    let model_file = crate::instance("afiro.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.read_model(&model_file), HighsStatus::kOk);
    highs.presolve();
    highs.write_presolved_model(&presolved_model_file);
    // Read and solve the presolved model using a new Highs instance
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    highs1.read_model(&presolved_model_file);
    highs1.run();
    // Extract the optimal solution and basis
    let solution = highs1.get_solution().clone();
    let basis = highs1.get_basis().clone();
    // Perform postsolve using the optimal solution and basis for the
    // presolved model
    highs.postsolve_with_basis(&solution, &basis);
    // The solution should be optimal, so no solver is run, and
    // simplex_iteration_count is -1
    assert_eq!(highs.get_info().simplex_iteration_count, -1);
    let _ = std::fs::remove_file(&presolved_model_file);

    Highs::reset_thread_scheduler(true);
}

/// Read a model and presolve it, requiring the presolve status, as the issue
/// tests do.
fn presolve_model_file(name: &str, require: HighsPresolveStatus, reset: bool) {
    let model_file = crate::instance(name);
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), require);

    if reset {
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn presolve_issue_2095() {
    // Exposed a segfault in presolve
    presolve_model_file("issue-2095.mps", HighsPresolveStatus::kReduced, true);
}

#[test]
fn presolve_only_at_root() {
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Allow only presolve at root node
    highs.set_option_value("mip_root_presolve_only", true);
    highs.read_model(&model_file);
    assert_eq!(highs.run(), HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn lifting_for_probing() {
    let model_file = crate::instance("gesa2.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    // Enable lifting for probing
    highs.set_option_value("mip_lifting_for_probing", 1);
    highs.read_model(&model_file);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
}

#[test]
fn presolve_issue_2388() {
    // Exposed incorrectly declaring infeasibility in MIP presolve
    presolve_model_file("issue-2388.lp", HighsPresolveStatus::kReducedToEmpty, false);
}

#[test]
fn presolve_issue_2402() {
    // Exposed incorrectly declaring optimal when infeasible due to bug
    // in MIP presolve
    presolve_model_file("issue-2402.mps", HighsPresolveStatus::kInfeasible, false);
}

#[test]
fn presolve_issue_2446() {
    // Exposed incorrectly declaring infeasibility in MIP presolve
    presolve_model_file("issue-2446.mps", HighsPresolveStatus::kReduced, false);
}

fn cancelling_duals(y: f64, d: f64) -> (Highs, HighsSolution) {
    use HighsStatus::kOk;
    // x is fixed by the row and upper bound. Their dual contributions cancel
    // exactly, but each overflows for d = 1e295. The minimum is at y = 0.
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.set_option_value("presolve", kHighsOffString), kOk);
    assert_eq!(h.add_var(0., 1e15), kOk);
    assert_eq!(h.add_var(0., kHighsInf), kOk);
    assert_eq!(h.change_col_cost(1, 1e-8), kOk);
    assert_eq!(h.add_row(1e15, kHighsInf, 1, &[0], &[1.]), kOk);
    let s = HighsSolution {
        value_valid: true,
        dual_valid: true,
        col_value: vec![1e15, y],
        row_value: vec![1e15],
        col_dual: vec![-d, 1e-8],
        row_dual: vec![d],
    };
    (h, s)
}

#[test]
fn postsolve_requires_a_finite_objective_gap() {
    use HighsModelStatus::{kOptimal, kUnknown};
    use HighsStatus::{kError, kOk, kWarning};
    for (y, d, expected) in [
        (1e10, 0., kUnknown),
        (1e10, 1e293, kUnknown),
        (1e10, 1e295, kUnknown),
        (0., 1e295, kUnknown),
        (0., 0., kOptimal),
    ] {
        let (mut h, s) = cancelling_duals(y, d);
        assert_eq!(h.presolve(), kOk);
        assert_eq!(h.postsolve(&s), if expected == kOptimal { kOk } else { kWarning });
        assert_eq!(*h.get_model_status(), expected);
        assert_eq!(h.get_solution(), &s);
        let mut dual = 1.;
        let mut gap = -1.;
        let gap_status = h.get_info_value("primal_dual_objective_error", &mut gap);
        if d == 1e295 {
            assert_eq!(gap_status, kWarning);
            assert_eq!(gap, kHighsInf);
            assert_eq!(h.get_dual_objective_value(&mut dual), kError);
            assert!(report_kkt_failures(h.get_lp(), h.get_options(), h.get_info(), ""));
        } else {
            assert_eq!(gap_status, kOk);
            assert_eq!(h.get_dual_objective_value(&mut dual), kOk);
            assert_eq!(dual, 0.);
            assert_eq!(gap, if y == 0. { 0. } else { 100. / 101. });
        }
    }

    let (mut h, mut s) = cancelling_duals(0., 0.);
    s.dual_valid = false;
    s.col_dual.clear();
    s.row_dual.clear();
    assert_eq!(h.presolve(), kOk);
    assert_eq!(h.postsolve(&s), kWarning);
    assert!(!h.get_solution().dual_valid);
    let mut gap = -1.;
    assert_eq!(h.get_info_value("primal_dual_objective_error", &mut gap), kOk);
    assert_eq!(gap, kHighsInf);
}

#[test]
fn nonfinite_gap_revokes_optimality() {
    use highs::lp_data::highs_solve::check_optimality;
    use HighsModelStatus::{kOptimal, kUnknown};
    use HighsStatus::{kOk, kWarning};
    let (mut h, mut s) = cancelling_duals(0., 1e295);
    assert_eq!(h.ensure_colwise(), kOk);
    // Postsolve with a basis re-solves the LP. Check the decision directly
    // so the solver cannot replace the supplied duals.
    let mut info = h.get_info().clone();
    for valid in [true, false] {
        let mut basis = h.get_basis().clone();
        basis.valid = valid;
        let mut status = kOptimal;
        lp_kkt_check(&mut status, &mut info, h.get_lp(), &s, &basis, h.get_options(), "");
        assert_eq!(status, kUnknown);
    }
    assert_eq!(h.pass_hessian_arrays(2, 1, HessianFormat::kTriangular as HighsInt,
        &[0, 0, 1], &[1], &[2.]), kOk);
    get_qp_kkt_failures(h.get_options(), h.get_model(), &s, &mut info);
    let mut status = kOptimal;
    assert_eq!(check_optimality("QP", h.get_options(), &info, &mut status), kWarning);
    assert_eq!(status, kUnknown);
    s.dual_valid = false;
    get_qp_kkt_failures(h.get_options(), h.get_model(), &s, &mut info);
    assert_eq!(info.primal_dual_objective_error, kHighsIllegalComplementarityViolation);
    assert_eq!(info.num_complementarity_violations, kHighsIllegalComplementarityCount);
    let mut status = kOptimal;
    assert_eq!(check_optimality("QP", h.get_options(), &info, &mut status), kOk);
    assert_eq!(status, kOptimal);
}

#[test]
fn presolve_solve_postsolve_no_col_dual() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("afiro.mps");
    highs.read_model(&model_file);
    highs.presolve();
    let presolved_lp = highs.get_presolved_lp().clone();
    let mut highs1 = Highs::default();
    highs1.set_option_value("output_flag", dev_run);
    highs1.set_option_value("presolve", kHighsOffString);
    highs1.pass_model(presolved_lp);
    highs1.run();
    let mut solution = highs1.get_solution().clone();

    // Perform postsolve using the optimal solution and basis for the
    // presolved model
    assert_eq!(highs.postsolve(&solution), HighsStatus::kOk);

    // If row duals are supplied, then column duals must also be suppplied
    solution.col_dual.clear();
    assert_eq!(highs.postsolve(&solution), HighsStatus::kError);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_egout_ac() {
    // Tests the case where, for this model when run_crossover is off,
    // sparsify is used to reduce the LP to empty. However, when
    // starting from an empty LP, basis postsolve is always used
    //
    // Since no longer reducing egout-ac.mps to empty, this test is of
    // no value
    let model_file = crate::instance("egout-ac.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    // Firstly check that pure presolve reduces the LP to empty
    assert_eq!(h.presolve(), HighsStatus::kOk);
    // Ensure that sparsify isn't called
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);

    assert_eq!(h.get_presolved_lp().num_col_, 0);
    assert_eq!(h.get_presolved_lp().num_row_, 0);

    let mut solution = HighsSolution::default();
    let mut basis = HighsBasis::default();
    basis.useful = true;
    solution.value_valid = true;
    solution.dual_valid = true;
    // Check that postsolve with the empty solution and basis runs OK -
    // ie doesn't trigger assert due to sparsify having been used
    assert_eq!(h.postsolve_with_basis(&solution, &basis), HighsStatus::kOk);

    // Check that when using IPM with crossover presolve reduces the LP
    // to empty without using sparsify (since basis postsolve may have
    // been required) and postsolve is OK
    assert_eq!(h.set_option_value("solver", kIpmString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);
    assert_eq!(h.get_run_data().presolved_model_num_col, 0);
    assert_eq!(h.get_run_data().presolved_model_num_row, 0);
    assert_eq!(h.get_run_data().presolved_model_num_nz, 0);

    // Check that pure presolve reduces the LP to empty without using
    // sparsify (since options settings are for IPM with crossover) and
    // basis postsolve may have been required
    assert_eq!(h.presolve(), HighsStatus::kOk);
    assert_eq!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call, 0);
    assert_eq!(h.get_run_data().presolved_model_num_col, 0);
    assert_eq!(h.get_run_data().presolved_model_num_row, 0);
    assert_eq!(h.get_run_data().presolved_model_num_nz, 0);

    assert_eq!(h.postsolve_with_basis(&solution, &basis), HighsStatus::kOk);
    assert_eq!(h.clear_solver(), HighsStatus::kOk);

    // Now, with crossover off, check that presolve uses sparsify and
    // postsolve is correct
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(h.get_presolve_log().rule[kPresolveRuleSparsify as usize].call > 0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_bound_tightening() {
    // MIP
    let model_file = crate::instance("gesa2.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);

    // complement variables to get code coverage
    let mut lp = highs.get_lp().clone();
    for v in lp.a_matrix_.value_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_cost_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_upper_.iter_mut() {
        *v = -*v;
    }
    for v in lp.col_lower_.iter_mut() {
        *v = -*v;
    }
    std::mem::swap(&mut lp.col_lower_, &mut lp.col_upper_);

    highs.pass_model(lp);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
}

#[test]
fn presolve_rule_off() {
    let model = "afiro";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.read_model(&model_file);
    h.set_option_value("log_dev_level", 1);
    h.set_option_value("presolve_rule_logging", true);
    let mut full_presolve_num_col: HighsInt = 0;
    let mut full_presolve_num_row: HighsInt = 0;
    // Run presolve with and without aggregator
    for k in 0..2 {
        h.presolve();
        if k == 0 {
            full_presolve_num_col = h.get_presolved_lp().num_col_;
            full_presolve_num_row = h.get_presolved_lp().num_row_;
            if dev_run {
                println!("Presolved {model} has num_col = {full_presolve_num_col}; num_row = {full_presolve_num_row}");
            }
            let presolve_log = h.get_presolve_log().clone();
            assert!(presolve_log.rule[kPresolveRuleAggregator as usize].col_removed > 0);
            let presolve_rule_off: HighsInt = 1 << kPresolveRuleAggregator;
            h.set_option_value("presolve_rule_off", presolve_rule_off);
        } else if k > 0 {
            let presolve_num_col = h.get_presolved_lp().num_col_;
            let presolve_num_row = h.get_presolved_lp().num_row_;
            assert!(presolve_num_col > full_presolve_num_col);
            assert!(presolve_num_row > full_presolve_num_row);
            if dev_run {
                println!("Presolved {model} has num_col = {presolve_num_col}; num_row = {presolve_num_row}");
            }
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_issue_2874() {
    // MIP triggered a crash
    presolve_model_file("issue-2874-3.mps", HighsPresolveStatus::kInfeasible, true);
}

#[test]
fn presolve_light() {
    let model_file = crate::instance("afiro.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    let mut presolved_num_col: HighsInt = 0;
    let mut presolved_num_row: HighsInt = 0;
    let mut presolved_num_nz: HighsInt = 0;
    for k in 0..2 {
        assert_eq!(highs.presolve(), HighsStatus::kOk);
        assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
        let presolved_lp = highs.get_presolved_lp();
        if k == 1 {
            assert!(presolved_lp.num_col_ > presolved_num_col);
            assert!(presolved_lp.num_row_ > presolved_num_row);
            assert!(presolved_lp.num_nz() > presolved_num_nz);
        }
        presolved_num_col = presolved_lp.num_col_;
        presolved_num_row = presolved_lp.num_row_;
        presolved_num_nz = presolved_lp.num_nz();

        if dev_run {
            println!(
                "{} presolved LP has {} columns; {} rows and {} nonzeros",
                if k == 0 { "Fully" } else { "Lightly" },
                presolved_num_col,
                presolved_num_row,
                presolved_num_nz
            );
        }
        highs.set_option_value("presolve_mode", kPresolveModeLight as HighsInt);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep_postsolve() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 1.0, 2.0];
    lp.col_lower_ = vec![1.0, 2.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![5.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = vec![3.0, 2.0, -1.0];
    highs.pass_model(lp);
    // Presolved to empty, so no simplex iterations if postsolve is correct
    highs.run();
    assert_eq!(highs.get_run_data().presolved_model_num_col, 0);
    assert_eq!(highs.get_run_data().presolved_model_num_row, 0);
    assert_eq!(highs.get_info().simplex_iteration_count, 0);
    if dev_run {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![5.0];
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![3.0];
    let pass_model_status = HighsStatus::kOk;
    for k in 0..2 {
        if dev_run {
            println!("\nPass k = {k}\n==========");
        }
        assert_eq!(highs.pass_model(lp.clone()), pass_model_status);
        highs.run();
        assert_eq!(highs.get_run_data().presolved_model_num_col, 0);
        assert_eq!(highs.get_run_data().presolved_model_num_row, 0);
        if k == 0 {
            // Remove the empty column
            lp.num_col_ = 1;
            lp.col_cost_ = vec![-1.0];
            lp.col_lower_ = vec![1.0];
            lp.col_upper_ = vec![1.0];
            lp.a_matrix_.start_ = vec![0, 1];
        } else if k == 1 {
            assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        }
        if dev_run {
            highs.write_solution("", 1);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_initial_sweep_all() {
    // Tests all cases in initial sweep
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.set_option_value("presolve_mode", kPresolveModeLight as HighsInt);
    if dev_run {
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 1.0, 1.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 3.0, 1.0, 1.0, 1.0];
    lp.row_lower_ = vec![2.0, 8.0, 10.0, 13.0];
    lp.row_upper_ = vec![4.0, 9.0, 16.0, 26.0];
    lp.a_matrix_.start_ = vec![0, 1, 5, 6, 6, 10, 12, 13];
    lp.a_matrix_.index_ = vec![2, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 2];
    lp.a_matrix_.value_ = vec![6.0, 1.0, 4.0, 7.0, 11.0, 2.0, 3.0, 5.0, 8.0, 12.0, 9.0, 13.0, 10.0];
    // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
    //
    // Rows 0 and 3 singletons; row 1 empty
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);

    test_all_lp_solvers_crossover_choose(&mut highs, HighsModelStatus::kOptimal, false);
    if dev_run {
        highs.write_solution("", 1);
    }

    // Add a redundant row
    let index: Vec<HighsInt> = vec![0, 5, 6];
    let value = vec![1.0, 1.0, 1.0];
    highs.add_row(-kHighsInf, 4.0, 3, &index, &value);

    test_all_lp_solvers_crossover_choose(&mut highs, HighsModelStatus::kOptimal, false);
    if dev_run {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn bound_implied() {
    // MIP
    let model_file = crate::instance("bound_implied.mps");
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    highs.run();
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2962() {
    // Model that exposes the case where zeroCostSingleton in postsolve
    // requires the column to inherit the basic status of the row
    let model_file = crate::instance("p0548.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("solve_relaxation", true);
    h.set_option_value("presolve_rule_logging", true);

    h.read_model(&model_file);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn add_to_matrix() {
    // Build a simple LP: min x0 + x1 s.t. x0 + x1 >= 2, 0 <= x0,x1 <= 3
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    let mut postsolve_stack = HighsPostsolveStack::default();
    postsolve_stack.initialize_index_maps(lp.num_row_, lp.num_col_);

    // HPresolve works on the model it is given, as the C++ does through a
    // reference: the test reads `lp` between the calls.
    let mut hpresolve = HPresolve::default();
    hpresolve.set_input(&mut lp, &options, 0, None);
    assert!(hpresolve.ok_setup_presolve_data_structures());

    // Add a single redundant row: x0 + x1 <= 10
    let indices: Vec<HighsInt> = vec![0, 1];
    let values = vec![1.0, 1.0];
    assert!(hpresolve.add_row_to_matrix(&mut postsolve_stack, -kHighsInf, 10.0, &indices, &values, None));
    assert_eq!(hpresolve.model().num_row_, 2);

    // Add multiple redundant rows: x0 <= 5, x1 <= 5
    let multi_indices: Vec<Vec<HighsInt>> = vec![vec![0], vec![1]];
    let multi_values: Vec<Vec<f64>> = vec![vec![1.0], vec![1.0]];
    let lower = vec![-kHighsInf, -kHighsInf];
    let upper = vec![5.0, 5.0];
    assert!(hpresolve.add_rows_to_matrix(&mut postsolve_stack, &lower, &upper, &multi_indices, &multi_values, &[]));
    assert_eq!(hpresolve.model().num_row_, 4);

    // Rebuild a_matrix_ from internal triplet structure
    hpresolve.shrink_problem(&mut postsolve_stack);
    drop(hpresolve);

    // Solve the augmented LP with presolve on and off to verify correctness
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", "off");
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    h.set_option_value("presolve", "on");
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn max_lp_dual_postsolve() {
    let inf = kHighsInf;
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    // Start with blending problem
    let mut lp = HighsLp::default();
    lp.model_name_ = "blending".to_string();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![8.0, 10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-inf, -inf];
    lp.row_upper_ = vec![120.0, 210.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![0.3, 0.7, 0.5, 0.5];
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 0.0;
    h.pass_model(lp.clone());

    assert_eq!(h.set_option_value("solver", kIpxString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);

    h.run();
    if dev_run {
        h.write_solution("", kSolutionStylePretty);
    }
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    let optimal_objective = h.get_objective_value();
    let solution = h.get_solution().clone();

    // Add a redundant constraint that's removed in presolve so that
    // postsolve must be performed
    let index: Vec<HighsInt> = vec![0, 1];
    let value = vec![1.0, 1.0];
    assert_eq!(h.add_row(-inf, 1000.0, 2, &index, &value), HighsStatus::kOk);
    h.clear_solver();

    h.run();
    if dev_run {
        h.write_solution("", kSolutionStylePretty);
    }
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    assert!(double_equal(optimal_objective, h.get_objective_value()));
    // Check that the dual values are unchanged for the original problem
    for i_col in 0..lp.num_col_ as usize {
        assert!(double_equal(solution.col_dual[i_col], h.get_solution().col_dual[i_col]));
    }
    for i_row in 0..lp.num_row_ as usize {
        assert!(double_equal(solution.row_dual[i_row], h.get_solution().row_dual[i_row]));
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3140() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    if dev_run {
        highs.set_option_value("log_dev_level", 1);
        highs.set_option_value("presolve_rule_logging", true);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![4.0, 0.0, 0.0, -3.0, -1.0, 4.0, -4.0, 1.0, -4.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![10.0, 9.0, 0.0, 8.0, 9.0, 6.0, 5.0, 7.0, 7.0];
    lp.row_lower_ = vec![8.0, -kHighsInf, -1.0, 1.0, -kHighsInf];
    lp.row_upper_ = vec![8.0, -3.0, -1.0, kHighsInf, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 3, 3, 5, 7, 9, 11, 13, 15];
    lp.a_matrix_.index_ = vec![1, 2, 0, 0, 3, 3, 4, 0, 3, 2, 3, 2, 4, 0, 1];
    lp.a_matrix_.value_ = vec![-3.0, -2.0, 1.0, 2.0, 1.0, -3.0, 2.0, 1.0, -3.0, -1.0, 1.0, 1.0, 3.0, -3.0, -2.0];

    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.presolve(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    // No longer reduced to empty with dominated column rule off (#3342)
    //
    // HighsPresolveStatus::kReducedToEmpty);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_bound_relaxation_unbounded() {
    // LP: Primal infeasible or unbounded in presolve leads to solving
    // the original LP with primal simplex to determine infeasible or
    // unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, -5.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![0.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, -1.0, 1.0, -1.0, 1.0];

    // The feasible ray x0 = x1 = t, x2 = 0 has objective -5*t.
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kUnbounded);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_light_no_crossover() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let filename = crate::instance("adlittle.mps");

    assert_eq!(h.read_model(&filename), HighsStatus::kOk);

    assert_eq!(h.set_option_value("presolve_mode", kPresolveModeLight as HighsInt), HighsStatus::kOk);
    assert_eq!(h.set_option_value("solve_relaxation", true), HighsStatus::kOk);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_non_stop_initial_sweep() {
    // Exposed error if initial sweep is interrupted
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -1.0, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, -1.0, kHighsInf];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_reduction_limit", 0);
    h.set_option_value(kSolverString, kIpxString);
    h.set_option_value("run_crossover", kHighsOffString);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_sparsify_primal_dual_postsolve() {
    // LP has an empty first row so, after its removal, the original
    // index of the other two rows is one less than their index in the
    // presolved problem when sparsify takes place. Before #3324, the
    // row indices used in equalityRowAdditions were in the presolved
    // space, rather than the original space, leading to an error in
    // dual postsolve because multiples of the wrong dual were added to
    // the dual of the equation used to sparsify
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, 1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![1, 2, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![8.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    lp.row_lower_ = vec![0.0, -kHighsInf, 0.0];
    lp.row_upper_ = vec![0.0, 0.0, 0.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    if dev_run {
        h.set_option_value("log_dev_level", 1);
        h.set_option_value("presolve_rule_logging", true);
    }
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    h.set_option_value(kSolverString, kIpxString);
    h.set_option_value("run_crossover", kHighsOffString);

    let status = h.run();
    if dev_run {
        h.write_solution("", 1);
    }
    assert_eq!(status, HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_duplicate_row_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.0, -1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 2.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve_rule_logging", true);
    h.set_option_value(kSolverString, kIpxString);

    lp.row_lower_ = vec![-kHighsInf, -4.0];
    lp.row_upper_ = vec![0.0, 0.0];
    for _bound_flip in 0..2 {
        lp.a_matrix_.value_ = vec![1.0, -4.0, -1.0, 4.0, 3.0, -12.0];
        for _lhs_flip in 0..2 {
            // Base model has parallel rows
            //
            // r0:         x -  y +  3z <= 0
            // r1: -4 <= -4x + 4y - 12z <= 0
            //
            // After x is fixed at 0 (dominated column) these parallel rows
            // are deduced to be the doubleton equation -y + 3z = 0, with r1
            // removed. See check/TestPresolve.cpp for the full account of
            // the DuplicateRow::undo cases this covers.
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            test_all_lp_solvers_crossover_on(&mut h, HighsModelStatus::kOptimal, false);
            test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);
            lp.a_matrix_.value_ = vec![-1.0, 4.0, 1.0, -4.0, -3.0, 12.0];
        }
        lp.row_lower_ = vec![0.0, 0.0];
        lp.row_upper_ = vec![kHighsInf, 4.0];
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_weakly_dominated_column_primal_dual_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, -1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, 6.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = lp.col_cost_.clone();
    lp.row_lower_ = vec![6.0];
    lp.row_upper_ = vec![kHighsInf];
    // LP is min x-y-z; 6 <= x-y+z; x in [0, 1]; y >= 0; z in [0, 6]. See
    // check/TestPresolve.cpp for the reductions and their postsolve.

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_rule_logging", true);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_dual_fixing_primal_dual_postsolve() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, -8.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, 7.0, 9.0, 3.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 7, 8];
    lp.a_matrix_.index_ = vec![0, 2, 1, 2, 1, 0, 1, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0, -1.0, -2.0, -1.0, -1.0];
    lp.row_lower_ = vec![-kHighsInf, -5.0, 0.0];
    lp.row_upper_ = vec![8.0, -5.0, kHighsInf];
    // LP is min -8w +z; v-2z <=8; w-x-y-z = -5; 0 <= v-w; v free, w <= 7,
    // x in [0, 9], y <= 3, z in [0, 1]. See check/TestPresolve.cpp for the
    // reductions and their postsolve.

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    h.set_option_value("presolve_rule_logging", true);
    test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_rules_off() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 1.0, 1.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 3.0, 1.0, 1.0, 1.0];
    lp.row_lower_ = vec![2.0, 8.0, 10.0, 13.0, -kHighsInf];
    lp.row_upper_ = vec![4.0, 9.0, 16.0, 26.0, 4.0];
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 2, 6, 7, 7, 11, 14, 16];
    lp.a_matrix_.index_ = vec![2, 4, 0, 1, 2, 3, 0, 0, 1, 2, 3, 2, 3, 4, 2, 4];
    lp.a_matrix_.value_ = vec![6.0, 1.0, 1.0, 4.0, 7.0, 11.0, 2.0, 3.0, 5.0, 8.0, 12.0, 9.0, 13.0, 1.0, 10.0, 1.0];
    // Cols 1 and 4 fixed at 1; col 3 empty (fixed at LB = 1) then
    //
    // Rows 0 and 3 singletons; row 1 empty, row 4 redundant
    //
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    if dev_run {
        assert_eq!(h.set_option_value("log_dev_level", 1), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    }
    // Only allow initial sweep
    assert_eq!(h.set_option_value("presolve_reduction_limit", 0), HighsStatus::kOk);

    let mut presolve_rule_off: HighsInt = 0;
    // Loop six times, with all five reductions allowed, reducing to 0
    for k in 0..6 {
        assert_eq!(h.set_option_value("presolve_rule_off", presolve_rule_off), HighsStatus::kOk);

        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        test_all_lp_solvers_crossover_choose(&mut h, HighsModelStatus::kOptimal, false);

        let run_data = h.get_run_data();
        if k == 0 {
            assert_eq!(run_data.presolved_model_num_row, 1);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 3);
            presolve_rule_off += 1 << kPresolveRuleRedundantRow;
        } else if k == 1 {
            assert_eq!(run_data.presolved_model_num_row, 2);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 6);
            presolve_rule_off += 1 << kPresolveRuleSingletonRow;
        } else if k == 2 {
            assert_eq!(run_data.presolved_model_num_row, 4);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 8);
            presolve_rule_off += 1 << kPresolveRuleEmptyRow;
        } else if k == 3 {
            assert_eq!(run_data.presolved_model_num_row, 5);
            assert_eq!(run_data.presolved_model_num_col, 4);
            assert_eq!(run_data.presolved_model_num_nz, 8);
            presolve_rule_off += 1 << kPresolveRuleFixedCol;
        } else if k == 4 {
            assert_eq!(run_data.presolved_model_num_row, 5);
            assert_eq!(run_data.presolved_model_num_col, 6);
            assert_eq!(run_data.presolved_model_num_nz, 16);
            presolve_rule_off += 1 << kPresolveRuleEmptyCol;
        } else {
            assert_eq!(run_data.presolved_model_num_row, lp.num_row_);
            assert_eq!(run_data.presolved_model_num_col, lp.num_col_);
            assert_eq!(run_data.presolved_model_num_nz, lp.a_matrix_.num_nz());
        }
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3342() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "issue-3342".to_string();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-6.0, 2.0, -1.0, 2.0];
    lp.col_lower_ = vec![-6.0, -4.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![2.0, kHighsInf, 2.0, 1.0];
    lp.row_lower_ = vec![3.0, -4.0];
    lp.row_upper_ = vec![kHighsInf, 0.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 5];
    lp.a_matrix_.index_ = vec![1, 0, 0, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, -2.0, -2.0];
    // LP is min -6w + 2x - y + 2z; 3 <= 2x + 2y - 2z; -4 <= w - 2z <= 0;
    // w in [-6, 2]; -4 <= x; y <= 2; z <= 1. See check/TestPresolve.cpp for
    // the reductions and the dual correction postsolve needs.
    let reduces_to_empty = true;

    let mut options = HighsOptions::default();
    options.solver = kIpmString.to_string();
    options.threads = 1;

    debug_primal_dual_presolve(&lp, reduces_to_empty, &mut options);
}

#[test]
fn issue_3359() {
    let model = "3359";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3391() {
    let mut lp = HighsLp::default();
    lp.model_name_ = "issue-3391".to_string();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
    lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
    lp.row_lower_ = vec![-kHighsInf; lp.num_row_ as usize];
    lp.row_upper_ = vec![0.0; lp.num_row_ as usize];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, 1.0, -1.0, -2.0];
    // Second variable is free column singleton with cost 1 in the first
    // row, so dual for the column must be 1-mu = 0, where mu is the
    // dual for the first row. Hence mu = 1. However, the first row has
    // no lower bound, so cannot have a positive dual. Hence the problem
    // is dual infeasible. It is trivially unbounded since the second
    // variable can be arbitrarily negative
    //
    // IPM without crossover is used, since this switches off dual
    // fixing, which may well lead to correct presolve

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    h.set_option_value(kSolverString, kIpmString);
    h.set_option_value("run_crossover", kHighsOffString);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kUnbounded);

    Highs::reset_thread_scheduler(true);
}

fn debug_primal_dual_presolve(lp: &HighsLp, reduces_to_empty: bool, options: &mut HighsOptions) {
    let debugging = dev_run;
    let strict_test = true;
    let mut h = Highs::default();
    options.output_flag = debugging || dev_run;

    options.run_crossover = kHighsOffString.to_string();
    options.presolve = kHighsOnString.to_string();
    options.presolve_rule_logging = true;
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    if debugging {
        highs_print_string_as_heading("Without presolve");
    }

    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);

    assert_eq!(h.set_option_value(kSolverString, kSimplexString), HighsStatus::kOk);
    assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    if debugging {
        h.write_model("");
        h.write_solution("", 1);
    }

    if !reduces_to_empty {
        if debugging {
            highs_print_string_as_heading("Presolved LP");
        }

        assert_eq!(h.pass_options(options), HighsStatus::kOk);
        assert_eq!(h.set_option_value(kSolverString, kIpxString), HighsStatus::kOk);

        h.presolve();

        let presolved_lp = h.get_presolved_lp().clone();

        h.pass_model(presolved_lp);
        if debugging {
            h.write_model("");
        }

        assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);

        h.run();
        if debugging {
            h.write_solution("", 1);
        }
    }

    if debugging {
        highs_print_string_as_heading("Presolve no crossover");
    }

    h.pass_model(lp.clone());
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    if debugging {
        h.write_options("", true);
    }

    let status = h.run();
    let model_status = *h.get_model_status();

    if debugging {
        h.write_solution("", 1);
    }

    if strict_test {
        assert_eq!(model_status, HighsModelStatus::kOptimal);
        assert_eq!(status, HighsStatus::kOk);
    }

    if debugging {
        highs_print_string_as_heading("Presolve with crossover");
    }

    h.pass_model(lp.clone());
    assert_eq!(h.pass_options(options), HighsStatus::kOk);

    h.set_option_value("run_crossover", kHighsOnString);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    if debugging {
        h.write_solution("", 1);
    }

    if strict_test {
        assert_eq!(h.get_run_data().num_simplex_iterations_after_postsolve, 0);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn initial_sweep_empty_fixed_col() {
    // with the empty column rule switched off, the fixed column rule removes
    // the last column, which is fixed and empty, so that its matrix entries
    // start at the end of the matrix, which used to be accessed out of range
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 3.0];
    lp.col_lower_ = vec![0.0, 2.0];
    lp.col_upper_ = vec![10.0, 2.0];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleEmptyCol), HighsStatus::kOk);
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 7.0);
    assert_eq!(h.get_solution().col_value[1], 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dominated_cols_container_overflow() {
    // fixing a column while checking a row for dominated columns led to
    // storeRow being called on a modified row, shrinking the stored row
    // positions that were still being iterated over
    let model_file = crate::instance("dominated-cols-container-overflow.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, 2.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equations_reinserted_row() {
    // model in issue 3557. with the rules for forcing rows and doubleton
    // equations switched off, removeDoubletonEquations calls rowPresolve on the
    // equation, which fixes a column and re-keys the equation in the set of
    // equations, so the iterator was incremented after its entry was erased
    //
    // min -8 x1 + 10 x2
    // s.t. 2 x0 - 5 x1 + 5 x2 = -16
    //      -1 <= x0 <= 2, 0 <= x1 <= 3, -1 <= x2 <= 0, x0, x1, x2 integer
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -8.0, 10.0];
    lp.col_lower_ = vec![-1.0, 0.0, -1.0];
    lp.col_upper_ = vec![2.0, 3.0, 0.0];
    lp.row_lower_ = vec![-16.0];
    lp.row_upper_ = vec![-16.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = vec![2.0, -5.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value(
        "presolve_rule_off",
        (1 << kPresolveRuleForcingRow) | (1 << kPresolveRuleDoubletonEquation),
    );
    assert_eq!(h.pass_model(lp), HighsStatus::kOk);

    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().objective_function_value, -34.0);

    Highs::reset_thread_scheduler(true);
}

/// `#ifdef HIPO` in the C++. With `logging` false, its comparisons of the
/// IPX and HiPO solutions only print, so what runs is the presolve, both
/// solves of the presolved LP, and the postsolve of each solution.
#[cfg(feature = "hipo")]
#[test]
fn hipo_ipx_pdlp_no_crossover() {
    let set_presolve_rule_off = || -> HighsInt { 0 };
    let model = "bandm";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::default();
    let logging = false;
    if !logging {
        h.set_option_value("output_flag", dev_run);
    }
    assert_eq!(h.set_option_value("log_dev_level", 1), HighsStatus::kOk);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    // Solver must be specified before calling pure presolve so that
    // rules are switched off appropriately
    assert_eq!(h.set_option_value(kSolverString, kIpmString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsChooseString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("presolve_rule_off", set_presolve_rule_off()), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    h.presolve();
    let presolved_lp = h.get_presolved_lp().clone();

    let mut h1 = Highs::default();
    if !logging {
        h1.set_option_value("output_flag", dev_run);
    }
    h1.pass_model(presolved_lp);
    assert_eq!(h1.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);
    assert_eq!(h1.set_option_value("run_crossover", kHighsChooseString), HighsStatus::kOk);

    assert_eq!(h1.set_option_value(kSolverString, kIpxString), HighsStatus::kOk);
    assert_eq!(h1.run(), HighsStatus::kOk);
    let ipx_solution = h1.get_solution().clone();

    h1.clear_solver();
    assert_eq!(h1.set_option_value(kSolverString, kHipoString), HighsStatus::kOk);
    assert_eq!(h1.run(), HighsStatus::kOk);
    let hipo_solution = h1.get_solution().clone();

    h.postsolve(&ipx_solution);
    h.postsolve(&hipo_solution);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn presolve_mode() {
    let model_file = crate::instance("egout-ac.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("presolve_rule_logging", true), HighsStatus::kOk);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    let presolve_modes = ["default", "initial sweep", "light", "full"];
    h.set_option_value("", dev_run);

    let mut initial_sweep_num_row: HighsInt = 0;
    let mut initial_sweep_num_col: HighsInt = 0;
    let mut initial_sweep_num_nz: HighsInt = 0;
    for i_mode in kPresolveModeMin..=kPresolveModeMax {
        if dev_run {
            let text = format!("Testing presolve mode {} ({})", i_mode, presolve_modes[i_mode as usize]);
            highs_print_string_as_heading(&text);
        }
        assert_eq!(h.set_option_value("presolve_mode", i_mode as HighsInt), HighsStatus::kOk);
        assert_eq!(h.presolve(), HighsStatus::kOk);
        let presolved_lp = h.get_presolved_lp();
        if dev_run {
            println!(
                "Presolved LP has {} rows, {} columns and {} nonzeros",
                presolved_lp.num_row_,
                presolved_lp.num_col_,
                presolved_lp.num_nz()
            );
        }
        if i_mode == kPresolveModeDefault || i_mode == kPresolveModeFull {
            assert_eq!(presolved_lp.num_row_, 0);
            assert_eq!(presolved_lp.num_col_, 0);
            assert_eq!(presolved_lp.num_nz(), 0);
        } else if i_mode == kPresolveModeInitialSweep {
            initial_sweep_num_row = presolved_lp.num_row_;
            initial_sweep_num_col = presolved_lp.num_col_;
            initial_sweep_num_nz = presolved_lp.num_nz();
        } else {
            assert!(initial_sweep_num_row > presolved_lp.num_row_);
            assert!(initial_sweep_num_col > presolved_lp.num_col_);
            assert!(initial_sweep_num_nz > presolved_lp.num_nz());
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3545() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0, 3.0];
    lp.col_lower_ = vec![0.0, 0.0, 2.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 5.0];
    lp.row_lower_ = vec![1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.5];
    lp.a_matrix_.start_ = vec![0, 2, 4, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
    let z = 2usize;
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);

    // Get the optimal objective value
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    let optimal_objective_value = h.get_objective_value();
    assert_eq!(h.clear_solver(), HighsStatus::kOk);

    assert_eq!(h.set_option_value("presolve_mode", kPresolveModeInitialSweep as HighsInt), HighsStatus::kOk);

    assert_eq!(h.presolve(), HighsStatus::kOk);
    // Presolve with just initial sweep fixes the empty column (z) at
    // its lower bound, so the presolved LP should have an offset of 6 =
    // cost(z)*lower(z)
    let presolved_lp = h.get_presolved_lp().clone();
    assert_eq!(presolved_lp.offset_, lp.col_cost_[z] * lp.col_lower_[z]);
    assert_eq!(h.pass_model(presolved_lp), HighsStatus::kOk);
    // The absence of the offset leads to an incorrect optimal objective
    // if the presolved LP is solved
    assert_eq!(h.set_option_value(kPresolveString, kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_objective_value(), optimal_objective_value);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3565() {
    let test_name = "issue-3565";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "min\n obj: -28 x - y - 2.8 z \nst\n r0: x + y + 0.1 z = 1\nbounds\n -inf <= x <= 1\n -1 <= y\n 1 <= z\nend\n",
    )
    .unwrap();
    // Problem is min -28x - y + 2.8 z; x + y + 0.1 z = 1; x <= 1, y >= -1,
    // z >= 1. See check/TestPresolve.cpp for the reductions and postsolve.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn stale_implied_col_bounds_after_relaxation() {
    // model from the discussion of #3618 in #3772, together with its variants
    // with the column s, the column x and the row r negated in all
    // combinations. presolve relaxes the bound of the column singleton s (lower
    // or upper bound, positive or negative coefficient), which makes the
    // implied lower or upper bound of x derived from r invalid
    //
    // min 2 s - x + 0.5 y + 0.1 w
    // r: 5 <= s + x + w <= 5 + 5e-8
    // q: x - y <= 1
    // 1 <= s <= 10, x <= 3, y >= 0, 1 <= w <= 1 + 5e-8
    let range = 5e-8;
    for sign_s in [1, -1] {
        for sign_x in [1, -1] {
            for sign_r in [1, -1] {
                let mut lp = HighsLp::default();
                lp.num_col_ = 4;
                lp.num_row_ = 2;
                lp.col_cost_ = vec![2.0 * sign_s as f64, -1.0 * sign_x as f64, 0.5, 0.1];
                lp.col_lower_ = vec![
                    if sign_s == 1 { 1.0 } else { -10.0 },
                    if sign_x == 1 { -kHighsInf } else { -3.0 },
                    0.0,
                    1.0,
                ];
                lp.col_upper_ = vec![
                    if sign_s == 1 { 10.0 } else { -1.0 },
                    if sign_x == 1 { 3.0 } else { kHighsInf },
                    kHighsInf,
                    1.0 + range,
                ];
                lp.row_lower_ = vec![if sign_r == 1 { 5.0 } else { -5.0 - range }, -kHighsInf];
                lp.row_upper_ = vec![if sign_r == 1 { 5.0 + range } else { -5.0 }, 1.0];
                lp.a_matrix_.format_ = MatrixFormat::kColwise;
                lp.a_matrix_.start_ = vec![0, 1, 3, 4, 5];
                lp.a_matrix_.index_ = vec![0, 0, 1, 1, 0];
                lp.a_matrix_.value_ =
                    vec![(sign_s * sign_r) as f64, (sign_x * sign_r) as f64, sign_x as f64, -1.0, sign_r as f64];

                // reference objective without presolve
                let mut h = Highs::default();
                h.set_option_value("output_flag", dev_run);
                assert_eq!(h.pass_model(lp), HighsStatus::kOk);
                h.set_option_value("presolve", kHighsOffString);
                assert_eq!(h.run(), HighsStatus::kOk);
                assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                let objective = h.get_info().objective_function_value;

                h.clear_solver();
                h.set_option_value("presolve", kHighsOnString);
                assert_eq!(h.run(), HighsStatus::kOk);
                assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                assert!((h.get_info().objective_function_value - objective).abs() <= 1e-6);

                Highs::reset_thread_scheduler(true);
            }
        }
    }
}

#[test]
fn fix_presolve_sense() {
    let test_name = "fix-presolve-sense";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "max\n 10 table + 25 chairs\nst\n assembly: table + 2 chairs <= 80\n finishing: table + 4 chairs <= 120\nend\n",
    )
    .unwrap();
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.read_model(&model_file), HighsStatus::kOk);

    assert_eq!(h.presolve(), HighsStatus::kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kNotReduced);
    assert_eq!(h.get_presolved_lp().sense_, h.get_lp().sense_);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn col_stuffing_walks_the_row_in_pre_order() {
    // A sub-MIP of noswot. Column stuffing fixes one of x52 and x56, which have
    // the same bounds, cost and entries. C++ walks the row in pre-order and
    // keeps x52; an in-order walk sorts the tie the other way and keeps x56.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("threads", 1);
    assert_eq!(h.read_model(&crate::instance("noswot-submip.mps")), HighsStatus::kOk);
    assert_eq!(h.presolve(), HighsStatus::kOk);
    let kept = "x5 x7 x12 x22 x27 x37 x42 x47 x52 x54 x59 x60 x64 x70 x73 x74 x84 x93 x94 \
                x102 x105 x107 x110 x112 x117 x122";
    assert_eq!(h.get_presolved_lp().col_names_.join(" "), kept);

    Highs::reset_thread_scheduler(true);
}

/// `std::ldexp`
fn ldexp(x: f64, exponent: i32) -> f64 {
    x * 2f64.powi(exponent)
}

#[test]
fn propagate_substitutions_before_clique_lifting() {
    // Reduced from mip-torture's wrong-false-infeasible-c2d4a351. Enumeration
    // fixes a column whose clique-table substitute is still unfixed. Clique
    // lifting then adds a complemented literal and shifts a row side. Propagating
    // the fixing after that shift uses the old matrix with the new side and
    // incorrectly declares this feasible MIP infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 16;
    lp.num_row_ = 8;
    lp.offset_ = 1.0;
    lp.col_cost_ = vec![6.0, -6.0, 2.0, 25.0, -22.0, 1.0, 16.0, -24.0, 4.0, -4.0, 3.0, 15.0, 3.0, 7.0, -1.0, -26.0];
    lp.col_lower_ = vec![0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, -3.0, 0.0, -1.0, 0.0, 0.0, -2.0, -3.0];
    lp.col_upper_ = vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 0.734375, 0.75, 0.078125, -kHighsInf, -1.0];
    lp.row_upper_ = vec![-2.0, -52.0, -0.625, kHighsInf, kHighsInf, 0.15625, -0.015625, -1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 9, 11, 12, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24];
    lp.a_matrix_.index_ = vec![0, 7, 0, 4, 1, 2, 1, 2, 7, 1, 2, 3, 3, 7, 3, 3, 4, 6, 5, 6, 7, 5, 5, 7];
    lp.a_matrix_.value_ = vec![-3.5, 1.75, 8.0, 0.625, -44.0, -1.375, -16.0, -0.875, -1.25, 80.0, 0.375, 0.109375, 0.28125, -0.5, -0.078125, 0.296875, -0.625, -0.25, 0.03125, 0.28125, -2.25, 0.15625, -0.0625, -0.5];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(h.get_info().objective_function_value == 74.0);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn column_stuffing_slack() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let mut check = |lp: &HighsLp, optimum: f64| {
        for presolve in ["off", "on"] {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
        }
    };

    // min x, scale * (10000 x + y) >= scale * 1.0001, x and y in [0, 1]. The
    // optimum is 1e-8 at y = 1. Fixing x at 0 misses the row by scale * 1e-4,
    // which is less than the feasibility tolerance, but needs y = 1.0001.
    let scale = ldexp(1.0, -13);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.row_lower_ = vec![scale * 1.0001];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![scale * 10000.0, scale];
    check(&lp, 1e-8);

    // min -x + 0.1 v, scale * (x + 1e7 w) <= scale * 5, w + v >= 0.5, all in
    // [0, 1], v binary. The optimum is -0.9 at x = v = 1. The whole term of x is
    // less than the feasibility tolerance, but the row has room for it.
    let small_scale = ldexp(1.0, -24);
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 0.0, 0.1];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf, 0.5];
    lp.row_upper_ = vec![small_scale * 5.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![small_scale, small_scale * 1e7, 1.0, 1.0];
    check(&lp, -0.9);

    // min 9 y + x, y + 3 x >= 4.5, y in [0, 1], x in [0, 1e17]. The optimum is
    // 1.5 at x = 1.5. With x at its upper bound the row has room for a move of x
    // to 0 but for 4.5, which rounding to a double loses.
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![9.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1e17];
    lp.integrality_.clear();
    lp.row_lower_ = vec![4.5];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 3.0];
    check(&lp, 1.5);

    // min x, (1 + s) y + 2^-26 x >= 1.0 / s + 2, y + z <= 1.0 / s + 51, x and z in
    // [0, 100], y in [0, 1.0 / s + 1], y and z integer, s = 2^-40. The optimum is 0
    // with y at its upper bound, where the first row has a slack of s. With x at
    // its upper bound its activity exceeds the side by less than the spacing of
    // doubles
    let s = ldexp(1.0, -40);
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![100.0, 1.0 / s + 1.0, 100.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1.0 / s + 2.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 1.0 / s + 51.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![ldexp(1.0, -26), 1.0 + s, 1.0, 1.0];
    check(&lp, 0.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn weakly_dominated_column_small_cost() {
    // min 5e-8 x + 0.001 y, x + 1e5 y >= 1e5, 0 <= x <= 2e5, y binary. The
    // optimum is 0.001 at y = 1. Fixing x at its upper bound because its cost is
    // less than the dual feasibility tolerance costs 0.01.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![5e-8, 0.001];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![2e5, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![1e5];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1e5];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 0.001).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_integer_row_side() {
    // 2 x + 100 y + z = 107.9999986, w + z <= 0, x in [0, 4], y binary, w and z
    // non-negative. The only solution is x = 3.9999993, y = 1, so x must not be
    // taken for an integer because it is within the feasibility tolerance of one.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![4.0, 1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![107.9999986, -kHighsInf];
    lp.row_upper_ = vec![107.9999986, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 3, 2, 3];
    lp.a_matrix_.value_ = vec![2.0, 100.0, 1.0, 1.0, 1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_solution().col_value[0] - 3.9999993).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn singleton_column_implied_bound() {
    // min -9e-8 x - 0.021 y + 2.7e-6 z,
    // -3 x - 700000 y + 90 z = -599820.05599988, -4 n - 3000 y >= -0.00024005,
    // x in [0, 200000], z in [0, 2], y >= 0, n >= 0 and integer. Optimal at
    // n = 0, y = 8.0016...e-8, any z. The implied bound of a singleton column
    // may miss the column's bound by rounding errors only: the dual bound that
    // follows from it fixes other columns.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, -0.00000009, -0.021, 2.7e-06];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 200000.0, kHighsInf, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-599820.05599988, -0.00024005];
    lp.row_upper_ = vec![-599820.05599988, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![1, 2, 3, 0, 2];
    lp.a_matrix_.value_ = vec![-3.0, -700000.0, 90.0, -4.0, -3000.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 0.0179946016799).abs() < 1e-9);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_fixing_slack() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    // otherwise the heuristic solves the last model despite the wrong reduction
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    // min -10 x + 10 y, x - y - 0.01 z = -0.0095008, x <= 5e-4, z <= 1
    // with a free-standing integer column. The largest x and the largest z miss
    // the side by 8e-7. Fixing x at its upper bound then needs z = 1.00008. The
    // optimum is -0.004992 at x = 4.992e-4 and z = 1.
    let mut equation = HighsLp::default();
    equation.num_col_ = 4;
    equation.num_row_ = 1;
    equation.col_cost_ = vec![-10.0, 10.0, 0.0, 0.0];
    equation.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    equation.col_upper_ = vec![5e-4, kHighsInf, 1.0, kHighsInf];
    equation.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    equation.row_lower_ = vec![-0.0095008];
    equation.row_upper_ = vec![-0.0095008];
    equation.a_matrix_.format_ = MatrixFormat::kRowwise;
    equation.a_matrix_.start_ = vec![0, 3];
    equation.a_matrix_.index_ = vec![0, 1, 2];
    equation.a_matrix_.value_ = vec![1.0, -1.0, -0.01];

    // The same with a column w <= 2^27 in the row, and numbers that are exact in
    // doubles: min -2^-20 (x + w) + 10 y, x - y - 2^-7 z + w = side, x <= 2^-11.
    // The largest activity misses the side by 2^-20, 7e-15 of the
    // side. The optimum is -128 up to 1e-9.
    let mut large_term = equation.clone();
    large_term.col_cost_ = vec![-ldexp(1.0, -20), 10.0, 0.0, -ldexp(1.0, -20)];
    large_term.col_upper_ = vec![ldexp(1.0, -11), kHighsInf, 1.0, ldexp(1.0, 27)];
    large_term.integrality_[3] = HighsVarType::kContinuous;
    large_term.num_col_ = 5;
    large_term.col_cost_.push(0.0);
    large_term.col_lower_.push(0.0);
    large_term.col_upper_.push(kHighsInf);
    large_term.integrality_.push(HighsVarType::kInteger);
    large_term.row_lower_ = vec![ldexp(1.0, 27) + ldexp(1.0, -11) - ldexp(1.0, -7) - ldexp(1.0, -20)];
    large_term.row_upper_ = large_term.row_lower_.clone();
    large_term.a_matrix_.start_ = vec![0, 4];
    large_term.a_matrix_.index_ = vec![0, 1, 2, 3];
    large_term.a_matrix_.value_ = vec![1.0, -1.0, -ldexp(1.0, -7), 1.0];

    // min 1e-6 x - y - 1e-4 z, x + z <= 59999.99999998,
    //   -x + 1e6 y + 100 z <= 940000.00000002, x <= 60000, y binary, z <= 1
    // y = 1 implies x >= 59999.99999998. Substituting x = 60000 y instead
    // violates the first row, which leaves y = 0 and -1e-4. The optimum is -0.94.
    let mut substitution = HighsLp::default();
    substitution.num_col_ = 3;
    substitution.num_row_ = 2;
    substitution.col_cost_ = vec![1e-6, -1.0, -1e-4];
    substitution.col_lower_ = vec![0.0, 0.0, 0.0];
    substitution.col_upper_ = vec![60000.0, 1.0, 1.0];
    substitution.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    substitution.row_lower_ = vec![-kHighsInf, -kHighsInf];
    substitution.row_upper_ = vec![59999.99999998, 940000.00000002];
    substitution.a_matrix_.format_ = MatrixFormat::kRowwise;
    substitution.a_matrix_.start_ = vec![0, 2, 5];
    substitution.a_matrix_.index_ = vec![0, 2, 0, 1, 2];
    substitution.a_matrix_.value_ = vec![1.0, 1.0, -1.0, 1e6, 100.0];

    // min -1.25 x - 2^-10 y - 2^-16 z - 2^-12 w,
    //   3.5 x - 3.5 y - 1.5 w >= -86016 + 35 * 2^-17,
    //   81920 x - 2 y <= -49145.75, y - 4 z <= 24576 + 5 * 2^-22,
    //   x <= 2, -3 <= z <= 0 integer, w <= 2^-8
    // The third row misses redundancy by 5 * 2^-22 at z = 0.
    let mut other_row = HighsLp::default();
    other_row.num_col_ = 4;
    other_row.num_row_ = 3;
    other_row.col_cost_ = vec![-1.25, -ldexp(1.0, -10), -ldexp(1.0, -16), -ldexp(1.0, -12)];
    other_row.col_lower_ = vec![0.0, 0.0, -3.0, 0.0];
    other_row.col_upper_ = vec![2.0, kHighsInf, 0.0, ldexp(1.0, -8)];
    other_row.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    other_row.row_lower_ = vec![-86016.0 + ldexp(35.0, -17), -kHighsInf, -kHighsInf];
    other_row.row_upper_ = vec![kHighsInf, -49145.75, 24576.0 + ldexp(5.0, -22)];
    other_row.a_matrix_.format_ = MatrixFormat::kRowwise;
    other_row.a_matrix_.start_ = vec![0, 3, 5, 7];
    other_row.a_matrix_.index_ = vec![0, 1, 3, 0, 1, 1, 2];
    other_row.a_matrix_.value_ = vec![3.5, -3.5, -1.5, 81920.0, -2.0, 1.0, -4.0];

    for (lp, optimum) in [(equation, -0.004992), (large_term, -128.0), (substitution, -0.94), (other_row, -24.00009536743164)] {
        for presolve in ["off", "on"] {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < 2e-5);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn parallel_columns_small_cost_difference() {
    // min 2.05e-7 x + 1.55e-7 y + 0.001 z + 0.017 b
    //   x + y + 1e5 b >= 1e5, x + y + 4e4 z + 9e4 b >= 9e4
    // with y <= 2e5, z <= 2 and b <= 1 integer. The optimum is 0.0155 at y = 1e5.
    // The columns x and y are parallel, and y is cheaper by less than the dual
    // feasibility tolerance. Fixing y at 0 in favour of x gives 0.017.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.05e-7, 1.55e-7, 0.001, 0.017];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 2e5, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1e5, 9e4];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7];
    lp.a_matrix_.index_ = vec![0, 1, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1e5, 1.0, 1.0, 4e4, 9e4];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 0.0155).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equation_tolerances() {
    // Each model has an integer column of its own, so that it is a MIP.
    // min -15 * 2^-27 x - 191 * 2^-23 y, 5 x + 1024 y = 5 * 2^21, y <= 1
    // Substituting y leaves x a cost of -5.8e-10, which matters at x = 2^21. The
    // optimum is -0.234375.
    let mut cost = HighsLp::default();
    cost.num_col_ = 3;
    cost.num_row_ = 1;
    cost.col_cost_ = vec![-ldexp(15.0, -27), -ldexp(191.0, -23), 0.0];
    cost.col_lower_ = vec![0.0, 0.0, 0.0];
    cost.col_upper_ = vec![kHighsInf, 1.0, 1.0];
    cost.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    cost.row_lower_ = vec![ldexp(5.0, 21)];
    cost.row_upper_ = cost.row_lower_.clone();
    cost.a_matrix_.format_ = MatrixFormat::kRowwise;
    cost.a_matrix_.start_ = vec![0, 2];
    cost.a_matrix_.index_ = vec![0, 1];
    cost.a_matrix_.value_ = vec![5.0, 1024.0];

    // min 2048.75 x + 0.328125 k + 6144 y, x >= 1,
    //   128 x + 56 k + 1048576 y >= 5243231.5625, k <= 4 integer, y <= 5
    // The second row is an equation at the optimum. With k = 4, x >= 1 then
    // implies y <= 5 - 4e-7. At y = 5, x would be 0.9966. The optimum is
    // 32770.0625 - 0.0025634765625.
    let mut bound = cost.clone();
    bound.num_row_ = 2;
    bound.col_cost_ = vec![2048.75, 0.328125, 6144.0];
    bound.col_upper_ = vec![32768.0, 4.0, 5.0];
    bound.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    bound.row_lower_ = vec![524288.0, 5243231.5625];
    bound.row_upper_ = vec![kHighsInf, kHighsInf];
    bound.a_matrix_.start_ = vec![0, 1, 4];
    bound.a_matrix_.index_ = vec![0, 0, 1, 2];
    bound.a_matrix_.value_ = vec![524288.0, 128.0, 56.0, 1048576.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    for (lp, optimum) in [(cost, -0.234375), (bound, 32770.0625 - 0.0025634765625)] {
        for presolve in ["off", "on"] {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < 1e-4);
            assert!((h.get_info().mip_dual_bound - optimum).abs() < 1e-4);
        }
    }
    Highs::reset_thread_scheduler(true);
}

fn check_optimum(lp: &HighsLp, optimum: f64) {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    for presolve in [kHighsOnString, kHighsOffString] {
        h.set_option_value("presolve", presolve);
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-4);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equation_costs_cancel() {
    // The equations leave x2 a cost of -57481.195 - 125 + 57603 + 3.195 = 0. In
    // doubles it is 7.6e-12, and x2 has no bounds: the model looked unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![-3.0, -172443.585, -125.0, 4431.0, -31.95];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, 2.0, 1.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![4.0, 2.0, 1.0, 0.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 7, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 2, 3, 2, 4, 0, 1];
    lp.a_matrix_.value_ = vec![2.0, -3.0, 1.0, -13.0, 1.0, 0.1, 1.0, 0.4, 1e-5];
    check_optimum(&lp, 119390.39);
}

#[test]
fn doubleton_equation_small_cost_stays() {
    // x1 = x2 leaves x1 a cost of 5.08e-11, which is no rounding error. Each unit
    // of x3 lets x1 fall by one, and x3 can be 5e9. At the optimum x0 = 1 and
    // x1 = -5000000742
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-15.0, -69.1499999999492, 69.15, 5.08e-12];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf, 5e9];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, -742.0];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![1, 2, 1, 3];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];
    check_optimum(&lp, -15.2286000376936);
}

#[test]
fn aggregator_small_costs() {
    // min -3 * 2^-34 x + 2^-35 y, 7 x + 7 y <= 7 * 2^21, 2 x + y >= 2^22,
    //   x <= 2^21, and an integer column of its own
    // Substituting y leaves x a cost of -7 * 2^-35, which matters at x = 2^21.
    // The optimum is -3 * 2^-13.
    let mut cost = HighsLp::default();
    cost.num_col_ = 3;
    cost.num_row_ = 2;
    cost.col_cost_ = vec![-ldexp(3.0, -34), ldexp(1.0, -35), 0.0];
    cost.col_lower_ = vec![0.0, 0.0, 0.0];
    cost.col_upper_ = vec![ldexp(1.0, 21), kHighsInf, 2.0];
    cost.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    cost.row_lower_ = vec![-kHighsInf, ldexp(1.0, 22)];
    cost.row_upper_ = vec![ldexp(7.0, 21), kHighsInf];
    cost.a_matrix_.format_ = MatrixFormat::kRowwise;
    cost.a_matrix_.start_ = vec![0, 2, 4];
    cost.a_matrix_.index_ = vec![0, 1, 0, 1];
    cost.a_matrix_.value_ = vec![7.0, 7.0, 2.0, 1.0];

    // min 3 * 2^-22 x + 0.046875 y + 2^-24 k - 2^-20 u,
    //   1.5 x + 98304 y - 2 u >= 393216, 32 x + 262144 y - 24 v <= 6553600,
    //   524288 y - 6144 k - 128 u >= 524288 - 2^-18,
    //   y <= 1, k <= 3 integer, v <= 12288, u <= 1792
    // The second row is slack at the optimum of 0.1875. It was taken as an
    // equation, since its dual has the wrong sign by less than 1e-7.
    let mut dual = HighsLp::default();
    dual.num_col_ = 5;
    dual.num_row_ = 3;
    dual.col_cost_ = vec![ldexp(3.0, -22), 0.046875, ldexp(1.0, -24), 0.0, -ldexp(1.0, -20)];
    dual.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    dual.col_upper_ = vec![kHighsInf, 1.0, 3.0, 12288.0, 1792.0];
    dual.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    dual.row_lower_ = vec![393216.0, -kHighsInf, 524288.0 - ldexp(1.0, -18)];
    dual.row_upper_ = vec![kHighsInf, 6553600.0, kHighsInf];
    dual.a_matrix_.format_ = MatrixFormat::kRowwise;
    dual.a_matrix_.start_ = vec![0, 3, 6, 9];
    dual.a_matrix_.index_ = vec![0, 1, 4, 0, 1, 3, 1, 2, 4];
    dual.a_matrix_.value_ = vec![1.5, 98304.0, -2.0, 32.0, 262144.0, -24.0, 524288.0, -6144.0, -128.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    for (lp, optimum) in [(cost, -ldexp(3.0, -13)), (dual, 0.1875)] {
        for presolve in ["off", "on"] {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < 1e-5);
            assert!((h.get_info().mip_dual_bound - optimum).abs() < 1e-5);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn repair_lp_fresh_factor() {
    // min 0.005 x + 5e-5 y + 2e-8 z, 70000 n + y >= 350000.9999991,
    // 500000 x + 5000 y + z >= 5034.995500004, 9 n - 5 z <= 45,
    // 100 n - 3 y = 497.0000027, n integer, 0 <= x <= 7e-5, 0 <= y <= 1,
    // 0 <= z <= 5e5. The point of the root LP misses a row, and the LP that
    // repairs it used to end with a point that misses a row as well.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.005, 5e-5, 2e-8];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 7e-5, 1.0, 500000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![350000.9999991, 5034.995500004, -kHighsInf, 497.0000027];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 45.0, 497.0000027];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 7, 9];
    lp.a_matrix_.index_ = vec![0, 2, 1, 2, 3, 0, 3, 0, 2];
    lp.a_matrix_.value_ = vec![70000.0, 1.0, 500000.0, 5000.0, 1.0, 9.0, -5.0, 100.0, -3.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // This heuristic finds a point that is 3.5e-7 worse than the optimum. Then
    // the search only looks for one that is better by more than the tolerance
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 5.0349955e-05).abs() < 1e-9);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn forcing_column_small_cost() {
    // min -9 c x + 4 c y + c w - z / 4 with c = 2^-29, subject to
    // 9 x - 4 y - 4 w <= -2^32 and w + 2^26 z <= 2^29, where x, y >= 0,
    // 0 <= w <= 2^29 and z is an integer in [0, 8]. The optimum is 5, at
    // x = z = 0 and y = w = 2^29. The cost of y is less than the dual feasibility
    // tolerance. Taking y as a forcing column drops that cost and the first row,
    // so nothing asks for w any more, and the point returned costs 6.
    let c = ldexp(1.0, -29);
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-9.0 * c, 4.0 * c, c, -0.25];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, ldexp(1.0, 29), 8.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-ldexp(1.0, 32), ldexp(1.0, 29)];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 2, 3];
    lp.a_matrix_.value_ = vec![9.0, -4.0, -4.0, 1.0, ldexp(1.0, 26)];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // merging parallel columns has a tolerance on costs of its own, which makes
    // the dual bound of this model wrong
    assert_eq!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleParallelRowsAndCols), HighsStatus::kOk);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 5.0).abs() < 1e-5);
        assert!((h.get_info().mip_dual_bound - 5.0).abs() < 1e-5);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn forcing_row_slack() {
    // Found by mip-torture's wrong-false-infeasible-66be8f80. The rows
    //   scale * x + scale * y >= scale and coef * x + y + w <= 1
    // leave x = 0, y = 1, w = 0 as the only feasible point. The upper bound of x
    // lets the activity of the first row exceed its side by less than the
    // feasibility tolerance. Taking it as a forcing row fixes x at that bound and
    // violates the second row.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for mip in [true, false] {
        let slack = if mip { 5e-7 } else { 5e-8 };
        for (first_scale, coef) in [(1.0 / 512.0, 160.0), (1.0, 1000.0)] {
            // the first row as >= and as <= inequality
            for sign in [1.0, -1.0] {
                let scale = sign * first_scale;
                let mut lp = HighsLp::default();
                lp.num_col_ = 3;
                lp.num_row_ = 2;
                lp.col_cost_ = vec![1.0, 1.0, -1.0];
                lp.col_lower_ = vec![0.0, 0.0, 0.0];
                lp.col_upper_ = vec![slack / first_scale, 1.0, 3.0];
                if mip {
                    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
                }
                lp.row_lower_ = vec![if sign > 0.0 { scale } else { -kHighsInf }, -kHighsInf];
                lp.row_upper_ = vec![if sign > 0.0 { kHighsInf } else { scale }, 1.0];
                lp.a_matrix_.format_ = MatrixFormat::kRowwise;
                lp.a_matrix_.start_ = vec![0, 2, 5];
                lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2];
                lp.a_matrix_.value_ = vec![scale, scale, coef, 1.0, 1.0];
                for presolve in ["off", "on"] {
                    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
                    assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
                    assert_eq!(h.run(), HighsStatus::kOk);
                    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                    assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-5);
                }
            }
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn repair_lp_without_presolve() {
    // Two feasible MIPs for which the point of the root LP misses a row, and
    // presolve spoils the LP that repairs it. Both used to end as infeasible.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    // MIP presolve would solve them before a repair LP is needed
    assert_eq!(h.set_option_value("presolve", kHighsOffString), HighsStatus::kOk);
    let mut solve = |mut lp: HighsLp, optimum: f64| {
        lp.sense_ = ObjSense::kMaximize;
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6 * optimum.abs());
    };

    // The repair LP comes back from postsolve with a violated row.
    // n = 4 and x3 = 600000, so x1 = 0.5 and x5 = 300.0625
    let mut violated = HighsLp::default();
    violated.num_col_ = 6;
    violated.num_row_ = 6;
    violated.col_cost_ = vec![0.0, -4e-6, 0.0, 0.0, 0.04, -8e-10];
    violated.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    violated.col_upper_ = vec![4.0, kHighsInf, 3.0, 600000.0, kHighsInf, kHighsInf];
    violated.integrality_ = vec![HighsVarType::kContinuous; 6];
    violated.integrality_[0] = HighsVarType::kInteger;
    violated.row_lower_ = vec![2402402.0, -200.0, 5399999.999999976, 0.0, 5154000.0, 3600013.0];
    violated.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 0.0, kHighsInf, kHighsInf];
    violated.a_matrix_.start_ = vec![0, 4, 6, 9, 10, 14, 18];
    violated.a_matrix_.index_ = vec![0, 1, 4, 5, 1, 5, 0, 3, 4, 4, 1, 2, 3, 5, 1, 2, 3, 4];
    violated.a_matrix_.value_ = vec![600000.0, 3.0, -400000.0, 8.0, -4000.0, 6.0, 900000.0, 3.0, -70.0, -4.0, 700000.0, 800.0, 8.0, 6.0, 8.0, 3.0, 6.0, -70000.0];
    solve(violated, -4e-6 * 0.5 - 8e-10 * 300.0625);

    // Presolve finds the repair LP infeasible.
    // x6 = 1e-4, so x2 = 300000 and x5 = (7 * 300000 + 4e-4 - 2e6) / 3000
    let mut infeasible = HighsLp::default();
    infeasible.num_col_ = 7;
    infeasible.num_row_ = 5;
    infeasible.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 6e-6, 0.0];
    infeasible.col_lower_ = vec![0.0; 7];
    infeasible.col_upper_ = vec![kHighsInf; 7];
    infeasible.col_upper_[1] = 1.0;
    infeasible.integrality_ = vec![HighsVarType::kContinuous; 7];
    infeasible.integrality_[1] = HighsVarType::kInteger;
    infeasible.row_lower_ = vec![-2700000.0005, 90.0, -kHighsInf, 1800000.0, 2000000.0];
    infeasible.row_upper_ = vec![-2700000.0005, kHighsInf, 1e-9, kHighsInf, kHighsInf];
    infeasible.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 11];
    infeasible.a_matrix_.index_ = vec![2, 6, 0, 6, 0, 3, 2, 4, 2, 5, 6];
    infeasible.a_matrix_.value_ = vec![-9.0, -5.0, -50.0, 900000.0, 7.0, 4.0, 6.0, -100.0, 7.0, -3000.0, 4.0];
    solve(infeasible, 6e-6 * (7.0 * 300000.0 + 4e-4 - 2e6) / 3000.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn forcing_row_rounding() {
    // Found by mip-torture's incomplete-must-solve-41e2d67f. The only feasible
    // point is (3/8, 3/8, 0, 7/4, 11/8). Presolve divides by 3, so that a row
    // that is forcing misses its side by a rounding error of 4e-16. If it is not
    // taken as a forcing row, a later reduction gives a point that violates rows
    // by 0.5. Simplex or crossover would repair that point, so switch both off.
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_upper_ = vec![1.0, 1.0, 5.0, 3.0, 4.0];
    lp.row_lower_ = vec![1.75, 5.25, 4.125, -kHighsInf, 0.0, -1.375, 1.75];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 4.625, 3.125, 0.0, -1.375, 1.75];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8, 11, 12, 14, 16];
    lp.a_matrix_.index_ = vec![0, 4, 1, 3, 4, 0, 3, 4, 2, 3, 4, 2, 2, 4, 1, 4];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0, 1.0, -1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 3.0, -1.0, 1.0, 1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("solver", kIpxString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 1.75).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn crossed_implied_row_dual_bounds() {
    // Columns bound the dual of the ranged row in opposite directions, since the
    // bounds of one are implied by the row and the bounds of the other, and vice
    // versa. The two bounds on the row dual do not hold together.
    let solve = |lp: &HighsLp, use_ipm: bool, solution: &[f64]| {
        let mut h = Highs::default();
        h.set_option_value("output_flag", dev_run);
        if use_ipm {
            // simplex or crossover would repair a wrong point
            assert_eq!(h.set_option_value("solver", kIpxString), HighsStatus::kOk);
            assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);
        }
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);

        // check the primal values, that the duals add up to the costs, and that a
        // dual is positive only at a lower bound and negative only at an upper one
        let s = h.get_solution();
        let check_dual = |dual: f64, value: f64, lower: f64, upper: f64| {
            if dual > 1e-6 {
                assert!((value - lower).abs() < 1e-6);
            }
            if dual < -1e-6 {
                assert!((value - upper).abs() < 1e-6);
            }
        };
        let mut cost = s.col_dual.clone();
        for i in 0..lp.num_row_ as usize {
            check_dual(s.row_dual[i], s.row_value[i], lp.row_lower_[i], lp.row_upper_[i]);
            for k in lp.a_matrix_.start_[i] as usize..lp.a_matrix_.start_[i + 1] as usize {
                cost[lp.a_matrix_.index_[k] as usize] += lp.a_matrix_.value_[k] * s.row_dual[i];
            }
        }
        for j in 0..lp.num_col_ as usize {
            assert!((s.col_value[j] - solution[j]).abs() < 1e-6);
            assert!((cost[j] - lp.col_cost_[j]).abs() < 1e-6);
            check_dual(s.col_dual[j], s.col_value[j], lp.col_lower_[j], lp.col_upper_[j]);
        }
        Highs::reset_thread_scheduler(true);
    };

    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.5, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![-1.0, 1.0];

    // the first column used to be substituted with the wrong side of the row,
    // which gives -1 for the second
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.125, 1.0];
    lp.row_lower_ = vec![-1.0];
    lp.row_upper_ = vec![0.0];
    solve(&lp, true, &[0.0, 0.0]);

    // the row dual used to have the wrong sign
    lp.col_lower_ = vec![0.875, 0.375];
    lp.col_upper_ = vec![1.875, kHighsInf];
    lp.row_lower_ = vec![-1.0];
    lp.row_upper_ = vec![-0.5];
    solve(&lp, true, &[0.875, 0.375]);

    // correcting the sign of the row dual must keep the basis consistent
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 1.0, 0.5];
    lp.col_lower_ = vec![1.375, 1.75, 1.5];
    lp.col_upper_ = vec![1.875, 2.25, 2.625];
    lp.row_lower_ = vec![-kHighsInf, 3.625];
    lp.row_upper_ = vec![-2.0, 4.125];
    lp.a_matrix_.start_ = vec![0, 1, 4];
    lp.a_matrix_.index_ = vec![2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, -1.0, 2.0];
    solve(&lp, false, &[1.875, 1.75, 2.0]);

    // bounds on a row dual that cross must be kept if one of them comes from a
    // column without a bound, since they prove that this LP is not bounded:
    // presolve used to reduce it to empty, with the wrong sign for two duals
    let mut unbounded = HighsLp::default();
    unbounded.num_col_ = 3;
    unbounded.num_row_ = 2;
    unbounded.sense_ = ObjSense::kMaximize;
    unbounded.col_cost_ = vec![0.0, 1.0, -1.0];
    unbounded.col_lower_ = vec![0.0, 0.0, -kHighsInf];
    unbounded.col_upper_ = vec![kHighsInf; 3];
    unbounded.row_lower_ = vec![-kHighsInf, 0.0];
    unbounded.row_upper_ = vec![0.0, kHighsInf];
    unbounded.a_matrix_.format_ = MatrixFormat::kRowwise;
    unbounded.a_matrix_.start_ = vec![0, 3, 5];
    unbounded.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
    unbounded.a_matrix_.value_ = vec![1.0, -2.0, 1.0, 2.0, -1.0];
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.set_option_value("solver", kIpxString), HighsStatus::kOk);
    assert_eq!(h.set_option_value("run_crossover", kHighsOffString), HighsStatus::kOk);
    assert_eq!(h.pass_model(unbounded.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kUnbounded);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_bound_tolerance() {
    // An implied bound that misses the bound of its column by less than the
    // feasibility tolerance used to count as implying it. Large coefficients in
    // other rows multiply the miss, and the MIP was called infeasible. The
    // optimum is computed in exact arithmetic
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![2.0, 0.5, 0.19, -2e-5, 0.0, 1.91e-5, 0.014, 0.0, 0.0];
    lp.col_lower_ = vec![-2.0, 0.0, 0.0, -18432.0, 0.0, -131072.0, 0.0, 0.0, -0.0002441];
    lp.col_upper_ = vec![kHighsInf, 0.0068359375, kHighsInf, 0.0, 0.0000762939453125, kHighsInf, 0.002, kHighsInf, 0.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 9];
    lp.integrality_[7] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.22974, -kHighsInf, 10000.0, 393230.975830078125];
    lp.row_upper_ = vec![0.22974, 300.0, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 12, 15];
    lp.a_matrix_.index_ = vec![4, 7, 8, 0, 1, 3, 7, 2, 3, 5, 6, 8, 0, 4, 6];
    lp.a_matrix_.value_ = vec![-16.0, 0.078125, 14.0, 2.0, 30000.0, -0.44, 60.0, -2000.0, 0.12, -0.16, -100.0, -40000.0, -196608.0, 197000.0, -300.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + 5.19051759439883).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
#[ignore = "needs domain (C++ 5bd7c75ef)"]
fn dual_fix_probing_slack() {
    // max -6x + 4y - z, x in {0..3}, y in {-3..0}, 0 <= z <= 9. The first row,
    // times 16, is 3x - 2y + z >= 12.000008. Dual-fix probing used to take it as
    // redundant at x = 2, y = -3, z = 0, where it misses its side by 5e-7, and
    // fixed z = 0. Propagating the row then cut off x = 2, which left -26. The
    // optimum is -24.000008, and -24 at z = 0 is within the tolerance
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![-6.0, 0.0, 4.0, -1.0];
    lp.col_lower_ = vec![0.0, -9.0, -3.0, 0.0];
    lp.col_upper_ = vec![3.0, 0.0, 0.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.7500005, -kHighsInf, -4.0, -16.0];
    lp.row_upper_ = vec![kHighsInf, -1.06250025, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12];
    lp.a_matrix_.index_ = vec![0, 2, 3, 0, 1, 2, 0, 1, 2, 0, 2, 3];
    lp.a_matrix_.value_ = vec![0.1875, -0.125, 0.0625, -0.25, 0.03125, 0.25, -0.5, 0.5, 1.0, -4.0, 2.0, -2.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 24.000008).abs() < 1e-5);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn fourier_motzkin_postsolve_slack() {
    // Presolve removes a row that Fourier-Motzkin elimination made although it is
    // missed by less than the feasibility tolerance. The limits on the eliminated
    // column then cross. Postsolve used to take the lower one, which violated the
    // other side by 8e-6 in the first MIP and by 6.4e-5 in the second, and both
    // ended in a solve error. The optima without a tolerance are 19.000016 and
    // -13, and points within it have 13.000016 and -9
    let mut bound_violated = HighsLp::default();
    bound_violated.num_col_ = 5;
    bound_violated.num_row_ = 4;
    bound_violated.col_cost_ = vec![0.0, 3.0, 1.0, 7.0, 2.0];
    bound_violated.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    bound_violated.col_upper_ = vec![9.0, 2.0, 1.0, 2.0, 9.0];
    bound_violated.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    bound_violated.row_lower_ = vec![0.156250125, 0.1875005, -4.0, -kHighsInf];
    bound_violated.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 10.0];
    bound_violated.a_matrix_.format_ = MatrixFormat::kRowwise;
    bound_violated.a_matrix_.start_ = vec![0, 3, 5, 7, 10];
    bound_violated.a_matrix_.index_ = vec![0, 2, 3, 1, 4, 2, 4, 0, 1, 2];
    bound_violated.a_matrix_.value_ = vec![0.015625, 0.03125, 0.015625, 0.125, 0.0625, -1.0, -1.0, 1.0, 1.0, 3.0];

    let mut row_violated = HighsLp::default();
    row_violated.num_col_ = 5;
    row_violated.num_row_ = 2;
    row_violated.sense_ = ObjSense::kMaximize;
    row_violated.col_cost_ = vec![-1.0, -3.0, 0.0, -8.0, -4.0];
    row_violated.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    row_violated.col_upper_ = vec![2.0, 3.0, 9.0, 1.0, 3.0];
    row_violated.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    row_violated.row_lower_ = vec![1.4375005, -88.0];
    row_violated.row_upper_ = vec![kHighsInf, kHighsInf];
    row_violated.a_matrix_.format_ = MatrixFormat::kRowwise;
    row_violated.a_matrix_.start_ = vec![0, 3, 8];
    row_violated.a_matrix_.index_ = vec![1, 2, 4, 0, 1, 2, 3, 4];
    row_violated.a_matrix_.value_ = vec![0.375, 0.0625, 0.125, -8.0, -16.0, -8.0, -16.0, -8.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for (lp, optimum) in [(bound_violated, 19.000016), (row_violated, -13.0)] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        // not worse than the optimum without a tolerance
        assert!(lp.sense_ as i32 as f64 * (h.get_info().objective_function_value - optimum) < 1e-5);
        let x = &h.get_solution().col_value;
        for col in 0..lp.num_col_ as usize {
            assert!(x[col] >= lp.col_lower_[col] - 1e-6);
            assert!(x[col] <= lp.col_upper_[col] + 1e-6);
        }
        for row in 0..lp.num_row_ as usize {
            let mut activity = 0.0;
            for k in lp.a_matrix_.start_[row] as usize..lp.a_matrix_.start_[row + 1] as usize {
                activity += lp.a_matrix_.value_[k] * x[lp.a_matrix_.index_[k] as usize];
            }
            assert!(activity >= lp.row_lower_[row] - 1e-6);
            assert!(activity <= lp.row_upper_[row] + 1e-6);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn aggregator_keeps_symmetry() {
    // Two identical blocks of a binary and three continuous columns, joined by
    // two equations. The aggregator substitutes a column of one block, and then
    // no symmetry is left, so presolve has to start again without it.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 10;
    lp.col_cost_ = vec![1.0, 1.0, -4.0, -2.0, 1.0, 1.0, -4.0, -2.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 1.0, 2.0, 5.0, 1.0, 1.0, 2.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf; 8];
    lp.row_lower_.extend([7.0, 9.0]);
    lp.row_upper_ = vec![6.0, 0.0, 1.0, 1.0, 6.0, 0.0, 1.0, 1.0, 7.0, 9.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 11, 15, 19, 23, 26, 30];
    lp.a_matrix_.index_ = vec![0, 1, 2, 9, 0, 2, 8, 9, 0, 2, 8, 0, 1, 2, 9, 4, 5, 6, 9, 4, 6, 8, 9, 4, 6, 8, 4, 5, 6, 9];
    lp.a_matrix_.value_ = vec![1.0, 3.0, -4.0, 2.0, 2.0, 3.0, 3.0, 2.0, -3.0, 3.0, 2.0, 5.0, -4.0, -4.0, 1.0, 1.0, 3.0, -4.0, 2.0, 2.0, 3.0, 3.0, 2.0, -3.0, 3.0, 2.0, 5.0, -4.0, -4.0, 1.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(h.presolve(), HighsStatus::kOk);
    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(h.get_presolved_lp(), 1e-9);
    assert!(detection.initialize_detection(None, kHighsInf));
    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);
    assert!(symmetries.num_generators > 0);

    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(double_equal(h.get_info().objective_function_value, -55.0 / 7.0));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn aggregator_removes_all_columns() {
    // Columns 0 and 3 are interchangeable, and the aggregator leaves no column at
    // all, so there is no model to look for the remaining symmetry in
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![-2.0, 2.0, 2.0, -2.0, -3.0];
    lp.col_lower_ = vec![1.0, 1.0, 1.0, 1.0, 0.0];
    lp.col_upper_ = vec![2.0, 8.0, 8.0, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 6.0];
    lp.row_upper_ = vec![4.0, 4.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 12];
    lp.a_matrix_.index_ = vec![0, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.0; 12];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value == 4.0);
    Highs::reset_thread_scheduler(true);
}

/// Items of two kinds go into three bins, which cost something to open. All
/// items have to be packed. Columns 0, 1, 2 open the bins, and column 3 + 3 * i
/// + b puts item i into bin b. The items 0 and 1 are of the first kind
fn items_in_bins() -> HighsLp {
    let capacity = [28.0, 34.0, 27.0];
    let size = [11.0, 10.0];
    let cost = [[8.0, 4.0, 3.0], [6.0, 9.0, 5.0]];
    let mut lp = HighsLp::default();
    lp.num_col_ = 21;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![9.0, 29.0, 8.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0];
    for b in 0..3 {
        lp.a_matrix_.index_.push(6 + b);
        lp.a_matrix_.value_.push(-capacity[b as usize]);
        lp.a_matrix_.start_.push(b + 1);
    }
    for i in 0..6 {
        let kind = if i < 2 { 0 } else { 1 };
        for b in 0..3 {
            lp.col_cost_.push(cost[kind][b as usize]);
            lp.a_matrix_.index_.extend([i, 6 + b]);
            lp.a_matrix_.value_.extend([1.0, size[kind]]);
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
    }
    lp.col_lower_ = vec![0.0; 21];
    lp.col_upper_ = vec![1.0; 21];
    lp.integrality_ = vec![HighsVarType::kInteger; 21];
    lp.row_lower_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    lp.set_matrix_dimensions();
    lp
}

/// The violation of the rows, and the objective
fn evaluate(lp: &HighsLp, x: &[f64]) -> (f64, f64) {
    let mut row_value = Vec::new();
    calculate_row_values_quad(lp, x, &mut row_value, -1);
    let mut violation = 0.0f64;
    let mut objective = lp.offset_;
    for row in 0..lp.num_row_ as usize {
        violation = violation.max(lp.row_lower_[row] - row_value[row]).max(row_value[row] - lp.row_upper_[row]);
    }
    for col in 0..lp.num_col_ as usize {
        objective += lp.col_cost_[col] * x[col];
    }
    (violation, objective)
}

/// A point of `items_in_bins`: items 0, 2 into bin 0, items 1, 3 into bin 1,
/// and items 4, 5 into bin 2
fn packed_items() -> Vec<f64> {
    let mut x = vec![0.0; 21];
    for col in [0, 1, 2, 3, 3 + 4, 3 + 6, 3 + 10, 3 + 14, 3 + 17] {
        x[col] = 1.0;
    }
    x
}

#[test]
fn merge_columns_model() {
    // The items of a kind are interchangeable, so for each bin and kind there is
    // one column left, the number of items
    let lp = items_in_bins();
    let mut merged = lp.clone();
    let mut merging = HighsColumnMerging::new(&merged);
    assert!(merging.find_classes(&merged, 0.5, 1e-9));
    assert_eq!(merging.num_classes(), 6);
    // the largest sides that the rows had: those of the two kinds of items, then
    // those of the bins
    let mut row_magnitude = vec![5.0, 3.0, 1.0, 9.0, 2.0, 4.0, 10.0, 20.0, 30.0];
    let mut cost_error: Vec<f64> = (0..lp.num_col_).map(f64::from).collect();
    merging.merge_model(&mut merged, &mut row_magnitude, &mut cost_error);
    let mut stack = HighsPostsolveStack::default();
    stack.initialize_index_maps(lp.num_row_, lp.num_col_);
    merging.add_reduction(&mut stack);
    assert_eq!(merged.num_col_, 9);
    assert_eq!(merged.num_row_, 5);
    // a row of items is multiplied by the number of items, and a merged row is as
    // exact as the least exact one of its class
    assert_eq!(row_magnitude, [10.0, 36.0, 10.0, 20.0, 30.0]);
    // so is the cost of a merged column. the new columns come last
    assert_eq!(cost_error, [0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 18.0, 19.0, 20.0]);
    let size = [2.0, 2.0, 2.0, 4.0, 4.0, 4.0];
    for col in 3..9 {
        assert_eq!(merged.integrality_[col], HighsVarType::kInteger);
        assert_eq!(merged.col_upper_[col], size[col - 3]);
    }

    let x = packed_items();
    let before = evaluate(&lp, &x);
    assert_eq!(before.0, 0.0);
    let y = stack.get_reduced_primal_solution(&x);
    assert_eq!(y, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 2.0]);
    assert_eq!(evaluate(&merged, &y), before);

    // the point can come back as another order of the items
    let options = HighsOptions::default();
    let mut solution = HighsSolution::default();
    solution.value_valid = true;
    solution.col_value = y.clone();
    solution.row_value = vec![0.0; merged.num_row_ as usize];
    stack.undo_primal(&options, &mut solution, -1, false);
    assert_eq!(solution.col_value.len(), 21);
    for &value in &solution.col_value {
        assert!(value == 0.0 || value == 1.0);
    }
    assert_eq!(evaluate(&lp, &solution.col_value), before);
    assert_eq!(stack.get_reduced_primal_solution(&solution.col_value), y);
}

#[test]
#[ignore = "needs pseudocost of rc-cuts (C++ 8b413fead)"]
fn merge_columns_solve() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::Arc;

    let lp = items_in_bins();
    let optimal_objective = 76.0;
    // feasible, and not optimal
    let given = packed_items();

    let mut h = Highs::default();
    h.set_option_value("output_flag", true);
    h.set_option_value("log_to_console", dev_run);
    let merged = Arc::new(AtomicBool::new(false));
    let restarted = Arc::new(AtomicBool::new(false));
    let give_solution = Arc::new(AtomicBool::new(false));
    let (set_merged, set_restarted, give) = (merged.clone(), restarted.clone(), give_solution.clone());
    let values = given.clone();
    h.set_callback(move |kind, message, _, input| {
        if kind == kCallbackMipUserSolution {
            if give.load(Relaxed) {
                input.set_solution(values.len() as HighsInt, &values);
            }
            return;
        }
        if message.starts_with("Merging 6 classes") {
            set_merged.store(true, Relaxed);
        }
        if message.starts_with("Model after restart") {
            set_restarted.store(true, Relaxed);
        }
    });
    h.start_callback(kCallbackLogging);
    h.start_callback(kCallbackMipUserSolution);
    let solve = |h: &mut Highs| {
        merged.store(false, Relaxed);
        restarted.store(false, Relaxed);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(h.get_info().objective_function_value, optimal_objective);
        assert!(evaluate(&lp, &h.get_solution().col_value).0 <= 1e-6);
    };

    // it is on by default
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    solve(&mut h);
    assert!(merged.load(Relaxed));
    assert!(restarted.load(Relaxed));

    assert_eq!(h.set_option_value("mip_merge_columns", false), HighsStatus::kOk);
    assert_eq!(h.clear_solver(), HighsStatus::kOk);
    solve(&mut h);
    assert!(!merged.load(Relaxed));
    assert_eq!(h.set_option_value("mip_merge_columns", true), HighsStatus::kOk);

    // a start solution, and one from the callback
    assert_eq!(h.clear_solver(), HighsStatus::kOk);
    let mut start = HighsSolution::default();
    start.col_value = given;
    assert_eq!(h.set_solution(&start), HighsStatus::kOk);
    solve(&mut h);
    assert!(merged.load(Relaxed));
    assert_eq!(h.clear_solver(), HighsStatus::kOk);
    give_solution.store(true, Relaxed);
    solve(&mut h);
    assert!(merged.load(Relaxed));
    give_solution.store(false, Relaxed);

    // the rule can be switched off, and Highs::presolve does not merge
    assert_eq!(h.clear_solver(), HighsStatus::kOk);
    merged.store(false, Relaxed);
    assert_eq!(h.presolve(), HighsStatus::kOk);
    assert!(!merged.load(Relaxed));
    assert_eq!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleMergeColumns), HighsStatus::kOk);
    assert_eq!(h.clear_solver(), HighsStatus::kOk);
    solve(&mut h);
    assert!(!merged.load(Relaxed));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn merge_columns_unsound() {
    // Models with columns that look interchangeable and are not. Merging them
    // would change the optimum
    let finds_classes = |lp: &HighsLp| {
        let mut lp = lp.clone();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.set_matrix_dimensions();
        lp.a_matrix_.ensure_colwise();
        HighsColumnMerging::new(&lp).find_classes(&lp, 0.0, 1e-9)
    };
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3000.0, 3000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![-kHighsInf; 2];
    lp.row_upper_ = vec![3000.0, 3000.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0];
    assert!(finds_classes(&lp));
    // The sum of the columns can be 3000 and not be split. The optimum is 2999
    lp.a_matrix_.value_ = vec![1.0, 1.0000000009, 1.0000000009, 1.0];
    assert!(!finds_classes(&lp));

    // Columns 2 and 3 are interchangeable, but the sum of their coefficients
    // isn't a double. It is 2^61 - 1 in units of 1e-9, so it was zero for a
    // partition that rounds to nine decimals. Rows 1 and 2 then looked like row 0
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 2.0, 1e9, 1e9];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![8.0, 8.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![10.0; 3];
    lp.a_matrix_.start_ = vec![0, 2, 6, 10];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 3.0, 1.0, 3.0, 2305843009.0, 0.213693951, 1.0, 3.0, 0.213693951, 2305843009.0];
    assert!(!finds_classes(&lp));

    // The columns are the edges of two triangles, and the rows say that each
    // vertex has one of its edges. The sum of all columns has to be 3, but there
    // is no point with integers
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![1.0; 6];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0; 6];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.row_lower_ = vec![1.0; 6];
    lp.row_upper_ = vec![1.0; 6];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3];
    lp.a_matrix_.value_ = vec![1.0; 12];
    assert!(!finds_classes(&lp));
    // The edges of two squares can be chosen
    lp.num_col_ = 8;
    lp.num_row_ = 8;
    lp.col_cost_ = vec![1.0; 8];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0; 8];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![1.0; 8];
    lp.row_upper_ = vec![1.0; 8];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12, 14, 16];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4];
    lp.a_matrix_.value_ = vec![1.0; 16];
    assert!(finds_classes(&lp));
}

#[test]
fn strengthen_row_with_large_side() {
    // The row is 0.72012 (9 - u) + 0.63 (11 - v) <= 10.62072 with u = 9 - x and
    // v = 11 - y, but x and the side are larger by 2e9 and 1440240000. So
    // 0.72012 u + 0.63 v >= 2.79036, and (u, v) = (3, 1) meets that exactly. The
    // side is stored with an error of 1e-7. Strengthening the row divided it by
    // 0.0299, rounded 1.000003 up to 2, and cut off this point
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.offset_ = 12000000109.0;
    lp.col_cost_ = vec![-6.0, -5.0];
    lp.col_lower_ = vec![2000000005.0, -3.0];
    lp.col_upper_ = vec![2000000009.0, 11.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![1440240010.62072];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![0.72012, 0.63];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        // The row is met only within the tolerances, so the values can be off by
        // them
        assert_eq!(h.get_solution().col_value[0].round(), 2000000006.0);
        assert_eq!(h.get_solution().col_value[1].round(), 10.0);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn row_duals_imply_each_other() {
    // Row 3 can be used as an equation to substitute column 0, since its dual is
    // not negative as long as that of row 1 is not positive. The dual of row 1 is
    // not positive as long as that of row 3 is not negative. Presolve took both
    // rows as equations on that ground, and found this LP infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![20.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 35.0];
    lp.col_lower_ = vec![-kHighsInf; 8];
    lp.col_lower_[1] = -5.0;
    lp.col_lower_[3] = 0.0;
    lp.col_upper_ = vec![kHighsInf; 8];
    lp.col_upper_[3] = 12.0;
    lp.row_lower_ = vec![0.0, -kHighsInf, 0.0, 44.625, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 62.625, 0.0, kHighsInf, 0.0, 0.0, 44.875];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 6, 7, 8, 10, 12, 13];
    lp.a_matrix_.index_ = vec![2, 3, 6, 1, 6, 4, 4, 0, 1, 3, 2, 5, 2];
    lp.a_matrix_.value_ = vec![4.0, -1.0, 1.0, -1.0, -1.0, 1.0, -4.0, -1.0, -1.0, -6.0, -1.0, 1.0, 7.0];

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    for presolve in ["off", "on"] {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(double_equal(h.get_info().objective_function_value, -48.0));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn initial_sweep_side_error() {
    // Each LP has a solution, and removing its fixed columns takes a large value
    // from the side of a row. The small side that is left has the rounding error
    // of the large one. The initial sweep of LP presolve took it as exact, and
    // found the LP infeasible
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let mut check_presolve = |lp: &HighsLp| {
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.presolve(), HighsStatus::kOk);
        assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReducedToEmpty);
    };

    // 7.8 x + 5e-6 y = 474075084.60002,  y + z >= 5,  x = 60778857,  y <= 4
    // The first row gives y = 4, and y = 4.005 in double precision
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0, 1.0];
    lp.col_lower_ = vec![60778857.0, 0.0, 0.0];
    lp.col_upper_ = vec![60778857.0, 4.0, 9.0];
    lp.row_lower_ = vec![474075084.60002, 5.0];
    lp.row_upper_ = vec![474075084.60002, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![7.8, 5e-6, 1.0, 1.0];
    check_presolve(&lp);

    // A row says that y <= 4
    lp.num_row_ = 3;
    lp.col_upper_[1] = 9.0;
    lp.row_lower_.push(-kHighsInf);
    lp.row_upper_.push(4.0);
    lp.a_matrix_.start_.push(5);
    lp.a_matrix_.index_.push(1);
    lp.a_matrix_.value_.push(1.0);
    check_presolve(&lp);

    // 7.8 x + 5.6 y = 26518913236,  x = 189413096,  y = 4471694837
    // In double precision the side that is left is 3.8e-6
    lp.num_row_ = 1;
    lp.col_lower_ = vec![189413096.0, 4471694837.0, 0.0];
    lp.col_upper_ = vec![189413096.0, 4471694837.0, 9.0];
    lp.row_lower_ = vec![26518913236.0];
    lp.row_upper_ = vec![26518913236.0];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![7.8, 5.6];
    check_presolve(&lp);
}

#[test]
fn equations_beyond_largest_double() {
    // x_1 = 1,  x_k = -1e10 x_(k-1)  for k = 2, ..., 32
    // Presolve fixes one column after the other. The side of the last row is then
    // 1e310, so it becomes undefined. Presolve removed the row, but kept it among
    // the doubleton equations, and came back to it without end
    let num_col = 32;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = num_col;
    lp.col_cost_ = vec![0.0; num_col as usize];
    lp.col_lower_ = vec![-kHighsInf; num_col as usize];
    lp.col_upper_ = vec![kHighsInf; num_col as usize];
    lp.row_lower_ = vec![0.0; num_col as usize];
    lp.row_lower_[0] = 1.0;
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    lp.a_matrix_.start_ = vec![0, 1];
    for k in 1..num_col {
        lp.a_matrix_.index_.extend([k - 1, k]);
        lp.a_matrix_.value_.extend([1e10, 1.0]);
        lp.a_matrix_.start_.push(2 * k + 1);
    }
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    assert_ne!(h.run(), HighsStatus::kError);
    assert_ne!(*h.get_model_status(), HighsModelStatus::kOptimal);
}

#[test]
fn row_activity_after_scaling() {
    // Presolve scales a row or a column, and the scaled coefficients are rounded.
    // The stored activity of the row then missed the sum of the rounded terms,
    // with a large bound by more than the feasibility tolerance
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("mip_rel_gap", 0.0);
    let mut check = |lp: &HighsLp, optimum: f64| {
        for presolve in ["off", "on"] {
            assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
            assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
        }
    };

    // the row is scaled: min -8 x + 8 y + 2 z, 21 x - 72 y - 300000 z = -299979,
    // x and y binary, z in [0, 2e7]. The optimum is -6 at x = z = 1, y = 0. HiGHS
    // ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-8.0, 8.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 2e7];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![-299979.0];
    lp.row_upper_ = vec![-299979.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![21.0, -72.0, -300000.0];
    check(&lp, -6.0);

    // a column is scaled: min x_4 over six integer columns, one of them fixed.
    // The optimum is 56, and HiGHS ended with 57
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![0.0, 100.0, 1.0, 1e6, 80.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.row_lower_ = vec![-5862.05, 11800.0, -11733.09834];
    lp.row_upper_ = vec![-5862.05, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 8, 12];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 2, 3, 4, 5, 1, 2, 3, 5];
    lp.a_matrix_.value_ = vec![366.1, -70.56, 43.45, 141.0, -1.0, -80.0, 2.0, 3.0, -141.12, 0.00166, 86.9, -3.0];
    check(&lp, 56.0);
    Highs::reset_thread_scheduler(true);
}

fn coefficient_underflow_model(mip: bool) {
    // min -y,  x_0 = z_0 + z_1,  x_k = 1e14 x_(k-1)  for k = 1, ..., 24,
    // 6 y + 6 z_0 - x_24 <= -16,  y + 2 z_0 <= 0.25,  y in [0, 1]
    // Substituting one x after the other leads to a coefficient of 1e-336 for
    // x_24, which is zero as a double. Presolve counted it among the nonzeros of
    // its row and column, but did not store it, and HiGHS aborted. The optimum is
    // -0.25, with x_24 = 17.5 and z of 2e-335. If y is integer, it is 0
    let num_x = 25;
    let num_col = 3 + num_x;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = num_x + 2;
    lp.col_cost_ = vec![0.0; num_col as usize];
    lp.col_cost_[0] = -1.0;
    lp.col_lower_ = vec![-kHighsInf; num_col as usize];
    lp.col_upper_ = vec![kHighsInf; num_col as usize];
    for col in 0..3 {
        lp.col_lower_[col] = 0.0;
        lp.col_upper_[col] = if col == 1 { 10.0 } else { 1.0 };
    }
    lp.row_lower_ = vec![0.0; lp.num_row_ as usize];
    lp.row_upper_ = vec![0.0; lp.num_row_ as usize];
    let x = num_x as usize;
    lp.row_lower_[x] = -kHighsInf;
    lp.row_lower_[x + 1] = -kHighsInf;
    lp.row_upper_[x] = -16.0;
    lp.row_upper_[x + 1] = 0.25;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![1, 2, 3];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, 1.0];
    let mut add_row = |index: &[HighsInt], value: &[f64]| {
        let a = &mut lp.a_matrix_;
        a.index_.extend_from_slice(index);
        a.value_.extend_from_slice(value);
        a.start_.push(a.index_.len() as HighsInt);
    };
    for k in 1..num_x {
        add_row(&[2 + k, 3 + k], &[-1e14, 1.0]);
    }
    add_row(&[0, 1, 2 + num_x], &[6.0, 6.0, -1.0]);
    add_row(&[0, 1], &[1.0, 2.0]);
    if mip {
        lp.integrality_ = vec![HighsVarType::kContinuous; num_col as usize];
        lp.integrality_[0] = HighsVarType::kInteger;
    }
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::default();
        h.set_option_value("output_flag", dev_run);
        assert_eq!(h.set_option_value("presolve", presolve), HighsStatus::kOk);
        assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        let optimum = if mip { 0.0 } else { -0.25 };
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn coefficient_underflow() {
    coefficient_underflow_model(false);
}

#[test]
#[ignore = "needs HighsSolve: a MIP is solved again without presolve after an error in presolve"]
fn coefficient_underflow_mip() {
    coefficient_underflow_model(true);
}

#[test]
fn optimal_objective_undefined() {
    // min x_31,  x_1 = 1,  x_k = 1e10 x_(k-1)  for k = 2, ..., 30,
    // x_31 = 1e13 x_30
    // The objective is 1e303. Without fused multiply-add a product of that size
    // is undefined in extended precision, and HiGHS ended as optimal with an
    // undefined objective
    let num_col = 31;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col;
    lp.num_row_ = num_col;
    lp.col_cost_ = vec![0.0; num_col as usize];
    lp.col_cost_[num_col as usize - 1] = 1.0;
    lp.col_lower_ = vec![-kHighsInf; num_col as usize];
    lp.col_upper_ = vec![kHighsInf; num_col as usize];
    lp.row_lower_ = vec![0.0; num_col as usize];
    lp.row_lower_[0] = 1.0;
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    lp.a_matrix_.start_ = vec![0, 1];
    for k in 1..num_col {
        lp.a_matrix_.index_.extend([k - 1, k]);
        lp.a_matrix_.value_.extend([if k + 1 == num_col { -1e13 } else { -1e10 }, 1.0]);
        lp.a_matrix_.start_.push(2 * k + 1);
    }
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.pass_model(lp.clone()), HighsStatus::kOk);
    h.run();
    if *h.get_model_status() == HighsModelStatus::kOptimal {
        assert!(h.get_info().objective_function_value.is_finite());
    }
}
