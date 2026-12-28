//! Port of `check/TestLpSolvers.cpp`.
//!
//! The C++ holds `const HighsInfo&` and `const HighsSimplexStats&` across solves;
//! here they are fetched again after each solve. The dev_run headings and reports
//! are left out.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::{HighsBasis, HighsSolution};
use highs::lp_data::highs_info::HighsInfo;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_solution::lp_kkt_check;
use highs::lp_data::highs_status::HighsStatus;
use highs::simplex::simplex_const::*;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

/// `#ifdef HIPO`: the Rust build includes HiPO and its extras.
const use_hipo: bool = true;

fn file_exists(file_name: &str) -> bool {
    std::fs::File::open(file_name).is_ok()
}

fn test_dual_objective(model: &str) {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let model_file = crate::instance(&format!("{model}.mps"));
    highs.read_model(&model_file);
    let mut return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);
    let mut dual_objective = 0.0;
    return_status = highs.get_dual_objective_value(&mut dual_objective);
    assert!(return_status == HighsStatus::kOk);
    let primal_objective = highs.get_info().objective_function_value;
    let relative_primal_dual_gap =
        (primal_objective - dual_objective).abs() / f64::max(1.0, primal_objective.abs());
    assert!(relative_primal_dual_gap < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_with_lp_solver() {
    // When solving the relaxation of a MIP. Exposed #1406
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let filename = crate::instance("small_mip.mps");
    let mut status = highs.read_model(&filename);
    assert!(status == HighsStatus::kOk);
    highs.set_option_value("solver", kIpmString);
    status = highs.run();
    assert!(status == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective_upper_bound() {
    let min_objective_function_value = -11.6389290663705;
    let smaller_min_objective_bound = -110.0;
    let larger_min_objective_bound = -45.876;
    let use_max_objective_bound = 150.0;
    let mut save_objective_bound = 0.0;
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }

    let filename = crate::instance("e226.mps");
    let mut status = highs.read_model(&filename);
    assert!(status == HighsStatus::kOk);

    // Solve vanilla
    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

    let error = ((highs.get_info().objective_function_value - min_objective_function_value)
        / min_objective_function_value)
        .abs();
    assert!(error < 1e-14);

    // Set dual objective value upper bound after saving the default value
    status = highs.get_option_value("objective_bound", &mut save_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_option_value("objective_bound", larger_min_objective_bound);
    assert!(status == HighsStatus::kOk);

    // Solve again with presolve
    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    // Switch off presolve
    status = highs.set_option_value("presolve", "off");
    assert!(status == HighsStatus::kOk);

    // This larger dual objective value upper bound is satisfied during phase 2
    status = highs.clear_solver();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    // This smaller dual objective value upper bound is satisfied at the start of
    // phase 2
    status = highs.set_option_value("objective_bound", smaller_min_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    // Solve as maximization and ensure that the dual objective value upper bound
    // is used
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);

    status = highs.set_option_value("objective_bound", use_max_objective_bound);
    assert!(status == HighsStatus::kOk);

    status = highs.set_logical_basis();
    assert!(status == HighsStatus::kOk);

    status = highs.run();
    assert!(status == HighsStatus::kOk);

    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveBound);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn blending_lp_ipm() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-8.0, -10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![80.0, 120.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 4.0];
    highs.pass_model(lp);
    highs.set_option_value("solver", kIpmString);
    highs.set_option_value("presolve", kHighsOffString);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective_max() {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 10.0;
    lp.col_cost_ = vec![8.0, 10.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![80.0, 120.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 4.0];
    highs.pass_model(lp);
    highs.run();
    let mut dual_objective = 0.0;
    let return_status = highs.get_dual_objective_value(&mut dual_objective);
    assert!(return_status == HighsStatus::kOk);
    let primal_objective = highs.get_info().objective_function_value;
    let relative_primal_dual_gap =
        (primal_objective - dual_objective).abs() / f64::max(1.0, primal_objective.abs());
    assert!(relative_primal_dual_gap < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dual_objective() {
    test_dual_objective("avgas");
    test_dual_objective("adlittle");
    test_dual_objective("etamacro");
    test_dual_objective("stair");
}

fn test_standard_form(lp: &HighsLp) {
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let sense = lp.sense_ as HighsInt;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    let required_objective_function_value = highs.get_info().objective_function_value;

    let mut num_col: HighsInt = 0;
    let mut num_row: HighsInt = 0;
    let mut num_nz: HighsInt = 0;
    let mut offset = 0.0;
    assert!(
        highs.get_standard_form_lp(
            &mut num_col, &mut num_row, &mut num_nz, &mut offset, None, None, None, None, None
        ) == HighsStatus::kOk
    );

    let mut cost = vec![0.0; num_col as usize];
    let mut rhs = vec![0.0; num_row as usize];
    let mut start: Vec<HighsInt> = vec![0; (num_col + 1) as usize];
    let mut index: Vec<HighsInt> = vec![0; num_nz as usize];
    let mut value = vec![0.0; num_nz as usize];
    assert!(
        highs.get_standard_form_lp(
            &mut num_col,
            &mut num_row,
            &mut num_nz,
            &mut offset,
            Some(&mut cost),
            Some(&mut rhs),
            Some(&mut start),
            Some(&mut index),
            Some(&mut value)
        ) == HighsStatus::kOk
    );

    let mut standard_form_lp = HighsLp::default();
    standard_form_lp.num_col_ = num_col;
    standard_form_lp.num_row_ = num_row;
    standard_form_lp.offset_ = offset;
    standard_form_lp.col_cost_ = cost;
    standard_form_lp.col_lower_ = vec![0.0; num_col as usize];
    standard_form_lp.col_upper_ = vec![kHighsInf; num_col as usize];
    standard_form_lp.row_lower_ = rhs.clone();
    standard_form_lp.row_upper_ = rhs;
    standard_form_lp.a_matrix_.start_ = start;
    standard_form_lp.a_matrix_.index_ = index;
    standard_form_lp.a_matrix_.value_ = value;
    assert!(highs.pass_model(standard_form_lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    highs.write_solution("", kSolutionStylePretty);
    let objective_function_value = sense as f64 * highs.get_info().objective_function_value;
    let objective_difference = (objective_function_value - required_objective_function_value).abs()
        / f64::max(1.0, required_objective_function_value.abs());
    assert!(objective_difference < 1e-10);
    // look_at_presolved_lp is false in the C++

    Highs::reset_thread_scheduler(true);
}

fn test_standard_form_model(model: &str) {
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&model_file);
    let lp = highs.get_lp().clone();
    test_standard_form(&lp);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn standard_form_mps() {
    test_standard_form_model("avgas");
    test_standard_form_model("afiro");
}

#[test]
fn standard_form_lp() {
    let mut lp = HighsLp::default();
    lp.offset_ = -0.5;
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, -1.0];
    lp.col_lower_ = vec![1.0, -kHighsInf, -kHighsInf, -1.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 2.0, 3.0];
    lp.row_lower_ = vec![0.0, 1.0, -kHighsInf];
    lp.row_upper_ = vec![4.0, kHighsInf, 4.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.0; 8];

    test_standard_form(&lp);
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);

    // Add a fixed column and a fixed row, and maximize
    highs.pass_model(lp);
    let mut index: Vec<HighsInt> = vec![0, 1, 2];
    let mut value = vec![-1.0, 1.0, -1.0];
    assert!(highs.add_col(-2.0, 1.0, 1.0, 3, &index, &value) == HighsStatus::kOk);
    index = vec![0, 1, 2, 3];
    value = vec![-2.0, -1.0, 1.0, 3.0];
    assert!(highs.add_row(1.0, 1.0, 4, &index, &value) == HighsStatus::kOk);
    assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    let lp = highs.get_lp().clone();
    test_standard_form(&lp);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn short_standard_form_outputs_are_atomic() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert_eq!(h.add_col(2., 1., kHighsInf, 0, &[], &[]), HighsStatus::kOk);
    assert_eq!(h.add_row(-kHighsInf, 4., 1, &[0], &[1.]), HighsStatus::kOk);
    assert_eq!(h.set_matrix_format(MatrixFormat::kRowwise), HighsStatus::kOk);
    let (mut cols, mut rows, mut nz, mut offset) = (-1, -2, -3, -4.);
    let mut cost = [5.; 2];
    let mut start = [6; 3];
    // The slack is a second column, so the terminal start needs a third slot.
    assert_eq!(h.get_standard_form_lp(&mut cols, &mut rows, &mut nz, &mut offset,
        Some(&mut cost), None, Some(&mut start[..2]), None, None), HighsStatus::kError);
    assert_eq!((cols, rows, nz, offset, cost, start), (-1, -2, -3, -4., [5.; 2], [6; 3]));
    assert_eq!(h.get_lp().a_matrix_.format_, MatrixFormat::kRowwise);
    assert!(!h.standard_form_valid_);
    assert_eq!(h.get_standard_form_lp(&mut cols, &mut rows, &mut nz, &mut offset,
        Some(&mut cost), None, Some(&mut start), None, None), HighsStatus::kOk);
    assert_eq!((cols, rows, nz, offset, cost, start), (2, 1, 2, 2., [2., 0.], [0, 1, 2]));
}

#[test]
fn standard_form_empty_lp() {
    // Exposed that standard_form_valid_ was not initialised if a model
    // had not been loaded - ie empty or built
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    let mut num_col: HighsInt = -1;
    let mut num_row: HighsInt = -1;
    let mut num_nz: HighsInt = -1;
    let mut offset = 0.0;
    assert!(
        h.get_standard_form_lp(&mut num_col, &mut num_row, &mut num_nz, &mut offset, None, None, None, None, None)
            == HighsStatus::kOk
    );
    assert!(num_col == 0);
    assert!(num_row == 0);
    assert!(num_nz == 0);
}

#[test]
fn simplex_stats() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("adlittle.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    assert!(h.run() == HighsStatus::kOk);
    {
        let simplex_stats = h.get_simplex_stats();
        assert!(simplex_stats.valid);
        assert!(simplex_stats.iteration_count == 0);
        assert!(simplex_stats.num_invert == 1);
        assert!(simplex_stats.last_invert_num_el > 0);
        assert!(simplex_stats.last_factored_basis_num_el > 0);
        assert!(simplex_stats.col_aq_density == 0.0);
        assert!(simplex_stats.row_ep_density == 0.0);
        assert!(simplex_stats.row_ap_density == 0.0);
        assert!(simplex_stats.row_DSE_density == 0.0);
    }

    h.clear_solver();
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);
    {
        let simplex_stats = h.get_simplex_stats();
        assert!(simplex_stats.valid);
        assert!(simplex_stats.iteration_count > 0);
        assert!(simplex_stats.num_invert > 0);
        assert!(simplex_stats.last_invert_num_el > 0);
        assert!(simplex_stats.last_factored_basis_num_el > 0);
        assert!(simplex_stats.col_aq_density > 0.0);
        assert!(simplex_stats.row_ep_density > 0.0);
        assert!(simplex_stats.row_ap_density > 0.0);
        assert!(simplex_stats.row_DSE_density > 0.0);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn use_warm_start() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("avgas.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.run();
    let required_iteration_count = h.get_info().simplex_iteration_count;
    h.set_option_value("use_warm_start", false);
    h.run();
    let iteration_count = h.get_info().simplex_iteration_count;
    assert!(iteration_count == required_iteration_count);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_files_lp() {
    let test_name = "highs-files-lp";
    let write_solution_file = format!("{test_name}.sol");
    let write_basis_file = format!("{test_name}.bas");
    let write_model_file = format!("{test_name}.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("avgas.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.set_option_value("solution_file", write_solution_file.as_str());
    h.set_option_value("write_basis_file", write_basis_file.as_str());
    h.set_option_value("write_model_file", write_model_file.as_str());

    h.run();

    assert!(file_exists(&write_model_file));
    assert!(file_exists(&write_solution_file));
    assert!(file_exists(&write_basis_file));

    h.set_option_value("solution_file", "");
    h.set_option_value("write_basis_file", "");
    h.set_option_value("write_model_file", "");

    h.set_option_value("read_basis_file", write_basis_file.as_str());

    assert!(h.read_model(&write_model_file) == HighsStatus::kOk);

    h.run();

    assert!(h.get_info().simplex_iteration_count == 0);

    let _ = std::fs::remove_file(&write_model_file);
    let _ = std::fs::remove_file(&write_solution_file);
    let _ = std::fs::remove_file(&write_basis_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_files_mip() {
    let test_name = "highs-files-mip";
    let write_solution_file = format!("{test_name}.sol");
    let write_model_file = format!("{test_name}.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let model_file = crate::instance("flugpl.mps");
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    h.set_option_value("solution_file", write_solution_file.as_str());
    h.set_option_value("write_model_file", write_model_file.as_str());

    h.run();

    assert!(file_exists(&write_model_file));
    assert!(file_exists(&write_solution_file));

    h.set_option_value("solution_file", "");
    h.set_option_value("write_model_file", "");

    assert!(h.read_model(&write_model_file) == HighsStatus::kOk);
    h.set_option_value("read_solution_file", write_solution_file.as_str());
    let run_status = h.run();

    assert!(run_status == HighsStatus::kOk);

    let _ = std::fs::remove_file(&write_model_file);
    let _ = std::fs::remove_file(&write_solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn solver_string() {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.set_option_value(kSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kSimplexString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kIpmString) == HighsStatus::kOk);

    let require_hipo = if use_hipo { HighsStatus::kOk } else { HighsStatus::kError };
    assert!(h.set_option_value(kSolverString, kHipoString) == require_hipo);
    assert!(h.set_option_value(kSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kSolverString, kPdlpString) == HighsStatus::kOk);
}

#[test]
fn choose_lp_solver() {
    let model_file = crate::instance("avgas.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);

    assert!(h.set_option_value(kSolverString, kPdlpString) == HighsStatus::kOk);
    h.run();
    assert!(h.get_info().pdlp_iteration_count > 0);

    assert!(h.set_option_value(kSolverString, kIpmString) == HighsStatus::kOk);
    h.run();
    assert!(h.get_info().ipm_iteration_count > 0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn release_memory() {
    let model_file = crate::instance("avgas.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);

    // First solve
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let first_objective = h.get_info().objective_function_value;

    // Release memory and verify we can solve again
    assert!(h.release_memory() == HighsStatus::kOk);

    // Second solve on a different model
    let model_file2 = crate::instance("adlittle.mps");
    assert!(h.read_model(&model_file2) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let second_objective = h.get_info().objective_function_value;

    // Verify objectives are different (different problems)
    assert!(first_objective != second_objective);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2300() {
    // After presolve, the only dual infeasibility at the start is that of a free
    // nonbasic variable. Dual phase 2 is forced, hands over to dual phase 1
    // without iterating, and phase 1 must not then use the list of free
    // variables that phase 2 created
    let model_file = crate::instance("issue-2300.mps");
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    if dev_run {
        h.set_option_value("log_dev_level", 1);
    }
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let optimal_objective = 4.0735475989e-04;
    assert!((h.get_info().objective_function_value - optimal_objective).abs() < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3564() {
    let model_file = "issue-3564.lp";
    std::fs::write(
        model_file,
        "min\n obj: +230.9345703125 x12 \nst\n r0: +0.34375 x1 +0.03125 x3 \
>= -849.4453125\n r4: +0.015625 x0 +224 x6 = +76.37109375\n r9: \
+2.75 x1 +84 x3 -0.0283203125 x6 +72 x12 = -1445.8564453125\n \
r17lo: -0.0390625 x0 +452 x3 >= -6094.146484375\n r17up: -0.0390625 \
x0 +452 x3 <= -6058.146484375\nbounds\n -2 <= x0\n -inf <= x1 <= \
9\n x3 free\n x6 free\n -inf <= x12 <= 39\nend\n",
    )
    .unwrap();
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("log_dev_level", 1);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);

    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3726_lp() {
    let model_file = "issue-3726-lp.lp";
    std::fs::write(
        model_file,
        "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= \
5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= \
10\ny <= 10\nz <= 10\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::default();
    let test_objective_bound =
        |h: &mut Highs, objective_bound: f64, require_model_status: HighsModelStatus| {
            h.clear_solver();
            h.set_option_value("objective_bound", objective_bound);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == require_model_status);
        };

    h.set_option_value("output_flag", dev_run);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    let optimal_objective_value = h.get_objective_value();
    let attainable_objective_bound = 20.0;
    let unattainable_objective_bound = 10.0;
    assert!(attainable_objective_bound > optimal_objective_value);
    assert!(unattainable_objective_bound < optimal_objective_value);

    test_objective_bound(&mut h, attainable_objective_bound, HighsModelStatus::kObjectiveBound);
    test_objective_bound(&mut h, unattainable_objective_bound, HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3715() {
    let model_file = "issue-3715.mps";
    std::fs::write(
        model_file,
        "NAME small2\nROWS\n N obj\n E s0\n E s1\n E s2\n E d0\n E d1\n E \
d2\n E d3\nCOLUMNS\n    f0_0 obj 9\n    f0_0 s0 1\n    f0_0 d0 1\n  \
\x20\x20f0_1 obj 4\n    f0_1 s0 1\n    f0_1 d1 1\n    f0_2 obj 7\n    \
f0_2 s0 1\n    f0_2 d2 1\n    f0_3 obj 1\n    f0_3 s0 1\n    f0_3 \
d3 1\n    f1_0 obj 8\n    f1_0 s1 1\n    f1_0 d0 1\n    f1_1 obj \
8\n    f1_1 s1 1\n    f1_1 d1 1\n    f1_2 obj 8\n    f1_2 s1 1\n    \
f1_2 d2 1\n    f1_3 obj 7\n    f1_3 s1 1\n    f1_3 d3 1\n    f2_0 \
obj 8\n    f2_0 s2 1\n    f2_0 d0 1\n    f2_1 obj 4\n    f2_1 s2 \
1\n    f2_1 d1 1\n    f2_2 obj 7\n    f2_2 s2 1\n    f2_2 d2 1\n    \
f2_3 obj 2\n    f2_3 s2 1\n    f2_3 d3 1\nRHS\n    rhs s0 7267\n    \
rhs s1 14623\n    rhs s2 6263\n    rhs d0 7615\n    rhs d1 5870\n   \
\x20rhs d2 6327\n    rhs d3 8341\n    rhs obj 147155\nENDATA\n",
    )
    .unwrap();

    let mut solvers = vec![kPdlpString, kHiPdlpString, kIpxString];
    if use_hipo {
        solvers.push(kHipoString);
    }

    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("run_crossover", kHighsOffString);
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.read_model(model_file) == HighsStatus::kOk);
    for solver in solvers {
        h.set_option_value("solver", solver);
        h.clear_solver();
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
    let _ = std::fs::remove_file(model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3756() {
    // An LP passed with mods records left from another model must not have them
    // undone when the solve makes mods of its own
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![kHighsInf, 1.0];
    lp.col_lower_ = vec![1.0, 0.0];
    lp.col_upper_ = vec![3.0, 4.0];
    lp.row_lower_ = vec![2.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    // Stale infinite cost record for column 1
    lp.mods_.save_inf_cost_variable_index = vec![1];
    lp.mods_.save_inf_cost_variable_cost = vec![5.0];
    lp.mods_.save_inf_cost_variable_lower = vec![-1.0];
    lp.mods_.save_inf_cost_variable_upper = vec![-1.0];
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    let incumbent_lp = h.get_lp();
    assert!(incumbent_lp.col_cost_[0] == kHighsInf);
    assert!(incumbent_lp.col_lower_[0] == 1.0);
    assert!(incumbent_lp.col_upper_[0] == 3.0);
    assert!(incumbent_lp.col_cost_[1] == 1.0);
    assert!(incumbent_lp.col_lower_[1] == 0.0);
    assert!(incumbent_lp.col_upper_[1] == 4.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn primal_cycling_across_phases() {
    // An unbounded LP: x5 >= x1 with x1 <= 0 lets x5 grow without limit. The
    // dual simplex visits a basis in phase 1, the primal simplex undoes a
    // pivot in its own phase 1, and its first pivot of phase 2 returns to the
    // basis of the dual. Two returns in a row looked like cycling, so the only
    // pivot was taboo and the solve ended with status unknown. Under other
    // costs a return to a basis is no cycling.
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("solver", kSimplexString);
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, 0.0];
    lp.col_lower_ = vec![0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, kHighsInf, 1.0, 0.0];
    lp.row_lower_ = vec![-kHighsInf, 0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, kHighsInf, kHighsInf, 0.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 0, 1, 1, 1, 1, 2, 3, 3];
    lp.a_matrix_.index_ = vec![2, 2, 3];
    lp.a_matrix_.value_ = vec![-2.0, 2.0, 1.0];
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    h.run();
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);
    Highs::reset_thread_scheduler(true);
}

/// `Approx(expected)` of Catch
fn approx(value: f64, expected: f64) -> bool {
    (value - expected).abs() <= f32::EPSILON as f64 * 100. * (1. + expected.abs())
}

fn quiet_simplex() -> Highs {
    let mut h = Highs::default();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", kHighsOffString);
    h
}

/// An LP with a column-wise matrix
fn make_lp(cost: &[f64], col: [&[f64]; 2], row: [&[f64]; 2], start: &[HighsInt], index: &[HighsInt], value: &[f64]) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = cost.len() as HighsInt;
    lp.num_row_ = row[0].len() as HighsInt;
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = col[0].to_vec();
    lp.col_upper_ = col[1].to_vec();
    lp.row_lower_ = row[0].to_vec();
    lp.row_upper_ = row[1].to_vec();
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = start.to_vec();
    lp.a_matrix_.index_ = index.to_vec();
    lp.a_matrix_.value_ = value.to_vec();
    lp
}

/// A valid basis that is not alien: l, u and b are lower, upper and basic
fn make_basis(col: &str, row: &str) -> HighsBasis {
    let status = |s: &str| {
        s.chars()
            .map(|c| match c {
                'l' => HighsBasisStatus::kLower,
                'u' => HighsBasisStatus::kUpper,
                _ => HighsBasisStatus::kBasic,
            })
            .collect()
    };
    let mut basis = HighsBasis::default();
    basis.col_status = status(col);
    basis.row_status = status(row);
    basis.valid = true;
    basis.alien = false;
    basis
}

const INF: f64 = kHighsInf;

#[test]
fn primal_loop_through_both_phases() {
    // The upper bound of 1e15 and the row side of 6e15 are so large that the
    // primal simplex solver goes back to phase 1 from phase 2, and then comes to
    // the same bases again. The record of the bases visited was cleared each time
    // the phase changed, so nothing saw the loop. It ended after 5000 iterations,
    // when the factor was computed afresh, and other LPs never got out
    let lp = make_lp(
        &[0., 0., 1., 0., 0.],
        [&[0., 0., 16., 0., 0.], &[1000000000000010., 0., 61., 36., 11.]],
        [&[-INF, 80., 193., -INF], &[6000000000000050., INF, 195., 116.]],
        &[0, 1, 3, 7, 10, 11],
        &[0, 0, 3, 0, 1, 2, 3, 0, 2, 3, 3],
        &[6., 1., 1., 0.1, 5., 2., 4., -0.1, 4., -5., 1.],
    );
    let mut h = quiet_simplex();
    h.set_option_value("solver", kSimplexString);
    h.set_option_value("simplex_strategy", kSimplexStrategyPrimal);
    h.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.set_option_value("random_seed", 1);
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    assert!(h.set_basis(&make_basis("llbbl", "ubbl"), "") == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    // From rows 1 and 2, with x3 <= 36
    assert!(approx(h.get_info().objective_function_value, 24.5));
    assert!(h.get_info().simplex_iteration_count < 1000);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn primal_ratio_test_large_side() {
    // max x + y,  3 x + 2 y <= 1e12,  x >= 0,  y >= 0
    // The distance of 1e12 to the side doesn't change when the feasibility
    // tolerance is added to it. So the ratio test of the primal simplex solver
    // found no row that limits the step, and HiGHS returned unbounded
    for sign in [1., -1.] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.sense_ = ObjSense::kMaximize;
        lp.col_cost_ = vec![1., 1.];
        lp.col_lower_ = vec![0., 0.];
        lp.col_upper_ = vec![INF, INF];
        lp.row_lower_ = vec![if sign > 0. { -INF } else { -1e12 }];
        lp.row_upper_ = vec![if sign > 0. { 1e12 } else { INF }];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![3. * sign, 2. * sign];
        let mut highs = quiet_simplex();
        highs.set_option_value("simplex_strategy", kSimplexStrategyPrimal);
        assert!(highs.pass_model(lp) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(approx(highs.get_info().objective_function_value, 5e11));
    }
}

#[test]
fn dual_ratio_test_large_cost() {
    // min 1584893192 x,  2.7 x >= 9.2,  x >= 0
    // The dual value of 1.6e9 doesn't change when the feasibility tolerance is
    // added to it, and it exceeds 2.7 times its ratio with 2.7 by one rounding
    // error. So the ratio test of the dual simplex solver found no candidate, and
    // HiGHS returned a solve error
    let mut highs = quiet_simplex();
    assert!(highs.add_col(1584893192., 0., INF, 0, &[], &[]) == HighsStatus::kOk);
    assert!(highs.add_row(9.2, INF, 1, &[0], &[2.7]) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(approx(highs.get_info().objective_function_value, 1584893192. * 9.2 / 2.7));
}

#[test]
fn primal_phase_1_large_leaving_value() {
    // max sign * x,  sign * 0.1 x <= -1e12,  sign * x <= 700
    // The row leaves the basis at its side, but its updated value misses the side
    // by a rounding error of 1.2e-4. It kept the phase 1 cost of a violated
    // bound, so its dual value was wrong, and it was then chosen to enter the
    // basis with no row to limit the step. HiGHS returned no model status
    for positive in [true, false] {
        let mut highs = quiet_simplex();
        highs.set_option_value("simplex_strategy", kSimplexStrategyPrimal);
        assert!(highs.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
        let (cost, lower, upper) = if positive { (1., -INF, 700.) } else { (-1., -700., INF) };
        assert!(highs.add_col(cost, lower, upper, 0, &[], &[]) == HighsStatus::kOk);
        let (lower, upper) = if positive { (-INF, -1e12) } else { (1e12, INF) };
        assert!(highs.add_row(lower, upper, 1, &[0], &[0.1]) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(approx(highs.get_info().objective_function_value, -1e13));
    }
}

#[test]
fn dual_simplex_no_entering_column() {
    // Rows 3 and 4 are nearly multiples of each other, so the dual simplex gets
    // to a basis that is singular but for rounding. The pivot of the entering
    // column is too small then, and the more accurate row has no entries. The
    // iteration went on with column -1, and wrote before the start of the basis
    // arrays.
    let row = [0., 0., 0., 504214794115.6, 6050577529387.2];
    let lp = make_lp(
        &[0., 0., 0., 0., 0., 1., 0.],
        [&[2., 0., 0., 0., 0., 0., 0.], &[2., 34795485002., 9325189982., 24618501549., 1., 1., 1855759200.]],
        [&row, &row],
        &[0, 1, 3, 5, 8, 10, 12, 14],
        &[0, 0, 1, 1, 2, 2, 3, 4, 3, 4, 3, 4, 3, 4],
        &[
            -6959097000., 0.8, -0.67, 2.5, -3.3, 1.25, 41., 492., 2310159., 27721908., 927879600.,
            11134555200.000002, -1., -12.,
        ],
    );
    let mut h = quiet_simplex();
    h.set_option_value("solver", kSimplexString);
    h.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.set_option_value("primal_feasibility_tolerance", 1e-6);
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    h.run();
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn limit_basic_point_feasibility() {
    // At a limit the simplex solver reports its basic point. Its row values
    // say x0 + x1 >= 1 holds, but x gives A*x = 0.99999, as error in the solves
    // can leave them on a large LP. The point is not primal feasible.
    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    let lp = make_lp(&[1., 1.], [&[0., 0.], &[1e4, 1e4]], [&[1.], &[INF]], &[0, 1, 2], &[0, 0], &[1., 1.]);
    let basis = make_basis("bl", "l");
    let mut solution = HighsSolution::default();
    solution.col_value = vec![0.99999, 0.];
    solution.row_value = vec![1.];
    solution.col_dual = vec![0., 0.];
    solution.row_dual = vec![1.];
    solution.value_valid = true;
    solution.dual_valid = true;

    let mut info = HighsInfo::default();
    let mut model_status = HighsModelStatus::kIterationLimit;
    lp_kkt_check(&mut model_status, &mut info, &lp, &solution, &basis, &options, "");
    assert!(model_status == HighsModelStatus::kIterationLimit);
    assert!(info.primal_solution_status == kSolutionStatusInfeasible);

    // The same point within the tolerance is feasible
    solution.col_value = vec![1. - 1e-8, 0.];
    lp_kkt_check(&mut model_status, &mut info, &lp, &solution, &basis, &options, "");
    assert!(info.primal_solution_status == kSolutionStatusFeasible);
}

#[test]
fn weak_infeasibility_proof() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering::SeqCst},
    };
    // The rows x[k+1] = 10 x[k] - 9 multiply any distance of x[0] from 1 by
    // 10^9 at x[9], which is fixed at 1. With x[0] >= 1 + 1e-13 the point of all
    // ones is feasible to 1e-13. At the basis with x[0] nonbasic, x[9] exceeds
    // its bound by 1e-4, and with multipliers of up to 1e9 this gives a
    // "proof" of infeasibility, which must not be believed
    let num_row = 9;
    let num_col = num_row + 1;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col as HighsInt;
    lp.num_row_ = num_row as HighsInt;
    lp.col_cost_ = vec![1.; num_col];
    lp.col_lower_ = vec![0.; num_col];
    lp.col_upper_ = vec![10.; num_col];
    lp.col_lower_[num_row] = 1.;
    lp.col_upper_[num_row] = 1.;
    lp.row_lower_ = vec![-9.; num_row];
    lp.row_upper_ = vec![-9.; num_row];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0];
    for i_row in 0..num_row as HighsInt {
        lp.a_matrix_.index_.extend([i_row, i_row + 1]);
        lp.a_matrix_.value_.extend([-10., 1.]);
        lp.a_matrix_.start_.push(2 * (i_row + 1));
    }
    let mut basis = make_basis("lbbbbbbbbb", "lllllllll");
    basis.valid = false;
    basis.alien = true;

    let mut solve = |lower: f64, simplex_strategy: HighsInt| {
        lp.col_lower_[0] = lower;
        let mut h = quiet_simplex();
        h.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyOff);
        h.set_option_value("simplex_strategy", simplex_strategy);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.set_basis(&basis, "") == HighsStatus::kOk);
        h.run();
        if *h.get_model_status() == HighsModelStatus::kOptimal {
            assert!(approx(h.get_info().objective_function_value, num_col as f64));
        }
        *h.get_model_status()
    };
    for simplex_strategy in [kSimplexStrategyDual, kSimplexStrategyPrimal] {
        assert!(solve(1. + 1e-13, simplex_strategy) == HighsModelStatus::kOptimal);
        // Here x[0] would have to violate its bound by 1e-2, so the LP is
        // infeasible, although the multipliers are the same
        assert!(solve(1. + 1e-2, simplex_strategy) == HighsModelStatus::kInfeasible);
    }

    // The first solve is refused without an iteration. If a limit stops the
    // second solve, that is what must be reported
    lp.col_lower_[0] = 1. + 1e-13;
    for limit in [HighsModelStatus::kIterationLimit, HighsModelStatus::kTimeLimit, HighsModelStatus::kInterrupt] {
        let mut h = Highs::default();
        h.set_option_value("log_to_console", dev_run);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyOff);
        h.set_option_value("simplex_callback_frequency", 1);
        let solving_again = Arc::new(AtomicBool::new(false));
        let shared = solving_again.clone();
        h.set_callback(move |callback_type, message, _, data_in| {
            if callback_type == kCallbackLogging {
                if !message.contains("solve again") {
                    return;
                }
                shared.store(true, SeqCst);
                // Let the time limit pass between the two solves
                if limit == HighsModelStatus::kTimeLimit {
                    std::thread::sleep(std::time::Duration::from_millis(600));
                }
            } else if limit == HighsModelStatus::kInterrupt && shared.load(SeqCst) {
                data_in.user_interrupt = true.into();
            }
        });
        h.start_callback(kCallbackLogging);
        h.start_callback(kCallbackSimplexInterrupt);
        if limit == HighsModelStatus::kTimeLimit {
            h.set_option_value("time_limit", 0.5);
        }
        if limit == HighsModelStatus::kIterationLimit {
            h.set_option_value("simplex_iteration_limit", 1);
        }
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.set_basis(&basis, "") == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kWarning);
        assert!(solving_again.load(SeqCst));
        assert!(*h.get_model_status() == limit);
    }
}

#[test]
fn infeasibility_proof_rounded_multipliers() {
    // min t with x0 = 2.5 t, x1 = 55.3 x0, 59.2 x1 - 8184.4 t >= 2.7e-5 and
    // t in [0, 1e8]. In exact arithmetic on the stored coefficients the last
    // row is 3.36e-5 at t = 1e8, so the LP is feasible. At the basis with t
    // nonbasic at zero, the true multipliers of the rows give t a positive
    // coefficient, but the rounded ones a negative coefficient, so that they
    // seem to prove infeasibility
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0., 0., 1.];
    lp.col_lower_ = vec![-INF, -INF, 0.];
    lp.col_upper_ = vec![INF, INF, 1e8];
    lp.row_lower_ = vec![0., 0., 2.7e-5];
    lp.row_upper_ = vec![0., 0., INF];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![1., -2.5, -55.3, 1., 59.2, -8184.4];
    let require_not_infeasible = |lp: &HighsLp, row_status: &str| {
        let mut basis = make_basis("bbl", row_status);
        basis.valid = false;
        basis.alien = true;
        for simplex_strategy in [kSimplexStrategyDual, kSimplexStrategyPrimal] {
            let mut h = quiet_simplex();
            h.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyOff);
            h.set_option_value("simplex_strategy", simplex_strategy);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.set_basis(&basis, "") == HighsStatus::kOk);
            h.run();
            assert!(*h.get_model_status() != HighsModelStatus::kInfeasible);
        }
    };
    require_not_infeasible(&lp, "llb");
    // The same with the upper bound on t as a row, so that only columns with
    // infinite bounds have rounded coefficients
    lp.num_row_ = 4;
    lp.col_upper_[2] = INF;
    lp.row_lower_.push(-INF);
    lp.row_upper_.push(1e8);
    lp.a_matrix_.start_.push(7);
    lp.a_matrix_.index_.push(2);
    lp.a_matrix_.value_.push(1.);
    require_not_infeasible(&lp, "llbb");
}

#[test]
fn infeasibility_proof_perturbed_costs() {
    // The rows x0 - x1 <= -1 and x1 - x0 <= -1 can't both hold, and the cost of
    // x2 makes the LP dual infeasible, so dual simplex passes it to phase 1 of
    // primal simplex. The perturbed costs of phase 1 leave x0 or x1 a small dual
    // value of either sign. If it is within the tolerance phase 1 is optimal, but
    // with an infinite bound it spoiled the proof of infeasibility, and the model
    // status was unknown for about four in ten random seeds
    let lp = make_lp(
        &[0., 0., -1.],
        [&[0.; 3], &[INF; 3]],
        [&[-INF; 2], &[-1.; 2]],
        &[0, 2, 4, 4],
        &[0, 1, 0, 1],
        &[1., -1., -1., 1.],
    );
    for seed in 0..20 {
        let mut h = quiet_simplex();
        h.set_option_value("solver", kSimplexString);
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    }
}

#[test]
fn kkt_check_wrong_result() {
    use HighsModelStatus::{kIterationLimit, kOptimal, kUnknown};
    // A right LP result with a basis is found optimal, and each result that is
    // wrong in one way is not
    let mut options = HighsOptions::default();
    options.output_flag = dev_run;
    // min -x0 - 2x1 + 10 st x0 + x1 <= 4; 0 <= x0, x1 <= 3
    let mut lp = make_lp(&[-1., -2.], [&[0., 0.], &[3., 3.]], [&[-INF], &[4.]], &[0, 1, 2], &[0, 0], &[1., 1.]);
    lp.offset_ = 10.;
    let basis = make_basis("bu", "u");
    let mut right = HighsSolution::default();
    right.col_value = vec![1., 3.];
    right.row_value = vec![4.];
    right.col_dual = vec![0., -1.];
    right.row_dual = vec![-1.];
    right.value_valid = true;
    right.dual_valid = true;

    let check = |solution: &HighsSolution, mut model_status: HighsModelStatus| {
        let mut info = HighsInfo::default();
        info.invalidate();
        lp_kkt_check(&mut model_status, &mut info, &lp, solution, &basis, &options, "");
        (model_status, info)
    };

    assert!(check(&right, kUnknown).0 == kOptimal);
    let (status, info) = check(&right, kOptimal);
    assert!(status == kOptimal);
    assert_eq!(info.objective_function_value, 3.);
    assert_eq!(info.primal_dual_objective_error, 0.);
    assert_eq!(info.num_complementarity_violations, 0);

    // Column value above its bound, with a zero dual
    let mut wrong = right.clone();
    wrong.col_value[0] = 5.;
    let (status, info) = check(&wrong, kUnknown);
    assert!(status == kUnknown);
    assert_eq!(info.num_primal_infeasibilities, 1);
    assert_eq!(info.max_primal_infeasibility, 2.);
    assert_eq!(info.primal_solution_status, kSolutionStatusInfeasible);

    // Row value above its bound
    let mut wrong = right.clone();
    wrong.row_value[0] = 4.5;
    let (status, info) = check(&wrong, kUnknown);
    assert!(status == kUnknown);
    assert_eq!(info.max_primal_infeasibility, 0.5);
    assert_eq!(info.primal_solution_status, kSolutionStatusInfeasible);

    // Column dual of the wrong sign for a column at its upper bound
    let mut wrong = right.clone();
    wrong.col_dual[1] = 1.;
    let (status, info) = check(&wrong, kUnknown);
    assert!(status == kUnknown);
    assert_eq!(info.num_dual_infeasibilities, 1);
    assert_eq!(info.max_dual_infeasibility, 1.);
    assert_eq!(info.dual_solution_status, kSolutionStatusInfeasible);

    // Row dual of the right sign and wrong size, so that only the dual
    // objective is wrong: 10 - 2*4 - 3 = -1 rather than 3
    let mut wrong = right.clone();
    wrong.row_dual[0] = -2.;
    let (status, info) = check(&wrong, kUnknown);
    assert!(status == kUnknown);
    assert_eq!(info.num_primal_infeasibilities, 0);
    assert_eq!(info.num_dual_infeasibilities, 0);
    assert!(info.primal_dual_objective_error > 0.1);

    // Column dual of the right sign for a value strictly between its bounds
    let mut wrong = right.clone();
    wrong.col_value = vec![2., 2.];
    let (status, info) = check(&wrong, kUnknown);
    assert!(status == kUnknown);
    assert_eq!(info.num_complementarity_violations, 1);
    assert_eq!(info.max_complementarity_violation, 1.);

    // At a limit, a row value within its bound and an activity that isn't, then
    // a column value that is wrong already
    let mut wrong = right.clone();
    wrong.col_value[0] = 2.;
    let (status, info) = check(&right, kIterationLimit);
    assert!(status == kIterationLimit);
    assert_eq!(info.primal_solution_status, kSolutionStatusFeasible);
    let info = check(&wrong, kIterationLimit).1;
    assert_eq!(info.num_primal_infeasibilities, 0);
    assert_eq!(info.primal_solution_status, kSolutionStatusInfeasible);
    wrong.col_value[0] = -1.;
    let info = check(&wrong, kIterationLimit).1;
    assert_eq!(info.primal_solution_status, kSolutionStatusInfeasible);
}

#[test]
fn resolve_reordered_matrix() {
    use highs::util::highs_random::HighsRandom;
    // A change of matrix format and back sorts the entries of each column, often
    // at the same addresses. A solve after it must not use matrix values that
    // the simplex solver has kept in the old order
    let mut random = HighsRandom::default();
    let mut num_reordered = 0;
    for k in 0..200 {
        let mut lp = HighsLp::default();
        lp.num_col_ = random.integer_min_sup(6, 66);
        lp.num_row_ = random.integer_min_sup(5, 55);
        let mut rows: Vec<HighsInt> = (0..lp.num_row_).collect();
        let mut activity = vec![0.; lp.num_row_ as usize];
        for _ in 0..lp.num_col_ {
            random.shuffle(&mut rows, lp.num_row_);
            let x = random.real(0., 5.);
            let num_nz = random.integer_min_sup(2, lp.num_row_.min(8));
            for &row in &rows[..num_nz as usize] {
                let value = 10.0f64.powf(random.real(-2., 3.));
                lp.a_matrix_.index_.push(row);
                lp.a_matrix_.value_.push(value);
                activity[row as usize] += value * x;
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
            lp.col_cost_.push(random.real(-1., 10.));
            lp.col_lower_.push(0.);
            lp.col_upper_.push(10.);
        }
        for value in activity {
            lp.row_lower_.push(0.9 * value);
            lp.row_upper_.push(INF);
        }
        let mut highs = quiet_simplex();
        highs.set_option_value("solver", kSimplexString);
        highs.set_option_value("simplex_scale_strategy", kSimplexScaleStrategyMaxValue);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        // The second solve uses the scaled values kept by the first
        assert!(highs.run() == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        if k % 2 == 1 {
            highs.ensure_rowwise();
            highs.ensure_colwise();
        } else {
            highs.set_matrix_format(MatrixFormat::kRowwise);
            highs.set_matrix_format(MatrixFormat::kColwise);
        }
        num_reordered += (highs.get_lp().a_matrix_.index_ != lp.a_matrix_.index_) as i32;
        for i_col in (0..lp.num_col_).step_by(3) {
            let upper = 1.5 + (i_col % 4) as f64;
            lp.col_upper_[i_col as usize] = upper;
            highs.change_col_bounds(i_col, 0., upper);
        }
        highs.run();
        let mut fresh = quiet_simplex();
        fresh.set_option_value("solver", kSimplexString);
        assert!(fresh.pass_model(lp) == HighsStatus::kOk);
        fresh.run();
        assert!(*highs.get_model_status() == *fresh.get_model_status());
        if *fresh.get_model_status() != HighsModelStatus::kOptimal {
            continue;
        }
        let objective = fresh.get_info().objective_function_value;
        assert!((highs.get_info().objective_function_value - objective).abs() <= 1e-5 * objective.abs().max(1.));
    }
    assert_eq!(num_reordered, 200);
}

#[test]
fn status_after_simplex_error() {
    // A bound times a coefficient is 1e32, and the dual simplex solver stops with
    // an error. The model status was still kNotset
    let lp = make_lp(
        &[1., -1.],
        [&[-1e18, 0.], &[1e18, INF]],
        [&[-INF, 1.], &[5., 1.]],
        &[0, 2, 4],
        &[0, 1, 0, 1],
        &[-1e14, 1., 1., -1e14],
    );
    let mut highs = quiet_simplex();
    highs.set_option_value("solver", kSimplexString);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let status = highs.run();
    assert!(*highs.get_model_status() != HighsModelStatus::kNotset);
    assert!((*highs.get_model_status() == HighsModelStatus::kSolveError) == (status == HighsStatus::kError));
}

#[test]
fn infeasibility_proof_large_bounds() {
    // Infeasible, also if each row and bound may be violated by 1e-6. Rounding
    // leaves a coefficient of about 1e-17 in the proof for a column with a bound
    // of 1e16, or without one. Its rows limit it to about 10, but the proof was
    // refused, and the status was kUnknown
    let check = |lp: HighsLp| {
        for presolve in [kHighsOnString, kHighsOffString] {
            let mut highs = quiet_simplex();
            highs.set_option_value("presolve", presolve);
            highs.set_option_value("solver", kSimplexString);
            assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(highs.run() == HighsStatus::kOk);
            assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);
        }
    };
    check(make_lp(
        &[1., 0., 0., 0., 0., -2.],
        [&[0., 0., -10., -INF, -INF, -1e7], &[10., 10., 1e16, INF, INF, 1e17]],
        [&[0., 0., 0., 0., -INF, 9., -2.5, -INF], &[0., 0., 0., 0., -0.5, INF, INF, 1.5]],
        &[0, 2, 5, 9, 11, 13, 16],
        &[6, 7, 0, 5, 6, 0, 1, 4, 6, 1, 2, 2, 3, 3, 5, 7],
        &[-2., 2., -1., 2., -2., 1., -2.5e5, 1., 2., 1., -1000., 1., -1.1e8, 1., -1., 1.],
    ));
    check(make_lp(
        &[-8., 0., 2., 1., 0., 0., 0.],
        [&[0., 0., 0., -INF, -10., -1e14, -INF], &[1., 10., 10., INF, 1e6, 10., INF]],
        [&[1., 0., 0., 0., -INF, -INF], &[1., 0., 0., 0., 2.25, 14.5]],
        &[0, 2, 4, 7, 11, 13, 15, 16],
        &[4, 5, 0, 5, 0, 4, 5, 0, 1, 4, 5, 1, 2, 2, 3, 3],
        &[-8., 1., -2., 3., -0.5, 1., -2., 1., -1e5, -3., -1., 1., -1000., 1., -1e10, 1.],
    ));
}

#[test]
fn infeasibility_proof_better_than_optimum() {
    // With a row that asks for a solution better than the optimum, the LP is
    // infeasible. The multipliers that prove it are rounded, so columns without
    // an upper bound had a coefficient of about 1e-12 where it is zero. This was
    // charged as if they could reach 1e10, which was more than the gap. So the
    // proof was refused, and the status was kUnknown
    for model in ["bandm", "e226"] {
        let mut highs = Highs::default();
        highs.set_option_value("output_flag", dev_run);
        assert!(highs.read_model(&crate::instance(&format!("{model}.mps"))) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        let lp = highs.get_lp().clone();
        assert!(lp.sense_ == ObjSense::kMinimize);
        let optimum = highs.get_info().objective_function_value;
        let (index, value): (Vec<HighsInt>, Vec<f64>) =
            (0..).zip(lp.col_cost_.iter().copied()).filter(|&(_, cost)| cost != 0.).unzip();
        for improvement in [1e-4, 1e-5, 1e-6] {
            let upper = optimum - lp.offset_ - improvement * optimum.abs();
            for presolve in [kHighsOnString, kHighsOffString] {
                assert!(highs.clear() == HighsStatus::kOk);
                highs.set_option_value("output_flag", dev_run);
                highs.set_option_value("presolve", presolve);
                assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(highs.add_row(-INF, upper, index.len() as HighsInt, &index, &value) == HighsStatus::kOk);
                assert!(highs.run() == HighsStatus::kOk);
                assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible, "{model} {improvement} {presolve}");
            }
        }
    }
}

#[test]
fn objective_bound_nearly_singular_basis() {
    // The last two rows are nearly multiples of the first two. After a new bound
    // of the last column simplex gets to a basis that is nearly singular, where
    // the dual of a basic row was a large rounding error. HiGHS 1.16.1 then
    // claims that the optimum, 3737097, is above 4000000
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-15., 0., -8., 1.];
    lp.col_lower_ = vec![0., 1168., 0., 0.];
    lp.col_upper_ = vec![900., 4000., 6., 5000000.];
    lp.row_lower_ = vec![-262412047., -221340000., -INF, -INF];
    lp.row_upper_ = vec![INF, INF, -735033400.71514893, 207455315.36560574];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 13];
    lp.a_matrix_.index_ = vec![0, 1, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        89., 10., -70., -99., 4., -59., 249.29485928821799, 28.010658346990787, -196.07460342893552, -70.3608,
        -7.9057, 0.03, 55.339959474011501,
    ];
    let mut highs = quiet_simplex();
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(highs.change_col_bounds(3, 0., 3750000.) == HighsStatus::kOk);
    highs.set_option_value("objective_bound", 4000000.0);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((highs.get_info().objective_function_value - 3737097.).abs() < 1.);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn simplex_singular_basis_again() {
    // The third, fourth and seventh equation nearly depend on each other, and one
    // of the bases on the way is singular. The dual simplex solver went back from
    // it, and then to it again, without end. No point violates the rows by less
    // than the tolerance, so any status but a limit will do
    let lp = make_lp(
        &[0.; 7],
        [&[0., 0., -INF, -INF, -INF, -INF, 0.], &[INF, 1., INF, INF, INF, INF, 1.]],
        [
            &[-48147663., -465670., -151852337., 0., -INF, 5.3e-05, 465670.37725, -INF, 192590652.013],
            &[-48147663., -465670., -151852337., 0., 11., 5.3e-05, 465670.37725, 1., INF],
        ],
        &[0, 3, 5, 7, 8, 9, 12, 14],
        &[3, 4, 5, 0, 8, 0, 2, 6, 1, 3, 5, 6, 0, 8],
        &[
            40130., 5., -240779.999947, -160000000., 640000000.0065, 1., -1., 1280000.00225, 1., 21440., -128640.,
            0.375, -40000000., 160000000.0065,
        ],
    );
    let mut highs = quiet_simplex();
    highs.set_option_value("solver", kSimplexString);
    highs.set_option_value("primal_feasibility_tolerance", 1e-6);
    highs.set_option_value("simplex_iteration_limit", 2000);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() != HighsModelStatus::kIterationLimit);
}

#[test]
fn primal_simplex_flips_without_end() {
    use HighsModelStatus::{kInfeasible, kOptimal, kUnknown};
    // Some columns are near 1e13 to 1e16, where a rounding error can exceed the
    // tolerance. A variable flipped from one bound to the other and back without
    // end, and a flip is neither a basis change nor an iteration
    let solve = |lp: HighsLp, basis: HighsBasis, scale: HighsInt, seed: HighsInt| {
        let mut highs = quiet_simplex();
        highs.set_option_value("solver", kSimplexString);
        highs.set_option_value("simplex_strategy", kSimplexStrategyPrimal);
        highs.set_option_value("simplex_scale_strategy", scale);
        highs.set_option_value("random_seed", seed);
        highs.set_option_value("primal_feasibility_tolerance", 1e-6);
        highs.set_option_value("time_limit", 10.0);
        assert!(highs.pass_model(lp) == HighsStatus::kOk);
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
        if *highs.get_model_status() == kOptimal {
            assert!(highs.get_info().max_primal_infeasibility <= 1e-6);
        }
        (*highs.get_model_status(), highs.get_info().objective_function_value)
    };

    // Once x1 has left the basis by the first row, the updated factor gives x2
    // with an error of 16 or more, and another one at each bound of x1. So x1
    // looked better at the other bound after each rebuild. A new factor gives the
    // right values, and the optimum is at x1 = 17
    let lp = make_lp(
        &[0., 0., -3.],
        [&[700000000000050., 17., 23.], &[700000000000050., 32., 36.]],
        [&[4900000000000347., 97.], &[INF, 97.]],
        &[0, 1, 3, 4],
        &[0, 0, 1, 1],
        &[7., -0.02, 4., 1.],
    );
    let result = solve(lp, make_basis("lbb", "ul"), 0, 0);
    assert!(result.0 == kOptimal);
    assert!(approx(result.1, -87.));

    // Here x1 + x2 = 39 can't hold, and the flips go on with a new factor. So any
    // status without a claim will do as well
    let lp = make_lp(
        &[0., 3., 2.],
        [&[700000000000001., 0., 4.], &[700000000000001., 1., 21.]],
        [&[-INF, 39.], &[4900000000000006., 39.]],
        &[0, 1, 3, 4],
        &[0, 0, 1, 1],
        &[7., -0.02, 1., 1.],
    );
    let result = solve(lp, make_basis("lbl", "bu"), 2, 0);
    assert!(result.0 == kInfeasible || result.0 == kUnknown);

    // The activity of the third row is at its side of 32000000000000396, which
    // the sum with the tolerance rounds back to. So the row didn't limit the
    // step, and the variable flipped back and forth without a rebuild. The LP is
    // feasible
    let lp = make_lp(
        &[0., 0., 1., -5., -2., 0.],
        [&[8000000000000088., 9., 27., 10., -4., 27.], &[8000000000000090., 16., 45., 37., 6., 52.]],
        [&[40000000000000448., 81., 32000000000000392., 156.], &[INF, 94., 32000000000000396., 162.]],
        &[0, 2, 6, 9, 10, 11, 12],
        &[0, 2, 0, 1, 2, 3, 0, 1, 3, 1, 2, 3],
        &[5., 4., -0.05, -2., 4., 5., 0.01, 2., 2., 1., 1., 1.],
    );
    let result = solve(lp, make_basis("ulbllu", "lbbb"), 0, 25);
    assert!(result.0 == kOptimal || result.0 == kUnknown);

    // The flips led from phase 1 to phase 2 and back
    let lp = make_lp(
        &[0., 2., 0., 1., 0., 0., 0.],
        [
            &[1000000000000033., 36., 21., 100000000000089., 16., -50., 31.],
            &[1000000000000036., 82., 27., 100000000000092., 46., 13., 64.],
        ],
        [
            &[369., -7000000000000139., 7000000000000229., 9000000000000518.],
            &[375., -7000000000000126., INF, 9000000000000533.],
        ],
        &[0, 3, 4, 6, 6, 9, 10, 11],
        &[1, 2, 3, 0, 0, 2, 0, 1, 3, 1, 3],
        &[-7., 7., 9., 5., -2., -0.007, 5., 3., 0.1, -0.02, 5.],
    );
    let result = solve(lp, make_basis("lbbubub", "lllu"), 2, 8);
    assert!(result.0 == kOptimal || result.0 == kUnknown);
}
