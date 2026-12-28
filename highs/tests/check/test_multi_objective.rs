//! Port of `check/TestMultiObjective.cpp`.

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsLinearObjective;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

fn small_double_difference(v0: f64, v1: f64) -> bool {
    let difference = (v0 - v1).abs();
    difference < 1e-4
}

#[test]
fn rejected_objective_batch_preserves_the_previous_solve() {
    use HighsStatus::{kError, kOk};
    let objective = |priority, coefficients: &[f64]| HighsLinearObjective {
        priority, coefficients: coefficients.to_vec(), weight: 1., abs_tolerance: 0., rel_tolerance: 0.,
        ..Default::default()
    };
    let original = [objective(8, &[0., 3.]), objective(2, &[1., 0.])];
    let replacement = [objective(8, &[4., 0.]), objective(2, &[0., 1.])];
    let repeated = [replacement[0].clone(), replacement[1].clone(), objective(8, &[0., 1.])];
    for blend in [true, false] {
        let mut h = Highs::new();
        assert_eq!(h.set_option_value("output_flag", false), kOk);
        assert_eq!(h.set_option_value("blend_multi_objectives", blend), kOk);
        for _ in 0..2 {
            assert_eq!(h.add_col(0., 0., 6., 0, &[], &[]), kOk);
        }
        assert_eq!(h.add_row(6., 6., 2, &[0, 1], &[1., 1.]), kOk);
        assert_eq!(h.pass_linear_objectives(2, &original), kOk);
        assert_eq!(h.run(), kOk);
        let mut check = |count, batch: &[HighsLinearObjective], expected| {
            let lp = h.get_lp().clone();
            let solution = h.get_solution().clone();
            let basis = h.get_basis().clone();
            let info = h.get_info().clone();
            assert_eq!(h.pass_linear_objectives(count, batch), expected);
            assert_eq!(h.get_num_linear_objectives(), 2);
            assert_eq!(h.get_linear_objective(0), &original[0]);
            assert_eq!(h.get_linear_objective(1), &original[1]);
            assert_eq!(h.get_lp(), &lp);
            assert_eq!(h.get_solution(), &solution);
            assert_eq!(h.get_basis(), &basis);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert_eq!(h.get_info().valid, info.valid);
            assert_eq!(h.get_objective_value(), info.objective_function_value);
            assert_eq!(h.run(), kOk);
            assert_eq!(h.get_solution().col_value, [6., 0.]);
        };
        check(-1, &[], kOk);
        check(2, &replacement[..1], kError);
        for invalid in [&[4.][..], &[0., 1., 2.]] {
            check(2, &[objective(8, invalid), replacement[1].clone()], kError);
            check(2, &[replacement[0].clone(), objective(2, invalid)], kError);
        }
        if !blend {
            check(3, &repeated, kError);
        } else {
            assert_eq!(h.pass_linear_objectives(3, &repeated), kOk);
        }
        // Reuse both old priorities and ignore the duplicate beyond the requested prefix.
        assert_eq!(h.pass_linear_objectives(2, &repeated), kOk);
        assert_eq!(h.get_num_linear_objectives(), 2);
        assert_eq!(h.get_linear_objective(0), &replacement[0]);
        assert_eq!(h.get_linear_objective(1), &replacement[1]);
        assert_eq!(h.run(), kOk);
        assert_eq!(h.get_solution().col_value, [0., 6.]);
        assert_eq!(h.pass_linear_objectives(0, &replacement), kOk);
        assert_eq!(h.get_num_linear_objectives(), 0);
    }
}

#[test]
fn multi_objective() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![18.0, 8.0, 14.0];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![3.0, 1.0, 1.0, 1.0, 1.0, 2.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);

    for k in 0..2 as HighsInt {
        // Pass 0 is continuous; pass 1 integer
        for l in 0..2 as HighsInt {
            // Pass 0 is with unsigned weights and coefficients
            let obj_mu: f64 = if l == 0 { 1.0 } else { -1.0 };

            if k == 0 {
                lp.integrality_.clear();
            } else if k == 1 {
                lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
            }
            h.pass_model(lp.clone());

            h.set_option_value("blend_multi_objectives", true);

            let mut linear_objective = HighsLinearObjective::default();
            let mut linear_objectives: Vec<HighsLinearObjective> = Vec::new();
            assert!(h.clear_linear_objectives() == HighsStatus::kOk);

            // Begin with an illegal linear objective
            linear_objective.weight = -obj_mu;
            linear_objective.offset = -obj_mu;
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 1.0, obj_mu * 0.0];
            linear_objective.abs_tolerance = 0.0;
            linear_objective.rel_tolerance = 0.0;
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kError);
            // Now legalise the linear objective so LP has nonunique optimal
            // solutions on the line joining (2, 6) and (5, 3)
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 1.0];
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_info().objective_function_value, -7.0));
            // Save the linear objective for the next
            linear_objectives.push(linear_objective.clone());

            // Add a second linear objective with a very small minimization
            // weight that should push the optimal solution to (2, 6)
            linear_objective.weight = obj_mu * 1e-4;
            linear_objective.offset = 0.0;
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 0.0];
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));
            linear_objectives.push(linear_objective.clone());

            assert!(h.clear_linear_objectives() == HighsStatus::kOk);
            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));

            // Set illegal priorities - that can be passed OK since
            // blend_multi_objectives = true
            linear_objectives[0].priority = 0;
            linear_objectives[1].priority = 0;
            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kOk);

            // Now test lexicographic optimization
            h.set_option_value("blend_multi_objectives", false);

            // Lexicographic using illegal priorities
            assert!(h.run() == HighsStatus::kError);

            // Priorities are illegal now blend_multi_objectives = false
            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kError);

            // Legal priorities for blend_multi_objectives = false
            linear_objectives[0].priority = 10;
            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kOk);

            // Lexicographic using existing multi objective data
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));

            // Back to blending
            h.set_option_value("blend_multi_objectives", true);
            assert!(h.clear_linear_objectives() == HighsStatus::kOk);
            linear_objectives[0].coefficients = vec![obj_mu * 1.0001, obj_mu * 1.0];
            linear_objectives[0].abs_tolerance = 1e-5;
            linear_objectives[0].rel_tolerance = 0.05;
            linear_objectives[1].weight = obj_mu * 1e-3;
            // Blending: first solve objective just giving unique optimal
            // solution
            assert!(h.pass_linear_objectives(1, &linear_objectives) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            // Back to lexicographic optimization
            h.set_option_value("blend_multi_objectives", false);

            // Lexicographic using non-trivial tolerances
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            if k == 0 {
                assert!(small_double_difference(h.get_solution().col_value[0], 4.9));
                assert!(small_double_difference(h.get_solution().col_value[1], 3.1));
            } else {
                assert!(small_double_difference(h.get_solution().col_value[0], 5.0));
                assert!(small_double_difference(h.get_solution().col_value[1], 3.0));
            }

            linear_objectives[0].abs_tolerance = kHighsInf;

            assert!(h.pass_linear_objectives(2, &linear_objectives) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            if k == 0 {
                assert!(small_double_difference(h.get_solution().col_value[0], 1.30069));
                assert!(small_double_difference(h.get_solution().col_value[1], 6.34966));
            } else {
                assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
                assert!(small_double_difference(h.get_solution().col_value[1], 6.0));
            }
        }
    }

    Highs::reset_thread_scheduler(true);
}

// Lexicographic optimization adds a row to the model for each objective but
// the last. A panic in the second solve must not leave the row there.
//
// The C++ throws std::bad_alloc from a line on, or an int once. Here both are
// panics, and run() catches the one that is thrown within a solve
#[test]
fn lexicographic_exception_removes_rows() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Mutex};
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-10., -1.];
    lp.col_lower_ = vec![0., 0.];
    lp.col_upper_ = vec![kHighsInf; 2];
    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![18., 8., 14.];
    lp.row_names_ = ["r0", "r1", "r2"].map(String::from).to_vec();
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![3., 1., 1., 1., 1., 2.];
    // Maximizing x + y, then x, gives (5, 3)
    let objective = |coefficients: [f64; 2], priority| HighsLinearObjective {
        weight: -1.,
        offset: 0.,
        coefficients: coefficients.to_vec(),
        abs_tolerance: 0.,
        rel_tolerance: 0.,
        priority,
    };
    let objectives = [objective([1., 1.], 2), objective([1., 0.], 1)];

    for mip in [false, true] {
        if mip {
            lp.integrality_ = vec![HighsVarType::kInteger; 2];
        }
        // Panic from the line that announces the second solve, when the row has
        // just been added, or from the first line of the solve itself
        for (in_solver, from_line_on) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut h = Highs::default();
            h.set_option_value("log_to_console", dev_run);
            h.set_option_value("presolve", kHighsOffString);
            h.set_option_value("blend_multi_objectives", false);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.pass_linear_objectives(2, &objectives) == HighsStatus::kOk);
            // The number of lines from that of the second solve, and whether to
            // panic
            let state = Arc::new(Mutex::new((0, true)));
            let shared = state.clone();
            h.set_callback(move |_, message, _, _| {
                let num_line = {
                    let mut state = shared.lock().unwrap();
                    if !state.1 {
                        return;
                    }
                    if state.0 > 0 || message.contains("Solving with objective 1") {
                        state.0 += 1;
                    }
                    state.0
                };
                let first_line = if in_solver { 2 } else { 1 };
                if num_line == first_line || (from_line_on && num_line > first_line) {
                    panic!("test exception");
                }
            });
            h.start_callback(kCallbackLogging);
            let status = catch_unwind(AssertUnwindSafe(|| h.run()));
            if !in_solver {
                assert!(status.is_err());
            } else {
                assert!(status.unwrap() == HighsStatus::kError);
                assert!(*h.get_model_status() == HighsModelStatus::kSolveError);
            }
            state.lock().unwrap().1 = false;
            assert!(state.lock().unwrap().0 > 0);
            assert!(*h.get_model_status() != HighsModelStatus::kOptimal);
            assert_eq!(h.get_num_row(), lp.num_row_);
            assert_eq!(h.get_lp().row_lower_, lp.row_lower_);
            assert_eq!(h.get_lp().row_upper_, lp.row_upper_);
            assert_eq!(h.get_lp().row_names_, lp.row_names_);
            assert_eq!(h.get_lp().a_matrix_.start_, lp.a_matrix_.start_);
            assert_eq!(h.get_lp().a_matrix_.index_, lp.a_matrix_.index_);
            assert_eq!(h.get_lp().a_matrix_.value_, lp.a_matrix_.value_);

            // The same object must still solve with the objectives, and with
            // costs for which the row would cut off the optimal solution (6, 0)
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!(small_double_difference(h.get_solution().col_value[0], 5.));
            assert!(small_double_difference(h.get_solution().col_value[1], 3.));
            assert!(h.clear_linear_objectives() == HighsStatus::kOk);
            assert!(h.change_cols_cost_by_range(0, 1, &lp.col_cost_) == HighsStatus::kOk);
            assert!(h.change_objective_sense(ObjSense::kMinimize) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(small_double_difference(h.get_info().objective_function_value, -60.));
            Highs::reset_thread_scheduler(true);
        }
    }
}
