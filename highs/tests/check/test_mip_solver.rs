//! Port of `check/TestMipSolver.cpp`.

use crate::special_lps::SpecialLps;
use highs::highs_api::highs::Highs;
use highs::io::highs_io::{highs_log_user, highs_print_string_as_heading, HighsLogOptions};
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::{HighsBasis, HighsObjectiveSolution, HighsSolution};
use highs::lp_data::highs_callback::HighsCallback;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_lp_utils::highs_var_type_to_string;
use highs::lp_data::highs_options::{
    kHipoString, kIpmString, kIpxString, kMipIpmSolverString, kMipLpSolverString, kPdlpString,
    kPresolveString, kSimplexString,
};
use highs::lp_data::highs_status::HighsStatus;
use highs::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use highs::mip::highs_conflict_pool::HighsConflictPool;
use highs::mip::highs_cut_pool::HighsCutPool;
use highs::mip::highs_domain::{HighsDomain, Reason};
use highs::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use highs::mip::highs_mip_solver::HighsMipSolver;
use highs::mip::highs_mip_solver_data::HighsMipSolverData;
use highs::mip::highs_dynamic_row_matrix::HighsDynamicRowMatrix;
use highs::mip::highs_node_queue::HighsNodeQueue;
use highs::mip::highs_pseudocost::HighsPseudocost;
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;
use highs::util::highs_utils::fractionality;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

const DEV_RUN: bool = false;
const DOUBLE_EQUAL_TOLERANCE: f64 = 1e-5;
const INF: f64 = kHighsInf;
// `#ifdef HIPO` in the C++: the Rust crate ports ipm/hipo, so it is built in
const HIPO: bool = true;

#[test]
fn scaled_mip_certifies_bounds_and_stops_in_original_units() {
    use HighsModelStatus::{kObjectiveTarget, kOptimal, kSolutionLimit};
    use HighsStatus::{kError, kOk, kWarning};

    // With presolve, root rounding finds the first solution and the solution limit
    // stops the run at it, as in C++ d1febfb56 (Feasibility Jump checks the limits).
    let first = (kWarning, kSolutionLimit);
    for (presolve, bound_scale, max_sols, target, gap, status, model_status) in [
        ("choose", 0, 1, INF, 0., first.0, first.1),
        ("off", 0, 1, INF, 0., kWarning, kSolutionLimit),
        ("off", 3, kHighsIInf, 1069., 0., kOk, kObjectiveTarget),
        ("off", 3, kHighsIInf, 1170., 0., kOk, kOptimal),
        ("off", 3, kHighsIInf, INF, 96., kOk, kOptimal),
    ] {
        let mut h = Highs::new();
        for (name, value) in [
            ("presolve", presolve),
            ("threads", "1"),
            ("log_to_console", "false"),
        ] {
            assert_eq!(h.set_option_value(name, value), kOk);
        }
        let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let sink = log.clone();
        assert_eq!(h.set_callback(move |_, message, _, _| sink.lock().unwrap().push_str(message)), kOk);
        assert_eq!(h.start_callback(kCallbackLogging), kOk);
        assert_eq!(h.add_col(1., 0., 1024., 0, &[], &[]), kOk);
        for col in 1..=5 {
            assert_eq!(h.add_col(64., 0., 1., 0, &[], &[]), kOk);
            assert_eq!(h.change_col_integrality(col, HighsVarType::kInteger), kOk);
        }
        for col in 1..=5 {
            assert_eq!(h.add_row(-INF, 1., 2, &[col, col % 5 + 1], &[1., 1.]), kOk);
        }
        assert_eq!(h.add_row(-INF, 1024., 2, &[0, 1], &[1., 1.]), kOk);
        assert_eq!(h.change_objective_sense(ObjSense::kMaximize), kOk);
        assert_eq!(h.change_objective_offset(17.), kOk);
        assert_eq!(h.set_option_value("user_objective_scale", -24), kOk);
        assert_eq!(h.set_option_value("user_bound_scale", bound_scale), kOk);
        assert_eq!(h.set_option_value("mip_max_improving_sols", max_sols), kOk);
        assert_eq!(h.set_option_value("objective_target", target), kOk);
        assert_eq!(h.set_option_value("mip_abs_gap", gap), kOk);
        assert_eq!(h.set_option_value("mip_rel_gap", 0.), kOk);
        let lp = h.get_lp().clone();
        let check_model = |h: &Highs| {
            let restored = h.get_lp();
            assert!(restored.equal_vectors(&lp));
            assert!(restored.a_matrix_.equivalent(&lp.a_matrix_));
            assert_eq!(restored.integrality_, lp.integrality_);
        };

        assert_eq!(h.run(), status);
        assert_eq!(*h.get_model_status(), model_status);
        // The clamp is reported, and the scaling advice is for the requested costs, as in C++.
        let text = std::mem::take(&mut *log.lock().unwrap());
        assert!(text.contains("MIP: user_objective_scale -24 raised to 0,"), "{text}");
        assert!(text.contains("User-scaled problem has some excessively small costs"), "{text}");
        let advice = text.contains("Consider setting the user_objective_scale option to -19");
        assert_eq!(advice, bound_scale == 0, "{text}");
        // No more than two bits can be one, and x <= 1024. Setting the
        // nonadjacent b and e gives 1024 + 128 + 17 = 1169.
        let (obj, bound) = (h.get_objective_value(), h.get_info().mip_dual_bound);
        assert!(obj <= 1169. && bound >= 1169. && bound.is_finite());
        let x = &h.get_solution().col_value;
        assert!(h.get_solution().value_valid && (0. ..=1024. - x[1]).contains(&x[0]));
        assert!((1..=5).all(|col| (x[col] == 0. || x[col] == 1.) && x[col] + x[col % 5 + 1] <= 1.));
        assert_eq!(obj, 17. + x[0] + 64. * x[1..].iter().sum::<f64>());
        if model_status == kOptimal {
            assert!(bound - obj <= gap);
        } else if model_status == kObjectiveTarget {
            assert!(obj > target);
        }
        let options = h.get_options();
        assert_eq!((options.user_objective_scale, options.user_bound_scale), (-24, bound_scale));
        assert_eq!((options.objective_target, options.mip_abs_gap), (target, gap));
        check_model(&h);

        if bound_scale == 3 {
            // Finite targets must not silently become the no-target sentinel.
            assert_eq!(h.set_option_value("objective_target", f64::MAX), kOk);
            assert_eq!(h.run(), kError);
            check_model(&h);
            assert_eq!(h.get_options().objective_target, f64::MAX);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn root_relaxation_takes_the_infinite_bound_of_the_model() {
    for sense in [ObjSense::kMinimize, ObjSense::kMaximize] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        h.set_option_value("presolve", "off");
        h.set_option_value("mip_improving_solution_save", true);
        assert_eq!(h.set_option_value("infinite_bound", 1e200), HighsStatus::kOk);
        // These fixed columns are above the default infinite bound. The LP solver
        // refused them until it got that option too. The five-cycle has independent
        // sets of up to two nodes, and the fixed columns cancel out.
        let big = 2.0_f64.powi(67);
        for cost in [1., -1.] {
            assert_eq!(h.add_col(cost, big, big, 0, &[], &[]), HighsStatus::kOk);
        }
        h.change_objective_sense(sense);
        for i in 2..7 {
            h.add_col(-(sense as i32 as f64), 0., 1., 0, &[], &[]);
            h.change_col_integrality(i, HighsVarType::kInteger);
        }
        for i in 0..5 {
            h.add_row(-INF, 1., 2, &[2 + i, 2 + (i + 1) % 5], &[1., 1.]);
        }
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        let optimum = -2. * sense as i32 as f64;
        assert_eq!(h.get_objective_value(), optimum);
        assert_eq!(h.get_info().mip_dual_bound, optimum);
    }
}

#[test]
fn expired_cut_has_no_coefficients_until_reused() {
    let mut pool = HighsCutPool::new(3, 10, 100, 0);
    let cut = pool.matrix_.add_row(&[0, 2], &[1., -2.], 2, true);
    pool.matrix_.remove_row(cut);
    // A bound change may still refer to this cut during conflict analysis.
    assert_eq!(pool.get_cut(cut), (&[][..], &[][..]));
    let replacement = pool.matrix_.add_row(&[1], &[3.], 1, true);
    assert_eq!(replacement, cut);
    assert_eq!(pool.get_cut(cut), (&[1][..], &[3.][..]));
}

#[test]
fn centring_after_basis_switch() {
    // light 88fa1102: the starting basis already satisfies the IPM stopping test.
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.offset_ = -3.;
    lp.col_cost_ = vec![-2., 3., 4., -2., 14., -1.];
    lp.col_lower_ = vec![-2.5, 0., 1., 0., -INF, 0.];
    lp.col_upper_ = vec![-1.5, 1., 11., 1., 5.5, 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![33.25, 8.];
    lp.row_upper_ = vec![INF; 2];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 6;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = vec![0, 0, 0, 1, 1, 3, 4];
    lp.a_matrix_.index_ = vec![0, 0, 1, 0];
    lp.a_matrix_.value_ = vec![2., 7., 3., 2.];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", "off");
    highs.set_option_value("random_seed", 2);
    highs.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_objective_value(), 60.5);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn integer_knapsack_after_root_cuts() {
    // Enumerating the 768 assignments gives a unique optimum at weight 47.
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-10., -16., 7., -11., 10., -17., -15.];
    lp.col_lower_ = vec![0., 0., -2., 0., -1., 0., 0.];
    lp.col_upper_ = vec![3., 3., 0., 1., 0., 1., 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![47.];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 7;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = (0..=7).collect();
    lp.a_matrix_.index_ = vec![0; 7];
    lp.a_matrix_.value_ = vec![9., 13., -6., 10., -10., 17., 15.];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", "off");
    highs.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert_eq!(highs.pass_model(lp), HighsStatus::kOk);
    assert_eq!(highs.run(), HighsStatus::kOk);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(highs.get_objective_value(), -56.);
    assert_eq!(highs.get_solution().col_value, [1., 2., -2., 0., 0., 0., 0.]);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_distillation() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    distillation_mip(&mut highs);

    Highs::reset_thread_scheduler(true);
}

// Fails but the cases work separately in
// MIP-rowless-1 and
// MIP-rowless-2 below
// #[test]
// fn mip_rowless() {
//     let mut highs = Highs::new();
//     if !DEV_RUN {
//         highs.set_option_value("output_flag", false);
//     }
//     rowless_mip(&mut highs);
// }

#[test]
fn mip_rowless_1() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    rowless_mip1(&mut highs);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_rowless_2() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    rowless_mip2(&mut highs);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solution_limit() {
    let filename = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);

    highs.set_option_value("presolve", kHighsOffString);
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 1);
    }

    // Test for kSolutionLimit with mip_max_nodes
    highs.set_option_value("mip_max_nodes", 0);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_nodes", kHighsIInf);
    highs.clear_solver();

    // Test for kSolutionLimit with mip_max_leaves
    highs.set_option_value("mip_max_leaves", 0);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_leaves", kHighsIInf);
    highs.clear_solver();

    // Test for kSolutionLimit with mip_max_improving_sols
    highs.set_option_value("mip_max_improving_sols", 1);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kSolutionLimit);
    highs.set_option_value("mip_max_improving_sols", kHighsIInf);
    highs.clear_solver();

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_integrality() {
    let filename = crate::instance("avgas.mps");

    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    highs.run();
    highs.read_model(&filename);
    // `lp` and `info` are references in the C++: re-read at each use
    let mut integrality: Vec<HighsVarType> =
        vec![HighsVarType::kContinuous; highs.get_lp().num_col_ as usize];
    let from_col0: HighsInt = 0;
    let to_col0: HighsInt = 2;
    let from_col1: HighsInt = 5;
    let to_col1: HighsInt = 7;
    let num_set_entries: HighsInt = 6;
    let mut set: Vec<HighsInt> = Vec::new();
    set.push(0);
    set.push(7);
    set.push(1);
    set.push(5);
    set.push(2);
    set.push(6);
    let mut mask: Vec<HighsInt> = vec![0; highs.get_lp().num_col_ as usize];
    for ix in 0..num_set_entries {
        let i_col: HighsInt = set[ix as usize];
        mask[i_col as usize] = 1;
        integrality[ix as usize] = HighsVarType::kInteger;
    }
    assert!(
        highs.change_cols_integrality_by_range(from_col0, to_col0, &integrality)
            == HighsStatus::kOk
    );
    assert!(
        highs.change_cols_integrality_by_range(from_col1, to_col1, &integrality)
            == HighsStatus::kOk
    );
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 3);
    } else {
        highs.set_option_value("output_flag", false);
    }
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    let optimal_objective: f64 = highs.get_info().objective_function_value;
    if DEV_RUN {
        println!("Objective = {}", optimal_objective);
    }

    // mip_node_count is always int64_t, so the following should be an
    // error depending on whether HIGHSINT64 is set
    let mut mip_node_count_int: HighsInt = 0;
    let required_return_status = if cfg!(feature = "highsint64") { HighsStatus::kOk } else { HighsStatus::kError };
    assert!(
        highs.get_info_value("mip_node_count", &mut mip_node_count_int) == required_return_status
    );
    let mut mip_node_count: i64 = 0;
    assert!(highs.get_info_value("mip_gap", &mut mip_node_count) == HighsStatus::kError);
    assert!(highs.get_info_value("mip_node_count", &mut mip_node_count) == HighsStatus::kOk);
    assert!(mip_node_count == 1);

    highs.clear_model();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    assert!(
        highs.change_cols_integrality_by_set(num_set_entries, &set, &integrality)
            == HighsStatus::kOk
    );
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    assert!(highs.get_info().objective_function_value == optimal_objective);

    integrality = vec![HighsVarType::kContinuous; highs.get_lp().num_col_ as usize];
    for ix in 0..num_set_entries {
        let i_col: HighsInt = set[ix as usize];
        integrality[i_col as usize] = HighsVarType::kInteger;
    }

    highs.clear_model();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    assert!(highs.change_cols_integrality_by_mask(&mask, &integrality) == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_model("");
    }
    highs.run();
    if DEV_RUN {
        highs.write_solution("", kSolutionStylePretty);
    }
    if DEV_RUN {
        highs.write_solution("", kSolutionStyleRaw);
    }
    assert!(highs.get_info().objective_function_value == optimal_objective);

    assert!(highs.get_info().mip_node_count == 1);
    assert!((highs.get_info().mip_dual_bound + 6.0).abs() < DOUBLE_EQUAL_TOLERANCE);
    assert!(highs.get_info().mip_gap.abs() < 1e-12);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_clear_integrality() {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    assert!(highs.get_lp().integrality_.len() > 0);
    highs.clear_integrality();
    assert!(highs.get_lp().integrality_.len() == 0);
}

#[test]
fn mip_nmck() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-3.0, -2.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![INF, INF, 1.0];
    lp.row_lower_ = vec![-INF, 12.0];
    lp.row_upper_ = vec![7.0, 12.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 4.0, 1.0, 2.0, 1.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    highs.set_option_value("highs_debug_level", kHighsDebugLevelCheap);
    if DEV_RUN {
        highs.set_option_value("log_dev_level", 2);
    }
    let return_status: HighsStatus = highs.run();
    assert!(return_status == HighsStatus::kOk);
    if DEV_RUN {
        highs.write_info("");
    }
    let info = highs.get_info();
    assert!(info.num_primal_infeasibilities == 0);
    assert!(info.max_primal_infeasibility == 0.0);
    assert!(info.sum_primal_infeasibilities == 0.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_maximize() {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    // Add an offset to make sure this is handled correctly
    let mut offset: f64 = -20.0;
    lp.offset_ = offset;
    optimal_objective += offset;
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    // `info` and `options` are references in the C++: re-read at each use
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    // Turn the problem into a maximization
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
    }
    lp.offset_ *= -1.0;
    optimal_objective *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    highs.set_option_value("solve_relaxation", true);
    optimal_objective = -11.2;
    assert!(highs.run() == HighsStatus::kOk);
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    highs.set_option_value("solve_relaxation", false);

    // Now test with a larger problem
    let use_avgas: bool = true;
    let model: &str = if use_avgas { "avgas" } else { "dcmulti" };
    let filename = crate::instance(&format!("{model}.mps"));
    highs.read_model(&filename);
    optimal_objective = if use_avgas { -6.0 } else { 188182.0 };
    offset = 0.0; // 5;
    optimal_objective += offset;
    lp = highs.get_lp().clone();
    lp.offset_ = offset;
    // Turn the model into a maximization MIP
    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
        if use_avgas {
            lp.integrality_.push(HighsVarType::kInteger);
        }
    }
    lp.offset_ *= -1.0;
    optimal_objective *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("mip_rel_gap", 0.0);

    assert!(highs.run() == HighsStatus::kOk);
    if DEV_RUN {
        let info = highs.get_info();
        println!("optimal_objective =             {:11.4}", optimal_objective);
        println!(
            "info.objective_function_value = {:11.4}",
            info.objective_function_value
        );
        println!("info.mip_dual_bound =           {:11.4}", info.mip_dual_bound);
        println!("info.mip_gap =                  {:11.4}", info.mip_gap);
    }
    assert!(
        (highs.get_info().objective_function_value - optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_info().objective_function_value - highs.get_info().mip_dual_bound).abs()
            <= highs.get_options().mip_abs_gap
    );
    assert!(highs.get_info().mip_gap.abs() <= highs.get_options().mip_rel_gap);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_unbounded() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    let mut return_status: HighsStatus;
    let mut model_status: HighsModelStatus;
    // One-variable unbounded MIP from SciPy HiGHS MIP wrapper #28
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-1.0];
    lp.col_lower_ = vec![0.0];
    lp.col_upper_ = vec![INF];
    lp.integrality_ = vec![HighsVarType::kInteger];

    let mut use_presolve: bool = false;
    let mut require_model_status: HighsModelStatus;
    for _k in 0..2 {
        if use_presolve {
            // With use_presolve = true, MIP solver returns
            // HighsModelStatus::kUnboundedOrInfeasible from presolve
            highs.set_option_value("presolve", kHighsOnString);
            require_model_status = HighsModelStatus::kUnboundedOrInfeasible;
        } else {
            // With use_presolve = false, MIP solver returns
            // HighsModelStatus::kUnbounded, because the all-zeros trivial
            // heuristic finds a feasible point
            //
            // Feasibility jump appears to find one before the all-zeros
            // trivial heuristic
            highs.set_option_value("presolve", kHighsOffString);
            require_model_status = HighsModelStatus::kUnbounded;
        }
        return_status = highs.pass_model(lp.clone());
        assert!(return_status == HighsStatus::kOk);

        return_status = highs.run();
        assert!(return_status == HighsStatus::kOk);

        model_status = *highs.get_model_status();
        assert!(model_status == require_model_status);

        // Second time through loop is with presolve
        use_presolve = true;
    }
    // Two-variable problem that is also primal unbounded as an LP, but
    // primal infeasible as a MIP.
    //
    // min -x subject to x+2y>=1, x>=0; 1/4 <= y <= 3/4; y\in{0,1}
    //
    // First the LP - unbounded
    lp.clear();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.25];
    lp.col_upper_ = vec![INF, 0.75];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![INF];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    use_presolve = false;
    for _k in 0..2 {
        if use_presolve {
            // With use_presolve = true, LP solver returns
            // HighsModelStatus::kUnbounded because it solves the LP after
            // presolve has returned
            highs.set_option_value("presolve", kHighsOnString);
            require_model_status = HighsModelStatus::kUnbounded;
        } else {
            // With use_presolve = false, LP solver returns
            // HighsModelStatus::kUnbounded
            highs.set_option_value("presolve", kHighsOffString);
            require_model_status = HighsModelStatus::kUnbounded;
        }

        return_status = highs.pass_model(lp.clone());
        assert!(return_status == HighsStatus::kOk);

        return_status = highs.run();
        assert!(return_status == HighsStatus::kOk);

        model_status = *highs.get_model_status();
        assert!(model_status == require_model_status);

        // Second time through loop is with presolve
        use_presolve = true;
    }

    // Now as a MIP - infeasible
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    // With(out) presolve, Highs::processedBoundsFindsInfeasibility()
    // performs inward integer rounding of [0.25, 0.75] to [1, 0] so
    // identifes infeasiblility. Hence MIP solver returns
    // HighsModelStatus::kInfeasible

    return_status = highs.pass_model(lp.clone());
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    model_status = *highs.get_model_status();
    assert!(model_status == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_od() {
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-2.0];
    lp.col_lower_ = vec![-INF];
    lp.col_upper_ = vec![1.5];
    lp.integrality_ = vec![HighsVarType::kInteger];
    let mut required_objective_value: f64 = -2.0;
    let mut required_x0_value: f64 = 1.0;

    // `info` and `solution` are references in the C++: re-read at each use

    let mut return_status: HighsStatus = highs.pass_model(lp.clone());
    assert!(return_status == HighsStatus::kOk);

    if DEV_RUN {
        println!("One variable unconstrained MIP: model");
        highs.write_model("");
    }

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    let style: HighsInt = kSolutionStylePretty;
    if DEV_RUN {
        println!("One variable unconstrained MIP: solution");
        highs.write_solution("", style);
    }

    let mut model_status: HighsModelStatus = *highs.get_model_status();

    assert!(model_status == HighsModelStatus::kOptimal);
    assert!(
        (highs.get_info().objective_function_value - required_objective_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_solution().col_value[0] - required_x0_value).abs() < DOUBLE_EQUAL_TOLERANCE
    );

    highs.change_col_bounds(0, -2.0, 2.0);

    if DEV_RUN {
        println!("After changing bounds: model");
        highs.write_model("");
    }

    return_status = highs.run();
    assert!(return_status == HighsStatus::kOk);

    model_status = *highs.get_model_status();

    if DEV_RUN {
        println!("After changing bounds: solution");
        highs.write_solution("", style);
    }

    required_objective_value = -4.0;
    required_x0_value = 2.0;
    assert!(model_status == HighsModelStatus::kOptimal);
    assert!(
        (highs.get_info().objective_function_value - required_objective_value).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(
        (highs.get_solution().col_value[0] - required_x0_value).abs() < DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_infeasible_start() {
    let mut sol = HighsSolution::default();
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // `model_status` is a reference in the C++: re-read at each use
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.5, 1.5];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    let rhs: f64 = 4.0;
    let delta: f64 = 0.99;
    lp.row_lower_ = vec![rhs - delta, rhs + delta];
    lp.row_upper_ = vec![rhs - delta, rhs + delta];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 2.0, 1.0];

    highs.pass_model(lp.clone());

    sol.col_value = vec![1.0, 1.0];
    highs.set_solution(&sol);
    //  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
    //  HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    // Stefan's example
    let filename = crate::instance("infeasible-mip1.mps");

    highs.read_model(&filename);
    sol.col_value = vec![
        75.0, 0.0, 275.0, 300.0, 300.0, 0.0, 0.0, 0.0, 50.0, 0.0, 0.0, //
        1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    highs.set_solution(&sol);
    assert!(highs.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_integrality() {
    use HighsStatus::{kError, kOk};
    use HighsVarType::{kContinuous, kInteger, kSemiInteger};

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.presolve(), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    let original = h.get_lp().clone();
    let reduced = h.get_presolved_lp().clone();
    let n = h.get_num_col() as usize;
    let mut mask = vec![0; n];
    mask[1] = 1;
    let mut types = vec![kContinuous; n];
    types[1] = kInteger;

    for len in [0, 1] {
        assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0][..len], &types), kError);
        assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0], &types[..len]), kError);
        assert_eq!(h.change_cols_integrality_by_range(1, 2, &types[..len]), kError);
    }
    for len in [0, n - 1] {
        assert_eq!(h.change_cols_integrality_by_mask(&mask[..len], &types), kError);
        assert_eq!(h.change_cols_integrality_by_mask(&mask, &types[..len]), kError);
    }
    assert_eq!(h.change_cols_integrality_by_set(0, &[], &[]), kOk);
    assert_eq!(h.get_lp(), &original);
    assert_eq!(h.get_lp().integrality_, original.integrality_);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    assert_eq!(h.get_presolved_lp(), &reduced);
    assert_eq!(h.get_presolved_lp().integrality_, reduced.integrality_);

    assert_eq!(h.change_cols_integrality_by_set(2, &[2, 0], &[kSemiInteger, kInteger]), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kNotPresolved);
    assert_eq!(h.change_cols_integrality_by_mask(&mask, &types), kOk);
    assert_eq!(h.change_cols_integrality_by_range(3, 4, &[kContinuous, kInteger, kInteger]), kOk);
    for (col, expected) in [kInteger, kInteger, kSemiInteger, kContinuous, kInteger, kContinuous]
        .into_iter().enumerate()
    {
        let mut kind = kContinuous;
        assert_eq!(h.get_col_integrality(col as HighsInt, &mut kind), kOk);
        assert_eq!(kind, expected);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_bounds() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-bounds";
    let test_mps = format!("{test_name}.mps");
    // Introduced due to #1325 observing that LI and UI are needed
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    let rhs: f64 = 10.99;
    lp.row_lower_ = vec![rhs, rhs, rhs];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 4, 5, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    highs.run();
    let obj0: f64 = highs.get_objective_value();
    if DEV_RUN {
        println!("Optimum at first run: {}", obj0);
    }
    // now write out to MPS and load again
    highs.write_model(&test_mps);
    highs.read_model(&test_mps);
    highs.run();
    let obj1: f64 = highs.get_objective_value();
    if DEV_RUN {
        println!(
            "Optimum at second run (after writing and loading again): {}",
            obj1
        );
    }
    assert!(obj0 == obj1);
    let _ = std::fs::remove_file(&test_mps);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_get_saved_solutions() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-get-saved-solutions";
    let solution_file = format!("{test_name}.sol");
    let model = "flugpl";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("mip_improving_solution_save", true);
    highs.set_option_value("mip_improving_solution_report_sparse", true);
    highs.set_option_value("mip_improving_solution_file", solution_file.as_str());
    highs.read_model(&model_file);
    highs.run();
    let saved_objective_and_solution: Vec<HighsObjectiveSolution> =
        highs.get_saved_mip_solutions().to_vec();
    let num_saved_solution: HighsInt = saved_objective_and_solution.len() as HighsInt;
    assert!(num_saved_solution > 0);
    let last_saved_solution: HighsInt = num_saved_solution - 1;
    assert!(
        saved_objective_and_solution[last_saved_solution as usize].objective
            == highs.get_info().objective_function_value
    );
    for i_col in 0..highs.get_lp().num_col_ {
        assert!(
            saved_objective_and_solution[last_saved_solution as usize].col_value[i_col as usize]
                == highs.get_solution().col_value[i_col as usize]
        );
    }
    let _ = std::fs::remove_file(&solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_objective_target() {
    let egout_optimal_objective: f64 = 568.1007;
    let egout_objective_target: f64 = 610.0;
    let filename = crate::instance("egout.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("objective_target", egout_objective_target);
    highs.read_model(&filename);
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kObjectiveTarget);
    assert!(highs.get_info().objective_function_value > egout_optimal_objective);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_max_offset_test() {
    let filename = crate::instance("egout.mps");
    let offset: f64 = 100.0;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    highs.run();
    let og_optimal_objective: f64 = highs.get_info().objective_function_value;
    let mut lp: HighsLp = highs.get_lp().clone();
    lp.offset_ = offset;
    highs.pass_model(lp.clone());
    highs.run();
    let offset_optimal_objective: f64 = highs.get_info().objective_function_value;
    assert!(objective_ok(
        offset + og_optimal_objective,
        offset_optimal_objective,
        DEV_RUN
    ));

    for i_col in 0..lp.num_col_ {
        lp.col_cost_[i_col as usize] *= -1.0;
    }
    lp.offset_ *= -1.0;
    lp.sense_ = ObjSense::kMaximize;
    highs.pass_model(lp.clone());
    highs.run();
    let max_offset_optimal_objective: f64 = highs.get_info().objective_function_value;
    assert!(objective_ok(
        max_offset_optimal_objective,
        -offset_optimal_objective,
        DEV_RUN
    ));

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_get_saved_solutions_presolve() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "MIP-get-saved-solutions-presolve";
    let solution_file = format!("{test_name}.sol");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_improving_solution_save", true);
    highs.set_option_value("mip_improving_solution_report_sparse", true);
    highs.set_option_value("mip_improving_solution_file", solution_file.as_str());
    // #1724: Add row to the example so that solution is non-zero
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    highs.pass_model(lp.clone());
    highs.run();
    let saved_objective_and_solution: Vec<HighsObjectiveSolution> =
        highs.get_saved_mip_solutions().to_vec();
    let num_saved_solution: HighsInt = saved_objective_and_solution.len() as HighsInt;
    assert!(num_saved_solution == 1);
    let last_saved_solution: HighsInt = num_saved_solution - 1;
    assert!(
        saved_objective_and_solution[last_saved_solution as usize].objective
            == highs.get_info().objective_function_value
    );
    for i_col in 0..highs.get_lp().num_col_ {
        assert!(
            saved_objective_and_solution[last_saved_solution as usize].col_value[i_col as usize]
                == highs.get_solution().col_value[i_col as usize]
        );
    }
    let report = std::fs::read_to_string(&solution_file).unwrap();
    assert_eq!(report, "Objective 1\n# Columns -1 sparse\nNoName 1 0\n");
    let _ = std::fs::remove_file(&solution_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn ip_infeasible_unbounded() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let delta: f64 = 0.2;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![-1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    highs.set_option_value("presolve", kHighsOffString);
    for k in 0..2 as HighsInt {
        for l in 0..2 as HighsInt {
            if l == 0 {
                // Infeasible
                lp.col_lower_ = vec![0.0, delta];
                lp.col_upper_ = vec![kHighsInf, 1.0 - delta];
            } else {
                // Unbounded
                lp.col_lower_ = vec![0.0, -delta];
                lp.col_upper_ = vec![kHighsInf, 1.0 + delta];
            }
            // Solve
            highs.pass_model(lp.clone());
            highs.run();
            let required_model_status: HighsModelStatus;
            if k == 0 {
                // Presolve off
                if l == 0 {
                    // MIP solver proves infeasiblilty
                    required_model_status = HighsModelStatus::kInfeasible;
                } else {
                    // Relaxation is unbounded, but origin is feasible
                    required_model_status = HighsModelStatus::kUnbounded;
                }
            } else {
                // Presolve on
                if l == 0 {
                    // Inward integer rounding proves infeasiblilty
                    required_model_status = HighsModelStatus::kInfeasible;
                } else {
                    // Presolve identifies primal infeasible or unbounded
                    required_model_status = HighsModelStatus::kUnboundedOrInfeasible;
                }
            }
            if DEV_RUN {
                println!(
                    "For k = {} and l = {}, original bounds on col 1 are [{}, {}]: \
                     model status is \"{}\" and required status is \"{}\"",
                    k,
                    l,
                    lp.col_lower_[1],
                    lp.col_upper_[1],
                    highs.model_status_to_string(*highs.get_model_status()),
                    highs.model_status_to_string(required_model_status)
                );
            }
            assert!(*highs.get_model_status() == required_model_status);
        }
        highs.set_option_value("presolve", kHighsOnString);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn ip_with_fract_bounds_no_presolve() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // No presolve
    highs.set_option_value("presolve", kHighsOffString);

    // IP without constraints and fractional bounds on variables
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -2.0, 3.0];
    lp.col_lower_ = vec![2.5, 2.5, 2.5];
    lp.col_upper_ = vec![6.5, 5.5, 7.5];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];

    // Solve
    highs.pass_model(lp.clone());
    highs.run();

    // Check status and optimal objective value
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(objective_ok(
        highs.get_info().objective_function_value,
        2.0,
        DEV_RUN
    ));

    // Fix an integer variable to a fractional value
    lp.col_upper_[0] = 2.5;

    // Solve again
    highs.pass_model(lp.clone());
    highs.run();

    // Infeasible
    assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

// #[test]
// fn mip_2084() {
//     // To be used to debug #2084
//     let mut h = Highs::new();
//     // No presolve
//     h.set_option_value("output_flag", DEV_RUN);
//
//     // Minimize
//     //   3x + y
//     // Subject to
//     //   47x + 19y = 10000000002226
//     //   23x + 57y = 10000000013254
//     // General
//     //   x y
//     // End
//
//     let mut lp = HighsLp::default();
//     lp.num_col_ = 2;
//     lp.num_row_ = 2;
//     lp.col_cost_ = vec![3.0, 1.0];
//     lp.col_lower_ = vec![0.0, 0.0];
//     lp.col_upper_ = vec![kHighsInf, kHighsInf];
//     lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
//     lp.row_lower_ = vec![10000000002226.0, 10000000013254.0];
//     lp.row_upper_ = vec![10000000002226.0, 10000000013254.0];
//     lp.a_matrix_.start_ = vec![0, 2, 4];
//     lp.a_matrix_.index_ = vec![0, 1, 0, 1];
//     lp.a_matrix_.value_ = vec![47.0, 23.0, 19.0, 57.0];
//
//     // Solve
//     h.pass_model(lp.clone());
//     h.set_option_value("presolve", kHighsOffString);
//     h.run();
//     let require_model_status = *h.get_model_status();
//     if DEV_RUN {
//         println!(
//             "Solution is [{:24.18}, {:24.18}] with status {}",
//             h.get_solution().col_value[0],
//             h.get_solution().col_value[1],
//             h.model_status_to_string(require_model_status)
//         );
//     }
//
//     h.clear_solver();
//
//     h.set_option_value("presolve", "on");
//     h.run();
//     let model_status = *h.get_model_status();
//     if DEV_RUN {
//         println!(
//             "Solution is [{:24.18}, {:24.18}] with status {}",
//             h.get_solution().col_value[0],
//             h.get_solution().col_value[1],
//             h.model_status_to_string(model_status)
//         );
//     }
//     assert!(model_status == require_model_status);
// }

fn objective_ok(optimal_objective: f64, require_optimal_objective: f64, dev_run: bool) -> bool {
    let error: f64 = (optimal_objective - require_optimal_objective).abs()
        / f64::max(1.0, require_optimal_objective.abs());
    let error_ok: bool = error < 1e-10;
    if !error_ok && dev_run {
        println!(
            "Objective is {} but require {} (error {})",
            optimal_objective, require_optimal_objective, error
        );
    }
    error_ok
}

fn solution_ok(
    optimal_solution: &[f64],
    require_optimal_solution: &[f64],
    feasibility_tolerance: f64,
) -> bool {
    if optimal_solution.len() != require_optimal_solution.len() {
        return false;
    }
    let num_col: HighsInt = optimal_solution.len() as HighsInt;
    for i_col in 0..num_col {
        if (require_optimal_solution[i_col as usize] - optimal_solution[i_col as usize]).abs()
            > feasibility_tolerance
        {
            return false;
        }
    }
    true
}

// C++: void solve(Highs& highs, const HighsModelStatus require_model_status,
//                 std::string presolve);
fn solve_status(highs: &mut Highs, require_model_status: HighsModelStatus, presolve: &str) {
    assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);

    // start from scratch, so that a solution of a previous solve isn't used as a
    // start solution, and the solver data remain available after the solve
    assert!(highs.clear_solver() == HighsStatus::kOk);

    assert!(
        highs.run()
            == (if require_model_status == HighsModelStatus::kSolveError {
                HighsStatus::kError
            } else {
                HighsStatus::kOk
            })
    );

    assert!(*highs.get_model_status() == require_model_status);

    assert!(highs.reset_options() == HighsStatus::kOk);

    Highs::reset_thread_scheduler(true);
}

// C++: void solve(Highs& highs, std::string presolve,
//                 const HighsModelStatus require_model_status,
//                 const double require_optimal_objective = 0,
//                 const double require_iteration_count = -1);
fn solve(
    highs: &mut Highs,
    presolve: &str,
    require_model_status: HighsModelStatus,
    require_optimal_objective: f64,
    require_iteration_count: f64,
) {
    solve_status(highs, require_model_status, presolve);
    if require_model_status == HighsModelStatus::kOptimal {
        assert!(objective_ok(
            highs.get_info().objective_function_value,
            require_optimal_objective,
            DEV_RUN
        ));
    }
}

// C++: void solve(Highs& highs, std::string presolve,
//                 const HighsModelStatus require_model_status,
//                 const std::vector<double> optimal_solution);
fn solve_solution(
    highs: &mut Highs,
    presolve: &str,
    require_model_status: HighsModelStatus,
    require_optimal_solution: &[f64],
) {
    // get the tolerance before solve() resets the options
    let mip_feasibility_tolerance: f64 = highs.get_options().mip_feasibility_tolerance;
    solve_status(highs, require_model_status, presolve);
    if require_model_status == HighsModelStatus::kOptimal {
        assert!(solution_ok(
            &highs.get_solution().col_value,
            require_optimal_solution,
            mip_feasibility_tolerance
        ));
    }
}

fn distillation_mip(highs: &mut Highs) {
    let mut special_lps = SpecialLps::default();
    let mut lp = HighsLp::default();
    let mut require_model_status = HighsModelStatus::kNotset;
    let mut optimal_objective: f64 = 0.0;
    special_lps.distillation_mip(&mut lp, &mut require_model_status, &mut optimal_objective);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve doesn't reduce the LP
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip1(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    // solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

fn rowless_mip2(highs: &mut Highs) {
    let mut lp = HighsLp::default();
    let require_model_status: HighsModelStatus;
    let optimal_objective: f64;
    lp.num_col_ = 2;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0.0;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    require_model_status = HighsModelStatus::kOptimal;
    optimal_objective = -1.0;
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // Presolve reduces the LP to empty
    // solve(highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    solve(highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2122() {
    let filename = crate::instance("2122.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -187612.944194;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2171() {
    let filename = crate::instance("2171.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -22375.7585461;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2204() {
    let filename = crate::instance("issue-2204.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 6.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn zi_round_and_shifting_heuristics() {
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    // Enable both heuristics
    highs.set_option_value("mip_heuristic_run_zi_round", true);
    highs.set_option_value("mip_heuristic_run_shifting", true);
    highs.read_model(&model_file);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 82.19999924;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn no_analytic_centre() {
    // Issue #3761: switching off mip_find_analytic_centre means the analytic
    // centre is not computed
    let model_file = crate::instance("rgn.mps");

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_find_analytic_centre", false);
    highs.read_model(&model_file);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 82.19999924;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2290() {
    let filename = crate::instance("issue-2290.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -1.6666666666;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2409() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![0.1, 0.1];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 0.1;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    if DEV_RUN {
        println!("Testing that presolve reduces the problem to empty");
    }
    assert!(highs.presolve() == HighsStatus::kOk);
    assert!(*highs.get_model_presolve_status() == HighsPresolveStatus::kReducedToEmpty);

    if DEV_RUN {
        println!("\nTesting that with presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    highs.clear_solver();
    highs.set_option_value("output_flag", DEV_RUN);
    if DEV_RUN {
        println!("\nTesting that without presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2432() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-93.0, 25.0, 17.0];
    lp.col_lower_ = vec![-100.0, -100.0, -100.0];
    lp.col_upper_ = vec![120.0, 10.0, 0.0];
    lp.row_lower_ = vec![3994.5, -4878.3, -4930.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-89.0, -0.1, -8.6, -40.7, 77.2, -6.5, -12.0, -23.7, 72.78];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -3777.57124352;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    if DEV_RUN {
        println!("Testing that presolve reduces the problem");
    }
    assert!(highs.presolve() == HighsStatus::kOk);
    assert!(*highs.get_model_presolve_status() == HighsPresolveStatus::kReduced);

    if DEV_RUN {
        println!("\nTesting that with presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    highs.clear_solver();
    highs.set_option_value("output_flag", DEV_RUN);
    if DEV_RUN {
        println!("\nTesting that without presolve the correct optimal objective is found");
    }
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn mip_lp_solver_string() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value(kMipLpSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kMipLpSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kSimplexString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kIpmString) == HighsStatus::kOk);

    if HIPO {
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kOk);
    } else {
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kError);
    }

    assert!(h.set_option_value(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipLpSolverString, kPdlpString) == HighsStatus::kError);

    assert!(h.set_option_value(kMipIpmSolverString, "fred") == HighsStatus::kError);
    assert!(h.set_option_value(kMipIpmSolverString, kHighsChooseString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipIpmSolverString, kSimplexString) == HighsStatus::kError);
    assert!(h.set_option_value(kMipIpmSolverString, kIpmString) == HighsStatus::kOk);

    if HIPO {
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kOk);
    } else {
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kError);
    }

    assert!(h.set_option_value(kMipIpmSolverString, kIpxString) == HighsStatus::kOk);
    assert!(h.set_option_value(kMipIpmSolverString, kPdlpString) == HighsStatus::kError);
}

#[test]
fn mip_lp_solver() {
    let model_file = crate::instance("flugpl.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    let just_hipo_test: bool = false;
    if !just_hipo_test {
        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipIpmSolverString, kIpxString) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
    if HIPO {
        assert!(h.read_model(&model_file) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipLpSolverString, kHipoString) == HighsStatus::kOk);
        assert!(h.set_option_value(kMipIpmSolverString, kHipoString) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
}

// #[test]
// fn mip_sub_solver_time() {
//     let model = "flugpl"; //"rgn"; //
//     let model_file = crate::instance(&format!("{model}.mps"));
//     let mut h = Highs::new();
//     h.set_option_value("output_flag", DEV_RUN);
//     h.set_option_value("highs_analysis_level", kHighsAnalysisLevelMipTime);
//     assert!(h.read_model(&model_file) == HighsStatus::kOk);
//
//     assert!(h.run() == HighsStatus::kOk);
//     assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
// }

#[test]
fn get_fixed_lp() {
    let mut model = "avgas";
    let mut model_file = crate::instance(&format!("{model}.mps"));
    let mut fixed_lp = HighsLp::default();
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kError);

    model = "flugpl";
    model_file = crate::instance(&format!("{model}.mps"));
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kError);

    assert!(h.run() == HighsStatus::kOk);
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let mut solution: HighsSolution = h.get_solution().clone();

    // Transform the incumbent MIP into the fixed LP
    let mip: HighsLp = h.get_lp().clone();
    let mut col_set: Vec<HighsInt> = Vec::new();
    let mut fixed_value: Vec<f64> = Vec::new();
    for i_col in 0..mip.num_col_ {
        if mip.integrality_[i_col as usize] == HighsVarType::kInteger {
            col_set.push(i_col);
            fixed_value.push(solution.col_value[i_col as usize]);
        }
    }
    h.clear_integrality();
    let num_set_entries: HighsInt = col_set.len() as HighsInt;
    h.change_cols_bounds_by_set(num_set_entries, &col_set, &fixed_value, &fixed_value);
    h.set_option_value(kPresolveString, kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    // In calling changeColsBounds, the incumbent solution was always
    // cleared, so there was no information from which to construct an
    // advanced basis. Hence simplex starts from a logical basis and
    // requires a positive number of iterations (#2556)
    //
    // Before code to retain solution if changing the bounds and
    // solution remains feasible
    //
    //  REQUIRE(h.getInfo().simplex_iteration_count > 0);
    assert!(h.get_info().simplex_iteration_count == 0);

    // Now, passing the MIP solution, there is information from which to
    // construct an advanced basis. In the case of flugpl, this is
    // optimal, so no simplex iterations are required
    h.clear_solver();
    h.set_solution(&solution);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(h.get_info().simplex_iteration_count == 0);

    // Now re-load the MIP, re-solve, and get the fixed LP
    assert!(h.pass_model(mip.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    // REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
    assert!(objective_ok(
        mip_optimal_objective,
        h.get_info().objective_function_value,
        DEV_RUN
    ));

    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kOk);

    assert!(h.pass_model(fixed_lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );

    // Now run from saved solution (without presolve)
    h.clear_solver();
    h.set_solution(&solution);
    assert!(h.run() == HighsStatus::kOk);

    assert!(
        (h.get_info().objective_function_value - mip_optimal_objective).abs()
            < DOUBLE_EQUAL_TOLERANCE
    );
    assert!(h.get_info().simplex_iteration_count == 0);

    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    // Perturb one of the integer variables for code coverage of
    // warning: makes fixed LP of flugpl infeasible
    let integrality: Vec<HighsVarType> = h.get_lp().integrality_.clone();
    for i_col in 0..fixed_lp.num_col_ {
        if integrality[i_col as usize] != HighsVarType::kContinuous {
            solution.col_value[i_col as usize] -= 0.01;
            break;
        }
    }

    assert!(h.run() == HighsStatus::kOk);
    h.set_solution(&solution);

    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kWarning);

    assert!(h.pass_model(fixed_lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_presolved_mip() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![2.0, 6.0, 8.0];
    lp.row_upper_ = vec![2.0, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, -1.0, 2.0, 1.0, 3.0, -1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Code coverage of highsVarTypeToString for all cases
    let log_options: HighsLogOptions = h.get_options().log_options.clone();
    for i_var_type in -1..(HighsVarType::kImplicitInteger as HighsInt + 2) {
        highs_log_user(
            &log_options,
            HighsLogType::kInfo,
            &format!(
                "Variable type {:2} is {}\n",
                i_var_type,
                highs_var_type_to_string(i_var_type)
            ),
        );
    }
    h.pass_model(lp);
    h.presolve();
    // Presolved MIP has an implied integer, so this tests passing such
    let presolved_lp: HighsLp = h.get_presolved_model().lp_.clone();
    h.run();
    let lp_objective_value: f64 = h.get_objective_value();
    h.pass_model(presolved_lp);
    h.run();
    let presolved_lp_objective_value: f64 = h.get_objective_value();
    assert!(presolved_lp_objective_value == lp_objective_value);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn get_fixed_lp_semi() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 3.0, 1.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![1.0, 1.0, 3.0, 5.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kSemiContinuous,
        HighsVarType::kSemiInteger,
    ];
    lp.row_lower_ = vec![4.0, 10.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 5.0, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    // Code coverage of highsVarTypeToString for four main types
    for i_col in 0..lp.num_col_ {
        highs_log_user(
            &h.get_options().log_options,
            HighsLogType::kInfo,
            &format!(
                "Column {} is of type {}\n",
                i_col,
                highs_var_type_to_string(lp.integrality_[i_col as usize])
            ),
        );
    }
    h.pass_model(lp);
    h.run();
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let solution: HighsSolution = h.get_solution().clone();
    let mut fixed_lp = HighsLp::default();
    assert!(h.get_fixed_lp(&mut fixed_lp) == HighsStatus::kOk);

    assert!(h.pass_model(fixed_lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);

    assert!(h.get_info().objective_function_value == mip_optimal_objective);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn row_fixed_lp() {
    let model = "flugpl";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    let mip_optimal_objective: f64 = h.get_info().objective_function_value;
    let solution: HighsSolution = h.get_solution().clone();

    let lp: HighsLp = h.get_lp().clone();
    h.clear_integrality();
    h.change_rows_bounds_by_range(
        0,
        lp.num_row_ - 1,
        &solution.row_value,
        &solution.row_value,
    );
    h.set_option_value(kPresolveString, kHighsOffString);
    assert!(h.run() == HighsStatus::kOk);
    assert!(
        h.get_info().objective_function_value <= mip_optimal_objective + DOUBLE_EQUAL_TOLERANCE
    );

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2585() {
    let filename = crate::instance("issue-2585.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -175.91;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2173() {
    let filename = crate::instance("issue-2173.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -26770.8075489;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn parallel_mip_determinism() {
    let filename = crate::instance("bell5.mps");
    let num_runs: HighsInt = 6;
    let mut lp_iters: Vec<HighsInt> = vec![0; num_runs as usize];
    let mut expected_calls = None;
    for i in 0..num_runs {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        // Keep the records after run() so we can compare both schedules.
        highs::parallel::highs_parallel::initialize_scheduler(2);
        highs.profiling_.initialize(true, false);
        assert_eq!(highs.set_option_value("mip_rel_gap", 0.0), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("threads", 2), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("parallel", kHighsOnString), HighsStatus::kOk);
        // The simulation runs no lanes, and their solutions change the path
        assert_eq!(highs.set_option_value("mip_heuristic_run_lanes", false), HighsStatus::kOk);
        let simulate = i % 2 == 0;
        assert_eq!(highs.set_option_value("mip_search_simulate_concurrency", simulate), HighsStatus::kOk);
        assert_eq!(highs.get_options().mip_search_simulate_concurrency, simulate);
        highs.read_model(&filename);
        let require_model_status = HighsModelStatus::kOptimal;
        let optimal_objective: f64 = 8966406.491519;
        solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
        lp_iters[i as usize] = highs.get_info().simplex_iteration_count;
        // Scheduling can change the thread that solves each LP, not the total.
        let calls = |records: &[highs::lp_data::h_struct::HighsProfilingRecord]| {
            (kSubSolverDuSimplexBasis..=kSubSolverPrSimplexNoBasis)
                .map(|clock| records.iter().map(|r| r.num_call[clock as usize]).sum::<HighsInt>())
                .collect::<Vec<_>>()
        };
        let profile = &highs.profiling_;
        // Pausing the parent for nested solves must not count a second solve
        // or leave subsequent LPs charging the sub-MIP record.
        assert_eq!(profile.submip, [0, 0]);
        assert_eq!(profile.record[0].num_call[kSubSolverMip as usize], 1);
        assert_eq!(profile.record[0].num_call[kSolveTime as usize], 1);
        assert!(profile.record.iter().any(|r| r.num_call[kSubSolverSubMip as usize] > 0));
        assert!(profile.submip_record.iter().any(|r| r.num_call[kSolveTime as usize] > 0));
        for record in profile.record.iter().chain(&profile.submip_record) {
            assert!(record.start_time.iter().all(|start| !start.is_sign_negative()));
        }
        if simulate {
            assert_eq!(profile.record[1].num_call[kSubSolverDuSimplexBasis as usize], 0);
        }
        let totals = (calls(&profile.record), calls(&profile.submip_record));
        assert!(totals.0[0] > 0 && totals.1[0] > 0);
        assert_eq!(&totals, expected_calls.get_or_insert_with(|| totals.clone()));
        if i > 0 {
            assert!(lp_iters[i as usize] == lp_iters[0]);
        }
    }
}

#[test]
fn opportunistic_search_keeps_the_optimum_and_yields_to_simulation() {
    let run = |opportunistic: bool, simulate: bool| {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs::parallel::highs_parallel::initialize_scheduler(8);
        for (name, value) in [("threads", "8"), ("parallel", kHighsOnString), ("mip_rel_gap", "0")] {
            assert_eq!(highs.set_option_value(name, value), HighsStatus::kOk);
        }
        assert_eq!(highs.set_option_value("mip_opportunistic_search", opportunistic), HighsStatus::kOk);
        assert_eq!(highs.set_option_value("mip_search_simulate_concurrency", simulate), HighsStatus::kOk);
        highs.read_model(&crate::instance("bell5.mps"));
        solve(&mut highs, kHighsOffString, HighsModelStatus::kOptimal, 8966406.491519, -1.0);
        (highs.get_info().mip_node_count, highs.get_info().simplex_iteration_count)
    };
    // With eight workers a round may end before the slowest; nodes it did not
    // reach must go back to the queue, or the optimum can be lost.
    run(true, false);
    // Simulated concurrency overrides the option, so the search is unchanged.
    assert_eq!(run(true, true), run(false, true));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2957() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 2.0];
    lp.col_lower_ = vec![0.0, 8.0];
    lp.col_upper_ = vec![20.0, 20.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![20.1];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.pass_model(lp);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 28.2;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_2975() {
    //   min  2*b + 99999*y
    //   s.t. a + b = 10
    //        a - 100*y <= 0
    //        a, b >= 0;  y binary
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    let a: HighsInt = 0;
    let b: HighsInt = 1;
    let y: HighsInt = 2;
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0];
    lp.col_cost_ = vec![0.0, 2.0, 99999.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![10.0, -kHighsInf];
    lp.row_upper_ = vec![10.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![a, b, a, y];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -100.0];
    highs.pass_model(lp);
    highs.run();
    assert!(highs.get_info().objective_function_value == 20.0);
    assert!(highs.get_solution().col_value[y as usize] == 0.0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3118() {
    let m: f64 = 1e10;
    //   min    x +   y
    //   s.t.   x + M*y = 1
    //        M*x +   y = 1
    //          x, y binary
    //   Initial "solution" x = y = 1/M
    //
    // This problem is found infeasible in presolve, but the point x = y
    // = 1/M is integer feasible to within the tolerances, so is
    // acccepted as an optimal solution to the problem
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let x: HighsInt = 0;
    let y: HighsInt = 1;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.col_cost_ = vec![1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![1.0, 1.0];
    lp.row_upper_ = vec![1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![x, y, x, y];
    lp.a_matrix_.value_ = vec![1.0, m, m, 1.0];
    highs.pass_model(lp.clone());

    let solution_values: Vec<f64> = vec![1.0 / m; lp.num_col_ as usize];
    highs.set_sparse_solution(2, &[], &solution_values);

    // The reduced MIP has bounds [1, 0] on column 1, so the start
    // solution is trivially infeasible in the presolved space
    highs.run();
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!((2.0 / m - highs.get_info().objective_function_value).abs() < 1e-9);
    if DEV_RUN {
        highs.write_solution("", 1);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3118a() {
    let m: f64 = 1e10;
    //   max f = x
    //   s.t.    x - M*y  = -1
    //           x       <=  b
    //           x, y integer in [0, 2]x[0, 1]
    //
    // The MIP is not feasible over the integers for any b
    //
    // With initial "solution" x = 0; y = 1/M
    //
    // For b = 0: (0, 1/M) with f = 0 is the only feasible solution of
    // the relaxation, and it's also feasible for the MIP, so claiming
    // it is optimal when presolve identifies infeasibility is clearly
    // justified
    //
    // For b = 1: (1, 2/M) with f = 1 is the optimal solution of the
    // relaxation, and it's also feasible for the MIP. However, claiming
    // that the initial "solution" (0, 1/M) with f = 0 is optimal when
    // presolve identifies infeasibility is still justified, because
    // it's a point that is feasible for a MIP that is deemed infeasible
    // by presolve
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let x: HighsInt = 0;
    let y: HighsInt = 1;
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![2.0, 1.0];
    lp.col_cost_ = vec![1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-1.0, -kHighsInf];
    lp.row_upper_ = vec![-1.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![x, y, x];
    lp.a_matrix_.value_ = vec![1.0, -m, 1.0];

    for k in 0..2 as HighsInt {
        let b: HighsInt = if k == 0 { 0 } else { 1 };
        lp.row_upper_[1] = b as f64;

        highs.pass_model(lp.clone());

        // Solve as MIP
        if DEV_RUN {
            println!("================\nCase b = {} (MIP)\n================", b);
        }
        highs.set_option_value("solve_relaxation", false);
        let mut solution_values: Vec<f64> = vec![0.0, 1.0 / m];
        highs.set_sparse_solution(2, &[], &solution_values);

        // The reduced MIP has bounds [1, 0] on column 1, so the start
        // solution is trivially infeasible in the presolved space
        highs.run();
        if DEV_RUN {
            highs.write_solution("", 1);
        }
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);

        // Solve as LP
        if DEV_RUN {
            println!("===============\nCase b = {} (LP)\n===============", b);
        }
        highs.set_option_value("solve_relaxation", true);
        highs.clear_solver();
        highs.run();
        highs.write_solution("", 1);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let lp_objective_value: f64 = highs.get_info().objective_function_value;

        solution_values = highs.get_solution().col_value.clone();
        highs.set_sparse_solution(2, &[], &solution_values);

        let mut valid = false;
        let mut integral = false;
        let mut feasible = false;
        assert!(
            highs.assess_primal_solution(&mut valid, &mut integral, &mut feasible)
                == HighsStatus::kOk
        );
    }

    Highs::reset_thread_scheduler(true);
}

// Keep the callback, options and original LP alive while the solver points at them.
fn with_mip_solver<T>(lp: HighsLp, test: impl FnOnce(&mut HighsMipSolver) -> T) -> T {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.pass_model(lp.clone());
    let mut callback = HighsCallback::new(&mut highs);
    let solution = HighsSolution::default();
    let mut solver = Box::new(HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0));
    let data = HighsMipSolverData::new(&solver);
    solver.set_mipdata(Some(data));
    solver.mipdata_mut().progress.feastol = 1e-6;
    test(&mut solver)
}

#[test]
fn concurrent_termination_reaches_submip_after_parent_drops() {
    with_mip_solver(HighsLp::default(), |sub| {
        assert_eq!(sub.terminator_.concurrency(), 0);
        let peer = with_mip_solver(HighsLp::default(), |parent| {
            let record = parent.initialise_terminator_record(3);
            parent.initialise_terminator(0, record.clone());
            sub.initialise_terminator_from(parent);
            parent.initialise_terminator(2, record);
            parent.terminator_.clone()
        });
        assert_eq!(sub.terminator_.concurrency(), 3);
        assert_eq!(sub.terminator_.my_instance(), 0);
        assert!(!sub.terminator_terminated());
        std::thread::spawn(move || peer.terminate()).join().unwrap();
        assert!(sub.terminator_terminated());
        assert_eq!(sub.termination_status(), HighsModelStatus::kHighsInterrupt);
        sub.initialise_terminator(0, sub.initialise_terminator_record(1));
        assert!(!sub.terminate());
        assert!(!sub.terminator_terminated());
    });
}

#[test]
fn propagate_both_row_sides_and_cuts_in_batches() {
    use HighsBoundType::{kLower, kUpper};
    // 4 <= x - y <= 6, x + z <= 11. Cuts: x + w <= 9, w + v >= 12.
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.; 5];
    lp.col_lower_ = vec![0.; 5];
    lp.col_upper_ = vec![10., 2., 10., 10., 10.];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![4., -INF];
    lp.row_upper_ = vec![6., 11.];
    lp.a_matrix_.start_ = vec![0, 2, 3, 4, 4, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 1., -1., 1.];
    lp.set_matrix_dimensions();
    let mut pool = HighsCutPool::new(5, 10, 100, 0);
    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        solver.mipdata_mut().domains[0].add_cutpool(&mut pool);
        pool.add_cut(solver, &mut [0, 3], &mut [1., 1.], 9., true, true, false);
        pool.add_cut(solver, &mut [3, 4], &mut [-1., -1.], -12., true, true, false);
        let (domain, ctx) = solver.mipdata_mut().domain_for_propagation();
        domain.propagate(ctx);
        assert!(!domain.infeasible());
        // The second row and second cut see x >= 4 and w <= 5 respectively
        // only on the next pass through their batch.
        let changes: Vec<_> = domain.get_domain_change_stack().iter()
            .zip(domain.get_domain_change_reason())
            .map(|(c, &reason)| (c.column, c.boundtype, c.boundval, reason))
            .collect();
        assert_eq!(changes, [
            (0, kUpper, 8., Reason::model_row_upper(0)),
            (0, kLower, 4., Reason::model_row_lower(0)),
            (3, kUpper, 5., Reason::cut(0, 0)),
            (3, kLower, 2., Reason::cut(0, 1)),
            (4, kLower, 2., Reason::cut(0, 1)),
            (2, kUpper, 7., Reason::model_row_upper(1)),
            (4, kLower, 7., Reason::cut(0, 1)),
            // w >= 2 now implies x <= 7 in the first cut.
            (0, kUpper, 7., Reason::cut(0, 0)),
        ]);
    });
}

fn equality_clique_fixing(val: HighsInt) {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![0.0; 5];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0; 5];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.a_matrix_.start_ = vec![0; 6];

    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        let data = solver.mipdata_mut();
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        let domain = &mut data.domains[0];
        let clique = [0, 1, 2, 3, 4].map(|col| CliqueVar::new(col, val));
        data.cliquetable.do_add_clique(&clique, true, kHighsIInf);
        // Removing the clique must first fix its last active variable.
        for i in 0..4 {
            domain.fix_col(state.with_cliques(&data.cliquetable), i, (1 - val) as f64, Reason::unspecified());
            data.cliquetable.vertex_infeasible(state, domain, i, val);
        }
        assert!(domain.is_fixed(4));
        if val == 1 {
            assert_eq!(domain.col_lower_[4], 1.0);
        } else {
            assert_eq!(domain.col_upper_[4], 0.0);
        }
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn mip_equality_clique_fixing() {
    equality_clique_fixing(1);
}

#[test]
fn mip_equality_clique_fixing_to_zero() {
    equality_clique_fixing(0);
}

/// A point that satisfies all rows and cuts: a conflict says that its bound
/// changes cannot all hold, so it must not hold at the point.
fn assert_conflicts_exclude(pool: &HighsConflictPool, point: &[f64]) {
    assert!(pool.get_num_conflicts() > 0);
    let entries = pool.get_conflict_entry_vector();
    for (start, end) in pool.get_conflict_ranges() {
        if start < 0 {
            continue;
        }
        let all_hold = entries[start as usize..end as usize].iter().all(|change| {
            let value = point[change.column as usize];
            if change.boundtype == HighsBoundType::kLower { value >= change.boundval } else { value <= change.boundval }
        });
        assert!(!all_hold);
    }
}

#[test]
fn mip_conflict_reason_in_reused_cut_slot() {
    use HighsBoundType::kLower;
    // A bound change names the cut that it comes from by the slot of the cut in
    // its pool. The cut can age out while the bound change still stands, and the
    // next cut takes the slot. Conflict analysis then explained x >= 1 with the
    // new cut x + z <= 1, and learned that z = 1 implies x = 1. The point
    // (0, 0, 1) satisfies both cuts
    let (x, y, z) = (0, 1, 2);
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.; 3];
    lp.col_lower_ = vec![0.; 3];
    lp.col_upper_ = vec![1.; 3];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    // a redundant row
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![3.];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0; 3];
    lp.a_matrix_.value_ = vec![1.; 3];
    lp.set_matrix_dimensions();

    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        solver.mipdata_mut().nodequeue.set_num_col(3);
        let data = solver.mipdata();
        let mut cutpool = HighsCutPool::new(3, 5, 100, 0);
        let mut conflictpool = HighsConflictPool::new(5, 100);
        let mut pseudocost = HighsPseudocost::with_num_col(3, 8);
        let mut globaldom = HighsDomain::clone_boxed(&data.domains[0], None);
        globaldom.add_cutpool(&mut cutpool);
        globaldom.add_conflict_pool(&mut conflictpool);
        let slot = cutpool.add_cut(solver, &mut [x, y], &mut [-1., 1.], 0., false, true, false);

        // the cut y <= x gives x >= 1
        let mut localdom = HighsDomain::clone_boxed(&globaldom, None);
        for col in [z, y] {
            localdom.change_bound_col(data.propagation(), kLower, col, 1., Reason::branching());
            localdom.propagate(data.propagation());
        }
        assert!(!localdom.infeasible());
        assert_eq!(localdom.col_lower_[x as usize], 1.);

        while cutpool.get_num_cuts() > 0 {
            cutpool.perform_aging();
        }
        assert_eq!(cutpool.add_cut(solver, &mut [x, z], &mut [1., 1.], 1., false, true, false), slot);
        localdom.propagate(data.propagation());
        assert!(localdom.infeasible());

        localdom.conflict_analysis(data.conflict_inputs(), &mut conflictpool, &mut globaldom, &mut pseudocost);
        assert_conflicts_exclude(&conflictpool, &[0., 0., 1.]);
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn mip_conflict_infinite_term_in_reused_cut_slot() {
    use HighsBoundType::{kLower, kUpper};
    // As above, but the next cut is z <= x + w, which bounds x on the same side.
    // Nothing bounded w when the cut y <= x gave x >= 1. The slack for rounding
    // errors was then infinite, and conflict analysis explained x >= 1 without
    // any reason. It learned that u = 1 is impossible, but the point
    // (0, 0, 1, 0, 0) satisfies x + u <= 1 and both cuts
    let (x, y, u, z, w) = (0, 1, 2, 3, 4);
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.; 5];
    lp.col_lower_ = vec![0.; 5];
    lp.col_upper_ = vec![1., 1., 1., 1., INF];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[w as usize] = HighsVarType::kContinuous;
    // x + u <= 1
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![1.];
    lp.a_matrix_.start_ = vec![0, 1, 1, 2, 2, 2];
    lp.a_matrix_.index_ = vec![0; 2];
    lp.a_matrix_.value_ = vec![1.; 2];
    lp.set_matrix_dimensions();

    for x_type in [HighsVarType::kInteger, HighsVarType::kContinuous] {
        lp.integrality_[x as usize] = x_type;
        with_mip_solver(lp.clone(), |solver| {
            solver.mipdata_mut().progress.epsilon = 1e-9;
            solver.setup_domain_propagation();
            solver.mipdata_mut().nodequeue.set_num_col(5);
            let data = solver.mipdata();
            let mut cutpool = HighsCutPool::new(5, 5, 100, 0);
            let mut conflictpool = HighsConflictPool::new(5, 100);
            let mut pseudocost = HighsPseudocost::with_num_col(5, 8);
            let mut globaldom = HighsDomain::clone_boxed(&data.domains[0], None);
            globaldom.add_cutpool(&mut cutpool);
            globaldom.add_conflict_pool(&mut conflictpool);
            let slot = cutpool.add_cut(solver, &mut [x, y], &mut [-1., 1.], 0., false, true, false);

            let mut localdom = HighsDomain::clone_boxed(&globaldom, None);
            localdom.change_bound_col(data.propagation(), kLower, y, 1., Reason::branching());
            localdom.propagate(data.propagation());
            assert!(!localdom.infeasible());
            assert_eq!(localdom.col_lower_[x as usize], 1.);
            assert_eq!(localdom.col_upper_[u as usize], 0.);

            while cutpool.get_num_cuts() > 0 {
                cutpool.perform_aging();
            }
            globaldom.change_bound_col(data.propagation(), kUpper, w, 5., Reason::branching());
            assert_eq!(cutpool.add_cut(solver, &mut [x, z, w], &mut [-1., 1., -1.], 0., false, true, false), slot);
            localdom.change_bound_col(data.propagation(), kLower, u, 1., Reason::branching());
            assert!(localdom.infeasible());

            localdom.conflict_analysis(data.conflict_inputs(), &mut conflictpool, &mut globaldom, &mut pseudocost);
            assert_conflicts_exclude(&conflictpool, &[0., 0., 1., 0., 0.]);
            Highs::reset_thread_scheduler(true);
        });
    }
}

#[test]
fn variable_bound_of_integer_column() {
    // Cut generation replaces an integer column x by its distance to a variable
    // bound c + a y and takes that distance for an integer. Bounds such as
    // x >= 1.5 y were stored as they are, and a cut could then remove the
    // optimum. Both values of the bound have to be integers.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.; 3];
    lp.col_lower_ = vec![0.; 3];
    lp.col_upper_ = vec![9., 1., 9.];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.];
    lp.row_upper_ = vec![INF];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3];
    lp.a_matrix_.index_ = vec![0; 3];
    lp.a_matrix_.value_ = vec![1.; 3];
    lp.set_matrix_dimensions();

    // adds one bound of column col on binary column 1 and checks what is stored
    let check = |upper: bool, col: HighsInt, coef: f64, constant: f64, expected: (f64, f64, HighsInt)| {
        with_mip_solver(lp.clone(), |solver| {
            solver.setup_domain_propagation();
            let data = solver.mipdata_mut();
            let (domain, implications) = (&data.domains[0], &mut data.implications);
            if upper {
                implications.add_vub(domain, col, 1, coef, constant, 0);
            } else {
                implications.add_vlb(domain, col, 1, coef, constant, 0);
            }
            let mut stored = Vec::new();
            let bounds = if upper { implications.get_vubs(col) } else { implications.get_vlbs(col) };
            bounds.for_each(|&bin_col, bound| {
                assert_eq!(bin_col, 1);
                stored.push((bound.coef, bound.constant, bound.origin));
            });
            assert_eq!(stored, [expected], "upper {upper} col {col} coef {coef} constant {constant}");
        });
    };

    // an integer constant with a fractional coefficient
    check(false, 0, 1.5, 0., (2., 0., 0));
    check(false, 0, -1.5, 4., (-1., 4., 0));
    check(true, 0, 1.5, 4., (1., 4., 0));
    check(true, 0, -1.5, 4., (-2., 4., 0));
    // both fractional: x <= 4 at y = 0 and x <= 2 at y = 1
    check(true, 0, -1.7, 4.5, (-2., 4., 0));
    check(false, 0, 1.7, 1.5, (2., 2., 0));
    // no finite bound at y = 1
    check(true, 0, INF, 2.5, (INF, 2., 0));
    // rounding errors do not move the bound by a unit. The row does not belong to
    // a bound that allows more than the row
    check(true, 0, -2., 5. - 1e-15, (-2., 5., 0));
    check(true, 0, -2., 5. - 5e-7, (-2., 5., -1));
    check(false, 0, 2., 5e-7, (2., 0., -1));
    // the bound of a continuous column stays
    check(true, 2, -1.7, 4.5, (-1.7, 4.5, 0));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn long_implication_chain() {
    use HighsBoundType::kUpper;
    // Fixing a binary column applies its implications, which fix further ones.
    // Each step used to be a call inside the one before, so that a long chain
    // overflowed the stack. A step fixes the next column of the chain and two
    // more that hang off it, so that several columns wait at the depth limit.
    let length = 200000;
    let ncols = 3 * length;
    let n = ncols as usize;
    let mut lp = HighsLp::default();
    lp.num_col_ = ncols;
    lp.num_row_ = 0;
    lp.col_cost_ = vec![0.; n];
    lp.col_lower_ = vec![0.; n];
    lp.col_upper_ = vec![1.; n];
    lp.integrality_ = vec![HighsVarType::kInteger; n];
    lp.a_matrix_.start_ = vec![0; n + 1];
    lp.set_matrix_dimensions();

    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        let data = solver.mipdata_mut();
        // column "from" at 0 forces column "to" to 0
        let mut add_implication = |from: HighsInt, to: HighsInt| {
            data.cliquetable.do_add_clique(&[CliqueVar::new(from, 0), CliqueVar::new(to, 1)], false, kHighsIInf);
        };
        for i in 0..length {
            add_implication(3 * i, 3 * i + 1);
            if i + 1 != length {
                add_implication(3 * i, 3 * i + 3);
            }
            add_implication(3 * i + 1, 3 * i + 2);
        }

        let upper_limit = data.progress.upper_limit;
        let mut domain = HighsDomain::clone_boxed(&data.domains[0], None);
        domain.change_bound_col(data.propagation(), kUpper, 0, 0., Reason::branching());
        assert!(!domain.infeasible());
        assert!(domain.col_upper_.iter().all(|&upper| upper == 0.));

        // Two columns at the end can't both be 0. The conflict is found, and nothing
        // of it is left after backtracking.
        data.cliquetable.do_add_clique(&[CliqueVar::new(ncols - 1, 0), CliqueVar::new(ncols - 4, 0)], false, kHighsIInf);
        domain.backtrack(upper_limit);
        assert_eq!(domain.col_upper_[n - 1], 1.);
        domain.change_bound_col(data.propagation(), kUpper, 0, 0., Reason::branching());
        assert!(domain.infeasible());
        domain.backtrack(upper_limit);
        assert!(!domain.infeasible());
        domain.change_bound_col(data.propagation(), kUpper, 1, 0., Reason::branching());
        assert!(!domain.infeasible());
        assert_eq!(domain.col_upper_[2], 0.);
        assert_eq!(domain.col_upper_[3], 1.);
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn mip_clique_table_duplicate_size_two_cliques() {
    let edge = [CliqueVar::new(0, 1), CliqueVar::new(1, 1)];
    let other_edge = [CliqueVar::new(0, 1), CliqueVar::new(2, 1)];

    // Remove the last copy first, then the first copy first on a fresh table.
    let mut table = HighsCliqueTable::new(3);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.do_add_clique(&edge, false, kHighsIInf);
    assert_eq!(table.num_cliques(), 2);
    table.remove_clique(1, true);
    assert!(table.have_common_clique(edge[0], edge[1]));
    table.remove_clique(0, true);
    assert!(!table.have_common_clique(edge[0], edge[1]));

    let mut table = HighsCliqueTable::new(3);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.do_add_clique(&other_edge, false, kHighsIInf);
    table.do_add_clique(&edge, false, kHighsIInf);
    table.remove_clique(0, true);
    assert!(table.have_common_clique(edge[0], edge[1]));
    assert!(table.have_common_clique(other_edge[0], other_edge[1]));
    table.remove_clique(2, true);
    assert!(!table.have_common_clique(edge[0], edge[1]));
    assert!(table.have_common_clique(other_edge[0], other_edge[1]));
}

#[test]
fn issue_3170() {
    let filename = crate::instance("issue-3170.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -21446579.3647;
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3171() {
    let filename = crate::instance("issue-3171.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 42215.5250005;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3262() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);

    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMinimize;
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.col_cost_ = vec![0.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.0, -kHighsInf, 1.0];
    lp.row_upper_ = vec![kHighsInf, 307.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-100.0, 1.0, -1.0, 1.0, -1.0];

    highs.pass_model(lp);
    highs.set_option_value(kPresolveString, kHighsOffString);

    // REQUIRE_NOTHROW(highs.run()): a panic fails the test
    highs.run();

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_2900() {
    let filename = crate::instance("issue-2900.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 294856559.369;
    solve(&mut highs, kHighsOffString, require_model_status, optimal_objective, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn bounding_preserves_both_queue_orders_and_counts_pruned_weight_once() {
    let mut queue = HighsNodeQueue::default();
    for (bound, estimate, depth) in [(4., 5., 4), (1., 9., 5), (7., 8., 3), (2., 3., 5), (6., 7., 4)] {
        queue.emplace_node(vec![], vec![], bound, estimate, depth, None);
    }
    queue.set_optimality_limit(4.);
    assert_eq!(queue.perform_bounding(7.), 0.5);
    assert_eq!((queue.num_nodes(), queue.num_active_nodes()), (4, 2));
    assert_eq!(queue.perform_bounding(6.), 0.);
    assert_eq!((queue.num_nodes(), queue.num_active_nodes()), (3, 2));
    assert_eq!(queue.pop_best_node().lower_bound, 2.);
    assert_eq!(queue.pop_best_bound_node().lower_bound, 1.);
    assert!(queue.empty());
    assert_eq!(queue.get_best_lower_bound(), 4.);
}

#[test]
fn redcost_fixing_large_bounds() {
    let get_lurking_bounds = |lower, upper, redcost| {
        let mut lp = HighsLp::default();
        lp.num_col_ = 1;
        lp.num_row_ = 0;
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.col_cost_ = vec![redcost];
        lp.col_lower_ = vec![lower];
        lp.col_upper_ = vec![upper];
        lp.integrality_ = vec![HighsVarType::kInteger];
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = vec![0, 0];
        with_mip_solver(lp, |solver| {
            solver.mipdata_mut().progress.lower_bound = 0.0;
            solver.setup_domain_propagation();
            let data = solver.mipdata_mut();
            data.integral_cols.push(0);
            let mut root = data.lps.pop().unwrap();
            let mut fixing = std::mem::take(&mut data.redcostfixing);
            root.objective_bound = 0.0;
            root.lpsolver.solution_.col_dual = vec![redcost];
            let data = solver.mipdata();
            fixing.add_root_redcost(solver, data.get_cut_pool(), &mut root, &data.domains[0], &data.integral_cols, data.progress.lower_bound, data.progress.feastol);
            fixing.get_lurking_bounds(&data.integral_cols, data.get_domain())
        })
    };

    let bounds = get_lurking_bounds(0.0, 10.0, 1.0);
    assert!(!bounds.is_empty());
    for (_, change) in bounds {
        assert_eq!(change.boundtype, HighsBoundType::kUpper);
        assert!(change.boundval >= 0.0);
        assert!(change.boundval <= 9.0);
    }
    let bounds = get_lurking_bounds(-10.0, 0.0, -1.0);
    assert!(!bounds.is_empty());
    for (_, change) in bounds {
        assert_eq!(change.boundtype, HighsBoundType::kLower);
        assert!(change.boundval >= -9.0);
        assert!(change.boundval <= 0.0);
    }

    // An out-of-range opposite bound acts like infinity. The starting bound must fit.
    assert!(!get_lurking_bounds(0.0, 1e19, 1.0).is_empty());
    assert!(!get_lurking_bounds(-1e19, 0.0, -1.0).is_empty());
    assert!(get_lurking_bounds(1e16, 1e19, 1.0).is_empty());
    assert!(get_lurking_bounds(-1e19, -1e16, -1.0).is_empty());
    assert!(get_lurking_bounds(-INF, 0.0, 1.0).is_empty());
    assert!(get_lurking_bounds(0.0, INF, -1.0).is_empty());

    for (_, change) in get_lurking_bounds((kHighsIInf - 10) as f64, 1e19, 1.0) {
        assert!(change.boundval <= kHighsIInf as f64);
    }
    for (_, change) in get_lurking_bounds(-1e19, -((kHighsIInf - 10) as f64), -1.0) {
        assert!(change.boundval >= -(kHighsIInf as f64));
    }
}

#[test]
fn pr_3261() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![2.0, 2.0];
    lp.col_lower_ = vec![0.0, 2.0];
    lp.col_upper_ = vec![1.0, 3.0];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![7.0];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![2.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kSemiContinuous];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 7.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn pr_3260() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -3.0];
    lp.col_upper_ = vec![0.0, 1.0, 0.0];
    lp.row_lower_ = vec![-1.0, -1.0];
    lp.row_upper_ = vec![-1.0, -1.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 0.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

fn dual_fix_probing(mut lp: HighsLp, check: impl FnOnce(&HighsMipSolverData, HighsInt)) {
    lp.num_col_ = lp.col_cost_.len() as HighsInt;
    lp.num_row_ = lp.row_lower_.len() as HighsInt;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_lower_ = vec![0.0; lp.col_cost_.len()];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    with_mip_solver(lp, |solver| {
        solver.setup_domain_propagation();
        let data = solver.mipdata_mut();
        let domain = data.get_domain_mut();
        domain.recompute_locks();
        domain.set_dual_fix_probing_active(true);
        let mut num_bound_chgs = 0;
        data.run_probing(0, &mut num_bound_chgs);
        let (domain, ctx) = data.domain_for_propagation();
        domain.set_dual_fix_probing_active(false);
        domain.propagate(ctx);
        assert!(!domain.infeasible());
        check(data, num_bound_chgs);
        Highs::reset_thread_scheduler(true);
    });
}

#[test]
fn dual_fix_probing_nonzero_cost() {
    // x=1 removes both lower locks on y, so its cost fixes y=0. x=0 forces y=2.
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_upper_ = vec![1.0, 10.0];
    lp.row_lower_ = vec![1.0, 2.0, -INF];
    lp.row_upper_ = vec![INF, INF, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 2.0, -2.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, num_bound_chgs| {
        assert!(num_bound_chgs > 0);
        let substitutions = &data.implications.substitutions;
        assert_eq!(substitutions.len(), 1);
        assert_eq!(substitutions[0].substcol, 1);
        assert_eq!(substitutions[0].staycol, 0);
        assert_eq!(substitutions[0].offset, 2.0);
        assert_eq!(substitutions[0].scale, -2.0);
    });
}

#[test]
fn dual_fix_probing_tentative_global_fix() {
    // Both x + k + z <= 1 and -x + k + z <= 0 force k=0 in their respective probes.
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0; 3];
    lp.row_lower_ = vec![-INF, -INF];
    lp.row_upper_ = vec![1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, _| {
        let domain = data.get_domain();
        assert!(domain.is_fixed(1));
        assert_eq!(domain.col_lower_[1], 0.0);
        assert_eq!(domain.col_upper_[1], 0.0);
    });
}

fn tentative_clique_lp() -> HighsLp {
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 1.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 1, 3, 4];
    lp.a_matrix_.index_ = vec![0, 0, 1, 1];
    lp
}

#[test]
fn dual_fix_probing_tentative_clique_complement() {
    // x + k <= 1, k + y >= 0.5: the x=0 probe removes the upper lock on k.
    let mut lp = tentative_clique_lp();
    lp.row_lower_ = vec![-INF, 0.5];
    lp.row_upper_ = vec![1.0, INF];
    lp.a_matrix_.value_ = vec![1.0; 4];
    dual_fix_probing(lp, |data, _| {
        let subst = data.cliquetable.get_substitution(1).expect("k = 1 - x");
        assert_eq!(subst.substcol, 1);
        assert_eq!(subst.replace.col(), 0);
        assert_eq!(subst.replace.val(), 0);
    });
}

#[test]
fn dual_fix_probing_tentative_clique_equivalence() {
    // -x + k >= 0, k + y <= 10.5: the x=0 probe removes the lower lock on k.
    let mut lp = tentative_clique_lp();
    lp.row_lower_ = vec![0.0, -INF];
    lp.row_upper_ = vec![INF, 10.5];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, 1.0];
    dual_fix_probing(lp, |data, _| {
        let subst = data.cliquetable.get_substitution(1).expect("k = x");
        assert_eq!(subst.substcol, 1);
        assert_eq!(subst.replace.col(), 0);
        assert_eq!(subst.replace.val(), 1);
    });
}

#[test]
fn presolve_free_integer_column() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-50.0, 0.0, 0.0, -3.0, 5.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 0.0, 0.0, -3.0];
    lp.col_upper_ = vec![9.0, kHighsInf, kHighsInf, 6.0, 1.0, 6.0];
    lp.row_lower_ = vec![-kHighsInf, -2.0];
    lp.row_upper_ = vec![-6.0, -2.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 4, 5, 6, 7];
    lp.a_matrix_.index_ = vec![1, 0, 1, 1, 1, 1, 0];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, -1.0, -3.0, 1.0, 4.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -468.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
}

#[test]
fn issue_3274_1() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![0.0, 0.0, -12.0];
    lp.row_upper_ = vec![kHighsInf, 0.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2, 5, 7];
    lp.a_matrix_.index_ = vec![1, 0, 0, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, -1.0, 1.0, -68.0, -1.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, 0.0, -1.0);
    }
}

#[test]
fn issue_3274_2() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![1.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![3.0, 1.0, kHighsInf];
    lp.row_lower_ = vec![13.0, 0.0];
    lp.row_upper_ = vec![kHighsInf, 0.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 1];
    lp.a_matrix_.value_ = vec![9.0, 1.0, 7.0, -1.0, -1.0];
    lp.integrality_ = vec![
        HighsVarType::kSemiContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, 1.0, -1.0);
    }
}

#[test]
fn pr_3268() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-1.0, -1.0, -2.0, 0.0, 1.0];
    lp.col_upper_ = vec![kHighsInf, 0.0, 0.0, 1.0, 2.0];
    lp.row_lower_ = vec![-kHighsInf, -4.0, 2.0];
    lp.row_upper_ = vec![-5.0, -4.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 0, 1, 0, 2, 1, 2];
    lp.a_matrix_.value_ = vec![2.0, -2.0, 1.0, -6.0, 3.0, 2.0, -1.0, 1.0, -2.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kSemiInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    // C++ default arguments: require_optimal_objective = 0,
    // require_iteration_count = -1
    solve(&mut highs, kHighsOnString, HighsModelStatus::kInfeasible, 0.0, -1.0);
}

#[test]
fn issue_3271() {
    // LP is
    //
    // min 3z subject to -15.5 <= x; x <= 4.5, y free z = 0; x, y, z all integer
    //
    // During row pass of HPresolve::initialRowAndColPresolve, singleton
    // row -15.5 <= x is removed, giving x \in [-15.5, 4.5] and, since
    // the colunn is empty, x is fixed to 4.5 - unless bound on x is
    // rounded to 4 first.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![0.0, 0.0, 3.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![4.5, kHighsInf, 0.0];
    lp.row_lower_ = vec![-15.5];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    solve(&mut highs, kHighsOnString, HighsModelStatus::kOptimal, 0.0, -1.0);
}

#[test]
fn issue_3273() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0, 1.0];
    lp.row_lower_ = vec![0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 12.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1.0, -1.0, 1.0, 1.0, 1000.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_solution: Vec<f64> = vec![1.0, 11.0, 1.0, 1.0];
    solve_solution(&mut highs, kHighsOffString, require_model_status, &optimal_solution);
    highs.set_option_value("output_flag", DEV_RUN);
    solve_solution(&mut highs, kHighsOnString, require_model_status, &optimal_solution);
    highs.set_option_value("output_flag", DEV_RUN);

    // "Ultimate" optimal solution is
    //
    // (1+2*epsilon, 11+epsilon, 1+epsilon, 1)
    //
    // which has objective 12 + 3*epsilon
    //
    // Have to use epsilon = mip_feasibility_tolerance/2 due to rounding
    // in computing 1 + 2 * epsilon
    let epsilon: f64 = 0.5 * highs.get_options().mip_feasibility_tolerance;
    let mut solution = HighsSolution::default();
    solution.col_value = vec![1.0 + 2.0 * epsilon, 11.0 + epsilon, 1.0 + epsilon, 1.0];
    highs.set_solution(&solution);
    highs.set_option_value(kPresolveString, kHighsOffString);
    assert!(highs.run() == HighsStatus::kOk);

    assert!(*highs.get_model_status() == require_model_status);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn dominated_column_double_fixing() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 12;
    lp.num_row_ = 10;
    lp.col_names_ = ["c0", "c1", "c3", "c4", "c5", "c6", "c7", "c8", "c10", "c11", "c9", "c2"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    lp.col_cost_ = vec![-6.0, -4.0, 4.0, 8.0, 1.0, 5.0, -3.0, -3.0, -10.0, 4.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_upper_ = vec![1.0; lp.num_col_ as usize];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.row_lower_ = vec![
        -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, //
        -2.0, -kHighsInf, -kHighsInf, -1.0, -kHighsInf,
    ];
    lp.row_upper_ = vec![3.0, -2.0, 3.0, 1.0, 4.0, -2.0, -1.0, 4.0, -1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 8, 11, 13, 14, 17, 20, 23, 27, 30, 33, 38];
    lp.a_matrix_.index_ = vec![
        5, 9, 1, 3, 4, 5, 6, 8, 1, 4, 5, 5, 8, //
        2, 1, 6, 7, 2, 7, 8, 1, 4, 8, 1, 3, 4, //
        9, 4, 5, 6, 1, 8, 9, 4, 6, 7, 8, 9,
    ];
    lp.a_matrix_.value_ = vec![
        -4.0, 1.0, -1.0, -4.0, -3.0, 1.0, -1.0, 3.0, 4.0, 1.0, -4.0, -1.0, 1.0, //
        -1.0, -2.0, 1.0, -1.0, -2.0, -1.0, -4.0, -1.0, -4.0, -2.0, -3.0, 1.0, -1.0, //
        -1.0, 4.0, 4.0, -1.0, 1.0, 4.0, -1.0, -2.0, -1.0, 1.0, 3.0, 1.0,
    ];

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    solve(&mut highs, kHighsOffString, HighsModelStatus::kInfeasible, 0.0, -1.0);
    highs.set_option_value("output_flag", DEV_RUN);
    solve(&mut highs, kHighsOnString, HighsModelStatus::kInfeasible, 0.0, -1.0);
}

#[test]
fn implied_integer_bound_rounding() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = -4.0;
    lp.col_cost_ = vec![5.0, 0.0, 0.0, 0.0, 0.0, -2.5];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, -kHighsInf, -kHighsInf, -10.0];
    lp.col_upper_ = vec![6.0, 4.5, 1.0, 6.25, 10.0, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 40.0, -30.0, -kHighsInf, -28.5];
    lp.row_upper_ = vec![kHighsInf, 2.0, 40.0, -30.0, 0.5, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 10, 13, 15, 19];
    lp.a_matrix_.index_ = vec![0, 2, 3, 1, 2, 3, 5, 1, 2, 3, 2, 3, 5, 1, 3, 1, 2, 3, 5];
    lp.a_matrix_.value_ = vec![
        1.5, 7.0, 1.0, -1.0, -1.0 / 3.0, 2.0, 0.5, -1.0 / 3.0, 1.0, -5.0, //
        -1.0, -9.0, 3.0, 1.0, 1.0, 1.0, -1.0, -1.0, -20.0,
    ];

    let optimal_objective: f64 = -48401.0 / 1614.0;
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, optimal_objective, -1.0);
    }
}

#[test]
fn implied_row_dual_bound_invalidation() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 4.0, -2.0];
    lp.col_lower_ = vec![-kHighsInf, -5.0, 0.0, -5.0, 0.0, 0.0];
    lp.col_upper_ = vec![-10.0, kHighsInf, kHighsInf, 5.0, 7.0, 2.0];
    lp.row_lower_ = vec![-13.0, 11.0];
    lp.row_upper_ = vec![kHighsInf, 11.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 1, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-3.0, 1.0, -1.0, -1.0, -2.0, -1.0, -8.0, 1.0, -1.0, 10.0];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        solve(&mut highs, presolve, HighsModelStatus::kOptimal, -4.0, -1.0);
    }
}

// #[test]
// fn unresolved_infeasible_or_unbounded() {
//     let mut lp = HighsLp::default();
//     lp.num_col_ = 3;
//     lp.num_row_ = 2;
//     lp.col_cost_ = vec![0.0; lp.num_col_ as usize];
//     lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
//     lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
//     lp.row_lower_ = vec![0.0, -19.0];
//     lp.row_upper_ = lp.row_lower_.clone();
//     lp.integrality_ = vec![
//         HighsVarType::kInteger,
//         HighsVarType::kInteger,
//         HighsVarType::kInteger,
//     ];
//     lp.a_matrix_.format_ = MatrixFormat::kRowwise;
//     lp.a_matrix_.start_ = vec![0, 2, 4];
//     lp.a_matrix_.index_ = vec![1, 2, 0, 2];
//     lp.a_matrix_.value_ = vec![4.0, -1.0, 8.0, 1.0];
//
//     for presolve in [kHighsOnString, kHighsOffString] {
//         let mut highs = Highs::new();
//         //    highs.set_option_value("output_flag", DEV_RUN);
//         assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
//         solve(&mut highs, presolve, HighsModelStatus::kInfeasible, 0.0, -1.0);
//     }
// }

#[test]
fn implied_equation_unbounded() {
    // the MIP is unbounded, since x2 can be decreased and x1 increased without
    // bound. with MIP presolve off, the root LP relaxation is still presolved,
    // and the implied bounds on the row duals then point towards infinite row
    // bounds. such rows must not be identified as implied equations
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-4.0, -1.0, 0.0, 0.0, 0.0, 0.0, -3.0, -4.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, 0.0, 4.0, 0.0, 0.0, -10.0];
    lp.col_upper_ = vec![5.0, kHighsInf, 3.0, 1.0, 9.0, 4.0, 1.0, 10.0];
    lp.row_lower_ = vec![-19.0, -1.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kSemiContinuous,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 4, 6, 8, 9, 11];
    lp.a_matrix_.index_ = vec![0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1];
    lp.a_matrix_.value_ = vec![7.0, -9.0, -1.0, -3.0, -1.0, -3.0, -3.0, 1.0, 1.0, 2.0, -8.0];

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        let model_status: HighsModelStatus = *highs.get_model_status();
        assert!(
            model_status == HighsModelStatus::kUnbounded
                || model_status == HighsModelStatus::kUnboundedOrInfeasible
        );
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3389() {
    // tol and coeff are powers of 2, so all data below is exact. with y = 1, the
    // rows give 1 <= x <= 2 - 1 / coeff = 2 - tol / 2, and x = 2 - tol / 2 is
    // integral within the MIP feasibility tolerance
    let tol: f64 = 1.0 / (1 << 20) as f64;
    let coeff: f64 = 2.0 / tol;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![-0.5 * coeff, -kHighsInf, 1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.5 * coeff - 1.0, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        -coeff,
        -coeff,
        1.5 * coeff - 1.0,
        1.5 * coeff - 1.0,
        1.0,
        1.0,
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.set_option_value("mip_feasibility_tolerance", tol) == HighsStatus::kOk);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let objective: f64 = highs.get_info().objective_function_value;
        assert!((objective - 1.0).abs() < 1e-8 || (objective - (2.0 - 0.5 * tol)).abs() < 1e-8);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3389_binding_row() {
    // tol and coeff are powers of 2, so all data below is exact. with y = 1,
    // row 0 gives x <= 2 - tol / 2 and row 1 gives x <= 2 - tol / 8. the
    // smallest worst-case bound on x comes from row 0 (coefficient 1), but row 1
    // (coefficient coeff) is the binding row: each row's bound has to be rounded
    // with its own tolerance. x = 2 - tol / 2 is integral within the MIP
    // feasibility tolerance
    let tol: f64 = 1.0 / (1 << 20) as f64;
    let coeff: f64 = 2.0 / tol;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 4;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.row_lower_ = vec![
        -(1.0 - 0.5 * tol),
        -coeff * (1.0 - 0.125 * tol),
        1.0,
        -kHighsInf,
    ];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-1.0, -coeff, 1.0, coeff, 1.0, 1.0];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.set_option_value("mip_feasibility_tolerance", tol) == HighsStatus::kOk);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    for presolve in [kHighsOffString, kHighsOnString] {
        highs.clear_solver();
        assert!(highs.set_option_value(kPresolveString, presolve) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        let objective: f64 = highs.get_info().objective_function_value;
        assert!((objective - 1.0).abs() < 1e-8 || (objective - (2.0 - 0.5 * tol)).abs() < 1e-8);
    }
    Highs::reset_thread_scheduler(true);
}

// unstable: with 64-bit HighsInt, the efficacy check in
// cmirCutGenerationHeuristic fails in debug builds, since flipping the
// complementation of integer variables with large bounds does not restore their
// solution values exactly
// #[test]
// fn large_int_bounds() {
//     let filename = crate::instance("large-int-bounds.lp");
//     let mut highs = Highs::new();
//     highs.set_option_value("output_flag", DEV_RUN);
//     highs.set_option_value("mip_rel_gap", 0);
//     highs.set_option_value("mip_abs_gap", 0);
//     highs.read_model(&filename);
//     let require_model_status = HighsModelStatus::kOptimal;
//     let optimal_objective: f64 = 9.0;
//     solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
//     Highs::reset_thread_scheduler(true);
// }

#[test]
fn issue_3433() {
    // conflict analysis used to keep the weaker of two relaxed bounds for the
    // same domain change, which led to a wrong optimal objective for some seeds
    let filename = crate::instance("issue-3433.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 19.0;
    for seed in [11 as HighsInt, 15, 124, 127, 267] {
        // solve resets the options
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("random_seed", seed);
        highs.set_option_value("parallel", kHighsOffString);
        highs.set_option_value("mip_rel_gap", 0);
        // the mip solver would otherwise start from the previous solution
        highs.clear_solver();
        solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3451() {
    // reduced version of the model in issue 3451. IPX stops with "no progress"
    // before centring when computing the analytic centre, but the KKT check
    // reports the solution as optimal. Fixing columns at bounds of this
    // uncentred point used to make the feasible model infeasible. The same
    // cause led to a wrong optimal objective in issue 3452
    let filename = crate::instance("issue-3451.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -135.865250363;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3461() {
    // model in issue 3461. A row has a coefficient 1.0000010735453797 among
    // coefficients 1. strengthenInequalities removed residual terms with small
    // reduced cost from the cover search without accounting for their maximum
    // contribution, and derived an invalid coefficient, giving the wrong optimal
    // objective 23138
    let filename = crate::instance("issue-3461.mps");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    highs.set_option_value("mip_abs_gap", 0);
    highs.read_model(&filename);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = 21166.0;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3478() {
    // model tolls.lp in issue 3478. HighsLpAggregator dropped coefficients with
    // |val| <= small_matrix_value without accounting for their contribution
    // |val| * bound to the aggregated row, which led to invalid cuts and the
    // wrong optimal objective -6016.354106
    let filename = crate::instance("issue-3478.lp");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("mip_rel_gap", 0);
    assert!(highs.read_model(&filename) == HighsStatus::kOk);
    let require_model_status = HighsModelStatus::kOptimal;
    let optimal_objective: f64 = -6254.734457;
    solve(&mut highs, kHighsOnString, require_model_status, optimal_objective, -1.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn conflict_pool_sync_empty_conflict() {
    // an empty conflict, which can be derived when a proof is violated by the
    // global bounds alone, is stored at the end of the conflict entries and
    // used to be accessed out of range when synchronising the conflict pools of
    // the parallel mip solver
    let mut worker_pool = HighsConflictPool::new(10, 100);
    let mut global_pool = HighsConflictPool::new(10, 100);
    let domchg = HighsDomainChange {
        boundval: 1.0,
        column: 0,
        boundtype: HighsBoundType::kLower,
    };
    worker_pool.add_conflict_from_other_pool(std::slice::from_ref(&domchg));
    // nullptr with length 0
    worker_pool.add_conflict_from_other_pool(&[]);
    assert!(worker_pool.get_num_conflicts() == 2);

    worker_pool.copy_conflicts_to(&mut global_pool);
    worker_pool.clear();
    assert!(worker_pool.get_num_conflicts() == 0);
    assert!(global_pool.get_num_conflicts() == 2);

    let ranges = global_pool.get_conflict_ranges();
    assert!(ranges[0].1 - ranges[0].0 == 1);
    assert!(ranges[1].1 - ranges[1].0 == 0);
}

#[test]
fn issue_3510() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1e6];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -0.003, -0.003, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 0.0, 0.0, INF];
    lp.integrality_ = vec![
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kInteger,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![0.0, -INF, -INF, 0.0, 0.04];
    lp.row_upper_ = vec![INF, 0.003, 0.0003, INF, INF];
    lp.a_matrix_.start_ = vec![0, 4, 8, 9, 11, 15, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 4, 1, 2, 3, 4, 4, 1, 4, 0, 2, 3, 4, 4];
    lp.a_matrix_.value_ = vec![
        0.000303,
        0.00265844244777602,
        0.0003,
        0.035,
        0.00265844244777602,
        0.0003,
        0.0003,
        0.007,
        0.08,
        1.0,
        2.0,
        1.0,
        1.0,
        1.0,
        -0.04,
        1.0,
    ];
    lp.col_names_ = ["c0", "c1", "c2", "c3", "c4", "c5"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    lp.row_names_ = ["r0", "r1", "r2", "r3", "r4"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let start_index: Vec<HighsInt> = vec![0, 1, 2];
    let start_value: Vec<f64> = vec![1.0, 1.0, 0.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Fourier-Motzkin off was necessaary to expose the bug
    assert!(
        h.set_option_value("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin)
            == HighsStatus::kOk
    );
    // First pass uses large coefficient for c5, yielding a large
    // objective in the original space, thus stressing its irrelevance
    // to the reduced problem
    for _k in 0..2 as HighsInt {
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(
            h.set_sparse_solution(3, &start_index, &start_value) == HighsStatus::kOk
        );
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_objective_value() == 0.0);
        lp.col_cost_[5] = 1.0;
    }

    Highs::reset_global_scheduler(true);
}

#[test]
fn issue_3573() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    let epsilon: f64 = 0.5 * h.get_options().mip_feasibility_tolerance;
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![2.0 + epsilon, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![3.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];

    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    lp.col_lower_[0] = 2.0;
    lp.col_upper_[0] = 3.0 - epsilon;
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    lp.col_lower_[0] = 2.0 + 3.0 * epsilon;
    lp.col_upper_[0] = 3.0 - 3.0 * epsilon;
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3618() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3618";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Minimize\n obj: x0 + x1\nSubject To\n c1: x0 + x1 >= \
         2.00000011\nBounds\n 1 <= x0 <= 1.00000007\n 1 <= x1 <= \
         1.00000005\nEnd\n",
    )
    .unwrap();
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

// The C++ lambda `testObjectiveBound` of issue-3726-mip, which captures `h`,
// `text` and `logging` by reference
fn test_objective_bound(
    h: &mut Highs,
    text: &str,
    logging: bool,
    objective_bound: f64,
    require_model_status: HighsModelStatus,
) {
    h.clear_solver();
    // highsFormatToString("%s %11.4g", ...)
    let line = format!("{} {:11.4}", text, objective_bound);
    if logging {
        highs_print_string_as_heading(&line);
    }
    h.set_option_value("objective_bound", objective_bound);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == require_model_status);
}

#[test]
fn issue_3726_mip() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3726-mip";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= \
         5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= \
         2\ny <= 2\nz <= 2\n\
         General\nx y z\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::new();
    let mut text: String;
    let logging: bool = DEV_RUN;

    h.set_option_value("output_flag", logging);
    let default_objective_bound: f64 = h.get_options().objective_bound;
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    // objective_bound is designed for LPs, but (see #3726) solving a
    // MIP with optimal objective 13 when objective_bound = -20 results
    // in it being declared infeasible immediately since
    // HighsMipSolver.cpp:206 mipdata_->getDomain().infeasible() is
    // true!
    //
    // Current fix (in #3787) is just to reset objective_bound to
    // kHighsInf if it's been changed when solving a MIP
    //
    // MIP as a minimization has objective f = -5 x - 4 y - 3 z
    //
    // Its optimal objective value is -13
    //
    // However, when objective_bound = -20, solving the MIP (either
    // minimizing f or maximizing -f) results in it being declared
    // infeasible immediately since HighsMipSolver.cpp:206
    // mipdata_->getDomain().infeasible() is true!
    //
    // This is presumably because
    // mipsolver.options_mip_->objective_bound is being used to set
    // upper_limit and optimality_limit (in HighsMipSolverData::init())
    // - hence it's being interpreted in the context of _primal_ bounds!
    //
    // The following code studies the problem as a minimization of f -
    // because it's easier to think about! - and then the original
    // mazimization of -f (see #3726)
    //
    // Note: objective_bound is designed for LPs where, in the dual
    // simplex solver, it's used to terminate if the dual objective
    // satisfies the bound [When the LP is a minimization, dual simplex
    // maximizes the dual objective, so termination occurs when this
    // exceeds the value of objective_bound - which is why the default
    // value of objective_bound is kHighsInf.] The MIP solver uses this
    // to avoid solving LPs to optimality if they won't yield a better
    // primal solution than the incumbent.
    for k in 0..2 as HighsInt {
        h.clear_solver();
        text = if k == 0 {
            "Solving min MIP with default objective bound of ".to_string()
        } else {
            "Solving max MIP with default objective bound of ".to_string()
        };
        test_objective_bound(
            &mut h,
            &text,
            logging,
            default_objective_bound,
            HighsModelStatus::kOptimal,
        );
        let optimal_objective_value: f64 = h.get_objective_value();
        let objective_bound: f64 = -20.0;
        let require_model_status = HighsModelStatus::kOptimal;
        text = if k == 0 {
            "Solving min MIP with objective bound of ".to_string()
        } else {
            "Solving max MIP with objective bound of ".to_string()
        };
        test_objective_bound(&mut h, &text, logging, objective_bound, require_model_status);

        if k == 1 {
            break;
        }

        // Now negate the objecive and change the sense to maximization
        let mut cost: Vec<f64> = h.get_lp().col_cost_.clone();
        let num_col: HighsInt = h.get_lp().num_col_;
        for i_col in 0..num_col {
            cost[i_col as usize] *= -1.0;
        }
        assert!(h.change_cols_cost_by_range(0, num_col - 1, &cost) == HighsStatus::kOk);
        assert!(h.change_objective_sense(ObjSense::kMaximize) == HighsStatus::kOk);
    }

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3742() {
    // Catch::getResultCapture().getCurrentTestName()
    let test_name = "issue-3742";
    let model_file = format!("{test_name}.lp");
    std::fs::write(
        &model_file,
        "Maximize\n obj: + 77 x1 + 59 x2 + 49 x3 + 30 x4 + 39 x5 + 76 x6 + \
         24 x7\nSubject To\n c1: + 76 x1 + 72 x2 + 22 x3 + 29 x4 + 23 x5 + \
         75 x6 + 18 x7 <= 157\n c2: + 67 x1 + 27 x2 + 87 x3 + 42 x4 + 86 x5 \
         + 39 x6 + 21 x7 <= 184\nBinary\n x1 x2 x3 x4 x5 x6 x7\nEnd\n",
    )
    .unwrap();

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value(kPresolveString, kHighsOffString);
    h.set_option_value("mip_max_nodes", 1);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    // Code coverate for writing objective bound and MIP rel gap
    // whenever a primal solution is available
    // (C++ default argument: style = kSolutionStyleRaw)
    h.write_solution("", kSolutionStyleRaw);
    h.write_solution("", 1);

    let _ = std::fs::remove_file(&model_file);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3768() {
    let model = "3768";
    let model_file = crate::instance(&format!("{model}.mps"));
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn clique_fixed_to_one() {
    // presolve added an equality clique that held a column and its complement
    // (after resolving a substitution) as a wrong equality clique on the other
    // entries, and declared this model infeasible. its optimum, proven by exact
    // SCIP, is 9581/96
    let model_file = crate::instance("clique-fixed-to-one.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 9581.0 / 96.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn strengthen_coefs_fractional_bound() {
    // The integer column s48270 in [1, 2] has an implied lower bound of
    // 1.00000075, within the feasibility tolerance of its column bound.
    // Presolve strengthened the coefficients of t12882 >= -80 with that bound,
    // which is valid only at integral bounds, cut off the optimum, where
    // s48270 = 2, and declared this model infeasible. It is what the restart
    // of HiGHS was left with on a model of mip-torture
    // (wrong-false-optimal-96ad1462); its optimum without presolve is 239.25.
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert_eq!(h.read_model(&crate::instance("strengthen-coefs-fractional-bound.mps")), HighsStatus::kOk);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.get_info().mip_solved_again, 0);
    assert!((h.get_info().objective_function_value - 239.25).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_bound_cut_infinite_bound() {
    // Probing finds that a free integer column, which propagation at the root
    // has narrowed to [0, 1], implies an upper bound on a continuous column that
    // has no upper bound. The implied bound cut built from this takes the
    // infinite bound as its big-M and has an infinite coefficient; it used to
    // make the root LP infeasible, so that HiGHS declared this feasible model
    // infeasible, or optimal at 817.5. It is a reduced version of a model of
    // mip-torture (wrong-false-infeasible-db242d40)
    let mut h = Highs::new();
    assert_eq!(h.read_model(&crate::instance("implied-bound-cut-infinite-bound.mps")), HighsStatus::kOk);
    for seed in [0, 1, 3, 4, 7, 8] {
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        h.set_option_value("mip_rel_gap", 0);
        h.set_option_value("mip_abs_gap", 0);
        h.set_option_value("threads", 1);
        h.set_option_value("random_seed", seed);
        h.clear_solver();
        assert_eq!(h.run(), HighsStatus::kOk, "seed {seed}");
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal, "seed {seed}");
        assert!((h.get_info().objective_function_value - 6305. / 6.).abs() < 1e-6, "seed {seed}");
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn pseudocost_flush_conflict_weight() {
    // the conflict scores of a worker decay with each conflict it analyses, and
    // flushing the worker has to decay the global scores alike: with one worker
    // both must then agree
    let mut global = HighsPseudocost::with_num_col(2, 8);
    global.increase_conflict_weight();
    global.increase_conflict_score_up(0);
    global.remove_changed();
    let mut worker = HighsPseudocost::with_num_col(2, 8);

    // 400 conflicts take the weight past the value at which it is rescaled
    for num_conflicts in [1, 50, 400] {
        global.sync_pseudo_cost(&mut worker);
        for _ in 0..num_conflicts {
            worker.increase_conflict_weight();
            worker.increase_conflict_score_down(1);
        }
        let score_up = worker.get_conflict_score_up(0);
        let score_down = worker.get_conflict_score_down(1);
        global.flush_pseudo_cost(&mut worker);
        assert!((global.get_conflict_score_up(0) - score_up).abs() <= 1e-9 * score_up);
        assert!((global.get_conflict_score_down(1) - score_down).abs() <= 1e-9 * score_down);
    }
}

#[test]
fn dynamic_row_matrix_columns() {
    // Rows are added, unlinked from the columns and removed at random. Each
    // column has to give the entries of its linked rows, the latest row first
    const NUM_COL: HighsInt = 6;
    struct Row {
        index: HighsInt,
        values: Vec<f64>,
        linked: bool,
    }
    let mut rows: Vec<Row> = Vec::new(); // in the order in which they were added
    let mut matrix = HighsDynamicRowMatrix::new(NUM_COL);
    let mut random = HighsRandom::new(1);
    for step in 0..2000 {
        // many rows at first, then few
        let add = random.integer_sup(1000) < if step < 1000 { 700 } else { 450 };
        if add || rows.is_empty() {
            let mut row = Row { index: 0, values: vec![0.; NUM_COL as usize], linked: random.integer_sup(8) != 0 };
            let mut index = Vec::new();
            let mut value = Vec::new();
            for col in 0..NUM_COL {
                if random.integer_sup(3) == 0 {
                    continue;
                }
                let val = if random.integer_sup(2) != 0 { step + 1 } else { -step - 1 } as f64;
                row.values[col as usize] = val;
                index.push(col);
                value.push(val);
            }
            row.index = matrix.add_row(&index, &value, index.len() as HighsInt, row.linked);
            rows.push(row);
        } else {
            let k = random.integer_sup(rows.len() as HighsInt) as usize;
            if random.integer_sup(2) != 0 {
                matrix.unlink_columns(rows[k].index);
                rows[k].linked = false;
            } else {
                matrix.remove_row(rows[k].index);
                rows.remove(k);
            }
        }
        for col in 0..NUM_COL {
            let entries = |positive: bool| -> Vec<(HighsInt, f64)> {
                rows.iter().rev()
                    .map(|row| (row.index, row.values[col as usize], row.linked))
                    .filter(|&(_, val, linked)| linked && val != 0. && (val > 0.) == positive)
                    .map(|(index, val, _)| (index, val))
                    .collect()
            };
            let mut visited = Vec::new();
            matrix.for_each_column_entry::<true, _>(col, |row, val| {
                visited.push((row, val));
                true
            });
            assert_eq!(visited, entries(true));
            visited.clear();
            matrix.for_each_column_entry::<false, _>(col, |row, val| {
                visited.push((row, val));
                true
            });
            assert_eq!(visited, entries(false));
        }
    }
}

/// `value == Approx(target)` of Catch2
fn approx(value: f64, target: f64) -> bool {
    (value - target).abs() <= f32::EPSILON as f64 * 100. * target.abs()
}

/// Solves the MIP and checks its optimum. A second solve without presolve would
/// hide an error of presolve, so none is allowed unless solved_again is true. If
/// the best solution needs the room for the rounding errors of large terms, then
/// HiGHS may lack a proof. With may_lack_proof it can end as unknown, but only
/// with the value of the optimum, and with a bound that allows it
fn check_optimum(lp: &HighsLp, presolve: &str, optimum: f64, solved_again: bool, tolerance: f64, may_lack_proof: bool) {
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    let status = h.run();
    let objective = h.get_info().objective_function_value;
    assert!((objective - optimum).abs() < tolerance, "{objective} is not {optimum}, presolve {presolve}");
    if may_lack_proof && *h.get_model_status() == HighsModelStatus::kUnknown {
        assert!(status == HighsStatus::kWarning);
        assert!(h.get_info().mip_dual_bound < optimum + tolerance);
    } else {
        assert!(status == HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(h.get_info().mip_solved_again == 1, solved_again);
    }
    Highs::reset_thread_scheduler(true);
}

/// The same with presolve on and off
fn check_optimum_of_presolve(lp: &HighsLp, optimum: f64, solved_again: bool, tolerance: f64, may_lack_proof: bool) {
    check_optimum(lp, kHighsOnString, optimum, solved_again, tolerance, may_lack_proof);
    check_optimum(lp, kHighsOffString, optimum, false, tolerance, may_lack_proof);
}

/// A solution can violate rows within the feasibility tolerance, and then be
/// better than the optimum. relaxed is the best value that such a one can have
fn check_optimum_within_tolerance(lp: &HighsLp, optimum: f64, relaxed: f64) {
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(h.get_info().mip_solved_again, 0);
        assert!(h.get_info().objective_function_value > relaxed - 1e-4);
        assert!(h.get_info().objective_function_value < optimum + 1e-4);
        Highs::reset_thread_scheduler(true);
    }
}

/// Probing and enumeration derive from the rows 13.0000006 x + 13 y = 13.0000006
/// and 26.0000012 x + 26 y = 26.0000012 that x = 1. Without them, the MIP solver
/// also finds x = 0 and y = 1, which misses the first row by 6e-7 only, and the
/// second one, which presolve removes, by more than the tolerance
fn keep_violating_solution(h: &mut Highs) {
    let off = (1 << kPresolveRuleProbing) + (1 << kPresolveRuleEnumeration);
    assert!(h.set_option_value("presolve_rule_off", off) == HighsStatus::kOk);
}

/// min -2 y,  x_1 = y,  x_k = step x_(k-1)  for k = 2, ..., num_x - 1  and
/// x_num_x = last x_(num_x-1)  with y binary
fn chain_of_equations(num_x: HighsInt, step: f64, last: f64) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = num_x + 1;
    lp.num_row_ = num_x;
    let num_col = lp.num_col_ as usize;
    lp.col_cost_ = vec![0.; num_col];
    lp.col_cost_[0] = -2.;
    lp.col_lower_ = vec![-kHighsInf; num_col];
    lp.col_upper_ = vec![kHighsInf; num_col];
    lp.col_lower_[0] = 0.;
    lp.col_upper_[0] = 1.;
    lp.integrality_ = vec![HighsVarType::kContinuous; num_col];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.; num_x as usize];
    lp.row_upper_ = vec![0.; num_x as usize];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0];
    for k in 0..num_x {
        let coefficient = if k == 0 { 1. } else if k + 1 == num_x { last } else { step };
        lp.a_matrix_.index_.extend([k, k + 1]);
        lp.a_matrix_.value_.extend([-coefficient, 1.]);
        lp.a_matrix_.start_.push(2 * (k + 1));
    }
    lp
}

/// Appends binary columns that are only in equations of their own
fn add_binary_equations(lp: &mut HighsLp, costs: &[f64], rows: &[Vec<f64>], sides: &[f64]) {
    for row in rows {
        for (i, &value) in row.iter().enumerate() {
            lp.a_matrix_.index_.push(lp.num_col_ + i as HighsInt);
            lp.a_matrix_.value_.push(value);
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.row_lower_.extend_from_slice(sides);
    lp.row_upper_.extend_from_slice(sides);
    lp.num_row_ += rows.len() as HighsInt;
    for &cost in costs {
        lp.col_cost_.push(cost);
        lp.col_lower_.push(0.);
        lp.col_upper_.push(1.);
        lp.integrality_.push(HighsVarType::kInteger);
    }
    lp.num_col_ += costs.len() as HighsInt;
}

#[test]
fn analytic_centre_error() {
    let mut check_optimum = |lp: &HighsLp, optimum: f64, tolerance: f64| {
        for seed in 0..20 {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("random_seed", seed);
            h.set_option_value("mip_rel_gap", 0);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - optimum).abs() < tolerance);
        }
    };

    // The only optimum has x5 at -4.4999999125, between its bounds of -4.5 and
    // -4.4999999. The interior point solver puts x5 3.7e-7 below the lower bound.
    // That counted as sitting at the bound, so x5 was fixed there, a cut then
    // rounded off the optimum, and the model ended one unit higher for six of
    // these seeds. The second model is the first with x4 and the sides moved by
    // a whole number. HiGHS 1.16.1 gets that one wrong too
    struct Shifted {
        lower4: f64,
        side0: f64,
        side1: f64,
        side2: f64,
    }
    for shifted in [Shifted { lower4: -730942.0, side0: 6619144.2697778374, side1: 26224186226.0467509654, side2: -44715377.101 }, Shifted { lower4: -7309411.0, side0: 66088504.0297778375, side1: 26251157948.9467509654, side2: -447153218.176 }] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 7;
        lp.num_row_ = 3;
        lp.col_cost_ = vec![-1.0, 0.0, -1.0, 2.0, 0.0, -1.0, -23.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, shifted.lower4, -4.5, 348.0];
        lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, shifted.lower4 + 1.0, -4.4999999, 349.0];
        lp.integrality_ = vec![HighsVarType::kInteger; 5];
        lp.integrality_.resize(7, HighsVarType::kContinuous);
        lp.row_lower_ = vec![shifted.side0, -kHighsInf, shifted.side2];
        lp.row_upper_ = vec![shifted.side0, shifted.side1, kHighsInf];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 5, 7, 11];
        lp.a_matrix_.index_ = vec![1, 2, 3, 4, 5, 4, 6, 0, 1, 2, 4];
        lp.a_matrix_.value_ = vec![8.13, -0.34, 4.34, -9.04, -2539.0, -4.1, 75294000.0, -70.0, -58.8, 70.0, 61.175];
        check_optimum(&lp, -8005.26645508757, 1e-3);
    }

    // min x18 - 35421.466697 with x18 and x19 as slacks of the rows 3 and 4. The
    // sides of up to 9.2e6 allow the interior point solver a large error, and it
    // measures its gap against the constant in the objective. So it puts x0 at
    // -0.03. That counted as sitting at 0, x0 was fixed there, and the model
    // ended as infeasible for most seeds, although x0 = 1 has solutions. HiGHS
    // 1.16.1 has the same error
    let mut lp = HighsLp::default();
    lp.num_col_ = 20;
    lp.num_row_ = 8;
    lp.offset_ = -35421.466697;
    lp.col_cost_ = vec![0.0; 20];
    lp.col_cost_[18] = 1.0;
    lp.col_lower_ = vec![0.0; 20];
    lp.col_upper_ = vec![
        1.0, 1.0, 5.0, 5.0, 5.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, kHighsInf,
        kHighsInf,
    ];
    lp.integrality_ = vec![HighsVarType::kInteger; 20];
    for col in [8, 18, 19] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-kHighsInf, 564.0, -919992.0, 677.94, 439630.5, 42972.6, -kHighsInf, -9199800.0013];
    lp.row_upper_ = vec![-459996.53, 564.0, kHighsInf, 677.94, 439630.5, 42972.6, -919993.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 12, 15, 25, 35, 45, 48, 52];
    lp.a_matrix_.index_ = vec![
        0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 2, 8, 2, 3, 4, 6, 7, 8, 11, 14, 16, 18, 2, 3, 4, 6, 7,
        10, 11, 13, 14, 19, 2, 4, 5, 6, 7, 10, 11, 13, 14, 16, 0, 2, 8, 0, 1, 2, 8,
    ];
    lp.a_matrix_.value_ = vec![
        1.0, 2.0, -1e6, 18.0, 56.0, 80.0, 12.0, 108.0, 180.0, 108.0, 186.0, 94.0, 2.0, 2.0, -2e6, 64.0, 85.0,
        61.0, 65.0, 21.0, -1.0, 93.0, 84.0, 12.0, 10.0, 41334.0, 38730.0, 54567.0, 13845.0, 8876.8, 89787.0,
        7635.0, 2046.7, 39393.0, -10.0, 648.2, 9954.0, 8143.0, 2139.0, 1778.0, 7368.0, 1408.0, 2056.0, 5640.0,
        7849.0, 1.0, 2.0, -2e6, 20.0, 120.0, 19.9999, -2e7,
    ];
    check_optimum(&lp, -35417.026697, 1e-3);

    // min 9 a + 7 b - 8.7 c + 5 e,  6.2e6 a + 9.575e6 c + 9.046e6 d - e = 0
    // The second row is -4 times the first, and the third is the first, apart
    // from terms of 8e-6 and 24e-6. The first and the third row give b >= 1. The
    // interior point solver doesn't see terms that small next to those of 4e7, so
    // it puts b at 0. b was fixed there, and the model ended as infeasible
    lp.clear();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![9.0, 7.0, -8.7, 0.0, 5.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 49600000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![0.0, -8e-6, 8e-6];
    lp.row_upper_ = vec![0.0, -8e-6, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 9, 14];
    lp.a_matrix_.index_ = vec![0, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        6.2e6, 9.575e6, 9.046e6, -1.0, -24800000.000008, 8e-6, -38300000.000008, -36184000.000024, 4.0, 6.2e6,
        8e-6, 9.575e6, 9.046e6, -1.0,
    ];
    check_optimum(&lp, 78875007.3, 1e-3);

    // min -x0 - 5 x1. The second row is 7 times the first, apart from the terms
    // 5e-5 x1 and -9e-9 x2, so x1 = -3 + 1.8e-4 x2. With x0 = 1, x2 can be 0.3.
    // The other rows only keep presolve from solving the model. Presolve scales
    // x1 to a range of 9.5e-7. IPX moved it onto its lower bound, as it does with
    // any variable within 1e-9 of a bound. x1 was fixed at -3, and the model
    // ended at 14 for half of the seeds
    lp.clear();
    lp.num_col_ = 14;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0; 14];
    lp.col_cost_[0] = -1.0;
    lp.col_cost_[1] = -5.0;
    lp.col_lower_ = vec![0.0; 14];
    lp.col_lower_[1] = -3.0;
    lp.col_upper_ = vec![1.0; 14];
    lp.integrality_ = vec![HighsVarType::kInteger; 14];
    for col in [1, 2, 3] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![0.0, -0.00015, 203.0, 283.0, 219.0];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 17, 27, 37];
    lp.a_matrix_.index_ = vec![
        0, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13,
    ];
    lp.a_matrix_.value_ = vec![
        -9.0, 30.0, 8.5, -63.0, 5e-5, 209.999999991, 59.5, 12.0, 74.0, 40.0, 73.0, 38.0, 98.0, 37.0, 42.0,
        88.0, 59.0, 77.0, 91.0, 24.0, 27.0, 36.0, 91.0, 33.0, 46.0, 85.0, 56.0, 74.0, 3.0, 27.0, 46.0, 19.0,
        56.0, 50.0, 73.0, 15.0, 83.0,
    ];
    check_optimum(&lp, 13.99973, 1e-5);
}

#[test]
fn mip_time_limit_in_randomized_rounding() {
    // Randomized rounding fixes one integer column after another, and propagates
    // after each. The first row holds all binaries, and two columns without an
    // upper bound, so for each binary that is fixed the whole row is read again.
    // This used to go on until the last binary, long after the time limit
    let num_binary: HighsInt = 30000;
    let num_cover: HighsInt = 100;
    let mut random = HighsRandom::new(1);
    let mut lp = HighsLp::default();
    lp.num_col_ = num_binary + 2;
    lp.num_row_ = 1 + num_cover;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0];
    let mut add_column = |cost: f64, upper: f64, type_: HighsVarType, value: f64, lp: &mut HighsLp, random: &mut HighsRandom| {
        lp.col_cost_.push(cost);
        lp.col_lower_.push(0.0);
        lp.col_upper_.push(upper);
        lp.integrality_.push(type_);
        lp.a_matrix_.index_.push(0);
        lp.a_matrix_.value_.push(value);
        if type_ == HighsVarType::kInteger {
            lp.a_matrix_.index_.push(1 + random.integer_sup(num_cover));
            lp.a_matrix_.value_.push((1 + random.integer_sup(9)) as f64);
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as i32);
    };
    for i_col in 0..num_binary {
        let cost = (1 + random.integer_sup(99)) as f64;
        add_column(cost, 1.0, HighsVarType::kInteger, (1 + random.integer_sup(99)) as f64, &mut lp, &mut random);
    }
    add_column(0.001, kHighsInf, HighsVarType::kContinuous, 1.0, &mut lp, &mut random);
    add_column(0.001, kHighsInf, HighsVarType::kContinuous, -1.0, &mut lp, &mut random);
    lp.row_lower_ = vec![50.0; lp.num_row_ as usize];
    lp.row_upper_ = vec![kHighsInf; lp.num_row_ as usize];
    lp.row_lower_[0] = 0.0;
    lp.row_upper_[0] = 0.0;
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("time_limit", 1.0);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    highs.run();
    // This leaves 4 s for a slow machine
    assert!(highs.get_run_time() < 5.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn feasibility_jump_crossed_bounds() {
    // Presolve leaves a column with bounds that cross by a rounding error of
    // 1e-13. Feasibility Jump used to call the MIP infeasible because of that.
    // The optimum in exact arithmetic is near (1, 0, 4, 640, 1, 0, 65536, 0).
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e-4, 0.08];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf, 640.0, kHighsInf, kHighsInf, 65536.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, 1310800.0, 131720.99999996647, -kHighsInf, 1469190.0, 918784.0000000447];
    lp.row_upper_ = vec![
        -14336.874991414836, kHighsInf, 131720.99999996647, -4963735.998718172, kHighsInf, 918784.0000000447,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 8, 14, 21, 28, 32];
    lp.a_matrix_.index_ = vec![
        0, 1, 4, 6, 7, 0, 2, 6, 0, 2, 3, 4, 5, 6, 0, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 6, 7, 1, 3, 5, 6,
    ];
    lp.a_matrix_.value_ = vec![
        -0.875, 512.0, -8192.0, -0.09375, 0.094, 10.0, 20.0, 20.0, 9.0, -64.0, 2.0, -384.0, -3.0, 2.0, -24.0,
        -57344.0, -24.0, -384.0, 8.0, -72.0, 60000.0, 18432.0, -30000.0, 262144.0, 14.0, 8.0, 6.0, -100000.0,
        4.0, 2.0, -2.0, 14.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + 6.553599998291).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn propagation_snap_to_opposite_bound() {
    // Propagation gives x2 and x3 lower bounds that are 7e-10 and 2e-11 below
    // their upper bounds. They used to be moved to the upper bounds. The large
    // coefficients of row 3 then leave it violated by at least 1.3e-6, so that
    // the MIP was called infeasible. The optimum is computed in exact arithmetic
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0, 0.0, -0.06, -2.0, 0.0, 4e-6, 0.0];
    lp.col_lower_ = vec![0.0, -2.0, -0.09, -5.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 0.0, kHighsInf, kHighsInf, kHighsInf, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[6] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, -17625.0, 8000.0, 600366.0, 0.18749999987499999, -kHighsInf];
    lp.row_upper_ = vec![-1.2499999925, kHighsInf, kHighsInf, 600366.0, kHighsInf, -7.99998];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 10, 11, 13];
    lp.a_matrix_.index_ = vec![1, 5, 2, 4, 3, 0, 1, 2, 3, 4, 4, 0, 5];
    lp.a_matrix_.value_ = vec![
        -8.0, -1.25, -25000.0, -12500.0, -3200.0, 4.0, 2000.0, -8000.0, -240000.0, 4.0, 0.125, 30.0, -8.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 5.00270399998002).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn integral_cut_unbounded_column() {
    // Row 1 gives the cut x0 + x2 >= 9, which closes the gap at the root. It used
    // to be rejected since x2 has no lower bound, although its coefficient is
    // exactly integral. Without the cut, each step of 9, -9 and 4 in the integer
    // columns gives another LP solution of the same value, so that branching never
    // raises the dual bound of -45.1875
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![5.0, -3.0, 1.0, -9.0, -9.0];
    lp.col_lower_ = vec![3.0, 5.8194444444, -kHighsInf, 1.0, 3.0];
    lp.col_upper_ = vec![kHighsInf, 6.0, 6.0, 2.5, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![-kHighsInf, 23.375];
    lp.row_upper_ = vec![4.484375, 24.375];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 3, 4, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-0.5, 1.125, 1.125, 2.0, 1.0, 2.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Presolve solves the model
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    h.set_option_value("mip_max_nodes", 1000);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + 44.875).abs() < 1e-5);
    assert!((h.get_info().mip_dual_bound + 44.875).abs() < 1e-5);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn path_mixing_cut_small_coefficient() {
    // Columns 3 to 6 are produced in units of 1.3e-9, so they range beyond
    // 1e10. A path mixing cut used to lose their coefficients of 1e-9 or less
    // without a change of its right-hand side. It then cut off the optimum of 75,
    // which is computed in exact arithmetic, and the MIP was solved to 86.75.
    let mut lp = HighsLp::default();
    lp.num_col_ = 13;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![34.0, 44.0, 58.0, 0.0, 2.6e-09, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0; 13];
    lp.col_upper_ = vec![
        6.0, 6.0, 6.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf, 32.0, 32.0, kHighsInf, kHighsInf,
        kHighsInf, kHighsInf,
    ];
    lp.integrality_ = vec![HighsVarType::kContinuous; 13];
    for i in 0..3 {
        lp.integrality_[i as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![0.0, -kHighsInf, 1.5, -kHighsInf, 4.25, 0.0, 6.5, -kHighsInf, 6.5];
    lp.row_upper_ = vec![0.0, 0.0, 1.5, 0.0, 4.25, 0.0, 6.5, 0.0, 6.5];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 5, 7, 9, 10, 12, 14, 16, 18, 20, 22];
    lp.a_matrix_.index_ = vec![1, 3, 7, 0, 1, 2, 3, 6, 7, 8, 0, 2, 2, 4, 2, 0, 5, 4, 6, 5, 8, 6];
    lp.a_matrix_.value_ = vec![
        -7692307692.31, -15384615384.6, -11538461538.5, 1.3e-09, 1.0, 1.3e-09, 1.0, 1.3e-09, 1.0, 1.3e-09,
        -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 75.0).abs() < 1e-4);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_scaling_keeps_small_coefficients() {
    // min z + 1500 s
    // 1e-6 y + 1000 s - t = 5.5,  y <= 2e7 z,  z binary, s <= 0.02, t <= 10
    // The optimum is 1, with z = 1 and y = 5.5e6. Scaling the first row by its
    // largest coefficient used to push that of y below small_matrix_value. The
    // term was lost, and the MIP was solved to 8.25 without y.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 1500.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, 0.02, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![5.5, -kHighsInf];
    lp.row_upper_ = vec![5.5, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 4, 5];
    lp.a_matrix_.index_ = vec![1, 0, 1, 0, 0];
    lp.a_matrix_.value_ = vec![-2e7, 1e-6, 1.0, 1000.0, -1.0];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 0);
        assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn domination_small_coefficient_difference() {
    // min z1 + 0.375 s0
    // 2e-9 y0 - s0 = 2.3,  2e-9 y1 + s0 - s1 = 5.3,  y0 <= 3.5e9 z0,
    // y1 <= 3.5e9 z1,  z0 and z1 binary
    // s0 is at most 4.7, so the second row needs y1 and z1 = 1. The optimum is 1,
    // with z0 = 1, y0 = 1.15e9 and y1 = 2.65e9. Presolve used to take columns as
    // dominated when their coefficients differ by up to 1e-9. It then fixed a
    // column at the wrong bound, and the MIP was solved to 2.7625.
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0, 0.375, 0.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, kHighsInf, 13.3333333333, 13.3333333333];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![2.3, -kHighsInf, 5.3, -kHighsInf];
    lp.row_upper_ = vec![2.3, 0.0, 5.3, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 4, 6, 8, 9];
    lp.a_matrix_.index_ = vec![1, 3, 0, 1, 2, 3, 0, 2, 2];
    lp.a_matrix_.value_ = vec![-3.5e9, -3.5e9, 2e-9, 1.0, 2e-9, 1.0, -1.0, 1.0, -1.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn root_repair_within_gap() {
    // The optimum is -4558.3956. It takes x10 = x16 = 5e8: only there does the
    // coefficient of 1.9999999996 count. The solution of the root LP misses a row
    // of the model, and the repaired one is 0.33 worse. That is within the
    // relative gap, so it is optimal, but the dual bound is that of the LP. It
    // used to be the value of the repaired solution.
    // x0, x1, x2, x4, x5, x6, x10, x11, x12, x16, x17
    let mut lp = HighsLp::default();
    lp.num_col_ = 11;
    lp.num_row_ = 8;
    lp.col_cost_ = vec![0.0, 0.0, 7.0, 25.0, 0.0, 5.0, 29.0, 29.0, -7.0, -29.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -179.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 1.0, kHighsInf, 436.0, 1.0, 1.0, kHighsInf, 1.0, kHighsInf, 5e8, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 11];
    for col in [1, 4, 5, 7] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![-kHighsInf, -535.0, 0.0, -kHighsInf, 12.0, -159.0, -kHighsInf, -2315.0];
    lp.row_upper_ = vec![1507.0, kHighsInf, kHighsInf, 0.0, 12.0, kHighsInf, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8, 13, 19, 23, 26, 29];
    lp.a_matrix_.index_ = vec![
        8, 10, 3, 6, 9, 2, 4, 8, 0, 1, 2, 5, 8, 1, 2, 4, 6, 9, 10, 3, 6, 9, 10, 6, 8, 9, 0, 3, 7,
    ];
    lp.a_matrix_.value_ = vec![
        -113.0, 343.0, 3.0, 2.0, -2.0, 22.0, 3.0, -6.0, 2.0, 1.0, -2.0, -0.1, 0.03, 0.5, 2.0, -0.1, -1.0, 1.0,
        0.2, 1.0, 2.0, -1.9999999996, 2.0, -22.0, -18.0, 22.0, 0.1, 13.0, 17.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_dual_bound < -4558.35);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn cut_scaled_with_large_side() {
    // min x0 - 5 x1 + 5 x2 + 600000000000508
    // -2 x0 + 7 x1 - x2 <= 900000000000769,  -5 x0 + x1 >= 600000000000523,
    // 3 x0 - x1 - 2 x2 <= -400000000000347
    // x0 in [-100000000000088, -100000000000087],
    // x1 in [100000000000083, 100000000000086], x2 binary, all integer
    // The optimum is 0, at x0 = -100000000000088, x1 = 100000000000084 and
    // x2 = 0. The cut 1353 x0 - 64 x2 <= -135300000000118847 is exact. It is
    // divided by 64, and its coefficients are tightened. Both used to round the
    // side down: 17.765625 x0 - x2 <= -1776562500001563.5 left x2 >= 1 and an
    // optimum of 5.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.offset_ = 600000000000508.0;
    lp.col_cost_ = vec![1.0, -5.0, 5.0];
    lp.col_lower_ = vec![-100000000000088.0, 100000000000083.0, 0.0];
    lp.col_upper_ = vec![-100000000000087.0, 100000000000086.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![-kHighsInf, 600000000000523.0, -kHighsInf];
    lp.row_upper_ = vec![900000000000769.0, kHighsInf, -400000000000347.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![-2.0, -5.0, 3.0, 7.0, 1.0, -1.0, -1.0, -2.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("mip_rel_gap", 0);
    h.set_option_value("mip_abs_gap", 0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value).abs() < 1e-2);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn rounded_coefficient_over_large_range() {
    // min -6 x1 + 18 x2 + 5 x3
    // x2 <= x1,  0.009000875 x1 + 9e-15 x3 <= 0.009000875,  4 x2 + 6e-12 x3 >= 4
    // x1, x2 binary, x3 integer, 0 <= x3 <= 1e12
    // The optimum is 12, at x1 = x2 = 1 and x3 = 0. Presolve used to round 9e-15
    // to zero and the side of the second row as if nothing was lost, although the
    // term is 0.009 at x3 = 1e12. That left x1 <= 0 and an optimum of 3.3e12.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-6.0, 18.0, 5.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 1.0, 1e12];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 4.0];
    lp.row_upper_ = vec![0.0, 0.009000875, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 2, 1, 2];
    lp.a_matrix_.value_ = vec![-1.0, 0.009000875, 1.0, 4.0, 9e-15, 6e-12];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 12.0).abs() < 1e-2);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn equation_left_with_one_column() {
    // min -3 x1
    // -1.999999999999996 x2 + 2 x1 >= -7972.999999999984136,  4 x0 >= 4
    // 7 x3 - 9.9999999999 x2 + 10 x1 = -39659.9999996034
    // -6.9999999999993 x2 + 7 x1 = -27761.9999999972238
    // x0 binary, x3 integer, x1 <= 1e6, 0 <= x2 <= 1e4, 0 <= x3 <= 3e9
    // The point x0 = 1, x1 = x3 = 0, x2 = 3966 is exact, so no bound is above 0.
    // Presolve leaves 9.9e-11 x2 = 3.92634e-7 and used to take the value of x2
    // from it, off by 0.012. That gave an optimum of 0.036. Within the tolerance
    // of the equation, x2 can go to 1e4, which is worth -18102.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, -3.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1e6, 1e4, 3e9];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-7972.999999999984136, 4.0, -39659.99999960340, -27761.9999999972238];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, -39659.99999960340, -27761.9999999972238];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 4, 7, 8];
    lp.a_matrix_.index_ = vec![1, 0, 2, 3, 0, 2, 3, 2];
    lp.a_matrix_.value_ = vec![4.0, 2.0, 10.0, 7.0, -1.999999999999996, -9.99999999990, -6.9999999999993, 7.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_dual_bound < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn domination_difference_over_large_range() {
    // 2 x1 - 2 x2 = -10002,  -4 x1 + 3.999999999997 x2 >= 20004,  x1 free,
    // 0 <= x2 <= 7e8, and an integer column that is fixed
    // The first row gives x1 = x2 - 5001, and that leaves -3e-12 x2 >= 0 of the
    // second. So x2 = 0 is feasible, and x2 = 7e8 misses the row by 2.1e-3.
    // Presolve used to take the difference of 3e-12 as a rounding error. It then
    // fixed x2 at 7e8 as dominated, and the MIP was infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0; 3];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![0.0, kHighsInf, 7e8];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-10002.0, 20004.0];
    lp.row_upper_ = vec![-10002.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![2.0, -4.0, -2.0, 3.999999999997];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_presolve_keeps_cancelled_coefficients() {
    // min t - z
    // x - 1000 t = 0,  x - 999.999999 t >= 5e-5,  0 <= t <= 100,  z binary
    // The rows give 1e-6 t >= 5e-5, so the optimum is 49, with t = 50 and
    // x = 50000. Substituting t leaves 1 - 0.999999999 = 1e-9 as the coefficient
    // of x in the second row. The coefficient used to be dropped, although x can
    // be 1e5, and the MIP was declared infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0, -1.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 100.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 5e-5];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, -1000.0, -999.999999];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value - 49.0).abs() < 1e-3);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_presolve_drops_cancellation_noise() {
    // min x + 0.5 w
    // y0 = 6.6 x,  y1 = 0.19 x,  -380000 y0 - 52 y1 + 2508009.88 x <= 0,
    // x + w >= -5,  x, y0, y1 free,  w binary
    // The third row cancels to zero, so the optimum is -5.5. Its coefficient of
    // x is left with a rounding error of the size of the largest term, which
    // must not count as a coefficient when the smallest term is added last: the
    // row then became the bound x >= 0 or x <= 0.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.5];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 0.0, -kHighsInf, -5.0];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 4, 6, 8, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 2, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-6.6, -0.19, 2508009.88, 1.0, 1.0, -380000.0, 1.0, -52.0, 1.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value + 5.5).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_presolve_integer_bound_from_small_coefficient() {
    // min t
    // x - 3 t = 0,  3 x - 8.9999999 t >= 5e-5,  0 <= t <= 1000,  t integer
    // The rows give 1e-7 t >= 5e-5, so the optimum is t = 500. The coefficient
    // 9 - 8.9999999 has a rounding error that puts the bound at 500.000003, and
    // it used to be rounded up to 501.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, 1000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 5e-5];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 3.0, -3.0, -8.9999999];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value - 500.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_strip_without_integral_point() {
    // Some nodes have a feasible LP but no integral point in a strip that is
    // unbounded along two integer columns. Strong branching then closes one side
    // of a column after the other, and the LP solution moves along the strip at
    // the same objective: 66,546 times in one node, with 100,637 simplex
    // iterations in all
    let mut lp = HighsLp::default();
    lp.num_col_ = 17;
    lp.num_row_ = 10;
    lp.col_cost_ = vec![
        -24.0, 16.0, 22.0, 5.0, 4.0, 16.0, 1.0, 18.0, 18.0, -6.0, -38.0, 2.0, 41.0, 17.0, 31.0, -27.0, 12.0,
    ];
    lp.col_lower_ = vec![
        -kHighsInf, -kHighsInf, -7.0, -7.25, 3.0, -15.0, -kHighsInf, -kHighsInf, -1.0, -9.5, -kHighsInf,
        -kHighsInf, -kHighsInf, 3.0, -8.0, -14.0, -kHighsInf,
    ];
    lp.col_upper_ = vec![
        kHighsInf, -2.0, kHighsInf, kHighsInf, kHighsInf, -5.0, kHighsInf, 2.25, 0.0, kHighsInf, kHighsInf,
        kHighsInf, -2.0, 5.0, -2.0, kHighsInf, 0.0,
    ];
    lp.integrality_ = vec![HighsVarType::kContinuous; 17];
    for i in 0..10 {
        lp.integrality_[i as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![32.0, 322.0, 4.0, 51.25, 34.0, -22.0, -31.5, 49.5, -214.75, -kHighsInf];
    lp.row_upper_ = vec![32.0, 322.0, 4.0, 58.25, 34.0, -22.0, -25.5, kHighsInf, -208.75, -60.75];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19, 21, 22, 23];
    lp.a_matrix_.index_ = vec![5, 8, 0, 6, 2, 7, 4, 1, 0, 7, 4, 4, 9, 2, 5, 4, 5, 7, 9, 1, 5, 3, 6];
    lp.a_matrix_.value_ = vec![
        4.0, 14.0, -10.0, 8.0, -6.0, -2.0, 8.0, -16.0, 2.0, 8.0, -14.0, -12.0, 2.0, -2.0, 2.0, 12.0, -10.0,
        10.0, 10.0, -18.0, -6.0, -6.0, -4.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // The path depends on the number of threads. Presolve solves the model
    Highs::reset_thread_scheduler(true);
    h.set_option_value("threads", 1);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 1555.26944444).abs() < 1e-4);
    assert!(h.get_info().simplex_iteration_count < 20000);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_forcing_row_against_clique() {
    // After the root restart a row forces two binaries to 1, while a clique that
    // follows from the optimal point already found allows only one of them. The
    // first fixing moved the bound of the second, which was then fixed at 0, and
    // HiGHS claimed a dual bound of 107
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![2.0, 5.0, 7.0, -5.0, 4.0, 2.0, 5.0, -5.0];
    lp.col_lower_ = vec![0.75, -2.5, 0.0, 0.0, -0.25, 0.5, 2.0, 0.0];
    lp.col_upper_ = vec![3.25, 4.5, 1.0, 1.0, kHighsInf, 2.5, 11.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-13.0];
    lp.row_upper_ = vec![-13.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5];
    lp.a_matrix_.index_ = vec![0, 1, 3, 4, 7];
    lp.a_matrix_.value_ = vec![-8.0, -5.0, -3.0, 8.0, -6.0];

    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        h.set_option_value("mip_rel_gap", 0.0);
        h.set_option_value("mip_abs_gap", 0.0);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 102.0).abs() < 1e-6);
        assert!((h.get_info().mip_dual_bound - 102.0).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn strengthen_coefs_large_coefficient() {
    // presolve replaces the coefficient 1e12 by 316.2465. It used to add the
    // difference to 1e12, where doubles are 1.2e-4 apart, and stored
    // 316.24646 in one model and lost the same digits in the activity of the row
    // in the other
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // min y + 10 b
    // x + 1e12 y >= 316.2465,  x <= 316.2465 b,  x >= 100 b
    // The optimum is 1, with y = 1. It used to be 10: with y = 1 the first row
    // still asked for x >= 4e-5, and so for b = 1.
    lp.col_cost_ = vec![1.0, 10.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1000.0];
    lp.row_lower_ = vec![316.2465, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.0, 0.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 2, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![1e12, 1.0, -316.2465, 1.0, 100.0, -1.0];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // min -y + 10 w
    // x + 1e12 y <= 1e12,  x + 500 w >= 316.2465,  x + w <= 316.2465
    // The optimum is 0, with x = 316.2465. It used to be 9: with y = 0 the first
    // row cut that x off.
    lp.col_cost_ = vec![-1.0, 10.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 316.2465];
    lp.row_lower_ = vec![-kHighsInf, 316.2465, -kHighsInf];
    lp.row_upper_ = vec![1e12, kHighsInf, 316.2465];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 2, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![1e12, 1.0, 500.0, 1.0, 1.0, 1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn strengthen_inequalities_large_coefficient() {
    // min 0.1 x - y + z - w
    // x - 1e12 z <= 1e12,  -111.43 <= x + 100 y + 100 w <= 457.306,
    // x + 124.386 z + 25.5 w >= -98.886
    // The optimum is -4, with x = 0, y = 2, z = -1 and w = 1. The knapsack
    // strengthening used to add the difference to 1e12, and ended at -3.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.1, -1.0, 1.0, -1.0];
    lp.col_lower_ = vec![0.0, 1.0, -2.0, -1.0];
    lp.col_upper_ = vec![357.306, 2.0, 0.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf, -111.43, -98.886];
    lp.row_upper_ = vec![1e12, 457.306, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1, 3, 0, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, -1e12, 1.0, 100.0, 100.0, 1.0, 124.386, 25.5];
    check_optimum_of_presolve(&lp, -4.0, false, 1e-6, false);
}

#[test]
fn round_row_small_coefficient_difference() {
    // min -x + 8 y,  0.999999999 x + 5 y <= -19634.999980365
    // Presolve rounds the row to x + 5 y <= -19635. It used to keep 0.999999999,
    // which is only 1e-9 away, and that row cuts off the optimum x = -19635.
    // With presolve off, the setup of the MIP solver rounded the side alike.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 8.0];
    lp.col_lower_ = vec![-30000.0, 0.0];
    lp.col_upper_ = vec![0.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-19634.999980365];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![0.999999999, 5.0];
    check_optimum_of_presolve(&lp, 19635.0, false, 1e-6, false);
}

/// presolve scales a row and rounds its coefficients to integers. What that
/// changes in the activity depends on the bounds of the columns
#[test]
fn scale_row_to_integers() {
    let two = || {
        let mut lp = HighsLp { num_col_: 2, num_row_: 1, ..Default::default() };
        lp.integrality_ = vec![HighsVarType::kInteger; 2];
        lp.row_lower_ = vec![-kHighsInf];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp
    };

    // Negative column: min -7 x + y,  59250000000000 x - 100 y <= -177750000000000
    // The scale 1/100 is not a double. It used to be infeasible, since the
    // side was rounded to one unit below x = -3.
    let mut lp = two();
    lp.col_cost_ = vec![-7.0, 1.0];
    lp.col_lower_ = vec![-3.0, -2.0];
    lp.col_upper_ = vec![0.0, 0.0];
    lp.row_upper_ = vec![-177750000000000.0];
    lp.a_matrix_.value_ = vec![59250000000000.0, -100.0];
    check_optimum_of_presolve(&lp, 21.0, false, 1e-6, false);

    // Small difference on a wide column: min -7 x + 8 y,  3.0000000005 x - 2 y <= -21837.0000036395
    // The difference to 3 used to be ignored, though it counts 3.6e-6 at the
    // optimum x = -7279. It used to end at 50960, with presolve off too: the
    // setup of the MIP solver rounded the side alike.
    let mut lp = two();
    lp.col_cost_ = vec![-7.0, 8.0];
    lp.col_lower_ = vec![-10000.0, 0.0];
    lp.col_upper_ = vec![0.0, 4.0];
    lp.row_upper_ = vec![-21837.0000036395];
    lp.a_matrix_.value_ = vec![3.0000000005, -2.0];
    check_optimum_of_presolve(&lp, 50953.0, false, 1e-6, false);

    // Multiple of an integral row on unbounded columns: 15 x + 21 y - 27 z <= 143
    // is 3 times 5 x + 7 y - 9 z <= 47.67, so the side can be rounded to 47,
    // although the scale 1/3 is not a double and no column has an upper bound.
    // The row x >= 1 only makes presolve return a reduced model.
    let mut lp = two();
    lp.num_col_ = 3;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![3.0, 4.0, 6.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![kHighsInf; 3];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![-kHighsInf, 5.0, 11.0, 13.0, 1.0];
    lp.row_upper_ = vec![143.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12, 13];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0];
    lp.a_matrix_.value_ = vec![15.0, 21.0, -27.0, 4.0, -3.0, 7.0, -2.0, 9.0, 5.0, 7.0, 3.0, -5.0, 1.0];
    // 0.5 x + 0.7 y - 0.9 z <= 4.76 gives the same row, although 0.7 and 0.9
    // are not exact as doubles
    for decimal in [false, true] {
        if decimal {
            lp.row_upper_[0] = 4.76;
            lp.a_matrix_.value_[..3].copy_from_slice(&[0.5, 0.7, -0.9]);
        }
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.presolve() == HighsStatus::kOk);
        assert_eq!(h.get_presolved_lp().row_upper_.iter().filter(|&&upper| upper == 47.0).count(), 1);
        Highs::reset_thread_scheduler(true);
    }

    // Integral row beyond the integers of a double: min -7 x + 10 y + 2 z,  -1e14 y - 480.47 z <= 99999999999519.53
    // Times 100, the side is 9999999999951953. The nearest double is one less,
    // which cut off y = -1 with z = 1. The optimum is -15 and used to be -13.
    let mut lp = two();
    lp.num_col_ = 3;
    lp.col_cost_ = vec![-7.0, 10.0, 2.0];
    lp.col_lower_ = vec![0.0, -3.0, 0.0];
    lp.col_upper_ = vec![1.0, -1.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_upper_ = vec![99999999999519.53];
    lp.a_matrix_.index_ = vec![1, 2];
    lp.a_matrix_.value_ = vec![-1e14, -480.47];
    check_optimum_of_presolve(&lp, -15.0, false, 1e-6, false);

    // Integral row weaker than the original one: min -8 x - 3 y,  3.0000000015 x + 2 y <= 161408.000001
    // The row used to become 3 x + 2 y <= 161408, which allows points that
    // violate the original one by 8e-5. It used to end at -430414.
    let mut lp = two();
    lp.col_cost_ = vec![-8.0, -3.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![100000.0, 4.0];
    lp.row_upper_ = vec![161408.000001];
    lp.a_matrix_.value_ = vec![3.0000000015, 2.0];
    check_optimum_of_presolve(&lp, -430416.0, false, 1e-6, false);
}

#[test]
fn strengthen_inequalities_tiny_cover_ratio() {
    // The third row is -x - 1e14 y - 100 z <= 99999999999407.75. All other
    // columns together leave 0.0012 of it to y. The ratio 0.0012 / 1e14 used to
    // be rounded up to 0 instead of 1 as the coefficient of y in a cover
    // inequality, and presolve did not stop.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-0.01, -1.0, 5.0, -1.0];
    lp.col_lower_ = vec![0.0, -2.0, 1.0, -1.0];
    lp.col_upper_ = vec![392.2488, 0.0, 3.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf; 4];
    lp.row_upper_ = vec![2000457.67904, 998.29664, 99999999999407.75, 7430800.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 11];
    lp.a_matrix_.index_ = vec![0, 2, 3, 0, 1, 2, 0, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![0.8, 1e6, 25.5, 0.8, 100.0, 392.2488, -1.0, -1e14, -100.0, -7431000.0, -100.0];
    check_optimum_of_presolve(&lp, 0.077512, false, 1e-6, false);
}

#[test]
fn strengthen_inequalities_unreachable_cover() {
    // After the root restart the best activity of a row misses its side by 2.1e-7.
    // The right hand side of a cover inequality was rounded up to 2, though its
    // only member reaches 1, and presolve did not stop.
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, 1.0, 5.0, 3.0, 9.0, 7.0, 6.0, 9.0, 3.0];
    lp.col_lower_ = vec![0.0; 9];
    lp.col_upper_ = vec![3.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.row_lower_ = vec![16.0, 24.0, 7.249999999, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 24.0, kHighsInf, 17.999999997, 29.000014];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 12, 17, 20, 23, 25, 30, 32];
    lp.a_matrix_.index_ = vec![
        0, 1, 3, 4, 1, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 0, 3, 0, 1, 2, 3, 4, 2, 3,
    ];
    lp.a_matrix_.value_ = vec![
        8.0, 16.0, -1.0, 4.0, 9.0000000006, 4.0, -6.0, 8.0, -6.0, -11.999999, 3.0, 2.000007, 6.9999999992,
        13.9999999914, 8.999999991, 4.000000001, -5.0, -3.000000001, -9.000000003, 7.0, 5.0, 8.0, -4.0, 4.0,
        4.0, 2.0, 4.0, 3.0, 9.0, 9.000007, 5.0, 6.0,
    ];
    check_optimum_of_presolve(&lp, 37.0, false, 1e-6, false);
}

#[test]
fn chvatal_gomory_row_weaker() {
    // 2.9999994 x + 5 y <= -79995.98402 was rounded to 3 x + 5 y <= -79996.
    // Next to the side, a coefficient of the new row is weaker by less than 1e-9,
    // but x is about -27000, and the new row allowed points that violate the
    // original one by 2.3e-5. It used to end at 26653.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, -6.0];
    lp.col_lower_ = vec![-30000.0, 0.0];
    lp.col_upper_ = vec![0.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-79995.98402];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![2.9999994, 5.0];
    check_optimum_of_presolve(&lp, 26649.0, false, 1e-6, false);
}

#[test]
fn dual_fixing_worst_case_bound_rounding() {
    // Dual fixing rounded the bound 3.0000002 of y to 3 in the first model, and
    // 564.99999928 of x to 565 in the second. The points at these bounds miss the
    // row within the tolerance, and a later reduction cut them off. The optimum,
    // on the other side of the bound, had been given up for them.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];

    // presolve may end at the exact optimum or at a point that is better and
    // feasible within the tolerance
    let mut check_range = |lower: f64, upper: f64, lp: &HighsLp| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 0);
        assert!(h.get_info().objective_function_value > lower - 1e-4);
        assert!(h.get_info().objective_function_value < upper + 1e-4);
        Highs::reset_thread_scheduler(true);
    };

    // min -9 x + 4 y,  3.0000002 x - 2 y <= -2841.0001894.  It used to be 8522
    lp.col_cost_ = vec![-9.0, 4.0];
    lp.col_lower_ = vec![-1000.0, 0.0];
    lp.col_upper_ = vec![0.0, 4.0];
    lp.row_upper_ = vec![-2841.0001894];
    lp.a_matrix_.value_ = vec![3.0000002, -2.0];
    check_range(8517.0, 8521.0, &lp);

    // min -2 x + 6 y,  0.99999991 x - 2 y <= 564.99994843.  It used to be -1126
    lp.col_cost_ = vec![-2.0, 6.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1000.0, 4.0];
    lp.row_upper_ = vec![564.99994843];
    lp.a_matrix_.value_ = vec![0.99999991, -2.0];
    check_range(-1130.0, -1128.0, &lp);
}

#[test]
fn aggregator_side_rounding() {
    // The implied integer test rounded the side of the second row from
    // -36.0000007 to -36. That reset the implied bound on the row dual, which the
    // aggregator had tested before. It then used the missing lower side of the
    // row, and the objective became nan with status optimal.
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    // min 4 x - 9 y,  2 x - 2 y <= 36.0000006,  -2 x + 8 y <= -36.0000007
    lp.col_cost_ = vec![4.0, -9.0];
    lp.col_lower_ = vec![0.0, -1.0];
    lp.col_upper_ = vec![30.0, 0.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![36.0000006, -36.0000007];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![2.0, -2.0, -2.0, 8.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    // the optimum is 69, and 65 is feasible within the tolerance
    assert!((h.get_info().objective_function_value).is_finite());
    assert!(h.get_info().objective_function_value > 65.0 - 1e-4);
    assert!(h.get_info().objective_function_value < 69.0 + 1e-4);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_cut_drops_small_coefficient() {
    // Written back to the columns of the model, a tableau cut has a coefficient
    // of -9.8e-10. It used to be dropped with an unchanged right hand side, and
    // scaling the cut by 4096 and rounding then made >= 7 of >= 6. That cut off
    // both solutions of value 9, and 10 was called optimal, depending on the seed
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![4.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0, 0.0];
    lp.col_lower_ = vec![0.0; 9];
    lp.col_upper_ = vec![2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.integrality_[8] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![20.000008, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 8.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 2, 3, 3, 4, 6, 6, 8, 9, 11];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1];
    lp.a_matrix_.value_ = vec![9.0, 3.0, 4.0, 2.0, 5.0, 3.0, 3.0, 1.0, 2.0, 1.0, 1.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    Highs::reset_thread_scheduler(true);
    h.set_option_value("threads", 1);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    for seed in 0..20 {
        h.clear_solver();
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 9.0).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn strengthen_keeps_side_of_row() {
    // Strengthening a row stores new coefficients. One that is rounded down, or
    // dropped because it is negligible, makes the row tighter unless the side
    // allows for it. In small models with other tiny coefficients this cut off
    // the optimum.
    let mut lp = HighsLp::default();
    let mut check_range = |lower: f64, upper: f64, lp: &mut HighsLp| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 0);
        assert!(h.get_info().objective_function_value > lower - 1e-4);
        assert!(h.get_info().objective_function_value < upper + 1e-4);
        Highs::reset_thread_scheduler(true);
    };

    // a coefficient was rounded down. It used to be 25
    lp.col_cost_ = vec![4.0, 5.0, 4.0, 2.0, 7.0, 5.0, 4.0, 9.0, 9.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.row_lower_ = vec![-0.8599989998, 14.1300000009, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, -15.6600009996];
    lp.a_matrix_.start_ = vec![0, 9, 16, 25];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 3, 4, 5, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8];
    lp.a_matrix_.value_ = vec![
        -5.6399999998, -8.31, 2.080001, 8.92, 3.95, 7.06, 3.999999, -8.9199999993, 8.57, 6.21, 6.82,
        8.8199999991, 0.54, 0.5600000009, 5.54, -5.6699999992, -11.2799999996, -16.620001, 8.6, 17.84, 7.9,
        -4.51, -0.5500000006, -17.8399999986, 17.14,
    ];
    check_range(20.0, 20.0, &mut lp);

    // a term was dropped. It used to be 43
    lp.col_cost_ = vec![5.0, 7.0, 8.0, 7.0, 7.0, 3.0, 8.0, 5.0, 5.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.row_lower_ = vec![36.9999970028, -kHighsInf, 41.9999940028, 6.7499999958, -12.000004];
    lp.row_upper_ = vec![kHighsInf, 74.2500000056, kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 7, 14, 20, 23, 27];
    lp.a_matrix_.index_ = vec![1, 2, 3, 4, 5, 6, 8, 1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 5, 6, 7, 1, 5, 7, 2, 3, 4, 6];
    lp.a_matrix_.value_ = vec![
        1.0, 7.0000000003, 9.0, 9.0000000007, 1.0, 1.0, 9.0, 2.0, 14.0000000006, 18.0, 18.0000000014, 2.0,
        2.0, 6.0, 7.0000000003, 9.0, 9.0000000007, 0.999994, 8.0, 6.0, -8.0, 6.0000000008, 0.999999995,
        14.0000000006, 18.0, -3.000001, 1.9999999999,
    ];
    check_range(36.0, 36.0, &mut lp);

    // a term was dropped. It used to be 42.6
    lp.col_cost_ = vec![7.0, 6.0, 5.0, 1.0, 8.0, 4.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 3.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-35.0, 38.5000000004, 10.9804970052, 11.7565000038, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, 58.500008];
    lp.a_matrix_.start_ = vec![0, 3, 6, 11, 14, 17];
    lp.a_matrix_.index_ = vec![2, 4, 5, 2, 4, 5, 0, 1, 2, 3, 5, 2, 4, 5, 0, 4, 5];
    lp.a_matrix_.value_ = vec![
        6.0, -2.000005, -6.0, 6.0000000004, 3.0, 5.0, 7.0000000004, 6.0, 4.999997, 1.0, -0.0029999993,
        12.0000000038, 6.0, 0.001, 4.0, -4.0, 9.0,
    ];
    check_range(36.9999992, 38.0, &mut lp);
}

#[test]
fn small_coefficient_magnifies_side_error() {
    // A coefficient near 1e-9 divides the rounding error of the side of its row.
    // The bound of an integer column was then moved past an integer, in presolve
    // or in propagation, and the optimum was cut off.
    let mut lp = HighsLp::default();
    let mut check_range = |lower: f64, upper: f64, lp: &mut HighsLp| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", kHighsOnString) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 0);
        assert!(h.get_info().objective_function_value > lower - 1e-4);
        assert!(h.get_info().objective_function_value < upper + 1e-4);
        Highs::reset_thread_scheduler(true);
    };

    // it used to be 44
    lp.col_cost_ = vec![8.0, 5.0, 1.0, 1.0, 7.0, 4.0, 6.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 3.0, 1.0, 2.0, 2.0, 1.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![17.0, 13.999992, 3.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 3.0];
    lp.a_matrix_.start_ = vec![0, 6, 11, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 6, 0, 1, 2, 4, 6, 0, 1, 2, 4, 6];
    lp.a_matrix_.value_ = vec![
        2.0, 7.0, -5.0000000001, 5.0, -3.000005, 1.0, 4.0, 14.0, -10.0000000002, -6.00001, 2.0, 1.0, 3.0,
        -19.9999999924, 3.0, 4.0,
    ];
    check_range(7.0, 7.0, &mut lp);

    // it used to be infeasible
    lp.col_cost_ = vec![8.0, 5.0, 8.0, 4.0, 8.0, 8.0, 5.0, 3.0, 4.0, 5.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 4.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 10];
    lp.row_lower_ = vec![17.4999909992, 10.7500000001, -kHighsInf, 16.9999999993, 17.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 11.000000005, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 8, 14, 21, 28, 32];
    lp.a_matrix_.index_ = vec![
        0, 1, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 9, 0, 1, 3, 4, 6, 7, 8, 2, 4, 5, 6, 7, 8, 9, 0, 5, 8, 9,
    ];
    lp.a_matrix_.value_ = vec![
        3.0, 8.9999999996, 2.0, 3.9999999992, 6.0, 8.0, -2.000009, 9.0, 2.0, -7.0, 5.0000000001, 7.0, 4.0,
        -7.0, 7.9999999994, 9.0, -5.0, 4.0, 4.000000005, 1.0, 7.0, -6.0, 4.0, 1.0, 7.9999999993, 4.0, 6.0,
        1.0, -8.0, 9.0, 8.0, 9.0,
    ];
    check_range(40.0, 40.0, &mut lp);

    // it used to be infeasible
    lp.col_cost_ = vec![2.0, 9.0, 4.0, 1.0, 1.0, 2.0, 5.0, 3.0, 1.0, 8.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 10];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 258.9999999706, -kHighsInf];
    lp.row_upper_ = vec![26.0000049962, 59.9999999882, kHighsInf, 0.0];
    lp.a_matrix_.start_ = vec![0, 6, 13, 20, 24];
    lp.a_matrix_.index_ = vec![0, 2, 4, 5, 7, 9, 0, 2, 4, 5, 6, 7, 9, 0, 2, 4, 5, 6, 7, 9, 1, 4, 7, 8];
    lp.a_matrix_.value_ = vec![
        5.0, 6.9999999991, 6.0, 1.0, 8.0, -8.0000000002, -3.0, 20.9999999973, 6.0, 3.0, -7.0, 24.0,
        -24.000000001, -8.999999997, 62.9999999919, 18.0, 9.0, -21.000000005, 71.999999991, 7.0, 8.9999999999,
        3.0, 3.999993, 4.9999999997,
    ];
    check_range(24.0, 28.0, &mut lp);

    // A column with a large term is fixed. The side of its row falls from 54 to
    // 5.4e-9 and keeps the rounding error of its former size. It used to be
    // infeasible. The optimum is 42, and 31 within the tolerance
    lp.col_cost_ = vec![3.0, 4.0, 7.0, 9.0, 9.0, 8.0, 3.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 2.0, 4.0, 3.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![-1.79992e-05, -1.79983e-05, -3.59975e-05, -0.0001079949, -0.0003239847];
    lp.row_upper_ = vec![-1.79992e-05, kHighsInf, -3.59975e-05, -0.0001079949, -0.0003239847];
    lp.a_matrix_.start_ = vec![0, 6, 12, 18, 24, 29];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5];
    lp.a_matrix_.value_ = vec![
        9.0, 3.0000000008, 2.0, 2.0, -1.000006, -9.0, 9.0000000003, 3.0000000008, 2.0, 2.0, -1.0000059998,
        -9.0, 18.0000000006, 6.0000000016, -4.0, 9.0, -2.0000119999, -18.0, 54.0000000018, 18.0000000048,
        -12.0, 27.000009, -6.0000360005, -54.0, 162.0000000054, 54.0000000144, -36.0, -18.0001080015, -162.0,
    ];
    check_range(31.0, 42.0, &mut lp);
}

#[test]
fn substitution_drops_small_coefficient() {
    // Probing substitutes a column in the fifth row. The merged coefficient is
    // 6e-10 on a binary column and was dropped, but the side of the row stayed.
    // Another coefficient of the row is 2.6e-9, and its column had to be 1 to
    // make up for the 6e-10. It used to end as optimal at 29.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![6.0, 9.0, 8.0, 4.0, 4.0, 4.0, 1.0, 6.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![-kHighsInf, 10.0000069993, 13.000000036, -kHighsInf, 77.9999999976];
    lp.row_upper_ = vec![8.000000012, kHighsInf, kHighsInf, 26.0000029992, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 10, 14, 20, 25];
    lp.a_matrix_.index_ = vec![0, 1, 2, 4, 0, 2, 3, 4, 5, 6, 0, 1, 2, 4, 0, 2, 3, 4, 6, 7, 0, 3, 4, 6, 7];
    lp.a_matrix_.value_ = vec![
        6.0, 6.0, 3.0, 1.000000006, -6.999993, 2.9999999997, 5.0, 8.0, 0.9999999993, 0.999999993, 7.0, 18.0,
        9.0, 3.000000018, 7.9999999997, -8.0, 1.999991, 5.0, 5.0, 7.9999999995, 23.9999999991, 5.9999730006,
        15.0, 14.999999998, 23.9999999985,
    ];
    check_optimum_of_presolve(&lp, 24.0, false, 1e-6, false);
}

#[test]
fn tiny_pivot_in_equation() {
    for section in 0..2 {
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;

        if section == 0 {
            // substitution
            // Sparsify leaves -6.62 x1 - 4.3e-10 x2 = -13.24 of the last two rows, and
            // x2 was substituted in the second row with a coefficient of 6e10. The
            // rounding errors made the model infeasible.
            lp.num_col_ = 5;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![9.0, 3.0, 6.0, 7.0, 7.0];
            lp.col_lower_ = vec![0.0; 5];
            lp.col_upper_ = vec![2.0, 2.0, 3.0, 1.0, 1.0];
            lp.row_lower_ = vec![-kHighsInf, 7.9500000014, -5.29];
            lp.row_upper_ = vec![10.25, 7.9500000014, -5.29];
            lp.a_matrix_.start_ = vec![0, 4, 8, 12];
            lp.a_matrix_.index_ = vec![1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3];
            lp.a_matrix_.value_ = vec![
                0.98, 2.33, 1.14, 5.96, 7.54, 6.0100000007, -4.07, 5.48, 7.5399999992, -0.61, -4.07, 5.48,
            ];
            lp.integrality_ = vec![HighsVarType::kInteger; 5];
            check_optimum_of_presolve(&lp, 12.0, false, 1e-6, false);
        }

        if section == 1 {
            // binary column that fixes all others
            // Sparsify leaves 5 x1 + 5 x3 + 9e-10 x6 - 10 x8 = 5.0000000009 of the
            // second and third row. Either value of x1 was taken to fix all others,
            // x6 to 0 or 2, but x6 has to be 1. It used to end as infeasible.
            lp.num_col_ = 9;
            lp.num_row_ = 4;
            lp.col_cost_ = vec![6.0, 4.0, 8.0, 6.0, 3.0, 9.0, 1.0, 3.0, 1.0];
            lp.col_lower_ = vec![0.0; 9];
            lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 2.0, 1.0, 1.0];
            lp.row_lower_ = vec![1.0, 2.000000005, 7.000000001, -kHighsInf];
            lp.row_upper_ = vec![1.0, 2.000000005, 7.000000001, 3.0];
            lp.a_matrix_.start_ = vec![0, 4, 9, 15, 21];
            lp.a_matrix_.index_ = vec![2, 5, 6, 8, 1, 2, 5, 6, 8, 1, 2, 3, 5, 6, 8, 0, 1, 4, 6, 7, 8];
            lp.a_matrix_.value_ = vec![
                5.0000000007, -9.0, 1.0, 8.0, 5.0, 10.0000000019, -18.0, 2.000000005, 6.0, 5.0, 10.0000000019,
                5.0, -18.0, 2.000000001, 6.0, 4.0, 2.999999997, 4.0, 3.0, 2.0, -4.0,
            ];
            lp.integrality_ = vec![HighsVarType::kInteger; 9];
            check_optimum_of_presolve(&lp, 7.0, false, 1e-6, false);
        }
    }
}

#[test]
fn sparsify_small_coefficient_difference() {
    // min 9 x + y + 7 z + 9 w
    // 15.9999999993 x + 13 y + 7.0000000015 z + 16 w  = 60.0000000045
    //             16 x + 14 y +             16 z + 16 w >= 90
    // The optimum is 24, with y = z = 3. Presolve subtracted the first row from
    // the second one to cancel x and w, but kept w with a coefficient of -7e-10.
    // Its bounds then followed from rounding errors, and the optimum became 46.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![9.0, 1.0, 7.0, 9.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 4.0, 4.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![60.0000000045, 90.0];
    lp.row_upper_ = vec![60.0000000045, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![15.9999999993, 13.0, 7.0000000015, 16.0, 16.0, 14.0, 16.0, 16.0];
    check_optimum_of_presolve(&lp, 24.0, false, 1e-6, false);
}

#[test]
fn aggregator_magnifies_side_error() {
    // min 0,  -1e5 d - f >= -1600036,  0.081 a - 3 d = -48.162
    // b + 4.45 c + 1e6 e - 0.156 f = -560000005.616,  -91 a + 64 c + f = 218
    // a = -2, b = c = 0, d = 16, e = -560, f = 36 is feasible. e is fixed, which
    // leaves a side of -5.616 with the rounding error of 5.6e8. Substituting f
    // with that equation divided the error by 0.156, so that the other rows of f
    // were off by more than the tolerance. HiGHS ended with a solve error, and
    // only found the optimum when it solved the MIP again without presolve
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    // a, b, c, d, e, f
    lp.col_cost_ = vec![0.0; 6];
    lp.col_lower_ = vec![-kHighsInf, 0.0, 0.0, 0.0, -560.0, -8.0];
    lp.col_upper_ = vec![10.0, 1.0, 10.0, kHighsInf, -560.0, 1e6];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-1600036.0, -48.162, -560000005.616, 218.0];
    lp.row_upper_ = vec![kHighsInf, -48.162, -560000005.616, 218.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 8, 11];
    lp.a_matrix_.index_ = vec![3, 5, 0, 3, 1, 2, 4, 5, 0, 2, 5];
    lp.a_matrix_.value_ = vec![-1e5, -1.0, 0.081, -3.0, 1.0, 4.45, 1e6, -0.156, -91.0, 64.0, 1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn side_error_of_new_bound() {
    // min 0,  790 a + 0.001 d <= 27650.0179,  8.781 a >= 307.335
    // -0.003 b - 830 d <= -14858.575,  10 c - 0.006 b = 226.85
    // Only a = 35, b = 525, c = 23 and d = 17.9 is feasible, where a, b and c are
    // integer. With a = 35 the first row gives d a bound with the rounding error
    // of its side, divided by 0.001. The third row multiplies that by 830 and
    // divides it by 0.003, which moved the bound of b past 525. Presolve did not
    // know that the third row is not that exact, and HiGHS returned infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    // a, b, d, c
    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![100.0, 1000.0, 100.0, 100.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-kHighsInf, 226.85, -kHighsInf, 307.335];
    lp.row_upper_ = vec![27650.0179, 226.85, -14858.575, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 7];
    lp.a_matrix_.index_ = vec![0, 2, 1, 3, 1, 2, 0];
    lp.a_matrix_.value_ = vec![790.0, 0.001, -0.006, 10.0, -0.003, -830.0, 8.781];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn bound_error_of_free_column() {
    // min 4 a - 5 b + 7 f,  4 a + 7 k + 2 b + 7 f = 177.9
    // 20 a + 34.9999 k + 10.00002 b + 35 f = 889.49882
    // -1e12 <= a <= 1e12 (a row),  f >= -1000,  k <= 18 integer,  b binary
    // The second row less five times the first is -0.0001 k + 0.00002 b =
    // -0.00118, so k = 12 and b = 1. The third row is a bound of a that no other
    // row needs. Its rounding error of about 1e-4 was put on both equations.
    // Presolve then did not subtract them, gave them that much room and returned
    // k = 18. Without presolve, a can be 1e12 in magnitude, where doubles are too
    // coarse to tell the values of k apart
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    // a, k, b, f
    lp.col_cost_ = vec![4.0, 0.0, -5.0, 7.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, 0.0, -1000.0];
    lp.col_upper_ = vec![kHighsInf, 18.0, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![177.9, 889.49882, -1e12];
    lp.row_upper_ = vec![177.9, 889.49882, 1e12];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3, 0];
    lp.a_matrix_.value_ = vec![4.0, 7.0, 2.0, 7.0, 20.0, 34.9999, 10.00002, 35.0, 1.0];
    check_optimum(&lp, kHighsOnString, 86.9, false, 1e-6, false);
}

#[test]
fn scaled_column_keeps_exact_sides() {
    // min k + x + y + z,  4 x + 7 k + 7 y = 50,  20 x + 9 k + 35 y = 200
    // x + 7 z <= 1e12,  k <= 9 integer,  z <= 2
    // Without presolve, HiGHS still scales the model. It divides the third row by
    // 8 and multiplies x by 2, and its side is exactly 1.25e11. The scaling of x
    // counted as a rounding error of the side, so it got room of 3e-5
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    // x, k, y, z
    lp.col_cost_ = vec![1.0; 4];
    lp.col_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, 9.0, kHighsInf, 2.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.row_lower_ = vec![50.0, 200.0, -kHighsInf];
    lp.row_upper_ = vec![50.0, 200.0, 1e12];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 3];
    lp.a_matrix_.value_ = vec![4.0, 7.0, 7.0, 20.0, 9.0, 35.0, 1.0, 7.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.presolve() == HighsStatus::kOk);
    assert!(*h.get_presolved_lp().row_upper_.last().unwrap() == 1.25e11);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_bound_with_room_as_value() {
    // min x0,  0.2 x0 + x1 >= 0.1666666666
    // 57393577.9157 x5 - x1 >= 9591901709.1613625,  1.4 x5 <= 233.9750015871
    // 2.25 x5 - 0.8888888888 x2 - 0.7 x3 - 0.2 x4 = 154381.5423611112
    // The second row bounds x5 by 167.125, less room for its rounding error of
    // 2e-12. The equation then forced x5 to that bound, and the second row
    // multiplied the miss by 5.7e7. The model was called infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, -770032.0, 144.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, -770031.0, 191.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.1666666666, 9591901709.1613625, -233.9750015871, 154381.5423611112];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 154381.5423611112];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 9];
    lp.a_matrix_.index_ = vec![0, 1, 1, 5, 5, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![0.2, 1.0, -1.0, 57393577.9157, -1.4, -0.8888888888, -0.7, -0.2, 2.25];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn fixed_at_bound_with_larger_error() {
    // min y + x0,  1.4 x0 >= 823.2,  0.1 x0 - 0.8888888888 z = 58.8
    // 447671.8899 x1 + y >= 4434638.7413494,  1.4 x1 >= 13.8684
    // x0 + 0.01 x1 <= 588.09906,  so x0 = 588, x1 = 9.906, y = 1 and z = 0
    // The last row gives x1 an upper bound that is 1e-11 too small, and the third
    // one a lower bound of 9.906, which was moved there. x1 counted with the
    // error of the third row, and presolve called the model infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    // z, y, x0, x1
    lp.col_cost_ = vec![0.0, 1.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 565.0, 9.0];
    lp.col_upper_ = vec![1.0, 1.0, 590.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![823.2, 58.8, 4434638.7413494, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 58.8, kHighsInf, -13.8684, 588.09906];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 6, 8];
    lp.a_matrix_.index_ = vec![2, 0, 2, 1, 3, 3, 2, 3];
    lp.a_matrix_.value_ = vec![1.4, -0.8888888888, 0.1, 1.0, 447671.8899, -1.4, 1.0, 0.01];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.presolve() == HighsStatus::kOk);
    assert!(*h.get_model_presolve_status() != HighsPresolveStatus::kInfeasible);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn fixed_by_equation_at_exact_bound() {
    // min y - v,  1.4 x0 >= 455177.8,  0.1 x0 - 0.8888888888 z = 32512.7
    // x0 + 0.01 x1 - q = 325127.0099999999913,  700000 x1 + y <= 699999.9996955
    // y + v <= 1,  q + v <= 1.5,  and v = 1, y = 0 gives the optimum of -1
    // x0 is fixed. The equation that is left gives x1 a lower bound that is a
    // rounding error above its upper bound of 1. That bound is exact, and x1 was
    // fixed there without an error. The fourth row multiplied the miss, and
    // presolve called the feasible model infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    // z, y, v, x0, x1, q
    lp.col_cost_ = vec![0.0, 1.0, -1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 305127.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 325132.0, 1.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![455177.8, 32512.7, 325127.0099999999913, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 32512.7, 325127.0099999999913, 699999.9996955, 1.0, 1.5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 6, 8, 10, 12];
    lp.a_matrix_.index_ = vec![3, 0, 3, 3, 4, 5, 1, 4, 1, 2, 2, 5];
    lp.a_matrix_.value_ = vec![1.4, -0.8888888888, 0.1, 1.0, 0.01, -1.0, 1.0, 700000.0, 1.0, 1.0, 1.0, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value + 1.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn cover_of_row_with_side_error() {
    // min 18 z,  -5 a + 4 b + 3 c + 66520.66 f + 43009.43 g = 109530.09
    // -7.2e-6 y + 152.59 a - 122.072 b - 91.554 c - 0.192 z <= -5.0464152
    // y + 11383 c - 13691 d <= 700891,  -4 d >= 0
    // f and g are fixed at 1, and y = 700891 gives the optimum of 0. Presolve
    // cancels a, b and c in the second row and complements y. The side left is a
    // rounding error, but z had to be 1 to cover it. The optimum became 18
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 4;
    // y, a, d, b, c, z, f, g
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 18.0, 0.0, 0.0];
    lp.col_lower_ = vec![687003.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![714779.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![109530.09, -kHighsInf, -kHighsInf, 0.0];
    lp.row_upper_ = vec![109530.09, -5.0464152, 700891.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 13, 14];
    lp.a_matrix_.index_ = vec![1, 3, 4, 6, 7, 0, 1, 3, 4, 5, 0, 2, 4, 2];
    lp.a_matrix_.value_ = vec![
        -5.0, 4.0, 3.0, 66520.66, 43009.43, -7.2e-6, 152.59, -122.072, -91.554, -0.192, 1.0, -13691.0,
        11383.0, -4.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn side_size_after_presolve() {
    // min 9 z,  a + 6 b - 2 c - 5 d + 45280.045 f + 31285.849 g = 76565.894
    // -4.08e-6 y - 133.824 b + 111.52 d <= -3.46640472
    // y - 316167 a + 86008 b <= 849609,  9 c + 9 e - 2 z >= 0
    // -4 a - e + 4 z >= 0,  -8 a + 7 e <= 0
    // f and g are fixed at 1, and y = 849609 gives the optimum of 0. Presolve
    // substitutes a, which leaves 3.16e-6 y + 6.27 b - 2 c - 5 d = 2.69. This
    // side has the rounding error of the first ones, which is more than 1e-6 of a
    // unit of y. Probing didn't know how large they had been, and moved the bound
    // of y to 849610. The optimum became 9
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    // y, a, b, c, d, e, z, f, g
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0];
    lp.col_lower_ = vec![530982.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![1168236.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.row_lower_ = vec![76565.894, -kHighsInf, -kHighsInf, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![76565.894, -3.46640472, 849609.0, kHighsInf, kHighsInf, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 9, 12, 15, 18, 20];
    lp.a_matrix_.index_ = vec![1, 2, 3, 4, 7, 8, 0, 2, 4, 0, 1, 2, 3, 5, 6, 1, 5, 6, 1, 5];
    lp.a_matrix_.value_ = vec![
        1.0, 6.0, -2.0, -5.0, 45280.045, 31285.849, -4.08e-6, -133.824, 111.52, 1.0, -316167.0, 86008.0, 9.0,
        9.0, -2.0, -4.0, -1.0, 4.0, -8.0, 7.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn row_with_side_error_is_not_infeasible() {
    // min 0,  0.65 d = 524.615,  -3 b - 5 c + 280 d - 2 e = 225149.8
    // -740 e + 0.005 f = -303103.991,  -8 c - 390 f - 970 g = -17208
    // 0.31 a + 6.203 g - 0.17 h = 105.281,  480 a + 3 f - 3 g >= -45.6
    // a = 0, b = 3, c = 2, d = 807.1, e = 409.6, f = 1.8, g = 17, h = 1 is
    // feasible. Each equation gives another column its value, and its rounding
    // error grows on the way. Presolve leaves
    //   48.4765 a - 26.583911 h = -26.583391
    // which this point misses by 5e-4. That is less than the rounding error of
    // the side, but propagation took the row as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    // a, b, c, d, e, f, g, h
    lp.col_cost_ = vec![0.0; 8];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 5.0, 5.0, 1000.0, 1000.0, 100.0, 100.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    for col in [0, 1, 2, 7] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![524.615, 225149.8, -303103.991, -17208.0, 105.281, -45.6];
    lp.row_upper_ = vec![524.615, 225149.8, -303103.991, -17208.0, 105.281, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 5, 7, 10, 13, 16];
    lp.a_matrix_.index_ = vec![3, 1, 2, 3, 4, 4, 5, 2, 5, 6, 0, 6, 7, 0, 5, 6];
    lp.a_matrix_.value_ = vec![
        0.65, -3.0, -5.0, 280.0, -2.0, -740.0, 0.005, -8.0, -390.0, -970.0, 0.31, 6.203, -0.17, 480.0, 3.0,
        -3.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn cut_of_row_with_large_side_before_presolve() {
    // min y - 18 u + 8 r + 6 t
    // 0.0001861 x + 3 a + 4 b - c = 51.4449257
    // -0.0059012004 x - 94.992 a - 126.656 b + 31.664 c + 0.718 u
    //     <= -1629.7741349748
    // 0.0008222 y - r + 2 s + 75585.933 f + 46577.35 g = 122326.1262876
    // -0.0276628392 y + 33.636 r - 67.272 s - 1.099 t <= -5478.8466062736
    // f and g are fixed at 1, which leaves a side of 162.8 in the third row with
    // the rounding error of one of 122326. The optimum is 198040, with
    // x = 276437, u = 1 and y = 198058. A cut took this side for exact and cut
    // the optimum off, which became 198046
    let mut lp = HighsLp::default();
    lp.num_col_ = 11;
    lp.num_row_ = 4;
    // x, a, b, c, u, y, r, s, t, f, g
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, -18.0, 1.0, 8.0, 0.0, 6.0, 0.0, 0.0];
    lp.col_lower_ = vec![217821.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![335053.0, 1.0, 1.0, 1.0, 1.0, 396115.0, 3.0, 3.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 11];
    lp.row_lower_ = vec![51.4449257, -kHighsInf, 122326.1262876, -kHighsInf];
    lp.row_upper_ = vec![51.4449257, -1629.7741349748, 122326.1262876, -5478.8466062736];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 9, 14, 18];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 5, 6, 7, 8];
    lp.a_matrix_.value_ = vec![
        0.0001861, 3.0, 4.0, -1.0, -0.0059012004, -94.992, -126.656, 31.664, 0.718, 0.0008222, -1.0, 2.0,
        75585.933, 46577.35, -0.0276628392, 33.636, -67.272, -1.099,
    ];
    check_optimum_of_presolve(&lp, 198040.0, false, 1e-6, false);
}

#[test]
fn simple_probing_with_bound_off_its_row() {
    // min 9 b1 + b3
    // 2.531847 b1 + 1.371123 b2 + x = 2.845547,  b2 + b3 >= 1
    // -8.45e-6 y + 31.582 x <= 40.802358768,  -20000 b1 + y + 1000 b3 <= 682000
    // The optimum is 0, with b2 = 1, x = 1.474424 and y = 682000. The upper bound
    // of x is 5e-10 above that value. Presolve sees that b1 = 0 puts x at its
    // upper bound, and used that bound as the value. The second row then asked
    // for y = 682000.002, which was rounded to 682001. The optimum became 10
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    // b1, b2, y, b3, x
    lp.col_cost_ = vec![9.0, 0.0, 0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 600000.0, 0.0, 0.3137];
    lp.col_upper_ = vec![1.0, 1.0, 700000.0, 1.0, 1.4744240005];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![2.845547, -kHighsInf, -kHighsInf, 1.0];
    lp.row_upper_ = vec![2.845547, 40.802358768, 682000.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 4, 2, 4, 0, 2, 3, 1, 3];
    lp.a_matrix_.value_ = vec![2.531847, 1.371123, 1.0, -8.45e-6, 31.582, -20000.0, 1.0, 1000.0, 1.0, 1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn doubleton_equation_magnifies_side_error() {
    // min 5 c,  -3.4375 a + 2.5 b - 57.50000007 c + 46.25 d = 267.8125
    // -1.375 a - 23 c + 18.499991 d + 13.999998 e = 5099.124265
    // -13.75 a + b - 230 c + 185 d + 140 e = 51081.25
    // The optimum is 0 with a = 1, b = 90, c = 0, d = 1 and e = 363. Presolve
    // almost cancels the coefficients and the side of a row, which leaves an
    // equation in two columns with coefficients of about 1e-6 and the rounding
    // error of the old side. It substituted one of the columns with that
    // equation, so that another row was off by more than the tolerance
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 5.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 1000.0, 10.0, 1.0, 1000.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![267.8125, 5099.124265, 51081.25];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 13];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        -3.4375, 2.5, -57.50000007, 46.25, -1.375, -23.0, 18.499991, 13.999998, -13.75, 1.0, -230.0, 185.0,
        140.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min 17 d,  -11 a + 0.003 b = -6896.9316,  11 c - 40 d <= -199.1
    // 10 a + 6 d - 9 e = 6300.6,  30 a + 580 b - 0.007 c - 610 e <= 31423.9587
    // The optimum is 112.2 with a = 627, b = 22.8, c = 5.9, d = 6.6 and e = 1.
    // Presolve hasn't changed the first side, so it is exact and b can be
    // substituted. Else propagation fixes b, and a rounding error of 4e-11 there
    // grows until it cuts off e = 1
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 17.0, 0.0];
    lp.col_upper_ = vec![1000.0, 100.0, 10.0, 10.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-6896.9316, -kHighsInf, 6300.6, -kHighsInf];
    lp.row_upper_ = vec![-6896.9316, -199.1, 6300.6, 31423.9587];
    lp.a_matrix_.start_ = vec![0, 2, 4, 7, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 3, 4, 0, 1, 2, 4];
    lp.a_matrix_.value_ = vec![-11.0, 0.003, 11.0, -40.0, 10.0, 6.0, -9.0, 30.0, 580.0, -0.007, -610.0];
    check_optimum_of_presolve(&lp, 112.2, false, 1e-6, false);
}

#[test]
fn side_error_of_substitution_in_objective() {
    // min e,  30 a - 278 b + 35 c - d - e = -219
    // 100 a - 850 b + 105 c - 3 d - 3 e >= -657.29999999455
    // -5003.9999999994 b + 630.00000001 c - 18 d - 18 e = -5021.9999999994
    // 51 a - 556 b + 75 c - 2 e = -454
    // a <= 3 and b <= 1 integer,  c <= 63,  e <= 4
    // The optimum is 0 with a = 2, b = 1, c = 0 and d = 1. The first and third
    // row give 6e-10 b + 1e-8 c = 6e-10, with the rounding error of sides of
    // 5000. Presolve substituted c with that. The rows of c could take the error,
    // but the objective couldn't: HiGHS ended at 3e-5
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    // a, b, c, d, e
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![3.0, 1.0, 63.0, kHighsInf, 4.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-219.0, -657.29999999455, -5021.9999999994, -454.0];
    lp.row_upper_ = vec![-219.0, kHighsInf, -5021.9999999994, -454.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 14, 18];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 2, 4];
    lp.a_matrix_.value_ = vec![
        30.0, -278.0, 35.0, -1.0, -1.0, 100.0, -850.0, 105.0, -3.0, -3.0, -5003.9999999994, 630.00000001,
        -18.0, -18.0, 51.0, -556.0, 75.0, -2.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn column_singleton_in_row_with_side_error() {
    // Presolve solves the last row of its second solve for a column that is only
    // in that row, although the side has a large error: the coefficient 7.9e-16
    // has bounded another column before. Without the substitution, presolve fixed
    // the column at a bound with room for the error, the solution violated the
    // model, and the solve without presolve found no dual bound
    let mut lp = HighsLp::default();
    lp.num_col_ = 13;
    lp.num_row_ = 5;
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 2.0;
    // a, b, c, d, e, f, g, h, i, j, k, l, m
    lp.col_cost_ = vec![1.0, -28.0, 4.0, 28.0, 5.0, -12.0, 5.0, 0.0, 0.0, -1.0, 6.0, 15.0, -3.0];
    lp.col_lower_ = vec![0.0; 13];
    lp.col_lower_[5] = -11.0;
    for col in [6, 7, 8, 10] {
        lp.col_lower_[col as usize] = -kHighsInf;
    }
    lp.col_lower_[11] = -5000.0;
    lp.col_upper_ = vec![
        15.0, 8.0, 1.0, 7.0, 1.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf,
        kHighsInf,
    ];
    lp.integrality_ = vec![HighsVarType::kContinuous; 13];
    for col in [0, 1, 2, 4] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![20.81000000000000474, -21.95, 1.14, 67.06, -31.64];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 6, 9, 14, 16];
    lp.a_matrix_.index_ = vec![5, 9, 11, 12, 9, 10, 10, 11, 12, 1, 3, 5, 6, 10, 6, 11];
    lp.a_matrix_.value_ = vec![
        7.9e-16, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -7.0, 7.0, -3.0, -4.0, 2.0, -7.0, -4.0,
    ];
    check_optimum(&lp, kHighsOnString, 370.63, true, 1e-6, false);
}

#[test]
fn rounded_value_of_substitution_in_objective() {
    // min y,  0.000001 x - 1.5e-12 y = 0.1,  0.000001 x + 1e-9 y <= 0.6
    // x <= 100000,  y <= 1, and four binary columns
    // The optimum is 0 with x = 100000. Presolve substituted y with the equation,
    // which gave x a cost of 666667. The bound x >= 0.1 / 0.000001 is rounded to
    // the next double above 100000, and HiGHS ended at 3e-6
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    // a, b, c, d, x, y
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 100000.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.1, -kHighsInf];
    lp.row_upper_ = vec![0.1, 0.6];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![4, 5, 4, 5];
    lp.a_matrix_.value_ = vec![0.000001, -1.5e-12, 0.000001, 1e-9];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min 10 y,  0.000007201 x - 4.7e-11 y = 0.13847501397
    // 0.000007201 x + a <= 2.27695002794,  x <= 19229.97,  y <= 1 and a binary
    // The optimum is 0 with x = 19229.97. The rounding of x only moves y by
    // 1.4e-7, but that costs more than the tolerance: HiGHS ended at 1.4e-6
    lp.num_col_ = 3;
    // a, x, y
    lp.col_cost_ = vec![0.0, 0.0, 10.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 19229.97, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 3];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.13847501397, -kHighsInf];
    lp.row_upper_ = vec![0.13847501397, 2.27695002794];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![0.000007201, -4.7e-11, 1.0, 0.000007201];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn implied_bound_with_side_error_before_probing() {
    // min 8 w,  -9 a + 60 w + 10 y = 23110,  -0.008 w + 9 y <= 86.848
    // 6 x + 6.519 d + 0.2 y = 494,  90 b - 0.009 x + 3 c = 10367.262
    // with b, c, d and w integer. The last row only allows x = 82, so y = 10 and
    // d = 0, and the second row asks for w >= 394. The optimum is 3152. Presolve
    // solves for y, and the rounding error of the side makes that 1e-9 too large.
    // This became a bound of y before probing, the second row multiplied its
    // error by 1125, and w >= 394.000002 was rounded up to 395. HiGHS ended at
    // 3160
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    // a, b, x, c, w, d, y
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![733.0, 741.0, 893.0, 7.0, 470.0, 1.0, 40.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    for col in [0, 2, 6] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![23110.0, -kHighsInf, 494.0, 10367.262];
    lp.row_upper_ = vec![23110.0, 86.848, 494.0, 10367.262];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 8, 11];
    lp.a_matrix_.index_ = vec![0, 4, 6, 4, 6, 2, 5, 6, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-9.0, 60.0, 10.0, -0.008, 9.0, 6.0, 6.519, 0.2, 90.0, -0.009, 3.0];
    check_optimum_of_presolve(&lp, 3152.0, false, 1e-6, false);
}

#[test]
fn variable_bound_with_side_error() {
    // max x + 2 a + b,  a + b <= 1,  c = 1,  with a, b and c binary, x integer
    // 0.000273 x + 0.002588 a + 93690565.456 c <= 93690568.025476
    // 0.000982 x + 0.020838 b + 75612430.827 c <= 75612440.069584
    // Both rows allow x = 9412 with a = b = 0, and that is the optimum. When
    // presolve removes c, the sides that are left have the rounding errors of the
    // large ones. The small coefficients of x magnify them, and the bounds of x
    // at a = 0 and at b = 0 were rounded down to 9411. HiGHS ended at 9411
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    // x, a, b, c
    lp.col_cost_ = vec![-1.0, -2.0, -1.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![200000.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![1.0, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![1.0, 1.0, 93690568.025476, 75612440.069584];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 6, 9];
    lp.a_matrix_.index_ = vec![3, 1, 2, 0, 1, 3, 0, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 0.000273, 0.002588, 93690565.456, 0.000982, 0.020838, 75612430.827];
    check_optimum_of_presolve(&lp, -9412.0, false, 1e-6, false);
}

#[test]
fn strengthened_row_keeps_error() {
    for section in 0..2 {
        // Presolve strengthens the coefficients of a row to about 1e-6 or less. The
        // side then holds the rounding error of the large coefficient. That is small,
        // but rounding the new row to integers magnified it and cut off the optimum
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;

        if section == 0 {
            // coefficients of one row
            // min c - e,  2 a + c >= 8000
            // 5 a + 0.0000007 b - 6500.0000009 d + 0.0000009 e <= -0.0000014
            // The optimum is 5399, with a = 1300, b = -2, d = 1 and e = 1. It used to
            // end at 5400
            lp.num_col_ = 5;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0, -1.0];
            lp.col_lower_ = vec![0.0, -2.0, 0.0, 0.0, 0.0];
            lp.col_upper_ = vec![1300.0, 0.0, 7000.0, 1.0, 1.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 5];
            lp.row_lower_ = vec![8000.0, -kHighsInf];
            lp.row_upper_ = vec![kHighsInf, -0.0000014];
            lp.a_matrix_.start_ = vec![0, 2, 6];
            lp.a_matrix_.index_ = vec![0, 2, 0, 1, 3, 4];
            lp.a_matrix_.value_ = vec![2.0, 1.0, 5.0, 0.0000007, -6500.0000009, 0.0000009];
            check_optimum_of_presolve(&lp, 5399.0, false, 1e-6, false);
        }

        if section == 1 {
            // coefficients of several columns
            // min 7 a - 6 b,  -5 e - 9 f <= -837000
            // -372000.0000002 b + c + 0.0000002 e + 4 f >= 0
            // -4 c - 4 d + 3 f >= 278996,  -3 a + b - d <= 0
            // The optimum is -6, with b = d = e = 1 and f = 93000. It used to end at 0
            lp.num_col_ = 6;
            lp.num_row_ = 4;
            lp.col_cost_ = vec![7.0, -6.0, 0.0, 0.0, 0.0, 0.0];
            lp.col_lower_ = vec![0.0; 6];
            lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 93000.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 6];
            lp.row_lower_ = vec![-kHighsInf, 0.0, 278996.0, -kHighsInf];
            lp.row_upper_ = vec![-837000.0, kHighsInf, kHighsInf, 0.0];
            lp.a_matrix_.start_ = vec![0, 2, 6, 9, 12];
            lp.a_matrix_.index_ = vec![4, 5, 1, 2, 4, 5, 2, 3, 5, 0, 1, 3];
            lp.a_matrix_.value_ = vec![
                -5.0, -9.0, -372000.0000002, 1.0, 0.0000002, 4.0, -4.0, -4.0, 3.0, -3.0, 1.0, -1.0,
            ];
            check_optimum_of_presolve(&lp, -6.0, false, 1e-6, false);
        }
    }
}

#[test]
fn strengthened_coefficient_with_side_error() {
    // min 16 b + 10 n + 4 o,  8.528 j <= 3420.228
    // 12 a + 6 g + 10 h + 10 j <= 9799.5,  6 d - 5 l <= -371,  -9 c = -4680
    // -9 d + 0.07 f = -322.16,  -0.003 k - 2 m = -312.384
    // 10 a + 2 d - 8.701 i + 0.713 m = 4981.826,  a - 6 j - 1.448 n <= -1920.604
    // 0.008 a - 0.04 f + 5 h = -7.632,  12 e + 7 k = 7880,  g + 9 o >= 9.5
    // 5.185 b + 11 f >= 6548.965,  0.02 b - 10 e >= -5812.72
    // 4 c + 0.09 l = 2090.89
    // The optimum is 6198, with g = 1 and o = 1. Presolve strengthens the
    // coefficients of the second row with the bounds that other rows imply for a
    // and j. Those have the rounding errors of their rows, and so had the new
    // coefficients. Later reductions magnified the error until g = 1 was cut off,
    // and HiGHS ended at 6202 with o = 2
    let mut lp = HighsLp::default();
    lp.num_col_ = 15;
    lp.num_row_ = 14;
    // a, b, c, d, e, f, g, h, i, j, k, l, m, n, o
    lp.col_cost_ = vec![0.0, 16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 4.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -3.0, 0.0, -3.0, 0.0];
    lp.col_upper_ = vec![
        996.0, 434.0, 646.0, 669.0, 701.0, 560.0, 1.0, 1.0, 2.0, 713.0, 839.0, 194.0, 350.0, -2.0, 7.0,
    ];
    lp.integrality_ = vec![HighsVarType::kContinuous; 15];
    for col in [6, 7, 8, 10, 13, 14] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![
        -kHighsInf, -kHighsInf, -kHighsInf, -4680.0, -322.16, -312.384, 4981.826, -kHighsInf, -7.632, 7880.0,
        9.5, 6548.965, -5812.72, 2090.89,
    ];
    lp.row_upper_ = vec![
        3420.228, 9799.5, -371.0, -4680.0, -322.16, -312.384, 4981.826, -1920.604, -7.632, 7880.0, kHighsInf,
        kHighsInf, kHighsInf, 2090.89,
    ];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 5, 7, 8, 10, 12, 16, 19, 22, 24, 26, 28, 30, 32];
    lp.a_matrix_.index_ = vec![
        9, 0, 6, 7, 9, 3, 11, 2, 3, 5, 10, 12, 0, 3, 8, 12, 0, 9, 13, 0, 5, 7, 4, 10, 6, 14, 1, 5, 1, 4, 2,
        11,
    ];
    lp.a_matrix_.value_ = vec![
        8.528, 12.0, 6.0, 10.0, 10.0, 6.0, -5.0, -9.0, -9.0, 0.07, -0.003, -2.0, 10.0, 2.0, -8.701, 0.713,
        1.0, -6.0, -1.448, 0.008, -0.04, 5.0, 12.0, 7.0, 1.0, 9.0, 5.185, 11.0, 0.02, -10.0, 4.0, 0.09,
    ];
    check_optimum_of_presolve(&lp, 6198.0, false, 1e-6, false);
}

#[test]
fn side_of_presolved_row_needs_room() {
    // min 16 w,  -650 a + 0.001 x = -629199.1952,  4 x - y = 3125.2
    // -10 b - 2 y + 3.184 w = -3743.9904,  8 w + 9 c >= 52.67
    // -3 x + 0.007 w - 0.776 c >= -2415.9212
    // The optimum is 70.4, with a = 968, x = 804.8, y = 94, b = 357, w = 4.4 and
    // c = 2. The last row holds with equality there. Each equation gives another
    // column its value, so the rounding error of the first side grows on the way
    // to that row, and is more than the tolerance there. The search took the side
    // for exact and cut the optimum off, which became 120.65
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    // a, b, x, y, w, c
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 16.0, 0.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1000.0, 1000.0, 1000.0, 100.0, 10.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    for col in [0, 1, 5] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![-629199.1952, 3125.2, -3743.9904, 52.67, -2415.9212];
    lp.row_upper_ = vec![-629199.1952, 3125.2, -3743.9904, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 7, 9, 12];
    lp.a_matrix_.index_ = vec![0, 2, 2, 3, 1, 3, 4, 4, 5, 2, 4, 5];
    lp.a_matrix_.value_ = vec![-650.0, 0.001, 4.0, -1.0, -10.0, -2.0, 3.184, 8.0, 9.0, -3.0, 0.007, -0.776];
    for presolve in [kHighsOnString, kHighsOffString] {
        check_optimum(&lp, presolve, 70.4, false, 1e-4, false);
    }

    // min 6 w,  -10 a - 0.001 x = -4030.1595,  -60 x - 3 y = -10817.4
    // 7 c - 830 y + 1.706 z = -344588.323,  7 b - 570 z - 8 w = -2634.6
    // -0.52 d - 11 w + 2 e = -100.9
    // The optimum is 52.2, with a = 403, x = 159.5, y = 415.8, c = 74, z = 4.5,
    // b = 0, w = 8.7, d = 10 and e = 0. It became 55.04
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    // a, b, c, d, x, y, z, w, e
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0];
    lp.col_lower_ = vec![0.0; 9];
    lp.col_upper_ = vec![1000.0, 1.0, 100.0, 10.0, 1000.0, 1000.0, 10.0, 10.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    for col in [4, 5, 6, 7] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-4030.1595, -10817.4, -344588.323, -2634.6, -100.9];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 2, 4, 7, 10, 13];
    lp.a_matrix_.index_ = vec![0, 4, 4, 5, 2, 5, 6, 1, 6, 7, 3, 7, 8];
    lp.a_matrix_.value_ = vec![-10.0, -0.001, -60.0, -3.0, 7.0, -830.0, 1.706, 7.0, -570.0, -8.0, -0.52, -11.0, 2.0];
    check_optimum(&lp, kHighsOnString, 52.2, false, 1e-4, false);

    // min a + b - x - y,  -5e-7 x + 0.000600002 y = 0.019796066
    // 3e-8 a + 240 b - 3e-8 x >= 11564337600.00000027
    // The optimum is -15951815282, with a = -15999999983, b = 48184742, x = 8 and
    // y = 33. The side of the last row is 1.2e10, and 1e-15 of it is a room of
    // 1e-5. The search used it, the original model refused the solution, and the
    // MIP was solved a second time
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0, -1.0, -1.0];
    lp.col_lower_ = vec![-kHighsInf, 48184738.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 48184742.0, 70.0, 33.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.019796066, 11564337600.00000027];
    lp.row_upper_ = vec![0.019796066, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![2, 3, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-5e-7, 0.000600002, 3e-8, 240.0, -3e-8];
    check_optimum(&lp, kHighsOnString, -15951815282.0, false, 1e4, false);
}

#[test]
fn singleton_row_with_side_error_above_a_unit() {
    // min 14 w,  4 a + 0.003 v = 2468.1509,  200 v + 0.28 x = 10081.364
    // -5 x + 0.007 y = -381.1213,  -810 y + 11 z = -43726.4
    // 570 z + 6 w >= 4956,  9 <= w <= 10
    // The optimum is 126, with a = 617, v = 50.3, x = 76.3, y = 54.1, z = 8.6 and
    // w = 9. Each equation gives another column its value, and that leaves a row
    // in w alone, whose side is off by more than one unit in the bound of w.
    // Presolve only had room for a hundredth of a unit and rounded the bound up,
    // and the optimum became 140
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    // a, v, x, y, z, w
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 14.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 9.0];
    lp.col_upper_ = vec![1000.0, 100.0, 100.0, 100.0, 10.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[5] = HighsVarType::kInteger;
    lp.row_lower_ = vec![2468.1509, 10081.364, -381.1213, -43726.4, 4956.0];
    lp.row_upper_ = vec![2468.1509, 10081.364, -381.1213, -43726.4, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5];
    lp.a_matrix_.value_ = vec![4.0, 0.003, 200.0, 0.28, -5.0, 0.007, -810.0, 11.0, 570.0, 6.0];
    check_optimum_of_presolve(&lp, 126.0, false, 1e-6, false);

    // 570 z + w >= 4956 and w >= 54. The room is now more than ten units, and
    // the row must not take w back below the bound that it has
    lp.a_matrix_.value_[9] = 1.0;
    lp.col_lower_[5] = 54.0;
    lp.col_upper_[5] = 10000.0;
    check_optimum(&lp, kHighsOnString, 756.0, false, 1e-6, false);

    // max or min x,  2^-21 x + 3 y = 3e9 + 2^-21 k,  2 y = 2e9
    // 0 <= x <= 100 integer, with k = 99 or 1. That leaves a row in x alone. With
    // such a coefficient the feasibility tolerance alone gives room for more than
    // a unit of x, but it must not take x past the bound that it has. HiGHS would
    // solve the MIP again. The optima are 100 and 0 within the tolerance
    let small = 2.0_f64.powi(-21);
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![100.0, 4e9];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![0, 1, 1];
    lp.a_matrix_.value_ = vec![small, 3.0, 2.0];
    for maximize in [true, false] {
        lp.sense_ = if maximize { ObjSense::kMaximize } else { ObjSense::kMinimize };
        lp.row_lower_ = vec![3e9 + small * (if maximize { 99 } else { 1 }) as f64, 2e9];
        lp.row_upper_ = lp.row_lower_.clone();
        check_optimum(&lp, kHighsOnString, if maximize { 100.0 } else { 0.0 }, false, 1e-6, false);
    }

    // min 28 z,  -67389.261 f + 0.002 x + 81 y = -4891111024.3641
    // 10 x + 0.0092 z >= 79.5,  f = 72580, y and z integer
    // The optimum is 0, with x = 7.95, y = 19 and z = 0. Presolve takes f out of
    // the first row. The side left has the rounding error of 4.9e9, and x gets
    // that error divided by 0.002. The second row then said z >= 0.7. With room
    // for half a unit only, z became 1
    lp.sense_ = ObjSense::kMinimize;
    lp.num_col_ = 4;
    // f, x, z, y
    lp.col_cost_ = vec![0.0, 0.0, 28.0, 0.0];
    lp.col_lower_ = vec![72580.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![72580.0, 10.0, 1.0, 40.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-4891111024.3641, 79.5];
    lp.row_upper_ = vec![-4891111024.3641, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 2];
    lp.a_matrix_.value_ = vec![-67389.261, 0.002, 81.0, 10.0, 0.0092];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn large_terms_that_cancel() {
    // Only small coefficients are left in a row once its large terms cancel. The
    // rounding error of the large ones stays, and a small coefficient magnifies
    // it. Presolve looked for that error in the sides and the activity of the
    // row, which are small
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // min 0,  -220000.000003 x + 0.000003 y + 2 w = 0,  2 z + 9 w >= 990010
    // x = 1, y = 1, z = 5 and w = 110000 is feasible. HiGHS returned infeasible:
    // the first row gives y >= 1.000005 as doubles
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    // x, y, z, w
    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0, 1.0, 6.0, 110000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![0.0, 990010.0];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 3, 2, 3];
    lp.a_matrix_.value_ = vec![-220000.000003, 0.000003, 2.0, 2.0, 9.0];
    check_optimum(&lp, kHighsOnString, 0.0, false, 1e-6, false);

    // min 6 z,  5.68e-9 x + 4 z = 54.528,  9.6e9 y - x >= 0
    // The optimum is 0, with x = 9.6e9 and y = 1. In terms of y and z the second
    // row is 9.6e9 y + 4 / 5.68e-9 z >= 9.6e9, and y = 1 misses it by a rounding
    // error. HiGHS returned 6
    lp.num_col_ = 3;
    // x, y, z
    lp.col_cost_ = vec![0.0, 0.0, 6.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![9.6e9, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![54.528, 0.0];
    lp.row_upper_ = vec![54.528, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1];
    lp.a_matrix_.value_ = vec![5.68e-9, 4.0, -1.0, 9.6e9];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn coefficient_left_by_substitution() {
    // A substitution would leave a coefficient that is the small difference of two
    // large ones, with their rounding error. The row that is left has another
    // coefficient of that size, so the error took the bound of its column past an
    // integer. Presolve must not do such a substitution
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.num_row_ = 1;

    // min -2 x,  1500000.000001 x - 0.000001 y - 2 z = 0
    // The optimum is -2, with x = 1, y = 1 and z = 750000. It was 0. Probing finds
    // that z is a multiple of x
    lp.num_col_ = 3;
    lp.col_cost_ = vec![-2.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 1.0, 800000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![1500000.000001, -0.000001, -2.0];
    check_optimum_of_presolve(&lp, -2.0, false, 1e-6, false);

    // min -z,  3 y - 276270 z = 0,  0.000004 x - 4 y + 368360.000004 z = 0.000004
    // The optimum is -1, with x = 0, y = 92090 and z = 1. It was 0. Here the first
    // row gives the substitution of y
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, -1.0];
    lp.col_upper_ = vec![1.0, 400000.0, 1.0];
    lp.row_lower_ = vec![0.0, 0.000004];
    lp.row_upper_ = vec![0.0, 0.000004];
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![3.0, -276270.0, 0.000004, -4.0, 368360.000004];
    check_optimum_of_presolve(&lp, -1.0, false, 1e-6, false);
}

#[test]
fn sparsify_large_side() {
    // min 7 b + 3 c
    //           1.7 b         - 8.5 d            + 1e7 z =  4.16e12
    // -7e5 a +      b - 7e5 c -   5 d - 0.7291 y +     z = -284003.28095
    //    2 a +    2 b                 +   1.23 y        <=  7.535
    // with a, b, c and d binary. The optimum is 0, with a = 1, y = 4.5 and
    // z = 416000. Presolve subtracted a multiple of the first row from the second
    // one to cancel b and d. The side of the second row became -2.4e12, where
    // doubles are 4.9e-4 apart. y could then not be 4.5, and the optimum became 3
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    // a, b, c, d, y, z
    lp.col_cost_ = vec![0.0, 7.0, 3.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 3.5, 415999.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 5.5, 416001.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![4.16e12, -284003.28095, -kHighsInf];
    lp.row_upper_ = vec![4.16e12, -284003.28095, 7.535];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 9, 12];
    lp.a_matrix_.index_ = vec![1, 3, 5, 0, 1, 2, 3, 4, 5, 0, 1, 4];
    lp.a_matrix_.value_ = vec![1.7, -8.5, 1e7, -7e5, 1.0, -7e5, -5.0, -0.7291, 1.0, 2.0, 2.0, 1.23];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn sparsify_magnifies_side_error() {
    // min 6 x + 3 z + 12 w
    // -4 x    -    0.00366 y +     20 z +      4 w  = -1846.09302
    // 70.302 x + 0.06436608 y - 351.76 z - 70.352 w <= 32466.05765376
    // -5 x                              +      3 w <= 2
    // The optimum is 0, with y = 504397. Presolve added 17.588 times the first
    // row to the second one to cancel z and w. That left -0.05 x - 6e-6 y on the
    // left. The sides, which are 32000 in size, almost cancelled as well, and
    // their rounding error was more than 1e-6 of a unit of y. The bound of y was
    // rounded to 504398, and the optimum became 18.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![6.0, 0.0, 3.0, 12.0];
    lp.col_lower_ = vec![0.0, 503851.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 504943.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-1846.09302, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-1846.09302, 32466.05765376, 2.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 3];
    lp.a_matrix_.value_ = vec![-4.0, -0.00366, 20.0, 4.0, 70.302, 0.06436608, -351.76, -70.352, -5.0, 3.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn sparsify_magnifies_side_error_of_equation() {
    // min a + b + c + d + z
    // a - 2 b - 5 c + 6 d + 52196.861 f + 86904.825 g = 139101.686
    // -17.12 (a - 2 b - 5 c + 6 d) - 5.97e-5 y - 1.984 z <= -43.0308645
    // y - 9030 b + 3574 d <= 720785
    // f and g are fixed at 1. The optimum is 0, with y = 720785. Without f and g
    // the side of the equation is 0, but -1.5e-11 in doubles. Presolve added the
    // equation 17.12 times to the second row, which holds y with a small
    // coefficient that the equation lacks. That error was more than 1e-6 of a
    // unit of y. The bound of y was rounded to 720786, and the optimum became 1.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 3;
    // a, y, b, c, d, z, f, g
    lp.col_cost_ = vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 704035.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    lp.col_upper_ = vec![1.0, 737535.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![139101.686, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![139101.686, -43.0308645, 720785.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 12, 15];
    lp.a_matrix_.index_ = vec![0, 2, 3, 4, 6, 7, 0, 1, 2, 3, 4, 5, 1, 2, 4];
    lp.a_matrix_.value_ = vec![
        1.0, -2.0, -5.0, 6.0, 52196.861, 86904.825, -17.12, -0.0000597, 34.24, 85.6, -102.72, -1.984, 1.0,
        -9030.0, 3574.0,
    ];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min 3 z - 3 y
    // 3.93748 a + 1.65004 x - 10.5 y + 55.49994 z = -2678462.73666
    // 18.3750006 a + 7.7 x - 49 y + 259.0000006 z = -12499492.774994
    // The optimum is -765384, with a = 3, x = 33, y = 255135 and z = 7. The
    // second row is almost 14 / 3 times the first one. Subtracting that leaves
    // small coefficients and a side with the rounding error of 1.2e7, and HiGHS
    // returned infeasible
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    // a, x, y, z
    lp.col_cost_ = vec![0.0, 0.0, -3.0, 3.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![10.0, 100.0, 1000000.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-12499492.774994, -2678462.73666];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 4, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![18.3750006, 7.7, -49.0, 259.0000006, 3.93748, 1.65004, -10.5, 55.49994];
    check_optimum_of_presolve(&lp, -765384.0, false, 1e-6, false);
}

#[test]
fn sparsify_magnifies_side_error_in_probing() {
    // min -y
    // -5 a + 9 b - 8 c - d + 89431.278 f + 28928.829 g = 118360.107
    // -34.184 (-5 a + 9 b - 8 c - d) - 7.14e-6 y - 1.982 e <= -1.17104568
    // y - 41964 c + 95105 d + 21687 e <= 164012,  17 b + 12 c + 26 h - 9 k <= 31
    // f and g are fixed at 1. The optimum is -164012. As in the case above,
    // presolve added a multiple of the equation to the second row, and the error
    // of its side was more than 1e-6 of a unit of y. Probing then lost all points
    // with e = 0, and the optimum became -142325
    let mut lp = HighsLp::default();
    lp.num_col_ = 10;
    lp.num_row_ = 4;
    // y, a, b, c, d, e, f, g, h, k
    lp.col_cost_ = vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![65973.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    lp.col_upper_ = vec![262051.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 10];
    lp.row_lower_ = vec![118360.107, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![118360.107, -1.17104568, 164012.0, 31.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 12, 16, 20];
    lp.a_matrix_.index_ = vec![1, 2, 3, 4, 6, 7, 0, 1, 2, 3, 4, 5, 0, 3, 4, 5, 2, 3, 8, 9];
    lp.a_matrix_.value_ = vec![
        -5.0, 9.0, -8.0, -1.0, 89431.278, 28928.829, -7.14e-6, 170.92, -307.656, 273.472, 34.184, -1.982, 1.0,
        -41964.0, 95105.0, 21687.0, 17.0, 12.0, 26.0, -9.0,
    ];
    check_optimum_of_presolve(&lp, -164012.0, false, 1e-6, false);
}

#[test]
fn sparsify_rounding_error_of_large_coefficients() {
    // min e,  932535.722 a + 1865071.722 b + 0.278 c + 1865072 d - 0.1 e
    //         = 2040016.122
    // 37301440.278 a + 74602880 b + 0.278 c + 74602880 d - 4 e <= 81600656.556
    // -9325360 a - 18650720 b - 18650720 d + e = -20400164
    // a, b, c, d binary,  e <= 19210241 integer
    // The optimum is 7575916 with a = b = c = 1 and d = 0. Probing turns the
    // first and the last row into multiples of a + b - c = 1. Rounded, one
    // cancels the other in units of 18650720, but not in the units of the model.
    // Sparsify tested the first and did the second, which left coefficients
    // of 3.7e-9 with a side of 2.7e-9, and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 19210241.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![2040016.122, -kHighsInf, -20400164.0];
    lp.row_upper_ = vec![2040016.122, 81600656.556, -20400164.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 14];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 3, 4];
    lp.a_matrix_.value_ = vec![
        932535.722, 1865071.722, 0.278, 1865072.0, -0.1, 37301440.278, 74602880.0, 0.278, 74602880.0, -4.0,
        -9325360.0, -18650720.0, -18650720.0, 1.0,
    ];
    check_optimum_of_presolve(&lp, 7575916.0, false, 1e-6, false);
}

#[test]
fn sparsify_magnifies_dropped_term() {
    // min -y,  -147199999.999998 x - 0.000002 y + 4 z >= 147200000
    // z - 36800000 x = 36800000,  x and y binary,  z <= 73600000 integer
    // The rows say y <= x, so the optimum is -1. Presolve took 4 times the
    // equation from the first row. That left 5e-14 z, which was dropped although
    // it is worth twice the coefficient of y, and y was fixed at 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, -1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 73600000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![147200000.0, 36800000.0];
    lp.row_upper_ = vec![kHighsInf, 36800000.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![-147199999.999998, -0.000002, 4.0, -36800000.0, 1.0];
    check_optimum_of_presolve(&lp, -1.0, false, 1e-6, false);
}

#[test]
fn clique_of_row_within_tolerance() {
    // min -2 x + 9 y + 8 z
    //  2 u x - (3 + 0.7 u) y +     (1 + 1.7 u) z <= -3 - 0.7 u
    // -4 u x + (6 + 1.4 u) y -     (2 + 2.4 u) z  =  6 + 1.4 u
    // x <= 1, y <= 2, z <= 3, all integer. The optimum is 9 at y = 1. Within the
    // feasibility tolerance x can also be 1, which gives 7. Probing derived x = 0
    // from the small coefficients of x and stored it as a clique. Presolve then
    // removed both rows as redundant within the tolerance and fixed x at 1. The
    // clique moved y to 2, and the optimum became 40.
    for u in [1e-9, 1e-7] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![-2.0, 9.0, 8.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0];
        lp.col_upper_ = vec![1.0, 2.0, 3.0];
        lp.integrality_ = vec![HighsVarType::kInteger; 3];
        lp.row_lower_ = vec![-kHighsInf, 6.0 + 1.4 * u];
        lp.row_upper_ = vec![-3.0 - 0.7 * u, 6.0 + 1.4 * u];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 3, 6];
        lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
        lp.a_matrix_.value_ = vec![2.0 * u, -3.0 - 0.7 * u, 1.0 + 1.7 * u, -4.0 * u, 6.0 + 1.4 * u, -2.0 - 2.4 * u];
        for presolve in [kHighsOnString, kHighsOffString] {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
            assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!(h.get_info().mip_solved_again == 0);
            assert!(h.get_info().objective_function_value > 7.0 - 1e-4);
            assert!(h.get_info().objective_function_value < 9.0 + 1e-4);
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn clique_through_continuous_column() {
    // Rows with small coefficients that points miss by less than the feasibility
    // tolerance. A continuous column carries such a miss on to an integer column.
    // Presolve stored the clique or variable bound that follows and removed the
    // row as redundant. What it had stored then cut off the optimum
    let mut check = |lp: &HighsLp, relaxed: f64, optimum: f64| {
        for presolve in [kHighsOnString, kHighsOffString] {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
            assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!(h.get_info().objective_function_value > relaxed - 1e-6);
            assert!(h.get_info().objective_function_value < optimum + 1e-6);
        }
    };

    // Probing, min -4 a - b
    // b >= 0,  1.0107e-6 b - 5.51e-8 y <= 0,  2 a + 0.1034482758 y <= 3
    // The optimum is -4, or -5 within the tolerance. It used to be -1
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-4.0, -1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 29.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.0, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5];
    lp.a_matrix_.index_ = vec![1, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0107e-6, -5.51e-8, 2.0, 0.1034482758];
    check(&lp, -5.0, -4.0);

    // Enumeration, min -a - 9 i - 7 b
    // 1.0211e-6 a + 4.15e-8 i + 7.6e-8 y <= 1.9e-6,  -2 i + 0.12 y >= 0,
    // b + 0.04 y <= 1,  b - 0.08 y <= 0.5,  6 a - 3 i + 8 b <= 7
    // The optimum is -9, or -10 within the tolerance. It used to be -1
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![-1.0, -9.0, -7.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 3.0, 1.0, 25.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-1.9e-6, 0.0, -1.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 0.5, 7.0];
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 9, 12];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 3, 2, 3, 2, 3, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-1.0211e-6, -4.15e-8, -7.6e-8, -2.0, 0.12, -1.0, -0.04, 1.0, -0.08, 6.0, -3.0, 8.0];
    check(&lp, -10.0, -9.0);

    // Variable bound of a row, min -a - b - c + y
    // 5e-7 c + 0.3 w - 2e-5 y <= 0,  a + y <= 1,  b <= 2 y,  c + y <= 1
    // The first row gives y >= 0.025 c, which was merged into another row after
    // the first one was removed. The optimum is -1, or -2 within the tolerance.
    // It used to be -0.5
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-1.0, -1.0, -1.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 2.0, 1e5];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_.push(HighsVarType::kContinuous);
    lp.row_lower_ = vec![-kHighsInf, -2.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, kHighsInf, kHighsInf, 1.0];
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 9];
    lp.a_matrix_.index_ = vec![2, 3, 4, 0, 4, 1, 4, 2, 4];
    lp.a_matrix_.value_ = vec![5e-7, 0.3, -2e-5, -2.0, -2.0, -1.0, 2.0, 1.0, 1.0];
    check(&lp, -2.0, -1.0);
}

#[test]
fn clique_outlives_scaled_row() {
    // The first row has coefficients of about one for the binary columns and of
    // 9e7 for a continuous column. Probing found cliques in it, and presolve then
    // scaled it down by 2^26. After a restart it was removed as redundant, since
    // no point missed it by more than 1e-6 any more, which is 67 in the row of
    // the model. The cliques stayed and cut off the optimum
    let mut check = |lp: &HighsLp, random_seed: i32, optimum: f64| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("random_seed", random_seed) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-4);
    };
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kColwise;

    // The optima were computed in rational arithmetic
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![3.0, 0.0, -1.0, -5.0, 0.0, -1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.25, 859.25];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.250000001, 1720.25];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![-112769926.2613540012, -kHighsInf, 11720265.75, 97611211.5554228956];
    lp.row_upper_ = vec![kHighsInf, 46574607.1397576984, kHighsInf, 97611211.5554228956];
    lp.a_matrix_.start_ = vec![0, 3, 5, 8, 10, 12, 14, 16];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 3, 0, 1, 3, 0, 1, 0, 2, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        -1.5, -7000.0, -1.0, -8370.0, 93768500.0, -1.0, 8000.0, 0.0000228, -1.0, 5000.0, -0.5, 0.5,
        -90215939.0, 37265000.0, 9089.0, 2980.0,
    ];
    for seed in 0..3 {
        check(&lp, seed, -1292.7508575);
    }

    // Here it is the second row, and only few seeds lead to the restart
    lp.num_col_ = 15;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![3.91, 3.0, 6.0, 0.0, -7.0, -2.0, -5.0, 8.01, -5.0, 0.0, -5.98, 0.0, -8.0, -2.12, 6.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, -1.0, 1.25, -2.75, 1.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 1.250000001, 1720.25, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![-kHighsInf, -112769925.6184968584, -kHighsInf, 11720266.8055555555, 97611212.5554228956];
    lp.row_upper_ = vec![-80104328528.4076665333, kHighsInf, 46574411.1397576984, kHighsInf, 97611212.5554228956];
    lp.a_matrix_.start_ = vec![0, 3, 7, 11, 15, 16, 20, 21, 23, 26, 28, 29, 32, 34, 37, 37];
    lp.a_matrix_.index_ = vec![
        0, 2, 4, 1, 2, 3, 4, 0, 1, 2, 4, 1, 2, 3, 4, 0, 0, 1, 2, 4, 3, 2, 3, 0, 1, 2, 2, 3, 4, 0, 1, 3, 1, 2,
        0, 3, 4,
    ];
    lp.a_matrix_.value_ = vec![
        -0.3333333333, -8975.0, 1.0, -1.5, -7419.0, 1.25, -1.0, 0.6666666666, 0.1428571428, 5288.0, -1.0,
        0.1111111111, -8372.0, 0.5555555555, 93768501.5554, 0.4, -0.3333333333, -1.0, 8456.0, 0.0000228, 1.0,
        -5484.0, 0.5555555555, -2.0, -1.0, 4826.0, 6622.0, -0.6, -2.0, -1.0, -0.5, 0.5, -90215938.9476,
        37265396.8969, -62161238.4158, 9089.0, 2980.0,
    ];
    for seed in [0, 191, 196] {
        check(&lp, seed, -2745.76);
    }
}

#[test]
fn merge_nearly_parallel() {
    // Presolve merged two columns or two rows whose coefficients differ by less
    // than 1e-9. The merged row missed by that much, a later step divided the
    // miss by a small coefficient, and both models ended as infeasible.
    let mut lp = HighsLp::default();
    let mut check_range = |lower: f64, upper: f64, lp: &mut HighsLp| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
        lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        for presolve in [kHighsOnString, kHighsOffString] {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
            assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!(h.get_info().mip_solved_again == 0);
            assert!(h.get_info().objective_function_value > lower - 1e-4);
            assert!(h.get_info().objective_function_value < upper + 1e-4);
            Highs::reset_thread_scheduler(true);
        }
    };

    // the first and the last column. The optimum is 9
    lp.col_cost_ = vec![6.0, 9.0, 3.0, 6.0];
    lp.col_upper_ = vec![3.0, 1.0, 4.0, 4.0];
    lp.row_lower_ = vec![19.0000000008];
    lp.row_upper_ = vec![19.0000000008];
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![15.0000000001, -1e-7, 4.0, 15.0000000008];
    check_range(9.0, 9.0, &mut lp);

    // the two rows. The optimum is 60, or 29 within the feasibility tolerance
    lp.col_cost_ = vec![6.0, 7.0, 9.0, 8.0];
    lp.col_upper_ = vec![3.0, 2.0, 3.0, 3.0];
    lp.row_lower_ = vec![33.0000002988, 99.0000008984];
    lp.row_upper_ = vec![kHighsInf, 99.0000008984];
    lp.a_matrix_.start_ = vec![0, 4, 8];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        9e-7, 15.9999999991, 0.9999992, 13.9999999997, 2.7e-6, 47.9999999973, 2.9999976, 42.0000000011,
    ];
    check_range(29.0, 60.0, &mut lp);
}

#[test]
fn mip_aggregated_row_drops_small_coefficient() {
    // Aggregated rows lose coefficients whose terms are at most 1e-9. The cuts
    // from them used to allow nothing for that, and one removed the optimum 50.
    // It used to end at 52, depending on the seed
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![9.0, 8.0, 2.0, 4.0, 2.0, 5.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![4.0, 3.0, 3.0, 4.0, 2.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.row_lower_ = vec![32.9999949967, 12.2450000049, -kHighsInf, 50.9999980131, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, -4.875, kHighsInf, -3.4099960003];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 11, 15, 21];
    lp.a_matrix_.index_ = vec![0, 2, 3, 5, 2, 3, 4, 5, 0, 4, 5, 0, 1, 3, 5, 0, 1, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![
        7.9999999993, 2.0, 0.9999999993, 3.0000000002, 5.9999999987, 3.0000000031, 2.3699999993, 9.0000000051,
        -5.5000099998, -7.999998, 3.1250000003, 6.000000001, 6.0, 7.5000010037, 4.9999980021, -7.7500000008,
        3.9999999994, 5.17, -2.9999990005, 9.0000009993, -5.749999994,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    Highs::reset_thread_scheduler(true);
    h.set_option_value("threads", 1);
    h.set_option_value("presolve", kHighsOffString);
    for seed in 0..10 {
        h.clear_solver();
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 50.0).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_propagate_slightly_violated_cut() {
    // The only feasible point is (2, 0, 2, 1, 2, 1). A conflict cut misses it by
    // 3.4e-7, and its coefficient for the second column is 0.113. Propagating the
    // cut used to give x1 >= 3e-6, and so x1 >= 1, and the model was called
    // infeasible, depending on the seed
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, 3.0, 3.0, 3.0, 2.0, 4.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![2.0, 4.0, 3.0, 3.0, 4.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.row_lower_ = vec![-kHighsInf, 18.1600240104, 27.9299919935, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![25.5799910019, kHighsInf, kHighsInf, 18.1599980028, 39.4200020188];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 11, 16, 21, 25];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 0, 1, 3, 4, 5, 0, 1, 2, 4, 5, 0, 1, 3, 4, 5, 0, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        8.980000007, -1.875002, 6.8199999999, 7.809998989, -7.125, 0.4199919991, 6.3500000001, 8.7599820024,
        15.6199999998, -5.499987999, 0.8400000084, 8.9999959998, 17.5199660008, 1.0, 5.75, 4.6799999999, 6.35,
        8.7599820005, 15.6199979996, -5.4999999982, 0.8399999996, 17.9600010059, -8.06, 15.620000007, 2.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    Highs::reset_thread_scheduler(true);
    h.set_option_value("threads", 1);
    h.set_option_value("presolve", kHighsOffString);
    for seed in 0..10 {
        h.clear_solver();
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 19.0).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_bound_rounding_error_small_coefficient() {
    // Presolve leaves 9.0000000007 x + 1.0000018590972104e-09 y >= 9.0000000007
    // with a side that is a rounding error of 1.8e-15 above the coefficient of x.
    // With x = 1 it used to conclude y >= 1.8e-6, which it rounded to 1, and
    // ended at 28
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![7.0, 3.0, 5.0, 8.0, 7.0, 2.0, 3.0, 5.0, 4.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.row_lower_ = vec![5.0, 37.9999980071, 32.999994025, 2.9999950008, 10.0000000006];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 11, 14, 19, 23];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 6, 8, 4, 5, 6, 7, 8, 6, 7, 8, 2, 3, 4, 6, 7, 0, 2, 4, 7];
    lp.a_matrix_.value_ = vec![
        9.000005, -9.0, 9.0, 9.0, 5.0, 4.0, 8.9999999997, 9.0000000007, 5.000000007, 5.999998, 2.0,
        15.000000021, 17.999994004, 6.0, 7.0, 3.0, 4.0, -1.0, -3.9999999992, -8.0000000009, 4.0, 1.0000000003,
        9.0,
    ];
    check_optimum_of_presolve(&lp, 24.0, false, 1e-6, false);
}

#[test]
fn mip_integral_row_side_rounding() {
    // The equation has the coefficient 8.0000000005 and the side 39.0000000015.
    // The MIP setup used to round the side to 39 and to keep the coefficient. The
    // root LP then had no feasible point by 1.5e-9, and LP presolve, which
    // divides that by 5e-6, called it infeasible. The search ended at 18
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![2.0, 2.0, 1.0, 7.0, 5.0, 1.0, 8.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![4.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![14.0, 39.0000000015, 5.000005, 7.000015, 39.0000050015];
    lp.row_upper_ = vec![kHighsInf, 39.0000000015, kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 9, 12, 15, 19];
    lp.a_matrix_.index_ = vec![0, 3, 4, 5, 6, 0, 2, 5, 6, 1, 4, 6, 0, 1, 4, 0, 2, 5, 6];
    lp.a_matrix_.value_ = vec![
        8.0, 3.0, 5.0, 8.0, -3.0000000003, 7.0, 8.0000000005, 8.0, 3.0, 5.000005, 8.9999999993, 7.0, -8.0,
        15.000015, 26.9999999979, 7.0, 8.0000000005, 8.000005, 3.0000000009,
    ];
    check_optimum_of_presolve(&lp, 8.0, false, 1e-6, false);
}

#[test]
fn variable_bound_cut_removes_optimum() {
    // Columns 3 and 5 have no upper bound and get the bounds x3 >= 10/3 x6 and
    // x5 >= 10 x7. A cut that took x3 - 10/3 x6 for an integer removed the
    // optimum, 25, and the solve ended at 26. Probing hides this, since it finds
    // x3 >= 4 x6 and that replaces the fractional bound.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![0.0, 4.0, 0.0, 3.0, 0.0, 5.0, -9.0, -32.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![kHighsInf; 6];
    lp.col_upper_.resize(8, 1.0);
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![0.0, 0.0, 10.0];
    lp.row_lower_.resize(9, -kHighsInf);
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18];
    lp.a_matrix_.index_ = vec![3, 6, 5, 7, 0, 2, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0];
    lp.a_matrix_.value_ = vec![
        3.0, -10.0, 1.0, -10.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("presolve_rule_off", 1 << kPresolveRuleProbing) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 25.0).abs() < 1e-5);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_start_with_integral_objective() {
    // Cover three rows with as few columns as possible. The LP needs 4.3, so a
    // start with 5 columns is optimal as soon as the LP is solved. HiGHS used to
    // take the start before it knew that the objective is integral. The cutoff
    // was then 5 - 1e-6 instead of 4, and it took 16 nodes to reach it
    let mut lp = HighsLp::default();
    lp.num_col_ = 14;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0; 14];
    lp.col_lower_ = vec![0.0; 14];
    lp.col_upper_ = vec![1.0; 14];
    lp.integrality_ = vec![HighsVarType::kInteger; 14];
    lp.row_lower_ = vec![128.0, 102.0, 140.0];
    lp.row_upper_ = vec![kHighsInf; 3];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 14, 28, 42];
    for row in 0..3 {
        for col in 0..14 {
            lp.a_matrix_.index_.push(col);
        }
    }
    lp.a_matrix_.value_ = vec![
        13.0, 9.0, 21.0, 12.0, 36.0, 33.0, 35.0, 29.0, 18.0, 11.0, 36.0, 6.0, 29.0, 32.0, 5.0, 33.0, 22.0,
        19.0, 11.0, 25.0, 6.0, 6.0, 6.0, 39.0, 5.0, 29.0, 18.0, 32.0, 6.0, 38.0, 19.0, 33.0, 36.0, 40.0, 19.0,
        27.0, 19.0, 19.0, 34.0, 23.0, 6.0, 31.0,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    let mut start = HighsSolution::default();
    start.col_value = vec![0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 5.0).abs() < 1e-6);
    assert!(h.get_info().mip_node_count <= 1);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equation_small_coefficient() {
    // min y - x,  1.4e-9 x + 0.001 y = 0.0020000014,  x binary,  y <= 4
    // Only x = 1 and y = 2 satisfy the equation. The ratio of the coefficients is
    // 714285.71. Presolve used to take it as an integer, because the row then
    // misses by less than 1e-9, and ended at 2 with x = 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![0.0020000014];
    lp.row_upper_ = vec![0.0020000014];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1.4e-9, 0.001];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);
}

#[test]
fn substitution_leaves_small_coefficient() {
    // min z + v + w
    // 2 x + y = 2
    // 4.0000000008 x + 2 y + 1e-4 z + 3 v + 5 w = 12.0002000008
    // x, v, w binary,  y <= 2,  z <= 4
    // The substitution of y leaves 8e-10 x in the second row. Presolve used to
    // drop that term. The row then asked for z >= 2.000008, which was rounded to
    // 3, and the model ended as infeasible. The only solution has x = 1, z = 2
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 2.0, 4.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![2.0, 12.0002000008];
    lp.row_upper_ = vec![2.0, 12.0002000008];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 7];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![2.0, 1.0, 4.0000000008, 2.0, 1e-4, 3.0, 5.0];
    check_optimum_of_presolve(&lp, 4.0, false, 1e-6, false);
}

#[test]
fn load_small_coefficient() {
    // min z + v + w,  8e-10 x + 1e-4 z + 3 v + 5 w = 8.0002000008
    // x, v, w binary,  z <= 4
    // The coefficient 8e-10 used to be dropped when the model was loaded. The row
    // then asked for z >= 2.000008, which was rounded to 3, and the model ended
    // as infeasible, also without presolve. The only solution has x = 1, z = 2
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0, 4.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![8.0002000008];
    lp.row_upper_ = vec![8.0002000008];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![8e-10, 1e-4, 3.0, 5.0];
    check_optimum_of_presolve(&lp, 4.0, false, 1e-6, false);

    // min x,  9 x + 2e-12 y + 1e-12 z = 9.0000000000028
    // x binary,  -16 <= y <= 1,  0 <= z <= 1
    // The solutions have x = 1, and y = 1 and z = 0.8 is one of them. The
    // coefficient 1e-12 used to be dropped when the model was loaded. Presolve
    // did not know, and scaled the row by 2^26, also if it was off. Without z,
    // the scaled row misses its side by 5.4e-5, and the model ended as infeasible
    lp.num_col_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, -16.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![9.0000000000028];
    lp.row_upper_ = vec![9.0000000000028];
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![9.0, 2e-12, 1e-12];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);
}

#[test]
fn lp_relaxation_small_coefficient() {
    // min z
    // 0.6 x + 0.3 y - 1e-10 z <= 1.4999999998
    // 2 x + y - 2 v >= 5
    // 20 x + 10 y + 5e-6 z + 5e-6 w + 14 v = 50.00002
    // x, w <= 2,  y, z <= 3,  v binary
    // The LP relaxation used to drop the coefficient -1e-10 that the MIP keeps.
    // Its first row then missed by 2e-10, which raised the bound on z from 2 to
    // 2.002, and the model ended at 3
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![2.0, 3.0, 3.0, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![-kHighsInf, 5.0, 50.00002];
    lp.row_upper_ = vec![1.4999999998, kHighsInf, 50.00002];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![0.6, 0.3, -1e-10, 2.0, 1.0, -2.0, 20.0, 10.0, 5e-6, 5e-6, 14.0];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn simple_probing_small_coefficient() {
    // min -x - z,  1e-5 x + 1.0001e-5 y + 1.5e-9 z = 1.00015e-5,  all binary
    // The only solution has x = z = 1. Presolve used to take the row as x + y = 1
    // with z free, because the row misses that by less than 1e-9, and ended at -1
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0, 0.0, -1.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0; 3];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![1.00015e-5];
    lp.row_upper_ = vec![1.00015e-5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![1e-5, 1.0001e-5, 1.5e-9];
    check_optimum_of_presolve(&lp, -2.0, false, 1e-6, false);
}

#[test]
fn scaled_side_rounding_error() {
    // min x + y + 3 z
    // w <= z,  2 x + y + 6 z >= 9,  1e-8 x + 1e-6 y + 70 w >= 70.00000101
    // x, y binary,  z, w <= 2
    // With w = 1 the last row asks for x = y = 1. Presolve scales what is left of
    // it by a large factor, and used to round the side past an integer because of
    // its rounding error. It then ended at 6
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 3.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0, 1.0, 2.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf, 9.0, 70.00000101];
    lp.row_upper_ = vec![0.0, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8];
    lp.a_matrix_.index_ = vec![2, 3, 0, 1, 2, 0, 1, 3];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 2.0, 1.0, 6.0, 1e-8, 1e-6, 70.0];
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);

    // min x,  90 z + 0.8 x = 9000.8,  2.83 a + b + 6000 x = 6000
    // a = b = 0,  x <= 500,  z <= 100,  a, b and z integer
    // The only solution is x = 1 and z = 100. Presolve substitutes x, which
    // leaves an error of 1.5e-8 in the side of the second row. A factor of 100
    // makes the coefficients integral. The side was then not integral within the
    // tolerance, and the model ended as infeasible
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_upper_ = vec![0.0, 0.0, 100.0, 500.0];
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![9000.8, 6000.0];
    lp.row_upper_ = vec![9000.8, 6000.0];
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![2, 3, 0, 1, 3];
    lp.a_matrix_.value_ = vec![90.0, 0.8, 2.83, 1.0, 6000.0];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);
}

#[test]
fn integral_row_side_rounding_error() {
    // min w,  0.7 x + 9000 y = 2475007,  7000 x - 7 u + d t + w = 70005
    // x <= 53,  y <= 930,  u <= 1,  t <= 3,  2 <= w <= 6,  all but x integer
    // The first row holds for x = 10 and y = 275 only, so w = 5 + 7 u - d t.
    // Presolve substitutes x, which leaves an error of 2e-6 in the side of the
    // second row. That is too much for the test whether the side of an integral
    // equation is integral, and the models ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 2.0];
    lp.col_upper_ = vec![53.0, 930.0, 1.0, 3.0, 6.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![2475007.0, 70005.0];
    lp.row_upper_ = vec![2475007.0, 70005.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 2, 3, 4];
    lp.a_matrix_.value_ = vec![0.7, 9000.0, 7000.0, -7.0, 2.0, 1.0];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);
    lp.a_matrix_.value_[4] = 2.5;
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);

    // min -b + 3 y,  5.649 a + 0.08 z - 8000 w = -71993.711
    // 2000 z + 0.5 b - 9 y <= 16000,  z <= 200,  w <= 10 integer,  a, b, y binary
    // The rows ask for a = 1, z = 8 and w = 9, which leaves 0.5 b <= 9 y.
    // Presolve substitutes z, with an error of 1e-7 in the side of the second
    // row, and the row became 0.5 b - 0.5000001 y <= -1e-7. That cuts off
    // b = y = 0, and the model ended at 2. The side must be rounded as in b <= y
    lp.col_cost_ = vec![0.0, 0.0, 0.0, -1.0, 3.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 200.0, 10.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-71993.711, -kHighsInf];
    lp.row_upper_ = vec![-71993.711, 16000.0];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 1, 3, 4];
    lp.a_matrix_.value_ = vec![5.649, 0.08, -8000.0, 2000.0, 0.5, -9.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min x - 2 y + 5 z,  1.75 x + 3.875 y - 16 z = 122500000000007.75
    // 12 x + 4 z <= 8.4e14,  7e13 <= x <= 7e13 + 5,  y <= 5,  z <= 2,  all
    // integer The only solution is x = 7e13, y = 2 and z = 0. The rounding error
    // of such a side can be more than 0.5. If presolve allowed for all of it,
    // rounding both sides would make a range of the equation, and presolve would
    // not end
    lp.num_col_ = 3;
    lp.col_cost_ = vec![1.0, -2.0, 5.0];
    lp.col_lower_ = vec![7e13, 0.0, 0.0];
    lp.col_upper_ = vec![7e13 + 5.0, 5.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![122500000000007.75, -kHighsInf];
    lp.row_upper_ = vec![122500000000007.75, 8.4e14];
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.75, 3.875, -16.0, 12.0, 4.0];
    check_optimum_of_presolve(&lp, 7e13 - 4.0, false, 1e-6, false);
}

#[test]
fn row_missed_by_rounding_error() {
    // min c p + d q,  0.7 x + 9000 y = 2475007,  7000 x + p + q = 70005
    // x <= 53,  y <= 930 integer
    // The first row holds for x = 10 and y = 275 only, so p + q = 5. Presolve
    // substitutes x, and then asks for p + q = 5.000004, because the side of the
    // second row was 2.5e10. No test may take that error for a violated row
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.row_lower_ = vec![2475007.0, 70005.0];
    lp.row_upper_ = vec![2475007.0, 70005.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 2, 3];
    lp.a_matrix_.value_ = vec![0.7, 9000.0, 7000.0, 1.0, 1.0];
    let integer = HighsVarType::kInteger;
    let continuous = HighsVarType::kContinuous;

    // p <= 6 integer and q = 0. It used to end as infeasible, like the next two
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![53.0, 930.0, 6.0, 0.0];
    lp.integrality_ = vec![continuous, integer, integer, integer];
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);
    // p <= 5 continuous and q = 0
    lp.col_upper_[2] = 5.0;
    lp.integrality_[2] = continuous;
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);
    // p <= 4 and q <= 1 continuous. Presolve gives p >= 4.000004 room for the
    // error of the side. That is more than the tolerance, so the point that it
    // ends at misses the row, and the model is solved again
    lp.col_upper_ = vec![53.0, 930.0, 4.0, 1.0];
    lp.integrality_[3] = continuous;
    check_optimum_of_presolve(&lp, 4.0, true, 1e-6, false);

    // p <= 5 continuous and q binary with a cost of 10. Presolve used to fix q at
    // 1, because q = 0 leaves p = 5.000004, and ended at 10
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 10.0];
    lp.col_upper_ = vec![53.0, 930.0, 5.0, 1.0];
    lp.integrality_[3] = integer;
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // p <= 5 integer and q <= 3 continuous. Presolve used to round the bound
    // p >= 2.000004 up to 3
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0];
    lp.col_upper_ = vec![53.0, 930.0, 5.0, 3.0];
    lp.integrality_ = vec![continuous, integer, integer, continuous];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);

    // -7 p + q with p binary and 2 <= q <= 6 integer: the side must be integral
    lp.a_matrix_.value_[3] = -7.0;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_lower_[3] = 2.0;
    lp.col_upper_ = vec![53.0, 930.0, 1.0, 6.0];
    lp.integrality_[3] = integer;
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);

    // min y + b,  9e-12 x + 60 y = 60.000000000009,  x, y <= 1,  b binary
    // Only x = y = 1 is feasible. The side is stored as 60.000000000009 less
    // 2e-15, which is 2e-4 of x. The bound of y then used to give x >= 1.00002 or
    // so
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0; 3];
    lp.integrality_ = vec![continuous, continuous, integer];
    lp.row_lower_ = vec![60.000000000009];
    lp.row_upper_ = vec![60.000000000009];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![9e-12, 60.0];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);
}

#[test]
fn doubleton_equation_fixes_both_columns() {
    // min x,  0.6 x + 10000 y = 1.8,  6000 x + 0.01 y = 18000,  x <= 3,  y binary
    // The second row fixes x at 3 and y at 0. Presolve used to substitute y all
    // the same. The side of the first row then became 1.8 - 1.8e10 and, with x
    // removed, differed from 0 by the rounding error. Divided by the coefficients
    // that was more than the tolerance, and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![1.8, 18000.0];
    lp.row_upper_ = vec![1.8, 18000.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![0.6, 10000.0, 6000.0, 0.01];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);

    // min x,  0.3 z + 0.6 w = 3,  4 x - 0.02 y = 3.96,  0.08 b + 200 y <= 400
    // 900 z + 0.7 x = 0.7,  x <= 1,  y <= 2,  z <= 2 and w <= 5 integer,  b
    // binary The only solution is x = 1, y = 2 and w = 5. Once w is fixed, an
    // equation gives y its value, but with a rounding error, as 2.0000000004. If
    // presolve took that, then the third row would leave -8e-8 for 0.08 b, and
    // the model would end as infeasible
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 2.0, 5.0, 1.0, 2.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![3.0, 3.96, -kHighsInf, 0.7];
    lp.row_upper_ = vec![3.0, 3.96, 400.0, 0.7];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![1, 2, 3, 4, 0, 4, 1, 3];
    lp.a_matrix_.value_ = vec![0.3, 0.6, 4.0, -0.02, 0.08, 200.0, 900.0, 0.7];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // min w,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005,  x <= 53
    // y <= 930 and 2 <= w <= 6 integer
    // The first row holds for x = 17 and y = 275 only. The value of x has the
    // rounding error of the side, and 7000 x misses by more than the tolerance
    // for it. So the second row must know the error
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 2.0];
    lp.col_upper_ = vec![53.0, 930.0, 6.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![2475015.3, 119005.0];
    lp.row_upper_ = vec![2475015.3, 119005.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 2];
    lp.a_matrix_.value_ = vec![0.9, 9000.0, 7000.0, 1.0];
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);

    // 5 e + 40 f = 19610,  3 c + 3 d - 8.082 g - 2.822 i = 4090.416
    // -3.746 a + 3.726 b - 0.005 d - 6.316 e + 60 g - 3 h - 10 i = -1839.454
    // a = 681,  700 <= d <= 900,  e <= 3,  b <= 6, c <= 700, -1 <= f <= 900,
    // 1 <= g <= 44, h <= 6 and i <= 1 integer
    // The first row holds for e = 2 and f = 490 only. The rounding error of the
    // second side is divided by 0.005 and rounds the bound of an integer column
    lp.num_col_ = 9;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0; 9];
    lp.col_lower_ = vec![681.0, 0.0, 0.0, 700.0, 0.0, -1.0, 1.0, 0.0, 0.0];
    lp.col_upper_ = vec![681.0, 6.0, 700.0, 900.0, 3.0, 900.0, 44.0, 6.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    for col in [0, 3, 4] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![19610.0, -1839.454, 4090.416];
    lp.row_upper_ = vec![19610.0, -1839.454, 4090.416];
    lp.a_matrix_.start_ = vec![0, 2, 9, 13];
    lp.a_matrix_.index_ = vec![4, 5, 0, 1, 3, 4, 6, 7, 8, 2, 3, 6, 8];
    lp.a_matrix_.value_ = vec![5.0, 40.0, -3.746, 3.726, -0.005, -6.316, 60.0, -3.0, -10.0, 3.0, 3.0, -8.082, -2.822];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn singleton_row_rounding_error() {
    // min w,  y + 40 b = 315,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005
    // x <= 53,  y <= 275 integer,  b binary,  2 <= w <= 6 integer
    // The first row fixes y at 275. The second one then gives x the value 17 with
    // the rounding error of its side, and 7000 x misses by more than the
    // tolerance for it. The model used to end as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 2.0];
    lp.col_upper_ = vec![53.0, 275.0, 1.0, 6.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![315.0, 2475015.3, 119005.0];
    lp.row_upper_ = vec![315.0, 2475015.3, 119005.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 0, 3];
    lp.a_matrix_.value_ = vec![1.0, 40.0, 0.9, 9000.0, 7000.0, 1.0];
    check_optimum_of_presolve(&lp, 5.0, false, 1e-6, false);

    // min w,  -730 a + 0.003 x = -30659.724,  0.5 a - 10 x + 0.001 z >= -898.995
    // 11 z - w <= 52,  a <= 100 and w <= 10 integer,  x <= 100 and z <= 10
    // The first row gives a = 42 and x = 92, with an error of 5.5e-10 in x. The
    // second row then only holds z and gives it the bound z >= 5. The coefficient
    // 0.001 makes the error 5.5e-6 there. The third row did not know, and HiGHS
    // ended at 4
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![100.0, 100.0, 10.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-30659.724, -898.995, -kHighsInf];
    lp.row_upper_ = vec![-30659.724, kHighsInf, 52.0];
    lp.a_matrix_.start_ = vec![0, 2, 5, 7];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 2, 3];
    lp.a_matrix_.value_ = vec![-730.0, 0.003, 0.5, -10.0, 0.001, 11.0, -1.0];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);

    // the same for the bound z <= 5, which 0.5 a + 10 x + 0.001 z <= 941.005
    // gives, and the third row 11 z + w >= 58
    lp.row_lower_ = vec![-30659.724, -kHighsInf, 58.0];
    lp.row_upper_ = vec![-30659.724, 941.005, kHighsInf];
    lp.a_matrix_.value_ = vec![-730.0, 0.003, 0.5, 10.0, 0.001, 11.0, 1.0];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);
}

#[test]
fn singleton_row_fixes_column_with_side_error() {
    // min a,  -5 a + 5000 x + 20 y <= 630800,  5e-6 x + 8e5 y >= 232000000.000625
    // a <= 3 integer,  -3 <= x <= 125.00000001,  -3 <= y <= 290
    // The optimum is 0 with x = 125 and y = 290. With y = 290 the second row says
    // 5e-6 x >= 0.000625, and the rounding error of the side is worth 1e-2 of x.
    // That bound came out above 125.00000001 and got no room, because it fixes x.
    // Then the first row asked for a = 1
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    // a, x, y
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, -3.0, -3.0];
    lp.col_upper_ = vec![3.0, 125.00000001, 290.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-kHighsInf, 232000000.000625];
    lp.row_upper_ = vec![630800.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![-5.0, 5000.0, 20.0, 5e-6, 8e5];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn propagation_small_coefficient() {
    // 1140.12 a + 0.16 x = 1140.232,  -2.1 a - 1.2 b - 2.8 x + 49 y = 43.74
    // 2.7000000006 a + 9e-7 b + 3.6 x - 63 y <= -57.7799990994
    // a, b binary,  x, y <= 1
    // The only solution is a = b = y = 1 and x = 0.7. The rounding error of
    // 1140.232 makes the bound of x 1.4e-12 too large. In the last row that is
    // 6e-6 of b. So propagation used to round the bound of b down to 0, and the
    // model ended as infeasible without presolve
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0; 4];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1140.232, 43.74, -kHighsInf];
    lp.row_upper_ = vec![1140.232, 43.74, -57.7799990994];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 6, 10];
    lp.a_matrix_.index_ = vec![0, 2, 0, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1140.12, 0.16, -2.1, -1.2, -2.8, 49.0, 2.7000000006, 9e-7, 3.6, -63.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn implied_bound_small_coefficient() {
    // min x,  1.5e-9 x - 870.2 y + 564.3 z + 305.9 w >= 0,  y + z + w >= 3
    // all binary. The second row fixes y, z and w at 1. In doubles the first row
    // then asks for 1.5e-9 x >= 1.1e-13, because its coefficients do not add up
    // to zero. Presolve used to round that bound of x to 1. The optimum is 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0; 4];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![0.0, 3.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 7];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 1, 2, 3];
    lp.a_matrix_.value_ = vec![1.5e-9, -870.2, 564.3, 305.9, 1.0, 1.0, 1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn root_lp_implied_bound_small_coefficient() {
    // min y,  2 x + 2 z + 4 w <= 14,  10 z + 10 w >= 40
    // 4 x + 3.999999999 y + 2 z + 4.0000000015 w = 25.9999999995
    // x, y <= 2,  z, w <= 3
    // The only solution is (2, 2, 3, 1). Presolve of the root LP substitutes w,
    // which leaves 7.5e-10 z in the first row, and a rounding error of 2.7e-15 in
    // its side. It used to conclude z <= 2.9999964, and the MIP was infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![2.0, 2.0, 3.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf, 25.9999999995, 40.0];
    lp.row_upper_ = vec![14.0, 25.9999999995, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 9];
    lp.a_matrix_.index_ = vec![0, 2, 3, 0, 1, 2, 3, 2, 3];
    lp.a_matrix_.value_ = vec![2.0, 2.0, 4.0, 4.0, 3.999999999, 2.0, 4.0000000015, 10.0, 10.0];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn mip_integral_row_coefficient_rounding() {
    // min z + v + w
    // -3.0000000001 x + 9 w + 14 b + 5 c = 16.9999999998
    // -9 x + 27 w + 42 b + 15.0000002 c <= 51.0000002
    // 80 u - 100 x + 3e-9 z + 40 v - 2 b = -40
    // u, z, w, c <= 2,  x, v <= 3,  b binary
    // The optimum is 2, with u = x = w = 2 and c = 1. The MIP setup used to round
    // the side of the first row to 17 and to keep the coefficient of x. Three
    // times that row and the second one then left 2e-7 c + 3e-10 x <= 2e-7, which
    // the optimum misses. The search ended at 4
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    // u, x, z, v, w, b, c
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![2.0, 3.0, 2.0, 3.0, 2.0, 1.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![16.9999999998, -kHighsInf, -40.0];
    lp.row_upper_ = vec![16.9999999998, 51.0000002, -40.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 13];
    lp.a_matrix_.index_ = vec![1, 4, 5, 6, 1, 4, 5, 6, 0, 1, 2, 3, 5];
    lp.a_matrix_.value_ = vec![
        -3.0000000001, 9.0, 14.0, 5.0, -9.0, 27.0, 42.0, 15.0000002, 80.0, -100.0, 3e-9, 40.0, -2.0,
    ];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn scaled_continuous_column() {
    // min k
    // a = 7,  4000 a + 0.01 y = 28000.83,  12 y - 3 z <= -414
    // 8.933 b - 1.75 k + 10 z = 4694.75
    // a, k <= 10 integer,  b binary,  y <= 102,  z <= 534
    // The first two rows give y = 83, and the third one z >= 470 with a rounding
    // error of 7e-10. In the last row, z is a multiple of 1e-4, and presolve
    // scales it to an integer. It used to round the scaled bound up, because the
    // error is then 7e-6, and the model ended at 4
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![10.0, 1.0, 10.0, 102.0, 534.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![7.0, 28000.83, -kHighsInf, 4694.75];
    lp.row_upper_ = vec![7.0, 28000.83, -414.0, 4694.75];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 8];
    lp.a_matrix_.index_ = vec![0, 0, 3, 3, 4, 1, 2, 4];
    lp.a_matrix_.value_ = vec![1.0, 4000.0, 0.01, 12.0, -3.0, 8.933, -1.75, 10.0];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);

    // min k + v - m, with 5 w added to the third row, w + v >= 1 and
    // 2 k + m <= 7,  v, w, m binary
    // The third row now stays, and the bound of z is an implied one. With the
    // error in it, the last row could not be satisfied, and the model ended as
    // infeasible
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![10.0, 1.0, 10.0, 1.0, 1.0, 1.0, 102.0, 534.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.integrality_[7] = HighsVarType::kContinuous;
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![7.0, 28000.83, -kHighsInf, 4694.75, 1.0, -kHighsInf];
    lp.row_upper_ = vec![7.0, 28000.83, -414.0, 4694.75, kHighsInf, 7.0];
    lp.a_matrix_.start_ = vec![0, 1, 3, 6, 9, 11, 13];
    lp.a_matrix_.index_ = vec![0, 0, 6, 3, 6, 7, 1, 2, 7, 3, 4, 2, 5];
    lp.a_matrix_.value_ = vec![1.0, 4000.0, 0.01, 5.0, 12.0, -3.0, 8.933, -1.75, 10.0, 1.0, 1.0, 2.0, 1.0];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);
}

#[test]
fn propagation_row_misses_by_rounding() {
    // min x + w
    // 8 y + 0.01 v >= 0.01,  0.9 x + 0.6 w = 6,  -z + 0.5 v >= -100,  w + v <= 5
    // 0.8 f + 5 w + 0.01 y <= 260,  z - 900 v = -800
    // x <= 4,  f = 300,  w <= 5 integer,  y <= 1,  z <= 500,  v <= 2
    // The only solution is x = w = 4, y = 0, z = 100, v = 1. Presolve leaves a
    // row with a small coefficient that misses its side by a rounding error even
    // with all columns at their best bounds. Propagation used to divide that by
    // the coefficient. The bounds of the column then crossed by more than 1e-6,
    // and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 300.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![4.0, 300.0, 5.0, 1.0, 500.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.01, 6.0, -100.0, -kHighsInf, -kHighsInf, -800.0];
    lp.row_upper_ = vec![kHighsInf, 6.0, kHighsInf, 5.0, 260.0, -800.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 11, 13];
    lp.a_matrix_.index_ = vec![3, 5, 0, 2, 4, 5, 2, 5, 1, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![8.0, 0.01, 0.9, 0.6, -1.0, 0.5, 1.0, 1.0, 0.8, 5.0, 0.01, 1.0, -900.0];
    check_optimum_of_presolve(&lp, 8.0, false, 1e-6, false);
}

#[test]
fn implied_bound_of_integer_column_rounding() {
    // min x,  5 y + 300000 z >= 3299997,  7 y - 80 x - 1000 z = 4198840
    // 200000 x >= 400000,  x <= 2 integer,  y <= 600000,  z binary
    // The only solution is x = 2, y = 600000 and z = 1. Presolve got the upper
    // bound 1.99999999999272 for x from the equation, and the last row multiplies
    // what is missing by 200000. HiGHS used to end as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![2.0, 600000.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![3299997.0, 4198840.0, 400000.0];
    lp.row_upper_ = vec![kHighsInf, 4198840.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 6];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2, 0];
    lp.a_matrix_.value_ = vec![5.0, 300000.0, -80.0, 7.0, -1000.0, 200000.0];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn bound_from_stored_side() {
    // min z,  4.5147949e-6 x - 3937118400 u - 957714119.99999809 v - 12 z
    //         <= -18431352323.999998105  with x, z integer and u, v binary
    // The point x = 0, u = v = 1, z = 1128043317 misses the row by only 1.5e-8.
    // The side is stored as the integer -18431352324, which moves it by 1.9e-6,
    // and the small coefficient makes that 0.42 in the upper bound of x. As
    // integers counted as exact, that bound fell below zero, and the optimum was
    // lost
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![100.0, 1.0, 1.0, 2e9];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-18431352323.999998105];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![4.5147949e-6, -3937118400.0, -957714119.99999809, -12.0];
    check_optimum_of_presolve(&lp, 1128043317.0, false, 1e-4, false);

    // A continuous column. min x + 9 y,  1e7 x - 3e-9 y = 19999999.9999999997,
    // 90000 y = 9000  with x integer. The side is stored as 2e7, so x = 2 gave
    // y <= 0, and the model was called infeasible
    lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 9.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![2.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![19999999.9999999997, 9000.0];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![0, 1, 1];
    lp.a_matrix_.value_ = vec![1e7, -3e-9, 90000.0];
    check_optimum_of_presolve(&lp, 2.9, false, 1e-6, false);

    // An error far below the tolerance that the next row multiplies by 1e6.
    // min x,  1000 x + 1e-6 y = 1000.00000000000005,  z = 1e6 y,  z >= 4e-5 w
    // with x binary and w = 1. The only point is x = 1, y = 5e-8, z = 0.05
    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    // Columns x, w, y, z
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 1.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1000.00000000000005, 0.0, 0.0];
    lp.row_upper_ = vec![1000.00000000000005, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 2, 2, 3, 1, 3];
    lp.a_matrix_.value_ = vec![1000.0, 1e-6, -1e6, 1.0, -4e-5, 1.0];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);
}

#[test]
fn lp_proof_stored_side() {
    for section in 0..2 {
        // min -1e6 y,  n x + y + z = n + e,  y <= z  with x binary and y, z <= 1. The
        // side is stored as the integer n. So x = 1 leaves nothing for y instead of
        // e / 2, and the cost makes 0.1 or more of that. An LP proof that takes n as
        // exact shows that no point is better than zero. A solver can't know the
        // optimum, but it must not state a larger dual bound
        let mut lp = HighsLp::default();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        // Columns x, y, z
        lp.col_cost_ = vec![0.0, -1e6, 0.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0];
        lp.col_upper_ = vec![1.0, 1.0, 1.0];
        lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 3, 5];
        lp.a_matrix_.index_ = vec![0, 1, 2, 1, 2];
        let mut optimum = f64::NAN;
        if section == 0 {
            // proof of a node
            lp.row_upper_ = vec![3000000000.0000002264, 0.0];
            optimum = -0.1132;
        }
        if section == 1 {
            // proof of the model itself
            lp.row_upper_ = vec![7000000000.0000004529, 0.0];
            optimum = -0.22645;
        }
        lp.row_lower_ = vec![lp.row_upper_[0], -kHighsInf];
        lp.a_matrix_.value_ = vec![lp.row_upper_[0].round(), 1.0, 1.0, 1.0, -1.0];
        for presolve in [kHighsOffString, kHighsOnString] {
            let mut highs = Highs::new();
            highs.set_option_value("output_flag", DEV_RUN);
            highs.set_option_value("presolve", presolve);
            highs.set_option_value("mip_rel_gap", 0);
            highs.set_option_value("mip_abs_gap", 0);
            assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
            highs.run();
            assert!(*highs.get_model_status() != HighsModelStatus::kInfeasible);
            assert!(highs.get_info().mip_dual_bound <= optimum + 1e-6);
        }
    }
}

#[test]
fn bound_from_small_integers() {
    // min 4 s + 27 z + 7 k + 34 u,  s <= 1e6 z,  k <= 1e6 u,  s + k >= 4
    // with s <= 3, k <= 2 and z, u binary. s + k >= 4 gives k >= 1, so that u has
    // to be positive. When k was allowed to be 4e-16 less, u could stay at 1e-6,
    // and the search ended at 46.000034 instead of 80
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    // Columns s, z, k, u
    lp.col_cost_ = vec![4.0, 27.0, 7.0, 34.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![3.0, 1.0, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 4.0];
    lp.row_upper_ = vec![0.0, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 2];
    lp.a_matrix_.value_ = vec![1.0, -1e6, 1.0, -1e6, 1.0, 1.0];
    check_optimum_of_presolve(&lp, 80.0, false, 1e-6, false);
}

#[test]
fn implied_bound_of_exact_row() {
    // min 2 a + 8 b + 7 c + 5 u + 10 v + 9 w,  a + b + c >= 54,  a <= 1e7 u,
    // b <= 1e7 v,  c <= 1e7 w  with a <= 20, b <= 7, c <= 30 and u, v, w binary.
    // Presolve fixes the binaries and a, and moves a to the side of the first
    // row. No number is rounded there, so the bounds that the row implies need no
    // room, and presolve solves the model alone
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![2.0, 10.0, 8.0, 5.0, 7.0, 9.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![20.0, 1.0, 7.0, 1.0, 30.0, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger,
        HighsVarType::kContinuous, HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![0.0, 6.75, 0.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 7, 9];
    lp.a_matrix_.index_ = vec![4, 5, 0, 2, 4, 1, 2, 0, 3];
    lp.a_matrix_.value_ = vec![-0.0625, 625000.0, 0.125, 0.125, 0.125, 5e6, -0.5, 8.0, -8e7];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.presolve() == HighsStatus::kOk);
    assert!(*highs.get_model_presolve_status() == HighsPresolveStatus::kReducedToEmpty);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(approx(highs.get_info().objective_function_value, 306.0));
}

#[test]
fn bound_of_continuous_column_rounding() {
    for section in 0..5 {
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        let mut optimum = f64::NAN;
        if section == 0 {
            // magnified by another row
            // max w,  8e7 x + 0.7 y = 240000007.14,  1000 y + 0.001 w >= 10200.005
            // with x and w integer up to 5 and 0 <= y <= 100. The only solution is
            // x = 3, y = 10.2 and w = 5. The double next to the side of the first row
            // is 1.4e-8 below it, which moves y by 2e-8. The second row multiplies that
            // by 1e6, and the lower bound of w became 6
            lp.num_col_ = 3;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, 0.0, -1.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.col_upper_ = vec![5.0, 100.0, 5.0];
            lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
            lp.row_lower_ = vec![240000007.14, 10200.005];
            lp.row_upper_ = vec![240000007.14, kHighsInf];
            lp.a_matrix_.start_ = vec![0, 2, 4];
            lp.a_matrix_.index_ = vec![0, 1, 1, 2];
            lp.a_matrix_.value_ = vec![8e7, 0.7, 1000.0, 0.001];
            optimum = -5.0;
        }
        if section == 1 {
            // above the tolerance
            // min x,  100 x - 0.0007 y = 47944700.0098,  x integer,  -14 <= y <= 1
            // The only solution is x = 479447 and y = -14. The row gives y an upper
            // bound that is 2.8e-6 below -14
            lp.num_col_ = 2;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![1.0, 0.0];
            lp.col_lower_ = vec![0.0, -14.0];
            lp.col_upper_ = vec![kHighsInf, 1.0];
            lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
            lp.row_lower_ = vec![47944700.0098];
            lp.row_upper_ = vec![47944700.0098];
            lp.a_matrix_.start_ = vec![0, 2];
            lp.a_matrix_.index_ = vec![0, 1];
            lp.a_matrix_.value_ = vec![100.0, -0.0007];
            optimum = 479447.0;
        }
        if section == 2 {
            // multiplied along a chain of rows
            // min x,  10 x + 0.001 u = 150.009,  1000 u - v = 8994,  200 v - y = 1193
            // with x and y integer. The only solution is x = 15, u = 9, v = 6, y = 7.
            // The double next to the side of the first row is 1.4e-14 below it, which
            // moves u by 1.4e-11. The other two rows multiply that by 1000 and by 200,
            // and the upper bound of y became 6
            lp.num_col_ = 4;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
            lp.col_upper_ = vec![100.0, 10.0, 10.0, 10.0];
            lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
            lp.row_lower_ = vec![150.009, 8994.0, 1193.0];
            lp.row_upper_ = vec![150.009, 8994.0, 1193.0];
            lp.a_matrix_.start_ = vec![0, 2, 4, 6];
            lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3];
            lp.a_matrix_.value_ = vec![10.0, 0.001, 1000.0, -1.0, 200.0, -1.0];
            optimum = 15.0;
        }
        if section == 3 {
            // multiplied along six rows
            // min w,  730 a - 0.003 x1 = 30659.724,  6 xk - x(k+1) = 460 for k = 1 to 5
            // 6 x6 - w <= 549  with a and w integer. The only solution with w = 3 is
            // a = 42 and xk = 92. The first row gives x1 an error of 5.5e-10, the other
            // rows multiply it by 6^6, and the lower bound of w became 4
            lp.num_col_ = 8;
            lp.num_row_ = 7;
            lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            lp.col_lower_ = vec![0.0; 8];
            lp.col_upper_ = vec![100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 10.0];
            lp.integrality_ = vec![HighsVarType::kContinuous; 8];
            lp.integrality_[0] = HighsVarType::kInteger;
            lp.integrality_[7] = HighsVarType::kInteger;
            lp.row_lower_ = vec![30659.724, 460.0, 460.0, 460.0, 460.0, 460.0, -kHighsInf];
            lp.row_upper_ = vec![30659.724, 460.0, 460.0, 460.0, 460.0, 460.0, 549.0];
            lp.a_matrix_.start_ = vec![0];
            for i in 0..lp.num_row_ {
                lp.a_matrix_.index_.extend([i, i + 1]);
                lp.a_matrix_.start_.push(2 * i + 2);
            }
            lp.a_matrix_.value_ = vec![730.0, -0.003];
            for i in 0..6 {
                lp.a_matrix_.value_.extend([6.0, -1.0]);
            }
            optimum = 3.0;
        }
        if section == 4 {
            // of terms that cancel
            // min w,  988671.9 a - 894925.1 b + 0.001 u = 421.15,  6 u - w <= 297
            // 6 u + w >= 303  with a, b and w integer and b fixed at 9017. The only
            // solution with w = 3 is a = 8162 and u = 50. The first two terms are 8e9.
            // The rounding errors of their coefficients add up to 4e-7, although the
            // sum of the terms is only 421. That moves u by 4e-4, and the lower bound
            // of w became 4
            lp.num_col_ = 4;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
            lp.col_lower_ = vec![0.0, 9017.0, 0.0, 0.0];
            lp.col_upper_ = vec![10000.0, 9017.0, 100.0, 10.0];
            lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
            lp.row_lower_ = vec![421.15, -kHighsInf, 303.0];
            lp.row_upper_ = vec![421.15, 297.0, kHighsInf];
            lp.a_matrix_.start_ = vec![0, 3, 5, 7];
            lp.a_matrix_.index_ = vec![0, 1, 2, 2, 3, 2, 3];
            lp.a_matrix_.value_ = vec![988671.9, -894925.1, 0.001, 6.0, -1.0, 6.0, 1.0];
            optimum = 3.0;
        }
        // HiGHS used to end as infeasible, or at a worse solution. Feasibility jump
        // could find the optimum before a wrong bound cut it off
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("mip_rel_gap", 0);
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn cut_nearly_fixed_column() {
    // max 12 y + 11 z,  7 y + 4 z <= 20.999995 + 10000 x,  6 z <= 4 + 5 y
    // with y and z integer, y <= 3, z <= 8 and 0 <= x <= 5e-10. The optimum is
    // 36, with y = 3, z = 0 and x at its upper bound. Cut generation put x at its
    // lower bound, because the two are less than 1e-9 apart, and rounded
    // 7 y + 4 z <= 20.999995 down to 20. HiGHS then ended at 35
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![12.0, 11.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![3.0, 8.0, 5e-10];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![20.999995, 4.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![7.0, 4.0, -10000.0, -5.0, 6.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 36.0).abs() < 1e-6);
    assert!((h.get_info().mip_dual_bound - 36.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn cut_right_hand_side_rounding() {
    // The path separator finds the cut
    //   91.7 x2 - 3 x4 - 1.5 x5 - 0.016 x8 <= -93026.95
    // from rows with terms of 1e9, where doubles are 1.2e-7 apart. The optimum
    // satisfies it with equality, but the rounded cut was too tight for it by
    // 6.4e-7. Divided by 0.016 that is 4e-5, so propagation fixed x8 at 1. HiGHS
    // then ended at another point or as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, -17.0, 0.0, 0.0, -16.0, 0.0, 0.0];
    lp.col_lower_ = vec![-959.0, 0.0, -1000.0, 4.75, -46.0, -kHighsInf, -962.0, -47.0, 0.0];
    lp.col_upper_ = vec![-957.0, 6.0, -999.0, 10.0, -45.0, 963.0, 99000.0, 46.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![958056809.358, -80552.75, -4980.751, -kHighsInf];
    lp.row_upper_ = vec![958056809.358, -80552.75, kHighsInf, -670.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 13, 22, 26];
    lp.a_matrix_.index_ = vec![0, 2, 4, 5, 8, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 4, 6, 8];
    lp.a_matrix_.value_ = vec![
        -1e6, -56.0, 1.0, 0.906, 0.001, -1.0, 80.0, -13.0, -34.0, -3.0, -1.0, -3.0, 1.0, 1.0, -2.0, 2.0, 3.0,
        3.0, 1.0, 3.0, 1.0, 1.0, 49.0, -1.0, 1.0, 3.0,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        h.clear_solver();
        h.set_option_value("random_seed", seed);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 587417.0 / 52.0).abs() < 1e-5);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_row_missed_by_the_tolerance() {
    // If the data are rounded to six decimals, a solution can miss a row by
    // exactly the tolerance of 1e-6. In doubles it then seems to miss the row by
    // a little more, and HiGHS used to drop the solution
    let mut lp = HighsLp::default();
    lp.num_row_ = 1;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    let mut check_solution = |solution: &[f64], lp: &HighsLp| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_solution().col_value == solution);
        assert!(h.get_info().num_primal_infeasibilities == 0);
        assert!(h.get_info().num_semi_infeasibilities == 0);
        Highs::reset_thread_scheduler(true);
        if lp.integrality_[0] == HighsVarType::kSemiContinuous {
            return;
        }
        // The miss is reported as it is, but it is no infeasibility
        assert!(h.get_info().max_primal_infeasibility > 1e-6);
        // The solution can be the start of the next solve. For the relaxation it is
        // infeasible as before
        let mut valid = false;
        let mut integral = false;
        let mut feasible = false;
        assert!(h.assess_primal_solution(&mut valid, &mut integral, &mut feasible) == HighsStatus::kOk);
        assert!(feasible);
        assert!(h.set_option_value("solve_relaxation", true) == HighsStatus::kOk);
        h.assess_primal_solution(&mut valid, &mut integral, &mut feasible);
        assert!(!feasible);
    };

    // min x + y,  2.333333 x + 3.666667 y = 13.333333,  x binary,  y <= 3
    lp.num_col_ = 2;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![13.333333];
    lp.row_upper_ = vec![13.333333];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![2.333333, 3.666667];
    check_solution(&vec![1.0, 3.0], &lp);

    // min y,  4 x - 4 y = 0.079996,  x = 0 or 0.02 <= x <= 10,  y binary
    // The MIP solver has the bounds of a semi-continuous variable as rows
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_lower_ = vec![0.02, 0.0];
    lp.col_upper_ = vec![10.0, 1.0];
    lp.integrality_[0] = HighsVarType::kSemiContinuous;
    lp.row_lower_ = vec![0.079996];
    lp.row_upper_ = vec![0.079996];
    lp.a_matrix_.value_ = vec![4.0, -4.0];
    check_solution(&vec![0.019999, 0.0], &lp);

    // min 5 x + 6 y,  3.999999 x + y + 9 z >= 13,  x <= 2,  y, z binary
    lp.num_col_ = 3;
    lp.col_cost_ = vec![5.0, 6.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![2.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![13.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![3.999999, 1.0, 9.0];
    check_solution(&vec![1.0, 0.0, 1.0], &lp);
}

#[test]
fn mip_objective_with_large_terms() {
    // The rows give x2 = side - 13 x1, and x3 to x5 from it. The terms of the
    // objective are 3e4 times the side and cancel, all but 1.33e-11 times it:
    //   min -5 x0 - 4 x1 + 31081.7000000000133 x2 + 262 x3 - 684 x4 + 158.5 x5
    // With a side of -5e12 doubles are 32 apart at the largest term, and presolve
    // had the optimum at -1060. HiGHS returned -1117.94 as optimal, but the
    // optimum is -1126.5
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![-5.0, -4.0, 31081.7000000000133, 262.0, -684.0, 158.5];
    lp.col_lower_ = vec![0.0, 0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, 2.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, 0.0, 2.0, 2.0, -5e6];
    lp.row_upper_ = vec![9.0, 0.0, 2.0, 2.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 2, 4, 3, 5, 1, 2];
    lp.a_matrix_.value_ = vec![2.0, 6.0, 13.0, 1.0, -1.3, 1.0, -13.0, 1.0, 13.0, 1.0];
    // An error of 1e-4 doesn't matter with the default gap
    check_optimum_of_presolve(&lp, -1060.0000665, false, 1e-3, false);

    // The rounding error may be 1.4 here, but the solution meets the rows. The
    // search without presolve finds no proof
    lp.row_lower_[4] = -5e10;
    check_optimum(&lp, kHighsOnString, -1060.665, false, 0.1, false);

    lp.row_lower_[4] = -5e12;
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kWarning);
        assert!(*h.get_model_status() == HighsModelStatus::kUnknown);
        assert!(h.get_info().mip_dual_bound < -1126.5);
        Highs::reset_thread_scheduler(true);
    }

    // An optimum of 0 is no reason for doubt, however large the terms are, if the
    // solution meets the rows:
    //   min cost (x0 - x1),  x0 >= x1,  x0 + x1 >= 2,  x integer
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![3.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![0.0, 2.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, -1.0, 1.0, 1.0];
    for cost in [1e3, 1e6, 1e10] {
        lp.col_cost_ = vec![cost, -cost];
        check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
    }
}

#[test]
fn mip_row_missed_by_rounding_of_large_terms() {
    // If the terms of a row are large, then a solution can miss the row by more
    // than the tolerance only because its values are rounded to doubles. HiGHS
    // used to drop the solution, although the side of the row can be 0
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // max b,  3.3 y = 90597209841.59999 b,  y >= 0,  b binary
    // With b = 1 every double y misses the row by 4e-6 or more. HiGHS used to
    // return 0
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![3.3, -90597209841.59999];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // The miss is reported as it is, but it is no infeasibility, and the solution
    // can be the start of the next solve
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(h.get_info().max_primal_infeasibility > 1e-6);
    assert!(h.get_info().num_primal_infeasibilities == 0);
    let mut valid = false;
    let mut integral = false;
    let mut feasible = false;
    assert!(h.assess_primal_solution(&mut valid, &mut integral, &mut feasible) == HighsStatus::kOk);
    assert!(feasible);

    // The room is 2^-51 of the sum of the terms, 8e-5 here, and no more. With y
    // six doubles above 27453699952 the row is missed by 7.98e-5, and with y
    // seven doubles above it by 9.24e-5
    let mut solution = HighsSolution::default();
    solution.col_value = vec![27453699952.0, 1.0];
    for step in 1..=7 {
        solution.col_value[0] = (solution.col_value[0]).next_up();
        assert!(h.set_solution(&solution) == HighsStatus::kOk);
        h.assess_primal_solution(&mut valid, &mut integral, &mut feasible);
        assert!(integral);
        assert!(feasible == (step <= 6));
    }
    Highs::reset_thread_scheduler(true);

    // min -x0 - x1 - x2 + x3,  x0 to x3 integer
    // Its solution misses the first row by 7.6e-6, the distance of two doubles
    // there. Without presolve, HiGHS found no solution and no end
    lp.num_col_ = 5;
    lp.num_row_ = 5;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![-1.0, -1.0, -1.0, 1.0, 0.0];
    lp.col_lower_ = vec![-393606679.0, -kHighsInf, 0.0, -1e9, -14.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1e9, 61.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-39486621946.0800798, 146.8653795, -209807.685, -5667936177.6, -1.8];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.row_upper_[4] = kHighsInf;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 8, 9];
    lp.a_matrix_.index_ = vec![0, 2, 4, 1, 3, 1, 3, 0, 2];
    lp.a_matrix_.value_ = vec![100.32, 9.12, -0.000006, 0.0000007, -10.75, -0.001, -700.0, 14.4, -0.18];
    check_optimum_of_presolve(&lp, 183798984.0, false, 1e-6, false);

    // min 2 x0 + x1 - x2 + 5 x3,  x integer
    // The same with presolve as well. The solution misses the last row by 6.1e-5.
    // Postsolve divides a rounding error by 2e-6, so x3 isn't integral. The LP
    // that repairs the solution allows for the rounding errors of the rows. It used
    // to find no point, and the MIP was solved again
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![2.0, 1.0, -1.0, 5.0];
    lp.col_lower_ = vec![-365706203.0, -1e7, -kHighsInf, -16.0];
    lp.col_upper_ = vec![kHighsInf, 1e7, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf, 51381159498.0, 656079623.099968, -371579637504.383874];
    lp.row_upper_ = vec![-1192872041.299992, kHighsInf, 656079623.099968, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 7];
    lp.a_matrix_.index_ = vec![1, 2, 0, 2, 2, 3, 2];
    lp.a_matrix_.value_ = vec![0.0000004, -2.0, -72.0, 42.0, 1.1, 0.000002, -622.999994];
    // Only the room makes the LP with these integers feasible. So nothing tells
    // what the solution gains from it, and it does not prove the optimum
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut solver = Highs::new();
        solver.set_option_value("output_flag", DEV_RUN);
        assert!(solver.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(solver.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(solver.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(solver.run() == HighsStatus::kWarning);
        assert!(*solver.get_model_status() == HighsModelStatus::kUnknown);
        assert!(solver.get_info().objective_function_value == -1337848507.0);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_solution_that_gains_from_rounding() {
    // min x0 - 2 x1 - 2 x6, and x0 and x6 are integers without a lower bound.
    // Feasibility jump finds points of 1e17 that miss the first row by 16 and
    // look better than the optimum. They must not cut it off
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.col_upper_ = vec![0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    for i in [0, 5, 6] {
        lp.integrality_[i as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![3.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, -1.625, 7.25];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 8];
    lp.a_matrix_.index_ = vec![0, 1, 6, 3, 6, 0, 3, 6];
    lp.a_matrix_.value_ = vec![1.0, -1.0, -2.0, -1.0, 1.0, 2.0, 2.0, -3.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..10 {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("random_seed", seed);
            h.set_option_value("presolve", presolve);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - 3.0).abs() < 1e-6);
            Highs::reset_thread_scheduler(true);
        }
    }

    // min 6 b + z,  3 x - 3 y + z / 1024 >= 0,  x - y - b = -4,  b binary
    // x and y are near 1e14, where doubles are 1/64 apart. The objective has
    // small terms, but the rounding of y takes 113.7 from it. With b = 1 the
    // optimum is 9222
    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![6.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 1e14, 1e14, 0.0];
    lp.col_upper_ = vec![1.0, 1e14 + 1e6, 1e14 + 1e6, 1e6];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, -4.0, 1.0];
    lp.row_upper_ = vec![kHighsInf, -4.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 7];
    lp.a_matrix_.index_ = vec![1, 2, 3, 0, 1, 2, 0];
    lp.a_matrix_.value_ = vec![3.0, -3.0, 0.0009765625, -1.0, 1.0, -1.0, 1.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        if *h.get_model_status() == HighsModelStatus::kOptimal {
            assert!((h.get_info().objective_function_value - 9222.0).abs() < 1.0);
        } else {
            assert!(*h.get_model_status() == HighsModelStatus::kUnknown);
        }
        Highs::reset_thread_scheduler(true);
    }

    // min -5 x1 + 100 x2 + 2 x3 - 0.5 x4
    // 7 x0 - 0.01 x2 - 5 x4 - x5 = -9.28,  x0 >= 7e14 + 50
    // 8 x4 + x5 = 4900000000000362,  9 x1 + 4 x2 + 4 x3 + 6 x4 = 156
    // The sum of the first and the second of the equations gives x2 >= 28, but x5
    // is near 4.9e15, and doubles are 1 apart there. So the first one can miss by
    // 0.28 with x2 = 0. Its dual is 0 in a basis that doesn't stay feasible
    // without the miss. HiGHS returned -77.5, but the optimum is 2780.5
    lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, -5.0, 100.0, 2.0, -0.5, 0.0];
    lp.col_lower_ = vec![-1e16, -kHighsInf, 0.0, 0.0, 0.0, -kHighsInf];
    lp.col_upper_ = vec![1e16, kHighsInf, 100.0, 100.0, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    for i in [0, 1, 4] {
        lp.integrality_[i as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![-9.28, 700000000000050.0, 4900000000000362.0, 156.0];
    lp.row_upper_ = vec![-9.28, kHighsInf, 4900000000000362.0, 156.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 5, 7, 11];
    lp.a_matrix_.index_ = vec![0, 2, 4, 5, 0, 4, 5, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![7.0, -0.01, -5.0, -1.0, 1.0, 8.0, 1.0, 9.0, 4.0, 4.0, 6.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        if *h.get_model_status() == HighsModelStatus::kOptimal {
            assert!((h.get_info().objective_function_value - 2780.5).abs() < 1.0);
        } else {
            assert!(*h.get_model_status() == HighsModelStatus::kUnknown);
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn reduced_row_missed_by_rounding_of_large_terms() {
    // min 3 y,  602.9 x + 0.04 y = -245341870551.1
    // x >= -406936259,  y <= 3,  x and y integer
    // The only solution is x = -406936259, y = 0. In doubles it misses the row by
    // 3e-5, the distance of two doubles there. So the LP of a node ended without
    // a status, and the check in the reduced model refused its point. Without
    // presolve, HiGHS returned infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 3.0];
    lp.col_lower_ = vec![-406936259.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![-245341870551.1];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![602.9, 0.04];
    // No double meets the row, so nothing tells what the solution gains from that
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, true);
}

#[test]
fn coefficient_error_of_column_at_zero() {
    // min 185 y1 + 317 y2 - 3.328 z1 - 7.983 z2 + 7.967 v
    // 0.555 e1 + 0.918 e2 <= 4545 y1,  v <= 6047 y2
    // 0.569 e1 + 0.408 e2 - 0.973 v + s = 0,  s <= 2633
    // e1 = 0.257 z1,  e2 = 0.511 z2,  y1 and y2 binary
    // The substitution of e1 and e2 leaves coefficients with a rounding error.
    // If y1 is 0, then e1 and e2 are 0 all the same, since the terms of columns
    // at 0 have no error, so y2 is best at 0 too. Probing then finds y2 = y1
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![185.0, 317.0, -3.328, 0.0, -7.983, 0.0, 7.967, 0.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf, 2633.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, 0.0, 0.0];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 6, 7, 10, 12, 13];
    lp.a_matrix_.index_ = vec![0, 2, 3, 3, 0, 1, 4, 4, 0, 1, 1, 2, 1];
    lp.a_matrix_.value_ = vec![
        -4545.0, -6047.0, -0.257, 1.0, 0.555, 0.569, -0.511, 1.0, 0.918, 0.408, -0.973, 1.0, 1.0,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.presolve() == HighsStatus::kOk);
    let integrality = &h.get_presolved_lp().integrality_;
    assert!(integrality.iter().filter(|&&v| v == HighsVarType::kInteger).count() <= 1);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + 67389.653222235).abs() < 1e-4);
}

#[test]
fn repair_of_point_with_large_terms() {
    // min 2e-5 n + x,  x - 33250 n = -5845227407248.5,  0 <= x <= 87,  n integer
    // The terms of the row are 6e12, where neighbouring doubles are 0.001 apart,
    // so an LP that holds n fixed can miss the row by that. Only n = 175796313
    // and x = 1.5 meet the row, and HiGHS returned a smaller x
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.00002, 1.0];
    lp.col_lower_ = vec![-1000.0, 0.0];
    lp.col_upper_ = vec![1700000000.0, 87.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-5845227407248.5];
    lp.row_upper_ = vec![-5845227407248.5];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![-33250.0, 1.0];
    for presolve in [kHighsOffString, kHighsOnString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        h.set_option_value("mip_rel_gap", 0);
        h.set_option_value("mip_abs_gap", 0);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_solution().col_value[0] == 175796313.0);
        assert!((h.get_solution().col_value[1] - 1.5).abs() < 1e-6);
    }

    // The point that is repaired here meets the rows within the tolerance, but
    // isn't optimal. A repair that doesn't leave the rows their rounding error
    // makes the objective 0.2 larger, and no point reaches the bound then
    lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![-2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 36.0, 7.0, 10000.0, 30.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-244080.1783396157, 394491.125573913575, -88019999.80787057, -kHighsInf];
    lp.row_upper_ = vec![-244080.1783396157, 394491.125573913575, -88019999.80787057, 197.7780683250215];
    lp.a_matrix_.start_ = vec![0, 3, 4, 5, 6, 9, 11];
    lp.a_matrix_.index_ = vec![1, 2, 3, 2, 0, 1, 0, 1, 2, 2, 3];
    lp.a_matrix_.value_ = vec![100.0, 20000.0, 0.06, -8000000.0, 3.0, 2000000.0, -30000.0, 1.0, 0.002, 0.08, 90.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0);
    h.set_option_value("mip_abs_gap", 0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    // The optimum is 6.98418
    assert!(h.get_info().objective_function_value < 6.98419);
}

#[test]
fn unbounded_only_with_feasible_point() {
    // max w,  960.0006 x = 55891782132.342,  200 x + 7.4 y <= b
    // 0 <= w,  58220570 <= x <= 58220573,  -7 <= y <= 3,  w and x integer
    // Only x = 58220570, y = -7 can meet the rows. With b = 11644113948.2 it does
    // so exactly, and the model is unbounded. With 5e-6 less the model is
    // infeasible. The point is then accepted all the same, since the row has
    // terms of 1e10, but HiGHS must not conclude from it that the model is
    // unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 58220570.0, -7.0];
    lp.col_upper_ = vec![kHighsInf, 58220573.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![55891782132.342, -kHighsInf];
    lp.row_upper_ = vec![55891782132.342, 11644113948.2];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3];
    lp.a_matrix_.index_ = vec![1, 1, 2];
    lp.a_matrix_.value_ = vec![960.0006, 200.0, 7.4];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("presolve", kHighsOffString);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);
    assert!(h.change_row_bounds(1, -kHighsInf, 11644113948.199995) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible);

    // max w,  1.9997 x = 1523.7714 + d,  x <= 762,  w integer. With d = 0 x is
    // 762. With d = 1e-9 no x meets the row and its bound, although 762 misses
    // the row by less than the tolerance
    lp.num_row_ = 1;
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 762.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![1523.7714];
    lp.row_upper_ = vec![1523.7714];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![1];
    lp.a_matrix_.value_ = vec![1.9997];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnbounded);
    assert!(h.change_row_bounds(0, 1523.771400001, 1523.771400001) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible);
}

#[test]
fn node_closed_by_rounding_of_large_terms() {
    // min 4 x - y,  x and y integer,  x >= -502096176,  y <= 3
    // 72 x + 0.00004 y = -36150924671.99996,  -85 x + 0.004 y = 42678174960.004
    // The solution is x = -502096176, y = 1. As the sides are rounded to doubles,
    // it seems to miss them by 2e-6. Propagation used to close the root node for
    // that, and HiGHS returned infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![4.0, -1.0];
    lp.col_lower_ = vec![-502096176.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    // The other side of each row is missed if its signs are changed
    for sign in [1.0, -1.0] {
        lp.a_matrix_.value_ = vec![sign * 72.0, sign * 0.00004, sign * -85.0, sign * 0.004];
        lp.row_lower_ = vec![sign * -36150924671.99996, sign * 42678174960.004];
        lp.row_upper_ = lp.row_lower_.clone();
        check_optimum_of_presolve(&lp, -2008384705.0, false, 1e-6, false);
    }
}

#[test]
fn repair_row_missed_by_the_tolerance() {
    // min 5 x + 6 y + c w,  3.999999 x + y + 9 z + w >= 13
    // x <= 2 integer,  y, z binary,  w <= 1 continuous
    // With w = 0, x = z = 1 misses the row by the tolerance of 1e-6 and a
    // rounding error. That is allowed, but w = 1e-6 repairs the row, and that
    // solution is preferred unless it is worse
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![2.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![13.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![3.999999, 1.0, 9.0, 1.0];
    let without_repair = vec![1.0, 0.0, 1.0, 0.0];
    for sign in [1.0, -1.0] {
        lp.sense_ = if sign > 0.0 { ObjSense::kMinimize } else { ObjSense::kMaximize };
        for cost in [1.0, 100.0] {
            lp.col_cost_ = vec![5.0 * sign, 6.0 * sign, 0.0, cost * sign];
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            let objective = sign * h.get_info().objective_function_value;
            if cost == 1.0 {
                assert!(h.get_info().max_primal_infeasibility <= 1e-6);
                assert!((objective - 5.000001).abs() < 1e-9);
            } else {
                // The repair makes the objective worse by 1e-4, so the solution stays
                // as it is
                assert!(h.get_info().max_primal_infeasibility > 1e-6);
                assert!(h.get_solution().col_value == without_repair);
                assert!(objective == 5.0);
            }
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_violating_solution_in_hand() {
    // 13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
    // x binary,  y <= 2
    // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
    // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
    // removes the second row as a multiple of the first one, so the MIP solver
    // finds that point and keeps it until it has a feasible one
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.row_lower_ = vec![13.0000006, 26.0000012];
    lp.row_upper_ = vec![13.0000006, 26.0000012];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![13.0000006, 13.0, 26.0000012, 26.0];
    let mut add_row = |lower: f64, upper: f64, index: &Vec<i32>, value: &Vec<f64>, lp: &mut HighsLp| {
        lp.row_lower_.push(lower);
        lp.row_upper_.push(upper);
        lp.a_matrix_.index_.extend_from_slice(&index);
        lp.a_matrix_.value_.extend_from_slice(&value);
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as i32);
    };
    let two_rows = lp.clone();

    // min 4 x + 14 a + 16 b + 19 c
    // a + 4 b + 8 c >= 5,  14 a + 8 b + 14 c >= 21,  a, b, c binary
    // The optimum is 34, so no solution reaches a target of 32. HiGHS used to say
    // that the violating point of objective 30 does
    lp.col_cost_ = vec![4.0, 0.0, 14.0, 16.0, 19.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 2.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    add_row(5.0, kHighsInf, &vec![2, 3, 4], &vec![1.0, 4.0, 8.0], &mut lp);
    add_row(21.0, kHighsInf, &vec![2, 3, 4], &vec![14.0, 8.0, 14.0], &mut lp);
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("objective_target", 32) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    h.run();
    assert!(*h.get_model_status() != HighsModelStatus::kObjectiveTarget);

    // min x + a_0 + 2 a_1 + 3 a_2 + 4 a_3 + 5 a_4 - u - v
    // x + a_i + a_j <= 2 for j = i + 1 modulo 5,  a_0 + ... + a_4 >= 3
    // -3 <= u - v <= 3,  a_i binary,  u, v >= 0 integer
    // There is no solution, since x = 1 leaves room for two of the a_i only.
    // HiGHS used to say that the model is unbounded, because it had a violating
    // point
    lp = two_rows.clone();
    lp.num_col_ = 9;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -1.0];
    lp.col_lower_ = vec![0.0; 9];
    lp.col_upper_ = vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    for i in 0..5 {
        add_row(-kHighsInf, 2.0, &vec![0, 2 + i, 2 + (i + 1) % 5], &vec![1.0, 1.0, 1.0], &mut lp);
    }
    add_row(3.0, kHighsInf, &vec![2, 3, 4, 5, 6], &vec![1.0, 1.0, 1.0, 1.0, 1.0], &mut lp);
    add_row(-3.0, 3.0, &vec![7, 8], &vec![1.0, -1.0], &mut lp);
    assert!(h.set_option_value("objective_target", -kHighsInf) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    h.run();
    assert!(*h.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_row_dual_with_wrong_sign() {
    // min 2^-33 y,  267 <= 7 x + 4 y <= 2^27,  x binary,  y >= 0
    // The dual of the row is 2^-35, so the row is tight at its lower side.
    // Presolve took this as non-positive within the tolerance and used the upper
    // side instead, with y = 2^25 and an objective of 2^-8
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 2.0_f64.powi(-33)];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![267.0];
    lp.row_upper_ = vec![2.0_f64.powi(27)];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![7.0, 4.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn integral_objective_with_large_steps() {
    // The objective of each solution is a multiple of a step. The search ends
    // once its lower bound exceeds the last multiple before the incumbent
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    let mut solve = |max_nodes: i32, lp: &HighsLp| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_max_nodes", max_nodes) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        Highs::reset_thread_scheduler(true);
        return h.get_info().clone();
    };
    let mut check_optimum = |optimum: f64, lp: &HighsLp| {
        let info = solve(kHighsIInf, lp);
        assert!((info.objective_function_value - optimum).abs() < 0.5);
        assert!((info.mip_dual_bound - optimum).abs() < 0.5);
    };
    // min 1e8 a x,  a x >= side,  x binary
    let mut cover_model = |a: &Vec<f64>, side: f64, lp: &mut HighsLp| {
        lp.num_col_ = a.len() as i32;
        lp.num_row_ = 1;
        lp.a_matrix_.start_ = vec![0, lp.num_col_];
        lp.a_matrix_.index_.clear();
        lp.a_matrix_.value_ = a.clone();
        lp.col_cost_.clear();
        for col in 0..lp.num_col_ {
            lp.a_matrix_.index_.push(col);
            lp.col_cost_.push(1e8 * a[col as usize]);
        }
        lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
        lp.col_upper_ = vec![1.0; lp.num_col_ as usize];
        lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
        lp.row_lower_ = vec![side];
        lp.row_upper_ = vec![kHighsInf];
    };

    // Both models have a solution with a x = side. The LP bounds exceed its
    // objective by more than feastol, but only by a rounding error. HiGHS used to
    // return 1.96e10 as optimal for the first one
    cover_model(&vec![90.0, 13.0, 60.0, 45.0, 62.0, 78.0, 82.0], 195.0, &mut lp);
    check_optimum(1.95e10, &lp);
    // The error must not raise the dual bound by a step
    cover_model(&vec![81.0, 33.0, 42.0, 37.0, 92.0, 70.0, 17.0, 66.0, 70.0, 25.0], 385.0, &mut lp);
    assert!(solve(1, &lp).mip_dual_bound < 3.85e10 + 1.0);

    // min 2 a + 2 b,  9 a + 8 b + s >= 9.000008,  a + s <= 1
    // b + t >= 0.000008,  a + t <= 1,  a and b binary,  s, t >= 0
    // The optimum is 4 and the bound of the root LP is 2.000002. The search used
    // to end at that bound, which is within feastol of 2 after scaling the
    // objective to steps of 1. So HiGHS returned it as the dual bound
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 2, 1, 3, 0, 3];
    lp.a_matrix_.value_ = vec![9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.col_cost_ = vec![2.0, 2.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.0, 1.0, 9.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![9.000008, -kHighsInf, 0.000008, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 1.0, kHighsInf, 1.0];
    check_optimum(4.0, &lp);
}

#[test]
fn integral_objective_step_after_restart() {
    // The search restarts after reduced costs have fixed some columns. The other
    // costs are multiples of a larger step, so the limit for better solutions
    // needs the larger tolerance of that step
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    // The least value is that of a point which is feasible within the tolerances
    let mut check_optimum = |optimum: f64, least: f64, lp: &mut HighsLp| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        // With more threads, the search takes another path and avoids the errors
        Highs::reset_thread_scheduler(true);
        assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0.0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        let value = h.get_info().objective_function_value;
        assert!(value < optimum + 0.5);
        assert!(value > least - 0.5);
        assert!((h.get_info().mip_dual_bound - value).abs() < 0.5);
        Highs::reset_thread_scheduler(true);
    };

    // min -5 a - 9 b + 6 c + 6 d - 6 e
    // -a - 7 b + 4 c + 5 d - 7 e + s >= -12.999992,  -4 b + 2 s <= 17
    // -8 a - 6 b + 2 d - 4 e + t >= -25.999992,  -b + 2 c + t <= 2
    // The step grows from 1 to 3. The search used to end at a bound that is above
    // the limit, but within the larger tolerance of a multiple. So HiGHS returned
    // it as the dual bound: -28.9999984 for a value of -28, which is the optimum.
    // HiGHS can also return -28.999995 for a = 0.999999, b = 4 and c = d = 1.
    // Some points that are feasible within the tolerances have a value of -32
    lp.col_cost_ = vec![-5.0, -9.0, 6.0, 6.0, -6.0, 0.0, 0.0];
    lp.col_upper_ = vec![8.0, 9.0, 1.0, 1.0, 8.0, 9.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_.resize(7, HighsVarType::kContinuous);
    lp.a_matrix_.start_ = vec![0, 6, 8, 13, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 1, 5, 0, 1, 3, 4, 6, 1, 2, 6];
    lp.a_matrix_.value_ = vec![-1.0, -7.0, 4.0, 5.0, -7.0, 1.0, -4.0, 2.0, -8.0, -6.0, 2.0, -4.0, 1.0, -1.0, 2.0, 1.0];
    lp.row_lower_ = vec![-12.999992, -kHighsInf, -25.999992, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 17.0, kHighsInf, 2.0];
    check_optimum(-28.0, -32.0, &mut lp);

    // The step grows from 1 to 1e8. The LP bound of the optimum exceeds it by a
    // rounding error of more than feastol. The search used to drop it, and
    // returned a solution with the last column at 1
    let size = vec![39.0, 83.0, 9.0, 40.0, 51.0, 97.0, 18.0, 62.0, 90.0];
    lp.col_cost_.clear();
    lp.a_matrix_.start_ = vec![0];
    lp.a_matrix_.index_.clear();
    lp.a_matrix_.value_ = size.clone();
    for col in 0..9 {
        lp.col_cost_.push(1e8 * size[col as usize]);
        lp.a_matrix_.index_.push(col);
    }
    lp.col_cost_.push(1.0);
    lp.col_upper_ = vec![1.0; 10];
    lp.integrality_ = vec![HighsVarType::kInteger; 10];
    for col in [2, 4, 8, 9, 0, 1, 6, 7, 9] {
        lp.a_matrix_.index_.push(col);
    }
    for value in [1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 2.0] {
        lp.a_matrix_.value_.push(value);
    }
    lp.a_matrix_.start_ = vec![0, 9, 13, 18];
    lp.row_lower_ = vec![308.0, 0.0, 1.0];
    lp.row_upper_ = vec![kHighsInf; 3];
    check_optimum(3.08e10, 3.08e10, &mut lp);
}

#[test]
fn integral_objective_lp_bound_error() {
    // max x1 + x2 - 3 x0 - 3 x3,  x1 + x2 - 2 x3 <= 1e5
    // 2 x0 + x1 + x2 + 2 x3 <= 100001 (twice),  2 x1 + (2 + 2e-9) x2 <= 100002
    // -2 x0 + x1 + x2 <= 1e5,  x integer in [0, 1e5]
    // The optimum is 50001 at x1 = 50001. A basis with x2 = 50001 is optimal for
    // the LP within the dual tolerance, although its objective is 5e-5 less.
    // HiGHS used to take that for a proof that 50001 is out of reach, and
    // returned 50000
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 11, 13, 16];
    lp.a_matrix_.index_ = vec![1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![
        1.0, 1.0, -2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.000000002, -2.0, 1.0, 1.0,
    ];
    lp.col_cost_ = vec![-3.0, 1.0, 1.0, -3.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1e5; 4];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 0.0, -kHighsInf];
    lp.row_upper_ = vec![1e5, 100001.0, 100001.0, 100002.0, 1e5];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().objective_function_value == 50001.0);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn small_reduced_costs_of_lp_bound() {
    // min 5e-7 x0 - 5.6e-7 x1,  x1 - x2 <= 2e6,  x1 + x2 - x0 <= 1e6
    // 0 <= x0 <= 1.5e6,  x1 >= 0,  0 <= x2 <= 1e6,  y binary
    // The optimum is -0.62, with x0 = 1e6 and x1 = 2e6. At x0 = 0 and x1 = 1e6
    // the reduced cost of x0 is -6e-8, which is within the dual tolerance, so
    // the LP was optimal there. HiGHS took its objective for a lower bound, and
    // returned -0.56 as optimal with no gap
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 5];
    lp.a_matrix_.index_ = vec![1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1.0, -1.0, 1.0];
    lp.col_cost_ = vec![5e-7, -5.6e-7, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1.5e6, kHighsInf, 1e6, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf; 2];
    lp.row_upper_ = vec![2e6, 1e6];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for presolve in [kHighsOnString, kHighsOffString] {
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(approx(h.get_info().objective_function_value, -0.62));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_proof_rounding_error() {
    // min x0 + 2 x1 + 5 x2 + 2 x3 + 7 x4, x integer
    // The three rows are nearly multiples of each other, so the multipliers that
    // prove an LP infeasible are large. The proof then has an error of 3e-9, and
    // scaling the conflict cut up by 1024 took that past the tolerance. The cut
    // removed the optimum of 35 at x = (2, 4, 0, 2, 3), and HiGHS returned 40
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 15];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        16.0000000011, -6.0000000012, -5.0, -6.0000000012, 12.0, 32.0000000022, -12.000000002, -10.000000001,
        -12.0000000024, 24.0000005, 96.0000000066, -36.0000000055, -30.000000003, -36.0000000072, 72.0000015,
    ];
    lp.col_cost_ = vec![1.0, 2.0, 5.0, 2.0, 7.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![2.0, 4.0, 2.0, 4.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![-kHighsInf, 64.0000014916, 192.0000044768];
    lp.row_upper_ = vec![31.999999995, 64.0000014916, 192.0000044768];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(approx(h.get_info().objective_function_value, 35.0));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_proof_rounding_error_small_coefficient() {
    // As in the case above, but one coefficient of the proof is much larger than
    // the others. The error is small beside it, but tightening shrinks that
    // coefficient and keeps the error. HiGHS returned infeasible, although
    // x = (952621, 0, 1, 1, 1) satisfies each row exactly
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 15];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        -4.0, -39.0, 1.625, 21.0, -2.4, -20.0, -195.0002, 8.1246, 104.9997, -12.0, -28.0000005, -273.0,
        11.375, 147.0, -9.0,
    ];
    lp.col_cost_ = vec![0.0; 5];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1000000.0, 1.0, 1.0, 7.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![-3810463.775, -kHighsInf, -26673239.1013105];
    lp.row_upper_ = vec![-3810463.775, -19052318.8757, -26673239.1013105];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_proof_rounding_error_of_side() {
    // As in the cases above, but the coefficient of x0 and the side of the proof
    // are 1.2e8, so rounding them to doubles costs more than the errors of the
    // rows. The proof missed the optimum, x = (1, 1, 9525, 327, 1, 1, 3), by
    // 2e-9. Its coefficient of x1 is 4.9e-5, which gave x1 <= 0, and HiGHS
    // returned infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 9, 15, 21];
    lp.a_matrix_.index_ = vec![1, 2, 3, 5, 6, 1, 2, 3, 6, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 5, 6];
    lp.a_matrix_.value_ = vec![
        -30.0, 1.125, -12.0, -2.9, -25.0, -60.0, 2.250003, -24.0, -50.0, -149.9999995, 5.6250004, -60.0, 8.0,
        -14.5000008, 7.0, 6.0, -30.0, 1.125, -12.0, -2.8999997, -25.0,
    ];
    lp.col_cost_ = vec![6.0, 0.0, 3.0, -8.0, 10.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![1.0, 1.0, 10000.0, 1000.0, 1.0, 1.0, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 33822.6288097, 6689.7250003];
    lp.row_upper_ = vec![6683.725034, 13373.278575, 33822.6288097, 6689.7250003];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        // With integers that are off by 1e-7 there is a point of 25920, and the
        // node LP kernel finds it for some seeds. With integers that are off by
        // 1e-6 the least value is 24608
        let tolerance: f64 = 1e-6;
        let x = &h.get_solution().col_value;
        let mut objective: f64 = 0.0;
        for col in 0..lp.num_col_ {
            objective += lp.col_cost_[col as usize] * x[col as usize];
            assert!(x[col as usize] >= lp.col_lower_[col as usize] - tolerance);
            assert!(x[col as usize] <= lp.col_upper_[col as usize] + tolerance);
            assert!((x[col as usize] - (x[col as usize]).round()).abs() <= tolerance);
        }
        for row in 0..lp.num_row_ {
            let mut activity: f64 = 0.0;
            for el in lp.a_matrix_.start_[row as usize]..lp.a_matrix_.start_[(row + 1) as usize] {
                activity += lp.a_matrix_.value_[el as usize] * x[(lp.a_matrix_.index_[el as usize]) as usize];
            }
            assert!(activity >= lp.row_lower_[row as usize] - tolerance);
            assert!(activity <= lp.row_upper_[row as usize] + tolerance);
        }
        assert!(objective > 24607.9);
        assert!(objective < 25976.1);
        assert!((h.get_info().objective_function_value - objective).abs() < 1e-6);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn root_lp_infeasible_in_presolve() {
    // min x + 2 y + 3 z,  7 x + 14 y + 3 z >= 49
    // 7 x + 13.9999999999 y + 3.000001 z = 48.9999999997
    // x, y, z <= 4 integer
    // The optimum is 7, with x = 1 and y = 3. Presolve of the root LP merges x
    // and y as if y had the coefficient 14 in the second row as well. The rows
    // then leave -1e-6 z >= 3e-10, which gives z <= -3e-4, and the LP was
    // infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 2.0, 3.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![4.0; 3];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![49.0, 48.9999999997];
    lp.row_upper_ = vec![kHighsInf, 48.9999999997];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![7.0, 14.0, 3.0, 7.0, 13.9999999999, 3.000001];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // The root LP has a presolve of its own
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 7.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_proof_magnifies_error_of_cuts() {
    // min x - 9 e
    // 0.0008502 x + 5 a + 5 b + 2 c + 60039.399 f + 22356.216 g = 83013.7333554
    // -0.0507035112 x - 297.78 a - 297.78 b - 119.112 c - 0.641 d
    //     <= -36862.8216372024
    // -13061 b + 1378 d <= 0,  12 b - 6 c + 9 e <= 29
    // f and g are fixed at 1. The optimum is 727018, with x = 727027 and e = 1.
    // Two cuts are multiples of the first row, one for each direction, and their
    // sides are off by about 2e-8. That is less than the tolerance, but the proof
    // that an LP is infeasible multiplied them by large numbers and missed the
    // optimum by 0.005. HiGHS ended at 727027
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 4;
    // x, a, b, c, d, f, g, e
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.0];
    lp.col_lower_ = vec![711085.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    lp.col_upper_ = vec![742969.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.row_lower_ = vec![83013.7333554, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![83013.7333554, -36862.8216372024, 0.0, 29.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 6, 11, 13, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 5, 6, 0, 1, 2, 3, 4, 2, 4, 2, 3, 7];
    lp.a_matrix_.value_ = vec![
        0.0008502, 5.0, 5.0, 2.0, 60039.399, 22356.216, -0.0507035112, -297.78, -297.78, -119.112, -0.641,
        -13061.0, 1378.0, 12.0, -6.0, 9.0,
    ];
    check_optimum_of_presolve(&lp, 727018.0, false, 1e-6, false);
}

#[test]
fn root_lp_infeasible_after_presolve() {
    // min 0, x integer but for x1. x = (63, 355, 1, 3, 4288) satisfies each row
    // exactly. Presolve of the root LP leaves an LP with x4 <= 4287.9999969,
    // which simplex finds infeasible, and that was the answer for the MIP
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0; 5];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![100.0, 1000.0, 1.0, 3.0, 10000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-18148.45, 50502.997882, -54435.758576, -66692.85];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 9, 13, 17];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 1, 2, 3, 4, 0, 1, 3, 4, 0, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        4.25, 11.5, -3.2, 5.5, -5.25, 57.499994, -8.0, 27.500004, 7.0, 12.75, 34.5, 16.5, -15.750002, 12.75,
        -9.6, 16.5, -15.75,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // The root LP has a presolve of its own
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn root_lp_solution_repaired() {
    // max x + y + z,  z <= 4 x + 12 y,  2 z >= 8.000004 x + 24.000003 y - 6e-6
    // with x binary, y <= 10 and z <= 1000. The rows need 4 x + 3 y <= 6, so the
    // optimum is 26, with x = 0, y = 2 and z = 24. The root LP ends at x = 1,
    // y = 10 and z = 124, because the second row is scaled and misses its side by
    // 9e-7. In the model it misses by 2.8e-5, so HiGHS repaired the solution with
    // x fixed at 1. That gives 13.67, which HiGHS then called optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 10.0, 1000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-kHighsInf, -6e-6];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-4.0, -12.0, 1.0, -8.000004, -24.000003, 2.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        h.set_option_value("mip_rel_gap", 0);
        // Feasibility jump finds the optimum before the root LP
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 26.0).abs() < 1e-6);
        assert!((h.get_info().mip_dual_bound - 26.0).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn repair_lp_small_coefficient() {
    // max x,  5e-10 y - 5e-10 z = 1.25,  x <= 2 integer,  y, z <= 6e10
    // Postsolve leaves y or z 2e-5 past its bound of zero. The LP that repairs the
    // point used to drop both coefficients, so it was infeasible, and the model
    // ended with a solve error
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![2.0, 6e10, 6e10];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.25];
    lp.row_upper_ = vec![1.25];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![1, 2];
    lp.a_matrix_.value_ = vec![5e-10, -5e-10];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn repair_lp_rounding_error() {
    // min x,  100 x + 0.007 y = 91500.007,  300 y + 7 z = 7118,  600 z <= 584400
    // with x <= 1000 integer, y <= 5 and z <= 1000. The only solution is x = 915,
    // y = 1 and z = 974. The double of the first side is 2.2e-12 too small. The
    // rows multiply this error, so that the third is violated by 8.1e-6. The LP
    // that repairs the solution has no freedom to correct that, and HiGHS ended
    // as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1000.0, 5.0, 1000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![91500.007, 7118.0, -kHighsInf];
    lp.row_upper_ = vec![91500.007, 7118.0, 584400.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 5];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2];
    lp.a_matrix_.value_ = vec![100.0, 0.007, 300.0, 7.0, 600.0];
    check_optimum_of_presolve(&lp, 915.0, false, 1e-6, false);
}

#[test]
fn repair_lp_equation_chain() {
    // The only cost is 2.4e-10 of x4, and the integer column is in no row. The
    // three equations are 2e5 x0 - 3 x1 = 1.5e6, 4e6 x4 + 5e5 x3 - 0.04 x6 =
    // 4.4e6 and 1e4 x5 - 4000 x0 = 38000. They and the other rows are satisfied
    // by x4 = 0, x6 = 3.70000102, x3 = (4.4e6 + 0.04 x6) / 5e5, x1 = 42.6667137
    // and the x0 and x5 that follow. The LP that repairs a solution ended without
    // an answer though, and without presolve HiGHS ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0; 7];
    lp.col_cost_[4] = 2.4e-10;
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![kHighsInf; 7];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.col_upper_[2] = 1.0;
    lp.row_lower_ = vec![4.4e6, 3.2e6 - 4.0, 7.4e6, 1.5e6, 38000.0, -4100.0];
    lp.row_upper_ = vec![4.4e6, 3.2e6, kHighsInf, 1.5e6, 38000.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 9, 11, 12];
    lp.a_matrix_.index_ = vec![3, 4, 6, 1, 3, 5, 6, 0, 1, 0, 5, 4];
    lp.a_matrix_.value_ = vec![5e5, 4e6, -0.04, -9e4, 8e5, -0.3, 2e6, 2e5, -3.0, -4000.0, 1e4, -9000.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn repair_lp_large_costs() {
    // min -1e11 x2 + x7 with x3 + x6 = 27, x3 - x7 = 6.7, x3 + x5 = 36,
    // x1 - 1e5 x2 + x7 >= 6.1, x0 - 1e7 x1 + x7 >= 20 and 1e13 x0 + x5 <= 1e6. At
    // the optimum x3 = 27, so x7 = 20.3 and x5 = 9, and x0, x1 and x2 are as
    // large as the last three rows allow. Dual simplex stops without an answer on
    // the LP that repairs a solution, because the values get too large. Without
    // presolve HiGHS used to end at a point with x2 = 0 and call it optimal.
    // Primal simplex solves that LP. The tolerance can lower the objective by 4
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![0.0, 0.0, -1e11, 0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![kHighsInf; 8];
    lp.col_upper_[2] = 1e14;
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.col_upper_[4] = 1.0;
    lp.row_lower_ = vec![6.1, 27.0, 20.0, 6.7, 36.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 27.0, kHighsInf, 6.7, 36.0, 1e6];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 8, 10, 12, 14];
    lp.a_matrix_.index_ = vec![1, 2, 7, 3, 6, 0, 1, 7, 3, 7, 3, 5, 0, 5];
    lp.a_matrix_.value_ = vec![1.0, -1e5, 1.0, 1.0, 1.0, 1.0, -1e7, 1.0, 1.0, -1.0, 1.0, 1.0, 1e13, 1.0];
    let x0 = (1e6 - 9.0) / 1e13;
    let x1 = (x0 + 0.3) / 1e7;
    check_optimum_of_presolve(&lp, -1e6 * (x1 + 14.2) + 20.3, false, 4.5, false);
}

#[test]
fn repair_lp_far_point() {
    // min -9 x0 + 0.93 x5 with 1e-7 x0 - 1.1e8 x2 + 1.2e-7 x6 = -11 and
    // 7 x2 + 3 x6 <= 18. The other two rows can be satisfied for any x0 and x2.
    // The optimum has x2 = 18 / 7, so x0 = 1e7 (1.1e8 x2 - 11). On the LP that
    // repairs a solution, simplex without scaling ends at x0 = 1e17, far from any
    // feasible point. The next LP has to use scaling and to start from the
    // solution. HiGHS used to end as infeasible without presolve
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-9.0, 0.0, 0.0, 0.0, 0.0, 0.93, 0.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![1e17, kHighsInf, kHighsInf, 10000.0, 1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, -64.0, 3.0, -11.0];
    lp.row_upper_ = vec![18.0, -59.0, 100000000007.0, -11.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 7, 10];
    lp.a_matrix_.index_ = vec![2, 6, 2, 3, 5, 1, 4, 0, 2, 6];
    lp.a_matrix_.value_ = vec![7.0, 3.0, 6.0, -9e12, -3.0, 1.0, 8.4e-15, 1e-7, -1.1e8, 1.2e-7];
    let optimum = -9e7 * (1.1e8 * 18.0 / 7.0 - 11.0);
    // The solution needs the room for rounding errors, and the LP solver finds no
    // move from it to one that doesn't
    check_optimum_of_presolve(&lp, optimum, false, 1e-6 * optimum.abs(), true);
}

#[test]
fn mip_solve_again_without_presolve() {
    // min x,  13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
    // x binary,  y <= 2
    // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
    // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
    // removes the second row as a multiple of the first one. The point then
    // violates the model, and HiGHS used to end with a solve error
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![13.0000006, 26.0000012];
    lp.row_upper_ = vec![13.0000006, 26.0000012];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![13.0000006, 13.0, 26.0000012, 26.0];
    check_optimum_of_presolve(&lp, 1.0, true, 1e-6, false);

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_options().presolve == kHighsChooseString);

    // Add a column, to have a feasible solution that is not optimal. If a limit
    // stops the second solve, then the model status is that of the limit
    assert!(h.add_col(1.0, 0.0, 1.0, 0, &[], &[]) == HighsStatus::kOk);
    assert!(h.change_col_integrality(2, HighsVarType::kInteger) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_max_nodes", 0) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().primal_solution_status == kSolutionStatusNone);
    // A feasible start solution is not lost
    let mut start = HighsSolution::default();
    start.col_value = vec![1.0, 0.0, 1.0];
    h.set_option_value("mip_improving_solution_save", true);
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().mip_dual_bound <= 1.0);
    assert!(h.get_solution().col_value == start.col_value);
    assert!(h.get_saved_mip_solutions().len() == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_from_start() {
    // The two rows of the last test, and
    // min x + 7 a + 12 b + 6 c + 11 d
    // 6 a + 2 b + 6 c + 2 d >= 8,  3 a + 4 b + 3 c + 9 d >= 9
    // 4 a + 6 b + 9 c + d >= 10,  a, b, c, d binary
    // The optimum is 18, and the start solution has 37. The first solve finds
    // better solutions of the reduced model only with x = 0. They violate the
    // model, and HiGHS used to drop them and end as optimal at 37
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, 0.0, 7.0, 12.0, 6.0, 11.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.row_lower_ = vec![13.0000006, 26.0000012, 8.0, 9.0, 10.0];
    lp.row_upper_ = vec![13.0000006, 26.0000012, kHighsInf, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 8, 12, 16];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![
        13.0000006, 13.0, 26.0000012, 26.0, 6.0, 2.0, 6.0, 2.0, 3.0, 4.0, 3.0, 9.0, 4.0, 6.0, 9.0, 1.0,
    ];
    let mut start = HighsSolution::default();
    start.col_value = vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("mip_improving_solution_save", true);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(h.get_info().mip_solved_again == 1);
    assert!((h.get_info().objective_function_value - 18.0).abs() < 1e-6);
    // Both solves start from that solution, but only the first one reports it
    let saved = h.get_saved_mip_solutions();
    assert!(saved.len() >= 2);
    assert!(saved[0].objective == 37.0);
    assert!(saved[1].objective < 37.0);

    // If a limit stops the first solve, then its dual bound must be no better
    // than the solutions that it dropped. It used to be 25
    assert!(h.set_option_value("mip_max_nodes", 3) == HighsStatus::kOk);
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 0);
    assert!(h.get_info().objective_function_value == 37.0);
    assert!(h.get_info().mip_dual_bound <= 18.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_dropped_solution_ties() {
    // The two rows of the last test, and
    // min x + y + 5 a + b + 3 c
    // x - y + 8 a + 7 b + 3 c >= 9,  -2 x + y + 4 a + 5 b + 7 c >= 8
    // a, b, c binary
    // The solution that violates the model, with x = 0 and y = 1, is no better
    // than the optimum of 5. So the model is not solved again
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 1.0, 5.0, 1.0, 3.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 2.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.row_lower_ = vec![13.0000006, 26.0000012, 9.0, 8.0];
    lp.row_upper_ = vec![13.0000006, 26.0000012, kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 9, 14];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![13.0000006, 13.0, 26.0000012, 26.0, 1.0, -1.0, 8.0, 7.0, 3.0, -2.0, 1.0, 4.0, 5.0, 7.0];
    let mut h = Highs::new();
    h.set_option_value("log_to_console", DEV_RUN);
    let mut dropped = false;
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_in_log = dropped.clone();
    h.set_callback(move |_, message, _, _| {
        if message.contains("untransformed violations") {
            dropped_in_log.store(true, Relaxed);
        }
    });
    assert!(h.start_callback(kCallbackLogging) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(h.get_info().objective_function_value == 5.0);
    assert!(dropped.load(Relaxed));
    assert!(h.get_info().mip_solved_again == 0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_after_repair() {
    // min x + 10000 s,  13.0000006 x + 13 y = 13.0000006
    // 13000.0006 x + 13000 y + s = 13000.0006,  x binary,  y <= 2,  s <= 10
    // The optimum is 1, with x = 1. Presolve subtracts 1000 times the first row
    // from the second one, which fixes s at 0. Then it takes x = 0 and y = 1,
    // because the first row misses by 6e-7 only. The second row now misses by
    // 6e-4, and s = 0.0006 repairs that at a cost of 6. HiGHS used to end as
    // optimal at 6
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 10000.0];
    lp.col_lower_ = vec![0.0; 3];
    lp.col_upper_ = vec![1.0, 2.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![13.0000006, 13000.0006];
    lp.row_upper_ = vec![13.0000006, 13000.0006];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2];
    lp.a_matrix_.value_ = vec![13.0000006, 13.0, 13000.0006, 13000.0, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value <= 1.0 + 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_gives_up() {
    // min 1.005 x + 1.002 y + 400000 z + 10 s,  x + y + 100000 z >= 1.05
    // 2 a b + s = 729,  x, y, s and the 12 columns b binary,  z <= 1
    // The optimum is 11.202, with y = s = 1 and z = 5e-7. Presolve scales the
    // first row, and the search then finds z = 0 as well, which misses the row by
    // 0.05. The repaired solution is optimal, but clearly worse, so the MIP is
    // solved again. Presolve knows that s = 1, because the other coefficients are
    // even. Without it, the search takes thousands of nodes to find that no
    // solution has s = 0. It gave up after 100, so that was not proven
    let mut lp = HighsLp::default();
    lp.num_col_ = 16;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0; 16];
    lp.col_cost_[0] = 1.005;
    lp.col_cost_[1] = 1.002;
    lp.col_cost_[2] = 400000.0;
    lp.col_cost_[3] = 10.0;
    lp.col_lower_ = vec![0.0; 16];
    lp.col_upper_ = vec![1.0; 16];
    lp.integrality_ = vec![HighsVarType::kInteger; 16];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![1.05, 729.0];
    lp.row_upper_ = vec![kHighsInf, 729.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 16];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    lp.a_matrix_.value_ = vec![
        1.0, 1.0, 100000.0, 1.0, 150.0, 98.0, 164.0, 118.0, 66.0, 126.0, 32.0, 124.0, 152.0, 100.0, 146.0,
        182.0,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 11.202).abs() < 1e-6);
    assert!(h.get_info().mip_gap == 0.0);
    assert!(h.get_info().mip_solved_again == 1);

    // 3.2 x - 40 y + 35.9 z = -19921.20001,  x integer
    // -19.2 x + 239.99999999998 y - 215.40000000002 z <= 119527.19999998514
    // The second row is -6 times the first one, but for its side, which is 6e-5
    // smaller, so this is infeasible. Presolve finds a solution that violates it,
    // which ends the first solve with an error. The second solve doesn't give up,
    // because there is no result to fall back on. It used to refuse a solution
    // for each value of x, and with x <= 20000 the limit of the user stopped it
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0; 3];
    lp.col_lower_ = vec![-3.0, 0.0, 0.0];
    lp.col_upper_ = vec![900.0, 900.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 3];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-19921.20001, -kHighsInf];
    lp.row_upper_ = vec![-19921.20001, 119527.19999998514];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![3.2, -40.0, 35.9, -19.2, 239.99999999998, -215.40000000002];
    assert!(h.set_option_value("mip_max_nodes", 20000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    lp.col_upper_ = vec![20000.0, 20000.0, kHighsInf];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);

    // min -t,  45 t - 150 z <= 29.99997,  45 t + 2250 z <= 1710,  0.7 <= z <= 4
    // t = x + w - v <= 3  with x <= 3, w >= 0 and v >= 0 integer
    // The optimum is -2. The LP has a solution with t within the tolerance of 3,
    // and t = 3 violates a row by 3e-5, for each pair of w and v. HiGHS used to
    // drop one after the other and gave up, without a proof that -2 is optimal
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-1.0, -1.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.7];
    lp.col_upper_ = vec![3.0, kHighsInf, kHighsInf, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![29.99997, 1710.0, 3.0];
    lp.a_matrix_.start_ = vec![0, 4, 8, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2];
    lp.a_matrix_.value_ = vec![45.0, 45.0, -45.0, -150.0, 45.0, 45.0, -45.0, 2250.0, 1.0, 1.0, -1.0];
    assert!(h.set_option_value("mip_max_nodes", 2000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().primal_solution_status == kSolutionStatusFeasible);
    assert!(h.get_info().objective_function_value == -2.0);
    assert!(h.get_info().mip_dual_bound <= -2.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_after_many_nodes() {
    // The second row is 0.6, the third row 0.7 and the last row 8 times the first
    // one, but for the coefficients of the third column and errors of 1e-10. This
    // is infeasible. The first solve drops solutions that violate the rows, and
    // ends as infeasible after a few hundred nodes. That is in doubt. The second
    // solve needs about 1200 nodes to show it. It used to give up before
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, -3.0, -1.0, -3.0, 0.0, 3.0, 8.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -3.0, -12.0, 0.0, 0.0];
    lp.col_upper_ = vec![2.0, 507.0, 1.0, 1.0, 1.0, 10.0, 7.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_.resize(7, HighsVarType::kContinuous);
    lp.row_lower_ = vec![59753.1, -kHighsInf, -kHighsInf, 478024.500000024];
    lp.row_upper_ = vec![59753.1, 35693.460000000024, 42687.16999500008, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7, 13, 20, 27];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6];
    lp.a_matrix_.value_ = vec![
        77.0, 320.0, -0.6, -38.0, -0.3, 9660.0, 240.0, 46.2, 192.0, -90.36, -0.18, 5796.000000000004, 144.0,
        53.899999992, 224.000000000005, 859.58, -26.6, -0.20999999992, 6762.0, 168.0, 616.0, 2560.0, -4.8,
        -304.0, -2.400000004, 77280.0, 1920.000000004,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0.0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_infeasible_large_sides() {
    // min x + 8 y,  28 x - 84 y = 1889703228,  25 x + 2388.1 y = 1687461630.19991
    // The first row gives y = 92 for x = 67489677, and the second row misses its
    // side by 9e-5 there. No other x comes as close, so this is infeasible. HiGHS
    // drops this solution. Simplex could not tell the miss from a rounding error
    // of the sides, so HiGHS returned an error
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 8.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 92.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1889703228.0, 1687461630.19991];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![28.0, -84.0, 25.0, 2388.1];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_repair_infinite_value() {
    // min x,  1e-8 x >= -3e12,  x free and integer
    // The optimum is -3e20. HiGHS takes a value of 1e20 as infinite, so it refuses
    // the LP with x fixed there, which it solves to repair the solution
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0];
    lp.col_lower_ = vec![-kHighsInf];
    lp.col_upper_ = vec![kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger];
    lp.row_lower_ = vec![-3e12];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![1e-8];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value + 3e20).abs() < 1e12);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_violated_row() {
    // min -x,  45 x - 150 z <= 29.99997,  45 x + 2250 z <= 1710
    // x <= 3 integer,  0.7 <= z <= 4  and y >= 0 integer in no row
    // The optimum is -2. The LP has a solution with x within the tolerance of 3,
    // and x = 3 violates a row by 3e-5. That used to end the first solve with an
    // error. The second solve branched on y when it dropped the solution, so it
    // dropped it for one value of y after the other, and gave up. Now the first
    // solve goes on from that solution
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.7];
    lp.col_upper_ = vec![3.0, kHighsInf, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-kHighsInf; 2];
    lp.row_upper_ = vec![29.99997, 1710.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 2, 0, 2];
    lp.a_matrix_.value_ = vec![45.0, -150.0, 45.0, 2250.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_max_nodes", 10000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value == -2.0);
    assert!(h.get_info().mip_gap == 0.0);
    assert!(h.get_info().mip_solved_again == 0);
    assert!(h.get_info().mip_node_count < 100);

    // min 14 p + 25 q - t,  p + q >= 1
    // 25 t - 90 z <= -13.0000125,  25 t + 900 z <= 680,  0.7 <= z <= 4
    // t = x + w - v <= 2  with x <= 2, w >= 0 and v >= 0 integer,  p, q binary
    // The optimum is 13, with t = 1. For each pair of w and v there is a t = 2
    // that violates a row by 1.25e-5. So the second solve could drop solutions
    // without end. A solution with t = 2 - 4.5e-7 is feasible within the
    // tolerance, so HiGHS may also end there
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![14.0, 25.0, -1.0, -1.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.7];
    lp.col_upper_ = vec![1.0, 1.0, 2.0, kHighsInf, kHighsInf, 4.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, 1.0];
    lp.row_upper_ = vec![-13.0000125, 680.0, 2.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 4, 8, 11, 13];
    lp.a_matrix_.index_ = vec![2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 0, 1];
    lp.a_matrix_.value_ = vec![25.0, 25.0, -25.0, -90.0, 25.0, 25.0, -25.0, 900.0, 1.0, 1.0, -1.0, 1.0, 1.0];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().primal_solution_status == kSolutionStatusFeasible);
    assert!(h.get_info().objective_function_value > 12.0);
    assert!(h.get_info().objective_function_value <= 13.0);

    // min x,  x - 1e6 z >= 0,  2000 x + 1000 z = 0.001  with z = 0,  x <= 2
    // integer and y >= 0 integer in no row
    // This is infeasible, but the LP has the solution x = 5e-7, which is integral
    // within the tolerance. With x = 0 the second row misses its side by 0.001,
    // which ends the first solve with an error. The second solve proves for each
    // value of x that there is no solution, but HiGHS returned the error, because
    // it had dropped one
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![2.0, kHighsInf, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.0, 0.001];
    lp.row_upper_ = vec![kHighsInf, 0.001];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 2, 0, 2];
    lp.a_matrix_.value_ = vec![1.0, -1e6, 2000.0, 1000.0];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().primal_solution_status == kSolutionStatusNone);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_many_dropped_solutions() {
    // The second row is 7 times the first one, but for 1e-7 x1 + 5e-7 x4, so x1
    // is 637 or 632 in a feasible point. The optimum is -1642963.75. Rows of
    // size 1e8 allow other values of x1 within the tolerance, and the search
    // drops hundreds of solutions that are only integral within the tolerance.
    // It gave up after 100 of them. Now it finds the optimum, as HiGHS 1.16.1
    // does, and the second solve, without presolve, proves it
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![-3.0, 6.0, 5.0, 17.0, 15.0, -4.0, 18.0, 4.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![100.0, 1000.0, 10000.0, 1.0, 1.0, 1000000.0, 1000.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![14509240.0, 101564680.0000637, -kHighsInf, -kHighsInf, 72577311.785];
    lp.row_upper_ = vec![14509240.0, 101564680.0000637, 29018479.996888, 14513030.73, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7, 14, 21, 28, 34];
    lp.a_matrix_.index_ = vec![
        1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 7,
    ];
    lp.a_matrix_.value_ = vec![
        1.625, 9.0, 27.0, 31.0, 34.0, -8.0, -8.0, 11.3750001, 63.0, 189.0, 217.0000005, 238.0, -56.0, -56.0,
        3.25, 18.0, 54.0, 62.0, 68.0, -16.000004, -16.0, 1.619, 9.0, 26.992, 2.0, 34.009, -8.0, -8.006, 8.125,
        44.999, 134.994, 155.0, 170.0, -40.0,
    ];
    for seed in 0..12 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        // a point within the tolerance can be better than the optimum
        assert!(h.get_info().objective_function_value < -1642963.75 + 1e-3);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_solve_again_many_nodes() {
    // The first solve drops solutions that violate the MIP and ends with an error.
    // The second solve, without presolve, needs more than 1000 nodes. It gave up
    // there, so the model ended as unknown, although HiGHS had the optimum. That
    // is 307.061. If each row misses by the tolerance of 1e-6 then it is 224.727
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![3.0, 3.0, 0.0, 3.0, 20.0, -2.0, 12.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![100.0, 1.0, 100.0, 1.0, 10.0, 1.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-250.6, -375.8999973, -kHighsInf];
    lp.row_upper_ = vec![-250.6, -375.8999973, -501.596];
    lp.a_matrix_.start_ = vec![0, 3, 6, 6, 9, 12, 15, 18];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![
        -5.0, -7.5, -10.007, -13.5, -20.2499993, -26.997, -3.1, -4.6500004, -6.2, 16.5, 24.75, 33.0, -15.0,
        -22.5000004, -30.0, 5.0, 7.5000004, 10.007,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value > 224.727);
    assert!(h.get_info().objective_function_value < 307.0607);

    // Here one solve after the other dropped more than 1000 solutions, and the
    // model ended with an error. The optimum is 78071.158, and the feasibility
    // tolerance allows better solutions
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![20.0, -6.0, 1.0, 1.0, 4.0, 8.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1000.0, 1.0, 10.0, 1.0, 1000.0, 10000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![18544.05, 46360.13791, 37088.09986876];
    lp.row_upper_ = vec![18544.05, 46360.13791, 37088.09986876];
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12, 15, 18];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![
        -2.1, -5.24999, -4.20000007, -25.0, -62.5, -50.0, -18.0, -44.99999, -35.99999993, -0.5, -1.25, 1.0,
        -34.0, -84.99998, -68.0, 3.75, 9.375, 7.49999999,
    ];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value < 78071.158);

    // Here the second solve had no result after 10000 nodes either. It gave up
    // there, and the model ended as unknown. Now it ends after about 1000 nodes.
    // It returns 643 to 648 with a solution that misses rows by 1e-6 at most, and
    // its bound holds for all exact solutions, which are above 700
    lp.num_col_ = 10;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 3.0, -1.0, 1.0];
    lp.col_lower_ = vec![0.0; 10];
    lp.col_upper_ = vec![1000.0, 1.0, 1000.0, 1000.0, 1.0, 60.0, 60.0, 60.0, 60.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 10];
    for col in [0, 2, 3, 9] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-11662.024, -81634.168, -746369.536126, -58294.32, 11662023.998149];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.row_upper_[2] = kHighsInf;
    lp.a_matrix_.start_ = vec![0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 46];
    lp.a_matrix_.index_.clear();
    for col in 0..9 {
        for row in 0..5 {
            lp.a_matrix_.index_.push(row);
        }
    }
    lp.a_matrix_.index_.push(3);
    lp.a_matrix_.value_ = vec![
        -47.58, -333.06, -3045.12, -237.9, 47579.999998, 23.9, 167.3, 1529.6, 119.5, -23900.0, -16.0, -112.0,
        -1024.0, -80.0, 16000.0, 7.0, 49.0, 448.0, 35.0, -7000.000002, -42.0, -293.999992, -2687.999996,
        -209.999993, 42000.0, -59.142, -413.994, -3785.088, -295.71, 59141.999993, 59.142, 413.994, 3785.088,
        295.71, -59142.0, 15.65, 109.55, 1001.6, 78.25, -15650.0, -15.65, -109.55, -1001.600009, -78.25,
        15650.0, 1.0,
    ];
    assert!(h.set_option_value("mip_max_nodes", 11000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value > 640.0);
    assert!(h.get_info().objective_function_value < 717.0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_many_dropped_solutions() {
    // min 11 a - 7 b + 10 c + 19 d,  10 a - 2.5 b + 12 d = -2191072
    // 69.99999991 a - 17.5 b + 84 d = -15337504.00001809
    // 0 <= a, d <= 1000,  0 <= b <= 1000000 integer,  c binary
    // The second row is 7 times the first one, but for errors that need a = 201.
    // The optimum is -6153016.17. The second solve finds it, and then drops more
    // than 10000 solutions that violate the second row. All columns have bounds,
    // so it ends. It gave up instead, and the model ended as unknown
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![11.0, -7.0, 10.0, 19.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1000.0, 1000000.0, 1.0, 1000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-2191072.0, -15337504.00001809];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 2, 4, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![10.0, 69.99999991, -2.5, -17.5, 12.0, 84.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value < -6153016.16);

    // The same with b + w - v in place of b, w and v integer from 0 to 1e9. Each
    // pair of w and v gives the search solutions to drop. They have bounds, but
    // it would take days to go through them, and it used to give up. The second
    // row can hold for a = 201 + 89 if both rows miss their sides by the
    // tolerance, which lowers the objective by up to 1512
    lp.num_col_ = 6;
    lp.col_cost_ = vec![11.0, -7.0, 10.0, 19.0, -7.0, 7.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1000.0, 1000000.0, 1.0, 1000.0, 1e9, 1e9];
    lp.integrality_.resize(6, HighsVarType::kInteger);
    lp.a_matrix_.start_ = vec![0, 2, 4, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![10.0, 69.99999991, -2.5, -17.5, 12.0, 84.0, -2.5, -17.5, 2.5, 17.5];
    assert!(h.set_option_value("mip_max_nodes", 50000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().primal_solution_status == kSolutionStatusFeasible);
    assert!(h.get_info().objective_function_value < -6153016.16);
    assert!(h.get_info().objective_function_value > -6153016.17 - 1512.0);
    assert!(h.get_info().mip_node_count < 50000);

    // This model is infeasible because of a coefficient of 9.951e-4 in a row
    // whose side is -2665600001435003. The third column has no part in that and
    // no upper bound. The second solve dropped a solution for one of its values
    // after the other and found none, so it never ended. Now it has the exact
    // side and proves that there is none
    lp.num_col_ = 9;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![1.0, -1.0, 0.0, 0.0, -5.0, 5.0, -2.0, 0.0, -2.9];
    lp.col_lower_ = vec![-1.0, 0.0, 0.0, 0.0, 0.0, -7e8, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 1.0, 1.0, 7e8, 1.0, 7.8e8, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 9];
    for col in [0, 5, 7] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-2665600001435003.0, -4.0, -5716143.0, -2.0, 0.0, -401996400006.2, -804073803954.47];
    lp.row_upper_ = vec![-2665600001435003.0, -3.0, -5716143.0, 1.0, 0.0, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 5, 6, 11, 14, 16, 18, 20, 24];
    lp.a_matrix_.index_ = vec![0, 5, 6, 0, 1, 6, 2, 3, 4, 5, 6, 2, 3, 4, 0, 6, 1, 3, 5, 6, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        1435000.0, 5.0, 10.0, -3.0, 1.0, 1.0, 11432286.0, 5.0, -1.0, 18.0, 36.0, -1.0, 8.0, -2.0, 3808000.0,
        -2.0, 7.0, -2.0, -515.38, -1030.76, -0.0009951, -3.0, -5716143.0, 1.0,
    ];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_node_count < 50000);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_scaled_lp() {
    // min 2 x - 2 y + 5 z,  0.001 y + 499.99999995 z = 105126955287.61839445
    // 63 z = 13245996393,  -1e7 <= x <= 1e7,  210253911 <= z <= 210253913  and
    // y free, all integer
    // This is infeasible: z = 210253911 gives y = -201868.91. The LP of the
    // second solve takes y = -201869, which misses the first row by 9e-5, more
    // than the tolerance once its scaling is taken back. The search then went
    // through the values of x, which is in no row, until it gave up
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.0, -2.0, 5.0];
    lp.col_lower_ = vec![-1e7, -kHighsInf, 210253911.0];
    lp.col_upper_ = vec![1e7, kHighsInf, 210253913.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![-105126955287.61839445, 13245996393.0];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 0, 1, 3];
    lp.a_matrix_.index_ = vec![0, 0, 1];
    lp.a_matrix_.value_ = vec![-0.001, -499.99999995, 63.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_solve_again_undecided_repair() {
    // min -2 x,  0.4 x + 803000 y = 750804999.6,  890000 y >= 832150000.000005
    // -1 <= x <= 1 integer,  y >= 0
    // This is infeasible: x = -1 gives y = 935, which misses the last row by 5e-6.
    // The first solve drops that solution and ends with an error, and the second
    // one shows that there is no other. The LP that repairs the solution ends as
    // unknown, so HiGHS returned the error
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-2.0, 0.0];
    lp.col_lower_ = vec![-1.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![750804999.6, 832150000.000005];
    lp.row_upper_ = vec![750804999.6, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 3];
    lp.a_matrix_.index_ = vec![0, 0, 1];
    lp.a_matrix_.value_ = vec![0.4, 803000.0, 890000.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_values_near_largest_double() {
    // With y = 1 the last column is 1.34e300. That is a solution, but products
    // with such a value can be undefined in extended precision, and then HiGHS
    // ended as optimal with an undefined objective. With a last column of 1e310
    // y = 1 is a solution that no double holds. So its leaf stays without a proof,
    // and y = 0 must not end as optimal
    for last in [1.34e10, 1e20 / 1e10] {
        let num_x = if last == 1.34e10 { 31 } else { 32 };
        for presolve in [kHighsOnString, kHighsOffString] {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
            assert!(h.pass_model(chain_of_equations(num_x, 1e10, last)) == HighsStatus::kOk);
            if num_x == 31 {
                // The solution misses a row by 1e284, a rounding error. Nothing tells
                // what it gains from that, so y = 0 can replace it, without a proof
                if h.run() == HighsStatus::kOk {
                    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
                    assert!(h.get_info().objective_function_value == -2.0);
                } else {
                    assert!(*h.get_model_status() == HighsModelStatus::kUnknown);
                    assert!(h.get_info().objective_function_value == 0.0);
                }
                assert!(h.get_info().mip_dual_bound == -2.0);
            } else {
                assert!(h.run() == HighsStatus::kWarning);
                assert!(*h.get_model_status() == HighsModelStatus::kUnknown);
                assert!(h.get_info().objective_function_value == 0.0);
                assert!(h.get_info().mip_dual_bound == -2.0);
            }
            for &value in &h.get_solution().col_value {
                assert!((value).is_finite());
            }
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_propagated_bound_undefined() {
    // With an infinite bound above 1e20 the columns keep bounds up to 2e299, and
    // the products with them pass the largest double. Propagation then set an
    // undefined bound, so that the LP solver refused the LP. HiGHS ended as
    // infeasible with one thread, and crashed with more. All columns can be zero
    let mut lp = chain_of_equations(23, -9e14, -9e14);
    let mut size: f64 = 1.0;
    for i in 1..22 {
        lp.col_lower_[i as usize] = if i % 2 == 1 { -size } else { -2.0 * size };
        lp.col_upper_[i as usize] = if i % 2 == 1 { 2.0 * size } else { size };
        size *= 9e14;
    }
    for threads in [1, 2] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        Highs::reset_thread_scheduler(true);
        h.set_option_value("threads", threads);
        assert!(h.set_option_value("infinite_bound", kHighsInf) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        assert!(*h.get_model_status() != HighsModelStatus::kInfeasible);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_presolved_value_too_large() {
    // Substitutions lead to coefficients of 1e19 or more in the presolved model.
    // The LP solver refuses them. HiGHS went on with an LP that has no rows and
    // no solution, and crashed. The model is feasible: x_7 = -1.6e-5, x_8 = 1e10
    // x_7 and so on along the chain to x_11 = -1.1e35, and all other columns are
    // zero
    let mut lp = HighsLp::default();
    lp.num_col_ = 12;
    lp.num_row_ = 12;
    lp.col_cost_ = vec![0.0; 12];
    lp.col_lower_ = vec![-kHighsInf; 12];
    lp.col_lower_[0] = 0.0;
    lp.col_lower_[8] = -1e19;
    lp.col_lower_[2] = -1e19;
    lp.col_lower_[1] = -1e19;
    lp.col_upper_ = vec![kHighsInf; 12];
    lp.col_upper_[0] = 1.0;
    lp.row_lower_ = vec![
        -5882352941180000.0, 0.0, -kHighsInf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.030517578125, -kHighsInf,
    ];
    lp.row_upper_ = vec![kHighsInf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.030517578125, 0.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 12];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.a_matrix_.start_ = vec![0, 2, 5, 7, 10, 12, 14, 15, 17, 20, 22, 24, 25];
    lp.a_matrix_.index_ = vec![10, 11, 0, 1, 11, 1, 2, 2, 3, 11, 3, 4, 4, 5, 5, 6, 10, 6, 7, 11, 7, 8, 8, 9, 9];
    lp.a_matrix_.value_ = vec![
        1000.0, 1.0, 1.7, -1e10, 2.5, 1.0, -1e10, 1.0, -1.1e10, -1e10, 1.0, -1.1e10, 1.0, -1e10, 1.0, -1e10,
        -1875.0, 1.0, -1e10, 1.0, 1.7, -1e10, 1.0, -1.1e10, 1.0,
    ];
    for threads in [1, 2] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        Highs::reset_thread_scheduler(true);
        h.set_option_value("threads", threads);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        assert!(*h.get_model_status() != HighsModelStatus::kInfeasible);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_objective_beyond_largest_double() {
    // With y = 1 the last column is 1e300 and its cost is -1e9, so the objective
    // is -1e309. HiGHS ended as optimal with an objective of minus infinity
    let mut lp = chain_of_equations(31, 1e10, 1e10);
    *lp.col_cost_.last_mut().unwrap() = -1e9;
    for presolve in [kHighsOnString, kHighsOffString] {
        for start in [false, true] {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            if start {
                let mut solution = HighsSolution::default();
                solution.col_value = vec![1.0, 1.0];
                while solution.col_value.len() != 32 {
                    solution.col_value.push(1e10 * *solution.col_value.last().unwrap());
                }
                h.set_solution(&solution);
            }
            h.run();
            assert!(*h.get_model_status() != HighsModelStatus::kOptimal);
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_infeasible_lp_with_side_in_doubt() {
    // min 0,  -0.9 a + 2 b - 20 c - 2.25 d = -10199145.65
    // 2 b - 20 c - 2.25 d = -10198852.25
    // -1.34991 a + 3.00005 b - 29.99996 c - 3.375 d = -15298698.04805
    // a = 326, b = 1, c = 509939, d = 33 is feasible, and b, c and d are integer.
    // Presolve leaves a row whose side has the rounding error of the old ones,
    // and whose coefficients are small. Simplex found the root LP infeasible,
    // because one column had to miss its bound by more than the tolerance, and
    // HiGHS returned that. Its ray proves nothing if a side can have that error,
    // so there is no need for a second solve
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![1000.0, 1.0, 1e6, 100.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-10199145.65, -10198852.25, -15298698.04805];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 7, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 1, 2, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-0.9, 2.0, -20.0, -2.25, 2.0, -20.0, -2.25, -1.34991, 3.00005, -29.99996, -3.375];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn infeasible_with_rows_but_no_columns_after_presolve() {
    // An infeasible model. Presolve can stop at its reduction limit when no
    // column is left, but some rows are, and these say that it is infeasible.
    // The row-wise matrix is then that of an earlier model with more rows. Only a
    // build with a sanitizer shows whether HiGHS reads past the rows that are left
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0; 8];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 9.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-5.0, -18.0, -16.0, -kHighsInf];
    lp.row_upper_ = vec![-5.0, kHighsInf, -16.0, -39.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 12, 16];
    lp.a_matrix_.index_ = vec![0, 6, 7, 2, 4, 5, 7, 1, 3, 4, 5, 7, 1, 2, 3, 7];
    lp.a_matrix_.value_ = vec![-5.0, 4.0, -6.0, -9.0, 4.0, -4.0, -3.0, -8.0, 7.0, 8.0, 8.0, 7.0, -4.0, -9.0, 4.0, -4.0];
    for limit in 0..20 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve_reduction_limit", limit) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn restart_with_lp_that_highs_refuses() {
    // min x + y,  7 x - 4e-9 y >= 490000000003,  x - y <= 69999999999.5
    // x <= 1e12 integer, y <= 1e6. The optimum is 70000000002.5. HiGHS refuses
    // the LP that a restart takes its model from, so this has no rows, and
    // presolve wrote the sizes of the old ones past its end. This checks only
    // that HiGHS returns
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1e12, 1e6];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![490000000003.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 69999999999.5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![7.0, -4e-9, 1.0, -1.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        assert!(*h.get_model_status() != HighsModelStatus::kInfeasible);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn bound_of_lp_with_unknown_status() {
    // min -6 b + 9 c + 6 e + 20 f - g
    // -4.375 a - 10 b - 2.5 c - 8.5 d + 10 e - 4.375 f - 0.875 g = -7535706.125
    // -13.1256 a - 30.0007 b - 7.5 c + 30 e - 13.1242 f - 2.625 g
    //                                                    = -22607646.8373
    // and two rows that are nearly multiples of the first one as well
    // The optimum is -4518824 with a = 1007, b = 754083, e = 961 and g = 92. At a
    // basis that is nearly singular, simplex ends with status Unknown and a
    // point that misses the rows. HiGHS took its objective as the bound of the
    // node, which cut off the optimum, and ended at -4518301
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, -6.0, 9.0, 0.0, 6.0, 20.0, -1.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![10000.0, 1e6, 1.0, 1.0, 1000.0, 1000.0, 100.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-7535706.125, -22607646.8373, -kHighsInf, -75357061.29526179];
    lp.row_upper_ = vec![-7535706.125, -22607646.8373, -52749935.609, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7, 13, 19, 25];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 4, 5, 6, 0, 1, 2, 4, 5, 6, 0, 1, 2, 4, 5, 6];
    lp.a_matrix_.value_ = vec![
        -4.375, -10.0, -2.5, -8.5, 10.0, -4.375, -0.875, -13.1256, -30.0007, -7.5, 30.0, -13.1242, -2.625,
        -30.625, -70.0, -17.5, 70.008, -30.626, -6.13, -43.75000002, -100.00000006, -25.00000007,
        100.00000003, -43.75, -8.74999991,
    ];
    // The tolerance is relative, since integers may be off by 1e-6
    let optimum: f64 = -4518824.0;
    check_optimum_of_presolve(&lp, optimum, false, 1e-9 * optimum.abs(), false);
}

#[test]
fn mip_warns_of_better_dropped_solution() {
    // min 1.005 x + 1.002 y + 400000 z,  x + y + 100000 z >= 1.05
    // x and y binary,  z <= 1.  The optimum is 1.202, with y = 1 and z = 5e-7
    // The search scales the row, and finds z = 0 as well, which misses the row by
    // 0.05. That is better by 0.2, so the user has to know that it was dropped
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.005, 1.002, 400000.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.05];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 100000.0];
    let mut h = Highs::new();
    h.set_option_value("log_to_console", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    let mut num_warning: HighsInt = 0;
    let num_warning = Arc::new(AtomicI32::new(0));
    let num_warning_in_log = num_warning.clone();
    h.set_callback(move |_, message, _, _| {
        if message.contains("dropped a better solution") {
            num_warning_in_log.fetch_add(1, Relaxed);
        }
    });
    assert!(h.start_callback(kCallbackLogging) == HighsStatus::kOk);
    let mut solve = |optimum: f64, h: &mut Highs, lp: &HighsLp| {
        num_warning.store(0, Relaxed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
        assert!(h.get_info().mip_gap == 0.0);
    };
    solve(1.202, &mut h, &lp);
    assert!(num_warning.load(Relaxed) == 1);

    // z = 0 fits here, so nothing is dropped
    lp.row_lower_ = vec![1.0];
    solve(1.002, &mut h, &lp);
    assert!(num_warning.load(Relaxed) == 0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_bound_in_doubt_of_root_lp() {
    // Four rows that are nearly multiples of each other. The root LP of the
    // reduced model is integral, and its optimum violates the model, so it is
    // dropped. A worse solution is found and is optimal in the reduced model. The
    // second solve proves the optimum. When it gave up after 100 nodes, HiGHS
    // returned "Optimal" with a bound that was 2800 below the objective
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-1.0, 15.0, 0.0, 18.0, 1.0, 0.0, 17.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![1000.0, 1000000.0, 1.0, 10.0, 1000.0, 10000.0, 10000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    for col in [0, 3, 4] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![78760485.7782, 39380242.12483113, 23632333.1749272, 157520968.41648692];
    lp.row_upper_ = vec![78760485.7782, 39380242.12483113, kHighsInf, 157520968.41648692];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7, 14, 21, 28];
    for row in 0..4 {
        for col in 0..7 {
            lp.a_matrix_.index_.push(col);
        }
    }
    lp.a_matrix_.value_ = vec![
        -35.0, 85.0, 54.9991, 21.875, 15.0, 31.2506, -14.5, -17.49999997, 42.5, 27.5, 10.9375, 7.5, 15.625,
        -7.25000006, -10.5, 25.5, 16.5, 6.56249998, 4.49999992, 9.375, -3.0, -69.99999995, 169.99999991,
        110.00000009, 43.75, 30.0, 62.49999993, -29.0,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().mip_gap == 0.0);
    assert!(approx(h.get_info().mip_dual_bound, h.get_info().objective_function_value));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_bound_of_repaired_solution() {
    // min 11 z,  440 a - 0.003 v = 3519.9721,  -6 v - w = -62.8
    // 9 w - 8 x = -396.2,  10 x + 1.966 y = 581.864,  6 y - 0.001 z = 23.9536
    // z <= 46.4. The rows fix all columns, with z = 46.4 and the objective 510.4.
    // But an error of 1e-6 in the first row grows on the way to z, so that z = 0
    // is feasible within the tolerance. Repairing the solution of the reduced
    // model leads there, and HiGHS returned the objective 0 with a bound of 510.4
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    // a, v, w, x, y, z
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 11.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![100.0, 10.0, 10.0, 100.0, 10.0, 1000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![3519.9721, -62.8, -396.2, 581.864, 23.9536, -kHighsInf];
    lp.row_upper_ = vec![3519.9721, -62.8, -396.2, 581.864, 23.9536, 185.6];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 11];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    lp.a_matrix_.value_ = vec![440.0, -0.003, -6.0, -1.0, 9.0, -8.0, 10.0, 1.966, 6.0, -0.001, 4.0];
    for sense in [ObjSense::kMinimize, ObjSense::kMaximize] {
        let sign = if sense == ObjSense::kMinimize { 1.0 } else { -1.0 };
        lp.sense_ = sense;
        lp.col_cost_[5] = 11.0 * sign;
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(sign * h.get_info().mip_dual_bound <= sign * h.get_info().objective_function_value + 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_solve_again_if_infeasible_in_doubt() {
    // min x + s,  a + 1000 x >= 1000,  y + x + 3e-4 z = 31
    // y + x - 9e-4 z = 31.000000005
    // a = 0 and y <= 30 integer,  x <= 2,  z <= 5,  s binary
    // With x = 1, y = 30 and z = 0 the last row misses by 5e-9, so the optimum is
    // 1 within the tolerance. Presolve subtracts the two equations, which gives
    // z = -4.2e-6. That misses the bound by more than the tolerance, and HiGHS
    // used to end as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    // y, a, z, x, s
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![30.0, 0.0, 5.0, 2.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![1000.0, 31.0, 31.000000005];
    lp.row_upper_ = vec![kHighsInf, 31.0, 31.000000005];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8];
    lp.a_matrix_.index_ = vec![1, 3, 0, 2, 3, 0, 2, 3];
    lp.a_matrix_.value_ = vec![1.0, 1000.0, 1.0, 3e-4, 1.0, 1.0, -9e-4, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    // Several workers explore more nodes before the solve gives up
    assert!(h.set_option_value("threads", 1) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-6);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_options().presolve == kHighsChooseString);

    // The same happens with a smaller tolerance if the last row misses by 5e-10
    assert!(h.set_option_value("mip_feasibility_tolerance", 1e-9) == HighsStatus::kOk);
    assert!(h.change_row_bounds(2, 31.0000000005, 31.0000000005) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.set_option_value("mip_feasibility_tolerance", 1e-6) == HighsStatus::kOk);
    assert!(h.change_row_bounds(2, 31.000000005, 31.000000005) == HighsStatus::kOk);

    // If a limit stops the second solve, then the model status is that of the
    // limit. HiGHS used to return the first result, infeasible
    assert!(h.set_option_value("mip_max_nodes", 0) == HighsStatus::kOk);
    assert!(h.clear_solver() == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().primal_solution_status == kSolutionStatusNone);

    // The second solve starts from a feasible start solution. The first one takes
    // it as optimal, because presolve finds no other
    let mut start = HighsSolution::default();
    start.col_value = vec![30.0, 0.0, 0.0, 1.0, 1.0];
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value == 2.0);
    assert!(h.get_info().mip_dual_bound <= 1.0);
    assert!(h.set_option_value("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);
    assert!(h.set_solution(&start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-6);

    // The start has 5e-7 for a semi-continuous column t in [1, 2], and the row
    // 1000 t + w = 5e-4 holds. For the MIP solver, t is 1 and the row is
    // violated. If the second solve finds nothing, then there is no solution to
    // return
    let mut semi = lp.clone();
    semi.num_col_ += 2;
    semi.num_row_ += 1;
    semi.col_cost_.extend([0.0, 0.0]);
    semi.col_lower_.extend([1.0, 0.0]);
    semi.col_upper_.extend([2.0, 5e-4]);
    semi.integrality_.push(HighsVarType::kSemiContinuous);
    semi.integrality_.push(HighsVarType::kContinuous);
    semi.row_lower_.push(5e-4);
    semi.row_upper_.push(5e-4);
    semi.a_matrix_.start_.push(10);
    semi.a_matrix_.index_.extend([5, 6]);
    semi.a_matrix_.value_.extend([1000.0, 1.0]);
    let mut semi_start = start.clone();
    semi_start.col_value.extend([5e-7, 0.0]);
    assert!(h.set_option_value("mip_max_nodes", 0) == HighsStatus::kOk);
    assert!(h.pass_model(semi.clone()) == HighsStatus::kOk);
    assert!(h.set_solution(&semi_start) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kWarning);
    assert!(*h.get_model_status() == HighsModelStatus::kSolutionLimit);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().objective_function_value == kHighsInf);
    assert!(h.set_option_value("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);

    // With 0.1 u + 0.1 v - w in the objective, 3 u + 5 v - 7 w >= 0,
    // -2 u + 9 v - 4 w >= -1 and 6 u - v - 3 w >= -2, the MIP is unbounded, since
    // u, v and w can grow together. Without a solution, HiGHS says that it is
    // infeasible or unbounded. That is a result
    let mut ray = lp.clone();
    ray.num_col_ += 3;
    ray.num_row_ += 3;
    ray.col_cost_.extend([0.1, 0.1, -1.0]);
    ray.col_lower_.extend(vec![0.0; 3]);
    ray.col_upper_.extend(vec![kHighsInf; 3]);
    ray.integrality_.extend(vec![HighsVarType::kContinuous; 3]);
    ray.row_lower_.extend([0.0, -1.0, -2.0]);
    ray.row_upper_.extend(vec![kHighsInf; 3]);
    ray.a_matrix_.start_.extend([11, 14, 17]);
    ray.a_matrix_.index_.extend([5, 6, 7, 5, 6, 7, 5, 6, 7]);
    ray.a_matrix_.value_.extend([3.0, 5.0, -7.0, -2.0, 9.0, -4.0, 6.0, -1.0, -3.0]);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    assert!(h.pass_model(ray.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    h.set_option_value("mip_heuristic_run_feasibility_jump", true);

    // With x <= 0.99 the MIP is infeasible with a larger tolerance as well
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.change_col_bounds(3, 0.0, 0.99) == HighsStatus::kOk);
    assert!(h.clear_solver() == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 0);

    // z >= 100 and 100 z <= 9999.99999, with 10 binary columns in no row. That
    // misses by less than the tolerance of the check. Only presolve finds that
    // the row is violated for any value of the binary columns. The second solve
    // proves it in the root node
    let mut free = HighsLp::default();
    free.num_col_ = 11;
    free.num_row_ = 1;
    for col in 0..free.num_col_ {
        free.col_cost_.push((col + 1) as f64);
    }
    free.col_lower_ = vec![0.0; 11];
    free.col_lower_[10] = 100.0;
    free.col_upper_ = vec![1.0; 11];
    free.col_upper_[10] = kHighsInf;
    free.integrality_ = vec![HighsVarType::kInteger; 11];
    free.integrality_[10] = HighsVarType::kContinuous;
    free.row_lower_ = vec![-kHighsInf];
    free.row_upper_ = vec![9999.99999];
    free.a_matrix_.format_ = MatrixFormat::kRowwise;
    free.a_matrix_.start_ = vec![0, 1];
    free.a_matrix_.index_ = vec![10];
    free.a_matrix_.value_ = vec![100.0];
    assert!(h.pass_model(free.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
    assert!(h.get_info().mip_solved_again == 1);
    assert!(h.get_info().mip_node_count < 200);

    // min w,  5 b + 2 c + 8 w <= 55,  4 a + 5 b - 5 c - 9 w = -42,
    // 5 a - 8 w <= -32,  a <= 10, b <= 2, c <= 1 and w <= 8 integer
    // The MIP solver finds w = 6, which is optimal, and restarts. Presolve then
    // finds that there is no better solution, and that is not in doubt
    lp.num_col_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0; 4];
    lp.col_upper_ = vec![10.0, 2.0, 1.0, 8.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-kHighsInf, -42.0, -kHighsInf];
    lp.row_upper_ = vec![55.0, -42.0, -32.0];
    lp.a_matrix_.start_ = vec![0, 3, 7, 9];
    lp.a_matrix_.index_ = vec![1, 2, 3, 0, 1, 2, 3, 0, 3];
    lp.a_matrix_.value_ = vec![5.0, 2.0, 8.0, 4.0, 5.0, -5.0, -9.0, 5.0, -8.0];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value == 6.0);
    assert!(h.get_info().mip_solved_again == 0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_infeasible_by_propagation() {
    for section in 0..5 {
        // min j,  x + y <= 9.99995,  x >= 5,  y >= 5,  j binary in no row
        // The row misses by 5e-5. Presolve finds that with a tolerance of 1e-6, but
        // not with 1e-4, so HiGHS used to solve the MIP again without presolve. The
        // bounds of x and y prove that it is infeasible
        let mut lp = HighsLp::default();
        lp.num_col_ = 3;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![0.0, 0.0, 1.0];
        lp.col_lower_ = vec![5.0, 5.0, 0.0];
        lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0];
        lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
        lp.row_lower_ = vec![-kHighsInf];
        lp.row_upper_ = vec![9.99995];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        let mut solve = |model: &HighsLp, solved_again: i32, h: &mut Highs| {
            assert!(h.pass_model(model.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kInfeasible);
            assert!(h.get_info().mip_solved_again == solved_again);
        };
        if section == 0 {
            // bounds of the columns
            solve(&lp, 0, &mut h);
        }
        if section == 1 {
            // bound that follows from other rows
            // Now x >= 5 follows from  x - 5 i >= 0  and  -3 i <= -1  with i integer
            lp.num_col_ = 4;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0];
            lp.col_lower_ = vec![0.0, 5.0, 0.0, 0.0];
            lp.col_upper_.push(9.0);
            lp.integrality_.push(HighsVarType::kInteger);
            lp.row_lower_ = vec![-kHighsInf, 0.0, -kHighsInf];
            lp.row_upper_ = vec![9.99995, kHighsInf, -1.0];
            lp.a_matrix_.start_ = vec![0, 2, 4, 5];
            lp.a_matrix_.index_ = vec![0, 1, 0, 3, 3];
            lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -5.0, -3.0];
            solve(&lp, 0, &mut h);
        }
        // The other models are in doubt, as they have a point within the tolerance
        if section == 2 {
            // miss of the row and of two bounds
            // The row misses by 1.5e-6, but x and y may also miss their bounds
            lp.row_upper_[0] = 9.9999985;
            solve(&lp, 1, &mut h);
        }
        if section == 3 {
            // miss of a bound and of integrality
            // x + y <= 5.4,  x >= 5.0000015 integer,  y >= 0
            // x = 5.0000005 misses the bound by 1e-6 and an integer by 5e-7
            lp.col_lower_ = vec![5.0000015, 0.0, 0.0];
            lp.integrality_[0] = HighsVarType::kInteger;
            lp.row_upper_[0] = 5.4;
            solve(&lp, 1, &mut h);
        }
        if section == 4 {
            // bound that is much larger than the tolerance
            // 3 x >= 6e10 - 1  with x integer,  y <= 2e10,  x - y <= -1.5e-6
            // So x >= 2e10. The doubles next to 2e10 differ by 4e-6, and the miss of
            // 1e-6 that x and y may have must not be lost in rounding. The second solve
            // finds x = y = 2e10, as the row has room for rounding errors of its terms.
            // No solution meets the row without it, so there may be no proof
            lp.num_row_ = 2;
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.col_upper_[1] = 2e10;
            lp.integrality_[0] = HighsVarType::kInteger;
            lp.row_lower_ = vec![6e10 - 1.0, -kHighsInf];
            lp.row_upper_ = vec![kHighsInf, -1.5e-6];
            lp.a_matrix_.start_ = vec![0, 1, 3];
            lp.a_matrix_.index_ = vec![0, 0, 1];
            lp.a_matrix_.value_ = vec![3.0, 1.0, -1.0];
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            h.run();
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal || *h.get_model_status() == HighsModelStatus::kUnknown);
            assert!(h.get_info().mip_solved_again == 1);
            assert!(h.get_info().objective_function_value == 0.0);
            assert!(h.get_info().mip_dual_bound <= 0.0);
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn integral_row_tiny_coefficient() {
    // min x,  100 x + 1e-8 y = 500000000.2
    // x <= 1e7,  19999999 <= y <= 20000001,  x, y integer
    // The only value of x is 5000000. Presolve used to take y as a multiple of
    // 100 x with the factor 0, since 1e-10 is that close to an integer. Then the
    // side had to be a multiple of 100, and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 19999999.0];
    lp.col_upper_ = vec![1e7, 20000001.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![500000000.2];
    lp.row_upper_ = vec![500000000.2];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![100.0, 1e-8];
    check_optimum_of_presolve(&lp, 5000000.0, false, 1e-6, false);
}

#[test]
fn term_within_rounding_error() {
    // min x,  993000 x + 6e-12 y >= 993000.000000000078,  y = 13
    // x <= 1,  y <= 14,  and an integer column in no row
    // The optimum is 1. The doubles next to the side are 1.2e-10 apart, and it is
    // rounded to the value that the row has with y = 14. So presolve took x and y
    // as forced to their upper bounds, and the model ended as infeasible.
    // Propagation did the same without presolve
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 14.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![993000.000000000078, 13.0];
    lp.row_upper_ = vec![kHighsInf, 13.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 3];
    lp.a_matrix_.index_ = vec![0, 1, 1];
    lp.a_matrix_.value_ = vec![993000.0, 6e-12, 1.0];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // min y,  x - 2^-35 y = -17 - 82 * 2^-35,  b + 2^-31 x >= 2 - 17 * 2^-31
    // -17 <= x <= 8,  y <= 99 with a row y <= 6050,  b <= 2 integer
    // The optimum is 82, as x >= -17. Presolve substitutes x, and that gives y
    // the coefficient 2^-66 in the second row. That row then seemed to force y to
    // its upper bound. The rounding error of the first side is worth 0.006 of y
    let a = 2.0_f64.powi(-35);
    let c = 2.0_f64.powi(-31);
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, 0.0];
    lp.col_lower_ = vec![-17.0, 0.0, 0.0];
    lp.col_upper_ = vec![8.0, 99.0, 2.0];
    lp.row_lower_ = vec![-17.0 - 82.0 * a, -kHighsInf, 2.0 - 17.0 * c];
    lp.row_upper_ = vec![-17.0 - 82.0 * a, 6050.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 1, 0, 2];
    lp.a_matrix_.value_ = vec![1.0, -a, 1.0, c, 1.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value <= 82.0 + 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn dropped_term_of_equation() {
    // min w,  1.00000000000005 y + z - 2e-12 w = 0,  y + z = 0
    // y <= 1e6 and 20000 <= w <= 1e6 integer,  z free
    // The optimum is 20000 with y = 800000 and z = -800000. Presolve substitutes
    // z and drops the 5e-14 y that is left, since 5e-14 can be a rounding error.
    // The row then said that w is 0, so presolve found the model infeasible, and
    // HiGHS had to solve it again without presolve
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    // y, z, w
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 20000.0];
    lp.col_upper_ = vec![1e6, kHighsInf, 1e6];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 0.0];
    lp.row_upper_ = vec![0.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![1.00000000000005, 1.0, -2e-12, 1.0, 1.0];
    check_optimum_of_presolve(&lp, 20000.0, false, 1e-6, false);
}

#[test]
fn integral_scale_rounds_to_zero() {
    // min x - y + 2 z - u
    // x + 1.0000000000015 y + 0.5 z + w = 5,  y + w = 0,  x - z + u >= -4
    // x <= 9,  y <= 1e8,  u <= 5,  all integer,  -3 <= z <= 20,  w free
    // The optimum is -100000003.0006, with y = 1e8. Presolve substitutes w, and
    // y keeps the coefficient 1.5e-12 in the first row. A scale that rounded it
    // to zero made z a multiple of 2, and only y = 0 was left. HiGHS returned -3
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, -1.0, 2.0, 0.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, -3.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![9.0, 1e8, 20.0, kHighsInf, 5.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![5.0, 0.0, -4.0];
    lp.row_upper_ = vec![5.0, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 6, 9];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 1, 3, 0, 2, 4];
    lp.a_matrix_.value_ = vec![1.0, 1.0000000000015, 0.5, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0];
    // z costs 2 and has the coefficient 0.5, so both equations have a dual of
    // size 4. A point that misses each of them by the feasibility tolerance can
    // be better than the optimum by 8e-6
    check_optimum_of_presolve(&lp, -100000003.0006, false, 8e-6, false);

    // min x,  x + 0.999999999999 y + 1.0000000000003 w + z + v = 3
    // y + z = 3,  w + v = 0,  -x + 6 y <= 13
    // x <= 9,  y, w <= 1e6,  all integer,  z, v free
    // The optimum is 0. Presolve substitutes z and v, and y and w keep
    // coefficients of 1e-12 and 3e-13. As the scale rounded both to zero, HiGHS
    // took the residue of the side modulo 0, and crashed
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![9.0, 1e6, 1e6, kHighsInf, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![3.0, 3.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![3.0, 3.0, 0.0, 13.0];
    lp.a_matrix_.start_ = vec![0, 5, 7, 9, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 1, 3, 2, 4, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 0.999999999999, 1.0000000000003, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 6.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn integral_scale_magnifies_side_error() {
    // min b,  29 a - 200 y = -8411,  40 x + 0.9 z >= 13
    // 600 b + 8e-11 x - 4000 y = -168799.999999999992
    // -2 <= a <= 1 and b <= 2 integer,  -15 <= x <= 0.10001,  y <= 43,  z <= 10
    // The optimum is 0 with a = 1, x = 0.1, y = 42.2 and z = 10. Presolve
    // substitutes y, and the last row becomes 600 b - 580 a + 8e-11 x = -580.
    // That made x a multiple of 2.5e11, although no value of x changes the row by
    // more than 2e-9. So x was fixed at 0, and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    // a, b, x, y, z
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-2.0, 0.0, -15.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 2.0, 0.10001, 43.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-8411.0, 13.0, -168799.999999999992];
    lp.row_upper_ = vec![-8411.0, kHighsInf, -168799.999999999992];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 7];
    lp.a_matrix_.index_ = vec![0, 3, 2, 4, 1, 2, 3];
    lp.a_matrix_.value_ = vec![29.0, -200.0, 40.0, 0.9, 600.0, 8e-11, -4000.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn integral_row_large_side() {
    // min x + z,  600000 x - 1100000 y + 7 z = 300000000007
    // x, y <= 1e6,  z <= 9,  all integer
    // The optimum is 500001. Presolve substitutes z = 1e5 w + 1. It computed the
    // 1 from a product that no double can hold, and got another value. So the
    // solution of the reduced model violated the row
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1e6, 1e6, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![300000000007.0];
    lp.row_upper_ = vec![300000000007.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![600000.0, -1100000.0, 7.0];
    check_optimum_of_presolve(&lp, 500001.0, false, 1e-6, false);

    // min x,  x - 2e7 y + 3e7 z = 0,  5 <= x <= 3e7,  y, z <= 10,  all integer
    // The optimum is 1e7. Presolve substitutes x = 1e7 w, and 5e-7 <= w was
    // rounded to 0 <= w. Without presolve, y = 2.5e-7 passes as an integer
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![5.0, 0.0, 0.0];
    lp.col_upper_ = vec![3e7, 10.0, 10.0];
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.value_ = vec![1.0, -2e7, 3e7];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 1e7).abs() < 1e-6);
    assert!(h.get_info().mip_solved_again != 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn implied_integral_side_error() {
    // min c,  5.6 a + 8e-7 b = 95111105.6185584,  6.4 b - 1.7 c = 148463.8
    // |a| <= 1e8,  b free,  |c| <= 1e6,  all integer
    // The optimum is 2, with a = 16984126 and b = 23198. The first row is a
    // multiple of 8e-7, but the double next to its side misses that multiple by
    // more than the tolerance after a division by 8e-7. So presolve found that
    // no integral b meets the row, and the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-1e8, -kHighsInf, -1e6];
    lp.col_upper_ = vec![1e8, kHighsInf, 1e6];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![95111105.6185584, 148463.8];
    lp.row_upper_ = vec![95111105.6185584, 148463.8];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![5.6, 8e-7, 6.4, -1.7];
    check_optimum_of_presolve(&lp, 2.0, false, 1e-6, false);
}

#[test]
fn reduced_side_of_decimal_row() {
    // min -2 a + 3 b + 9 c
    // 0.0069 a + 0.004 b + 0.0031 c + 90000 d = 358470000.0375
    // a <= 7,  b <= 3,  c <= 15,  d <= 4167,  all integer
    // The optimum is 61, with a = 1, b = 3, c = 6 and d = 3983. Presolve fixes d,
    // and the side 0.0375 that is left had the rounding error of the first one,
    // 2.4e-8. In the units of the coefficients, which are multiples of 1e-4, that
    // is 2.4e-4 from an integer. So the search found no solution
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-2.0, 3.0, 9.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![7.0, 3.0, 15.0, 4167.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![358470000.0375];
    lp.row_upper_ = vec![358470000.0375];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![0.0069, 0.004, 0.0031, 90000.0];
    check_optimum_of_presolve(&lp, 61.0, false, 1e-6, false);
}

#[test]
fn reduced_side_of_small_coefficient() {
    // min -y,  72 x + 4e-5 y <= -36150924671.99996,  y <= 3
    // -502096176 <= x <= -502095176,  all integer
    // The optimum is -1, with x at its lower bound. Presolve fixes x there. The
    // side 4e-5 that is left has the rounding error of the first one, 1.9e-6,
    // and that is 0.05 in the units of y. So its bound was rounded down to 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, -1.0];
    lp.col_lower_ = vec![-502096176.0, 0.0];
    lp.col_upper_ = vec![-502095176.0, 3.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-36150924671.99996];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![72.0, 4e-5];
    check_optimum_of_presolve(&lp, -1.0, false, 1e-6, false);
}

#[test]
fn side_error_of_singleton_row_near_one() {
    // max x,  -0.2 a = -191144,  41 a + 4e-9 x <= 39184521.954253476
    // 4.2 x + 4e-9 y = 2051966149.8000000348
    // |a| <= 1e6 and x integer,  -15 <= y <= 56
    // The optimum is 488563369 with a = 955720 and y = 8.7. The second row then
    // says 4e-9 x <= 1.954253476, and the rounding error of the side is worth
    // 0.93 of x. The bound was rounded down to 488563368, which left no solution
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    // a, x, y
    lp.col_cost_ = vec![0.0, 1.0, 0.0];
    lp.sense_ = ObjSense::kMaximize;
    lp.col_lower_ = vec![-1e6, 0.0, -15.0];
    lp.col_upper_ = vec![1e6, kHighsInf, 56.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-191144.0, -kHighsInf, 2051966149.8000000348];
    lp.row_upper_ = vec![-191144.0, 39184521.954253476, 2051966149.8000000348];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 5];
    lp.a_matrix_.index_ = vec![0, 0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![-0.2, 41.0, 4e-9, 4.2, 4e-9];
    check_optimum_of_presolve(&lp, 488563369.0, false, 1e-6, false);
}

#[test]
fn mip_scale_row_of_large_terms() {
    // Presolve scaled a row so that its largest coefficient of a continuous
    // column became about one, whatever else the row has
    let mut lp = HighsLp::default();
    lp.num_row_ = 2;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // min x + y,  7 x - 4e-9 y >= 490000000003,  x - y <= 69999999999.5
    // The optimum has x = 70000000001 and y = 1.5. The scaled side was 1.3e20,
    // which counts as infinite, so the LP was refused
    lp.num_col_ = 2;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1e12, 1e6];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![490000000003.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 69999999999.5];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![7.0, -4e-9, 1.0, -1.0];
    check_optimum_of_presolve(&lp, 70000000002.5, false, 1e-6, false);

    // min x + z,  7 x + z + 2 y >= 2016,  3e11 z + 1e-4 y = 0.0999
    // The optimum has x = 3, z = 0 and y = 999. The scaled coefficient of z was
    // 2.5e15, so the LP was refused, and HiGHS crashed without presolve
    lp.num_col_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![10.0, 1.0, 1000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![2016.0, 0.0999];
    lp.row_upper_ = vec![kHighsInf, 0.0999];
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 1, 2];
    lp.a_matrix_.value_ = vec![7.0, 1.0, 2.0, 3e11, 1e-4];
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);
}

#[test]
fn forcing_row_small_coefficient() {
    // min z,  -x + y + 1e-8 z = -999999998.99999,  -x + z = -999999000
    // x >= 1e9,  y <= 1,  z <= 1002
    // The optimum is 1000, with x = 1e9 and y = 1. The upper bounds of y and z
    // take the first row to 2e-8 above its side, where doubles are 1.2e-7 apart.
    // So presolve took the row to force z to 1002, and the model ended as
    // infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 1.0];
    lp.col_lower_ = vec![1e9, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 1.0, 1002.0];
    lp.row_lower_ = vec![-999999998.99999, -999999000.0];
    lp.row_upper_ = vec![-999999998.99999, -999999000.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, 1e-8, -1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger];
    check_optimum_of_presolve(&lp, 1000.0, false, 1e-6, false);
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    check_optimum_of_presolve(&lp, 1000.0, false, 1e-6, false);
}

#[test]
fn mip_scale_up_tiny_coefficient() {
    // min x,  0.09 x + 2e-12 y = 0.090000000002,  x binary,  y = 1
    // The optimum is 1. The row was scaled so that the coefficient of the only
    // continuous column is about 1. That multiplied the row by 2^39. The rounding
    // error of the side was then larger than the feasibility tolerance, and
    // without presolve the model ended as infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0];
    lp.col_lower_ = vec![0.0, 1.0];
    lp.col_upper_ = vec![1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.090000000002];
    lp.row_upper_ = vec![0.090000000002];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![0.09, 2e-12];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // min x + y,  4e-8 x + 2e-4 w + 5e-8 v = 0.00040008
    //             1e-7 y - 10 v = 84.080774,  z - v = 6
    // |x| <= 1e8, |y| <= 1e9, w <= 3 and z <= 3 integer,  v >= -4
    // Presolve substitutes v = 1e-8 y - 8.4080774. The first row then has the
    // term 5e-16 y, which is worth 12 units of x. The row was scaled up by no
    // more than 2^10, so the coefficient was dropped when the LP was loaded. The
    // LP then gave x >= -4987.5, and HiGHS ended at 440817747. The optimum has x
    // = -4993
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 1.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![-1e8, -1e9, 0.0, 0.0, -4.0];
    lp.col_upper_ = vec![1e8, 1e9, 3.0, 3.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.00040008, 84.080774, 6.0];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 3, 5, 7];
    lp.a_matrix_.index_ = vec![0, 2, 4, 1, 4, 3, 4];
    lp.a_matrix_.value_ = vec![4e-8, 2e-4, 5e-8, 1e-7, -10.0, 1.0, -1.0];
    check_optimum_of_presolve(&lp, 440802747.0, false, 1e-6, false);
}

#[test]
fn mip_repair_lp_violated_after_unscaling() {
    // With the integer columns fixed, simplex solves the scaled LP that repairs
    // the point. A row is violated after unscaling, and no pivot is large enough
    // to repair it, so the status is unknown. The point was then dropped, and the
    // MIP was declared infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, -1e-8, 2e-10, -4e-8, 0.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![1.0, 4.0, 3.0, 5.0, kHighsInf, kHighsInf, 5.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    for i_col in 0..4 {
        lp.integrality_[i_col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![200070.0, -kHighsInf, 19078.9999507, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, -159691.0, kHighsInf, -112951.5, 500039.5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 8, 14, 19, 22];
    lp.a_matrix_.index_ = vec![1, 3, 6, 0, 1, 2, 3, 5, 1, 2, 3, 5, 6, 7, 0, 3, 4, 6, 7, 4, 6, 7];
    lp.a_matrix_.value_ = vec![
        8.0, 40000.0, 8.0, 9.0, 7000.0, -70000.0, -40.0, 9.0, 5.0, 9.0, 5.0, 7.0, 300.0, 7.0, -9000.0,
        -20000.0, 2.0, 9.0, -4000.0, 2.0, 8.0, 5e5,
    ];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().primal_solution_status == kSolutionStatusFeasible);
    assert!(h.get_info().mip_solved_again == 0);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn network_cut_small_demand() {
    // a fixed-charge network where three nodes demand 3e-7, less than the
    // feasibility tolerance. a point that leaves them unserved is accepted, and
    // the optimum is then 1467. a cut-set inequality that forces an arc open for
    // such a demand cuts that point off: HiGHS then returned 1962 with presolve
    // and 2080 without
    let model_file = crate::instance("network-cut-small-demand.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    for presolve in [kHighsChooseString, kHighsOffString] {
        h.set_option_value("presolve", presolve);
        h.set_option_value("mip_rel_gap", 0);
        h.set_option_value("mip_abs_gap", 0);
        h.clear_solver();
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 1467.0).abs() < 1e-3);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn cmir_large_side() {
    // scaled for a cMIR cut, a side becomes 1.8e15, where doubles are 0.25 apart.
    // rounded to a double it reached the next integer, and the cut removed the
    // optimum of -998. HiGHS then returned 2
    let model_file = crate::instance("cmir-large-side.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..3 {
            h.set_option_value("presolve", presolve);
            h.set_option_value("random_seed", seed);
            h.clear_solver();
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value + 998.0).abs() < 1e-6);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_best_first_strong_branching() {
    // The option only picks other branching columns, so the optimum stays, and
    // the deterministic search stays repeatable
    let model_file = crate::instance("dcmulti.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_best_first_strong_branching", true) == HighsStatus::kOk);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for threads in [1, 8] {
        Highs::reset_thread_scheduler(true);
        h.set_option_value("threads", threads);
        let mut nodes: i64 = -1;
        let mut iterations: HighsInt = -1;
        for repeat in 0..2 {
            assert!(h.read_model(&model_file) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            let info = h.get_info();
            assert!((info.objective_function_value - 188182.0).abs() < 1e-3);
            if repeat > 0 {
                assert!(info.mip_node_count == nodes);
                assert!(info.simplex_iteration_count == iterations);
            }
            nodes = info.mip_node_count;
            iterations = info.simplex_iteration_count;
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_large_duals() {
    // min 8 a - 3 b + 3 x + 6 y,  3 a + 0.1 x + 90000 y = 31950000.1,
    // -58000 x + 40900000 y >= 14519441998.6,  4 b + 600 x + 62000 y >= 22010592,
    // sum_j w_j z_j = 3000,  a and z binary,  b in {-2, ..., 1},  x <= 1,
    // y <= 355,  x and y >= 0
    // The optimum is 2130 at a = 0, b = x = 1 and y = 355. There the reduced cost
    // of y is -2.7e6. What the certificate of the node LP kernel charges for it
    // kept the bound of each node 0.005 below the optimum. So no node closed, and
    // the search went through the solutions of the last row, which cost nothing
    let w = vec![677.0, 158.0, 244.0, 945.0, 310.0, 593.0, 178.0, 117.0, 39.0, 184.0, 734.0, 634.0, 995.0, 764.0];
    let num_z = w.len() as i32;
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.add_var(0.0, 1.0);
    h.add_var(-2.0, 1.0);
    h.add_var(0.0, 1.0);
    h.add_var(0.0, 355.0);
    let cost = vec![8.0, -3.0, 3.0, 6.0];
    for col in 0..4 {
        h.change_col_cost(col, cost[col as usize]);
    }
    let mut z = vec![0; num_z as usize];
    for j in 0..num_z {
        z[j as usize] = 4 + j;
        h.add_var(0.0, 1.0);
    }
    for col in 0..4 + num_z {
        if col != 2 && col != 3 {
            h.change_col_integrality(col, HighsVarType::kInteger);
        }
    }
    let a_x_y = vec![0, 2, 3];
    let b_x_y = vec![1, 2, 3];
    let row0 = vec![3.0, 0.1, 90000.0];
    let row1 = vec![-58000.0, 40900000.0];
    let row2 = vec![4.0, 600.0, 62000.0];
    h.add_row(31950000.1, 31950000.1, 3, &a_x_y, &row0);
    h.add_row(14519441998.6, kHighsInf, 2, &a_x_y[1..], &row1);
    h.add_row(22010592.0, kHighsInf, 3, &b_x_y, &row2);
    h.add_row(3000.0, 3000.0, num_z, &z, &w);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for kernel in [true, false] {
        h.set_option_value("mip_node_lp_kernel", kernel);
        for seed in 0..3 {
            h.set_option_value("random_seed", seed);
            h.clear_solver();
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!((h.get_info().objective_function_value - 2130.0).abs() < 0.1);
            assert!(h.get_info().mip_node_count < 100);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_rounded_objective() {
    // min 13 x - 0.62 a - 0.17 b + 0.41 c - 0.59 d,
    // 0.01 x + 62 a + 17 b - 41 c + 59 d = 51376204.06,  x >= 0,
    // a, b, c and d integer
    // The integers add up to 51376204 at most, so x is at least 6, and the
    // optimum is 78 - 513762.04. Rounding takes the bound of an LP further below
    // that than the limit is, though by less than the tolerance of an objective
    // of this size. Such a bound has to close the node
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    let cost = vec![13.0, -0.62, -0.17, 0.41, -0.59];
    let lower = vec![0.0, 0.0, 100.0, -1000000.0, 100000.0];
    let upper = vec![kHighsInf, 10000.0, 100100.0, 0.0, 200000.0];
    let row = vec![0.01, 62.0, 17.0, -41.0, 59.0];
    let index = vec![0, 1, 2, 3, 4];
    for col in 0..5 {
        h.add_var(lower[col as usize], upper[col as usize]);
        h.change_col_cost(col, cost[col as usize]);
        if col > 0 {
            h.change_col_integrality(col, HighsVarType::kInteger);
        }
    }
    h.add_row(51376204.06, 51376204.06, 5, &index, &row);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    // The test sets the cut rounds of the root itself. With fewer of them one
    // thread needs over 10,000 nodes whatever the bound, and with these the root
    // closes the model if the bound does
    h.set_option_value("mip_root_sepa_rounds_factor", 2.0);
    h.set_option_value("mip_max_nodes", 1000);
    h.set_option_value("mip_node_lp_kernel", true);
    for seed in 0..3 {
        h.set_option_value("random_seed", seed);
        h.clear_solver();
        h.run();
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 513684.04).abs() < 1e-3);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_undecided_proof() {
    // At the optimum the row duals reach 1e10. Neither the bound of the node LP
    // kernel nor the better one of the proof of HiGHS reaches the objective then.
    // With the better one all integer columns were fixed, so that there was
    // nothing left to branch on and the node was given up. It has to be split
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    let num_col: HighsInt = 8;
    let cost = vec![-6.0, 20.0, -9.0, 13.0, 13.0, -1.0, 0.0, 0.0];
    let upper = vec![4.0, 100.0, 100.0, 1000.0, 1.0, 1000.0, 60.0, 60.0];
    let integer = vec![false, false, false, true, true, false, true, true];
    for col in 0..num_col {
        h.add_var(0.0, upper[col as usize]);
        h.change_col_cost(col, cost[col as usize]);
        if integer[col as usize] {
            h.change_col_integrality(col, HighsVarType::kInteger);
        }
    }
    let lower_side = vec![60436.7087, 966987.3382105, -kHighsInf, -27090021.37436, -kHighsInf];
    let upper_side = vec![60436.7087, kHighsInf, -9030007.1, kHighsInf, -253892070.9999];
    let rows = vec![vec![
        -2.0, 3.0, -37.91, 46.0, 89.0, 54.909, 22.6, 37.9,
    ], vec![
        -31.999997, 48.0, -606.56, 736.0, 1424.0, 878.544, 361.6, 606.4,
    ], vec![
        0.0, -12000.1, 0.0, 0.0, 1600.0, -11000.0, 0.0, 0.0,
    ], vec![
        0.0, -36000.3, 0.0, 0.0, 4800.0, -33000.0001, 0.0, 0.0,
    ], vec![0.0, -120001.0, 0.0, 0.0, 16000.0001, -330000.0, 0.0, 0.0]];
    for row in 0..rows.len() {
        let mut index: Vec<i32> = Vec::new();
        let mut value: Vec<f64> = Vec::new();
        for col in 0..num_col {
            if rows[row][col as usize] == 0.0 {
                continue;
            }
            index.push(col);
            value.push(rows[row][col as usize]);
        }
        h.add_row(lower_side[row], upper_side[row], index.len() as i32, &index, &value);
    }
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    h.set_option_value("mip_node_lp_kernel", true);
    // The exact optimum is 1932477307 / 379100 = 5097.5397, and a point within
    // the tolerances is better by 1.2e-3
    let optimum = 1932477307.0 / 379100.0;
    for seed in 0..3 {
        h.set_option_value("random_seed", seed);
        h.clear_solver();
        h.run();
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - optimum).abs() < 5e-3);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_no_bound_to_pay_with() {
    // min 1e-4 x + 9.5e-7 y + 97 b,  100 x + y + z >= 1e8,  x + 100 y <= 2e10,
    // z <= 2e8 b,  x, y and z >= 0,  b binary
    // The optimum is 95 at y = 1e8. The node LP kernel took x = 1e6 or b = 1 for
    // optimal: the reduced cost of y is negative there, but within the dual
    // tolerance. It is worth 2 or more, since y has no upper bound
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1e-4, 9.5e-7, 0.0, 97.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![1e8, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 2e10, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![100.0, 1.0, 1.0, 1.0, 100.0, 1.0, -2e8];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_node_lp_kernel", true) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_heuristic_effort", 0.0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_heuristic_run_feasibility_jump", false) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 95.0).abs() < 1e-3);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_integral_solution() {
    // min 2e8 x0 + 1e9 x1 + 1e8 x2 + 1e8 z,  6 x0 + x1 + z >= 14.5,  x2 >= 0.5
    // x0 + 8 x1 >= 17.5,  y >= x0,  0 <= z <= 1.5,  x and y >= 0 integer
    // The optimum is 2.55e9. The certified bound of a node LP allows for rounding
    // errors of more than the 1e-6 by which a solution has to be better at zero
    // gaps. So a node whose LP solution is an optimal one stayed open, and the
    // search branched on y without end
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 1, 4, 2, 0, 1, 0, 3];
    lp.a_matrix_.value_ = vec![6.0, 1.0, 1.0, 1.0, 1.0, 8.0, -1.0, 1.0];
    lp.col_cost_ = vec![2e8, 1e9, 1e8, 0.0, 1e8];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.5];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[4] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![14.5, 0.5, 17.5, 0.0];
    lp.row_upper_ = vec![kHighsInf; 4];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("presolve", kHighsOffString) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_rel_gap", 0.0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0.0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_node_lp_kernel", true) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_max_nodes", 1000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for seed in 0..10 {
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.clear_solver() == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(approx(h.get_info().objective_function_value, 2.55e9));
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn node_lp_kernel_big_m_integers() {
    // Fixed charges: min c'x + f'y with x <= upper y, each such row scaled, and
    // the sum of x at least a demand. The node LP kernel used to return points
    // with y at 1e-16, which the coefficients turn into violations of up to 1e-7
    let upper = vec![37.0, 25.0, 42.0, 27.0, 11.0, 17.0, 7.0, 38.0, 30.0, 28.0];
    let cost = vec![3.0, 1.0, 9.0, 5.0, 5.0, 4.0, 0.0, 1.0, 4.0, 2.0];
    let charge = vec![9.0, 48.0, 15.0, 37.0, 26.0, 45.0, 21.0, 31.0, 30.0, 47.0];
    let scale = vec![0.015625, 0.03125, 0.015625, 0.015625, 1.0, 4.0, 0.015625, 1.0, 0.125, 0.5];
    let num_pair: HighsInt = 10;
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for i in 0..num_pair {
        h.add_col(cost[i as usize], 0.0, upper[i as usize], 0, &[], &[]);
    }
    for i in 0..num_pair {
        h.add_col(charge[i as usize], 0.0, 1.0, 0, &[], &[]);
        h.change_col_integrality(num_pair + i, HighsVarType::kInteger);
        let index = vec![i, num_pair + i];
        let value = vec![scale[i as usize], -1e8 * scale[i as usize]];
        h.add_row(-kHighsInf, 0.0, 2, &index, &value);
    }
    let all = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let mut four = vec![4.0; num_pair as usize];
    h.add_row(0.0, kHighsInf, num_pair, &all, &four);
    for demand in (10..=260).step_by(5) {
        h.change_row_bounds(num_pair, 4.0 * demand as f64, kHighsInf);
        let mut objective = [0.0_f64; 2];
        let mut miss = [0.0_f64, 0.0];
        for kernel in [false, true] {
            h.clear_solver();
            h.set_option_value("mip_node_lp_kernel", kernel);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            objective[kernel as usize] = h.get_info().objective_function_value;
            for i in 0..num_pair {
                let y = h.get_solution().col_value[(num_pair + i) as usize];
                miss[kernel as usize] = (miss[kernel as usize]).max((y - y.round()).abs());
            }
        }
        assert!((objective[0] - objective[1]).abs() < 1e-6);
        // Without presolve, x = 8 with y = 8e-8 is within the tolerances at a
        // demand of 15, and then both solves may end with it. The kernel must not
        // be the reason that a point needs them
        assert!(miss[1] <= 1e-6);
        if miss[0] == 0.0 {
            assert!(miss[1] == 0.0);
        }
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn degenerate_dual_small_entry() {
    // The first row is 9e9 k <= q. In the root LP both columns are at zero, their
    // upper bound, and k is basic. The entry of q in its row of the tableau is
    // 1.1e-10. It used to be taken for zero, although q can move by 1e9 and more,
    // and k got a reduced cost of 2.7e10. Reduced cost fixing kept k at zero then
    // once a solution was found, and that solution was returned as optimal. But
    // every solution has k = -1. HiGHS 1.16.1 has the same fault
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    // Columns a, w, q, k, u
    lp.col_cost_ = vec![0.0, 0.0, 1.0, -2.7e10, 0.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -1.0, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 7];
    lp.a_matrix_.index_ = vec![2, 3, 0, 1, 1, 2, 4];
    lp.a_matrix_.value_ = vec![-1.0, 9e9, -6.0, 9.0, -5.0, 7.6e-9, 9.0];

    let mut check = |w_upper: f64, q_lower: f64, u_upper: f64, side1: f64, side2: f64, optimum: f64, lp: &mut HighsLp| {
        lp.col_upper_ = vec![1.0, w_upper, 0.0, 0.0, u_upper];
        lp.col_lower_[2] = q_lower;
        lp.row_lower_ = vec![-kHighsInf, side1, side2];
        lp.row_upper_ = vec![0.0, side1, side2];
        for presolve in [kHighsOnString, kHighsOffString] {
            for seed in 0..10 {
                let mut h = Highs::new();
                h.set_option_value("output_flag", DEV_RUN);
                h.set_option_value("presolve", presolve);
                h.set_option_value("random_seed", seed);
                h.set_option_value("mip_rel_gap", 0);
                assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(h.run() == HighsStatus::kOk);
                assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
                // The tolerance of the third row lets q move by 1e-6 / 7.6e-9
                assert!((h.get_info().objective_function_value - optimum).abs() < 1e4);
                Highs::reset_thread_scheduler(true);
            }
        }
    };

    // This one went wrong with presolve: a = 0, w = 5 / 3, u = 1
    check(3.0, -2.25e9, 1.0, 15.0, -11.4, 2.7e10 + (-11.4 + 25.0 / 3.0 - 9.0) / 7.6e-9, &mut lp);
    // and this one without: a = 1, w = 10 / 3, u = 4
    check(6.0, -1.125e9, 7.0, 24.0, 12.6, 2.7e10 + (12.6 + 50.0 / 3.0 - 36.0) / 7.6e-9, &mut lp);
}

#[test]
fn mip_final_solution_without_tolerance() {
    // The search looks for a solution that is better than the incumbent by 1e-6
    // or more. With the room that bounds have for rounding errors, it found one
    // here that misses a row by 3e-8, and gave 4.250001 and 17.3214275714 as
    // optimal
    let mut solve = |lp: &HighsLp, presolve: &str, seed: i32, optimum: f64| {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("presolve", presolve);
        highs.set_option_value("random_seed", seed);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!((highs.get_info().objective_function_value - optimum).abs() < 1e-9);
        let solution = highs.get_solution();
        for i in 0..lp.num_row_ {
            assert!(solution.row_value[i as usize] >= lp.row_lower_[i as usize] - 1e-9);
            assert!(solution.row_value[i as usize] <= lp.row_upper_[i as usize] + 1e-9);
        }
        for i in 0..lp.num_col_ {
            if lp.integrality_[i as usize] == HighsVarType::kInteger {
                assert!((fractionality(solution.col_value[i as usize], None)) < 1e-9);
            }
        }
    };
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = -1.0;
    lp.col_cost_ = vec![7.0, -1.0];
    lp.col_lower_ = vec![0.0, -2.0];
    lp.col_upper_ = vec![1.0, 8.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.0078125, -0.1328125];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![-0.109375, -0.1875, 0.09375, 0.03125];
    for presolve in [kHighsOffString, kHighsChooseString] {
        for seed in 0..4 {
            solve(&lp, presolve, seed, 4.25);
        }
    }

    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 5;
    lp.offset_ = -3.0;
    lp.col_cost_ = vec![-4.0, 6.0, -5.0, 0.0];
    lp.col_lower_ = vec![0.0, -1.0, 0.0, -2.0];
    lp.col_upper_ = vec![1.0, 9.0, 1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-0.65625, -kHighsInf, 2.765625, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-0.28125, -5.5, kHighsInf, -149.0, 8.5];
    lp.a_matrix_.start_ = vec![0, 2, 6, 9, 13];
    lp.a_matrix_.index_ = vec![2, 3, 1, 2, 3, 4, 0, 1, 2, 0, 1, 3, 4];
    lp.a_matrix_.value_ = vec![0.375, 64.0, -4.0, 0.625, -56.0, 2.0, 0.625, 8.0, -0.75, 1.125, 4.0, -56.0, 7.0];
    for presolve in [kHighsOffString, kHighsChooseString] {
        for seed in 0..4 {
            solve(&lp, presolve, seed, 485.0 / 28.0);
        }
    }
}

#[test]
fn mip_closes_nodes_by_proof() {
    // The LPs of these models have bases that are nearly singular. The status and
    // the objective of simplex are then wrong by far more than a tolerance, and
    // HiGHS cut off the optimum
    let mut solve = |lp: &HighsLp, presolve: &str, seed: i32, optimum: f64, tolerance: f64| {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("mip_feasibility_tolerance", tolerance);
        highs.set_option_value("presolve", presolve);
        highs.set_option_value("random_seed", seed);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
        let status = *highs.get_model_status();
        let info = highs.get_info();
        let limit = optimum + 1e-5 * optimum.abs();
        assert!(status == HighsModelStatus::kOptimal || status == HighsModelStatus::kUnknown);
        assert!(info.mip_dual_bound <= limit);
        if status == HighsModelStatus::kOptimal {
            assert!(info.objective_function_value <= limit);
        }
        return status;
    };

    // An equation of the first five columns, and two inequalities almost parallel
    // to it. The optimum is 64, at (0, 3, 3, 2, 1, 2) and zeros. HiGHS ended at
    // 67 or 69 for one random seed in five
    let mut lp = HighsLp::default();
    lp.num_col_ = 10;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![9.0, 8.0, 9.0, 0.0, 1.0, 6.0, 1.0, 0.0, 7.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![4.0, 3.0, 4.0, 4.0, 4.0, 4.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 10];
    lp.integrality_[..6].fill(HighsVarType::kInteger);
    lp.row_lower_ = vec![-74.000003202000002, -kHighsInf, -62.500000061900003, 0.0, 0.0, 0.0, 0.0];
    lp.row_upper_ = vec![-74.000003202000002, -73.999999990000006, kHighsInf, 0.0, 0.0, 0.0, 0.0];
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 12, 15, 16, 18, 20, 22, 24];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 2, 3, 4, 3, 4, 5, 6, 5, 6];
    lp.a_matrix_.value_ = vec![
        4.0, -10.0, -10.0, -8.0, -8.0, -7.5, -10.0, -9.999999996, -10.0, -10.0000016, -10.0, -10.0, -2e-9,
        -2e-9, -2e-9, 5.0, 1.0, 0.6, -1.0, 0.7, 1.0, 0.1, -1.0, 0.1,
    ];
    for seed in [0, 13] {
        assert!(solve(&lp, kHighsOffString, seed, 64.0, 1e-6) == HighsModelStatus::kOptimal);
    }

    // min t - z1 - z2, x = f t, g x >= 0.002 + h t, 3 z1 + 2 z2 <= 4, where h is
    // g f but for a relative difference of 1e-12. The optimum is 4999. The
    // rounding of these numbers to doubles can move it by up to 1, so there can
    // be no proof of an optimum. HiGHS returned 4999.3 as optimal, and the bound
    // of the only node must not get lost
    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, -1.0, -1.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, 10000.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 0.0020205, -kHighsInf];
    lp.row_upper_ = vec![0.0, kHighsInf, 4.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 6];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 2];
    lp.a_matrix_.value_ = vec![1.0, 54.168, -7460.563, -404123.7765835959, 3.0, 2.0];
    solve(&lp, kHighsOffString, 0, 4999.0, 1e-6);

    // min -z + 7062.87 a - 46.13 b + 7109 c, a + b = 1, c - b = 2, b >= -1e13 and
    // 3 z - a <= 37 with free a, b and c. The costs of a, b and c along the
    // equations add up to 1.1e-13, so the optimum is at b = -1e13, and 1.07 below
    // that of b = -2. In doubles they add up to zero. HiGHS returned 21278.87
    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-1.0, 7062.87, -46.13, 7109.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![2.0, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![1.0, 2.0, -1e13, -kHighsInf];
    lp.row_upper_ = vec![1.0, 2.0, kHighsInf, 37.0];
    lp.a_matrix_.start_ = vec![0, 1, 3, 6, 7];
    lp.a_matrix_.index_ = vec![3, 0, 3, 0, 1, 2, 1];
    lp.a_matrix_.value_ = vec![3.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0];
    solve(&lp, kHighsOffString, 0, 21277.804185896, 1e-6);

    // The optimum is 2514.32, at (36.12, 81, 57.7, 47, 1, 29). The third row has
    // a range, so its lower side is the upper one less 0.001. That is rounded
    // once more than the upper side, and the multiplier of the row is 1.2e7.
    // HiGHS charged for one rounding and closed the leaf as infeasible. With the
    // default tolerance it finds a point that misses the rows by a little
    lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![6.0, 19.0, 8.0, -1.0, -4.0, 12.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![100000.0, kHighsInf, 1000.0, 50.0, 1.0, 50.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[..3].fill(HighsVarType::kContinuous);
    lp.row_lower_ = vec![-kHighsInf, -293671.9201154, 256564.33712 - 0.001, -49378760.0047];
    lp.row_upper_ = vec![-48945320.0, -293671.9201154, 256564.33712, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 4, 7, 10, 14, 15, 19];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 3, 0, 1, 3, 0, 1, 2, 3, 2, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        -6000.0, -36.0, 0.001, -18000.0, -38000.0, -228.0, -38000.0, 2000.0, 11.999998, 2000.0, -954000.0,
        -5724.0, 606.1, -954000.0001, 485.6, -32000.0, -192.0, 7848.0, -32000.0,
    ];
    solve(&lp, kHighsOffString, 0, 2514.32, 1e-8);

    // min 3.4e7 (1 - x) + z with x, y1 and y2 at most 1, and the row gives
    // z >= 4367 / 1024. Its terms are 4e12, so the LP ends at 4368 / 1024. The
    // errors that do not matter are a part of the objective, and that is 4.26.
    // HiGHS took a part of 3.4e7
    lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.offset_ = 34000000.0;
    lp.col_cost_ = vec![0.0, 0.0, -34000000.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf; 4];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.row_lower_ = vec![8796093023529.0 + 356.0 / 1024.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2, 2, 3];
    lp.a_matrix_.index_ = vec![0, 0, 0];
    lp.a_matrix_.value_ = vec![4398046511567.0 + 1015.0 / 1024.0, 4398046511957.0 + 94.0 / 1024.0, 1.0];
    solve(&lp, kHighsOffString, 0, 4367.0 / 1024.0, 1e-6);
}

#[test]
fn mip_leaf_lp_fails_without_scaling() {
    // The first three rows give v, x and w the value 0 if a = 0, and there is no
    // solution with a = 1. The last row minus 24 times the fourth one is then
    // 0.0000584 d >= 0.0000584 with rounding errors far below that, so d = 1. The
    // LP with a = d = 0 misses the last row by 0.0000584. Simplex can't tell that
    // from an error. It solved this LP again without scaling, and ended with a
    // violation of 1.8e13 that proves nothing
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![6.0, 0.0, 0.0, 0.0, 2.0, -6.0, -6.0, 1.0];
    lp.col_lower_ = vec![0.0, -897185678027.0, -235511240482.0, -30542864001.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 897185678027.0, 235511240482.0, 30542864001.0, 1.0, 1.0, 1.0, 1075941800.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    for col in [1, 2, 3, 7] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![0.0, 0.0, 0.0, -182656568.0, -4383757631.9999416];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, -182656568.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 8, 10, 12, 14, 16];
    lp.a_matrix_.index_ = vec![0, 0, 1, 1, 2, 2, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4];
    lp.a_matrix_.value_ = vec![
        -35046315547.9078125, 0.078125, -2.1, -8.0, -16.6, 128.0, 24.8, 595.2, 1500695200.0, 36016684800.0,
        4303767200.0, 103290412800.0, -624625040.0, -14991000959.9999416, -8.0, -192.0,
    ];
    check_optimum(&lp, kHighsOffString, 132340837.0, false, 1e-6, false);
}

#[test]
fn mip_solution_of_lp_of_model() {
    // -4 z = -26376 - 9 x gives z = 6594 for x = 0. The last row has the side
    // -9432076.10004146 + 9432076.1, whose rounding error is 1e-9. So 0.00000009
    // y
    // >= 0.000000005 z + 0.00004146 leaves an error of 0.01 in y, and no solution
    // of an LP with that row was proven to be optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 1.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 8000.0, 8000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 3];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-26376.0, -35258.2646, -9432076.10004146];
    lp.row_upper_ = vec![-26376.0, -25571.0, -9432076.10004146 + 9432076.1];
    lp.a_matrix_.start_ = vec![0, 2, 4, 7];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![9.0, -5000.0, -7.0, -0.00000009, -4.0, -3.0, 0.000000005];
    check_optimum(&lp, kHighsOffString, 827.0, false, 0.03, false);

    // -7 a + 1e-11 b = -20.9999999999 and b <= 10, so the optimum is b = 10 with
    // a = 3. An error of 4e-15 in the side changes b by 0.0004
    lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![1.0, 3.0, 1.0, 1.0, 1.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-kHighsInf, -20.9999999999];
    lp.row_upper_ = vec![0.00001, -20.9999999999];
    lp.a_matrix_.start_ = vec![0, 0, 1, 1, 1, 1, 3];
    lp.a_matrix_.index_ = vec![1, 0, 1];
    lp.a_matrix_.value_ = vec![-7.0, 0.000001, 1e-11];
    check_optimum(&lp, kHighsOffString, -10.0, false, 1e-6, false);

    // The terms of the first row are 2e8, and their rounding errors are more than
    // the tolerance in the column with the coefficient -0.05. No solution of the
    // LP was good enough, and the search ended with one that is worse by 8
    lp = HighsLp::default();
    lp.num_col_ = 11;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![-9.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0];
    lp.col_lower_ = vec![0.0; 11];
    lp.col_lower_[2] = 8974.0;
    lp.col_upper_ = vec![2.0, 10000.0, 8974.0, 100.0, 100.0, 10.0, 100.0, 10.0, 1000.0, 100.0, 50.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 11];
    for col in [0, 1, 2, 10] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![-270.55, 369.88, -567.4, 26.0, -258.9, 236.67, 2030.0, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-270.55, 369.88, -567.4, 26.0, -258.9, 236.67, 2030.0, 235.0, -26892.0];
    lp.a_matrix_.start_ = vec![0, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24];
    lp.a_matrix_.index_ = vec![0, 2, 5, 6, 8, 0, 0, 8, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8];
    lp.a_matrix_.value_ = vec![
        8.0, -10.8, 3.0, 3.7, -9.0, 42188.9, -24592.2, -3.0, -0.05, 4.0, 1.1, -8.0, -1.0, -7.0, 1.0, -8.0,
        1.0, -0.3, 0.6, 5.0, 1.0, 5.0, 1.0, 3.0,
    ];
    check_optimum(&lp, kHighsOffString, 41768.0, false, 1e-6, false);

    // This is infeasible: the first row needs y = -1 and z = -1.2e9, and then x
    // is -133333.3335 in the second one. With x = -133334 and z = -1.2e9 + 0.0004
    // the first row is missed by 2e-14 only, so HiGHS can also return that point.
    // The LP proves nothing, and the search went on through the values of x,
    // which has no lower bound
    lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0; 3];
    lp.col_lower_ = vec![-kHighsInf, -1.0, -1200000000.0];
    lp.col_upper_ = vec![50000.0, 5.0, 1200000000.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-2.0594, 60000004.000000005];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 1, 2, 4];
    lp.a_matrix_.index_ = vec![1, 0, 0, 1];
    lp.a_matrix_.value_ = vec![-0.00003, 2.0, 4.95e-11, -0.05];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0.0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kInfeasible || *h.get_model_status() == HighsModelStatus::kOptimal);

    // Here simplex ends at an LP solution with an objective of 17763, which
    // misses the first row by 2e-8 only
    lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 9;
    lp.col_cost_ = vec![12.0, -6.0, -5.0, 15.0, 5.0, -2.0, 16.0, 7.0, 13.0];
    lp.col_lower_ = vec![0.0; 9];
    lp.col_upper_ = vec![1.0, 100.0, 1000.0, 1000.0, 10.0, 100.0, 1000.0, 1000.0, 10.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 9];
    for col in [0, 1, 2, 8] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![10.936, -3439.1375, -2196.5, 412.573, 4709.94, -kHighsInf, -kHighsInf, -3.386, -31700.22];
    lp.row_upper_ = vec![10.936, -3439.1375, -2196.5, 412.573, 4709.94, 2620.612, 1791.33, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 3, 9, 11, 13, 15, 18, 21, 23, 25];
    lp.a_matrix_.index_ = vec![0, 1, 3, 1, 3, 4, 5, 6, 8, 2, 8, 0, 1, 1, 2, 2, 3, 7, 3, 4, 6, 4, 5, 5, 7];
    lp.a_matrix_.value_ = vec![
        12.0, -9.087, -0.47, -10.0, 4.0, 2.0, 5.0, 7.0, -690.0, -3.0, -10.0, -0.002, -5.859, 4.925, 7.0, 4.0,
        70.0, -1.0, -0.009, 6.0, 2.0, 0.005, 4.499, 350.0, 0.547,
    ];
    check_optimum(&lp, kHighsOffString, 19146.5, false, 0.01, false);

    // 29 y + 9e-11 z = 8.7 and -56.4 y + 4e-12 z <= -16.92, so y = 0.3 and z = 0.
    // With z = 12 the first row is missed by 1.1e-9 and the objective is -45.9.
    // Simplex can't tell whether the LP of the steps from there is optimal, and
    // so that point did not count, although the duals prove -45.9
    lp = HighsLp::default();
    lp.num_col_ = 13;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0; 13];
    lp.col_cost_[0] = 7.0;
    lp.col_cost_[1] = -4.0;
    lp.col_lower_ = vec![0.0; 13];
    lp.col_upper_ = vec![1.0; 13];
    lp.col_upper_[1] = 40.0;
    lp.integrality_ = vec![HighsVarType::kInteger; 13];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-1.20000000015, -kHighsInf, 8.7, 5582.0];
    lp.row_upper_ = vec![kHighsInf, -16.92, 8.7, 5582.0];
    lp.a_matrix_.start_ = vec![0, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];
    lp.a_matrix_.value_ = vec![
        -0.0000000005, -56.4, 29.0, -0.1, 4e-12, 9e-11, 602.0, 539.0, 69.0, 663.0, 514.0, 932.0, 535.0, 828.0,
        448.0, 238.0, 749.0,
    ];
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value > -45.9 - 1e-4);
    assert!(h.get_info().objective_function_value < 2.1 + 1e-4);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_unbounded_by_proven_ray() {
    // min 7 z + b, a = b, 0.3 a + 0.001 z = 0.299999999998 b with z binary and
    // free a and b. With z = 1 the last two are -0.001 / 2e-12, and nothing else
    // stops them. The basis with a and b is nearly singular, simplex took them
    // for a ray, and HiGHS returned "Unbounded"
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![7.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![0.0, 0.0];
    lp.row_upper_ = vec![0.0, 0.0];
    lp.a_matrix_.start_ = vec![0, 1, 3, 5];
    lp.a_matrix_.index_ = vec![1, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![0.001, 1.0, 0.3, -1.0, -0.299999999998];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() != HighsStatus::kError);
    let mut status = *highs.get_model_status();
    assert!(status != HighsModelStatus::kUnbounded);
    assert!(status != HighsModelStatus::kUnboundedOrInfeasible);
    assert!(highs.get_info().mip_dual_bound <= -499997176.088);

    // Rays that keep to the rows but for the rounding errors of simplex. They
    // change the last row by 2e-11, where the terms are 68
    lp.col_cost_ = vec![9.0, 1.0, -5.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![-3.0, -6.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.num_row_ = 4;
    lp.row_lower_ = vec![8331.383, -kHighsInf, 41307.54, -39036.501];
    lp.row_upper_ = vec![kHighsInf, 70.8465, kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 4, 7, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 0, 1, 3, 0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![
        -1831.2, 956.82, -8851.4, -51.264, -94.153, -638.78, 9.6595, 63.095, 9.3495, 844.42, -5596.8,
    ];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() != HighsStatus::kError);
    assert!(*highs.get_model_status() == HighsModelStatus::kUnbounded);

    // The first column has two bounds and is basic. Its entry in the ray is 1e-15
    // instead of zero
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-2.0, -4.0, -2.0, -7.0, -4.0, 7.0, 6.0];
    lp.col_lower_ = vec![-6.494, -2.0, -3.835, 8.521, -kHighsInf, -kHighsInf, -9.0];
    lp.col_upper_ = vec![-2.494, kHighsInf, 5.165, kHighsInf, kHighsInf, -7.13, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[6] = HighsVarType::kInteger;
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-1919.057865, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-1913.057865, -663.4832235, -100088.5671484, -4047.527334];
    lp.a_matrix_.start_ = vec![0, 2, 4, 7, 10, 11, 12, 13];
    lp.a_matrix_.index_ = vec![0, 2, 2, 3, 0, 1, 2, 1, 2, 3, 3, 3, 2];
    lp.a_matrix_.value_ = vec![
        310.65, 1.7586, 350.64, -71.732, -56.841, 340.82, 9617.8, -4.7035, -9747.8, 28.426, 361.63, 492.46,
        -148.2,
    ];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() != HighsStatus::kError);
    assert!(*highs.get_model_status() == HighsModelStatus::kUnbounded);

    // Entries that are zero in the exact ray were left as rounding errors. The
    // correction of the rows balanced them with the large entries, and then they
    // were dropped. HiGHS returned "Unknown"
    lp.num_col_ = 6;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![-0.000442, 4.61, -9410.0, -2540.0, -3.06, -0.0209];
    lp.col_lower_ = vec![0.0; 6];
    lp.col_upper_ = vec![kHighsInf; 6];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![20.3, 291.0, -kHighsInf, -0.535, 0.000209, 0.00182];
    lp.row_upper_ = vec![kHighsInf, 291.0, -2910.0, -0.535, kHighsInf, 0.00182];
    lp.a_matrix_.start_ = vec![0, 3, 6, 10, 14, 19, 23];
    lp.a_matrix_.index_ = vec![0, 1, 3, 0, 3, 5, 1, 3, 4, 5, 0, 1, 3, 4, 0, 2, 3, 4, 5, 1, 2, 4, 5];
    lp.a_matrix_.value_ = vec![
        1.23, 0.00616, -17.6, 0.246, 1360.0, -729.0, 0.167, 35.3, 164.0, 0.329, 4.63, -0.591, -0.921441260745,
        0.00422, -1.29, -3.7, -1.53, 0.00842, -549.0, 2.3186594564, -0.107, 0.425, -0.0339432616082,
    ];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() != HighsStatus::kError);
    status = *highs.get_model_status();
    assert!(status == HighsModelStatus::kUnbounded || status == HighsModelStatus::kUnboundedOrInfeasible);

    // Rows without nonzeros. HiGHS solves such an LP without simplex
    for side in [5.0, -5.0] {
        lp = HighsLp::default();
        lp.num_col_ = 1;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![-1.0];
        lp.col_lower_ = vec![0.0];
        lp.col_upper_ = vec![kHighsInf];
        lp.integrality_ = vec![HighsVarType::kInteger];
        lp.row_lower_ = vec![-kHighsInf];
        lp.row_upper_ = vec![side];
        lp.a_matrix_.start_ = vec![0, 0];
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == (if side > 0.0 { HighsModelStatus::kUnbounded } else { HighsModelStatus::kInfeasible }));
    }
}

#[test]
fn side_that_is_no_double_cancels() {
    for section in 0..2 {
        // Presolve allows for the rounding error of sides that are no doubles. Then a
        // redundant row stays, its side of 3e10 cancels when a column is substituted,
        // and coefficients of the size of the rounding error are left. Presolve used
        // to fix integer columns with them
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;

        if section == 0 {
            // lost optimum
            // at the optimum x1 = 1, x5 = 581.25 and x4 = 0.39125
            lp.num_col_ = 6;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0, 1.0, -1.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 386.75];
            lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 775.75];
            lp.integrality_ = vec![HighsVarType::kInteger; 6];
            lp.integrality_[4] = HighsVarType::kContinuous;
            lp.integrality_[5] = HighsVarType::kContinuous;
            lp.row_lower_ = vec![6.565, -509.666666615, -kHighsInf];
            lp.row_upper_ = vec![kHighsInf, -509.666666615, 28777429162.0425];
            lp.a_matrix_.start_ = vec![0, 3, 6, 8];
            lp.a_matrix_.index_ = vec![0, 3, 4, 1, 2, 5, 0, 5];
            lp.a_matrix_.value_ = vec![3.0, 5.0, 4.0, 7.0, -2.0, -0.8888888888, -7.0, 49509555.5476];
            check_optimum_of_presolve(&lp, -580.85875, false, 1e-4, false);
        }

        if section == 1 {
            // called infeasible
            // x = (1, 0, 0, 1, 1, 1, 1, -2, 431.25) is optimal
            lp.num_col_ = 9;
            lp.num_row_ = 5;
            lp.col_cost_ = vec![0.0, 0.0, 0.02, 0.02, 0.02, 0.0, 0.0, 0.03, 7.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0];
            lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 1725.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 9];
            lp.integrality_[8] = HighsVarType::kContinuous;
            lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -64706076.26120001, -23370038802.13842, -kHighsInf];
            lp.row_upper_ = vec![309.41817, -13724481503.923292, -64706076.26120001, kHighsInf, 23360857002.15237];
            lp.a_matrix_.start_ = vec![0, 4, 9, 15, 18, 24];
            lp.a_matrix_.index_ = vec![1, 4, 6, 7, 0, 1, 4, 5, 8, 0, 3, 4, 5, 6, 8, 3, 7, 8, 1, 3, 4, 5, 7, 8];
            lp.a_matrix_.value_ = vec![
                85.91, 65.317, 54.681, 15.418, 6.648, -1.77, 78.777, 48.949, -31861012.572, -72.192, -13.638,
                -83.831, -97.449, -64706384.1512, 1.3333333333, -3.737e-05, 9.142e-05, -54191394.3238, 1.5,
                -1.6, 0.75, -7473.0, -1.2857142857, 54076575.8934,
            ];
            check_optimum_of_presolve(&lp, 3018.73, false, 1e-4, false);
        }
    }
}

#[test]
fn mip_restart_bound_near_objective_step() {
    // min 1.351 y + 5.7 z + 0.56 b - 56.887708 with 2 y + 1e5 z >= 9.4, almost the
    // same row again, and an equation in b and ten more binary columns. At the
    // optimum b = 0, y = 0 and z = 9.4e-5. After a restart the objective is a
    // multiple of 0.56, and presolve has fixed z a little lower. So the lower
    // bound from before the restart was 5e-15 above the limit for b = 0, and the
    // search ended with b = 1
    let mut lp = HighsLp::default();
    lp.num_col_ = 13;
    lp.num_row_ = 3;
    lp.offset_ = -56.887708;
    lp.col_cost_ = vec![1.351, 5.7, 0.0, 0.0, 0.0, 0.0, 0.56, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 13];
    lp.col_upper_ = vec![5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 13];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![9.4, 838.0, 9.398995];
    lp.row_upper_ = vec![kHighsInf, 838.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 13, 15];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1];
    lp.a_matrix_.value_ = vec![
        2.0, 100000.0, 52.0, 58.0, 66.0, 126.0, 178.0, 118.0, 182.0, 84.0, 198.0, 154.0, 134.0, 1.999999,
        100000.0,
    ];
    for seed in 0..20 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 56.8871722).abs() < 1e-5);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_restart_reduces_to_empty_with_open_gap() {
    // The search gives up leaves with a bound of -32363948, because the LP solver
    // can't solve their LPs. Then it restarts, and presolve reduces what is left
    // to empty. HiGHS returned the optimum of -102013511 as optimal, but with the
    // dual bound of the leaves
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![3.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, -1.0];
    lp.col_lower_ = vec![-1.0, -5508323428.0, -189348617837.0, -10603522599.0, -99408025.0, -1.0, 0.0, -1.0, 0.0];
    lp.col_upper_ = vec![0.0, 5508323428.0, 189348617837.0, 10603522599.0, 99408025.0, 0.0, 1.0, 0.0, 942662300.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger, HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, 1394404.3125, -17134440191.999919744];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, 1394404.3125, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 13, 18];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8];
    lp.a_matrix_.value_ = vec![
        70506539877.904, 25.6, -176.0, 5.12, 0.448, -8.0, 0.00375, 0.4, -0.06875, -58916393.75, -2638363.75,
        -10408612.5, -0.0625, 844.8, 723964646400.0, 32420213760.0, 127901030399.999919744, 768.0,
    ];
    for seed in 0..10 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", 1);
        assert!(h.set_option_value("random_seed", seed) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_heuristic_run_feasibility_jump", false) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        assert!((h.get_info().objective_function_value + 102013511.0).abs() < 1.0);
        // The optimum misses the last row by 4e-6, a rounding error of its terms.
        // The LP solver finds no move to a solution that meets it, so HiGHS may
        // have no proof
        if *h.get_model_status() == HighsModelStatus::kUnknown {
            assert!(h.get_info().mip_dual_bound > -102013512.0);
        } else {
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
            assert!((h.get_info().mip_dual_bound + 102013511.0).abs() < 1.0);
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_restart_keeps_unproven_bound() {
    // With s = 1 this is the last model above: its optimum of 4999 has no proof,
    // so the search has to give up leaves. With s = 0 it is three equations of
    // binary columns at a cost of 4998.9, which have no solution, and a tree that
    // is large enough for a restart.
    //
    // Once the leaves with s = 1 are given up, all open nodes have s = 0. That
    // gets into the global domain, and a restart leaves out s = 1. HiGHS then
    // returned 4999.3 as optimal
    let num_binary: HighsInt = 17;
    let num_equation: HighsInt = 3;
    let mut lp = HighsLp::default();
    lp.num_col_ = 5 + num_binary;
    lp.num_row_ = 6 + num_equation;
    lp.offset_ = 4998.9;
    // Columns s, x, t, z1 and z2, rows x = f t, g x >= 0.0020205 s + h t,
    // 3 z1 + 2 z2 <= 4 s, t <= 10000 s, z1 <= s and z2 <= s
    lp.col_cost_ = vec![-4998.9, 0.0, 1.0, -1.0, -1.0];
    lp.col_cost_.resize(lp.num_col_ as usize, 0.0);
    lp.col_lower_ = vec![0.0; lp.num_col_ as usize];
    lp.col_lower_[1] = -kHighsInf;
    lp.col_upper_ = vec![1.0; lp.num_col_ as usize];
    lp.col_upper_[1] = kHighsInf;
    lp.col_upper_[2] = 10000.0;
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.0, 0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![0.0, kHighsInf, 0.0, 0.0, 0.0, 0.0];
    let mut weights = vec![Vec::<f64>::new(); num_equation as usize];
    let mut sides: Vec<f64> = Vec::new();
    let mut draw: HighsInt = 1;
    for row in weights.iter_mut() {
        let mut sum: HighsInt = 0;
        for j in 0..num_binary {
            draw = draw * 75 % 65537;
            row.push((1 + draw % 99) as f64);
            sum += 1 + draw % 99;
        }
        sides.push((sum / 2) as f64);
    }
    // The equations have the side times 1 - s
    lp.row_lower_.extend_from_slice(&sides);
    lp.row_upper_.extend_from_slice(&sides);
    let mut add = |row: i32, value: f64, lp: &mut HighsLp| {
        lp.a_matrix_.index_.push(row);
        lp.a_matrix_.value_.push(value);
    };
    let mut end_col = |lp: &mut HighsLp| {
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as i32);
    };
    add(1, -0.0020205, &mut lp);
    add(2, -4.0, &mut lp);
    add(3, -10000.0, &mut lp);
    add(4, -1.0, &mut lp);
    add(5, -1.0, &mut lp);
    for i in 0..num_equation {
        add(6 + i, sides[i as usize], &mut lp);
    }
    end_col(&mut lp);
    add(0, 1.0, &mut lp);
    add(1, 54.168, &mut lp);
    end_col(&mut lp);
    add(0, -7460.563, &mut lp);
    add(1, -404123.7765835959, &mut lp);
    add(3, 1.0, &mut lp);
    end_col(&mut lp);
    add(2, 3.0, &mut lp);
    add(4, 1.0, &mut lp);
    end_col(&mut lp);
    add(2, 2.0, &mut lp);
    add(5, 1.0, &mut lp);
    end_col(&mut lp);
    for j in 0..num_binary {
        for i in 0..num_equation {
            add(6 + i, weights[i as usize][j as usize], &mut lp);
        }
        end_col(&mut lp);
    }
    for min_estimates in [2.0, 3.0, 5.0] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        // Restart once, after some 100 nodes for each estimate
        highs.set_option_value("mip_restart_tree_size_factor", 0.0);
        highs.set_option_value("mip_restart_tree_gap_reduction", 1e9);
        highs.set_option_value("mip_restart_tree_min_estimates", min_estimates);
        highs.set_option_value("mip_restart_tree_growth", 1000.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
        // The rounding errors of f, g, h and the coefficient of x change t by up to
        // 1.6, and the LP of the model itself can have a solution that proves the
        // optimum up to that
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal || *highs.get_model_status() == HighsModelStatus::kUnknown);
        assert!(highs.get_info().mip_dual_bound <= 4999.0 + 0.05);
        if *highs.get_model_status() == HighsModelStatus::kOptimal {
            assert!(highs.get_info().objective_function_value >= 4997.3);
        }
    }
}

#[test]
fn mip_conflict_of_large_integer_bound() {
    // The point (90000000000089, -50, 16, 1, 270000000000269, 810000000000798) is
    // feasible with objective 32. At an integer bound as large as that of x4 the
    // tolerance is lost in rounding. Then the conflict of x4 <= 270000000000269
    // had x4 >= 270000000000269 in place of x4 >= 270000000000270, and it closed
    // the node with this point
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 2.0, 2.0, 100.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, -50.0, -50.0, 0.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 100.0, 1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.integrality_[0] = HighsVarType::kContinuous;
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-2.016, 8.9, 90000000000089.0, 810000000000802.0, -kHighsInf];
    lp.row_upper_ = vec![-2.016, 8.9, kHighsInf, 810000000000802.0, 161.0];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5, 8, 10, 12];
    lp.a_matrix_.index_ = vec![0, 2, 4, 0, 4, 1, 3, 4, 0, 1, 1, 3];
    lp.a_matrix_.value_ = vec![3.0, 1.0, 8.0, -0.001, 4.0, -0.1, 4.0, 1.0, -1.0, 3.0, -1.0, 1.0];
    // With one thread the search meets that conflict. With two and without
    // presolve it met the same loss in the node queue: the node with this point
    // has x4 >= 270000000000269, and once x4 <= 270000000000269 held everywhere,
    // the node was deleted as infeasible
    for threads in [1, 2] {
        Highs::reset_global_scheduler(true);
        for presolve in ["on", "off"] {
            for seed in 0..10 {
                let mut highs = Highs::new();
                highs.set_option_value("output_flag", DEV_RUN);
                highs.set_option_value("threads", threads);
                highs.set_option_value("presolve", presolve);
                highs.set_option_value("random_seed", seed);
                highs.set_option_value("mip_node_lp_kernel", false);
                highs.set_option_value("mip_root_sepa_rounds_factor", 2.0);
                highs.set_option_value("mip_rel_gap", 0.0);
                highs.set_option_value("mip_abs_gap", 0.0);
                // The terms are too large for a proof of 32, so the search goes on
                highs.set_option_value("mip_max_nodes", 150);
                assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(highs.run() != HighsStatus::kError);
                assert!(highs.get_info().mip_dual_bound <= 32.0 + 1e-3);
            }
        }
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn mip_explanation_of_large_integer_bound() {
    // The optimum is 147 at (20000000000009, 25, 22, 0, 140000000000061). A row
    // was infeasible with x4 <= 140000000000060, and its explanation was relaxed
    // to x4 <= 140000000000061, where the row is met. The conflict closed the
    // node with the optimum, and the search ended "Optimal" at 148
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 5.0, 1.0, -1.0, 0.0];
    lp.col_lower_ = vec![-1e16, -kHighsInf, -kHighsInf, 0.0, -kHighsInf];
    lp.col_upper_ = vec![1e16, 100.0, 100.0, 1.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    lp.integrality_[2] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-26.0, 20000000000009.0, -kHighsInf, 116.0];
    lp.row_upper_ = vec![-26.0, kHighsInf, 140000000000062.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10];
    lp.a_matrix_.index_ = vec![0, 1, 0, 3, 0, 3, 2, 3, 0, 2];
    lp.a_matrix_.value_ = vec![7.0, 1.0, -2.0, 2.0, 1.0, 3.0, 2.0, 1.0, -1.0, 1.0];
    Highs::reset_global_scheduler(true);
    for kernel in [false, true] {
        for seed in 0..5 {
            let mut highs = Highs::new();
            highs.set_option_value("output_flag", DEV_RUN);
            highs.set_option_value("threads", 1);
            highs.set_option_value("random_seed", seed);
            highs.set_option_value("mip_node_lp_kernel", kernel);
            assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(highs.run() == HighsStatus::kOk);
            assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
            assert!((highs.get_info().objective_function_value - 147.0).abs() <= 1e-3);
        }
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn mip_unproven_lp_beside_free_column() {
    // Each model has a free column without part in the reason why an LP is
    // infeasible. If the search has no proof of that, then it can split this
    // column without end
    let dual_bound = std::cell::Cell::new(f64::NAN);
    let solve = |mut lp: HighsLp, status: HighsModelStatus, may_lack_proof: bool| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.integrality_.resize(lp.num_col_ as usize, HighsVarType::kInteger);
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        highs.set_option_value("mip_max_nodes", 1000);
        highs.set_option_value("time_limit", 10.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
        assert!(*highs.get_model_status() == status || (may_lack_proof && *highs.get_model_status() == HighsModelStatus::kUnknown));
        dual_bound.set(highs.get_info().mip_dual_bound);
        return highs.get_info().objective_function_value;
    };
    // 140 x - 420 z = 2780938859.99991 has no integral solution, and its sides
    // are rounded past each other. So the LP is infeasible without a ray
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![-2.0, -2.0, 0.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -6621283.0];
    lp.col_upper_ = vec![3.0, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, 2780938859.99991];
    lp.row_upper_ = vec![-3178226.84, 2780938859.99991];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 0, 0, 1];
    lp.a_matrix_.value_ = vec![-0.48, 140.0, 0.64, 0.48, -420.0];
    solve(lp.clone(), HighsModelStatus::kInfeasible, false);

    // 8.89 x >= 383059547.57001 needs x > 43088813. The free columns have costs,
    // so the primal simplex solver finds that
    lp = HighsLp::default();
    lp.col_cost_ = vec![5.0, 2.0, -2.0];
    lp.col_lower_ = vec![43088811.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![43088813.0, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![383059547.57001];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![8.89];
    solve(lp.clone(), HighsModelStatus::kInfeasible, false);

    // The equations fix the columns at -753109588, 7 and 5. z <= 4 misses the
    // last one by 4e-4, and its side is 4.7e11
    lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 3.0, 2.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-5610666430600.0, 0.000042, -693.0, -466927944560.002];
    lp.row_upper_ = vec![-5610666430600.0, kHighsInf, -693.0, -466927944560.002];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5];
    lp.a_matrix_.index_ = vec![0, 3, 1, 2, 3];
    lp.a_matrix_.value_ = vec![7450.0, 620.0, 0.000006, -99.0, -0.0004];
    assert!(solve(lp.clone(), HighsModelStatus::kOptimal, false) == 31.0);

    // The equation is exact at (-1e7, 2999999999291308), where the LP is optimal.
    // Rounding leaves the bound a few units lower. The search split y at its
    // lower bound then, 3e15 below that point, and each split moved this by one
    lp = HighsLp::default();
    lp.col_cost_ = vec![-3.0, -2.0];
    lp.col_lower_ = vec![-10000000.0, -kHighsInf];
    lp.col_upper_ = vec![10000000.0, kHighsInf];
    lp.row_lower_ = vec![-2.126076, -2763898801.2];
    lp.row_upper_ = vec![-2.126076, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![900.0, -8.000000005, 0.000003, 3900.0];
    assert!(solve(lp.clone(), HighsModelStatus::kOptimal, false) == -5999999968582616.0);

    // x = z = 2^55, where the integers that a double holds are 8 apart. So there
    // is no split beside this point, and the search used to split z at 0. The last
    // row fixes y at 4367 / 1024, up to a few units of 1 / 1024 that its large
    // terms lose
    let sum = 56.0_f64.exp2();
    let first = 4398046511567.0 + 1015.0 / 1024.0;
    let second = 4398046511957.0 + 94.0 / 1024.0;
    let side = 8796093023529.0 + 356.0 / 1024.0;
    lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![-kHighsInf, -kHighsInf, 1.0, 1.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 1.0, 1.0, kHighsInf];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![sum, 0.0, side];
    lp.row_upper_ = vec![sum, 0.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5, 6, 7];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1, 2, 2, 2];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0, first, second, 1.0];
    // What the solution gains from that is more than a gap of zero
    assert!((solve(lp.clone(), HighsModelStatus::kOptimal, true) - 4367.0 / 1024.0).abs() < 0.01);
    assert!(dual_bound.get() < 4367.0 / 1024.0 + 1e-6);

    // -4 x + 5e-6 z = -4 and 0.01 z = 6.1e-6, so x is 1 + 7.6e-10. The row that
    // proves that this is no integer isn't the one of the ray
    lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-4.0, 0.0000061];
    lp.row_upper_ = vec![-4.0, 0.0000061];
    lp.a_matrix_.start_ = vec![0, 1, 3];
    lp.a_matrix_.index_ = vec![0, 0, 1];
    lp.a_matrix_.value_ = vec![-4.0, 0.000005, 0.01];
    solve(lp.clone(), HighsModelStatus::kInfeasible, false);

    // 2400.00000006 x = -0.000002 has no solution with x >= 0, but x = 0 misses
    // the scaled row by less than the tolerance. The LP is unbounded in the other
    // column, and that was split without end
    lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, -1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf];
    lp.col_upper_ = vec![3.0, kHighsInf];
    lp.row_lower_ = vec![-0.000002];
    lp.row_upper_ = vec![-0.000002];
    lp.a_matrix_.start_ = vec![0, 1, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![2400.00000006];
    solve(lp.clone(), HighsModelStatus::kInfeasible, false);

    // 5 y + z = 47000000.00001 x = 47000000. The binary x would have to be one,
    // which misses the side by 0.00001, but not after scaling. The search went
    // through the values of y and z
    lp = HighsLp::default();
    lp.col_cost_ = vec![-7.0, 0.0, -2.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 9400000.0, 9400000.0];
    lp.row_lower_ = vec![0.0, 47000000.0];
    lp.row_upper_ = vec![0.0, 47000000.0];
    lp.a_matrix_.start_ = vec![0, 1, 3, 5];
    lp.a_matrix_.index_ = vec![0, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![47000000.00001, -5.0, 5.0, -1.0, 1.0];
    solve(lp.clone(), HighsModelStatus::kInfeasible, false);
}

#[test]
fn mip_proof_with_other_lp_solvers() {
    // The proof of an LP that simplex has not solved needs an INVERT all the
    // same. HiGHS used one that wasn't there
    let mut solve = |mut lp: HighsLp, mip_lp_solver: &str| {
        lp.num_col_ = lp.col_cost_.len() as i32;
        lp.num_row_ = lp.row_lower_.len() as i32;
        lp.integrality_.resize(lp.num_col_ as usize, HighsVarType::kContinuous);
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_lp_solver", mip_lp_solver);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
        return highs.get_info().clone();
    };
    // y = 52970000 x + 217030000, and the second row is then 0.0054 (1 - x) = 0
    let mut lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 7.0];
    lp.col_lower_ = vec![0.0, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger];
    lp.row_lower_ = vec![-217030000.0, 434059999.9946];
    lp.row_upper_ = vec![-217030000.0, 434059999.9946];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![52970000.0, -105940000.0054, -1.0, 2.0];
    assert!(solve(lp.clone(), kIpxString).objective_function_value == 1890000000.0);

    // The only coefficient is so small that HiGHS drops it, which leaves an LP
    // without entries. The optimum is 0, at y = 0
    lp = HighsLp::default();
    lp.col_cost_ = vec![0.0, 0.0, -2.2e-12];
    lp.col_lower_ = vec![0.0, 0.0, -1000000.0];
    lp.col_upper_ = vec![1.0, 1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![1.0];
    lp.a_matrix_.start_ = vec![0, 0, 0, 1];
    lp.a_matrix_.index_ = vec![0];
    lp.a_matrix_.value_ = vec![-6.875e-14];
    solve(lp.clone(), kHighsChooseString);
}

#[test]
fn network_cut_dropped_term() {
    // a fixed-charge network of five node pairs a, b. a column x runs from b to a
    // with coefficient 1 at a and -0.9999999991 at b, and has a bound of 1e9.
    // summed over the pair it keeps 9e-10, which is worth 0.9 of the demand of 1.
    // the point with every x = 1e9, z = 999999999.1, f = 0.1, y = 1 and the rest
    // zero is exactly feasible at cost 50. a cut-set inequality that drops the
    // 9e-10 cuts it off: HiGHS then returned 30000
    let model_file = crate::instance("network-cut-dropped-term.mps");
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.read_model(&model_file) == HighsStatus::kOk);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("mip_rel_gap", 0);
    h.set_option_value("mip_abs_gap", 0);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - 50.0).abs() < 1e-3);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn doubleton_equation_ratio() {
    for section in 0..5 {
        // The ratio of the coefficients is next to an integer, and rounding it moves
        // the row by more than the feasibility tolerance over the range of a column
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;

        if section == 0 {
            // one side is no multiple after rounding
            // x0 = 40000 and x1 = 1271906 are feasible. It used to end at 5
            lp.num_col_ = 3;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![0.0, 0.0, 5.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.col_upper_ = vec![40000.0, 4000000.0, 1.0];
            lp.row_lower_ = vec![2463811.99998704];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 3];
            lp.a_matrix_.index_ = vec![0, 1, 2];
            lp.a_matrix_.value_ = vec![-2.000000000324, 2.0, -4.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 3];
            check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
        }

        if section == 1 {
            // no value of the binary column is left
            // It used to end as infeasible
            lp.num_col_ = 3;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![0.0, 3.0, 0.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.col_upper_ = vec![24000000.0, 1.0, 1.0];
            lp.row_lower_ = vec![96000004.0012];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 3];
            lp.a_matrix_.index_ = vec![0, 1, 2];
            lp.a_matrix_.value_ = vec![4.00000000005, 4.0, 5.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 3];
            check_optimum_of_presolve(&lp, 3.0, false, 1e-6, false);
        }

        if section == 2 {
            // column without a lower bound
            // It used to end as infeasible
            lp.num_col_ = 5;
            lp.num_row_ = 3;
            lp.col_cost_ = vec![0.0, -6.0, 0.0, 0.0, 0.0];
            lp.col_lower_ = vec![-kHighsInf, -1.0, 0.0, -1000.0, 0.0];
            lp.col_upper_ = vec![14000000.0, 0.0, 0.0, kHighsInf, 1.0];
            lp.row_lower_ = vec![521500.0, -kHighsInf, 41999999.98928167];
            lp.row_upper_ = vec![kHighsInf, -55999997.0, 41999999.98928167];
            lp.a_matrix_.start_ = vec![0, 2, 4, 7];
            lp.a_matrix_.index_ = vec![2, 4, 0, 1, 0, 3, 4];
            lp.a_matrix_.value_ = vec![-1.0, 521600.0, -4.0, 3.0, 2.999999999235, -1.0, -0.00000833];
            lp.integrality_ = vec![HighsVarType::kInteger; 5];
            lp.integrality_[4] = HighsVarType::kContinuous;
            check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
        }

        if section == 3 {
            // the side misses a multiple by what the rounding hides
            // All numbers are exact doubles, and x0 = -x1 = 2^32 - 3 is feasible with
            // (1 + 2^-50) x0 + x1 = 2^-18 up to 3e-15. Presolve used to say infeasible
            let large = 2.0_f64.powi(32);
            lp.num_col_ = 2;
            lp.num_row_ = 1;
            lp.col_cost_ = vec![1.0, 0.0];
            lp.col_lower_ = vec![large - 3.0, -large - 5.0];
            lp.col_upper_ = vec![large, 0.0];
            lp.row_lower_ = vec![2.0_f64.powi(-18)];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 2];
            lp.a_matrix_.index_ = vec![0, 1];
            lp.a_matrix_.value_ = vec![1.0 + 2.0_f64.powi(-50), 1.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 2];
            check_optimum_of_presolve(&lp, large - 3.0, false, 1e-6, false);
        }

        if section == 4 {
            // decimals on unbounded columns
            // 0.3 is not three times 0.1 in doubles, but this must not keep the row
            lp.num_col_ = 2;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![1.0, 1.0];
            lp.col_lower_ = vec![-kHighsInf; 2];
            lp.col_upper_ = vec![kHighsInf; 2];
            lp.row_lower_ = vec![0.7, -50.0];
            lp.row_upper_ = vec![0.7, kHighsInf];
            lp.a_matrix_.start_ = vec![0, 2, 4];
            lp.a_matrix_.index_ = vec![0, 1, 0, 1];
            lp.a_matrix_.value_ = vec![0.3, 0.1, 1.0, 2.0];
            lp.integrality_ = vec![HighsVarType::kInteger; 2];
            check_optimum_of_presolve(&lp, -17.0, false, 1e-6, false);

            // allow no other rule that can be switched off
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            let mut rule_off: HighsInt = 0;
            for rule in 0..=kPresolveRuleLastAllowOff {
                if rule != kPresolveRuleDoubletonEquation {
                    rule_off += 1 << rule;
                }
            }
            assert!(h.set_option_value("presolve_rule_off", rule_off) == HighsStatus::kOk);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.presolve() == HighsStatus::kOk);
            assert!(h.get_presolved_lp().num_row_ < 2);
            assert!(h.get_presolved_lp().num_col_ < 2);

            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn implied_bound_of_decimal_side() {
    // x4 = 1 leaves 1.46e-7 x2 = 1.2556e-6, so x2 = 8.6 and x1 = 0. The side is
    // no double, and the rounding error moves the bound of x2 from the first row
    // by 2.5e-10. The second row multiplies that by 779500. Presolve used to say
    // infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![55000000.0, 8.6, 1.0];
    lp.row_lower_ = vec![-2.9999987444, -6703700.0];
    lp.row_upper_ = vec![-2.9999987444, -6703700.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![4e-10, 1.46e-7, -3.0, 20.0, -779500.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn doubleton_chain_with_large_bounds() {
    // x_k = 1e14 x_(k-1), and x1 has bounds of 1000. Presolve passes them on
    // to x4 as bounds of 1e45. The activity of the last row in probing then lost
    // the term of y, and the solver ended with y = 0
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![-9.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -kHighsInf, -1000.0, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, 10.0, kHighsInf, 1000.0, kHighsInf, kHighsInf, kHighsInf];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 10.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12];
    lp.a_matrix_.index_ = vec![1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 0, 6];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, -1e14, 1.0, -1e14, 1.0, -1e14, 1.0, -1e14, 1.0, 2.0, -3.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous,
    ];
    check_optimum_of_presolve(&lp, -9.0, false, 1e-6, false);
}

#[test]
fn small_coefficient_of_unbounded_column() {
    // x0 has no lower bound, so its term of 3.6e-13 x0 can take any value. It
    // used to be dropped, and no integer x1 satisfies the equation without it
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0];
    lp.col_upper_ = vec![44000000.0, 4400.0];
    lp.row_lower_ = vec![6059.999841599982];
    lp.row_upper_ = vec![6059.999841599982];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![3.6e-13, 2.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    // The first solve leaves it out, and the second one has it
    check_optimum(&lp, kHighsOnString, 0.0, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, 0.0, true, 1e-6, false);
}

#[test]
fn cancelled_value_of_unbounded_column() {
    // The value 8.3e-14 is what a sum left that should be zero. The six equations
    // add up to 8.3e-14 x11 = 0, up to rounding errors. That fixed x11 near zero,
    // and the optimum was 113.81, although x11 = 16.54 misses its row by only
    // 1.4e-12. The first solve leaves the value out. The second has it, so it
    // loses that solution and must return the one that it started from
    let mut lp = HighsLp::default();
    lp.num_col_ = 12;
    lp.num_row_ = 11;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 6.0];
    lp.col_lower_ = vec![26.84, 22.02, 28.24, -5000.0, -kHighsInf, -5000.0, -5000.0, 0.0, 0.0, -5000.0, -5000.0, 0.0];
    lp.col_upper_ = vec![kHighsInf; 12];
    lp.col_upper_[1] = 67.0;
    lp.integrality_ = vec![HighsVarType::kContinuous; 12];
    lp.integrality_[7] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, -kHighsInf, 0.0, -3.64, -12.58, 29.73, -21.22, 16.54, -8.83];
    lp.row_upper_ = vec![0.0, kHighsInf, 100000.0, 0.0, kHighsInf, -3.64, -12.58, 29.73, -21.22, 16.54, -8.83];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 8, 11, 13, 15, 19, 21, 23, 25, 26];
    lp.a_matrix_.index_ = vec![6, 7, 6, 8, 0, 1, 6, 7, 0, 2, 9, 10, 11, 3, 11, 3, 4, 6, 9, 4, 5, 5, 10, 6, 10, 9];
    lp.a_matrix_.value_ = vec![
        1.0, -5000.0, -1.0, 1.0, 1.0, -1.0, 1.6, 100000.0, -1.0, 1.0, -1.6, 1.0, 1.0, -1.0,
        8.326672684688674e-14, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    ];
    check_optimum(&lp, kHighsOnString, 99.24, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, 99.24, true, 1e-6, false);
}

#[test]
fn small_value_counts_at_huge_value() {
    // At x1 = 5e10 its term of 1e-10 x1 satisfies the first row alone. Without
    // the term, x0 has to be 5
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![1.0, 0.0, 0.1];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![10.0, kHighsInf, 9.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![5.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 2];
    lp.a_matrix_.value_ = vec![1.0, 1e-10, 1.0, -1.0];
    // The second solve has the term
    check_optimum(&lp, kHighsOnString, 0.0, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, 0.0, true, 1e-6, false);
}

#[test]
fn small_value_counts_in_small_row() {
    // min y - i,  1e-7 y + 9e-10 x >= 2e-6,  x + w <= 1,  w + 2 i <= 3
    // The term of x is below 1e-9, but the coefficient of y is small as well. At
    // x = 1 the term moves y by 0.009. So no size of a term is negligible
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 5.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[3] = HighsVarType::kInteger;
    lp.row_lower_ = vec![2e-6, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 1.0, 3.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3];
    lp.a_matrix_.value_ = vec![1e-7, 9e-10, 1.0, 1.0, 1.0, 2.0];
    check_optimum(&lp, kHighsOnString, 18.991, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, 18.991, true, 1e-6, false);

    // The same with an integer column z <= 3 of coefficient 1 in the row, and its
    // side at 3 + 2e-6
    let mut large = lp.clone();
    large.num_col_ = 5;
    large.col_cost_.push(0.0);
    large.col_lower_.push(0.0);
    large.col_upper_.push(3.0);
    large.integrality_.push(HighsVarType::kInteger);
    large.row_lower_[0] = 3.0 + 2e-6;
    large.a_matrix_.start_ = vec![0, 3, 5, 7];
    large.a_matrix_.index_ = vec![0, 1, 4, 1, 2, 2, 3];
    large.a_matrix_.value_ = vec![1e-7, 9e-10, 1.0, 1.0, 1.0, 1.0, 2.0];
    check_optimum(&large, kHighsOnString, 18.991, true, 1e-6, false);
    check_optimum(&large, kHighsOffString, 18.991, true, 1e-6, false);

    // The term is in a row of its own, v = 9e-10 x, and the first has v instead
    let mut two = lp.clone();
    two.num_col_ = 5;
    two.num_row_ = 4;
    two.col_cost_.push(0.0);
    two.col_lower_.push(0.0);
    two.col_upper_.push(kHighsInf);
    two.integrality_.push(HighsVarType::kContinuous);
    two.row_lower_.push(0.0);
    two.row_upper_.push(0.0);
    two.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    two.a_matrix_.index_ = vec![0, 4, 1, 2, 2, 3, 1, 4];
    two.a_matrix_.value_ = vec![1e-7, 1.0, 1.0, 1.0, 1.0, 2.0, -9e-10, 1.0];
    check_optimum(&two, kHighsOnString, 18.991, true, 1e-6, false);
    check_optimum(&two, kHighsOffString, 18.991, true, 1e-6, false);
}

#[test]
fn solve_again_keeps_better_solution() {
    // The value 1.5e-14 is what a sum left that should be zero. Without it the
    // optimum is -317.47, and that solution satisfies the model within the
    // tolerance. With it, the equations fix x10 near 1200. The second solve has
    // the value, and presolve reduced it to empty. Its solution of -3954.8
    // replaced the better one
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 1.0;
    lp.num_col_ = 11;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-8.0, 3.0, 19.0, -26.0, -2.0, -21.0, -1.0, 26.0, 23.0, 3.0, 8.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -5000.0, 0.0, 0.0, -kHighsInf, -kHighsInf, 0.0, -5000.0, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf; 11];
    lp.col_upper_[0] = 4.0;
    lp.col_upper_[1] = 63.0;
    lp.col_upper_[4] = 4.0;
    lp.col_upper_[5] = 5000.0;
    lp.integrality_ = vec![HighsVarType::kContinuous; 11];
    lp.integrality_[4] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-37.5, 67.48999999999964, 138.12, -29.99];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 8, 15, 18];
    lp.a_matrix_.index_ = vec![3, 7, 9, 3, 5, 6, 7, 10, 0, 2, 3, 5, 7, 8, 10, 5, 6, 9];
    lp.a_matrix_.value_ = vec![
        -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.5e-14, 2.0, -5.0, 7.0, 5.0, -7.0, -6.0, -2.0, -1.0, -1.0, 1.0,
    ];
    check_optimum(&lp, kHighsOnString, -317.47, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, -317.47, true, 1e-6, false);
}

#[test]
fn solve_again_drops_gain_from_tolerance() {
    // The optimum is -1464.7652. Without the four small matrix values, the
    // solution of the first solve missed three rows by 9.9e-7 each. The flat
    // coefficients of x1 made it better by 2.8, and it replaced the optimum that
    // the second solve found, for the seeds 0 and 37
    let mut lp = HighsLp::default();
    lp.offset_ = -652.037776;
    lp.num_col_ = 10;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![
        0.001800018, -0.00009, 0.000400049, -2.99983, 17.99983, -74.0, 49.99982, 4.99984, -86.00024, 9.00011,
    ];
    lp.col_lower_ = vec![0.0; 10];
    lp.col_upper_ = vec![1e7, kHighsInf, 1e7, 1000.0, kHighsInf, 1.0, 50.0, 1.0, 50.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 10];
    for col in [5, 6, 7, 8] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![12182.2, -kHighsInf, 1184.99999926976, 391.2379997795, -kHighsInf];
    lp.row_upper_ = vec![12182.2, 24364.400441, kHighsInf, 391.2379997795, 8751.7039997795];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 6, 11, 13, 15, 20, 23, 26, 30, 32];
    lp.a_matrix_.index_ = vec![
        3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 0, 1, 0, 1, 2, 3, 4, 2, 3, 4, 0, 1, 2, 0, 1, 3, 4, 3, 4,
    ];
    lp.a_matrix_.value_ = vec![
        8e-14, -0.00037, -0.0007399999, -9e-14, -5e-14, -5e-14, 0.0004, 0.0008, -7e-13, -1e-5, -3e-5, 237.0,
        474.0, 6.0, 12.0, 697.0, 1394.0, 31.0, 73.0, 656.99, 68.0, -51.0, -153.0, 9.0, 18.0, 9.0, -83.0,
        -166.0, 85.0, 765.0, 0.01, 0.03,
    ];
    for seed in [0, 1, 2, 3, 37] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", 1);
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 1);
        assert!((h.get_info().objective_function_value + 1464.7652).abs() < 1e-2);
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn solve_again_ends_without_result() {
    // The optimum is 0. The second solve keeps the value of 9.8e-16, and then its
    // search branched on x0 without end. Without presolve two nodes are enough
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![8.0, -28.0, 0.0, 0.0, 0.0, 20.0, 0.0];
    lp.col_lower_ = vec![-78.0, 0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf; 7];
    lp.col_upper_[4] = 0.0;
    lp.col_upper_[5] = 5000.0;
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0; 5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 10, 12];
    lp.a_matrix_.index_ = vec![4, 5, 6, 2, 3, 1, 3, 0, 1, 4, 2, 5];
    lp.a_matrix_.value_ = vec![1.0, -1.0, 1.0, 1.0, -1.0, 9.8e-16, 1.0, -2.0, 7.0, -8.0, 4.0, -5.0];
    for seed in 0..5 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("random_seed", seed);
        h.set_option_value("time_limit", 60);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn solve_again_keeps_solution_without_room() {
    // The first solve finds the optimum of 271.34. With the two small values, the
    // second finds a point with terms of 1e19. It misses a row by 441, which
    // their rounding errors allow for, and its objective of -788.66 replaced the
    // optimum
    let mut lp = HighsLp::default();
    lp.offset_ = 3.0;
    lp.num_col_ = 9;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-7.0, -32.0, 4.0, -4.0, 16.0, 8.0, -2.0, 0.0, 2.0];
    lp.col_lower_ = vec![-1.0, -kHighsInf, -15.0, -kHighsInf, -kHighsInf, -8.0, -5000.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![0.0, kHighsInf, 0.0, kHighsInf, kHighsInf, 0.0, kHighsInf, 5000.0, 5000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 9];
    for col in [0, 2, 5] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![-76.0, -18.2899999999999925, 32.959999999999938, -14.67];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 8, 11, 13];
    lp.a_matrix_.index_ = vec![0, 1, 3, 4, 5, 1, 6, 7, 3, 7, 8, 6, 8];
    lp.a_matrix_.value_ = vec![3.0, 8.0, 1.0, -4.0, -2.0, 2.5e-15, -1.0, -1.0, -6.2e-14, 1.0, 1.0, 1.0, -1.0];
    for seed in 0..5 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", 1);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        h.set_option_value("mip_rel_gap", 0.0);
        h.set_option_value("mip_abs_gap", 0.0);
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        // The second solve may lack a proof
        if *h.get_model_status() != HighsModelStatus::kUnknown {
            assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        }
        assert!((h.get_info().objective_function_value - 271.34).abs() < 1e-4);
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn solve_again_passes_over_better_solution() {
    // The second solve ends with a point that is better than the solution of the
    // first, and needs the room for rounding errors. The solution of the first is
    // kept, but it is not optimal: the first model has an optimum of -30, where
    // it has 0, and the second is unbounded, where it has 48
    for bounded in [true, false] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 7;
        lp.num_row_ = 3;
        lp.integrality_ = vec![HighsVarType::kContinuous; 7];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        if bounded {
            lp.col_cost_ = vec![-3.0, 0.0, 3.0, 0.0, 9.0, 0.0, -6.0];
            lp.col_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, -kHighsInf, -5.0, -kHighsInf, -5.0];
            lp.col_upper_ = vec![kHighsInf, 2.0, kHighsInf, 1.0, kHighsInf, kHighsInf, 5.0];
            lp.integrality_[4] = HighsVarType::kInteger;
            lp.row_lower_ = vec![0.0, -kHighsInf, -1.28e-16];
            lp.row_upper_ = vec![0.0, 0.0, -1.28e-16];
            lp.a_matrix_.start_ = vec![0, 3, 5, 7];
            lp.a_matrix_.index_ = vec![0, 2, 4, 5, 6, 2, 6];
            lp.a_matrix_.value_ = vec![1.0, -1.0, -3.0, 2.0, 1.0, -3.2e-17, 1.0];
        } else {
            lp.col_cost_ = vec![-1.0, 6.0, 12.999999999999999724, -5.0, 12.0, -9.0, 5.0];
            lp.col_lower_ = vec![0.0, 3.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -1.0];
            lp.col_upper_ = vec![0.0, 13.0, 5.0, kHighsInf, kHighsInf, kHighsInf, 1.0];
            lp.integrality_[1] = HighsVarType::kInteger;
            lp.row_lower_ = vec![0.0, 8.0, 0.0];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 4, 9, 11];
            lp.a_matrix_.index_ = vec![2, 3, 5, 6, 0, 1, 2, 4, 5, 2, 4];
            lp.a_matrix_.value_ = vec![2.0, -1.0, -3.0, 1.0, -1.0, 1.0, -4.6e-17, 2.0, 1.0, 1.0, 8.1e-17];
        }
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", 1);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        // The solve without presolve may lack a proof
        if *h.get_model_status() == HighsModelStatus::kOptimal {
            assert!(bounded);
            assert!((h.get_info().objective_function_value + 30.0).abs() < 1e-4);
        }
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn solve_again_has_no_cutoff() {
    // min 1 - s,  1e-13 t + p - r = 0,  p = q,  q = s,  r = s,  s <= 0  with an
    // integer column that is in no row. The optimum is 1, and s = 1e-6 is within
    // the tolerance. The solution of the first solve was the cutoff of the
    // second. That fixed s, and the LP bound of 1 - 1e-6 stayed below the
    // objective
    let mut lp = HighsLp::default();
    lp.offset_ = 1.0;
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    // Columns i, t, p, q, s, r
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, -1.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf; 6];
    lp.col_upper_ = vec![kHighsInf; 6];
    lp.col_lower_[0] = 0.0;
    lp.col_upper_[0] = 1.0;
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![0.0; 5];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5, 7, 9, 10];
    lp.a_matrix_.index_ = vec![1, 2, 5, 2, 3, 3, 4, 4, 5, 4];
    lp.a_matrix_.value_ = vec![1e-13, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!(h.get_info().mip_solved_again == 1);
        assert!((h.get_info().objective_function_value - 1.0).abs() < 1e-5);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn second_solve_drops_no_more_values() {
    // The first solve leaves out 6.3e-12 of an unbounded column and 7.2e-12 of
    // a binary one. The second has to keep both. Without the second value an
    // equation became a ranged row, the LPs of nodes failed, and the search did
    // not end
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![4.0, -1.0, 29.0, 1.0, -16.0, 0.0, 10.0, 0.0, -24.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf, 0.0, -kHighsInf, 0.0, -kHighsInf, -79.0, -39.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 0.0, 5000.0, kHighsInf, 1.0, 0.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 9];
    lp.integrality_[5] = HighsVarType::kInteger;
    lp.integrality_[8] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-4.82, 0.0, -16.64, 25.38, -7.2400000003339, 3.32];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 7, 9, 12, 15, 19];
    lp.a_matrix_.index_ = vec![1, 6, 1, 2, 4, 7, 8, 0, 3, 2, 3, 6, 0, 4, 7, 1, 2, 4, 5];
    lp.a_matrix_.value_ = vec![
        -1.0, 1.0, 1.0, 6.0, -4.0, -1.0, -6.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 6.3e-12, 1.0, 1.0, -1.0,
        7.2e-12,
    ];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_abs_gap", 0) == HighsStatus::kOk);
    assert!(h.set_option_value("mip_max_nodes", 1000) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 1);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn objective_with_tiny_cost_of_large_column() {
    // min 2 a + 1e-12 y,  a + 4e-9 x >= 1,  x <= y  with integer columns. The
    // optimum is 0.00025 at x = y = 2.5e8. The tiny cost was taken for zero, so
    // the objective counted as a multiple of 2, and a = 1 as optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2.0, 0.0, 1e-12];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 3];
    lp.row_lower_ = vec![1.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2];
    lp.a_matrix_.value_ = vec![1.0, 4e-9, 1.0, -1.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("presolve", presolve) == HighsStatus::kOk);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 0.00025).abs() < 1e-5);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn small_value_counts_in_presolve_alone() {
    // p + 1e-10 q >= 5 with p <= 3 needs q >= 2e10. No solve follows presolve
    // here that could put the value back, so it must not end as infeasible
    let mut term = HighsLp::default();
    term.num_col_ = 2;
    term.num_row_ = 1;
    term.col_cost_ = vec![0.1, 0.0];
    term.col_lower_ = vec![0.0, 0.0];
    term.col_upper_ = vec![3.0, kHighsInf];
    term.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous];
    term.row_lower_ = vec![5.0];
    term.row_upper_ = vec![kHighsInf];
    term.a_matrix_.format_ = MatrixFormat::kRowwise;
    term.a_matrix_.start_ = vec![0, 2];
    term.a_matrix_.index_ = vec![0, 1];
    term.a_matrix_.value_ = vec![1.0, 1e-10];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(term.clone()) == HighsStatus::kOk);
    assert!(h.presolve() == HighsStatus::kOk);
    assert!(*h.get_model_presolve_status() == HighsPresolveStatus::kReducedToEmpty);
    Highs::reset_thread_scheduler(true);

    // The same row next to the model of mip-solve-again-if-infeasible-in-doubt.
    // The presolve that checks whether the model is infeasible needs the value
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.0];
    lp.col_lower_ = vec![0.0; 7];
    lp.col_upper_ = vec![30.0, 0.0, 5.0, 2.0, 1.0, 3.0, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    for col in [2, 3, 6] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![1000.0, 31.0, 31.000000005, 5.0];
    lp.row_upper_ = vec![kHighsInf, 31.0, 31.000000005, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8, 10];
    lp.a_matrix_.index_ = vec![1, 3, 0, 2, 3, 0, 2, 3, 5, 6];
    lp.a_matrix_.value_ = vec![1.0, 1000.0, 1.0, 3e-4, 1.0, 1.0, -9e-4, 1.0, 1.0, 1e-10];
    check_optimum(&lp, kHighsOnString, 1.0, true, 1e-6, false);
    check_optimum(&lp, kHighsOffString, 1.0, true, 1e-6, false);
}

#[test]
fn cancelled_value_of_bounded_column() {
    // The value 1e-11 fixed x0 at zero, so x1 had to be 1. Over the bounds of x0
    // its term is far below the feasibility tolerance
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![10.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf, 5.0];
    lp.row_upper_ = vec![0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 1, 3];
    lp.a_matrix_.index_ = vec![0, 0, 1];
    lp.a_matrix_.value_ = vec![1e-11, 1.0, 100.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn dropped_value_of_bounded_column() {
    // min 7 n,  x - a z = 5,  4e6 x + n >= 20000001,  z <= 1  with n integer.
    // Over the bounds of z its term is within the feasibility tolerance. Without
    // it, the first row had that much room, the second multiplied it by 4e6, and
    // n = 0 was optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    // Columns n, x, z, s
    lp.col_cost_ = vec![7.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![20.0, kHighsInf, 0.0, 9.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![5.0, 20000001.0, -kHighsInf];
    lp.row_upper_ = vec![5.0, kHighsInf, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 2, 3];
    for tiny in [false, true] {
        lp.col_upper_[2] = if tiny { 1e6 } else { 9000.0 };
        lp.a_matrix_.value_ = vec![1.0, if tiny { -9e-13 } else { -1e-10 }, 1.0, 4e6, 1.0, 1.0];
        // Without presolve, the LP can use its tolerance in the same way
        check_optimum(&lp, kHighsOnString, 7.0, false, 1e-6, false);
    }
}

#[test]
fn small_terms_of_equations() {
    // The term of the last coefficient of each model is within the feasibility
    // tolerance, so presolve drops it, also if it is off. The equation used to
    // keep its sides then. The LP divided the miss by the other small coefficient
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // 2e-10 x = 0,  2e-10 x + 2e-13 y = 1.5e-7,  and an integer column in no row
    // y = 750000 is feasible. Without y, x had to be 750, and the model ended as
    // infeasible
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1500.0, 1500000.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.0, 1.5e-7];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 1, 3];
    lp.a_matrix_.index_ = vec![0, 0, 1];
    lp.a_matrix_.value_ = vec![2e-10, 2e-10, 2e-13];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min b,  2 b + 3e-10 x - 1e-12 y = 1.9999994,  b binary
    // The solutions have b = 1. Without y, x had to be -2000, and the model ended
    // as infeasible
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 8000.0, 600000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![1.9999994];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![2.0, 3e-10, -1e-12];
    check_optimum_of_presolve(&lp, 1.0, false, 1e-6, false);

    // min b,  3e-10 x + 5e-13 y = 3.5e-7,  x <= 400000 b,  b binary
    // The optimum is 0, with y = 700000. Without y, x had to be 1167, and the
    // model ended at 1
    lp.num_row_ = 2;
    lp.col_upper_ = vec![1.0, 400000.0, 1400000.0];
    lp.row_lower_ = vec![3.5e-7, -kHighsInf];
    lp.row_upper_ = vec![3.5e-7, 0.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1];
    lp.a_matrix_.value_ = vec![3e-10, 5e-13, -400000.0, 1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // min b,  2 b + 3e-10 x - 1e-12 (y1 + y2 + y3) = 1.9999976,  y <= 800000
    // The solutions have b = 1 and all y at their upper bounds. Without the three
    // terms, a solution could miss the equation by 2.4e-6. So presolve drops only
    // one. If it is on, other steps add to the miss, and the MIP is solved again
    lp.num_col_ = 5;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 8000.0, 800000.0, 800000.0, 800000.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![1.9999976];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![2.0, 3e-10, -1e-12, -1e-12, -1e-12];
    check_optimum(&lp, kHighsOffString, 1.0, false, 1e-6, false);
}

#[test]
fn side_made_from_a_range() {
    // Both sides of a row are finite, and one was read as the other one less or
    // plus a range. It is close to zero and has the rounding error of the larger
    // side. A small coefficient magnifies that, and both models ended as
    // infeasible
    let mut lp = HighsLp::default();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;

    // 1.1e-11 x >= 5.5e-10,  1e-6 x = 5e-5,  and an integer column in no row
    // Only x = 50 is feasible, and the stored side asked for 50.000004
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![100.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous, HighsVarType::kInteger];
    lp.row_lower_ = vec![0.50000000055 - 0.5, 5e-5];
    lp.row_upper_ = vec![0.50000000055, 5e-5];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.1e-11, 1e-6];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);

    // 1e-11 x - 9e-10 y <= 5e-9,  4e-10 x + 6e-7 y <= 2e-7,  x = 500
    // Only y = 0 is feasible, and the first stored side asked for y >= 0.06.
    // This one ended as infeasible with presolve
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![5.0, 1000.0, 8000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-420381.219999995, -1539.3052998, -500.0];
    lp.row_upper_ = vec![-420381.219999995 + 420381.22, -1539.3052998 + 1539.3053, -500.0];
    lp.a_matrix_.start_ = vec![0, 2, 4, 5];
    lp.a_matrix_.index_ = vec![1, 2, 1, 2, 1];
    lp.a_matrix_.value_ = vec![1e-11, -9e-10, 4e-10, 6e-7, -1.0];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn small_term_in_scaled_row() {
    // 1e-12 x0 + 50 x2 + 3e-12 s x3 = 1e-12 s,  x2 = 0,  0 <= x0 <= s integer
    // x0 = s and x3 = 0 are feasible. Presolve drops the term of x0, also if it
    // is off, and the equation used to keep its sides. Then x3 had to be 1 / 3,
    // but 2.32 / s x0 + 30000 x2 + 30 x3 <= 4.02 allows only 0.134. The path
    // separator scaled the equation by 4.7e8 and cut off every solution. If s is
    // 1, then the term of x3 is dropped as well now. If s is 1000, it stays
    for s in [1.0, 1000.0] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 4;
        lp.num_row_ = 4;
        lp.col_cost_ = vec![-1.0 / s, 3.0, 0.0, 4.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
        lp.col_upper_ = vec![s, 4.0, 11.0, 1.0];
        lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
        lp.row_lower_ = vec![1e-12 * s, 21.0, -kHighsInf, 0.0];
        lp.row_upper_ = vec![1e-12 * s, kHighsInf, 4.02, 0.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 3, 5, 8, 9];
        lp.a_matrix_.index_ = vec![0, 2, 3, 1, 3, 0, 2, 3, 2];
        lp.a_matrix_.value_ = vec![1e-12, 50.0, 3e-12 * s, 7.0, 380000.0, 2.32 / s, 30000.0, 30.0, 139000.0];
        add_binary_equations(&mut lp, &[
            -2.0, 5.0, 0.0, -3.0, 8.0, -5.0, 0.0, 7.0, 5.0, -1.0, 5.0, -1.0, 7.0,
        ], &[vec![
            54.0, 20.0, 45.0, 64.0, 35.0, 38.0, 86.0, 94.0, 97.0, 34.0, 89.0, 67.0, 52.0,
        ], vec![14.0, 89.0, 30.0, 75.0, 60.0, 72.0, 36.0, 57.0, 72.0, 97.0, 73.0, 24.0, 12.0]], &[577.0, 533.0]);
        // The binaries cost 23. If the first row holds exactly, then x1 = 3 for
        // s = 1, and x0 = 999 for s = 1000. Within the tolerance, x0 = s and
        // x3 = 21 / 380000
        check_optimum_within_tolerance(&lp, if s == 1.0 { 31.0 } else { 22.0023333 }, 22.0 + 84.0 / 380000.0);
    }
}

#[test]
fn small_term_within_error_of_side() {
    // min -x0 + x1,  8e-10 x1 + 4e-9 x2 + 33000 x3 = 461999.9999999208,
    // 0.03 x0 + 0.04 x1 + 36.7 x2 = -734.02,  x2 >= -20,  x3 <= 14
    // The solution is x0 = -2, x1 = 1, x2 = -20 and x3 = 14. The term of x1 is
    // below the bound on the rounding error of the side, so presolve drops it.
    // The side still tells x1 = 0 from x1 = 1, and without room for the term the
    // path separator cut off every solution. The value of x2, which has no upper
    // bound, is above small_matrix_value. So it stays, and one solve is enough
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![-2.0, 0.0, -20.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, kHighsInf, 14.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    lp.row_lower_ = vec![461999.9999999208, -734.02];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![1, 2, 3, 0, 1, 2];
    lp.a_matrix_.value_ = vec![8e-10, 4e-9, 33000.0, 0.03, 0.04, 36.7];
    add_binary_equations(&mut lp, &vec![0.0; 12], &[vec![21.0, 97.0, 46.0, 76.0, 29.0, 15.0, 8.0, 88.0, 44.0, 91.0, 88.0, 91.0], vec![21.0, 98.0, 28.0, 1.0, 24.0, 82.0, 80.0, 96.0, 19.0, 92.0, 68.0, 41.0]], &[441.0, 429.0]);
    // Within the tolerance, x0 = -1 and x1 = 0 are feasible as well
    check_optimum_within_tolerance(&lp, 3.0, 1.0);
}

#[test]
fn dropped_term_of_large_side() {
    // The term of x0 is negligible and is dropped. The side used to get room of
    // 2.7e-5 for that. The solution used all of it and was refused, and the
    // solver ended with another objective or searched on
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![1.0, 9100000.0, 1.0];
    lp.row_lower_ = vec![2669999996.98908];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3];
    lp.a_matrix_.index_ = vec![0, 1, 2];
    lp.a_matrix_.value_ = vec![-2e-11, -1.2e-9, 2.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger];
    check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
}

#[test]
fn implied_integer_of_decimal_side() {
    // The second equation is 20 x0 + 22 x1 + 5e-7 x3 = 9614631382.0000002, and
    // x3 = 0.4 at the optimum. The side has no .0000002 as a double, so presolve
    // took x3 for a multiple of 2e6 and fixed it at 0. Then the model looked
    // infeasible. Points within the tolerances reach -480796686
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-1.0, -1.0, 2.0, -5.0, 0.0];
    lp.col_lower_ = vec![-1e9, -651151.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1e9, -651146.0, 3.0, 1.0, 38.0];
    lp.row_lower_ = vec![-28.88686978, 5873663579.68, 9614631382.0000002, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 5873663579.68, 9614631382.0000002, 1278.752167];
    lp.a_matrix_.start_ = vec![0, 4, 5, 7, 9, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 2, 0, 3, 1, 2, 1, 3];
    lp.a_matrix_.value_ = vec![-6e-8, 12.2, 20.0, -1e-6, 22.0, 1e-7, 880.0, 42.7, 5e-7, 18.3, 720.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    check_optimum_of_presolve(&lp, -480796684.0, false, 2.5, false);
}

#[test]
fn unbounded_without_dropped_bound() {
    // Presolve gives y a bound of at least 1e20, which counts as infinite. The LP
    // of the reduced model then has a ray, and the solver ended with kUnbounded
    let mut lp = HighsLp::default();
    // y = 1000 x passes on the bound of x
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 0.0, 1.0, 0.0, -1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![5e18, kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.row_lower_ = vec![0.0, -18.0, -kHighsInf, -16.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, kHighsInf, 10.0, kHighsInf, 9.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 7, 10, 12];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 5, 1, 3, 5, 1, 4];
    lp.a_matrix_.value_ = vec![-1000.0, 1.0, -0.5, 1.0, -1.0, 1.0, 2.0, -0.5, 1.0, -4.0, -1.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_.push(HighsVarType::kInteger);
    check_optimum_of_presolve(&lp, -2.5e21, true, 1e13, false);

    // 0.01 y <= 9e19 becomes a bound of y
    lp.num_col_ = 4;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, -1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 1.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, -5.0];
    lp.row_upper_ = vec![9e19, 18.0, 11.0, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 3, 5, 7];
    lp.a_matrix_.index_ = vec![0, 0, 1, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![0.01, -2.0, 1.0, -1.0, 1.0, -0.5, 1.0];
    lp.integrality_.drain(..2);
    check_optimum_of_presolve(&lp, -1.8e22, true, 1e14, false);
}

#[test]
fn side_of_row_scaled_to_integers() {
    // x1 <= 9860000000 / 0.17 x0 = 58000000000 x0. As doubles the quotient is
    // 57999999999.999996. After x0 was fixed at one, presolve counted that as a
    // change of the side of x1 - 58000000000 x0 <= 0, and rounded the side to -1
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![750000000.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![1.0, 116000000000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![0.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![-9860000000.0, 0.17];
    check_optimum_of_presolve(&lp, -57250000000.0, false, 1e-6, false);
    // the same with a lower side
    lp.row_lower_ = vec![0.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.value_ = vec![9860000000.0, -0.17];
    check_optimum_of_presolve(&lp, -57250000000.0, false, 1e-6, false);
}

#[test]
fn large_bound_after_division() {
    for section in 0..5 {
        // Presolve or probing divides a side or a bound, and the quotient is an
        // integer above 1e10. Its rounding error is larger than the feasibility
        // tolerance, and the integer used to be rounded away with it
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        let integer = HighsVarType::kInteger;
        let continuous = HighsVarType::kContinuous;

        // solves the model, and again with column col replaced by its negative
        let mut check = |col: i32, optimum: f64, lp: &mut HighsLp| {
            check_optimum_of_presolve(lp, optimum, false, 1e-6, false);
            lp.col_cost_[col as usize] *= -1.0;
            std::mem::swap(&mut lp.col_lower_[col as usize], &mut lp.col_upper_[col as usize]);
            lp.col_lower_[col as usize] *= -1.0;
            lp.col_upper_[col as usize] *= -1.0;
            for i in 0..lp.a_matrix_.index_.len() {
                if lp.a_matrix_.index_[i] == col {
                    lp.a_matrix_.value_[i] *= -1.0;
                }
            }
            check_optimum_of_presolve(lp, optimum, false, 1e-6, false);
        };

        if section == 0 {
            // scaled column
            // x1 = 37800000 is z = 352800000000 in units of the second row
            lp.num_col_ = 4;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, 0.0, 0.0, -1.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
            lp.col_upper_ = vec![1.0, 37800000.0, 1.0, 1.0];
            lp.integrality_ = vec![integer, continuous, integer, integer];
            lp.row_lower_ = vec![-504000000.0, -882000003.0];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 2, 6];
            lp.a_matrix_.index_ = vec![1, 3, 0, 1, 2, 3];
            lp.a_matrix_.value_ = vec![-16.0, 100800000.0, -0.063, -28.0, -2.937, 176400000.0];
            check(1, -1.0, &mut lp);
        }

        if section == 1 {
            // row with one column
            // x0 <= 9464000000 / 0.14 = 67600000000
            lp.num_col_ = 2;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, -1.0];
            lp.col_lower_ = vec![0.0, 0.0];
            lp.col_upper_ = vec![202800000000.0, 1.0];
            lp.integrality_ = vec![continuous, integer];
            lp.row_lower_ = vec![-kHighsInf, 1688813100000.0];
            lp.row_upper_ = vec![9464000000.0, 1688813100000.0];
            lp.a_matrix_.start_ = vec![0, 1, 3];
            lp.a_matrix_.index_ = vec![0, 0, 1];
            lp.a_matrix_.value_ = vec![0.14, 25.0, -1186900000.0];
            check(0, -1.0, &mut lp);
        }

        if section == 2 {
            // equation with two columns
            // x2 = 1000 x1 <= 96200000000
            lp.num_col_ = 4;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
            lp.col_upper_ = vec![1.0, 96200000.0, 97000000000.0, 1.0];
            lp.integrality_ = vec![integer, continuous, integer, integer];
            lp.row_lower_ = vec![0.0, 10581999.59103];
            lp.row_upper_ = lp.row_lower_.clone();
            lp.a_matrix_.start_ = vec![0, 2, 5];
            lp.a_matrix_.index_ = vec![1, 2, 0, 1, 3];
            lp.a_matrix_.value_ = vec![0.005, -0.000005, -0.409, 0.11, 0.00003];
            // both columns change their sign
            for sign in [1.0, -1.0] {
                lp.a_matrix_.value_[3] = sign * 0.11;
                lp.col_lower_[1] = if sign > 0.0 { 0.0 } else { -96200000.0 };
                lp.col_upper_[1] = if sign > 0.0 { 96200000.0 } else { 0.0 };
                lp.col_lower_[2] = if sign > 0.0 { 0.0 } else { -97000000000.0 };
                lp.col_upper_[2] = if sign > 0.0 { 97000000000.0 } else { 0.0 };
                check_optimum_of_presolve(&lp, 0.0, false, 1e-6, false);
            }
        }

        if section == 3 {
            // bound of a dual argument
            // x1 <= 691670000000 / 0.041 = 16870000000000
            lp.num_col_ = 3;
            lp.num_row_ = 2;
            lp.col_cost_ = vec![0.0, -1.0, 0.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0];
            lp.col_upper_ = vec![1.0, 134960000000000.0, 1.0];
            lp.integrality_ = vec![integer, continuous, integer];
            lp.row_lower_ = vec![151830000000.0, -kHighsInf];
            lp.row_upper_ = vec![151830000000.0, 691670000000.0];
            lp.a_matrix_.start_ = vec![0, 3, 4];
            lp.a_matrix_.index_ = vec![0, 1, 2, 1];
            lp.a_matrix_.value_ = vec![-0.007, 0.009, -3038000000.0, 0.041];
            check(1, -16870000000000.0, &mut lp);
        }

        if section == 4 {
            // bound that depends on a binary column
            // x3 <= 9860000000 / 0.17 x1 = 58000000000 x1
            lp.num_col_ = 6;
            lp.num_row_ = 4;
            lp.col_cost_ = vec![0.0, 750000000.0, 900000000.0, -1.0, -1.0, -3.0];
            lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            lp.col_upper_ = vec![1.0, 1.0, 1.0, 58000000000.0, 90600000000.0, 68600000000.0];
            lp.integrality_ = vec![integer; 6];
            lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
            lp.row_upper_ = vec![0.0, 0.0, 195000000000.0, 0.0];
            lp.a_matrix_.start_ = vec![0, 2, 4, 7, 9];
            lp.a_matrix_.index_ = vec![2, 4, 1, 3, 0, 4, 5, 0, 5];
            lp.a_matrix_.value_ = vec![
                -8154000000.0, 0.09, -9860000000.0, 0.17, 7300000000.0, 2.0, 4.0, -617400000000.0, 9.0,
            ];
            check(3, -198025000000.0, &mut lp);
        }
    }
}

#[test]
fn clique_with_dual_fix_probing() {
    // min -7 a - 5 c - 8 d + 2 e
    // -3e-7 a - 3e-7 e + 1e-8 y >= 0,  2 b - c - 0.03 y >= -1.5
    //  6 a - d - 2 e <= 1,             7 b + 3 d <= 7
    // a, b, c, d binary,  e <= 3 integer,  0 <= y <= 38
    // a = 1 needs y >= 30, and c = 1 needs y <= 16.67, so probing stored the
    // clique a + c <= 1. Dual-fix probing found e = 2 a and y = 38 - 21.33 c.
    // With these, a = c = 1 violates the first row by only 7.3e-7. Presolve
    // removed it as redundant within the feasibility tolerance and fixed c at 1.
    // The clique moved a to 0, and the optimum of -13 became -11.
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![-7.0, 0.0, -5.0, -8.0, 2.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 3.0, 38.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![0.0, -1.5, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 1.0, 7.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9, 11];
    lp.a_matrix_.index_ = vec![0, 4, 5, 1, 2, 5, 0, 3, 4, 1, 3];
    lp.a_matrix_.value_ = vec![-3e-7, -3e-7, 1e-8, 2.0, -1.0, -0.03, 6.0, -1.0, -2.0, 7.0, 3.0];
    check_optimum_within_tolerance(&lp, -13.0, -16.0);
}

#[test]
fn clique_of_row_with_large_term() {
    // 548e5 a - 734 b + 17 x + 0.3 c - 9e5 d = 10981999100000.3 holds for a = 0,
    // b = 0, c = 1, d = 1 and x at its upper bound of 646e9. The term of x has a
    // rounding error of 1e-3, and presolve used to conclude that d = 1 needs a =
    // 1
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 0.0, -3.0, 0.0, -4.1];
    lp.col_lower_ = vec![0.0; 5];
    lp.col_upper_ = vec![1.0, 1.0, 646e9, 1.0, 1.0];
    lp.row_lower_ = vec![10981999100000.3];
    lp.row_upper_ = vec![10981999100000.3];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![548e5, -734.0, 17.0, 0.3, -9e5];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_[2] = HighsVarType::kContinuous;
    // the solver used to end 158698 above the optimum
    check_optimum_of_presolve(&lp, -1938000000004.1, false, 1e3, false);
}

#[test]
fn root_lp_doubleton_equation_rounding() {
    // The only solution is x2 = 1, x3 = 15324. Subtracting multiples of the first
    // row leaves coefficients of 2.6e-5 in the others, and sides of 1e-9 that are
    // rounding errors. The presolve of the root LP took such a row for a proof
    // that the model is infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 4.0, -6.6, -150.0, 2.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 13709.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 24718.0, 1.0];
    lp.row_lower_ = vec![13709.0, -6854500.0, -12338099.999973999];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 15];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
    lp.a_matrix_.value_ = vec![
        -1833.0, -6349.0, -1615.0, 1.0, -1212.0, 916500.00002599997, 3174500.0000260002, 807500.0,
        -500.00000000000006, 606000.00002599997, 1649699.999974, 5714100.0, 1453500.000026,
        -900.00000000000011, 1090800.0,
    ];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    check_optimum_of_presolve(&lp, -2298606.6, false, 1e-6, false);
}

#[test]
fn fourier_motzkin_sides_that_cancel() {
    // Presolve eliminates the continuous column x. The sides of the new row are
    // 1e9 to 1e12 and cancel to a small number, with a rounding error that is
    // larger than the feasibility tolerance. The optimum satisfies the row with
    // no slack at all
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];

    // a = 1, b = 0 needs x = 6517000000. The solver used to end with a = 0, and
    // HiGHS 1.16.1 finds the optimum
    lp.col_cost_ = vec![-5.0, 5.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 6517000000.0];
    lp.row_lower_ = vec![-kHighsInf, 5389558999.927];
    lp.row_upper_ = vec![599564000000.083, kHighsInf];
    lp.a_matrix_.value_ = vec![0.083, 2820.0, 92.0, -0.073, 4850.0, 0.827];
    check_optimum_of_presolve(&lp, -5.0, false, 1e-6, false);

    // the only solution is a = b = 1, x = -350299999928. The new row was called
    // infeasible
    lp.col_cost_ = vec![1.0, 2.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -350300000000.0];
    lp.col_upper_ = vec![1.0, 1.0, 0.0];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![-52194699989.213, 318772999455.496];
    lp.a_matrix_.value_ = vec![-0.004, 0.063, 0.149, 0.016, -479.0, -0.91];
    // In doubles the solution misses the last row by 4e-5, and x can't repair
    // that
    check_optimum_of_presolve(&lp, 3.0, false, 1e-6, true);
}

#[test]
fn clique_row_with_side_error() {
    // Without x the row is 5820 a + 758 b + 0.061 c <= 758.061. This side is the
    // difference of numbers of 3e10, and has their rounding error. Presolve
    // scales the row by 1000 to look for cliques, and rounded the side to 758060.
    // So b and c could not both be one, but b = 1 needs c = 1
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![7.0, -7.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -154100000000.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.integrality_[3] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![32361000758.061];
    lp.row_upper_ = vec![32361000758.061];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![5820.0, 758.0, 0.061, -0.21];
    check_optimum_of_presolve(&lp, -7.0, false, 1e-6, false);
}

#[test]
fn integer_bound_with_side_error() {
    // The optimum is a = b = 1, x = 385299999640. Presolve substitutes x, and the
    // sides of 1.7e11 cancel to a number of the size of the coefficients of a and
    // b. Its rounding error, divided by 0.03, took the bound of b past one
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-5.0, -9.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 385300000000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![165293699845.467, 385299999640.39];
    lp.row_upper_ = vec![kHighsInf, 385299999640.39];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 5];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 2];
    lp.a_matrix_.value_ = vec![-0.063, -0.03, 0.429, 0.39, 1.0];
    check_optimum_of_presolve(&lp, -14.0, false, 1e-6, false);
}

#[test]
fn side_scaled_beyond_its_error() {
    // The optimum is a = 1, b = 0, x = 713200000, and the second row then holds
    // with no slack. Presolve cuts the coefficients of b and x there to 2e-6,
    // which is the rounding error of a side of 3e10. Scaled to integers, the side
    // is off by a whole unit, and it was rounded so that x could not reach its
    // upper bound. HiGHS 1.16.1 finds the optimum
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-6.0, 3.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 713200000.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-66327608810.0, -32094000000.272];
    lp.row_upper_ = vec![-66327608810.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-8810.0, -8.47, -93.0, -0.272, 700.0, -45.0];
    check_optimum_of_presolve(&lp, -6.0, false, 1e-6, false);
}

#[test]
fn binary_moves_column_within_rounding() {
    // The equation needs a = c = d = 1 and x = -420100000, its lower bound.
    // Presolve removes the equation and leaves x a range of 1e-6 for the rounding
    // error. b = 1 needs x at its lower bound, but dual fixing replaced x by its
    // lower bound + 1e-6 b, and the second row then forbade b = 1. HiGHS 1.16.1
    // finds the optimum
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, -8.0, 0.0, 0.0, 6.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -420100000.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![44951483.508, 30667307526.552, -kHighsInf];
    lp.row_upper_ = vec![44951483.508, kHighsInf, 31507683.4];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 9, 14];
    lp.a_matrix_.index_ = vec![0, 2, 3, 5, 0, 1, 2, 4, 5, 0, 1, 2, 4, 5];
    lp.a_matrix_.value_ = vec![
        3.42, 780.0, 0.088, -0.107, 7610.0, -0.248, -83.2, 950.0, -73.0, -11.4, 19.0, 170.0, 12.6, -0.075,
    ];
    check_optimum_of_presolve(&lp, -8.0, false, 1e-6, false);
}

#[test]
fn large_double_is_not_an_integer() {
    // Presolve scaled 30000 x1 + 9e-12 x2 = 30000.0000000000225 by 1 / 9e-12. Any
    // value of the size of 3.3e15 passed as an integer there, so x2 was taken for
    // an integer column. It has to be 2.5, and the model ended as infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 3;
    // x0, x1, x2
    lp.col_cost_ = vec![8.0, 4.0, 1.0];
    lp.col_lower_ = vec![0.0, -1.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 80.0];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous];
    lp.row_lower_ = vec![-1725.0, 100000.0, 30000.0000000000225];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 30000.0000000000225];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6];
    lp.a_matrix_.index_ = vec![0, 2, 0, 2, 1, 2];
    lp.a_matrix_.value_ = vec![-300.0, -690.0, 10000.0, 40000.0, 30000.0, 0.000000000009];
    check_optimum_of_presolve(&lp, 6.5, false, 1e-6, false);
}

#[test]
fn row_scaled_to_large_inexact_integers() {
    // Presolve scaled a row to coefficients of 5e11 that it took for integers,
    // and its side then missed the optimal point by 7e-3. It used to stop at
    // 287562047.
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    // x0, x1, x2, x3, x4, x5, x6
    lp.col_cost_ = vec![-7.0, 0.0, 0.0, 0.0, -3.0, -6.0, 1.0];
    lp.col_lower_ = vec![0.0, -62067225602.0, -3879201602.0, -30548712602.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![5.0, 62067225602.0, 3879201602.0, 30548712602.0, 1.0, 1.0, 1724089600.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, -2549055331.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, -2549055331.0, -7647165993.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 10, 14];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 3, 4, 5, 6];
    lp.a_matrix_.value_ = vec![
        -7758403200.0, 1.25, -0.2, 3.2, -6.3, -0.8, 0.2, -68666780.0, 862044800.0, -1.0, 0.6, -206000337.976,
        2586134397.976, -3.0,
    ];
    check_optimum_of_presolve(&lp, 105158295.0, false, 1e-3, false);
}

#[test]
fn side_close_to_an_integer() {
    // Row r4 gives x7 = 72866452.00000055 at the optimum. Its side misses an
    // integer by 70 times its rounding error, so x7 is not an integer column.
    // Rounding x7 moves the next row by 12 times as much, and the search then
    // stopped at -68146055.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    // x0, x1, x2, x3, x4, x5, x6, x7
    lp.col_cost_ = vec![-4.0, 0.0, 0.0, 0.0, 0.0, -6.0, -5.0, -1.0];
    lp.col_lower_ = vec![0.0, -2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 122205380.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -72866451.99999944767333984375, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, -72866451.99999944767333984375, -874397423.999993372080078125];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 12, 16];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 4, 5, 6, 7];
    lp.a_matrix_.value_ = vec![
        -0.005, 3.2, -0.95, -6.4, -0.72, 2.5, -0.063, -0.16, 0.021, 61102690.0, -4720410.0, -1.0, 0.252,
        733232280.0, -56644920.002139, -12.0,
    ];
    check_optimum_of_presolve(&lp, -72866460.0, false, 1e-3, false);
}

#[test]
fn pivot_next_to_large_coefficient() {
    // The first equation gives x1 = -772252600 / 0.8 x0. Presolve kept it, since
    // 0.8 is tiny next to 772252600. The terms of x1 in two nearly parallel rows
    // then missed them by more than the tolerance, and the optimum was lost.
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    // x0, x1, x2, x3, x4, x5, x6, x7, x8
    lp.col_cost_ = vec![-1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 7.0, 9.0, 1.0];
    lp.col_lower_ = vec![0.0, -9653157502.0, -42232564064.0, -5015116984.0, -22254581611.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![5.0, 9653157502.0, 42232564064.0, 5015116984.0, 22254581611.0, 1.0, 1.0, 1.0, 551609000.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger, HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -21715734311.402099609375, -152010140177.402697265625];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, -21715734311.402099609375, -152010140177.402697265625];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 13, 18];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8];
    lp.a_matrix_.value_ = vec![
        -772252600.0, -0.8, -0.7, -0.16, -0.19, -1.6, -0.71, 0.16, 3.3, -5904050.0, 551609000.0, 472597500.0,
        -1.0, 23.1, -41328347.588, 3861263002.412, 3308182500.0, -7.0,
    ];
    check_optimum_of_presolve(&lp, 150391976.0, false, 1e-3, false);
}

#[test]
fn small_value_next_to_a_bound() {
    // The first two rows give x2 = 3e-8 at x0 = 38, and the other rows multiply
    // that until x7 can be 1. Presolve set x2 to its bound 0, since it took the
    // side of 3458000 to be off by 3.5e-8, and x7 then had to be 4.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 7;
    // x4, x5, x6, x7, x8, x9, x10, x11
    lp.col_cost_ = vec![16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![100.0, 1000.0, 10.0, 10.0, 100.0, 10.0, 100.0, 10.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![3457.99999999997, -0.00000006, 0.0, -kHighsInf, 2694.0, 304.0, -10.0];
    lp.row_upper_ = vec![3457.99999999997, -0.00000006, 0.0, 26.9997, 2694.0, 304.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12, 14];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7];
    lp.a_matrix_.value_ = vec![91.0, -1.0, -1000.0, -1.0, -10.0, 1.0, -1000.0, 1.0, 100.0, -2.0, 100.0, 1.0, -3.0, 2.0];
    // without presolve, points within the tolerances are better
    check_optimum(&lp, kHighsOnString, 622.0, false, 1e-6, false);
}

#[test]
fn value_close_to_a_bound_is_not_at_it() {
    // 201 x0 - x1 = 11255.99999999999 gives x1 = 9e-12 at x0 = 56. That is only
    // 4 machine epsilons of the side, but it is what the doubles say, and the
    // other rows multiply it by 50000. Presolve set one of the columns to its
    // bound 0, and the optimum of -397 was lost.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![-7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0];
    lp.col_lower_ = vec![0.0; 8];
    lp.col_upper_ = vec![99.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 20.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[0] = HighsVarType::kInteger;
    *lp.integrality_.last_mut().unwrap() = HighsVarType::kInteger;
    lp.row_lower_ = vec![11255.99999999999, 0.0, 0.0, 0.0, 0.0, 0.0, -kHighsInf];
    lp.row_upper_ = vec![11255.99999999999, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99999874];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12, 14];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7];
    lp.a_matrix_.value_ = vec![201.0, -1.0, -5.0, 1.0, -1.0, 1.0, -10.0, 1.0, -10.0, 1.0, -100.0, 1.0, -3.0, 1.0];
    // without presolve, the tolerances can hide the value
    check_optimum(&lp, kHighsOnString, -397.0, false, 1e-6, false);
}

#[test]
fn parallel_rows_with_large_sides() {
    // the last row is 12 times the one before, up to 0.212 of x5. their sides are
    // near 8e14, and doubles are 0.125 apart there. once the first three columns
    // are substituted, the sides of the parallel rows crossed by such a rounding
    // error, and presolve called the model infeasible.
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![6.0, 0.0, 0.0, 0.0, -7.0, 6.0, -6.0, 1.0];
    lp.col_lower_ = vec![0.0, -27077734752.0, -1404657490158.0, -6292865555902.0, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![5.0, 27077734752.0, 1404657490158.0, 6292865555902.0, 1.0, 1.0, 1.0, 3938579600.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    for col in [1, 2, 3] {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 67963830606811.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 67963830606811.0, 815565967281736.212];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 11, 16];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7];
    lp.a_matrix_.value_ = vec![
        -2166218780.0, 0.8, -8.3, 0.16, -5.6, 1.25, 27.0, 1687125.0, 984644900.0, 3418400.0, -1.0, 324.0,
        20245500.0, 11815738804.212, 41020800.0, -12.0,
    ];
    check_optimum(&lp, kHighsOnString, 102041839.0, false, 1e-6, false);
}

#[test]
fn analytic_centre_next_to_a_bound() {
    // x0 = 2 gives x1 = -4, and x0 = 3 gives x1 = 4e13 - 4. The optimum has
    // x0 = 3, x2 = 0 and x3 = 5. The interior point solver stops at x1 = 5000,
    // where x0 is next to 2, the least value that the rows allow. That was taken
    // for the analytic centre, x0 was fixed at 2, and 0 was returned as optimal.
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![3.0, 0.0, 3.0, -3.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0, 0.0];
    lp.col_upper_ = vec![4.0, kHighsInf, 1.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 4];
    lp.row_lower_ = vec![-1440000000.000072, -kHighsInf];
    lp.row_upper_ = vec![-1440000000.000072, -4.94];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-720000000.0, 1.8e-5, -10.0, -45.0, 0.02];
    // With several threads -9 is returned: x0 = 2 + 1.2e-13 and x1 = 1 satisfy
    // the first row, and x0 is integral within the tolerance
    check_optimum_within_tolerance(&lp, -6.0, -9.0);

    // Every column of this one can move, and all duals of the centre are zero.
    // If x0 and x1 are 1 and x1 may miss that by 1e-9, x3 can be 175630465. If
    // every column may miss its bound by 1e-6, x3 can be 175629984
    lp.col_cost_ = vec![6.0, 4.0, 8.0, 1.0];
    lp.num_row_ = 1;
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 951447800.0];
    lp.row_lower_ = vec![-651510883.0000001];
    lp.row_upper_ = vec![-651510882.9999999];
    lp.a_matrix_.start_ = vec![0, 4];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3];
    lp.a_matrix_.value_ = vec![-156518.49120768, -475723900.0, 4666417.0, -1.0];
    check_optimum_within_tolerance(&lp, 175786987.0, 175629994.0);
}

#[test]
fn reduced_costs_of_the_bound() {
    // The LP of the root ends with a dual of 2e-6 on the last row, for a lower
    // side that this row does not have. The bound left it out, the reduced costs
    // didn't, and that is 1e-5 for x5. So reduced cost fixing raised its lower
    // bound to 1, and -26 was returned. The optimum has x0 = 2, x2 = x4 = 1 and
    // x3 = x5 = 0. HiGHS 1.16.1 returns -25 for most seeds.
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-7.0, 0.0, -7.0, 9.0, -6.0, -1.0];
    lp.col_lower_ = vec![0.0, -kHighsInf, 0.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![4.0, kHighsInf, 1.0, 1.0, 1.0, 5.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[1] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![23759998211.249996, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![23759998211.250004, 65119992649.25, -248.80125];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 7, 13];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![
        7920000000.0, 9.0, 37.0, 32560000000.0, 32560000000.0, 3.0, 0.5, -57.0, -0.001, -33.0, -5.0, -40.0,
        5.0,
    ];
    for seed in 0..5 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("random_seed", seed);
        h.set_option_value("mip_rel_gap", 0.0);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 27.0).abs() < 1e-4);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_presolve_time_limit() {
    for section in 0..2 {
        // The limit is reached in presolve, so the search must not be set up, which
        // takes long for a large model
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("time_limit", 0.0);
        let inf = highs.get_infinity();
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![1.0, 1.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![10.0, 10.0];
        lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];

        if section == 0 {
            // setup would find that the model is infeasible
            // x - y >= 5 and 2x - 3y <= -9: no row shows it alone, propagation does
            lp.a_matrix_.value_ = vec![1.0, -1.0, 2.0, -3.0];
            lp.row_lower_ = vec![5.0, -inf];
            lp.row_upper_ = vec![inf, -9.0];
            assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
            highs.run();
            assert!(*highs.get_model_status() == HighsModelStatus::kTimeLimit);
            highs.set_option_value("time_limit", inf);
            highs.run();
            assert!(*highs.get_model_status() == HighsModelStatus::kInfeasible);
        }

        if section == 1 {
            // a start solution is kept
            lp.offset_ = 7.0;
            lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
            lp.row_lower_ = vec![3.0, -inf];
            lp.row_upper_ = vec![inf, 4.0];
            assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
            let mut start = HighsSolution::default();
            start.col_value = vec![4.0, 1.0];
            assert!(highs.set_solution(&start) == HighsStatus::kOk);
            highs.run();
            assert!(*highs.get_model_status() == HighsModelStatus::kTimeLimit);
            assert!(highs.get_info().primal_solution_status == kSolutionStatusFeasible);
            assert!(highs.get_info().objective_function_value == 12.0);
            assert!(highs.get_solution().col_value == start.col_value);
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_trivial_point_outside_implied_integer_bounds() {
    // min 20 a + 30 b + 40 c - 3 d - 4 e - 5 f
    // y <= 7 a + 9 b + 11 c,  6 d + 7 e + 8 f <= y,  a + b + c + d + e + f <= 9,
    // 20 <= y <= 30,  a to f integer in [0, 3]
    // Presolve makes y an implied integer. The rows allow the point 0, but y does
    // not. It used to be tried and dropped, and as it looks better than the
    // optimum, the MIP was solved again without presolve.
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![20.0, 30.0, 40.0, -3.0, -4.0, -5.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0];
    lp.col_upper_ = vec![3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 30.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_.push(HighsVarType::kContinuous);
    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![0.0, 0.0, 9.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 8, 14];
    lp.a_matrix_.index_ = vec![0, 1, 2, 6, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5];
    lp.a_matrix_.value_ = vec![-7.0, -9.0, -11.0, 1.0, 6.0, 7.0, 8.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().mip_solved_again == 0);
    assert!((h.get_info().objective_function_value - 48.0).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_conflict_needed_reason_near_global_bound() {
    // min z over 0.16 p = 161817284.1 a,  1.6 q = 0.3 p,  1.6 r = 0.3 q,
    // 0.03 r + 32 s = 0,  0.3 s + 1e5 (b + c) - z = -1000,  a, b, c binary
    // a = 1 gives s = -33333 and needs b or c, so the optimum is a = 0, z = 1000.
    // Propagation made s <= -3333, and at the end p > 0 with a = 0. To explain
    // that, a conflict needed only s <= -5e-10, which the rows between turn into a
    // violation of more than 1e-6 in the first row. But it is within 1e-9 of the
    // global bound 0, so it was left out, and the conflict became q <= 189627733.5
    // alone. It forced a = 1, and 91000 was returned as optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    // Columns a, p, q, r, s, b, c, z
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    lp.col_lower_ = vec![0.0, -2022716052.0, -379259260.0, -71111112.0, -66667.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 2022716052.0, 379259260.0, 71111112.0, 66667.0, 1.0, 1.0, 1000000.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous, HighsVarType::kContinuous, HighsVarType::kInteger, HighsVarType::kInteger,
        HighsVarType::kInteger,
    ];
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -1000.0];
    lp.row_upper_ = vec![0.0, 0.0, 0.0, 0.0, -1000.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 12];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7];
    lp.a_matrix_.value_ = vec![-161817284.1, 0.16, -0.3, 1.6, -0.3, 1.6, -0.03, -32.0, 0.3, 100000.0, 100000.0, -1.0];

    let mut check = |lp: &HighsLp| {
        for presolve in [kHighsOnString, kHighsOffString] {
            for jump in [false, true] {
                for seed in 0..10 {
                    let mut h = Highs::new();
                    h.set_option_value("output_flag", DEV_RUN);
                    h.set_option_value("presolve", presolve);
                    h.set_option_value("mip_heuristic_run_feasibility_jump", jump);
                    h.set_option_value("random_seed", seed);
                    h.set_option_value("mip_rel_gap", 0);
                    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                    assert!(h.run() == HighsStatus::kOk);
                    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
                    assert!((h.get_info().objective_function_value - 1000.0).abs() < 1e-3);
                    Highs::reset_thread_scheduler(true);
                }
            }
        }
    };
    check(&lp);

    // Another binary d, and 0.9 s + 300000.001 b + 3e5 c + 3e6 d - 3 z <= -3000.
    // This one went wrong in HiGHS 1.16.1 too
    lp.num_col_ = 9;
    lp.num_row_ = 6;
    lp.col_cost_.push(0.0);
    lp.col_lower_.push(0.0);
    lp.col_upper_.push(1.0);
    lp.integrality_.push(HighsVarType::kInteger);
    lp.row_lower_.push(-kHighsInf);
    lp.row_upper_.push(-3000.0);
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 13, 18];
    lp.a_matrix_.index_ = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 7, 4, 5, 6, 8, 7];
    lp.a_matrix_.value_ = vec![
        -161817284.1, 0.16, -0.3, 1.6, -0.3, 1.6, -0.03, -32.0, 0.3, 100000.0, 100000.0, 1000000.0, -1.0, 0.9,
        300000.001, 300000.0, 3000000.0, -3.0,
    ];
    check(&lp);
}

#[test]
fn mip_split_beside_unproven_ray() {
    // min costs y,  weights y <= capacity,  x_0 = y_0,  x_i = 1e11 x_(i-1)
    // y_0 = 1 needs values above the largest double, and a ray that shows it is
    // no proof. Nodes were given up if no column of the ray was left to split,
    // even if a split of another column fixes one of them
    let mut solve = |costs: &Vec<f64>, weights: &Vec<f64>, capacity: f64, length: i32, wide: bool, kernel: bool, threads: i32, highs: &mut Highs| {
        let num_y = costs.len() as i32;
        let mut lp = HighsLp::default();
        lp.num_col_ = num_y + wide as i32 + length;
        lp.num_row_ = length + 1 + wide as i32;
        lp.col_cost_ = costs.clone();
        lp.col_cost_.resize(lp.num_col_ as usize, 0.0);
        lp.col_lower_ = vec![-kHighsInf; lp.num_col_ as usize];
        lp.col_upper_ = vec![kHighsInf; lp.num_col_ as usize];
        lp.integrality_ = vec![HighsVarType::kContinuous; lp.num_col_ as usize];
        lp.row_lower_ = vec![0.0; lp.num_row_ as usize];
        lp.row_upper_ = vec![0.0; lp.num_row_ as usize];
        lp.a_matrix_.start_ = vec![0];
        let mut add = |row: i32, value: f64, lp: &mut HighsLp| {
            lp.a_matrix_.index_.push(row);
            lp.a_matrix_.value_.push(value);
        };
        let mut end = |lp: &mut HighsLp| {
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as i32);
        };
        for i in 0..num_y + wide as i32 {
            lp.col_lower_[i as usize] = 0.0;
            lp.col_upper_[i as usize] = if i < num_y { 1.0 } else { 1e9 };
            lp.integrality_[i as usize] = HighsVarType::kInteger;
            if i == 0 {
                add(0, -1.0, &mut lp);
            }
            // The wide column can have any value, whatever the others are
            add(if i < num_y { length } else { length + 1 }, if i < num_y { weights[i as usize] } else { 1.0 }, &mut lp);
            end(&mut lp);
        }
        for i in 0..length {
            add(i, 1.0, &mut lp);
            if i + 1 != length {
                add(i + 1, -1e11, &mut lp);
            }
            end(&mut lp);
        }
        lp.row_lower_[length as usize] = -kHighsInf;
        lp.row_upper_[length as usize] = capacity;
        if wide {
            lp.row_lower_[(length + 1) as usize] = -kHighsInf;
            lp.row_upper_[(length + 1) as usize] = 2e9;
        }
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("threads", threads);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_node_lp_kernel", kernel);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        highs.set_option_value("mip_max_nodes", 1000);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
    };
    for kernel in [false, true] {
        for threads in [1, 2] {
            // The best solution has y_0 = 0
            let mut highs = Highs::new();
            solve(&vec![
                -4.0, -5.0, -4.0, -8.0, -5.0, -5.0, -7.0, -7.0,
            ], &vec![8.0, 5.0, 4.0, 5.0, 4.0, 2.0, 4.0, 6.0], 19.5, 36, false, kernel, threads, &mut highs);
            assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
            assert!((highs.get_info().objective_function_value + 29.0).abs() < 1e-6);
            Highs::reset_thread_scheduler(true);

            // The best solution has y_0 = 1 and no double holds it. The search split
            // the wide column until it reached a limit
            let mut beside = Highs::new();
            solve(&vec![
                -20.0, -8.0, -9.0, -8.0, -7.0,
            ], &vec![5.0, 7.0, 6.0, 8.0, 9.0], 17.5, 30, true, kernel, threads, &mut beside);
            assert!(*beside.get_model_status() == HighsModelStatus::kUnknown);
            assert!((beside.get_info().objective_function_value + 17.0).abs() < 1e-6);
            assert!(beside.get_info().mip_dual_bound < -29.0 + 1e-6);
            assert!(beside.get_info().mip_node_count < 100);
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_point_of_lp_of_model_is_no_bound() {
    // A solution has the value 1036179985. Without presolve the LP of the model
    // itself gives a bound of each node that is left without a column to split.
    // Simplex stopped at a point above what its duals prove, and the value of
    // that point was taken as the bound. So the search ended at 1036180010. The
    // columns without entries are needed to see that
    let mut lp = HighsLp::default();
    lp.num_col_ = 20;
    lp.num_row_ = 12;
    lp.col_cost_ = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    lp.col_lower_ = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -13600.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -22500000.0,
    ];
    lp.col_upper_ = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 1.0, 36.0, 34.0, 1.0, 1.0, 1.0, 534000000.0, 20400.0, 1.0, 1.0, 1.0,
        1.0, 5600.0, 15000000.0,
    ];
    lp.integrality_ = vec![HighsVarType::kInteger; lp.num_col_ as usize];
    *lp.integrality_.last_mut().unwrap() = HighsVarType::kContinuous;
    lp.row_lower_ = vec![
        -135120.000019, 0.0, 180428820.049, -6766079999.902, 0.0, -45000000.0, 315000000.0, -65.964085,
        -33780.0, 0.0, -2255360000.0, -202680.000057,
    ];
    lp.row_upper_ = vec![
        -135120.000019, 0.0, kHighsInf, kHighsInf, kHighsInf, -45000000.0, 315000000.0, kHighsInf, -33780.0,
        0.0, -2255360000.0, -202680.000057,
    ];
    lp.a_matrix_.start_ = vec![0, 0, 2, 5, 6, 9, 10, 13, 15, 18, 21, 21, 23, 26, 29, 32, 32, 32, 35, 37, 39];
    lp.a_matrix_.index_ = vec![
        1, 9, 1, 5, 6, 1, 0, 8, 11, 4, 0, 8, 11, 2, 4, 0, 8, 11, 3, 4, 10, 3, 10, 2, 3, 10, 0, 8, 11, 2, 3,
        10, 0, 8, 11, 1, 9, 5, 6,
    ];
    lp.a_matrix_.value_ = vec![
        -5808.0000291, 726.0, -3.0, -2285000.0, 15995000.0, -0.0000097, -27200.000019, -6800.0, -40800.000019,
        -7.0, -28488.0, -7122.0, -42732.000057, 2.0, 4.0, -36.0, -9.0, -54.0, 238650000.0, -8.0, 79550000.0,
        801000000.049, 267000000.0, 0.4, -15.0, -5.0, 4.0, 1.0, 6.0, -5447200.049, 204270000.049, 68090000.0,
        -24456.0, -6114.0, -36683.999981, 8.0, -1.0, 2.0, -14.0,
    ];
    for kernel in [false, true] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("threads", 1);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_node_lp_kernel", kernel);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() == HighsStatus::kOk);
        assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
        assert!(highs.get_info().objective_function_value < 1036179986.0);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_lp_of_model_keeps_small_terms() {
    // min 100 x_2 + 2 y + 3 z
    // -5e7 x_1 - 7e7 x_2 + 2^-44 y - 2^-38 z = -5e7 - 3461 / 2^27
    // 7 x_1 + 3 / 2^43 y + 5 / 2^37 z <= 7 + 1135455871 / 2^42
    // Only x_1 = 1 and x_2 = 0 keep to the equation. Then z is y / 64 + 7088128,
    // and the optimum is 795634 at y = -1e7. Without presolve, the LP of the
    // model itself had no y in the rows, because its coefficients are below
    // 1e-12. Its bound was too high, and HiGHS returned 797440 as optimal
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 100.0, 2.0, 3.0];
    lp.col_lower_ = vec![0.0, 0.0, -1e7, 0.0];
    lp.col_upper_ = vec![5.0, 1.0, 1e7, 1e7];
    lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous];
    let side = -5e7 - 3461.0 * 2.0_f64.powi(-27);
    lp.row_lower_ = vec![side, -kHighsInf];
    lp.row_upper_ = vec![side, 7.0 + 1135455871.0 * 2.0_f64.powi(-42)];
    lp.a_matrix_.start_ = vec![0, 2, 3, 5, 7];
    lp.a_matrix_.index_ = vec![0, 1, 0, 0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![
        -5e7, 7.0, -7e7, 2.0_f64.powi(-44), 3.0 * 2.0_f64.powi(-43), -2.0_f64.powi(-38),
        5.0 * 2.0_f64.powi(-37),
    ];
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("threads", 1);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("mip_rel_gap", 0.0);
    highs.set_option_value("mip_abs_gap", 0.0);
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() != HighsStatus::kError);
    assert!(highs.get_info().mip_dual_bound <= 795634.0 * (1.0 + 1e-5));

    // min x_2 + y + z
    // -5e5 x_1 - 7e5 x_2 + 2^-41 y - 2^-36 z = -5e5 + 263469 / 2^33
    // Only x_1 = 1 and x_2 = 0 keep to it. Then y is 67448064 + 32 z. The duals
    // of an LP without the term of y prove less than that, and the result was
    // "Unknown"
    lp.num_row_ = 1;
    lp.col_cost_ = vec![0.0, 1.0, 1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, -1e8, 0.0];
    lp.col_upper_ = vec![5.0, 1.0, 1e8, 1e8];
    lp.row_lower_ = vec![-5e5 + 263469.0 * 2.0_f64.powi(-33)];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.start_ = vec![0, 1, 2, 3, 4];
    lp.a_matrix_.index_ = vec![0, 0, 0, 0];
    lp.a_matrix_.value_ = vec![-5e5, -7e5, 2.0_f64.powi(-41), -2.0_f64.powi(-36)];
    assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kOk);
    assert!(*highs.get_model_status() == HighsModelStatus::kOptimal);
    assert!(approx(highs.get_info().objective_function_value, 67448064.0));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_lp_stand_in_keeps_tiny_steps() {
    // min cost c - (k + 1000) v_0 + k v_1 + 1000 v_2
    // v_1 >= v_0, v_1 >= v_2, v_2 >= v_0, a c + small v_1 >= side
    // tiny c + b <= 1
    // The costs of v_0, v_1 and v_2 cancel, so they can grow at no cost until c
    // is zero, and the optimum is zero. Per unit of v_1 the column c moves by
    // less than 1e-14. That step was left out, and with it the bound of c, so the
    // LP seemed to prove that c is large. Without presolve HiGHS returned 500000
    // and 5 as optimal
    struct Numbers {
        cost: f64,
        k: f64,
        a: f64,
        small: f64,
        side: f64,
        tiny: f64,
    }
    for n in [Numbers { cost: 1e5, k: 1e7, a: 1e6, small: 1e-9, side: 5e6, tiny: 0.0 }, Numbers { cost: 1.0, k: 1e5, a: 1.0, small: 2e-12, side: 5.0, tiny: 2.0_f64.powi(-59) }] {
        let mut lp = HighsLp::default();
        lp.num_col_ = 5;
        lp.num_row_ = 5;
        lp.col_cost_ = vec![n.cost, -(n.k + 1000.0), n.k, 1000.0, 0.0];
        lp.col_lower_ = vec![0.0; 5];
        lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.0];
        lp.integrality_ = vec![HighsVarType::kContinuous; 5];
        lp.integrality_[4] = HighsVarType::kInteger;
        lp.row_lower_ = vec![0.0, 0.0, 0.0, n.side, -kHighsInf];
        lp.row_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.0];
        lp.a_matrix_.start_ = vec![0, 2, 4, 7, 9, 10];
        lp.a_matrix_.index_ = vec![3, 4, 0, 2, 0, 1, 3, 1, 2, 4];
        lp.a_matrix_.value_ = vec![n.a, n.tiny, -1.0, -1.0, 1.0, 1.0, n.small, -1.0, 1.0, 1.0];
        if n.tiny == 0.0 {
            // The matrix has no zeros
            lp.a_matrix_.start_ = vec![0, 1, 3, 6, 8, 9];
            lp.a_matrix_.index_.remove(1);
            lp.a_matrix_.value_.remove(1);
        }
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("threads", 1);
        highs.set_option_value("presolve", kHighsOffString);
        highs.set_option_value("mip_rel_gap", 0.0);
        highs.set_option_value("mip_abs_gap", 0.0);
        assert!(highs.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(highs.run() != HighsStatus::kError);
        assert!(highs.get_info().mip_dual_bound <= 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_second_run_has_dual_bound() {
    // max 18 x - 0.0002 y
    // 2 x <= 20000000 d + b + e - 8807876,  4 x <= 40000000 c,
    // -5 a + b + c + 2 y = 696,  36 c + 21 e <= 510
    // a <= 6, b, d <= 1 and c <= 7 integer, 7 <= e <= 13 integer
    // 0 <= x <= 10000000,  348 <= y <= 30348
    // The second run starts from the solution of the first one. Its cutoff and a
    // variable bound of x leave no better solution, but the room for rounding
    // errors in the bound of x hides that from propagation. The dual bound used
    // to stay infinite, so the MIP was solved again without presolve.
    let mut lp = HighsLp::default();
    lp.sense_ = ObjSense::kMaximize;
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, 18.0, -0.0002];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 348.0];
    lp.col_upper_ = vec![6.0, 1.0, 7.0, 1.0, 13.0, 10000000.0, 30348.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 5];
    lp.integrality_.resize(7, HighsVarType::kContinuous);
    lp.row_lower_ = vec![0.0, 8807876.0, 696.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, kHighsInf, 696.0, 510.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = vec![0, 1, 3, 6, 7, 9, 11, 12];
    lp.a_matrix_.index_ = vec![2, 1, 2, 0, 2, 3, 1, 1, 3, 0, 1, 2];
    lp.a_matrix_.value_ = vec![-5.0, 1.0, 1.0, 40000000.0, 1.0, 36.0, 20000000.0, 1.0, 21.0, -4.0, -2.0, 2.0];

    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("mip_rel_gap", 0);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    for run in 0..2 {
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        let info = h.get_info();
        assert!(info.mip_solved_again == 0);
        assert!((info.objective_function_value - 100729241.9304).abs() < 1e-5);
        assert!((info.mip_dual_bound - info.objective_function_value).abs() < 1e-5);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_dual_bound_is_a_number() {
    // The multipliers of a root LP leave residuals below 2^-1023. They were
    // scaled up by an infinite factor, which made the dual bound NaN. Every
    // comparison with that is false, so the MIP ended as optimal with any
    // incumbent
    let filename = crate::instance("dual-bound-nan.mps");
    for seed in 0..4 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", 1);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value("mip_heuristic_run_feasibility_jump", false);
        h.set_option_value("random_seed", seed);
        h.set_option_value("mip_rel_gap", 0);
        h.set_option_value("mip_abs_gap", 0);
        assert!(h.read_model(&filename) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 573.4921875).abs() < 1e-5);
        assert!((h.get_info().mip_dual_bound - 573.4921875).abs() < 1e-5);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_conflict_explained_bound_not_relaxed() {
    // Ten binaries a with two rows that a single a meets, and it has a5 = 1.
    // x >= 0.1 y - 0.1,  x <= 1e-5 z,  z <= 20000 b,  b + a5 <= 1
    // So b = 0, y <= 1, and the optimum is -60. y >= 2 gives x >= 0.1, z >=
    // 10000, b = 1 and a5 = 0. Conflict analysis needs z >= 1 to explain b = 1,
    // and x >= 1e-10 to explain that. It used to explain x >= 1e-10 - 1e-9, which
    // y >= 1 is enough for. The conflict was that y >= 1 and a5 = 1 cannot both
    // hold, and -40 was returned as optimal. HiGHS 1.16.1 returns -40 too
    let mut lp = HighsLp::default();
    lp.num_col_ = 14;
    lp.num_row_ = 6;
    // Columns a0 to a9, y, x, z, b
    let x: HighsInt = 11;
    lp.col_cost_ = vec![0.0, 0.0, -40.0, -20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0; 14];
    lp.col_lower_[x as usize] = -1.0;
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 20000.0, 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 14];
    lp.integrality_[x as usize] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![172.0, 162.0, -0.1, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![174.0, 164.0, kHighsInf, 0.0, 0.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 10, 20, 22, 24, 26, 28];
    lp.a_matrix_.index_ = vec![
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 10, 11, 12, 12, 13, 13, 5,
    ];
    lp.a_matrix_.value_ = vec![
        47.0, 58.0, 58.0, 33.0, 4.0, 50.0, 16.0, 30.0, 26.0, 2.0, 14.0, 22.0, 15.0, 44.0, 7.0, 45.0, 31.0,
        32.0, 13.0, 59.0, 1.0, -0.1, 1.0, -1e-5, 1.0, -20000.0, 1.0, 1.0,
    ];

    for presolve in [kHighsOnString, kHighsOffString] {
        for jump in [false, true] {
            for seed in 0..10 {
                let mut h = Highs::new();
                h.set_option_value("output_flag", DEV_RUN);
                h.set_option_value("presolve", presolve);
                h.set_option_value("mip_heuristic_run_feasibility_jump", jump);
                h.set_option_value("random_seed", seed);
                h.set_option_value("mip_rel_gap", 0);
                assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(h.run() == HighsStatus::kOk);
                assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
                assert!((h.get_info().objective_function_value + 60.0).abs() < 1e-6);
                Highs::reset_thread_scheduler(true);
            }
        }
    }
}

#[test]
fn mip_lp_small_coefficient_counts() {
    // Presolve keeps a coefficient of 1e-12 or less if its term counts over the
    // range of the column. The LP solver drops it. The LP of the reduced model
    // was then infeasible, or cut off the optimum, and a worse solution of a
    // heuristic was returned as optimal
    let mut lp = HighsLp::default();
    // -2^-52 z is -2.2204e-4 to within 1e-15, and the row allows -2.2192e-4 for
    // all terms with a small coefficient. So x0 = 0, x1 = 2 and x2 = 1 leave them
    // room, and each of the other columns is at the bound that its cost prefers
    lp.num_col_ = 7;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = vec![7.0, 7.0, 100.0, 2.0, -2.0_f64.powi(-10), 2.0_f64.powi(-20), -1.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, -1000.0, 0.0, 1e12];
    lp.col_upper_ = vec![1.0, 2.0, 1.0, 1e7, 1000.0, 1e5, 1e12 + 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    for col in 3..6 {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![-0.0002219163973464777228628008742816746234893798828125];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 6];
    lp.a_matrix_.value_ = vec![
        5e7, -2e7, -1e7, 5.0 * 2.0_f64.powi(-45), -2.0_f64.powi(-50), 3.0 * 2.0_f64.powi(-48),
        -2.0_f64.powi(-52),
    ];
    let mut test = |optimal_objective: f64, lp: &HighsLp| {
        for presolve in [kHighsOnString, kHighsOffString] {
            for seed in 0..10 {
                let mut h = Highs::new();
                h.set_option_value("output_flag", DEV_RUN);
                h.set_option_value("presolve", presolve);
                h.set_option_value("random_seed", seed);
                h.set_option_value("mip_rel_gap", 0);
                assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(h.run() == HighsStatus::kOk);
                assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
                assert!((h.get_info().objective_function_value - optimal_objective).abs() < 100.0);
                Highs::reset_thread_scheduler(true);
            }
        }
    };
    // 14 + 100 + 2e7 + 1000 / 1024 + 1e5 / 2^20 - 1e12
    test(-999979999885.0, &lp);

    // The optimum has x0 = 0, x1 = 4 and the other columns at the bounds that
    // their costs prefer
    lp.num_col_ = 6;
    lp.num_row_ = 2;
    lp.sense_ = ObjSense::kMinimize;
    lp.col_cost_ = vec![0.0, 2.0, -2.0_f64.powi(-10), 2.0_f64.powi(-19), -1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0, -1e8, -1e6, 0.0, 1e10];
    lp.col_upper_ = vec![5.0, 5.0, 1e8, 1e6, 1e9, 1e10 + 1.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    for col in 2..5 {
        lp.integrality_[col as usize] = HighsVarType::kContinuous;
    }
    lp.row_lower_ = vec![-kHighsInf, 59999.99970265015144832432270050048828125];
    lp.row_upper_ = vec![419999.9997340884874574840068817138671875, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 6, 11];
    lp.a_matrix_.index_ = vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5];
    lp.a_matrix_.value_ = vec![
        7e4, 7e4, -2.0_f64.powi(-46), -5.0 * 2.0_f64.powi(-48), -2.0_f64.powi(-40), -3.0 * 2.0_f64.powi(-50),
        -1e4, 2e4, -5.0 * 2.0_f64.powi(-49), -5.0 * 2.0_f64.powi(-42), 2.0_f64.powi(-52),
    ];
    // 8 - 1e8 / 1024 - 1e6 / 2^19 - 1e9 + 1e10
    test(8999902349.84, &lp);
}

#[test]
fn mip_ray_of_rounded_costs() {
    // The costs are the last row minus seven times the third, so the LP is
    // bounded by zero. Presolve substitutes a free column, and the other costs
    // get rounding errors that are large compared to them. The reduced LP then
    // has a ray that gains 1e-11. HiGHS returned unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![-35020.0, 188990.0, 0.0, 175000.0, 195990.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf; 6];
    lp.col_upper_ = vec![kHighsInf; 6];
    lp.col_lower_[5] = -8.0;
    lp.col_upper_[5] = -1.0;
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[5] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, -kHighsInf, -kHighsInf, -kHighsInf, 0.0];
    lp.row_upper_ = vec![kHighsInf, 0.0, 0.0, 0.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 10, 13, 16];
    lp.a_matrix_.index_ = vec![0, 2, 3, 0, 1, 3, 0, 1, 3, 4, 0, 2, 4, 0, 1, 4];
    lp.a_matrix_.value_ = vec![
        25.0, 1.0, -22.0, -27.0, -17.0, 10.0, 5000.0, -27000.0, -25000.0, -28000.0, -9000.0, 1000.0, 12000.0,
        -20.0, -10.0, -10.0,
    ];
    let mut test = |status: HighsModelStatus, lp: &HighsLp| {
        for presolve in [kHighsOnString, kHighsOffString] {
            for seed in 0..10 {
                let mut h = Highs::new();
                h.set_option_value("output_flag", DEV_RUN);
                h.set_option_value("presolve", presolve);
                h.set_option_value("random_seed", seed);
                assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(h.run() == HighsStatus::kOk);
                assert!(*h.get_model_status() == status);
                if status == HighsModelStatus::kOptimal {
                    assert!((h.get_info().objective_function_value).abs() < 1e-6);
                }
                Highs::reset_thread_scheduler(true);
            }
        }
    };
    test(HighsModelStatus::kOptimal, &lp);

    // The first row now has a multiplier of -1e-6, but no upper side. That is
    // much more than the rounding errors
    lp.col_cost_ = vec![-35020.000025, 188990.0, -1e-6, 175000.000022, 195990.0, 0.0];
    test(HighsModelStatus::kUnbounded, &lp);
}

#[test]
fn mip_implied_integer_misses_row() {
    // The second row gives column 3 a value that misses an integer by 2e-7. That
    // is within the storage error of the side, so presolve called the column an
    // implied integer. But the row misses by 2.4e-6 then. Its sides were rounded
    // past each other, and HiGHS returned infeasible
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, 0.0, -1.0, 5.0];
    lp.col_lower_ = vec![0.0, -3.0, 0.0, 0.0, 0.0];
    lp.col_upper_ = vec![1.0, 0.0, 1e8, 3e8, 1.0];
    lp.integrality_ = vec![
        HighsVarType::kInteger, HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kContinuous,
        HighsVarType::kContinuous,
    ];
    lp.row_lower_ = vec![6990.0, 3300000065.9999978];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![1, 2, 4, 0, 1, 3];
    lp.a_matrix_.value_ = vec![4.0, 7e-5, 2.0, 55.0, -22.0, 11.0];
    for seed in 0..10 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("random_seed", seed);
        h.set_option_value("mip_rel_gap", 0.0);
        h.set_option_value("mip_abs_gap", 0.0);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value + 299999998.9999998).abs() < 1e-5);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_pump_without_integer_columns() {
    // The root fixes every integer column and keeps an implied integer whose LP
    // value is fractional. The pump took its second round for a cycle and flipped
    // a column of the empty list, which ended in a segmentation fault. The best
    // point misses the third row by 2.7e-6, less than a double can tell at 4e10,
    // so the test asks only that the solve ends
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-15.0, -15.0, 0.0, 13.0, 0.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0, 0.0, -99022000843.0, 396006263467.0];
    lp.col_upper_ = vec![1.0, 1.0, 1.0, 1.0, 1.0, -98978000843.0, 396006263505.0];
    lp.integrality_ = vec![HighsVarType::kInteger; 7];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.integrality_[6] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-297000002529.0, -15840250539600.0, 626011.4000027005];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 9];
    lp.a_matrix_.index_ = vec![0, 2, 5, 1, 3, 6, 4, 5, 6];
    lp.a_matrix_.value_ = vec![-6.0, -27.0, 3.0, 80.0, -160.0, -40.0, -0.7, 0.4, 0.1];
    for seed in 0..5 {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("mip_node_lp_kernel", true);
        h.set_option_value("mip_root_sepa_rounds_factor", 1.0);
        h.set_option_value("mip_rel_gap", 0.0);
        h.set_option_value("mip_abs_gap", 0.0);
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_ray_along_dropped_value() {
    // Presolve substitutes x0 and leaves the first row a value of -1.2e-23 for
    // x2, which has no upper bound. The LP solver drops it, so the LP lacks a side
    // of that row, and along it the LP is unbounded. The MIP is not: the row
    // limits x1, and that limits x2. HiGHS returned unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 8.0, -4000.0, 0.0, 0.0, -8.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, 0.0, 0.0, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![kHighsInf; 7];
    lp.col_upper_[5] = 4e9;
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.integrality_[3] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-3199999920.0, 8.25, -7959999998.0];
    lp.row_upper_ = vec![-3199999920.0, 8.25, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 5, 10, 17];
    lp.a_matrix_.index_ = vec![0, 1, 3, 5, 6, 0, 1, 2, 3, 6, 0, 1, 2, 3, 4, 5, 6];
    lp.a_matrix_.value_ = vec![
        6e-12, 1.0, 3.0, -8.0, 8.0, 5.0, 6e-11, 1e-11, -5.0, 1.0, -6e-12, 8.0, -4.0, -3.0, -9.0, 1.0, 9e-10,
    ];
    let mut test = |status: HighsModelStatus, lp: &HighsLp| {
        for presolve in [kHighsOnString, kHighsOffString] {
            for seed in 0..10 {
                let mut h = Highs::new();
                h.set_option_value("output_flag", DEV_RUN);
                h.set_option_value("presolve", presolve);
                h.set_option_value("random_seed", seed);
                assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
                assert!(h.run() == HighsStatus::kOk);
                // Presolve doesn't tell the two apart
                if *h.get_model_status() != HighsModelStatus::kUnboundedOrInfeasible || status == HighsModelStatus::kOptimal {
                    assert!(*h.get_model_status() == status);
                }
                if status == HighsModelStatus::kOptimal {
                    assert!((h.get_info().objective_function_value / -242161600635362.0 - 1.0).abs() < 1e-6);
                }
                Highs::reset_thread_scheduler(true);
            }
        }
    };
    test(HighsModelStatus::kOptimal, &lp);

    // Without the bound of x5 nothing limits x1
    lp.col_upper_[5] = kHighsInf;
    test(HighsModelStatus::kUnbounded, &lp);
}

#[test]
fn mip_ray_needs_feasible_point() {
    // min a + 3.6e-9 z,  a + 3.9e-14 y = 6 + 2.184e-10,  5.4 y <= 30240 - 1e-8
    // 2.7e-13 z - 6.1 y <= 200000,  a + b - w = 2,  a and b integer,  z free
    // z has a ray, but there is no solution: a = 6 needs y = 5600, which misses
    // the second row by 1e-8. A rounding error of the first row moves y by more
    // than that, so the point that simplex returned met every row, and HiGHS
    // returned unbounded
    let mut lp = HighsLp::default();
    lp.num_col_ = 5;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![1.0, 0.0, 0.0, 3.6e-9, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -kHighsInf, 0.0];
    lp.col_upper_ = vec![9.0, 1.0, kHighsInf, kHighsInf, 5.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 5];
    lp.integrality_[1] = HighsVarType::kInteger;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, 6.0000000002184, 2.0];
    lp.row_upper_ = vec![200000.0, 30240.0 - 1e-8, 6.0000000002184, 2.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 3, 5, 8];
    lp.a_matrix_.index_ = vec![2, 3, 2, 0, 2, 0, 1, 4];
    lp.a_matrix_.value_ = vec![-6.1, 2.7e-13, 5.4, 1.0, 3.9e-14, 1.0, 1.0, -1.0];
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..10 {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("presolve", presolve);
            h.set_option_value("random_seed", seed);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            assert!(*h.get_model_status() == HighsModelStatus::kUnboundedOrInfeasible);
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_lp_with_bound_beyond_infinite() {
    // The equations and x3 >= 0 ask for x1 >= 1.4e13 and x2 >= 1.1e24, so
    // propagation gives x2 a lower bound beyond infinite_bound. The LP solver
    // refuses such an LP, and the MIP solver went on with an empty one. With more
    // than one thread it then read rows that this LP doesn't have
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0; 4];
    lp.col_lower_ = vec![0.0, -kHighsInf, -kHighsInf, 0.0];
    lp.col_upper_ = vec![0.0, kHighsInf, kHighsInf, 1.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[3] = HighsVarType::kInteger;
    lp.row_lower_ = vec![0.0, -1.0, -kHighsInf];
    lp.row_upper_ = vec![0.0, -1.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 8];
    lp.a_matrix_.index_ = vec![1, 2, 0, 1, 3, 0, 2, 3];
    lp.a_matrix_.value_ = vec![4.0, -5e-11, -4e-21, -7e-14, 1.0, -2e-13, -9e-12, 1.0];
    for threads in [1, 2, 8] {
        Highs::reset_global_scheduler(true);
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", threads);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() != HighsStatus::kError);
        // x3 = 0 is feasible
        assert!(*h.get_model_status() != HighsModelStatus::kInfeasible);
    }
    Highs::reset_global_scheduler(true);
}

#[test]
fn mip_ray_beside_dropped_value() {
    // The LP solver drops the value of -1e-23. Its ray then lacks the small move
    // of x1 that keeps to the first row, and HiGHS returned unknown
    let mut lp = HighsLp::default();
    lp.num_col_ = 4;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.0, 0.0, -7.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, 0.0, -kHighsInf];
    lp.col_upper_ = vec![1.0, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 4];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = vec![45.0, 0.0];
    lp.row_upper_ = vec![45.0, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![1, 3, 2, 3];
    lp.a_matrix_.value_ = vec![3.0, -1e-23, -1.0, 5.0];
    let mut solve = |presolve: &str, seed: i32, lp: &HighsLp| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("presolve", presolve);
        h.set_option_value("random_seed", seed);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        let status = *h.get_model_status();
        Highs::reset_thread_scheduler(true);
        return status;
    };
    let mut is_unbounded = |status: HighsModelStatus| {
        return status == HighsModelStatus::kUnbounded || status == HighsModelStatus::kUnboundedOrInfeasible;
    };
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..5 {
            assert!(is_unbounded(solve(presolve, seed, &lp)));
        }
    }

    // With this bound x3 is at most 2.55e25. The ray misses the row by as little
    lp.col_upper_[1] = 100.0;
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..5 {
            assert!(!is_unbounded(solve(presolve, seed, &lp)));
        }
    }

    // The LP solver drops no value of this model, but presolve makes values of
    // -2e-16 and -8e-13
    lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 6;
    lp.col_cost_ = vec![4.0, -3.2e-05, 0.0, -0.082, 9.7e-06, -7.0, 0.0, 7.0];
    lp.col_lower_ = vec![-2.0, -kHighsInf, 0.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![1.0, kHighsInf, 1.0, kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf];
    lp.integrality_ = vec![HighsVarType::kContinuous; 8];
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.row_lower_ = vec![-3.0000000000295, -kHighsInf, -24.0, 2699940.0, -8.003563973, 359960.0];
    lp.row_upper_ = vec![-3.0000000000295, -3240000.999999162, -24.0, 2699940.0, -8.003563973, 359960.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 6, 8, 10, 13, 15];
    lp.a_matrix_.index_ = vec![1, 4, 5, 0, 2, 6, 4, 7, 6, 7, 0, 3, 6, 1, 6];
    lp.a_matrix_.value_ = vec![
        -0.3, 0.3, -1.1e-09, 8.0, -9.0, 1.1e-09, 4.0, -0.4, 6.0, 1.1e-09, -8.0, -1.1e-09, 1.1e-09, -8.0, 0.8,
    ];
    for seed in 0..5 {
        assert!(is_unbounded(solve(kHighsOnString, seed, &lp)));
    }
}

#[test]
fn mip_root_cuts_that_move_nothing() {
    // One step of a double at 2.8e16 is 4, so every cut round at the root leaves
    // the LP solution where it was. The progress of such a round was NaN. No
    // round counted as a stall then, and the root only ended at the time limit.
    // The model is what a restart left of a larger one. After a restart the root
    // has no other limit on its rounds, so the factor takes that limit away
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0, -463.0, -1.0, -15.0, 27999999999999948.0];
    lp.col_upper_ = vec![1.0, 1.0, -407.0, 0.0, -12.0, 3e16];
    lp.integrality_ = vec![HighsVarType::kInteger; 6];
    lp.integrality_[5] = HighsVarType::kContinuous;
    lp.row_lower_ = vec![-2.8e16, -28000000000000064.0, -kHighsInf];
    lp.row_upper_ = vec![-2.8e16, -28000000000000064.0, 1.0];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 3, 7, 9];
    lp.a_matrix_.index_ = vec![2, 4, 5, 0, 1, 4, 5, 1, 3];
    lp.a_matrix_.value_ = vec![0.125, 1.0, -1.0, -1.0, 1.0, 9.0, -1.0, -5.0, -5.0];
    for kernel in [false, true] {
        for seed in 0..3 {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("presolve", kHighsOffString);
            h.set_option_value("mip_root_sepa_rounds_factor", 1e6);
            h.set_option_value("mip_node_lp_kernel", kernel);
            h.set_option_value("random_seed", seed);
            h.set_option_value("time_limit", 30.0);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            h.run();
            assert!(*h.get_model_status() != HighsModelStatus::kTimeLimit);
            Highs::reset_thread_scheduler(true);
        }
    }
}

#[test]
fn mip_merged_columns_of_huge_range() {
    // y is between -5000 and 0, so by the last row the integer column w is
    // between -6.8e16 and -1.4e14, and the row before it fixes x at -5.9e-15 w.
    // The solve with the small values merges an integer and a continuous column.
    // To split the value again, every integer from the lower bound was tried, and
    // adding one to -6.8e16 changes nothing: HiGHS never ended and didn't read
    // the time limit
    //
    // The columns are w, x, a, y, p, q, b
    let mut lp = HighsLp::default();
    lp.num_col_ = 7;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
    lp.col_lower_ = vec![-kHighsInf, 0.0, -kHighsInf, -5000.0, -5000.0, -kHighsInf, -kHighsInf];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, kHighsInf, 0.0, kHighsInf, 0.0, 0.0];
    lp.integrality_ = vec![HighsVarType::kContinuous; 7];
    for col in [0, 5] {
        lp.integrality_[col as usize] = HighsVarType::kInteger;
    }
    lp.row_lower_ = vec![0.0, 0.0, 0.0, 0.0, -10.520000000001406];
    lp.row_upper_ = lp.row_lower_.clone();
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 5, 7, 9, 11];
    lp.a_matrix_.index_ = vec![4, 6, 1, 2, 4, 2, 5, 0, 1, 0, 3];
    lp.a_matrix_.value_ = vec![-1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -7e-14, 5.9e-15, 1.0, 7.4e-14, -1.0];

    for threads in [1, 4] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        h.set_option_value("threads", threads);
        h.set_option_value("time_limit", 60.0);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
        // 10.520000000001406 * 5.9 / 74
        assert!((h.get_info().objective_function_value - 0.8387567565).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
}

/// Writes the model to a file, and solves that with presolve off and on. The
/// optimum is 1
fn check_lp_file_with_optimum_1(name: &str, text: &str) {
    let filename = std::env::temp_dir().join(format!("{name}-{}.lp", std::process::id()));
    std::fs::write(&filename, text).unwrap();
    let filename = filename.to_str().unwrap();
    for presolve in [kHighsOffString, kHighsOnString] {
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", DEV_RUN);
        highs.set_option_value("presolve", presolve);
        assert!(highs.read_model(filename) == HighsStatus::kOk);
        highs.run();
        assert_eq!(*highs.get_model_status(), HighsModelStatus::kOptimal);
        assert!(approx(highs.get_info().objective_function_value, 1.));
    }
    std::fs::remove_file(filename).unwrap();
}

#[test]
fn bound_from_rounded_integer() {
    // min x,  1000 x + y = 1000 + 5e-14,  z = 1e8 y,  z >= 4e-6 with x binary and
    // y <= 1. So x = 1 and y = 5e-14. The side is stored as 1000. Taken as exact,
    // it gives y = 0, and then z misses its row by more than the tolerance
    check_lp_file_with_optimum_1(
        "bound-from-rounded-integer",
        "min\n x\nst\n 1000 x + y = 1000.00000000000005\n z - 1e8 y = 0\n \
         z - 4e-6 w >= 0\nbounds\n y <= 1\n w = 1\nbinary\n x\nend\n",
    );
}

#[test]
fn doubleton_equation_error_of_other_column() {
    // the side of the second row is stored as 2000139, so s <= 139 is off by up
    // to 1e-10. y >= 0 gives s >= 139. so presolve fixes s at 139 and y at 0, but
    // y = 9e-11 is right, and z needs it. the numbers of the third row are exact
    check_lp_file_with_optimum_1(
        "doubleton-equation-error-of-other-column",
        "min\n x\nst\n g = 1\n 2000000 g + s <= 2000139.0000000000931\n \
         y - s = -139\n z - 1e8 y = 0\n z - 7e-3 w >= 0\n \
         s - 417 x <= 0\n s + 2 x <= 556\n\
         bounds\n g <= 2\n s <= 278\n y <= 1\n w = 1\nbinary\n x\nend\n",
    );
}

#[test]
fn doubleton_equation_rounded_integer() {
    // min x,  S x + y = S + d,  z = F y,  z >= need  with x binary and y <= 1. So
    // x = 1 and y = d. The side is stored as S. Presolve then gives y its lower
    // bound 0, and z misses its row by more than the tolerance unless the error
    // of the equation counts. In the last section y = 1 - d is at its upper bound
    for rows in [
        // large factor
        " 1000 x + y = 1000.00000000000005\n z - 1e10 y = 0\n z - 4e-4 w >= 0\n",
        // large side
        " 1e9 x + y = 1000000000.00000005\n z - 1e4 y = 0\n z - 4e-4 w >= 0\n",
        // decimal side: no number is rounded to an integer, both are stored as the
        // same double
        " 1000.3 x + y = 1000.30000000000001\n z - 1e11 y = 0\n z - 4e-4 w >= 0\n",
        // lost fraction above the tolerance: the double nearest to the side is
        // 1.6e-5 below it
        " 4e11 x + y = 400000000000.000016\n z - 1e4 y = 0\n z - 0.12 w >= 0\n",
        // upper bound
        " 1e9 x + y = 1000000000.99999995\n z + 1e4 y = 10000\n z - 4e-4 w >= 0\n",
    ] {
        check_lp_file_with_optimum_1(
            "doubleton-equation-rounded-integer",
            &format!("min\n x\nst\n{rows}bounds\n y <= 1\n w = 1\nbinary\n x\nend\n"),
        );
    }
}

#[test]
fn singleton_row_at_other_bound() {
    // min x,  S x + y = S + d,  v = F1 y,  z = F2 v,  z >= need  with x binary and
    // 0 <= y <= 1. So x = 1 and y = d, but S + d is stored as S, and presolve
    // fixes y at its lower bound 0. Then v = 0 is a row with one column. It moves
    // the upper bound of v to the lower one, with an error that z needs
    for rows in [
        // integer side
        " 1000 x + y = 1000.00000000000005\n v - 1e3 y = 0\n z - 1e7 v = 0\n",
        // decimal side
        " 1000.3 x + y = 1000.30000000000001\n v - 1e4 y = 0\n z - 1e7 v = 0\n",
    ] {
        check_lp_file_with_optimum_1(
            "singleton-row-at-other-bound",
            &format!("min\n x\nst\n{rows} z - 4e-4 w >= 0\nbounds\n y <= 1\n w = 1\nbinary\n x\nend\n"),
        );
    }
}

#[test]
fn restart_reduces_to_violating_solution() {
    // The optimum is 3.7499964. Presolve removes a row that the solution of the
    // reduced model misses by 5e-7, stored at a quarter of its size, so the model
    // misses it by 2e-6. That happens after a restart, where HiGHS used to ignore
    // that the solution violates the model. It then ended as optimal at an
    // incumbent of 4.149996, with a bound of 1.749996
    let mut lp = HighsLp::default();
    lp.num_col_ = 9;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![2., 7., 4., 1., 2., 7., 9., 7., 3.];
    lp.col_lower_ = vec![0.; 9];
    lp.col_upper_ = vec![3., 1., 1., 1., 1., 1., 1., 1., 1.];
    lp.integrality_ = vec![HighsVarType::kInteger; 8];
    lp.integrality_.push(HighsVarType::kContinuous);
    lp.row_lower_ = vec![7.24999375, 16.7500080001];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 7, 15];
    lp.a_matrix_.index_ = vec![0, 2, 3, 5, 6, 7, 8, 0, 2, 3, 4, 5, 6, 7, 8];
    lp.a_matrix_.value_ = vec![
        -6., 7., 6., -6., 5., -9., 4.999999, //
        -17.999995, 20.9999999999, 18.0000000002, 2.9999999993, -8., 15., 9., -5.,
    ];
    // The second solve can find 1.75 within the tolerances, with an integer
    // column that is off by 7e-7
    {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        assert!(h.set_option_value("mip_rel_gap", 0) == HighsStatus::kOk);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(h.get_info().mip_solved_again, 1);
        let tolerance = 1e-6;
        let x = &h.get_solution().col_value;
        let mut objective = 0.;
        for col in 0..lp.num_col_ as usize {
            objective += lp.col_cost_[col] * x[col];
            assert!(x[col] >= lp.col_lower_[col] - tolerance);
            assert!(x[col] <= lp.col_upper_[col] + tolerance);
            if lp.integrality_[col] == HighsVarType::kInteger {
                assert!((x[col] - x[col].round()).abs() <= tolerance);
            }
        }
        for row in 0..lp.num_row_ as usize {
            let mut activity = 0.;
            for el in lp.a_matrix_.start_[row] as usize..lp.a_matrix_.start_[row + 1] as usize {
                activity += lp.a_matrix_.value_[el] * x[lp.a_matrix_.index_[el] as usize];
            }
            assert!(activity >= lp.row_lower_[row] - tolerance);
            assert!(activity <= lp.row_upper_[row] + tolerance);
        }
        // No point within the tolerances is below 1.74993
        assert!(objective > 1.7499);
        assert!(objective < 3.7499974);
        assert!((h.get_info().objective_function_value - objective).abs() < 1e-6);
        Highs::reset_thread_scheduler(true);
    }
    check_optimum(&lp, kHighsOffString, 3.7499964, false, 1e-6, false);

    // The bounds are then those from before the restart. The dual bound used to
    // be the zero that presolve sets when it reduces the model to empty
    lp.offset_ = -10.;
    let mut h = Highs::new();
    // The callback needs output_flag
    h.set_option_value("log_to_console", DEV_RUN);
    let largest_dual_bound = Arc::new(Mutex::new(-kHighsInf));
    let largest = largest_dual_bound.clone();
    let status = h.set_callback(move |_, _, data_out, _| {
        let mut largest = largest.lock().unwrap();
        *largest = data_out.mip_dual_bound.max(*largest);
    });
    assert!(status == HighsStatus::kOk);
    assert!(h.start_callback(kCallbackMipLogging) == HighsStatus::kOk);
    assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert_eq!(h.get_info().mip_solved_again, 1);
    assert!(*largest_dual_bound.lock().unwrap() < -6.2500036 + 1e-6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_saved_solution_not_feasible() {
    // While HiGHS has no feasible solution, it saves one that violates the
    // tolerances. A restart whose presolve finds the MIP infeasible,
    // objective_target and an unbounded root LP took it for a feasible solution
    //
    // The MIP is infeasible: no values of the integer columns x0, ..., x4 and x7
    // leave room for the 8e-6 in rows 0 and 2. The user solution is feasible
    // within the tolerances, but x0 + x7 is 3 + 9e-7. Presolve removes x0, and
    // with x0 = 3 - x7 = 0 the solution violates row 0 by 7.2e-6
    //
    // The user solution is offered once. HiGHS solves the MIP again without
    // presolve as it dropped a solution, and then the user solution is feasible.
    // If it were offered again, kOptimal and kObjectiveTarget would be right
    let integer = HighsVarType::kInteger;
    let continuous = HighsVarType::kContinuous;
    let mut lp = HighsLp::default();
    lp.num_col_ = 8;
    lp.num_row_ = 5;
    lp.col_cost_ = vec![8., 5., 3., 7., 2., 2., 2., 0.];
    lp.col_lower_ = vec![0.; 8];
    lp.col_upper_ = vec![3., 2., 3., 2., 2., 9., 9., 3.];
    lp.integrality_ = vec![integer, integer, integer, integer, integer, continuous, continuous, integer];
    lp.row_lower_ = vec![5.000008, -INF, 31.000008, -INF, 3.];
    lp.row_upper_ = vec![INF, 6., INF, 3., 3.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 4, 10, 16, 21, 23];
    lp.a_matrix_.index_ = vec![
        0, 1, 4, 5, //
        1, 2, 3, 4, 5, 7, //
        0, 1, 2, 3, 4, 6, //
        1, 3, 4, 6, 7, //
        0, 7,
    ];
    lp.a_matrix_.value_ = vec![
        7., 3., 3., 1., //
        2., 3., 2., 3., 1., -3., //
        2., 1., 3., 9., 2., 1., //
        2., 1., 1., 1., -2., //
        1., 1.,
    ];
    let mut user_solution = vec![9e-7, 9e-7, 2. - 9e-7, 2. + 9e-7, 9e-7, 5. - 4.6e-6, 7. - 2.7e-6, 3.];

    let check = |lp: &HighsLp, user_solution: &[f64], objective_target: f64, model_status: HighsModelStatus| {
        for seed in 0..4 {
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("random_seed", seed);
            h.set_option_value("objective_target", objective_target);
            assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
            let offer = Arc::new(Mutex::new(user_solution.to_vec()));
            let offered = offer.clone();
            h.set_callback(move |_, _, _, data_in| {
                let mut offer = offered.lock().unwrap();
                if offer.is_empty() {
                    return;
                }
                data_in.user_has_solution = true;
                data_in.user_solution = std::mem::take(&mut *offer);
            });
            h.start_callback(kCallbackMipUserSolution);
            h.run();
            assert!(offer.lock().unwrap().is_empty());
            assert_eq!(*h.get_model_status(), model_status);
            if model_status == HighsModelStatus::kUnboundedOrInfeasible {
                // The MIP isn't solved again, so the user solution is still saved, and
                // it violates the tolerances
                assert!(h.get_solution().value_valid);
                assert_eq!(h.get_info().primal_solution_status, kSolutionStatusInfeasible);
            }
        }
    };
    check(&lp, &user_solution, -INF, HighsModelStatus::kInfeasible);
    // The objective of the user solution is 44
    check(&lp, &user_solution, 45., HighsModelStatus::kInfeasible);

    // Add columns z0, z1 and z2 that can grow together, which presolve misses. An
    // LP that is unbounded doesn't show that the MIP is feasible
    lp.num_col_ += 3;
    lp.num_row_ += 3;
    let num_col = lp.num_col_ as usize;
    lp.col_cost_.extend([-1., 0., 0.]);
    lp.col_lower_.resize(num_col, 0.);
    lp.col_upper_.resize(num_col, INF);
    lp.integrality_.resize(num_col, continuous);
    lp.row_lower_.extend([-2., -3., -4.]);
    lp.row_upper_.extend([3., 2., 1.]);
    lp.a_matrix_.start_.extend([26, 29, 32]);
    lp.a_matrix_.index_.extend([8, 9, 10, 8, 9, 10, 8, 9, 10]);
    lp.a_matrix_.value_.extend([1., 1., -2., 2., -1., -1., -1., 2., -1.]);
    user_solution.resize(num_col, 0.);
    check(&lp, &user_solution, -INF, HighsModelStatus::kUnboundedOrInfeasible);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn solve_again_denies_solution() {
    // u + 1e-10 z = 1,  v = 10 u >= 10,  z - w = 9000
    // Without the small value u = 1 is a solution, and it misses the first row by
    // 9e-7. With the value, v is 9e-6 below its bound, so presolve of the second
    // solve finds the MIP infeasible. One of the two has to be wrong, and only a
    // solve without presolve can tell. The solution stands in either case
    let mut lp = HighsLp::default();
    lp.num_col_ = 6;
    lp.num_row_ = 4;
    lp.col_cost_ = vec![0., 1., 1., -1., 0., 0.];
    lp.col_lower_ = vec![0., 10., 0., 0., 0., 0.];
    lp.col_upper_ = vec![kHighsInf, kHighsInf, 5., 5., kHighsInf, 100.];
    lp.integrality_ = vec![HighsVarType::kContinuous; 6];
    lp.integrality_[2] = HighsVarType::kInteger;
    lp.integrality_[3] = HighsVarType::kInteger;
    lp.row_lower_ = vec![1., 0., 9000., -kHighsInf];
    lp.row_upper_ = vec![1., 0., 9000., 3.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8];
    lp.a_matrix_.index_ = vec![0, 4, 0, 1, 4, 5, 2, 3];
    lp.a_matrix_.value_ = vec![1., 1e-10, -10., 1., 1., -1., 1., 1.];
    let num_denied = Arc::new(AtomicI32::new(0));
    for presolve in [kHighsOnString, kHighsOffString] {
        num_denied.store(0, Relaxed);
        let mut h = Highs::new();
        // The logging callback is only called when output_flag is true
        h.set_option_value("log_to_console", DEV_RUN);
        h.set_option_value("presolve", presolve);
        let denied = num_denied.clone();
        h.set_callback(move |_, message, _, _| {
            if message.contains("after it denied the solution") {
                denied.fetch_add(1, Relaxed);
            }
        });
        h.start_callback(kCallbackLogging);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        assert_eq!(num_denied.load(Relaxed), if presolve == kHighsOnString { 1 } else { 0 });
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!((h.get_info().objective_function_value - 7.).abs() < 1e-4);
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn mip_path_separator_time_limit() {
    // Lot sizing with a stock after each period, and an equation of all stocks
    // and many other columns. A path of rows from almost any period reaches it,
    // and to go over its entries for each path takes much longer than the limit
    let num_period: HighsInt = 2000;
    let num_other: HighsInt = 100000;
    let long_row = 2 * num_period;
    let mut lp = HighsLp::default();
    lp.num_col_ = 3 * num_period + num_other + 2;
    lp.num_row_ = 2 * num_period + 1;
    let num_col = lp.num_col_ as usize;
    lp.col_lower_ = vec![0.; num_col];
    lp.col_upper_ = vec![kHighsInf; num_col];
    lp.integrality_ = vec![HighsVarType::kContinuous; num_col];
    let add = |lp: &mut HighsLp, cost: f64, index: &[HighsInt], value: &[f64]| {
        lp.col_cost_.push(cost);
        lp.a_matrix_.index_.extend_from_slice(index);
        lp.a_matrix_.value_.extend_from_slice(value);
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    };
    // Production, which is cheap in every tenth period, and the setups for it
    for i in 0..num_period {
        add(&mut lp, if i % 10 == 0 { 1. } else { 5. }, &[i, num_period + i], &[1., 1.]);
    }
    for i in 0..num_period {
        let col = lp.col_cost_.len();
        lp.integrality_[col] = HighsVarType::kInteger;
        lp.col_upper_[col] = 1.;
        add(&mut lp, (50 + 7 * i % 31) as f64, &[num_period + i], &[-100.]);
        lp.row_lower_.push((5 + 13 * i % 7) as f64);
    }
    for i in 0..num_period - 1 {
        add(&mut lp, 0.01, &[i, i + 1, long_row], &[-1., 1., 1.]);
    }
    add(&mut lp, 0.01, &[num_period - 1, long_row], &[-1., 1.]);
    for _ in 0..num_other {
        let col = lp.col_cost_.len();
        lp.col_upper_[col] = 1.;
        add(&mut lp, 1., &[long_row], &[1.]);
    }
    // The sum of the others. With two such columns the row propagates nothing
    add(&mut lp, 0., &[long_row], &[-1.]);
    add(&mut lp, 0., &[long_row], &[-1.]);
    lp.row_upper_ = lp.row_lower_.clone();
    lp.row_lower_.resize(long_row as usize, -kHighsInf);
    lp.row_lower_.push(0.);
    lp.row_upper_.resize(lp.num_row_ as usize, 0.);

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", DEV_RUN);
    highs.set_option_value("presolve", kHighsOffString);
    highs.set_option_value("time_limit", 2.);
    assert!(highs.pass_model(lp) == HighsStatus::kOk);
    assert!(highs.run() == HighsStatus::kWarning);
    assert_eq!(*highs.get_model_status(), HighsModelStatus::kTimeLimit);
    assert!(highs.get_run_time() < 7.);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn ray_denies_optimal_solution() {
    // The first solve leaves out the small value, and ends with the optimum. The
    // second keeps it, and errors of presolve then leave the reduced model a ray
    // that the model does not have. HiGHS returned the status of the second solve
    //
    // The last two rows give 3 x1 + 7 x2 = 0 and x5 = x3 + x4, and the first
    // gives x4 = small_value * x1. So the objective is x0 + x3 if x4 costs -1
    let mut small = HighsLp::default();
    small.num_col_ = 6;
    small.num_row_ = 3;
    small.sense_ = ObjSense::kMaximize;
    small.col_cost_ = vec![1., 3., 7., 0., -1., 1.];
    small.col_lower_ = vec![-kHighsInf; 6];
    small.col_lower_[0] = 0.;
    small.col_upper_ = vec![3., kHighsInf, 0., 5000., kHighsInf, kHighsInf];
    small.integrality_ = vec![HighsVarType::kContinuous; 6];
    small.integrality_[0] = HighsVarType::kInteger;
    small.row_lower_ = vec![0.; 3];
    small.row_upper_ = vec![0.; 3];
    small.a_matrix_.format_ = MatrixFormat::kRowwise;
    small.a_matrix_.start_ = vec![0, 2, 5, 7];
    small.a_matrix_.index_ = vec![1, 4, 3, 4, 5, 1, 2];
    small.a_matrix_.value_ = vec![1e-16, -1., 1., 1., -1., -3., -7.];

    let solve = |lp: &HighsLp, presolve: &str, seed: HighsInt, status: HighsModelStatus, objective: f64, time_limit: f64| {
        let num_ray_in_doubt = Arc::new(AtomicI32::new(0));
        let in_doubt = num_ray_in_doubt.clone();
        let mut sleep = if time_limit < kHighsInf { time_limit } else { 0. };
        let mut h = Highs::new();
        // The logging callback is only called when output_flag is true
        h.set_option_value("log_to_console", DEV_RUN);
        h.set_option_value("presolve", presolve);
        h.set_option_value("random_seed", seed);
        h.set_option_value("time_limit", time_limit);
        h.set_callback(move |_, message, _, _| {
            if message.contains("after an optimal solve without small matrix values") {
                in_doubt.fetch_add(1, Relaxed);
            } else if in_doubt.load(Relaxed) != 0 {
                // The last solve is running, and so is the clock of the MIP solver
                std::thread::sleep(std::time::Duration::from_secs_f64(std::mem::take(&mut sleep)));
            }
        });
        h.start_callback(kCallbackLogging);
        assert!(h.pass_model(lp.clone()) == HighsStatus::kOk);
        h.run();
        assert_eq!(*h.get_model_status(), status, "presolve {presolve} seed {seed}");
        // Without presolve the second solve has checked the ray already
        assert_eq!(num_ray_in_doubt.load(Relaxed), if presolve == kHighsOnString { 1 } else { 0 });
        assert_eq!(h.get_info().primal_solution_status, kSolutionStatusFeasible);
        if status != HighsModelStatus::kUnbounded {
            assert!((h.get_info().objective_function_value - objective).abs() < 1e-6);
        }
        Highs::reset_thread_scheduler(true);
    };

    // Presolve of the second solve claimed the ray
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..10 {
            solve(&small, presolve, seed, HighsModelStatus::kOptimal, 5003., kHighsInf);
        }
    }

    // The time limit holds for all solves together. If it ends the last one, then
    // the ray is not claimed, and the solution of the first solve is returned
    solve(&small, kHighsOnString, 0, HighsModelStatus::kTimeLimit, 5003., 2.);

    // The value can also give the model a ray that the first solve does not see:
    // the objective is x0 + x3 + 1e-10 x1 here. Then the last solve confirms it
    let mut unbounded = small.clone();
    unbounded.a_matrix_.value_[0] = 1e-10;
    unbounded.col_cost_[4] = 0.;
    for presolve in [kHighsOnString, kHighsOffString] {
        solve(&unbounded, presolve, 0, HighsModelStatus::kUnbounded, 0., kHighsInf);
    }

    // The search of the second solve claimed the ray, on a reduced model without
    // integer columns
    let mut search = HighsLp::default();
    search.num_col_ = 9;
    search.num_row_ = 7;
    search.col_cost_ = vec![0., 0., 2., -3., 0., -2., -2., -2., 3.];
    search.col_lower_ = vec![-5000., 0., -5000., -kHighsInf, -kHighsInf, -5000., 0., -kHighsInf, 0.];
    search.col_upper_ = vec![kHighsInf; 9];
    search.col_upper_[6] = 1.;
    search.integrality_ = vec![HighsVarType::kContinuous; 9];
    search.integrality_[6] = HighsVarType::kInteger;
    search.row_lower_ =
        vec![1.13, 176.55, -7.959999999999766, -33.56, -3.6999999999999984, 56.53000000000005, -12.44];
    search.row_upper_ = search.row_lower_.clone();
    search.a_matrix_.format_ = MatrixFormat::kRowwise;
    search.a_matrix_.start_ = vec![0, 2, 6, 9, 12, 15, 19, 21];
    search.a_matrix_.index_ = vec![3, 8, 3, 4, 7, 8, 1, 2, 4, 2, 3, 7, 0, 4, 5, 0, 1, 4, 7, 5, 8];
    search.a_matrix_.value_ = vec![
        1., -1., 6., 3., 4., -3., 1., -1., 3.9e-14, 1., -1., -1., -1., 2.8e-16, 1., 1., -1., 8.3e-15, 1., -1., 1.,
    ];
    for presolve in [kHighsOnString, kHighsOffString] {
        for seed in 0..10 {
            solve(&search, presolve, seed, HighsModelStatus::kOptimal, -95.13, kHighsInf);
        }
    }
}

/// `std::mt19937`
struct Mt19937 {
    x: [u32; 624],
    p: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut x = [seed; 624];
        for i in 1..624 {
            x[i] = 1812433253u32.wrapping_mul(x[i - 1] ^ (x[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { x, p: 624 }
    }
    fn next(&mut self) -> u32 {
        if self.p == 624 {
            for k in 0..624 {
                let y = (self.x[k] & 0x80000000) | (self.x[(k + 1) % 624] & 0x7fffffff);
                let a = if y & 1 != 0 { 0x9908b0df } else { 0 };
                self.x[k] = self.x[(k + 397) % 624] ^ (y >> 1) ^ a;
            }
            self.p = 0;
        }
        let mut z = self.x[self.p];
        self.p += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c5680;
        z ^= (z << 15) & 0xefc60000;
        z ^ (z >> 18)
    }
}

#[test]
fn mt19937_as_in_the_standard() {
    // [rand.predef]: the 10000th value of a default-constructed engine
    let mut random = Mt19937::new(5489);
    for _ in 1..10000 {
        random.next();
    }
    assert_eq!(random.next(), 4123659995);
}

/// A model whose rows and columns are added in blocks without a common column
struct ModelOfParts {
    lp: HighsLp,
    rng: Mt19937,
}

impl ModelOfParts {
    fn new() -> Self {
        let mut lp = HighsLp::default();
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = vec![0];
        ModelOfParts { lp, rng: Mt19937::new(1) }
    }
    fn draw(&mut self, from: i32, to: i32) -> i32 {
        from + (self.rng.next() % (to - from) as u32) as i32
    }
    fn add_row(&mut self, lower: f64, upper: f64) {
        self.lp.row_lower_.push(lower);
        self.lp.row_upper_.push(upper);
        self.lp.num_row_ = self.lp.row_lower_.len() as HighsInt;
        self.lp.a_matrix_.num_row_ = self.lp.num_row_;
    }
    /// Adds an integer column with these values in the last rows
    fn add_col(&mut self, cost: f64, upper: f64, values: &[f64]) {
        let lp = &mut self.lp;
        lp.col_cost_.push(cost);
        lp.col_lower_.push(0.);
        lp.col_upper_.push(upper);
        lp.integrality_.push(HighsVarType::kInteger);
        for (k, &value) in values.iter().enumerate() {
            lp.a_matrix_.index_.push(lp.num_row_ - (values.len() - k) as HighsInt);
            lp.a_matrix_.value_.push(value);
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        lp.num_col_ = lp.col_cost_.len() as HighsInt;
        lp.a_matrix_.num_col_ = lp.num_col_;
    }
    /// Adds a cover: binary columns with these costs, and weights that have to sum
    /// to the side at least. Returns the least cost, from a table over all sums
    fn add_cover_of(&mut self, weight: &[i32], cost: &[f64], side: i32) -> f64 {
        self.add_row(side as f64, kHighsInf);
        let side = side as usize;
        let mut least = vec![kHighsInf; side + 1];
        least[0] = 0.;
        for (&weight, &cost) in weight.iter().zip(cost) {
            self.add_col(cost, 1., &[weight as f64]);
            for sum in (0..=side).rev() {
                let to = side.min(sum + weight as usize);
                least[to] = least[to].min(least[sum] + cost);
            }
        }
        least[side]
    }
    fn add_cover(&mut self, num_cols: i32) -> f64 {
        let mut weight = Vec::new();
        let mut cost = Vec::new();
        for _ in 0..num_cols {
            weight.push(self.draw(100, 1000));
            cost.push((20 * weight.last().unwrap() + self.draw(0, 2000)) as f64);
        }
        self.add_cover_of(&weight, &cost, weight.iter().sum::<i32>() / 2)
    }
    /// The status and objective. Requires that each part is solved alone or none
    fn solve(&self, solve_parts: bool, rel_gap: f64) -> (HighsModelStatus, f64) {
        let mut h = Highs::new();
        let log = Arc::new(Mutex::new(String::new()));
        h.set_option_value("log_to_console", DEV_RUN);
        let sink = log.clone();
        h.set_callback(move |_, message, _, _| sink.lock().unwrap().push_str(message));
        h.start_callback(kCallbackLogging);
        h.set_option_value("mip_solve_parts", solve_parts);
        h.set_option_value("mip_rel_gap", rel_gap);
        assert!(h.pass_model(self.lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == HighsStatus::kOk);
        let log = log.lock().unwrap();
        assert_eq!(log.contains("independent parts"), solve_parts);
        assert!(!log.contains("Solving the MIP again"));
        (*h.get_model_status(), h.get_info().objective_function_value)
    }
}

#[test]
fn mip_independent_parts() {
    // Covers and a pack at a profit of about the same size, so the objective of
    // the model is small beside those of its parts
    let mut model = ModelOfParts::new();
    let mut expected = 0.;
    for num_cols in [70, 80] {
        expected += model.add_cover(num_cols);
    }
    // The pack is the cover of what it leaves out
    let pack_from = model.lp.num_col_ as usize;
    let mut sum = 0.;
    let mut sum_cost = 0.;
    let left_out = model.add_cover(120);
    for col in pack_from..model.lp.num_col_ as usize {
        let cost = &mut model.lp.col_cost_[col];
        sum += model.lp.a_matrix_.value_[col];
        sum_cost += *cost;
        *cost = -*cost;
    }
    expected += left_out - sum_cost;
    let last = model.lp.row_lower_.len() - 1;
    model.lp.row_upper_[last] = sum - model.lp.row_lower_[last];
    model.lp.row_lower_[last] = -kHighsInf;

    let test = |model: &ModelOfParts, status: HighsModelStatus| {
        for solve_parts in [true, false] {
            for rel_gap in [0., 1e-4] {
                let result = model.solve(solve_parts, rel_gap);
                assert_eq!(result.0, status);
                if status == HighsModelStatus::kOptimal {
                    assert!((result.1 - expected).abs() <= f64::max(1e-6, rel_gap * expected.abs()));
                }
            }
        }
    };
    test(&model, HighsModelStatus::kOptimal);

    // A callback sees the counts of the model as a whole. Once each part has had
    // a turn it shows a solution and a bound of the model, and an interrupt
    // leaves both. The interrupt can't wait for a number of nodes, since how many
    // a solve takes depends on the number of threads
    for interrupt in [false, true] {
        let mut h = Highs::new();
        h.set_option_value("output_flag", DEV_RUN);
        let num_nodes = Arc::new(std::sync::atomic::AtomicI64::new(0));
        let seen = num_nodes.clone();
        h.set_callback(move |_, _, output, input| {
            assert!(output.mip_node_count >= seen.load(Relaxed));
            seen.store(output.mip_node_count, Relaxed);
            input.user_interrupt =
                interrupt && output.mip_primal_bound < kHighsInf && output.mip_dual_bound > -kHighsInf;
        });
        h.start_callback(kCallbackMipInterrupt);
        h.set_option_value("mip_rel_gap", 0);
        assert!(h.pass_model(model.lp.clone()) == HighsStatus::kOk);
        assert!(h.run() == if interrupt { HighsStatus::kWarning } else { HighsStatus::kOk });
        let status = if interrupt { HighsModelStatus::kInterrupt } else { HighsModelStatus::kOptimal };
        assert_eq!(*h.get_model_status(), status);
        let info = h.get_info();
        assert!(info.mip_node_count >= num_nodes.load(Relaxed));
        assert_eq!(info.primal_solution_status, kSolutionStatusFeasible);
        assert!(info.objective_function_value >= expected - 1e-6);
        assert!(info.mip_dual_bound <= expected + 1e-6);
        assert!(info.mip_dual_bound > -kHighsInf);
    }

    // One part without a solution leaves none for the model: the last one has no
    // point at a sum near the middle
    let weight: Vec<i32> = (0..12).map(|_| model.draw(100, 1000)).collect();
    let mut sum_exists = vec![false; 12000];
    for point in 0..1 << 12 {
        let point_sum: i32 = (0..12).filter(|j| point >> j & 1 != 0).map(|j| weight[j]).sum();
        sum_exists[point_sum as usize] = true;
    }
    let mut missing_sum = 3000;
    while sum_exists[missing_sum] {
        missing_sum += 1;
    }
    model.add_row(missing_sum as f64, missing_sum as f64);
    for value in weight {
        model.add_col((value % 7) as f64, 1., &[value as f64]);
    }
    test(&model, HighsModelStatus::kInfeasible);
}

#[test]
fn mip_independent_parts_tolerances() {
    let objective = |model: &ModelOfParts| {
        let result = model.solve(true, 0.);
        assert_eq!(result.0, HighsModelStatus::kOptimal);
        result.1
    };

    // 1820000.000001 x = 2 y + 0.000001 z only has the point 1, 910000, 1 beside
    // zero. Presolve leaves a rounding error in the small coefficient of the
    // reduced model, and the solver of a part has to know that
    let mut fragile = ModelOfParts::new();
    let mut expected = 0.;
    for _ in 0..2 {
        fragile.add_row(0., 0.);
        fragile.add_col(-3., 1., &[1820000.000001]);
        fragile.add_col(-1., 910000., &[-2.]);
        fragile.add_col(-2., 1., &[-0.000001]);
        expected += -910005. + fragile.add_cover(100);
    }
    assert!((objective(&fragile) - expected).abs() < 1e-6);

    // Covers whose points of least weight cost the same but for a few 1e-7. The
    // search may miss the best one by 1e-6 in the model, not in each part
    let mut alike = ModelOfParts::new();
    expected = 0.;
    for _ in 0..30 {
        let mut weight = Vec::new();
        let mut cost = Vec::new();
        for _ in 0..10 {
            weight.push(alike.draw(3, 9));
            cost.push(*weight.last().unwrap() as f64 + 1e-7 * alike.draw(0, 10) as f64);
        }
        expected += alike.add_cover_of(&weight, &cost, 27);
    }
    for _ in 0..4 {
        expected += alike.add_cover(400);
    }
    assert!((objective(&alike) - expected).abs() <= 1.1e-6);
}

#[test]
fn mip_independent_parts_again() {
    // The first solve leaves out the small matrix value of the column without a
    // bound, and takes few nodes since it solves each part alone. The second solve
    // gets a number of nodes that depends on that, so it has to do the same
    let mut model = ModelOfParts::new();
    let mut expected = 0.;
    for num_cols in [70, 80, 90] {
        expected += model.add_cover(num_cols);
    }
    model.add_col(1., kHighsInf, &[1e-10]);
    let mut h = Highs::new();
    let log = Arc::new(Mutex::new(String::new()));
    h.set_option_value("log_to_console", DEV_RUN);
    let sink = log.clone();
    h.set_callback(move |_, message, _, _| sink.lock().unwrap().push_str(message));
    h.start_callback(kCallbackLogging);
    h.set_option_value("mip_rel_gap", 0);
    assert!(h.pass_model(model.lp.clone()) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((h.get_info().objective_function_value - expected).abs() < 1e-6);
    let log = log.lock().unwrap();
    assert_eq!(log.matches("independent parts").count(), 2);
    assert!(!log.contains("without presolve"));
}

#[test]
fn mip_limit_in_solve_without_small_terms() {
    // A cover, and a binary column w of cost 1e6 with w + 1e-10 z >= 1. The
    // integer column z has no upper bound, so z = 1e10 allows w = 0. The first
    // solve leaves 1e-10 out. If a limit ends it, then its bound has the cost of
    // w, but it is no bound of the model
    for maximize in [false, true] {
        for solve_parts in [false, true] {
            let mut model = ModelOfParts::new();
            let expected = model.add_cover(90);
            model.add_row(1., kHighsInf);
            model.add_col(1e6, 1., &[1.]);
            model.add_col(0., kHighsInf, &[1e-10]);
            let sense = if maximize { -1. } else { 1. };
            if maximize {
                model.lp.sense_ = ObjSense::kMaximize;
                for cost in &mut model.lp.col_cost_ {
                    *cost = -*cost;
                }
            }
            let mut h = Highs::new();
            h.set_option_value("output_flag", DEV_RUN);
            h.set_option_value("mip_solve_parts", solve_parts);
            h.set_option_value("mip_rel_gap", 0);
            assert!(h.pass_model(model.lp.clone()) == HighsStatus::kOk);
            h.set_option_value("mip_max_nodes", 1);
            assert!(h.run() == HighsStatus::kWarning);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kSolutionLimit);
            assert!(sense * h.get_info().mip_dual_bound <= expected + 1e-6);
            assert_eq!(h.get_info().mip_gap, kHighsInf);
            assert!(h.clear_solver() == HighsStatus::kOk);
            h.set_option_value("mip_max_nodes", kHighsIInf);
            assert!(h.run() == HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            assert!((sense * h.get_info().objective_function_value - expected).abs() < 1e-6);
            assert!((sense * h.get_info().mip_dual_bound - expected).abs() < 1e-6);
            Highs::reset_thread_scheduler(true);
        }
    }
}

/// `mip-lanes`: a knapsack model whose tree has rounds with threads to spare
fn knapsack_for_lanes() -> Highs {
    let (num_col, num_row) = (35, 5);
    let mut random = Mt19937::new(1);
    let index: Vec<HighsInt> = (0..num_col).collect();
    let mut cost = vec![0.0; num_col as usize];
    let mut h = Highs::new();
    h.set_option_value("output_flag", DEV_RUN);
    h.set_option_value("threads", 4);
    h.set_option_value("parallel", kHighsOnString);
    h.set_option_value("mip_rel_gap", 0.0);
    h.set_option_value("mip_abs_gap", 0.0);
    for i in 0..num_col {
        h.add_var(0.0, 1.0);
        h.change_col_integrality(i, HighsVarType::kInteger);
    }
    for _ in 0..num_row {
        let weight: Vec<f64> = index.iter().map(|_| (1 + random.next() % 1000) as f64).collect();
        for (cost, weight) in cost.iter_mut().zip(&weight) {
            *cost -= weight / num_row as f64;
        }
        let sum: f64 = weight.iter().sum();
        h.add_row(-kHighsInf, (sum / 2.0).floor(), num_col, &index, &weight);
    }
    for i in 0..num_col {
        h.change_col_cost(i, (cost[i as usize] - (random.next() % 500) as f64).floor());
    }
    h
}

/// `mip-lanes`, "runs repeat, and lanes don't change the optimum"
#[test]
fn mip_lanes_repeat_and_keep_the_optimum() {
    let mut h = knapsack_for_lanes();
    let mut objective = [0.0; 2];
    for lanes in [false, true] {
        h.set_option_value("mip_heuristic_run_lanes", lanes);
        let mut run = || {
            h.clear_solver();
            assert_eq!(h.run(), HighsStatus::kOk);
            assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
            let info = h.get_info();
            (info.mip_node_count, info.simplex_iteration_count, info.objective_function_value)
        };
        let first = run();
        assert_eq!(first, run());
        objective[lanes as usize] = first.2;
    }
    assert!((objective[0] - objective[1]).abs() < 1e-6);
    Highs::reset_thread_scheduler(true);
}

/// `mip-lanes`, "a callback that throws ends the solve with an error": lanes use
/// what the round owns, so it can't unwind before they end
#[test]
fn mip_lanes_end_when_a_callback_panics() {
    let mut h = knapsack_for_lanes();
    let (num_call, throw_at) = (Arc::new(AtomicI32::new(0)), Arc::new(AtomicI32::new(0)));
    let (calls, limit) = (num_call.clone(), throw_at.clone());
    h.set_callback(move |_, _, _, _| {
        if calls.fetch_add(1, Relaxed) + 1 == limit.load(Relaxed) {
            panic!("test");
        }
    });
    h.start_callback(kCallbackMipInterrupt);
    assert_eq!(h.run(), HighsStatus::kOk);
    let num_all = num_call.load(Relaxed);
    assert!(num_all > 20);
    for part in 1..10 {
        num_call.store(0, Relaxed);
        throw_at.store(part * num_all / 10, Relaxed);
        h.clear_solver();
        assert_eq!(h.run(), HighsStatus::kError);
        assert!(num_call.load(Relaxed) >= throw_at.load(Relaxed));
    }
    h.stop_callback(kCallbackMipInterrupt);
    Highs::reset_thread_scheduler(true);
}

/// `mip-early-search`: what its sections share
struct EarlySearch {
    h: Highs,
    num_col: HighsInt,
    waited: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    reported: Arc<Mutex<Vec<f64>>>,
}

const EARLY_SEARCH_MACHINES: HighsInt = 8;

fn early_search() -> EarlySearch {
    // Generalised assignment: every job goes to one machine with enough room
    let (num_job, num_machine) = (400, EARLY_SEARCH_MACHINES);
    let num_col = num_job * num_machine;
    let mut random = HighsRandom::new(1);
    Highs::reset_thread_scheduler(true);
    let mut h = Highs::new();
    h.set_option_value("log_to_console", DEV_RUN);
    h.set_option_value("threads", 4);
    h.set_option_value("parallel", kHighsOnString);
    let mut size = Vec::new();
    let mut sum = 0.;
    for i in 0..num_col {
        h.add_var(0., 1.);
        h.change_col_integrality(i, HighsVarType::kInteger);
        let of_job = random.integer_min_sup(5, 26) as f64;
        size.push(of_job);
        h.change_col_cost(i, 30. - of_job + random.integer_min_sup(0, 10) as f64);
        sum += of_job / num_machine as f64;
    }
    for job in 0..num_job {
        let index: Vec<HighsInt> = (0..num_machine).map(|k| num_machine * job + k).collect();
        h.add_row(1., 1., num_machine, &index, &vec![1.; num_machine as usize]);
    }
    for k in 0..num_machine {
        let index: Vec<HighsInt> = (0..num_job).map(|job| num_machine * job + k).collect();
        let value: Vec<f64> = index.iter().map(|&i| size[i as usize]).collect();
        h.add_row(-kHighsInf, (sum / num_machine as f64).floor(), num_job, &index, &value);
    }
    // The search starts before the first message of presolve, and here has a second
    // alone
    let (waited, stop) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let reported = Arc::new(Mutex::new(Vec::new()));
    let (seen, end, solution) = (waited.clone(), stop.clone(), reported.clone());
    h.set_callback(move |kind, message, data_out, _| {
        if kind == kCallbackMipImprovingSolution {
            solution.lock().unwrap().clone_from(&data_out.mip_solution);
        }
        if seen.load(Relaxed) || !message.contains("Presolving model") {
            return;
        }
        seen.store(true, Relaxed);
        std::thread::sleep(std::time::Duration::from_secs(1));
        if end.load(Relaxed) {
            panic!("test exception");
        }
    });
    h.start_callback(kCallbackLogging);
    EarlySearch { h, num_col, waited, stop, reported }
}

#[test]
fn mip_early_search_limit_in_presolve_returns_the_solution() {
    let EarlySearch { mut h, num_col, waited, .. } = early_search();
    h.set_option_value("time_limit", 0.5);
    for early in [false, true] {
        waited.store(false, Relaxed);
        h.clear_solver();
        h.set_option_value("mip_heuristic_run_early_search", early);
        assert_eq!(h.run(), HighsStatus::kWarning);
        assert!(waited.load(Relaxed));
        assert_eq!(*h.get_model_status(), HighsModelStatus::kTimeLimit);
        let info = h.get_info();
        let status = if early { kSolutionStatusFeasible } else { kSolutionStatusNone };
        assert_eq!(info.primal_solution_status, status);
        if !early {
            continue;
        }
        let objective: f64 =
            (0..num_col as usize).map(|i| h.get_lp().col_cost_[i] * h.get_solution().col_value[i]).sum();
        assert!((info.objective_function_value - objective).abs() < 1e-9);
        assert_eq!(info.max_integrality_violation, 0.);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_early_search_dives_and_repair_chains_leave_the_mip_search() {
    let EarlySearch { mut h, waited, .. } = early_search();
    h.set_option_value("mip_max_nodes", 1);
    let mut without = None;
    for (early, chains) in [(false, false), (true, false), (true, true)] {
        waited.store(false, Relaxed);
        h.clear_solver();
        h.set_option_value("mip_heuristic_run_early_search", early);
        h.set_option_value("mip_heuristic_run_repair_chains", chains);
        assert_ne!(h.run(), HighsStatus::kError);
        assert!(waited.load(Relaxed));
        let info = h.get_info();
        let path = (info.simplex_iteration_count, info.mip_dual_bound);
        let Some(without) = without else {
            without = Some(path);
            continue;
        };
        assert_eq!(info.primal_solution_status, kSolutionStatusFeasible);
        assert_eq!(info.max_integrality_violation, 0.);
        assert!(info.objective_function_value >= info.mip_dual_bound - 1e-6);
        assert_eq!(path, without);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_early_search_ends_with_an_exception() {
    let EarlySearch { mut h, num_col, waited, stop, .. } = early_search();
    stop.store(true, Relaxed);
    h.set_option_value("mip_heuristic_run_early_search", true);
    assert_eq!(h.run(), HighsStatus::kError);
    assert!(waited.load(Relaxed));
    // A semi-variable without a bound switches the search off for the solve alone
    waited.store(false, Relaxed);
    h.add_var(1., kHighsInf);
    h.change_col_integrality(num_col, HighsVarType::kSemiInteger);
    assert_eq!(h.run(), HighsStatus::kError);
    assert!(waited.load(Relaxed));
    assert!(h.get_options().mip_heuristic_run_early_search);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_early_search_limit_with_bounded_semi_variable_is_no_error() {
    // The best value is the bound of 1e5 that HiGHS sets for the solve, and a
    // solution there is an error
    let EarlySearch { mut h, num_col, waited, .. } = early_search();
    h.add_var(1., kHighsInf);
    h.change_col_cost(num_col, -1.);
    h.change_col_integrality(num_col, HighsVarType::kSemiInteger);
    h.set_option_value("mip_heuristic_run_early_search", true);
    h.set_option_value("time_limit", 0.5);
    assert_eq!(h.run(), HighsStatus::kWarning);
    assert!(waited.load(Relaxed));
    assert_eq!(*h.get_model_status(), HighsModelStatus::kTimeLimit);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mip_early_search_returns_the_last_solution_reported() {
    // Without costs the MIP search ends with another one that is no better, as
    // presolve leaves out the columns fixed at zero
    let EarlySearch { mut h, num_col, waited, reported, .. } = early_search();
    for i in 0..num_col {
        h.change_col_cost(i, 0.);
    }
    for job in 0..50 {
        h.change_col_bounds(EARLY_SEARCH_MACHINES * job, 0., 0.);
    }
    h.start_callback(kCallbackMipImprovingSolution);
    h.set_option_value("mip_heuristic_run_early_search", true);
    assert_eq!(h.run(), HighsStatus::kOk);
    assert!(waited.load(Relaxed));
    let returned = &h.get_solution().col_value;
    let reported = reported.lock().unwrap();
    assert_eq!(reported.len(), returned.len());
    assert!(reported.iter().zip(returned).all(|(a, b)| (a - b).abs() < 1e-5));
    Highs::reset_thread_scheduler(true);
}
