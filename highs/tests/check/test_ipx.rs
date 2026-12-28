//! Port of `check/TestIpx.cpp`: IPX from its own interface, on afiro.

use highs::highs_api::highs::Highs;
use highs::ipm::ipx::ipx_internal::Info;
use highs::ipm::ipx::ipx_internal::Parameters;
use highs::ipm::ipx::ipx_status::*;
use highs::ipm::ipx::lp_solver::LpSolver;
use highs::lp_data::h_const::kHighsInf;
use highs::lp_data::highs_callback::HighsCallback;
use highs::parallel::highs_parallel as parallel;
use highs::util::highs_int::HighsInt;

const DEV_RUN: bool = false;

type Int = HighsInt;

const NUM_VAR: usize = 12;
const NUM_CONSTR: usize = 9;
const OFFSET: f64 = 0.0;
const OBJ: [f64; NUM_VAR] = [-0.2194, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.32, -0.5564, 0.6, -0.48];
const LB: [f64; NUM_VAR] = [0.0; NUM_VAR];
const UB: [f64; NUM_VAR] = [
    80.0, 283.303, 283.303, 312.813, 349.187, f64::INFINITY, f64::INFINITY, f64::INFINITY, 57.201, 500.0,
    500.501, 357.501,
];
// Constraint matrix in CSC format with 0-based indexing.
const AP: [Int; 13] = [0, 2, 6, 10, 14, 18, 20, 22, 24, 26, 28, 30, 32];
const AI: [Int; 32] = [0, 5, 1, 6, 7, 8, 2, 6, 7, 8, 3, 6, 7, 8, 4, 6, 7, 8, 1, 2, 2, 3, 2, 4, 0, 6, 0, 5, 2, 5, 5, 7];
const AX: [f64; 32] = [
    -1.0, 0.301, 1.0, -1.0, 0.301, 1.06, 1.0, -1.0, 0.313, 1.06, 1.0, -1.0, 0.313, 0.96, 1.0, -1.0, 0.326, 0.86,
    -1.0, 0.99078, 1.00922, -1.0, 1.01802, -1.0, 1.4, 1.0, 0.109, -1.0, -0.419111, 1.0, 1.4, -1.0,
];
const RHS: [f64; NUM_CONSTR] = [0.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 44.0, 300.0];
const CONSTR_TYPE: [u8; NUM_CONSTR] = [b'<', b'<', b'=', b'<', b'<', b'=', b'<', b'<', b'<'];

#[test]
fn test_ipx() {
    let mut lps = LpSolver::new();
    let mut parameters = Parameters::default();
    if !DEV_RUN {
        parameters.display = 0;
    }
    parameters.highs_logging = false;
    parameters.timeless_log = false;
    parameters.time_limit = kHighsInf;
    lps.set_parameters(parameters);

    // Solve the LP.
    let load_status: Int =
        lps.load_model(NUM_VAR as Int, OFFSET, &OBJ, &LB, &UB, NUM_CONSTR as Int, &AP, &AI, &AX, &RHS, &CONSTR_TYPE);
    assert!(load_status == 0);

    parallel::initialize_scheduler(0);

    // set empty callback to avoid issues
    let mut callback = HighsCallback::new(None);

    let status: Int = lps.with_callback(&mut callback, LpSolver::solve);
    let is_solved = status == IPX_STATUS_solved;
    assert!(is_solved);

    // Get solver and solution information.
    let info: Info = lps.get_info();

    // Get the interior solution (available if IPM was started).
    let (mut x, mut xl, mut xu, mut slack) = ([0.0; NUM_VAR], [0.0; NUM_VAR], [0.0; NUM_VAR], [0.0; NUM_CONSTR]);
    let (mut y, mut zl, mut zu) = ([0.0; NUM_CONSTR], [0.0; NUM_VAR], [0.0; NUM_VAR]);
    lps.get_interior_solution(&mut x, &mut xl, &mut xu, &mut slack, &mut y, &mut zl, &mut zu);

    assert!((x[11] - 339.9).abs() < 1.0);
    assert!((xl[11] - 339.94).abs() < 1.0);
    assert!((xu[11] - 17.55).abs() < 1.0);
    assert!((slack[8] - 234.76).abs() < 1.0);
    assert!(y[8].abs() < 1.0);
    assert!(zl[11].abs() < 1.0);
    assert!(zu[11].abs() < 1.0);

    // Get the basic solution (available if crossover terminated without error).
    let (mut ipx_col_value, mut ipx_row_value) = ([0.0; NUM_VAR], [0.0; NUM_CONSTR]);
    let (mut ipx_row_dual, mut ipx_col_dual) = ([0.0; NUM_CONSTR], [0.0; NUM_VAR]);
    let (mut ipx_row_status, mut ipx_col_status): ([Int; NUM_CONSTR], [Int; NUM_VAR]) = ([0; NUM_CONSTR], [0; NUM_VAR]);
    lps.get_basic_solution(
        &mut ipx_col_value, &mut ipx_row_value, &mut ipx_row_dual, &mut ipx_col_dual, &mut ipx_row_status,
        &mut ipx_col_status,
    );
    assert!((ipx_col_value[11] - 339.9).abs() < 1.0);

    let _ = info;

    // hack to reset scheduler
    Highs::reset_thread_scheduler(true);
}

#[test]
fn basiclu_sparse_update_and_transpose() {
    use highs::ipm::basiclu::basiclu::*;
    let mut lu = basiclu_object::default();
    assert_eq!(basiclu_obj_initialize(&mut lu, 3), BASICLU_OK);
    let ptr = [0, 2, 5, 7];
    let rows = [0, 1, 0, 1, 2, 1, 2];
    let values = [4., 2., 1., 5., 3., 1., 6.];
    assert_eq!(basiclu_obj_factorize(&mut lu, &ptr, &ptr[1..], &rows, &values), BASICLU_OK);

    // Replace column 1 by 7 e₁. The forward and transpose solves share
    // the same stores, and the update still needs the forward pivot.
    assert_eq!(basiclu_obj_solve_for_update(&mut lu, 1, &[1], Some(&[7.]), b'N', 1), BASICLU_OK);
    let pivot = lu.lhs[1];
    assert_eq!(basiclu_obj_solve_for_update(&mut lu, 0, &[1], None, b'T', 0), BASICLU_OK);
    assert_eq!(basiclu_obj_update(&mut lu, pivot), BASICLU_OK);
    assert_eq!(basiclu_obj_solve_sparse(&mut lu, 2, &[1, 2], &[-14., 16.], b'T'), BASICLU_OK);
    let mut x = [0.; 3];
    assert_eq!(basiclu_obj_solve_dense(&mut lu, &[4., -9., 18.], &mut x, b'N'), BASICLU_OK);
    for (i, expected) in [1., -2., 3.].into_iter().enumerate() {
        assert!((x[i] - expected).abs() < 1e-12);
        assert!((lu.lhs[i] - expected).abs() < 1e-12);
    }
}

#[test]
fn test_ipx_no_progress() {
    // HiPO handed IPX this point of an LP with the optimum 78.75. The duals are
    // so large that rounding keeps the dual residual at 0.0078, whatever step IPX
    // takes. Every few iterations the dual step has a medium length, and that
    // made IPX count its bad iterations from zero again, until the time limit
    const INF: f64 = f64::INFINITY;
    let obj: [f64; 12] = [
        18.0, -19.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let lb: [f64; 12] = [
        -INF, -3.0, 6.375, -16.0, 205.5, 0.0, 0.1796875, -415.0, -0.25, -204.0, -187.0, -20.0,
    ];
    let ub: [f64; 12] = [
        12.0, 7.0, 8.875, 32.0, 209.5, 32.0, 0.1953125, -391.0, 0.625, -176.0, -177.0, 8.0,
    ];
    let ap: [Int; 13] = [
        0, 12, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
    ];
    let ai: [Int; 36] = [
        1, 3, 6, 7, 9, 13, 15, 16, 20, 21, 22, 23, 0, 1, 6, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 23, 3,
        4, 6, 8, 10, 13, 17, 19, 22, 24,
    ];
    let ax: [f64; 36] = [
        0.09375, 1.0, 36.0, -32.0, 2.0, -40.0, 320.0, -128.0, -0.75, 0.125, -24.0, -10.0, -0.5, 0.078125,
        -20.0, 0.0625, -3.5, -40.0, -64.0, 128.0, 48.0, 12.0, -64.0, -2.0, 0.0625, 6.0, -1.0, -1.0, -1.0,
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    ];
    let rhs: [f64; 25] = [
        -1.625, 0.92578125, 0.0, 0.0, 0.0, 0.0625, 0.0, -236.0, 0.0, 14.75, 0.0, -1.0, -10.5, 0.0, -224.0,
        2872.0, -800.0, 0.0, 36.0, 0.0, -12.03125, 1.078125, 0.0, -57.75, 0.0,
    ];
    let constr_type = b">====<=====>==><====>>=>=";
    // Every digit counts: rounded to 12 digits the point is no trouble
    let x: [f64; 12] = [
        7.3749999999999947, 2.9999999999999991, 7.375, -4.2476376316544277e-20, 205.5,
        2.0651962762200396e-18, 0.1875, -415.0, -4.3079182709271832e-20, -192.0, -177.0,
        1.160881822910274e-20,
    ];
    let xl: [f64; 12] = [
        INF, 5.9999999999999991, 0.99999999999999989, 16.0, 2.0578264155224661e-16, 2.0651962762200396e-18,
        0.0078124999999999905, 6.5548794888321307e-16, 0.25, 11.999999999999996, 9.9999999999999911, 20.0,
    ];
    let xu: [f64; 12] = [
        4.6250000000000053, 4.0000000000000009, 1.5000000000000002, 32.0, 4.0, 32.0, 0.0078125000000000104,
        24.0, 0.625, 16.000000000000004, 8.7032720538225986e-15, 8.0,
    ];
    let slack: [f64; 25] = [
        -0.12499999999999997, 0.0, 0.0, 0.0, 0.0, 0.0625, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
        -32.000000000000007, 128.00000000000009, 0.0, 0.0, 0.0, 0.0, -0.50000000000000122,
        -0.03125000000000009, 0.0, -2.0000000000000018, 0.0,
    ];
    let y: [f64; 25] = [
        7.2078857385410556e-08, 2000907195.816519, 0.0, 3.0032857244321465e-09, 2.8155803665907992e-10, 0.0,
        43783368.277849682, 9941729.7162068635, 4362712288.8183279, -155954432.71265349,
        -1.5359072373388857e-16, 0.0, -172411358.80973783, 13745267.450317465, 2.8155803666173021e-10,
        -7.0389509160985629e-11, 4756068.8183573978, 2.1623657215394637e-08, 36452175.898440748,
        1.8770535778511883e-10, 1.8019714346840954e-08, 2.8831542951996157e-07, -1035226.3956660493,
        4.5049285861928071e-09, -6.7573928798181034e-10,
    ];
    let zl: [f64; 12] = [
        0.0, 1.5016428621852095e-09, 9.009857173138203e-09, 5.6311607331817308e-10, 43783368.277849682,
        4362712288.8183279, 1.1532617180788569e-06, 13745267.450317465, 3.6039428692343172e-08,
        7.508214310988119e-10, 9.0098571728154306e-10, 4.5049285865454243e-10,
    ];
    let zu: [f64; 12] = [
        1.9480772266173653e-09, 2.2524642932650955e-09, 6.0065714487061095e-09, 2.8155803665908985e-10,
        2.2524642932616015e-09, 2.8155803665908985e-10, 1.1532617182324477e-06, 3.7541071554488623e-10,
        1.4415771476948534e-08, 5.631160733137063e-10, 1035226.3956660503, 1.1262321466363594e-09,
    ];

    let mut lps = LpSolver::new();
    let mut parameters = Parameters::default();
    if !DEV_RUN {
        parameters.display = 0;
    }
    parameters.highs_logging = false;
    parameters.time_limit = kHighsInf;
    parameters.dualize = 0;
    parameters.ipm_feasibility_tol = 1e-7;
    parameters.ipm_maxiter = 1000;
    parameters.run_crossover = 0;
    parameters.start_crossover_tol = -1.0;
    lps.set_parameters(parameters);
    assert!(lps.load_model(12, 3.0, &obj, &lb, &ub, 25, &ap, &ai, &ax, &rhs, constr_type) == 0);
    assert!(lps.load_ipm_starting_point(&x, &xl, &xu, &slack, &y, &zl, &zu) == 0);

    parallel::initialize_scheduler(0);
    let mut callback = HighsCallback::new(None);
    lps.with_callback(&mut callback, LpSolver::solve);
    // Where the arithmetic differs IPX may do better than to give up
    let status = lps.get_info().status_ipm;
    assert!(status != IPX_STATUS_iter_limit);
    assert!(status != IPX_STATUS_primal_infeas);
    assert!(status != IPX_STATUS_dual_infeas);

    Highs::reset_thread_scheduler(true);
}
