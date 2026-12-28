//! Port of `check/TestHighsSparseMatrix.cpp`.
use highs::{
    highs_api::highs::Highs,
    util::{h_vector::HVector, highs_random::HighsRandom},
};

fn check(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
}

#[test]
fn sparse_matrix_products() {
    let mut h = Highs::new();
    let mut rng = HighsRandom::default();
    for file in ["avgas.mps", "adlittle.mps"] {
        h.set_option_value("output_flag", false);
        h.read_model(&crate::instance(file));
        let mut a = h.get_lp().a_matrix_.clone();
        assert!(a.is_colwise());
        let (m, n) = (a.num_row_, a.num_col_);
        if file == "avgas.mps" {
            assert!(m > n);
        } else {
            assert!(n > m);
        }
        let x: Vec<_> = (0..n).map(|_| rng.fraction()).collect();
        let y: Vec<_> = (0..m).map(|_| rng.fraction()).collect();
        let (mut ax, mut aty, mut result) = (vec![], vec![], vec![]);
        a.product(&mut ax, &x);
        a.product_transpose(&mut aty, &y);
        a.ensure_rowwise();
        a.product(&mut result, &x);
        check(&result, &ax);
        a.product_transpose(&mut result, &y);
        check(&result, &aty);
        let mut hy = HVector::default();
        hy.setup(m);
        hy.array = y.clone();
        a.ensure_colwise();
        for _ in 0..2 {
            a.product_quad(&mut result, &x, 0);
            check(&result, &ax);
            let (mut val, mut ix) = (vec![], vec![]);
            a.product_transpose_quad_sparse(&mut val, &mut ix, &hy, 0);
            let mut dense = vec![0.; n as usize];
            for (k, &i) in ix.iter().enumerate() {
                dense[i as usize] = val[k];
            }
            check(&dense, &aty);
            a.ensure_rowwise();
        }
        let alpha = rng.fraction();
        a.ensure_colwise();
        for _ in 0..2 {
            for (transpose, input, product) in [(false, &x, &ax), (true, &y, &aty)] {
                let exact: Vec<_> = product.iter().map(|v| 1. + alpha * v).collect();
                let mut result = vec![1.; exact.len()];
                a.alpha_product_plus_y(alpha, input, &mut result, transpose);
                check(&result, &exact);
            }
            a.ensure_rowwise();
        }
        h.clear();
    }
}

#[test]
fn sparse_matrix_change_format() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("adlittle.mps"));
    let cw = h.get_lp().a_matrix_.clone();
    assert!(cw.is_colwise());
    let mut rw = cw.clone();
    rw.ensure_rowwise();
    assert_eq!(rw, cw.opposite_format());
    assert_eq!(rw, rw.opposite_format().opposite_format());
    assert_eq!(cw, rw.opposite_format());
    assert_eq!(cw, cw.opposite_format().opposite_format());
    for a in [&cw, &rw] {
        assert_eq!(cw, a.get_colwise());
        assert_eq!(rw, a.get_rowwise());
    }
}

#[test]
fn sparse_matrix_transpose_product_cancellation() {
    use highs::{lp_data::h_const::MatrixFormat, util::highs_sparse_matrix::HighsSparseMatrix};
    // (1 + 2^-30)^2 - (1 + 2^-29) = 2^-60 is lost if the products are rounded
    let two = |power: i32| 2.0f64.powi(power);
    let a = 1. + two(-30);
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 1;
    matrix.num_row_ = 2;
    matrix.format_ = MatrixFormat::kColwise;
    matrix.start_ = vec![0, 2];
    matrix.index_ = vec![0, 1];
    matrix.value_ = vec![a, 1. + two(-29)];
    let mut y = HVector::default();
    y.setup(2);
    y.array[..2].copy_from_slice(&[a, -1.]);
    for rowwise in [false, true] {
        if rowwise {
            matrix.ensure_rowwise();
        }
        let (mut value, mut index) = (Vec::new(), Vec::new());
        matrix.product_transpose_quad_sparse(&mut value, &mut index, &y, -2);
        assert_eq!(index, [0]);
        assert_eq!(value[0], two(-60));
    }
}
