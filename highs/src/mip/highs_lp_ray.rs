//! Port of `rayProven`, `lpRayProven` and `mipHasRay` of `mip/HighsLpRelaxation.cpp`:
//! whether a ray improves the objective and keeps to every row and bound of the MIP,
//! up to rounding errors.
#![forbid(unsafe_code)]

use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{
    kHighsInf, kHighsOffString, kHighsTiny, kMinimumKktTolerance, HighsModelStatus, MatrixFormat,
};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::kSimplexString;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_relaxation::{cost_rounding_error, pass_lp, HighsLpRelaxation};
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_node_lp::smax;
use crate::util::highs_c_double::{std_frexp, std_ldexp, HighsCDouble};
use crate::util::highs_int::HighsInt;

const kRounding: f64 = f64::EPSILON;

fn keeps(lower: f64, upper: f64, change: f64, error: f64) -> bool {
    (lower == -kHighsInf || change >= -error) && (upper == kHighsInf || change <= error)
}

/// `std::ilogb` of glibc on x86: zero and NaN give `INT_MIN`, infinity `INT_MAX`
pub(super) fn ilogb(value: f64) -> i32 {
    if value == 0.0 || value.is_nan() {
        i32::MIN
    } else if value.is_infinite() {
        i32::MAX
    } else {
        std_frexp(value).1 - 1
    }
}

#[test]
fn ilogb_is_the_exponent() {
    let denormal = f64::from_bits(1);
    assert_eq!([1.0, -7.9, 0.5, denormal].map(ilogb), [0, 2, -1, -1074]);
}

/// `std::exp2(-std::ilogb(value))`
fn scale_to_one(value: f64) -> f64 {
    f64::from(ilogb(value).wrapping_neg()).exp2()
}

impl HighsLpRelaxation {
    /// Whether a ray improves the objective and keeps to every row and bound of the
    /// MIP, up to rounding errors: that of the unbounded LP, or else another
    pub(super) fn ray_proven(&mut self, ms: MipView<'_>, local: &HighsCutPool) -> bool {
        // Where the LP solver has dropped a value, the ray of the LP can miss a row
        // of the MIP although the MIP has a ray too
        self.lp_ray_proven(ms, local) || mip_has_ray(ms)
    }

    /// Whether the ray of the unbounded LP does. At a basis that is nearly singular
    /// simplex can take a ray that leaves a row slowly
    fn lp_ray_proven(&mut self, ms: MipView<'_>, local: &HighsCutPool) -> bool {
        let (num_col, num_row) = (self.num_cols() as usize, self.num_rows() as usize);
        // Without nonzeros no simplex runs, and there is no ray to ask for. Then any
        // column without a bound on the side of its cost is one, unless the LP solver
        // has dropped the coefficients of the MIP
        if num_row == 0 || self.lpsolver.get_lp().a_matrix_.num_nz() == 0 {
            return ms.model().a_matrix_.num_nz() == 0;
        }
        let mut ray = vec![0.0; num_col];
        let mut basic_variables = vec![0 as HighsInt; num_row];
        let mut has_ray = false;
        self.lpsolver.get_primal_ray(&mut has_ray, Some(&mut ray));
        if !has_ray || self.lpsolver.get_basic_variables(&mut basic_variables) != HighsStatus::kOk {
            return false;
        }

        // The ray has the rounding errors of simplex. What is left of an entry that is
        // zero in the exact ray is an error. One nonbasic variable changes along the
        // exact ray, and if it is a column then its entry is exact. So a change of any
        // other nonbasic row is an error too, and the basic columns can take it back.
        // This has to be without the first errors, or it would only balance them
        let mut nonbasic = vec![true; num_row];
        let mut nonbasic_col = vec![true; num_col];
        for &var in &basic_variables {
            if var < 0 { nonbasic[(-var - 1) as usize] = false } else { nonbasic_col[var as usize] = false }
        }
        let col_enters = (0..num_col).any(|i| nonbasic_col[i] && ray[i] != 0.0);
        let mut activity = vec![HighsCDouble::from(0.0); num_row];
        let mut activity_size = vec![0.0; num_row];
        let mut rhs = vec![0.0; num_row];
        let mut change = vec![0.0; num_row];
        for step in 0.. {
            let largest = ray.iter().fold(0.0, |largest, entry| smax(largest, entry.abs()));
            for &var in &basic_variables {
                if var >= 0 && ray[var as usize].abs() <= kHighsTiny * largest {
                    ray[var as usize] = 0.0;
                }
            }
            // The ray has to keep to the rows of the MIP. Where the LP solver has
            // dropped a coefficient, the row of the LP can lack a side, see pass_lp
            for i in 0..num_row {
                activity[i] = HighsCDouble::from(0.0);
                activity_size[i] = 0.0;
                let (inds, vals) = self.get_row(ms.into(), local, i as HighsInt);
                for (&col, &value) in inds.iter().zip(vals) {
                    activity[i] += HighsCDouble::from(value) * ray[col as usize];
                    activity_size[i] += (value * ray[col as usize]).abs();
                }
            }
            if self.is_ray(ms, &ray, &activity, &activity_size) {
                return true;
            }
            if step == 3 {
                return false;
            }
            let mut entering_row: Option<usize> = None;
            for i in 0..num_row {
                rhs[i] = if nonbasic[i] { -activity[i].to_f64() } else { 0.0 };
                if !col_enters && rhs[i] != 0.0 && entering_row.is_none_or(|row| rhs[i].abs() > rhs[row].abs()) {
                    entering_row = Some(i);
                }
            }
            if let Some(row) = entering_row {
                rhs[row] = 0.0;
            }
            let largest_miss = rhs.iter().fold(0.0, |largest, miss| smax(largest, miss.abs()));
            if largest_miss == 0.0 {
                return false;
            }
            // The solve takes values below kHighsTiny as zero, so scale them up
            let scale = scale_to_one(largest_miss);
            for miss in &mut rhs {
                *miss *= scale;
            }
            if self.lpsolver.get_basis_solve(&rhs, &mut change, None, None) != HighsStatus::kOk {
                return false;
            }
            for i in 0..num_row {
                if basic_variables[i] >= 0 {
                    ray[basic_variables[i] as usize] += change[i] / scale;
                }
            }
        }
        unreachable!()
    }

    /// Each entry is rounded to a double, and presolve has left errors in the costs. A
    /// ray that gains no more than these can be one along which the objective of the
    /// model doesn't change
    fn is_ray(&self, ms: MipView<'_>, ray: &[f64], activity: &[HighsCDouble], activity_size: &[f64]) -> bool {
        let lp = self.lpsolver.get_lp();
        let mut objective = HighsCDouble::from(0.0);
        let mut objective_size = 0.0;
        let mut objective_error = 0.0;
        for i in 0..ray.len() {
            if !keeps(lp.col_lower_[i], lp.col_upper_[i], ray[i], 0.0) {
                return false;
            }
            objective += HighsCDouble::from(ray[i]) * lp.col_cost_[i];
            objective_size += (ray[i] * lp.col_cost_[i]).abs();
            objective_error += ray[i].abs() * cost_rounding_error(ms.mipdata().cost_error, i);
        }
        for i in 0..activity.len() {
            let row = i as HighsInt;
            let (lower, upper) = (self.row_lower(ms.into(), row), self.row_upper(ms.into(), row));
            if !keeps(lower, upper, activity[i].to_f64(), kRounding * activity_size[i]) {
                return false;
            }
        }
        objective.to_f64() < -(kRounding * objective_size + objective_error)
    }
}

/// The LP for the shortest ray that keeps to every row and bound of the MIP and gains
/// 1. A column can go up or down if it has no bound there, and its two directions are
/// columns of their own. So no column moves without need. The last row is the objective
struct RayLp<'a> {
    model: &'a HighsLp,
    /// column and direction
    cols: Vec<(usize, f64)>,
    // The LP solver drops small values. Scale them up by powers of two, which change
    // neither a sign nor a relative error
    col_scale: Vec<i32>,
    row_scale: Vec<i32>,
}

impl RayLp<'_> {
    fn for_each_entry(&self, mut apply: impl FnMut(usize, usize, f64)) {
        let matrix = &self.model.a_matrix_;
        for (i, &(col, direction)) in self.cols.iter().enumerate() {
            for el in matrix.start_[col] as usize..matrix.start_[col + 1] as usize {
                if matrix.value_[el] != 0.0 {
                    apply(i, matrix.index_[el] as usize, direction * matrix.value_[el]);
                }
            }
            if self.model.col_cost_[col] != 0.0 {
                apply(i, self.model.num_row_ as usize, direction * self.model.col_cost_[col]);
            }
        }
    }

    fn fit_scale(&mut self, of_rows: bool) {
        let len = if of_rows { self.row_scale.len() } else { self.col_scale.len() };
        let mut range = vec![(i32::MAX, i32::MIN); len];
        self.for_each_entry(|col, row, value| {
            let (i, other) = if of_rows { (row, self.col_scale[col]) } else { (col, self.row_scale[row]) };
            let size = ilogb(value) + other;
            range[i] = (range[i].0.min(size), range[i].1.max(size));
        });
        let scale = if of_rows { &mut self.row_scale } else { &mut self.col_scale };
        for (scale, (smallest, largest)) in scale.iter_mut().zip(range) {
            if smallest <= largest {
                *scale = -(smallest + largest) / 2;
            }
        }
    }
}

/// Whether the MIP itself has such a ray, found by an LP of its own
fn mip_has_ray(ms: MipView<'_>) -> bool {
    let model = ms.model();
    let num_row = model.num_row_ as usize;
    let mut cols = Vec::new();
    for i in 0..model.num_col_ as usize {
        for direction in [1.0, -1.0] {
            if (if direction > 0.0 { model.col_upper_[i] } else { -model.col_lower_[i] }) == kHighsInf {
                cols.push((i, direction));
            }
        }
    }
    let num_col = cols.len();
    let mut ray_lp = RayLp { model, cols, col_scale: vec![0; num_col], row_scale: vec![0; num_row + 1] };
    for _ in 0..20 {
        ray_lp.fit_scale(true);
        ray_lp.fit_scale(false);
    }
    let RayLp { col_scale, row_scale, .. } = &ray_lp;

    let mut lp = HighsLp::default();
    lp.num_col_ = num_col as HighsInt;
    lp.num_row_ = num_row as HighsInt + 1;
    lp.col_cost_ = vec![1.0; num_col];
    lp.col_lower_ = vec![0.0; num_col];
    lp.col_upper_ = vec![kHighsInf; num_col];
    lp.row_lower_ = model.row_lower_.iter().map(|&side| if side == -kHighsInf { -kHighsInf } else { 0.0 }).collect();
    lp.row_upper_ = model.row_upper_.iter().map(|&side| if side == kHighsInf { kHighsInf } else { 0.0 }).collect();
    lp.row_lower_.push(-1.0);
    lp.row_upper_.push(-1.0);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = vec![0; num_col + 1];
    lp.a_matrix_.index_.clear();
    lp.a_matrix_.value_.clear();
    ray_lp.for_each_entry(|col, row, value| {
        lp.a_matrix_.index_.push(row as HighsInt);
        lp.a_matrix_.value_.push(std_ldexp(value, row_scale[row] + col_scale[col]));
        lp.a_matrix_.start_[col + 1] = lp.a_matrix_.index_.len() as HighsInt;
    });
    for i in 0..num_col {
        lp.a_matrix_.start_[i + 1] = lp.a_matrix_.start_[i].max(lp.a_matrix_.start_[i + 1]);
    }

    let mut profile = ms.profiling();
    let mut solver = Highs::new();
    solver.set_option_value("output_flag", false);
    solver.set_option_value("presolve", kHighsOffString);
    solver.set_option_value("solver", kSimplexString);
    solver.set_option_value("primal_feasibility_tolerance", kMinimumKktTolerance);
    solver.set_option_value("time_limit", smax(ms.options().time_limit - ms.timer().read(0), 0.0));
    if !pass_lp(ms.options(), lp.clone(), &mut solver, false) {
        return false;
    }

    // The ray can be small, or have entries of very different size, so the tolerance
    // of the LP solver says little. What the ray still misses the rows and bounds by is
    // scaled up for the next solve, which corrects the ray. It counts only if it keeps
    // to all of them up to the rounding of its entries
    let mut ray = vec![0.0; num_col];
    let mut scale = 1.0;
    for _ in 0..8 {
        if solver.optimize_lp_with_profile(&mut profile) == HighsStatus::kError
            || *solver.get_model_status() != HighsModelStatus::kOptimal
        {
            return false;
        }
        let mut largest_miss = 0.0;
        let mut activity = vec![HighsCDouble::from(0.0); num_row + 1];
        let mut activity_size = vec![0.0; num_row + 1];
        let mut cost_error = 0.0;
        for i in 0..num_col {
            ray[i] += solver.get_solution().col_value[i] / scale;
            largest_miss = smax(largest_miss, -ray[i]);
            cost_error += std_ldexp(
                ray[i].abs() * cost_rounding_error(ms.mipdata().cost_error, ray_lp.cols[i].0),
                row_scale[num_row] + col_scale[i],
            );
            for el in lp.a_matrix_.start_[i] as usize..lp.a_matrix_.start_[i + 1] as usize {
                let row = lp.a_matrix_.index_[el] as usize;
                activity[row] += HighsCDouble::from(lp.a_matrix_.value_[el]) * ray[i];
                activity_size[row] += (lp.a_matrix_.value_[el] * ray[i]).abs();
            }
        }
        if !(activity[num_row].to_f64() < -(kRounding * activity_size[num_row] + cost_error)) {
            return false;
        }
        for i in 0..num_row {
            let value = activity[i].to_f64();
            if !value.is_finite() {
                return false;
            }
            if (lp.row_lower_[i] == 0.0 && value < -kRounding * activity_size[i])
                || (lp.row_upper_[i] == 0.0 && value > kRounding * activity_size[i])
            {
                largest_miss = smax(largest_miss, value.abs());
            }
        }
        if largest_miss == 0.0 {
            return true;
        }
        scale = scale_to_one(largest_miss);
        if !scale.is_finite() {
            return false;
        }
        // A larger bound could count as infinite
        let lower: Vec<f64> = ray.iter().map(|entry| smax(-entry * scale, -1e15)).collect();
        let miss = |sides: &[f64]| -> Vec<f64> {
            let corrected = |(&side, &activity): (&f64, &HighsCDouble)| {
                if side.abs() == kHighsInf { side } else { (side - activity).to_f64() * scale }
            };
            sides.iter().zip(&activity).map(corrected).collect()
        };
        let (row_lower, row_upper) = (miss(&lp.row_lower_), miss(&lp.row_upper_));
        if solver.change_cols_bounds_by_range(0, num_col as HighsInt - 1, &lower, &lp.col_upper_) == HighsStatus::kError
            || solver.change_rows_bounds_by_range(0, num_row as HighsInt, &row_lower, &row_upper)
                == HighsStatus::kError
        {
            return false;
        }
    }
    false
}
