//! Port of `HighsSearch::boundOfOwnModel` of `mip/HighsSearch.cpp`. The state that
//! its lambdas share is `OwnModel` here.
#![forbid(unsafe_code)]
use crate::util::highs_integers::QuickRound;
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{HighsModelStatus, ObjSense, kHighsInf};
use crate::lp_data::h_struct::HighsSolution;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_utils::small_matrix_value;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_proof::{HighsLpProof, HighsLpProofColumns, prove_lp, proves_infeasible};
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver_data::kSolutionSourceEvaluateNode;
use crate::mip::highs_mip_worker::{ActiveWorker, MipView};
use crate::mip::highs_search::{HighsSearch, smax, smin};
use crate::util::h_vector::HVector;
use crate::util::highs_c_double::{HighsCDouble, std_ldexp};
use crate::util::highs_int::HighsInt;
use crate::util::highs_utils::fractionality;

impl HighsSearch {
    /// Without presolve: the proven bound of the LP relaxation of the model
    /// itself, with the integer columns in the bounds of this node, in the units
    /// of the lower bound. It is infinite if that LP has no point. This LP has no
    /// cuts, and it is solved from scratch. If the solution that attains the bound
    /// is integral, then it is offered as an incumbent
    pub(super) fn bound_of_own_model(&mut self, worker: &mut ActiveWorker<'_>) -> f64 {
        let (mut own, mut solver) = {
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            let mut own = OwnModel::new(ms, &self.localdom, inputs.progress.epsilon);
            let mut solver = Highs::new();
            self.lpiterations += ms.solve_lp_of_model(own.lp.clone(), &mut solver);
            // It still drops such a coefficient of an integer column. So the proofs are
            // about the model with all of them
            own.has_all_terms = solver.get_lp().a_matrix_.num_nz() == own.lp.a_matrix_.num_nz();
            (own, solver)
        };
        if !solver.get_solution().value_valid {
            return -kHighsInf;
        }
        let offset = worker.context.model().offset_;
        let (lower, upper) = (own.lower.clone(), own.upper.clone());

        own.point = solver.get_solution().col_value.clone();
        own.evaluate_point();
        if own.proves_no_point(worker, &mut solver, true, &lower, &upper) {
            return kHighsInf;
        }
        if own.settled_by(worker, &mut solver, true, &lower, &upper, 0.0) {
            return own.bound - offset;
        }

        // Simplex stops at a point that misses its rows by less than the tolerance.
        // At a basis that is nearly singular that point can be much too good, and the
        // multipliers are so large that the moves of the rows leave the objective
        // open. If each row is widened by its move, then the LP has a solution that
        // attains what its duals prove, and that misses the rows of the model by no
        // more than rounding errors. The moves are far below the tolerance. So the
        // columns of the next LP are the steps from this point, and all its sides are
        // scaled up as far as the misses allow
        let scale = std_ldexp(1.0, if own.miss <= own.tolerance { 40 } else { 20 - ilogb(own.miss) });
        let (step_lp, step_lower, step_upper) = own.step_lp(scale);
        let mut step_solver = Highs::new();
        self.lpiterations += worker.context.view(&worker.context.inputs()).solve_lp_of_model(step_lp, &mut step_solver);
        if step_solver.get_solution().value_valid {
            for (point, step) in own.point.iter_mut().zip(&step_solver.get_solution().col_value) {
                *point += step / scale;
            }
            own.evaluate_point();
            if own.proves_no_point(worker, &mut step_solver, false, &step_lower, &step_upper) {
                return kHighsInf;
            }
            let tolerance = own.tolerance;
            own.settled_by(worker, &mut step_solver, false, &step_lower, &step_upper, tolerance);
        }

        // The rows of a ray without a proof contradict each other by less than their
        // errors, and then the LP has no bound. What the other rows prove holds as
        // well
        let mut rest_lp = own.lp.clone();
        let mut rest_solver = Highs::new();
        if drop_rows_of_ray(&mut solver, &mut rest_lp) {
            loop {
                self.lpiterations +=
                    worker.context.view(&worker.context.inputs()).solve_lp_of_model(rest_lp.clone(), &mut rest_solver);
                if !drop_rows_of_ray(&mut rest_solver, &mut rest_lp) {
                    break;
                }
            }
            if *rest_solver.get_model_status() == HighsModelStatus::kOptimal {
                own.point = rest_solver.get_solution().col_value.clone();
                own.evaluate_point();
                let row_dual = rest_solver.get_solution().row_dual.clone();
                let inputs = worker.context.inputs();
                let proof = own.prove(worker.context.view(&inputs), &mut rest_solver, false, &lower, &upper, row_dual, false);
                own.bound = smax(own.bound, proof.bound - proof.charge - own.cost_error);
            }
        }
        own.bound - offset
    }
}

/// `dropRowsOfRay` up to the solve: frees the rows of the last LP's ray in `rest_lp`,
/// and returns whether there was one
fn drop_rows_of_ray(last: &mut Highs, rest_lp: &mut HighsLp) -> bool {
    let mut ray = HVector::default();
    ray.setup(rest_lp.num_row_);
    let mut has_ray = false;
    if *last.get_model_status() == HighsModelStatus::kInfeasible {
        last.get_dual_ray_sparse(&mut has_ray, &mut ray);
    }
    let mut dropped = false;
    if has_ray {
        for i in 0..rest_lp.num_row_ as usize {
            if ray.array[i] == 0.0 || (rest_lp.row_lower_[i] == -kHighsInf && rest_lp.row_upper_[i] == kHighsInf) {
                continue;
            }
            rest_lp.row_lower_[i] = -kHighsInf;
            rest_lp.row_upper_[i] = kHighsInf;
            dropped = true;
        }
    }
    dropped
}

/// `std::ilogb` of a number that is not zero
fn ilogb(value: f64) -> i32 {
    let exponent = (value.to_bits() >> 52 & 0x7ff) as i32;
    match exponent {
        0x7ff => i32::MAX,
        // a subnormal number
        0 => ilogb(value * std_ldexp(1.0, 64)) - 64,
        _ => exponent - 1023,
    }
}

/// By how much the rounding of a number to this double can have moved it
fn rounded(value: f64) -> f64 {
    let size = value.abs();
    if size == 0.0 || size >= kHighsInf { 0.0 } else { 0.5 * (size.next_up() - size) }
}

struct OwnModel {
    /// The model as an LP to minimise, with the integer columns in the bounds of the
    /// node and some continuous columns scaled
    lp: HighsLp,
    /// The bounds of its columns, with those that propagation has found
    lower: Vec<f64>,
    upper: Vec<f64>,
    col_scale: Vec<f64>,
    is_leaf: bool,
    /// Whether the solver has dropped no coefficient of `lp`
    has_all_terms: bool,
    tolerance: f64,

    // The rows are what the user gave, up to the rounding of a number like 0.1 to
    // a double. An integer can also be the double nearest to a number that was
    // none. Near a point that moves the side of a row, or the objective, by the
    // sum of the errors of its terms. miss is how far the point misses a row
    // beyond that and beyond the rounding of its largest term
    point: Vec<f64>,
    row_moves: Vec<f64>,
    activity: Vec<HighsCDouble>,
    objective: HighsCDouble,
    cost_error: f64,
    miss: f64,

    /// Whether the node has a point at all, as far as the rays tell
    has_point: bool,
    bound: f64,
}

impl OwnModel {
    fn new(ms: MipView<'_>, localdom: &HighsDomain, epsilon: f64) -> Self {
        let options = ms.options();
        let mut lp = ms.orig_model().clone();
        debug_assert!(lp.num_col_ == ms.num_col());
        lp.integrality_.clear();
        if lp.sense_ == ObjSense::kMaximize {
            lp.sense_ = ObjSense::kMinimize;
            lp.offset_ = -lp.offset_;
            for cost in &mut lp.col_cost_ {
                *cost = -*cost;
            }
        }
        // Domain propagation can have a bound of a continuous column where the model
        // has none, and the proof can use it. It is in the units of the scaled model,
        // and domain propagation moves such a bound by up to epsilon if that makes no
        // difference to it
        let progress = ms.mipdata().progress;
        let propagated = |bounds: &[f64], room: f64| {
            let mut solution = HighsSolution::default();
            solution.value_valid = true;
            solution.col_value = bounds.iter().map(|bound| bound + room).collect();
            progress.post_solve_stack.undo_primal_shared(options, &mut solution);
            solution.col_value
        };
        let mut lower = propagated(&localdom.col_lower_, -epsilon);
        let mut upper = propagated(&localdom.col_upper_, epsilon);
        let num_col = lp.num_col_ as usize;
        let mut is_leaf = true;
        for i in 0..num_col {
            if ms.is_col_integral(i as HighsInt) {
                lp.col_lower_[i] = localdom.col_lower_[i];
                lower[i] = localdom.col_lower_[i];
                lp.col_upper_[i] = localdom.col_upper_[i];
                upper[i] = localdom.col_upper_[i];
                is_leaf = is_leaf && (lower[i] == upper[i] || !HighsSearch::can_matter(ms, localdom, i as HighsInt));
                continue;
            }
            // A scale can be negative
            if lower[i] > upper[i] {
                std::mem::swap(&mut lower[i], &mut upper[i]);
            }
            if lp.col_lower_[i] != -kHighsInf {
                lower[i] = lp.col_lower_[i];
            }
            if lp.col_upper_[i] != kHighsInf {
                upper[i] = lp.col_upper_[i];
            }
        }
        // The solver drops coefficients of up to 1e-12. With a large column such a
        // term can be more than all errors. So a power of two scales a continuous
        // column with one, which makes no error. It stops where the other values of
        // the column would get large
        debug_assert!(lp.a_matrix_.is_colwise());
        let min_exponent = ilogb(small_matrix_value(options, true)) + 1;
        const kMaxExponent: i32 = 20;
        let mut col_scale = vec![1.0; num_col];
        for i in 0..num_col {
            if ms.is_col_integral(i as HighsInt) {
                continue;
            }
            let col = lp.a_matrix_.start_[i] as usize..lp.a_matrix_.start_[i + 1] as usize;
            let mut smallest = min_exponent;
            let mut largest = min_exponent;
            if lp.col_cost_[i] != 0.0 {
                largest = largest.max(ilogb(lp.col_cost_[i]));
            }
            for &value in &lp.a_matrix_.value_[col.clone()] {
                if value == 0.0 {
                    continue;
                }
                let exponent = ilogb(value);
                smallest = smallest.min(exponent);
                largest = largest.max(exponent);
            }
            let shift = (min_exponent - smallest).min(kMaxExponent - largest);
            if shift <= 0 {
                continue;
            }
            let scale = std_ldexp(1.0, shift);
            col_scale[i] = scale;
            for value in &mut lp.a_matrix_.value_[col] {
                *value *= scale;
            }
            lp.col_cost_[i] *= scale;
            for bound in [&mut lp.col_lower_[i], &mut lp.col_upper_[i], &mut lower[i], &mut upper[i]] {
                *bound /= scale;
            }
        }
        OwnModel {
            lp,
            lower,
            upper,
            col_scale,
            is_leaf,
            has_all_terms: false,
            tolerance: options.mip_feasibility_tolerance,
            point: Vec::new(),
            row_moves: Vec::new(),
            activity: Vec::new(),
            objective: HighsCDouble::from(0.0),
            cost_error: 0.0,
            miss: 0.0,
            has_point: true,
            bound: -kHighsInf,
        }
    }

    fn evaluate_point(&mut self) {
        let lp = &self.lp;
        let num_row = lp.num_row_ as usize;
        self.row_moves.clear();
        for (&row_lower, &row_upper) in lp.row_lower_.iter().zip(&lp.row_upper_).take(num_row) {
            // One of two sides can be the other one minus or plus a range. Then it
            // has the errors of both of these numbers, and that of their difference
            let two_sides = row_lower != row_upper && row_lower != -kHighsInf && row_upper != kHighsInf;
            self.row_moves.push(if two_sides {
                rounded(row_lower) + rounded(row_upper) + rounded(row_upper - row_lower)
            } else {
                smax(rounded(row_lower), rounded(row_upper))
            });
        }
        let mut largest = vec![1.0; num_row];
        self.activity.clear();
        self.activity.resize(num_row, HighsCDouble::from(0.0));
        self.objective = HighsCDouble::from(lp.offset_);
        self.cost_error = rounded(lp.offset_);
        for i in 0..lp.num_col_ as usize {
            let point = smin(smax(self.point[i], lp.col_lower_[i]), lp.col_upper_[i]);
            self.point[i] = point;
            let size = point.abs();
            self.objective += HighsCDouble::from(lp.col_cost_[i]) * point;
            self.cost_error += rounded(lp.col_cost_[i]) * size;
            for el in lp.a_matrix_.start_[i] as usize..lp.a_matrix_.start_[i + 1] as usize {
                let row = lp.a_matrix_.index_[el] as usize;
                let value = lp.a_matrix_.value_[el];
                self.activity[row] += HighsCDouble::from(value) * point;
                self.row_moves[row] += rounded(value) * size;
                largest[row] = smax(largest[row], value.abs() * size);
            }
        }
        self.miss = 0.0;
        for i in 0..num_row {
            let room = self.row_moves[i] + 1e-13 * largest[i];
            if lp.row_lower_[i] != -kHighsInf {
                self.miss = smax(self.miss, (lp.row_lower_[i] - self.activity[i]).to_f64() - room);
            }
            if lp.row_upper_[i] != kHighsInf {
                self.miss = smax(self.miss, (self.activity[i] - lp.row_upper_[i]).to_f64() - room);
            }
        }
    }

    /// What the multipliers of an LP prove as they are is sometimes better. The
    /// columns of that LP have the bounds `col_lower` and `col_upper`.
    /// `is_first` says that `solver` has solved the model itself
    #[allow(clippy::too_many_arguments)]
    fn prove(
        &self, ms: MipView<'_>, solver: &mut Highs, is_first: bool, col_lower: &[f64], col_upper: &[f64],
        mut multipliers: Vec<f64>, ray: bool,
    ) -> HighsLpProof {
        let lp = &self.lp;
        let cost = (!ray).then_some(&lp.col_cost_[..]);
        let zeros = vec![0.0; lp.num_col_ as usize];
        let columns =
            HighsLpProofColumns { lower: &self.lower, upper: &self.upper, lower_move: &zeros, upper_move: &zeros, size: &zeros };
        let proof = prove_lp::<HighsCDouble>(lp, multipliers.clone(), cost, &self.row_moves, &columns, Vec::new(), &[]);
        if ray && proves_infeasible(&proof, 0.0) {
            return proof;
        }
        let (mut col_lower, mut col_upper) = (col_lower.to_vec(), col_upper.to_vec());
        let mut row_values = Vec::new();
        let rest = HighsLpRelaxation::repair_multipliers(
            ms, solver, &mut col_lower, &mut col_upper, 0.0, ray, &mut multipliers, &mut row_values, &[],
        );
        // A value stands in for an infinite bound if nothing in the LP stops the
        // variable. That says nothing about the model if the LP is not the model
        // itself. Scaled up, a side can be infinite for the solver
        let is_model = self.has_all_terms && is_first;
        if !is_model {
            row_values.clear();
        }
        let new_columns =
            HighsLpProofColumns { lower: &col_lower, upper: &col_upper, lower_move: &zeros, upper_move: &zeros, size: &zeros };
        let repaired = prove_lp::<HighsCDouble>(
            lp, multipliers, cost, &self.row_moves, if is_model { &new_columns } else { &columns }, rest, &row_values,
        );
        if repaired.bound - repaired.charge > proof.bound - proof.charge { repaired } else { proof }
    }

    fn proves_no_point(
        &mut self, worker: &ActiveWorker<'_>, solver: &mut Highs, is_first: bool, col_lower: &[f64], col_upper: &[f64],
    ) -> bool {
        let inputs = worker.context.inputs();
        let ms = worker.context.view(&inputs);
        let num_row = self.lp.num_row_;
        let mut ray = HVector::default();
        ray.setup(num_row);
        let mut ray_proves_it = |solver: &mut Highs, ray: &HVector, sign: f64| {
            let multipliers: Vec<f64> = ray.array.iter().map(|multiplier| multiplier * sign).collect();
            // These are the rows of the model itself, and a solution can miss each of
            // them by the tolerance. If every integer column is fixed, then the
            // search has already looked for one here. So the node has no point then
            // even if the ray proves that by less, and one within the tolerance can
            // be much too good
            let mut room = 0.0;
            if !self.is_leaf {
                for multiplier in &multipliers {
                    room += self.tolerance * multiplier.abs();
                }
            }
            let proof = self.prove(ms, solver, is_first, col_lower, col_upper, multipliers, true);
            self.has_point = self.has_point && !proves_infeasible(&proof, 0.0);
            proves_infeasible(&proof, proof.charge + room)
        };
        let mut has_ray = false;
        if *solver.get_model_status() == HighsModelStatus::kInfeasible {
            solver.get_dual_ray_sparse(&mut has_ray, &mut ray);
        }
        if has_ray && ray_proves_it(solver, &ray, 1.0) {
            return true;
        }
        // Asking for rows of the basis inverse leaves the solution as it is
        let solution = solver.get_solution().clone();
        let mut basic_variables = vec![0; num_row as usize];
        if !solution.value_valid || solver.get_basic_variables(&mut basic_variables) != HighsStatus::kOk {
            return false;
        }
        // Simplex gives up on an LP that is infeasible by little more than the
        // tolerance, and accepts a point within it. The row of a basic variable
        // that violates its bounds can still prove that the LP has no point
        for (i, &col) in basic_variables.iter().enumerate() {
            let solved = solver.get_lp();
            let (value, lower, upper) = if col < 0 {
                let row = (-col - 1) as usize;
                (solution.row_value[row], solved.row_lower_[row], solved.row_upper_[row])
            } else {
                let col = col as usize;
                (solution.col_value[col], solved.col_lower_[col], solved.col_upper_[col])
            };
            if value >= lower && value <= upper {
                continue;
            }
            solver.get_basis_inverse_row_sparse(i as HighsInt, &mut ray);
            if ray_proves_it(solver, &ray, 1.0) || ray_proves_it(solver, &ray, -1.0) {
                return true;
            }
        }
        false
    }

    /// Takes the bound that the duals of an LP prove, and returns whether it
    /// settles the node: the point attains it and misses the rows by no more than
    /// max_miss. A point that comes near it can be the next incumbent. The search
    /// can miss that, because its own LP has scaled rows
    fn settled_by(
        &mut self, worker: &mut ActiveWorker<'_>, solver: &mut Highs, is_first: bool, col_lower: &[f64], col_upper: &[f64],
        max_miss: f64,
    ) -> bool {
        if !solver.get_solution().dual_valid {
            return false;
        }
        let row_dual = solver.get_solution().row_dual.clone();
        let offset = worker.context.model().offset_;
        let value = self.objective.to_f64();
        let attained;
        let solution = {
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            let proof = self.prove(ms, solver, is_first, col_lower, col_upper, row_dual, false);
            let proven = proof.bound - proof.charge - self.cost_error;
            // A point that misses its rows by the tolerance can be far below what the
            // duals prove. If its value is above that, then it is no bound: it can come
            // from an LP that simplex didn't solve. The errors of the costs are those
            // of its value too. A point that keeps to all rows is compared with what
            // the duals prove without the moves of the rows
            let near = (proven - value).abs() <= 10.0 * self.tolerance * smax(1.0, value.abs());
            let lowest = if self.miss > 0.0 { proof.bound - proof.charge } else { proof.bound };
            attained = near && value - lowest <= HighsLpRelaxation::objective_tolerance(ms, value - offset);
            self.bound = smax(self.bound, if attained { value } else { proven });
            if !near || self.miss > max_miss {
                return false;
            }
            // If the node has no point, then one that is only within the tolerance is
            // left to the search. But one that misses its rows by no more than rounding
            // errors counts, or the search could go on without end
            if !self.has_point && self.miss > 0.0 {
                return attained;
            }
            let mut solution: Vec<f64> = self.point.iter().zip(&self.col_scale).map(|(point, scale)| point * scale).collect();
            for (i, value) in solution.iter_mut().enumerate() {
                if !ms.is_col_integral(i as HighsInt) {
                    continue;
                }
                if fractionality(*value, None) > self.tolerance {
                    return attained;
                }
                *value = value.quick_round();
            }
            inputs.progress.post_solve_stack.get_reduced_primal_solution(&solution)
        };
        worker.publish(&solution, value - offset, kSolutionSourceEvaluateNode, true);
        attained
    }

    /// The LP whose columns are the steps from the point, scaled up, with the bounds
    /// of its columns as `lower` and `upper` give them
    fn step_lp(&self, scale: f64) -> (HighsLp, Vec<f64>, Vec<f64>) {
        let lp = &self.lp;
        let mut step_lp = lp.clone();
        step_lp.offset_ = 0.0;
        let step = |bounds: &[f64]| -> Vec<f64> {
            bounds.iter().zip(&self.point).map(|(bound, point)| (bound - point) * scale).collect()
        };
        step_lp.col_lower_ = step(&lp.col_lower_);
        step_lp.col_upper_ = step(&lp.col_upper_);
        for i in 0..lp.num_row_ as usize {
            if lp.row_lower_[i] != -kHighsInf {
                step_lp.row_lower_[i] = (lp.row_lower_[i] - self.activity[i] - self.row_moves[i]).to_f64() * scale;
            }
            if lp.row_upper_[i] != kHighsInf {
                step_lp.row_upper_[i] = (lp.row_upper_[i] - self.activity[i] + self.row_moves[i]).to_f64() * scale;
            }
        }
        (step_lp, step(&self.lower), step(&self.upper))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponents_are_those_of_ilogb() {
        let cases = [
            (1.0, 0), (-1.0, 0), (1.999, 0), (2.0, 1), (0.75, -1), (1e-12, -40), (1e-13, -44), (1e300, 996),
            (f64::MIN_POSITIVE, -1022), (f64::MIN_POSITIVE / 2.0, -1023), (5e-324, -1074), (f64::MAX, 1023),
        ];
        for (value, exponent) in cases {
            assert_eq!(ilogb(value), exponent, "{value:e}");
        }
    }

    #[test]
    fn rounding_is_half_a_unit_in_the_last_place() {
        assert_eq!(rounded(0.0), 0.0);
        assert_eq!(rounded(-kHighsInf), 0.0);
        assert_eq!(rounded(1.0), f64::EPSILON / 2.0);
        assert_eq!(rounded(-0.5), f64::EPSILON / 4.0);
    }
}
