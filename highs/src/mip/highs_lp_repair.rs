//! Port of `HighsLpRelaxation::repairMultipliers` of `mip/HighsLpRelaxation.cpp`.
//!
//! Repairs the multipliers of the last basis of a solver, or a row of its inverse as
//! a ray, if they prove nothing or too little. Any multipliers are valid, so this
//! needs no care about its own errors.
//!
//! First come steps of iterative refinement. A free column that depends on the basic
//! ones can still have a reduced cost of 1e-14, because the coefficients of the model
//! are rounded to doubles, and a column without a bound has no finite price for it.
//! So an exchange with a basic variable moves the reduced cost to that one, where its
//! bound is the price. An exchange also makes up for a pivot that simplex found too
//! small. It is made for each variable that costs the proof more than max_loss.
//!
//! If no basic variable has a bound that stops the column, then it moves along a ray
//! of the LP. This is checked for the ray itself. If its slope is not more than the
//! rounding errors of the reduced costs, then a model within these errors has a
//! reduced cost of zero there, and needs no bound. So the value of the column in the
//! LP becomes its bound, or zero where that value would raise the bound of the LP.
//! The same holds for a row whose multiplier needs a side that it lacks. Its activity
//! in the LP is then in row_values, which is infinite for every other row. Such a
//! value counts only while the reduced cost is a rounding error, and not if a later
//! exchange gives the column or the row another one.
//!
//! There can be many exchanges, and in a large LP one can take a tenth of a second.
//! So there are none after the time limit of the MIP. What the multipliers prove then
//! still holds.
#![forbid(unsafe_code)]

use crate::util::highs_integers::QuickRound;
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{kHighsInf, kHighsTiny};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_lp_proof::HighsLpProofSum;
use crate::mip::highs_lp_ray::ilogb;
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_node_lp::{smax, smin};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

const kMaxExchanges: usize = 50;

/// A variable that moves freely has a reduced cost of zero but for errors, and its
/// value stands in for the bound that it lacks. A later pivot can give it another
/// reduced cost, and then the value is no bound
struct StandIn {
    var: usize,
    /// reduced cost for which the value stands in
    largest: f64,
    /// bounds of a column without it
    lower: f64,
    upper: f64,
}

/// Variable num_col + i is what is subtracted from row i to make it zero
struct Repair<'a> {
    solver: &'a mut Highs,
    col_lower: &'a mut [f64],
    col_upper: &'a mut [f64],
    row_values: &'a mut [f64],
    multipliers: &'a mut [f64],
    cost_errors: &'a [f64],
    ray: bool,
    num_col: usize,
    num_row: usize,
    /// What a double doesn't hold of each multiplier
    rest: Vec<f64>,
    has_rest: bool,
    basic: Vec<usize>,
    is_basic: Vec<bool>,
    /// Variable entering[k] is now basic instead of basic[leaving[k]]. Its column in
    /// terms of the basis of the solver is columns[k]
    entering: Vec<usize>,
    leaving: Vec<usize>,
    columns: Vec<Vec<f64>>,
    left: Vec<bool>,
    /// The infeasible variable of a ray keeps its place, and its reduced cost of one
    /// or minus one
    infeasible: Option<usize>,
    stand_ins: Vec<StandIn>,
}

/// Returns what a double doesn't hold of each multiplier, or nothing if there is no
/// basis
#[allow(clippy::too_many_arguments)]
pub(super) fn repair_multipliers(
    ms: MipView<'_>,
    solver: &mut Highs,
    col_lower: &mut [f64],
    col_upper: &mut [f64],
    max_loss: f64,
    ray: bool,
    multipliers: &mut [f64],
    row_values: &mut Vec<f64>,
    cost_errors: &[f64],
) -> Vec<f64> {
    let (num_col, num_row) = (solver.get_lp().num_col_ as usize, solver.get_lp().num_row_ as usize);
    debug_assert!(solver.get_lp().a_matrix_.is_colwise());
    let mut basic = vec![0 as HighsInt; num_row];
    if !solver.get_basis().valid
        || !solver.get_solution().value_valid
        || solver.get_basic_variables(&mut basic) != HighsStatus::kOk
    {
        return Vec::new();
    }
    let basic: Vec<usize> =
        basic.iter().map(|&var| if var < 0 { num_col + (-var - 1) as usize } else { var as usize }).collect();
    let mut is_basic = vec![false; num_col + num_row];
    for &var in &basic {
        is_basic[var] = true;
    }
    row_values.clear();
    row_values.resize(num_row, kHighsInf);
    let mut repair = Repair {
        solver,
        col_lower,
        col_upper,
        row_values,
        multipliers,
        cost_errors,
        ray,
        num_col,
        num_row,
        rest: vec![0.0; num_row],
        has_rest: false,
        basic,
        is_basic,
        entering: Vec::new(),
        leaving: Vec::new(),
        columns: Vec::new(),
        left: vec![false; num_row],
        infeasible: None,
        stand_ins: Vec::new(),
    };
    if ray {
        for i in 0..num_row {
            if repair.reduced_cost(repair.basic[i]).to_f64().abs() > 0.5 {
                repair.infeasible = Some(i);
            }
        }
    }
    if !repair.refine() {
        return Vec::new();
    }
    let out_of_time = || ms.timer().read(0) >= ms.options().time_limit;
    repair.exchange(max_loss, out_of_time);
    repair.finish()
}

impl Repair<'_> {
    fn lp(&self) -> &HighsLp {
        self.solver.get_lp()
    }
    fn is_col(&self, var: usize) -> bool {
        var < self.num_col
    }
    /// The sign of a row variable's column in the basis is that of a column
    fn sign(&self, var: usize) -> f64 {
        if self.is_col(var) { 1.0 } else { -1.0 }
    }
    fn entries(&self, col: usize) -> std::ops::Range<usize> {
        let start = &self.lp().a_matrix_.start_;
        start[col] as usize..start[col + 1] as usize
    }
    fn side_or_value(&self, side: f64, row: usize) -> f64 {
        if side.abs() < kHighsInf || self.row_values[row] == kHighsInf { side } else { self.row_values[row] }
    }
    fn lower(&self, var: usize) -> f64 {
        if self.is_col(var) {
            return self.col_lower[var];
        }
        let row = var - self.num_col;
        self.side_or_value(self.lp().row_lower_[row], row)
    }
    fn upper(&self, var: usize) -> f64 {
        if self.is_col(var) {
            return self.col_upper[var];
        }
        let row = var - self.num_col;
        self.side_or_value(self.lp().row_upper_[row], row)
    }
    fn value(&self, var: usize) -> f64 {
        let solution = self.solver.get_solution();
        if self.is_col(var) { solution.col_value[var] } else { solution.row_value[var - self.num_col] }
    }

    fn reduced_cost(&self, var: usize) -> HighsCDouble {
        if !self.is_col(var) {
            let row = var - self.num_col;
            return HighsCDouble::from(self.multipliers[row]) + self.rest[row];
        }
        let lp = self.lp();
        let matrix = &lp.a_matrix_;
        let mut d = HighsCDouble::from(if self.ray { 0.0 } else { lp.col_cost_[var] });
        for el in self.entries(var) {
            let coefficient = HighsCDouble::from(matrix.value_[el]);
            let row = matrix.index_[el] as usize;
            d -= coefficient * self.multipliers[row];
            if self.has_rest {
                d -= coefficient * self.rest[row];
            }
        }
        d
    }

    /// The size of the terms of a reduced cost, and how large it can be if it is zero
    /// for the exact multipliers
    fn negligible(&self, var: usize) -> f64 {
        if !self.is_col(var) {
            return HighsLpProofSum::kSecondOrder
                * HighsLpProofSum::reduced_cost_error(0, self.multipliers[var - self.num_col].abs());
        }
        let lp = self.lp();
        let matrix = &lp.a_matrix_;
        let mut spread = if self.ray { 0.0 } else { lp.col_cost_[var].abs() };
        let entries = self.entries(var);
        for el in entries.clone() {
            spread += (matrix.value_[el] * self.multipliers[matrix.index_[el] as usize]).abs();
        }
        HighsLpProofSum::kSecondOrder * HighsLpProofSum::reduced_cost_error(entries.len() as HighsInt, spread)
    }

    /// Solves a system for the variables that have entered, or for their steps
    fn solve_entered(&self, transpose: bool, x: &mut [f64]) -> bool {
        let num = self.entering.len();
        let mut system = vec![vec![0.0; num]; num];
        for i in 0..num {
            for k in 0..num {
                system[i][k] =
                    if transpose { self.columns[i][self.leaving[k]] } else { self.columns[k][self.leaving[i]] };
            }
        }
        for k in 0..num {
            let mut pivot = k;
            for i in k + 1..num {
                if system[i][k].abs() > system[pivot][k].abs() {
                    pivot = i;
                }
            }
            if system[pivot][k] == 0.0 {
                return false;
            }
            system.swap(k, pivot);
            x.swap(k, pivot);
            for i in 0..num {
                let factor = system[i][k] / system[k][k];
                if i == k || factor == 0.0 {
                    continue;
                }
                for l in k..num {
                    system[i][l] -= factor * system[k][l];
                }
                x[i] -= factor * x[k];
            }
        }
        for k in 0..num {
            x[k] /= system[k][k];
        }
        true
    }

    fn residual(&self, var: usize, wanted: f64, done: &mut bool) -> f64 {
        let d = (self.reduced_cost(var) - wanted).to_f64();
        if d.abs() > self.negligible(var) {
            *done = false;
        }
        d * self.sign(var)
    }

    /// Steps of iterative refinement, until the basic variables have reduced costs of
    /// zero up to an error of the second order
    fn refine(&mut self) -> bool {
        let num_row = self.num_row;
        let mut rhs = vec![0.0; num_row];
        let mut change = vec![0.0; num_row];
        for _ in 0..4 {
            let mut done = true;
            for i in 0..num_row {
                rhs[i] = if self.left[i] {
                    0.0
                } else {
                    let var = self.basic[i];
                    let wanted =
                        if self.infeasible == Some(i) { self.reduced_cost(var).to_f64().quick_round() } else { 0.0 };
                    self.residual(var, wanted, &mut done)
                };
            }
            let mut steps = vec![0.0; self.entering.len()];
            for k in 0..steps.len() {
                steps[k] = self.residual(self.entering[k], 0.0, &mut done);
                for i in 0..num_row {
                    if !self.left[i] {
                        steps[k] -= self.columns[k][i] * rhs[i];
                    }
                }
            }
            if done {
                return true;
            }
            if !self.solve_entered(true, &mut steps) {
                return false;
            }
            for (&place, &step) in self.leaving.iter().zip(&steps) {
                rhs[place] = step;
            }
            let largest = rhs.iter().fold(0.0, |largest, entry| smax(largest, entry.abs()));
            if largest == 0.0 || !largest.is_finite() {
                return false;
            }
            // The solve takes values below kHighsTiny as zero, so scale them up. The
            // scale of a denormal value would be infinite
            let scale = f64::from((-ilogb(largest)).min(1023)).exp2();
            for entry in &mut rhs {
                *entry *= scale;
            }
            if self.solver.get_basis_transpose_solve(&rhs, &mut change, None, None) != HighsStatus::kOk {
                return false;
            }
            for i in 0..num_row {
                let step = change[i] / scale;
                let mut sum = HighsCDouble::from(self.multipliers[i]) + self.rest[i] + step;
                // What is left is the error of the step, and the exact multiplier is
                // zero or much smaller. Without this a multiplier of zero would only
                // get smaller with each step, and its sign would decide whether a
                // column without a bound has to enter the basis. The next step
                // corrects it if it isn't zero
                if sum.to_f64().abs() <= 1e-9 * step.abs() {
                    sum = HighsCDouble::from(0.0);
                }
                self.multipliers[i] = sum.to_f64();
                self.rest[i] = (sum - self.multipliers[i]).to_f64();
            }
            self.has_rest = true;
            // A basic row has a multiplier of zero
            let infeasible = self.infeasible.map(|place| self.basic[place]);
            for i in 0..num_row {
                let var = self.num_col + i;
                if self.is_basic[var] && infeasible != Some(var) {
                    self.multipliers[i] = 0.0;
                    self.rest[i] = 0.0;
                }
            }
        }
        true
    }

    /// The largest reduced cost with which a variable can move without end against its
    /// sign, together with the basic variables, in a model whose numbers are those of
    /// the LP up to their rounding, and at no cost there. The reduced cost is the slope
    /// of the objective. The errors of the coefficients of each column that moves count
    /// in it as much as those of the costs. Those that presolve has left in the costs
    /// can be larger than the costs show. Negative if a bound or a side is in the way
    fn free_slope(&self, entry: usize, reduced_cost: f64, column: &[f64], entered: &[f64]) -> f64 {
        let lp = self.lp();
        let matrix = &lp.a_matrix_;
        let mut activity = vec![HighsCDouble::from(0.0); self.num_row];
        let mut size = vec![0.0; self.num_row];
        let mut num_term = vec![0 as HighsInt; self.num_row];
        let mut slope_error = 0.0;
        let mut moves = |var: usize, step: f64| -> bool {
            if !self.is_col(var) || step.abs() <= kHighsTiny {
                return true;
            }
            if (if step > 0.0 { self.col_upper[var] } else { self.col_lower[var] }).abs() < kHighsInf {
                return false;
            }
            let mut spread = lp.col_cost_[var].abs();
            let entries = self.entries(var);
            for el in entries.clone() {
                let row = matrix.index_[el] as usize;
                spread += (matrix.value_[el] * self.multipliers[row]).abs();
                activity[row] += HighsCDouble::from(matrix.value_[el]) * step;
                size[row] += (matrix.value_[el] * step).abs();
                num_term[row] += 1;
            }
            slope_error += step.abs()
                * (HighsLpProofSum::reduced_cost_error(entries.len() as HighsInt, spread)
                    + if self.cost_errors.is_empty() { 0.0 } else { self.cost_errors[var] });
            true
        };
        let direction = if reduced_cost > 0.0 { -1.0 } else { 1.0 };
        if !moves(entry, direction) {
            return -1.0;
        }
        let back = -direction * self.sign(entry);
        for i in 0..self.num_row {
            if !self.left[i] && !moves(self.basic[i], back * column[i]) {
                return -1.0;
            }
        }
        for (k, &var) in self.entering.iter().enumerate() {
            if !moves(var, back * entered[k]) {
                return -1.0;
            }
        }
        for row in 0..self.num_row {
            let step = activity[row].to_f64();
            if step.abs() <= HighsLpProofSum::reduced_cost_error(num_term[row], size[row]) {
                continue;
            }
            // A nonbasic row stays where it is. If it moves, then the step of a column
            // was left out above, and a bound can stop that column
            if self.multipliers[row] != 0.0 && entry != self.num_col + row {
                return -1.0;
            }
            if (if step > 0.0 { lp.row_upper_[row] } else { lp.row_lower_[row] }).abs() < kHighsInf {
                return -1.0;
            }
        }
        slope_error
    }

    /// Whether the reduced cost has a finite bound on its side for sure. Most have one,
    /// and then its value is not needed
    fn is_bounded(&self, var: usize) -> bool {
        let has_lower = self.lower(var) > -kHighsInf;
        let has_upper = self.upper(var) < kHighsInf;
        if has_lower && has_upper {
            return true;
        }
        if !self.is_col(var) || !(has_lower || has_upper) {
            return false;
        }
        let lp = self.lp();
        let matrix = &lp.a_matrix_;
        let mut d = if self.ray { 0.0 } else { lp.col_cost_[var] };
        let mut spread = d.abs();
        let entries = self.entries(var);
        for el in entries.clone() {
            let term = matrix.value_[el] * self.multipliers[matrix.index_[el] as usize];
            d -= term;
            spread += term.abs();
        }
        // Twice the error, for the rests of the multipliers
        let error = 2.0 * HighsLpProofSum::reduced_cost_error(entries.len() as HighsInt, spread);
        if has_lower { d > error } else { d < -error }
    }

    fn has_stand_in(&self, var: usize) -> bool {
        self.stand_ins.iter().any(|s| s.var == var)
    }

    fn add_stand_in(&mut self, var: usize, reduced_cost: f64, largest: f64) {
        // Without two bounds a column can have a stand-in for each
        if let Some(s) = self.stand_ins.iter_mut().find(|s| s.var == var) {
            s.largest = smin(s.largest, largest);
        } else {
            let (lower, upper) =
                if self.is_col(var) { (self.col_lower[var], self.col_upper[var]) } else { (0.0, 0.0) };
            self.stand_ins.push(StandIn { var, largest, lower, upper });
        }
        // The reduced cost is zero but for errors, so its term is no gain
        let value = self.value(var);
        let stand_in = if reduced_cost > 0.0 { smin(value, 0.0) } else { smax(value, 0.0) };
        if !self.is_col(var) {
            self.row_values[var - self.num_col] = stand_in;
        } else if reduced_cost > 0.0 {
            self.col_lower[var] = stand_in;
        } else {
            self.col_upper[var] = stand_in;
        }
    }

    fn drop_stand_ins(&mut self) {
        let mut k = 0;
        while k != self.stand_ins.len() {
            let s = &self.stand_ins[k];
            let var = s.var;
            if self.reduced_cost(var).to_f64().abs() <= s.largest {
                k += 1;
                continue;
            }
            if var < self.num_col {
                self.col_lower[var] = s.lower;
                self.col_upper[var] = s.upper;
            } else {
                self.row_values[var - self.num_col] = kHighsInf;
            }
            self.stand_ins.swap_remove(k);
        }
    }

    /// The proof leaves out a multiplier on a side that is not there. This changes the
    /// reduced costs of the columns in the row, and a row that loses its value can have
    /// such a multiplier
    fn finish(mut self) -> Vec<f64> {
        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..self.num_row {
                if self.multipliers[i] == 0.0 && self.rest[i] == 0.0 {
                    continue;
                }
                let var = self.num_col + i;
                let side = if self.multipliers[i] > 0.0 { self.lower(var) } else { self.upper(var) };
                if self.multipliers[i] != 0.0 && side.abs() < kHighsInf {
                    continue;
                }
                self.multipliers[i] = 0.0;
                self.rest[i] = 0.0;
                changed = true;
            }
            let num_stand_in = self.stand_ins.len();
            self.drop_stand_ins();
            changed = changed || self.stand_ins.len() != num_stand_in;
        }
        self.rest
    }

    /// Ends when no variable costs more than max_loss, or when it can't go on
    fn exchange(&mut self, max_loss: f64, out_of_time: impl Fn() -> bool) {
        let num_var = self.num_col + self.num_row;
        // A variable that has left has a price that was accepted, unless its bound
        // turns out to be the infinite one
        let mut accepted = vec![false; num_var];
        let mut column = vec![0.0; self.num_row];
        for _ in 0..5 {
            let mut changed = false;
            for var in 0..num_var {
                if self.is_basic[var] || self.lower(var) == self.upper(var) {
                    continue;
                }
                if (accepted[var] || max_loss == f64::MAX) && self.is_bounded(var) {
                    continue;
                }
                let d = self.reduced_cost(var).to_f64();
                let bound = if d > 0.0 { self.lower(var) } else { self.upper(var) };
                // Nothing stops a variable with a stand-in, whatever it costs the proof
                if d == 0.0
                    || (bound.abs() < kHighsInf
                        && (accepted[var] || d * (self.value(var) - bound) <= max_loss || self.has_stand_in(var)))
                {
                    continue;
                }
                if d.abs() <= self.negligible(var) {
                    continue;
                }
                if self.entering.len() == kMaxExchanges || out_of_time() {
                    return;
                }
                let solved = if self.is_col(var) {
                    self.solver.get_reduced_column(var as HighsInt, &mut column, None, None)
                } else {
                    self.solver.get_basis_inverse_col((var - self.num_col) as HighsInt, &mut column, None, None)
                };
                if solved != HighsStatus::kOk {
                    return;
                }
                // In terms of the current basis
                let full_column = column.clone();
                let mut entered: Vec<f64> = self.leaving.iter().map(|&place| column[place]).collect();
                if !self.solve_entered(false, &mut entered) {
                    return;
                }
                for (&step, entered_column) in entered.iter().zip(&self.columns) {
                    for (entry, other) in column.iter_mut().zip(entered_column) {
                        *entry -= step * other;
                    }
                }
                // Take the basic variable whose bound costs least. One that violates
                // its bound even helps
                let mut least = kHighsInf;
                let mut best = None;
                let mut consider = |basic_var: usize, entry: f64, place: usize| {
                    if entry.abs() <= kHighsTiny {
                        return;
                    }
                    let step = -d * self.sign(var) / entry * self.sign(basic_var);
                    let limit = if step > 0.0 { self.lower(basic_var) } else { self.upper(basic_var) };
                    let loss = step * (self.value(basic_var) - limit);
                    if limit.abs() >= kHighsInf || !(loss < least) {
                        return;
                    }
                    least = loss;
                    best = Some(place);
                };
                for i in 0..self.num_row {
                    if !self.left[i] && self.infeasible != Some(i) {
                        consider(self.basic[i], column[i], i);
                    }
                }
                for (k, &entering) in self.entering.iter().enumerate() {
                    consider(entering, entered[k], self.num_row + k);
                }
                let Some(best) = best else {
                    let largest = if self.ray { -1.0 } else { self.free_slope(var, d, &column, &entered) };
                    if !(d.abs() <= largest) {
                        return;
                    }
                    self.add_stand_in(var, d, largest);
                    continue;
                };
                changed = true;
                let leaves = if best < self.num_row { self.basic[best] } else { self.entering[best - self.num_row] };
                self.is_basic[leaves] = false;
                accepted[leaves] = true;
                self.is_basic[var] = true;
                if best < self.num_row {
                    self.left[best] = true;
                    self.entering.push(var);
                    self.leaving.push(best);
                    self.columns.push(full_column);
                } else {
                    self.entering[best - self.num_row] = var;
                    self.columns[best - self.num_row] = full_column;
                }
                if !self.refine() {
                    return;
                }
                self.drop_stand_ins();
            }
            if !changed {
                break;
            }
        }
    }
}
