//! Port of `highs/mip/feasibilityjump.hh` (namespace `external_feasibilityjump`).
//!
//! The logging of the C++ (`highsLogDev`) only prints; it is kept as calls to
//! `logging`, which do nothing until the io area's log functions are wired in.

use crate::util::highs_integers::QuickRound;
use crate::mip::highs_node_sure::{Sure, SureMut};
use crate::util::std_algo::{self, Mt19937};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowType {
    Equal,
    Lte,
    Gte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarType {
    Continuous,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackControlFlow {
    Terminate,
    Continue,
}

/// `FJStatus`: `solution` is the C++ `double*`, `None` for `nullptr`.
pub struct FJStatus<'a> {
    pub total_effort: usize,
    pub effort_since_last_improvement: usize,
    pub num_vars: i32,
    pub solution_objective_value: f64,
    pub solution: Option<&'a [f64]>,
}

/// `std::max(a, b)`: `(a < b) ? b : a`.
#[inline]
fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// Measures if two doubles are equal within a tolerance
#[inline]
fn eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol
}

#[derive(Clone, Copy, Debug)]
pub struct IdxCoeff {
    pub idx: u32,
    pub coeff: f64,
}

#[derive(Clone, Debug)]
pub struct Var {
    pub vartype: VarType,
    pub lb: f64,
    pub ub: f64,
    pub objective_coeff: f64,
    pub coeffs: Vec<IdxCoeff>,
}

#[derive(Clone, Debug)]
pub struct Constraint {
    pub sense: RowType,
    pub rhs: f64,
    pub coeffs: Vec<IdxCoeff>,
    pub weight: f64,
    pub incumbent_lhs: f64,
    pub violated_idx: i32,
}

/// The violation of a constraint of the given sense by an LHS value
#[inline(always)]
fn violation(sense: RowType, lhs: f64, rhs: f64) -> f64 {
    match sense {
        RowType::Equal => (lhs - rhs).abs(),
        RowType::Lte => std_max(0., lhs - rhs),
        RowType::Gte => std_max(0., rhs - lhs),
    }
}

impl Constraint {
    // Computes the constraint's contribution to the feasibility score:
    // If the constraint is satisfied by the given LHS value, returns 0.
    // If the constraint is violated by the given LHS value, returns -|lhs-rhs|.
    #[inline]
    pub fn score(&self, lhs: f64) -> f64 {
        -violation(self.sense, lhs, self.rhs)
    }

    // score(new_lhs) - score(old_lhs)
    #[inline]
    pub fn score_change(&self, old_lhs: f64, new_lhs: f64) -> f64 {
        violation(self.sense, old_lhs, self.rhs) - violation(self.sense, new_lhs, self.rhs)
    }
}

// A potential new value for a variable, including its score.
#[derive(Clone, Copy, Debug, Default)]
pub struct Move {
    pub value: f64,
    pub score: f64,
}

impl Move {
    pub fn undef() -> Move {
        Move { value: f64::NAN, score: -f64::INFINITY }
    }
}

// Represents a modification of the LHS in a constraint. It is used to update
// the score of the moves of the constraint's other variables.
#[derive(Clone, Copy, Debug)]
pub struct LhsModification {
    pub constraint_idx: u32,
    pub old_lhs: f64,
    pub new_lhs: f64,
}

// Stores the MIP problem, an incumbent assignment, and the set of constraints
// that are violated in the current incumbent assignment. This set is maintained
// when changes are given to the incumbent assignment using `set_value`.
//
// Only add_var() and add_constraint() change what follows, so that it holds
// between any two calls: the variables of a constraint are below vars.len(),
// the constraints of a variable below constraints.len(), and
// incumbent_assignment has a value for each variable.
pub struct Problem {
    equality_tolerance: f64,
    violation_tolerance: f64,
    vars: Vec<Var>,
    constraints: Vec<Constraint>,
    incumbent_assignment: Vec<f64>,
    pub violated_constraints: Vec<u32>,
    pub used_relax_continuous: bool,

    pub n_nonzeros: usize,
    pub incumbent_objective: f64,
}

impl Problem {
    pub fn new(equality_tolerance: f64, violation_tolerance: f64) -> Problem {
        Problem {
            equality_tolerance,
            violation_tolerance,
            vars: Vec::new(),
            constraints: Vec::new(),
            incumbent_assignment: Vec::new(),
            violated_constraints: Vec::new(),
            used_relax_continuous: false,
            n_nonzeros: 0,
            incumbent_objective: f64::NAN,
        }
    }

    pub fn add_var(&mut self, vartype: VarType, lb: f64, ub: f64, obj_coeff: f64) -> i32 {
        let idx = self.vars.len();
        self.vars.push(Var { vartype, lb, ub, objective_coeff: obj_coeff, coeffs: Vec::new() });
        self.incumbent_assignment.push(lb);
        idx as i32
    }

    pub fn add_constraint(
        &mut self,
        sense: RowType,
        mut rhs: f64,
        num_coeffs: i32,
        row_var_idxs: &[i32],
        row_coeffs: &[f64],
        relax_continuous: i32,
    ) -> i32 {
        let n = num_coeffs as usize;
        if relax_continuous != 0 {
            self.used_relax_continuous = true;
        }

        // If we are relaxing continuous variables, an equality needs to be split
        // into Gte and Lte.
        if relax_continuous > 0 && sense == RowType::Equal {
            if row_var_idxs[..n]
                .iter()
                .any(|&var_idx| self.vars[var_idx as usize].vartype == VarType::Continuous)
            {
                self.add_constraint(RowType::Gte, rhs, num_coeffs, row_var_idxs, row_coeffs, relax_continuous);
                self.add_constraint(RowType::Lte, rhs, num_coeffs, row_var_idxs, row_coeffs, relax_continuous);
                return i32::MAX;
            }
        }

        let mut coeffs: Vec<IdxCoeff> = Vec::new();
        for i in 0..n {
            let var = &self.vars[row_var_idxs[i] as usize];
            if relax_continuous > 0 && var.vartype == VarType::Continuous {
                if sense == RowType::Lte {
                    if row_coeffs[i] >= 0. {
                        rhs -= row_coeffs[i] * var.lb;
                    } else {
                        rhs -= row_coeffs[i] * var.ub;
                    }
                } else if sense == RowType::Gte {
                    if row_coeffs[i] >= 0. {
                        rhs -= row_coeffs[i] * var.ub;
                    } else {
                        rhs -= row_coeffs[i] * var.lb;
                    }
                } else {
                    return i32::MIN;
                }
            } else {
                coeffs.push(IdxCoeff { idx: row_var_idxs[i] as u32, coeff: row_coeffs[i] });
            }
        }

        if coeffs.is_empty() {
            let ok = if sense == RowType::Lte {
                0. <= rhs + self.equality_tolerance
            } else if sense == RowType::Gte {
                0. + self.equality_tolerance >= rhs
            } else {
                eq(0., rhs, self.equality_tolerance)
            };

            return if ok { i32::MAX } else { i32::MIN };
        }

        let new_constraint_idx = self.constraints.len() as i32;
        for c in &coeffs {
            self.vars[c.idx as usize]
                .coeffs
                .push(IdxCoeff { idx: new_constraint_idx as u32, coeff: c.coeff });
        }

        self.n_nonzeros += coeffs.len();
        self.constraints.push(Constraint {
            sense,
            rhs,
            coeffs,
            weight: 1.0,
            incumbent_lhs: f64::NAN,
            violated_idx: -1,
        });
        new_constraint_idx
    }

    pub fn reset_incumbent(&mut self, initial_values: Option<&[f64]>) {
        // Set the initial values, if given.
        if let Some(initial_values) = initial_values {
            for i in 0..self.vars.len() {
                self.incumbent_assignment[i] = initial_values[i];
            }
        }

        // Reset the incumbent objective.
        self.incumbent_objective = 0.;
        for i in 0..self.vars.len() {
            self.incumbent_objective += self.vars[i].objective_coeff * self.incumbent_assignment[i];
        }

        // Reset the constraint LHSs and the violatedConstraints list.
        self.violated_constraints.clear();
        for c_idx in 0..self.constraints.len() {
            let cstr = &mut self.constraints[c_idx];

            cstr.incumbent_lhs = 0.0;
            for vc in &cstr.coeffs {
                cstr.incumbent_lhs += vc.coeff * self.incumbent_assignment[vc.idx as usize];
            }

            if cstr.score(cstr.incumbent_lhs) < -self.violation_tolerance {
                cstr.violated_idx = self.violated_constraints.len() as i32;
                self.violated_constraints.push(c_idx as u32);
            } else {
                cstr.violated_idx = -1;
            }
        }
    }

    // Updates a variable assignment for `var_idx` to `new_value`.
    // Takes a function parameter f that receives a LhsModification
    // for every variable/constraint combination (except for `var_idx` itself)
    // where the LHS of the constraint has changed. `f` also sees the problem as
    // it is at that point, as the C++ callback reads it.
    pub fn set_value(
        &mut self,
        var_idx: u32,
        new_value: f64,
        mut f: impl FnMut(&Problem, LhsModification),
    ) -> usize {
        let mut dt: usize = 0;
        let v = var_idx as usize;
        let old_value = self.incumbent_assignment[v];
        let delta = new_value - old_value;
        self.incumbent_assignment[v] = new_value;
        self.incumbent_objective += self.vars[v].objective_coeff * delta;

        // Update the LHSs of all involved constraints.
        for j in 0..self.vars[v].coeffs.len() {
            let cstr_coeff = self.vars[v].coeffs[j];
            let ci = cstr_coeff.idx as usize;
            let old_lhs = self.constraints[ci].incumbent_lhs;
            let new_lhs = old_lhs + cstr_coeff.coeff * delta;
            self.constraints[ci].incumbent_lhs = new_lhs;

            // Add/remove from the violatedConstraints list.
            let is_violated = self.constraints[ci].score(new_lhs) < -self.violation_tolerance;
            if is_violated != (self.constraints[ci].violated_idx != -1) {
                if is_violated {
                    // Became violated.
                    self.constraints[ci].violated_idx = self.violated_constraints.len() as i32;
                    self.violated_constraints.push(cstr_coeff.idx);
                } else {
                    // Became satisfied.
                    let last_violated_idx = self.violated_constraints.len() - 1;
                    let last_constraint_idx = self.violated_constraints[last_violated_idx];
                    let this_violated_idx = self.constraints[ci].violated_idx;
                    self.violated_constraints.swap(this_violated_idx as usize, last_violated_idx);
                    self.constraints[last_constraint_idx as usize].violated_idx = this_violated_idx;
                    self.constraints[ci].violated_idx = -1;
                    self.violated_constraints.pop();
                }
            }

            // Now, report the changes in LHS for other variables.
            dt += self.constraints[ci].coeffs.len();
            f(self, LhsModification { constraint_idx: cstr_coeff.idx, old_lhs, new_lhs });
        }

        dt
    }
}

/// `modifyMoves`: updates the moves of all variables of a constraint but
/// `var_idx` when its LHS changes. What does not depend on the variable is read
/// before the loop.
#[inline(always)]
#[allow(unsafe_code)]
fn modify_moves(
    problem: &Problem,
    moves: &mut [Move],
    good_vars_set: &mut Vec<u32>,
    good_vars_set_idx: &mut [i32],
    m: LhsModification,
    var_idx: u32,
    sense: RowType,
) {
    let constraint = &problem.constraints[m.constraint_idx as usize];
    let weight = constraint.weight;
    let rhs = constraint.rhs;
    let old_violation = violation(sense, m.old_lhs, rhs);
    let new_violation = violation(sense, m.new_lhs, rhs);
    let num_vars = problem.vars.len();
    assert!([problem.incumbent_assignment.len(), moves.len(), good_vars_set_idx.len()] == [num_vars; 3]);
    // SAFETY: the variables of a constraint are below vars.len(), see Problem
    let (assignment, mut moves_, mut set_idx) = unsafe {
        (
            Sure::<usize, _>::new(&problem.incumbent_assignment), SureMut::<usize, _>::new(moves),
            SureMut::<usize, _>::new(good_vars_set_idx),
        )
    };
    for cell in &constraint.coeffs {
        if cell.idx == var_idx {
            continue;
        }
        let v = cell.idx as usize;
        let mv = &mut moves_[v];
        let shift = cell.coeff * (mv.value - assignment[v]);
        let old_term = weight * (old_violation - violation(sense, m.old_lhs + shift, rhs));
        let new_term = weight * (new_violation - violation(sense, m.new_lhs + shift, rhs));
        mv.score += new_term - old_term;
        let is_good = mv.score > 0.;
        if is_good == (set_idx[v] == -1) {
            update_good_moves(is_good, good_vars_set, &mut set_idx, cell.idx);
        }
    }
}

// Stores current moves and computes updated jump values for
// the "Jump" move type.
pub struct JumpMove {
    equality_tolerance: f64,
    pub moves: Vec<Move>,
    best_shift_buffer: Vec<(f64, f64)>,
}

impl JumpMove {
    pub fn new(equality_tolerance: f64) -> JumpMove {
        JumpMove { equality_tolerance, moves: Vec::new(), best_shift_buffer: Vec::new() }
    }

    pub fn init(&mut self, problem: &Problem) {
        self.moves.resize(problem.vars.len(), Move::default());
    }

    #[allow(unsafe_code)]
    pub fn update_value(&mut self, problem: &Problem, var_idx: u32) {
        let var = &problem.vars[var_idx as usize];
        let var_incumbent_value = problem.incumbent_assignment[var_idx as usize];
        let lower = var.lb; // can be -inf!
        let upper = var.ub;
        let is_integer = var.vartype == VarType::Integer;
        let tol = self.equality_tolerance;

        // The slope of the weighted violation at the lower bound
        let mut current_slope = 0.0;

        // Every shift added for a row is strictly between the bounds, so the bounds
        // are the first and the last entry, and only the shifts need sorting
        let buffer = &mut self.best_shift_buffer;
        buffer.clear();
        if lower.is_finite() {
            buffer.push((lower, 0.0));
        }
        let first_shift = buffer.len();

        // SAFETY: the constraints of a variable are below constraints.len(), see Problem
        let constraints = unsafe { Sure::<usize, _>::new(&problem.constraints) };
        for cell in &var.coeffs {
            let constraint = &constraints[cell.idx as usize];
            let weight = constraint.weight;
            // The value of the variable at which the constraint holds with equality
            let residual_incumbent = constraint.incumbent_lhs - cell.coeff * var_incumbent_value;
            let shift = (1.0 / cell.coeff) * (constraint.rhs - residual_incumbent);

            // The constraint is violated below the shift
            let valid_from = |current_slope: &mut f64, buffer: &mut Vec<(f64, f64)>| {
                let value = if is_integer { (shift - tol).quick_ceil() } else { shift };
                if value > lower {
                    *current_slope -= weight;
                    if value < upper {
                        buffer.push((value, weight));
                    }
                }
            };
            // The constraint is violated above the shift
            let valid_up_to = |current_slope: &mut f64, buffer: &mut Vec<(f64, f64)>| {
                let value = if is_integer { (shift + tol).quick_floor() } else { shift };
                if value <= lower {
                    *current_slope += weight;
                } else if value < upper {
                    buffer.push((value, weight));
                }
            };

            let is_negative = cell.coeff < 0.;
            if constraint.sense != RowType::Gte {
                if is_negative {
                    valid_from(&mut current_slope, buffer);
                } else {
                    valid_up_to(&mut current_slope, buffer);
                }
            }
            if constraint.sense != RowType::Lte {
                if is_negative {
                    valid_up_to(&mut current_slope, buffer);
                } else {
                    valid_from(&mut current_slope, buffer);
                }
            }
        }

        if buffer.len() - first_shift > 1 {
            std_algo::sort(&mut buffer[first_shift..]);
        }
        if upper.is_finite() {
            buffer.push((upper, 0.0));
        }

        // We only care about relative scores, so can pick an arbitrary start level
        let mut current_score = 0.0;
        let mut current_value = if buffer.is_empty() { var_incumbent_value } else { buffer[0].0 };

        let mut best_score = current_score;
        let mut best_value = current_value;

        for item in buffer.iter() {
            current_score += (item.0 - current_value) * current_slope;
            current_slope += item.1;
            current_value = item.0;

            if eq(best_value, var_incumbent_value, tol)
                || (!eq(current_value, var_incumbent_value, tol) && current_score < best_score)
            {
                // Different to everywhere else (!)
                // Here the score represents infeasibility (not improvement)
                // Hence the minimization
                best_score = current_score;
                best_value = current_value;
            }

            // Slope is always increasing, so if we have a valid value, we can quit
            // as soon as the slope turns nonnegative, since we must already have
            // visited the minimum.
            if !eq(best_value, var_incumbent_value, tol) && current_slope >= 0. {
                break;
            }
        }

        self.moves[var_idx as usize].value = best_value;
    }
}

/// `bestMove`: the best of the variable's moves (one move type, the jump).
#[inline]
fn best_move(moves: &[Move], var_idx: u32) -> Move {
    let mut best = Move::undef();
    let m = moves[var_idx as usize];
    if m.score > best.score {
        best = m;
    }
    best
}

/// `is_good`: whether the variable's best move has a positive score
#[inline]
fn update_good_moves(
    is_good: bool,
    good_vars_set: &mut Vec<u32>,
    good_vars_set_idx: &mut SureMut<'_, usize, i32>,
    var_idx: u32,
) {
    let v = var_idx as usize;
    if is_good && good_vars_set_idx[v] == -1 {
        // Became good, add to good set.
        good_vars_set_idx[v] = good_vars_set.len() as i32;
        good_vars_set.push(var_idx);
    } else if !is_good && good_vars_set_idx[v] != -1 {
        // Became bad, remove from good set.
        let last_set_idx = good_vars_set.len() - 1;
        let last_var_idx = good_vars_set[last_set_idx];
        let this_set_idx = good_vars_set_idx[v];
        good_vars_set.swap(this_set_idx as usize, last_set_idx);
        good_vars_set_idx[last_var_idx as usize] = this_set_idx;
        good_vars_set_idx[v] = -1;
        good_vars_set.pop();
    }
}

pub struct FeasibilityJumpSolver {
    problem: Problem,
    jump_move: JumpMove,

    good_vars_set: Vec<u32>,
    good_vars_set_idx: Vec<i32>,

    rng: Mt19937,

    best_objective: f64,
    objective_weight: f64,
    best_violation_score: usize,
    effort_at_last_callback: usize,
    effort_at_last_improvement: usize,
    effort_at_last_logging: usize,
    total_effort: usize,

    weight_update_decay: f64,
    weight_update_increment: f64,

    n_bumps: usize,

    need_logging_header: bool,

    /// The effort between two calls of the callback, without a new solution
    pub callback_effort: usize,
}

// The probability of choosing a random positive-score variable.
const randomVarProbability: f64 = 0.001;

// The probability of choosing a variable using a random constraint's
// non-zero coefficient after updating weights.
const randomCellProbability: f64 = 0.01;

// The number of moves to evaluate, if there are many positive-score
// variables available.
const maxMovesToEvaluate: usize = 25;

const kLoggingFrequency: i32 = 100000; // Originally 100000
const kLoggingHeaderFrequency: i32 = 50;
const kMinEffortToLogging: usize = 500 * kLoggingFrequency as usize;
const kMinRelativeObjectiveImprovement: f64 = 1e-4;

impl FeasibilityJumpSolver {
    /// The C++ defaults: `seed = 0`, `equalityTolerance = 1e-5`,
    /// `violationTolerance = 1e-5`, `weightUpdateDecay = 1.0`.
    pub fn new(
        seed: i32,
        equality_tolerance: f64,
        violation_tolerance: f64,
        weight_update_decay: f64,
    ) -> FeasibilityJumpSolver {
        FeasibilityJumpSolver {
            problem: Problem::new(equality_tolerance, violation_tolerance),
            jump_move: JumpMove::new(equality_tolerance),
            good_vars_set: Vec::new(),
            good_vars_set_idx: Vec::new(),
            // std::mt19937(int seed): the seed converts to the unsigned result_type
            rng: Mt19937::new(seed as u32),
            best_objective: f64::INFINITY,
            objective_weight: 0.0,
            best_violation_score: usize::MAX,
            effort_at_last_callback: 0,
            effort_at_last_improvement: 0,
            effort_at_last_logging: 0,
            total_effort: 0,
            weight_update_decay,
            weight_update_increment: 1.0,
            n_bumps: 0,
            need_logging_header: true,
            callback_effort: 500000,
        }
    }

    pub fn add_var(&mut self, vartype: VarType, lb: f64, ub: f64, obj_coeff: f64) -> i32 {
        self.good_vars_set_idx.push(-1);
        self.problem.add_var(vartype, lb, ub, obj_coeff)
    }

    pub fn add_constraint(
        &mut self,
        sense: RowType,
        rhs: f64,
        num_coeffs: i32,
        row_var_idxs: &[i32],
        row_coeffs: &[f64],
        relax_continuous: i32,
    ) -> i32 {
        self.problem.add_constraint(sense, rhs, num_coeffs, row_var_idxs, row_coeffs, relax_continuous)
    }

    pub fn solve(
        &mut self,
        initial_values: Option<&[f64]>,
        callback: &mut dyn FnMut(FJStatus) -> CallbackControlFlow,
    ) -> i32 {
        // highsLogDev(kInfo, "starting solve. weightUpdateDecay=%g, relaxContinuous=%d")

        self.init(initial_values);

        self.effort_at_last_logging = kMinEffortToLogging.wrapping_neg(); // Enabling step=0 logging
        let mut num_logging_lines_since_header = 0;
        let mut step: i32 = 0;
        while step < i32::MAX {
            if self.user_terminate(callback, false) {
                break;
            }

            if step % kLoggingFrequency == 0
                && self.total_effort > self.effort_at_last_logging.wrapping_add(kMinEffortToLogging)
            {
                if self.need_logging_header {
                    self.logging(0, true);
                    num_logging_lines_since_header = 0;
                }
                self.logging(step, false);
                num_logging_lines_since_header += 1;
                self.need_logging_header = num_logging_lines_since_header == kLoggingHeaderFrequency;
            }

            if self.problem.violated_constraints.len() < self.best_violation_score {
                self.effort_at_last_improvement = self.total_effort;
                self.best_violation_score = self.problem.violated_constraints.len();
            }

            if self.problem.violated_constraints.is_empty()
                && self.problem.incumbent_objective < self.best_objective
            {
                let relative_objective_improvement = (self.best_objective
                    - self.problem.incumbent_objective)
                    / std_max(1.0, self.problem.incumbent_objective.abs());
                if relative_objective_improvement > kMinRelativeObjectiveImprovement {
                    self.effort_at_last_improvement = self.total_effort;
                    self.best_objective = self.problem.incumbent_objective;
                    if self.user_terminate(callback, true) {
                        break;
                    }
                    // Repeat the header in case user callback logs new solution
                    self.need_logging_header = true;
                }
            }

            if self.problem.vars.is_empty() {
                break;
            }

            let var = self.select_variable();
            if var == u32::MAX {
                break;
            }
            self.do_variable_move(var);
            step += 1;
        }

        0
    }

    fn logging(&mut self, _step: i32, header: bool) {
        // highsLogDev(kDetailed, ...): the header, or step, violations, good,
        // bumps, effort, effort per step and objective
        if !header {
            self.effort_at_last_logging = self.total_effort;
        }
    }

    fn init(&mut self, initial_values: Option<&[f64]>) {
        self.problem.reset_incumbent(initial_values);
        self.jump_move.init(&self.problem);
        self.total_effort += self.problem.n_nonzeros;

        // Reset the variable scores.
        self.good_vars_set.clear();
        for i in 0..self.problem.vars.len() {
            self.reset_moves(i as u32);
        }
    }

    /// `rng()`: an mt19937 draw, which the C++ reduces modulo a `size_t`.
    #[inline]
    fn rng_mod(&mut self, n: usize) -> usize {
        (self.rng.next_u32() as usize) % n
    }

    fn select_variable(&mut self) -> u32 {
        if !self.good_vars_set.is_empty() {
            if std_algo::uniform_real_distribution(0., 1., &mut self.rng) < randomVarProbability {
                let i = self.rng_mod(self.good_vars_set.len());
                return self.good_vars_set[i];
            }

            let sample_size = maxMovesToEvaluate.min(self.good_vars_set.len());
            self.total_effort += sample_size;

            let mut best_score = -f64::INFINITY;
            let mut best_var = u32::MAX;
            for _ in 0..sample_size {
                let setidx = self.rng_mod(self.good_vars_set.len());
                let var_idx = self.good_vars_set[setidx];
                let mv = best_move(&self.jump_move.moves, var_idx);
                if mv.score > best_score {
                    best_score = mv.score;
                    best_var = var_idx;
                }
            }
            return best_var;
        }

        // Local minimum, update weights.
        self.update_weights();

        if !self.problem.violated_constraints.is_empty() {
            let i = self.rng_mod(self.problem.violated_constraints.len());
            let cstr_idx = self.problem.violated_constraints[i] as usize;

            if std_algo::uniform_real_distribution(0., 1., &mut self.rng) < randomCellProbability {
                let n = self.problem.constraints[cstr_idx].coeffs.len();
                let j = self.rng_mod(n);
                return self.problem.constraints[cstr_idx].coeffs[j].idx;
            }

            let mut best_score = -f64::INFINITY;
            let mut best_var_idx = u32::MAX;

            for cell in &self.problem.constraints[cstr_idx].coeffs {
                let mv = best_move(&self.jump_move.moves, cell.idx);
                if mv.score > best_score {
                    best_score = mv.score;
                    best_var_idx = cell.idx;
                }
            }
            return best_var_idx;
        }

        // Fallback to random choice.
        self.rng_mod(self.problem.vars.len()) as u32
    }

    #[allow(unsafe_code)]
    fn update_weights(&mut self) {
        // highsLogDev(kVerbose, "Reached a local minimum.")
        self.n_bumps += 1;
        let mut rescale_all_weights = false;
        let mut dt: usize = 0;

        let problem = &mut self.problem;
        let moves = &mut self.jump_move.moves;
        if problem.violated_constraints.is_empty() {
            self.objective_weight += self.weight_update_increment;
            if self.objective_weight > 1.0e20 {
                rescale_all_weights = true;
            }

            dt += problem.vars.len();
            for var_idx in 0..problem.vars.len() {
                let mv = &mut moves[var_idx];
                // -= to align objective minimization with score maximization
                mv.score -= self.weight_update_increment
                    * problem.vars[var_idx].objective_coeff
                    * (mv.value - problem.incumbent_assignment[var_idx]);
            }
        } else {
            let num_vars = problem.vars.len();
            assert!([problem.incumbent_assignment.len(), moves.len(), self.good_vars_set_idx.len()] == [num_vars; 3]);
            // SAFETY: the variables of a constraint are below vars.len(), see Problem
            let (assignment, mut moves, mut set_idx) = unsafe {
                (
                    Sure::<usize, _>::new(&problem.incumbent_assignment), SureMut::<usize, _>::new(moves),
                    SureMut::<usize, _>::new(&mut self.good_vars_set_idx),
                )
            };
            for vi in 0..problem.violated_constraints.len() {
                let c_idx = problem.violated_constraints[vi] as usize;
                let constraint = &mut problem.constraints[c_idx];
                constraint.weight += self.weight_update_increment;
                if constraint.weight > 1.0e20 {
                    rescale_all_weights = true;
                }

                let constraint = &problem.constraints[c_idx];
                dt += constraint.coeffs.len();
                let old_score = constraint.score(constraint.incumbent_lhs);
                for cell in &constraint.coeffs {
                    let mv = &mut moves[cell.idx as usize];
                    let candidate_lhs = constraint.incumbent_lhs
                        + cell.coeff * (mv.value - assignment[cell.idx as usize]);
                    mv.score += self.weight_update_increment * (constraint.score(candidate_lhs) - old_score);

                    let is_good = mv.score > 0.;
                    update_good_moves(is_good, &mut self.good_vars_set, &mut set_idx, cell.idx);
                }
            }
        }

        self.weight_update_increment /= self.weight_update_decay;
        if rescale_all_weights {
            self.weight_update_increment *= 1.0e-20;
            self.objective_weight *= 1.0e-20;

            for c in &mut self.problem.constraints {
                c.weight *= 1.0e-20;
            }
            dt += self.problem.constraints.len();

            for i in 0..self.problem.vars.len() {
                self.reset_moves(i as u32);
            }
        }

        self.total_effort += dt;
    }

    fn do_variable_move(&mut self, var_idx: u32) {
        // First, we get the best move for the variable;
        let m = best_move(&self.jump_move.moves, var_idx);
        let new_value = m.value;

        // Update the incumbent solution.
        let moves = &mut self.jump_move.moves;
        let good_vars_set = &mut self.good_vars_set;
        let good_vars_set_idx = &mut self.good_vars_set_idx;
        self.total_effort += self.problem.set_value(var_idx, new_value, |problem, md| {
            // one copy of the loop for each sense
            match problem.constraints[md.constraint_idx as usize].sense {
                RowType::Equal => modify_moves(problem, moves, good_vars_set, good_vars_set_idx, md, var_idx, RowType::Equal),
                RowType::Lte => modify_moves(problem, moves, good_vars_set, good_vars_set_idx, md, var_idx, RowType::Lte),
                RowType::Gte => modify_moves(problem, moves, good_vars_set, good_vars_set_idx, md, var_idx, RowType::Gte),
            }
        });

        self.reset_moves(var_idx);
    }

    #[allow(unsafe_code)]
    fn reset_moves(&mut self, var_idx: u32) {
        let v = var_idx as usize;
        self.total_effort += self.problem.vars[v].coeffs.len();
        self.jump_move.update_value(&self.problem, var_idx);

        let problem = &self.problem;
        let mv = &mut self.jump_move.moves[v];
        mv.score = 0.0;
        // -= to align objective minimization with score maximization
        mv.score -= self.objective_weight
            * problem.vars[v].objective_coeff
            * (mv.value - problem.incumbent_assignment[v]);

        let delta = mv.value - problem.incumbent_assignment[v];
        // SAFETY: the constraints of a variable are below constraints.len(), see Problem
        let constraints = unsafe { Sure::<usize, _>::new(&problem.constraints) };
        for cell in &problem.vars[v].coeffs {
            let constraint = &constraints[cell.idx as usize];
            mv.score += constraint.weight
                * constraint.score_change(constraint.incumbent_lhs, constraint.incumbent_lhs + cell.coeff * delta);
        }

        let is_good = mv.score > 0.;
        assert!(self.good_vars_set_idx.len() == problem.vars.len());
        // SAFETY: var_idx has been checked above, and those in the set are variables
        let mut set_idx = unsafe { SureMut::new(&mut self.good_vars_set_idx) };
        update_good_moves(is_good, &mut self.good_vars_set, &mut set_idx, var_idx);
    }

    /// `user_terminate(callback, solution)`: `with_solution` stands for a
    /// solution pointer that is `problem.incumbentAssignment.data()`.
    fn user_terminate(
        &mut self,
        callback: &mut dyn FnMut(FJStatus) -> CallbackControlFlow,
        with_solution: bool,
    ) -> bool {
        if with_solution || self.total_effort - self.effort_at_last_callback > self.callback_effort {
            // highsLogDev(kVerbose, "calling user termination.")
            self.effort_at_last_callback = self.total_effort;

            let status = FJStatus {
                total_effort: self.total_effort,
                effort_since_last_improvement: self.total_effort - self.effort_at_last_improvement,
                solution: if with_solution { Some(&self.problem.incumbent_assignment) } else { None },
                num_vars: self.problem.vars.len() as i32,
                solution_objective_value: self.problem.incumbent_objective,
            };

            let result = callback(status);
            if result == CallbackControlFlow::Terminate {
                // highsLogDev(kVerbose, "quitting.")
                return true;
            }
        }
        false
    }
}
