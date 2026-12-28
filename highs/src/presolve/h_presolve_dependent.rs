//! Port of `highs/presolve/HPresolveDependent.cpp`.
use super::h_presolve::HPresolve;
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::io::highs_io::{c_format_g, highs_int_to_plural, highs_log_user};
use crate::lp_data::h_const::{kHighsDebugLevelMin, kPresolveRuleDependentEquations, HighsLogType};
use crate::util::h_factor::{kBuildKernelReturnTimeout, HFactor};
use crate::util::h_factor_const::{kDefaultPivotThreshold, kDefaultPivotTolerance};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

impl HPresolve<'_> {
    pub(super) fn remove_dependent_equations(&mut self, stack: &mut HighsPostsolveStack) {
        if self.equations.is_empty() {
            return;
        }
        let on = self.start_rule(kPresolveRuleDependentEquations as HighsInt);
        // Factor [A | b] transposed. A dependency in A alone could hide an
        // inconsistent equation, so the right-hand side gets its own row.
        let lp = self.model();
        let n = self.equations.len();
        let capacity = self.a_value.len() - self.freeslots.len() + n;
        let mut matrix = HighsSparseMatrix {
            num_col_: n as HighsInt,
            num_row_: lp.num_col_ + 1,
            start_: vec![0; n + 1],
            index_: Vec::with_capacity(capacity),
            value_: Vec::with_capacity(capacity),
            ..Default::default()
        };
        let mut rows = Vec::with_capacity(n);
        let mut in_equation = vec![false; lp.num_col_ as usize];
        for &(_, row) in &self.equations {
            rows.push(row);
            for nz in self.get_row_vector(row) {
                in_equation[nz.index() as usize] = true;
                matrix.index_.push(nz.index());
                matrix.value_.push(nz.value());
            }
            if lp.row_lower_[row] != 0. {
                matrix.index_.push(lp.num_col_);
                matrix.value_.push(lp.row_lower_[row]);
            }
            matrix.start_[rows.len()] = matrix.value_.len() as HighsInt;
        }

        let plural = |i: HighsInt| highs_int_to_plural(i, false);
        let silent = self.silent_log();
        if !silent {
            let num_variables = in_equation.iter().filter(|&&used| used).count() as HighsInt;
            let (num_equations, num_nz) = (matrix.num_col_, matrix.value_.len() as HighsInt);
            highs_log_user(
                &self.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Considering dependency of {} equation{} in {} variable{} with {} nonzero{}\n",
                    num_equations,
                    plural(num_equations),
                    num_variables,
                    plural(num_variables),
                    num_nz,
                    plural(num_nz)
                ),
            );
        }
        let mut columns: Vec<_> = (0..matrix.num_col_).collect();
        let mut factor = HFactor::default();
        factor.setup(
            &matrix,
            matrix.num_col_,
            kDefaultPivotThreshold,
            kDefaultPivotTolerance,
            kHighsDebugLevelMin,
            None,
        );
        let time_limit = self.options.time_limit;
        let time_limit = (0.01 * time_limit).clamp(1., 100.);
        factor.set_time_limit(time_limit);
        let start_time = self.read_timer();
        let deficiency = factor.build(&matrix, &mut columns, None);
        let time_taken = self.read_timer() - start_time;
        if deficiency == kBuildKernelReturnTimeout {
            if !silent {
                highs_log_user(
                    &self.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "   Dependent equations search terminated after {}s due to expected time exceeding limit\n",
                        c_format_g(time_taken, 3)
                    ),
                );
            }
        } else {
            let pct_off_timeout = 1e2 * (time_taken - time_limit).abs() / time_limit;
            if !silent && pct_off_timeout < 1.0 {
                highs_log_user(
                    &self.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "   Dependent equations search finished within {pct_off_timeout:.2}% of limit of \
                         {time_limit:.2}s: risk of non-deterministic behaviour if solve is repeated\n"
                    ),
                );
            }
            let mut num_removed_row = 0;
            let mut num_removed_nz = 0;
            for &col in &factor.var_with_no_pivot[..deficiency as usize] {
                if col >= 0 {
                    let row = rows[col as usize];
                    num_removed_row += 1;
                    num_removed_nz += self.rowsize[row];
                    stack.redundant_row(row as HighsInt);
                    self.remove_row(row);
                }
            }
            if !silent {
                highs_log_user(
                    &self.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Dependent equations search removed {} equation{} and {} nonzero{}\n",
                        num_removed_row,
                        plural(num_removed_row),
                        num_removed_nz,
                        plural(num_removed_nz)
                    ),
                );
            }
        }
        self.stop_rule(kPresolveRuleDependentEquations as HighsInt, on);
    }
}
