//! Port of `highs/presolve/HPresolveProbingUtil.cpp`.
use crate::util::highs_integers::QuickRound;
use super::h_presolve::{checked, HPresolve, Result};
use super::h_presolve_errors::K_COEFFICIENT_ERROR;
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

impl HPresolve<'_> {
    pub(super) fn prepare_probing(&mut self, stack: &mut HighsPostsolveStack, first: &mut bool) -> Result {
        *first = !self.input.solver().mipdata().cliques_extracted;
        if *first {
            checked!(self.normalise_clique_rows(stack));
        }
        self.shrink_problem(stack);
        self.to_csc();
        if !self.ok_from_csc() {
            return Result::kOutOfMemory;
        }
        let data = self.input.solver_mut().mipdata_mut();
        data.cliquetable
            .set_max_entries((self.a_value.len() - self.freeslots.len()) as HighsInt);
        let huge = self.primal_feastol / kHighsTiny;
        for c in 0..self.colsize.len() {
            if self.impl_col_lower[c].abs() <= huge && self.impl_col_lower[c] > self.model().col_lower_[c] {
                let value_error = self.implied_bound_error(self.col_lower_source[c], c as HighsInt);
                checked!(self.change_col_lower(c, self.impl_col_lower[c], 0.0, value_error));
            }
            if self.impl_col_upper[c].abs() <= huge && self.impl_col_upper[c] < self.model().col_upper_[c] {
                let value_error = self.implied_bound_error(self.col_upper_source[c], c as HighsInt);
                checked!(self.change_col_upper(c, self.impl_col_upper[c], 0.0, value_error));
            }
        }
        // prepare for domain propagation
        self.pass_on_row_errors();
        for p in 0..self.a_value.len() {
            if self.a_value[p] != 0.0 {
                self.pass_on_bound_error(self.a_row[p] as usize, self.a_col[p] as usize, self.a_value[p]);
            }
        }
        let offset = self.model().offset_;
        self.input.solver_mut().setup_domain_propagation();
        let data = self.input.solver_mut().mipdata_mut();
        data.propagate_global();
        if data.get_domain().infeasible() {
            return Result::kPrimalInfeasible;
        }
        if *first {
            data.cliques_extracted = true;
            data.extract_cliques(stack.get_non_cut_rows(), true);
            if data.get_domain().infeasible() {
                return Result::kPrimalInfeasible;
            }
            if data.progress.upper_limit != kHighsInf {
                let limit = data.progress.upper_limit;
                data.progress.upper_limit -= offset;
                data.extract_obj_cliques();
                data.progress.upper_limit = limit;
                if data.get_domain().infeasible() {
                    return Result::kPrimalInfeasible;
                }
            }
            data.propagate_global();
            if data.get_domain().infeasible() {
                return Result::kPrimalInfeasible;
            }
        }
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        data.cliquetable.cleanup_fixed(state, &mut data.domains[0]);
        if data.get_domain().infeasible() {
            return Result::kPrimalInfeasible;
        }
        Result::kOk
    }

    pub(super) fn finalise_probing(
        &mut self,
        stack: &mut HighsPostsolveStack,
        first: bool,
        substituted: &mut HighsInt,
        lifted: &mut HighsInt,
    ) -> Result {
        let data = self.input.solver_mut().mipdata_mut();
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        data.cliquetable.cleanup_fixed(state, &mut data.domains[0]);
        if data.get_domain().infeasible() {
            return Result::kPrimalInfeasible;
        }
        if !first {
            data.extract_cliques(stack.get_non_cut_rows(), false);
        }
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        let table = &mut data.cliquetable;
        table.run_clique_merging(state, &mut data.domains[0]);
        if data.domains[0].infeasible() {
            return Result::kPrimalInfeasible;
        }
        // Fix both columns of a substitution before editing the model. These
        // fixings propagate through the domain's original matrix; clique lifting
        // below changes row sides before that matrix is rebuilt.
        let state = data.implications.state(data.progress.upper_limit, data.parallel_lock_active());
        data.cliquetable.fix_substituted_cols(state, &mut data.domains[0]);
        if data.domains[0].infeasible() {
            return Result::kPrimalInfeasible;
        }
        let table = &mut data.cliquetable;
        for row in std::mem::take(table.get_deleted_rows()) {
            if !self.row_deleted[row as usize] {
                self.remove_row(row as usize);
            }
        }
        for (row, var) in std::mem::take(self.input.solver_mut().mipdata_mut().cliquetable.get_clique_extensions()) {
            let r = row as usize;
            if self.row_deleted[r] {
                continue;
            }
            *lifted += 1;
            debug_assert!(!self.col_deleted[var.col() as usize]);
            if var.val() == 0 {
                self.add_to_row_lower(r, HighsCDouble::from(-1.0));
                self.add_to_row_upper(r, HighsCDouble::from(-1.0));
            }
            self.add_to_matrix(row, var.col(), if var.val() == 0 { -1. } else { 1. }, K_COEFFICIENT_ERROR);
        }
        checked!(self.apply_conflict_graph_substitutions(stack, substituted, true));
        // Finish every fixing before checking limits: removed rows rely on them.
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] {
                continue;
            }
            let lower = self.input.solver().mipdata().get_domain().col_lower_[c];
            if self.model().col_lower_[c] < lower {
                checked!(self.change_col_bound(c, lower, true));
            }
            let upper = self.input.solver().mipdata().get_domain().col_upper_[c];
            if self.model().col_upper_[c] > upper {
                checked!(self.change_col_bound(c, upper, false));
            }
            if self.input.solver().mipdata().get_domain().is_fixed(c as HighsInt) {
                let val = self.model().col_lower_[c];
                stack.removed_fixed_col(c as HighsInt, val, 0., []);
                checked!(self.remove_col_with_equal_bounds(c));
            }
        }
        self.aggregate_var_bounds();
        self.check_limits(stack)
    }

    pub(super) fn apply_conflict_graph_substitutions(
        &mut self,
        stack: &mut HighsPostsolveStack,
        num_del_col: &mut HighsInt,
        with_domain: bool,
    ) -> Result {
        // Copy substitutions before editing columns, which can update the clique table.
        let data = self.input.solver_mut().mipdata_mut();
        let mut apply = |this: &mut Self, col: HighsInt, stay: HighsInt, offset: f64, scale: f64, check: bool| {
            let c = col as usize;
            if this.col_deleted[c] || this.col_deleted[stay as usize] || with_domain && this.input.solver().mipdata().get_domain().is_fixed(col) {
                return Result::kOk;
            }
            // the rows that imply a substitution of the implications stay in the model
            if check && !this.substitution_is_accurate(c, stay as usize, offset, scale, None) {
                return Result::kOk;
            }
            *num_del_col += 1;
            let lp = this.model();
            stack.doubleton_equation(
                -1,
                col,
                stay,
                1.,
                -scale,
                offset,
                lp.col_lower_[c],
                lp.col_upper_[c],
                0.,
                false,
                false,
                RowType::kEq,
                [],
            );
            this.substitute(c, stay as usize, offset, scale, None)
        };
        for s in std::mem::take(&mut data.implications.substitutions) {
            checked!(apply(self, s.substcol, s.staycol, s.offset, s.scale, true));
        }
        for s in self.input.solver().mipdata().cliquetable.get_substitutions().clone() {
            let (offset, scale) = if s.replace.val() == 0 { (1., -1.) } else { (0., 1.) };
            checked!(apply(self, s.substcol, s.replace.col(), offset, scale, false));
        }
        self.input.solver_mut().mipdata_mut().cliquetable.clear_substitutions();
        Result::kOk
    }

    pub fn normalise_clique_rows(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // maximum dynamism
        const MAX_DYNAMISM: f64 = 1e5;
        let small = self.options.small_matrix_value;
        let mut coefs = Vec::new();
        let mut perm = Vec::new();
        'rows: for r in 0..self.rowsize.len() {
            // skip deleted and non-all-integer rows
            if self.row_deleted[r] || self.rowsize[r] <= 1 || self.rowsize_integer[r] != self.rowsize[r] {
                continue;
            }
            // skip redundant rows
            if self.is_redundant(r) {
                continue;
            }
            let positions = self.get_row_positions(r);
            let lp = self.model();
            // skip rows that are not all-binary
            coefs.clear();
            let mut is_set_ppc = true;
            let (mut min, mut max) = (kHighsInf, -kHighsInf);
            let mut complements = 0;
            for &p in &positions {
                let c = self.a_col[p] as usize;
                if lp.integrality_[c] != HighsVarType::kInteger || lp.col_lower_[c] != 0. || lp.col_upper_[c] != 1. {
                    continue 'rows;
                }
                let v = self.a_value[p];
                is_set_ppc = is_set_ppc && v.abs() == 1.;
                min = min.min(v.abs());
                max = max.max(v.abs());
                coefs.push(v);
                if v < 0. {
                    complements += 1;
                }
            }
            // skip row if it is already setppc
            if is_set_ppc && lp.row_upper_[r] == 1. - complements as f64 {
                continue;
            }
            // skip row if dynamism is too large
            if HighsCDouble::from(max) / HighsCDouble::from(min) > MAX_DYNAMISM {
                continue;
            }
            // compute scaling factor that makes all coefficients integral
            let int_scale = HighsIntegers::integral_scale(&coefs, small, small);
            if int_scale == 0. || int_scale > 1e3 {
                continue;
            }
            // skip row if the scaled rounding error of its sides can be more than
            // half a unit, since the integers that they stand for are unknown then
            if self.side_error(r) * int_scale > 0.5 {
                continue;
            }
            // check if lhs / rhs are redundant
            let row = r as HighsInt;
            let mut lhs = -kHighsInf;
            let mut rhs = kHighsInf;
            if self.implied_row_bounds.get_sum_lower(row, 0.) < lp.row_lower_[r] - self.primal_feastol {
                lhs = lp.row_lower_[r];
            }
            if self.implied_row_bounds.get_sum_upper(row, 0.) > lp.row_upper_[r] + self.primal_feastol {
                rhs = lp.row_upper_[r];
            }
            // transform row
            let direction = if rhs < kHighsInf { 1. } else { -1. };
            let scale = direction * int_scale;
            let mut update = HighsCDouble::from(0.);
            for coef in &mut coefs {
                *coef *= scale;
                if *coef < 0. {
                    update += HighsCDouble::from(*coef);
                }
            }
            // update lhs / rhs. the scale magnifies the rounding error of the sides
            let tolerance = self.rounding_tolerance(r, int_scale);
            lhs *= scale;
            rhs *= scale;
            if direction < 0. {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            if lhs > -kHighsInf {
                lhs = (lhs - update - tolerance).ceil().to_f64();
            }
            if rhs < kHighsInf {
                rhs = (rhs - update + tolerance).floor().to_f64();
            }
            let equation = rhs == lhs;
            // after rounding, a ranged row may have become an equation; skip if
            // still ranged and not an equation
            if lhs > -kHighsInf && rhs < kHighsInf && !equation {
                continue;
            }
            // sort by descending coefficient value
            let n = positions.len();
            perm.clear();
            perm.extend(0..n);
            pdqsort_by(&mut perm, |&a, &b| coefs[a].abs() > coefs[b].abs());
            // trivial fixings: variables with coefficient > rhs must be zero in the
            // complemented space
            let mut start = 0;
            for &j in &perm {
                if coefs[j].abs() <= rhs + self.primal_feastol {
                    break;
                }
                checked!(self.fix_col_to_bound(stack, self.a_col[positions[j]] as usize, coefs[j] > 0.));
                start += 1;
            }
            // skip row if there are less than two remaining variables or two
            // smallest remaining coefficients do not form a clique
            if n - start < 2 || coefs[perm[n - 2]].abs() + coefs[perm[n - 1]].abs() <= rhs + self.primal_feastol {
                continue;
            }
            // for equations, normalisation to x1 + ... + xn = 1 is only valid for
            // set partitioning rows where all coefficients equal rhs
            if equation && (coefs[perm[start]].abs() != coefs[perm[n - 1]].abs() || coefs[perm[start]].abs() != rhs) {
                continue;
            }
            // re-store row since trivial fixings may have removed nonzeros
            let stored = self.get_row_positions(r);
            // scale so that we have a <= inequality or equation
            self.scale_stored_row(r, &stored, scale, true);
            // normalize remaining coefficients to +-1
            complements = 0;
            for &j in &perm[start..] {
                let val = if coefs[j] < 0. { -1. } else { 1. };
                if self.a_value[positions[j]] != val {
                    self.set_nonzero_value(positions[j], val);
                }
                if val < 0. {
                    complements += 1;
                }
            }
            self.change_row_upper(r, 1. - complements as f64, false);
            if equation {
                self.change_row_lower(r, 1. - complements as f64, false);
            }
        }
        Result::kOk
    }
}
