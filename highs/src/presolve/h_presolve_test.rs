//! Port of `highs/presolve/HPresolveTest.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::*;
use crate::util::highs_int::HighsInt;

impl HPresolve<'_> {
    pub(super) fn presolve_rule_test(&mut self, stack: &mut HighsPostsolveStack, rule: HighsInt) -> Result {
        let log = |h: &Self, text: &str| {
            highs_log_user(&h.log_options, HighsLogType::kInfo, &format!("HPresolve::presolveRuleTest{text}\n"));
        };
        match rule {
            r if r == kPresolveRuleColStuffing as HighsInt => {
                log(self, "ColStuffing");
                for c in 0..self.colsize.len() {
                    if !self.col_deleted[c] {
                        checked!(self.singleton_col_stuffing(stack, c));
                    }
                }
                log(
                    self,
                    &format!(
                        "ColStuffing: Stuffing removed {} rows and {} columns",
                        self.num_deleted_rows, self.num_deleted_cols
                    ),
                );
                // Possibly remove the row
                self.row_presolve(stack, 0)
            }
            r if r == kPresolveRuleParallelRowsAndCols as HighsInt => {
                log(self, "ParallelRowsAndCols");
                self.detect_parallel_rows_and_cols(stack)
            }
            r if r == kPresolveRuleProbing as HighsInt || r == kPresolveRuleEnumeration as HighsInt => {
                let enumerate = r == kPresolveRuleEnumeration as HighsInt;
                log(self, if enumerate { "Enumeration" } else { "Probing" });
                if !self.input.is_mip() {
                    return Result::kStopped;
                }
                self.run_probing(stack, enumerate)
            }
            r if r == kPresolveRuleFourierMotzkin as HighsInt => {
                log(self, "FourierMotzkin");
                self.fourier_motzkin(stack)
            }
            r if r == kPresolveRuleAggregator as HighsInt => {
                log(self, "Aggregator");
                // Compute the implied row dual bounds, which may make rows dual
                // implied free, so that substitution opportunities are identified
                for c in 0..self.colsize.len() {
                    if !self.col_deleted[c] {
                        self.update_row_dual_implied_bounds(c as HighsInt);
                    }
                }
                self.aggregator(stack)
            }
            _ => Result::kOk,
        }
    }
}
