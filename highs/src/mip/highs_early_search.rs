//! Port of the solution type of `highs/mip/HighsEarlySearch.h`.
//!
//! PORT-LATER: early search. `HighsEarlySearch` itself is not ported: the MIP
//! solver takes the path of `mip_heuristic_run_early_search = false`, with which
//! C++ never creates one.
#![forbid(unsafe_code)]
use crate::lp_data::h_const::kHighsInf;

/// A solution of the model as the user gave it
#[derive(Clone, Debug)]
pub struct HighsEarlySolution {
    pub x: Vec<f64>,
    /// in the sense of the model
    pub objective: f64,
    pub bound_violation: f64,
    pub integrality_violation: f64,
    pub row_violation: f64,
    pub source: i32,
    /// Of the best solution that needs no tolerance: only that one can show that
    /// a result is wrong. One that misses a row by the tolerance can be much
    /// better than an optimal solution that does not
    pub strict_objective: f64,
}

impl Default for HighsEarlySolution {
    fn default() -> Self {
        HighsEarlySolution {
            x: Vec::new(),
            objective: kHighsInf,
            bound_violation: 0.0,
            integrality_violation: 0.0,
            row_violation: 0.0,
            source: -1,
            strict_objective: kHighsInf,
        }
    }
}

impl HighsEarlySolution {
    pub fn exists(&self) -> bool {
        self.objective != kHighsInf
    }
}
