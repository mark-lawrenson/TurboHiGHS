//! Port of `mip/HighsTreeSearch.h` and `mip/HighsTreeSearch.cpp`: the tree
//! search of the MIP solver, from the root node to the end of the search or the
//! next restart.
#![forbid(unsafe_code)]

use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::HighsMipSolverData;

/// `HighsTreeSearch::Outcome`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    kFinished,
    kRestart,
    kPause,
}

/// Owns the choice of the workers' nodes, the rounds they run in and what is
/// synchronised between rounds. The workers, the node queue, the global domain,
/// the pools and the incumbent stay in `HighsMipSolverData`, which every call
/// borrows: other parts of the MIP solver read them there.
///
/// `new` reads the state at the start of the tree search, so call it where C++
/// constructs `HighsTreeSearch`. Keep the object after `kPause`: another `run`
/// goes on with the search. After `kRestart` or `kFinished` it is used up.
pub struct HighsTreeSearch {}

impl HighsTreeSearch {
    pub fn new(_ms: &HighsMipSolver, _md: &HighsMipSolverData) -> Self {
        todo!()
    }

    pub fn run(&mut self, _ms: &mut HighsMipSolver, _md: &mut HighsMipSolverData) -> Outcome {
        todo!()
    }
}
