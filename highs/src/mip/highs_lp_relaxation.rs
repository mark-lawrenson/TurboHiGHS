//! Port of `mip/HighsLpRelaxation.h` and `mip/HighsLpRelaxation.cpp`.
#![forbid(unsafe_code)]
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{
    kBasisValidityInvalid, kDefaultSmallMatrixValue, kHighsIInf, kHighsInf, kHighsTiny, HighsBasisStatus,
    HighsModelStatus, MatrixFormat,
};
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_lp_utils::small_matrix_value;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_pool::{HighsCutPool, HighsCutSet};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_dual_proof::ProofCache;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_solver_data::MipProgress;
use crate::mip::highs_mip_worker::MipView;
use crate::mip::highs_node_lp_hook::NodeLpHook;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_separator::CutView;
use crate::mip::highs_trials_ahead::Ahead;
use crate::util::h_vector::HVector;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use std::sync::Arc;

// The class is in four files: this one has the LP and its rows
pub(crate) use crate::mip::highs_lp_dual_proof::DualProofTargets;
pub use crate::mip::highs_lp_solve::Playground;
pub use crate::mip::highs_lp_warm_install::{StoredBasis, WarmStart};

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `HighsMipSolverData::passLp`. Returns false if the LP solver refuses the LP.
/// `relax` is true by default
pub(super) fn pass_lp(options: &HighsOptions, mut lp: HighsLp, solver: &mut Highs, relax: bool) -> bool {
    // Keep any small matrix values that the MIP keeps. Presolve of the LP depends
    // on the option, so leave it as it is for an LP without such values
    let (mut min_value, mut max_value) = (0.0, 0.0);
    if lp.a_matrix_.has_extreme_values(kDefaultSmallMatrixValue, kHighsInf, &mut min_value, &mut max_value) {
        solver.set_option_value("small_matrix_value", small_matrix_value(options, true));
        // The LP solver drops the values up to this one. Over the range of a column
        // such a term can count, and an LP without it could be infeasible while the
        // MIP is not. So move the sides of its row by the least and the largest
        // value of the term: then the LP is a relaxation. Only these sides go with
        // the row that the LP solver has, and only those of the model with the row
        // of the model
        let smallest = solver.get_options().small_matrix_value;
        if relax && min_value <= smallest {
            let num_row = lp.num_row_ as usize;
            let mut lower_terms = vec![HighsCDouble::from(0.0); num_row];
            let mut upper_terms = vec![HighsCDouble::from(0.0); num_row];
            let a = &lp.a_matrix_;
            let num_vec = if a.is_colwise() { lp.num_col_ } else { lp.num_row_ } as usize;
            for vec in 0..num_vec {
                for el in a.start_[vec] as usize..a.start_[vec + 1] as usize {
                    let value = a.value_[el];
                    if value == 0.0 || value.abs() > smallest {
                        continue;
                    }
                    let index = a.index_[el] as usize;
                    let (col, row) = if a.is_colwise() { (vec, index) } else { (index, vec) };
                    let (mut least, mut most) = (lp.col_lower_[col], lp.col_upper_[col]);
                    if value < 0.0 {
                        std::mem::swap(&mut least, &mut most);
                    }
                    if most.abs() == kHighsInf {
                        lp.row_lower_[row] = -kHighsInf;
                    } else {
                        lower_terms[row] += HighsCDouble::from(value) * most;
                    }
                    if least.abs() == kHighsInf {
                        lp.row_upper_[row] = kHighsInf;
                    } else {
                        upper_terms[row] += HighsCDouble::from(value) * least;
                    }
                }
            }
            // Rounded to a double, a side may only move outwards
            let move_side = |side: &mut f64, terms: HighsCDouble, up: bool| {
                if terms == 0.0 || side.abs() == kHighsInf {
                    return;
                }
                let exact = *side - terms;
                *side = exact.to_f64();
                let rest = (exact - *side).to_f64();
                if up && rest > 0.0 {
                    *side = side.next_up();
                } else if !up && rest < 0.0 {
                    *side = side.next_down();
                }
            };
            for i in 0..num_row {
                move_side(&mut lp.row_lower_[i], lower_terms[i], false);
                move_side(&mut lp.row_upper_[i], upper_terms[i], true);
            }
        }
    }
    // The user can allow larger values than the default options
    solver.set_option_value("large_matrix_value", options.large_matrix_value);
    solver.set_option_value("infinite_bound", options.infinite_bound);
    solver.pass_model(lp) != HighsStatus::kError
}

/// `HighsMipSolverData::costRoundingError`
pub(super) fn cost_rounding_error(cost_error: &[f64], col: usize) -> f64 {
    // HPresolve::kRoundingShare
    const kRoundingShare: f64 = 2.220446049250313e-16 / 1e-14;
    cost_error.get(col).map_or(0.0, |error| kRoundingShare * error)
}

/// `HighsMipSolverData::integralObjectiveTolerance`: by how much the bound of an LP
/// may exceed a multiple of the step of an integral objective and still stand for
/// that multiple
pub(super) fn integral_objective_tolerance(progress: &MipProgress) -> f64 {
    progress.feastol * max_f(1.0, 1.0 / progress.objective_function.integral_scale())
}

/// `HighsLpRelaxation::Status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    kNotSet,
    kOptimal,
    kInfeasible,
    kUnscaledDualFeasible,
    kUnscaledPrimalFeasible,
    kUnscaledInfeasible,
    kUnbounded,
    kError,
}

/// `HighsLpRelaxation::LpRow::Origin` (an unscoped enum).
pub const kModel: HighsInt = 0;
pub const kCutPool: HighsInt = 1;

/// `HighsLpRelaxation::LpRow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LpRow {
    pub origin: HighsInt,
    pub index: HighsInt,
    pub age: HighsInt,
    pub cutpoolindex: HighsInt,
    /// Unique to the row's content in this process, kept by copies of the LP. With
    /// mip_warm_install a cut row takes the id of its pool slot, so every LP that adds
    /// the cut gives it the same id; a reused slot gets a new one
    pub id: u64,
}

/// At the root, substitutions change the same bounds used for dual proofs.
/// A node changes only its local bounds. Heuristic LPs have no changes to flush.
pub(super) enum LpDomain<'a> {
    Root(&'a mut HighsDomain),
    Local { changes: Option<&'a mut HighsDomain>, global: &'a HighsDomain },
}

impl LpDomain<'_> {
    pub(super) fn global(&self) -> &HighsDomain {
        match self { Self::Root(root) => root, Self::Local { global, .. } => global }
    }

    pub(super) fn changes(&mut self) -> Option<&mut HighsDomain> {
        match self { Self::Root(root) => Some(root), Self::Local { changes, .. } => changes.as_deref_mut() }
    }
}

/// `HighsLpRelaxation::PendingSolve`: whether `remove_worker_specific_rows` has left this LP,
/// or the LP that this is a copy of, unsolved. The worker of the LP itself solves it
/// when it installs its first node, beside the other workers. The worker of a copy
/// would only take over the basis, and solves it if the node brings no basis of its
/// own
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PendingSolve {
    #[default]
    kNone,
    kOriginal,
    kCopy,
}

/// Where `run` has stopped at an infeasible LP, with the options that it had set
pub(super) struct Unsettled {
    pub resolve_on_error: bool,
    pub itercount: HighsInt,
    pub presolve: String,
    pub objective_bound: f64,
    pub retrying_after_error: bool,
}

/// What the C++ reads through `mipsolver` and `worker_`: the pool of the worker,
/// and the global domain that its proofs are for
#[derive(Clone, Copy)]
pub(super) struct LpContext<'a> {
    pub ms: MipView<'a>,
    pub local: &'a HighsCutPool,
    pub global: &'a HighsDomain,
    /// `trialsAhead`: in a trial for which other threads can solve LPs ahead
    pub ahead: Option<Ahead<'a>>,
}

/// Parallel LPs can contain both private cuts and rows copied from the master.
pub(super) struct LpCutPools<'a> {
    pub local: &'a mut HighsCutPool,
    pub global: Option<&'a HighsCutPool>,
}

impl LpCutPools<'_> {
    fn removed(&mut self, row: LpRow) {
        if let Some(global) = self.global {
            let pool = if row.cutpoolindex == global.index_ { global } else { &*self.local };
            debug_assert_eq!(pool.index_, row.cutpoolindex);
            pool.release_lp_cut(row.index);
        } else {
            debug_assert_eq!(self.local.index_, row.cutpoolindex);
            self.local.lp_cut_removed(row.index);
        }
    }
}

#[test]
fn worker_releases_same_numbered_cuts_to_their_own_pools() {
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::mip::highs_debug_sol::HighsDebugSol;
    use crate::mip::highs_mip_solver_data::HighsMipSolverData;
    use crate::mip::highs_mip_worker::ParallelSearch;
    use std::sync::atomic::Ordering;

    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.col_cost_ = vec![0.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![4.; 2];
    lp.a_matrix_.start_ = vec![0; 3];
    lp.set_matrix_dimensions();
    let solution = HighsSolution::default();
    let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0);
    let data = HighsMipSolverData::new(&solver);
    let domain = HighsDomain::new(&solver);
    let mut global = HighsCutPool::new(2, 10, 100, 0);
    let mut local = HighsCutPool::new(2, 10, 100, 2);
    let debug = HighsDebugSol::new();
    global.insert_cut(&lp, &debug, None, &mut [0], &mut [1.], 1., false, false, false);
    local.insert_cut(&lp, &debug, Some(&global), &mut [1], &mut [1.], 2., false, false, false);
    let mut cuts = HighsCutSet::default();
    let mut candidates = Vec::new();
    let worker_lp = HighsLpRelaxation::new(solver.options());
    global.find_candidates(&[3., 4.], &domain, 1e-6, &worker_lp, &mut candidates);
    local.separate(&[3., 4.], &domain, &mut cuts, 1e-6, Some(&global), &mut candidates);
    // both are violated by 2, and of equal cuts the higher pool comes first
    assert_eq!(cuts.cutindices, [0, 0]);
    assert_eq!(cuts.cutpools, [2, 0]);
    assert_eq!(cuts.upper_, [2., 1.]);
    assert_eq!(global.best_observed_score, 0.);
    assert_eq!(global.ages_, [5]);
    let search = ParallelSearch {
        inputs: data.search_inputs(), domain: &domain, cuts: &global, conflicts: data.get_conflict_pool(),
        options: solver.options(), model: &lp, original: &lp, timer: &solver.timer_, submip: false,
        submip_level: 0, worker_count: 2, terminator: &solver.terminator_, termination_status: &solver.termination_status_,
    };
    let profile = Default::default();
    let view = MipView::Parallel(&search, &profile);
    let cut = |index, pool| LpRow::cut(index, pool, 0);
    assert_eq!(cut(0, 0).get(view.into(), &local).0, [0]);
    assert_eq!(cut(0, 2).get(view.into(), &local).0, [1]);
    assert_eq!(cut(0, 0).get(MipView::Serial(&solver, &data.search_inputs()).into(), &global).0, [0]);

    // A term of half the drop tolerance matters at the master upper bound
    // of four. At the tightened serial bound of one only the slack remains.
    let mut live = HighsDomain::new(&solver);
    live.col_upper_[0] = 1.;
    let mut relaxation = HighsLpRelaxation::new(solver.options());
    relaxation.load_model(view, &live).unwrap();
    relaxation.add_cuts(view.into(), &local, &mut cuts);
    let aggregate = |ms, pool: &HighsCutPool| {
        let mut sum = crate::mip::highs_lp_aggregator::HighsLpAggregator::new(&relaxation);
        sum.add_row(ms, pool, &relaxation, 1, solver.options().small_matrix_value / 2.);
        let (mut inds, mut vals) = (Vec::new(), Vec::new());
        sum.get_current_aggregation(ms, &live, &relaxation, &mut inds, &mut vals, false);
        inds
    };
    assert_eq!(aggregate(view.into(), &local), [0, 3]);
    assert_eq!(aggregate(MipView::Serial(&solver, &data.search_inputs()).into(), &global), [3]);
    global.perform_aging();
    let mut pools = LpCutPools { local: &mut local, global: Some(&global) };
    pools.removed(cut(0, 0));
    assert_eq!(global.num_lps_[0].load(Ordering::Relaxed), 0);
    assert_eq!(pools.local.num_lps_[0].load(Ordering::Relaxed), 1);
    pools.removed(cut(0, 2));
    assert_eq!(local.ages_, [-1]);
    assert_eq!(global.ages_, [-1]);
    local.perform_aging();
    global.perform_aging();
    assert_eq!(local.ages_, [1]);
    assert_eq!(global.ages_, [1]);
}

impl LpRow {
    pub fn cut(index: HighsInt, cutpoolindex: HighsInt, id: u64) -> LpRow {
        LpRow { origin: kCutPool, index, age: 0, cutpoolindex, id }
    }
    pub fn model(index: HighsInt, id: u64) -> LpRow {
        LpRow { origin: kModel, index, age: 0, cutpoolindex: -1, id }
    }
    pub fn is_model(&self) -> bool {
        self.origin == kModel
    }
    // Copied rows retain their original pool even when the worker has a cut
    // with the same index. In serial work the local pool is already slot zero.
    fn pool<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool) -> &'a HighsCutPool {
        if self.cutpoolindex == local.index_ {
            local
        } else {
            assert_eq!(self.cutpoolindex, 0);
            ms.parallel_master_cuts().expect("only parallel LPs copy master cuts")
        }
    }

    pub(super) fn get<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool) -> (&'a [HighsInt], &'a [f64]) {
        match self.origin {
            kCutPool => self.pool(ms, local).get_cut(self.index),
            _ => ms.plan().get_row(self.index),
        }
    }
    fn is_integral(&self, ms: CutView<'_>, local: &HighsCutPool) -> bool {
        match self.origin {
            kCutPool => self.pool(ms, local).cut_is_integral(self.index),
            _ => ms.plan().rowintegral[self.index as usize] != 0,
        }
    }
    fn get_max_abs_val(&self, ms: CutView<'_>, local: &HighsCutPool) -> f64 {
        match self.origin {
            kCutPool => self.pool(ms, local).get_max_abs_cut_coef(self.index),
            _ => ms.plan().max_abs_row_coef[self.index as usize],
        }
    }
}

pub struct HighsLpRelaxation {
    pub lpsolver: Highs,
    pub lprows: Vec<LpRow>,
    pub fractionalints: Vec<(HighsInt, f64)>,
    pub dualproofvals: Vec<f64>,
    pub dualproofinds: Vec<HighsInt>,
    pub dualproofbuffer: Vec<f64>,
    pub col_lb_buffer: Vec<f64>,
    pub col_ub_buffer: Vec<f64>,
    pub row_ep: HVector,
    pub row_ap: HighsSparseVectorSum,
    pub dualproofrhs: f64,
    pub hasdualproof: bool,
    pub(super) hasdualray: bool,
    /// Whether the caller has published the proof of the last infeasible LP already
    pub(super) proof_published: bool,
    /// An infeasible LP whose solve waits for the caller to publish its proof
    pub(super) unsettled: Option<Unsettled>,
    pub(super) proofs: ProofCache,
    pub objective: f64,
    pub objective_bound: f64,
    /// Whether objective_bound waits for `finish_objective_bound`
    pub(super) bound_is_due: bool,
    /// The limit without the room that the LP solver gets
    pub(super) objective_limit: f64,
    /// If the last LP is infeasible and its ray does not prove that: the integral
    /// columns that the ray needs and that are not fixed
    pub(super) unproven_ray_cols: Vec<HighsInt>,
    pub(super) has_unproven_ray: bool,
    pub(super) pending_solve: PendingSolve,
    pub basischeckpoint: Option<Arc<StoredBasis>>,
    pub currentbasisstored: bool,
    pub numlpiters: i64,
    pub last_age_call: i64,
    pub avg_solve_iters: f64,
    pub num_solved: i64,
    pub epochs: usize,
    pub max_num_fractional: HighsInt,
    pub status: Status,
    pub adjust_sym_branching_col: bool,
    pub solved_first_lp: bool,
    /// Whether `run` is retrying after an error, when selection mustn't choose IPM again
    pub retrying_after_error: bool,
    /// Iterations of a root LP hand-off, added to the count of the solve that follows it
    pub(super) handoff_iters: HighsInt,
    /// mip_warm_install: whether cut rows take the id of their pool slot
    pub(super) slot_ids: bool,
    /// mip_node_lp_kernel
    pub(super) use_node_lp_kernel: bool,
    // The kernel for warm re-solves, the version of the rows that it must hold, and
    // whether it solved the last LP
    pub(super) node_lp: Option<Box<NodeLpHook>>,
    pub(super) node_lp_version: i64,
    pub(super) node_lp_solved: bool,
    /// How far an integer column may be from an integer, if less than feastol
    pub(super) integrality_tolerance: f64,
    pub(super) in_strong_branching: bool,
    /// Whether the kernel starts from its snapshot of the basis alone, so that the LP
    /// does not depend on those that were solved since
    pub(super) fixed_node_lp_start: bool,
}

impl HighsLpRelaxation {
    pub fn new(options: &HighsOptions) -> Self {
        let mut lpsolver = Highs::new();
        lpsolver.set_option_value("output_flag", false);
        lpsolver.set_option_value("random_seed", options.random_seed);
        lpsolver.set_option_value("simplex_update_limit", options.simplex_update_limit);
        // Set primal feasibility tolerance for LP solves according to
        // mip_feasibility_tolerance, and smaller tolerance for dual
        // feasibility
        lpsolver.set_option_value("primal_feasibility_tolerance", options.get_mip_primal_feasibility_tolerance());
        lpsolver.set_option_value("dual_feasibility_tolerance", options.get_mip_dual_feasibility_tolerance());
        Self::empty(lpsolver, options.mip_warm_install, options.mip_node_lp_kernel)
    }

    fn empty(lpsolver: Highs, slot_ids: bool, use_node_lp_kernel: bool) -> Self {
        let mut row_ep = HVector::default();
        row_ep.size = 0;
        HighsLpRelaxation {
            lpsolver,
            lprows: Vec::new(),
            fractionalints: Vec::new(),
            dualproofvals: Vec::new(),
            dualproofinds: Vec::new(),
            dualproofbuffer: Vec::new(),
            col_lb_buffer: Vec::new(),
            col_ub_buffer: Vec::new(),
            row_ep,
            row_ap: HighsSparseVectorSum::default(),
            // left uninitialised by the C++ constructor
            dualproofrhs: 0.0,
            hasdualproof: false,
            hasdualray: false,
            proof_published: false,
            unsettled: None,
            proofs: ProofCache::default(),
            objective: -kHighsInf,
            objective_bound: -kHighsInf,
            bound_is_due: false,
            objective_limit: kHighsInf,
            unproven_ray_cols: Vec::new(),
            has_unproven_ray: false,
            pending_solve: PendingSolve::kNone,
            basischeckpoint: None,
            currentbasisstored: false,
            numlpiters: 0,
            last_age_call: 0,
            avg_solve_iters: 0.0,
            num_solved: 0,
            epochs: 0,
            max_num_fractional: 0,
            status: Status::kNotSet,
            adjust_sym_branching_col: true,
            solved_first_lp: true,
            retrying_after_error: false,
            handoff_iters: 0,
            slot_ids,
            use_node_lp_kernel,
            node_lp: None,
            node_lp_version: 0,
            node_lp_solved: false,
            integrality_tolerance: kHighsInf,
            in_strong_branching: false,
            fixed_node_lp_start: false,
        }
    }

    /// The C++ copy constructor.
    pub fn clone_from_other(other: &HighsLpRelaxation) -> Result<Self, HighsModelStatus> {
        let mut lpsolver = Highs::new();
        lpsolver.set_option_value("output_flag", false);
        lpsolver.pass_options(other.lpsolver.get_options());
        Self::pass_relaxation(&mut lpsolver, other.lpsolver.get_lp().clone())?;
        lpsolver.set_basis(other.lpsolver.get_basis(), "");
        let num_col = other.num_cols() as usize;
        Ok(HighsLpRelaxation {
            lprows: other.lprows.clone(),
            fractionalints: other.fractionalints.clone(),
            col_lb_buffer: vec![0.0; num_col],
            col_ub_buffer: vec![0.0; num_col],
            objective_limit: other.objective_limit,
            pending_solve: match other.pending_solve {
                PendingSolve::kNone => PendingSolve::kNone,
                PendingSolve::kOriginal | PendingSolve::kCopy => PendingSolve::kCopy,
            },
            basischeckpoint: other.basischeckpoint.clone(),
            currentbasisstored: other.currentbasisstored,
            adjust_sym_branching_col: other.adjust_sym_branching_col,
            ..Self::empty(lpsolver, other.slot_ids, other.use_node_lp_kernel)
        })
    }


    pub fn get_cut_pool(&self, ms: &HighsMipSolver, num_col: &mut HighsInt, num_cut: &mut HighsInt, cut_lower: &mut Vec<f64>, cut_upper: &mut Vec<f64>, cut_matrix: &mut HighsSparseMatrix) {
        let lp = self.lpsolver.get_lp();
        *num_col = lp.num_col_;
        let num_lp_row = lp.num_row_;
        let num_model_row = ms.num_row();
        *num_cut = num_lp_row - num_model_row;
        let nc = *num_cut as usize;
        cut_lower.resize(nc, 0.0);
        cut_upper.resize(nc, 0.0);
        // Get a map from row index to cut row index
        let mut cut_row_index: Vec<HighsInt> = vec![-1; num_lp_row as usize];
        let mut cut_num: usize = 0;
        for i_row in 0..lp.num_row_ as usize {
            if self.lprows[i_row].origin != kCutPool {
                continue;
            }
            cut_row_index[i_row] = cut_num as HighsInt;
            cut_lower[cut_num] = lp.row_lower_[i_row];
            cut_upper[cut_num] = lp.row_upper_[i_row];
            cut_num += 1;
        }
        debug_assert!(cut_num == nc);

        cut_matrix.num_col_ = lp.num_col_;
        cut_matrix.num_row_ = *num_cut;
        cut_matrix.format_ = MatrixFormat::kRowwise;

        let a = &lp.a_matrix_;
        let mut cut_matrix_length: Vec<HighsInt> = vec![0; nc];
        for i_col in 0..lp.num_col_ as usize {
            for i_el in a.start_[i_col] as usize..a.start_[i_col + 1] as usize {
                let i_cut = cut_row_index[a.index_[i_el] as usize];
                if i_cut >= 0 {
                    cut_matrix_length[i_cut as usize] += 1;
                }
            }
        }
        cut_matrix.start_.resize(nc + 1, 0);
        cut_matrix.start_[0] = 0;
        let mut num_cut_nz: HighsInt = 0;
        for i_cut in 0..nc {
            let length = cut_matrix_length[i_cut];
            cut_matrix_length[i_cut] = cut_matrix.start_[i_cut];
            num_cut_nz += length;
            cut_matrix.start_[i_cut + 1] = num_cut_nz;
        }
        cut_matrix.index_.resize(num_cut_nz as usize, 0);
        cut_matrix.value_.resize(num_cut_nz as usize, 0.0);
        for i_col in 0..lp.num_col_ as usize {
            for i_el in a.start_[i_col] as usize..a.start_[i_col + 1] as usize {
                let i_cut = cut_row_index[a.index_[i_el] as usize];
                if i_cut >= 0 {
                    let pos = cut_matrix_length[i_cut as usize] as usize;
                    cut_matrix.index_[pos] = i_col as HighsInt;
                    cut_matrix.value_[pos] = a.value_[i_el];
                    cut_matrix_length[i_cut as usize] += 1;
                }
            }
        }
    }

    fn pass_relaxation(solver: &mut Highs, model: HighsLp) -> Result<(), HighsModelStatus> {
        // A rejected model leaves an empty solver. Running it can succeed,
        // but that success says nothing about the requested relaxation.
        if solver.pass_model(model) == HighsStatus::kError || solver.get_lp().num_col_ == 0 {
            return Err(HighsModelStatus::kSolveError);
        }
        Ok(())
    }

    pub(super) fn load_model(&mut self, ms: MipView<'_>, globaldom: &HighsDomain) -> Result<(), HighsModelStatus> {
        self.node_lp_version += 1;
        let mut lpmodel: HighsLp = ms.model().clone();
        lpmodel.offset_ = 0.0;
        lpmodel.integrality_.clear();
        lpmodel.col_lower_ = globaldom.col_lower_.clone();
        lpmodel.col_upper_ = globaldom.col_upper_.clone();
        let first_id = Self::take_row_ids(lpmodel.num_row_ as u64);
        self.lprows.clear();
        self.lprows.extend((0..lpmodel.num_row_).map(|i| LpRow::model(i, first_id + i as u64)));
        let num_col = lpmodel.num_col_ as usize;
        self.lpsolver.clear_solver();
        self.lpsolver.clear_model();
        if !pass_lp(ms.options(), lpmodel, &mut self.lpsolver, true) {
            // Propagation can move a bound beyond what counts as infinite, and the LP
            // solver refuses such an LP. With the bounds of the model it is still a
            // relaxation. It must not stay empty: the search relies on its rows
            let mut model: HighsLp = ms.model().clone();
            model.offset_ = 0.0;
            model.integrality_.clear();
            if !pass_lp(ms.options(), model, &mut self.lpsolver, true) {
                return Err(HighsModelStatus::kSolveError);
            }
        }
        self.col_lb_buffer.resize(num_col, 0.0);
        self.col_ub_buffer.resize(num_col, 0.0);
        Ok(())
    }

    /// Only a required solve stops the MIP. Optional probes may simply fail.
    pub(super) fn failure_status(&self) -> HighsModelStatus {
        use HighsModelStatus::*;
        match *self.lpsolver.get_model_status() {
            // The LP's time limit is what remains of the MIP's, and an
            // interrupt is the user's. As in C++, an LP that stops at its own
            // iteration or memory limit is an LP error the search goes on from.
            limit @ (kTimeLimit | kInterrupt | kHighsInterrupt) => limit,
            _ => kSolveError,
        }
    }

    /// `getRow(row, len, inds, vals)`.
    pub(super) fn get_row<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool, row: HighsInt) -> (&'a [HighsInt], &'a [f64]) {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].get(ms, local)
    }

    pub(super) fn is_row_integral(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> bool {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].is_integral(ms, local)
    }

    pub fn set_adjust_symmetric_branching_col(&mut self, adjust_sym_branching_col: bool) {
        self.adjust_sym_branching_col = adjust_sym_branching_col;
    }

    pub(super) fn reset_to_global_domain(&mut self, ms: MipView<'_>, local: &HighsCutPool, globaldom: &HighsDomain) {
        self.cold_install(ms, local, globaldom);
        self.lpsolver.change_cols_bounds_by_range(
            0,
            self.num_cols() - 1,
            &globaldom.col_lower_,
            &globaldom.col_upper_,
        );
    }

    pub fn get_avg_solve_iters(&self) -> f64 {
        self.avg_solve_iters
    }

    pub(super) fn get_row_len(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> HighsInt {
        self.get_row(ms, local, row).0.len() as HighsInt
    }

    pub(super) fn get_max_abs_row_val(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> f64 {
        self.lprows[row as usize].get_max_abs_val(ms, local)
    }

    pub fn get_lp(&self) -> &HighsLp {
        self.lpsolver.get_lp()
    }

    pub fn get_solution(&self) -> &HighsSolution {
        self.lpsolver.get_solution()
    }

    // The sides that go with get_row(). Those of the LP go with its own matrix,
    // which lacks the coefficients that the LP solver drops: see pass_lp
    pub(super) fn row_lower(&self, ms: CutView<'_>, row: HighsInt) -> f64 {
        if row < ms.num_row() { ms.model().row_lower_[row as usize] } else { self.get_lp().row_lower_[row as usize] }
    }

    pub(super) fn row_upper(&self, ms: CutView<'_>, row: HighsInt) -> f64 {
        if row < ms.num_row() { ms.model().row_upper_[row as usize] } else { self.get_lp().row_upper_[row as usize] }
    }

    pub(super) fn slack_upper(&self, ms: CutView<'_>, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        let rowupper = self.row_upper(ms, row);
        let lprow = &self.lprows[row as usize];
        match lprow.origin {
            kCutPool => rowupper,
            _ => {
                if rowupper != kHighsInf {
                    return rowupper;
                }
                globaldom.get_max_activity(lprow.index)
            }
        }
    }

    pub(super) fn slack_lower(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        let lprow = &self.lprows[row as usize];
        match lprow.origin {
            kCutPool => globaldom
                .get_min_cut_activity(lprow.pool(ms, local), lprow.index),
            _ => {
                let rowlower = self.row_lower(ms, row);
                if rowlower != -kHighsInf {
                    return rowlower;
                }
                globaldom.get_min_activity(lprow.index)
            }
        }
    }

    pub(super) fn col_lower(&self, ms: CutView<'_>, local: &HighsCutPool, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_lower_[col as usize] } else { self.slack_lower(ms, local, col - num_col, globaldom) }
    }

    pub(super) fn col_upper(&self, ms: CutView<'_>, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_upper_[col as usize] } else { self.slack_upper(ms, col - num_col, globaldom) }
    }

    pub(super) fn is_col_integral(&self, ms: CutView<'_>, local: &HighsCutPool, col: HighsInt) -> bool {
        let num_col = self.get_lp().num_col_;
        if col < num_col { ms.is_col_integral(col) } else { self.is_row_integral(ms, local, col - num_col) }
    }

    pub fn solution_value(&self, col: HighsInt) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_solution().col_value[col as usize] } else { self.get_solution().row_value[(col - num_col) as usize] }
    }

    pub fn get_status(&self) -> Status {
        self.status
    }

    pub fn get_solver_info(&self) -> &HighsInfo {
        self.lpsolver.get_info()
    }

    pub fn get_num_lp_iterations(&self) -> i64 {
        self.numlpiters
    }

    pub fn integer_feasible(&self) -> bool {
        (self.status == Status::kOptimal || self.status == Status::kUnscaledPrimalFeasible)
            && self.fractionalints.is_empty()
    }

    pub(super) fn compute_best_estimate(&self, ms: MipView<'_>, ps: &HighsPseudocost) -> f64 {
        let mut estimate = HighsCDouble::from(self.objective);

        if !self.fractionalints.is_empty() {
            // because the pseudocost may be zero, we add an offset to the
            // pseudocost so that we always have some part of the estimate
            // depending on the fractionality.

            let mipdata = ms.mipdata();
            let mut increase = HighsCDouble::from(0.0);
            let offset =
                mipdata.progress.feastol * max_f(self.objective.abs(), 1.0) / mipdata.integral_cols.len() as f64;

            for f in &self.fractionalints {
                increase += min_f(
                    ps.get_pseudocost_up_offset(f.0, f.1, offset),
                    ps.get_pseudocost_down_offset(f.0, f.1, offset),
                );
            }

            estimate += increase.to_f64();
        }

        estimate.to_f64()
    }

    pub fn compute_lp_degneracy(&self, localdomain: &HighsDomain) -> f64 {
        if !self.lpsolver.get_solution().dual_valid || !self.lpsolver.get_basis().valid {
            return 1.0;
        }

        let dual_feas_tol = self.lpsolver.get_info().max_dual_infeasibility;

        let basis = self.lpsolver.get_basis();
        let sol = self.lpsolver.get_solution();
        let lp = self.lpsolver.get_lp();

        let mut num_fixed_rows: HighsInt = 0;
        let mut num_inequalities: HighsInt = 0;
        let mut num_basic_equalities: HighsInt = 0;

        for i in 0..self.num_rows() as usize {
            if lp.row_lower_[i] != lp.row_upper_[i] {
                num_inequalities += 1;

                if basis.row_status[i] != HighsBasisStatus::kBasic {
                    if sol.row_dual[i].abs() > dual_feas_tol {
                        num_fixed_rows += 1;
                    }
                }
            } else {
                num_basic_equalities += (basis.row_status[i] == HighsBasisStatus::kBasic) as HighsInt;
            }
        }

        let mut num_already_fixed_cols: HighsInt = 0;
        let mut num_fixed_cols: HighsInt = 0;
        for i in 0..self.num_cols() as usize {
            if basis.col_status[i] != HighsBasisStatus::kBasic {
                if sol.col_dual[i].abs() > dual_feas_tol {
                    num_fixed_cols += 1;
                } else if localdomain.col_lower_[i] == localdomain.col_upper_[i] {
                    num_already_fixed_cols += 1;
                }
            }
        }

        let num_rows = self.num_rows();
        let num_cols = self.num_cols();
        let base = num_cols - num_already_fixed_cols + num_inequalities + num_basic_equalities - num_rows;

        let degenerate_column_share =
            if base > 0 { 1.0 - (num_fixed_cols + num_fixed_rows) as f64 / base as f64 } else { 0.0 };

        let var_cons_ratio = if num_rows > 0 {
            (num_cols + num_inequalities + num_basic_equalities
                - num_fixed_cols
                - num_fixed_rows
                - num_already_fixed_cols) as f64
                / num_rows as f64
        } else {
            1.0
        };
        let fac1 =
            if degenerate_column_share < 0.8 { 1.0 } else { 10.0f64.powf(10.0 * (degenerate_column_share - 0.7)) };
        let fac2 = if var_cons_ratio < 2.0 { 1.0 } else { 10.0 * var_cons_ratio };

        fac1 * fac2
    }

    pub fn scaled_optimal(status: Status) -> bool {
        matches!(
            status,
            Status::kOptimal | Status::kUnscaledDualFeasible | Status::kUnscaledPrimalFeasible | Status::kUnscaledInfeasible
        )
    }

    pub fn unscaled_primal_feasible(status: Status) -> bool {
        matches!(status, Status::kOptimal | Status::kUnscaledPrimalFeasible)
    }

    pub fn unscaled_dual_feasible(status: Status) -> bool {
        matches!(status, Status::kOptimal | Status::kUnscaledDualFeasible)
    }

    pub fn recover_basis(&mut self) {
        if let Some(basis) = &self.basischeckpoint {
            let basis = Arc::clone(basis);
            self.lpsolver.set_basis(&basis, "HighsLpRelaxation::recoverBasis");
            self.currentbasisstored = true;
        }
    }

    /// `setObjectiveLimit(objlim = kHighsInf)`.
    pub(super) fn set_objective_limit(&mut self, ms: MipView<'_>, objlim: f64) {
        let mipdata = ms.mipdata();
        let offset = if mipdata.progress.objective_function.is_integral() {
            0.5 / mipdata.progress.objective_function.integral_scale()
        } else {
            max_f(1000.0 * mipdata.progress.feastol, objlim.abs() * kHighsTiny)
        };

        self.objective_limit = objlim;
        self.lpsolver.set_option_value("objective_bound", objlim + offset);
    }

    pub fn get_stored_basis(&self) -> Option<Arc<StoredBasis>> {
        self.basischeckpoint.clone()
    }

    pub fn set_stored_basis(&mut self, basis: Option<Arc<StoredBasis>>) {
        self.basischeckpoint = basis;
        self.currentbasisstored = false;
    }



    pub fn num_rows(&self) -> HighsInt {
        self.lpsolver.get_num_row()
    }

    pub fn num_cols(&self) -> HighsInt {
        self.lpsolver.get_num_col()
    }

    pub fn num_nonzeros(&self) -> HighsInt {
        self.lpsolver.get_num_nz()
    }

    /// Ids for `n` LP rows, unique in the process. The first one is returned.
    pub fn take_row_ids(n: u64) -> u64 {
        static NEXT_LP_ROW_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        NEXT_LP_ROW_ID.fetch_add(n, std::sync::atomic::Ordering::Relaxed)
    }

    /// Marks the cuts of a pool that are rows of this LP
    pub fn mark_cuts(&self, cutpoolindex: HighsInt, in_lp: &mut [u8]) {
        for row in &self.lprows {
            if row.origin == kCutPool && row.cutpoolindex == cutpoolindex {
                in_lp[row.index as usize] = 1;
            }
        }
    }

    pub fn is_model_row(&self, row: HighsInt) -> bool {
        self.lprows[row as usize].origin == kModel
    }

    pub(super) fn add_cuts(&mut self, ms: CutView<'_>, local: &HighsCutPool, cutset: &mut HighsCutSet) {
        let numcuts = cutset.num_cuts();
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lprows.len() as HighsInt);
        if numcuts > 0 {
            self.status = Status::kNotSet;
            self.node_lp_version += 1;
            self.currentbasisstored = false;
            self.basischeckpoint = None;

            self.lprows.reserve(numcuts as usize);
            // with mip_warm_install a cut row takes the id of its pool slot, so a cut
            // has the same id in every LP; otherwise every row gets its own
            let first_id = if self.slot_ids { 0 } else { Self::take_row_ids(numcuts as u64) };
            for i in 0..numcuts as usize {
                let mut row = LpRow::cut(cutset.cutindices[i], cutset.cutpools[i], first_id + i as u64);
                if self.slot_ids {
                    row.id = row.pool(ms, local).get_cut_id(row.index);
                }
                self.lprows.push(row);
            }

            let success = self.lpsolver.add_rows(
                numcuts,
                &cutset.lower_,
                &cutset.upper_,
                cutset.ar_value_.len() as HighsInt,
                &cutset.ar_start_,
                &cutset.ar_index_,
                &cutset.ar_value_,
            ) == HighsStatus::kOk;
            debug_assert!(success);
            let _ = success;
            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
            cutset.clear();
        }
    }

    pub(super) fn reset_ages(&mut self, ms: MipView<'_>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);

        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid
            || self.lpsolver.get_info().max_dual_infeasibility > ms.mipdata().progress.feastol
            || !self.lpsolver.get_solution().dual_valid
        {
            return;
        }

        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let dual_feasibility_tolerance = self.lpsolver.get_options().dual_feasibility_tolerance;

        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] != HighsBasisStatus::kBasic
                && self.lpsolver.get_solution().row_dual[iu].abs() > dual_feasibility_tolerance
            {
                self.lprows[iu].age = 0;
            }
        }
    }

    pub fn notify_cut_pools_lp_copied(&mut self, ms: &HighsMipSolver, n: HighsInt) {
        for (pool, cut) in self.copied_cuts(ms.num_row()) {
            ms.mipdata().cutpools[pool].increase_num_lps(cut, n);
        }
    }

    pub(super) fn copied_cuts(&self, modelrows: HighsInt) -> impl Iterator<Item = (usize, HighsInt)> {
        (modelrows..self.num_rows()).filter_map(|i| {
            let row = &self.lprows[i as usize];
            (row.origin == kCutPool).then_some((row.cutpoolindex as usize, row.index))
        })
    }

    /// The LP is left unsolved if that removes a row, see `PendingSolve`
    pub(super) fn remove_worker_specific_rows(&mut self, nummodelrows: HighsInt, firstrootbasis: &HighsBasis) {
        let nlprows = self.num_rows();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lprows[iu].cutpoolindex > 0 {
                if ndelcuts == 0 {
                    deletemask.resize(nlprows as usize, 0);
                }
                ndelcuts += 1;
                deletemask[iu] = 1;
            }
        }

        if ndelcuts > 0 {
            let mut root_basis = firstrootbasis.clone();
            root_basis.row_status.resize(self.num_rows() as usize, HighsBasisStatus::kBasic);
            self.get_lp_solver_mut().set_basis(&root_basis, "");
            self.pending_solve = PendingSolve::kOriginal;
            self.delete_cut_rows(nummodelrows, ndelcuts, &mut deletemask);
        }
    }

    /// `removeCuts(ndelcuts, deletemask)`.
    pub(super) fn remove_cuts_masked(
        &mut self, ms: MipView<'_>, local: &HighsCutPool, global: &HighsDomain, ndelcuts: HighsInt,
        deletemask: &mut Vec<HighsInt>,
    ) {
        if ndelcuts > 0 {
            self.delete_cut_rows(ms.num_row(), ndelcuts, deletemask);
            self.solve_without_rows(LpContext { ms, local, global, ahead: None });
        }
    }

    /// `removeCuts(ndelcuts, deletemask, solve = false)`
    fn delete_cut_rows(&mut self, modelrows: HighsInt, ndelcuts: HighsInt, deletemask: &mut Vec<HighsInt>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        if ndelcuts > 0 {
            let mut basis = self.lpsolver.get_basis().clone();
            let nlprows = self.lpsolver.get_num_row();
            self.lpsolver.delete_rows_by_mask(deletemask);
            self.node_lp_version += 1;
            for i in modelrows..nlprows {
                let iu = i as usize;
                if deletemask[iu] >= 0 {
                    let d = deletemask[iu] as usize;
                    self.lprows[d] = self.lprows[iu];
                    basis.row_status[d] = basis.row_status[iu];
                }
            }

            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);

            let newlen = basis.row_status.len() - ndelcuts as usize;
            basis.row_status.truncate(newlen);
            let newlen = self.lprows.len() - ndelcuts as usize;
            self.lprows.truncate(newlen);

            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lprows.len() as HighsInt);
            basis.debug_origin_name = "HighsLpRelaxation::removeCuts".to_string();
            self.lpsolver.set_basis(&basis, "");
        }
    }

    /// `removeObsoleteRows(notifyPool = true)`.
    pub(super) fn remove_obsolete_rows(&mut self, ms: MipView<'_>, pool: &mut HighsCutPool, notify_pool: bool, global: &HighsDomain) {
        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] == HighsBasisStatus::kBasic {
                if ndelcuts == 0 {
                    deletemask.resize(nlprows as usize, 0);
                }
                ndelcuts += 1;
                deletemask[iu] = 1;
                if notify_pool {
                    debug_assert_eq!(pool.index_, self.lprows[iu].cutpoolindex);
                    pool.lp_cut_removed(self.lprows[iu].index);
                }
            }
        }

        self.remove_cuts_masked(ms, pool, global, ndelcuts, &mut deletemask);
    }

    /// `performAging(deleteRows = false)`.
    pub(super) fn perform_aging(&mut self, ms: MipView<'_>, mut pools: Option<LpCutPools<'_>>, global: &HighsDomain) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        let delete_rows = pools.is_some();
        let mut agelimit: HighsInt;

        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid
            || self.lpsolver.get_info().max_dual_infeasibility > ms.mipdata().progress.feastol
            || !self.lpsolver.get_solution().dual_valid
        {
            return;
        }

        if delete_rows {
            agelimit = ms.options().mip_lp_age_limit;

            self.epochs += 1;
            if self.epochs % std::cmp::max(agelimit >> 1, 2 as HighsInt) as usize != 0 {
                agelimit = kHighsIInf;
            } else if (self.epochs as HighsInt) < agelimit {
                agelimit = self.epochs as HighsInt;
            }
        } else {
            if self.last_age_call == self.numlpiters {
                return;
            }
            agelimit = kHighsIInf;
        }

        self.last_age_call = self.numlpiters;

        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let dual_feasibility_tolerance = self.lpsolver.get_options().dual_feasibility_tolerance;
        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] == HighsBasisStatus::kBasic {
                self.lprows[iu].age += (delete_rows || self.lprows[iu].age != 0) as HighsInt;
                if self.lprows[iu].age > agelimit {
                    if ndelcuts == 0 {
                        deletemask.resize(nlprows as usize, 0);
                    }
                    ndelcuts += 1;
                    deletemask[iu] = 1;
                    pools.as_mut().expect("only deletion passes expire rows").removed(self.lprows[iu]);
                }
            } else if self.lpsolver.get_solution().row_dual[iu].abs() > dual_feasibility_tolerance {
                self.lprows[iu].age = 0;
            }
        }

        if let Some(pools) = pools {
            self.remove_cuts_masked(ms, pools.local, global, ndelcuts, &mut deletemask);
        }
    }

    /// `removeCuts()`.
    pub(super) fn remove_cuts(&mut self, ms: MipView<'_>, mut pools: LpCutPools<'_>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        let nlprows = self.lpsolver.get_num_row();
        let modelrows = ms.num_row();

        self.lpsolver.delete_rows_by_range(modelrows, nlprows - 1);
        self.node_lp_version += 1;
        for i in modelrows..nlprows {
            let iu = i as usize;
            if self.lprows[iu].origin == kCutPool {
                pools.removed(self.lprows[iu]);
            }
        }
        self.lprows.truncate(modelrows as usize);
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
    }

    /// `flushDomain(domain, continuous = false)`.
    pub fn flush_domain(&mut self, domain: &mut HighsDomain, continuous: bool) {

        if !domain.get_changed_cols().is_empty() {
            self.currentbasisstored = false;
            if !continuous {
                domain.remove_continuous_changed_cols();
            }
            let num_chg_cols = domain.get_changed_cols().len();
            if num_chg_cols == 0 {
                return;
            }
            let chg_cols = domain.get_changed_cols();
            for i in 0..num_chg_cols {
                let col = chg_cols[i] as usize;
                self.col_lb_buffer[i] = domain.col_lower_[col];
                self.col_ub_buffer[i] = domain.col_upper_[col];
            }

            self.lpsolver.change_cols_bounds_by_set(
                num_chg_cols as HighsInt,
                chg_cols,
                &self.col_lb_buffer,
                &self.col_ub_buffer,
            );

            domain.clear_changed_cols();
        }
    }

    /// `getDualProof(inds, vals, rhs, len)`: (inds, vals, rhs).
    pub fn get_dual_proof(&self) -> (&[HighsInt], &[f64], f64) {
        (&self.dualproofinds, &self.dualproofvals, self.dualproofrhs)
    }

    pub fn get_lp_solver(&self) -> &Highs {
        &self.lpsolver
    }

    pub fn get_lp_solver_mut(&mut self) -> &mut Highs {
        &mut self.lpsolver
    }

    pub fn get_fractional_integers(&self) -> &Vec<(HighsInt, f64)> {
        &self.fractionalints
    }

    pub fn get_fractional_integers_mut(&mut self) -> &mut Vec<(HighsInt, f64)> {
        &mut self.fractionalints
    }

    pub fn get_objective(&self) -> f64 {
        self.objective
    }

    /// What the last LP gives as a lower bound, if it is dual feasible
    pub fn get_objective_bound(&self) -> f64 {
        debug_assert!(!self.bound_is_due, "finish_objective_bound is missing");
        self.objective_bound
    }

    /// Whether the duals prove the objective of the last LP, up to that tolerance
    pub(super) fn objective_proven(&self, ms: MipView<'_>) -> bool {
        self.get_objective_bound() >= self.objective - Self::objective_tolerance(ms, self.objective)
    }

    /// None unless the last LP is infeasible and its ray doesn't prove that
    pub fn get_unproven_ray_cols(&self) -> Option<&[HighsInt]> {
        self.has_unproven_ray.then_some(&self.unproven_ray_cols[..])
    }

    /// `repairMultipliers`, see `highs_lp_repair`
    #[allow(clippy::too_many_arguments)]
    pub(super) fn repair_multipliers(
        ms: MipView<'_>, solver: &mut Highs, col_lower: &mut [f64], col_upper: &mut [f64], max_loss: f64, ray: bool,
        multipliers: &mut [f64], row_values: &mut Vec<f64>, cost_errors: &[f64],
    ) -> Vec<f64> {
        crate::mip::highs_lp_repair::repair_multipliers(
            ms, solver, col_lower, col_upper, max_loss, ray, multipliers, row_values, cost_errors,
        )
    }

    /// `setIterationLimit(limit = kHighsIInf)`.
    pub fn set_iteration_limit(&mut self, limit: HighsInt) {
        self.lpsolver.set_option_value("simplex_iteration_limit", limit);
    }

    pub fn set_solved_first_lp(&mut self, solved_first_lp: bool) {
        self.solved_first_lp = solved_first_lp;
    }
}

#[test]
fn only_a_fresh_serial_proof_publishes_a_clique() {
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::mip::highs_mip_solver_data::HighsMipSolverData;

    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let mut model = HighsLp::default();
    model.num_col_ = 2;
    model.col_cost_ = vec![1.0, 1.0];
    model.col_lower_ = vec![0.0; 2];
    model.col_upper_ = vec![1.0; 2];
    model.integrality_ = vec![HighsVarType::kInteger; 2];
    model.a_matrix_.num_col_ = 2;
    model.a_matrix_.start_ = vec![0; 3];
    let solution = HighsSolution::default();
    let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &model, &solution, false, 0);
    let mut data = HighsMipSolverData::new(&solver);
    let worker = super::highs_mip_worker::HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
    data.workers.push(worker);
    let (mut round, worker, _) = super::highs_separation::SeparationRound::serial(&solver, &mut data, false);
    let (lp, mut active) = round.search(super::highs_separation::RoundSolver::Serial(&solver), worker);
    let inputs = active.context.inputs();
    let view = active.context.view(&inputs);
    lp.lpsolver.pass_model(model.clone());
    let (mut inds, mut vals, mut rhs) = (Vec::new(), Vec::new(), 0.0);
    lp.hasdualproof = lp.compute_dual_proof(view, active.cutpool, active.global, 1.0, &mut inds, &mut vals, &mut rhs);
    (lp.dualproofinds, lp.dualproofvals, lp.dualproofrhs) = (inds, vals, rhs);
    assert!(lp.hasdualproof);
    assert!(lp.result(view, Status::kOptimal).proof().is_none());
    lp.result(view, Status::kInfeasible).finish(active.global, None);
    assert_eq!(active.mipdata().cliquetable.get_num_entries(), 0);
    lp.result(view, Status::kInfeasible).finish_worker(&mut active);
    assert_eq!(active.mipdata().cliquetable.get_num_entries(), 2);
    assert_eq!(data.cliquetable.get_num_entries(), 2);
}

#[cfg(test)]
#[path = "highs_lp_relaxation_tests.rs"]
mod tests;
