//! Port of the part of `mip/HighsLpRelaxation.h` and `mip/HighsLpRelaxation.cpp` that
//! solves LPs: `run`, `resolveLp`, the node LP kernel in front of simplex, the
//! hand-off to IPM, strong branching, and the solves that go on from an optimal basis.
#![forbid(unsafe_code)]

use crate::util::highs_integers::QuickRound;
use crate::highs_api::highs::Highs;
use crate::io::highs_io::{c_format_g, highs_log_user};
use crate::lp_data::h_const::{
    kBasisValidityInvalid, kCallbackIpmInterrupt, kChooseRecord, kHighsChooseString, kHighsIInf, kHighsInf, kHighsOffString, kHighsOnString,
    kMinimumKktTolerance, kSolutionStatusFeasible, kSubSolverSubMip, HighsBasisStatus, HighsLogType, HighsModelStatus,
};
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling};
use crate::lp_data::highs_options::{hipo_available, kHipoString, kIpxString, kSimplexString, use_ipm};
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_lp_dual_proof::copy_inverse_row;
use crate::mip::highs_lp_relaxation::{pass_lp, HighsLpRelaxation, LpContext, LpDomain, PendingSolve, Status, Unsettled};
use crate::mip::highs_mip_solver_data::{kSolutionSourceSolveLp, kSolutionSourceUnbounded, CutCliques};
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker, MipView};
use crate::mip::highs_node_index::Var;
use crate::mip::highs_node_lp::{smax, smin};
use crate::mip::highs_node_lp_hook::NodeLpHook;
use crate::mip::highs_round_end::HighsRoundEnd;
use crate::mip::highs_trials_ahead::{Ahead, Call, Lendable};
use crate::mip::highs_work_clock::{Cost, HighsWorkClock, Scope};
use crate::parallel::highs_parallel::{num_threads, thread_num, TaskGroup};
use crate::simplex::simplex_const::{kSimplexStrategyDual, kSimplexStrategyPrimal};
use crate::util::h_vector::HVector;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_solver_select::use_solver_selection;
use crate::util::highs_utils::fractionality;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

/// Cap on IPM iterations in MIP LP solves. Of 1309 IPM solves on the
/// benchmark sets, 3 needed more than this
const kMipIpmIterationLimit: HighsInt = 200;

/// The least number of nonzeros for which IPM starts beside simplex in a hand-off. A
/// small LP finishes inside the budget, and starting and stopping IPM beside it costs
/// more than the LP
const kHandoffConcurrentNz: HighsInt = 10000;

/// What a solve has found and only its caller can publish: cliques from its proofs,
/// and a solution. The C++ does so in the middle of the solve. If the solve goes on
/// after a proof, it is unsettled: the caller publishes and calls it again.
#[must_use]
pub(super) struct LpResult<'a> {
    lp: &'a mut HighsLpRelaxation,
    pub status: Status,
    fresh_proof: bool,
    pub candidate: Option<(Vec<f64>, f64, i32)>,
}

impl LpResult<'_> {
    /// A proof for the clique table. Only the solve that produced a proof may publish
    /// it: the LP keeps its buffers for conflict analysis, even across unrelated solves
    pub(super) fn proof(&self) -> Option<(&[HighsInt], &[f64], f64)> {
        self.fresh_proof.then(|| self.lp.get_dual_proof())
    }

    pub(super) fn finish_worker(self, worker: &mut ActiveWorker<'_>) -> Status {
        if let Some(serial) = worker.context.cliques.as_mut()
            && let Some((inds, vals, rhs)) = self.proof()
        {
            serial.extract(worker.global, inds, vals, rhs);
        }
        if let Some((sol, obj, source)) = &self.candidate {
            worker.publish(sol, *obj, *source, true);
        }
        let inputs = worker.context.inputs();
        self.lp.finish_objective_bound(worker.context.view(&inputs), worker.cutpool, worker.global);
        self.status
    }

    /// Extracts the cliques. After it a caller that publishes the candidate itself has
    /// to call `finish_objective_bound`
    pub(super) fn finish(self, global: &mut HighsDomain, cliques: Option<&mut CutCliques<'_>>) -> Status {
        if let Some(serial) = cliques
            && let Some((inds, vals, rhs)) = self.proof()
        {
            serial.extract(global, inds, vals, rhs);
        }
        self.status
    }
}

/// `HighsLpRelaxation::Playground`: solves the LP from a stored basis and restores
/// that basis (and resolves) when dropped. The kernel goes back to its snapshot of the
/// node's basis, HiGHS to its stored iterate
pub struct Playground<'a, 'w> {
    pub(super) lp: &'a mut HighsLpRelaxation,
    pub(super) worker: &'a mut ActiveWorker<'w>,
    iterate_stored: bool,
    /// the node's basis, with mip_node_lp_kernel
    basis: Option<HighsBasis>,
    pub(super) ahead: Option<&'a Call>,
}

impl Playground<'_, '_> {
    fn put_iterate(&mut self) {
        if self.lp.use_node_lp_kernel {
            self.basis = Some(self.lp.lpsolver.get_basis().clone());
        } else {
            self.lp.lpsolver.put_iterate();
        }
    }

    fn get_iterate(&mut self) {
        if let Some(basis) = &self.basis {
            self.lp.lpsolver.set_basis(basis, "HighsLpRelaxation::Playground");
        } else {
            self.lp.lpsolver.get_iterate();
        }
    }

    pub fn solve_lp(&mut self, localdom: &mut Lendable<HighsDomain>) -> Status {
        if self.iterate_stored {
            self.lp.flush_domain(localdom, false);
            self.get_iterate();
        } else {
            debug_assert!(self.lp.get_lp_solver().get_info().valid);
            self.put_iterate();
            self.lp.flush_domain(localdom, false);
            self.iterate_stored = true;
        }

        self.lp.in_strong_branching = true;
        let status = self.run(false, Some(localdom));
        self.lp.in_strong_branching = false;
        status
    }

    fn run(&mut self, resolve_on_error: bool, trial: Option<&Lendable<HighsDomain>>) -> Status {
        loop {
            self.lp.fixed_node_lp_start = true;
            let inputs = self.worker.context.inputs();
            let ms = self.worker.context.view(&inputs);
            let cx = LpContext {
                ms, local: self.worker.cutpool, global: self.worker.global,
                ahead: self.ahead.zip(trial).map(|(call, domain)| Ahead { call, ms, domain }),
            };
            let status = self.lp.run_or_go_on(cx, resolve_on_error, &mut ms.profiling(), self.worker.get_upper_limit());
            self.lp.fixed_node_lp_start = false;
            let status = self.lp.result(ms, status).finish_worker(self.worker);
            if !self.lp.is_unsettled() {
                return status;
            }
        }
    }
}

impl Drop for Playground<'_, '_> {
    fn drop(&mut self) {
        // Before the LP of the node is solved again
        if let Some(call) = self.ahead.take() {
            call.stop();
        }
        if !self.iterate_stored {
            return;
        }
        self.get_iterate();
        // Probing a branch is optional, restoring the node LP is not.
        if self.run(true, None) == Status::kError {
            self.lp.status = Status::kError;
        }
        // The node LP kernel can end at other duals than before
        if self.lp.node_lp_solved {
            let inputs = self.worker.context.inputs();
            let ms = self.worker.context.view(&inputs);
            let objective = self.lp.objective;
            self.lp.objective_bound =
                self.lp.compute_objective_bound(ms, self.worker.cutpool, self.worker.global, objective);
        }
    }
}

/// IPM and crossover on the root LP, on another thread while simplex still tries
struct ConcurrentIpm {
    group: TaskGroup<'static>,
    stop: Arc<AtomicBool>,
    result: mpsc::Receiver<(Highs, Option<HighsModelStatus>, HighsProfiling, usize)>,
}

impl ConcurrentIpm {
    fn start(mut ipm: Highs, use_hipo: bool, submip: bool, profiling: &HighsProfiling) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let interrupt = Arc::clone(&stop);
        ipm.set_callback(move |_, _, _, data_in| {
            if interrupt.load(Ordering::SeqCst) {
                data_in.user_interrupt = true;
            }
        });
        ipm.start_callback(kCallbackIpmInterrupt);
        let mut profile = profiling.for_worker(submip);
        let (send, result) = mpsc::channel();
        let group = TaskGroup::new();
        let stop_ipm = Arc::clone(&stop);
        group.spawn(move || {
            let failed = optimize_ipm(&mut ipm, use_hipo, Some(&stop_ipm), submip, &mut profile);
            let _ = send.send((ipm, failed, profile, thread_num() as usize));
        });
        ConcurrentIpm { group, stop, result }
    }

    fn wait(self, profiling: &mut HighsProfiling) -> (Highs, Option<HighsModelStatus>) {
        self.group.task_wait();
        let (ipm, failed, mut profile, thread) = self.result.recv().expect("the IPM of the root LP has ended");
        profiling.merge_worker(&mut profile, thread);
        (ipm, failed)
    }

    fn cancel(self, profiling: &mut HighsProfiling) {
        self.stop.store(true, Ordering::SeqCst);
        self.wait(profiling);
    }
}

/// Solves the LP set up by `setup_ipm`. A stop requested through stop_ipm interrupts
/// IPM and skips the IPX fallback. Returns the status of HiPO if it has failed
fn optimize_ipm(
    ipm: &mut Highs,
    use_hipo: bool,
    stop_ipm: Option<&AtomicBool>,
    submip: bool,
    profiling: &mut HighsProfiling,
) -> Option<HighsModelStatus> {
    profiling.solve_call("LP3", submip);
    ipm.optimize_lp_with_profile(profiling);
    if !use_hipo || ipm.get_basis().valid || stop_ipm.is_some_and(|stop| stop.load(Ordering::SeqCst)) {
        return None;
    }
    // HiPO has failed to get a solution, so try IPX
    let failed = *ipm.get_model_status();
    ipm.set_option_value("solver", kIpxString);
    profiling.solve_call("LP4", submip);
    ipm.optimize_lp_with_profile(profiling);
    Some(failed)
}

fn objective_of(ms: MipView<'_>, sol: &[f64]) -> f64 {
    let mut objective = HighsCDouble::from(0.0);
    for (i, &value) in sol[..ms.num_col() as usize].iter().enumerate() {
        objective += HighsCDouble::from(value) * ms.col_costs()[i];
    }
    objective.to_f64()
}

impl HighsLpRelaxation {
    /// `playground()`.
    pub(super) fn playground<'a, 'w>(
        &'a mut self, worker: &'a mut ActiveWorker<'w>, ahead: Option<&'a Call>,
    ) -> Playground<'a, 'w> {
        Playground { lp: self, worker, iterate_stored: false, basis: None, ahead }
    }

    /// Whether the node LP kernel has solved the LP. If not, HiGHS has to
    fn solve_node_lp(&mut self, cx: LpContext<'_>) -> bool {
        self.node_lp_solved = false;
        let options = self.lpsolver.get_options();
        if !self.use_node_lp_kernel
            || options.presolve == kHighsOnString
            || options.simplex_strategy == kSimplexStrategyPrimal
            || !self.lpsolver.get_basis().valid
        {
            return false;
        }
        let mut kernel = self.node_lp.take().unwrap_or_default();
        kernel.second_try = cx.ms.options().mip_node_lp_second_try;
        let progress = cx.ms.mipdata().progress;
        kernel.mip_tolerance = progress.feastol;
        kernel.mip_offset = cx.ms.model().offset_;
        kernel.integral_objective = progress.objective_function.is_integral();
        if kernel.version != self.node_lp_version {
            kernel.moves = self.proof_moves(cx);
        }
        self.node_lp_solved = kernel.solve_ahead(
            &mut self.lpsolver,
            self.node_lp_version,
            self.in_strong_branching,
            self.fixed_node_lp_start,
            cx.ahead,
        );
        self.node_lp = Some(kernel);
        self.node_lp_solved
    }

    /// The basis inverse, if the node LP kernel solved the last LP
    pub fn has_node_lp_inverse(&self) -> bool {
        self.node_lp_solved && self.kernel().live && self.kernel().version == self.node_lp_version
    }
    fn kernel(&self) -> &NodeLpHook {
        self.node_lp.as_deref().expect("the node LP kernel solved the last LP")
    }
    /// `nodeLpBasicVariables()` is this and then `node_lp_basic_variables`
    pub fn list_node_lp_basic_variables(&mut self) {
        self.node_lp.as_mut().expect("the node LP kernel solved the last LP").list_basic_variables();
    }
    pub fn node_lp_basic_variables(&self) -> &[HighsInt] {
        self.kernel().basic_variables()
    }
    pub fn node_lp_edge_weights(&self) -> &[f64] {
        self.kernel().edge_weights()
    }
    /// Its rows for a list of basic variables. The kernel solves for them together, so
    /// after the start every row has to be read, in the order of the list
    pub fn start_node_lp_inverse_rows(&mut self, vars: &[HighsInt]) {
        let kernel = self.node_lp.as_mut().expect("the node LP kernel solved the last LP");
        kernel.rows.start(vars.iter().map(|&var| Var::new(var as usize)));
    }
    pub fn next_node_lp_inverse_row(&mut self, row_ep: &mut HVector) {
        let kernel = self.node_lp.as_mut().expect("the node LP kernel solved the last LP");
        copy_inverse_row(&kernel.rows.next(&mut kernel.K), row_ep);
    }

    /// Makes integer columns of a point from the node LP kernel exact integers, if the
    /// point can improve on the incumbent.
    ///
    /// Simplex ends with values from a fresh factor, where an integer column is mostly
    /// an exact integer. The kernel ends with updated values, which can be a few units
    /// of rounding off, and a big-M coefficient turns 1e-16 into a visible violation of
    /// a row. Larger misses are the LP's own and stay.
    pub(super) fn round_node_lp_point(&self, ms: MipView<'_>, upper_bound: f64, point: &mut Vec<f64>, obj: f64) {
        if !self.node_lp_solved || obj >= upper_bound {
            return;
        }
        let mipdata = ms.mipdata();
        let epsilon = mipdata.progress.epsilon;

        let mut rounded = point.clone();
        // Not over integral_cols, which leaves out the columns fixed since
        for i in 0..ms.num_col() {
            if !ms.is_col_integral(i) {
                continue;
            }
            let i = i as usize;
            let nearest = point[i].quick_round();
            if (point[i] - nearest).abs() <= epsilon {
                rounded[i] = nearest;
            }
        }
        if rounded == *point {
            return;
        }

        // A continuous column can lean on the error, as x <= M y does: no row may
        // become violated, or more violated than it was
        for i in 0..ms.num_row() {
            let mut before = HighsCDouble::from(0.0);
            let mut after = HighsCDouble::from(0.0);
            let (inds, vals) = mipdata.get_row(i);
            for (&col, &val) in inds.iter().zip(vals) {
                let value = HighsCDouble::from(val);
                before += value * point[col as usize];
                after += value * rounded[col as usize];
            }
            let violation = |activity: HighsCDouble| {
                let mut worst = 0.0;
                if ms.row_lower(i) != -kHighsInf {
                    worst = (ms.row_lower(i) - activity).to_f64();
                }
                if ms.row_upper(i) != kHighsInf {
                    worst = smax(worst, (activity - ms.row_upper(i)).to_f64());
                }
                worst
            };
            if violation(after) > smax(violation(before), epsilon) {
                return;
            }
        }
        *point = rounded;
    }

    /// Limits the next solve to the time that the MIP has left. The LP solver's clock
    /// runs only while it solves, so a limit set earlier is too late
    fn pass_time_left(&mut self, ms: MipView<'_>) {
        let left = self.lpsolver.get_run_time() + ms.options().time_limit - ms.timer().read(0);
        self.lpsolver.set_option_value("time_limit", smax(left, 0.0));
    }

    /// The solve after rows are removed. A failed one leaves a solution that predates
    /// the removal; any other status, such as a cutoff at the objective bound, is a
    /// valid result
    pub(super) fn solve_without_rows(&mut self, cx: LpContext<'_>) {
        let mut profile = cx.ms.profiling();
        profile.solve_call("LP0", cx.ms.submip());
        if !self.solve_node_lp(cx) && self.lpsolver.optimize_lp_with_profile(&mut profile) == HighsStatus::kError {
            self.status = Status::kError;
        }
    }

    /// For a node without a basis to start from. `solvePendingLp`: solves the LP if
    /// `remove_worker_specific_rows` has put that off
    pub(super) fn cold_install(&mut self, ms: MipView<'_>, local: &HighsCutPool, global: &HighsDomain) {
        let is_copy = match std::mem::take(&mut self.pending_solve) {
            PendingSolve::kNone => return,
            pending => pending == PendingSolve::kCopy,
        };
        // The clock of the round leaves this solve out, as it is not for a node
        let _uncounted = Scope::new(false);
        self.pass_time_left(ms);
        self.solve_without_rows(LpContext { ms, local, global, ahead: None });
        if !is_copy {
            return;
        }
        // As a copy of the solved LP: it has the basis and nothing else
        let basis = self.lpsolver.get_basis().clone();
        self.node_lp = None;
        self.node_lp_solved = false;
        self.lpsolver.clear_solver();
        self.lpsolver.set_basis(&basis, "");
    }

    /// Go on from the optimal basis of the last LP for more accurate duals.
    /// `resolve` is `resolve_lp` with the domain, and publishes what it finds
    pub(super) fn improve_duals(&mut self, mut resolve: impl FnMut(&mut Self) -> Status) -> Status {
        let basis = self.lpsolver.get_basis().clone();
        let dual_tolerance = self.lpsolver.get_options().dual_feasibility_tolerance;
        self.lpsolver.set_option_value("dual_feasibility_tolerance", kMinimumKktTolerance);
        resolve(self);
        self.lpsolver.set_option_value("dual_feasibility_tolerance", dual_tolerance);
        if self.status == Status::kError {
            // No result, such as at an iteration limit, so return to the first one
            self.lpsolver.set_basis(&basis, "HighsLpRelaxation::improveDuals");
            resolve(self);
        }
        self.status
    }

    /// Whether the last LP ends at an integral solution that is better than the
    /// incumbent, but violates the model. `upper_bound` is that of the worker in a
    /// parallel search, and otherwise that of the MIP.
    ///
    /// Presolve scales rows down, and the LP keeps its tolerance for them. An integer
    /// column can also miss its value by the tolerance, and a row by much more. So the
    /// solution can violate the model, and be better than any that does not
    pub(super) fn solution_violates_model(&self, ms: MipView<'_>, upper_bound: f64) -> bool {
        if !Self::unscaled_primal_feasible(self.status) || !self.fractionalints.is_empty() {
            return false;
        }
        self.objective < upper_bound
            && !HighsMipWorker::transform_new_integer_feasible_solution(
                ms,
                ms.mipdata().progress,
                &self.lpsolver.get_solution().col_value,
            )
            .0
    }

    /// Go on from the optimal basis of the last LP for a more accurate solution. If a
    /// solution is returned, the caller gives it to `add_repaired_incumbent`, or to
    /// `solutions_to_repair_` of a worker in a parallel search
    #[must_use]
    pub(super) fn improve_primal(
        &mut self,
        epsilon: f64,
        mut resolve: impl FnMut(&mut Self) -> Status,
    ) -> (Status, Option<Vec<f64>>) {
        let basis = self.lpsolver.get_basis().clone();
        let solution = self.lpsolver.get_solution().col_value.clone();
        let primal_tolerance = self.lpsolver.get_options().primal_feasibility_tolerance;
        self.lpsolver.set_option_value("primal_feasibility_tolerance", kMinimumKktTolerance);
        self.integrality_tolerance = epsilon;
        resolve(self);
        self.integrality_tolerance = kHighsInf;
        self.lpsolver.set_option_value("primal_feasibility_tolerance", primal_tolerance);
        // The smaller tolerance can make rows contradict each other that only differ by
        // rounding errors. So without a proof return to the first solution
        if !Self::scaled_optimal(self.status) && self.status != Status::kInfeasible {
            self.lpsolver.set_basis(&basis, "HighsLpRelaxation::improvePrimal");
            resolve(self);
        }
        // The callers only take an integral solution that is feasible in the unscaled
        // LP, and else the search branches. So the first solution has to become an
        // incumbent here, if it can be repaired
        let repair = Self::scaled_optimal(self.status)
            && (!Self::unscaled_primal_feasible(self.status) || !self.fractionalints.is_empty());
        (self.status, repair.then_some(solution))
    }

    pub(super) fn result(&mut self, ms: MipView<'_>, status: Status) -> LpResult<'_> {
        let fresh_proof =
            self.is_unsettled() || status == Status::kInfeasible && self.hasdualproof && !self.proof_published;
        let mut candidate = None;
        if status == Status::kUnbounded
            && self.lpsolver.get_info().primal_solution_status == kSolutionStatusFeasible
        {
            let sol = &self.lpsolver.get_solution().col_value;
            candidate =
                ms.mipdata().feasible_objective(ms, sol).map(|obj| (sol.clone(), obj, kSolutionSourceUnbounded));
        }
        LpResult { lp: self, status, fresh_proof, candidate }
    }

    /// `resolveLp(domain = nullptr)`, with all that it finds published
    pub(super) fn resolve_worker_lp(
        &mut self,
        worker: &mut ActiveWorker<'_>,
        mut changes: Option<&mut HighsDomain>,
    ) -> Status {
        loop {
            let domain = LpDomain::Local { changes: changes.as_deref_mut(), global: worker.global };
            let inputs = worker.context.inputs();
            let ms = worker.context.view(&inputs);
            let upper_bound = if ms.parallel() { worker.state.upper_bound } else { inputs.progress.upper_bound };
            let result = self.resolve_lp_with_bound(ms, worker.cutpool, domain, worker.get_upper_limit(), upper_bound);
            let status = result.finish_worker(worker);
            if !self.is_unsettled() {
                return status;
            }
        }
    }

    /// `resolveLp(domain = nullptr)`. While `is_unsettled` after it, the caller has to
    /// call it again once the result is published
    pub(super) fn resolve_lp(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        domain: LpDomain<'_>,
        upper_limit: f64,
    ) -> LpResult<'_> {
        self.resolve_lp_with_bound(ms, local, domain, upper_limit, ms.mipdata().progress.upper_bound)
    }

    fn resolve_lp_with_bound(
        &mut self,
        ms: MipView<'_>,
        local: &HighsCutPool,
        mut domain: LpDomain<'_>,
        upper_limit: f64,
        upper_bound: f64,
    ) -> LpResult<'_> {
        let mipdata = ms.mipdata();
        let feastol = mipdata.progress.feastol;
        let continuous = matches!(domain, LpDomain::Root(_));
        self.fractionalints.clear();
        self.bound_is_due = false;
        let mut rounded = None;

        // `do { ... } while (solveagain)`: `continue` solves again.
        loop {
            if let Some(d) = domain.changes()
                && !self.is_unsettled()
            {
                self.flush_domain(d, continuous);
            }
            let cx = LpContext { ms, local, global: domain.global(), ahead: None };
            self.status = self.run_or_go_on(cx, true, &mut ms.profiling(), upper_limit);

            match self.status {
                Status::kUnscaledInfeasible
                | Status::kUnscaledDualFeasible
                | Status::kUnscaledPrimalFeasible
                | Status::kOptimal => {
                    let mut fracints: HighsHashTable<HighsInt, (f64, i32)> =
                        HighsHashTable::with_capacity(self.max_num_fractional as u64);
                    // The same without the columns that symmetry has put in the place of
                    // others, once there is one
                    let mut roundints: Option<HighsHashTable<HighsInt, (f64, i32)>> = None;
                    let sym_branching_col =
                        self.adjust_sym_branching_col && mipdata.symmetries.column_to_orbitope.size() != 0;

                    let mut roundable = true;
                    let max_fractionality = smin(feastol, self.integrality_tolerance);

                    for &i in mipdata.integral_cols {
                        let iu = i as usize;
                        let sol = self.lpsolver.get_solution();
                        let lp = self.lpsolver.get_lp();
                        // for the fractionality we assume that LP bounds are not violated
                        // bounds that are violated by the unscaled LP are indicated by the
                        // return status already
                        let mut val = smax(smin(sol.col_value[iu], lp.col_upper_[iu]), lp.col_lower_[iu]);

                        if fractionality(val, None) > max_fractionality {
                            let mut col = i;
                            roundable = roundable && (mipdata.uplocks[iu] == 0 || mipdata.downlocks[iu] == 0);

                            let mut subst = mipdata.cliquetable.get_substitution(col);
                            while let Some(sb) = subst {
                                let rcol = sb.replace.col() as usize;
                                if lp.col_lower_[rcol] == lp.col_upper_[rcol] {
                                    if let Some(d) = domain.changes() {
                                        d.fix_col(
                                            mipdata.propagation(),
                                            col,
                                            sb.replace.weight(&lp.col_lower_),
                                            Reason::unspecified(),
                                        );
                                        if d.infeasible() {
                                            self.objective = kHighsInf;
                                            self.status = Status::kInfeasible;
                                            return LpResult {
                                                status: self.status,
                                                lp: self,
                                                fresh_proof: false,
                                                candidate: None,
                                            };
                                        }
                                    } else {
                                        break;
                                    }
                                }

                                // Spot cases where a global domain change during the
                                // search has led to a clique and the local domain has
                                // branched into a state where the clique subst. would be
                                // invalid for the local domain.
                                // TODO: Turn into assert when search becomes parallel
                                if let Some(d) = domain.changes() {
                                    let replace_val = if sb.replace.val() == 0 { 1.0 - val } else { val };
                                    let replace_lb = d.col_lower_[rcol];
                                    let replace_ub = d.col_upper_[rcol];
                                    if (replace_val < replace_lb - feastol) || (replace_val > replace_ub + feastol) {
                                        break;
                                    }
                                }

                                col = sb.replace.col();
                                if sb.replace.val() == 0 {
                                    val = 1.0 - val;
                                }

                                subst = mipdata.cliquetable.get_substitution(col);
                            }

                            if sym_branching_col {
                                let round_col = col;
                                col = mipdata.symmetries.get_branching_column(&lp.col_lower_, &lp.col_upper_, col);
                                if roundable && (roundints.is_some() || col != round_col) {
                                    let roundints = roundints.get_or_insert_with(|| {
                                        // Initialise the data structure with previous
                                        // entries that require no symmetry
                                        let mut entries =
                                            HighsHashTable::with_capacity(self.max_num_fractional as u64);
                                        for entry in fracints.iter() {
                                            entries.insert(*entry.key(), *entry.value());
                                        }
                                        entries
                                    });
                                    let pair = roundints.index_mut(&round_col);
                                    pair.0 += val;
                                    pair.1 += 1;
                                }
                            }

                            let pair = fracints.index_mut(&col);
                            pair.0 += val;
                            pair.1 += 1;
                        } else {
                            if self.lpsolver.get_basis().col_status[iu] == HighsBasisStatus::kBasic {
                                continue;
                            }

                            let globaldom = domain.global();
                            let glb = globaldom.col_lower_[iu];
                            let gub = globaldom.col_upper_[iu];

                            if smin(gub - sol.col_value[iu], sol.col_value[iu] - glb) <= feastol {
                                continue;
                            }

                            let matrix = &lp.a_matrix_;
                            let model_a = &ms.model().a_matrix_;
                            let col_start = matrix.start_[iu] + (model_a.start_[iu + 1] - model_a.start_[iu]);
                            let col_end = matrix.start_[iu + 1];

                            // skip further checks if the column has no entry in any cut
                            if col_start == col_end {
                                continue;
                            }

                            for j in col_start as usize..col_end as usize {
                                let row = matrix.index_[j] as usize;
                                debug_assert!(row as HighsInt >= ms.num_row());

                                // age is already zero, so irrelevant whether we reset it
                                if self.lprows[row].age == 0 {
                                    continue;
                                }

                                // check that row has no slack in the current solution
                                if sol.row_value[row] < lp.row_upper_[row] - feastol {
                                    continue;
                                }

                                self.lprows[row].age = 0;
                            }
                        }
                    }

                    self.max_num_fractional = std::cmp::max(fracints.size() as HighsInt, self.max_num_fractional);

                    if let Some(d) = domain.changes() {
                        if !d.get_changed_cols().is_empty() {
                            // printf("resolving due to fixings of substituted columns\n");
                            continue;
                        }
                    }

                    for it in fracints.iter() {
                        self.fractionalints.push((*it.key(), it.value().0 / it.value().1 as f64));
                    }

                    if roundable && !self.fractionalints.is_empty() {
                        let lp = self.lpsolver.get_lp();
                        let mut roundsol: Vec<f64> = self.lpsolver.get_solution().col_value.clone();

                        let mut round_column = |col: HighsInt, val: f64| {
                            let c = col as usize;
                            // round based on locks and sign of objective coefficient
                            roundsol[c] = if mipdata.uplocks[c] == 0
                                && (ms.col_cost(col) < 0.0 || mipdata.downlocks[c] != 0)
                            {
                                // round up
                                let upper = lp.col_upper_[c];
                                smin(
                                    (val - feastol).quick_ceil(),
                                    if upper == kHighsInf { kHighsInf } else { (upper + feastol).quick_floor() },
                                )
                            } else {
                                // round down
                                let lower = lp.col_lower_[c];
                                smax(
                                    (val + feastol).quick_floor(),
                                    if lower == -kHighsInf { -kHighsInf } else { (lower - feastol).quick_ceil() },
                                )
                            };
                        };

                        if let Some(roundints) = &roundints {
                            for entry in roundints.iter() {
                                round_column(*entry.key(), entry.value().0 / entry.value().1 as f64);
                            }
                        } else {
                            for &(col, val) in &self.fractionalints {
                                round_column(col, val);
                            }
                        }

                        for sb in mipdata.cliquetable.get_substitutions().iter().rev() {
                            let value = roundsol[sb.replace.col() as usize];
                            roundsol[sb.substcol as usize] = if sb.replace.val() == 0 { 1.0 - value } else { value };
                        }

                        let objective = objective_of(ms, &roundsol);
                        self.round_node_lp_point(ms, upper_bound, &mut roundsol, objective);
                        rounded = Some((roundsol, objective, kSolutionSourceSolveLp));
                    }

                    let objective = objective_of(ms, &self.lpsolver.get_solution().col_value);

                    if self.fractionalints.is_empty() && Self::unscaled_primal_feasible(self.status) {
                        // const_cast of the solution in the C++
                        let mut point = std::mem::take(&mut self.lpsolver.solution_.col_value);
                        self.round_node_lp_point(ms, upper_bound, &mut point, objective);
                        self.lpsolver.solution_.col_value = point;
                    }

                    if self.fractionalints.is_empty() && !Self::unscaled_primal_feasible(self.status) {
                        let lp = self.lpsolver.get_lp();
                        let mut fix_sol: Vec<f64> = self.lpsolver.get_solution().col_value.clone();
                        for i in 0..ms.num_col() as usize {
                            if fix_sol[i] < lp.col_lower_[i] {
                                fix_sol[i] = lp.col_lower_[i];
                            } else if fix_sol[i] > lp.col_upper_[i] {
                                fix_sol[i] = lp.col_upper_[i];
                            } else if ms.is_col_integral(i as HighsInt) {
                                fix_sol[i] = fix_sol[i].quick_round();
                            }
                        }

                        if mipdata.feasible_objective(ms, &fix_sol).is_some() {
                            // const_cast of the solution in the C++
                            self.lpsolver.solution_.col_value = fix_sol;
                            if Self::unscaled_dual_feasible(self.status) {
                                self.status = Status::kOptimal;
                            } else {
                                self.status = Status::kUnscaledPrimalFeasible;
                            }
                        }
                    }

                    self.objective = objective;
                    self.objective_bound = -kHighsInf;
                    // In serial work a new incumbent tightens the global domain, and the
                    // bound is computed with that. So it waits until the solution is
                    // published
                    self.bound_is_due = Self::unscaled_dual_feasible(self.status);
                    if ms.parallel() || rounded.is_none() {
                        self.finish_objective_bound(ms, local, domain.global());
                    }
                }
                Status::kInfeasible => {
                    self.objective = kHighsInf;
                    self.objective_bound = kHighsInf;
                }
                _ => {}
            }
            break;
        }

        let status = self.status;
        let mut result = self.result(ms, status);
        result.candidate = rounded.or(result.candidate);
        result
    }

    /// Computes the objective bound of the last LP, if that had to wait until the
    /// solution of a `LpResult` was published. `finish_worker` has done so
    pub(super) fn finish_objective_bound(&mut self, ms: MipView<'_>, local: &HighsCutPool, global: &HighsDomain) {
        if std::mem::take(&mut self.bound_is_due) {
            self.objective_bound = self.compute_objective_bound(ms, local, global, self.objective);
        }
    }

    /// Sets up ipm to solve this LP with IPM and crossover, as after simplex has reached
    /// an iteration limit, and for the hand-off of the first root LP (see
    /// mip_root_lp_handoff). Returns whether it uses HiPO
    fn setup_ipm(&self, ms: MipView<'_>, root_handoff: bool, simplex_iteration_count: HighsInt) -> (Highs, bool) {
        let options = ms.options();
        let mut ipm = Highs::new();
        ipm.set_option_value("output_flag", false);
        // check if only root presolve is allowed
        ipm.set_option_value("presolve", if options.mip_root_presolve_only { kHighsOffString } else { kHighsChooseString });
        // Currently use HiPO by default and take action on failure here. Later pass
        // mip_ipm_solver and take action on failure in solveLp
        let use_hipo = options.mip_ipm_solver == kHipoString
            // The hand-off of the first root LP uses HiPO by default, when it is in the
            // build: on the energy MIPs that reach the budget it beat IPX on 9 of 10.
            // Asked for HiPO without it, ipm would keep its default solver and could
            // repeat with simplex the LP simplex has given up
            || (root_handoff && options.mip_ipm_solver == kHighsChooseString && hipo_available());
        ipm.set_option_value("solver", if use_hipo { kHipoString } else { kIpxString });
        ipm.set_option_value("ipm_iteration_limit", kMipIpmIterationLimit);
        let accepted = pass_lp(options, self.lpsolver.get_lp().clone(), &mut ipm, true);
        debug_assert!(accepted);
        // todo @ Julian : If you remove this you can see the looping on
        // istanbul-no-cutoff
        if !root_handoff {
            ipm.set_option_value("simplex_iteration_limit", simplex_iteration_count);
        }
        // IPM, crossover and the simplex clean-up after it can each be long, so they get
        // the time the MIP has left
        let left = ipm.get_run_time() + options.time_limit - ms.timer().read(0);
        ipm.set_option_value("time_limit", smax(left, 0.0));
        (ipm, use_hipo)
    }

    fn count_solve(&mut self, itercount: HighsInt) {
        self.num_solved += 1;
        if itercount >= 0 {
            self.avg_solve_iters += (itercount as f64 - self.avg_solve_iters) / self.num_solved as f64;
        }
    }

    /// Whether `run` has stopped for its caller to publish the proof of an infeasible
    /// LP. In serial work the cliques of a proof tighten the global domain, and both
    /// the check of the proof and the next proof are computed with that
    pub(super) fn is_unsettled(&self) -> bool {
        self.unsettled.is_some()
    }

    /// `run(resolve_on_error)`, or the rest of it if it is unsettled
    fn run_or_go_on(
        &mut self,
        cx: LpContext<'_>,
        resolve_on_error: bool,
        profiling: &mut HighsProfiling,
        upper_limit: f64,
    ) -> Status {
        let Some(at) = self.unsettled.take() else {
            return self.run(cx, resolve_on_error, profiling, upper_limit);
        };
        self.proof_published = true;
        // The calls of run() around the one that has stopped have put back their options
        let options = self.lpsolver.get_options();
        let (presolve, limit) = (options.presolve.clone(), options.objective_bound);
        let was_retrying = std::mem::replace(&mut self.retrying_after_error, at.retrying_after_error);
        self.lpsolver.set_option_value("presolve", at.presolve.as_str());
        self.lpsolver.set_option_value("objective_bound", at.objective_bound);
        let status = self.settle_infeasible(cx, at.resolve_on_error, at.itercount, profiling, upper_limit);
        self.lpsolver.set_option_value("objective_bound", limit);
        self.lpsolver.set_option_value("presolve", presolve.as_str());
        self.retrying_after_error = was_retrying;
        status
    }

    /// The rest of `run` for an infeasible LP, after `storeDualInfProof`
    fn settle_infeasible(
        &mut self,
        cx: LpContext<'_>,
        resolve_on_error: bool,
        itercount: HighsInt,
        profiling: &mut HighsProfiling,
        upper_limit: f64,
    ) -> Status {
        if self.node_lp_solved || self.infeasibility_proven(cx) {
            self.count_solve(itercount);
            return Status::kInfeasible;
        }
        self.hasdualproof = false;
        // Presolve of the LP leaves no ray, and rounding errors can be the reason
        // for its result, or for the one of simplex. So solve the LP from scratch
        // with simplex and without presolve
        let presolve = self.lpsolver.get_options().presolve.clone();
        if resolve_on_error || presolve != kHighsOffString {
            self.lpsolver.set_option_value("presolve", kHighsOffString);
            self.lpsolver.clear_solver();
            let was_retrying = std::mem::replace(&mut self.retrying_after_error, true);
            let status_from_scratch = self.run(cx, false, profiling, upper_limit);
            self.retrying_after_error = was_retrying;
            self.lpsolver.set_option_value("presolve", presolve.as_str());
            return status_from_scratch;
        }
        // Without a proof the LP says nothing
        if self.hasdualray {
            self.store_unproven_ray_cols(cx.ms);
        }
        self.recover_basis();
        Status::kError
    }

    /// `run(resolve_on_error = true)`.
    pub(super) fn run(
        &mut self,
        cx: LpContext<'_>,
        resolve_on_error: bool,
        profiling: &mut HighsProfiling,
        upper_limit: f64,
    ) -> Status {
        debug_assert!(self.pending_solve == PendingSolve::kNone);
        let ms = cx.ms;
        let options = ms.options();
        self.has_unproven_ray = false;
        self.pass_time_left(ms);
        // lpsolver.setOptionValue("output_flag", true);
        let valid_basis = self.lpsolver.get_basis().valid;

        if profiling.mip_ && !ms.submip() && !self.solved_first_lp {
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "MIP-Timing: {:>11} - start first LP solve (with{} basis)\n",
                    c_format_g(ms.timer().read(0), 2),
                    if valid_basis { "" } else { "out" }
                ),
            );
        }
        // Determine the solver: simplex if there is a basis, otherwise
        // mip_lp_solver, or solver selection if that is "choose"
        let solver = self.lpsolver.get_options().solver.clone();
        // Options that selection changes, which other solves of lpsolver,
        // such as after removing cuts, must see unchanged
        let ipm_iteration_limit = self.lpsolver.get_options().ipm_iteration_limit;
        let solver_select_strategy = self.lpsolver.get_options().solver_select_strategy;
        let solver_select_require_basis = self.lpsolver.get_options().solver_select_require_basis;
        let use_solver: &str = if valid_basis {
            kSimplexString
        } else if use_ipm(&solver) {
            // The last resort at a node with every integer column fixed
            &solver
        } else if use_ipm(&options.mip_lp_solver) {
            if options.mip_lp_solver == kHipoString { kHipoString } else { kIpxString }
        } else if options.mip_lp_solver == kHighsChooseString
            && !self.retrying_after_error
            && use_solver_selection(options.solver_select_strategy)
            && self.lpsolver.get_options().simplex_strategy != kSimplexStrategyPrimal
        {
            // Defer the choice of simplex, IPX or HiPO to solveLp, so
            // that it is made using the LP after any presolve by
            // lpsolver. The MIP solver requires a basis. Primal simplex
            // is only set when the MIP solver must have it
            self.lpsolver.set_option_value("solver_select_strategy", options.solver_select_strategy);
            self.lpsolver.set_option_value("solver_select_require_basis", true);
            // LPs with a simplex iteration limit, such as those in
            // heuristics, have a budget that selected IPM must also
            // respect
            let limited = self.lpsolver.get_options().simplex_iteration_limit < kHighsIInf;
            self.lpsolver
                .set_option_value("ipm_iteration_limit", if limited { kMipIpmIterationLimit } else { kHighsIInf });
            kHighsChooseString
        } else {
            kSimplexString
        };
        // The first root LP of the MIP, without a basis and without an iteration limit of
        // its own, gets a simplex budget of mip_root_lp_handoff_work synthetic ticks. If
        // simplex reaches it, the iteration limit case below solves the LP with IPM and
        // crossover. The budget is a count, so the choice is deterministic
        let first_root_lp = !self.solved_first_lp && !ms.submip() && ms.mipdata().num_restarts == 0;
        let root_handoff = use_solver == kSimplexString
            && !valid_basis
            && first_root_lp
            && !self.retrying_after_error
            && resolve_on_error
            && options.mip_root_lp_handoff
            && options.mip_lp_solver == kHighsChooseString
            && self.lpsolver.get_options().simplex_iteration_limit == kHighsIInf
            && self.lpsolver.get_options().simplex_strategy != kSimplexStrategyPrimal;
        // With more than one thread, IPM starts at once on a copy of the LP and runs
        // beside simplex. The budget still decides which answer is used, so the result is
        // that of the serial hand-off. This changes only when IPM runs, not which answer
        // is used
        let mut handoff_ipm = None;
        if root_handoff {
            self.lpsolver.set_option_value("simplex_work_limit", options.mip_root_lp_handoff_work);
            if num_threads() > 1 && self.lpsolver.get_num_nz() >= kHandoffConcurrentNz {
                let (ipm, use_hipo) = self.setup_ipm(ms, true, 0);
                handoff_ipm = Some(ConcurrentIpm::start(ipm, use_hipo, ms.submip(), profiling));
            }
        }
        let mut callstatus = HighsStatus::kOk;
        self.node_lp_solved = false;
        // Now allowing the use of IPM at the root node
        self.lpsolver.set_option_value("solver", use_solver);
        let use_choose = use_solver == kHighsChooseString;
        // Selection falls back to simplex itself if IPM fails, in solveLp
        let mut use_simplex = !use_ipm(use_solver);
        if !use_simplex {
            debug_assert!(!valid_basis);
            profiling.solve_call("LP1", ms.submip());
            callstatus = self.lpsolver.optimize_lp_with_profile(profiling);
            if callstatus == HighsStatus::kError {
                crate::highs_log_dev!(
                    &options.log_options,
                    HighsLogType::kInfo,
                    "HighsLpRelaxation::run Solver \"{}\" has failed: status = {}, so use simplex\n",
                    use_solver,
                    self.lpsolver.model_status_to_string(*self.lpsolver.get_model_status()),
                );
                self.lpsolver.set_option_value("solver", kSimplexString);
                use_simplex = true;
            }
        }
        if use_simplex {
            let profiling_submip = profiling.is_sub_mip();
            profiling.set_sub_mip(ms.submip());
            if profiling.running(kSubSolverSubMip as HighsInt, kChooseRecord as HighsInt) {
                let thread = profiling.my_thread();
                print!(
                    "HighsLpRelaxation::run Sub-MIP sub-solver clock running on thread {:2} and this is {}MIP\n",
                    thread as i32,
                    if ms.submip() { "sub-" } else { "" }
                );
            }
            profiling.set_sub_mip(profiling_submip);
            profiling.solve_call("LP2", ms.submip());
            let lp = self.lpsolver.get_lp();
            let num_row = lp.num_row_ as i64;
            HighsWorkClock::add(Cost::kLpEntry, lp.num_col_ as i64 + num_row + lp.a_matrix_.num_nz() as i64);
            if self.solve_node_lp(cx) {
                callstatus = HighsStatus::kOk;
            } else {
                // Other threads would go on waiting for a start from the kernel
                if let Some(ahead) = cx.ahead {
                    ahead.call.pools_change();
                }
                callstatus = self.lpsolver.optimize_lp_with_profile(profiling);
                let iterations = self.lpsolver.get_info().simplex_iteration_count.max(0);
                HighsWorkClock::add(Cost::kSimplexRow, iterations as i64 * num_row);
            }
        }
        if root_handoff {
            // No later solve of this LP, at a node or after a restart, may inherit the
            // budget
            self.lpsolver.set_option_value("simplex_work_limit", kHighsInf);
            // Simplex finished inside its budget or failed: the concurrent IPM is not
            // used
            if (callstatus == HighsStatus::kError
                || *self.lpsolver.get_model_status() != HighsModelStatus::kIterationLimit)
                && let Some(ipm) = handoff_ipm.take()
            {
                ipm.cancel(profiling);
            }
            let lp = self.lpsolver.get_lp();
            crate::highs_log_dev!(
                &options.log_options,
                HighsLogType::kInfo,
                "Root LP hand-off: {} rows, {} columns, {} nonzeros, work limit {}, work {}, {} iterations, status {}, {:.2}s\n",
                lp.num_row_,
                lp.num_col_,
                lp.a_matrix_.value_.len(),
                c_format_g(options.mip_root_lp_handoff_work, 4),
                c_format_g(self.lpsolver.get_simplex_work(), 4),
                self.lpsolver.get_info().simplex_iteration_count,
                self.lpsolver.model_status_to_string(*self.lpsolver.get_model_status()),
                ms.timer().read(0),
            );
        }
        if use_choose {
            let info = self.lpsolver.get_info();
            crate::highs_log_dev!(
                &options.log_options,
                HighsLogType::kInfo,
                "HighsLpRelaxation::run Solver selection: {} IPM and {} simplex iterations\n",
                info.ipm_iteration_count as i32, info.simplex_iteration_count as i32,
            );
        }
        // Revert the value of lpsolver.options_.solver
        self.lpsolver.set_option_value("solver", solver.as_str());
        if use_choose {
            self.lpsolver.set_option_value("solver_select_strategy", solver_select_strategy);
            self.lpsolver.set_option_value("solver_select_require_basis", solver_select_require_basis);
            self.lpsolver.set_option_value("ipm_iteration_limit", ipm_iteration_limit);
        }
        if profiling.mip_ && !ms.submip() && !self.solved_first_lp {
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - finish first LP solve\n", c_format_g(ms.timer().read(0), 2)),
            );
        }
        self.solved_first_lp = true;
        let mut itercount: HighsInt = -1;
        if use_simplex {
            let info = self.lpsolver.get_info();
            itercount = info.simplex_iteration_count.max(0);
            // Iteration limits are multiples of the root LP's count, so must
            // not be left at zero if selection chose IPM
            if use_choose {
                itercount += info.ipm_iteration_count.max(0) + info.crossover_iteration_count.max(0);
            }
            // After a hand-off, the root LP's count is that of the whole solve: the
            // budget, IPM and crossover, as if one solver had done it
            itercount += std::mem::take(&mut self.handoff_iters);
            self.numlpiters += itercount as i64;
            HighsRoundEnd::publish_work_clock();
        }

        if callstatus == HighsStatus::kError {
            self.lpsolver.clear_solver();

            if resolve_on_error {
                // still an error: now try to solve with presolve from scratch
                self.lpsolver.set_option_value("simplex_strategy", kSimplexStrategyDual);
                self.lpsolver.set_option_value("presolve", kHighsOnString);
                self.retrying_after_error = true;
                let retval = self.run(cx, false, profiling, upper_limit);
                self.retrying_after_error = false;
                self.lpsolver.set_option_value("presolve", kHighsOffString);

                return retval;
            }

            self.recover_basis();

            return Status::kError;
        }

        let model_status = *self.lpsolver.get_model_status();
        // While there is one worker, a proof adds cliques to the table that all threads
        // read
        if model_status != HighsModelStatus::kOptimal
            && let Some(ahead) = cx.ahead
        {
            ahead.call.pools_change();
        }
        let feastol = ms.mipdata().progress.feastol;
        match model_status {
            HighsModelStatus::kObjectiveBound => {
                if !self.node_lp_solved && !self.limit_proven(cx) {
                    // Only errors have reached the limit. So solve the LP to the end, and
                    // the bound that its duals prove decides
                    let limit = self.lpsolver.get_options().objective_bound;
                    self.lpsolver.set_option_value("objective_bound", kHighsInf);
                    let status_without_limit = self.run(cx, resolve_on_error, profiling, upper_limit);
                    self.lpsolver.set_option_value("objective_bound", limit);
                    return status_without_limit;
                }
                self.count_solve(itercount);
                self.store_dual_ub_proof(cx, upper_limit);
                Status::kInfeasible
            }
            HighsModelStatus::kInfeasible => {
                self.store_dual_inf_proof(cx);
                if self.hasdualproof && !self.node_lp_solved && !ms.parallel() {
                    let options = self.lpsolver.get_options();
                    self.unsettled = Some(Unsettled {
                        resolve_on_error,
                        itercount,
                        presolve: options.presolve.clone(),
                        objective_bound: options.objective_bound,
                        retrying_after_error: self.retrying_after_error,
                    });
                    return Status::kNotSet;
                }
                self.settle_infeasible(cx, resolve_on_error, itercount, profiling, upper_limit)
            }
            HighsModelStatus::kUnbounded => {
                let info = self.lpsolver.get_info();
                // If unboundedness is detected in the presolved LP, then
                // postsolve cannot be run, so there is no basis. Returning
                // Status::kError as a result yielded #1962, where the root
                // node is unbounded.
                if info.basis_validity == kBasisValidityInvalid {
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        "HighsLpRelaxation::run LP is unbounded with no basis, but not returning Status::kError\n",
                    );
                }
                Status::kUnbounded
            }
            HighsModelStatus::kUnknown | HighsModelStatus::kOptimal => {
                let info = self.lpsolver.get_info();
                if model_status == HighsModelStatus::kUnknown
                    && (info.basis_validity == kBasisValidityInvalid || !info.objective_function_value.is_finite())
                {
                    return Status::kError;
                }
                // fall through
                debug_assert!(info.max_primal_infeasibility >= 0.0);
                debug_assert!(info.max_dual_infeasibility >= 0.0);
                let primal_feasible = info.max_primal_infeasibility <= feastol;
                let dual_feasible = info.max_dual_infeasibility <= feastol;
                self.count_solve(itercount);
                match (primal_feasible, dual_feasible) {
                    (true, true) => Status::kOptimal,
                    (true, false) => Status::kUnscaledPrimalFeasible,
                    (false, true) => Status::kUnscaledDualFeasible,
                    (false, false) if model_status == HighsModelStatus::kOptimal => Status::kUnscaledInfeasible,
                    (false, false) => Status::kError,
                }
            }
            HighsModelStatus::kIterationLimit => {
                if !ms.submip() && resolve_on_error {
                    // A concurrent hand-off has solved the same LP with the same options,
                    // so the result does not depend on the thread count
                    let (ipm, failed) = if let Some(ipm) = handoff_ipm.take() {
                        ipm.wait(profiling)
                    } else {
                        let count = self.lpsolver.get_info().simplex_iteration_count;
                        let (mut ipm, use_hipo) = self.setup_ipm(ms, root_handoff, count);
                        let failed = optimize_ipm(&mut ipm, use_hipo, None, ms.submip(), profiling);
                        (ipm, failed)
                    };
                    if let Some(failed) = failed {
                        crate::highs_log_dev!(
                            &options.log_options,
                            HighsLogType::kInfo,
                            "HighsLpRelaxation::run HiPO has failed to get a valid basis: status = {} Try IPX\n",
                            ipm.model_status_to_string(failed),
                        );
                    }
                    if root_handoff {
                        let info = ipm.get_info();
                        crate::highs_log_dev!(
                            &options.log_options,
                            HighsLogType::kInfo,
                            "Root LP hand-off: IPM {}, {} IPM and {} crossover iterations, basis {}, {:.2}s\n",
                            ipm.model_status_to_string(*ipm.get_model_status()),
                            info.ipm_iteration_count,
                            info.crossover_iteration_count,
                            if ipm.get_basis().valid { "valid" } else { "invalid" },
                            ms.timer().read(0),
                        );
                        self.numlpiters -= itercount as i64;
                        self.handoff_iters =
                            itercount + info.ipm_iteration_count.max(0) + info.crossover_iteration_count.max(0);
                    }
                    self.lpsolver.set_basis(ipm.get_basis(), "HighsLpRelaxation::run IPM basis");
                    drop(ipm);
                    return self.run(cx, false, profiling, upper_limit);
                }

                // printf("error: lpsolver reached iteration limit\n");
                Status::kError
            }
            HighsModelStatus::kTimeLimit => Status::kError,
            _ => {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "LP solved to unexpected status: {}\n",
                        self.lpsolver.model_status_to_string(model_status)
                    ),
                );
                Status::kError
            }
        }
    }
}
