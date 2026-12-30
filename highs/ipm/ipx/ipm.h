#ifndef IPX_IPM_H_
#define IPX_IPM_H_

#include <array>
#include <cmath>
#include "ipm/ipx/control.h"
#include "ipm/ipx/kkt_solver.h"
#include "ipm/ipx/iterate.h"

namespace ipx {

// IPM implements an interior point method based on KKTSolver and Iterate.
// The algorithm is a variant of Mehrotra's [1] predictor-corrector method
// that requires two linear system solves per iteration.
//
// [1] S. Mehrotra, "On the implementation of a primal-dual interior point
//     method", SIAM J. Optim., 2 (1992).

class IPM {
public:
    explicit IPM(const Control& control);

    // Initializes @iterate with a starting point for Driver(). The KKT solver
    // must allow Factorize(NULL, info) (see kkt_solver.h).
    // On return info->status_ipm is
    // IPX_STATUS_not_run    if successful,
    // IPX_STATUS_time_limit if the KKT solver was interrupted by time limit,
    // IPX_STATUS_failed     if the KKT solver failed with info->errflag.
    // If the method did not terminate successfully, @iterate is unchanged.
    void StartingPoint(KKTSolver* kkt, Iterate* iterate, Info* info);

    // Updates @iterate by interior point iterations. On return ipm_status is
    // IPX_STATUS_optimal       if iterate->term_crit_reached() is true,
    // IPX_STATUS_iter_limit    if info->iter >= maxiter(),
    // IPX_STATUS_no_progress   if no progress over a number of iterations,
    // IPX_STATUS_time_limit    if interrupted by time limit,
    // IPX_STATUS_failed        if the KKT solver failed with info->errflag.
    void Driver(KKTSolver* kkt, Iterate* iterate, Info* info, bool initial);

    Int maxiter() const { return maxiter_; }
    void maxiter(Int i) { maxiter_ = i; }
    void PrintHeader();

private:
    struct Step;
    // IPM terminates when the complementarity gap of the current iterate
    // exceeds kDivergeTol times the smallest complementarity gap of all
    // iterates so far.
    static constexpr double kDivergeTol = 1e6;
    // IPM terminates after this many iterations in a row without progress.
    static constexpr Int kMaxIterNoProgress = 50;
    // An optimal iterate that misses a row or bound by more than the tolerance
    // gets at most this many further iterations, as long as each leaves less
    // than this part of the miss.
    static constexpr Int kMaxPolish = 5;
    static constexpr double kPolishReduction = 0.1;

    // A model counts as primal or dual infeasible only if the iterate proves for
    // each of its primal or dual solutions an entry above this, in units of the
    // largest bound or cost of the scaled model. Long schedules and balances
    // that compound have solutions with entries of up to 1e5, and on the way to
    // them the iterates look as if there were none. So the iterations go on
    // until there is little doubt.
    static constexpr double kMinRaySize = 1e6;
    // The same where the main iterations end without an answer
    static constexpr double kMinRaySizeAtEnd = 1e5;

    // Return whether the iterate has evidence that the model is primal or dual
    // infeasible, and set status_ipm if so.
    bool FoundRay(double min_ray_size);
    // Return a size that the largest entry of each primal solution x, or of the
    // y of each dual one, has at least, or 0 if the iterate proves none.
    double LeastPrimalSize() const;
    double LeastDualSize() const;
    void ComputeStartingPoint();
    void Predictor(Step& step);
    void AddCorrector(Step& step);
    void Centring(Step& step, double mu_to_use);
    void AssessCentrality(const Vector& xl, const Vector& xu, const Vector& zl, 
                          const Vector& zu,double mu, bool print = true);
    bool EvaluateCentringStep(const Step& step, double prev_ratio, Int prev_bad);
    void StepSizes(const Step& step, bool isCentring = false);
    void MakeStep(const Step& step, bool isCentring = false);
    // Reduces the following linear system to KKT form:
    //  [ AI                 ] [dx ]    [rb]
    //  [ I  -I              ] [dxl] =  [rl]
    //  [ I      I           ] [dxu]    [ru]
    //  [          AI'  I -I ] [dy ]    [rc]
    //  [    Zl        Xl    ] [dzl]    [sl]
    //  [       Zu        Xu ] [dzu]    [su]
    // Each of @rb, @rc, @rl and @ru can be NULL, in which case its entries are
    // assumed to be 0.0. This is currently not used, but was implemented for
    // computing centrality correctors.
    void SolveNewtonSystem(const double* rb, const double* rc,
                           const double* rl, const double* ru,
                           const double* sl, const double* su, Step& lhs);
    void PrintOutput();

    const Control& control_;
    KKTSolver* kkt_{nullptr};
    Iterate* iterate_{nullptr};
    Info* info_{nullptr};

    double step_primal_{0.0}, step_dual_{0.0};
    // Counts the # bad iterations since the last good iteration. An iteration
    // is bad if the primal or dual step size is < 0.05.
    Int num_bad_iter_{0};
    // Counts the long steps that left the iterate feasible and not optimal, and
    // its objective gap above 0.9 of last_gap_, the gap before the step, since
    // the gap last fell to 0.9 of stalled_gap_.
    Int num_gap_stalls_{0};
    double stalled_gap_{INFINITY};
    double last_gap_{INFINITY};
    // Counts the iterations since a residual above its tolerance, the
    // complementarity gap or the objective gap last fell to 0.9 of the
    // smallest value it had, whatever the step sizes. The values are kept in
    // best_measures_ in that order.
    Int num_iter_no_progress_{0};
    std::array<double, 4> best_measures_;
    // Smallest complementarity gap of all iterates so far.
    double best_complementarity_{0.0};

    Int maxiter_{-1};

    // indicators of centrality for centring steps
    double centring_ratio{0.0};
    Int bad_products{0};
};

}  // namespace ipx

#endif  // IPX_IPM_H_
