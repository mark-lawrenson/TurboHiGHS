//! Port of `highs/mip/HighsTransformedLp.cpp`, `highs/mip/HighsTransformedLp.h`.

use crate::mip::highs_node_sure::{Sure, SureMut};
use crate::util::highs_integers::QuickRound;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{kHighsInf, kHighsInvMacheps, kHighsTiny};
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::{BoundRules, HighsImplications, VarBound};
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_separator::CutView;
use crate::mip::highs_separation::SeparationInput;
use crate::mip::highs_trials_ahead::Lendable;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::util::highs_utils::{largest_term, rounded_terms, term_is_zero};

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

/// `kHighsIInf` as a double, as the C++ compares `range >= kHighsIInf`.
const kHighsIInfF64: f64 = HighsInt::MAX as f64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum BoundType {
    #[default]
    kUnused,
    kSimpleUb,
    kSimpleLb,
    kVariableUb,
    kVariableLb,
}

/// What transform() makes of a column with a positive coefficient, and at the
/// next position of one with a negative one. Stored on first use by screen()
/// and transform()
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd)]
#[repr(u8)]
enum ScreenKind {
    /// replaced by a simple bound and a slack, or by its value
    kContinuous,
    /// replaced by a variable bound and a slack
    kVariable,
    /// shifted or complemented to a simple bound
    kInteger,
    /// transform() gives up
    kFree,
    /// left to transform()
    kOther,
    /// not stored yet
    kUnknown,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScreenTerm {
    /// the bound, or the constant of the variable bound
    constant: f64,
    /// of the shifted integer or the slack at the LP solution
    value: f64,
    /// upper bound of the shifted integer or the slack
    range: f64,
    /// fraction of the value of an integer, 1 for a slack
    weight: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScreenVarBound {
    col: HighsInt,
    coef: f64,
}

/// The `screen...` members of the C++ class
#[derive(Debug, Default)]
struct ScreenStore {
    kinds: Vec<ScreenKind>,
    /// whether an integer is away from the bound that it is shifted to
    away: Vec<bool>,
    terms: Vec<ScreenTerm>,
    var_bounds: Vec<ScreenVarBound>,
    cut_slacks: Vec<HighsInt>,
    /// None is the -1 of the C++
    domain_changes: Option<HighsInt>,
    sums: Vec<f64>,
    touched: Vec<HighsInt>,
    positions: Vec<HighsInt>,
    fractions: Vec<(f64, f64)>,
    /// work space of rounding_fits()
    parts: Vec<Part>,
    raised: Vec<Part>,
}

/// Part of the range of the random number of rounding_fits()
#[derive(Clone, Copy, Debug, Default)]
struct Part {
    activity: f64,
    size: f64,
}
const kMaxParts: usize = 100;

/// What the rows of a path subtract from their right hand sides for a column,
/// per unit of its coefficient. Stored on first use by bound_path_rhs()
#[derive(Clone, Copy, Debug)]
struct PathTerm {
    value: f64,
    /// the most by which value is off, or negative
    radius: f64,
    /// number of variable bounds that may replace the column
    var_bounds: HighsInt,
}

/// Result of screen()
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    /// the row may give a cut
    kOpen,
    /// it gives none
    kNoCut,
    /// it gives none, and generate_cut() would draw a random number
    kNoCutDraw,
}

/// What the C++ class reads through its references to the LP and the domain
#[derive(Clone, Copy)]
struct RowInput<'a> {
    mip: CutView<'a>,
    local: &'a HighsCutPool,
    lp: &'a HighsLpRelaxation,
    dom: &'a HighsDomain,
}

impl RowInput<'_> {
    #[inline]
    fn lb(&self, col: HighsInt) -> f64 {
        let slack_offset = self.lp.num_cols();
        if col < slack_offset {
            self.dom.col_lower_[col as usize]
        } else {
            self.lp.slack_lower(self.mip, self.local, col - slack_offset, self.dom)
        }
    }

    #[inline]
    fn ub(&self, col: HighsInt) -> f64 {
        let slack_offset = self.lp.num_cols();
        if col < slack_offset { self.dom.col_upper_[col as usize] } else { self.lp.slack_upper(self.mip, col - slack_offset, self.dom) }
    }

    #[inline]
    fn is_integral(&self, col: HighsInt) -> bool {
        self.lp.is_col_integral(self.mip, self.local, col)
    }

    /// the slack of a row that is not one of the model
    fn is_cut_slack(&self, col: HighsInt) -> bool {
        let row = col - self.lp.num_cols();
        row >= 0 && !self.lp.is_model_row(row)
    }
}

/// The distances and variable bounds of the columns
#[derive(Clone, Copy)]
struct Bounds<'a> {
    best_vub: &'a [(HighsInt, VarBound)],
    best_vlb: &'a [(HighsInt, VarBound)],
    simple_lb_dist: &'a [f64],
    simple_ub_dist: &'a [f64],
    lb_dist: &'a [f64],
    ub_dist: &'a [f64],
    bound_dist: &'a [f64],
}

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsTransformedLp {
    rules: BoundRules,
    best_vub: Vec<(HighsInt, VarBound)>,
    best_vlb: Vec<(HighsInt, VarBound)>,
    simple_lb_dist: Vec<f64>,
    simple_ub_dist: Vec<f64>,
    lb_dist: Vec<f64>,
    ub_dist: Vec<f64>,
    bound_dist: Vec<f64>,
    bound_types: Vec<BoundType>,
    vectorsum: HighsSparseVectorSum,
    /// For each LP row, the size of the products that are rounded if it is in an
    /// aggregation with weight 1. Negative until it is needed
    lp_row_terms: Vec<f64>,
    lp_row_terms_bound_changes: usize,
    screen: ScreenStore,
    path_terms: Vec<PathTerm>,
    path_cut_slacks: Vec<HighsInt>,
    path_domain_changes: HighsInt,
}

impl HighsTransformedLp {
    pub(super) fn new(
        mip: CutView<'_>,
        nodequeue: &super::highs_node_queue::HighsNodeQueue,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        implications: &mut SeparationInput<'_, Lendable<HighsImplications>>,
        globaldom: &mut HighsDomain,
        mut master: Option<&mut HighsDomain>,
        cliques: &crate::mip::highs_clique_table::HighsCliqueTable,
    ) -> HighsTransformedLp {
        debug_assert!(HighsLpRelaxation::scaled_optimal(lprelaxation.get_status()));
        let mut t = HighsTransformedLp {
            rules: implications.rules,
            best_vub: Vec::new(),
            best_vlb: Vec::new(),
            simple_lb_dist: Vec::new(),
            simple_ub_dist: Vec::new(),
            lb_dist: Vec::new(),
            ub_dist: Vec::new(),
            bound_dist: Vec::new(),
            bound_types: Vec::new(),
            vectorsum: HighsSparseVectorSum::default(),
            lp_row_terms: Vec::new(),
            lp_row_terms_bound_changes: 0,
            screen: ScreenStore::default(),
            path_terms: Vec::new(),
            path_cut_slacks: Vec::new(),
            path_domain_changes: -1,
        };
        let mipdata = mip.plan();
        let feastol = mip.progress().feastol;
        let lp_solution = lprelaxation.get_lp_solver().get_solution();

        let num_transformed_col = (lprelaxation.num_cols() + lprelaxation.num_rows()) as usize;

        t.bound_dist.resize(num_transformed_col, 0.0);
        t.simple_lb_dist.resize(num_transformed_col, 0.0);
        t.simple_ub_dist.resize(num_transformed_col, 0.0);
        t.lb_dist.resize(num_transformed_col, 0.0);
        t.ub_dist.resize(num_transformed_col, 0.0);
        t.best_vlb.resize(num_transformed_col, (-1, VarBound::default()));
        t.best_vub.resize(num_transformed_col, (-1, VarBound::default()));
        t.bound_types.resize(num_transformed_col, BoundType::kUnused);
        t.vectorsum.set_dimension(num_transformed_col as HighsInt);

        // Cleanup always applies to the master, even when this round uses a
        // private domain. Parallel rounds only read variable bounds.
        for k in 0..mipdata.continuous_cols.len() {
            let col = mipdata.continuous_cols[k];
            let c = col as usize;
            if let SeparationInput::Serial(implications) = implications {
                implications.cleanup_varbounds(col, master.as_deref_mut().unwrap_or(globaldom), cliques, mip.progress().upper_limit, false);
            }

            if globaldom.infeasible() {
                return t;
            }

            if globaldom.is_fixed(col) {
                continue;
            }

            let mut bestub = globaldom.col_upper_[c];
            t.simple_ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }
            t.best_vub[c] = implications.get_best_vub(nodequeue, col, lp_solution, &mut bestub, globaldom);

            let mut bestlb = globaldom.col_lower_[c];
            t.simple_lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            t.best_vlb[c] = implications.get_best_vlb(nodequeue, col, lp_solution, &mut bestlb, globaldom);

            t.lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.lb_dist[c] <= feastol {
                t.lb_dist[c] = 0.0;
            }
            t.ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.ub_dist[c] <= feastol {
                t.ub_dist[c] = 0.0;
            }

            t.bound_dist[c] = min_f(t.lb_dist[c], t.ub_dist[c]);
        }

        for k in 0..mipdata.integral_cols.len() {
            let col = mipdata.integral_cols[k];
            let c = col as usize;
            if let SeparationInput::Serial(implications) = implications {
                implications.cleanup_varbounds(col, master.as_deref_mut().unwrap_or(globaldom), cliques, mip.progress().upper_limit, false);
            }

            if globaldom.infeasible() {
                return t;
            }

            // read the bounds after cleaning up the variable bounds, since the
            // clean-up may tighten them
            let mut bestub = globaldom.col_upper_[c];
            let mut bestlb = globaldom.col_lower_[c];
            t.simple_ub_dist[c] = bestub - lp_solution.col_value[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }

            t.simple_lb_dist[c] = lp_solution.col_value[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            let simple_bnd_dist = min_f(t.simple_lb_dist[c], t.simple_ub_dist[c]);
            if simple_bnd_dist > 0.
                && (HighsIntegers::nearest_integer(lp_solution.col_value[c]) as f64 - lp_solution.col_value[c]).abs()
                    < feastol
            {
                t.best_vub[c] = implications.get_best_vub(nodequeue, col, lp_solution, &mut bestub, globaldom);
                t.best_vlb[c] = implications.get_best_vlb(nodequeue, col, lp_solution, &mut bestlb, globaldom);

                t.lb_dist[c] = lp_solution.col_value[c] - bestlb;
                if t.lb_dist[c] <= feastol {
                    t.lb_dist[c] = 0.0;
                }
                t.ub_dist[c] = bestub - lp_solution.col_value[c];
                if t.ub_dist[c] <= feastol {
                    t.ub_dist[c] = 0.0;
                }
                t.bound_dist[c] = min_f(t.lb_dist[c], t.ub_dist[c]);
                if t.bound_dist[c] > simple_bnd_dist + feastol {
                    t.lb_dist[c] = t.simple_lb_dist[c];
                    t.ub_dist[c] = t.simple_ub_dist[c];
                    t.bound_dist[c] = simple_bnd_dist;
                    t.best_vub[c].0 = -1;
                    t.best_vlb[c].0 = -1;
                }
            } else {
                t.lb_dist[c] = t.simple_lb_dist[c];
                t.ub_dist[c] = t.simple_ub_dist[c];
                t.bound_dist[c] = simple_bnd_dist;
            }
        }

        // setup information of slackVariables
        let num_lp_row = lprelaxation.num_rows();
        let index_offset = mip.num_col();
        for row in 0..num_lp_row {
            let slack_index = (index_offset + row) as usize;
            let r = row as usize;
            let bestub = lprelaxation.slack_upper(mip, row, globaldom);
            let bestlb = lprelaxation.slack_lower(mip, local, row, globaldom);

            if bestlb == bestub {
                continue;
            }

            t.lb_dist[slack_index] = lp_solution.row_value[r] - bestlb;
            if t.lb_dist[slack_index] <= feastol {
                t.lb_dist[slack_index] = 0.0;
            }
            t.simple_lb_dist[slack_index] = t.lb_dist[slack_index];

            t.ub_dist[slack_index] = bestub - lp_solution.row_value[r];
            if t.ub_dist[slack_index] <= feastol {
                t.ub_dist[slack_index] = 0.0;
            }
            t.simple_ub_dist[slack_index] = t.ub_dist[slack_index];

            t.bound_dist[slack_index] = min_f(t.lb_dist[slack_index], t.ub_dist[slack_index]);
        }

        t
    }

    pub fn bound_distance(&self, col: HighsInt) -> f64 {
        self.bound_dist[col as usize]
    }

    fn bounds(&self) -> Bounds<'_> {
        Bounds {
            best_vub: &self.best_vub,
            best_vlb: &self.best_vlb,
            simple_lb_dist: &self.simple_lb_dist,
            simple_ub_dist: &self.simple_ub_dist,
            lb_dist: &self.lb_dist,
            ub_dist: &self.ub_dist,
            bound_dist: &self.bound_dist,
        }
    }

    /// the size of all products that are rounded to make the current aggregation,
    /// to transform it and to transform it back. It bounds the rounding errors
    pub(super) fn get_terms(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        lp_aggregator: &HighsLpAggregator,
    ) -> f64 {
        let input = RowInput { mip, local, lp: lprelaxation, dom: globaldom };
        // Bounds can change during cut generation
        let num_bound_changes = globaldom.get_domain_change_stack().len();
        if self.lp_row_terms.is_empty() || num_bound_changes != self.lp_row_terms_bound_changes {
            self.lp_row_terms.clear();
            self.lp_row_terms.resize(lprelaxation.num_rows() as usize, -1.0);
            self.lp_row_terms_bound_changes = num_bound_changes;
        }

        let mut terms = 0.0;
        for &(row, weight) in lp_aggregator.get_rows() {
            let row_terms = &mut self.lp_row_terms[row as usize];
            if *row_terms < 0.0 {
                *row_terms = compute_lp_row_terms(input, row);
            }
            terms += weight.abs() * *row_terms;
        }
        terms
    }

    /// checks without transforming a base row whether HighsCutGeneration is
    /// certain to give it up because more than max_terms of its terms can't be
    /// dropped, those of integers that are not at the bound they are shifted to
    pub(super) fn is_surely_too_long(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        inds: &[HighsInt],
        vals: &[f64],
        max_terms: HighsInt,
    ) -> bool {
        let input = RowInput { mip, local, lp: lprelaxation, dom: globaldom };
        let len = inds.len();
        // taken out so that the bounds can be read while terms are stored
        let mut screen = std::mem::take(&mut self.screen);
        screen.refresh(globaldom, self.bound_types.len());
        let result = screen.is_surely_too_long(input, self.bounds(), inds, &vals[..len], max_terms);
        self.screen = screen;
        result
    }

    /// checks without transforming a base row whether HighsCutGeneration can
    /// still find a cut that is violated by the LP solution
    pub(super) fn screen(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
    ) -> Screen {
        let input = RowInput { mip, local, lp: lprelaxation, dom: globaldom };
        let mut screen = std::mem::take(&mut self.screen);
        screen.refresh(globaldom, self.bound_types.len());
        let result = screen.screen(input, self.bounds(), inds, &vals[..inds.len()], rhs);
        self.screen = screen;
        result
    }

    /// bounds the right hand side that transform() gives a row of a path with
    /// enforce_same_bds, whatever bounds the rows before it use: (lower, upper).
    /// Returns None if it can't, or if transform() would tighten a variable bound
    pub(super) fn bound_path_rhs(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        inds: &[HighsInt],
        vals: &[f64],
        rhs: f64,
    ) -> Option<(f64, f64)> {
        let input = RowInput { mip, local, lp: lprelaxation, dom: globaldom };
        // The stored terms hold as long as those of screen()
        if self.path_domain_changes != globaldom.get_num_domain_changes() {
            self.path_terms.clear();
            self.path_terms.resize(self.bound_types.len(), PathTerm { value: 0.0, radius: -1.0, var_bounds: 0 });
            self.path_domain_changes = globaldom.get_num_domain_changes();
        }
        for &col in &self.path_cut_slacks {
            self.path_terms[col as usize].radius = -1.0;
        }
        self.path_cut_slacks.clear();

        let len = inds.len();
        if len > 5000 {
            return None;
        }
        let epsilon = mip.progress().epsilon;
        let mut value = rhs;
        let mut error = kHighsTiny * 100. * rhs.abs();
        let mut num_dropped: HighsInt = 0; // terms that transform() may drop as almost zero
        for i in 0..len {
            let col = inds[i];
            if self.path_terms[col as usize].radius < 0.0 {
                self.path_terms[col as usize] = path_term(input, self.bounds(), col);
                if input.is_cut_slack(col) {
                    self.path_cut_slacks.push(col);
                }
            }
            let term = &self.path_terms[col as usize];
            let abs_val = vals[i].abs();
            value -= vals[i] * term.value;
            error += abs_val * term.radius;
            num_dropped += term.var_bounds + (abs_val <= epsilon) as HighsInt;
        }
        error += num_dropped as f64 * epsilon;
        if error < kHighsInf { Some((value - error, value + error)) } else { None }
    }

    pub fn init_multi_row_transform(&mut self) {
        for b in self.bound_types.iter_mut() {
            *b = BoundType::kUnused;
        }
    }

    pub(super) fn transform(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        vals: &mut Vec<f64>,
        upper: &mut Vec<f64>,
        solval: &mut Vec<f64>,
        inds: &mut Vec<HighsInt>,
        rhs: &mut f64,
        integers_positive: &mut bool,
        prefer_vbds: bool,
        enforce_same_bds: bool,
    ) -> bool {
        // vector sum should be empty
        debug_assert!(self.vectorsum.get_nonzeros().is_empty());

        let mut tmp_rhs = HighsCDouble::from(*rhs);
        // Every per-column array has the transformed column count as its length;
        // cut to one length, a column index needs one bounds check for all.
        let n = self.bound_types.len();
        let Self { rules, best_vub, best_vlb, simple_lb_dist, simple_ub_dist, lb_dist, ub_dist, bound_dist, bound_types, vectorsum, screen, .. } = self;
        let rules = &*rules;
        let best_vub = &mut best_vub[..n];
        let best_vlb = &mut best_vlb[..n];
        let simple_lb_dist = &simple_lb_dist[..n];
        let simple_ub_dist = &simple_ub_dist[..n];
        let lb_dist = &mut lb_dist[..n];
        let ub_dist = &mut ub_dist[..n];
        let bound_dist = &mut bound_dist[..n];
        let bound_types = &mut bound_types[..n];

        let feastol = mip.progress().feastol;
        let small_matrix_value = mip.options().small_matrix_value;
        let input = RowInput { mip, local, lp: lprelaxation, dom: globaldom };

        let mut num_nz = inds.len() as HighsInt;

        let get_lb = |col: HighsInt| input.lb(col);
        let get_ub = |col: HighsInt| input.ub(col);

        let remove = |inds: &mut [HighsInt], vals: &mut [f64], num_nz: &mut HighsInt, position: HighsInt| {
            *num_nz -= 1;
            let p = position as usize;
            let n = *num_nz as usize;
            inds[p] = inds[n];
            vals[p] = vals[n];
            inds[n] = 0;
            vals[n] = 0.;
        };

        // With these settings, screen() stores what becomes of most columns
        let use_stored = *integers_positive && !prefer_vbds && !enforce_same_bds;
        if use_stored {
            screen.refresh(globaldom, n);
        }

        // num_nz starts at the row length and only falls, so every position
        // the loop reads is inside these slices
        {
        let len0 = inds.len();
        let inds = &mut inds[..len0];
        let vals = &mut vals[..len0];
        let mut i: HighsInt = 0;
        while i < num_nz {
            let iu = i as usize;
            let col = inds[iu];
            let c = col as usize;

            if use_stored {
                let val = vals[iu];
                let k = 2 * c + (val < 0.) as usize;
                if screen.kinds[k] == ScreenKind::kUnknown {
                    let bounds = Bounds { best_vub, best_vlb, simple_lb_dist, simple_ub_dist, lb_dist, ub_dist, bound_dist };
                    screen.set_terms(input, bounds, col);
                }
                let kind = screen.kinds[k];
                if kind == ScreenKind::kInteger {
                    // shifted or complemented below
                    bound_types[c] = BoundType::kUnused;
                    i += 1;
                    continue;
                }
                // a value that is not a number is left to the code below
                if kind == ScreenKind::kContinuous && val.abs() > 0.0 {
                    let term = screen.terms[k];
                    if term.weight == 0.0 {
                        // fixed, or relaxed away
                        tmp_rhs -= term.constant * val;
                        remove(inds, vals, &mut num_nz, i);
                    } else {
                        bound_types[c] = if val > 0. { BoundType::kSimpleUb } else { BoundType::kSimpleLb };
                        i += 1;
                    }
                    continue;
                }
            }

            let lb = get_lb(col);
            let ub = get_ub(col);

            // replace a nearly fixed column by the bound that relaxes the row. the
            // distance to the other bound matters if the coefficient is large
            if ub - lb < small_matrix_value {
                tmp_rhs -= (if vals[iu] > 0. { min_f(lb, ub) } else { max_f(lb, ub) }) * vals[iu];
                remove(inds, vals, &mut num_nz, i);
                continue;
            }

            if lb == -kHighsInf && ub == kHighsInf {
                vectorsum.clear();
                return false;
            }

            // the code below uses the difference between the column upper and
            // lower bounds as the upper bound for the slack from the variable
            // upper bound constraint (upper[j] = ub - lb) and thus assumes that
            // the variable upper bound constraints are tight. this assumption may
            // not be satisfied when new bound changes were derived during cut
            // generation and, therefore, we tighten the best variable upper
            // bound.
            if best_vub[c].0 != -1 && best_vub[c].1.max_value() > ub + feastol {
                let vub_col = best_vub[c].0;
                if rules.cleanup_vub(col, vub_col, &mut best_vub[c].1, ub, None) {
                    best_vub[c].0 = -1;
                    ub_dist[c] = simple_ub_dist[c];
                    bound_dist[c] = min_f(lb_dist[c], ub_dist[c]);
                }
            }

            // the code below uses the difference between the column upper and
            // lower bounds as the upper bound for the slack from the variable
            // lower bound constraint (upper[j] = ub - lb) and thus assumes that
            // the variable lower bound constraints are tight. this assumption may
            // not be satisfied when new bound changes were derived during cut
            // generation and, therefore, we tighten the best variable lower
            // bound.
            if best_vlb[c].0 != -1 && best_vlb[c].1.min_value() < lb - feastol {
                let vlb_col = best_vlb[c].0;
                if rules.cleanup_vlb(col, vlb_col, &mut best_vlb[c].1, lb, None) {
                    best_vlb[c].0 = -1;
                    lb_dist[c] = simple_lb_dist[c];
                    bound_dist[c] = min_f(lb_dist[c], ub_dist[c]);
                }
            }

            // store the old bound type so that we can restore it if the
            // continuous column is relaxed out anyways. This allows to correctly
            // transform and then untransform multiple base rows which is useful
            // to compute cuts based on several transformed base rows. It could
            // otherwise lead to bugs if a column is first transformed with a
            // simple bound and not relaxed but for another base row is
            // transformed and relaxed with a variable bound. Should the
            // non-relaxed column now be untransformed we would wrongly use the
            // variable bound even though this is not the correct way to
            // untransform the column.
            let old_bound_type = bound_types[c];

            if enforce_same_bds && old_bound_type != BoundType::kUnused {
                // Don't allow different bound types to be used in stacked
                // transformations unless they're going to be relaxed out
                // This ensures that a single call to untransform remains valid
                if lprelaxation.is_col_integral(mip, local, col)
                    && (ub - lb <= 1.5
                        || bound_dist[c] != 0.0
                        || simple_lb_dist[c] == 0.
                        || simple_ub_dist[c] == 0.)
                {
                    i += 1;
                    continue;
                }
                if old_bound_type == BoundType::kSimpleLb || old_bound_type == BoundType::kSimpleUb {
                    if lb_dist[c] < ub_dist[c] && vals[iu] > 0. {
                        bound_types[c] = BoundType::kSimpleLb;
                    } else if ub_dist[c] < lb_dist[c] && vals[iu] < 0. {
                        bound_types[c] = BoundType::kSimpleUb;
                    }
                }
            } else if lprelaxation.is_col_integral(mip, local, col) {
                if ub - lb <= 1.5
                    || bound_dist[c] != 0.0
                    || simple_lb_dist[c] == 0.
                    || simple_ub_dist[c] == 0.
                {
                    // Only stacked rows need to commit to a simple bound here.
                    // Otherwise choose it once, after substitutions have changed
                    // the coefficients.
                    if !enforce_same_bds {
                        bound_types[c] = BoundType::kUnused;
                    } else if simple_lb_dist[c] < simple_ub_dist[c] - feastol {
                        bound_types[c] = BoundType::kSimpleLb;
                    } else if simple_ub_dist[c] < simple_lb_dist[c] - feastol {
                        bound_types[c] = BoundType::kSimpleUb;
                    } else if vals[iu] > 0. {
                        bound_types[c] = BoundType::kSimpleLb;
                    } else {
                        bound_types[c] = BoundType::kSimpleUb;
                    }
                    i += 1;
                    continue;
                }
                if best_vlb[c].0 == -1 || ub_dist[c] < lb_dist[c] - feastol {
                    debug_assert!(best_vub[c].0 != -1);
                    bound_types[c] = BoundType::kVariableUb;
                } else if best_vub[c].0 == -1 || lb_dist[c] < ub_dist[c] - feastol {
                    debug_assert!(best_vlb[c].0 != -1);
                    bound_types[c] = BoundType::kVariableLb;
                } else if vals[iu] > 0. {
                    debug_assert!(best_vub[c].0 != -1);
                    bound_types[c] = BoundType::kVariableUb;
                } else {
                    debug_assert!(best_vlb[c].0 != -1);
                    bound_types[c] = BoundType::kVariableLb;
                }
            } else {
                if lb_dist[c] < ub_dist[c] - feastol {
                    if best_vlb[c].0 == -1 {
                        bound_types[c] = BoundType::kSimpleLb;
                    } else if prefer_vbds || vals[iu] > 0. || simple_lb_dist[c] > lb_dist[c] + feastol {
                        bound_types[c] = BoundType::kVariableLb;
                    } else {
                        bound_types[c] = BoundType::kSimpleLb;
                    }
                } else if ub_dist[c] < lb_dist[c] - feastol {
                    if best_vub[c].0 == -1 {
                        bound_types[c] = BoundType::kSimpleUb;
                    } else if prefer_vbds || vals[iu] < 0. || simple_ub_dist[c] > ub_dist[c] + feastol {
                        bound_types[c] = BoundType::kVariableUb;
                    } else {
                        bound_types[c] = BoundType::kSimpleUb;
                    }
                } else if vals[iu] > 0. {
                    if best_vlb[c].0 != -1 {
                        bound_types[c] = BoundType::kVariableLb;
                    } else if prefer_vbds && best_vub[c].0 != -1 {
                        bound_types[c] = BoundType::kVariableUb;
                    } else {
                        bound_types[c] = BoundType::kSimpleLb;
                    }
                } else if best_vub[c].0 != -1 {
                    bound_types[c] = BoundType::kVariableUb;
                } else if prefer_vbds && best_vlb[c].0 != -1 {
                    bound_types[c] = BoundType::kVariableLb;
                } else {
                    bound_types[c] = BoundType::kSimpleUb;
                }
            }

            match bound_types[c] {
                BoundType::kSimpleLb => {
                    if vals[iu] > 0. {
                        // relax away using lower bound
                        tmp_rhs -= lb * vals[iu];
                        bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kSimpleUb => {
                    if vals[iu] < 0. {
                        // relax away using upper bound
                        tmp_rhs -= ub * vals[iu];
                        bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kVariableLb => {
                    tmp_rhs -= best_vlb[c].1.constant * vals[iu];
                    vectorsum.add(best_vlb[c].0, vals[iu] * best_vlb[c].1.coef);
                    if vals[iu] > 0. {
                        bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kVariableUb => {
                    tmp_rhs -= best_vub[c].1.constant * vals[iu];
                    vectorsum.add(best_vub[c].0, vals[iu] * best_vub[c].1.coef);
                    vals[iu] = -vals[iu];
                    if vals[iu] > 0. {
                        bound_types[c] = old_bound_type;
                        remove(inds, vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    vectorsum.clear();
                    return false;
                }
            }
            // move to next element
            i += 1;
        }
        }

        if !vectorsum.get_nonzeros().is_empty() {
            for (&col, &val) in inds[..num_nz as usize].iter().zip(&vals[..num_nz as usize]) {
                if val != 0.0 {
                    vectorsum.add(col, val);
                }
            }

            let epsilon = mip.progress().epsilon;
            // Only small coefficients need the bounds for the cancellation test.
            vectorsum.cleanup(|col: HighsInt, val: f64| {
                val.abs() <= epsilon && term_is_zero(val, get_lb(col), get_ub(col), epsilon)
            });

            inds.clear();
            inds.extend_from_slice(vectorsum.get_nonzeros());
            num_nz = inds.len() as HighsInt;

            vals.clear();
            vals.extend(inds.iter().map(|&col| vectorsum.get_value(col)));

            vectorsum.clear();
        } else {
            vals.resize(num_nz as usize, 0.0);
            inds.resize(num_nz as usize, 0);
        }

        let num_nz = num_nz as usize;
        upper.resize(num_nz, 0.0);
        solval.resize(num_nz, 0.0);

        // Use the caller's original preference for every term, even if an
        // earlier integer coefficient could not be made positive.
        let prefer_positive = *integers_positive;
        let (inds, vals, upper, solval) = (&inds[..num_nz], &mut vals[..num_nz], &mut upper[..num_nz], &mut solval[..num_nz]);

        for j in 0..num_nz {
            let col = inds[j];
            let c = col as usize;

            if use_stored {
                let val = vals[j];
                let k = 2 * c + (val < 0.) as usize;
                let kind = screen.kinds[k];
                let ty = bound_types[c];
                if kind == ScreenKind::kInteger
                    && val.abs() > 0.0
                    && ty != BoundType::kVariableLb
                    && ty != BoundType::kVariableUb
                {
                    let term = screen.terms[k];
                    bound_types[c] = if val > 0. { BoundType::kSimpleLb } else { BoundType::kSimpleUb };
                    tmp_rhs -= term.constant * val;
                    vals[j] = val.abs();
                    upper[j] = term.range;
                    solval[j] = term.value;
                    continue;
                }
                if kind == ScreenKind::kContinuous
                    && val.abs() > 0.0
                    && screen.terms[k].weight != 0.0
                    && ty == (if val > 0. { BoundType::kSimpleUb } else { BoundType::kSimpleLb })
                {
                    // the slack to the bound that it was not relaxed to
                    let term = screen.terms[k];
                    tmp_rhs -= term.constant * val;
                    vals[j] = -val.abs();
                    upper[j] = term.range;
                    solval[j] = term.value;
                    continue;
                }
            }

            let lb = get_lb(col);
            let ub = get_ub(col);
            debug_assert!(lb != -kHighsInf || ub != kHighsInf);
            upper[j] = ub - lb;

            // Substitutions can introduce integers with a simple bound left over
            // from another row. Keep stacked bounds and variable bounds intact.
            let integral = lprelaxation.is_col_integral(mip, local, col);
            let ty = bound_types[c];
            if ty == BoundType::kUnused
                || (!enforce_same_bds && integral && (ty == BoundType::kSimpleLb || ty == BoundType::kSimpleUb))
            {
                let use_lower = if prefer_positive {
                    (lb != -kHighsInf && vals[j] > 0.) || ub == kHighsInf
                } else {
                    lb_dist[c] < ub_dist[c]
                };
                bound_types[c] = if use_lower { BoundType::kSimpleLb } else { BoundType::kSimpleUb };
            }

            match bound_types[c] {
                BoundType::kSimpleLb => {
                    // shift (lower bound)
                    debug_assert!(lb != -kHighsInf);
                    tmp_rhs -= lb * vals[j];
                    solval[j] = lb_dist[c];
                }
                BoundType::kSimpleUb => {
                    // complement (upper bound)
                    debug_assert!(ub != kHighsInf);
                    tmp_rhs -= ub * vals[j];
                    vals[j] = -vals[j];
                    solval[j] = ub_dist[c];
                }
                BoundType::kVariableLb => {
                    solval[j] = lb_dist[c];
                }
                BoundType::kVariableUb => {
                    solval[j] = ub_dist[c];
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    return false;
                }
            }

            // check if all integer-constrained variables have positive
            // coefficients
            if integral {
                *integers_positive = *integers_positive && vals[j] > 0.;
            }
        }

        *rhs = f64::from(tmp_rhs);

        if num_nz == 0 && *rhs >= -feastol {
            return false;
        }

        true
    }

    pub(super) fn untransform(
        &mut self,
        mip: CutView<'_>,
        local: &HighsCutPool,
        lprelaxation: &HighsLpRelaxation,
        globaldom: &HighsDomain,
        vals: &mut Vec<f64>,
        inds: &mut Vec<HighsInt>,
        rhs: &mut f64,
        integral: bool,
    ) -> bool {
        let mut tmp_rhs = HighsCDouble::from(*rhs);
        let slack_offset = mip.num_col();

        let num_nz = inds.len();

        for i in 0..num_nz {
            if vals[i] == 0.0 {
                continue;
            }
            let col = inds[i];
            let c = col as usize;

            match self.bound_types[c] {
                BoundType::kVariableLb => {
                    tmp_rhs += self.best_vlb[c].1.constant * vals[i];
                    self.vectorsum.add(self.best_vlb[c].0, -vals[i] * self.best_vlb[c].1.coef);
                    self.vectorsum.add(col, vals[i]);
                }
                BoundType::kVariableUb => {
                    tmp_rhs -= self.best_vub[c].1.constant * vals[i];
                    self.vectorsum.add(self.best_vub[c].0, vals[i] * self.best_vub[c].1.coef);
                    self.vectorsum.add(col, -vals[i]);
                }
                BoundType::kSimpleLb => {
                    if col < slack_offset {
                        tmp_rhs += vals[i] * globaldom.col_lower_[c];
                        self.vectorsum.add(col, vals[i]);
                    } else {
                        let row = col - slack_offset;
                        tmp_rhs += vals[i] * lprelaxation.slack_lower(mip, local, row, globaldom);

                        let (rowinds, rowvals) = lprelaxation.get_row(mip, local, row);

                        let val = vals[i];
                        for (&rowcol, &rowval) in rowinds.iter().zip(rowvals) {
                            self.vectorsum.add(rowcol, val * rowval);
                        }
                    }
                }
                BoundType::kSimpleUb => {
                    if col < slack_offset {
                        tmp_rhs -= vals[i] * globaldom.col_upper_[c];
                        self.vectorsum.add(col, -vals[i]);
                    } else {
                        let row = col - slack_offset;
                        tmp_rhs -= vals[i] * lprelaxation.slack_upper(mip, row, globaldom);
                        vals[i] = -vals[i];

                        let (rowinds, rowvals) = lprelaxation.get_row(mip, local, row);

                        let val = vals[i];
                        for (&rowcol, &rowval) in rowinds.iter().zip(rowvals) {
                            self.vectorsum.add(rowcol, val * rowval);
                        }
                    }
                }
                BoundType::kUnused => {
                    debug_assert!(false);
                    self.vectorsum.clear();
                    return false;
                }
            }
        }

        if integral {
            // if the cut is integral, we just round all coefficient values and
            // the right hand side to the nearest integral value, as small
            // deviation only come from numerical errors during resubstitution of
            // slack variables
            self.vectorsum.cleanup(|col: HighsInt, val: f64| {
                debug_assert!(col < mip.num_col());
                val.abs() < 0.5
            });
            *rhs = f64::from(tmp_rhs).quick_round();
        } else {
            let mut abort = false;
            // A dropped coefficient relaxes the right hand side, however small its
            // term is: postprocessing can scale the cut by thousands and round the
            // right hand side down, which turns an error of 1e-9 into a whole unit.
            let feastol = mip.progress().feastol;
            self.vectorsum.cleanup(|col: HighsInt, val: f64| {
                debug_assert!(col < mip.num_col());
                let c = col as usize;
                let absval = val.abs();
                if absval <= f64::MIN_POSITIVE {
                    return true;
                }

                if absval <= feastol {
                    if val > 0. {
                        if globaldom.col_lower_[c] == -kHighsInf {
                            abort = true;
                        } else {
                            tmp_rhs -= val * globaldom.col_lower_[c];
                        }
                    } else if globaldom.col_upper_[c] == kHighsInf {
                        abort = true;
                    } else {
                        tmp_rhs -= val * globaldom.col_upper_[c];
                    }
                    return true;
                }
                false
            });
            if abort {
                self.vectorsum.clear();
                return false;
            }
            *rhs = f64::from(tmp_rhs);
        }

        inds.clear();
        inds.extend_from_slice(self.vectorsum.get_nonzeros());
        vals.clear();
        if integral {
            vals.extend(inds.iter().map(|&col| self.vectorsum.get_value(col).quick_round()));
        } else {
            vals.extend(inds.iter().map(|&col| self.vectorsum.get_value(col)));
        }
        self.vectorsum.clear();

        true
    }
}

/// `computeLpRowTerms`
fn compute_lp_row_terms(input: RowInput<'_>, row: HighsInt) -> f64 {
    let RowInput { mip, local, lp, dom } = input;
    let mut terms = rounded_terms(1.0, lp.slack_lower(mip, local, row, dom), lp.slack_upper(mip, row, dom));
    // a side of the model can be what is left of larger ones
    if row < mip.num_row() {
        terms += mip.plan().row_magnitude[row as usize];
    }
    let (inds, vals) = lp.get_row(mip, local, row);
    for (&col, &val) in inds.iter().zip(vals) {
        // rounded when the row is added to an aggregation, and again when the
        // aggregation is transformed
        let lb = dom.col_lower_[col as usize];
        let ub = dom.col_upper_[col as usize];
        terms += largest_term(val, lb, ub) + rounded_terms(val, lb, ub);
    }
    terms
}

/// The sums over a row that screen() makes, which the C++ keeps in locals
struct ScreenRow {
    /// right hand side of the relaxation
    b: f64,
    /// size of the terms in it
    size: f64,
    /// largest coefficient
    max_abs: f64,
    min_contribution: f64,
    /// number of terms in it
    num_nz: f64,
    open: bool,
    activity: f64,
    max_activity: f64,
    num_fractions: usize,
}

impl ScreenRow {
    /// The C++ lambda `addInteger`
    #[inline]
    fn add_integer(
        &mut self,
        terms: Sure<'_, usize, ScreenTerm>,
        fractions: &mut SureMut<'_, usize, (f64, f64)>,
        col: HighsInt,
        val: f64,
        epsilon: f64,
        num_touched: usize,
    ) {
        let c = 2 * col as usize;
        let abs_val = val.abs();
        if abs_val <= epsilon {
            // transform() drops the term if its contribution is small as well
            if num_touched == 0 || terms[c].constant.abs() > 1.0 || terms[c + 1].constant.abs() > 1.0 {
                self.open = true;
            }
            return;
        }
        let term = &terms[c + (val < 0.) as usize];
        let constant = val * term.constant;
        self.b -= constant;
        self.size += constant.abs();
        self.activity += abs_val * term.value;
        self.max_activity += abs_val * term.range;
        self.max_abs = max_f(self.max_abs, abs_val);
        self.min_contribution = min_f(self.min_contribution, abs_val);
        self.num_nz += 1.0;
        fractions[self.num_fractions] = (abs_val, term.weight);
        self.num_fractions += (term.weight != 0.0) as usize;
    }
}

impl ScreenStore {
    /// `refreshScreenTerms`
    fn refresh(&mut self, globaldom: &HighsDomain, dim: usize) {
        // The stored terms hold as long as the bounds do not change. Those of slacks
        // of cuts are for one call, since the activity bound of a cut can get lost
        // when the cut pool changes.
        if self.domain_changes != Some(globaldom.get_num_domain_changes()) {
            if self.terms.is_empty() {
                self.terms.resize(2 * dim, ScreenTerm::default());
                self.var_bounds.resize(2 * dim, ScreenVarBound::default());
                self.sums.resize(dim, 0.0);
                self.away.resize(2 * dim, false);
            }
            self.kinds.clear();
            self.kinds.resize(2 * dim, ScreenKind::kUnknown);
            self.domain_changes = Some(globaldom.get_num_domain_changes());
        }
        for &col in &self.cut_slacks {
            self.kinds[2 * col as usize] = ScreenKind::kUnknown;
            self.kinds[2 * col as usize + 1] = ScreenKind::kUnknown;
        }
        self.cut_slacks.clear();
    }

    /// `setScreenTerms`
    fn set_terms(&mut self, input: RowInput<'_>, bounds: Bounds<'_>, col: HighsInt) {
        let feastol = input.mip.progress().feastol;
        let epsilon = input.mip.progress().epsilon;
        let lb = input.lb(col);
        let ub = input.ub(col);
        let range = ub - lb;
        let c = col as usize;
        let first = 2 * c;
        self.kinds[first..first + 2].fill(ScreenKind::kOther);
        self.away[first..first + 2].fill(false);
        if input.is_cut_slack(col) {
            self.cut_slacks.push(col);
        }

        if range < input.mip.options().small_matrix_value {
            self.kinds[first] = ScreenKind::kContinuous;
            self.kinds[first + 1] = ScreenKind::kContinuous;
            self.terms[first] = ScreenTerm { constant: min_f(lb, ub), value: 0.0, range: kHighsInf, weight: 0.0 };
            self.terms[first + 1] = ScreenTerm { constant: max_f(lb, ub), value: 0.0, range: kHighsInf, weight: 0.0 };
            return;
        }

        // transform() tightens these variable bounds first
        let (best_vub, best_vlb) = (&bounds.best_vub[c], &bounds.best_vlb[c]);
        let has_vub = best_vub.0 != -1;
        let has_vlb = best_vlb.0 != -1;
        if (has_vub && best_vub.1.max_value() > ub + feastol) || (has_vlb && best_vlb.1.min_value() < lb - feastol) {
            return;
        }

        if lb == -kHighsInf && ub == kHighsInf {
            self.kinds[first] = ScreenKind::kFree;
            self.kinds[first + 1] = ScreenKind::kFree;
            return;
        }

        let (lb_dist, ub_dist) = (bounds.lb_dist[c], bounds.ub_dist[c]);
        let (simple_lb_dist, simple_ub_dist) = (bounds.simple_lb_dist[c], bounds.simple_ub_dist[c]);
        if input.is_integral(col) {
            // leave out integers without two finite bounds, those that are replaced
            // by a variable bound, and those with an LP value outside of the bounds
            // by more than rounding
            if range >= kHighsIInfF64
                || max_f(lb_dist, ub_dist) > range + epsilon
                || (range > 1.5 && bounds.bound_dist[c] == 0.0 && simple_lb_dist != 0. && simple_ub_dist != 0.)
            {
                return;
            }
            for k in 0..2 {
                let value = if k == 0 { lb_dist } else { ub_dist };
                let mut fraction = value - value.quick_floor();
                if fraction <= epsilon || fraction >= 1.0 - epsilon {
                    fraction = 0.0;
                }
                self.kinds[first + k] = ScreenKind::kInteger;
                self.terms[first + k] = ScreenTerm { constant: if k == 0 { lb } else { ub }, value, range, weight: fraction };
                self.away[first + k] = value > feastol;
            }
            return;
        }

        for k in 0..2 {
            let positive = k == 0;
            let mut use_upper = !positive;
            let mut use_vbd = if use_upper { has_vub } else { has_vlb };
            if lb_dist < ub_dist - feastol {
                use_upper = false;
                use_vbd = has_vlb && (positive || simple_lb_dist > lb_dist + feastol);
            } else if ub_dist < lb_dist - feastol {
                use_upper = true;
                use_vbd = has_vub && (!positive || simple_ub_dist > ub_dist + feastol);
            }

            let mut constant = if use_upper { ub } else { lb };
            if use_vbd {
                let vbd = if use_upper { best_vub } else { best_vlb };
                constant = vbd.1.constant;
                self.var_bounds[first + k] = ScreenVarBound { col: vbd.0, coef: vbd.1.coef };
                if self.kinds[2 * vbd.0 as usize] == ScreenKind::kUnknown {
                    self.set_terms(input, bounds, vbd.0);
                }
                if self.kinds[2 * vbd.0 as usize] != ScreenKind::kInteger {
                    continue;
                }
            }
            if constant.abs() == kHighsInf {
                continue;
            }

            if positive == use_upper {
                // preprocess_base_inequality() measures the slack from its other bound
                let value = if use_upper { ub_dist } else { lb_dist };
                if range < 2. * value {
                    continue;
                }
                self.terms[first + k] = ScreenTerm { constant, value, range, weight: 1.0 };
            } else {
                // a slack that raises the activity is relaxed away
                self.terms[first + k] = ScreenTerm { constant, value: 0.0, range: kHighsInf, weight: 0.0 };
            }
            self.kinds[first + k] = if use_vbd { ScreenKind::kVariable } else { ScreenKind::kContinuous };
        }
    }

    /// `isSurelyTooLong` after the refresh
    fn is_surely_too_long(&mut self, input: RowInput<'_>, bounds: Bounds<'_>, inds: &[HighsInt], vals: &[f64], max_terms: HighsInt) -> bool {
        let len = inds.len();
        let position = |store: &mut ScreenStore, i: usize| -> usize {
            let k = 2 * inds[i] as usize + (vals[i] < 0.) as usize;
            if store.kinds[k] == ScreenKind::kUnknown {
                store.set_terms(input, bounds, inds[i]);
            }
            k
        };

        // Most rows without that many terms show it soon
        let mut num_first: HighsInt = 0;
        for i in 0..len / 8 {
            let k = position(self, i);
            num_first += self.away[k] as HighsInt;
        }
        if 16 * num_first < max_terms {
            return false;
        }

        // preprocess_base_inequality() scales the row to a largest coefficient of
        // at most 1, and takes integers with small ones for continuous columns
        let mut max_abs = 1.0 / 1024.0;
        for val in vals {
            max_abs = max_f(max_abs, val.abs());
        }
        let feastol = input.mip.progress().feastol;
        let least = 11. * feastol * 2.0 * max_abs;

        let mut num_terms: HighsInt = 0;
        let mut num_others: HighsInt = 0; // that it can take for terms to drop
        for i in 0..len {
            let k = position(self, i);
            let kind = self.kinds[k];
            let is_integer = kind == ScreenKind::kInteger;
            if !is_integer && kind != ScreenKind::kContinuous {
                return false;
            }
            if is_integer && vals[i].abs() > least {
                num_terms += self.away[k] as HighsInt;
            } else {
                num_others += 1;
            }
        }
        num_terms - num_others > max_terms
    }

    /// The number of columns. It is that of every array here, and those of a row are below it
    fn check_columns(&self, inds: &[HighsInt]) -> usize {
        let dim = self.sums.len();
        assert!([self.kinds.len(), self.away.len(), self.terms.len(), self.var_bounds.len()] == [2 * dim; 4]);
        assert!(inds.iter().fold(true, |inside, &col| inside & ((col as u32 as usize) < dim)));
        dim
    }

    /// `screen` after the refresh
    #[allow(unsafe_code)]
    fn screen(&mut self, input: RowInput<'_>, bounds: Bounds<'_>, inds: &[HighsInt], vals: &[f64], rhs: f64) -> Screen {
        let feastol = input.mip.progress().feastol;
        let epsilon = input.mip.progress().epsilon;
        let len = inds.len();
        if self.positions.len() < len {
            self.positions.resize(len, 0);
            self.touched.resize(len, 0);
            self.fractions.resize(len, (0.0, 0.0));
        }
        self.check_columns(inds);
        assert!(vals.len() == len && self.touched.len() >= len && self.fractions.len() >= len);

        let mut row = ScreenRow {
            b: rhs,
            size: rhs.abs(),
            max_abs: 0.0,
            min_contribution: kHighsInf,
            num_nz: 0.0,
            open: false,
            activity: 0.0,
            max_activity: 0.0,
            num_fractions: 0,
        };
        let mut sigma = 0.0;
        let mut is_free = false;

        // continuous columns, whose variable bounds change coefficients of integers
        let mut num_integers = 0;
        let mut num_touched = 0;
        let mut i = 0;
        loop {
            let mut kind = ScreenKind::kUnknown;
            // SAFETY: check_columns() has checked the lengths by column and the columns of the row, and set_terms()
            // changes no length. i is below len, and each entry adds a place to at most one of positions and touched.
            // set_terms() stores only variable bounds whose column it has found in kinds
            let (inds, vals, kinds, terms, var_bounds, mut sums, mut positions, mut touched) = unsafe {
                (
                    Sure::<usize, _>::new(inds), Sure::<usize, _>::new(vals), Sure::<usize, _>::new(&self.kinds),
                    Sure::<usize, _>::new(&self.terms), Sure::<usize, _>::new(&self.var_bounds),
                    SureMut::<usize, _>::new(&mut self.sums), SureMut::<usize, _>::new(&mut self.positions),
                    SureMut::<usize, _>::new(&mut self.touched),
                )
            };
            while i != len {
                let val = vals[i];
                let k = 2 * inds[i] as usize + (val < 0.) as usize;
                kind = kinds[k];
                if kind == ScreenKind::kInteger {
                    positions[num_integers] = i as HighsInt;
                    num_integers += 1;
                    i += 1;
                    continue;
                }
                if kind > ScreenKind::kVariable {
                    break;
                }
                if kind == ScreenKind::kVariable {
                    let vbd = var_bounds[k];
                    let sum = &mut sums[vbd.col as usize];
                    touched[num_touched] = vbd.col;
                    num_touched += (*sum == 0.0) as usize;
                    *sum += val * vbd.coef;
                }
                let term = &terms[k];
                let abs_val = val.abs();
                let constant = val * term.constant;
                row.b -= constant;
                row.size += constant.abs();
                sigma += abs_val * term.value;
                row.num_nz += term.weight;
                row.max_abs = max_f(row.max_abs, abs_val * term.weight);
                row.min_contribution = min_f(row.min_contribution, abs_val * term.range);
                i += 1;
            }
            if i == len {
                break;
            }
            if kind == ScreenKind::kUnknown {
                self.set_terms(input, bounds, inds[i]);
            } else if kind == ScreenKind::kFree {
                is_free = true;
                i += 1;
            } else {
                row.open = true;
                break;
            }
        }

        let ScreenStore { terms, sums, touched, positions, fractions, parts, raised, .. } = self;
        // SAFETY: as above. The positions are places in the row. The columns that are added, those of positions and of
        // touched, are at most len, so that there is room in fractions
        let (terms, mut sums, inds, vals, mut fractions_) = unsafe {
            (
                Sure::<usize, _>::new(terms), SureMut::<usize, _>::new(sums), Sure::<usize, _>::new(inds),
                Sure::<usize, _>::new(vals), SureMut::<usize, _>::new(fractions),
            )
        };
        if !row.open {
            for &position in &positions[..num_integers] {
                let col = inds[position as usize];
                let mut val = vals[position as usize];
                if num_touched != 0 {
                    val += sums[col as usize];
                    sums[col as usize] = 0.0;
                }
                row.add_integer(terms, &mut fractions_, col, val, epsilon, num_touched);
            }
        }
        for &col in &touched[..num_touched] {
            let sum = sums[col as usize];
            sums[col as usize] = 0.0;
            if sum != 0.0 {
                row.add_integer(terms, &mut fractions_, col, sum, epsilon, num_touched);
            }
        }
        if row.open {
            return Screen::kOpen;
        }
        if is_free {
            return Screen::kNoCut;
        }
        let ScreenRow { b, size, max_abs, min_contribution, num_nz, activity, max_activity, num_fractions, .. } = row;

        // preprocess_base_inequality() scales the row by a power of two such that
        // the largest coefficient is in [0.5, 1), but by at most 1024. The
        // tolerances that it uses then are below within a factor of two, and the
        // row is left to it if a comparison is not clear.
        let min_unit = max_f(max_abs, 1.0 / 1024.0);
        let max_unit = 2.0 * min_unit;
        let error = kHighsTiny * 100. * size;

        // rows that the bounds imply
        if max_activity - b <= 0.9 * feastol * min_unit - error {
            return Screen::kNoCut;
        }
        if max_activity - b <= 1.1 * feastol * max_unit + error {
            return Screen::kOpen;
        }

        // small coefficients, too many terms and very large ones
        if min_contribution <= 11. * feastol * max_unit
            || num_nz > 100. + 0.15 * input.lp.num_cols() as f64
            || max_activity >= 0.1 * min_unit * kHighsInvMacheps
        {
            return Screen::kOpen;
        }

        // determine_cover() draws a random number if the right hand side is positive
        let draws = b >= 11. * feastol * max_unit + error;
        if !draws && b > 9. * feastol * min_unit - error {
            return Screen::kOpen;
        }

        if !rounding_fits(&mut fractions[..num_fractions], b - activity, sigma, min_unit, parts, raised) {
            return Screen::kOpen;
        }
        if draws { Screen::kNoCutDraw } else { Screen::kNoCut }
    }
}

/// Each cut of HighsCutGeneration is valid for a relaxation of the base row,
///
///   sum_j a_j y_j - sum_k d_k s_k <= b,  0 <= y_j <= u_j integer,  s_k >= 0,
///
/// with a, d > 0. If the LP solution is a convex combination of points of that
/// set, none of these cuts is violated. To show it, round the fractional y_j
/// at random so that each keeps its LP value on average, and scale the s_k with
/// the amount by which the row is then exceeded. This gives points of the set
/// with the LP solution as their mean if the row is exceeded on average by no
/// more than sigma = sum_k d_k s_k at the LP solution.
///
/// All y_j are rounded with one uniform random number U: y_j is rounded up if U
/// lies in a set of the size of its fraction. In the order of decreasing a_j,
/// each takes the set on which the row's activity is the lowest so far, which
/// leaves the activity nearly the same for all U.
///
/// rounding_fits() does this for terms given by coefficient and fraction, and
/// returns whether the row, whose activity is by `slack` below its right hand
/// side at the LP solution, is exceeded by no more than sigma on average.
#[allow(unsafe_code)]
fn rounding_fits(
    terms: &mut [(f64, f64)], slack: f64, sigma: f64, max_abs: f64, parts: &mut Vec<Part>, raised: &mut Vec<Part>,
) -> bool {
    // From here on, activity counts from where all terms are rounded down
    let mut limit = slack;
    let mut max_coef = 0.0;
    for term in terms.iter() {
        limit += term.0 * term.1;
        max_coef = max_f(max_coef, term.0);
    }

    // An activity whose extremes differ by the spread exceeds the limit, which is
    // its mean plus slack, on average by at most (spread - slack)^2 / (4 spread)
    let is_flat_enough = |spread: f64| {
        let excess = spread - slack;
        excess <= 0.0 || excess * excess <= 4.0 * spread * sigma
    };
    if is_flat_enough(max_coef) {
        return true;
    }

    let max_excess = sigma + 1e-10 * max_abs;
    let mut excess = max_f(0.0, -limit);
    if excess > max_excess {
        return false;
    }

    pdqsort_by(terms, |a, b| a.0 > b.0);

    // Parts of the range of U by decreasing activity, so that those which change
    // are at the end
    parts.resize(kMaxParts + 1, Part::default());
    raised.resize(kMaxParts + 1, Part::default());
    // SAFETY: there are 1 to kMaxParts parts when a term begins, and it raises each of them at most once. What it
    // raises goes back on top of the others, which adds at most the one that it has split
    let (mut parts, mut raised) = unsafe {
        (
            SureMut::<usize, _>::new(&mut parts[..kMaxParts + 1]), SureMut::<usize, _>::new(&mut raised[..kMaxParts + 1]),
        )
    };
    parts[0] = Part { activity: 0.0, size: 1.0 };
    let mut num_parts = 1;

    for &(coef, fraction) in terms.iter() {
        // the spread does not grow beyond the largest coefficient that is left
        if is_flat_enough(max_f(coef, parts[0].activity - parts[num_parts - 1].activity)) {
            return true;
        }
        if num_parts > kMaxParts {
            return false;
        }

        // take out the lowest parts of the size of the fraction, of the last one
        // only a share, and raise them
        let mut size = fraction;
        let mut num_raised = 0;
        while size > 1e-14 && num_parts != 0 {
            let part = &mut parts[num_parts - 1];
            let activity = part.activity + coef;
            let share = min_f(size, part.size);
            if activity > limit {
                excess += share * (activity - max_f(part.activity, limit));
            }
            raised[num_raised] = Part { activity, size: share };
            num_raised += 1;
            size -= share;
            part.size -= share;
            if part.size > 1e-14 {
                break;
            }
            num_parts -= 1;
        }
        // no part falls again, so what is too much now stays too much
        if excess > max_excess {
            return false;
        }

        // put them back in order
        let mut from = num_parts;
        let mut to = num_parts + num_raised;
        let end = to;
        let mut k = 0;
        while k != num_raised {
            to -= 1;
            if from != 0 && parts[from - 1].activity < raised[k].activity {
                from -= 1;
                parts[to] = parts[from];
            } else {
                parts[to] = raised[k];
                k += 1;
            }
        }
        num_parts = to;
        for k in to..end {
            if num_parts != 0 && parts[num_parts - 1].activity <= parts[k].activity + 1e-12 * max_abs {
                parts[num_parts - 1].size += parts[k].size;
            } else {
                parts[num_parts] = parts[k];
                num_parts += 1;
            }
        }
    }
    true
}

/// the range of what the rows of a path may subtract for a column, and the size
/// of the terms in it
struct PathRange {
    lower: f64,
    upper: f64,
    size: f64,
}

impl PathRange {
    fn include(&mut self, constant: f64, product: f64) {
        let value = constant + product;
        let finite = value.abs() < kHighsInf;
        self.lower = if finite { min_f(self.lower, value) } else { -kHighsInf };
        self.upper = if finite { max_f(self.upper, value) } else { kHighsInf };
        self.size = max_f(self.size, constant.abs() + product.abs());
    }

    // An integer column gets the simple bound that is closer to the LP solution.
    // If none clearly is, that depends on its sign and on the rows before.
    // Returns false if the column may be replaced by a variable bound.
    fn include_integer(&mut self, input: RowInput<'_>, bounds: Bounds<'_>, col: HighsInt, constant: f64, coef: f64) -> bool {
        let feastol = input.mip.progress().feastol;
        let j = col as usize;
        let lb = input.lb(col);
        let ub = input.ub(col);
        if !input.is_integral(col) || (lb == -kHighsInf && ub == kHighsInf) {
            return false;
        }
        let (simple_lb_dist, simple_ub_dist) = (bounds.simple_lb_dist[j], bounds.simple_ub_dist[j]);
        if ub - lb > 1.5 && bounds.bound_dist[j] == 0.0 && simple_lb_dist != 0. && simple_ub_dist != 0. {
            return false;
        }
        let closer_lb = bounds.lb_dist[j] < bounds.ub_dist[j];
        if !closer_lb || simple_lb_dist >= simple_ub_dist - feastol {
            self.include(constant, coef * ub);
        }
        if closer_lb || simple_ub_dist >= simple_lb_dist - feastol {
            self.include(constant, coef * lb);
        }
        true
    }
}

/// `setPathTerm`: the term to store for the column
fn path_term(input: RowInput<'_>, bounds: Bounds<'_>, col: HighsInt) -> PathTerm {
    let feastol = input.mip.progress().feastol;
    let c = col as usize;
    let mut term = PathTerm { value: 0.0, radius: kHighsInf, var_bounds: 0 };
    let mut range = PathRange { lower: kHighsInf, upper: -kHighsInf, size: 0.0 };

    let lb = input.lb(col);
    let ub = input.ub(col);
    let (best_vub, best_vlb) = (&bounds.best_vub[c], &bounds.best_vlb[c]);
    let has_vub = best_vub.0 != -1;
    let has_vlb = best_vlb.0 != -1;
    if ub - lb < input.mip.options().small_matrix_value {
        // the sign of the coefficient decides which bound is used
        range.include(0.0, min_f(lb, ub));
        range.include(0.0, max_f(lb, ub));
    } else if (lb == -kHighsInf && ub == kHighsInf)
        || (has_vub && best_vub.1.max_value() > ub + feastol)
        || (has_vlb && best_vlb.1.min_value() < lb - feastol)
    {
        return term;
    } else if input.is_integral(col) {
        if !range.include_integer(input, bounds, col, 0.0, 1.0) {
            return term;
        }
    } else {
        // A continuous column gets the closer bound. Of its simple bound and an
        // equally close variable bound, its sign and the rows before decide.
        let (lb_dist, ub_dist) = (bounds.lb_dist[c], bounds.ub_dist[c]);
        if lb_dist <= ub_dist + feastol {
            if !has_vlb || bounds.simple_lb_dist[c] <= lb_dist + feastol {
                range.include(0.0, lb);
            }
            if has_vlb {
                if !range.include_integer(input, bounds, best_vlb.0, best_vlb.1.constant, best_vlb.1.coef) {
                    return term;
                }
                term.var_bounds += 1;
            }
        }
        if ub_dist <= lb_dist + feastol {
            if !has_vub || bounds.simple_ub_dist[c] <= ub_dist + feastol {
                range.include(0.0, ub);
            }
            if has_vub {
                if !range.include_integer(input, bounds, best_vub.0, best_vub.1.constant, best_vub.1.coef) {
                    return term;
                }
                term.var_bounds += 1;
            }
        }
    }

    let radius = 0.5 * (range.upper - range.lower);
    if !(radius >= 0.0 && radius < kHighsInf) {
        return term;
    }
    term.value = range.lower + radius;
    // with room for the rounding errors here, in transform() and in the sum over
    // a row
    term.radius = radius + kHighsTiny * 100. * range.size;
    term
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::highs_api::highs::Highs;
    use crate::lp_data::h_const::{HighsVarType, MatrixFormat};
    use crate::lp_data::h_struct::{HighsProfiling, HighsSolution};
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::lp_data::highs_lp::HighsLp;
    use crate::lp_data::highs_status::HighsStatus;
    use crate::mip::highs_lp_relaxation::{LpDomain, Status};
    use crate::mip::highs_mip_solver::HighsMipSolver;
    use crate::mip::highs_mip_solver_data::{search_inputs, search_plan, HighsMipSolverData};
    use crate::mip::highs_mip_worker::MipView;

    /// The model with its LP relaxation solved, as the C++ tests set it up
    fn solved_relaxation(highs: &mut Highs, lp: &HighsLp, integral_cols: Vec<HighsInt>) -> (HighsMipSolver, Box<HighsMipSolverData>) {
        crate::parallel::highs_parallel::initialize_scheduler(1);
        let mut callback = HighsCallback::new(&mut *highs);
        let mut solver = HighsMipSolver::new(&mut callback, highs.get_options(), lp, &HighsSolution::default(), false, 0);
        solver.set_profiling(HighsProfiling::default().for_worker(false));
        let mut data = HighsMipSolverData::new(&solver);
        data.progress.feastol = 1e-6;
        data.progress.epsilon = 1e-9;
        data.rowintegral = vec![0; lp.num_row_ as usize];
        data.setup_propagation_rows(lp);
        data.domains[0].setup_propagation(&solver, &data.ar_start_, &data.ar_index_, &data.ar_value_, &data.row_side_magnitude, &data.row_coef_error, None);
        data.integral_cols = integral_cols;
        data.uplocks = vec![1; lp.num_col_ as usize];
        data.downlocks = vec![1; lp.num_col_ as usize];
        {
            let inputs = search_inputs!(data, false);
            let view = MipView::Serial(&solver, &inputs);
            data.lps[0].load_model(view, &data.domains[0]).unwrap();
            let result = data.lps[0].resolve_lp(view, &mut data.cutpools[0], LpDomain::Root(&mut data.domains[0]), kHighsInf);
            assert_eq!(result.finish(&mut data.domains[0], None), Status::kOptimal);
        }
        (solver, data)
    }

    /// C++ test `mip-transformed-lp-tightened-bound`
    #[test]
    fn mip_transformed_lp_tightened_bound() {
        // The transformed LP measures the distances of the LP solution to the bounds
        // of a column. Cleaning up the variable bounds may tighten those bounds, here
        // from an infinite lower bound of a free integer column to a finite one
        // objective: min x
        // columns: x (free integer), y (binary)
        // row: x >= -5
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1., 0.];
        lp.col_lower_ = vec![-kHighsInf, 0.];
        lp.col_upper_ = vec![kHighsInf, 1.];
        lp.row_lower_ = vec![-5.];
        lp.row_upper_ = vec![kHighsInf];
        lp.a_matrix_.start_ = vec![0, 1, 1];
        lp.a_matrix_.index_ = vec![0];
        lp.a_matrix_.value_ = vec![1.];
        lp.integrality_ = vec![HighsVarType::kInteger; 2];
        lp.set_matrix_dimensions();
        let mut highs = Highs::new();
        let (solver, mut data) = solved_relaxation(&mut highs, &lp, vec![0, 1]);
        assert_eq!(data.lps[0].get_solution().col_value[0], -5.0);

        // x >= 100 y - 150 implies x >= -150
        data.implications.add_vlb(&data.domains[0], 0, 1, 100.0, -150.0, -1);
        assert_eq!(data.domains[0].col_lower_[0], -kHighsInf);
        let plan = search_plan!(data);
        let view = CutView::Serial(&solver, &plan, &data.progress, 0);
        let mut trans_lp = HighsTransformedLp::new(
            view, &data.nodequeue, &data.cutpools[0], &data.lps[0],
            &mut SeparationInput::Serial(&mut data.implications), &mut data.domains[0], None, &data.cliquetable,
        );
        assert_eq!(data.domains[0].col_lower_[0], -150.0);
        assert_eq!(trans_lp.bound_distance(0), 145.0);

        // With x = x' - 150 and x' >= 0, the row -x <= 5 is -x' <= -145
        let mut vals = vec![-1.0];
        let mut inds = vec![0];
        let (mut upper, mut solval) = (Vec::new(), Vec::new());
        let mut rhs = 5.0;
        let mut integers_positive = false;
        assert!(trans_lp.transform(
            view, &data.cutpools[0], &data.lps[0], &data.domains[0], &mut vals, &mut upper, &mut solval,
            &mut inds, &mut rhs, &mut integers_positive, false, false,
        ));
        assert_eq!(vals, [-1.0]);
        assert_eq!(solval, [145.0]);
        assert_eq!(rhs, -145.0);
    }

    /// `std::mt19937_64`
    struct Mt19937_64([u64; 312], usize);

    impl Mt19937_64 {
        fn new(seed: u64) -> Self {
            let mut x = [seed; 312];
            for i in 1..312 {
                x[i] = 6364136223846793005u64.wrapping_mul(x[i - 1] ^ (x[i - 1] >> 62)).wrapping_add(i as u64);
            }
            Self(x, 312)
        }

        fn next(&mut self) -> u64 {
            if self.1 == 312 {
                for k in 0..312 {
                    let y = (self.0[k] & 0xffffffff80000000) | (self.0[(k + 1) % 312] & 0x7fffffff);
                    self.0[k] = self.0[(k + 156) % 312] ^ (y >> 1) ^ if y & 1 != 0 { 0xb5026f5aa96619e9 } else { 0 };
                }
                self.1 = 0;
            }
            let mut z = self.0[self.1];
            self.1 += 1;
            z ^= (z >> 29) & 0x5555555555555555;
            z ^= (z << 17) & 0x71d67fffeda60000;
            z ^= (z << 37) & 0xfff7eee000000000;
            z ^ (z >> 43)
        }
    }

    /// C++ test `mip-transformed-lp-too-long`
    #[test]
    fn mip_transformed_lp_too_long() {
        // Cut generation gives a base row up if more than a number of its terms can't
        // be dropped: integers that are not at the bound they are shifted to.
        // is_surely_too_long() may only say so if it holds for the transformed row,
        // however many terms can be dropped in their place
        let num_col: HighsInt = 80;
        let num_row: HighsInt = 12;
        let mut random = Mt19937_64::new(1);
        let mut below = |n: HighsInt| (random.next() % n as u64) as HighsInt;
        let mut lp = HighsLp::default();
        lp.num_col_ = num_col;
        lp.num_row_ = num_row;
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = vec![0];
        for col in 0..num_col {
            lp.col_cost_.push((below(41) - 20) as f64);
            lp.col_lower_.push(0.);
            lp.col_upper_.push(if col % 4 != 0 { 1. } else { 7. });
            lp.integrality_.push(if col % 8 == 5 { HighsVarType::kContinuous } else { HighsVarType::kInteger });
        }
        for _ in 0..num_row {
            let mut col = below(5);
            while col < num_col {
                lp.a_matrix_.index_.push(col);
                lp.a_matrix_.value_.push((1 + below(9)) as f64);
                col += 1 + below(5);
            }
            let end = lp.a_matrix_.index_.len() as HighsInt;
            lp.a_matrix_.start_.push(end);
            lp.row_lower_.push(-kHighsInf);
            lp.row_upper_.push(40. + below(20) as f64 + 0.5);
        }
        let mut highs = Highs::new();
        highs.set_option_value("output_flag", false);
        assert!(highs.pass_model(lp) == HighsStatus::kOk);
        let mut lp = highs.get_lp().clone();
        lp.ensure_colwise();
        let integral_cols = (0..num_col).filter(|&col| lp.integrality_[col as usize] == HighsVarType::kInteger).collect();
        let (solver, mut data) = solved_relaxation(&mut highs, &lp, integral_cols);
        let plan = search_plan!(data);
        let view = CutView::Serial(&solver, &plan, &data.progress, 0);
        let mut trans_lp = HighsTransformedLp::new(
            view, &data.nodequeue, &data.cutpools[0], &data.lps[0],
            &mut SeparationInput::Serial(&mut data.implications), &mut data.domains[0], None, &data.cliquetable,
        );
        let (pool, relaxation, domain) = (&data.cutpools[0], &data.lps[0], &data.domains[0]);

        let mut num_long = 0;
        let mut num_sure = 0;
        for _ in 0..2000 {
            let mut inds: Vec<HighsInt> = Vec::new();
            let mut vals: Vec<f64> = Vec::new();
            let mut col = below(3);
            while col < num_col + num_row {
                inds.push(col);
                let size = (1 + below(9)) as f64;
                let sign = if below(2) != 0 { 1.0 } else { -1.0 };
                vals.push(size * sign * if below(20) != 0 { 1.0 } else { 1e-6 });
                col += 1 + below(3);
            }
            let max_terms = below(30);
            let sure = trans_lp.is_surely_too_long(view, pool, relaxation, domain, &inds, &vals, max_terms);

            let (mut upper, mut solval) = (Vec::new(), Vec::new());
            let mut rhs = 1.0;
            let mut integers_positive = true;
            let mut num_kept = 0;
            if trans_lp.transform(
                view, pool, relaxation, domain, &mut vals, &mut upper, &mut solval, &mut inds, &mut rhs,
                &mut integers_positive, false, false,
            ) {
                for i in 0..inds.len() {
                    let slack = if vals[i] > 0. { solval[i] } else { upper[i] - solval[i] };
                    if !relaxation.is_col_integral(view, pool, inds[i]) || vals[i].abs() < 1e-3 {
                        num_kept -= 1;
                    } else if slack > 1e-6 {
                        num_kept += 1;
                    }
                }
            }
            assert!(!sure || num_kept > max_terms);
            num_sure += sure as HighsInt;
            num_long += (num_kept > max_terms) as HighsInt;
        }
        assert!(num_sure > 200, "{num_sure}");
        assert!(num_sure <= num_long);
    }
}
