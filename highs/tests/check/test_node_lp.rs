//! Port of the tests of `check/TestMipSolver.cpp` that need no more than the node
//! LP kernel, LP proofs, the box search and the search control. They are in a file
//! of their own, under the names they have there.
//!
//! Where C++ leaves the order of two draws open, they are drawn from left to
//! right. `kernel.wide` has no counterpart: there is one path.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsBasis;
use highs::lp_data::highs_status::HighsStatus;
use highs::lp_data::highs_lp::HighsLp;
use highs::mip::highs_box::{HighsBox, HighsBoxModel};
use highs::mip::highs_box_search::{HighsBoxSearch, HighsBranchingCosts, Status};
use highs::mip::highs_lp_proof::*;
use highs::mip::highs_node_index::{CutMut, Pos, Row, Table, Var};
use highs::mip::highs_node_lp::*;
use highs::mip::highs_node_lp_hook::{NodeLpHook, kMaxUpdate};
use highs::mip::highs_node_lp_rows::InverseRows;
use highs::mip::highs_search_control::*;
use highs::mip::highs_work_clock::HighsWorkClock;
use highs::util::h_factor::HFactor;
use highs::util::h_factor_const::*;
use highs::util::highs_c_double::HighsCDouble;
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;
use highs::util::highs_sparse_matrix::HighsSparseMatrix;
use highs::util::std_algo::{Mt19937, UniformRandomBitGenerator, shuffle};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

const kLimit: i32 = 100000; // of iterations, the default in the C++

/// `std::mt19937_64`
pub struct Random {
    x: [u64; 312],
    p: usize,
}

impl Random {
    pub fn new(seed: u64) -> Self {
        let mut x = [0u64; 312];
        x[0] = seed;
        for i in 1..312 {
            let prev = x[i - 1];
            x[i] = 6364136223846793005u64.wrapping_mul(prev ^ (prev >> 62)).wrapping_add(i as u64);
        }
        Random { x, p: 312 }
    }
    fn next(&mut self) -> u64 {
        if self.p == 312 {
            for k in 0..312 {
                let y = (self.x[k] & (!0 << 31)) | (self.x[(k + 1) % 312] & 0x7fffffff);
                let a = if y & 1 != 0 { 0xb5026f5aa96619e9 } else { 0 };
                self.x[k] = self.x[(k + 156) % 312] ^ (y >> 1) ^ a;
            }
            self.p = 0;
        }
        let mut z = self.x[self.p];
        self.p += 1;
        z ^= (z >> 29) & 0x5555555555555555;
        z ^= (z << 17) & 0x71d67fffeda60000;
        z ^= (z << 37) & 0xfff7eee000000000;
        z ^ (z >> 43)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// `below(n)` as a condition
    fn yes(&mut self, n: usize) -> bool {
        self.below(n) != 0
    }
    /// `below(n)` as a number
    fn num(&mut self, n: usize) -> f64 {
        self.below(n) as f64
    }
}

impl UniformRandomBitGenerator for Random {
    fn min() -> u64 {
        0
    }
    fn max() -> u64 {
        u64::MAX
    }
    fn generate(&mut self) -> u64 {
        self.next()
    }
}

#[test]
fn mt19937_64_as_in_the_standard() {
    // [rand.predef]: the 10000th value of a default-constructed engine
    let mut random = Random::new(5489);
    for _ in 1..10000 {
        random.next();
    }
    assert_eq!(random.next(), 9981545732273789042);
}

fn ldexp(x: f64, e: i32) -> f64 {
    x * 2f64.powi(e)
}
fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|v| v.to_bits()).collect()
}
fn is_basic(kernel: &HighsNodeLp, j: Var) -> bool {
    kernel.pos[j] != kernel.Z
}
fn basics(kernel: &HighsNodeLp) -> Vec<u8> {
    Var::first(kernel.N).map(|j| is_basic(kernel, j) as u8).collect()
}
/// An LP without columns, whose rows are zero
fn load_rows(kernel: &mut HighsNodeLp, num_row: usize) {
    let zero = vec![0.0; num_row];
    kernel.load(0, num_row, &[0i32], &[], &[], &[], &[], &[], &zero, &zero, 0.0);
}
fn unit_costs(num_col: usize) -> HighsBranchingCosts {
    HighsBranchingCosts {
        up: vec![1.0; num_col],
        down: vec![1.0; num_col],
        numUp: vec![0.0; num_col],
        numDown: vec![0.0; num_col],
        average: 0.0,
    }
}

#[test]
fn mip_lp_proof() {
    // What multipliers of the rows prove about an LP, worked out by hand
    //   min 10 + x + 2 y + z, x + y >= 3, x - z <= 4
    //   x >= 0, 1 <= y <= 5, -2 <= z <= 8
    // y is an integer column, so nothing misses its bounds
    let mut lp = HighsLp::default();
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.offset_ = 10.0;
    lp.col_cost_ = vec![1.0, 2.0, 1.0];
    lp.col_lower_ = vec![0.0, 1.0, -2.0];
    lp.col_upper_ = vec![kHighsInf, 5.0, 8.0];
    lp.row_lower_ = vec![3.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 4.0];
    lp.a_matrix_.start_ = vec![0, 2, 3, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
    let row_move = [1e-9, 4e-9];
    let lower_move = [1e-9, 0.0, 1e-9];
    let mut upper_move = [0.0; 3];
    let mut size = [0.0; 3];
    fn prove(
        lp: &HighsLp,
        [row_move, lower_move, upper_move, size]: [&[f64]; 4],
        multipliers: [f64; 2],
        ray: bool,
    ) -> HighsLpProof {
        let cost = if ray { None } else { Some(&lp.col_cost_[..]) };
        let columns =
            HighsLpProofColumns { lower: &lp.col_lower_, upper: &lp.col_upper_, lower_move, upper_move, size };
        let y = multipliers.to_vec();
        let proof = prove_lp::<f64>(lp, y.clone(), cost, row_move, &columns, vec![], &[]);
        let exact = prove_lp::<HighsCDouble>(lp, y, cost, row_move, &columns, vec![], &[]);
        // Doubles prove the same or less. Rounding can leave the sign of a reduced
        // cost open there
        assert!(proof.bound <= exact.bound);
        if proof.bound == -kHighsInf {
            return exact;
        }
        assert!(proof.bound > exact.bound - 1e-9);
        assert!((proof.charge - exact.charge).abs() < 1e-20);
        proof
    }
    macro_rules! prove {
        ($y:expr, $ray:expr) => {
            prove(&lp, [&row_move, &lower_move, &upper_move, &size], $y, $ray)
        };
    }

    // The reduced costs are 0.5, 1 and 0.5, and the terms 3 - 2 + 0 + 1 - 1
    let mut proof = prove!([1.0, -0.5], false);
    assert!(proof.bound <= 11.0);
    assert!(proof.bound > 11.0 - 1e-13);
    // The rows cost 1 and 0.5 times their moves, x and z 0.5 times theirs
    assert!((proof.charge - 4e-9).abs() < 1e-20);
    // A small charge is left out, and a larger one counts in full
    assert!(proof.lower_bound(5e-9) == proof.bound);
    assert!(proof.lower_bound(3e-9) == proof.bound - proof.charge);

    // The first row has no upper side, so its multiplier does not count. The
    // reduced costs are 1.5, 2 and 0.5, and the terms -2 + 0 + 2 - 1
    proof = prove!([-1.0, -0.5], false);
    assert!(proof.bound <= 9.0);
    assert!(proof.bound > 9.0 - 1e-13);

    // The reduced cost of x is -1e-9, and x has no upper bound: no proof, though
    // that is far below the dual tolerance
    assert!(prove!([1.0 + 1e-9, 0.0], false).bound == -kHighsInf);
    // With an upper bound it costs what x can gain
    lp.col_upper_[0] = 1000.0;
    proof = prove!([1.0 + 1e-9, 0.0], false);
    assert!(proof.bound < 12.0 - 0.99e-6);
    assert!(proof.bound > 12.0 - 1.01e-6);
    // The first row costs its move and z the one of its lower bound
    assert!((proof.charge - 2e-9).abs() < 1e-17);
    // x is at its upper bound, so the move of that one counts
    upper_move[0] = 1.0;
    assert!((prove!([1.0 + 1e-9, 0.0], false).charge - 3e-9).abs() < 1e-15);
    assert!(prove!([1.0, f64::NAN], false).bound == -kHighsInf);
    assert!(prove!([1.0, f64::NAN], false).lower_bound(0.0) == -kHighsInf);
    lp.col_upper_[0] = kHighsInf;
    // The coefficients of x count at its value in the LP: 1 for its cost, 1 and
    // 0.5 for the rows
    size[0] = 1e6;
    assert!((prove!([1.0, -0.5], false).charge - 4.3e-9).abs() < 1e-15);
    size[0] = 0.0;

    // x + y >= 3 and x + y <= 3 - gap exclude each other. The charge decides
    // whether that is more than the errors of the sides
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.start_ = vec![0, 2, 4, 4];
    lp.a_matrix_.value_ = vec![1.0; 4];
    let gap = ldexp(1.0, -30); // 9.3e-10
    lp.row_upper_[1] = 3.0 - gap;
    proof = prove!([1e4, -1e4], true);
    assert!((proof.bound - 1e4 * gap).abs() < 1e-9);
    assert!(proof.bound > 1e-6);
    assert!((proof.charge - 5e-5).abs() < 1e-15);
    assert!(!proves_infeasible(&proof, 1e-6));
    lp.row_upper_[1] = 2.9;
    assert!(proves_infeasible(&prove!([1.0, -1.0], true), 1e-6));

    // min 0.7 x, 0.1 x >= 1, 0.6 x >= 1 with multipliers of one. The reduced cost
    // of x is zero in doubles, and -2.8e-17 for the coefficients that these are.
    // That is a gain, however far x can move, so it needs an upper bound
    lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.7];
    lp.col_lower_ = vec![0.0];
    lp.col_upper_ = vec![kHighsInf];
    lp.row_lower_ = vec![1.0, 1.0];
    lp.row_upper_ = vec![kHighsInf, kHighsInf];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![0.1, 0.6];
    assert!(0.7 - 0.1 - 0.6 == 0.0);
    let prove_column = |lp: &HighsLp, multipliers: [f64; 2], rest: &[f64]| {
        let zeros = [0.0; 2];
        let columns = HighsLpProofColumns {
            lower: &lp.col_lower_,
            upper: &lp.col_upper_,
            lower_move: &zeros,
            upper_move: &zeros,
            size: &zeros,
        };
        let cost = Some(&lp.col_cost_[..]);
        let y = multipliers.to_vec();
        let bound = prove_lp::<f64>(lp, y.clone(), cost, &zeros, &columns, vec![], &[]).bound;
        let exact = prove_lp::<HighsCDouble>(lp, y, cost, &zeros, &columns, rest.to_vec(), &[]).bound;
        assert!(bound <= exact);
        exact
    };
    assert!(prove_column(&lp, [1.0, 1.0], &[]) == -kHighsInf);
    // What a double doesn't hold of a multiplier makes up for it
    assert!((prove_column(&lp, [1.0, 1.0], &[0.0, -5e-17]) - 2.0).abs() < 1e-14);
    assert!((prove_column(&lp, [1.0, 1.0 - 1e-13], &[]) - 2.0).abs() < 1e-12);
    // With an upper bound it costs what x can gain
    lp.col_upper_ = vec![1e16];
    assert!((prove_column(&lp, [1.0, 1.0], &[]) - (2.0 - 0.2776)).abs() < 1e-4);

    // min (1 - delta) x, x >= 5, -x <= 48 with multipliers 1 and delta. The
    // second has the wrong sign for the side of its row, so it does not count,
    // and x has the reduced cost -delta
    let delta = ldexp(1.0, -50);
    lp.col_cost_ = vec![1.0 - delta];
    lp.col_lower_ = vec![-kHighsInf];
    lp.col_upper_ = vec![kHighsInf];
    lp.row_lower_ = vec![5.0, -kHighsInf];
    lp.row_upper_ = vec![kHighsInf, 48.0];
    lp.a_matrix_.value_ = vec![1.0, -1.0];
    assert!(prove_column(&lp, [1.0, delta], &[]) == -kHighsInf);
    assert!((prove_column(&lp, [1.0 - delta, 0.0], &[]) - 5.0).abs() < 1e-13);
}

#[derive(Default)]
struct QuickProof {
    lp: HighsLp,
    row_move: Vec<f64>,
    col_move: Vec<f64>,
    global_lower: Vec<f64>,
    global_upper: Vec<f64>,
    quick: HighsLpQuickProof,
}

impl QuickProof {
    fn setup(&mut self) {
        self.quick.setup(&self.lp, &self.global_lower, &self.global_upper);
        if !self.quick.usable() {
            return;
        }
        for (i, move_) in self.row_move.iter().enumerate() {
            self.quick.cover_move(i as HighsInt, 1.1 * move_);
        }
        for (j, &move_) in self.col_move.iter().enumerate() {
            self.quick.set_move(j as HighsInt, move_);
        }
    }
    fn quick_bound(&mut self, multipliers: &[f64], negligible: f64) -> f64 {
        self.quick.lower_bound(&self.lp, &self.global_lower, &self.global_upper, multipliers, negligible)
    }
    fn full_bound(&self, multipliers: &[f64], negligible: f64) -> f64 {
        let lp = &self.lp;
        let mut lower = lp.col_lower_.clone();
        let mut upper = lp.col_upper_.clone();
        for j in 0..lower.len() {
            if lower[j] == -kHighsInf {
                lower[j] = self.global_lower[j];
            }
            if upper[j] == kHighsInf {
                upper[j] = self.global_upper[j];
            }
        }
        let size = vec![0.0; lower.len()];
        let columns = HighsLpProofColumns {
            lower: &lower,
            upper: &upper,
            lower_move: &self.col_move,
            upper_move: &self.col_move,
            size: &size,
        };
        prove_lp::<f64>(lp, multipliers.to_vec(), Some(&lp.col_cost_), &self.row_move, &columns, vec![], &[])
            .lower_bound(negligible)
    }
    fn require_near(&mut self, multipliers: &[f64], expected: f64) {
        let bound = self.quick_bound(multipliers, 1e-6);
        assert!(bound <= expected);
        assert!(bound > expected - 1e-9);
        assert!(bound <= self.full_bound(multipliers, 1e-6));
    }
}

#[test]
fn mip_lp_quick_proof() {
    // The quick proof stands in for the full one if it reaches a limit, so it
    // must never prove more, and should seldom prove much less
    let mut t = QuickProof::default();

    // min 10 + x + 2 y + z, x + y >= 3, x - z <= 4
    // 0 <= x <= 1000, 1 <= y <= 5, -2 <= z <= 8, where the LP lacks the 1000
    t.lp.num_col_ = 3;
    t.lp.num_row_ = 2;
    t.lp.offset_ = 10.0;
    t.lp.col_cost_ = vec![1.0, 2.0, 1.0];
    t.lp.col_lower_ = vec![0.0, 1.0, -2.0];
    t.lp.col_upper_ = vec![kHighsInf, 5.0, 8.0];
    t.lp.row_lower_ = vec![3.0, -kHighsInf];
    t.lp.row_upper_ = vec![kHighsInf, 4.0];
    t.lp.a_matrix_.start_ = vec![0, 2, 3, 4];
    t.lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    t.lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
    t.global_lower = vec![0.0, 1.0, -2.0];
    t.global_upper = vec![1000.0, 5.0, 8.0];
    t.row_move = vec![0.0; 2];
    t.col_move = vec![0.0; 3];
    t.setup();
    assert!(t.quick.usable());
    let y = [1.0, -0.5];
    t.require_near(&y, 11.0);
    // The first row has no upper side, so its multiplier does not count
    t.require_near(&[-1.0, -0.5], 9.0);
    assert!(t.quick_bound(&[1.0, f64::NAN], 1e-6) == -kHighsInf);
    assert!(t.quick_bound(&[1.0, -kHighsInf], 1e-6) == -kHighsInf);
    // The costs can change while the rows stay as they are. The reduced costs are
    // -1e9 and 1, and the terms 10 + 3 - 1e12 + 1 - 2
    t.lp.col_cost_ = vec![1.0 - 1e9, 2.0, 1.0];
    let bound = t.quick_bound(&[1.0, 0.0], 1e-6);
    assert!(bound <= t.full_bound(&[1.0, 0.0], 1e-6));
    assert!(bound > 12.0 - 1e12 - 1.0);
    t.lp.col_cost_ = vec![1.0, 2.0, 1.0];
    // A charge counts in full if it is not negligible: 0.5 for x and z each
    t.col_move = vec![1e-3, 0.0, 1e-3];
    t.setup();
    assert!(t.quick_bound(&y, 1e-2) > 11.0 - 1e-9);
    assert!(t.quick_bound(&y, 1e-4) < 11.0 - 1e-3);
    assert!(t.quick_bound(&y, 1e-4) > 11.0 - 1.001e-3);
    // The move of a row can be what makes it count
    t.row_move[0] = 1e-9;
    t.setup();
    assert!(t.quick_bound(&y, 1e-3 + 5e-10) < 11.0 - 1e-3);
    assert!(t.quick_bound(&y, 1e-3 + 5e-10) <= t.full_bound(&y, 1e-3 + 5e-10));
    assert!(t.quick_bound(&y, 1e-3 + 5e-9) > 11.0 - 1e-6);
    t.row_move[0] = 0.0;
    t.setup();
    // Another domain can have bounds that the setup does not cover
    t.global_upper[0] = 2000.0;
    assert!(t.quick_bound(&y, 1e-6) == -kHighsInf);
    t.setup();
    assert!(t.quick_bound(&y, 1e-2) > 11.0 - 1e-9);
    t.global_upper[0] = kHighsInf;
    assert!(t.quick_bound(&y, 1e-6) == -kHighsInf);
    t.setup();
    assert!(!t.quick.usable());
    assert!(t.quick_bound(&y, 1e-6) == -kHighsInf);

    // Sizes from 1e-6 to 1e6 in one LP, and terms that cancel
    let mut random = HighsRandom::new(1);
    fn draw(random: &mut HighsRandom) -> f64 {
        let size = 10f64.powf(random.real(-6.0, 6.0));
        if random.integer_sup(2) == 0 { size } else { -size }
    }
    for _ in 0..300 {
        let mut lp = HighsLp::default();
        lp.num_col_ = 1 + random.integer_sup(200);
        lp.num_row_ = 1 + random.integer_sup(30);
        lp.offset_ = draw(&mut random);
        let mut multipliers = vec![];
        t.row_move.clear();
        for _ in 0..lp.num_row_ {
            multipliers.push(if random.integer_sup(4) == 0 { 0.0 } else { draw(&mut random) });
            let side = draw(&mut random);
            let kind = random.integer_sup(3);
            lp.row_lower_.push(if kind == 0 { -kHighsInf } else { side });
            lp.row_upper_.push(if kind == 1 { kHighsInf } else { side });
            t.row_move.push(1e-15 * side.abs());
        }
        t.col_move.clear();
        lp.a_matrix_.start_ = vec![0];
        for _ in 0..lp.num_col_ {
            let mut cost = draw(&mut random);
            let cancels = random.integer_sup(2) == 0;
            if cancels {
                cost = 0.0;
            }
            for i in 0..lp.num_row_ {
                if random.integer_sup(3) != 0 {
                    continue;
                }
                let value = draw(&mut random);
                lp.a_matrix_.index_.push(i);
                lp.a_matrix_.value_.push(value);
                let i = i as usize;
                let multiplier: f64 = multipliers[i];
                let side: f64 = if multiplier > 0.0 { lp.row_lower_[i] } else { lp.row_upper_[i] };
                if cancels && side.abs() < kHighsInf {
                    cost += value * multiplier;
                }
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
            lp.col_cost_.push(cost);
            let lower = draw(&mut random);
            lp.col_lower_.push(lower);
            lp.col_upper_.push(lower + draw(&mut random).abs());
            t.col_move.push(if random.integer_sup(2) == 0 { 0.0 } else { 1e-9 });
        }
        t.global_lower = lp.col_lower_.clone();
        t.global_upper = lp.col_upper_.clone();
        if random.integer_sup(2) == 0 {
            lp.col_upper_[0] = kHighsInf;
        }
        t.lp = lp;
        t.setup();
        assert!(t.quick.usable());
        for negligible in [0.0, 1e300] {
            let bound = t.quick_bound(&multipliers, negligible);
            assert!(bound > -kHighsInf);
            assert!(bound <= t.full_bound(&multipliers, negligible));
        }
    }
}

#[test]
fn node_lp_kernel_badly_scaled_bases() {
    // Small bases with entries from 2^-30 to 2^30, half of them with two columns
    // that are nearly the same. The node LP kernel has its own LU: it has to
    // refuse the bases that HFactor finds singular, and to solve with the others
    let r = &mut Random::new(1);
    let mut num_solved = 0;
    let mut num_refused = 0;
    for _ in 0..4000 {
        let m = 2 + r.below(12);
        let n = 1 + r.below(m);
        // The slacks of the first n of these rows are not basic
        let mut row = vec![0; m];
        for i in 0..m {
            let k = r.below(i + 1);
            row[i] = row[k];
            row[k] = i;
        }
        let spread = r.below(31);
        let entry = |r: &mut Random| {
            let exponent = r.below(2 * spread + 1) as i32 - spread as i32;
            ldexp(1.0 + r.num(8) / 8.0, exponent) * if r.yes(2) { 1.0 } else { -1.0 }
        };
        let mut column = vec![vec![0.0; m]; n];
        for j in 0..n {
            for _ in 0..r.below(5) {
                let v = entry(r);
                column[j][r.below(m)] = v;
            }
            column[j][row[j]] = entry(r);
        }
        if n > 1 && r.yes(2) {
            column[n - 1] = column[r.below(n - 1)].clone();
            for v in &mut column[n - 1] {
                if r.yes(2) {
                    *v *= 1.0 + ldexp(1.0, -20 - r.below(25) as i32);
                }
            }
        }
        let (mut start, mut index, mut value) = (vec![0], vec![], vec![]);
        for entries in &column {
            for (i, &v) in entries.iter().enumerate() {
                if v != 0.0 {
                    index.push(i as i32);
                    value.push(v);
                }
            }
            start.push(index.len() as i32);
        }
        let mut status = vec![1u8; n + m];
        for k in 0..n {
            status[n + row[k]] = 0;
        }
        let side: Vec<f64> = (0..m).map(|_| r.num(2001) - 1000.0).collect();
        let zero = vec![0.0; n];
        let upper = vec![1.0; n];
        let mut kernel = HighsNodeLp::new();
        kernel.load(n, m, &start, &index, &value, &zero, &zero, &upper, &side, &side, 0.0);

        let lp = kernel.lp.clone();
        let mut matrix = HighsSparseMatrix::default();
        matrix.num_col_ = n as HighsInt;
        matrix.num_row_ = m as HighsInt;
        matrix.start_ = start.iter().map(|&k| k as HighsInt).collect();
        matrix.index_ = index.iter().map(|&i| i as HighsInt).collect();
        matrix.value_ = lp.cv[..value.len()].to_vec(); // as the kernel scales it
        let mut basic: Vec<HighsInt> =
            (0..n + m).filter(|&j| status[j] != 0).map(|j| j as HighsInt).collect();
        let mut reference = HFactor::default();
        reference.setup(
            &matrix,
            basic.len() as HighsInt,
            kDefaultPivotThreshold,
            kDefaultPivotTolerance,
            kHighsDebugLevelMin,
            None,
        );
        let singular = reference.build(&matrix, &mut basic, None) != 0;

        assert_eq!(kernel.cold(&status, &zero, &upper, kLimit), !singular);
        if singular {
            num_refused += 1;
            continue;
        }
        num_solved += 1;
        let mut residual: Vec<f64> =
            Row::first(m).map(|i| -side[i.at()] * lp.srow[i]).collect();
        let mut largest = residual.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
        for j in Var::first(n) {
            for e in start[j.at()] as usize..start[j.at() + 1] as usize {
                let term = lp.cv[e] * kernel.b.xb[kernel.pos[j]];
                residual[index[e] as usize] += term;
                largest = largest.max(term.abs());
            }
        }
        for &i in &row[..n] {
            assert!(residual[i].abs() <= 1e-12 * largest);
        }
    }
    assert!(num_solved > 1000);
    assert!(num_refused > 1000);
}

#[derive(PartialEq, Debug)]
struct State {
    basic: Vec<u8>,
    status: Vec<u8>,
    integers: Vec<i64>,
    values: Vec<u64>,
}

#[test]
fn node_lp_snapshots_same_state() {
    // The node LP kernel copies its state for a snapshot only once something is
    // about to change it, and leaves out what follows from the rest. A return to
    // the snapshot still has to bring back every bit
    let r = &mut Random::new(1);
    #[derive(Default)]
    struct Count {
        free: i32,
        wrong_status: i32,
    }
    let state_of = |kernel: &HighsNodeLp, count: &mut Count| {
        let mut integers =
            vec![kernel.ver as i64, kernel.f.nup as i64, kernel.f.na as i64, kernel.b.nil as i64];
        let mut values = vec![kernel.z];
        for j in Var::first(kernel.N) {
            integers.push(kernel.pos[j].at() as i64);
            integers.push(kernel.mv[j] as i64);
            values.extend([kernel.d[j], kernel.lo[j], kernel.up[j]]);
            if !is_basic(kernel, j) {
                values.push(kernel.x[j]);
            }
            let Some(j) = j.col(kernel.n) else { continue };
            integers.push((kernel.nbp[j] >= 0) as i64);
            values.extend([kernel.ul[j], kernel.uu[j]]);
        }
        let b = &kernel.b;
        for p in Pos::first(kernel.CAP + kernel.m) {
            let used = if p.is_home(kernel.CAP) {
                kernel.rowpos[p.home_row(kernel.CAP)] == p.place()
            } else {
                p.at() < kernel.f.na
            };
            if !used {
                continue;
            }
            integers.push(kernel.bv[p].at() as i64);
            values.extend([b.xb[p], b.lb[p], b.ub[p], b.ptb[p], b.inf[p], b.w[p]]);
        }
        let mut status = vec![0; kernel.N];
        kernel.status(&mut status);
        for j in Var::first(kernel.N) {
            let (lower, upper) = (kernel.lo[j], kernel.up[j]);
            let free = lower == -kHighsInf && upper == kHighsInf;
            // The slack of a row is minus its activity
            let at_upper = kernel.x[j] == if j.is_slack(kernel.n) { lower } else { upper };
            let expected = if is_basic(kernel, j) {
                1
            } else if lower == upper {
                0
            } else if free {
                3
            } else if at_upper {
                2
            } else {
                0
            };
            count.free += (expected == 3) as i32;
            count.wrong_status += (status[j.at()] != expected) as i32;
        }
        State { basic: basics(kernel), status, integers, values: bits(&values) }
    };
    fn draw_bounds(r: &mut Random, cost: f64) -> (f64, f64) {
        // The cost of a column never falls towards an infinite bound
        let zero = if r.yes(2) { 0.0 } else { -0.0 };
        let lower = if cost > 0.0 || r.yes(4) { zero - r.num(3) } else { -kHighsInf };
        let upper = if cost < 0.0 || r.yes(4) { 0.3 * r.num(9) } else { kHighsInf };
        if r.below(5) == 0 {
            let both = if r.yes(3) { zero } else { 1.0 };
            return (both, both);
        }
        (lower, upper)
    }
    let mut count = Count::default();
    let mut num_return = 0;
    let mut num_infeasible_return = 0;
    for _ in 0..300 {
        let n = 2 + r.below(20);
        let m = 1 + r.below(15);
        let (mut start, mut index, mut value) = (vec![0i32], vec![], vec![]);
        let (mut cost, mut lower, mut upper) = (vec![], vec![], vec![]);
        for _ in 0..n {
            for i in 0..m {
                if r.below(3) == 0 {
                    index.push(i as i32);
                    value.push((1.0 + r.num(9)) * if r.yes(2) { 0.5 } else { -1.0 });
                }
            }
            start.push(index.len() as i32);
            cost.push(r.num(11) - 5.0);
            let (l, u) = draw_bounds(r, *cost.last().unwrap());
            lower.push(l);
            upper.push(u);
        }
        let (mut row_lower, mut row_upper) = (vec![], vec![]);
        for _ in 0..m {
            row_lower.push(if r.yes(2) { -1.0 - r.num(9) } else { -kHighsInf });
            row_upper.push(if r.yes(4) { 1.0 + r.num(9) } else { kHighsInf });
        }
        let mut kernel = HighsNodeLp::new();
        kernel.maxup = 8;
        kernel.maxSnaps = 5;
        let mut kept: Vec<State> = vec![]; // as they were when the snapshots were made
        let snapshot = |kernel: &mut HighsNodeLp, kept: &mut Vec<State>, count: &mut Count| {
            kernel.snapshot(&basics(kernel));
            if kept.len() == kernel.maxSnaps {
                kept.remove(0);
            }
            kept.push(state_of(kernel, count));
            assert_eq!(kernel.snaps.len(), kept.len());
        };
        for step in 0..60 {
            if step == 0 || r.below(20) == 0 {
                if step == 0 || r.below(4) == 0 {
                    kernel.load(
                        n, m, &start, &index, &value, &cost, &lower, &upper, &row_lower, &row_upper, 0.0,
                    );
                    kept.clear();
                }
                // from the basis of the slacks, or from that of a snapshot
                let mut status = vec![1; n + m];
                status[..n].fill(0);
                if !kept.is_empty() {
                    status.clone_from(&kept[r.below(kept.len())].status);
                }
                if !kernel.cold(&status, &lower, &upper, kLimit) {
                    break;
                }
                snapshot(&mut kernel, &mut kept, &mut count);
            } else if r.below(3) == 0 {
                let k = kernel.find(&kept[r.below(kept.len())].basic).unwrap();
                assert!(kernel.restore(k, false));
                kept.truncate(k + 1);
                assert!(state_of(&kernel, &mut count) == kept[k]);
                num_return += 1;
                num_infeasible_return += (kernel.b.nil > 0) as i32;
                continue;
            } else if r.below(12) == 0 {
                if !kernel.refactor_now() {
                    break;
                }
                continue;
            } else {
                for _ in 0..r.below(4) {
                    let j = r.below(n);
                    (lower[j], upper[j]) = draw_bounds(r, cost[j]);
                }
                kernel.set_bounds(&lower, &upper);
            }
            let status = kernel.solve(if r.yes(6) { 100 } else { r.below(4) as i32 });
            if status == kOpt && r.yes(4) {
                snapshot(&mut kernel, &mut kept, &mut count);
            }
            if status == kFail {
                break;
            }
        }
    }
    assert!(num_return > 1000);
    assert!(num_infeasible_return > 10);
    assert!(count.free > 10);
    assert_eq!(count.wrong_status, 0);
}

/// For tests of the node LP kernel: min cost'x with rows that ask for more than
/// x = 0 gives. The slack basis is dual feasible and not optimal
struct CoveringLp {
    num_row: usize,
    num_col: usize,
    start: Vec<i32>,
    index: Vec<i32>,
    value: Vec<f64>,
    cost: Vec<f64>,
    least: Vec<f64>,
    lower: Vec<f64>,
    slack_basis: Vec<u8>,
}

impl CoveringLp {
    fn new(r: &mut Random) -> Self {
        let num_row = 80 + r.below(80);
        let num_col = 2 * num_row;
        let (mut start, mut index, mut value, mut cost) = (vec![0], vec![], vec![], vec![]);
        for _ in 0..num_col {
            let first = r.below(num_row);
            for k in 0..6 {
                index.push(((first + 3 * k) % num_row) as i32);
                value.push(1.0 + r.num(9));
            }
            start.push(index.len() as i32);
            cost.push(1.0 + r.num(20));
        }
        let least = (0..num_row).map(|_| 1.0 + r.num(12)).collect();
        let mut slack_basis = vec![0; num_col + num_row];
        slack_basis[num_col..].fill(1);
        let lower = vec![0.0; num_col];
        CoveringLp { num_row, num_col, start, index, value, cost, least, lower, slack_basis }
    }
    fn load(&self, kernel: &mut HighsNodeLp, costs: &[f64], upper: &[f64], basis: &[u8]) -> bool {
        let most = vec![kHighsInf; self.num_row];
        kernel.load(
            self.num_col, self.num_row, &self.start, &self.index, &self.value, costs, &self.lower,
            upper, &self.least, &most, 0.0,
        );
        kernel.cold(basis, &self.lower, upper, kLimit)
    }
    fn other_costs(&self, r: &mut Random) -> Vec<f64> {
        (0..self.num_col).map(|_| 1.0 + r.num(20)).collect()
    }
}

#[test]
fn node_lp_kernel_shifted_costs() {
    // The node LP kernel shifts and perturbs costs, those of slacks too. After an
    // INVERT it used to work out the duals as if a basic slack had no cost. So it
    // went on with another LP, and some solves did not end
    let r = &mut Random::new(1);
    let mut num_basic_slack = 0;
    for _ in 0..50 {
        let lp = CoveringLp::new(r);
        let upper = vec![1.0; lp.num_col];
        let mut kernel = HighsNodeLp::new();
        assert!(lp.load(&mut kernel, &lp.cost, &upper, &lp.slack_basis));
        // Slacks that have left the basis are perturbed, and some come back. An
        // optimal basis has its true costs again and shows nothing
        if kernel.solve(lp.num_row as i32 / 4) != kIter {
            continue;
        }
        kernel.perturb();
        if kernel.solve(lp.num_row as i32 / 4) != kIter {
            continue;
        }
        for j in Var::range(lp.num_col..lp.num_col + lp.num_row) {
            num_basic_slack += (is_basic(&kernel, j) && kernel.c[j] != 0.0) as i32;
        }
        let updated = kernel.d.clone();
        assert!(kernel.refactor_now());
        for (d, updated) in kernel.d.raw().iter().zip(updated.raw()) {
            assert!((d - updated).abs() < 1e-11);
        }
    }
    assert!(num_basic_slack > 100, "{num_basic_slack}");
}

#[test]
fn node_lp_kernel_ray_without_limit() {
    // min -1e-8 x + y, x + y >= 0, 0 <= y <= 1. The dual value of x is within the
    // tolerance. A second try lets x grow, and the only row it changes has no
    // upper bound. The node LP kernel once moved x to infinity then, and gave a
    // free x a side that its next ratio test can't look up
    for lower in [-kHighsInf, 0.0] {
        let col_lower = [lower, 0.0];
        let col_upper = [kHighsInf, 1.0];
        let mut kernel = HighsNodeLp::new();
        kernel.load(
            2, 1, &[0, 1, 2], &[0, 0], &[1.0, 1.0], &[-1e-8, 1.0], &col_lower, &col_upper, &[0.0],
            &[kHighsInf], 0.0,
        );
        assert!(kernel.cold(&[0, 0, 1], &col_lower, &col_upper, kLimit));
        assert_eq!(kernel.solve(kLimit), kOpt);
        let x = Var::new(0);
        let side = kernel.mv[x];
        assert_eq!(kernel.sharpen(1e-9, 1e-7, 1e-12, 100), kIter);
        assert_eq!(kernel.mv[x], side);
        assert!(kernel.x[x].abs() < kHighsInf);
    }
}

#[test]
fn node_lp_kernel_infinite_infeasibility() {
    // x_0 = 1, x_i = 1e10 x_{i-1} in 32 rows and 1e-9 x_{i-1} in 20 more. The
    // last x is 1e140, but the chain passes infinity in doubles. That x is at
    // most 100, and its row also has a free f and 0 <= g <= 50. In the ratio test
    // the slope is NaN after f. The node LP kernel once went on to g then, and
    // gave f a side that its next ratio test can't look up
    let (num_up, num_row) = (33, 53);
    let (f, g) = (num_row, num_row + 1);
    for alpha in [-1.0, 1.0] {
        let (mut start, mut index, mut value) = (vec![0], vec![], vec![]);
        for i in 0..num_row {
            index.push(i as i32);
            value.push(1.0);
            if i + 1 < num_row {
                index.push(i as i32 + 1);
                value.push(if i + 1 < num_up { -1e10 } else { -1e-9 });
            }
            start.push(index.len() as i32);
        }
        for v in [alpha, 1.0] {
            index.push(num_row as i32 - 1);
            value.push(v);
            start.push(index.len() as i32);
        }
        let mut cost = vec![0.0; g + 1];
        let mut col_lower = vec![-kHighsInf; g + 1];
        let mut col_upper = vec![kHighsInf; g + 1];
        let mut rhs = vec![0.0; num_row];
        cost[g] = 1e15;
        col_upper[num_row - 1] = 100.0;
        col_lower[g] = 0.0;
        col_upper[g] = 50.0;
        rhs[0] = 1.0;
        let mut kernel = HighsNodeLp::new();
        kernel.load(
            g + 1, num_row, &start, &index, &value, &cost, &col_lower, &col_upper, &rhs, &rhs, 0.0,
        );
        let mut status = vec![0; g + 1 + num_row];
        status[..num_row].fill(1);
        assert!(kernel.cold(&status, &col_lower, &col_upper, kLimit));
        assert!(!(kernel.b.xb[kernel.pos[Var::new(num_row - 1)]] < kHighsInf));
        // The LP has a solution, and the kernel can't find it
        assert_eq!(kernel.solve(kLimit), kFail);
        assert!(kernel.mv[Var::new(f)] != -2);
        assert!(kernel.x[Var::new(g)].abs() <= 50.0);
    }
}

#[test]
fn node_lp_kernel_wrong_signs() {
    // The root LP of a sub-MIP or a restart starts from a basis that has gone
    // through presolve and can have large dual values of the wrong sign. The node
    // LP kernel has to find a basis without them first. It used to shift the
    // costs instead, and could then take many times the iterations of HiGHS
    let r = &mut Random::new(1);
    let mut num_wrong = 0;
    for _ in 0..50 {
        let lp = CoveringLp::new(r);
        let upper = vec![kHighsInf; lp.num_col];
        let mut kernel = HighsNodeLp::new();
        let objective = |kernel: &HighsNodeLp| -> f64 {
            lp.cost.iter().zip(kernel.ox.raw()).fold(0.0, |sum, (c, x)| sum + c * x)
        };
        assert!(lp.load(&mut kernel, &lp.cost, &upper, &lp.slack_basis));
        assert_eq!(kernel.solve(kLimit), kOpt);
        let optimum = objective(&kernel);

        // The optimal basis for other costs
        let other = lp.other_costs(r);
        assert!(lp.load(&mut kernel, &other, &upper, &lp.slack_basis));
        assert_eq!(kernel.solve(kLimit), kOpt);
        let mut basis = vec![0; lp.num_col + lp.num_row];
        kernel.status(&mut basis);

        let before = kernel.its;
        assert!(lp.load(&mut kernel, &lp.cost, &upper, &basis));
        num_wrong += (kernel.its > before) as i32;
        assert!(!kernel.off_cost());
        assert_eq!(kernel.solve(kLimit), kOpt);
        assert!((objective(&kernel) - optimum).abs() < 1e-9 * optimum);
    }
    assert!(num_wrong > 40);
}

#[test]
fn node_lp_kernel_infinite_values() {
    // A chain of free columns: the first one is start, and each of the others is
    // 1e10 times the one before, so the last one can be beyond the largest
    // double. If only that one has a cost, then the dual values grow like that
    // from the other end. The kernel used to call this optimal. The box search
    // took such points, or tightened bounds with a gap that is not a number, and
    // could go on without end
    fn chain(length: usize, start: f64, cost: f64) -> HighsLp {
        let mut lp = HighsLp::default();
        lp.num_col_ = length as HighsInt;
        lp.num_row_ = length as HighsInt;
        lp.col_cost_ = vec![0.0; length];
        lp.col_cost_[length - 1] = cost;
        lp.col_lower_ = vec![-kHighsInf; length];
        lp.col_upper_ = vec![kHighsInf; length];
        lp.row_lower_ = vec![0.0; length];
        lp.row_lower_[0] = start;
        lp.row_upper_ = lp.row_lower_.clone();
        let a = &mut lp.a_matrix_;
        for i in 0..length as HighsInt {
            a.index_.push(i);
            a.value_.push(1.0);
            if i + 1 < length as HighsInt {
                a.index_.push(i + 1);
                a.value_.push(-1e10);
            }
            a.start_.push(a.index_.len() as HighsInt);
        }
        lp
    }
    fn solve(lp: HighsLp, second_try: bool) -> i32 {
        let (num_col, num_row) = (lp.num_col_ as usize, lp.num_row_ as usize);
        let a = &lp.a_matrix_;
        let mut kernel = HighsNodeLp::new();
        kernel.load(
            num_col, num_row, &a.start_, &a.index_, &a.value_, &lp.col_cost_, &lp.col_lower_,
            &lp.col_upper_, &lp.row_lower_, &lp.row_upper_, 0.0,
        );
        let mut basis = vec![0; num_col + num_row];
        basis[..num_col].fill(1);
        assert!(kernel.cold(&basis, &lp.col_lower_, &lp.col_upper_, kLimit));
        let status = kernel.solve(kLimit);
        if second_try { kernel.sharpen(1e-9, 1e-9, 1e30, 1000) } else { status }
    }
    for second_try in [false, true] {
        let none = if second_try { kIter } else { kFail };
        assert_eq!(solve(chain(31, 1.0, 0.0), second_try), kOpt);
        assert_eq!(solve(chain(33, 1.0, 0.0), second_try), none);
        assert_eq!(solve(chain(31, 0.0, 1.0), second_try), kOpt);
        assert_eq!(solve(chain(33, 0.0, 1.0), second_try), none);
    }

    // A box with such a chain and a binary column that costs 1
    let mut search = HighsBoxSearch::new(1e-6, None);
    let mut lp = chain(33, 1.0, 0.0);
    lp.num_col_ += 1;
    let num_col = lp.num_col_ as usize;
    lp.col_cost_.push(1.0);
    lp.col_lower_.push(0.0);
    lp.col_upper_.push(1.0);
    lp.integrality_ = vec![HighsVarType::kContinuous; num_col];
    lp.integrality_[num_col - 1] = HighsVarType::kInteger;
    lp.a_matrix_.start_.push(*lp.a_matrix_.start_.last().unwrap());
    lp.set_matrix_dimensions();
    let mut basis = HighsBasis::default();
    basis.valid = true;
    basis.col_status = vec![HighsBasisStatus::kBasic; num_col];
    basis.col_status[num_col - 1] = HighsBasisStatus::kLower;
    basis.row_status = vec![HighsBasisStatus::kLower; lp.num_row_ as usize];
    search.model().lp = lp;
    search.model().basis = basis;
    let cols: Vec<HighsInt> = (0..num_col as HighsInt).collect();
    search.start(&cols, &unit_costs(num_col), 0.5);
    let mut num_found = 0;
    let status = search.advance(
        || false,
        |_, objective| {
            num_found += 1;
            objective - 0.5
        },
    );
    assert_eq!(status, Status::kFailed);
    assert_eq!(num_found, 0);
}

#[test]
fn node_lp_kernel_start_time_limit() {
    // A start computes a weight for each row, which can take the node LP kernel
    // seconds in a large LP. It used to go on to the last one after the time was
    // up. If the basis has dual values of the wrong sign, a phase 1 follows
    let r = &mut Random::new(1);
    let mut num_among = 0;
    let mut num_wrong = 0;
    for _ in 0..20 {
        let lp = CoveringLp::new(r);
        let upper = vec![kHighsInf; lp.num_col];
        let mut kernel = HighsNodeLp::new();
        assert!(lp.load(&mut kernel, &lp.cost, &upper, &lp.slack_basis));
        assert_eq!(kernel.solve(kLimit), kOpt);
        let mut basis = vec![0; lp.num_col + lp.num_row];
        kernel.status(&mut basis);
        let other = lp.other_costs(r);

        for cost in [&lp.cost, &other] {
            let mut start = HighsNodeLp::new();
            assert!(lp.load(&mut start, cost, &upper, &basis));
            num_wrong += (start.its > 0) as i32;
            // The time is up before the start, before the first weights, or before
            // some of the others
            for num_left in 0..3 {
                let mut late = HighsNodeLp::new();
                let asked = Arc::new(AtomicI32::new(0));
                let count = asked.clone();
                late.outOfTime = Some(Arc::new(move || count.fetch_add(1, Ordering::Relaxed) >= num_left));
                let started = lp.load(&mut late, cost, &upper, &basis);
                let num_asked = asked.load(Ordering::Relaxed);
                assert_eq!(started, num_asked <= num_left);
                if num_left < 2 {
                    assert!(!started);
                }
                if started {
                    continue;
                }
                assert_eq!(num_asked, num_left + 1);
                num_among += (num_left == 2 && late.its == 0) as i32;
                // Nothing of it stays
                late.outOfTime = None;
                assert!(lp.load(&mut late, cost, &upper, &basis));
                assert_eq!(late.solve(kLimit), kOpt);
            }
        }
    }
    assert!(num_among > 10);
    assert!(num_wrong > 10);
}

#[test]
fn node_lp_fixed_start_same_bits() {
    // A trial of strong branching starts from a snapshot alone. So it ends with
    // the same bits, and is counted as the same work, whatever the kernel has
    // solved since the snapshot and whichever kernel solves it
    let r = &mut Random::new(1);
    #[derive(Clone)]
    struct Trial {
        lower: Vec<f64>,
        upper: Vec<f64>,
    }
    #[derive(PartialEq)]
    struct Outcome {
        status: i32,
        iterations: i64,
        work: i64,
        values: Vec<u64>,
        basis: Vec<u8>,
    }
    fn solve(kernel: &mut HighsNodeLp, snapshot: usize, trial: &Trial) -> Outcome {
        let iterations = kernel.its;
        let work = HighsWorkClock::read();
        assert!(kernel.restore(snapshot, true));
        kernel.set_bounds(&trial.lower, &trial.upper);
        let status = kernel.solve(60);
        let work = HighsWorkClock::read() - work;
        let mut values;
        if status == kInfeas {
            // The point and the duals are still those of an LP before this one
            values = bits(kernel.ray.raw());
            values.push(kernel.rayUnit.to_bits());
        } else {
            values = bits(kernel.ox.raw());
            values.extend(bits(kernel.od.raw()));
        }
        // An LP that stalls has its costs perturbed at random. None of these does
        values.push(kernel.rnd().to_bits());
        let mut basis = vec![0; kernel.N];
        kernel.status(&mut basis);
        Outcome { status, iterations: kernel.its - iterations, work, values, basis }
    }
    let mut num_status = [0; 6];
    let mut num_factor = 0;
    // keeps what it has from one LP to the next
    let other = Arc::new(Mutex::new(HighsNodeLp::new()));
    for _ in 0..20 {
        let lp = CoveringLp::new(r);
        let upper = vec![1.0; lp.num_col];
        let mut kernel = HighsNodeLp::new();
        kernel.maxup = 16;
        assert!(lp.load(&mut kernel, &lp.cost, &upper, &lp.slack_basis));
        assert_eq!(kernel.solve(kLimit), kOpt);
        for _ in 0..3 {
            // The kernel has just solved the LP of a node, whose trials start here
            kernel.snapshot(&basics(&kernel));
            let snapshot = kernel.snaps.len() - 1;
            let value = kernel.ox.raw().to_vec();
            let start = Trial { lower: kernel.ul.raw().to_vec(), upper: kernel.uu.raw().to_vec() };
            kernel.cutoff = kernel.z + 1.0 + r.num(20);
            let mut trials = vec![];
            for j in 0..lp.num_col {
                if value[j] < 1e-6 || value[j] > 1.0 - 1e-6 {
                    continue;
                }
                let mut trial = start.clone();
                if r.yes(2) {
                    trial.lower[j] = 1.0;
                } else {
                    trial.upper[j] = 0.0;
                }
                // Propagation fixes others, and sometimes too many
                for _ in 0..if r.yes(4) { r.below(5) } else { 40 } {
                    trial.upper[r.below(lp.num_col)] = 0.0;
                }
                for (l, u) in trial.lower.iter().zip(&mut trial.upper) {
                    *u = l.max(*u);
                }
                trials.push(trial);
            }
            assert!(!trials.is_empty());
            let mut results = vec![];
            for trial in &trials {
                let ver = kernel.ver;
                let result = solve(&mut kernel, snapshot, trial);
                num_factor += (kernel.ver != ver) as i32;
                num_status[result.status as usize] += 1;
                results.push(result);
            }
            assert!(kernel.restore(snapshot, true));
            let mut shared = Start::default();
            kernel.freeze(&mut shared);
            if other.lock().unwrap().loaded() != kernel.loaded() {
                // Another thread can copy the LP while the kernel gives one a second
                // try, which has a smaller dual tolerance
                let (to, from) = (other.clone(), kernel.lp.clone());
                kernel.outOfTime = Some(Arc::new(move || {
                    to.lock().unwrap().copy_lp(&from);
                    false
                }));
                kernel.sharpen_dual(1e-11, 60);
                kernel.outOfTime = None;
            }
            let mut other = other.lock().unwrap();
            assert_eq!(other.loaded(), kernel.loaded());
            assert_eq!(other.dtol, kernel.dtol);
            other.adopt(&shared);
            other.cutoff = kernel.cutoff;
            for _ in 0..2 * trials.len() {
                let t = r.below(trials.len());
                assert!(solve(&mut kernel, snapshot, &trials[t]) == results[t]);
                assert!(solve(&mut other, 0, &trials[t]) == results[t]);
            }
            // On to a child
            kernel.cutoff = kHighsInf;
            let mut status = kInfeas;
            for _ in 0..20 {
                let child = &trials[r.below(trials.len())];
                assert!(kernel.restore(snapshot, false));
                kernel.set_bounds(&child.lower, &child.upper);
                status = kernel.solve(kLimit);
                if status == kOpt {
                    break;
                }
            }
            if status != kOpt {
                break;
            }
        }
    }
    assert!(num_status[kOpt as usize] > 100);
    assert!(num_status[kInfeas as usize] > 10);
    assert!(num_status[kCut as usize] > 10);
    assert!(num_factor > 100);
}

#[test]
fn node_lp_updates_same_bits() {
    // The node LP kernel applies its updates column by column. The search path
    // stays the same only if each row gets the bits of its own sum, taken from
    // the first update to the last, and from zero again after a pivot in the row
    let r = &mut Random::new(1);
    let max_update = 48;
    for trial in 0..500 {
        let few_values = trial % 4 == 0;
        let value = |r: &mut Random| {
            let sign = if r.yes(2) { 1.0 } else { -1.0 };
            // Few values, so that terms cancel, or sizes far apart, so that another
            // order of additions shows
            if few_values {
                return sign * (1.0 + r.num(3));
            }
            sign * ldexp((r.next() >> 11) as f64 + 1.0, r.below(40) as i32 - 72)
        };
        let num_row = 1 + if trial < 20 { trial } else { r.below(150) };
        let mut kernel = HighsNodeLp::new();
        kernel.maxup = max_update;
        load_rows(&mut kernel, num_row + max_update);
        kernel.f.k0 = num_row;
        kernel.f.na = num_row;
        // rows from here on have no entry, as many do in practice
        let num_used = 1 + r.below(num_row);
        let mut entry: Vec<Vec<f64>> = vec![]; // by update, then row
        for step in 0..6 {
            // Forget some updates, as a return to a snapshot does, and add others
            let mut num_update = entry.len();
            if step % 2 == 1 {
                num_update = r.below(num_update + 1);
                kernel.clear_e(num_update);
                let f = &mut kernel.f;
                f.na -= f.etype[num_update..].iter().filter(|&&joins| joins != 0).count();
                entry.truncate(num_update);
                f.er.truncate(num_update);
                f.einv.truncate(num_update);
                f.etype.truncate(num_update);
                f.es.truncate(num_update + 1);
                f.ei.truncate(f.es[num_update] as usize);
                f.ev.truncate(f.es[num_update] as usize);
                f.ers.truncate(num_update + 1);
                f.eri.truncate(f.ers[num_update] as usize);
                f.erv.truncate(f.ers[num_update] as usize);
            } else if num_update == 0 {
                kernel.f.ers = vec![0];
            }
            let f = &mut kernel.f;
            for _ in 0..r.below(max_update + 1 - num_update) {
                let joins = r.below(3) == 0;
                let mut pivot = r.below(num_row);
                if joins {
                    for _ in 0..r.below(5) {
                        f.eri.push(Pos::new(r.below(f.na)));
                        f.erv.push(value(r));
                    }
                    pivot = f.na;
                    f.na += 1;
                }
                f.er.push(Pos::new(pivot));
                f.einv.push(value(r));
                f.etype.push(joins as u8);
                f.ers.push(f.eri.len() as i32);
                let mut column = vec![0.0; num_row + max_update];
                let one_in = 1 + r.below(12);
                let backwards = r.below(4) == 0;
                for k in 0..f.na {
                    let i = if backwards { f.na - 1 - k } else { k };
                    if i == pivot || (i >= num_used && i < num_row) || r.yes(one_in) {
                        continue;
                    }
                    column[i] = value(r);
                    f.ei.push(Pos::new(i));
                    f.ev.push(column[i]);
                }
                entry.push(column);
                f.es.push(f.ei.len() as i32);
            }
            if r.below(4) == 0 {
                // A solve that overflows leaves nothing behind for the next one
                let mut broken = vec![kHighsInf; f.na + 8];
                kernel.s.apply_updates(f, CutMut::of(&mut broken));
            }
            for _ in 0..2 {
                let one_in = 1 + r.below(6);
                let mut result: Vec<f64> = (0..f.na + 8)
                    .map(|_| {
                        if r.below(one_in) == 0 {
                            value(r)
                        } else if r.yes(2) {
                            0.0
                        } else {
                            -0.0
                        }
                    })
                    .collect();
                let mut expected = result.clone();
                let mut x: Vec<f64> = vec![];
                let mut first = vec![0; f.na];
                let current = |i: usize, expected: &[f64], x: &[f64], first: &[usize]| {
                    let mut sum = 0.0;
                    for e in first[i]..x.len() {
                        sum += entry[e][i] * x[e];
                    }
                    expected[i] - sum
                };
                for e in 0..entry.len() {
                    let pivot = f.er[e].at();
                    let mut v =
                        if f.etype[e] != 0 { expected[pivot] } else { current(pivot, &expected, &x, &first) };
                    for k in f.ers[e] as usize..f.ers[e + 1] as usize {
                        v -= f.erv[k] * current(f.eri[k].at(), &expected, &x, &first);
                    }
                    x.push(v * f.einv[e]);
                    expected[pivot] = x[e];
                    first[pivot] = e + 1;
                }
                for i in 0..f.na {
                    expected[i] = current(i, &expected, &x, &first);
                }
                kernel.s.apply_updates(f, CutMut::of(&mut result));
                // The values after the last row have to be untouched too
                assert_eq!(bits(&result), bits(&expected));
            }
        }
    }
}

#[test]
fn node_lp_inverse_rows_same_bits() {
    // The node LP kernel solves for many rows of the basis inverse at a time, and
    // keeps some for the next list. The search path stays the same only if each
    // row has the bits and the order that inverse_row gives, and if densB, which
    // chooses between two paths through the factor, ends at the same value. The
    // clock that ends parallel rounds has to count the same work, too
    let r = &mut Random::new(1);
    let mut num_path = [0, 0];
    for trial in 0..60 {
        // Few values in columns that overlap, so that sums cancel to zero or to
        // almost zero
        let values = [0.1, 0.2, 0.3, 0.7, 1.0, 1.0, 1.0, 3.0];
        let num_row = 1 + r.below(if trial < 10 { 10 } else { 150 });
        let num_col = 2 * num_row;
        let num_var = num_col + num_row;
        let (mut start, mut index, mut value) = (vec![0i32], vec![], vec![]);
        for col in 0..num_col {
            let mut row = col / 2;
            for _ in 0..r.below(4) + 1 {
                if row >= num_row {
                    break;
                }
                index.push(row as i32);
                value.push(values[r.below(8)] * if r.yes(2) { 1.0 } else { -1.0 });
                let far = if r.yes(4) { 3 } else { num_row };
                row += 1 + r.below(far);
            }
            start.push(index.len() as i32);
        }
        let lower = vec![0.0; num_col];
        let upper = vec![1.0; num_col];
        let (row_lower, row_upper) = (vec![-1.0; num_row], vec![1.0; num_row]);
        let mut kernel = HighsNodeLp::new();
        kernel.maxup = 48;
        kernel.load(
            num_col, num_row, &start, &index, &value, &lower, &lower, &upper, &row_lower, &row_upper, 0.0,
        );
        let mut basic = vec![0; num_var];
        basic[num_col..].fill(1);
        assert!(kernel.cold(&basic, &lower, &upper, kLimit));

        // A nonbasic variable enters at a pivot that is not small
        let pivot = |kernel: &mut HighsNodeLp, r: &mut Random| {
            let var = Var::new(r.below(num_var));
            if is_basic(kernel, var) {
                return;
            }
            let HighsNodeLp { lp, rowpos, f, s, aq, densA, .. } = kernel;
            aq.nz = 0;
            HighsNodeLp::add_to(lp, rowpos, aq, var, 1.0);
            s.ftran(f, aq, densA);
            let num = s.slack_rows(f, aq, false);
            s.pack_slacks(aq, num);
            let choice: Vec<usize> = (0..aq.nz).filter(|&k| aq.at(k).abs() > 0.1).collect();
            if choice.is_empty() {
                return aq.clear();
            }
            let k = choice[r.below(choice.len())];
            let (at, alpha) = (aq.ix[k], aq.at(k));
            kernel.keep(); // solve() does that before it changes a basis
            kernel.basis_change(at, var, 0.0, 0.0, alpha, 1.0, true);
        };

        let mut rows = InverseRows::default();
        let mut regular = true;
        for _ in 0..60 {
            // Another basis: by pivots, by a new factor, or an earlier one again
            let kind = r.below(8);
            if kind == 0 {
                regular = kernel.refactor_now();
            } else if kind == 1 {
                kernel.snapshot(&basics(&kernel));
            } else if kind == 2 && !kernel.snaps.is_empty() {
                let k = r.below(kernel.snaps.len());
                let k = kernel.find(&kernel.snaps[k].stat).unwrap();
                regular = kernel.restore(k, false);
            } else {
                for _ in 0..r.below(if kind == 3 { num_row } else { 8 }) + 1 {
                    if kernel.f.er.len() == kernel.maxup {
                        regular = kernel.refactor_now();
                    }
                    if !regular {
                        break;
                    }
                    pivot(&mut kernel, r);
                }
            }
            if !regular {
                break;
            }
            if kernel.f.k0 == 0 || r.below(4) == 0 {
                continue;
            }

            let mut list: Vec<Var> =
                Var::first(num_var).filter(|&var| is_basic(&kernel, var) && r.yes(4)).collect();
            shuffle(&mut list, r);
            // Costs that send some rows of the list down each path
            let k0 = kernel.f.k0 as f64;
            kernel.s.pivotCost = (kernel.s.streamCost * (kernel.f.SL.len() + kernel.f.SU.len()) as f64 + k0)
                / (k0 * kernel.densB.max(1e-3) * (0.6 + 0.1 * r.num(9)));

            let dens = kernel.densB;
            let clock = HighsWorkClock::read();
            let mut expected: Vec<Vec<(Row, u64)>> = vec![];
            for &var in &list {
                num_path[kernel.s.use_stream(&kernel.f, kernel.densB) as usize] += 1;
                let mut entries = vec![];
                kernel.inverse_row(var, |row, v| entries.push((row, v.to_bits())));
                expected.push(entries);
            }
            let expected_dens = kernel.densB;
            let expected_work = HighsWorkClock::read() - clock;

            kernel.densB = dens;
            rows.start(list.iter().copied());
            for expected in &expected {
                let mut entries = vec![];
                rows.next(&mut kernel).read(|row, v| {
                    entries.push((row, v.to_bits()));
                    true
                });
                assert!(entries == *expected);
            }
            assert_eq!(kernel.densB, expected_dens);
            assert_eq!(HighsWorkClock::read() - clock, 2 * expected_work);
        }
    }
    assert!(num_path[0].min(num_path[1]) > 10000, "{num_path:?}");
}

#[test]
fn node_lp_sparse_right_hand_side_same_bits() {
    // A dense solve of the node LP kernel goes through L by nonzeros if its
    // right-hand side is sparse. The search path stays the same only if that
    // gives the bits of plain loops over all of L and U
    let r = &mut Random::new(1);
    let mut num_sparse = 0;
    for trial in 0..500 {
        let few_values = trial % 4 == 0;
        let value = |r: &mut Random| {
            // Few values, so that terms cancel, or sizes from 1e-9 to 1, so that
            // products are tiny and still count
            let sign = if r.yes(2) { 1.0 } else { -1.0 };
            if few_values {
                return sign * (1.0 + r.num(2));
            }
            sign * ldexp((r.next() >> 11) as f64 + 1.0, -53 - r.below(30) as i32)
        };
        let num_row = if trial < 100 { 1 + trial } else { 64 * (1 + r.below(4)) - r.below(3) };
        let num_joined = r.below(3);
        let num_slack = 5;
        let mut kernel = HighsNodeLp::new();
        load_rows(&mut kernel, num_row + num_joined + num_slack);
        let HighsNodeLp { f, s, aq: v, CAP, .. } = &mut kernel;
        f.k0 = num_row;
        f.na = num_row + num_joined;
        let one_in = 1 + r.below(num_row);
        f.ls = Table::of(vec![0]);
        f.us = Table::of(vec![0]);
        for t in 0..num_row {
            for i in t + 1..num_row {
                if r.below(one_in) > 1 {
                    continue;
                }
                let x = value(r);
                f.li.push(Pos::new(i));
                f.lv.push(x);
                f.SL.push(Ent { i: Pos::new(i), t: Pos::new(t), v: x });
                setb(&mut f.Lm, t);
            }
            for i in 0..t {
                if r.below(one_in) <= 1 {
                    f.SU.push(Ent { i: Pos::new(i), t: Pos::new(t), v: value(r) });
                }
            }
            f.ls.vec().push(f.SL.len() as i32);
            f.us.vec().push(f.SU.len() as i32);
            let x = value(r);
            f.uinv.vec().push(ldexp(x, r.below(30) as i32));
        }
        for _ in 0..8 {
            let num_entry = if r.yes(3) { r.below(4) } else { r.below(num_row + 1) };
            for _ in 0..num_entry {
                let p = if r.yes(8) {
                    r.below(num_row)
                } else if r.yes(2) {
                    *CAP + r.below(num_slack)
                } else {
                    r.below(f.na)
                };
                let p = Pos::new(p);
                if v.a[p] == 0.0 {
                    v.ix[v.nz] = p;
                    v.nz += 1;
                }
                v.a[p] = value(r);
            }
            num_sparse += (16 * v.nz < f.SL.len()) as i32;
            let mut expected = v.a.clone();
            for e in &f.SL {
                expected[e.i] -= e.v * expected[e.t];
            }
            for e in f.SU.iter().rev() {
                expected[e.i] -= e.v * expected[e.t];
            }
            for (x, inverse) in expected.raw_mut().iter_mut().zip(f.uinv.raw()) {
                *x *= inverse;
            }
            let mut index = vec![];
            for p in Pos::first(f.na) {
                if expected[p].abs() > TINY {
                    index.push(p);
                } else {
                    expected[p] = 0.0;
                }
            }
            let mut density = 1e9; // the solve is dense
            s.ftran(f, v, &mut density);
            assert_eq!(bits(v.a.raw()), bits(expected.raw()));
            assert_eq!(v.ix[..v.nz], index[..]);
            // Nothing is left behind for the next solve
            assert!(s.B.iter().all(|&word| word == 0));
            v.a.raw_mut().fill(0.0);
            v.nz = 0;
            v.nk = 0;
        }
    }
    assert!(num_sparse > 1000);
}

#[test]
fn node_lp_step_same_bits() {
    // After a step the node LP kernel updates several positions at a time. The
    // search path stays the same only if that gives the bits of a plain loop, and
    // lists the infeasible positions in its order, since that decides ties.
    //
    // The C++ holds its two vector paths against each other where the column is
    // zero and tau isn't finite. Here is one path, which the test leaves out there
    let r = &mut Random::new(1);
    let value = |r: &mut Random| {
        // Few values, so that sides and tolerances are met exactly, or any
        if r.yes(2) {
            return 0.5 * (r.num(9) - 4.0);
        }
        ldexp((r.next() >> 11) as f64 + 1.0, r.below(8) as i32 - 56) * if r.yes(2) { 1.0 } else { -1.0 }
    };
    // NaNs count as equal, as the compiler may swap the terms of a sum
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan())
    };
    let mut num_listed = 0;
    let mut num_tail = 0;
    for trial in 0..6000 {
        let num_row = 1 + r.below(if trial % 2 == 1 { 12 } else { 90 });
        // 0: every position. 1: positions in a list, with the values there.
        // 2: the same with the values of the column and of tau packed.
        // 3: the values of tau at the positions, without the tiny ones
        let kind = r.below(4);
        let finite = r.below(5) > 0;
        let mut kernel = HighsNodeLp::new();
        load_rows(&mut kernel, num_row);
        let b = &mut kernel.b;
        let size = b.xb.len();
        let mut order: Vec<Pos> = Pos::first(size).collect();
        shuffle(&mut order, r);
        for &p in &order {
            b.xb[p] = if r.yes(6) { value(r) } else { -0.0 };
            b.lb[p] = if r.yes(4) { value(r) } else { -kHighsInf };
            b.ub[p] = if r.yes(4) { value(r).max(b.lb[p]) } else { kHighsInf };
            b.ptb[p] = if r.yes(2) { 1e-6 } else { 0.5 };
            b.least[p] = if r.yes(2) { 1.0 } else { 0.25 };
            b.w[p] = 0.5 * b.least[p] + r.num(3) * value(r).abs();
            let q = (b.lb[p] - b.xb[p]).max(b.xb[p] - b.ub[p]);
            let is = q > b.ptb[p];
            b.inf[p] = if is { q * q } else { 0.0 };
            // A position can stay in the list after it became feasible
            if is || r.below(4) == 0 {
                b.il[b.nil] = p;
                b.nil += 1;
                b.inl[p] = 1;
            }
        }

        let num = if kind == 0 { size } else { r.below(size + 1) };
        let mut col = vec![0.0; size];
        let mut tau = vec![0.0; size];
        let mut has_zero = false;
        for k in 0..size {
            while col[k] == 0.0 {
                col[k] = value(r);
            }
            if kind == 0 && r.below(3) == 0 {
                col[k] = if r.yes(2) { 0.0 } else { -0.0 };
                has_zero = true;
            }
            tau[k] = match r.below(6) {
                0 => 0.0,
                1 => 1e-15 * value(r),
                _ => value(r),
            };
            if finite {
                continue;
            }
            if r.below(8) == 0 {
                tau[k] = if r.yes(2) { f64::NAN } else { kHighsInf };
            }
            if r.below(8) == 0 {
                b.xb[Pos::new(k)] = f64::NAN;
            }
        }
        let (thp, nw, kai) = (value(r), value(r).abs(), value(r));
        shuffle(&mut order, r);
        if !finite && has_zero {
            continue;
        }

        // the loop that all others have to agree with
        let (mut x, mut w, mut inf) = (b.xb.clone(), b.w.clone(), b.inf.clone());
        let mut listed = b.inl.clone();
        let mut list = b.il[..b.nil].to_vec();
        for k in 0..num {
            let p = if kind == 0 { Pos::new(k) } else { order[k] };
            let v = col[if kind == 1 { p.at() } else { k }];
            let mut t: f64 = tau[if kind == 1 || kind == 3 { p.at() } else { k }];
            if kind == 3 && !(t.abs() > TINY) {
                t = 0.0;
            }
            if v == 0.0 {
                continue;
            }
            x[p] -= thp * v;
            let weight = w[p] + v * (nw * v + kai * t);
            w[p] = if weight < b.least[p] { b.least[p] } else { weight };
            let (under, over) = (b.lb[p] - x[p], x[p] - b.ub[p]);
            let q = if under < over { over } else { under };
            let is = q > b.ptb[p];
            inf[p] = if is { q * q } else { 0.0 };
            if !is {
                continue;
            }
            if listed[p] == 0 {
                list.push(p);
            }
            listed[p] = 1;
        }
        num_listed += list.len() - b.nil;
        num_tail += (num % 4 != 0) as i32;

        let at = Listed(&order);
        // SAFETY: order lists positions, and the arrays have a value for each
        #[allow(unsafe_code)]
        unsafe {
            match kind {
                0 => b.step(num, All, All, &col, All, &tau, thp, nw, kai),
                1 => b.step(num, at, at, &col, at, &tau, thp, nw, kai),
                2 => b.step(num, at, All, &col, All, &tau, thp, nw, kai),
                _ => b.step(num, at, All, &col, NotTiny(&order), &tau, thp, nw, kai),
            }
        }
        assert!(same(b.xb.raw(), x.raw()));
        assert!(same(b.w.raw(), w.raw()));
        assert!(same(b.inf.raw(), inf.raw()));
        assert_eq!(b.inl.raw(), listed.raw());
        assert_eq!(b.il[..b.nil], list);
    }
    assert!(num_listed > 1000);
    assert!(num_tail > 1000);
}

#[test]
fn node_lp_not_tiny() {
    // The node LP kernel leaves out the tiny entries of a row or column, and a
    // NaN as well. Kept in a weight, a NaN would hide its row from the next LPs
    let tiny = 1e-14f64;
    let mut values =
        vec![0.0, 1e-320, tiny.next_down(), tiny, tiny.next_up(), 1.0, kHighsInf, f64::NAN];
    let r = &mut Random::new(1);
    values.extend((0..100000).map(|_| f64::from_bits(r.next())));
    for value in values {
        for v in [value, -value] {
            assert_eq!(not_tiny(v.to_bits()), v.abs() > tiny);
        }
    }
}

#[test]
fn node_lp_nearest_power() {
    // The scales of the node LP kernel are powers of two, found from the bits of
    // a number. They have to be those of the library functions, also next to the
    // limit between two powers
    let r = &mut Random::new(1);
    let root = 0x6A09E667F3BCDu64; // the mantissa of sqrt(2)
    let check = |bits: u64| {
        let v = f64::from_bits(bits);
        let power = nearest_power(v);
        let expected = v.log2().round().exp2();
        assert!(power == expected || (power.is_nan() && expected.is_nan()), "{v:e}");
    };
    // zero, denormal, infinite and negative numbers, and NaN
    let (sign, inf) = (1u64 << 63, 2047u64 << 52);
    for bits in [0, 1, root, inf, inf + 1, inf + root, inf + (1 << 51)] {
        check(bits);
        check(sign + bits);
    }
    check(sign + (1023 << 52));
    for exponent in 1..2047u64 {
        let power = exponent << 52;
        check(power);
        check(power + (1 << 52) - 1);
        for shift in 0..51 {
            let off = 1u64 << shift;
            for mantissa in [
                root.wrapping_sub(off).wrapping_sub(1), root.wrapping_sub(off),
                root.wrapping_sub(off).wrapping_add(1), root + off - 1, root + off, root + off + 1,
            ] {
                if mantissa < 1 << 52 {
                    check(power + mantissa);
                }
            }
        }
        for _ in 0..50 {
            check(power + (r.next() >> 12));
        }
    }
}

#[test]
fn node_lp_ratio_test_groups() {
    // The ratio test of the node LP kernel moves its candidates lazily, and lists
    // only a few if it can. The search path stays the same only if the groups and
    // their order, which decides ties, are those of lists with plain swaps
    let r = &mut Random::new(1);
    let mut num_taken = 0;
    let mut num_later = 0; // groups after the first
    let mut num_all = 0; // tests that take every candidate
    for trial in 0..30000 {
        let num_var = 1 + r.below(if trial % 2 == 1 { 6 } else { 40 });
        let mut kernel = HighsNodeLp::new();
        load_rows(&mut kernel, num_var);
        // Few values, so that there are many ties, or any
        let few = r.below(2) > 0;
        let size =
            |r: &mut Random| if few { 0.1 * (1.0 + r.num(7)) } else { ldexp(1.0 + r.num(1000), -9) };
        let mut order: Vec<Var> = Var::first(num_var).collect();
        shuffle(&mut order, r);
        let degenerate = r.below(4) == 0;
        let boxed = r.below(3) > 0;
        // Next to a large dual value the tolerance is a rounding error, and the
        // candidate that sets the step can end outside it
        let large = if r.yes(2) { 1.0 } else { 1e12 };
        kernel.nt = r.below(num_var + 1);
        for (k, &j) in order.iter().enumerate() {
            kernel.tj[k] = j;
            kernel.ta[k] = if r.yes(2) { 1.0 } else { -1.0 } * size(r);
            if r.below(8) == 0 {
                kernel.ta[k] *= 1e-9;
            }
            let move_ = if r.below(12) == 0 {
                2
            } else if r.below(8) == 0 {
                0
            } else {
                r.below(2) as i8 * 2 - 1
            };
            kernel.mv[j] = move_;
            // A dual value can have the wrong sign by less than the tolerance
            let dual = match r.below(if degenerate { 2 } else { 8 }) {
                0 => 0.0,
                1 => -1e-8 * r.num(10),
                _ => large * size(r),
            };
            kernel.d[j] = if move_ == 2 {
                1e-9 * (r.num(3) - 1.0)
            } else {
                (if move_ == 0 { 1 } else { move_ }) as f64 * dual
            };
            let is_box = move_ != 2 && (boxed || r.below(4) == 0);
            kernel.lo[j] = if move_ == 2 || (!is_box && move_ < 0) { -kHighsInf } else { 0.0 };
            kernel.up[j] = if move_ == 0 {
                0.0
            } else if is_box || move_ < 0 {
                size(r)
            } else {
                kHighsInf
            };
        }
        let sg = if r.yes(2) { 1.0 } else { -1.0 };
        let least = if r.yes(2) { 1e-9 } else { 1e-6 };
        let delta = r.num(12) * size(r);

        // alpha, dual, variable
        let mut all: Vec<(f64, f64, Var)> = vec![];
        for k in 0..kernel.nt {
            let j = kernel.tj[k];
            let move_ = kernel.mv[j];
            let c = if move_ == 2 {
                (kernel.ta[k].abs(), 0.0, j)
            } else {
                (kernel.ta[k] * sg * move_ as f64, kernel.d[j] * move_ as f64, j)
            };
            if c.0 > least {
                all.push(c);
            }
        }
        let mut begin = vec![0];
        let mut left = delta;
        let mut num = 0;
        let mut first = true;
        while num < all.len() && !(left < 0.0) {
            let mut step = kHighsInf;
            let mut at = 0;
            for k in num..all.len() {
                if all[k].1 + kernel.dtol < step * all[k].0 {
                    step = (all[k].1 + kernel.dtol) / all[k].0;
                    at = k;
                }
            }
            let num0 = num;
            for k in num..all.len() {
                if !(all[k].1 <= step * all[k].0) && (first || k != at) {
                    continue;
                }
                let j = all[k].2;
                left -= (kernel.up[j] - kernel.lo[j]) * all[k].0;
                all.swap(k, num);
                num += 1;
            }
            if num > num0 {
                begin.push(num as i32);
            }
            first = false;
        }

        let mut num_group = 0;
        for shortcut in [false, true] {
            kernel.fewTaken = shortcut;
            let mut slope = delta;
            num_group = kernel.groups(sg, least, &mut slope);
            assert_eq!(kernel.grpv[..num_group + 1], begin);
            assert_eq!(slope, left);
            for (c, &(alpha, dual, j)) in kernel.cand.iter().zip(&all[..num]) {
                assert_eq!(c.j, j);
                assert_eq!(c.a, alpha);
                assert_eq!(c.dj, dual);
                assert_eq!(c.range, kernel.up[j] - kernel.lo[j]);
            }
        }
        num_taken += num;
        num_later += (num_group > 1) as i32;
        num_all += (num > 0 && num == all.len()) as i32;
    }
    assert!(num_taken > 20000);
    assert!(num_later > 1000);
    assert!(num_all > 1000);
}

#[test]
fn node_lp_misplaced_variables() {
    // After a refactorisation the node LP kernel looks only at the nonbasic
    // variables that it lists as misplaced. side() has to leave all others as
    // they are, to the sign of a zero, and to change those that are listed
    let r = &mut Random::new(1);
    let num_var = 40000;
    let mut kernel = HighsNodeLp::new();
    load_rows(&mut kernel, num_var);
    let duals = [0.0, 1e-7, 1.0000001e-7, 0.9999999e-7, 2.5e-15, 0.3125, 1e30, kHighsInf];
    let bounds = [0.0, -0.0, 1.0, -3.0, 1e-300];
    for j in Var::first(num_var) {
        let mut lower = if r.yes(3) { bounds[r.below(5)] } else { -kHighsInf };
        let mut upper = if r.yes(3) { bounds[r.below(5)] } else { kHighsInf };
        if lower > upper {
            (lower, upper) = (upper, lower);
        }
        kernel.lo[j] = lower;
        kernel.up[j] = upper;
        kernel.d[j] = if r.yes(2) { 1.0 } else { -1.0 } * duals[r.below(8)];
        if r.below(50) == 0 {
            kernel.d[j] = f64::NAN;
        }
        // as after an earlier look at the variable, or with another zero
        let at_upper = upper < kHighsInf && (lower == -kHighsInf || r.yes(2));
        kernel.mv[j] = if lower == upper {
            0
        } else if lower == -kHighsInf && upper == kHighsInf {
            2
        } else if at_upper {
            -1
        } else {
            1
        };
        kernel.x[j] = match kernel.mv[j] {
            2 => 0.0,
            -1 => upper,
            _ => lower,
        };
        if kernel.x[j] == 0.0 && r.below(4) == 0 {
            kernel.x[j] = -kernel.x[j];
        }
        if r.below(20) == 0 && (lower == -kHighsInf) != (upper == kHighsInf) {
            // a step from bound to bound over an infinite range
            kernel.mv[j] = if lower == -kHighsInf { 1 } else { -1 };
            kernel.x[j] = if lower == -kHighsInf { lower } else { upper };
        }
        if r.below(10) == 0 {
            kernel.pos[j] = Pos::new(0); // basic
        }
    }
    let mut list = vec![Var::default(); num_var + 1];
    let num = kernel.list_misplaced(&mut list);
    list.truncate(num);
    assert!(list.is_sorted());
    let mut listed = Table::<Var, bool>::of(vec![false; num_var]);
    for &j in &list {
        listed[j] = true;
    }
    let mut num_moved = 0;
    for j in Var::first(num_var) {
        if is_basic(&kernel, j) {
            assert!(!listed[j]);
            continue;
        }
        let state = |kernel: &HighsNodeLp| (kernel.mv[j], kernel.d[j].to_bits(), kernel.c[j].to_bits());
        let (x, before) = (kernel.x[j], state(&kernel));
        let value = kernel.side(j);
        let moved = value.to_bits() != x.to_bits() || state(&kernel) != before;
        assert_eq!(listed[j], moved || before.0 == 2);
        num_moved += moved as i32;
    }
    assert!(num_moved > 5000);
}

#[test]
fn box_search_best_point() {
    // Knapsacks with 12 columns, small enough to try every point. The boxes fix
    // the first columns at a point that is not the best one
    let num_col = 12usize;
    let num_row = 3usize;
    let mut random = Mt19937::new(1);
    let mut draw = |from: HighsInt, to: HighsInt| {
        from + (random.next_u32() % (to - from + 1) as u32) as HighsInt
    };
    let mut num_better = 0;
    for _ in 0..60 {
        let mut lp = HighsLp::default();
        lp.num_col_ = num_col as HighsInt;
        lp.num_row_ = num_row as HighsInt;
        lp.col_lower_ = vec![0.0; num_col];
        lp.col_upper_ = vec![1.0; num_col];
        lp.integrality_ = vec![HighsVarType::kInteger; num_col];
        lp.row_lower_ = vec![-kHighsInf; num_row];
        lp.row_upper_ = vec![0.0; num_row];
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        for _ in 0..num_col {
            // Costs close to the mean weight, so that bounds are weak
            let mut cost = -draw(1, 9) as f64;
            for r in 0..num_row {
                let weight = draw(10, 99) as f64;
                lp.a_matrix_.index_.push(r as HighsInt);
                lp.a_matrix_.value_.push(weight);
                lp.row_upper_[r] += 0.4 * weight;
                cost -= (weight / 3.0).floor();
            }
            lp.col_cost_.push(cost);
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.set_matrix_dimensions();
        let value = |set: usize| {
            let mut objective = 0.0;
            let mut activity = [0.0; 3];
            for i in 0..num_col {
                if set >> i & 1 == 0 {
                    continue;
                }
                objective += lp.col_cost_[i];
                for r in 0..num_row {
                    activity[r] += lp.a_matrix_.value_[i * num_row + r];
                }
            }
            if (0..num_row).any(|r| activity[r] > lp.row_upper_[r]) { kHighsInf } else { objective }
        };
        // The point takes the columns in turn while they fit
        let mut point = 0;
        for i in 0..num_col {
            if value(point | 1 << i) < kHighsInf {
                point |= 1 << i;
            }
        }
        let num_fixed = draw(0, 6) as usize;
        let fixed = (1 << num_fixed) - 1;
        let best = (0..1 << num_col)
            .filter(|set| set & fixed == point & fixed)
            .fold(value(point), |best, set| value(set).min(best));
        num_better += (best < value(point)) as i32;

        let model = HighsBoxModel::new(lp.clone(), HighsBasis::default(), 1e-6);
        let costs = unit_costs(num_col);
        for pauses in [false, true] {
            let mut found = value(point);
            let mut b = HighsBox::new(&model);
            let mut open = b.reset(&model, &lp.col_lower_, &lp.col_upper_, found - 0.5);
            for i in 0..num_fixed {
                open = open && b.fix(&model, i as HighsInt, (point >> i & 1) as f64);
            }
            if open {
                let mut search = HighsBoxSearch::new(1e-6, None);
                let mut cols = vec![];
                let next = search.model();
                b.extract(&model, &mut next.lp, &mut next.basis, &mut cols);
                if cols.is_empty() {
                    // Propagation has left one point
                    found = search.model().lp.offset_;
                } else {
                    search.start(&cols, &costs, found - 0.5);
                    let mut num_asked = 0;
                    let status = loop {
                        let status = search.advance(
                            || {
                                num_asked += pauses as i32;
                                num_asked % 2 == 1
                            },
                            |_, objective| {
                                found = objective;
                                objective - 0.5
                            },
                        );
                        if status != Status::kPaused {
                            break status;
                        }
                    };
                    assert_eq!(status, Status::kFinished);
                }
            }
            assert!((found - best).abs() < 1e-6);
        }
    }
    assert!(num_better > 20);
}

#[test]
fn box_search_reduced_cost() {
    // Twice min -4 x + y with 2 x - 0.125 y <= 1, x binary and y up to 8, and
    // twelve binaries that cost -1 each and of which two can be 1.
    // The LP has both x = 0.5 and costs -6, and each y is 0 with a reduced cost
    // of 0.75. The best point has both x = 0 and costs -2. Below a limit of -1.5
    // the reduced costs keep each y at 6 or less, so each x has to be 0 and
    // nothing is left to branch on. A limit of 5.5 lets y reach 8, and the search
    // has to branch
    let num_col = 16;
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col as HighsInt;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![-1.0; num_col];
    lp.col_lower_ = vec![0.0; num_col];
    lp.col_upper_ = vec![1.0; num_col];
    lp.integrality_ = vec![HighsVarType::kInteger; num_col];
    lp.row_lower_ = vec![-kHighsInf; 3];
    lp.row_upper_ = vec![1.0, 1.0, 2.0];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = (0..=num_col as HighsInt).collect();
    lp.a_matrix_.index_ = vec![2; num_col];
    lp.a_matrix_.value_ = vec![1.0; num_col];
    for row in [0, 1] {
        let x = 2 * row;
        let y = x + 1;
        lp.col_cost_[x] = -4.0;
        lp.col_cost_[y] = 1.0;
        lp.col_upper_[y] = 8.0;
        lp.a_matrix_.index_[x] = row as HighsInt;
        lp.a_matrix_.index_[y] = row as HighsInt;
        lp.a_matrix_.value_[x] = 2.0;
        lp.a_matrix_.value_[y] = -0.125;
    }
    lp.set_matrix_dimensions();
    let cols: Vec<HighsInt> = (0..num_col as HighsInt).collect();
    for tightens in [true, false] {
        let mut search = HighsBoxSearch::new(1e-6, None);
        search.model().lp = lp.clone();
        search.start(&cols, &unit_costs(num_col), if tightens { -1.5 } else { 5.5 });
        let mut best = kHighsInf;
        // The search asks before every LP: one, and one more in the tighter box
        let mut num_lps = 0;
        let status = search.advance(
            || {
                num_lps += 1;
                false
            },
            |_, objective| {
                best = objective;
                objective - 0.5
            },
        );
        assert_eq!(status, Status::kFinished);
        assert!((best + 2.0).abs() < 1e-6);
        assert_eq!(num_lps == 2, tightens);
    }
}

#[test]
fn box_search_time_limit() {
    // A single LP of a box can take a lane minutes in a large model. The search
    // used to read no clock before the LP was solved
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1.0; 2];
    lp.col_lower_ = vec![0.0; 2];
    lp.col_upper_ = vec![1.0; 2];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![-kHighsInf];
    lp.row_upper_ = vec![1.5];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 1.0];
    lp.set_matrix_dimensions();
    for late in [false, true] {
        let mut search = HighsBoxSearch::new(1e-6, Some(Arc::new(move || late)));
        search.model().lp = lp.clone();
        search.start(&[0, 1], &unit_costs(2), 0.0);
        let status = search.advance(|| false, |_, objective| objective - 0.5);
        assert_eq!(status, if late { Status::kFailed } else { Status::kFinished });
    }
}

#[test]
fn mip_search_policy_bounds() {
    struct Policy(HighsInt);
    impl HighsSearchPolicy for Policy {
        fn heuristics(&self, _: &HighsSearchView, _: bool) -> bool {
            true
        }
        fn sub_mip(&self, _: &HighsSearchView, _: f64, _: bool) -> bool {
            true
        }
        fn min_reliable(&self, _: &HighsSearchView, _: HighsInt) -> HighsInt {
            self.0
        }
    }
    let state = HighsSearchTelemetry::default();
    let own = HighsPayoffs::default();
    // Where the search would not run heuristics, a policy can't have sub-MIPs
    // that launch each other without end
    let policy = Policy(0);
    for submip_level in 0..6 {
        let view = HighsSearchView { state: &state, own: &own, submip_level };
        assert!(policy.heuristics_within_bounds(&view, true));
        assert_eq!(policy.heuristics_within_bounds(&view, false), submip_level < 3);
        assert!(policy.sub_mip_within_bounds(&view, 0.6, true));
        assert_eq!(policy.sub_mip_within_bounds(&view, 0.6, false), submip_level < 3);
    }
    let view = HighsSearchView { state: &state, own: &own, submip_level: 0 };
    let within = |asked, search| Policy(asked).min_reliable_within_bounds(&view, search);
    assert_eq!(within(-5, 8), 1);
    assert_eq!(within(20, 8), 20);
    assert_eq!(within(1000, 8), 64);
    // An option can set more, and then the search's own number is no change
    assert_eq!(within(100, 100), 100);
    assert_eq!(within(1000, 100), 100);
}

#[test]
fn mip_search_payoffs() {
    // The state after a round is as if the calls of its workers had come one
    // after the other, in the order of the workers
    let part = Part::kSubMips;
    let [mut state, mut first, mut second, mut serial] = [HighsPayoffs::default(); 4];
    let mut call = |worker: &mut HighsPayoffs, serial: &mut HighsPayoffs, pays, gain| {
        worker[part].add_call(pays, gain, 10, 100);
        serial[part].add_call(pays, gain, 10, 100);
    };
    call(&mut first, &mut serial, true, 2.0);
    call(&mut first, &mut serial, false, 0.0);
    call(&mut second, &mut serial, false, 0.0);
    call(&mut second, &mut serial, false, 0.0);
    state.take(&mut first);
    state.take(&mut second);
    assert_eq!(state[part], serial[part]);
    assert_eq!(state[part].streak, 3);
    // What was taken doesn't count again
    state.take(&mut second);
    assert_eq!(state[part], serial[part]);
    call(&mut first, &mut serial, false, 0.0);
    call(&mut second, &mut serial, true, 1.0);
    call(&mut second, &mut serial, false, 0.0);
    state.take(&mut first);
    state.take(&mut second);
    assert_eq!(state[part], serial[part]);
    assert_eq!(state[part].streak, 1);
}

// The tests of `NodeLpHook`, which solves the LP of a `Highs` with the kernel

fn solver() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    // as the MIP solver sets it
    h.set_option_value("primal_feasibility_tolerance", 1e-6);
    h
}

fn basis_of(col_status: Vec<HighsBasisStatus>, row_status: Vec<HighsBasisStatus>) -> HighsBasis {
    HighsBasis { valid: true, alien: false, useful: true, col_status, row_status, ..Default::default() }
}

const kLower: HighsBasisStatus = HighsBasisStatus::kLower;
const kUpper: HighsBasisStatus = HighsBasisStatus::kUpper;
const kBasic: HighsBasisStatus = HighsBasisStatus::kBasic;

impl CoveringLp {
    /// Returns the slack basis
    fn pass(&self, h: &mut Highs) -> HighsBasis {
        let most = vec![kHighsInf; self.num_row];
        let upper = vec![1.0; self.num_col];
        assert_eq!(h.add_rows(self.num_row as HighsInt, &self.least, &most, 0, &[], &[], &[]), HighsStatus::kOk);
        assert_eq!(
            h.add_cols(
                self.num_col as HighsInt, &self.cost, &self.lower, &upper, self.index.len() as HighsInt,
                &self.start, &self.index, &self.value,
            ),
            HighsStatus::kOk
        );
        basis_of(vec![kLower; self.num_col], vec![kBasic; self.num_row])
    }
}

#[test]
fn node_lp_kernel_rounding() {
    // x1 = 5.4 t and x2 = 2 x1, with 0 <= t <= 1e9. The double nearest to 5.4 is a
    // little larger, so 60 x2 - 648 t is 4.26e-5 at t = 1e9, although the reduced cost
    // of t, 648 - 5.4 * 120, rounds to zero. The node LP kernel used to take that zero
    // for exact
    const kMostActivity: f64 = 4.263256414560601e-05;
    let lp = || {
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        h.add_var(0.0, 1e9);
        h.add_var(-kHighsInf, kHighsInf);
        h.add_var(-kHighsInf, kHighsInf);
        h.add_row(0.0, 0.0, 2, &[0, 1], &[-5.4, 1.0]);
        h.add_row(0.0, 0.0, 2, &[1, 2], &[-2.0, 1.0]);
        h
    };
    let mut basis = basis_of(vec![kLower, kBasic, kBasic], vec![kLower, kLower]);

    // the bound is not above the optimum
    let mut h = lp();
    h.change_col_cost(0, 648.0);
    h.change_col_cost(2, -60.0);
    assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
    let mut kernel = NodeLpHook::new();
    if kernel.solve(&mut h, 1, false, false) {
        assert!(kernel.bound <= -kMostActivity);
    }

    // new costs are seen in the same LP version. The feasibility pump changes the
    // costs alone
    let mut h = lp();
    assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
    let mut kernel = NodeLpHook::new();
    assert!(kernel.solve(&mut h, 1, false, false));
    assert_eq!(kernel.bound, 0.0);
    h.change_col_cost(0, -1.0);
    assert!(kernel.solve(&mut h, 1, false, false));
    assert_eq!(h.get_info().objective_function_value, -1e9);

    // a feasible LP is not infeasible: this one is feasible at t = 1e9
    let mut h = lp();
    h.add_row(2e-5, kHighsInf, 2, &[0, 2], &[-648.0, 60.0]);
    basis.row_status.push(kBasic);
    assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
    let solved = NodeLpHook::new().solve(&mut h, 1, false, false);
    assert!(!(solved && *h.get_model_status() == HighsModelStatus::kInfeasible));
}

#[test]
fn node_lp_kernel_near_singular() {
    // min z,  x + y >= 1,  x + (1 + 1e-8) y - 1e-8 z <= 1,  x free,  y >= 0, z >= -5.
    // So z >= y, and the optimum is 0. But the multipliers of the rows are 1e8, and
    // z = -0.1 misses the two by 5e-10 each. No solution of a MIP is that exact, so the
    // LP proves only a bound of -0.2
    let solve = |limit: f64| {
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        h.add_var(-kHighsInf, kHighsInf);
        h.add_var(0.0, kHighsInf);
        h.add_var(-5.0, kHighsInf);
        h.change_col_cost(2, 1.0);
        h.add_row(1.0, kHighsInf, 2, &[0, 1], &[1.0, 1.0]);
        h.add_row(-kHighsInf, 1.0, 3, &[0, 1, 2], &[1.0, 1.0 + 1e-8, -1e-8]);
        let basis = basis_of(vec![kBasic, kLower, kLower], vec![kLower, kBasic]);
        assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
        assert_eq!(h.set_option_value("objective_bound", limit), HighsStatus::kOk);
        let mut kernel = NodeLpHook::new();
        assert!(kernel.solve(&mut h, 1, false, false));
        (*h.get_model_status(), h.get_info().objective_function_value, kernel.bound)
    };
    // the bound pays for the multipliers
    let (status, objective, bound) = solve(kHighsInf);
    assert_eq!(status, HighsModelStatus::kOptimal);
    assert!(objective.abs() < 1e-6);
    assert!(bound < -0.1 && bound > -0.3);
    // a limit that the bound does not reach after that is not reached
    let (status, _, bound) = solve(-0.1);
    assert_eq!(status, HighsModelStatus::kOptimal);
    assert!(bound < -0.1);
    // one that it reaches is
    assert_eq!(solve(-1.0).0, HighsModelStatus::kObjectiveBound);
}

#[test]
fn node_lp_kernel_fixed_column() {
    // min y,  y + 1e10 x >= 1,  y >= 0,  x continuous and fixed at 0
    // The optimum is 1. But a solution of a MIP can miss the bound of x by 1e-10, and
    // then y = 0 is feasible. The kernel used to skip such a column
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.add_var(0.0, kHighsInf);
    h.add_var(0.0, 0.0);
    h.change_col_cost(0, 1.0);
    h.add_row(1.0, kHighsInf, 2, &[0, 1], &[1.0, 1e10]);
    assert_eq!(h.set_basis(&basis_of(vec![kLower, kLower], vec![kBasic]), ""), HighsStatus::kOk);
    assert_eq!(h.set_option_value("objective_bound", 0.5), HighsStatus::kOk);
    let mut kernel = NodeLpHook::new();
    if kernel.solve(&mut h, 1, false, false) {
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert!(kernel.bound < 0.0);
    }
}

#[test]
fn node_lp_kernel_rounded_rows() {
    // a row may miss its side by the tolerance and its rounding.
    // min x subject to x - y >= 1, with y fixed. The node LP kernel solves that and then
    // has its answer tested with another side. It may be off by 1e-6 and
    // 8 * 1.11e-16 (x + y), whichever way it moves. Without a cost the row has no
    // multiplier, and the basis alone says that the row is at its side
    for (y, by, accepted) in [(5.0, 0.9999e-6, true), (5.0, 1.0001e-6, false), (1e10, 1.875e-5, true), (1e10, 1.877e-5, false)] {
        for (cost, sign) in [(1e-3, 1.0), (1e-3, -1.0), (0.0, 1.0), (0.0, -1.0)] {
            let mut h = solver();
            h.add_col(cost, 0.0, 1e11, 0, &[], &[]);
            h.add_col(0.0, y, y, 0, &[], &[]);
            h.add_row(1.0, kHighsInf, 2, &[0, 1], &[1.0, -1.0]);
            assert_eq!(h.set_basis(&basis_of(vec![kBasic, kLower], vec![kLower]), ""), HighsStatus::kOk);
            let mut kernel = NodeLpHook::new();
            assert!(kernel.solve(&mut h, 1, false, false));
            assert_eq!(h.get_solution().row_value[0], 1.0);
            h.change_row_bounds(0, 1.0 + sign * by, kHighsInf);
            assert_eq!(kernel.solve(&mut h, 1, false, false), accepted, "{cost} {y} {}", sign * by);
        }
    }

    // the bound pays for rounding and the gap does not.
    // min 60000 x + z subject to x + 1e10 z >= 1e10 and z <= 1. The bound is 6e14 from
    // the row and 1 - 6e14 from z
    let mut h = solver();
    h.add_col(6e4, 0.0, kHighsInf, 0, &[], &[]);
    h.add_col(1.0, 0.0, 1.0, 0, &[], &[]);
    h.add_row(1e10, kHighsInf, 2, &[0, 1], &[1.0, 1e10]);
    assert_eq!(h.set_basis(&basis_of(vec![kBasic, kUpper], vec![kLower]), ""), HighsStatus::kOk);
    let mut kernel = NodeLpHook::new();
    assert!(kernel.solve(&mut h, 1, false, false));
    assert_eq!(h.get_info().objective_function_value, 1.0);
    assert!(kernel.bound <= 1.0 - 1e-15 * 1.1999e15);
    // One step between doubles is a miss that the row may have, but it moves the bound
    // by 60000 times as much
    h.change_row_bounds(0, 1e10f64.next_down(), kHighsInf);
    assert!(!kernel.solve(&mut h, 1, false, false));
}

#[test]
fn node_lp_kernel_scaled_tolerance() {
    // max y subject to 9 x + y = 5, 0 <= x <= 1 and 0 <= y <= 5.000008. With y at its
    // upper bound x is -8.9e-7. That is within the tolerance of 1e-6, but not once the
    // column of x is scaled, so simplex goes on to x = 0. The kernel used to stop
    let mut h = solver();
    h.add_col(0.0, 0.0, 1.0, 0, &[], &[]);
    h.add_col(-1.0, 0.0, 5.000008, 0, &[], &[]);
    h.add_row(5.0, 5.0, 2, &[0, 1], &[9.0, 1.0]);
    assert_eq!(h.set_basis(&basis_of(vec![kBasic, kUpper], vec![kLower]), ""), HighsStatus::kOk);
    assert!(NodeLpHook::new().solve(&mut h, 1, false, false));
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!(h.get_solution().col_value[0].abs() < 1e-9);
    assert!((h.get_solution().col_value[1] - 5.0).abs() < 1e-9);
}

#[test]
fn node_lp_kernel_nearly_singular() {
    // x + y = 8 and x + (1 + delta) y = 8 + 5 delta, so that x = 3 and y = 5. The second
    // pivot is delta. HFactor takes a pivot of at least 1e-10, and the node LP kernel has
    // to hand back the LP below that
    for exponent in [-20, -33, -34, -45] {
        let delta = ldexp(1.0, exponent);
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        h.add_col(1.0, 0.0, 10.0, 0, &[], &[]);
        h.add_col(1.0, 0.0, 10.0, 0, &[], &[]);
        h.add_row(8.0, 8.0, 2, &[0, 1], &[1.0, 1.0]);
        h.add_row(8.0 + 5.0 * delta, 8.0 + 5.0 * delta, 2, &[0, 1], &[1.0, 1.0 + delta]);
        assert_eq!(h.set_basis(&basis_of(vec![kBasic; 2], vec![kLower; 2]), ""), HighsStatus::kOk);
        assert_eq!(NodeLpHook::new().solve(&mut h, 1, false, false), delta >= 1e-10);
        if delta >= 1e-10 {
            assert_eq!(h.get_solution().col_value, [3.0, 5.0]);
        }
    }
}

#[test]
fn node_lp_kernel_time_limit() {
    // A solve by the node LP kernel can take thousands of iterations. Once the time is up
    // it has to hand the LP back at the next INVERT
    let r = &mut Random::new(1);
    let mut num_long = 0;
    for _ in 0..20 {
        let lp = CoveringLp::new(r);
        let mut h = Highs::new();
        h.set_option_value("output_flag", false);
        let basis = lp.pass(&mut h);
        assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
        let mut kernel = NodeLpHook::new();
        assert!(kernel.solve(&mut h, 1, false, false));
        if (kernel.K.its as usize) < kMaxUpdate {
            continue;
        }

        num_long += 1;
        assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
        h.set_option_value("time_limit", 0.0);
        assert!(!NodeLpHook::new().solve(&mut h, 1, false, false));
        // and HiGHS starts where the kernel did
        assert_eq!(h.get_basis().col_status, basis.col_status);
        assert_eq!(h.get_basis().row_status, basis.row_status);
    }
    assert!(num_long > 10);
}

#[test]
fn node_lp_kernel_hand_back() {
    // The node LP kernel solves the LP it has loaded, and its certificate tests the one
    // in Highs. Under one version number the two can be made to differ, which is a fault
    // that the certificate has to find. HiGHS then goes on from the kernel's last basis,
    // unless the basis itself was refused
    let r = &mut Random::new(1);
    let mut from_slack = 0;
    let mut from_last = 0;
    for _ in 0..20 {
        let lp = CoveringLp::new(r);
        let mut h = solver();
        let slack = lp.pass(&mut h);
        assert_eq!(h.set_basis(&slack, ""), HighsStatus::kOk);
        let mut kernel = NodeLpHook::new();
        assert!(kernel.solve(&mut h, 1, false, false));
        if *h.get_model_status() == HighsModelStatus::kInfeasible {
            continue;
        }
        let solution = h.get_solution().clone();
        let most = vec![kHighsInf; lp.num_row];
        let move_sides = |h: &mut Highs, by: f64| {
            let least: Vec<f64> = lp.least.iter().map(|side| side + by).collect();
            assert_eq!(h.change_rows_bounds_by_range(0, lp.num_row as HighsInt - 1, &least, &most), HighsStatus::kOk);
            assert_eq!(h.set_basis(&slack, ""), HighsStatus::kOk);
        };

        // The rows miss their sides by less than the tolerance, but the bound is too far
        // from the objective
        move_sides(&mut h, -8e-7);
        assert!(!kernel.solve(&mut h, 1, false, false));
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        from_last += h.get_info().simplex_iteration_count;

        // The rows are not at the sides that the basis names
        let mut kernel = NodeLpHook::new();
        move_sides(&mut h, 0.0);
        assert!(kernel.solve(&mut h, 1, false, false));
        move_sides(&mut h, -1e-3);
        assert!(!kernel.solve(&mut h, 1, false, false));
        assert_eq!(h.get_basis().col_status, slack.col_status);
        assert_eq!(h.get_basis().row_status, slack.row_status);

        // The reduced cost of a column at zero has the wrong sign
        let mut kernel = NodeLpHook::new();
        move_sides(&mut h, 0.0);
        assert!(kernel.solve(&mut h, 1, false, false));
        for j in 0..lp.num_col {
            if solution.col_value[j] != 0.0 || solution.col_dual[j] < 1.0 {
                continue;
            }
            let at = lp.start[j] as usize;
            let row = lp.index[at];
            let dual = solution.row_dual[row as usize];
            if dual < 0.1 {
                continue;
            }
            let coefficient = (solution.col_dual[j] + 0.1) / dual;
            assert_eq!(h.change_coeff(row, j as HighsInt, lp.value[at] + coefficient), HighsStatus::kOk);
            assert_eq!(h.set_basis(&slack, ""), HighsStatus::kOk);
            assert!(!kernel.solve(&mut h, 1, false, false));
            assert_eq!(h.run(), HighsStatus::kOk);
            from_last += h.get_info().simplex_iteration_count;
            let optimum = h.get_info().objective_function_value;
            assert_eq!(h.set_basis(&slack, ""), HighsStatus::kOk);
            assert_eq!(h.run(), HighsStatus::kOk);
            from_slack += h.get_info().simplex_iteration_count;
            assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
            break;
        }
    }
    assert!(from_slack > 500, "{from_slack}");
    assert!(from_last < from_slack / 10, "{from_last} {from_slack}");
}

#[test]
fn node_lp_kernel_second_try() {
    // A reduced cost that is wrong by less than the tolerance costs the bound a lot if
    // its column has a wide range. The certificate then refuses the optimum or the
    // cutoff, and the kernel has to go on until it holds
    let r = &mut Random::new(1);
    let mut num_optimal = 0;
    let mut num_cutoff = 0;
    for _ in 0..20 {
        let lp = CoveringLp::new(r);
        let mut h = solver();
        let basis = lp.pass(&mut h);
        let upper = vec![1e5; lp.num_col];
        assert_eq!(h.change_cols_bounds_by_range(0, lp.num_col as HighsInt - 1, &lp.lower, &upper), HighsStatus::kOk);
        assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
        assert!(NodeLpHook::new().solve(&mut h, 1, false, false));
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        let mut basis = h.get_basis().clone();

        // Each column gets a twin that is cheaper by less than the tolerance
        let cost: Vec<f64> = lp.cost.iter().map(|c| c - 5e-8).collect();
        assert_eq!(
            h.add_cols(
                lp.num_col as HighsInt, &cost, &lp.lower, &upper, lp.index.len() as HighsInt, &lp.start, &lp.index,
                &lp.value,
            ),
            HighsStatus::kOk
        );
        basis.col_status.resize(2 * lp.num_col, kLower);
        h.set_option_value("dual_feasibility_tolerance", 1e-10);
        assert_eq!(h.run(), HighsStatus::kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        let optimum = h.get_info().objective_function_value;
        h.set_option_value("dual_feasibility_tolerance", 1e-7);

        // From the optimal basis without the twins, and from the slack basis up to a
        // cutoff just below the optimum
        for cutoff in [kHighsInf, optimum - 1e-3] {
            if cutoff < kHighsInf {
                basis.col_status.fill(kLower);
                basis.row_status.fill(kBasic);
            }
            h.set_option_value("objective_bound", cutoff);
            assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
            let mut once = NodeLpHook::new();
            once.second_try = false;
            if once.solve(&mut h, 1, false, false) {
                continue;
            }

            assert_eq!(h.set_basis(&basis, ""), HighsStatus::kOk);
            let mut twice = NodeLpHook::new();
            assert!(twice.solve(&mut h, 1, false, false));
            assert!(twice.bound <= optimum + 1e-9 * optimum);
            if cutoff < kHighsInf {
                // It goes on to the end of the LP, which is above the cutoff
                num_cutoff += 1;
                assert!(twice.bound > cutoff);
            } else {
                num_optimal += 1;
                assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
                assert!(twice.bound > optimum - 1e-6);
                assert!((h.get_info().objective_function_value - optimum).abs() < 1e-6);
            }
        }
    }
    assert!(num_optimal > 0);
    assert!(num_cutoff > 0);
}
