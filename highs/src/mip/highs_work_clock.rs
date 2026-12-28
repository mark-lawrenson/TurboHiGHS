//! Port of `highs/mip/HighsWorkClock.h`.
//!
//! A clock that runs on counted work, so that two runs of one search read the
//! same. Each thread has its own. It counts where the MIP search spends most of
//! its time, and follows seconds more closely than LP iterations, whose cost
//! differs several times between the workers of a parallel round.
//!
//! Work belongs to the worker that uses its result. Nothing that is counted may
//! run in a task that another thread can take, unless that task hands the work
//! it read back with its result and the worker adds it when it takes the result.

use std::cell::Cell;
use std::marker::PhantomData;

struct Clock {
    work: Cell<i64>,
    shared: Cell<i64>,
    lane: Cell<bool>,
}

thread_local! {
    static CLOCK: Clock =
        const { Clock { work: Cell::new(0), shared: Cell::new(0), lane: Cell::new(false) } };
}

/// `HighsWorkClock::Cost`
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cost {
    /// iteration of the node LP kernel
    kNodeLpIteration,
    /// factor entry met in a solve over all of them
    kNodeLpDenseEntry,
    /// nonzero of a sparse solve or pivotal row
    kNodeLpSparseEntry,
    /// entry of the updates since the last factor
    kNodeLpUpdateEntry,
    /// row of a basis that is factorised
    kNodeLpFactorRow,
    /// nonzero, column or row loaded into the kernel
    kNodeLpLoadEntry,
    /// nonzero, column or row of an LP that is solved
    kLpEntry,
    /// row, for each iteration outside the kernel
    kSimplexRow,
    /// LP nonzero, for each round of separation
    kSeparationEntry,
    /// nonzero of a propagated row or cut
    kPropagatedEntry,
    /// nonzero of a column whose bound changes
    kBoundChangeEntry,
    /// conflict that is propagated
    kConflict,
    /// bound change that conflict analysis explains
    kExplanation,
    /// nonzero of a row that a box propagates
    kBoxEntry,
    /// column or row, for each LP of a box
    kBoxLpSize,
    /// nonzero met while a box is chosen
    kBallEntry,
}
pub const kNumCosts: usize = 16;

// Picoseconds a unit. The first column was fitted once to times of the
// parallel search on 17 models, the second to times of lanes, whose LPs are
// small enough to stay in the cache. They are the same for every model and
// machine: a poor fit makes threads wait longer for each other, but the
// search stays repeatable.
static PICOSECONDS: [[i64; 2]; kNumCosts] = [
    [4367210, 2600000], // kNodeLpIteration
    [3770, 1000],       // kNodeLpDenseEntry
    [3770, 7000],       // kNodeLpSparseEntry
    [990, 780],         // kNodeLpUpdateEntry
    [224840, 251000],   // kNodeLpFactorRow
    [115700, 3000],     // kNodeLpLoadEntry
    [9890, 0],          // kLpEntry
    [102400, 0],        // kSimplexRow
    [905870, 0],        // kSeparationEntry
    [62730, 0],         // kPropagatedEntry
    [90800, 0],         // kBoundChangeEntry
    [88620, 0],         // kConflict
    [2235430, 0],       // kExplanation
    [0, 6500],          // kBoxEntry
    [0, 3300],          // kBoxLpSize
    [0, 46000],         // kBallEntry
];

pub struct HighsWorkClock;

impl HighsWorkClock {
    #[inline]
    pub fn add(cost: Cost, count: i64) {
        CLOCK.with(|c| {
            let price = PICOSECONDS[cost as usize][c.lane.get() as usize];
            c.work.set(c.work.get() + price * count);
        });
    }

    /// The work of this thread in picoseconds
    #[inline]
    pub fn read() -> i64 {
        CLOCK.with(|c| c.work.get())
    }

    /// `addRead`: work that another clock has read, see above
    pub fn add_read(work: i64) {
        CLOCK.with(|c| c.work.set(c.work.get() + work));
    }

    /// Threads without a worker could have done this much of the counted work,
    /// which is a matter of the work alone and not of who did it
    pub fn share(work: i64) {
        CLOCK.with(|c| c.shared.set(c.shared.get() + work));
    }

    /// The work less what others could have done: what this thread is likely to
    /// take in seconds
    pub fn read_alone() -> i64 {
        CLOCK.with(|c| c.work.get() - c.shared.get())
    }
}

/// `HighsWorkClock::Scope`: the clock starts at zero for a worker of a parallel
/// round. A thread that waits inside a worker may start another one on top of
/// it, so the clock is set back afterwards, also when a panic unwinds.
#[must_use]
pub struct Scope {
    work: i64,
    shared: i64,
    lane: bool,
    // it has to end on the thread on which it began
    _not_send: PhantomData<*const ()>,
}

impl Scope {
    pub fn new(lane: bool) -> Scope {
        CLOCK.with(|c| Scope {
            work: c.work.replace(0),
            shared: c.shared.replace(0),
            lane: c.lane.replace(lane),
            _not_send: PhantomData,
        })
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        CLOCK.with(|c| {
            c.work.set(self.work);
            c.shared.set(self.shared);
            c.lane.set(self.lane);
        });
    }
}
