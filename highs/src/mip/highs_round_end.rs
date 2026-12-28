//! Port of `highs/mip/HighsRoundEnd.h`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicI64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::mip::highs_work_clock::{HighsWorkClock, Scope};
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Answer {
    kNo,
    kYes,
    kOpen,
}

/// Padded so that no two workers' clocks share a cache line
#[repr(align(64))]
struct Slot {
    clock: AtomicI64,
    finish: AtomicI64,
    alone: AtomicI64,
}

/// Decides when the workers of a deterministic parallel round stop, from their
/// work clocks alone, so that the decisions do not depend on timing.
///
/// A worker's clock only grows. Events are ordered by (clock, worker). A worker
/// that asks about a stamp is told whether numToEnd others finished before it.
/// If their published clocks leave that open, it sleeps until they settle it.
/// A stamp is never past the clock of the worker that asks, so the unfinished
/// worker that is first in the order always gets its answer at once. So some
/// worker can always run and no round hangs, provided that each worker has a
/// thread of its own, which start() ensures. A task without a worker takes part
/// in start() alone.
pub struct HighsRoundEnd {
    numToEnd_: HighsInt,
    numTasks_: HighsInt,
    slots_: Box<[Slot]>,
    /// guards numStarted_
    mutex_: Mutex<HighsInt>,
    changed_: Condvar,
    over_: Condvar,
    numSleepers_: AtomicI64,
}

thread_local! {
    static CURRENT: RefCell<Option<(Arc<HighsRoundEnd>, usize)>> = const { RefCell::new(None) };
}

/// `HighsRoundEnd::Participation`: a worker's part in a round, on the thread that
/// runs the worker. The work clock starts at zero, and the finish is reported
/// however the worker ends, as others may wait for it.
#[must_use]
pub struct Participation {
    roundEnd_: Arc<HighsRoundEnd>,
    worker_: usize,
    // the old clock comes back when this is dropped, after `drop` below has read
    // the one of the worker
    _clock: Scope,
}

impl Participation {
    pub fn new(roundEnd: &Arc<HighsRoundEnd>, worker: usize) -> Self {
        let part =
            Participation { roundEnd_: roundEnd.clone(), worker_: worker, _clock: Scope::new(false) };
        CURRENT.with(|c| *c.borrow_mut() = Some((roundEnd.clone(), worker)));
        roundEnd.start();
        part
    }
}

impl Drop for Participation {
    fn drop(&mut self) {
        CURRENT.with(|c| *c.borrow_mut() = None);
        self.roundEnd_.finish(self.worker_, HighsWorkClock::read(), HighsWorkClock::read_alone());
    }
}

impl HighsRoundEnd {
    pub fn new(numWorkers: usize, numToEnd: HighsInt, numTasks: HighsInt) -> Self {
        let slot = |_| Slot {
            clock: AtomicI64::new(0),
            finish: AtomicI64::new(-1),
            alone: AtomicI64::new(0),
        };
        HighsRoundEnd {
            numToEnd_: numToEnd,
            numTasks_: numTasks,
            slots_: (0..numWorkers).map(slot).collect(),
            mutex_: Mutex::new(0),
            changed_: Condvar::new(),
            over_: Condvar::new(),
            numSleepers_: AtomicI64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HighsInt> {
        self.mutex_.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Every task of the round calls this first. It returns once all of them have,
    /// so no thread can take a second one: at a sync inside its own worker it
    /// would otherwise run another one on top, which could then wait for the clock
    /// of the worker underneath. Since all wait for all, nothing may panic between
    /// the first spawn and this call.
    pub fn start(&self) {
        let mut started = self.lock();
        *started += 1;
        if *started == self.numTasks_ {
            self.changed_.notify_all();
        } else {
            drop(
                self.changed_
                    .wait_while(started, |started| *started != self.numTasks_)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }
    }

    /// Lets others see how far the worker on this thread has come, from any depth
    /// of its search. Nothing happens on a thread that has no part in a round.
    pub fn publish_work_clock() {
        CURRENT.with(|c| {
            if let Some((round_end, worker)) = &*c.borrow() {
                round_end.publish(*worker, HighsWorkClock::read(), HighsWorkClock::read_alone());
            }
        });
    }

    /// Publishes that the worker's clock has reached the given value, and how much
    /// of that it had to do alone
    pub fn publish(&self, worker: usize, clock: i64, alone: i64) {
        self.slots_[worker].alone.store(alone, SeqCst);
        self.slots_[worker].clock.store(clock, SeqCst);
        self.wake_sleepers();
    }

    /// Publishes that the worker has finished at the given clock
    pub fn finish(&self, worker: usize, clock: i64, alone: i64) {
        self.slots_[worker].alone.store(alone, SeqCst);
        self.slots_[worker].finish.store(clock, SeqCst);
        self.wake_sleepers();
        if self.longest() < 0 {
            return;
        }
        // As in wake_sleepers, for those in rest()
        drop(self.lock());
        self.over_.notify_all();
    }

    /// What a worker that has finished had to do alone, and 0 for a task without a
    /// worker. This is how long it was busy, for those who count on the time that
    /// is left, and so are the next two
    pub fn finish_of(&self, task: usize) -> i64 {
        self.slots_.get(task).map_or(0, |slot| slot.alone.load(SeqCst))
    }

    /// That of the worker who was busy for longest, or -1 before all have finished
    pub fn longest(&self) -> i64 {
        let mut longest = 0;
        for slot in &self.slots_ {
            if slot.finish.load(SeqCst) < 0 {
                return -1;
            }
            longest = longest.max(slot.alone.load(SeqCst));
        }
        longest
    }

    /// The most that a worker has published so far
    pub fn furthest(&self) -> i64 {
        self.slots_.iter().fold(0, |most, slot| most.max(slot.alone.load(SeqCst)))
    }

    /// Sleeps until all workers have finished, but not for longer than this
    pub fn rest(&self, time: Duration) {
        drop(
            self.over_
                .wait_timeout_while(self.lock(), time, |_| self.longest() < 0)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }

    /// Whether numToEnd other workers finished before (stamp, worker). The stamp
    /// must not exceed the clock that the worker has published.
    pub fn ended_before(&self, worker: usize, stamp: i64) -> bool {
        let mut answer = self.query(worker, stamp);
        if answer == Answer::kOpen {
            let lock = self.lock();
            // Pairs with wake_sleepers: either the publisher sees this sleeper, or
            // the query below sees what was published
            self.numSleepers_.fetch_add(1, SeqCst);
            let lock = self
                .changed_
                .wait_while(lock, |_| {
                    answer = self.query(worker, stamp);
                    answer == Answer::kOpen
                })
                .unwrap_or_else(PoisonError::into_inner);
            self.numSleepers_.fetch_sub(1, SeqCst);
            drop(lock);
        }
        answer == Answer::kYes
    }

    fn query(&self, worker: usize, stamp: i64) -> Answer {
        let mut num_finished = 0;
        let mut num_open = 0;
        for (i, slot) in self.slots_.iter().enumerate() {
            if i == worker {
                continue;
            }
            let before = |clock: i64| (clock < stamp || (clock == stamp && i < worker)) as HighsInt;
            // Read the clock first: a worker that finishes in between is then seen
            // as finished, not as past the stamp
            let clock = slot.clock.load(SeqCst);
            let finish = slot.finish.load(SeqCst);
            if finish >= 0 {
                num_finished += before(finish);
            } else {
                num_open += before(clock);
            }
        }
        if num_finished >= self.numToEnd_ {
            Answer::kYes
        } else if num_finished + num_open < self.numToEnd_ {
            Answer::kNo
        } else {
            Answer::kOpen
        }
    }

    fn wake_sleepers(&self) {
        if self.numSleepers_.load(SeqCst) == 0 {
            return;
        }
        // Taking the mutex keeps the notification from falling between a
        // sleeper's query and its wait
        drop(self.lock());
        self.changed_.notify_all();
    }
}
