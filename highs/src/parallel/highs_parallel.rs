//! Port of `highs/parallel/HighsParallel.h`.
//!
//! Owned groups accept only self-contained tasks. Borrowing tasks run in
//! `TaskGroup::scope`, which keeps ownership of the group until all tasks finish.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

use super::highs_split_deque::HighsSplitDeque;
use super::highs_task::HighsTask;
use super::highs_task_executor::{HighsTaskExecutor, WorkerPermit};
use crate::util::highs_int::HighsInt;

pub use super::highs_mutex::HighsMutex as Mutex;
pub use super::highs_task_executor::available_core_count;

/// `initialize_scheduler(numThreads)`: 0 means one thread per physical core
/// (the C++ default argument)
pub fn initialize_scheduler(mut num_threads: i32) {
    if num_threads == 0 && !HighsTaskExecutor::is_running() {
        num_threads = available_core_count() as i32;
    }
    HighsTaskExecutor::initialize(num_threads);
}

pub fn num_threads() -> HighsInt {
    HighsTaskExecutor::get_this_worker_deque().get_num_workers() as HighsInt
}

pub fn thread_num() -> HighsInt {
    HighsTaskExecutor::get_this_worker_deque().get_owner_id() as HighsInt
}

/// `yieldToAny`, for a worker that waits for something else than its own tasks:
/// runs a task of an owned group that found no free worker. Returns whether there
/// was one. A scoped group is not on that list: its owner runs what is left
pub fn yield_to_any() -> bool {
    let executor = HighsTaskExecutor::get_this_worker_deque().executor.upgrade();
    let Some(group) = executor.and_then(|e| e.workers().next_waiting()) else { return false };
    let task = group.lock().unwrap().pop_front();
    let Some(task) = task else { return false };
    task.run_stolen();
    true
}

/// The tasks of a group that no worker has taken, the oldest first
pub(super) type Pending<'a> = Arc<std::sync::Mutex<VecDeque<Arc<HighsTask<'a>>>>>;

/// Every exit from the scope of a TaskGroup, other than by a panic, must sync
/// all its tasks, with `sync` or `task_wait`; `TaskGroup::scope` does so itself.
/// To drop the remaining tasks, call `cancel` and then `task_wait`.
pub struct TaskGroup<'a> {
    worker_deque: Arc<HighsSplitDeque>,
    tasks: RefCell<Vec<Arc<HighsTask<'a>>>>,
    pending: Pending<'a>,
    // Only the owning worker may push or pop.
    _owner: PhantomData<std::rc::Rc<()>>,
}

/// Only `TaskGroup::scope` owns this group. The lifetime is invariant so a
/// shorter reborrow cannot enqueue work that expires before the scope ends.
pub struct ScopedTaskGroup<'pool, 'a> {
    group: TaskGroup<'a>,
    scope: Option<&'pool rayon_core::ScopeFifo<'a>>,
}

impl<'a> std::ops::Deref for ScopedTaskGroup<'_, 'a> {
    type Target = TaskGroup<'a>;

    fn deref(&self) -> &TaskGroup<'a> {
        &self.group
    }
}

impl<'a> ScopedTaskGroup<'_, 'a> {
    pub fn spawn<F: FnOnce() + Send + 'a>(&self, f: F) {
        if self.group.push(f)
            && let Some(scope) = self.scope
            && let Some(executor) = self.worker_deque.executor.upgrade()
            && let Some(permit) = executor.workers().reserve()
        {
            let pending = self.group.pending.clone();
            scope.spawn_fifo(move |_| run_pending(&pending, permit));
        }
    }
}

impl<'a> ScopedTaskGroup<'_, 'a> {
    /// As `spawn`, for a task that must not wait for its owner to run it: other
    /// tasks wait for it to start. After an owned group its last workers may still
    /// hold their permits, so this waits until one is free. The caller must have no
    /// other unfinished tasks, and no more than one for each of the other workers
    pub fn spawn_on_worker<F: FnOnce() + Send + 'a>(&self, f: F) {
        if self.group.push(f)
            && let Some(scope) = self.scope
            && let Some(executor) = self.worker_deque.executor.upgrade()
        {
            let permit = loop {
                if let Some(permit) = executor.workers().reserve() {
                    break permit;
                }
                std::thread::yield_now();
            };
            let pending = self.group.pending.clone();
            scope.spawn_fifo(move |_| run_pending(&pending, permit));
        }
    }
}

impl Default for TaskGroup<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskGroup<'static> {
    pub fn new() -> Self {
        Self::on_current_worker()
    }

    /// Wait for all work before returning, cancelling pending tasks on unwind.
    /// The caller cannot forget the group or borrow data local to `body`.
    ///
    /// ```compile_fail
    /// use highs::parallel::highs_parallel::TaskGroup;
    /// TaskGroup::scope(|group| {
    ///     let local = String::from("temporary");
    ///     group.spawn(|| println!("{local}"));
    /// });
    /// ```
    pub fn scope<'a, R>(body: impl FnOnce(&ScopedTaskGroup<'_, 'a>) -> R) -> R {
        let group = TaskGroup::on_current_worker();
        let executor = group.worker_deque.executor.upgrade();
        let run = |scope: Option<&rayon_core::ScopeFifo<'a>>| {
            let group = ScopedTaskGroup { group, scope };
            let result = body(&group);
            group.task_wait();
            result
        };
        match executor.as_ref().and_then(|e| e.pool.as_ref()) {
            Some(pool) => pool.in_place_scope_fifo(|scope| run(Some(scope))),
            None => run(None),
        }
    }

    /// An owned group can be forgotten, so its tasks must own their inputs.
    ///
    /// ```compile_fail
    /// use highs::parallel::highs_parallel::TaskGroup;
    /// let local = String::from("temporary");
    /// let group = TaskGroup::new();
    /// group.spawn(|| println!("{local}"));
    /// std::mem::forget(group);
    /// ```
    pub fn spawn<F: FnOnce() + Send + 'static>(&self, f: F) {
        if self.push(f)
            && let Some(executor) = self.worker_deque.executor.upgrade()
            && let Some(pool) = &executor.pool
            && let Some(permit) = executor.workers().reserve_or_wait(&self.pending)
        {
            let pending = self.pending.clone();
            pool.spawn_fifo(move || run_pending(&pending, permit));
        }
    }
}

/// A worker's job for a group: run the group's tasks that nobody has taken, the
/// oldest first, until none is left. An owner that waits for its tasks to start,
/// rather than in `sync`, relies on a worker looking for more. So a worker that
/// has given up its permit looks once more, at this group and then at the owned
/// groups that found no free worker: a task pushed before then is found here,
/// and one pushed after finds this worker free. A scoped group can't outlive its
/// scope on that list, so without a free worker its owner runs its tasks.
fn run_pending(pending: &Pending<'_>, mut permit: WorkerPermit) {
    let next = || pending.lock().unwrap().pop_front();
    loop {
        while let Some(task) = next() {
            task.run_stolen();
        }
        let workers = permit.release();
        if !pending.lock().unwrap().is_empty()
            && let Some(again) = workers.reserve()
        {
            permit = again;
            continue;
        }
        // Another group gets a job of its own: the scope that joins this one
        // must not wait for it
        if let Some(waiting) = workers.next_waiting()
            && let Some(permit) = workers.reserve()
        {
            rayon_core::spawn_fifo(move || run_pending(&waiting, permit));
        }
        return;
    }
}

impl<'a> TaskGroup<'a> {
    fn on_current_worker() -> Self {
        Self {
            worker_deque: HighsTaskExecutor::get_this_worker_deque(),
            tasks: RefCell::default(),
            pending: Pending::default(),
            _owner: PhantomData,
        }
    }

    /// Whether a worker may take the task: once the deque is full it has run
    fn push(&self, f: impl FnOnce() + Send + 'a) -> bool {
        let task = Arc::new(HighsTask::new(f));
        let queued = self.worker_deque.push(task.cancelled.clone());
        self.tasks.borrow_mut().push(task.clone());
        if !queued {
            task.run_inline();
            return false;
        }
        if self.worker_deque.get_num_workers() > 1 {
            self.pending.lock().unwrap().push_back(task);
        }
        true
    }

    /// syncs the task spawned last; if it panics, the remaining tasks are left
    /// to the destructor
    pub fn sync(&self) {
        let task = self.tasks.borrow_mut().pop().expect("sync on an empty task group");
        self.worker_deque.pop(&task.cancelled);
        // Workers take the oldest task, so this one is at the back if it is left
        self.pending.lock().unwrap().pop_back_if(|last| Arc::ptr_eq(last, &task));
        task.sync();
    }

    /// syncs all tasks of the group, the one spawned last first. If one panics,
    /// the remaining ones are cancelled and waited for before its panic
    /// propagates, and what they throw is dropped
    pub fn task_wait(&self) {
        let result = catch_unwind(AssertUnwindSafe(|| {
            while !self.tasks.borrow().is_empty() {
                self.sync();
            }
            self.worker_deque.check_interrupt();
        }));
        if let Err(payload) = result {
            self.cancel_and_drain();
            resume_unwind(payload);
        }
    }

    pub fn cancel(&self) {
        for task in self.tasks.borrow().iter() {
            task.cancel();
        }
    }

    /// Cancels all tasks and removes them without running them, waiting for the
    /// stolen ones. Their panics are dropped: the caller already has the one that
    /// propagates
    fn cancel_and_drain(&self) {
        self.cancel();
        // Even a panic payload's destructor can panic. Defer dropping the
        // payloads until the last borrowed task has finished.
        let mut panics = Vec::new();
        while !self.tasks.borrow().is_empty() {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.sync())) {
                panics.push(payload);
            }
        }
        for payload in panics {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(payload);
            }
        }
    }
}

impl Drop for TaskGroup<'_> {
    /// Tasks left here by a panic are cancelled and waited for, and what they
    /// throw is dropped: the destructor never panics in a release build
    fn drop(&mut self) {
        if !self.tasks.get_mut().is_empty() {
            self.cancel_and_drain();
            debug_assert!(
                std::thread::panicking(),
                "TaskGroup left with unsynced tasks: call task_wait or sync before leaving its scope"
            );
        }
    }
}

/// `for_each(start, end, f, grainSize = 1)`
pub fn for_each<F: Fn(HighsInt, HighsInt) + Sync>(start: HighsInt, end: HighsInt, f: &F, grain_size: HighsInt) {
    let mut end = end;
    if end - start <= grain_size {
        f(start, end);
    } else {
        TaskGroup::scope(|tg| {
            loop {
                let split = (start + end) >> 1;
                let split_end = end;
                tg.spawn(move || for_each(split, split_end, f, grain_size));
                end = split;
                if end - start <= grain_size {
                    break;
                }
            }
            f(start, end);
        });
    }
}
