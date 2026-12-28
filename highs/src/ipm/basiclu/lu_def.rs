//! Port of `highs/ipm/basiclu/lu_def.h`.
//!
//! BASICLU gives several names to the same workspace slots. Borrow the
//! stores for one call and share individual cells, never mutable references.
use std::cell::Cell;
use std::marker::PhantomData;

/// `lu_int` is `int64_t` with `HIGHSINT64` and `int` otherwise, as `HighsInt` is.
pub type lu_int = crate::util::highs_int::HighsInt;
pub const LU_INT_MAX: lu_int = lu_int::MAX;

pub const BASICLU_HASH: lu_int = 7743090;

pub const NO_TASK: lu_int = 0;
pub const SINGLETONS: lu_int = 1;
pub const SETUP_BUMP: lu_int = 2;
pub const FACTORIZE_BUMP: lu_int = 3;
pub const BUILD_FACTORS: lu_int = 4;

/// A store that the caller lends to read, one that several names can write to, or none.
/// Every access is checked against the length, which is zero if the store is missing
#[derive(Clone, Copy)]
pub struct View<'a, T> {
    ptr: *const Cell<T>,
    len: usize,
    writable: bool,
    store: PhantomData<&'a Cell<T>>,
}

impl<T> Default for View<'_, T> {
    fn default() -> Self {
        Self::Missing
    }
}

#[allow(unsafe_code)]
impl<'a, T: Copy> View<'a, T> {
    pub fn Input(values: &'a [T]) -> Self {
        View { ptr: values.as_ptr().cast(), len: values.len(), writable: false, store: PhantomData }
    }

    pub fn of(values: &'a mut [T]) -> Self {
        let cells = Cell::from_mut(values).as_slice_of_cells();
        View { ptr: cells.as_ptr(), len: cells.len(), writable: true, store: PhantomData }
    }

    pub fn of_opt(values: Option<&'a mut [T]>) -> Self {
        values.map_or(Self::Missing, Self::of)
    }

    pub fn is_missing(self) -> bool {
        self.ptr.is_null()
    }

    pub fn tail(self, offset: lu_int) -> Self {
        let offset = offset as usize;
        assert!(!self.is_missing() && offset <= self.len);
        // SAFETY: the offset is within the store or at its end
        View { ptr: unsafe { self.ptr.add(offset) }, len: self.len - offset, ..self }
    }

    #[inline(always)]
    pub fn get(self, i: lu_int) -> T {
        let i = i as usize;
        assert!(i < self.len);
        // SAFETY: the place is in the store, which is borrowed for 'a. Nobody writes to it, or all do through cells
        // of this thread: View is not Sync
        unsafe { self.ptr.cast::<T>().add(i).read() }
    }

    #[inline(always)]
    pub fn set(self, i: lu_int, value: T) {
        let i = i as usize;
        assert!(i < self.len && self.writable);
        // SAFETY: as in get(), and of() has made this of cells
        unsafe { (*self.ptr.add(i)).set(value) }
    }

    /// The two may overlap
    pub fn copy_from(self, source: Self, n: lu_int) {
        let n = n.max(0) as usize;
        assert!(n <= self.len && n <= source.len && (self.writable || n == 0));
        if n > 0 {
            // SAFETY: both ranges are in their stores, and copy() allows for an overlap
            unsafe { std::ptr::copy(source.ptr.cast::<T>(), self.ptr.cast_mut().cast::<T>(), n) }
        }
    }

    pub fn fill(self, value: T, n: lu_int) {
        for i in 0..n {
            self.set(i, value);
        }
    }
}
impl<T> View<'_, T> {
    pub const Missing: Self = View { ptr: std::ptr::null(), len: 0, writable: false, store: PhantomData };
}

#[inline]
pub fn lu_iswap(x: View<'_, lu_int>, i: lu_int, j: lu_int) {
    let t = x.get(i);
    x.set(i, x.get(j));
    x.set(j, t);
}

#[inline]
pub fn lu_fswap(x: View<'_, f64>, i: lu_int, j: lu_int) {
    let t = x.get(i);
    x.set(i, x.get(j));
    x.set(j, t);
}

/// `i += d` where `d` is a double expression: C converts `i` to double, adds, and
/// truncates the sum back.
#[inline]
pub fn add_f(i: lu_int, d: f64) -> lu_int {
    (i as f64 + d) as lu_int
}

/// C's `fmax`/`fmin` (NaN loses).
#[inline]
pub fn fmax(a: f64, b: f64) -> f64 {
    a.max(b)
}
#[inline]
pub fn fmin(a: f64, b: f64) -> f64 {
    a.min(b)
}
