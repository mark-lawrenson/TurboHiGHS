//! Arrays that are read and written without a check of the place: used by the node LP kernel and other hot loops.
//!
//! A hot loop takes its arrays as `Sure` once, in an `unsafe` block whose SAFETY comment names the rules below that
//! keep its places inside. Indexing looks the same afterwards. A build with debug assertions checks every place, and the
//! tests and the recordings run in one.
//!
//! What holds between any two calls of the kernel, and who sees to it:
//! - F (factor): `refactor()` and `update_factor()` write the lists. Each position in li, ui, lri, uri, lrows, SL, SU,
//!   er, ei, eri is active, below na, and na < CAP. Those in si are homes, from CAP to CAP + m - 1. Those in sc are
//!   below k0. The starts ls, us, lrs, urs, ss, se, es, ers ascend and end inside their lists. index and value lists
//!   have one length
//! - V (vectors): `Sheet::fit()` gives a vector CAP + m values, and `ix` and `touched` more places than an operation
//!   can list
//! - R (rows): `load()` checks each row index of the LP as it counts them, and builds ri, rs, c2r, r2c. `Rows::shift()`
//!   only swaps entries of one row. ri has columns below n, and three entries more than are used
//! - P (positions): `make_room()` gives the arrays by position CAP + m entries and those by variable N. `pos` has
//!   positions below CAP + m, tj variables below N, nbl columns below n
//! - B (bits): there is a bit for each position below CAP, in whole words
//!
//! Outside the kernel, the SAFETY comments where a `Sure` is made name their own rules.
//!
//! The compiler doesn't hold anyone to these rules: some of the arrays are `pub` fields, which safe code of the crate
//! can change. The suite and whole solves in a build with debug assertions are the check.
#![allow(unsafe_code)]

use std::marker::PhantomData;
use std::ops::{Index, IndexMut, Range};

use crate::mip::highs_node_index::Key;

/// The entries of an array by index of type `K`
pub struct Sure<'a, K, T> {
    entries: &'a [T],
    key: PhantomData<fn(K)>,
}
impl<K, T> Clone for Sure<'_, K, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<K, T> Copy for Sure<'_, K, T> {}
/// The same to write to
pub struct SureMut<'a, K, T> {
    entries: &'a mut [T],
    key: PhantomData<fn(K)>,
}

impl<'a, K, T> Sure<'a, K, T> {
    /// # Safety
    /// Every index that this is asked for is below the length of `entries`, and every range inside
    #[inline(always)]
    pub const unsafe fn new(entries: &'a [T]) -> Self {
        Sure { entries, key: PhantomData }
    }
    #[inline(always)]
    pub fn part(self, part: Range<usize>) -> &'a [T] {
        debug_assert!(part.start <= part.end && part.end <= self.entries.len());
        // SAFETY: new() was promised that the range is inside
        unsafe { self.entries.get_unchecked(part) }
    }
}
impl<'a, K, T> SureMut<'a, K, T> {
    /// # Safety
    /// As for `Sure::new`
    #[inline(always)]
    pub const unsafe fn new(entries: &'a mut [T]) -> Self {
        SureMut { entries, key: PhantomData }
    }
    #[inline(always)]
    pub fn part(&mut self, part: Range<usize>) -> &mut [T] {
        debug_assert!(part.start <= part.end && part.end <= self.entries.len());
        // SAFETY: new() was promised that the range is inside
        unsafe { self.entries.get_unchecked_mut(part) }
    }
}
impl<K, T> SureMut<'_, K, T> {
    /// to read for a while
    #[inline(always)]
    pub fn read(&self) -> Sure<'_, K, T> {
        Sure { entries: self.entries, key: PhantomData }
    }
}
impl<K: Key, T> Index<K> for Sure<'_, K, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, k: K) -> &T {
        debug_assert!(k.at() < self.entries.len());
        // SAFETY: new() was promised that the index is inside
        unsafe { self.entries.get_unchecked(k.at()) }
    }
}
impl<K: Key, T> Index<K> for SureMut<'_, K, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, k: K) -> &T {
        debug_assert!(k.at() < self.entries.len());
        // SAFETY: new() was promised that the index is inside
        unsafe { self.entries.get_unchecked(k.at()) }
    }
}
impl<K: Key, T> IndexMut<K> for SureMut<'_, K, T> {
    #[inline(always)]
    fn index_mut(&mut self, k: K) -> &mut T {
        debug_assert!(k.at() < self.entries.len());
        // SAFETY: new() was promised that the index is inside
        unsafe { self.entries.get_unchecked_mut(k.at()) }
    }
}
impl SureMut<'_, usize, u64> {
    /// Sets bit s
    #[inline(always)]
    pub fn set(&mut self, s: usize) {
        self[s >> 6] |= 1 << (s & 63);
    }
}

/// Places and values that lie side by side in two arrays
#[derive(Clone, Copy)]
pub struct Pairs<'a, K> {
    index: Sure<'a, usize, K>,
    value: Sure<'a, usize, f64>,
}
impl<'a, K: Copy> Pairs<'a, K> {
    /// # Safety
    /// Every range that this is asked for is inside both arrays
    #[inline(always)]
    pub const unsafe fn new(index: &'a [K], value: &'a [f64]) -> Self {
        // SAFETY: as promised to this function
        unsafe { Pairs { index: Sure::new(index), value: Sure::new(value) } }
    }
    #[inline(always)]
    pub fn part(self, part: Range<usize>) -> impl DoubleEndedIterator<Item = (K, f64)> + ExactSizeIterator + 'a {
        self.index.part(part.clone()).iter().copied().zip(self.value.part(part).iter().copied())
    }
    /// the same in whole fours, and what is left
    #[inline(always)]
    pub fn fours(
        self,
        part: Range<usize>,
    ) -> (impl Iterator<Item = (&'a [K; 4], &'a [f64; 4])>, impl Iterator<Item = (K, f64)> + 'a) {
        let (index, last) = self.index.part(part.clone()).as_chunks::<4>();
        let (value, last_value) = self.value.part(part).as_chunks::<4>();
        (index.iter().zip(value), last.iter().copied().zip(last_value.iter().copied()))
    }
}
