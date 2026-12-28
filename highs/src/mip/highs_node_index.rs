//! The index types of the node LP kernel. The C++ has `int` for all of them.
//!
//! - `Row`: a row of the LP
//! - `Col`: a column of the LP, where a slack is not allowed
//! - `Var`: a variable: the columns first, then the slack of each row
//! - `Pos`: a position in the basis. The active ones come first, in pivot order,
//!   so that it also numbers the pivots of the factor. From CAP on each row has
//!   a home, for its own slack while that is basic
//! - `Place`: what HighsNodeLu knows of a row while it factorises: a position,
//!   or that the row is still open
//! - `OpenRow`: a row in the numbering of the part that is left for Markowitz
//!   pivots
//!
//! A number becomes an index only by `new`, and one index another only by a
//! conversion that has a name. A `Table` has one entry for each index of one
//! type, and takes no other. Offsets into lists of entries, counts and the
//! numbers of updates are plain integers.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Index, IndexMut, Range};

/// What can index a `Table`
pub trait Key: Copy {
    fn at(self) -> usize;
}

/// a plain place in a list
impl Key for usize {
    #[inline(always)]
    fn at(self) -> usize {
        self
    }
}

macro_rules! index_types {
    ($($(#[$doc:meta])* $name:ident)*) => { $(
        $(#[$doc])*
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u32);

        impl $name {
            #[inline(always)]
            pub const fn new(i: usize) -> Self {
                $name(i as u32)
            }
            #[inline(always)]
            pub const fn at(self) -> usize {
                self.0 as usize
            }
            /// the first `num`
            #[inline(always)]
            pub fn first(num: usize) -> impl DoubleEndedIterator<Item = Self> + ExactSizeIterator + Clone {
                (0..num as u32).map($name)
            }
            /// those in a range of numbers
            #[inline(always)]
            pub fn range(range: Range<usize>) -> impl DoubleEndedIterator<Item = Self> + ExactSizeIterator + Clone {
                (range.start as u32..range.end as u32).map($name)
            }
        }
        impl Key for $name {
            #[inline(always)]
            fn at(self) -> usize {
                self.0 as usize
            }
        }
    )* };
}

index_types! {
    /// a row of the LP
    Row
    /// a column of the LP
    Col
    /// a column, or the slack of a row
    Var
    /// a position in the basis
    Pos
    /// a row by its place among those that are open when Markowitz pivots begin
    OpenRow
}

impl Row {
    /// The slack of the row in an LP of n columns
    #[inline(always)]
    pub const fn slack(self, n: usize) -> Var {
        Var(n as u32 + self.0)
    }
    /// The position of the slack while it is basic in place
    #[inline(always)]
    pub const fn home(self, cap: usize) -> Pos {
        Pos(cap as u32 + self.0)
    }
}

impl Col {
    #[inline(always)]
    pub const fn var(self) -> Var {
        Var(self.0)
    }
}

impl Var {
    /// The column, unless this is a slack in an LP of n columns
    #[inline(always)]
    pub const fn col(self, n: usize) -> Option<Col> {
        if self.is_slack(n) { None } else { Some(Col(self.0)) }
    }
    #[inline(always)]
    pub const fn is_slack(self, n: usize) -> bool {
        self.0 >= n as u32
    }
    /// The row of a slack
    #[inline(always)]
    pub const fn row(self, n: usize) -> Row {
        debug_assert!(self.is_slack(n));
        Row(self.0.wrapping_sub(n as u32))
    }
}

impl Pos {
    /// Whether a row has its home here, and not an active variable
    #[inline(always)]
    pub const fn is_home(self, cap: usize) -> bool {
        self.0 >= cap as u32
    }
    /// The row at home here
    #[inline(always)]
    pub const fn home_row(self, cap: usize) -> Row {
        debug_assert!(self.is_home(cap));
        Row(self.0.wrapping_sub(cap as u32))
    }
    #[inline(always)]
    pub const fn place(self) -> Place {
        Place(self.0)
    }
}

/// The position of a row, or one of the states before it has one. All of these
/// are negative as an i32
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place(u32);

impl Place {
    /// no pivot yet (kOpen of the C++)
    pub const OPEN: Place = Place(u32::MAX);
    /// the same, and one column is left with an entry in the row (kSingle)
    pub const SINGLE: Place = Place(u32::MAX - 1);

    #[inline(always)]
    pub const fn is_open(self) -> bool {
        (self.0 as i32) < 0
    }
    /// The position of a row that has one
    #[inline(always)]
    pub const fn pos(self) -> Pos {
        debug_assert!(!self.is_open());
        Pos(self.0)
    }
    /// `pos` for loops that write before they know whether there is one. The
    /// result counts only if `is_open` is false
    #[inline(always)]
    pub const fn pos_if_any(self) -> Pos {
        Pos(self.0)
    }
    /// Whether the slack of the row is basic in place
    #[inline(always)]
    pub const fn is_home(self, cap: usize) -> bool {
        self.0 as i32 >= cap as i32
    }
    /// Whether the row has a pivot
    #[inline(always)]
    pub const fn is_active(self, cap: usize) -> bool {
        self.0 < cap as u32
    }
    #[inline(always)]
    pub const fn numbered(q: OpenRow) -> Place {
        Place(!q.0)
    }
    /// The number of an open row, once these have one
    #[inline(always)]
    pub const fn open_row(self) -> OpenRow {
        OpenRow(!self.0)
    }
}

/// The entries of `S`, a vector or a slice, by index of type `K`
pub struct By<K, S> {
    entries: S,
    key: PhantomData<fn(K)>,
}
pub type Table<K, T> = By<K, Vec<T>>;
/// a table for a loop: its length is known and it is not behind a reference
pub type Cut<'a, K, T> = By<K, &'a [T]>;
pub type CutMut<'a, K, T> = By<K, &'a mut [T]>;

impl<K, S: Default> Default for By<K, S> {
    fn default() -> Self {
        By { entries: S::default(), key: PhantomData }
    }
}
impl<K, S: Clone> Clone for By<K, S> {
    fn clone(&self) -> Self {
        By { entries: self.entries.clone(), key: PhantomData }
    }
    /// keeps the memory of a vector
    fn clone_from(&mut self, other: &Self) {
        self.entries.clone_from(&other.entries);
    }
}
impl<K: Key, T, S: Deref<Target = [T]>> Index<K> for By<K, S> {
    type Output = T;
    #[inline(always)]
    fn index(&self, k: K) -> &T {
        &self.entries[k.at()]
    }
}
impl<K: Key, T, S: DerefMut<Target = [T]>> IndexMut<K> for By<K, S> {
    #[inline(always)]
    fn index_mut(&mut self, k: K) -> &mut T {
        &mut self.entries[k.at()]
    }
}
impl<K, T, S: Deref<Target = [T]>> By<K, S> {
    /// the entries without the type of their index
    #[inline(always)]
    pub fn raw(&self) -> &[T] {
        &self.entries
    }
    #[inline(always)]
    pub fn cut(&self) -> Cut<'_, K, T> {
        By { entries: &self.entries, key: PhantomData }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
impl<K, T, S: DerefMut<Target = [T]>> By<K, S> {
    #[inline(always)]
    pub fn raw_mut(&mut self) -> &mut [T] {
        &mut self.entries
    }
    #[inline(always)]
    pub fn cut_mut(&mut self) -> CutMut<'_, K, T> {
        By { entries: &mut self.entries, key: PhantomData }
    }
}
impl<K, S> By<K, S> {
    /// A table of what has one entry for each index, in order
    #[inline(always)]
    pub const fn of(entries: S) -> Self {
        By { entries, key: PhantomData }
    }
}
impl<K, T> Table<K, T> {
    /// The vector, to change its length
    #[inline(always)]
    pub fn vec(&mut self) -> &mut Vec<T> {
        &mut self.entries
    }
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }
}

/// The entries of k in lists that lie one after the other: `start` has where
/// each begins, and in the end where the last one ends
#[inline(always)]
pub fn entries<K: Key, S: Deref<Target = [i32]>>(start: &By<K, S>, k: K) -> Range<usize> {
    let k = k.at();
    start.entries[k] as usize..start.entries[k + 1] as usize
}
