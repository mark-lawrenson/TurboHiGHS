//! Port of `highs/simplex/HSimplexNlaFreeze.cpp`.
use crate::simplex::h_simplex_nla::SimplexIterate;

impl SimplexIterate {
    pub fn clear(&mut self) {
        self.valid_ = false;
        self.basis_.clear();
        self.invert_.clear();
        self.dual_edge_weight_.clear();
        self.update_count_ = 0;
        self.has_fresh_invert_ = false;
        self.multi_ = false;
    }
}
