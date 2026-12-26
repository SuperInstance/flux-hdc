//! TUTOR-style hyperdimensional constraint matcher.

use crate::{hamming_similarity, majority_bundle, Hypervector, OperationError};
use thiserror::Error;

/// Error type for matcher operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MatcherError {
    /// No concepts stored in matcher.
    #[error("matcher contains no concepts")]
    NoConcepts,
    /// Top-k value is 0.
    #[error("top-k must be greater than 0")]
    InvalidTopK,
    /// A hypervector operation failed.
    #[error("hypervector operation failed: {0}")]
    OperationFailed(#[from] OperationError),
}

fn bit_counts(hv: &Hypervector) -> Vec<u64> {
    (0..Hypervector::BITS)
        .map(|b| hv.0[b / 64] >> (b % 64) & 1)
        .collect()
}

/// A fixed pseudo-random word (SplitMix64) that decides tied bits, so that ties
/// fall to one and to zero about equally often.
fn tie_word(i: usize) -> u64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// TUTOR-style hyperdimensional classifier/matcher.
/// Stores concepts as hypervectors (bundles of training examples) and matches queries
/// using Hamming similarity.
#[derive(Debug, Clone, Default)]
pub struct TUTORConstraintMatcher<K: Clone + PartialEq> {
    concepts: Vec<(K, Hypervector)>,
    /// For concepts built from examples: how many examples had each bit set,
    /// and the number of examples. Same order as `concepts`.
    counts: Vec<Option<(Vec<u64>, u64)>>,
}

impl<K: Clone + PartialEq> TUTORConstraintMatcher<K> {
    /// Create a new empty matcher.
    #[inline]
    pub fn new() -> Self {
        Self {
            concepts: Vec::new(),
            counts: Vec::new(),
        }
    }

    /// Add or update a concept with a pre-bundled hypervector.
    #[inline]
    pub fn add_concept(&mut self, id: K, hv: Hypervector) {
        if let Some((_, existing_hv)) = self.concepts.iter_mut().find(|(cid, _)| cid == &id) {
            *existing_hv = hv;
        } else {
            self.concepts.push((id.clone(), hv));
            self.counts.push(None);
            return;
        }
        if let Some(i) = self.position(&id) {
            self.counts[i] = None;
        }
    }

    fn position(&self, id: &K) -> Option<usize> {
        self.concepts.iter().position(|(cid, _)| cid == id)
    }

    /// Add an example to an existing concept (or create a new concept).
    /// Updates the concept's hypervector to be the majority bundle of all existing examples
    /// and the new example.
    pub fn add_example(&mut self, id: K, example_hv: Hypervector) {
        let i = match self.position(&id) {
            Some(i) => i,
            None => {
                self.concepts.push((id, example_hv));
                self.counts.push(None);
                let i = self.concepts.len() - 1;
                self.counts[i] = Some((bit_counts(&example_hv), 1));
                return;
            }
        };
        // a concept set with `add_concept` counts as one example
        let first = self.concepts[i].1;
        let (counts, n) = self.counts[i].get_or_insert_with(|| (bit_counts(&first), 1));
        for (c, b) in counts.iter_mut().zip(bit_counts(&example_hv)) {
            *c += b;
        }
        *n += 1;
        let mut words = [0u64; Hypervector::LEN];
        for (bit, &c) in counts.iter().enumerate() {
            let tie = 2 * c == *n && tie_word(bit / 64) >> (bit % 64) & 1 == 1;
            if 2 * c > *n || tie {
                words[bit / 64] |= 1 << (bit % 64);
            }
        }
        self.concepts[i].1 = Hypervector::new(words);
    }

    /// Bundle all stored concepts into a single hypervector.
    /// Useful for compact storage or multi-concept queries.
    pub fn bundle_all(&self) -> Result<Hypervector, MatcherError> {
        if self.concepts.is_empty() {
            return Err(MatcherError::NoConcepts);
        }
        let hvs: Vec<Hypervector> = self.concepts.iter().map(|(_, hv)| *hv).collect();
        Ok(majority_bundle(&hvs)?)
    }

    /// Query the matcher for the top-k most similar concepts.
    /// Returns a vector of (concept_id, similarity) sorted by similarity descending.
    pub fn query(
        &self,
        query_hv: &Hypervector,
        top_k: usize,
    ) -> Result<Vec<(K, f64)>, MatcherError> {
        if self.concepts.is_empty() {
            return Err(MatcherError::NoConcepts);
        }
        if top_k == 0 {
            return Err(MatcherError::InvalidTopK);
        }

        // Calculate similarities
        let mut scores: Vec<(K, f64)> = self
            .concepts
            .iter()
            .map(|(id, hv)| (id.clone(), hamming_similarity(query_hv, hv)))
            .collect();

        // Sort by similarity descending
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));

        // Take top-k
        Ok(scores.into_iter().take(top_k).collect())
    }

    /// Get the number of stored concepts.
    #[inline]
    pub fn len(&self) -> usize {
        self.concepts.len()
    }

    /// Check if the matcher is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.concepts.is_empty()
    }
}
