use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterminismReport {
    pub seeds_checked: usize,
    pub identical: bool,
    pub divergent_seeds: Vec<u64>,
    pub canonical_hash: String,
}

pub struct DeterminismSentinel {
    pub seeds: Vec<u64>,
}

impl DeterminismSentinel {
    pub fn new() -> Self {
        Self { seeds: vec![0, 1, 2, 3, 4] }
    }

    /// Run the same parse function across all seeds.
    /// `parse_fn` receives a PYTHONHASHSEED value and returns a canonical hash string.
    pub fn check<F>(&self, mut parse_fn: F) -> DeterminismReport
    where
        F: FnMut(u64) -> String,
    {
        let mut results: HashMap<u64, String> = HashMap::new();
        for &seed in &self.seeds {
            results.insert(seed, parse_fn(seed));
        }
        let canonical = results.get(&self.seeds[0]).cloned().unwrap_or_default();
        let mut divergent = Vec::new();
        for &seed in &self.seeds[1..] {
            if results.get(&seed) != Some(&canonical) {
                divergent.push(seed);
            }
        }
        DeterminismReport {
            seeds_checked: self.seeds.len(),
            identical: divergent.is_empty(),
            divergent_seeds: divergent,
            canonical_hash: canonical,
        }
    }
}

impl Default for DeterminismSentinel {
    fn default() -> Self { Self::new() }
}
