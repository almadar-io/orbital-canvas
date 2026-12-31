//! Parsed models kept across scene builds, up to a budget: a model no scene has drawn for a while makes room for new
//! ones, so a person can look at any number of models in one page.

use super::Parsed;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Scene builds a model stays kept for after its last use, whatever the budget.
const KEEP_BUILDS: u64 = 30;
/// File bytes of all kept models before unused ones are dropped. A parsed model takes several times its file.
const BUDGET_BYTES: usize = 192 << 20;

struct Kept {
    parsed: Parsed,
    bytes: usize,
    used: AtomicU64,
}

pub(super) struct ModelStore {
    entries: HashMap<String, Kept>,
    clock: u64,
    total: usize,
    budget: usize,
}

impl Default for ModelStore {
    fn default() -> Self {
        Self::with_budget(BUDGET_BYTES)
    }
}

impl ModelStore {
    fn with_budget(budget: usize) -> Self {
        Self { entries: HashMap::new(), clock: 0, total: 0, budget }
    }

    pub(super) fn begin_build(&mut self) {
        self.clock += 1;
    }

    pub(super) fn get(&self, url: &str) -> Option<&Parsed> {
        let kept = self.entries.get(url)?;
        kept.used.store(self.clock, Ordering::Relaxed);
        Some(&kept.parsed)
    }

    /// Keeps `parsed` and answers what had to go for it, longest unused first.
    pub(super) fn insert(&mut self, url: String, parsed: Parsed, bytes: usize) -> Vec<(String, Parsed)> {
        let kept = Kept { parsed, bytes, used: AtomicU64::new(self.clock) };
        self.total += bytes;
        if let Some(before) = self.entries.insert(url, kept) {
            self.total -= before.bytes;
        }
        if self.total <= self.budget {
            return Vec::new();
        }
        let mut unused: Vec<(u64, String)> = self
            .entries
            .iter()
            .map(|(url, kept)| (kept.used.load(Ordering::Relaxed), url.clone()))
            .filter(|(used, _)| self.clock - used > KEEP_BUILDS)
            .collect();
        unused.sort_unstable();
        let mut dropped = Vec::new();
        for (_, url) in unused {
            if self.total <= self.budget {
                break;
            }
            if let Some(kept) = self.entries.remove(&url) {
                self.total -= kept.bytes;
                dropped.push((url, kept.parsed));
            }
        }
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::super::GltfError;
    use super::*;

    fn parsed() -> Parsed {
        Err(GltfError::Invalid("a stand-in".into()))
    }

    fn build(store: &mut ModelStore, times: u64) {
        (0..times).for_each(|_| store.begin_build());
    }

    fn urls(dropped: &[(String, Parsed)]) -> Vec<&str> {
        dropped.iter().map(|(url, _)| url.as_str()).collect()
    }

    #[test]
    fn many_models_one_after_another_stay_within_the_budget() {
        let mut store = ModelStore::with_budget(100);
        for i in 0..300 {
            store.insert(format!("{i}.glb"), parsed(), 30);
            build(&mut store, KEEP_BUILDS + 1);
        }
        assert!(store.total <= 100, "{}", store.total);
        assert!(store.get("299.glb").is_some());
        assert!(store.get("0.glb").is_none());
    }

    #[test]
    fn a_model_still_drawn_is_never_dropped() {
        let mut store = ModelStore::with_budget(100);
        store.insert("ground.glb".into(), parsed(), 90);
        for i in 0..5 {
            build(&mut store, KEEP_BUILDS + 1);
            assert!(store.get("ground.glb").is_some());
            store.insert(format!("{i}.glb"), parsed(), 30);
        }
        assert!(store.get("ground.glb").is_some());
        assert_eq!(store.entries.len(), 2);
    }

    #[test]
    fn the_longest_unused_goes_first_and_only_as_many_as_needed() {
        let mut store = ModelStore::with_budget(100);
        store.insert("a.glb".into(), parsed(), 40);
        build(&mut store, 1);
        store.insert("b.glb".into(), parsed(), 40);
        build(&mut store, 1);
        store.get("a.glb");
        build(&mut store, KEEP_BUILDS + 1);
        assert_eq!(urls(&store.insert("c.glb".into(), parsed(), 40)), ["b.glb"]);
    }

    #[test]
    fn under_the_budget_nothing_is_dropped() {
        let mut store = ModelStore::with_budget(100);
        store.insert("a.glb".into(), parsed(), 40);
        build(&mut store, 10 * KEEP_BUILDS);
        assert!(store.insert("b.glb".into(), parsed(), 40).is_empty());
    }
}
