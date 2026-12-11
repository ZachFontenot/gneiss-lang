//! Content-addressed verdict cache for cached pure live tests.
//!
//! A [`TestKey`] is the deterministic hash of a test definition's own
//! `RevisionId` plus the transitive `RevisionId`s and `TypeId`s of every
//! definition it depends on. `RevisionId` already hashes canonical Core, so a
//! key changes exactly when the test's observable behavior can change:
//! comments, whitespace, and source spans never do.
use crate::{
    core::ir::*,
    span::Span,
    vm::bytecode::RevisionId,
};
use std::collections::{BTreeMap, BTreeSet};

/// Bounded cache capacity from `fast-recheck-contract.md` §4.4.
pub const DEFAULT_TEST_CACHE_CAPACITY: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TestKey(pub u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TestVerdict {
    Pass {
        elapsed_us: u64,
    },
    Fail {
        reason: String,
        span: Option<Span>,
        elapsed_us: u64,
    },
}
impl TestVerdict {
    pub fn elapsed_us(&self) -> u64 {
        match self {
            Self::Pass { elapsed_us } | Self::Fail { elapsed_us, .. } => *elapsed_us,
        }
    }

    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Pass { .. } => None,
            Self::Fail { reason, .. } => Some(reason),
        }
    }

    pub fn span(&self) -> Option<Span> {
        match self {
            Self::Pass { .. } => None,
            Self::Fail { span, .. } => *span,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestStatus {
    Pass,
    Fail,
}
impl TestStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestResult {
    pub name: String,
    pub module: String,
    pub status: TestStatus,
    pub cached: bool,
    pub elapsed_us: u64,
    pub reason: Option<String>,
    pub span: Option<Span>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TestRunReport {
    pub passed: usize,
    pub failed: usize,
    pub cached: usize,
    pub executed: usize,
    pub elapsed_ms: u64,
    pub tests: Vec<TestResult>,
}

#[derive(Clone, Debug)]
struct CachedVerdict {
    verdict: TestVerdict,
    last_used: u64,
    inserted: u64,
}

/// A deterministic LRU map from [`TestKey`] to [`TestVerdict`].
///
/// Eviction is least-recently-used with insertion order as the tie-break, so
/// repeated runs over the same sequence produce the same retained entries.
#[derive(Clone, Debug)]
pub struct TestVerdictCache {
    capacity: usize,
    entries: BTreeMap<TestKey, CachedVerdict>,
    clock: u64,
    last_seen: BTreeSet<TestKey>,
    last_affected: usize,
}
impl Default for TestVerdictCache {
    fn default() -> Self {
        Self::new()
    }
}
impl TestVerdictCache {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_TEST_CACHE_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: BTreeMap::new(),
            clock: 1,
            last_seen: BTreeSet::new(),
            last_affected: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn contains(&self, key: TestKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Look up a verdict, refreshing its recency on a hit.
    pub fn lookup(&mut self, key: TestKey) -> Option<TestVerdict> {
        let clock = self.next_clock();
        let entry = self.entries.get_mut(&key)?;
        entry.last_used = clock;
        Some(entry.verdict.clone())
    }

    /// Insert or refresh a verdict, evicting the least-recently-used entry when
    /// the cache is at capacity.
    pub fn insert(&mut self, key: TestKey, verdict: TestVerdict) {
        let clock = self.next_clock();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.verdict = verdict;
            entry.last_used = clock;
            return;
        }
        if self.entries.len() >= self.capacity {
            self.evict_one();
        }
        self.entries.insert(
            key,
            CachedVerdict {
                verdict,
                last_used: clock,
                inserted: clock,
            },
        );
    }

    fn next_clock(&mut self) -> u64 {
        let now = self.clock;
        self.clock = self.clock.wrapping_add(1);
        now
    }

    fn evict_one(&mut self) {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(key, entry)| (entry.last_used, entry.inserted, **key))
            .map(|(key, _)| *key);
        if let Some(key) = victim {
            self.entries.remove(&key);
        }
    }

    pub fn last_seen_keys(&self) -> &BTreeSet<TestKey> {
        &self.last_seen
    }

    /// Tests affected by the current generation: keys that are new to the cache
    /// or were not present in the previous generation.
    pub fn affected_count(&self, keys: &[TestKey]) -> usize {
        keys.iter()
            .filter(|key| !self.entries.contains_key(key) || !self.last_seen.contains(key))
            .count()
    }

    /// Record the test keys observed for a newly published generation.
    pub fn note_generation(&mut self, keys: &[TestKey], affected: usize) {
        self.last_seen = keys.iter().copied().collect();
        self.last_affected = affected;
    }

    pub fn last_affected(&self) -> usize {
        self.last_affected
    }
}

/// Split `"<module>.$test.<name>"` into its module and test name.
pub fn test_name_parts(id: &DefId) -> Option<(&str, &str)> {
    let (module, name) = id.0.split_once(".$test.")?;
    if module.is_empty() || name.is_empty() || name.contains('.') {
        return None;
    }
    Some((module, name))
}

fn is_unit_to_bool(scheme: &TypeScheme) -> bool {
    scheme.vars.is_empty()
        && matches!(
            &scheme.body,
            CoreType::Fun(param, result)
                if **param == CoreType::Prim(PrimType::Unit)
                    && **result == CoreType::Prim(PrimType::Bool)
        )
}

/// A test definition by the §4.2 convention and canonical `Unit -> Bool` scheme.
pub fn is_test_def(def: &CoreDef) -> bool {
    test_name_parts(&def.id).is_some() && is_unit_to_bool(&def.scheme)
}

fn mix(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

fn mix_number(hash: &mut u64, tag: &[u8], value: u64) {
    mix(hash, tag);
    mix(hash, &value.to_be_bytes());
}

/// Build the `DefId -> &CoreDef` index used to walk transitive test
/// dependencies. Callers that hash many tests should build this once.
pub fn def_index(program: &CoreProgram) -> BTreeMap<&str, &CoreDef> {
    program
        .defs
        .iter()
        .map(|def| (def.id.0.as_str(), def))
        .collect()
}

/// Deterministic content address for a test definition.
///
/// The key hashes, in order: the test's own revision, every sorted transitive
/// dependency revision, and every sorted transitive nominal `TypeId`.
pub fn compute_test_key(
    def: &CoreDef,
    program: &CoreProgram,
    revisions: &BTreeMap<DefId, RevisionId>,
) -> TestKey {
    compute_test_key_with_index(def, &def_index(program), revisions)
}

/// Shared implementation that reuses a prebuilt `DefId -> &CoreDef` index so a
/// full suite of tests builds the index once (`O(V + E)`) rather than once per
/// test (`O(T * V)`).
pub fn compute_test_key_with_index(
    def: &CoreDef,
    defs: &BTreeMap<&str, &CoreDef>,
    revisions: &BTreeMap<DefId, RevisionId>,
) -> TestKey {
    let mut visited = BTreeSet::new();
    let mut pending = vec![def.id.clone()];
    let mut type_ids = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !visited.insert(id.clone()) {
            continue;
        }
        let Some(current) = defs.get(id.0.as_str()) else {
            continue;
        };
        for dep in &current.deps {
            match dep {
                DepRef::Def { id, .. } => pending.push(id.clone()),
                DepRef::Type { id } => {
                    type_ids.insert(*id);
                }
            }
        }
    }
    let mut dep_revisions: Vec<RevisionId> = visited
        .iter()
        .filter(|id| **id != def.id)
        .filter_map(|id| revisions.get(id).copied())
        .collect();
    dep_revisions.sort();

    let mut hash = 0xcbf29ce484222325;
    let own = revisions.get(&def.id).copied().unwrap_or(RevisionId(0));
    mix_number(&mut hash, b"revision:", own.0);
    for revision in dep_revisions {
        mix_number(&mut hash, b"def:", revision.0);
    }
    for id in type_ids {
        mix_number(&mut hash, b"type:", id.0);
    }
    TestKey(hash)
}
