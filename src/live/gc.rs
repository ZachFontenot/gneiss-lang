//! Reachability across heap objects, code, revisions, and source snapshots.
use super::{
    obstacles::retaining_values, CandidateId, CandidateStatus, Condition, GenId, Generation,
    LiveSession, PathStep, RetainingPath,
};
use crate::{
    core::ir::DefId,
    vm::{
        bytecode::{CodeId, RevisionId},
        heap::{GcId, Object, Value},
    },
};
use std::{collections::BTreeSet, rc::Rc};
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RetentionReason {
    ActiveGeneration {
        gen: GenId,
        def_id: DefId,
    },
    PinnedGeneration {
        gen: GenId,
        def_id: DefId,
    },
    ActiveFrame {
        code_id: CodeId,
    },
    LiveClosure {
        root: String,
        path: RetainingPath,
        gc_id: GcId,
        code_id: CodeId,
    },
    LiveConstant {
        def_id: DefId,
        gc_id: GcId,
        code_id: CodeId,
    },
    LiveRootOrigin {
        root: String,
    },
    Candidate {
        candidate: CandidateId,
    },
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    pub heap_freed: usize,
    pub revisions_freed: usize,
    pub code_chunks_freed: usize,
    pub snapshots_freed: usize,
    pub live_revisions: usize,
    pub live_code_chunks: usize,
    pub live_snapshots: usize,
}
impl LiveSession {
    /// Pin the current immutable generation until explicitly released.
    pub fn pin_generation(&mut self) -> GenId {
        let id = self.active_gen.id;
        self.pinned_generations.insert(id, self.active_gen.clone());
        // Automatic VM collection must also preserve pinned constants.
        self.refresh_gc_roots();
        id
    }
    pub fn unpin_generation(&mut self, id: GenId) -> Option<Rc<Generation>> {
        let generation = self.pinned_generations.remove(&id);
        self.refresh_gc_roots();
        generation
    }
    pub(super) fn refresh_gc_roots(&mut self) {
        self.vm.set_live_roots(self.retained_values());
    }
    pub fn why_live(&self, revision: RevisionId) -> Vec<RetentionReason> {
        let mut reasons = Vec::new();
        for (def_id, id) in &self.active_gen.revisions {
            if *id == revision {
                reasons.push(RetentionReason::ActiveGeneration {
                    gen: self.active_gen.id,
                    def_id: def_id.clone(),
                });
            }
        }
        for gen in self.pinned_generations.values() {
            for (def_id, id) in &gen.revisions {
                if *id == revision {
                    reasons.push(RetentionReason::PinnedGeneration {
                        gen: gen.id,
                        def_id: def_id.clone(),
                    });
                }
            }
        }
        for code_id in self.vm.active_frame_codes() {
            if self.vm.code_store.get(code_id).meta.revision == revision {
                reasons.push(RetentionReason::ActiveFrame { code_id });
            }
        }
        for (name, root) in &self.roots {
            let reachable = retaining_values(
                self,
                root.value,
                RetainingPath(vec![PathStep::Root(name.clone())]),
            );
            for (index, value) in reachable.iter() {
                if let Value::Heap(gc_id) = value {
                    for code_id in self.closure_codes(gc_id) {
                        if self.vm.code_store.get(code_id).meta.revision == revision {
                            reasons.push(RetentionReason::LiveClosure {
                                root: name.clone(),
                                path: reachable.path(index),
                                gc_id,
                                code_id,
                            });
                        }
                    }
                }
            }
            if root.origin_revision == Some(revision) {
                reasons.push(RetentionReason::LiveRootOrigin { root: name.clone() });
            }
        }
        for gen in std::iter::once(&self.active_gen).chain(self.pinned_generations.values()) {
            for (gid, value) in &gen.constants {
                let def_id = &gen.table.names[gid.0 as usize];
                let reachable = retaining_values(self, *value, RetainingPath(vec![]));
                for (_, value) in reachable.iter() {
                    if let Value::Heap(gc_id) = value {
                        for code_id in self.closure_codes(gc_id) {
                            if self.vm.code_store.get(code_id).meta.revision == revision {
                                let reason = RetentionReason::LiveConstant {
                                    def_id: def_id.clone(),
                                    gc_id,
                                    code_id,
                                };
                                if !reasons.contains(&reason) {
                                    reasons.push(reason);
                                }
                            }
                        }
                    }
                }
            }
        }
        for candidate in self.candidates.values() {
            let retains_revision = candidate.conditions.iter().any(|condition| {
                matches!(condition, Condition::LiveClosureObstacle { revision: id, .. } if *id == revision)
            });
            if matches!(
                candidate.status,
                CandidateStatus::Open | CandidateStatus::Shelved
            ) && retains_revision
            {
                reasons.push(RetentionReason::Candidate {
                    candidate: candidate.id,
                });
            }
        }
        reasons
    }
    fn closure_codes(&self, gc_id: GcId) -> Vec<CodeId> {
        match self.vm.heap.get_opt(gc_id) {
            Some(Object::Closure { code, multi, .. }) => std::iter::once(*code)
                .chain(multi.map(|(_, code)| code))
                .map(|code| CodeId(code as u32))
                .collect(),
            _ => vec![],
        }
    }
    pub fn gc_revisions(&mut self) -> ReclaimReport {
        self.refresh_gc_roots();
        let roots: Vec<_> = self.retained_values();
        let heap_freed = self.vm.collect(&roots);
        let mut revisions: BTreeSet<_> = self
            .active_gen
            .revisions
            .values()
            .copied()
            .chain(
                self.pinned_generations
                    .values()
                    .flat_map(|gen| gen.revisions.values().copied()),
            )
            .chain(self.roots.values().filter_map(|r| r.origin_revision))
            .collect();
        for candidate in self.candidates.values() {
            if matches!(
                candidate.status,
                CandidateStatus::Open | CandidateStatus::Shelved
            ) {
                for condition in &candidate.conditions {
                    if let Condition::LiveClosureObstacle { revision, .. } = condition {
                        revisions.insert(*revision);
                    }
                }
            }
        }
        let mut codes: BTreeSet<_> = self
            .vm
            .active_frame_codes()
            .into_iter()
            .chain(self.vm.function_entry_codes())
            .collect();
        for id in self.vm.heap.live_ids() {
            codes.extend(self.closure_codes(id));
        }
        for code in &codes {
            if let Some(chunk) = self.vm.code_store.get_opt(*code) {
                revisions.insert(chunk.meta.revision);
            }
        }
        for revision in &revisions {
            if let Some(revision) = self.revisions.get(revision) {
                codes.extend(revision.code_ids.iter().copied());
            }
        }
        let old_revisions = self.revisions.len();
        self.revisions.retain(|id, _| revisions.contains(id));
        let mut code_chunks_freed = 0;
        for id in self.vm.code_store.live_ids() {
            if !codes.contains(&id) {
                self.vm.code_store.free(id);
                code_chunks_freed += 1;
            }
        }
        let snapshots: BTreeSet<_> = self
            .revisions
            .values()
            .map(|revision| revision.snapshot)
            .chain(self.active_snapshot)
            .collect();
        let old_snapshots = self.snapshots.len();
        self.snapshots.retain(|id, _| snapshots.contains(id));
        ReclaimReport {
            heap_freed,
            revisions_freed: old_revisions - self.revisions.len(),
            code_chunks_freed,
            snapshots_freed: old_snapshots - self.snapshots.len(),
            live_revisions: self.revisions.len(),
            live_code_chunks: self.vm.code_store.live(),
            live_snapshots: self.snapshots.len(),
        }
    }
}
