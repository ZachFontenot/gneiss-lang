//! Deterministic shortest retaining paths through the live heap.
use super::{store::compatible_schemes, LiveSession};
use crate::{
    core::ir::{CoreType, DefId, DepRef, TypeId, TypeScheme},
    diag::Diagnostic,
    span::Span,
    vm::{
        bytecode::{CodeId, RevisionId},
        heap::{GcId, Object, Value},
    },
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateId(pub u64);
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathStep {
    Root(String),
    VecIndex(usize),
    AdtField { ctor: String, field: usize },
    ClosureCapture { index: usize, name: String },
    CtorArg(usize),
    PrimArg(usize),
    IntMapValue(i64),
    StrMapValue(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainingPath(pub Vec<PathStep>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObstacleTarget {
    Def(DefId),
    Type(TypeId),
}
#[derive(Clone, Debug)]
pub enum Condition {
    CompileError {
        diagnostic: Diagnostic,
    },
    IncompatibleCaller {
        def_id: DefId,
        changed_target: DefId,
        expected_scheme: TypeScheme,
        actual_scheme: Option<TypeScheme>,
        span: Span,
    },
    LiveClosureObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        revision: RevisionId,
        def_id: Option<DefId>,
        changed_target: ObstacleTarget,
        reason: String,
    },
    LiveValueObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        old_type_id: TypeId,
        type_name: String,
    },
}

fn removed_types(ty: &CoreType, types: &BTreeSet<TypeId>, out: &mut BTreeSet<TypeId>) {
    match ty {
        CoreType::Adt(id, args) => {
            if !types.contains(id) {
                out.insert(*id);
            }
            for arg in args {
                removed_types(arg, types, out);
            }
        }
        CoreType::Vec(t) | CoreType::IntMap(t) | CoreType::StrMap(t) => {
            removed_types(t, types, out)
        }
        CoreType::Fun(a, b) => {
            removed_types(a, types, out);
            removed_types(b, types, out);
        }
        CoreType::Var(_) | CoreType::Prim(_) => {}
    }
}

pub(super) fn scan(
    session: &LiveSession,
    schemes: &BTreeMap<DefId, TypeScheme>,
    types: &BTreeSet<TypeId>,
    skipped: &BTreeSet<String>,
) -> Vec<Condition> {
    let mut conditions = Vec::new();
    let type_name = |id: TypeId| {
        session
            .active_gen
            .types
            .get(&id)
            .map_or_else(|| format!("type {}", id.0), |ty| ty.name.clone())
    };
    for (name, root) in &session.roots {
        if skipped.contains(name) {
            continue;
        }
        let root_path = RetainingPath(vec![PathStep::Root(name.clone())]);
        let mut reported_types = BTreeSet::new();
        let reachable = retaining_values(session, root.value, root_path.clone());
        for (index, value) in reachable.iter() {
            let gc_id = match value {
                Value::Global(gid) => {
                    let id = &session.active_gen.table.names[gid.0 as usize];
                    let Some(revision) = session.active_gen.revisions.get(id) else {
                        continue;
                    };
                    let old = &session.revisions[revision].scheme;
                    if schemes
                        .get(id)
                        .is_none_or(|new| !compatible_schemes(old, new))
                    {
                        conditions.push(Condition::LiveClosureObstacle {
                            root: name.clone(), path: reachable.path(index), gc_id: None, revision: *revision,
                            def_id: Some(id.clone()), changed_target: ObstacleTarget::Def(id.clone()),
                            reason: format!("incompatible live root {name}: global {} was removed or changed type", id.0),
                        });
                    }
                    continue;
                }
                Value::Heap(id) => id,
                _ => continue,
            };
            match session.vm.heap.get(gc_id) {
                Object::Closure { code, multi, .. } => {
                    let mut revisions = BTreeSet::new();
                    for code in std::iter::once(*code).chain(multi.map(|(_, code)| code)) {
                        let meta = &session.vm.code_store.get(CodeId(code as u32)).meta;
                        if !revisions.insert(meta.revision) {
                            continue;
                        }
                        let Some(revision) = session.revisions.get(&meta.revision) else {
                            continue;
                        };
                        for dep in &revision.deps {
                            let (changed_target, reason) = match dep {
                                DepRef::Def { id, expected_scheme } if schemes.get(id)
                                    .is_none_or(|actual| !compatible_schemes(expected_scheme, actual)) => (
                                        ObstacleTarget::Def(id.clone()),
                                        format!("incompatible live root {name}: closure depends on removed or incompatible definition {}", id.0),
                                    ),
                                DepRef::Type { id } if !types.contains(id) => {
                                    reported_types.insert(*id);
                                    (ObstacleTarget::Type(*id), format!("incompatible live root {name}: closure depends on removed type {}", type_name(*id)))
                                }
                                _ => continue,
                            };
                            conditions.push(Condition::LiveClosureObstacle {
                                root: name.clone(),
                                path: reachable.path(index),
                                gc_id: Some(gc_id),
                                revision: meta.revision,
                                def_id: meta.def_id.clone(),
                                changed_target,
                                reason,
                            });
                        }
                    }
                }
                Object::Adt(ctor, _) | Object::Ctor { ctor, .. } => {
                    if !types.contains(&ctor.ty) {
                        reported_types.insert(ctor.ty);
                        conditions.push(Condition::LiveValueObstacle {
                            root: name.clone(),
                            path: reachable.path(index),
                            gc_id: Some(gc_id),
                            old_type_id: ctor.ty,
                            type_name: type_name(ctor.ty),
                        });
                    }
                }
                Object::Vector(_) | Object::Prim { .. } | Object::IntMap(_) | Object::StrMap(_) => {
                }
                Object::String(_) | Object::Bytes { .. } => {}
            }
        }
        // Empty containers and phantom type parameters have no concrete ADT
        // node. Preserve their nominal obligations without hiding nested paths.
        let mut root_types = BTreeSet::new();
        removed_types(&root.ty, types, &mut root_types);
        for old_type_id in root_types.difference(&reported_types) {
            let gc_id = match root.value {
                Value::Heap(id) => Some(id),
                _ => None,
            };
            if let Some(Object::Closure { code, .. }) = gc_id.map(|id| session.vm.heap.get(id)) {
                let meta = &session.vm.code_store.get(CodeId(*code as u32)).meta;
                conditions.push(Condition::LiveClosureObstacle {
                    root: name.clone(), path: root_path.clone(), gc_id,
                    revision: meta.revision, def_id: meta.def_id.clone(),
                    changed_target: ObstacleTarget::Type(*old_type_id),
                    reason: format!("incompatible live root {name}: retained function type references removed type {}", type_name(*old_type_id)),
                });
            } else {
                conditions.push(Condition::LiveValueObstacle {
                    root: name.clone(),
                    path: root_path.clone(),
                    gc_id,
                    old_type_id: *old_type_id,
                    type_name: type_name(*old_type_id),
                });
            }
        }
    }
    conditions
}

/// Predecessors retain one shortest path per identity without copying prefixes.
pub(super) struct RetainingValues {
    nodes: Vec<(Value, Option<(usize, PathStep)>)>,
    root_path: RetainingPath,
}
impl RetainingValues {
    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, Value)> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, (value, _))| (index, *value))
    }
    pub(super) fn path(&self, mut index: usize) -> RetainingPath {
        let mut suffix = Vec::new();
        while let Some((parent, step)) = &self.nodes[index].1 {
            suffix.push(step.clone());
            index = *parent;
        }
        let mut path = self.root_path.clone();
        path.0.extend(suffix.into_iter().rev());
        path
    }
}

/// One shortest path per reachable heap identity (or global), in stable BFS order.
/// All consumers share this traversal, including cyclic closure handling.
pub(super) fn retaining_values(
    session: &LiveSession,
    value: Value,
    path: RetainingPath,
) -> RetainingValues {
    let mut pending = VecDeque::from([0]);
    let mut visited = BTreeSet::new();
    let mut globals = BTreeSet::new();
    let mut result = RetainingValues {
        nodes: vec![(value, None)],
        root_path: path,
    };
    match value {
        Value::Heap(id) => {
            visited.insert(id);
        }
        Value::Global(id) => {
            globals.insert(id);
        }
        _ => {}
    }
    while let Some(index) = pending.pop_front() {
        let object = match result.nodes[index].0 {
            Value::Heap(id) => session.vm.heap.get_opt(id),
            _ => None,
        };
        let mut enqueue = |value, step| {
            match value {
                Value::Heap(id) if !visited.insert(id) => return,
                Value::Global(id) if !globals.insert(id) => return,
                _ => {}
            }
            pending.push_back(result.nodes.len());
            result.nodes.push((value, Some((index, step))));
        };
        match object {
            Some(Object::Closure { code, env, .. }) => {
                let names = session.capture_names(CodeId(*code as u32));
                for (index, value) in env.iter().enumerate() {
                    let name = names
                        .get(index)
                        .cloned()
                        .unwrap_or_else(|| format!("capture{index}"));
                    enqueue(*value, PathStep::ClosureCapture { index, name });
                }
            }
            Some(Object::Adt(ctor, values)) => {
                let name = session
                    .active_gen
                    .types
                    .get(&ctor.ty)
                    .and_then(|ty| ty.ctors.iter().find(|decl| decl.id == *ctor))
                    .map_or_else(
                        || format!("{}:{}", ctor.ty.0, ctor.tag),
                        |decl| decl.name.clone(),
                    );
                for (field, value) in values.iter().enumerate() {
                    enqueue(
                        *value,
                        PathStep::AdtField {
                            ctor: name.clone(),
                            field,
                        },
                    );
                }
            }
            Some(Object::Ctor { args, .. }) => {
                for (i, value) in args.iter().enumerate() {
                    enqueue(*value, PathStep::CtorArg(i));
                }
            }
            Some(Object::Prim { args, .. }) => {
                for (i, value) in args.iter().enumerate() {
                    enqueue(*value, PathStep::PrimArg(i));
                }
            }
            Some(Object::Vector(values)) => {
                for (i, value) in values.iter().enumerate() {
                    enqueue(*value, PathStep::VecIndex(i));
                }
            }
            Some(Object::IntMap(map)) => {
                map.for_each(&mut |key, value| enqueue(*value, PathStep::IntMapValue(*key)))
            }
            Some(Object::StrMap(map)) => {
                map.for_each(&mut |key, value| enqueue(*value, PathStep::StrMapValue(key.clone())))
            }
            Some(Object::String(_) | Object::Bytes { .. }) | None => {}
        }
    }
    result
}
