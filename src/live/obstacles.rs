//! Deterministic shortest retaining paths through the live heap.
use super::{
    repair::{Condition, ObstacleTarget, PathStep, RetainingPath},
    store::compatible_schemes,
    LiveSession,
};
use crate::{
    core::ir::{CoreType, DefId, DepRef, TypeId, TypeScheme},
    vm::{
        bytecode::CodeId,
        heap::{Object, Value},
    },
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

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
        for (value, path) in retaining_values(session, root.value, root_path.clone()) {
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
                            root: name.clone(), path, gc_id: None, revision: *revision,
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
                                path: path.clone(),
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
                            path: path.clone(),
                            gc_id: Some(gc_id),
                            old_type_id: ctor.ty,
                            type_name: type_name(ctor.ty),
                        });
                    }
                }
                Object::Vector(_) | Object::Prim { .. } | Object::IntMap(_) | Object::StrMap(_) => {
                }
                Object::String(_) => {}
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

/// One shortest path per reachable heap identity (or global), in stable BFS order.
/// All consumers share this traversal, including cyclic closure handling.
pub(super) fn retaining_values(
    session: &LiveSession,
    value: Value,
    path: RetainingPath,
) -> Vec<(Value, RetainingPath)> {
    let mut pending = VecDeque::from([(value, path)]);
    let mut visited = BTreeSet::new();
    let mut globals = BTreeSet::new();
    let mut result = Vec::new();
    while let Some((value, path)) = pending.pop_front() {
        let object = match value {
            Value::Heap(id) if visited.insert(id) => session.vm.heap.get_opt(id),
            Value::Global(id) if globals.insert(id) => None,
            Value::Heap(_) | Value::Global(_) => continue,
            _ => None,
        };
        result.push((value, path.clone()));
        let mut enqueue = |value, step| {
            let mut next = path.clone();
            next.0.push(step);
            pending.push_back((value, next));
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
            Some(Object::String(_)) | None => {}
        }
    }
    result
}
