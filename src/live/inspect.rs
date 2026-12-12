//! Bounded value previews and original-revision closure provenance.
use super::{
    format_type, obstacles::retaining_values, LiveRoot, LiveSession, PathStep, RetainingPath,
};
use crate::{
    core::ir::{CoreType, CtorId, DefId, TypeId},
    span::Span,
    vm::{
        bytecode::{CodeId, Instruction, RevisionId},
        heap::{GcId, Object, Value},
        pmap::PersistentMap,
    },
};
use std::collections::BTreeSet;
fn char_literal(c: char) -> String {
    match c {
        ' ' => r"#\space".into(),
        '\n' => r"#\newline".into(),
        '\r' => r"#\return".into(),
        '\t' => r"#\tab".into(),
        c if c.is_control() || c.is_whitespace() || "()[];\"{}".contains(c) => {
            format!(r"#\u{{{:x}}}", u32::from(c))
        }
        c => format!(r"#\{c}"),
    }
}

fn map_summary<K>(
    map: &PersistentMap<K, Value>,
    mut entry: impl FnMut(&K, Value) -> String,
) -> String {
    const LIMIT: usize = 8;
    let mut parts = Vec::with_capacity(map.len().min(LIMIT));
    map.for_each(&mut |key, value| {
        if parts.len() < LIMIT {
            parts.push(entry(key, *value));
        }
    });
    if map.len() > LIMIT {
        parts.push(format!("... ({} total)", map.len()));
    }
    format!("{{{}}}", parts.join(", "))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InspectError {
    UnknownRoot(String),
    UnknownGcId(GcId),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Opaque,
    Int,
    Bool,
    Unit,
    Char,
    String,
    Bytes,
    Vector,
    Adt,
    Closure,
    PartialCtor,
    PartialPrim,
    IntMap,
    StrMap,
    Global,
}
#[derive(Clone, Debug)]
pub struct ValuePreview {
    pub kind: ValueKind,
    pub summary: String,
    pub gc_id: Option<GcId>,
}
#[derive(Clone, Debug)]
pub struct InspectedCapture {
    pub index: usize,
    pub name: String,
    pub ty: CoreType,
    pub formatted_type: String,
    pub summary: String,
    pub gc_id: Option<GcId>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosureCodeStatus {
    Current,
    PinnedOlder,
    PinnedRemoved,
    Anonymous,
}
#[derive(Clone, Debug)]
pub enum ValueDetails {
    Scalar,
    String(String),
    Bytes {
        len: usize,
        backing_len: usize,
    },
    Global {
        def_id: DefId,
        revision: RevisionId,
        span: Span,
        source_excerpt: Option<String>,
    },
    Closure {
        code_id: CodeId,
        revision: RevisionId,
        def_id: Option<DefId>,
        span: Span,
        source_excerpt: Option<String>,
        captures: Vec<InspectedCapture>,
        code_status: ClosureCodeStatus,
        active_revision: Option<RevisionId>,
        calls_globals: Vec<DefId>,
    },
    Adt {
        type_id: TypeId,
        type_name: String,
        ctor_name: String,
        fields: Vec<ValuePreview>,
    },
    Vector {
        len: usize,
        elements: Vec<ValuePreview>,
    },
    IntMap {
        len: usize,
        entries: Vec<(i64, ValuePreview)>,
    },
    StrMap {
        len: usize,
        entries: Vec<(String, ValuePreview)>,
    },
    PartialCtor {
        type_id: TypeId,
        type_name: String,
        ctor_name: String,
        arity: usize,
        args: Vec<ValuePreview>,
    },
    PartialPrim {
        name: String,
        args: Vec<ValuePreview>,
    },
}
#[derive(Clone, Debug)]
pub struct InspectedValue {
    pub kind: ValueKind,
    pub summary: String,
    pub ty: Option<CoreType>,
    pub formatted_type: Option<String>,
    pub gc_id: Option<GcId>,
    pub details: ValueDetails,
    pub retaining_paths: Vec<RetainingPath>,
    pub created_gen: Option<super::GenId>,
    pub origin_revision: Option<RevisionId>,
}
impl LiveSession {
    pub fn release_root(&mut self, name: &str) -> Result<LiveRoot, InspectError> {
        let root = self
            .roots
            .remove(name)
            .ok_or_else(|| InspectError::UnknownRoot(name.into()))?;
        self.vm.set_live_roots(self.retained_values());
        Ok(root)
    }
    pub fn inspect_root(&self, name: &str) -> Result<InspectedValue, InspectError> {
        let root = self
            .roots
            .get(name)
            .ok_or_else(|| InspectError::UnknownRoot(name.into()))?;
        let mut inspected = self.inspect_value(root.value, Some(root.ty.clone()))?;
        if let Some(ty) = &root.static_type {
            inspected.formatted_type = Some(ty.clone());
        }
        inspected.created_gen = Some(root.created_gen);
        inspected.origin_revision = root.origin_revision;
        Ok(inspected)
    }
    pub fn inspect_gc_id(&self, gc_id: GcId) -> Result<InspectedValue, InspectError> {
        self.vm
            .heap
            .get_opt(gc_id)
            .ok_or(InspectError::UnknownGcId(gc_id))?;
        let ty = self
            .roots
            .values()
            .find(|root| root.value == Value::Heap(gc_id))
            .map(|root| root.ty.clone());
        self.inspect_value(Value::Heap(gc_id), ty)
    }
    fn excerpt(&self, revision: RevisionId, span: Span) -> Option<String> {
        let revision = self.revisions.get(&revision)?;
        self.snapshots
            .get(&revision.snapshot)?
            .files
            .get(&span.file_id)?
            .text
            .get(span.start as usize..span.end as usize)
            .map(str::to_owned)
    }
    fn ctor_names(&self, ctor: CtorId) -> (String, String) {
        let ty = self.active_gen.types.get(&ctor.ty);
        (
            ty.map_or_else(|| format!("type {}", ctor.ty.0), |ty| ty.name.clone()),
            ty.and_then(|ty| ty.ctors.iter().find(|c| c.id == ctor))
                .map_or_else(
                    || format!("ctor {}", ctor.tag),
                    |c| {
                        if c.name.starts_with("@static-module/") {
                            let member = c.name.rsplit('.').next().unwrap_or(&c.name);
                            let owner =
                                ty.and_then(|ty| ty.name.rsplit_once('.').map(|(owner, _)| owner));
                            owner.map_or_else(
                                || member.to_owned(),
                                |owner| format!("{owner}.{member}"),
                            )
                        } else {
                            c.name.clone()
                        }
                    },
                ),
        )
    }
    pub(super) fn preview(&self, value: Value) -> ValuePreview {
        let (kind, gc_id) = match value {
            Value::Int(_) => (ValueKind::Int, None),
            Value::Bool(_) => (ValueKind::Bool, None),
            Value::Unit => (ValueKind::Unit, None),
            Value::Char(_) => (ValueKind::Char, None),
            Value::Global(_) => (ValueKind::Global, None),
            Value::Heap(id) => (
                match self.vm.heap.get(id) {
                    Object::String(_) => ValueKind::String,
                    Object::Bytes { .. } => ValueKind::Bytes,
                    Object::Vector(_) => ValueKind::Vector,
                    Object::Adt(..) => ValueKind::Adt,
                    Object::Closure { .. } => ValueKind::Closure,
                    Object::Ctor { .. } => ValueKind::PartialCtor,
                    Object::Prim { .. } => ValueKind::PartialPrim,
                    Object::IntMap(_) => ValueKind::IntMap,
                    Object::StrMap(_) => ValueKind::StrMap,
                    _ => ValueKind::Opaque,
                },
                Some(id),
            ),
        };
        ValuePreview {
            kind,
            gc_id,
            summary: self.summary(value, &mut BTreeSet::new(), 0),
        }
    }
    fn summary(&self, value: Value, visited: &mut BTreeSet<GcId>, depth: usize) -> String {
        if depth >= 6 {
            return "…".into();
        }
        match value {
            Value::Int(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::Unit => "()".into(),
            Value::Char(v) => char_literal(v),
            Value::Global(id) => {
                format!("<global {}>", self.active_gen.table.names[id.0 as usize].0)
            }
            Value::Heap(id) => {
                if !visited.insert(id) {
                    return format!("<cycle #{}>", id.0);
                }
                let result = match self.vm.heap.get(id) {
                    Object::String(s) => format!("{s:?}"),
                    Object::Bytes { len, .. } => format!("<bytes len {len}>"),
                    Object::Adt(ctor, fields) if fields.is_empty() => self.ctor_names(*ctor).1,
                    Object::Vector(values) | Object::Adt(_, values) => {
                        let parts: Vec<_> = values
                            .iter()
                            .take(16)
                            .map(|v| self.summary(*v, visited, depth + 1))
                            .collect();
                        let suffix = if values.len() > 16 { " …" } else { "" };
                        match self.vm.heap.get(id) {
                            Object::Adt(ctor, _) => format!(
                                "({} {}{suffix})",
                                self.ctor_names(*ctor).1,
                                parts.join(" ")
                            ),
                            _ => format!("[{}{suffix}]", parts.join(" ")),
                        }
                    }
                    Object::Closure { code, .. } => format!("<closure #{} code {code}>", id.0),
                    Object::Ctor { ctor, args, .. } => format!(
                        "<partial {} ({} args)>",
                        self.ctor_names(*ctor).1,
                        args.len()
                    ),
                    Object::Prim { op, args } => {
                        format!("<partial {} ({} args)>", op.name(), args.len())
                    }
                    Object::IntMap(map) => map_summary(map, |key, value| {
                        format!("{key} => {}", self.summary(value, visited, depth + 1))
                    }),
                    Object::StrMap(map) => map_summary(map, |key, value| {
                        format!("{key:?} => {}", self.summary(value, visited, depth + 1))
                    }),
                    handle => format!("<{}>", handle.opaque_name()),
                };
                visited.remove(&id);
                result
            }
        }
    }
    fn calls_globals(&self, code_id: CodeId) -> Vec<DefId> {
        let mut globals = BTreeSet::new();
        let mut visited = BTreeSet::new();
        let mut pending = vec![code_id.0 as usize];
        while let Some(code) = pending.pop() {
            if !visited.insert(code) {
                continue;
            }
            let chunk = self.vm.code_store.get(CodeId(code as u32));
            let mut visit_child = |code, multi: Option<(u16, usize)>| {
                pending.push(code);
                pending.extend(multi.map(|(_, code)| code));
            };
            for instruction in &chunk.code.instructions {
                match instruction {
                    Instruction::Global(id, _) | Instruction::SelfGlobal(id, _) => {
                        globals.insert(&self.active_gen.table.names[id.0 as usize]);
                    }
                    Instruction::Closure { code, multi, .. } => visit_child(*code, *multi),
                    Instruction::Rec(bindings) => {
                        for binding in bindings {
                            visit_child(binding.code, binding.multi);
                        }
                    }
                    _ => {}
                }
            }
        }
        globals.into_iter().cloned().collect()
    }
    fn inspect_value(
        &self,
        value: Value,
        ty: Option<CoreType>,
    ) -> Result<InspectedValue, InspectError> {
        if let Value::Heap(id) = value {
            self.vm
                .heap
                .get_opt(id)
                .ok_or(InspectError::UnknownGcId(id))?;
        }
        let preview = self.preview(value);
        let details = match value {
            Value::Global(gid) => {
                let def_id = self.active_gen.table.names[gid.0 as usize].clone();
                let revision = self.active_gen.revisions[&def_id];
                let span = self.revisions[&revision].span;
                ValueDetails::Global {
                    def_id,
                    revision,
                    span,
                    source_excerpt: self.excerpt(revision, span),
                }
            }
            Value::Heap(id) => match self.vm.heap.get(id) {
                Object::String(s) => ValueDetails::String(s.clone()),
                Object::Bytes { len, buf, .. } => ValueDetails::Bytes {
                    len: *len,
                    backing_len: buf.len(),
                },
                Object::Closure { code, env, .. } => {
                    let code_id = CodeId(*code as u32);
                    let meta = &self.vm.code_store.get(code_id).meta;
                    let active_revision = meta
                        .def_id
                        .as_ref()
                        .and_then(|id| self.active_gen.revisions.get(id).copied());
                    let code_status = match (&meta.def_id, active_revision) {
                        (None, _) => ClosureCodeStatus::Anonymous,
                        (Some(_), None) => ClosureCodeStatus::PinnedRemoved,
                        (_, Some(id)) if id == meta.revision => ClosureCodeStatus::Current,
                        (_, Some(_)) => ClosureCodeStatus::PinnedOlder,
                    };
                    let capture_names = self.capture_names(code_id);
                    let captures = meta
                        .captures
                        .iter()
                        .zip(env)
                        .enumerate()
                        .map(|(index, (capture, value))| {
                            let preview = self.preview(*value);
                            InspectedCapture {
                                index,
                                name: capture_names
                                    .get(index)
                                    .cloned()
                                    .unwrap_or_else(|| capture.name.clone()),
                                ty: capture.ty.clone(),
                                formatted_type: format_type(&capture.ty, &self.active_gen.types),
                                summary: preview.summary,
                                gc_id: preview.gc_id,
                            }
                        })
                        .collect();
                    ValueDetails::Closure {
                        code_id,
                        revision: meta.revision,
                        def_id: meta.def_id.clone(),
                        span: meta.span,
                        source_excerpt: self.excerpt(meta.revision, meta.span),
                        captures,
                        code_status,
                        active_revision,
                        calls_globals: self.calls_globals(code_id),
                    }
                }
                Object::Adt(ctor, fields) => {
                    let (type_name, ctor_name) = self.ctor_names(*ctor);
                    ValueDetails::Adt {
                        type_id: ctor.ty,
                        type_name,
                        ctor_name,
                        fields: fields.iter().map(|v| self.preview(*v)).collect(),
                    }
                }
                Object::Vector(values) => ValueDetails::Vector {
                    len: values.len(),
                    elements: values.iter().map(|v| self.preview(*v)).collect(),
                },
                Object::Ctor { ctor, arity, args } => {
                    let (type_name, ctor_name) = self.ctor_names(*ctor);
                    ValueDetails::PartialCtor {
                        type_id: ctor.ty,
                        type_name,
                        ctor_name,
                        arity: *arity,
                        args: args.iter().map(|v| self.preview(*v)).collect(),
                    }
                }
                Object::Prim { op, args } => ValueDetails::PartialPrim {
                    name: op.name().into(),
                    args: args.iter().map(|v| self.preview(*v)).collect(),
                },
                Object::IntMap(map) => {
                    let mut entries = Vec::new();
                    map.for_each(&mut |k, v| entries.push((*k, self.preview(*v))));
                    ValueDetails::IntMap {
                        len: entries.len(),
                        entries,
                    }
                }
                Object::StrMap(map) => {
                    let mut entries = Vec::new();
                    map.for_each(&mut |k, v| entries.push((k.clone(), self.preview(*v))));
                    ValueDetails::StrMap {
                        len: entries.len(),
                        entries,
                    }
                }
                _ => ValueDetails::Scalar,
            },
            _ => ValueDetails::Scalar,
        };
        let retaining_paths = self
            .roots
            .iter()
            .filter_map(|(name, root)| {
                let reachable = retaining_values(
                    self,
                    root.value,
                    RetainingPath(vec![PathStep::Root(name.clone())]),
                );
                let path = reachable
                    .iter()
                    .find_map(|(index, v)| (v == value).then(|| reachable.path(index)));
                path
            })
            .collect();
        Ok(InspectedValue {
            kind: preview.kind,
            summary: preview.summary,
            formatted_type: ty
                .as_ref()
                .map(|ty| format_type(ty, &self.active_gen.types)),
            ty,
            gc_id: preview.gc_id,
            details,
            retaining_paths,
            created_gen: None,
            origin_revision: None,
        })
    }
}

impl LiveSession {
    /// Recover source names from free lexical occurrences, ordered exactly like
    /// bytecode captures. Binder removal respects disjoint LocalId reuse.
    pub(super) fn capture_names(&self, code_id: CodeId) -> Vec<String> {
        use crate::core::ir::{CoreCaseArm, CoreExpr, LocalId};
        use std::collections::BTreeMap;
        fn references(expr: &CoreExpr) -> BTreeMap<LocalId, Span> {
            use CoreExpr::*;
            match expr {
                Local { id, span, .. } => BTreeMap::from([(*id, *span)]),
                Lam { param, body, .. } => {
                    let mut refs = references(body);
                    refs.remove(param);
                    refs
                }
                Let { id, rhs, body, .. } => {
                    let mut refs = references(body);
                    refs.remove(id);
                    refs.extend(references(rhs));
                    refs
                }
                LetRec { bindings, body, .. } => {
                    let mut refs = references(body);
                    for binding in bindings {
                        refs.extend(references(&binding.rhs));
                    }
                    for binding in bindings {
                        refs.remove(&binding.id);
                    }
                    refs
                }
                Case {
                    scrutinee,
                    arms,
                    default,
                    ..
                } => {
                    let mut refs = references(scrutinee);
                    for arm in arms {
                        let branch = match arm {
                            CoreCaseArm::Ctor { binders, body, .. } => {
                                let mut branch = references(body);
                                for (id, _) in binders {
                                    branch.remove(id);
                                }
                                branch
                            }
                            CoreCaseArm::Lit { body, .. } => references(body),
                        };
                        refs.extend(branch);
                    }
                    if let Some(default) = default {
                        refs.extend(references(default));
                    }
                    refs
                }
                _ => {
                    let mut refs = BTreeMap::new();
                    for child in super::store::children(expr) {
                        refs.extend(references(child));
                    }
                    refs
                }
            }
        }
        let meta = &self.vm.code_store.get(code_id).meta;
        let fallback = || {
            meta.captures
                .iter()
                .map(|capture| capture.name.clone())
                .collect()
        };
        let Some(revision) = self.revisions.get(&meta.revision) else {
            return fallback();
        };
        let mut pending = vec![&revision.core_def.body];
        while let Some(expr) = pending.pop() {
            if let CoreExpr::Lam { span, .. } = expr {
                if *span == meta.span {
                    let refs = references(expr);
                    if refs.len() == meta.captures.len() {
                        return refs
                            .values()
                            .zip(&meta.captures)
                            .map(|(span, capture)| {
                                self.excerpt(meta.revision, *span)
                                    .filter(|name| {
                                        !name.is_empty()
                                            && !name.chars().any(char::is_whitespace)
                                            && !name.contains(['(', ')', '[', ']'])
                                    })
                                    .unwrap_or_else(|| capture.name.clone())
                            })
                            .collect();
                    }
                }
            }
            pending.extend(super::store::children(expr).into_iter().rev());
        }
        fallback()
    }
}
