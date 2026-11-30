//! Editor queries derived from verified Core and the current lexical scopes.
use super::LiveSession;
use crate::{
    core::ir::*,
    resolve::ValueRef,
    span::{FileId, Span},
    vm::{bytecode::RevisionId, prims},
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InfoError {
    UnknownModule(String),
    UnknownSymbol {
        module: String,
        name: String,
    },
    OffsetOutOfRange {
        module: String,
        offset: usize,
        len: usize,
    },
    NoExpressionAtOffset {
        module: String,
        offset: usize,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolKind {
    Def,
    Ctor,
    Type,
    Record,
    Prim,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    pub path: Option<String>,
    pub file_id: FileId,
    pub span: Span,
    pub line: usize,
    pub col: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorInfo {
    pub id: CtorId,
    pub name: String,
    pub fields: Vec<CoreType>,
    pub formatted_fields: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeInfo {
    pub id: TypeId,
    pub name: String,
    pub params: Vec<TyVarId>,
    pub ctors: Vec<CtorInfo>,
    pub record_fields: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolInfo {
    pub kind: SymbolKind,
    pub canonical_name: String,
    pub scheme: Option<TypeScheme>,
    pub formatted_type: Option<String>,
    pub type_decl: Option<TypeInfo>,
    pub location: Option<SourceLocation>,
    pub doc: Option<String>,
    pub revision_id: Option<RevisionId>,
    pub deps: Vec<DepRef>,
    pub dependents: Vec<DefId>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeAtInfo {
    pub span: Span,
    pub ty: CoreType,
    pub formatted_type: String,
    pub symbol: Option<DefId>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceTarget {
    Def(DefId),
    Type(TypeId),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceLocation {
    pub referencing_def: DefId,
    pub location: SourceLocation,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleSummary {
    pub name: String,
    pub path: Option<String>,
    pub exports: Vec<String>,
    pub def_count: usize,
    pub type_count: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleDetail {
    pub name: String,
    pub path: Option<String>,
    pub symbols: Vec<SymbolInfo>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionItem {
    pub label: String,
    pub kind: SymbolKind,
    pub detail: Option<String>,
    pub doc: Option<String>,
}

pub(super) fn format_type(ty: &CoreType, types: &BTreeMap<TypeId, CoreTypeDecl>) -> String {
    format_type_with_params(ty, types, &[])
}
fn format_type_with_params(
    ty: &CoreType,
    types: &BTreeMap<TypeId, CoreTypeDecl>,
    params: &[TyVarId],
) -> String {
    fn go(
        t: &CoreType,
        types: &BTreeMap<TypeId, CoreTypeDecl>,
        names: &mut BTreeMap<TyVarId, String>,
        precedence: u8,
    ) -> String {
        match t {
            CoreType::Var(v) => {
                let n = names.len();
                names
                    .entry(*v)
                    .or_insert_with(|| {
                        if n < 26 {
                            ((b'a' + n as u8) as char).to_string()
                        } else {
                            format!("a{n}")
                        }
                    })
                    .clone()
            }
            CoreType::Prim(p) => format!("{p:?}"),
            CoreType::Vec(t) => format!("[{}]", go(t, types, names, 0)),
            CoreType::IntMap(inner) | CoreType::StrMap(inner) => {
                let s = format!(
                    "{} {}",
                    if matches!(t, CoreType::IntMap(_)) {
                        "IntMap"
                    } else {
                        "StrMap"
                    },
                    go(inner, types, names, 2)
                );
                if precedence > 1 {
                    format!("({s})")
                } else {
                    s
                }
            }
            CoreType::Adt(id, args) => {
                let mut s = types
                    .get(id)
                    .map(|d| d.name.rsplit('.').next().unwrap().to_owned())
                    .unwrap_or_else(|| format!("Type#{}", id.0));
                for arg in args {
                    s.push(' ');
                    s.push_str(&go(arg, types, names, 2));
                }
                if precedence > 1 && !args.is_empty() {
                    format!("({s})")
                } else {
                    s
                }
            }
            CoreType::Fun(a, b) => {
                let s = format!("{} -> {}", go(a, types, names, 1), go(b, types, names, 0));
                if precedence > 0 {
                    format!("({s})")
                } else {
                    s
                }
            }
        }
    }
    let mut names = params
        .iter()
        .enumerate()
        .map(|(n, id)| {
            (
                *id,
                if n < 26 {
                    ((b'a' + n as u8) as char).to_string()
                } else {
                    format!("a{n}")
                },
            )
        })
        .collect();
    go(ty, types, &mut names, 0)
}
fn instantiate(s: &TypeScheme, args: &[CoreType]) -> CoreType {
    crate::types::lower::substitute(
        &s.body,
        &s.vars.iter().copied().zip(args.iter().cloned()).collect(),
    )
}
pub(super) fn expr_span(e: &CoreExpr) -> Span {
    match e {
        CoreExpr::Lit { span, .. }
        | CoreExpr::Local { span, .. }
        | CoreExpr::Global { span, .. }
        | CoreExpr::Ctor { span, .. }
        | CoreExpr::Prim { span, .. }
        | CoreExpr::Lam { span, .. }
        | CoreExpr::App { span, .. }
        | CoreExpr::Let { span, .. }
        | CoreExpr::LetRec { span, .. }
        | CoreExpr::If { span, .. }
        | CoreExpr::Case { span, .. }
        | CoreExpr::VecLit { span, .. } => *span,
    }
}
fn contains(s: Span, offset: usize) -> bool {
    s.start as usize <= offset && offset < s.end as usize
}
impl LiveSession {
    fn source_location(&self, span: Span) -> Option<SourceLocation> {
        let m = self
            .active_gen
            .modules
            .values()
            .find(|m| m.file_id == span.file_id)?;
        let prefix = m.source.get(..span.start as usize)?;
        Some(SourceLocation {
            path: m.path.clone(),
            file_id: span.file_id,
            span,
            line: prefix.bytes().filter(|b| *b == b'\n').count() + 1,
            col: prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1,
        })
    }
    fn ctor_scheme(&self, id: CtorId) -> TypeScheme {
        let t = &self.active_gen.types[&id.ty];
        let c = t.ctors.iter().find(|c| c.id == id).unwrap();
        TypeScheme {
            vars: t.params.clone(),
            body: c.fields.iter().rev().fold(
                CoreType::Adt(t.id, t.params.iter().map(|v| CoreType::Var(*v)).collect()),
                |b, a| CoreType::fun(a.clone(), b),
            ),
        }
    }
    pub fn describe_symbol(&self, module: &str, name: &str) -> Result<SymbolInfo, InfoError> {
        self.describe_symbol_inner(module, name, true)
    }
    fn describe_symbol_inner(
        &self,
        module: &str,
        name: &str,
        prefer_type: bool,
    ) -> Result<SymbolInfo, InfoError> {
        let scope = self
            .active_gen
            .modules
            .get(module)
            .ok_or_else(|| InfoError::UnknownModule(module.into()))?;
        let mut info = SymbolInfo {
            kind: SymbolKind::Def,
            canonical_name: name.into(),
            scheme: None,
            formatted_type: None,
            type_decl: None,
            location: None,
            doc: None,
            revision_id: None,
            deps: vec![],
            dependents: vec![],
        };
        // Types win the shared namespace for nominal record constructors.
        if let Some((id, _)) = scope.types.get(name).filter(|_| prefer_type) {
            let t = &self.active_gen.types[id];
            let meta = self.active_gen.type_metadata.get(id);
            info.kind = if meta.is_some_and(|m| m.is_record) {
                SymbolKind::Record
            } else {
                SymbolKind::Type
            };
            info.canonical_name = t.name.clone();
            info.location = if id.0 > 3 {
                self.source_location(t.span)
            } else {
                None
            };
            info.doc = meta.and_then(|m| m.doc.clone());
            info.dependents = self
                .active_gen
                .type_dependents
                .get(id)
                .into_iter()
                .flatten()
                .cloned()
                .collect();
            info.type_decl = Some(TypeInfo {
                id: *id,
                name: t.name.clone(),
                params: t.params.clone(),
                ctors: t
                    .ctors
                    .iter()
                    .map(|c| CtorInfo {
                        id: c.id,
                        name: c.name.clone(),
                        fields: c.fields.clone(),
                        formatted_fields: c
                            .fields
                            .iter()
                            .map(|field| {
                                format_type_with_params(field, &self.active_gen.types, &t.params)
                            })
                            .collect(),
                    })
                    .collect(),
                record_fields: meta.map(|m| m.record_fields.clone()).unwrap_or_default(),
            });
            return Ok(info);
        }
        match scope.values.get(name) {
            Some(ValueRef::Global(id)) => {
                let d = self.core.defs.iter().find(|d| &d.id == id).unwrap();
                info.canonical_name = id.0.clone();
                info.scheme = Some(d.scheme.clone());
                info.deps = d.deps.clone();
                info.location = self.source_location(d.span);
                info.revision_id = self.active_gen.revisions.get(id).copied();
                info.dependents = self
                    .active_gen
                    .def_dependents
                    .get(id)
                    .into_iter()
                    .flatten()
                    .cloned()
                    .collect();
                if let Some(m) = self
                    .active_gen
                    .modules
                    .values()
                    .find(|m| m.file_id == d.span.file_id)
                {
                    info.doc = super::splice::docs(m.file_id, &m.source)
                        .ok()
                        .and_then(|docs| docs.get(id.0.rsplit('.').next().unwrap()).cloned());
                }
            }
            Some(ValueRef::Ctor(id)) => {
                let t = &self.active_gen.types[&id.ty];
                let c = t.ctors.iter().find(|c| c.id == *id).unwrap();
                info.kind = SymbolKind::Ctor;
                info.canonical_name = t.name.rsplit_once('.').map_or_else(
                    || c.name.clone(),
                    |(module, _)| format!("{module}.{}", c.name),
                );
                info.scheme = Some(self.ctor_scheme(*id));
                info.deps = vec![DepRef::Type { id: id.ty }];
                info.location = if id.ty.0 > 3 {
                    self.source_location(t.span)
                } else {
                    None
                };
                info.doc = self
                    .active_gen
                    .type_metadata
                    .get(&id.ty)
                    .and_then(|m| m.doc.clone());
                info.dependents = self
                    .active_gen
                    .type_dependents
                    .get(&id.ty)
                    .into_iter()
                    .flatten()
                    .cloned()
                    .collect();
            }
            Some(ValueRef::Prim(op)) => {
                info.kind = SymbolKind::Prim;
                info.canonical_name = op.0.clone();
                info.scheme = prims::signature(op);
            }
            None => {
                return Err(InfoError::UnknownSymbol {
                    module: module.into(),
                    name: name.into(),
                })
            }
        }
        info.formatted_type = info
            .scheme
            .as_ref()
            .map(|s| format_type(&s.body, &self.active_gen.types));
        Ok(info)
    }
    pub fn list_modules(&self) -> Vec<ModuleSummary> {
        self.active_gen
            .modules
            .iter()
            .map(|(name, m)| ModuleSummary {
                name: name.clone(),
                path: m.path.clone(),
                exports: m.exports.clone(),
                def_count: self
                    .core
                    .defs
                    .iter()
                    .filter(|d| {
                        d.id.0
                            .rsplit_once('.')
                            .is_some_and(|(owner, _)| owner == name)
                    })
                    .count(),
                type_count: self
                    .active_gen
                    .type_metadata
                    .values()
                    .filter(|t| &t.module == name)
                    .count(),
            })
            .collect()
    }
    pub fn list_module(&self, module: &str) -> Result<ModuleDetail, InfoError> {
        let m = self
            .active_gen
            .modules
            .get(module)
            .ok_or_else(|| InfoError::UnknownModule(module.into()))?;
        let names: BTreeSet<_> = m.values.keys().chain(m.types.keys()).collect();
        let mut symbols = Vec::new();
        for name in names {
            let s = self.describe_symbol(module, name)?;
            if s.canonical_name
                .rsplit_once('.')
                .is_some_and(|(owner, _)| owner == module)
            {
                symbols.push(s);
            }
        }
        for (name, value) in &m.values {
            if m.types.contains_key(name) && matches!(value, ValueRef::Ctor(_)) {
                let s = self.describe_symbol_inner(module, name, false)?;
                if s.canonical_name
                    .rsplit_once('.')
                    .is_some_and(|(owner, _)| owner == module)
                {
                    symbols.push(s);
                }
            }
        }
        symbols.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
        Ok(ModuleDetail {
            name: module.into(),
            path: m.path.clone(),
            symbols,
        })
    }
    pub fn completions(
        &self,
        module: &str,
        prefix: &str,
    ) -> Result<Vec<CompletionItem>, InfoError> {
        let m = self
            .active_gen
            .modules
            .get(module)
            .ok_or_else(|| InfoError::UnknownModule(module.into()))?;
        m.values
            .keys()
            .chain(m.types.keys())
            .filter(|n| n.starts_with(prefix))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|name| {
                self.describe_symbol(module, name).map(|s| CompletionItem {
                    label: name.clone(),
                    kind: s.kind,
                    detail: s.formatted_type,
                    doc: s.doc,
                })
            })
            .collect()
    }
}

impl LiveSession {
    /// A single syntax-directed traversal: local schemes are explicitly present
    /// in Core, and instantiation is substitution, never unification.
    fn visit_typed(
        &self,
        e: &CoreExpr,
        locals: &mut BTreeMap<LocalId, TypeScheme>,
        visit: &mut impl FnMut(&CoreExpr, &CoreType),
    ) -> CoreType {
        fn restore(
            locals: &mut BTreeMap<LocalId, TypeScheme>,
            id: LocalId,
            old: Option<TypeScheme>,
        ) {
            if let Some(s) = old {
                locals.insert(id, s);
            } else {
                locals.remove(&id);
            }
        }
        let ty = match e {
            CoreExpr::Lit { val, .. } => val.ty(),
            CoreExpr::Local { id, ty_args, .. } => instantiate(&locals[id], ty_args),
            CoreExpr::Global { id, ty_args, .. } => instantiate(
                &self.revisions[&self.active_gen.revisions[id]].scheme,
                ty_args,
            ),
            CoreExpr::Prim { op, ty_args, .. } => {
                instantiate(&prims::signature(op).unwrap(), ty_args)
            }
            CoreExpr::Ctor { id, ty_args, .. } => instantiate(&self.ctor_scheme(*id), ty_args),
            CoreExpr::Lam {
                param,
                param_ty,
                body,
                ..
            } => {
                let old = locals.insert(*param, TypeScheme::mono(param_ty.clone()));
                let b = self.visit_typed(body, locals, visit);
                restore(locals, *param, old);
                CoreType::fun(param_ty.clone(), b)
            }
            CoreExpr::App { func, arg, .. } => {
                let f = self.visit_typed(func, locals, visit);
                self.visit_typed(arg, locals, visit);
                let CoreType::Fun(_, b) = f else {
                    unreachable!("verified application")
                };
                *b
            }
            CoreExpr::Let {
                id,
                ty_params,
                val_ty,
                rhs,
                body,
                ..
            } => {
                self.visit_typed(rhs, locals, visit);
                let old = locals.insert(
                    *id,
                    TypeScheme {
                        vars: ty_params.clone(),
                        body: val_ty.clone(),
                    },
                );
                let t = self.visit_typed(body, locals, visit);
                restore(locals, *id, old);
                t
            }
            CoreExpr::LetRec {
                ty_params,
                bindings,
                body,
                ..
            } => {
                let old: Vec<_> = bindings
                    .iter()
                    .map(|b| (b.id, locals.insert(b.id, TypeScheme::mono(b.ty.clone()))))
                    .collect();
                for b in bindings {
                    self.visit_typed(&b.rhs, locals, visit);
                }
                for b in bindings {
                    locals.insert(
                        b.id,
                        TypeScheme {
                            vars: ty_params.clone(),
                            body: b.ty.clone(),
                        },
                    );
                }
                let t = self.visit_typed(body, locals, visit);
                for (id, s) in old {
                    restore(locals, id, s);
                }
                t
            }
            CoreExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.visit_typed(cond, locals, visit);
                let t = self.visit_typed(then_br, locals, visit);
                self.visit_typed(else_br, locals, visit);
                t
            }
            CoreExpr::Case {
                scrutinee,
                result_ty,
                arms,
                default,
                ..
            } => {
                self.visit_typed(scrutinee, locals, visit);
                for arm in arms {
                    match arm {
                        CoreCaseArm::Ctor { binders, body, .. } => {
                            let old: Vec<_> = binders
                                .iter()
                                .map(|(id, t)| {
                                    (*id, locals.insert(*id, TypeScheme::mono(t.clone())))
                                })
                                .collect();
                            self.visit_typed(body, locals, visit);
                            for (id, s) in old {
                                restore(locals, id, s);
                            }
                        }
                        CoreCaseArm::Lit { body, .. } => {
                            self.visit_typed(body, locals, visit);
                        }
                    }
                }
                if let Some(body) = default {
                    self.visit_typed(body, locals, visit);
                }
                result_ty.clone()
            }
            CoreExpr::VecLit { elem_ty, elems, .. } => {
                for e in elems {
                    self.visit_typed(e, locals, visit);
                }
                CoreType::vec(elem_ty.clone())
            }
        };
        visit(e, &ty);
        ty
    }
    pub fn type_at(&self, module: &str, byte_offset: usize) -> Result<TypeAtInfo, InfoError> {
        let m = self
            .active_gen
            .modules
            .get(module)
            .ok_or_else(|| InfoError::UnknownModule(module.into()))?;
        if byte_offset > m.source.len() {
            return Err(InfoError::OffsetOutOfRange {
                module: module.into(),
                offset: byte_offset,
                len: m.source.len(),
            });
        }
        // Core lambda spans identify their surface forms; parameter tokens are
        // recovered lexically, without parsing or inferring a new program.
        fn parameters(forms: &[crate::syntax::lexer::Sexp], out: &mut BTreeMap<Span, Vec<Span>>) {
            use crate::syntax::lexer::SexpKind;
            for form in forms {
                if let SexpKind::List(_, parts) = &form.kind {
                    if let Some(head) = parts.first().and_then(|p| p.atom()) {
                        if matches!(head, "fn" | "define" | "define-fn") {
                            if let Some(crate::syntax::lexer::Sexp {
                                kind: SexpKind::List(_, params),
                                ..
                            }) = parts.get(1)
                            {
                                let skip = usize::from(head != "fn");
                                out.insert(
                                    form.span,
                                    params.iter().skip(skip).map(|p| p.span).collect(),
                                );
                            }
                        }
                    }
                    parameters(parts, out);
                }
            }
        }
        let mut binder_spans = BTreeMap::new();
        if let Ok(forms) = crate::syntax::lexer::read(m.file_id, &m.source) {
            parameters(&forms, &mut binder_spans);
        }
        let mut best: Option<TypeAtInfo> = None;
        let mut expression_types = BTreeMap::new();
        for d in &self.core.defs {
            if d.span.file_id != m.file_id || !contains(d.span, byte_offset) {
                continue;
            }
            self.visit_typed(&d.body, &mut BTreeMap::new(), &mut |e, ty| {
                expression_types.insert(expr_span(e), ty.clone());
                let mut span = expr_span(e);
                let mut result_ty = ty;
                if let CoreExpr::Let { val_ty, .. } = e {
                    // Surface let bindings retain the pattern's token span.
                    if m.source
                        .get(span.start as usize..span.end as usize)
                        .is_some_and(|s| !s.starts_with('('))
                    {
                        result_ty = val_ty;
                    }
                }
                if let CoreExpr::Lam { param_ty, .. } = e {
                    if let Some(params) = binder_spans.get(&span) {
                        let mut count = 0;
                        let mut cursor = e;
                        while let CoreExpr::Lam {
                            body, span: inner, ..
                        } = cursor
                        {
                            if *inner != span {
                                break;
                            }
                            count += 1;
                            cursor = body;
                        }
                        if let Some(param) = params.get(params.len().saturating_sub(count)) {
                            if contains(*param, byte_offset) {
                                span = *param;
                                result_ty = param_ty;
                            }
                        }
                    }
                }
                if contains(span, byte_offset)
                    && best
                        .as_ref()
                        .is_none_or(|b| span.end - span.start <= b.span.end - b.span.start)
                {
                    best = Some(TypeAtInfo {
                        span,
                        ty: result_ty.clone(),
                        formatted_type: format_type(result_ty, &self.active_gen.types),
                        symbol: match e {
                            CoreExpr::Global { id, .. } => Some(id.clone()),
                            _ => None,
                        },
                    });
                }
            });
        }
        if let Some((span, ty)) =
            pattern_type_at(m, byte_offset, &expression_types, &self.active_gen.types)
        {
            best = Some(TypeAtInfo {
                span,
                formatted_type: format_type(&ty, &self.active_gen.types),
                ty,
                symbol: None,
            });
        }
        best.ok_or_else(|| InfoError::NoExpressionAtOffset {
            module: module.into(),
            offset: byte_offset,
        })
    }
    pub fn find_references(&self, target: ReferenceTarget) -> Vec<ReferenceLocation> {
        fn has_type(t: &CoreType, id: TypeId) -> bool {
            match t {
                CoreType::Adt(t, args) => *t == id || args.iter().any(|t| has_type(t, id)),
                CoreType::Fun(a, b) => has_type(a, id) || has_type(b, id),
                CoreType::Vec(t) | CoreType::IntMap(t) | CoreType::StrMap(t) => has_type(t, id),
                _ => false,
            }
        }
        let dependents = match &target {
            ReferenceTarget::Def(id) => self.active_gen.def_dependents.get(id),
            ReferenceTarget::Type(id) => self.active_gen.type_dependents.get(id),
        };
        let pattern_spans: BTreeMap<_, _> = match &target {
            ReferenceTarget::Type(id) => self
                .active_gen
                .modules
                .values()
                .map(|m| (m.file_id, pattern_references(m, *id)))
                .collect(),
            ReferenceTarget::Def(_) => BTreeMap::new(),
        };
        let mut found = Vec::new();
        for id in dependents.into_iter().flatten() {
            let d = self.core.defs.iter().find(|d| &d.id == id).unwrap();
            let mut spans = BTreeSet::new();
            self.visit_typed(&d.body, &mut BTreeMap::new(), &mut |e, _| {
                let hit = match &target {
                    ReferenceTarget::Def(id) => {
                        matches!(e,CoreExpr::Global{id:other,..} if id==other)
                    }
                    ReferenceTarget::Type(id) => match e {
                        CoreExpr::Ctor { id: c, ty_args, .. } => {
                            c.ty == *id || ty_args.iter().any(|t| has_type(t, *id))
                        }
                        CoreExpr::Local { ty_args, .. }
                        | CoreExpr::Global { ty_args, .. }
                        | CoreExpr::Prim { ty_args, .. } => {
                            ty_args.iter().any(|t| has_type(t, *id))
                        }
                        CoreExpr::Lam { param_ty, .. } => has_type(param_ty, *id),
                        CoreExpr::Let { val_ty, .. } => has_type(val_ty, *id),
                        CoreExpr::LetRec { bindings, .. } => {
                            bindings.iter().any(|b| has_type(&b.ty, *id))
                        }
                        CoreExpr::Case {
                            scrutinee_ty,
                            result_ty,
                            arms,
                            ..
                        } => {
                            has_type(scrutinee_ty, *id)
                                || has_type(result_ty, *id)
                                || arms
                                    .iter()
                                    .any(|a| matches!(a,CoreCaseArm::Ctor{ctor,..} if ctor.ty==*id))
                        }
                        CoreExpr::VecLit { elem_ty, .. } => has_type(elem_ty, *id),
                        _ => false,
                    },
                };
                if hit {
                    spans.insert(expr_span(e));
                }
            });
            if let Some(patterns) = pattern_spans.get(&d.span.file_id) {
                spans.extend(
                    patterns
                        .iter()
                        .filter(|span| span.start >= d.span.start && span.end <= d.span.end)
                        .copied(),
                );
            }
            for span in spans {
                if let Some(location) = self.source_location(span) {
                    found.push(ReferenceLocation {
                        referencing_def: id.clone(),
                        location,
                    });
                }
            }
        }
        found
    }
}

/// Source patterns retain binder and constructor token spans which Core's flat
/// decision trees intentionally omit. Their types come only from verified Core.
fn visit_source_patterns(
    module: &super::LoadedModule,
    visit: &mut impl FnMut(&crate::syntax::ast::Pattern, Span, Option<usize>),
) {
    use crate::syntax::{ast::*, parser};
    fn body(b: &Body, visit: &mut impl FnMut(&Pattern, Span, Option<usize>)) {
        for d in &b.defs {
            expr(&d.value, visit);
        }
        for e in &b.exprs {
            expr(e, visit);
        }
    }
    fn expr(e: &Expr, visit: &mut impl FnMut(&Pattern, Span, Option<usize>)) {
        match &e.kind {
            ExprKind::Fn(_, b) => body(b, visit),
            ExprKind::MatchFn(clauses) => {
                for c in clauses {
                    for (index, p) in c.patterns.iter().enumerate() {
                        visit(p, e.span, Some(index));
                    }
                    body(&c.body, visit);
                }
            }
            ExprKind::Match(e, clauses) => {
                expr(e, visit);
                for c in clauses {
                    visit(&c.pattern, e.span, None);
                    body(&c.body, visit);
                }
            }
            ExprKind::Let(bindings, b) => {
                for (p, e) in bindings {
                    visit(p, e.span, None);
                    expr(e, visit);
                }
                body(b, visit);
            }
            ExprKind::Vec(es) | ExprKind::Pipeline(es) => {
                for e in es {
                    expr(e, visit);
                }
            }
            ExprKind::App(a, b) => {
                expr(a, visit);
                expr(b, visit);
            }
            ExprKind::If(a, b, c) => {
                expr(a, visit);
                expr(b, visit);
                expr(c, visit);
            }
            ExprKind::Ascribe(e, _) => expr(e, visit),
            ExprKind::Lit(_) | ExprKind::Var(_) => {}
        }
    }
    if let Ok(ast) = parser::parse(module.file_id, &module.source) {
        for d in &ast.defs {
            expr(&d.value, visit);
        }
    }
}
fn pattern_references(module: &super::LoadedModule, target: TypeId) -> Vec<Span> {
    use crate::syntax::ast::{Pattern, PatternKind};
    fn pattern(p: &Pattern, scope: &super::LoadedModule, target: TypeId, out: &mut Vec<Span>) {
        if let PatternKind::Ctor(name, children) = &p.kind {
            if matches!(scope.values.get(name),Some(ValueRef::Ctor(id)) if id.ty==target) {
                let source = &scope.source[p.span.start as usize..p.span.end as usize];
                let start = p.span.start as usize + source.find(name).unwrap_or(0);
                out.push(Span::new(p.span.file_id, start, start + name.len()));
            }
            for p in children {
                pattern(p, scope, target, out);
            }
        }
    }
    let mut spans = Vec::new();
    visit_source_patterns(module, &mut |p, _, _| {
        pattern(p, module, target, &mut spans)
    });
    spans
}
fn pattern_type_at(
    module: &super::LoadedModule,
    offset: usize,
    expression_types: &BTreeMap<Span, CoreType>,
    types: &BTreeMap<TypeId, CoreTypeDecl>,
) -> Option<(Span, CoreType)> {
    use crate::syntax::ast::{Pattern, PatternKind};
    fn find(
        p: &Pattern,
        ty: &CoreType,
        offset: usize,
        module: &super::LoadedModule,
        types: &BTreeMap<TypeId, CoreTypeDecl>,
    ) -> Option<(Span, CoreType)> {
        if !contains(p.span, offset) {
            return None;
        }
        match &p.kind {
            PatternKind::Bind(_, _) | PatternKind::Wild => Some((p.span, ty.clone())),
            PatternKind::Ctor(name, children) => {
                let ValueRef::Ctor(id) = module.values.get(name)? else {
                    return None;
                };
                let CoreType::Adt(_, args) = ty else {
                    return None;
                };
                let decl = types.get(&id.ty)?;
                let ctor = decl.ctors.iter().find(|c| c.id == *id)?;
                let substitutions = decl
                    .params
                    .iter()
                    .copied()
                    .zip(args.iter().cloned())
                    .collect();
                children.iter().zip(&ctor.fields).find_map(|(p, field)| {
                    find(
                        p,
                        &crate::types::lower::substitute(field, &substitutions),
                        offset,
                        module,
                        types,
                    )
                })
            }
            PatternKind::Lit(_) => None,
        }
    }
    let mut found = None;
    visit_source_patterns(module, &mut |p, span, argument| {
        if !contains(p.span, offset) {
            return;
        }
        let Some(mut ty) = expression_types.get(&span) else {
            return;
        };
        if let Some(index) = argument {
            for _ in 0..index {
                let CoreType::Fun(_, b) = ty else {
                    return;
                };
                ty = b;
            }
            let CoreType::Fun(a, _) = ty else {
                return;
            };
            ty = a;
        }
        if let Some(result) = find(p, ty, offset, module, types) {
            found = Some(result);
        }
    });
    found
}
