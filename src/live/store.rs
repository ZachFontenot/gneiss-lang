//! Immutable live generations and deterministic revision identity.
use crate::{
    core::{ir::*, sexp},
    diag::{Diagnostic, Result},
    resolve::{self, SourceFile, ValueRef},
    span::{FileId, Span},
    vm::{
        bytecode::{CodeId, GenTable, RevisionId},
        heap::{GlobalId, Value},
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotId(pub u64);
#[derive(Clone, Debug)]
pub struct SourceSnapshot {
    pub id: SnapshotId,
    pub files: BTreeMap<FileId, SourceFile>,
}
#[derive(Clone, Debug)]
pub struct Revision {
    pub id: RevisionId,
    pub def_id: Option<DefId>,
    pub core_def: CoreDef,
    pub scheme: TypeScheme,
    pub deps: Vec<DepRef>,
    pub code_ids: Vec<CodeId>,
    pub entry_code: CodeId,
    pub is_function: bool,
    pub snapshot: SnapshotId,
    pub span: Span,
    pub doc: Option<String>,
}
#[derive(Clone, Debug)]
pub struct LoadedModule {
    pub source: String,
    pub path: Option<String>,
    pub file_id: FileId,
    pub values: BTreeMap<String, ValueRef>,
    pub types: BTreeMap<String, (TypeId, usize)>,
    pub exports: Vec<String>,
    pub forms: Vec<TopLevelForm>,
}
/// Source-ordered index, including structural forms such as imports/exports.
#[derive(Clone, Debug)]
pub struct TopLevelForm {
    pub kind: String,
    pub name: Option<String>,
    pub span: Span,
}
#[derive(Clone, Debug, Default)]
pub struct TypeMetadata {
    pub is_record: bool,
    pub doc: Option<String>,
    pub record_fields: Vec<String>,
    pub module: String,
}
#[derive(Clone, Debug)]
pub struct Generation {
    pub id: GenId,
    pub table: Rc<GenTable>,
    pub modules: BTreeMap<String, LoadedModule>,
    pub types: BTreeMap<TypeId, CoreTypeDecl>,
    pub type_metadata: BTreeMap<TypeId, TypeMetadata>,
    pub revisions: BTreeMap<DefId, RevisionId>,
    pub constants: BTreeMap<GlobalId, Value>,
    pub type_dependents: BTreeMap<TypeId, BTreeSet<DefId>>,
    pub def_dependents: BTreeMap<DefId, BTreeSet<DefId>>,
}
#[derive(Clone, Debug)]
pub struct LiveRoot {
    pub name: String,
    pub value: Value,
    pub ty: CoreType,
    pub created_gen: GenId,
    pub origin_revision: Option<RevisionId>,
}

/// Retain original source-level records and form locations alongside resolved
/// scopes. Matching canonical names prevents imported aliases from owning docs.
pub fn module_metadata(
    resolved: &resolve::Program,
) -> Result<(
    BTreeMap<String, LoadedModule>,
    BTreeMap<TypeId, TypeMetadata>,
)> {
    use crate::syntax::{
        lexer::{self, SexpKind},
        parser,
    };
    let scopes: BTreeMap<_, _> = resolved
        .modules
        .iter()
        .map(|m| (m.name.as_str(), m))
        .collect();
    let type_ids: BTreeMap<_, _> = resolved
        .types
        .iter()
        .map(|t| (t.name.as_str(), t.id))
        .collect();
    let mut modules = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (index, source) in resolved.sources.iter().enumerate() {
        let file_id = index as FileId;
        let ast = parser::parse(file_id, &source.text)?;
        let scope = scopes.get(ast.name.as_str()).ok_or_else(|| {
            Diagnostic::new(ast.span, format!("missing resolved module {}", ast.name))
        })?;
        let docs = super::splice::docs(file_id, &source.text)?;
        for ty in &ast.types {
            let canonical = format!("{}.{}", ast.name, ty.name);
            let id = type_ids.get(canonical.as_str()).ok_or_else(|| {
                Diagnostic::new(ty.span, format!("missing resolved type {canonical}"))
            })?;
            metadata.insert(
                *id,
                TypeMetadata {
                    is_record: ty.record_fields.is_some(),
                    doc: docs.get(&ty.name).cloned(),
                    record_fields: ty.record_fields.clone().unwrap_or_default(),
                    module: ast.name.clone(),
                },
            );
        }
        let forms = lexer::read(file_id, &source.text)?
            .into_iter()
            .map(|form| {
                let (kind, name) = match &form.kind {
                    SexpKind::List(_, parts) => {
                        let kind = parts
                            .first()
                            .and_then(|p| p.atom())
                            .unwrap_or("")
                            .to_owned();
                        let name = match parts.get(1).map(|p| &p.kind) {
                            Some(SexpKind::Atom(name)) => Some(name.clone()),
                            Some(SexpKind::List(_, names)) => {
                                names.first().and_then(|p| p.atom()).map(str::to_owned)
                            }
                            _ => None,
                        };
                        (kind, name)
                    }
                    _ => (String::new(), None),
                };
                TopLevelForm {
                    kind,
                    name,
                    span: form.span,
                }
            })
            .collect();
        modules.insert(
            ast.name,
            LoadedModule {
                source: source.text.clone(),
                path: Some(source.path.to_string_lossy().into_owned()),
                file_id,
                values: scope.values.clone(),
                types: scope.types.clone(),
                exports: ast.exports.unwrap_or_else(|| {
                    scope
                        .defs
                        .iter()
                        .map(|def| def.name.clone())
                        .chain(ast.types.iter().map(|ty| ty.name.clone()))
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect()
                }),
                forms,
            },
        );
    }
    Ok((modules, metadata))
}

/// Bound variables are ordered by first occurrence; unused quantifiers retain
/// their cardinality. Free variables and nominal identities are never renamed.
pub fn canonical_scheme(scheme: &TypeScheme) -> TypeScheme {
    let bound: BTreeSet<_> = scheme.vars.iter().copied().collect();
    let mut names = BTreeMap::new();
    fn walk(
        ty: &CoreType,
        bound: &BTreeSet<TyVarId>,
        names: &mut BTreeMap<TyVarId, TyVarId>,
    ) -> CoreType {
        match ty {
            CoreType::Var(id) if bound.contains(id) => {
                let next = TyVarId(names.len() as u32);
                CoreType::Var(*names.entry(*id).or_insert(next))
            }
            CoreType::Vec(t) => CoreType::Vec(Box::new(walk(t, bound, names))),
            CoreType::IntMap(t) => CoreType::IntMap(Box::new(walk(t, bound, names))),
            CoreType::StrMap(t) => CoreType::StrMap(Box::new(walk(t, bound, names))),
            CoreType::Adt(id, ts) => {
                CoreType::Adt(*id, ts.iter().map(|t| walk(t, bound, names)).collect())
            }
            CoreType::Fun(a, b) => CoreType::fun(walk(a, bound, names), walk(b, bound, names)),
            _ => ty.clone(),
        }
    }
    let body = walk(&scheme.body, &bound, &mut names);
    TypeScheme {
        vars: (0..scheme.vars.len() as u32).map(TyVarId).collect(),
        body,
    }
}
pub fn compatible_schemes(a: &TypeScheme, b: &TypeScheme) -> bool {
    canonical_scheme(a) == canonical_scheme(b)
}

/// Source positions and compiler-generated binder numbers are provenance, not
/// semantic content: editing an earlier sibling must not invalidate this code.
fn canonical_def(def: &CoreDef) -> CoreDef {
    let mut def = def.clone();
    let mut locals = BTreeMap::new();
    let mut vars = BTreeMap::new();
    fn local(id: &mut LocalId, names: &mut BTreeMap<LocalId, LocalId>) {
        let next = LocalId(names.len() as u32);
        *id = *names.entry(*id).or_insert(next);
    }
    fn var(id: &mut TyVarId, names: &mut BTreeMap<TyVarId, TyVarId>) {
        let next = TyVarId(names.len() as u32);
        *id = *names.entry(*id).or_insert(next);
    }
    fn ty(t: &mut CoreType, names: &mut BTreeMap<TyVarId, TyVarId>) {
        match t {
            CoreType::Var(id) => var(id, names),
            CoreType::Vec(t) | CoreType::IntMap(t) | CoreType::StrMap(t) => ty(t, names),
            CoreType::Adt(_, ts) => ts.iter_mut().for_each(|t| ty(t, names)),
            CoreType::Fun(a, b) => {
                ty(a, names);
                ty(b, names);
            }
            CoreType::Prim(_) => {}
        }
    }
    fn expr(
        e: &mut CoreExpr,
        locals: &mut BTreeMap<LocalId, LocalId>,
        vars: &mut BTreeMap<TyVarId, TyVarId>,
    ) {
        match e {
            CoreExpr::Lit { span, .. } => *span = Span::default(),
            CoreExpr::Local { id, ty_args, span } => {
                local(id, locals);
                ty_args.iter_mut().for_each(|t| ty(t, vars));
                *span = Span::default();
            }
            CoreExpr::Global { ty_args, span, .. }
            | CoreExpr::Ctor { ty_args, span, .. }
            | CoreExpr::Prim { ty_args, span, .. } => {
                ty_args.iter_mut().for_each(|t| ty(t, vars));
                *span = Span::default();
            }
            CoreExpr::Lam {
                param,
                param_ty,
                body,
                span,
            } => {
                local(param, locals);
                ty(param_ty, vars);
                expr(body, locals, vars);
                *span = Span::default();
            }
            CoreExpr::App { func, arg, span } => {
                expr(func, locals, vars);
                expr(arg, locals, vars);
                *span = Span::default();
            }
            CoreExpr::Let {
                id,
                ty_params,
                val_ty,
                rhs,
                body,
                span,
            } => {
                local(id, locals);
                ty(val_ty, vars);
                ty_params.iter_mut().for_each(|v| var(v, vars));
                expr(rhs, locals, vars);
                expr(body, locals, vars);
                *span = Span::default();
            }
            CoreExpr::LetRec {
                ty_params,
                bindings,
                body,
                span,
            } => {
                ty_params.iter_mut().for_each(|v| var(v, vars));
                for b in bindings {
                    local(&mut b.id, locals);
                    ty(&mut b.ty, vars);
                    expr(&mut b.rhs, locals, vars);
                }
                expr(body, locals, vars);
                *span = Span::default();
            }
            CoreExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                expr(cond, locals, vars);
                expr(then_br, locals, vars);
                expr(else_br, locals, vars);
                *span = Span::default();
            }
            CoreExpr::Case {
                scrutinee,
                scrutinee_ty,
                result_ty,
                arms,
                default,
                span,
            } => {
                expr(scrutinee, locals, vars);
                ty(scrutinee_ty, vars);
                ty(result_ty, vars);
                for arm in arms {
                    match arm {
                        CoreCaseArm::Ctor { binders, body, .. } => {
                            for (id, t) in binders {
                                local(id, locals);
                                ty(t, vars);
                            }
                            expr(body, locals, vars);
                        }
                        CoreCaseArm::Lit { body, .. } => expr(body, locals, vars),
                    }
                }
                if let Some(d) = default {
                    expr(d, locals, vars);
                }
                *span = Span::default();
            }
            CoreExpr::VecLit {
                elem_ty,
                elems,
                span,
            } => {
                ty(elem_ty, vars);
                elems.iter_mut().for_each(|e| expr(e, locals, vars));
                *span = Span::default();
            }
        }
    }
    ty(&mut def.scheme.body, &mut vars);
    def.scheme.vars.iter_mut().for_each(|v| var(v, &mut vars));
    def.scheme.vars.sort();
    expr(&mut def.body, &mut locals, &mut vars);
    def.span = Span::default();
    for dep in &mut def.deps {
        if let DepRef::Def {
            expected_scheme, ..
        } = dep
        {
            *expected_scheme = canonical_scheme(expected_scheme);
        }
    }
    def.deps.sort();
    def
}

fn hash_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
/// Hash dependency SCCs in dependency order and distinguish each member within
/// its component. External revision changes invalidate the dependent component.
pub fn revision_ids(program: &CoreProgram) -> BTreeMap<DefId, RevisionId> {
    let defs: BTreeMap<_, _> = program.defs.iter().map(|d| (d.id.clone(), d)).collect();
    let ordered: Vec<_> = defs.values().copied().collect();
    let indices: BTreeMap<_, _> = ordered
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.clone(), i))
        .collect();
    let graph: Vec<Vec<usize>> = ordered
        .iter()
        .map(|d| {
            d.deps
                .iter()
                .filter_map(|dep| match dep {
                    DepRef::Def { id, .. } => indices.get(id).copied(),
                    _ => None,
                })
                .collect()
        })
        .collect();
    let mut revisions = BTreeMap::<DefId, RevisionId>::new();
    for mut group in resolve::scc(&graph) {
        group.sort();
        let members: BTreeSet<_> = group.iter().map(|i| ordered[*i].id.clone()).collect();
        let mut hash = 0xcbf29ce484222325;
        for i in &group {
            let def = ordered[*i];
            let canonical = canonical_def(def);
            let text = sexp::format_core(&CoreProgram {
                types: vec![],
                defs: vec![canonical.clone()],
            });
            hash = hash_bytes(hash, text.as_bytes());
            for dep in &canonical.deps {
                let text = match dep {
                    DepRef::Type { id } => format!("type:{};", id.0),
                    DepRef::Def { id, .. } if members.contains(id) => format!("scc:{};", id.0),
                    DepRef::Def { id, .. } => format!("dep:{}:{};", id.0, revisions[id].0),
                };
                hash = hash_bytes(hash, text.as_bytes());
            }
        }
        for i in group {
            let id = ordered[i].id.clone();
            let revision = RevisionId(hash_bytes(hash, id.0.as_bytes()));
            revisions.insert(id, revision);
        }
    }
    revisions
}

/// Extract only the contiguous comment block immediately before a form.
pub fn leading_doc(source: &str, span: Span) -> Option<String> {
    let prefix = source.get(..span.start as usize)?;
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    if !prefix[line_start..].trim().is_empty() {
        return None;
    }
    let mut lines = Vec::new();
    for line in prefix[..line_start].lines().rev() {
        let Some(comment) = line.trim_start().strip_prefix(';') else {
            break;
        };
        lines.push(comment.trim_start_matches(';').trim_start().to_owned());
    }
    lines.reverse();
    (!lines.is_empty()).then(|| lines.join("\n"))
}

pub(super) fn children(expr: &CoreExpr) -> Vec<&CoreExpr> {
    match expr {
        CoreExpr::Lam { body, .. } => vec![body],
        CoreExpr::App { func, arg, .. } => vec![func, arg],
        CoreExpr::Let { rhs, body, .. } => vec![rhs, body],
        CoreExpr::LetRec { bindings, body, .. } => bindings
            .iter()
            .map(|b| &b.rhs)
            .chain(std::iter::once(body.as_ref()))
            .collect(),
        CoreExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => vec![cond, then_br, else_br],
        CoreExpr::Case {
            scrutinee,
            arms,
            default,
            ..
        } => std::iter::once(scrutinee.as_ref())
            .chain(arms.iter().map(|a| match a {
                CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => body,
            }))
            .chain(default.as_deref())
            .collect(),
        CoreExpr::VecLit { elems, .. } => elems.iter().collect(),
        _ => vec![],
    }
}
/// Conservative transitive effect analysis, performed before any initializer.
/// Function bodies may contain effects, but a constant cannot depend on them.
pub fn check_purity(program: &CoreProgram) -> Result<()> {
    let indices: BTreeMap<_, _> = program
        .defs
        .iter()
        .enumerate()
        .map(|(index, def)| (def.id.clone(), index))
        .collect();
    let graph: Vec<Vec<usize>> = program
        .defs
        .iter()
        .map(|def| {
            def.deps
                .iter()
                .filter_map(|dep| match dep {
                    DepRef::Def { id, .. } => indices.get(id).copied(),
                    DepRef::Type { .. } => None,
                })
                .collect()
        })
        .collect();
    for group in resolve::scc(&graph) {
        let cyclic = group.len() > 1 || graph[group[0]].contains(&group[0]);
        if cyclic {
            for index in group {
                let def = &program.defs[index];
                if !matches!(def.body, CoreExpr::Lam { .. }) {
                    return Err(Diagnostic::new(
                        def.span,
                        format!(
                            "live purity: {} has a cyclic constant initializer",
                            def.id.0
                        ),
                    ));
                }
            }
        }
    }
    let mut effects = BTreeMap::<DefId, (Span, String)>::new();
    let mut references = BTreeMap::<DefId, Vec<(DefId, Span)>>::new();
    let mut reverse = BTreeMap::<DefId, Vec<DefId>>::new();
    for def in &program.defs {
        let mut pending = vec![&def.body];
        while let Some(expr) = pending.pop() {
            match expr {
                CoreExpr::Prim { op, span, .. } if op.0.starts_with("io-") || op.0 == "panic" => {
                    effects
                        .entry(def.id.clone())
                        .or_insert((*span, op.0.clone()));
                }
                CoreExpr::Global { id, span, .. } => {
                    references
                        .entry(def.id.clone())
                        .or_default()
                        .push((id.clone(), *span));
                    reverse.entry(id.clone()).or_default().push(def.id.clone());
                }
                _ => {}
            }
            pending.extend(children(expr).into_iter().rev());
        }
    }
    let mut pending: Vec<_> = effects.keys().cloned().collect();
    while let Some(id) = pending.pop() {
        if let Some(callers) = reverse.get(&id) {
            for caller in callers {
                if !effects.contains_key(caller) {
                    let span = references[caller]
                        .iter()
                        .find(|(target, _)| target == &id)
                        .unwrap()
                        .1;
                    let reason = format!("effectful dependency {}", id.0);
                    effects.insert(caller.clone(), (span, reason));
                    pending.push(caller.clone());
                }
            }
        }
    }
    for def in &program.defs {
        if !matches!(def.body, CoreExpr::Lam { .. }) {
            if let Some((span, reason)) = effects.get(&def.id) {
                return Err(Diagnostic::new(
                    *span,
                    format!("live purity: {} contains {reason}", def.id.0),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(name: &str, local: u32, var: u32, span: Span) -> CoreDef {
        let ty = CoreType::Var(TyVarId(var));
        CoreDef {
            id: DefId(name.into()),
            scheme: TypeScheme {
                vars: vec![TyVarId(var)],
                body: CoreType::fun(ty.clone(), ty.clone()),
            },
            body: CoreExpr::Lam {
                param: LocalId(local),
                param_ty: ty,
                body: Box::new(CoreExpr::Local {
                    id: LocalId(local),
                    ty_args: vec![],
                    span,
                }),
                span,
            },
            deps: vec![],
            span,
        }
    }

    #[test]
    fn revision_ignores_provenance_and_allocator_numbering() {
        let first = CoreProgram {
            types: vec![],
            defs: vec![identity("m.id", 12, 50, Span::new(0, 10, 25))],
        };
        let second = CoreProgram {
            types: vec![],
            defs: vec![
                identity("m.id", 91, 74, Span::new(3, 100, 115)),
                identity("m.sibling", 92, 75, Span::default()),
            ],
        };
        let id = DefId("m.id".into());
        assert_eq!(revision_ids(&first)[&id], revision_ids(&second)[&id]);
    }

    #[test]
    fn revisions_propagate_through_sccs_deterministically() {
        let mut a = identity("m.a", 0, 0, Span::default());
        let mut b = identity("m.b", 1, 1, Span::default());
        let external = identity("m.external", 2, 2, Span::default());
        a.deps = vec![
            DepRef::Def {
                id: b.id.clone(),
                expected_scheme: b.scheme.clone(),
            },
            DepRef::Def {
                id: external.id.clone(),
                expected_scheme: external.scheme.clone(),
            },
        ];
        b.deps = vec![DepRef::Def {
            id: a.id.clone(),
            expected_scheme: a.scheme.clone(),
        }];
        let mut program = CoreProgram {
            types: vec![],
            defs: vec![a, b, external],
        };
        let before = revision_ids(&program);
        program.defs.reverse();
        assert_eq!(before, revision_ids(&program));
        let external = program
            .defs
            .iter_mut()
            .find(|d| d.id.0 == "m.external")
            .unwrap();
        external.body = CoreExpr::Lit {
            val: Literal::Int(2),
            span: Span::default(),
        };
        let after = revision_ids(&program);
        for id in before.keys() {
            assert_ne!(before[id], after[id]);
        }
    }

    #[test]
    fn alpha_equivalence_preserves_nominal_identity_and_unused_quantifiers() {
        let a = TypeScheme {
            vars: vec![TyVarId(7), TyVarId(4)],
            body: CoreType::fun(CoreType::Var(TyVarId(4)), CoreType::Var(TyVarId(7))),
        };
        let b = TypeScheme {
            vars: vec![TyVarId(9), TyVarId(6)],
            body: CoreType::fun(CoreType::Var(TyVarId(9)), CoreType::Var(TyVarId(6))),
        };
        assert!(compatible_schemes(&a, &b));
        let mut extra = b.clone();
        extra.vars.push(TyVarId(10));
        assert!(!compatible_schemes(&a, &extra));
        assert!(!compatible_schemes(
            &TypeScheme::mono(CoreType::Adt(TypeId(100), vec![])),
            &TypeScheme::mono(CoreType::Adt(TypeId(101), vec![]))
        ));
    }

    #[test]
    fn module_metadata_preserves_nominal_docs_record_fields_and_form_spans() {
        let source = "(module app)\n; Box documentation\n(define-record (Box a) [value : a])\n; Choice documentation\n(define-type Choice Yes No)\n; signature docs\n(decl id : Int -> Int)\n(define (id x) x)\n";
        let resolved = resolve::resolve_source(source).unwrap();
        let (modules, metadata) = module_metadata(&resolved).unwrap();
        let module = &modules["app"];
        let box_id = module.types["Box"].0;
        let choice_id = module.types["Choice"].0;
        assert_eq!(metadata[&box_id].doc.as_deref(), Some("Box documentation"));
        assert_eq!(metadata[&box_id].record_fields, ["value"]);
        assert_eq!(metadata[&box_id].module, "app");
        assert_eq!(
            metadata[&choice_id].doc.as_deref(),
            Some("Choice documentation")
        );
        assert!(metadata[&choice_id].record_fields.is_empty());
        assert_eq!(module.forms.len(), 5);
        let record = &module.forms[1];
        assert_eq!(record.kind, "define-record");
        assert_eq!(record.name.as_deref(), Some("Box"));
        assert_eq!(
            &source[record.span.start as usize..record.span.end as usize],
            "(define-record (Box a) [value : a])"
        );
        assert_eq!(
            super::super::splice::docs(0, source).unwrap()["id"],
            "signature docs"
        );
    }

    #[test]
    fn docs_require_an_immediately_preceding_comment_block() {
        let source = "; older\n\n;; First line\n; second line\n  (define x 1)";
        let start = source.find("(define").unwrap();
        assert_eq!(
            leading_doc(source, Span::new(0, start, source.len())),
            Some("First line\nsecond line".into())
        );
        let source = "; detached\n\n(define x 1)";
        assert_eq!(
            leading_doc(
                source,
                Span::new(0, source.find('(').unwrap(), source.len())
            ),
            None
        );
    }
}
