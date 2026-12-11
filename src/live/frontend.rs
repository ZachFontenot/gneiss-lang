//! Language-neutral compiler service and independently checked metadata.
use super::store::{LoadedModule, ModuleSymbol, TopLevelForm, TypeMetadata};
use crate::{
    cache,
    core::{ir::*, sexp, verify},
    diag::{Diagnostic, Result},
    project::Sysroot,
    resolve::{self, SourceFile, ValueRef},
    span::{FileId, Span},
    syntax::{
        ast,
        lexer::{self, Sexp, SexpKind},
        parser,
    },
    types::infer,
    vm::{
        compile,
        heap::{Object, Value},
        host_io::SandboxHostIo,
        vm::Vm,
    },
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};
#[derive(Clone, Debug)]
pub struct PatternStep {
    pub ctor: CtorId,
    pub field_index: usize,
}
#[derive(Clone, Debug)]
pub enum PatternEntry {
    Binder {
        name: String,
        span: Span,
        source_span: Span,
        arg_index: Option<usize>,
        steps: Vec<PatternStep>,
    },
    Constructor {
        name: String,
        token_span: Span,
        source_span: Span,
        arg_index: Option<usize>,
        steps: Vec<PatternStep>,
        ctor: CtorId,
    },
}
#[derive(Clone, Debug)]
pub struct CompiledProject {
    pub core: CoreProgram,
    pub entry: String,
    pub sources: Vec<SourceFile>,
    pub modules: BTreeMap<String, LoadedModule>,
    pub type_metadata: BTreeMap<TypeId, TypeMetadata>,
}
/// A verified-elsewhere single-SCC replacement for an existing definition group.
/// Metadata is refreshed only for the edited module; all other modules and
/// unchanged definitions are retained by the session.
#[derive(Clone, Debug)]
pub struct SccDelta {
    pub defs: Vec<CoreDef>,
    pub modules: BTreeMap<String, LoadedModule>,
    pub type_metadata: BTreeMap<TypeId, TypeMetadata>,
}
pub struct EvalRequest<'a> {
    pub sources: &'a BTreeMap<String, String>,
    pub module: &'a str,
    pub expr_source: &'a str,
    pub file_id: FileId,
    pub module_scope: &'a LoadedModule,
    pub type_decls: &'a [CoreTypeDecl],
    pub globals: &'a BTreeMap<DefId, TypeScheme>,
    pub roots: &'a BTreeMap<DefId, TypeScheme>,
}
/// Static metadata stays opaque to Rust; only `core` crosses the verifier boundary.
pub struct CompiledEval {
    pub core: CoreProgram,
    pub static_scheme: Option<String>,
    pub static_type: Option<String>,
}
#[derive(Default)]
pub struct PartialAnalysis {
    pub schemes: BTreeMap<DefId, TypeScheme>,
    pub types: BTreeMap<TypeId, CoreTypeDecl>,
    pub failed_defs: BTreeMap<DefId, Diagnostic>,
    pub errors: Vec<Diagnostic>,
}
pub trait Frontend {
    fn compile_project(&self, sources: &BTreeMap<String, String>) -> Result<CompiledProject>;
    fn compile_entry(
        &self,
        sources: &BTreeMap<String, String>,
        entry_module: &str,
    ) -> Result<CompiledProject> {
        let mut result = self.compile_project(sources)?;
        result.entry = entry_module.into();
        Ok(result)
    }
    fn compile_eval(&self, req: &EvalRequest<'_>) -> Result<CoreProgram>;
    fn compile_eval_with_static_roots(
        &self,
        req: &EvalRequest<'_>,
        _static_roots: &BTreeMap<DefId, String>,
    ) -> Result<CompiledEval> {
        self.compile_eval(req).map(|core| CompiledEval {
            core,
            static_scheme: None,
            static_type: None,
        })
    }

    fn recover_project(
        &self,
        sources: &BTreeMap<String, String>,
        fallback_schemes: &BTreeMap<DefId, TypeScheme>,
    ) -> PartialAnalysis;

    /// Optional single-SCC fast path. `None` (the default) tells the session to
    /// run the full `compile_project` path, so seed and test frontends are
    /// automatically ineligible.
    ///
    /// `base_sources` is the committed source map before the edit; the warm
    /// cache must describe it for the delta to be computed against a sane base.
    fn compile_scc_delta(
        &self,
        _module: &str,
        _form_source: &str,
        _base_sources: &BTreeMap<String, String>,
        _updated_sources: &BTreeMap<String, String>,
    ) -> Option<Result<SccDelta>> {
        None
    }

    /// Commit the warm compiler cache after the Rust side accepted a delta.
    /// Default is a no-op: the seed frontend never produces deltas.
    fn commit_delta_cache(&self) {}

    /// Roll the warm compiler cache back to the pre-edit base after the Rust
    /// side rejected a delta, so a later full compilation starts aligned with
    /// the committed sources rather than the rejected candidate's sources.
    fn rollback_delta_cache(&self) {}
}
pub fn validate_compiled_project(project: &CompiledProject) -> Result<()> {
    verify::verify(&project.core)?;
    let defs: BTreeSet<_> = project.core.defs.iter().map(|d| &d.id).collect();
    let types: BTreeMap<_, _> = project
        .core
        .types
        .iter()
        .map(|t| (t.id, t.ctors.len()))
        .collect();
    let constructors: BTreeMap<_, _> = project
        .core
        .types
        .iter()
        .flat_map(|t| t.ctors.iter().map(|c| (c.id, c)))
        .collect();
    let check_span = |span: Span| {
        if span.file_id as usize >= project.sources.len() {
            Err(Diagnostic::new(
                span,
                "frontend metadata references an out-of-bounds FileId",
            ))
        } else {
            Ok(())
        }
    };
    let check_type = |id: &TypeId| {
        if types.contains_key(id) {
            Ok(())
        } else {
            Err(Diagnostic::new(
                Span::default(),
                "frontend metadata references a nonexistent TypeId",
            ))
        }
    };
    let check_ctor = |id: &CtorId| {
        if types
            .get(&id.ty)
            .is_some_and(|count| (id.tag as usize) < *count)
            && constructors.contains_key(id)
        {
            Ok(())
        } else {
            Err(Diagnostic::new(
                Span::default(),
                "frontend metadata references a nonexistent CtorId",
            ))
        }
    };
    for module in project.modules.values() {
        check_span(Span::new(module.file_id, 0, 0))?;
        for value in module.values.values() {
            match value {
                ValueRef::Global(id) if !defs.contains(id) => {
                    return Err(Diagnostic::new(
                        Span::default(),
                        "frontend metadata references a nonexistent DefId",
                    ))
                }
                ValueRef::Ctor(id) => check_ctor(id)?,
                _ => {}
            }
        }
        for symbol in module
            .module_symbols
            .values()
            .flat_map(|symbol| std::iter::once(symbol).chain(symbol.constructor.as_deref()))
        {
            check_span(symbol.span)?;
            match &symbol.target {
                Some(ValueRef::Global(id)) if !defs.contains(id) => {
                    return Err(Diagnostic::new(
                        symbol.span,
                        "frontend metadata references a nonexistent DefId",
                    ));
                }
                Some(ValueRef::Ctor(id)) => check_ctor(id)?,
                _ => {}
            }
        }
        for (id, _) in module.types.values() {
            check_type(id)?;
        }
        for form in &module.forms {
            check_span(form.span)?;
        }
        for (span, params) in &module.param_spans {
            check_span(*span)?;
            for span in params {
                check_span(*span)?;
            }
        }
        for entry in &module.pattern_binders {
            let (span, source_span, steps) = match entry {
                PatternEntry::Binder {
                    span,
                    source_span,
                    steps,
                    ..
                } => (*span, *source_span, steps),
                PatternEntry::Constructor {
                    token_span,
                    source_span,
                    steps,
                    ctor,
                    ..
                } => {
                    check_ctor(ctor)?;
                    (*token_span, *source_span, steps)
                }
            };
            check_span(span)?;
            check_span(source_span)?;
            for step in steps {
                check_ctor(&step.ctor)?;
                let ctor = constructors[&step.ctor];
                if step.field_index >= ctor.fields.len() {
                    return Err(Diagnostic::new(
                        span,
                        "frontend metadata references an invalid constructor field",
                    ));
                }
            }
        }
    }
    for id in project.type_metadata.keys() {
        check_type(id)?;
    }
    Ok(())
}
#[derive(Default)]
pub struct SeedFrontend;
impl SeedFrontend {
    fn project(&self, sources: &BTreeMap<String, String>, entry: &str) -> Result<CompiledProject> {
        let mut resolved = resolve::resolve_sources(sources)?;
        resolved.entry = entry.into();
        let core = infer::infer(&resolved)?;
        let (modules, type_metadata) = module_metadata(&resolved)?;
        Ok(CompiledProject {
            core,
            entry: entry.into(),
            sources: resolved.sources,
            modules,
            type_metadata,
        })
    }
}
impl Frontend for SeedFrontend {
    fn compile_project(&self, sources: &BTreeMap<String, String>) -> Result<CompiledProject> {
        self.project(sources, "")
    }
    fn compile_entry(
        &self,
        sources: &BTreeMap<String, String>,
        entry: &str,
    ) -> Result<CompiledProject> {
        self.project(sources, entry)
    }
    fn compile_eval(&self, req: &EvalRequest<'_>) -> Result<CoreProgram> {
        let forms = lexer::read(req.file_id, req.expr_source)?;
        if forms.len() != 1 {
            return Err(Diagnostic::new(
                Span::new(req.file_id, 0, req.expr_source.len()),
                "eval requires one expression",
            ));
        }
        let expression = parser::expr(&forms[0])?;
        let span = expression.span;
        let mut values = req.module_scope.values.clone();
        let mut globals = req.globals.clone();
        for (name, scheme) in req.roots {
            let id = DefId(format!("$root.{}", name.0));
            values.insert(name.0.clone(), ValueRef::Global(id.clone()));
            globals.insert(id, scheme.clone());
        }
        let program = resolve::Program {
            modules: vec![resolve::ResolvedModule {
                name: req.module.into(),
                defs: vec![ast::Definition {
                    name: "$eval".into(),
                    annotation: None,
                    decl_span: None,
                    value: expression,
                    span,
                }],
                values,
                types: req.module_scope.types.clone(),
            }],
            types: req.type_decls.to_vec(),
            entry: String::new(),
            sources: vec![],
        };
        infer::infer_with_globals(&program, &globals)
    }
    fn recover_project(
        &self,
        sources: &BTreeMap<String, String>,
        fallback: &BTreeMap<DefId, TypeScheme>,
    ) -> PartialAnalysis {
        recover_seed(sources, fallback)
    }
}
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
            ast.name.clone(),
            LoadedModule {
                source: source.text.clone(),
                path: Some(source.path.to_string_lossy().into_owned()),
                file_id,
                values: scope.values.clone(),
                types: scope.types.clone(),
                exports: ast.exports.clone().unwrap_or_else(|| {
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
                docs,
                param_spans: collect_parameters(file_id, &source.text)?,
                pattern_binders: collect_patterns(&ast, &scope.values, &source.text),
                module_symbols: BTreeMap::new(),
            },
        );
    }
    Ok((modules, metadata))
}

fn collect_parameters(file: FileId, source: &str) -> Result<BTreeMap<Span, Vec<Span>>> {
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
    let mut out = BTreeMap::new();
    parameters(&lexer::read(file, source)?, &mut out);
    Ok(out)
}
fn collect_patterns(
    module: &ast::Module,
    values: &BTreeMap<String, ValueRef>,
    source: &str,
) -> Vec<PatternEntry> {
    use crate::syntax::ast::*;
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

    fn pattern(
        p: &Pattern,
        source_span: Span,
        arg_index: Option<usize>,
        steps: &mut Vec<PatternStep>,
        values: &BTreeMap<String, ValueRef>,
        source: &str,
        out: &mut Vec<PatternEntry>,
    ) {
        match &p.kind {
            PatternKind::Bind(name, _) => out.push(PatternEntry::Binder {
                name: name.clone(),
                span: p.span,
                source_span,
                arg_index,
                steps: steps.clone(),
            }),
            PatternKind::Wild => out.push(PatternEntry::Binder {
                name: "_".into(),
                span: p.span,
                source_span,
                arg_index,
                steps: steps.clone(),
            }),
            PatternKind::Ctor(name, children) => {
                if let Some(ValueRef::Ctor(ctor)) = values.get(name) {
                    let start = p.span.start as usize
                        + source[p.span.start as usize..p.span.end as usize]
                            .find(name)
                            .unwrap_or(0);
                    out.push(PatternEntry::Constructor {
                        name: name.clone(),
                        token_span: Span::new(p.span.file_id, start, start + name.len()),
                        source_span,
                        arg_index,
                        steps: steps.clone(),
                        ctor: *ctor,
                    });
                    for (field_index, child) in children.iter().enumerate() {
                        steps.push(PatternStep {
                            ctor: *ctor,
                            field_index,
                        });
                        pattern(child, source_span, arg_index, steps, values, source, out);
                        steps.pop();
                    }
                }
            }
            PatternKind::Lit(_) => {}
        }
    }
    let mut out = Vec::new();
    for def in &module.defs {
        expr(&def.value, &mut |p, span, arg| {
            pattern(p, span, arg, &mut Vec::new(), values, source, &mut out)
        });
    }
    out
}
fn recover_seed(
    sources: &BTreeMap<String, String>,
    fallback: &BTreeMap<DefId, TypeScheme>,
) -> PartialAnalysis {
    fn infer_partial(program: &resolve::Program, out: &mut PartialAnalysis) {
        let mut globals = BTreeMap::new();
        let mut recovered = CoreProgram {
            types: program.types.clone(),
            defs: vec![],
        };
        out.types
            .extend(program.types.iter().map(|t| (t.id, t.clone())));
        for module in &program.modules {
            let groups = match resolve::groups(&module.defs) {
                Ok(groups) => groups,
                Err(error) => {
                    for def in &module.defs {
                        out.failed_defs.insert(
                            DefId(format!("{}.{}", module.name, def.name)),
                            error.clone(),
                        );
                    }
                    continue;
                }
            };
            for group in groups {
                let mut isolated = module.clone();
                isolated.defs = group.iter().map(|i| module.defs[*i].clone()).collect();
                let partial = resolve::Program {
                    modules: vec![isolated],
                    types: program.types.clone(),
                    entry: program.entry.clone(),
                    sources: vec![],
                };
                match infer::infer_with_globals(&partial, &globals) {
                    Ok(core) => {
                        for def in core.defs {
                            globals.insert(def.id.clone(), def.scheme.clone());
                            out.schemes.insert(def.id.clone(), def.scheme.clone());
                            recovered.defs.push(def);
                        }
                    }
                    Err(error) => {
                        for i in group {
                            out.failed_defs.insert(
                                DefId(format!("{}.{}", module.name, module.defs[i].name)),
                                error.clone(),
                            );
                        }
                    }
                }
            }
        }
        if let Err(error) =
            verify::verify(&recovered).and_then(|()| super::check_purity(&recovered))
        {
            out.errors.push(error);
        }
    }
    let mut out = PartialAnalysis {
        schemes: fallback.clone(),
        ..PartialAnalysis::default()
    };
    match resolve::resolve_sources(sources) {
        Ok(program) => {
            let present: BTreeSet<_> = program
                .modules
                .iter()
                .flat_map(|m| {
                    m.defs
                        .iter()
                        .map(|d| DefId(format!("{}.{}", m.name, d.name)))
                })
                .collect();
            out.schemes.retain(|id, _| present.contains(id));
            infer_partial(&program, &mut out);
        }
        Err(error) => {
            let parsed: BTreeMap<_, _> = sources
                .iter()
                .enumerate()
                .filter_map(|(file, (path, text))| {
                    parser::parse(file as u32, text)
                        .ok()
                        .map(|module| (module.name.clone(), (path, module)))
                })
                .collect();
            let mut present = BTreeSet::new();
            for (_, module) in parsed.values() {
                present.extend(
                    module
                        .defs
                        .iter()
                        .map(|def| DefId(format!("{}.{}", module.name, def.name))),
                );
                for ty in &module.types {
                    if let Some(fields) = &ty.record_fields {
                        let mut prefix = String::new();
                        for (index, ch) in ty.name.chars().enumerate() {
                            if index > 0 && ch.is_ascii_uppercase() {
                                prefix.push('-');
                            }
                            prefix.push(ch.to_ascii_lowercase());
                        }
                        for field in fields {
                            present.insert(DefId(format!("{}.{prefix}-{field}", module.name)));
                            present.insert(DefId(format!("{}.{prefix}-with-{field}", module.name)));
                        }
                    }
                }
            }
            out.schemes.retain(|id, _| present.contains(id));
            let mut done = BTreeSet::new();
            for name in parsed.keys() {
                if done.contains(name) {
                    continue;
                }
                let mut pending = vec![name.clone()];
                let mut closure = BTreeSet::new();
                while let Some(name) = pending.pop() {
                    if closure.insert(name.clone()) {
                        if let Some((_, m)) = parsed.get(&name) {
                            pending.extend(m.imports.iter().map(|i| i.module.clone()));
                        }
                    }
                }
                let included: BTreeSet<_> = closure
                    .iter()
                    .filter_map(|name| parsed.get(name).map(|(path, _)| *path))
                    .collect();
                let subset = sources
                    .iter()
                    .enumerate()
                    .map(|(i, (path, text))| {
                        (
                            path.clone(),
                            if included.contains(path) {
                                text.clone()
                            } else {
                                format!("(module repair_placeholder_{i})")
                            },
                        )
                    })
                    .collect();
                if let Ok(program) = resolve::resolve_sources(&subset) {
                    infer_partial(&program, &mut out);
                    done.extend(closure);
                }
            }
            for (name, (_, module)) in &parsed {
                if !done.contains(name) {
                    for def in &module.defs {
                        out.failed_defs
                            .insert(DefId(format!("{name}.{}", def.name)), error.clone());
                    }
                }
            }
            out.errors.push(error);
        }
    }
    out
}

#[derive(Clone)]
pub struct SelfHostedFrontend {
    service: Rc<RefCell<WarmService>>,
}
#[derive(Clone)]
struct CachedSources {
    sources: BTreeMap<String, String>,
    value: Value,
}
#[derive(PartialEq, Eq)]
struct EvalCacheKey {
    sources: BTreeMap<String, String>,
    module: String,
    values: BTreeMap<String, ValueRef>,
    types: BTreeMap<String, (TypeId, usize)>,
    type_decls: Vec<CoreTypeDecl>,
    globals: BTreeMap<DefId, TypeScheme>,
}
impl EvalCacheKey {
    fn matches(&self, req: &EvalRequest<'_>) -> bool {
        self.module == req.module
            && self.sources == *req.sources
            && self.values == req.module_scope.values
            && self.types == req.module_scope.types
            && self.type_decls == req.type_decls
            && self.globals == *req.globals
    }
    fn from_request(req: &EvalRequest<'_>) -> Self {
        Self {
            sources: req.sources.clone(),
            module: req.module.to_owned(),
            values: req.module_scope.values.clone(),
            types: req.module_scope.types.clone(),
            type_decls: req.type_decls.to_vec(),
            globals: req.globals.clone(),
        }
    }
}
struct CachedEval {
    key: EvalCacheKey,
    value: Value,
}
struct WarmService {
    vm: Vm,
    cached_sources: Option<CachedSources>,
    cached_eval: Option<CachedEval>,
    /// Pre-delta `cached_sources` backup, restored if the Rust side rejects the
    /// delta (`verify_delta` / `check_purity`). Rooted so its `Value` survives
    /// the GC that runs during delta compilation.
    delta_rollback: Option<CachedSources>,
}
impl WarmService {
    fn bind_project_cache(&mut self, function_name: &str) -> Result<Value> {
        let function = self
            .vm
            .global(&DefId(format!("gneiss.compiler.service.{function_name}")))
            .ok_or_else(invalid)?;
        let previous = self.cached_sources.as_ref().map(|cached| cached.value);
        let cache = self.vm.heap.alloc(Object::Adt(
            CtorId {
                ty: crate::vm::prims::OPTION,
                tag: u16::from(previous.is_some()),
            },
            previous.into_iter().collect(),
        ));
        self.vm
            .call(function, cache)
            .map_err(|t| Diagnostic::new(t.span, t.message))
    }
    fn sync_live_roots(&mut self) {
        let mut roots = Vec::with_capacity(3);
        if let Some(cached) = &self.cached_sources {
            roots.push(cached.value);
        }
        if let Some(cached) = &self.cached_eval {
            roots.push(cached.value);
        }
        if let Some(rollback) = &self.delta_rollback {
            roots.push(rollback.value);
        }
        self.vm.set_live_roots(roots);
    }
    fn unpack_string(vm: &Vm, value: Value) -> Result<String> {
        match value {
            Value::Heap(id) => match vm.heap.get_opt(id) {
                Some(Object::String(text)) => Ok(text.clone()),
                _ => Err(invalid()),
            },
            _ => Err(invalid()),
        }
    }
    fn unpack_string_option(vm: &Vm, value: Value) -> Result<(String, Option<Value>)> {
        let fields = match value {
            Value::Heap(id) => match vm.heap.get_opt(id) {
                Some(Object::Adt(ctor, fields))
                    if ctor.ty == crate::vm::prims::PAIR && ctor.tag == 0 && fields.len() == 2 =>
                {
                    fields
                }
                _ => return Err(invalid()),
            },
            _ => return Err(invalid()),
        };
        let text = Self::unpack_string(vm, fields[0])?;
        let cached = match fields[1] {
            Value::Heap(id) => match vm.heap.get_opt(id) {
                Some(Object::Adt(ctor, opt_fields)) if ctor.ty == crate::vm::prims::OPTION => {
                    match (ctor.tag, opt_fields.as_slice()) {
                        (0, []) => None,
                        (1, [inner]) => Some(*inner),
                        _ => return Err(invalid()),
                    }
                }
                _ => return Err(invalid()),
            },
            _ => return Err(invalid()),
        };
        Ok((text, cached))
    }
}
impl SelfHostedFrontend {
    pub fn new(sysroot: &Sysroot, no_cache: bool) -> Result<Self> {
        let compiler = sysroot.compiler.as_ref().ok_or_else(|| {
            Diagnostic::new(Span::default(), "sysroot package compiler is unavailable")
        })?;
        let tools = sysroot.tools.as_ref().ok_or_else(|| {
            Diagnostic::new(Span::default(), "sysroot package tools is unavailable")
        })?;
        let directory = cache::cache_dir(no_cache);
        let (core, _) = cache::load_or_compile_seed(
            "compiler-service",
            &compiler.join("gneiss/compiler/service.gneiss"),
            &[compiler.clone(), tools.clone(), sysroot.stdlib.clone()],
            directory.as_deref(),
        )
        .map_err(|m| Diagnostic::new(Span::default(), m))?;
        verify::verify(&core)?;
        let mut vm = Vm::new(compile::compile(&core)?);
        vm.set_host_io(Rc::new(SandboxHostIo));
        vm.fuel = Some(2_000_000_000);
        vm.initialize()
            .map_err(|t| Diagnostic::new(t.span, t.message))?;
        Ok(Self {
            service: Rc::new(RefCell::new(WarmService {
                vm,
                cached_sources: None,
                cached_eval: None,
                delta_rollback: None,
            })),
        })
    }
    fn request(&self, text: &str) -> Result<String> {
        let mut service = self.service.borrow_mut();
        service.sync_live_roots();
        service.vm.fuel = Some(2_000_000_000);
        let result = (|| {
            let function = service.bind_project_cache("handle-recovery-cached")?;
            let vm = &mut service.vm;
            let input = vm.string(text);
            let value = vm
                .call(function, input)
                .map_err(|t| Diagnostic::new(t.span, t.message))?;
            WarmService::unpack_string(vm, value)
        })();
        service.vm.collect(&[]);
        result
    }
    fn request_project_cached(
        &self,
        sources: &BTreeMap<String, String>,
        text: &str,
    ) -> Result<String> {
        let mut service = self.service.borrow_mut();
        service.sync_live_roots();
        service.vm.fuel = Some(2_000_000_000);
        let outcome = (|| {
            let function = service.bind_project_cache("handle-project-cached")?;
            let input = service.vm.string(text);
            let value = service
                .vm
                .call(function, input)
                .map_err(|t| Diagnostic::new(t.span, t.message))?;
            WarmService::unpack_string_option(&service.vm, value)
        })();
        let result = match outcome {
            Ok((response_text, cached)) => {
                if let Some(value) = cached {
                    service.cached_sources = Some(CachedSources {
                        sources: sources.clone(),
                        value,
                    });
                    if service
                        .cached_eval
                        .as_ref()
                        .is_some_and(|eval| eval.key.sources != *sources)
                    {
                        service.cached_eval = None;
                    }
                    service.sync_live_roots();
                }
                Ok(response_text)
            }
            Err(error) => Err(error),
        };
        service.vm.collect(&[]);
        result
    }
    fn request_scc_delta_cached(
        &self,
        sources: &BTreeMap<String, String>,
        text: &str,
    ) -> Result<String> {
        let mut service = self.service.borrow_mut();
        service.sync_live_roots();
        service.vm.fuel = Some(2_000_000_000);
        let outcome = (|| {
            let function = service.bind_project_cache("handle-scc-delta-cached")?;
            let input = service.vm.string(text);
            let value = service
                .vm
                .call(function, input)
                .map_err(|t| Diagnostic::new(t.span, t.message))?;
            WarmService::unpack_string_option(&service.vm, value)
        })();
        let result = match outcome {
            Ok((response_text, cached)) => {
                // A fallback response keeps the previous last-good cache roots.
                if let Some(value) = cached {
                    service.cached_sources = Some(CachedSources {
                        sources: sources.clone(),
                        value,
                    });
                    if service
                        .cached_eval
                        .as_ref()
                        .is_some_and(|eval| eval.key.sources != *sources)
                    {
                        service.cached_eval = None;
                    }
                    service.sync_live_roots();
                }
                Ok(response_text)
            }
            Err(error) => Err(error),
        };
        service.vm.collect(&[]);
        result
    }
    fn eval_cached(
        &self,
        req: &EvalRequest<'_>,
        static_roots: &BTreeMap<DefId, String>,
    ) -> Result<String> {
        let mut service = self.service.borrow_mut();
        service.sync_live_roots();
        let prepared = if let Some(cached) = &service.cached_eval {
            if cached.key.matches(req) {
                Some(cached.value)
            } else {
                None
            }
        } else {
            None
        };
        let prepared = match prepared {
            Some(value) => value,
            None => {
                let values = req
                    .module_scope
                    .values
                    .iter()
                    .map(|(name, value)| {
                        let value = match value {
                            ValueRef::Global(id) => format!("(global {})", quote(&id.0)),
                            ValueRef::Prim(op) => format!("(prim {})", quote(&op.0)),
                            ValueRef::Ctor(id) => {
                                format!("(ctor {} {})", quote(&format!("{:016x}", id.ty.0)), id.tag)
                            }
                        };
                        format!("({} {value})", quote(name))
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                let types = req
                    .module_scope
                    .types
                    .iter()
                    .map(|(name, (id, arity))| {
                        format!(
                            "({} ({} {arity}))",
                            quote(name),
                            quote(&format!("{:016x}", id.0))
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                let decls = req
                    .type_decls
                    .iter()
                    .map(sexp::format_type_decl)
                    .collect::<Vec<_>>()
                    .join(" ");
                let cached_sources = service
                    .cached_sources
                    .as_ref()
                    .filter(|cached| cached.sources == *req.sources)
                    .map(|cached| cached.value);
                let prep_text = if cached_sources.is_some() {
                    format!(
                        "(prepare-eval (module {}) (values ({values})) (types ({types})) (type-decls ({decls})) (globals {}))",
                        quote(req.module),
                        schemes_doc(req.globals),
                    )
                } else {
                    format!(
                        "(prepare-eval (module {}) (values ({values})) (types ({types})) (type-decls ({decls})) (globals {}) (sources {}))",
                        quote(req.module),
                        schemes_doc(req.globals),
                        sources_doc(req.sources),
                    )
                };
                service.vm.fuel = Some(2_000_000_000);
                let prep_result = (|| {
                    let value = if let Some(cache_val) = cached_sources {
                        let function = service
                            .vm
                            .global(&DefId(
                                "gneiss.compiler.service.prepare-eval-from-cache".into(),
                            ))
                            .ok_or_else(invalid)?;
                        let partial = service
                            .vm
                            .call(function, cache_val)
                            .map_err(|t| Diagnostic::new(t.span, t.message))?;
                        let input = service.vm.string(&prep_text);
                        service
                            .vm
                            .call(partial, input)
                            .map_err(|t| Diagnostic::new(t.span, t.message))?
                    } else {
                        let function = service
                            .vm
                            .global(&DefId(
                                "gneiss.compiler.service.prepare-eval-from-sources".into(),
                            ))
                            .ok_or_else(invalid)?;
                        let input = service.vm.string(&prep_text);
                        service
                            .vm
                            .call(function, input)
                            .map_err(|t| Diagnostic::new(t.span, t.message))?
                    };
                    WarmService::unpack_string_option(&service.vm, value)
                })();
                let (prep_response, prepared_val) = match prep_result {
                    Ok(pair) => pair,
                    Err(error) => {
                        service.vm.collect(&[]);
                        return Err(error);
                    }
                };
                let Some(prepared_val) = prepared_val else {
                    service.vm.collect(&[]);
                    return Ok(prep_response);
                };
                service.cached_eval = Some(CachedEval {
                    key: EvalCacheKey::from_request(req),
                    value: prepared_val,
                });
                service.sync_live_roots();
                service.vm.collect(&[]);
                prepared_val
            }
        };
        let eval_text = format!(
            "(eval-expr (expr {}) (file-id {}) (roots ({})))",
            quote(req.expr_source),
            req.file_id,
            req.roots
                .iter()
                .map(|(name, scheme)| {
                    let encoded = static_roots
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| sexp::format_scheme(scheme));
                    format!("({} {encoded})", quote(&name.0))
                })
                .collect::<Vec<_>>()
                .join(" "),
        );
        service.vm.fuel = Some(2_000_000_000);
        let result = (|| {
            let function = service
                .vm
                .global(&DefId("gneiss.compiler.service.run-prepared-eval".into()))
                .ok_or_else(invalid)?;
            let partial = service
                .vm
                .call(function, prepared)
                .map_err(|t| Diagnostic::new(t.span, t.message))?;
            let input = service.vm.string(&eval_text);
            let value = service
                .vm
                .call(partial, input)
                .map_err(|t| Diagnostic::new(t.span, t.message))?;
            WarmService::unpack_string(&service.vm, value)
        })();
        service.vm.collect(&[]);
        result
    }
}
fn invalid() -> Diagnostic {
    Diagnostic::new(
        Span::default(),
        "compiler service returned an invalid response",
    )
}
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
fn list(node: &Sexp) -> Result<&[Sexp]> {
    if let SexpKind::List(_, parts) = &node.kind {
        Ok(parts)
    } else {
        Err(invalid())
    }
}
fn field<'a>(node: &'a Sexp, name: &str) -> Result<&'a Sexp> {
    list(node)?
        .iter()
        .skip(1)
        .find_map(|n| {
            let p = list(n).ok()?;
            (p.first()?.atom() == Some(name))
                .then(|| p.get(1))
                .flatten()
        })
        .ok_or_else(invalid)
}
fn string(node: &Sexp) -> Result<String> {
    if let SexpKind::Lit(Literal::String(s)) = &node.kind {
        Ok(s.clone())
    } else {
        Err(invalid())
    }
}
fn number(node: &Sexp) -> Result<u32> {
    if let SexpKind::Lit(Literal::Int(n)) = node.kind {
        u32::try_from(n).map_err(|_| invalid())
    } else {
        Err(invalid())
    }
}
fn boolean(node: &Sexp) -> Result<bool> {
    match &node.kind {
        SexpKind::Lit(Literal::Bool(value)) => Ok(*value),
        SexpKind::Atom(value) if value == "true" => Ok(true),
        SexpKind::Atom(value) if value == "false" => Ok(false),
        _ => Err(invalid()),
    }
}
fn tid(node: &Sexp) -> Result<TypeId> {
    u64::from_str_radix(&string(node)?, 16)
        .map(TypeId)
        .map_err(|_| invalid())
}
fn span(node: &Sexp) -> Result<Span> {
    let p = list(node)?;
    if p.len() != 3 {
        return Err(invalid());
    }
    Ok(Span {
        file_id: number(&p[0])?,
        start: number(&p[1])?,
        end: number(&p[2])?,
    })
}
fn raw<'a>(node: &Sexp, text: &'a str) -> Result<&'a str> {
    text.get(node.span.start as usize..node.span.end as usize)
        .ok_or_else(invalid)
}
fn optional<T>(node: &Sexp, decode: impl FnOnce(&Sexp) -> Result<T>) -> Result<Option<T>> {
    let p = list(node)?;
    match p.first().and_then(Sexp::atom) {
        Some("none") if p.len() == 1 => Ok(None),
        Some("some") if p.len() == 2 => decode(&p[1]).map(Some),
        _ => Err(invalid()),
    }
}
fn diagnostic(node: &Sexp) -> Result<Diagnostic> {
    let p = tagged(node, "span")?;
    if p.len() != 3 {
        return Err(invalid());
    }
    let location = Span {
        file_id: number(&p[0])?,
        start: number(&p[1])?,
        end: number(&p[2])?,
    };
    let mut error = Diagnostic::new(location, string(field(node, "message")?)?);
    if let Ok(n) = field(node, "title") {
        error = error.with_title(string(n)?);
    }
    if let Ok(n) = field(node, "label") {
        error = error.with_label(string(n)?);
    }
    if let Ok(n) = field(node, "hint") {
        error = error.with_hint(string(n)?);
    }
    if let Ok(n) = field(node, "notes") {
        for note in list(n)? {
            let parts = list(note)?;
            let location = parts
                .iter()
                .find(|n| list(n).ok().and_then(|p| p.first()).and_then(Sexp::atom) == Some("span"))
                .ok_or_else(invalid)?;
            let loc = list(location)?;
            if loc.len() != 4 {
                return Err(invalid());
            }
            error = error.with_note(
                Span {
                    file_id: number(&loc[1])?,
                    start: number(&loc[2])?,
                    end: number(&loc[3])?,
                },
                string(field(note, "label")?)?,
            );
        }
    }
    Ok(error)
}
fn response(text: &str) -> Result<Sexp> {
    let mut forms = lexer::read(0, text)?;
    if forms.len() != 1 {
        return Err(invalid());
    }
    let node = forms.remove(0);
    let p = list(&node)?;
    if p.first().and_then(Sexp::atom) == Some("err") {
        return Err(diagnostic(p.get(1).ok_or_else(invalid)?)?);
    }
    Ok(node)
}
fn sources_doc(sources: &BTreeMap<String, String>) -> String {
    format!(
        "({})",
        sources
            .iter()
            .map(|(p, s)| format!("({} {})", quote(p), quote(s)))
            .collect::<Vec<_>>()
            .join(" ")
    )
}
fn schemes_doc(map: &BTreeMap<DefId, TypeScheme>) -> String {
    format!(
        "({})",
        map.iter()
            .map(|(id, s)| format!("({} {})", quote(&id.0), sexp::format_scheme(s)))
            .collect::<Vec<_>>()
            .join(" ")
    )
}
fn decode_scheme(node: &Sexp, text: &str) -> Result<TypeScheme> {
    let core=format!("(core-program (version 1) (types) (defs (def \"codec\" {} (deps) [0 0 0] (lit [0 0 0] ()))))",raw(node,text)?);
    Ok(sexp::parse_core(0, &core)?.defs.remove(0).scheme)
}
fn tagged<'a>(node: &'a Sexp, name: &str) -> Result<&'a [Sexp]> {
    list(node)?
        .iter()
        .skip(1)
        .find_map(|n| {
            let p = list(n).ok()?;
            (p.first()?.atom() == Some(name)).then_some(&p[1..])
        })
        .ok_or_else(invalid)
}
// Source-only provenance is indexed once at the metadata boundary. This scanner
// treats atoms as opaque and does not extend the frozen seed grammar.
fn enrich_module_symbols(modules: &mut BTreeMap<String, LoadedModule>) -> Result<()> {
    if modules
        .values()
        .all(|module| module.module_symbols.is_empty())
    {
        return Ok(());
    }
    use crate::sexp_scan::{self, SexpKind};
    let mut locations = BTreeMap::new();
    let mut docs = BTreeMap::new();
    let mut definition_docs = BTreeMap::new();
    let mut imports = BTreeMap::new();
    for (owner, module) in modules.iter() {
        let forms = sexp_scan::read(module.file_id, &module.source)?;
        let mut aliases = BTreeMap::new();
        let mut work: Vec<_> = forms
            .iter()
            .enumerate()
            .map(|(index, form)| {
                (
                    owner.clone(),
                    form,
                    index
                        .checked_sub(1)
                        .map_or(0, |i| forms[i].span.end as usize),
                )
            })
            .collect();
        while let Some((prefix, form, previous_end)) = work.pop() {
            let SexpKind::List(_, parts) = &form.kind else {
                continue;
            };
            let head = parts.first().and_then(|p| p.atom()).unwrap_or("");
            if head == "import" {
                if let Some(path) = parts.get(1).and_then(|p| p.atom()) {
                    let alias = parts
                        .windows(2)
                        .find(|p| p[0].atom() == Some("as"))
                        .and_then(|p| p[1].atom())
                        .unwrap_or_else(|| path.rsplit('.').next().unwrap());
                    aliases.insert(alias.to_owned(), path.to_owned());
                    aliases.insert(path.to_owned(), path.to_owned());
                }
            }
            if !matches!(
                head,
                "decl"
                    | "define"
                    | "define-fn"
                    | "define-type"
                    | "define-record"
                    | "define-sig"
                    | "define-struct"
                    | "define-functor"
                    | "type"
            ) {
                continue;
            }
            let Some(name_node) = parts.get(1) else {
                continue;
            };
            let name_node = match &name_node.kind {
                SexpKind::List(_, names) => match names.first() {
                    Some(name) => name,
                    None => continue,
                },
                _ => name_node,
            };
            let Some(name) = name_node.atom() else {
                continue;
            };
            let full_name = format!("{prefix}.{name}");
            let doc =
                super::splice::leading_doc(&module.source, previous_end, form.span.start as usize)
                    .map(|(_, doc)| doc);
            if let Some(doc) = &doc {
                docs.insert(name_node.span, doc.clone());
            }
            if matches!(head, "define" | "define-fn") {
                if let Some(doc) = &doc {
                    definition_docs.insert(full_name.clone(), doc.clone());
                }
            }
            // Declarations carry the public type and attached documentation.
            let location = if matches!(head, "define-struct" | "define-functor" | "define-sig") {
                form.span
            } else {
                name_node.span
            };
            if head == "decl" || !locations.contains_key(&full_name) {
                locations.insert(full_name.clone(), (location, doc));
            }
            if matches!(head, "define-struct" | "define-functor") {
                work.extend(parts.iter().enumerate().skip(2).map(|(index, child)| {
                    (full_name.clone(), child, parts[index - 1].span.end as usize)
                }));
            }
        }
        imports.insert(owner.clone(), aliases);
    }
    for (name, (span, doc)) in &mut locations {
        if let Some(definition_doc) = definition_docs.get(name) {
            *doc = Some(definition_doc.clone());
            docs.insert(*span, definition_doc.clone());
        }
    }
    for (owner, module) in modules.iter_mut() {
        for (name, public) in &mut module.module_symbols {
            let aliases = &imports[owner];
            let lexical = aliases
                .iter()
                .filter_map(|(alias, target)| {
                    name.strip_prefix(alias)
                        .filter(|suffix| suffix.starts_with('.'))
                        .map(|suffix| (alias.len(), format!("{target}{suffix}")))
                })
                .max_by_key(|(length, _)| *length)
                .map_or_else(|| format!("{owner}.{name}"), |(_, name)| name);
            if let Some((span, doc)) = locations
                .get(&lexical)
                .or_else(|| locations.get(&public.canonical_name))
            {
                public.span = *span;
                public.doc = doc.clone();
                if public.kind == "sig" {
                    public.canonical_name = lexical;
                }
            } else {
                public.doc = docs.get(&public.span).cloned();
            }
            if let Some(constructor) = &mut public.constructor {
                constructor.span = public.span;
                constructor.doc = public.doc.clone();
            }
        }
    }
    Ok(())
}

fn decode_modules_and_metadata(
    node: &Sexp,
    source_of: &BTreeMap<String, String>,
) -> Result<(BTreeMap<String, LoadedModule>, BTreeMap<TypeId, TypeMetadata>)> {
    let mut modules = BTreeMap::new();
    for item in list(field(node, "modules")?)? {
        let name = string(field(item, "name")?)?;
        let file_id = number(field(item, "file-id")?)?;
        let path = string(field(item, "path")?)?;
        let source = source_of.get(&path).cloned().ok_or_else(invalid)?;
        let docs = list(field(item, "docs")?)?
            .iter()
            .map(|entry| {
                let p = list(entry)?;
                if p.len() != 2 {
                    return Err(invalid());
                }
                Ok((string(&p[0])?, string(&p[1])?))
            })
            .collect::<Result<_>>()?;
        let forms = list(field(item, "forms")?)?
            .iter()
            .map(|entry| {
                let p = list(entry)?;
                if p.len() != 4 {
                    return Err(invalid());
                }
                Ok(TopLevelForm {
                    kind: string(&p[1])?,
                    name: optional(&p[2], string)?,
                    span: span(&p[3])?,
                })
            })
            .collect::<Result<_>>()?;
        modules.insert(
            name,
            LoadedModule {
                source,
                path: Some(path),
                file_id,
                values: decode_values(field(item, "values")?)?,
                types: decode_types(field(item, "types")?)?,
                exports: list(field(item, "exports")?)?
                    .iter()
                    .map(string)
                    .collect::<Result<_>>()?,
                forms,
                docs,
                param_spans: BTreeMap::new(),
                pattern_binders: vec![],
                module_symbols: list(field(item, "module-symbols")?)?
                    .iter()
                    .map(|item| {
                        let p = list(item)?;
                        if p.len() != 6 {
                            return Err(invalid());
                        }
                        Ok((
                            string(&p[0])?,
                            ModuleSymbol {
                                kind: string(&p[1])?,
                                canonical_name: string(&p[2])?,
                                formatted_type: string(&p[3])?,
                                span: span(&p[4])?,
                                target: optional(&p[5], decode_value)?,
                                doc: None,
                                constructor: None,
                            },
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .fold(
                        BTreeMap::<String, ModuleSymbol>::new(),
                        |mut symbols, (name, mut symbol)| {
                            match symbols.remove(&name) {
                                Some(mut previous)
                                    if previous.kind == "type" && symbol.kind == "ctor" =>
                                {
                                    previous.constructor = Some(Box::new(symbol));
                                    symbols.insert(name, previous);
                                }
                                Some(previous)
                                    if previous.kind == "ctor" && symbol.kind == "type" =>
                                {
                                    symbol.constructor = Some(Box::new(previous));
                                    symbols.insert(name, symbol);
                                }
                                _ => {
                                    symbols.insert(name, symbol);
                                }
                            }
                            symbols
                        },
                    ),
            },
        );
    }
    let mut type_metadata = BTreeMap::new();
    for item in list(field(node, "type-metadata")?)? {
        let is_record = match &field(item, "is-record")?.kind {
            SexpKind::Lit(Literal::Bool(b)) => *b,
            _ => return Err(invalid()),
        };
        type_metadata.insert(
            tid(field(item, "id")?)?,
            TypeMetadata {
                is_record,
                doc: optional(field(item, "doc")?, string)?,
                record_fields: list(field(item, "record-fields")?)?
                    .iter()
                    .map(string)
                    .collect::<Result<_>>()?,
                module: string(field(item, "module")?)?,
            },
        );
    }
    let owners: BTreeMap<_, _> = modules
        .iter()
        .map(|(name, m)| (m.file_id, name.clone()))
        .collect();
    for item in list(field(node, "param-spans")?)? {
        let p = list(item)?;
        if p.len() != 2 {
            return Err(invalid());
        }
        let key = span(&p[0])?;
        let owner = owners.get(&key.file_id).ok_or_else(invalid)?;
        modules
            .get_mut(owner)
            .ok_or_else(invalid)?
            .param_spans
            .insert(key, list(&p[1])?.iter().map(span).collect::<Result<_>>()?);
    }
    for item in list(field(node, "pattern-binders")?)? {
        let p = list(item)?;
        let tag = p.first().and_then(Sexp::atom).ok_or_else(invalid)?;
        if (tag == "binder" && p.len() != 6)
            || (tag == "constructor" && p.len() != 8)
            || !matches!(tag, "binder" | "constructor")
        {
            return Err(invalid());
        }
        let name = string(&p[1])?;
        let token = span(&p[2])?;
        let source_span = span(&p[3])?;
        let arg_index = optional(&p[4], |n| number(n).map(|n| n as usize))?;
        let steps = list(&p[5])?
            .iter()
            .map(|s| {
                let p = list(s)?;
                if p.len() != 4 {
                    return Err(invalid());
                }
                Ok(PatternStep {
                    ctor: CtorId {
                        ty: tid(&p[1])?,
                        tag: u16::try_from(number(&p[2])?).map_err(|_| invalid())?,
                    },
                    field_index: number(&p[3])? as usize,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let entry = if tag == "binder" {
            PatternEntry::Binder {
                name,
                span: token,
                source_span,
                arg_index,
                steps,
            }
        } else {
            PatternEntry::Constructor {
                name,
                token_span: token,
                source_span,
                arg_index,
                steps,
                ctor: CtorId {
                    ty: tid(&p[6])?,
                    tag: u16::try_from(number(&p[7])?).map_err(|_| invalid())?,
                },
            }
        };
        let owner = owners.get(&token.file_id).ok_or_else(invalid)?;
        modules
            .get_mut(owner)
            .ok_or_else(invalid)?
            .pattern_binders
            .push(entry);
    }
    enrich_module_symbols(&mut modules)?;
    Ok((modules, type_metadata))
}

fn decode_value(node: &Sexp) -> Result<ValueRef> {
    let v = list(node)?;
    Ok(match v.first().and_then(Sexp::atom) {
        Some("global") if v.len() == 2 => ValueRef::Global(DefId(string(&v[1])?)),
        Some("prim") if v.len() == 2 => ValueRef::Prim(crate::vm::prims::PrimOp(string(&v[1])?)),
        Some("ctor") if v.len() == 3 => ValueRef::Ctor(CtorId {
            ty: tid(&v[1])?,
            tag: u16::try_from(number(&v[2])?).map_err(|_| invalid())?,
        }),
        _ => return Err(invalid()),
    })
}
fn decode_values(node: &Sexp) -> Result<BTreeMap<String, ValueRef>> {
    list(node)?
        .iter()
        .map(|entry| {
            let p = list(entry)?;
            if p.len() != 2 {
                return Err(invalid());
            }
            let value = decode_value(&p[1])?;
            Ok((string(&p[0])?, value))
        })
        .collect()
}
fn decode_types(node: &Sexp) -> Result<BTreeMap<String, (TypeId, usize)>> {
    list(node)?
        .iter()
        .map(|entry| {
            let p = list(entry)?;
            if p.len() != 2 {
                return Err(invalid());
            }
            let v = list(&p[1])?;
            if v.len() != 2 {
                return Err(invalid());
            }
            Ok((string(&p[0])?, (tid(&v[0])?, number(&v[1])? as usize)))
        })
        .collect()
}
fn decode_schemes(node: &Sexp, text: &str) -> Result<BTreeMap<DefId, TypeScheme>> {
    list(node)?
        .iter()
        .map(|entry| {
            let p = list(entry)?;
            if p.len() != 2 {
                return Err(invalid());
            }
            Ok((DefId(string(&p[0])?), decode_scheme(&p[1], text)?))
        })
        .collect()
}
impl Frontend for SelfHostedFrontend {
    fn compile_project(&self, sources: &BTreeMap<String, String>) -> Result<CompiledProject> {
        self.compile_entry(sources, "")
    }
    fn compile_entry(
        &self,
        sources: &BTreeMap<String, String>,
        entry: &str,
    ) -> Result<CompiledProject> {
        let text = self.request_project_cached(
            sources,
            &format!(
                "(compile-project (sources {}) (entry {}))",
                sources_doc(sources),
                quote(entry)
            ),
        )?;
        let node = response(&text)?;
        let core = sexp::parse_core(0, raw(field(&node, "core")?, &text)?)?;
        let mut files = Vec::new();
        for item in list(field(&node, "sources")?)? {
            let p = list(item)?;
            if p.len() != 3 || number(&p[0])? as usize != files.len() {
                return Err(invalid());
            }
            let path = string(&p[1])?;
            let source = sources.get(&path).ok_or_else(invalid)?;
            if number(&p[2])? as usize != source.len() {
                return Err(invalid());
            }
            files.push(SourceFile {
                path: path.into(),
                text: source.clone(),
            });
        }
        let (modules, type_metadata) = decode_modules_and_metadata(&node, sources)?;
        let project = CompiledProject {
            core,
            entry: string(field(&node, "entry")?)?,
            sources: files,
            modules,
            type_metadata,
        };
        validate_compiled_project(&project)?;
        Ok(project)
    }
    fn commit_delta_cache(&self) {
        let mut service = self.service.borrow_mut();
        service.delta_rollback = None;
        service.sync_live_roots();
    }

    fn rollback_delta_cache(&self) {
        let mut service = self.service.borrow_mut();
        if let Some(backup) = service.delta_rollback.take() {
            service.cached_sources = Some(backup);
            service.sync_live_roots();
        }
    }

    fn compile_scc_delta(
        &self,
        module: &str,
        form_source: &str,
        base_sources: &BTreeMap<String, String>,
        updated_sources: &BTreeMap<String, String>,
    ) -> Option<Result<SccDelta>> {
        // The delta fast path requires the warm cache to describe the pre-edit
        // base. A repair candidate's full compilation may have left it holding
        // the candidate's sources instead of the committed sources, so refresh
        // it once against `base_sources` before computing the delta.
        {
            let service = self.service.borrow();
            if service
                .cached_sources
                .as_ref()
                .is_none_or(|cached| cached.sources != *base_sources)
            {
                drop(service);
                if let Err(error) = self.compile_entry(base_sources, "") {
                    return Some(Err(error));
                }
            }
        }
        // Save a rollback point at the aligned base so a Rust-side rejection
        // (`verify_delta` / `check_purity`) never corrupts the warm cache.
        {
            let mut service = self.service.borrow_mut();
            service.delta_rollback = service.cached_sources.clone();
        }
        let text = match self.request_scc_delta_cached(
            updated_sources,
            &format!(
                "(compile-scc-delta (module {}) (form-source {}) (sources {}))",
                quote(module),
                quote(form_source),
                sources_doc(updated_sources)
            ),
        ) {
            Ok(text) => text,
            Err(error) => return Some(Err(error)),
        };
        let node = match response(&text) {
            Ok(node) => node,
            Err(error) => return Some(Err(error)),
        };
        let head = match list(&node) {
            Ok(parts) => parts.first().and_then(Sexp::atom),
            Err(error) => return Some(Err(error)),
        };
        if head != Some("delta") {
            return Some(Err(invalid()));
        }
        let fallback = match field(&node, "fallback").and_then(boolean) {
            Ok(fallback) => fallback,
            Err(error) => return Some(Err(error)),
        };
        if fallback {
            return None;
        }
        let defs = match field(&node, "core")
            .and_then(|core| raw(core, &text))
            .and_then(|core| sexp::parse_core(0, core))
        {
            Ok(program) => program.defs,
            Err(error) => return Some(Err(error)),
        };
        match decode_modules_and_metadata(&node, updated_sources) {
            Ok((modules, type_metadata)) => Some(Ok(SccDelta {
                defs,
                modules,
                type_metadata,
            })),
            Err(error) => Some(Err(error)),
        }
    }
    fn compile_eval(&self, req: &EvalRequest<'_>) -> Result<CoreProgram> {
        self.compile_eval_with_static_roots(req, &BTreeMap::new())
            .map(|compiled| compiled.core)
    }
    fn compile_eval_with_static_roots(
        &self,
        req: &EvalRequest<'_>,
        static_roots: &BTreeMap<DefId, String>,
    ) -> Result<CompiledEval> {
        let text = self.eval_cached(req, static_roots)?;
        let node = response(&text)?;
        let mut core = sexp::parse_core(0, raw(field(&node, "core")?, &text)?)?;
        if core.types.is_empty() && !req.type_decls.is_empty() {
            core.types = req.type_decls.to_vec();
        }
        Ok(CompiledEval {
            core,
            static_scheme: Some(raw(field(&node, "static-scheme")?, &text)?.into()),
            static_type: Some(string(field(&node, "static-type")?)?),
        })
    }
    fn recover_project(
        &self,
        sources: &BTreeMap<String, String>,
        fallback: &BTreeMap<DefId, TypeScheme>,
    ) -> PartialAnalysis {
        let result = (|| {
            let text = self.request(&format!(
                "(recover-project (sources {}) (fallback-schemes {}))",
                sources_doc(sources),
                schemes_doc(fallback)
            ))?;
            let node = response(&text)?;
            let types = list(field(&node, "types")?)?
                .iter()
                .map(|node| raw(node, &text))
                .collect::<Result<Vec<_>>>()?
                .join(" ");
            let core = sexp::parse_core(
                0,
                &format!("(core-program (version 1) (types {types}) (defs))"),
            )?;
            let failed_defs = list(field(&node, "failed-defs")?)?
                .iter()
                .map(|entry| {
                    let p = list(entry)?;
                    if p.len() != 2 {
                        return Err(invalid());
                    }
                    Ok((DefId(string(&p[0])?), diagnostic(&p[1])?))
                })
                .collect::<Result<_>>()?;
            Ok(PartialAnalysis {
                schemes: decode_schemes(field(&node, "schemes")?, &text)?,
                types: core.types.into_iter().map(|t| (t.id, t)).collect(),
                failed_defs,
                errors: list(field(&node, "errors")?)?
                    .iter()
                    .map(diagnostic)
                    .collect::<Result<_>>()?,
            })
        })();
        result.unwrap_or_else(|error| PartialAnalysis {
            errors: vec![error],
            ..PartialAnalysis::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rich_response_preserves_all_diagnostic_fields() {
        let error = response(r#"(err (diagnostic (span 2 10 14) (message "wrong type") (title "TYPE MISMATCH") (label "expected Bool") (notes ((note (span 1 3 8) (label "declared here")))) (hint "use a Bool")))"#).unwrap_err();
        assert_eq!(error.span, Span::new(2, 10, 14));
        assert_eq!(error.message, "wrong type");
        assert_eq!(error.title.as_deref(), Some("TYPE MISMATCH"));
        assert_eq!(error.label.as_deref(), Some("expected Bool"));
        assert_eq!(
            error.notes,
            vec![crate::diag::SecondarySpan {
                span: Span::new(1, 3, 8),
                label: "declared here".into()
            }]
        );
        assert_eq!(error.hint.as_deref(), Some("use a Bool"));
    }

    #[test]
    fn warm_service_shares_vm_collects_requests_and_preserves_diagnostics() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let frontend = SelfHostedFrontend::new(
            &Sysroot {
                stdlib: root.join("stdlib"),
                tools: Some(root.join("tools")),
                compiler: Some(root.join("compiler")),
            },
            true,
        )
        .unwrap();
        let clone = frontend.clone();
        assert!(Rc::ptr_eq(&frontend.service, &clone.service));
        let sources = BTreeMap::from([("m.gneiss".into(), "(module m) (define (id x) x)".into())]);
        let compiled = frontend.compile_project(&sources).unwrap();
        validate_compiled_project(&compiled).unwrap();
        let initial = frontend.service.borrow().vm.heap.live();
        for _ in 0..2 {
            clone.compile_project(&sources).unwrap();
        }
        assert_eq!(frontend.service.borrow().vm.heap.live(), initial);
        // Replacing the sole project cache root must release prior revisions.
        for revision in 0..128 {
            let edited = BTreeMap::from([(
                "m.gneiss".into(),
                format!("(module m) (define (id x) x) ; revision {revision}"),
            )]);
            clone.compile_project(&edited).unwrap();
        }
        clone.compile_project(&sources).unwrap();
        assert_eq!(frontend.service.borrow().vm.heap.live(), initial);
        let error = frontend
            .compile_eval(&EvalRequest {
                sources: &sources,
                module: "m",
                expr_source: "(if 1 2 3)",
                file_id: 1,
                module_scope: &compiled.modules["m"],
                type_decls: &compiled.core.types,
                globals: &BTreeMap::new(),
                roots: &BTreeMap::new(),
            })
            .unwrap_err();
        assert_eq!(error.span, Span::new(1, 4, 5));
        assert_eq!(
            error.message,
            "The condition of `if` must be `Bool`, got `Int`"
        );
        assert_eq!(error.title.as_deref(), Some("TYPE MISMATCH"));
        assert_eq!(error.label.as_deref(), Some("expected `Bool`, got `Int`"));
        let seed_error = SeedFrontend
            .compile_eval(&EvalRequest {
                sources: &sources,
                module: "m",
                expr_source: "(if 1 2 3)",
                file_id: 1,
                module_scope: &compiled.modules["m"],
                type_decls: &compiled.core.types,
                globals: &BTreeMap::new(),
                roots: &BTreeMap::new(),
            })
            .unwrap_err();
        assert_eq!(error.span, seed_error.span);
        assert_eq!(error.message, seed_error.message);
        assert_eq!(error.title, seed_error.title);
        assert_eq!(error.label, seed_error.label);
        let after_first_eval = frontend.service.borrow().vm.heap.live();
        assert!(frontend.service.borrow().cached_eval.is_some());
        for _ in 0..2 {
            let _ = frontend
                .compile_eval(&EvalRequest {
                    sources: &sources,
                    module: "m",
                    expr_source: "(if 1 2 3)",
                    file_id: 1,
                    module_scope: &compiled.modules["m"],
                    type_decls: &compiled.core.types,
                    globals: &BTreeMap::new(),
                    roots: &BTreeMap::new(),
                })
                .unwrap_err();
        }
        assert_eq!(frontend.service.borrow().vm.heap.live(), after_first_eval);
    }
}
