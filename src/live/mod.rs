//! Verified, transactional live evaluation and compatible publication.
pub mod splice;
pub mod store;
use crate::{
    core::{ir::*, verify},
    diag::{Diagnostic, Result},
    resolve,
    span::Span,
    syntax::{ast, lexer, parser},
    types::infer,
    vm::{
        bytecode::{CodeId, CodeStore, GenTable, RevisionId},
        compile,
        heap::{GlobalId, Object, Value},
        vm::Vm,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};
pub use store::*;

pub trait Frontend {
    fn compile(&self, sources: &BTreeMap<String, String>) -> Result<CoreProgram>;
    fn eval(
        &self,
        program: &resolve::Program,
        globals: &BTreeMap<DefId, TypeScheme>,
    ) -> Result<CoreProgram> {
        infer::infer_with_globals(program, globals)
    }
}
#[derive(Default)]
pub struct SeedFrontend;
impl Frontend for SeedFrontend {
    fn compile(&self, sources: &BTreeMap<String, String>) -> Result<CoreProgram> {
        infer::infer(&resolve::resolve_sources(sources)?)
    }
}
#[derive(Clone, Debug)]
pub struct EvalOutput {
    pub value: Value,
    pub ty: CoreType,
    pub stdout: String,
    pub stderr: String,
    pub gen: GenId,
    pub revision: RevisionId,
}
#[derive(Clone, Debug)]
pub enum PublishOutcome {
    Published {
        new_gen: GenId,
        updated_defs: Vec<DefId>,
        unchanged_defs: Vec<DefId>,
    },
    Rejected {
        diagnostic: Diagnostic,
    },
    NeedsRepair {
        diagnostic: Diagnostic,
    },
}
pub struct LiveSession {
    pub active_gen: Rc<Generation>,
    pub roots: BTreeMap<String, LiveRoot>,
    pub revisions: BTreeMap<RevisionId, Revision>,
    pub snapshots: BTreeMap<SnapshotId, SourceSnapshot>,
    pub vm: Vm,
    frontend: Box<dyn Frontend>,
    core: CoreProgram,
    sources: BTreeMap<String, String>,
    next_snapshot: u64,
}
impl LiveSession {
    pub fn from_sources(sources: BTreeMap<String, String>) -> Result<Self> {
        Self::with_frontend(sources, Box::new(SeedFrontend))
    }
    pub fn with_frontend(
        sources: BTreeMap<String, String>,
        frontend: Box<dyn Frontend>,
    ) -> Result<Self> {
        let table = Rc::new(GenTable::default());
        let mut session = Self {
            active_gen: Rc::new(Generation {
                id: GenId(0),
                table: table.clone(),
                modules: BTreeMap::new(),
                types: BTreeMap::new(),
                type_metadata: BTreeMap::new(),
                revisions: BTreeMap::new(),
                constants: BTreeMap::new(),
                type_dependents: BTreeMap::new(),
                def_dependents: BTreeMap::new(),
            }),
            roots: BTreeMap::new(),
            revisions: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            vm: Vm::new_live(CodeStore::default(), table),
            frontend,
            core: CoreProgram::default(),
            sources: BTreeMap::new(),
            next_snapshot: 1,
        };
        match session.publish(sources) {
            PublishOutcome::Published { .. } => Ok(session),
            PublishOutcome::Rejected { diagnostic }
            | PublishOutcome::NeedsRepair { diagnostic } => Err(diagnostic),
        }
    }
    pub fn load_project(&mut self, sources: BTreeMap<String, String>) -> PublishOutcome {
        self.publish(sources)
    }
    pub fn apply_edits(&mut self, edits: BTreeMap<String, String>) -> PublishOutcome {
        let mut sources = self.sources.clone();
        for (key, source) in edits {
            let path = self
                .active_gen
                .modules
                .get(&key)
                .and_then(|m| m.path.clone())
                .unwrap_or(key);
            sources.insert(path, source);
        }
        self.publish(sources)
    }
    pub fn load_module(&mut self, path: Option<&str>, source: &str) -> PublishOutcome {
        let module = match parser::parse(0, source) {
            Ok(m) => m,
            Err(diagnostic) => return PublishOutcome::Rejected { diagnostic },
        };
        let key = self
            .active_gen
            .modules
            .get(&module.name)
            .and_then(|m| m.path.clone())
            .unwrap_or_else(|| path.unwrap_or(&module.name).to_owned());
        self.apply_edits(BTreeMap::from([(key, source.to_owned())]))
    }
    pub fn define_form(&mut self, module: &str, source: &str) -> PublishOutcome {
        self.splice_update(module, |m| {
            splice::define_form(m.file_id, &m.source, source)
        })
    }
    pub fn undefine(&mut self, module: &str, name: &str) -> PublishOutcome {
        self.splice_update(module, |m| splice::undefine(m.file_id, &m.source, name))
    }
    fn splice_update(
        &mut self,
        module: &str,
        edit: impl FnOnce(&LoadedModule) -> Result<String>,
    ) -> PublishOutcome {
        let Some(m) = self.active_gen.modules.get(module) else {
            return PublishOutcome::Rejected {
                diagnostic: Diagnostic::new(Span::default(), format!("unknown module {module}")),
            };
        };
        let source = match edit(m) {
            Ok(s) => s,
            Err(diagnostic) => return PublishOutcome::Rejected { diagnostic },
        };
        self.apply_edits(BTreeMap::from([(module.to_owned(), source)]))
    }
    fn publish(&mut self, sources: BTreeMap<String, String>) -> PublishOutcome {
        let prepared = (|| -> Result<_> {
            let resolved = resolve::resolve_sources(&sources)?;
            let core = self.frontend.compile(&sources)?;
            verify::verify(&core)?;
            check_purity(&core)?;
            Ok((resolved, core))
        })();
        let (resolved, core) = match prepared {
            Ok(p) => p,
            Err(diagnostic) => return PublishOutcome::Rejected { diagnostic },
        };
        if let Some(diagnostic) = self.obstacle(&core) {
            return PublishOutcome::NeedsRepair { diagnostic };
        }
        match self.stage_publication(sources, resolved, core) {
            Ok(outcome) => outcome,
            Err(diagnostic) => PublishOutcome::Rejected { diagnostic },
        }
    }
    fn stage_publication(
        &mut self,
        sources: BTreeMap<String, String>,
        resolved: resolve::Program,
        core: CoreProgram,
    ) -> Result<PublishOutcome> {
        let ids = revision_ids(&core);
        let mut table = (*self.active_gen.table).clone();
        let current: BTreeSet<_> = core.defs.iter().map(|d| d.id.clone()).collect();
        table.definitions.retain(|id, _| current.contains(id));
        for d in &core.defs {
            if !table.definitions.contains_key(&d.id) {
                let gid = GlobalId(table.names.len() as u32);
                table.names.push(d.id.clone());
                table.code.push(0);
                table.definitions.insert(d.id.clone(), gid);
            }
        }
        let snapshot = SnapshotId(self.next_snapshot);
        let mut revisions = self.revisions.clone();
        let mut store = self.vm.code_store.clone();
        let docs: BTreeMap<_, _> = resolved
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                splice::docs(index as u32, &source.text).map(|docs| (index as u32, docs))
            })
            .collect::<Result<_>>()?;
        let mut updated_defs = Vec::new();
        let mut unchanged_defs = Vec::new();
        for d in &core.defs {
            let id = ids[&d.id];
            if self.active_gen.revisions.get(&d.id) == Some(&id) {
                unchanged_defs.push(d.id.clone());
            } else {
                updated_defs.push(d.id.clone());
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = revisions.entry(id) {
                let (entry_code, code_ids) = compile::compile_live_verified(
                    &core,
                    d,
                    id,
                    Some(d.id.clone()),
                    &table,
                    &mut store,
                )?;

                entry.insert(Revision {
                    id,
                    def_id: Some(d.id.clone()),
                    core_def: d.clone(),
                    scheme: d.scheme.clone(),
                    deps: d.deps.clone(),
                    code_ids,
                    entry_code,
                    is_function: matches!(d.body, CoreExpr::Lam { .. }),
                    snapshot,
                    span: d.span,
                    doc: docs
                        .get(&d.span.file_id)
                        .and_then(|file| file.get(d.id.0.rsplit('.').next().unwrap()))
                        .cloned(),
                });
            }
            table.code[table.definitions[&d.id].0 as usize] = revisions[&id].entry_code.0 as usize;
        }
        let functions = core
            .defs
            .iter()
            .filter(|d| matches!(d.body, CoreExpr::Lam { .. }))
            .map(|d| d.id.clone())
            .collect();
        let table = Rc::new(table);
        let mut vm = self.vm.clone();
        vm.install_live(store, table.clone(), functions);
        vm.set_live_roots(self.roots.values().map(|r| r.value).collect());
        for id in &updated_defs {
            vm.clear_global(table.definitions[id]);
        }
        // Core definitions are emitted dependency-first by the seed, but custom
        // frontends need not preserve that order.
        fn initialize(
            id: &DefId,
            defs: &BTreeMap<DefId, &CoreDef>,
            seen: &mut BTreeSet<DefId>,
            vm: &mut Vm,
        ) -> Result<()> {
            if !seen.insert(id.clone()) {
                return Ok(());
            }
            for dep in &defs[id].deps {
                if let DepRef::Def { id, .. } = dep {
                    initialize(id, defs, seen, vm)?;
                }
            }
            vm.initialize_def(id)
                .map_err(|e| Diagnostic::new(e.span, e.message))?;
            Ok(())
        }
        let defs = core.defs.iter().map(|d| (d.id.clone(), d)).collect();
        let mut seen = BTreeSet::new();
        for d in &core.defs {
            initialize(&d.id, &defs, &mut seen, &mut vm)?;
        }
        let (modules, type_metadata) = module_metadata(&resolved)?;
        let mut type_dependents: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        let mut def_dependents: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for d in &core.defs {
            for dep in &d.deps {
                match dep {
                    DepRef::Def { id, .. } => {
                        def_dependents
                            .entry(id.clone())
                            .or_default()
                            .insert(d.id.clone());
                    }
                    DepRef::Type { id } => {
                        type_dependents.entry(*id).or_default().insert(d.id.clone());
                    }
                }
            }
        }
        let new_gen = GenId(self.active_gen.id.0 + 1);
        let generation = Generation {
            id: new_gen,
            table,
            modules,
            types: core.types.iter().map(|t| (t.id, t.clone())).collect(),
            type_metadata,
            revisions: ids,
            constants: vm.constants(),
            type_dependents,
            def_dependents,
        };
        self.snapshots.insert(
            snapshot,
            SourceSnapshot {
                id: snapshot,
                files: resolved
                    .sources
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| (i as u32, f))
                    .collect(),
            },
        );
        self.next_snapshot += 1;
        self.vm = vm;
        self.revisions = revisions;
        self.active_gen = Rc::new(generation);
        self.core = core;
        self.sources = sources;
        Ok(PublishOutcome::Published {
            new_gen,
            updated_defs,
            unchanged_defs,
        })
    }
    fn obstacle(&self, candidate: &CoreProgram) -> Option<Diagnostic> {
        let schemes: BTreeMap<_, _> = candidate.defs.iter().map(|d| (&d.id, &d.scheme)).collect();
        let types: BTreeSet<_> = candidate.types.iter().map(|t| t.id).collect();
        let incompatible = |deps: &[DepRef]| {
            deps.iter().any(|dep| match dep {
                DepRef::Def {
                    id,
                    expected_scheme,
                } => schemes
                    .get(id)
                    .is_none_or(|actual| !compatible_schemes(expected_scheme, actual)),
                DepRef::Type { id } => !types.contains(id),
            })
        };
        fn has_removed_type(ty: &CoreType, types: &BTreeSet<TypeId>) -> bool {
            match ty {
                CoreType::Adt(id, args) => {
                    !types.contains(id) || args.iter().any(|t| has_removed_type(t, types))
                }
                CoreType::Fun(a, b) => has_removed_type(a, types) || has_removed_type(b, types),
                CoreType::Vec(t) | CoreType::IntMap(t) | CoreType::StrMap(t) => {
                    has_removed_type(t, types)
                }
                _ => false,
            }
        }
        for root in self.roots.values() {
            let span = root
                .origin_revision
                .and_then(|id| self.revisions.get(&id))
                .map_or(Span::default(), |r| r.span);
            let error = || Diagnostic::new(span, format!("incompatible live root {}", root.name));
            if has_removed_type(&root.ty, &types) {
                return Some(error());
            }
            let mut todo = vec![root.value];
            let mut seen = BTreeSet::new();
            while let Some(value) = todo.pop() {
                match value {
                    Value::Global(gid) => {
                        let id = &self.active_gen.table.names[gid.0 as usize];
                        let old = &self.revisions[&self.active_gen.revisions[id]].scheme;
                        if schemes
                            .get(id)
                            .is_none_or(|new| !compatible_schemes(old, new))
                        {
                            return Some(error());
                        }
                    }
                    Value::Heap(id) if seen.insert(id) => match self.vm.heap.get(id) {
                        Object::Closure { code, multi, env } => {
                            for code in std::iter::once(*code).chain(multi.map(|(_, code)| code)) {
                                let meta = &self.vm.code_store.get(CodeId(code as u32)).meta;
                                if self
                                    .revisions
                                    .get(&meta.revision)
                                    .is_some_and(|r| incompatible(&r.deps))
                                {
                                    return Some(error());
                                }
                            }
                            todo.extend(env);
                        }
                        Object::Adt(ctor, values)
                        | Object::Ctor {
                            ctor, args: values, ..
                        } => {
                            if !types.contains(&ctor.ty) {
                                return Some(error());
                            }
                            todo.extend(values);
                        }
                        Object::Vector(values) | Object::Prim { args: values, .. } => {
                            todo.extend(values)
                        }
                        Object::IntMap(map) => map.for_each_value(&mut |v| todo.push(*v)),
                        Object::StrMap(map) => map.for_each_value(&mut |v| todo.push(*v)),
                        Object::String(_) => (),
                    },
                    _ => (),
                }
            }
        }
        None
    }
    pub fn eval(
        &mut self,
        module: Option<&str>,
        expr_source: &str,
        bind_root: Option<&str>,
    ) -> Result<EvalOutput> {
        let module = module
            .map(str::to_owned)
            .or_else(|| self.active_gen.modules.keys().next().cloned())
            .ok_or_else(|| Diagnostic::new(Span::default(), "eval needs a module"))?;
        let scope =
            self.active_gen.modules.get(&module).ok_or_else(|| {
                Diagnostic::new(Span::default(), format!("unknown module {module}"))
            })?;
        let file_id = self.active_gen.modules.len() as u32;
        let forms = lexer::read(file_id, expr_source)?;
        if forms.len() != 1 {
            return Err(Diagnostic::new(
                Span::new(file_id, 0, expr_source.len()),
                "eval requires one expression",
            ));
        }
        let expression = parser::expr(&forms[0])?;
        let span = expression.span;
        let eval_id = DefId(format!("$eval.{}", self.next_snapshot));
        let name = format!("eval{}", self.next_snapshot);
        let mut values = scope.values.clone();
        let mut globals: BTreeMap<_, _> = self
            .core
            .defs
            .iter()
            .map(|d| (d.id.clone(), d.scheme.clone()))
            .collect();
        let mut root_ids = BTreeMap::new();
        for root in self.roots.values() {
            let id = DefId(format!("$root.{}", root.name));
            values.insert(root.name.clone(), resolve::ValueRef::Global(id.clone()));
            let mut vars = BTreeSet::new();
            crate::types::lower::free(&root.ty, &mut vars);
            globals.insert(
                id.clone(),
                TypeScheme {
                    vars: vars.into_iter().collect(),
                    body: root.ty.clone(),
                },
            );
            // Fresh local IDs are chosen after inference below.
            root_ids.insert(id, root.clone());
        }
        let program = resolve::Program {
            modules: vec![resolve::ResolvedModule {
                name: "$eval".into(),
                defs: vec![ast::Definition {
                    name,
                    annotation: None,
                    value: expression,
                    span,
                }],
                values,
                types: scope.types.clone(),
            }],
            types: self.core.types.clone(),
            entry: String::new(),
            sources: vec![],
        };
        let mut inferred = self.frontend.eval(&program, &globals)?;
        if inferred.defs.len() != 1 {
            return Err(Diagnostic::new(
                span,
                "eval frontend must return one definition",
            ));
        }
        let mut def = inferred.defs.remove(0);
        def.id = eval_id;
        let result_ty = def.scheme.body.clone();
        root_ids.retain(|id, _| {
            def.deps
                .iter()
                .any(|dep| matches!(dep, DepRef::Def { id: target, .. } if target == id))
        });
        // Root references become lexical parameters. Returned closures capture
        // actual values, rather than temporary globals or source re-evaluation.
        let mut max_local = 0;
        walk_expr(&mut def.body, &mut |e| match e {
            CoreExpr::Local { id, .. }
            | CoreExpr::Lam { param: id, .. }
            | CoreExpr::Let { id, .. } => max_local = max_local.max(id.0 + 1),
            CoreExpr::LetRec { bindings, .. } => {
                for b in bindings {
                    max_local = max_local.max(b.id.0 + 1);
                }
            }
            CoreExpr::Case { arms, .. } => {
                for arm in arms {
                    if let CoreCaseArm::Ctor { binders, .. } = arm {
                        for (id, _) in binders {
                            max_local = max_local.max(id.0 + 1);
                        }
                    }
                }
            }
            _ => (),
        });
        let mut parameters = Vec::<(CoreType, Value)>::new();
        let mut instances = BTreeMap::new();
        walk_expr(&mut def.body, &mut |e| {
            if let CoreExpr::Global { id, ty_args, span } = e {
                if let Some(root) = root_ids.get(id) {
                    let key = (id.clone(), ty_args.clone());
                    let index = *instances.entry(key).or_insert_with(|| {
                        let scheme = &globals[id];
                        let substitutions = scheme
                            .vars
                            .iter()
                            .copied()
                            .zip(ty_args.iter().cloned())
                            .collect();
                        let ty = crate::types::lower::substitute(&scheme.body, &substitutions);
                        let index = parameters.len();
                        parameters.push((ty, root.value));
                        index
                    });
                    *e = CoreExpr::Local {
                        id: LocalId(max_local + index as u32),
                        ty_args: vec![],
                        span: *span,
                    };
                }
            }
        });
        for (index, (ty, _)) in parameters.iter().enumerate().rev() {
            def.body = CoreExpr::Lam {
                param: LocalId(max_local + index as u32),
                param_ty: ty.clone(),
                body: Box::new(def.body),
                span,
            };
            def.scheme.body = CoreType::fun(ty.clone(), def.scheme.body);
        }
        def.deps
            .retain(|dep| !matches!(dep, DepRef::Def { id, .. } if root_ids.contains_key(id)));
        let mut checked = self.core.clone();
        checked.defs.push(def.clone());
        verify::verify(&checked)?;
        let revision = revision_ids(&checked)[&def.id];
        let mut vm = self.vm.clone();
        let (entry_code, code_ids) = compile::compile_live_verified(
            &checked,
            &def,
            revision,
            None,
            &self.active_gen.table,
            &mut vm.code_store,
        )?;
        vm.stdout.clear();
        vm.stderr.clear();
        vm.set_live_roots(self.roots.values().map(|r| r.value).collect());
        let mut value = vm
            .eval_live(entry_code)
            .map_err(|e| Diagnostic::new(e.span, e.message))?;
        for (_, argument) in parameters {
            value = vm
                .call(value, argument)
                .map_err(|e| Diagnostic::new(e.span, e.message))?;
        }
        let snapshot = SnapshotId(self.next_snapshot);
        let mut files = BTreeMap::new();
        files.insert(
            file_id,
            resolve::SourceFile {
                path: "<eval>".into(),
                text: expr_source.into(),
            },
        );
        self.snapshots.insert(
            snapshot,
            SourceSnapshot {
                id: snapshot,
                files,
            },
        );
        self.revisions.insert(
            revision,
            Revision {
                id: revision,
                def_id: None,
                core_def: def.clone(),
                scheme: def.scheme.clone(),
                deps: def.deps.clone(),
                code_ids,
                entry_code,
                is_function: matches!(def.body, CoreExpr::Lam { .. }),
                snapshot,
                span,
                doc: None,
            },
        );
        if let Some(name) = bind_root {
            self.roots.insert(
                name.to_owned(),
                LiveRoot {
                    name: name.to_owned(),
                    value,
                    ty: result_ty.clone(),
                    created_gen: self.active_gen.id,
                    origin_revision: Some(revision),
                },
            );
        }
        let output = EvalOutput {
            value,
            ty: result_ty,
            stdout: vm.stdout.clone(),
            stderr: vm.stderr.clone(),
            gen: self.active_gen.id,
            revision,
        };
        vm.set_live_roots(self.roots.values().map(|r| r.value).collect());
        self.vm = vm;
        self.next_snapshot += 1;
        Ok(output)
    }
}
fn walk_expr(expr: &mut CoreExpr, visit: &mut impl FnMut(&mut CoreExpr)) {
    visit(expr);
    match expr {
        CoreExpr::Lam { body, .. } => walk_expr(body, visit),
        CoreExpr::App { func, arg, .. } => {
            walk_expr(func, visit);
            walk_expr(arg, visit);
        }
        CoreExpr::Let { rhs, body, .. } => {
            walk_expr(rhs, visit);
            walk_expr(body, visit);
        }
        CoreExpr::LetRec { bindings, body, .. } => {
            for b in bindings {
                walk_expr(&mut b.rhs, visit);
            }
            walk_expr(body, visit);
        }
        CoreExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            walk_expr(cond, visit);
            walk_expr(then_br, visit);
            walk_expr(else_br, visit);
        }
        CoreExpr::Case {
            scrutinee,
            arms,
            default,
            ..
        } => {
            walk_expr(scrutinee, visit);
            for arm in arms {
                match arm {
                    CoreCaseArm::Ctor { body, .. } | CoreCaseArm::Lit { body, .. } => {
                        walk_expr(body, visit)
                    }
                }
            }
            if let Some(body) = default {
                walk_expr(body, visit);
            }
        }
        CoreExpr::VecLit { elems, .. } => {
            for e in elems {
                walk_expr(e, visit);
            }
        }
        _ => (),
    }
}
