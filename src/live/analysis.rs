//! Candidate diagnostics are recovered independently of publication. Partial
//! inference is evidence for repair conditions, never executable Core.
use super::{check_purity, compatible_schemes, obstacles, repair::Condition, LiveSession};
use crate::{
    core::{ir::*, verify},
    diag::Diagnostic,
    resolve,
    syntax::{ast, parser},
    types::infer,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn analyze(
    session: &LiveSession,
    sources: &BTreeMap<String, String>,
    skipped: &BTreeSet<String>,
) -> (Option<(resolve::Program, CoreProgram)>, Vec<Condition>) {
    let resolved = resolve::resolve_sources(sources);
    let compiled = match &resolved {
        Ok(_) => session.frontend.compile(sources).and_then(|core| {
            verify::verify(&core)?;
            check_purity(&core)?;
            Ok(core)
        }),
        Err(diagnostic) => Err(diagnostic.clone()),
    };
    if let (Ok(program), Ok(core)) = (&resolved, &compiled) {
        let schemes = core
            .defs
            .iter()
            .map(|d| (d.id.clone(), d.scheme.clone()))
            .collect();
        let types = core.types.iter().map(|t| t.id).collect();
        let conditions = obstacles::scan(session, &schemes, &types, skipped);
        return (Some((program.clone(), core.clone())), conditions);
    }
    let original_error = compiled.expect_err("unsuccessful candidate has a diagnostic");
    let resolution_failed = resolved.is_err();
    let mut recovery = Recovery::new(session);
    let mut edited_callers = BTreeSet::new();
    if let Ok(program) = &resolved {
        for module in &program.modules {
            for def in &module.defs {
                let id = def_id(module, def);
                let old_source = session
                    .active_gen
                    .revisions
                    .get(&id)
                    .and_then(|revision| session.revisions.get(revision))
                    .and_then(|revision| {
                        session
                            .snapshots
                            .get(&revision.snapshot)
                            .and_then(|snapshot| snapshot.files.get(&revision.span.file_id))
                            .and_then(|file| {
                                file.text
                                    .get(revision.span.start as usize..revision.span.end as usize)
                            })
                    });
                let new_source = program
                    .sources
                    .get(def.span.file_id as usize)
                    .and_then(|file| {
                        file.text
                            .get(def.span.start as usize..def.span.end as usize)
                    });
                if old_source != new_source {
                    edited_callers.insert(id);
                }
            }
        }
    }
    match resolved {
        Ok(program) => {
            let present: BTreeSet<_> = program
                .modules
                .iter()
                .flat_map(|module| module.defs.iter().map(|def| def_id(module, def)))
                .collect();
            recovery.schemes.retain(|id, _| present.contains(id));
            recovery.types = program.types.iter().map(|t| t.id).collect();
            recovery.infer(&program);
        }
        Err(_) => recovery.resolve_subsets(session, sources, &original_error),
    }
    let mut conditions = Vec::new();
    for diagnostic in &recovery.errors {
        push_error(&mut conditions, diagnostic.clone());
    }
    for (caller, diagnostic) in &recovery.failed {
        let Some(revision) = session.active_gen.revisions.get(caller) else {
            push_error(&mut conditions, diagnostic.clone());
            continue;
        };
        let mut attributed = false;
        for dep in &session.revisions[revision].deps {
            let DepRef::Def {
                id,
                expected_scheme,
            } = dep
            else {
                continue;
            };
            let actual = recovery.schemes.get(id);
            if actual.is_none_or(|scheme| !compatible_schemes(expected_scheme, scheme)) {
                attributed = true;
                conditions.push(Condition::IncompatibleCaller {
                    def_id: caller.clone(),
                    changed_target: id.clone(),
                    expected_scheme: expected_scheme.clone(),
                    actual_scheme: actual.cloned(),
                    span: diagnostic.span,
                });
            }
        }
        // An edited caller may contain an independent error in addition to an
        // incompatible old dependency. Keep its concrete diagnostic rather than
        // claiming that changing the target alone will repair the edited form.
        if !attributed || edited_callers.contains(caller) {
            push_error(&mut conditions, diagnostic.clone());
        }
    }
    // Resolution and untrusted-frontend failures need their own condition even
    // if partial seed inference found no failures. Never permit a failed compile
    // to appear committable. Unrelated SCC failures retain separate diagnostics.
    if resolution_failed
        || !recovery
            .failed
            .values()
            .any(|d| same_error(d, &original_error))
    {
        push_error(&mut conditions, original_error);
    }
    conditions.extend(obstacles::scan(
        session,
        &recovery.schemes,
        &recovery.types,
        skipped,
    ));
    (None, conditions)
}

fn def_id(module: &resolve::ResolvedModule, def: &ast::Definition) -> DefId {
    DefId(format!("{}.{}", module.name, def.name))
}
fn same_error(a: &Diagnostic, b: &Diagnostic) -> bool {
    a.span == b.span && a.message == b.message
}
fn push_error(conditions: &mut Vec<Condition>, diagnostic: Diagnostic) {
    if !conditions.iter().any(|c| matches!(c, Condition::CompileError { diagnostic: old } if same_error(old, &diagnostic))) {
        conditions.push(Condition::CompileError { diagnostic });
    }
}

struct Recovery {
    schemes: BTreeMap<DefId, TypeScheme>,
    types: BTreeSet<TypeId>,
    failed: BTreeMap<DefId, Diagnostic>,
    errors: Vec<Diagnostic>,
}
impl Recovery {
    fn new(session: &LiveSession) -> Self {
        Self {
            schemes: session
                .core
                .defs
                .iter()
                .map(|d| (d.id.clone(), d.scheme.clone()))
                .collect(),
            types: session.active_gen.types.keys().copied().collect(),
            failed: BTreeMap::new(),
            errors: Vec::new(),
        }
    }
    fn infer(&mut self, program: &resolve::Program) {
        // Only independently successful candidate SCCs enter the inference
        // environment. Old schemes remain available solely to the obstacle scan
        // when a new scheme is unknown; they must not mask broken callers.
        let mut globals = BTreeMap::new();
        let mut recovered = CoreProgram {
            types: program.types.clone(),
            defs: vec![],
        };
        for module in &program.modules {
            let groups = match resolve::groups(&module.defs) {
                Ok(groups) => groups,
                Err(diagnostic) => {
                    for def in &module.defs {
                        self.failed.insert(def_id(module, def), diagnostic.clone());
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
                            self.schemes.insert(def.id.clone(), def.scheme.clone());
                            recovered.defs.push(def);
                        }
                    }
                    Err(diagnostic) => {
                        for index in group {
                            self.failed
                                .insert(def_id(module, &module.defs[index]), diagnostic.clone());
                        }
                    }
                }
            }
        }
        if let Err(diagnostic) = verify::verify(&recovered).and_then(|()| check_purity(&recovered))
        {
            self.errors.push(diagnostic);
        }
    }

    fn resolve_subsets(
        &mut self,
        session: &LiveSession,
        sources: &BTreeMap<String, String>,
        diagnostic: &Diagnostic,
    ) {
        // A missing selective import can prevent whole-project resolution after
        // undefine. Resolve each module's import closure independently, retaining
        // original file IDs by using empty placeholder modules for excluded files.
        // This recovers changed target schemes/types without modifying the proposal.
        let parsed: BTreeMap<_, _> = sources
            .iter()
            .enumerate()
            .filter_map(|(file, (path, text))| {
                parser::parse(file as u32, text)
                    .ok()
                    .map(|module| (module.name.clone(), (path, module)))
            })
            .collect();
        let removed_modules: BTreeSet<_> = session
            .active_gen
            .modules
            .iter()
            .filter(|(name, module)| {
                !parsed.contains_key(*name)
                    && module
                        .path
                        .as_ref()
                        .is_some_and(|path| !sources.contains_key(path))
            })
            .map(|(name, _)| name.as_str())
            .collect();
        self.schemes.retain(|id, _| {
            id.0.rsplit_once('.')
                .is_none_or(|(owner, _)| !removed_modules.contains(owner))
        });
        self.types.retain(|id| {
            session.active_gen.types.get(id).is_none_or(|ty| {
                ty.name
                    .rsplit_once('.')
                    .is_none_or(|(owner, _)| !removed_modules.contains(owner))
            })
        });
        for (_, module) in parsed.values() {
            let mut present: BTreeSet<_> = module
                .defs
                .iter()
                .map(|d| format!("{}.{}", module.name, d.name))
                .collect();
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
                        present.insert(format!("{}.{prefix}-{field}", module.name));
                        present.insert(format!("{}.{prefix}-with-{field}", module.name));
                    }
                }
            }
            self.schemes.retain(|id, _| {
                id.0.rsplit_once('.').map(|(owner, _)| owner) != Some(module.name.as_str())
                    || present.contains(&id.0)
            });
        }
        let mut done = BTreeSet::new();
        for name in parsed.keys() {
            if done.contains(name) {
                continue;
            }
            let mut pending = vec![name.clone()];
            let mut closure = BTreeSet::new();
            while let Some(name) = pending.pop() {
                if closure.insert(name.clone()) {
                    if let Some((_, module)) = parsed.get(&name) {
                        pending.extend(module.imports.iter().map(|i| i.module.clone()));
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
                .map(|(index, (path, source))| {
                    (
                        path.clone(),
                        if included.contains(path) {
                            source.clone()
                        } else {
                            format!("(module repair_placeholder_{index})")
                        },
                    )
                })
                .collect();
            if let Ok(program) = resolve::resolve_sources(&subset) {
                for module in &program.modules {
                    if closure.contains(&module.name) {
                        self.types.retain(|id| {
                            session.active_gen.types.get(id).is_none_or(|ty| {
                                ty.name.rsplit_once('.').map(|(owner, _)| owner)
                                    != Some(module.name.as_str())
                            })
                        });
                    }
                }
                self.types.extend(program.types.iter().map(|ty| ty.id));
                self.infer(&program);
                done.extend(closure);
            }
        }
        // Unresolved importers cannot compile. Attribute removed definitions
        // from their verified dependencies while retaining the resolution error.
        for (name, (_, module)) in &parsed {
            if !done.contains(name) {
                for def in &module.defs {
                    self.failed
                        .insert(DefId(format!("{name}.{}", def.name)), diagnostic.clone());
                }
            }
        }
    }
}
