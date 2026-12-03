//! Link a freshly compiled harness module against the currently running image.
//! Resolution and inference run in the harness; verification covers every
//! unchanged caller as well as the replacement definitions.
use super::*;

fn relocate(expr: &mut CoreExpr, files: &[u32]) -> KResult<()> {
    let mut todo = vec![expr];
    while let Some(expr) = todo.pop() {
        let span = match expr {
            CoreExpr::Lit { span, .. }
            | CoreExpr::Local { span, .. }
            | CoreExpr::Global { span, .. }
            | CoreExpr::Prim { span, .. }
            | CoreExpr::Ctor { span, .. } => span,
            CoreExpr::Lam { body, span, .. } => {
                todo.push(body);
                span
            }
            CoreExpr::App { func, arg, span } => {
                todo.extend([func.as_mut(), arg.as_mut()]);
                span
            }
            CoreExpr::Let {
                rhs, body, span, ..
            } => {
                todo.extend([rhs.as_mut(), body.as_mut()]);
                span
            }
            CoreExpr::LetRec {
                bindings,
                body,
                span,
                ..
            } => {
                todo.push(body);
                todo.extend(bindings.iter_mut().map(|b| &mut b.rhs));
                span
            }
            CoreExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                todo.extend([cond.as_mut(), then_br.as_mut(), else_br.as_mut()]);
                span
            }
            CoreExpr::Case {
                scrutinee,
                arms,
                default,
                span,
                ..
            } => {
                todo.push(scrutinee);
                todo.extend(default.as_deref_mut());
                todo.extend(arms.iter_mut().map(|arm| match arm {
                    CoreCaseArm::Lit { body, .. } | CoreCaseArm::Ctor { body, .. } => body,
                }));
                span
            }
            CoreExpr::VecLit { elems, span, .. } => {
                todo.extend(elems);
                span
            }
        };
        span.file_id = *files
            .get(span.file_id as usize)
            .ok_or_else(|| invalid("unknown source file in edited Core"))?;
    }
    Ok(())
}

impl Control {
    pub(super) fn harness_module(&self, arg: &Sexp) -> KResult<String> {
        let name = string(arg)?;
        let session = &self.harness;
        let module = session
            .active_gen
            .modules
            .get(name)
            .ok_or_else(|| ("unknown-module", format!("unknown harness module {name}")))?;
        let path = module.path.as_deref().unwrap_or(name);
        let imports = kernel_wire::list(
            module
                .forms
                .iter()
                .filter(|form| form.kind == "import")
                .filter_map(|form| form.name.as_ref())
                .map(|name| quote(name)),
        );
        let schemes = kernel_wire::list(module.values.values().filter_map(|item| {
            let resolve::ValueRef::Global(id) = item else {
                return None;
            };
            let rev = session.active_gen.revisions.get(id)?;
            Some(format!(
                "({} {})",
                quote(&id.0),
                frontend::scheme_doc(&session.revisions[rev].scheme)
            ))
        }));
        Ok(format!(
            "(path {}) (source {}) (imports {imports}) (schemes {schemes})",
            quote(path),
            quote(&module.source)
        ))
    }

    pub(super) fn stage_harness_module(&mut self, args: &[Sexp]) -> KResult<String> {
        let [generation, fragment, module, path, source, file_paths, public_names] = args else {
            return Err(invalid(
                "expected generation, Core, module, path, source, fragment file paths and exported values",
            ));
        };
        let module = string(module)?;
        let source = string(source)?;
        self.stage_harness_with(number(generation)?, |s| {
            let diagnostic = |d: crate::diag::Diagnostic| ("compile-error", d.to_string());
            let mut fragment =
                crate::core::sexp::parse_core(0, string(fragment)?).map_err(diagnostic)?;
            let current =
                s.active_gen.modules.get(module).ok_or_else(|| {
                    ("unknown-module", format!("unknown harness module {module}"))
                })?;
            let snapshot = s
                .active_snapshot
                .and_then(|id| s.snapshots.get(&id))
                .ok_or_else(|| invalid("missing active harness source snapshot"))?;
            let mut files = snapshot.files.clone();
            let file = files
                .get_mut(&current.file_id)
                .ok_or_else(|| invalid("missing harness module source"))?;
            let actual_path = file.path.to_string_lossy();
            if string(path)? != actual_path {
                return Err(invalid("module path differs from active harness source"));
            }
            if crate::live::source_header(current.file_id, source)
                .map_err(diagnostic)?
                .name
                != module
            {
                return Err(invalid("source declares a different module"));
            }
            let file_id = current.file_id;
            let by_path: BTreeMap<_, _> = s
                .active_gen
                .modules
                .values()
                .filter_map(|module| Some((module.path.as_deref()?, module.file_id)))
                .collect();
            let relocated = list(file_paths)?
                .iter()
                .map(|item| {
                    by_path
                        .get(string(item)?)
                        .copied()
                        .ok_or_else(|| invalid("edited Core refers to an unknown source path"))
                })
                .collect::<KResult<Vec<_>>>()?;
            let local = |name: &str| {
                name.rsplit_once('.')
                    .is_some_and(|(owner, _)| owner == module)
            };
            if fragment.defs.iter().any(|d| !local(&d.id.0)) {
                return Err(invalid(
                    "edited definitions must belong to the requested module",
                ));
            }
            // A body edit can change an inferred export or a nominal type
            // whose field refers through a retargeted import. Recompile the
            // callers when linking would change their visible interface.
            let public = list(public_names)?
                .iter()
                .map(string)
                .collect::<KResult<BTreeSet<_>>>()?;
            let changed_signature = fragment.defs.iter().any(|d| {
                let Some((_, name)) = d.id.0.rsplit_once('.') else {
                    return false;
                };
                public.contains(name)
                    && s.active_gen.revisions.get(&d.id).is_none_or(|rev| {
                        !store::compatible_schemes(&d.scheme, &s.revisions[rev].scheme)
                    })
            });
            let local_types = |core: &CoreProgram| {
                core.types
                    .iter()
                    .filter(|t| local(&t.name))
                    .map(|t| t.id)
                    .collect::<BTreeSet<_>>()
            };
            if changed_signature || local_types(&fragment) != local_types(&s.core) {
                return Err(("interface-changed", "module interface changed".into()));
            }
            file.text = source.into();
            let mut sources = s.sources.clone();
            sources.insert(actual_path.into_owned(), source.into());
            let mut core = s.core.clone();
            core.defs.retain(|d| !local(&d.id.0));
            for def in &mut fragment.defs {
                def.span.file_id = file_id;
                relocate(&mut def.body, &relocated)?;
            }
            core.defs.extend(fragment.defs);
            // Prelude types are shared by both images. A compiler cannot reuse
            // an active nominal identity for a different layout.
            core.types.retain(|ty| !local(&ty.name));
            for mut ty in fragment.types {
                if let Some(old) = s.active_gen.types.get(&ty.id) {
                    if old.name != ty.name || old.params != ty.params || old.ctors != ty.ctors {
                        return Err((
                            "incompatible-type",
                            format!("changed layout for {}", old.name),
                        ));
                    }
                } else if !local(&ty.name) {
                    return Err(invalid("edited types must belong to the requested module"));
                }
                if local(&ty.name) {
                    ty.span.file_id = file_id;
                    core.types.push(ty);
                }
            }
            let state = check_abi(&core)?;
            let active_state = &s.revisions[&s.active_gen.revisions[&entry("init-state")]]
                .scheme
                .body;
            if &state != active_state {
                return Err((
                    "harness-abi",
                    "incompatible retained harness state type".into(),
                ));
            }
            let project = CompiledProject::from_core_sources(
                core,
                MAIN.into(),
                files.into_values().collect(),
            )
            .map_err(diagnostic)?;
            validate_compiled_project(&project).map_err(diagnostic)?;
            let schemes = project
                .core
                .defs
                .iter()
                .map(|d| (d.id.clone(), d.scheme.clone()))
                .collect();
            let types = project.core.types.iter().map(|t| t.id).collect();
            if let Some(condition) =
                crate::live::obstacles::scan(s, &schemes, &types, &BTreeSet::new()).first()
            {
                return Err(("live-obstacle", ops::condition(condition)));
            }
            s.stage_publication(sources, project).map_err(diagnostic)?;
            Ok(())
        })
    }
}
