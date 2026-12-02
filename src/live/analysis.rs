//! Candidate recovery is evidence for repair, never executable Core.
use super::{
    check_purity, compatible_schemes, obstacles, repair::Condition, validate_compiled_project,
    CompiledProject, LiveSession,
};
use crate::{core::ir::*, diag::Diagnostic};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn analyze(
    session: &LiveSession,
    sources: &BTreeMap<String, String>,
    skipped: &BTreeSet<String>,
) -> (
    Option<CompiledProject>,
    Vec<Condition>,
    BTreeMap<TypeId, CoreTypeDecl>,
) {
    let compiled = session
        .frontend
        .compile_project(sources)
        .and_then(|compiled| {
            validate_compiled_project(&compiled)?;
            check_purity(&compiled.core)?;
            Ok(compiled)
        });
    let original_error = match compiled {
        Ok(compiled) => {
            let schemes = compiled
                .core
                .defs
                .iter()
                .map(|d| (d.id.clone(), d.scheme.clone()))
                .collect();
            let types = compiled.core.types.iter().map(|t| t.id).collect();
            let conditions = obstacles::scan(session, &schemes, &types, skipped);
            let types = compiled
                .core
                .types
                .iter()
                .map(|t| (t.id, t.clone()))
                .collect();
            return (Some(compiled), conditions, types);
        }
        Err(error) => error,
    };
    let fallback = session
        .core
        .defs
        .iter()
        .map(|d| (d.id.clone(), d.scheme.clone()))
        .collect();
    let recovery = session.frontend.recover_project(sources, &fallback);
    let source_forms: BTreeMap<_, BTreeMap<_, _>> = sources
        .iter()
        .map(|(path, source)| {
            let forms = crate::syntax::lexer::read(0, source).unwrap_or_default();
            let definitions = forms
                .iter()
                .filter_map(|form| {
                    let crate::syntax::lexer::SexpKind::List(_, parts) = &form.kind else {
                        return None;
                    };
                    if !matches!(
                        parts.first().and_then(|p| p.atom()),
                        Some("define" | "define-fn")
                    ) {
                        return None;
                    }
                    let name = parts.get(1).and_then(|p| {
                        p.atom().or_else(|| match &p.kind {
                            crate::syntax::lexer::SexpKind::List(_, names) => {
                                names.first().and_then(|p| p.atom())
                            }
                            _ => None,
                        })
                    })?;
                    Some((
                        name.to_owned(),
                        source
                            .get(form.span.start as usize..form.span.end as usize)
                            .unwrap_or(""),
                    ))
                })
                .collect();
            (path.as_str(), definitions)
        })
        .collect();
    let edited_callers: BTreeSet<_> = session
        .active_gen
        .revisions
        .iter()
        .filter_map(|(id, revision)| {
            let revision = &session.revisions[revision];
            let old_file = session
                .snapshots
                .get(&revision.snapshot)
                .and_then(|s| s.files.get(&revision.span.file_id));
            let unchanged = old_file.is_some_and(|file| {
                let old = file
                    .text
                    .get(revision.span.start as usize..revision.span.end as usize);
                let name = id.0.rsplit('.').next().unwrap_or("");
                let new = source_forms
                    .get(file.path.to_string_lossy().as_ref())
                    .and_then(|forms| forms.get(name))
                    .copied();
                old == new
            });
            (!unchanged).then(|| id.clone())
        })
        .collect();
    let mut conditions = Vec::new();
    for diagnostic in &recovery.errors {
        push_error(&mut conditions, diagnostic.clone());
    }
    for (caller, diagnostic) in &recovery.failed_defs {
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
    if !recovery
        .failed_defs
        .values()
        .any(|d| same_error(d, &original_error))
    {
        push_error(&mut conditions, original_error);
    }
    conditions.extend(obstacles::scan(
        session,
        &recovery.schemes,
        &recovery.types.keys().copied().collect(),
        skipped,
    ));
    (None, conditions, recovery.types)
}

fn same_error(a: &Diagnostic, b: &Diagnostic) -> bool {
    a.span == b.span && a.message == b.message
}
fn push_error(conditions: &mut Vec<Condition>, diagnostic: Diagnostic) {
    if !conditions.iter().any(|c| matches!(c, Condition::CompileError { diagnostic: old } if same_error(old, &diagnostic))) {
        conditions.push(Condition::CompileError { diagnostic });
    }
}
