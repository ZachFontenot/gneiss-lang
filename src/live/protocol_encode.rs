//! Canonical, lossless wire encoders for live metadata.
use super::*;
use std::fmt::Display;

pub(super) fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
pub(super) fn unsigned(n: u64) -> String {
    if n > i64::MAX as u64 {
        quote(&n.to_string())
    } else {
        n.to_string()
    }
}
pub(super) fn field(name: &str, value: impl Display) -> String {
    format!("({name} {value})")
}
pub(super) fn list(items: impl IntoIterator<Item = String>) -> String {
    format!("({})", items.into_iter().collect::<Vec<_>>().join(" "))
}
fn strings(items: &[String]) -> String {
    list(items.iter().map(|s| quote(s)))
}
fn defs(items: &[DefId]) -> String {
    list(items.iter().map(|d| quote(&d.0)))
}
fn optional(s: &Option<String>) -> String {
    s.as_deref().map(quote).unwrap_or_else(|| "nil".into())
}
fn gc(id: Option<crate::vm::heap::GcId>) -> String {
    id.map_or_else(|| "nil".into(), |id| id.0.to_string())
}
pub(super) fn span(s: Span) -> String {
    list([
        field("file-id", s.file_id),
        field("start", s.start),
        field("end", s.end),
    ])
}
fn test_result(session: &LiveSession, result: &TestResult) -> String {
    let mut fields = vec![
        field("module", quote(&result.module)),
        field("status", result.status.as_str()),
        field("cached", result.cached),
        field("elapsed-us", result.elapsed_us),
    ];
    if let Some(reason) = &result.reason {
        fields.push(field("reason", quote(reason)));
    }
    if let Some(at) = result.span {
        fields.push(field("span", span(at)));
        fields.push(field("location", active_location(session, at)));
    }
    format!("(test {} {})", quote(&result.name), fields.join(" "))
}
pub(super) fn tests(session: &LiveSession, report: &TestRunReport) -> String {
    let mut fields = vec![
        field("passed", report.passed),
        field("failed", report.failed),
        field("cached", report.cached),
        field("executed", report.executed),
        field("elapsed-ms", report.elapsed_ms),
    ];
    fields.extend(report.tests.iter().map(|result| test_result(session, result)));
    format!("(tests {})", fields.join(" "))
}
fn affected_tests(session: &LiveSession) -> Option<String> {
    (session.test_count() > 0).then(|| field("affected-tests", session.affected_test_count()))
}
pub(super) fn location(l: &SourceLocation) -> String {
    list([
        field("path", optional(&l.path)),
        field("file-id", l.file_id),
        field("span", span(l.span)),
        field("line", l.line),
        field("col", l.col),
    ])
}
fn core_type(t: &CoreType) -> String {
    match t {
        CoreType::Var(v) => field("var", v.0),
        CoreType::Prim(p) => match p {
            PrimType::Int => "Int",
            PrimType::Bool => "Bool",
            PrimType::Unit => "Unit",
            PrimType::Char => "Char",
            PrimType::String => "String",
            PrimType::Bytes => "Bytes",
        }
        .into(),
        CoreType::Vec(t) => field("vec", core_type(t)),
        CoreType::IntMap(t) => field("int-map", core_type(t)),
        CoreType::StrMap(t) => field("str-map", core_type(t)),
        CoreType::Fun(a, b) => format!("(fun {} {})", core_type(a), core_type(b)),
        CoreType::Adt(id, args) => format!(
            "(adt {} {})",
            quote(&id.0.to_string()),
            list(args.iter().map(core_type))
        ),
    }
}
fn scheme(s: &TypeScheme) -> String {
    list([
        field("vars", list(s.vars.iter().map(|v| v.0.to_string()))),
        field("body", core_type(&s.body)),
    ])
}
pub(super) fn symbol_kind(k: SymbolKind) -> &'static str {
    match k {
        SymbolKind::Def => "def",
        SymbolKind::Ctor => "ctor",
        SymbolKind::Type => "type",
        SymbolKind::Record => "record",
        SymbolKind::Prim => "prim",
        SymbolKind::Sig => "sig",
        SymbolKind::Struct => "struct",
        SymbolKind::Functor => "functor",
    }
}
pub(super) fn symbol(s: &SymbolInfo) -> String {
    let decl = s
        .type_decl
        .as_ref()
        .map(|d| {
            list([
                field("type-id", quote(&d.id.0.to_string())),
                field("name", quote(&d.name)),
                field("params", list(d.params.iter().map(|v| v.0.to_string()))),
                field(
                    "ctors",
                    list(d.ctors.iter().map(|c| {
                        list([
                            field("type-id", quote(&c.id.ty.0.to_string())),
                            field("tag", c.id.tag),
                            field("name", quote(&c.name)),
                            field("fields", list(c.fields.iter().map(core_type))),
                            field("formatted-fields", strings(&c.formatted_fields)),
                        ])
                    })),
                ),
                field("record-fields", strings(&d.record_fields)),
            ])
        })
        .unwrap_or_else(|| "nil".into());
    list([
        field("kind", symbol_kind(s.kind)),
        field("canonical-name", quote(&s.canonical_name)),
        field("ty", optional(&s.formatted_type)),
        field(
            "scheme",
            s.scheme
                .as_ref()
                .map(scheme)
                .unwrap_or_else(|| "nil".into()),
        ),
        field("type-decl", decl),
        field(
            "location",
            s.location
                .as_ref()
                .map(location)
                .unwrap_or_else(|| "nil".into()),
        ),
        field("doc", optional(&s.doc)),
        field(
            "revision",
            s.revision_id
                .map(|r| quote(&r.0.to_string()))
                .unwrap_or_else(|| "nil".into()),
        ),
        field(
            "deps",
            list(s.deps.iter().map(|d| match d {
                DepRef::Def {
                    id,
                    expected_scheme,
                } => format!(
                    "(def {} {})",
                    quote(&id.0),
                    field("expected-scheme", scheme(expected_scheme))
                ),
                DepRef::Type { id } => field("type-id", quote(&id.0.to_string())),
            })),
        ),
        field("dependents", defs(&s.dependents)),
    ])
}
pub(super) fn kind(k: ValueKind) -> &'static str {
    match k {
        ValueKind::Int => "int",
        ValueKind::Bool => "bool",
        ValueKind::Unit => "unit",
        ValueKind::Char => "char",
        ValueKind::String => "string",
        ValueKind::Bytes => "bytes",
        ValueKind::Vector => "vector",
        ValueKind::Adt => "adt",
        ValueKind::Closure => "closure",
        ValueKind::PartialCtor => "partial-ctor",
        ValueKind::PartialPrim => "partial-prim",
        ValueKind::IntMap => "int-map",
        ValueKind::StrMap => "str-map",
        ValueKind::Global => "global",
    }
}
fn path(p: &RetainingPath) -> String {
    list(p.0.iter().map(|s| match s {
        PathStep::Root(s) => field("root", quote(s)),
        PathStep::VecIndex(n) => field("vec-index", n),
        PathStep::AdtField { ctor, field: n } => format!("(adt-field {} {n})", quote(ctor)),
        PathStep::ClosureCapture { index, name } => {
            format!("(closure-capture {index} {})", quote(name))
        }
        PathStep::CtorArg(n) => field("ctor-arg", n),
        PathStep::PrimArg(n) => field("prim-arg", n),
        PathStep::IntMapValue(n) => field("int-map-value", n),
        PathStep::StrMapValue(s) => field("str-map-value", quote(s)),
    }))
}
fn preview(p: &ValuePreview) -> String {
    list([
        field("kind", kind(p.kind)),
        field("summary", quote(&p.summary)),
        field("gc-id", gc(p.gc_id)),
    ])
}
pub(super) fn inspected(v: &InspectedValue) -> String {
    let mut fields = vec![
        field("kind", kind(v.kind)),
        field("summary", quote(&v.summary)),
        field("ty", optional(&v.formatted_type)),
        field("gc-id", gc(v.gc_id)),
        field("retaining-paths", list(v.retaining_paths.iter().map(path))),
        field(
            "created-gen",
            v.created_gen
                .map_or_else(|| "nil".into(), |id| unsigned(id.0)),
        ),
        field(
            "origin-revision",
            v.origin_revision
                .map_or_else(|| "nil".into(), |id| quote(&id.0.to_string())),
        ),
    ];
    match &v.details {
        ValueDetails::Scalar => (),
        ValueDetails::String(s) => fields.push(field("string", quote(s))),
        ValueDetails::Bytes { len, backing_len } => {
            fields.extend([field("length", len), field("backing-length", backing_len)])
        }
        ValueDetails::Global {
            def_id,
            revision,
            span: s,
            source_excerpt,
        } => fields.extend([
            field("def", quote(&def_id.0)),
            field("revision", quote(&revision.0.to_string())),
            field("span", span(*s)),
            field("source-excerpt", optional(source_excerpt)),
        ]),
        ValueDetails::Closure {
            code_id,
            revision,
            def_id,
            span: s,
            source_excerpt,
            captures,
            code_status,
            active_revision,
            calls_globals,
        } => fields.extend([
            field("code-id", code_id.0),
            field("revision", quote(&revision.0.to_string())),
            field(
                "def",
                def_id
                    .as_ref()
                    .map(|d| quote(&d.0))
                    .unwrap_or_else(|| "nil".into()),
            ),
            field("span", span(*s)),
            field("source-excerpt", optional(source_excerpt)),
            field(
                "captures",
                list(captures.iter().map(|c| {
                    list([
                        field("index", c.index),
                        field("name", quote(&c.name)),
                        field("ty", quote(&c.formatted_type)),
                        field("summary", quote(&c.summary)),
                        field("gc-id", gc(c.gc_id)),
                    ])
                })),
            ),
            field(
                "code-status",
                match code_status {
                    ClosureCodeStatus::Current => "current",
                    ClosureCodeStatus::PinnedOlder => "pinned-older",
                    ClosureCodeStatus::PinnedRemoved => "pinned-removed",
                    ClosureCodeStatus::Anonymous => "anonymous",
                },
            ),
            field(
                "active-revision",
                active_revision.map_or_else(|| "nil".into(), |id| quote(&id.0.to_string())),
            ),
            field("calls-globals", defs(calls_globals)),
        ]),
        ValueDetails::Adt {
            type_id,
            type_name,
            ctor_name,
            fields: values,
        } => fields.extend([
            field("type-id", quote(&type_id.0.to_string())),
            field("type-name", quote(type_name)),
            field("ctor-name", quote(ctor_name)),
            field("fields", list(values.iter().map(preview))),
        ]),
        ValueDetails::Vector { len, elements } => fields.extend([
            field("len", len),
            field("elements", list(elements.iter().map(preview))),
        ]),
        ValueDetails::IntMap { len, entries } => fields.extend([
            field("len", len),
            field(
                "entries",
                list(entries.iter().map(|(k, v)| format!("({k} {})", preview(v)))),
            ),
        ]),
        ValueDetails::StrMap { len, entries } => fields.extend([
            field("len", len),
            field(
                "entries",
                list(
                    entries
                        .iter()
                        .map(|(k, v)| format!("({} {})", quote(k), preview(v))),
                ),
            ),
        ]),
        ValueDetails::PartialCtor {
            type_id,
            type_name,
            ctor_name,
            arity,
            args,
        } => fields.extend([
            field("type-id", quote(&type_id.0.to_string())),
            field("type-name", quote(type_name)),
            field("ctor-name", quote(ctor_name)),
            field("arity", arity),
            field("args", list(args.iter().map(preview))),
        ]),
        ValueDetails::PartialPrim { name, args } => fields.extend([
            field("name", quote(name)),
            field("args", list(args.iter().map(preview))),
        ]),
    }
    list(fields)
}
// Candidate file ids follow the compiler service’s sorted source keys, including files
// that have not yet been installed in the active generation.
pub(super) fn condition_location(
    session: &LiveSession,
    sources: &BTreeMap<String, String>,
    at: Span,
) -> String {
    if let Some((path, source)) = sources.iter().nth(at.file_id as usize) {
        text_location(Some(path), source, at)
    } else {
        active_location(session, at)
    }
}

pub(super) fn active_location(session: &LiveSession, at: Span) -> String {
    session
        .active_gen
        .modules
        .values()
        .find(|module| module.file_id == at.file_id)
        .map_or_else(
            || "nil".into(),
            |module| text_location(module.path.as_deref(), &module.source, at),
        )
}

pub(super) fn text_location(path: Option<&str>, source: &str, at: Span) -> String {
    if source.get(at.start as usize..at.end as usize).is_none() {
        return "nil".into();
    }
    let prefix = &source[..at.start as usize];
    location(&SourceLocation {
        path: path.map(str::to_owned),
        file_id: at.file_id,
        span: at,
        line: prefix.bytes().filter(|byte| *byte == b'\n').count() + 1,
        col: prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1,
    })
}

pub(super) fn diagnostic_fields(d: &Diagnostic, locate: impl Fn(Span) -> String) -> String {
    let mut fields = vec![
        field("span", span(d.span)),
        field("location", locate(d.span)),
    ];
    for (key, value) in [("title", &d.title), ("label", &d.label), ("hint", &d.hint)] {
        if let Some(text) = value {
            fields.push(field(key, quote(text)));
        }
    }
    if !d.notes.is_empty() {
        fields.push(field(
            "notes",
            list(d.notes.iter().map(|n| {
                format!(
                    "(note {} {})",
                    field("location", locate(n.span)),
                    field("label", quote(&n.label))
                )
            })),
        ));
    }
    fields.join(" ")
}
pub(super) fn conditions(session: &LiveSession, candidate: &Candidate, cs: &[Condition]) -> String {
    let sources = &candidate.sources;
    let mut types = session.active_gen.types.clone();
    types.extend(candidate.recovered_types.clone());
    let actual_types = &types;
    list(cs.iter().map(|c| match c {
        Condition::CompileError { diagnostic } => format!(
            "(compile-error {} {})",
            field("message", quote(&diagnostic.message)),
            diagnostic_fields(diagnostic, |at| condition_location(session, sources, at))
        ),
        Condition::IncompatibleCaller {
            def_id,
            changed_target,
            expected_scheme,
            actual_scheme,
            span: s,
        } => format!(
                "(incompatible-caller {} {} {} {} {} {} {} {})",
                field("def", quote(&def_id.0)),
                field("changed-target", quote(&changed_target.0)),
                field("expected-scheme", scheme(expected_scheme)),
                field(
                    "actual-scheme",
                    actual_scheme
                        .as_ref()
                        .map(scheme)
                        .unwrap_or_else(|| "nil".into())
                ),
                field("span", span(*s)),
                field("location", condition_location(session, sources, *s)),
                field(
                    "expected-ty",
                    quote(&info::format_type(
                        &expected_scheme.body,
                        &session.active_gen.types
                    ))
                ),
                field(
                    "actual-ty",
                    actual_scheme
                        .as_ref()
                        .map(|s| quote(&info::format_type(&s.body, actual_types)))
                        .unwrap_or_else(|| "nil".into())
                )
            ),
        Condition::LiveClosureObstacle {
            root,
            path: p,
            gc_id,
            revision,
            def_id,
            changed_target,
            reason,
        } => format!(
                "(live-closure-obstacle {} {} {} {} {} {} {})",
                field("root", quote(root)),
                field("path", path(p)),
                field("gc-id", gc(*gc_id)),
                field("revision", quote(&revision.0.to_string())),
                field(
                    "def",
                    def_id
                        .as_ref()
                        .map(|d| quote(&d.0))
                        .unwrap_or_else(|| "nil".into())
                ),
                field(
                    "changed-target",
                    match changed_target {
                        ObstacleTarget::Def(d) => field("def", quote(&d.0)),
                        ObstacleTarget::Type(t) => field("type-id", quote(&t.0.to_string())),
                    }
                ),
                field("reason", quote(reason))
            ),
        Condition::LiveValueObstacle {
            root,
            path: p,
            gc_id,
            old_type_id,
            type_name,
        } => format!(
            "(live-value-obstacle {} {} {} {} {})",
            field("root", quote(root)),
            field("path", path(p)),
            field("gc-id", gc(*gc_id)),
            field("old-type-id", quote(&old_type_id.0.to_string())),
            field("type-name", quote(type_name))
        ),
    }))
}
pub(super) fn status(s: CandidateStatus) -> &'static str {
    match s {
        CandidateStatus::Open => "open",
        CandidateStatus::Shelved => "shelved",
        CandidateStatus::Committed => "committed",
        CandidateStatus::Discarded => "discarded",
    }
}
pub(super) fn publish(session: &LiveSession, p: &PublishOutcome) -> String {
    match p {
        PublishOutcome::Published {
            new_gen,
            updated_defs,
            unchanged_defs,
        } => format!(
            "(published {} {} {}{})",
            field("gen", unsigned(new_gen.0)),
            field("updated-defs", defs(updated_defs)),
            field("unchanged-defs", defs(unchanged_defs)),
            affected_tests(session)
                .map(|field| format!(" {field}"))
                .unwrap_or_default()
        ),
        PublishOutcome::NeedsRepair {
            candidate,
            base_gen,
            conditions: cs,
        } => candidate_result(session, "needs-repair", *candidate, *base_gen, cs),
        PublishOutcome::Rejected { diagnostic } => format!(
            "(rejected {} {})",
            field("message", quote(&diagnostic.message)),
            field("span", span(diagnostic.span))
        ),
    }
}
fn candidate_result(
    session: &LiveSession,
    tag: &str,
    candidate: CandidateId,
    base_gen: GenId,
    cs: &[Condition],
) -> String {
    format!(
        "({tag} {} {} {}{})",
        field("candidate", unsigned(candidate.0)),
        field("base-gen", unsigned(base_gen.0)),
        field(
            "conditions",
            conditions(session, &session.candidates[&candidate], cs)
        ),
        if tag == "updated" {
            affected_tests(session)
                .map(|field| format!(" {field}"))
                .unwrap_or_default()
        } else {
            String::new()
        }
    )
}
pub(super) fn repair_outcome(session: &LiveSession, r: &RepairOutcome) -> String {
    match r {
        RepairOutcome::Updated {
            candidate,
            base_gen,
            conditions,
        } => candidate_result(session, "updated", *candidate, *base_gen, conditions),
        RepairOutcome::Rebased {
            candidate,
            base_gen,
            conditions,
        } => candidate_result(session, "rebased", *candidate, *base_gen, conditions),
        RepairOutcome::Shelved(c) => field("shelved", field("candidate", unsigned(c.0))),
        RepairOutcome::Discarded(c) => field("discarded", field("candidate", unsigned(c.0))),
        RepairOutcome::Committed {
            new_gen,
            updated_defs,
            unchanged_defs,
            replaced_roots,
            released_roots,
        } => format!(
            "(committed {} {} {} {} {}{})",
            field("gen", unsigned(new_gen.0)),
            field("updated-defs", defs(updated_defs)),
            field("unchanged-defs", defs(unchanged_defs)),
            field("replaced-roots", strings(replaced_roots)),
            field("released-roots", strings(released_roots)),
            affected_tests(session)
                .map(|field| format!(" {field}"))
                .unwrap_or_default()
        ),
    }
}
pub(super) fn retention(r: &RetentionReason) -> String {
    match r {
        RetentionReason::ActiveGeneration { gen, def_id } => format!(
            "(active-generation {} {})",
            field("gen", unsigned(gen.0)),
            field("def", quote(&def_id.0))
        ),
        RetentionReason::PinnedGeneration { gen, def_id } => format!(
            "(pinned-generation {} {})",
            field("gen", unsigned(gen.0)),
            field("def", quote(&def_id.0))
        ),
        RetentionReason::ActiveFrame { code_id } => {
            field("active-frame", field("code-id", code_id.0))
        }
        RetentionReason::LiveClosure {
            root,
            path: p,
            gc_id,
            code_id,
        } => format!(
            "(live-closure {} {} {} {})",
            field("root", quote(root)),
            field("path", path(p)),
            field("gc-id", gc_id.0),
            field("code-id", code_id.0)
        ),
        RetentionReason::LiveConstant {
            def_id,
            gc_id,
            code_id,
        } => format!(
            "(live-constant {} {} {})",
            field("def", quote(&def_id.0)),
            field("gc-id", gc_id.0),
            field("code-id", code_id.0)
        ),
        RetentionReason::LiveRootOrigin { root } => {
            field("live-root-origin", field("root", quote(root)))
        }
        RetentionReason::Candidate { candidate } => field("candidate", unsigned(candidate.0)),
    }
}
pub(super) fn reclaim(r: &ReclaimReport) -> String {
    list([
        field("heap-freed", r.heap_freed),
        field("revisions-freed", r.revisions_freed),
        field("code-chunks-freed", r.code_chunks_freed),
        field("snapshots-freed", r.snapshots_freed),
        field("live-revisions", r.live_revisions),
        field("live-code-chunks", r.live_code_chunks),
        field("live-snapshots", r.live_snapshots),
    ])
}
