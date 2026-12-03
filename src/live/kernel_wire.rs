//! Canonical kernel RPC encodings for heap, retention, and collection data.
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
pub(super) fn optional(s: &Option<String>) -> String {
    s.as_deref().map(quote).unwrap_or_else(|| "nil".into())
}
pub(super) fn gc(id: Option<crate::vm::heap::GcId>) -> String {
    id.map_or_else(|| "nil".into(), |id| id.0.to_string())
}
pub(super) fn span(s: Span) -> String {
    list([
        field("file-id", s.file_id),
        field("start", s.start),
        field("end", s.end),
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
pub(super) fn path(p: &RetainingPath) -> String {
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
pub(super) fn preview(p: &ValuePreview) -> String {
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
