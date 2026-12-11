//! Canonical newline-delimited live protocol. Parsing never mutates the session.
use super::{protocol_encode::*, *};
use crate::syntax::lexer::{Delimiter, Sexp, SexpKind};
use crate::vm::{bytecode::RevisionId, heap::GcId};

type WireResult<T> = std::result::Result<T, WireError>;
struct WireError {
    code: &'static str,
    message: String,
    details: String,
}
impl WireError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: String::new(),
        }
    }
    fn diagnostic(code: &'static str, d: Diagnostic, locate: impl Fn(Span) -> String) -> Self {
        Self {
            code,
            details: diagnostic_fields(&d, locate),
            message: d.message,
        }
    }
}
fn invalid(message: impl Into<String>) -> WireError {
    WireError::new("invalid-request", message)
}
fn sequence(s: &Sexp) -> WireResult<&[Sexp]> {
    match &s.kind {
        SexpKind::List(Delimiter::Paren, xs) => Ok(xs),
        _ => Err(invalid("expected parenthesized list")),
    }
}
fn string(s: &Sexp) -> WireResult<&str> {
    match &s.kind {
        SexpKind::Lit(Literal::String(s)) => Ok(s),
        _ => Err(invalid("expected string")),
    }
}
fn unsigned(s: &Sexp) -> WireResult<u64> {
    match &s.kind {
        SexpKind::Lit(Literal::Int(n)) if *n >= 0 => Ok(*n as u64),
        SexpKind::Lit(Literal::String(s)) => s
            .parse()
            .map_err(|_| invalid("expected unsigned decimal integer")),
        _ => Err(invalid("expected non-negative integer or decimal string")),
    }
}
fn boolean(s: &Sexp) -> WireResult<bool> {
    match s.kind {
        SexpKind::Lit(Literal::Bool(value)) => Ok(value),
        _ => Err(invalid("expected boolean")),
    }
}
struct Request<'a> {
    id: i64,
    op: &'a str,
    fields: BTreeMap<&'a str, &'a Sexp>,
}
impl<'a> Request<'a> {
    fn parse(forms: &'a [Sexp]) -> WireResult<Self> {
        if forms.len() != 1 {
            return Err(invalid("expected one request"));
        }
        let xs = sequence(&forms[0])?;
        if xs.len() < 3 || xs[0].atom() != Some("req") {
            return Err(invalid("expected (req <id:Int> <op:Atom> ...)"));
        }
        let SexpKind::Lit(Literal::Int(id)) = xs[1].kind else {
            return Err(invalid("request id must be Int"));
        };
        let op = xs[2]
            .atom()
            .ok_or_else(|| invalid("operation must be atom"))?;
        let mut fields = BTreeMap::new();
        for x in &xs[3..] {
            let pair = sequence(x)?;
            if pair.len() != 2 {
                return Err(invalid("field must contain key and value"));
            }
            let key = pair[0]
                .atom()
                .ok_or_else(|| invalid("field key must be atom"))?;
            if fields.insert(key, &pair[1]).is_some() {
                return Err(invalid(format!("duplicate field {key}")));
            }
        }
        Ok(Self { id, op, fields })
    }
    fn get(&self, k: &str) -> WireResult<&Sexp> {
        self.fields
            .get(k)
            .copied()
            .ok_or_else(|| invalid(format!("missing field {k}")))
    }
    fn text(&self, k: &str) -> WireResult<&str> {
        string(self.get(k)?)
    }
    fn optional(&self, k: &str) -> WireResult<Option<&str>> {
        self.fields.get(k).map(|s| string(s)).transpose()
    }
    fn number(&self, k: &str) -> WireResult<u64> {
        unsigned(self.get(k)?)
    }
    fn map(&self, k: &str) -> WireResult<BTreeMap<String, String>> {
        let mut map = BTreeMap::new();
        for item in sequence(self.get(k)?)? {
            let pair = sequence(item)?;
            if pair.len() != 2 {
                return Err(invalid("source entry must contain key and source"));
            }
            let key = string(&pair[0])?;
            if map
                .insert(key.into(), source(string(&pair[1])?)?.into())
                .is_some()
            {
                return Err(invalid("duplicate source key"));
            }
        }
        Ok(map)
    }
}
fn response(id: i64, result: WireResult<String>) -> String {
    match result {
        Ok(payload) => format!("(res {id} (ok {payload}))\n"),
        Err(e) => format!(
            "(res {id} (err {} {}{}))\n",
            e.code,
            quote(&e.message),
            if e.details.is_empty() {
                String::new()
            } else {
                format!(" {}", e.details)
            }
        ),
    }
}
fn recover_id(forms: &[Sexp]) -> i64 {
    forms
        .first()
        .and_then(|f| sequence(f).ok())
        .filter(|xs| xs.first().and_then(Sexp::atom) == Some("req"))
        .and_then(|xs| xs.get(1))
        .and_then(|s| match s.kind {
            SexpKind::Lit(Literal::Int(n)) => Some(n),
            _ => None,
        })
        .unwrap_or(0)
}
pub fn error_response_for(line: &str, code: &'static str, message: &str) -> String {
    let line = if bounded_nesting(line) { line } else { "" };
    let id = lexer::read(0, line)
        .map(|forms| recover_id(&forms))
        .unwrap_or(0);
    response(id, Err(WireError::new(code, message)))
}
// Bound recursive reader stack use before accepting untrusted framing.
fn bounded_nesting(line: &str) -> bool {
    let (mut depth, mut quoted, mut escaped, mut comment) = (0usize, false, false, false);
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if comment {
            if ch == '\n' {
                comment = false;
            }
            continue;
        }
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '#' if chars.peek() == Some(&'\\') => {
                chars.next();
                chars.next(); // A character literal consumes its first character even if punctuation.
                while chars
                    .peek()
                    .is_some_and(|c| !c.is_whitespace() && !"()[];".contains(*c))
                {
                    chars.next();
                }
            }
            ';' => comment = true,
            '"' => quoted = true,
            '(' | '[' => {
                depth += 1;
                if depth > 128 {
                    return false;
                }
            }
            ')' | ']' => depth = depth.saturating_sub(1),
            _ => (),
        }
    }
    true
}
fn source(text: &str) -> WireResult<&str> {
    if bounded_nesting(text) {
        Ok(text)
    } else {
        Err(invalid("source nesting exceeds 128"))
    }
}
pub fn handle(session: &mut LiveSession, line: &str) -> (String, bool) {
    handle_with_interrupt(session, line, &mut false)
}
pub(super) fn handle_with_interrupt(
    session: &mut LiveSession,
    line: &str,
    last_interrupted: &mut bool,
) -> (String, bool) {
    if !bounded_nesting(line) {
        return (
            response(
                0,
                Err(WireError::new("parse-error", "request nesting exceeds 128")),
            ),
            false,
        );
    }
    let forms = match lexer::read(0, line) {
        Ok(f) => f,
        Err(d) => {
            return (
                response(
                    0,
                    Err(WireError::diagnostic("parse-error", d, |at| {
                        text_location(None, line, at)
                    })),
                ),
                false,
            )
        }
    };
    let request = match Request::parse(&forms) {
        Ok(r) => r,
        Err(e) => return (response(recover_id(&forms), Err(e)), false),
    };
    session
        .vm
        .set_host_io(std::rc::Rc::new(crate::vm::host_io::LiveHostIo));
    let result = if request.op == "interrupt" {
        if request.fields.is_empty() {
            Ok(format!(
                "(interrupted {})",
                std::mem::take(last_interrupted)
            ))
        } else {
            Err(invalid("interrupt takes no fields"))
        }
    } else {
        dispatch(session, &request)
    }
    .map(|payload| {
        if matches!(
            request.op,
            "status" | "eval" | "call-root" | "candidate-status" | "type-at" | "list-module"
        ) {
            format!("({payload})")
        } else {
            payload
        }
    });
    let shutdown = request.op == "shutdown" && result.is_ok();
    (response(request.id, result), shutdown)
}
fn info_error(e: InfoError) -> WireError {
    match e {
        InfoError::UnknownModule(module) => {
            WireError::new("unknown-module", format!("unknown module {module}"))
        }
        InfoError::UnknownSymbol { module, name } => WireError::new(
            "unknown-symbol",
            format!("unknown symbol {name} in module {module}"),
        ),
        InfoError::OffsetOutOfRange { offset, len, .. } => WireError::new(
            "offset-out-of-range",
            format!("offset {offset} out of range (len {len})"),
        ),
        InfoError::NoExpressionAtOffset { module, offset } => WireError::new(
            "no-expression",
            format!("no expression at offset {offset} in module {module}"),
        ),
    }
}
fn inspect_error(e: InspectError) -> WireError {
    match e {
        InspectError::UnknownRoot(root) => {
            WireError::new("unknown-root", format!("unknown root {root}"))
        }
        InspectError::UnknownGcId(id) => {
            WireError::new("unknown-gc-id", format!("unknown gc-id {}", id.0))
        }
    }
}
fn repair_error(
    session: &LiveSession,
    candidate: CandidateId,
    request: &Request,
    e: RepairError,
) -> WireError {
    let details = match &e {
        RepairError::StaleGeneration { expected, active } => format!(
            "{} {}",
            field("expected-gen", number(expected.0)),
            field("gen", number(active.0))
        ),
        RepairError::ConditionsRemain {
            candidate,
            conditions: c,
        } => format!(
            "{} {}",
            field("candidate", number(candidate.0)),
            field(
                "conditions",
                conditions(session, &session.candidates[candidate], c)
            )
        ),
        RepairError::InvalidReplacement { diagnostic: d, .. }
        | RepairError::SpliceFailed(d)
        | RepairError::RuntimeTrap(d) => diagnostic_fields(d, |at| {
            if let Some((_, source)) = d
                .inline_source
                .as_ref()
                .filter(|(file, _)| *file == at.file_id)
            {
                text_location(None, source, at)
            } else if let Ok(source) = request.text("source") {
                text_location(None, source, at)
            } else {
                condition_location(session, &session.candidates[&candidate].sources, at)
            }
        }),
        _ => String::new(),
    };
    let (code, message) = match e {
        RepairError::StaleGeneration { expected, active } => (
            "stale-generation",
            format!(
                "stale generation: expected {}, active is {} (rebase candidate first)",
                expected.0, active.0
            ),
        ),
        RepairError::UnknownCandidate(id) => {
            ("unknown-candidate", format!("unknown candidate #{}", id.0))
        }
        RepairError::CandidateNotOpen {
            candidate,
            status: state,
        } => (
            "invalid-request",
            format!("candidate #{} is {}, not open", candidate.0, status(state)),
        ),
        RepairError::UnknownModule(module) => {
            ("unknown-module", format!("unknown module {module}"))
        }
        RepairError::UnknownRoot(root) => ("unknown-root", format!("unknown root {root}")),
        RepairError::SpliceFailed(diagnostic) => ("invalid-request", diagnostic.message),
        RepairError::InvalidReplacement { root, diagnostic } => (
            "invalid-replacement",
            format!(
                "invalid replacement for root {root}: {}",
                diagnostic.message
            ),
        ),
        RepairError::ConditionsRemain {
            candidate,
            conditions,
        } => (
            "conditions-remain",
            format!(
                "candidate #{} still has {} unresolved condition(s)",
                candidate.0,
                conditions.len()
            ),
        ),
        RepairError::RuntimeTrap(diagnostic) => ("runtime-trap", diagnostic.message),
    };
    WireError {
        code,
        message,
        details,
    }
}
fn number(n: u64) -> String {
    if n <= i64::MAX as u64 {
        n.to_string()
    } else {
        quote(&n.to_string())
    }
}
fn strings(xs: impl IntoIterator<Item = String>) -> String {
    list(xs.into_iter().map(|s| quote(&s)))
}
fn publish_result(
    session: &LiveSession,
    p: PublishOutcome,
    fragment: Option<&str>,
) -> WireResult<String> {
    match p {
        PublishOutcome::Rejected { diagnostic } => {
            Err(WireError::diagnostic("invalid-request", diagnostic, |at| {
                fragment.map_or_else(
                    || active_location(session, at),
                    |source| text_location(None, source, at),
                )
            }))
        }
        other => Ok(publish(session, &other)),
    }
}
fn require_module(s: &LiveSession, module: &str) -> WireResult<()> {
    if s.active_gen.modules.contains_key(module) {
        Ok(())
    } else {
        Err(WireError::new(
            "unknown-module",
            format!("unknown module {module}"),
        ))
    }
}
fn evaluate(s: &mut LiveSession, r: &Request, expr: &str) -> WireResult<String> {
    let expr = source(expr)?;
    let module = r.optional("module")?;
    if let Some(m) = module {
        require_module(s, m)?;
    }
    let bind = r.optional("bind-root")?;
    let locate = |s: &LiveSession, at: Span| {
        if at.file_id == s.active_gen.modules.len() as u32 {
            text_location(None, expr, at)
        } else {
            active_location(s, at)
        }
    };
    s.eval_checked(module, expr, bind, true)
        .map_err(|d| WireError::diagnostic("invalid-request", d, |at| locate(s, at)))?;
    let out = s
        .eval(module, expr, bind)
        .map_err(|d| WireError::diagnostic("runtime-trap", d, |at| locate(s, at)))?;
    let preview = s.preview(out.value);
    Ok(format!(
        "{} {} {} {} {} {} {} {}",
        field("value", quote(&preview.summary)),
        field("kind", kind(preview.kind)),
        field(
            "ty",
            quote(
                &out.static_type
                    .unwrap_or_else(|| info::format_type(&out.ty, &s.active_gen.types))
            )
        ),
        field(
            "gc-id",
            preview.gc_id.map_or("nil".into(), |id| id.0.to_string())
        ),
        field("stdout", quote(&out.stdout)),
        field("stderr", quote(&out.stderr)),
        field("gen", number(out.gen.0)),
        field("revision", quote(&out.revision.0.to_string()))
    ))
}
fn run_tests_request(s: &mut LiveSession, r: &Request) -> WireResult<String> {
    let module = r.optional("module")?;
    if let Some(module) = module {
        require_module(s, module)?;
    }
    let only_affected = match r.fields.get("only-affected") {
        Some(value) => boolean(value)?,
        None => true,
    };
    let fresh = match r.fields.get("fresh") {
        Some(value) => boolean(value)?,
        None => false,
    };
    let report = s
        .run_tests(module, only_affected, fresh)
        .map_err(|diagnostic| {
            WireError::diagnostic("invalid-request", diagnostic, |at| active_location(s, at))
        })?;
    Ok(tests(s, &report))
}
fn dispatch(s: &mut LiveSession, r: &Request) -> WireResult<String> {
    Ok(match r.op {
        "status" => {
            let open_candidates: Vec<_> = s
                .candidates()
                .iter()
                .filter(|(_, candidate)| candidate.status == CandidateStatus::Open)
                .map(|(id, _)| number(id.0))
                .collect();
            format!(
                "{} {} {} {} {}",
                field("gen", number(s.active_gen.id.0)),
                field("modules", s.active_gen.modules.len()),
                field("roots", s.roots.len()),
                field("candidates", open_candidates.len()),
                field("open-candidates", list(open_candidates))
            )
        }
        "format-source" => {
            let source = r.text("source")?;
            let formatted = s.format_source(source).map_err(|diagnostic| {
                WireError::diagnostic("invalid-request", diagnostic, |at| {
                    text_location(None, source, at)
                })
            })?;
            format!("(formatted {})", field("source", quote(&formatted)))
        }
        "shutdown" => "(shutdown true)".into(),
        "eval" => return evaluate(s, r, r.text("expr")?),
        "run-tests" => return run_tests_request(s, r),
        "call-root" => {
            let root = r.text("root")?;
            if !s.roots.contains_key(root) {
                return Err(WireError::new(
                    "unknown-root",
                    format!("unknown root {root}"),
                ));
            }
            // Parse the name as a single atom before embedding it in an application.
            let parsed =
                lexer::read(0, root).map_err(|_| invalid("root name must be an identifier"))?;
            if parsed.len() != 1 || parsed[0].atom() != Some(root) {
                return Err(invalid("root name must be an identifier"));
            }
            let mut args = Vec::new();
            if let Some(a) = r.fields.get("args") {
                for arg in sequence(a)? {
                    args.push(string(arg)?);
                }
            }
            for key in ["arg", "expr"] {
                if let Some(a) = r.optional(key)? {
                    args.push(a);
                }
            }
            for arg in &args {
                let forms = lexer::read(0, source(arg)?).map_err(|d| {
                    WireError::diagnostic("invalid-request", d, |at| text_location(None, arg, at))
                })?;
                if forms.len() != 1 {
                    return Err(invalid("each argument must be one expression"));
                }
            }
            let expr = if args.is_empty() {
                root.to_owned()
            } else {
                format!("({root}\n{}\n)", args.join("\n"))
            };
            return evaluate(s, r, &expr);
        }
        "list-roots" => list(s.roots.values().map(|root| {
            let p = s.preview(root.value);
            format!(
                "(root {} {} {} {} {})",
                field("name", quote(&root.name)),
                field(
                    "ty",
                    quote(
                        &root
                            .static_type
                            .clone()
                            .unwrap_or_else(|| info::format_type(&root.ty, &s.active_gen.types))
                    )
                ),
                field("summary", quote(&p.summary)),
                field("created-gen", number(root.created_gen.0)),
                field(
                    "revision",
                    root.origin_revision
                        .map_or("nil".into(), |id| quote(&id.0.to_string()))
                )
            )
        })),
        "release-root" => {
            let root = r.text("root")?;
            s.release_root(root).map_err(inspect_error)?;
            field("released", quote(root))
        }
        "define-form" | "undefine" => {
            let module = r.text("module")?;
            require_module(s, module)?;
            if r.op == "define-form" {
                let fragment = source(r.text("source")?)?;
                let p = s.define_form(module, fragment);
                return publish_result(s, p, Some(fragment));
            }
            let name = r.text("name")?;
            s.describe_symbol(module, name).map_err(info_error)?;
            let p = s.undefine(module, name);
            return publish_result(s, p, None);
        }
        "load-module" => {
            let outcome = s.load_module(r.optional("path")?, source(r.text("source")?)?);
            return publish_result(s, outcome, None);
        }
        "load-project" => {
            let outcome = s.load_project(r.map("sources")?);
            return publish_result(s, outcome, None);
        }
        "apply-edits" => {
            let outcome = s.apply_edits(r.map("edits")?);
            return publish_result(s, outcome, None);
        }
        "candidate-status" => {
            let id = CandidateId(r.number("candidate")?);
            let c = s.candidate(id).ok_or_else(|| {
                WireError::new("unknown-candidate", format!("unknown candidate {}", id.0))
            })?;
            format!(
                "{} {} {} {}",
                field("candidate", number(id.0)),
                field("base-gen", number(c.base_gen.0)),
                field("status", status(c.status)),
                field("conditions", conditions(s, c, &c.conditions))
            )
        }
        "describe-symbol" => symbol(
            &s.describe_symbol(r.text("module")?, r.text("name")?)
                .map_err(info_error)?,
        ),
        "type-at" => {
            let offset =
                usize::try_from(r.number("offset")?).map_err(|_| invalid("offset too large"))?;
            let t = s.type_at(r.text("module")?, offset).map_err(info_error)?;
            format!(
                "{} {} {}",
                field("ty", quote(&t.formatted_type)),
                field("span", span(t.span)),
                field("symbol", t.symbol.map_or("nil".into(), |d| quote(&d.0)))
            )
        }
        "find-references" => {
            let target = match (r.fields.get("def"), r.fields.get("type-id")) {
                (Some(d), None) => ReferenceTarget::Def(DefId(string(d)?.into())),
                (None, Some(t)) => ReferenceTarget::Type(TypeId(unsigned(t)?)),
                _ => return Err(invalid("supply exactly one of def or type-id")),
            };
            list(s.find_references(target).iter().map(|reference| {
                format!(
                    "(reference {} {})",
                    field("def", quote(&reference.referencing_def.0)),
                    field("location", location(&reference.location))
                )
            }))
        }
        "list-modules" => list(s.list_modules().iter().map(|m| {
            format!(
                "(module {} {} {} {} {})",
                field("name", quote(&m.name)),
                field("path", m.path.as_deref().map_or("nil".into(), quote)),
                field("exports", strings(m.exports.clone())),
                field("def-count", m.def_count),
                field("type-count", m.type_count)
            )
        })),
        "list-module" => {
            let m = s.list_module(r.text("module")?).map_err(info_error)?;
            format!(
                "{} {} {}",
                field("name", quote(&m.name)),
                field("path", m.path.as_deref().map_or("nil".into(), quote)),
                field("symbols", list(m.symbols.iter().map(symbol)))
            )
        }
        "completions" => list(
            s.completions(r.text("module")?, r.text("prefix")?)
                .map_err(info_error)?
                .iter()
                .map(|c| {
                    format!(
                        "(completion {} {} {} {})",
                        field("kind", symbol_kind(c.kind)),
                        field("label", quote(&c.label)),
                        field("detail", c.detail.as_deref().map_or("nil".into(), quote)),
                        field("doc", c.doc.as_deref().map_or("nil".into(), quote))
                    )
                }),
        ),
        "inspect-root" => inspected(&s.inspect_root(r.text("root")?).map_err(inspect_error)?),
        "inspect-gc" => {
            let id = u32::try_from(r.number("gc-id")?)
                .map_err(|_| WireError::new("unknown-gc-id", "gc-id exceeds u32"))?;
            inspected(&s.inspect_gc_id(GcId(id)).map_err(inspect_error)?)
        }
        "why-live" => list(
            s.why_live(RevisionId(r.number("revision")?))
                .iter()
                .map(retention),
        ),
        "gc-revisions" => reclaim(&s.gc_revisions()),
        op if op.starts_with("repair-") => return repair_request(s, r),
        _ => return Err(invalid(format!("unknown operation {}", r.op))),
    })
}
fn repair_request(s: &mut LiveSession, r: &Request) -> WireResult<String> {
    let candidate = CandidateId(r.number("candidate")?);
    let action = if r.op == "repair-rebase" {
        RepairAction::Rebase { candidate }
    } else {
        let expected_gen = GenId(r.number("expected-gen")?);
        match r.op {
            "repair-define-form" => RepairAction::DefineForm {
                candidate,
                expected_gen,
                module: r.text("module")?.into(),
                source: source(r.text("source")?)?.into(),
            },
            "repair-edit" => RepairAction::EditSources {
                candidate,
                expected_gen,
                edits: r.map("edits")?,
            },
            "repair-replace-root" => RepairAction::ReplaceRoot {
                candidate,
                expected_gen,
                root: r.text("root")?.into(),
                module: r.optional("module")?.map(str::to_owned),
                expr: source(r.text("expr")?)?.into(),
                extract: r
                    .optional("extract")?
                    .map(source)
                    .transpose()?
                    .map(str::to_owned),
                extract_module: r.optional("extract-module")?.map(str::to_owned),
                bind: r.optional("bind")?.map(str::to_owned),
            },
            "repair-release-root" => RepairAction::ReleaseRoot {
                candidate,
                expected_gen,
                root: r.text("root")?.into(),
            },
            "repair-retry" => RepairAction::RetryCommit {
                candidate,
                expected_gen,
            },
            "repair-shelve" => RepairAction::Shelve {
                candidate,
                expected_gen,
            },
            "repair-discard" => RepairAction::Discard {
                candidate,
                expected_gen,
            },
            _ => return Err(invalid(format!("unknown operation {}", r.op))),
        }
    };
    let outcome = s
        .repair(action)
        .map_err(|error| repair_error(s, candidate, r, error))?;
    Ok(repair_outcome(s, &outcome))
}
