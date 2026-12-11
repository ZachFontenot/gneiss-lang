//! Static modules through the self-hosted live kernel, repair protocol and REPL.
use gneiss::{
    core::ir::{CoreType, Literal, TypeId},
    live::{
        frontend::SelfHostedFrontend, protocol, Condition, GenId, LiveSession, PathStep,
        PublishOutcome, RepairAction, RepairOutcome, RetainingPath, ValueDetails,
    },
    project::Sysroot,
    span::Span,
    syntax::lexer::{read, Sexp, SexpKind},
};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc, time::Instant};

const INT_ORD: &str = "(define-struct IntOrd (type T = Int)\n  (decl compare : T -> T -> Bool) (define (compare x y) (int<= x y)))";
const MAKE_MAP: &str = r#"(define-functor (MakeMap [K : Ord])
  (type Key = K.T)
  (define-type (Map v) Empty (Entry Key v))
  ; Construct an empty map.
  (decl empty : Map v) (define empty Empty)
  ; Construct one entry.
  (decl singleton : Key -> v -> Map v)
  (define (singleton key value) (Entry key value))
  (decl compare : Key -> Key -> Bool) (define (compare x y) (K.compare x y)))"#;
fn source() -> String {
    format!(
        r#"(module app.ordered)
; Ordering interface.
(define-sig Ord (type T) (decl compare : T -> T -> Bool))
(define-sig MapSig (type Key) (type (Map v))
  (decl empty : Map v) (decl singleton : Key -> v -> Map v))
; Integer ordering.
{INT_ORD}
; Map factory.
{MAKE_MAP}
(define-struct IntMap (MakeMap IntOrd))
(define-struct OpaqueIntMap :seal (MapSig :where [Key Int]) IntMap)
(define-struct Outer (define-struct Inner IntOrd))
(define-struct Records
  (define-record Item [value : Int])
  ; Declaration documentation.
  (decl own : Int)
  ; Definition documentation wins.
  (define own 7)
  ; Inherited declaration documentation.
  (decl inherited : Int)
  (define inherited 8))
(decl sealed-example : Int -> OpaqueIntMap.Map Bool)
(define (sealed-example key) (OpaqueIntMap.singleton key true))
; Sibling documentation.
(decl sibling : Int) (define sibling 42)
(decl example : Int -> Bool) (define (example key) (IntMap.compare key 2))
"#
    )
}
fn quote(value: &str) -> String {
    format!(
        "\"{}\"",
        value
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    )
}
fn find<'a>(node: &'a Sexp, key: &str) -> Option<&'a Sexp> {
    if let SexpKind::List(_, nodes) = &node.kind {
        if nodes.first().and_then(Sexp::atom) == Some(key) {
            return nodes.get(1);
        }
        nodes.iter().find_map(|node| find(node, key))
    } else {
        None
    }
}
struct Response {
    text: String,
    tree: Sexp,
}
impl Response {
    fn parse(text: String) -> Self {
        let mut nodes = read(0, &text).unwrap();
        assert_eq!(nodes.len(), 1, "{text}");
        Self {
            text,
            tree: nodes.remove(0),
        }
    }
    fn field(&self, key: &str) -> &Sexp {
        find(&self.tree, key).unwrap_or_else(|| panic!("missing {key}: {}", self.text))
    }
    fn string(&self, key: &str) -> &str {
        match &self.field(key).kind {
            SexpKind::Lit(Literal::String(value)) => value,
            _ => panic!("{}", self.text),
        }
    }
    fn number(&self, key: &str) -> usize {
        match &self.field(key).kind {
            SexpKind::Lit(Literal::Int(value)) => usize::try_from(*value).unwrap(),
            SexpKind::Lit(Literal::String(value)) => value.parse().unwrap(),
            _ => panic!("{}", self.text),
        }
    }
    fn contains(&self, expected: &str) {
        assert!(
            self.text.contains(expected),
            "expected {expected:?}: {}",
            self.text
        );
    }
}
fn request(session: &mut LiveSession, body: &str) -> Response {
    Response::parse(protocol::handle(session, &format!("(req 1 {body})")).0)
}
fn ok(session: &mut LiveSession, body: &str) -> Response {
    let response = request(session, body);
    response.contains("(ok");
    response
}
fn eval(session: &mut LiveSession, expr: &str, expected: &str) {
    assert_eq!(
        ok(
            session,
            &format!("eval (module \"app.ordered\") (expr {})", quote(expr))
        )
        .string("value"),
        expected
    );
}
fn assert_opaque_type(response: &Response) {
    let ty = response.string("ty");
    assert!(ty.contains("OpaqueIntMap.Map"), "{}", response.text);
    for hidden in ["@static-module/", "MakeMap(", " = "] {
        assert!(!ty.contains(hidden), "{}", response.text);
    }
}

fn root_type(session: &LiveSession) -> TypeId {
    match session.roots["m"].ty {
        CoreType::Adt(id, _) => id,
        ref ty => panic!("expected Map: {ty:?}"),
    }
}
fn published(outcome: PublishOutcome, generation: GenId) {
    match outcome {
        PublishOutcome::Published { new_gen, .. } => assert_eq!(new_gen, generation),
        other => panic!("expected zero obstacles: {other:?}"),
    }
}

#[test]
fn qualified_live_metadata_compatible_edit_and_atomic_functor_layout_repair() {
    let start = Instant::now();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let frontend = Rc::new(
        SelfHostedFrontend::new(
            &Sysroot {
                stdlib: root.join("stdlib"),
                tools: Some(root.join("tools")),
                compiler: Some(root.join("compiler")),
            },
            false,
        )
        .unwrap(),
    );
    eprintln!("Slice 4 shared frontend startup: {:?}", start.elapsed());
    let initial_source = source();
    let mut session = LiveSession::from_sources_with_frontend(
        BTreeMap::from([
            ("ordered.gneiss".into(), initial_source.clone()),
            (
                "client.gneiss".into(),
                "(module client)\n(import app.ordered as ordered)\n".into(),
            ),
        ]),
        frontend,
    )
    .unwrap();
    session.set_entry_module("app.ordered").unwrap();
    let workflow = Instant::now();
    eval(&mut session, "(IntOrd.compare 1 2)", "true");
    eval(&mut session, "(IntMap.compare 1 2)", "true");
    eval(&mut session, "(Outer.Inner.compare 1 2)", "true");
    ok(
        &mut session,
        "eval (module \"app.ordered\") (expr \"IntMap.Empty\")",
    );
    ok(
        &mut session,
        "eval (module \"app.ordered\") (expr \"OpaqueIntMap.empty\")",
    );
    assert_eq!(
        ok(
            &mut session,
            "eval (module \"client\") (expr \"(ordered.IntOrd.compare 1 2)\")"
        )
        .string("value"),
        "true"
    );
    let hidden = "OpaqueIntMap.Empty";
    let error = session.eval(Some("app.ordered"), hidden, None).unwrap_err();
    assert!(error.message.contains("member is not exposed"), "{error:?}");
    assert_eq!(error.span, Span::new(2, 0, hidden.len()));
    let equation = "(: IntMap.singleton Int -> Bool -> OpaqueIntMap.Map Bool)";
    let error = session
        .eval(Some("app.ordered"), equation, None)
        .unwrap_err();
    assert!(
        error
            .message
            .contains("abstract type equation is not exposed"),
        "{error:?}"
    );
    let start = equation.find("IntMap.singleton").unwrap();
    assert_eq!(
        error.span,
        Span::new(2, start, start + "IntMap.singleton".len())
    );

    let sealed_eval = ok(&mut session,
        "eval (module \"app.ordered\") (expr \"(OpaqueIntMap.singleton 1 true)\") (bind-root \"sealed\")");
    assert_opaque_type(&sealed_eval);
    assert_opaque_type(&ok(&mut session, "list-roots"));
    assert_opaque_type(&ok(&mut session, "inspect-root (root \"sealed\")"));
    session
        .eval(
            Some("app.ordered"),
            "(: sealed OpaqueIntMap.Map Bool)",
            None,
        )
        .unwrap();
    let error = session
        .eval(Some("app.ordered"), "(: sealed IntMap.Map Bool)", None)
        .unwrap_err();
    assert!(
        error
            .message
            .contains("abstract type equation is not exposed"),
        "{error:?}"
    );
    assert_eq!(error.span, Span::new(2, 3, 9));

    for (module, prefix, expected) in [
        (
            "app.ordered",
            "IntMap.",
            vec![
                "IntMap.Empty",
                "IntMap.Entry",
                "IntMap.Key",
                "IntMap.Map",
                "IntMap.compare",
                "IntMap.empty",
                "IntMap.singleton",
            ],
        ),
        ("app.ordered", "IntMap.e", vec!["IntMap.empty"]),
        (
            "app.ordered",
            "OpaqueIntMap.",
            vec![
                "OpaqueIntMap.Key",
                "OpaqueIntMap.Map",
                "OpaqueIntMap.empty",
                "OpaqueIntMap.singleton",
            ],
        ),
        (
            "client",
            "ordered.IntOrd.",
            vec!["ordered.IntOrd.T", "ordered.IntOrd.compare"],
        ),
        ("app.ordered", "Outer.", vec!["Outer.Inner"]),
        (
            "app.ordered",
            "Outer.Inner.",
            vec!["Outer.Inner.T", "Outer.Inner.compare"],
        ),
    ] {
        let items = session.completions(module, prefix).unwrap();
        let mut labels: Vec<_> = items.iter().map(|item| item.label.as_str()).collect();
        labels.sort_unstable();
        assert_eq!(labels, expected, "completion {prefix}");
        let response = ok(
            &mut session,
            &format!(
                "completions (module {}) (prefix {})",
                quote(module),
                quote(prefix)
            ),
        );
        for label in expected {
            response.contains(&quote(label));
        }
    }
    for (name, kind, doc) in [
        ("Ord", "sig", "Ordering interface."),
        ("IntOrd", "struct", "Integer ordering."),
        ("MakeMap", "functor", "Map factory."),
    ] {
        let response = ok(
            &mut session,
            &format!(
                "describe-symbol (module \"app.ordered\") (name {})",
                quote(name)
            ),
        );
        response.contains(&format!("(kind {kind})"));
        assert_eq!(response.string("doc"), doc);
        let signature = response.string("ty");
        if kind == "functor" {
            assert!(
                signature.contains("K") && signature.contains("Ord"),
                "{signature}"
            );
        } else {
            assert!(
                signature.contains("type T") && signature.contains("decl compare"),
                "{signature}"
            );
        }
    }
    let member = ok(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"IntMap.singleton\")",
    );
    assert_eq!(
        member.string("canonical-name"),
        "app.ordered.MakeMap(app.ordered.IntOrd).singleton"
    );
    assert_eq!(member.string("doc"), "Construct one entry.");
    assert_eq!(
        &initial_source[member.number("start")..member.number("end")],
        "singleton"
    );
    let instance = ok(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"IntMap\")",
    );
    assert_eq!(
        instance.string("canonical-name"),
        "app.ordered.MakeMap(app.ordered.IntOrd)"
    );
    assert_eq!(
        &initial_source[instance.number("start")..instance.number("end")],
        "(define-struct IntMap (MakeMap IntOrd))"
    );
    let sealed_value = ok(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"OpaqueIntMap.singleton\")",
    );
    assert!(
        sealed_value.string("ty").contains("OpaqueIntMap.Map"),
        "{}",
        sealed_value.text
    );
    assert!(
        !sealed_value.text.contains("@static-module/"),
        "{}",
        sealed_value.text
    );
    let sealed = ok(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"OpaqueIntMap.Map\")",
    );
    assert!(
        !sealed.text.contains("Entry") && !sealed.text.contains("Empty"),
        "{}",
        sealed.text
    );
    let hidden_doc = request(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"OpaqueIntMap.Empty\")",
    );
    hidden_doc.contains("(err unknown-symbol");
    hidden_doc.contains("unknown symbol OpaqueIntMap.Empty in module app.ordered");
    let record = ok(
        &mut session,
        "describe-symbol (module \"app.ordered\") (name \"Records.Item\")",
    );
    record.contains("(kind record)");
    record.contains("(type-decl");
    for (name, documentation) in [
        ("Records.own", "Definition documentation wins."),
        ("Records.inherited", "Inherited declaration documentation."),
    ] {
        let response = ok(
            &mut session,
            &format!(
                "describe-symbol (module \"app.ordered\") (name {})",
                quote(name)
            ),
        );
        assert_eq!(response.string("doc"), documentation);
    }
    let sealed_selection = initial_source.rfind("OpaqueIntMap.singleton").unwrap();
    let sealed_type_at = ok(
        &mut session,
        &format!("type-at (module \"app.ordered\") (offset {sealed_selection})"),
    );
    assert_opaque_type(&sealed_type_at);
    assert_eq!(sealed_type_at.number("start"), sealed_selection);
    assert_eq!(
        sealed_type_at.number("end"),
        sealed_selection + "OpaqueIntMap.singleton".len()
    );
    let selection = initial_source.rfind("IntMap.compare").unwrap();
    let type_at = ok(
        &mut session,
        &format!("type-at (module \"app.ordered\") (offset {selection})"),
    );
    assert_eq!(type_at.string("ty"), "Int -> Int -> Bool");
    assert_eq!(type_at.number("start"), selection);
    assert_eq!(type_at.number("end"), selection + "IntMap.compare".len());
    let references = ok(
        &mut session,
        &format!("find-references (def {})", quote(type_at.string("symbol"))),
    );
    references.contains("app.ordered.example");
    let location = session
        .describe_symbol("app.ordered", "IntOrd.compare")
        .unwrap()
        .location
        .unwrap();
    assert_eq!(
        &initial_source[location.span.start as usize..location.span.end as usize],
        "compare"
    );

    ok(
        &mut session,
        "eval (module \"app.ordered\") (expr \"(IntMap.singleton 1 true)\") (bind-root \"m\")",
    );
    let original_type = root_type(&session);
    let original_root = session.roots["m"].clone();
    let inspect = ok(&mut session, "inspect-root (root \"m\")");
    inspect.contains("app.ordered.MakeMap(app.ordered.IntOrd).Map");
    assert_eq!(
        inspect.number("created-gen") as u64,
        original_root.created_gen.0
    );
    assert_eq!(
        inspect.number("origin-revision") as u64,
        original_root.origin_revision.unwrap().0
    );
    let generation = session.active_gen.id;
    let reversed = INT_ORD.replace("(int<= x y)", "(int<= y x)");
    published(
        session.define_form("app.ordered", &reversed),
        GenId(generation.0 + 1),
    );
    assert_eq!(root_type(&session), original_type);
    assert_eq!(session.roots["m"].value, original_root.value);
    assert_eq!(
        session.roots["m"].origin_revision,
        original_root.origin_revision
    );
    let retained = session.inspect_root("m").unwrap();
    assert_eq!(retained.created_gen, Some(original_root.created_gen));
    assert_eq!(retained.origin_revision, original_root.origin_revision);
    eval(&mut session, "(IntOrd.compare 1 2)", "false");
    eval(&mut session, "(IntMap.compare 1 2)", "false");
    session
        .eval(
            Some("app.ordered"),
            "(: sealed OpaqueIntMap.Map Bool)",
            None,
        )
        .unwrap();
    eval(
        &mut session,
        "(match m [IntMap.Empty false] [(IntMap.Entry key value) value])",
        "true",
    );

    // The same batch path used by C-c C-c preserves absent incoming docs and siblings.
    let batch_functor = MAKE_MAP.replace(
        "(define (singleton key value) (Entry key value))",
        "(define singleton (fn [key value] (Entry key value)))",
    );
    let batch = format!("; Updated map factory.\n{batch_functor}\n{reversed}");
    let generation = session.active_gen.id;
    published(
        session.define_form("app.ordered", &batch),
        GenId(generation.0 + 1),
    );
    let active_source = &session.active_gen.modules["app.ordered"].source;
    assert_eq!(
        active_source,
        &initial_source
            .replace(INT_ORD, &reversed)
            .replace(MAKE_MAP, &batch_functor)
            .replace("; Map factory.", "; Updated map factory.")
    );
    for (name, doc) in [
        ("MakeMap", "Updated map factory."),
        ("IntOrd", "Integer ordering."),
        ("sibling", "Sibling documentation."),
    ] {
        assert_eq!(
            ok(
                &mut session,
                &format!(
                    "describe-symbol (module \"app.ordered\") (name {})",
                    quote(name)
                )
            )
            .string("doc"),
            doc
        );
    }

    let changed_layout = MAKE_MAP
        .replace("(Entry Key v)", "(Entry Key v String)")
        .replace("(Entry key value)", "(Entry key value \"\")");
    let generation = session.active_gen.id;
    let candidate = match session.define_form("app.ordered", &changed_layout) {
        PublishOutcome::NeedsRepair {
            candidate,
            base_gen,
            conditions,
        } => {
            assert_eq!(base_gen, generation);
            assert!(conditions.iter().any(|condition| matches!(condition,
                Condition::LiveValueObstacle { root, path, old_type_id, .. }
                if root == "m" && path == &RetainingPath(vec![PathStep::Root("m".into())]) && *old_type_id == original_type)), "{conditions:?}");
            candidate
        }
        other => panic!("layout change must require repair: {other:?}"),
    };
    assert_eq!(session.active_gen.id, generation);
    assert_eq!(root_type(&session), original_type);
    assert_eq!(session.roots["m"].value, original_root.value);
    let guard = format!(
        "(candidate {}) (expected-gen {})",
        candidate.0, generation.0
    );
    ok(&mut session, &format!("repair-replace-root {guard} (root \"m\") (module \"app.ordered\") (extract {}) (bind \"old\") (expr {})",
        quote("(match m [IntMap.Empty false] [(IntMap.Entry key value) value])"), quote("(IntMap.singleton 1 old)")));
    assert_eq!(session.active_gen.id, generation);
    assert_eq!(session.roots["m"].value, original_root.value);
    ok(
        &mut session,
        &format!(
            "repair-replace-root {guard} (root \"sealed\") (module \"app.ordered\") (expr {})",
            quote("(OpaqueIntMap.singleton 2 false)")
        ),
    );
    match session
        .repair(RepairAction::RetryCommit {
            candidate,
            expected_gen: generation,
        })
        .unwrap()
    {
        RepairOutcome::Committed {
            new_gen,
            replaced_roots,
            ..
        } => {
            assert_eq!(new_gen, GenId(generation.0 + 1));
            assert_eq!(replaced_roots, ["m", "sealed"]);
        }
        other => panic!("expected atomic commit: {other:?}"),
    }
    session
        .eval(
            Some("app.ordered"),
            "(: sealed OpaqueIntMap.Map Bool)",
            None,
        )
        .unwrap();
    let error = session
        .eval(Some("app.ordered"), "(: sealed IntMap.Map Bool)", None)
        .unwrap_err();
    assert!(
        error
            .message
            .contains("abstract type equation is not exposed"),
        "{error:?}"
    );
    assert_eq!(error.span, Span::new(2, 3, 9));
    session.release_root("sealed").unwrap();
    let migrated = session.inspect_root("m").unwrap();
    assert_eq!(migrated.created_gen, Some(session.active_gen.id));
    assert_ne!(migrated.origin_revision, original_root.origin_revision);
    let replacement_type = root_type(&session);
    assert_ne!(replacement_type, original_type);
    assert!(!session.active_gen.types.contains_key(&original_type));
    assert!(session.active_gen.types.contains_key(&replacement_type));
    eval(
        &mut session,
        "(match m [IntMap.Empty false] [(IntMap.Entry key value label) value])",
        "true",
    );
    match session.inspect_root("m").unwrap().details {
        ValueDetails::Adt {
            type_id, fields, ..
        } => {
            assert_eq!(type_id, replacement_type);
            assert_eq!(fields.len(), 3);
            assert_eq!(fields[2].summary, "\"\"");
        }
        other => panic!("expected migrated map: {other:?}"),
    }
    let old_revision = original_root.origin_revision.unwrap();
    let gc = session.gc_revisions();
    assert!(gc.revisions_freed > 0, "{gc:?}");
    assert!(!session.revisions.contains_key(&old_revision));
    assert!(!session
        .revisions
        .values()
        .any(|revision| revision.deps.iter().any(
            |dep| matches!(dep, gneiss::core::ir::DepRef::Type { id } if *id == original_type)
        )));
    eprintln!("Slice 4 live workflow: {:?}", workflow.elapsed());
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-modules-slice4-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn command() -> std::process::Command {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_EVAL_FUEL")
        .env_remove("GNEISS_CACHE_DIR");
    command
}

#[test]
fn terminal_module_docs_inspection_and_repair_use_the_live_protocol() {
    use std::{io::Write, process::Stdio};
    let start = Instant::now();
    let dir = TempDir::new();
    let entry = dir.0.join("ordered.gneiss");
    std::fs::write(&entry, source()).unwrap();
    let changed_layout = MAKE_MAP
        .replace("(Entry Key v)", "(Entry Key v String)")
        .replace("(Entry key value)", "(Entry key value \"\")");
    let input = format!(
        r#",doc IntMap.singleton
,doc OpaqueIntMap.Map
,bind m (IntMap.singleton 1 true)
,inspect m
{changed_layout}
,repair
,repair migrate m (match m [IntMap.Empty false] [(IntMap.Entry key value) value]) => (IntMap.singleton 1 old)
,repair commit
(match m [IntMap.Empty false] [(IntMap.Entry key value label) value])
,inspect m
,gc
,quit
"#
    );
    let mut child = command()
        .arg("repl")
        .arg("--no-stdlib")
        .arg(&entry)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap()
    );
    assert!(output.status.success(), "{text}");
    for expected in [
        "app.ordered.MakeMap(app.ordered.IntOrd).singleton",
        "Construct one entry.",
        "app.ordered.MakeMap(app.ordered.IntOrd).Map",
        "[live-value-obstacle] root `m`",
        "Candidate #1",
        "READY TO COMMIT",
        "=> committed gen",
        "=> true : Bool",
        "GC reclaimed:",
        "type-id:",
        "created-gen:",
        "origin-revision:",
    ] {
        assert!(text.contains(expected), "missing {expected:?}: {text}");
    }
    assert!(!text.contains("[compile-error]"), "{text}");
    eprintln!(
        "Slice 4 real REPL startup and repair transcript: {:?}",
        start.elapsed()
    );
}

#[test]
fn ordered_module_dogfood_checks_runs_and_is_canonically_formatted() {
    let start = Instant::now();
    let entry = "examples/modules/main.gneiss";
    for args in [
        vec!["check", entry],
        vec!["run", entry],
        vec!["fmt", "--check", entry],
        vec!["fmt", "--check", "examples/modules/ordered.gneiss"],
    ] {
        let output = command().args(&args).output().unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{args:?}: {stdout}\n{stderr}");
        if args[0] == "run" {
            assert_eq!(
                stdout,
                "Static modules: maps, sets, aliases and sealed views passed.\n"
            );
        }
    }
    eprintln!("Slice 4 dogfood check/run/fmt CLI: {:?}", start.elapsed());
}
