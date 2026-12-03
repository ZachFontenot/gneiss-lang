use gneiss::{
    live::{GenId, LiveSession, ManifestError, ManifestStore, PublishOutcome},
    vm::heap::Value,
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "gneiss-stage6-manifest-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn ln6_manifest_recovers_last_commit_and_discards_interrupted_write() {
    let started = std::time::Instant::now();
    let dir = TempDir::new();
    let store = ManifestStore::new(&dir.0);
    assert!(store
        .load(std::rc::Rc::new(gneiss::live::SeedFrontend))
        .unwrap()
        .is_none());
    let mut session = LiveSession::from_sources(BTreeMap::from([(
        "app.gneiss".into(),
        "; Unicode and escapes: λ \\\n(module app)\n(define (f x) (+ x 1))\n".into(),
    )]))
    .unwrap();
    let saved = store.save(&session).unwrap();
    assert!(saved.committed);
    assert_eq!(saved.dir_sync_warning, None);
    assert!(matches!(
        session.define_form("app", "(define (f x) (+ x 2))"),
        PublishOutcome::Published {
            new_gen: GenId(2),
            ..
        }
    ));
    store.save(&session).unwrap();
    let manifest = dir.0.join("manifest.gneiss-gen");
    let committed = fs::read_to_string(&manifest).unwrap();
    store.save(&session).unwrap();
    assert_eq!(fs::read_to_string(&manifest).unwrap(), committed);
    let interrupted = dir.0.join("manifest.gneiss-gen.tmp.99999.1");
    fs::write(&interrupted, "(gneiss-generation (version").unwrap();
    let mut restored = store
        .load(std::rc::Rc::new(gneiss::live::SeedFrontend))
        .unwrap()
        .unwrap();
    assert!(!interrupted.exists());
    assert_eq!(restored.active_gen.id, GenId(2));
    assert_eq!(restored.active_gen.revisions, session.active_gen.revisions);
    assert_eq!(
        restored.eval(Some("app"), "(f 40)", None).unwrap().value,
        Value::Int(42)
    );
    assert!(matches!(
        restored.define_form("app", "(define (f x) (+ x 3))"),
        PublishOutcome::Published {
            new_gen: GenId(3),
            ..
        }
    ));

    for (source, reason) in [
        ("(gneiss-generation", "unclosed delimiter"),
        ("(gneiss-generation (version 2) (generation \"2\") (modules) (revisions))", "unsupported manifest version"),
        ("(gneiss-generation (version 1) (generation \"2\") (modules (\"app\" \"(module app) (define x 1)\")) (revisions))", "verified revision identities"),
        ("(gneiss-generation (version 1) (generation \"18446744073709551616\") (modules) (revisions))", "identity exceeds u64"),
    ] {
        fs::write(&manifest, source).unwrap();
        match store.load(std::rc::Rc::new(gneiss::live::SeedFrontend)) {
            Err(ManifestError::CorruptManifest { path, message }) => {
                assert_eq!(path, manifest);
                assert!(message.contains(reason), "{message}");
            }
            _ => panic!("expected corrupt manifest: {reason}"),
        }
    }
    eprintln!(
        "ln6_manifest_recovers_last_commit_and_discards_interrupted_write: {:?}",
        started.elapsed()
    );
}

#[test]
fn inspection_covers_scalars_collections_and_partial_values() {
    use gneiss::{
        live::{ValueDetails, ValueKind},
        vm::heap::GcId,
    };
    let started = std::time::Instant::now();
    let mut live = LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app)\n(define-type Duo (Duo Int String))\n(define (helper x) (+ x 1))".into(),
    )]))
    .unwrap();
    for (expr, kind, summary) in [
        ("42", ValueKind::Int, "42"),
        ("true", ValueKind::Bool, "true"),
        ("()", ValueKind::Unit, "()"),
        (r"#\x", ValueKind::Char, r"#\x"),
        (r"#\space", ValueKind::Char, r"#\space"),
        (r"#\newline", ValueKind::Char, r"#\newline"),
        (r"#\return", ValueKind::Char, r"#\return"),
        (r"#\tab", ValueKind::Char, r"#\tab"),
        (r"#\\", ValueKind::Char, r"#\\"),
        (r"#\u{1f}", ValueKind::Char, r"#\u{1f}"),
        ("None", ValueKind::Adt, "None"),
        ("(Some 42)", ValueKind::Adt, "(Some 42)"),
        ("int-map-empty", ValueKind::IntMap, "{}"),
        ("str-map-empty", ValueKind::StrMap, "{}"),
        ("\"hello\"", ValueKind::String, "\"hello\""),
    ] {
        live.eval(None, expr, Some("value")).unwrap();
        let inspected = live.inspect_root("value").unwrap();
        assert_eq!(inspected.kind, kind);
        assert_eq!(inspected.summary, summary);
        assert!(inspected.ty.is_some());
    }
    let bytes = format!(
        r#"(bytes-slice 1 258 (bytes-from-str "{}"))"#,
        "x".repeat(300)
    );
    live.eval(None, &bytes, Some("binary")).unwrap();
    let binary = live.inspect_root("binary").unwrap();
    assert_eq!(binary.kind, ValueKind::Bytes);
    assert_eq!(binary.summary, "<bytes len 257>");
    assert_eq!(binary.formatted_type.as_deref(), Some("Bytes"));
    assert!(matches!(
        binary.details,
        ValueDetails::Bytes {
            len: 257,
            backing_len: 300
        }
    ));

    let large_map = (0..12).rev().fold("int-map-empty".to_owned(), |map, key| {
        format!("(int-map-insert {key} {key} {map})")
    });
    live.eval(None, &large_map, Some("large")).unwrap();
    assert_eq!(
        live.inspect_root("large").unwrap().summary,
        "{0 => 0, 1 => 1, 2 => 2, 3 => 3, 4 => 4, 5 => 5, 6 => 6, 7 => 7, ... (12 total)}"
    );
    live.eval(None, "helper", Some("function")).unwrap();
    let inspected = live.inspect_root("function").unwrap();
    assert!(
        matches!(inspected.details, ValueDetails::Global { ref def_id, ref source_excerpt, .. }
        if def_id.0 == "app.helper" && source_excerpt.as_deref() == Some("(define (helper x) (+ x 1))"))
    );
    live.eval(None, "(Duo 7 \"seven\")", Some("data")).unwrap();
    assert!(
        matches!(live.inspect_root("data").unwrap().details, ValueDetails::Adt { fields, .. }
        if fields.len() == 2 && fields[0].summary == "7" && fields[1].summary == "\"seven\"")
    );
    live.eval(None, "(Duo 7)", Some("constructor")).unwrap();
    assert!(
        matches!(live.inspect_root("constructor").unwrap().details, ValueDetails::PartialCtor { arity: 2, args, .. }
        if args.len() == 1 && args[0].summary == "7")
    );
    live.eval(None, "(str-concat \"prefix\")", Some("primitive"))
        .unwrap();
    assert!(
        matches!(live.inspect_root("primitive").unwrap().details, ValueDetails::PartialPrim { name, args }
        if name == "str-concat" && args.len() == 1 && args[0].summary == "\"prefix\"")
    );
    live.eval(
        None,
        "(int-map-insert 7 \"seven\" (int-map-insert 2 \"two\" int-map-empty))",
        Some("ints"),
    )
    .unwrap();
    assert!(
        matches!(live.inspect_root("ints").unwrap().details, ValueDetails::IntMap { len: 2, entries }
        if entries[0].0 == 2 && entries[1].0 == 7 && entries[1].1.summary == "\"seven\"")
    );
    live.eval(
        None,
        "(str-map-insert \"z\" 7 (str-map-insert \"a\" 2 str-map-empty))",
        Some("strings"),
    )
    .unwrap();
    assert_eq!(
        live.inspect_root("strings").unwrap().summary,
        r#"{"a" => 2, "z" => 7}"#
    );
    assert!(
        matches!(live.inspect_root("strings").unwrap().details, ValueDetails::StrMap { len: 2, entries }
        if entries[0].0 == "a" && entries[1].0 == "z" && entries[1].1.summary == "7")
    );
    assert_eq!(
        live.inspect_gc_id(GcId(u32::MAX)).unwrap_err(),
        gneiss::live::InspectError::UnknownGcId(GcId(u32::MAX))
    );
    assert_eq!(
        live.inspect_root("missing").unwrap_err(),
        gneiss::live::InspectError::UnknownRoot("missing".into())
    );
    eprintln!(
        "inspection_covers_scalars_collections_and_partial_values: {:?}",
        started.elapsed()
    );
}

#[path = "support/harness.rs"]
mod wire;

mod l9 {
    use super::wire::{boot, error, ok, parse, Node};
    use gneiss::{core::ir::DefId, live::kernel::HarnessKernel, span::Span};

    fn describe(k: &mut HarnessKernel, module: &str, name: &str) -> Node {
        ok(
            k,
            &format!("describe-symbol (module {module:?}) (name {name:?})"),
        )
    }
    fn at(k: &mut HarnessKernel, offset: usize) -> Node {
        ok(k, &format!("type-at (module \"a\") (offset {offset})"))
    }
    fn define(k: &mut HarnessKernel, module: &str, source: &str) {
        let published = ok(
            k,
            &format!("define-form (module {module:?}) (source {source:?})"),
        );
        assert_eq!(published.list()[0].text(), "published");
    }
    fn completions(k: &mut HarnessKernel, module: &str, prefix: &str) -> Node {
        ok(
            k,
            &format!("completions (module {module:?}) (prefix {prefix:?})"),
        )
    }
    fn labels<'a>(records: &'a Node, key: &str) -> Vec<&'a str> {
        records.list().iter().map(|r| r.field(key).text()).collect()
    }
    fn span(file: u32, source: &str, text: &str) -> Span {
        let start = source.find(text).unwrap();
        Span::new(file, start, start + text.len())
    }
    #[test]
    fn l9_symbols_imports_docs_and_current_generation() {
        let a = "(module a)\n(export helper Packet State Off On)\n; Increment λ\n; Kept verbatim\n  (define (helper x) (+ x 1))\n; Packet documentation\n(define-record Packet [value : Int])\n; State documentation\n(define-type State Off (On Int))\n(define-type (Duo a b) (Both a b))\n";
        let b = "(module b)\n(import a)\n(define (use x) (a.helper x))\n";
        let mut k = boot(&[("a.gneiss", a), ("b.gneiss", b)]);
        let helper = describe(&mut k, "a", "helper");
        for (key, value) in [
            ("kind", "def"),
            ("canonical-name", "a.helper"),
            ("doc", "Increment λ\nKept verbatim"),
            ("ty", "Int -> Int"),
        ] {
            assert_eq!(helper.field(key).text(), value);
        }
        let scheme = parse("((vars ()) (body (fun Int Int)))");
        assert_eq!(*helper.field("scheme"), scheme);
        assert_eq!(*helper.field("dependents"), parse("(\"b.use\")"));
        let location = helper.field("location");
        assert_eq!(
            (
                location.field("line").number(),
                location.field("col").number()
            ),
            (5, 3)
        );
        assert_eq!(location.field("path").text(), "a.gneiss");
        assert_eq!(
            location.field("span").span(),
            span(0, a, "(define (helper x) (+ x 1))")
        );
        assert_eq!(location.field("file-id").number(), 0);
        assert_eq!(
            helper.field("revision").number(),
            k.with_user(|u| u.active_gen.revisions[&DefId("a.helper".into())].0)
        );
        assert_eq!(describe(&mut k, "b", "a.helper"), helper);
        let user = describe(&mut k, "b", "use");
        assert!(user.field("deps").list().contains(&parse(
            "(def \"a.helper\" (expected-scheme ((vars ()) (body (fun Int Int)))))"
        )));
        let record = describe(&mut k, "a", "Packet");
        assert_eq!(record.field("kind").text(), "record");
        assert_eq!(record.field("doc").text(), "Packet documentation");
        let decl = record.field("type-decl");
        assert_eq!(*decl.field("record-fields"), parse("(\"value\")"));
        let [ctor] = decl.field("ctors").list() else {
            panic!("expected one constructor")
        };
        assert_eq!(*ctor.field("formatted-fields"), parse("(\"Int\")"));
        let duo = describe(&mut k, "a", "Duo");
        assert_eq!(
            *duo.field("type-decl").field("ctors").list()[0].field("formatted-fields"),
            parse("(\"a\" \"b\")")
        );
        let inventory = ok(&mut k, "list-module (module \"a\")");
        for kind in ["record", "ctor"] {
            assert!(inventory.field("symbols").list().iter().any(|s| s
                .field("canonical-name")
                .text()
                == "a.Packet"
                && s.field("kind").text() == kind));
        }
        let state = describe(&mut k, "b", "a.State");
        assert_eq!(state.field("kind").text(), "type");
        assert_eq!(state.field("doc").text(), "State documentation");
        assert_eq!(state.field("type-decl").field("ctors").list().len(), 2);
        assert_eq!(describe(&mut k, "b", "a.On").field("kind").text(), "ctor");
        for name in ["Option", "Result", "Pair"] {
            assert!(!describe(&mut k, "b", name)
                .field("type-decl")
                .list()
                .is_empty());
        }
        for name in ["None", "Some", "Ok", "Err"] {
            assert_eq!(describe(&mut k, "b", name).field("kind").text(), "ctor");
        }
        assert_eq!(
            describe(&mut k, "b", "Some").field("ty").text(),
            "a -> Option a"
        );
        let primitive = describe(&mut k, "b", "str-byte-len");
        assert_eq!(primitive.field("kind").text(), "prim");
        assert_eq!(primitive.field("ty").text(), "String -> Int");
        assert!(!primitive.field("scheme").list().is_empty());
        assert_eq!(
            describe(&mut k, "b", "vec-len").field("ty").text(),
            "[a] -> Int"
        );
        for key in ["location", "revision"] {
            assert_eq!(primitive.field(key).text(), "nil");
        }

        define(
            &mut k,
            "b",
            "; No more helper dependency\n(define (use x) (+ x 2))",
        );
        assert!(describe(&mut k, "a", "helper")
            .field("dependents")
            .list()
            .is_empty());
        let updated = describe(&mut k, "b", "use");
        assert_eq!(updated.field("doc").text(), "No more helper dependency");
        assert_ne!(updated.field("revision"), user.field("revision"));
        assert!(!updated
            .field("deps")
            .list()
            .iter()
            .any(|dep| dep.list()[0].text() == "def" && dep.list()[1].text() == "a.helper"));
        assert_eq!(
            error(
                &mut k,
                "describe-symbol (module \"missing\") (name \"x\")",
                "unknown-module"
            )[2]
            .text(),
            "unknown module missing"
        );
        assert_eq!(
            error(
                &mut k,
                "describe-symbol (module \"a\") (name \"missing\")",
                "unknown-symbol"
            )[2]
            .text(),
            "unknown symbol missing in module a"
        );
    }

    #[test]
    fn l9_type_at_lexical_bindings_and_polymorphic_instantiation() {
        let source = "(module a)\n; whitespace is not an expression\n(define (id x) x)\n(define (compute n) (let [identity (fn [item] item) count (identity n)] (match (Some count) [(Some found) (+ found 1)] [None 0])))\n(define (lambda n) ((fn [argument] (+ argument 3)) n))\n(define (poly n) (let [same (fn [x] x) flag (same true)] (if flag (same n) 0)))\n(define (recursive n) (define (loop k) (if (int= k 0) k (loop (- k 1)))) (loop n))\n";
        let mut k = boot(&[("a.gneiss", source)]);
        for (needle, skip, expected, exact) in [
            ("(+ found 1)", 0, "Int", "(+ found 1)"),
            ("found 1", 0, "Int", "found"),
            ("(identity n)", 1, "Int -> Int", "identity"),
            ("(identity n)", 10, "Int", "n"),
            ("argument 3", 0, "Int", "argument"),
            ("(same true)", 1, "Bool -> Bool", "same"),
            ("(same n)", 1, "Int -> Int", "same"),
            ("(loop (- k 1))", 1, "Int -> Int", "loop"),
            ("[argument]", 1, "Int", "argument"),
            ("count (identity", 0, "Int", "count"),
        ] {
            let start = source.find(needle).unwrap() + skip;
            let reply = at(&mut k, start);
            assert_eq!(reply.field("ty").text(), expected, "{needle}");
            assert_eq!(
                reply.field("span").span(),
                Span::new(0, start, start + exact.len()),
                "{needle}"
            );
        }
        for offset in [source.find("whitespace").unwrap(), source.len()] {
            let reply = error(
                &mut k,
                &format!("type-at (module \"a\") (offset {offset})"),
                "no-expression",
            );
            assert_eq!(
                reply[2].text(),
                format!("no expression at offset {offset} in module a")
            );
        }
        let offset = source.len() + 1;
        let reply = error(
            &mut k,
            &format!("type-at (module \"a\") (offset {offset})"),
            "offset-out-of-range",
        );
        assert_eq!(
            reply[2].text(),
            format!("offset {offset} out of range (len {})", source.len())
        );
    }

    #[test]
    fn l9_references_use_exact_spans_across_modules() {
        let a = "(module a)\n(export helper Flag Mark)\n(define-type Flag (Mark Int))\n(define (helper x) (+ x 1))\n(define (local x) (helper (helper x)))\n(define (make x) (Mark x))\n(define (unwrap value) (match value [(Mark payload) payload]))\n";
        let b = "(module b)\n(import a)\n(define (use x) (a.helper x))\n(define (make x) (a.Mark x))\n(define (unwrap value) (match value [(a.Mark payload) payload]))\n";
        let mut k = boot(&[("a.gneiss", a), ("b.gneiss", b)]);
        let refs = ok(&mut k, "find-references (def \"a.helper\")");
        let start = a.find("(helper (helper x))").unwrap();
        let sites = |refs: &Node| {
            refs.list()
                .iter()
                .map(|r| {
                    (
                        r.field("def").text().to_owned(),
                        r.field("location").field("span").span(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            sites(&refs),
            [
                ("a.local".into(), Span::new(0, start + 1, start + 7)),
                ("a.local".into(), Span::new(0, start + 9, start + 15)),
                ("b.use".into(), span(1, b, "a.helper"))
            ]
        );
        assert_eq!(
            refs.list()[0].field("location").field("path").text(),
            "a.gneiss"
        );
        assert_eq!(
            refs.list()[2].field("location").field("path").text(),
            "b.gneiss"
        );
        let ty = describe(&mut k, "a", "Flag")
            .field("type-decl")
            .field("type-id")
            .number();
        let sites = sites(&ok(&mut k, &format!("find-references (type-id \"{ty}\")")));
        for (file, source, canonical, token, suffix) in [
            (0, a, "a.make", "Mark", " x"),
            (1, b, "b.make", "a.Mark", " x"),
            (0, a, "a.unwrap", "Mark", " payload"),
            (1, b, "b.unwrap", "a.Mark", " payload"),
        ] {
            let start = source.find(&format!("{token}{suffix}")).unwrap();
            assert!(
                sites.contains(&(
                    canonical.into(),
                    Span::new(file, start, start + token.len())
                )),
                "{sites:?}"
            );
        }
        assert!(sites.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn l9_module_inventory_and_sorted_completions() {
        let a = "(module a)\n(export helper Flag Mark)\n(define-type Flag (Mark Int))\n(define (helper x) (+ x 1))\n";
        let b = "(module b)\n(import a)\n(define (use x) (a.helper x))\n";
        let mut k = boot(&[("a.gneiss", a), ("b.gneiss", b)]);
        let modules = ok(&mut k, "list-modules");
        assert_eq!(labels(&modules, "name"), ["a", "b"]);
        let module = &modules.list()[0];
        assert_eq!(module.field("def-count").number(), 1);
        assert_eq!(module.field("type-count").number(), 1);
        assert_eq!(
            *module.field("exports"),
            parse("(\"helper\" \"Flag\" \"Mark\")")
        );
        let detail = ok(&mut k, "list-module (module \"a\")");
        for (name, kind) in [("a.helper", "def"), ("a.Flag", "type"), ("a.Mark", "ctor")] {
            assert!(detail.field("symbols").list().iter().any(|s| s
                .field("canonical-name")
                .text()
                == name
                && s.field("kind").text() == kind));
        }
        assert_eq!(
            labels(&completions(&mut k, "b", "a."), "label"),
            ["a.Flag", "a.Mark", "a.helper"]
        );
        let locals = completions(&mut k, "b", "us");
        let [item] = locals.list() else {
            panic!("expected one completion")
        };
        assert_eq!(item.field("label").text(), "use");
        assert_eq!(item.field("kind").text(), "def");
        assert_eq!(item.field("detail").text(), "Int -> Int");
        let primitives = completions(&mut k, "b", "str-");
        assert!(!primitives.list().is_empty());
        let names = labels(&primitives, "label");
        assert!(names.iter().all(|name| name.starts_with("str-")));
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(labels(&primitives, "kind")
            .iter()
            .all(|&kind| kind == "prim"));
        assert_eq!(labels(&completions(&mut k, "b", "Som"), "label")[0], "Some");
        for body in [
            "list-module (module \"missing\")",
            "completions (module \"missing\") (prefix \"\")",
        ] {
            assert_eq!(
                error(&mut k, body, "unknown-module")[2].text(),
                "unknown module missing"
            );
        }
    }

    #[test]
    fn l9_source_locations_follow_current_text_with_unicode_columns() {
        let source = "(module a)\n(define banner \"λ\") (define (stable x) (+ x 1))\n(define (caller x) (stable x))\n";
        let mut k = boot(&[("a.gneiss", source)]);
        let before = describe(&mut k, "a", "stable");
        let location = before.field("location");
        assert_eq!(location.field("line").number(), 2);
        assert_eq!(
            location.field("col").number() as usize,
            "(define banner \"λ\") ".chars().count() + 1
        );
        define(
            &mut k,
            "a",
            "; A longer banner shifts following source spans.\n(define banner \"λλλλ\")",
        );
        let after = describe(&mut k, "a", "stable");
        let source = k.with_user(|s| s.active_gen.modules["a"].source.clone());
        assert_eq!(before.field("revision"), after.field("revision"));
        let loc = after.field("location").field("span").span();
        assert_eq!(loc, span(0, &source, "(define (stable x) (+ x 1))"));
        assert_ne!(loc, before.field("location").field("span").span());
        let expr = span(0, &source, "(+ x 1)");
        let info = at(&mut k, expr.start as usize);
        assert_eq!(info.field("ty").text(), "Int");
        assert_eq!(info.field("span").span(), expr);
        let refs = ok(&mut k, "find-references (def \"a.stable\")");
        let [only] = refs.list() else {
            panic!("expected only one reference")
        };
        let start = source.rfind("stable").unwrap();
        assert_eq!(
            only.field("location").field("span").span(),
            Span::new(0, start, start + "stable".len())
        );
    }

    #[test]
    fn case_pattern_binder_type_is_distinct_from_match_result() {
        let source = "(module a)\n(define (f n) (match (Some n) [(Some captured) (int= captured 0)] [None false]))\n";
        let mut k = boot(&[("a.gneiss", source)]);
        let token = span(0, source, "captured");
        let result = at(&mut k, token.start as usize);
        assert_eq!(result.field("ty").text(), "Int");
        assert_eq!(result.field("span").span(), token);
    }

    #[test]
    fn source_edits_and_docs_do_not_consume_multiline_string_content() {
        let source = "(module app)\n(define sibling \"first\n; not-doc\")\n(define x 1)\n";
        let mut k = boot(&[("app", source)]);
        assert_eq!(describe(&mut k, "app", "x").field("doc").text(), "nil");
        assert_eq!(
            ok(&mut k, "undefine (module \"app\") (name \"x\")").list()[0].text(),
            "published"
        );
        assert_eq!(
            k.with_user(|s| s.active_gen.modules["app"].source.clone()),
            source.replace("(define x 1)", "")
        );
        let expr = "(str= sibling \"first\\n; not-doc\")";
        assert_eq!(
            ok(&mut k, &format!("eval (module \"app\") (expr {expr:?})"))
                .field("value")
                .text(),
            "true"
        );
        define(&mut k, "app", "; x docs\n(define x 2)");
        assert_eq!(describe(&mut k, "app", "x").field("doc").text(), "x docs");
        assert_eq!(
            completions(&mut k, "app", "x").list()[0]
                .field("doc")
                .text(),
            "x docs"
        );
        define(&mut k, "app", "; fresh docs\n(define x 3)");
        assert_eq!(
            describe(&mut k, "app", "x").field("doc").text(),
            "fresh docs"
        );
        assert!(k.with_user(|s| s.active_gen.modules["app"]
            .source
            .contains("(define sibling \"first\n; not-doc\")")));
    }
}
mod l7 {
    use gneiss::{
        core::ir::{CoreType, PrimType},
        live::{
            GenId, InspectError, LiveSession, PathStep, PublishOutcome, RetainingPath,
            RetentionReason, ValueDetails,
        },
        span::Span,
        vm::heap::Value,
    };
    use std::collections::BTreeMap;

    #[test]
    fn l7_old_closure_provenance_and_complete_reclamation() {
        let started = std::time::Instant::now();
        let mut live = LiveSession::from_sources(BTreeMap::from([(
            "app".into(),
            "(module app)\n(define (helper x) (+ x 1))".into(),
        )]))
        .unwrap();
        let source = "(let [k 10] (fn [y] (helper (+ k y))))";
        let output = live.eval(None, source, Some("r")).unwrap();
        let revision = output.revision;
        let snapshot = live.revisions[&revision].snapshot;
        let Value::Heap(gc_id) = output.value else {
            panic!("closure must have heap identity")
        };
        let mut obsolete = Vec::new();
        for n in 2..=4 {
            obsolete.extend(live.active_gen.revisions.values().copied());
            assert!(
                matches!(live.define_form("app", &format!("(define (helper x) (+ x {n}))")), PublishOutcome::Published { new_gen, .. } if new_gen == GenId(n))
            );
        }
        let inspected = live.inspect_root("r").unwrap();
        assert_eq!(
            inspected.retaining_paths,
            [RetainingPath(vec![PathStep::Root("r".into())])]
        );
        let ValueDetails::Closure {
            code_id,
            revision: actual_revision,
            span,
            source_excerpt,
            captures,
            ..
        } = inspected.details
        else {
            panic!("expected closure details")
        };
        assert_eq!(actual_revision, revision);
        let start = source.find("(fn").unwrap();
        assert_eq!(span, Span::new(1, start, source.len() - 1));
        assert_eq!(
            source_excerpt.as_deref(),
            Some(&source[start..source.len() - 1])
        );
        assert_eq!(captures.len(), 1);
        assert_eq!(captures[0].name, "k");
        assert_eq!(captures[0].ty, CoreType::Prim(PrimType::Int));
        assert_eq!(captures[0].formatted_type, "Int");
        assert_eq!(captures[0].summary, "10");
        let reasons = live.why_live(revision);
        assert!(reasons.iter().any(|r| matches!(r, RetentionReason::LiveClosure { root, path, gc_id: id, .. } if root == "r" && *id == gc_id && *path == RetainingPath(vec![PathStep::Root("r".into())]))));
        assert!(reasons
            .iter()
            .any(|r| matches!(r, RetentionReason::LiveRootOrigin { root } if root == "r")));
        let report = live.gc_revisions();
        assert_eq!(report.revisions_freed, 3);
        for id in obsolete {
            assert!(!live.revisions.contains_key(&id));
        }
        assert!(live.vm.code_store.contains(code_id));
        assert!(live.snapshots.contains_key(&snapshot));
        assert_eq!(
            live.eval(None, "(r 1)", None).unwrap().value,
            Value::Int(15)
        );
        live.release_root("r").unwrap();
        let report = live.gc_revisions();
        assert!(report.heap_freed > 0);
        assert!(!live.revisions.contains_key(&revision));
        assert!(!live.snapshots.contains_key(&snapshot));
        assert!(!live.vm.code_store.contains(code_id));
        assert_eq!(
            live.inspect_gc_id(gc_id).unwrap_err(),
            InspectError::UnknownGcId(gc_id)
        );
        assert_eq!(
            live.release_root("r").unwrap_err(),
            InspectError::UnknownRoot("r".into())
        );
        eprintln!(
            "l7_old_closure_provenance_and_complete_reclamation: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn l7_nested_shared_and_cyclic_closures_have_shortest_paths() {
        let started = std::time::Instant::now();
        let mut live = LiveSession::from_sources(BTreeMap::from([(
            "app".into(),
            "(module app)\n(define (helper x) (+ x 1))".into(),
        )]))
        .unwrap();
        live.eval(
            None,
            "(let [] (define (loop n) (if (int= n 0) (helper 1) (loop (- n 1)))) [loop])",
            Some("nested"),
        )
        .unwrap();
        let ValueDetails::Vector { elements, .. } = live.inspect_root("nested").unwrap().details
        else {
            panic!("vector details")
        };
        let id = elements[0].gc_id.unwrap();
        let inspected = live.inspect_gc_id(id).unwrap();
        assert_eq!(
            inspected.retaining_paths,
            [RetainingPath(vec![
                PathStep::Root("nested".into()),
                PathStep::VecIndex(0)
            ])]
        );
        let ValueDetails::Closure {
            revision, captures, ..
        } = inspected.details
        else {
            panic!("closure details")
        };
        assert!(captures.iter().any(|capture| capture.gc_id == Some(id)));
        assert!(live.why_live(revision).iter().any(
            |reason| matches!(reason, RetentionReason::LiveClosure { gc_id, .. } if *gc_id == id)
        ));
        live.eval(
            None,
            "(let [f (fn [n] (+ n 1)) wrapper (fn [n] (f n))] [wrapper f])",
            Some("graph"),
        )
        .unwrap();
        let ValueDetails::Vector { elements, .. } = live.inspect_root("graph").unwrap().details
        else {
            panic!("graph vector")
        };
        let f_id = elements[1].gc_id.unwrap();
        assert_eq!(
            live.inspect_gc_id(f_id).unwrap().retaining_paths,
            [RetainingPath(vec![
                PathStep::Root("graph".into()),
                PathStep::VecIndex(1)
            ])]
        );
        live.eval(
            None,
            "(let [f (fn [n] (+ n 1))] (fn [n] (f n)))",
            Some("capture"),
        )
        .unwrap();
        let ValueDetails::Closure { captures, .. } = live.inspect_root("capture").unwrap().details
        else {
            panic!("capture closure")
        };
        let captured = captures[0].gc_id.unwrap();
        assert_eq!(
            live.inspect_gc_id(captured).unwrap().retaining_paths,
            [RetainingPath(vec![
                PathStep::Root("capture".into()),
                PathStep::ClosureCapture {
                    index: 0,
                    name: "f".into()
                }
            ])]
        );
        live.release_root("graph").unwrap();
        live.release_root("capture").unwrap();
        live.eval(None, "nested", Some("alias")).unwrap();
        assert_eq!(live.inspect_gc_id(id).unwrap().retaining_paths.len(), 2);
        live.gc_revisions();
        live.release_root("nested").unwrap();
        live.release_root("alias").unwrap();
        live.gc_revisions();
        assert_eq!(
            live.inspect_gc_id(id).unwrap_err(),
            InspectError::UnknownGcId(id)
        );
        eprintln!(
            "l7_nested_shared_and_cyclic_closures_have_shortest_paths: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn pinned_generation_constants_and_candidate_revisions_are_retained() {
        let started = std::time::Instant::now();
        use super::wire::{ok, parse};
        use gneiss::{
            core::ir::DefId,
            live::{
                kernel::{HarnessKernel, KernelConfig},
                CandidateId,
            },
            project::discover_sysroot,
        };
        let mut live = LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app)\n(define (helper x) (+ x 1))\n(define saved (let [k 9] (fn [x] (+ k x))))"
            .into(),
    )]))
    .unwrap();
        let pin = live.pin_generation();
        let saved = DefId("app.saved".into());
        let revision = live.active_gen.revisions[&saved];
        let gc_id = match live.active_gen.constants[&live.active_gen.table.definitions[&saved]] {
            Value::Heap(id) => id,
            other => panic!("closure constant: {other:?}"),
        };
        assert!(matches!(
            live.define_form("app", "(define saved (let [k 12] (fn [x] (+ k x))))"),
            PublishOutcome::Published { .. }
        ));
        live.gc_revisions();
        assert!(live.vm.heap.get_opt(gc_id).is_some());
        assert!(live.why_live(revision).iter().any(|r| matches!(r, RetentionReason::PinnedGeneration { gen, def_id } if *gen == pin && *def_id == saved)));
        assert!(live.why_live(revision).iter().any(|r| matches!(r, RetentionReason::LiveConstant { def_id, gc_id: id, .. } if *def_id == saved && *id == gc_id)));
        live.unpin_generation(pin).unwrap();
        live.gc_revisions();
        assert_eq!(
            live.inspect_gc_id(gc_id).unwrap_err(),
            InspectError::UnknownGcId(gc_id)
        );
        assert!(!live.revisions.contains_key(&revision));
        let output = live.eval(None, "(fn [x] (helper x))", Some("r")).unwrap();
        let sysroot =
            discover_sysroot(Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))).unwrap();
        let gen = live.active_gen.id.0;
        let mut kernel = HarnessKernel::boot(live, &sysroot, KernelConfig::default()).unwrap();
        let candidate = ok(
            &mut kernel,
            r#"define-form (module "app") (source "(define (helper x) (int->str x))")"#,
        );
        assert_eq!(candidate.list()[0].text(), "needs-repair");
        assert!(candidate
            .field("conditions")
            .list()
            .iter()
            .any(|c| c.list()[0].text() == "live-closure-obstacle"
                && c.field("revision").number() == output.revision.0));
        let id = candidate.field("candidate").number();
        ok(&mut kernel, r#"release-root (root "r")"#);
        assert_eq!(
            ok(
                &mut kernel,
                &format!("repair-shelve (candidate {id}) (expected-gen {gen})")
            ),
            parse(&format!("(shelved (candidate {id}))"))
        );
        ok(&mut kernel, "gc-revisions");
        kernel.with_user(|s| {
            assert!(s.revisions.contains_key(&output.revision));
            assert!(s
                .why_live(output.revision)
                .contains(&RetentionReason::Candidate {
                    candidate: CandidateId(id)
                }));
        });
        ok(&mut kernel, &format!("repair-rebase (candidate {id})"));
        ok(
            &mut kernel,
            &format!("repair-discard (candidate {id}) (expected-gen {gen})"),
        );
        ok(&mut kernel, "gc-revisions");
        assert!(kernel.with_user(|s| !s.revisions.contains_key(&output.revision)));
        eprintln!(
            "pinned_generation_constants_and_candidate_revisions_are_retained: {:?}",
            started.elapsed()
        );
    }
}
