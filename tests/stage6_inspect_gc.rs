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
        live.inspect_gc_id(GcId(u64::from(u32::MAX))).unwrap_err(),
        gneiss::live::InspectError::UnknownGcId(GcId(u64::from(u32::MAX)))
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

#[test]
fn l11_pinned_and_following_closures_across_edit_and_removal() {
    use gneiss::{
        core::ir::DefId,
        live::{ClosureCodeStatus, ValueDetails},
    };
    let started = std::time::Instant::now();
    let mut live = LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app) (define (correct offset x) (+ x offset))".into(),
    )]))
    .unwrap();
    let correct = DefId("app.correct".into());
    let original = live.active_gen.revisions[&correct];
    live.eval(None, "(correct 102)", Some("pinned")).unwrap();
    let wrapper = live
        .eval(None, "(fn [x] (correct 102 x))", Some("wrapper"))
        .unwrap();
    live.eval(None, "correct", Some("fn_ref")).unwrap();
    let closure = |details| match details {
        ValueDetails::Closure {
            revision,
            code_status,
            active_revision,
            calls_globals,
            ..
        } => (revision, code_status, active_revision, calls_globals),
        other => panic!("expected a closure, got {other:?}"),
    };
    let assert_inspection = |live: &LiveSession, status| {
        let active = live.active_gen.revisions[&correct];
        assert_eq!(
            closure(live.inspect_root("pinned").unwrap().details),
            (original, status, Some(active), vec![])
        );
        assert_eq!(
            closure(live.inspect_root("wrapper").unwrap().details),
            (
                wrapper.revision,
                ClosureCodeStatus::Anonymous,
                None,
                vec![correct.clone()]
            )
        );
        assert!(matches!(live.inspect_root("fn_ref").unwrap().details,
            ValueDetails::Global { def_id, revision, .. } if def_id == correct && revision == active));
    };
    assert_inspection(&live, ClosureCodeStatus::Current);
    assert!(matches!(
        live.define_form("app", "(define (correct offset x) (- x offset))"),
        PublishOutcome::Published { .. }
    ));
    assert_ne!(live.active_gen.revisions[&correct], original);
    assert_inspection(&live, ClosureCodeStatus::PinnedOlder);
    live.release_root("wrapper").unwrap();
    live.release_root("fn_ref").unwrap();
    assert!(matches!(
        live.undefine("app", "correct"),
        PublishOutcome::Published { .. }
    ));
    live.gc_revisions();
    let retained = live.inspect_root("pinned").unwrap();
    assert_eq!(
        closure(live.inspect_gc_id(retained.gc_id.unwrap()).unwrap().details),
        (original, ClosureCodeStatus::PinnedRemoved, None, vec![])
    );
    assert_eq!(
        live.eval(None, "(pinned 1)", None).unwrap().value,
        Value::Int(103)
    );
    eprintln!(
        "l11_pinned_and_following_closures_across_edit_and_removal: {:?}",
        started.elapsed()
    );
}

#[test]
fn l11_nested_recursive_chunks_report_sorted_unique_globals() {
    use gneiss::live::ValueDetails;
    let started = std::time::Instant::now();
    let mut live = LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app) (define (z x) (+ x 1)) (define (a x) (- x 1))
         (define (count-down step n) (if (int= n 0) 0 (count-down step (- n step))))"
            .into(),
    )]))
    .unwrap();
    let nested = "(fn [x] (fn [y] (let []
        (define (go n) (if (int= n 0) (z (a (z x))) (go (- n 1))))
        (go y))))";
    for (source, expected) in [
        (nested, &["app.a", "app.z"][..]),
        ("(count-down 1)", &["app.count-down"]),
    ] {
        live.eval(None, source, Some("r")).unwrap();
        let ValueDetails::Closure { calls_globals, .. } = live.inspect_root("r").unwrap().details
        else {
            panic!("expected closure for {source}");
        };
        assert_eq!(
            calls_globals
                .iter()
                .map(|id| id.0.as_str())
                .collect::<Vec<_>>(),
            expected
        );
    }
    eprintln!(
        "l11_nested_recursive_chunks_report_sorted_unique_globals: {:?}",
        started.elapsed()
    );
}

mod l9 {
    //! L9 exercises the information layer through verified source programs.
    use gneiss::{
        core::ir::{CoreType, DefId, DepRef, PrimType, TypeScheme},
        live::{InfoError, LiveSession, PublishOutcome, ReferenceTarget, SymbolKind},
        span::Span,
    };
    use std::{collections::BTreeMap, time::Instant};

    struct Timing(&'static str, Instant);
    impl Timing {
        fn start(name: &'static str) -> Self {
            Self(name, Instant::now())
        }
    }
    impl Drop for Timing {
        fn drop(&mut self) {
            eprintln!("{}: {:?}", self.0, self.1.elapsed());
        }
    }

    fn project(a: &str, b: &str) -> LiveSession {
        LiveSession::from_sources(BTreeMap::from([
            ("a.gneiss".into(), a.into()),
            ("b.gneiss".into(), b.into()),
        ]))
        .unwrap()
    }
    fn span(live: &LiveSession, module: &str, text: &str) -> Span {
        let module = &live.active_gen.modules[module];
        let start = module.source.find(text).unwrap();
        Span::new(module.file_id, start, start + text.len())
    }

    #[test]
    fn l9_symbols_imports_docs_and_current_generation() {
        let _timer = Timing::start("l9_symbols_imports_docs_and_current_generation");
        let a = "(module a)\n(export helper Packet State Off On)\n; Increment λ\n; Kept verbatim\n  (define (helper x) (+ x 1))\n; Packet documentation\n(define-record Packet [value : Int])\n; State documentation\n(define-type State Off (On Int))\n(define-type (Duo a b) (Both a b))\n";
        let b = "(module b)\n(import a)\n(define (use x) (a.helper x))\n";
        let mut live = project(a, b);
        let helper = live.describe_symbol("a", "helper").unwrap();
        assert_eq!(helper.kind, SymbolKind::Def);
        assert_eq!(helper.canonical_name, "a.helper");
        assert_eq!(helper.doc.as_deref(), Some("Increment λ\nKept verbatim"));
        assert_eq!(helper.formatted_type.as_deref(), Some("Int -> Int"));
        assert_eq!(
            helper.scheme,
            Some(TypeScheme::mono(CoreType::fun(
                CoreType::Prim(PrimType::Int),
                CoreType::Prim(PrimType::Int)
            )))
        );
        assert_eq!(helper.dependents, vec![DefId("b.use".into())]);
        let location = helper.location.as_ref().unwrap();
        assert_eq!((location.line, location.col), (5, 3));
        assert_eq!(location.path.as_deref(), Some("a.gneiss"));
        assert_eq!(
            location.span,
            span(&live, "a", "(define (helper x) (+ x 1))")
        );
        assert_eq!(location.file_id, location.span.file_id);
        assert_eq!(
            helper.revision_id,
            Some(live.active_gen.revisions[&DefId("a.helper".into())])
        );
        let imported = live.describe_symbol("b", "a.helper").unwrap();
        assert_eq!(imported.canonical_name, helper.canonical_name);
        assert_eq!(imported.doc, helper.doc);
        assert_eq!(imported.location.unwrap().span, location.span);
        let user = live.describe_symbol("b", "use").unwrap();
        assert!(user.deps.iter().any(|dep| matches!(dep, DepRef::Def { id, expected_scheme } if id.0 == "a.helper" && Some(expected_scheme) == helper.scheme.as_ref())));

        let record = live.describe_symbol("a", "Packet").unwrap();
        assert_eq!(record.kind, SymbolKind::Record);
        assert_eq!(record.doc.as_deref(), Some("Packet documentation"));
        let record_type = record.type_decl.unwrap();
        assert_eq!(record_type.record_fields, ["value"]);
        assert_eq!(record_type.ctors.len(), 1);
        assert_eq!(record_type.ctors[0].formatted_fields, ["Int"]);
        let duo = live.describe_symbol("a", "Duo").unwrap().type_decl.unwrap();
        assert_eq!(duo.ctors[0].formatted_fields, ["a", "b"]);
        let inventory = live.list_module("a").unwrap();
        for kind in [SymbolKind::Record, SymbolKind::Ctor] {
            assert!(inventory
                .symbols
                .iter()
                .any(|s| s.canonical_name == "a.Packet" && s.kind == kind));
        }
        let state = live.describe_symbol("b", "a.State").unwrap();
        assert_eq!(state.kind, SymbolKind::Type);
        assert_eq!(state.doc.as_deref(), Some("State documentation"));
        let state_type = state.type_decl.unwrap();
        assert_eq!(state_type.ctors.len(), 2);
        assert_eq!(
            live.describe_symbol("b", "a.On").unwrap().kind,
            SymbolKind::Ctor
        );
        for name in ["Option", "Result", "Pair"] {
            assert!(
                live.describe_symbol("b", name).unwrap().type_decl.is_some(),
                "{name}"
            );
        }
        for name in ["None", "Some", "Ok", "Err"] {
            assert_eq!(
                live.describe_symbol("b", name).unwrap().kind,
                SymbolKind::Ctor
            );
        }
        assert_eq!(
            live.describe_symbol("b", "Some")
                .unwrap()
                .formatted_type
                .as_deref(),
            Some("a -> Option a")
        );
        let primitive = live.describe_symbol("b", "str-byte-len").unwrap();
        assert_eq!(primitive.kind, SymbolKind::Prim);
        assert_eq!(primitive.formatted_type.as_deref(), Some("String -> Int"));
        assert!(primitive.scheme.is_some());
        assert_eq!(
            live.describe_symbol("b", "vec-len")
                .unwrap()
                .formatted_type
                .as_deref(),
            Some("[a] -> Int")
        );
        assert_eq!(primitive.location, None);
        assert_eq!(primitive.revision_id, None);

        assert!(matches!(
            live.define_form("b", "; No more helper dependency\n(define (use x) (+ x 2))"),
            PublishOutcome::Published { .. }
        ));
        assert!(live
            .describe_symbol("a", "helper")
            .unwrap()
            .dependents
            .is_empty());
        let updated = live.describe_symbol("b", "use").unwrap();
        assert_eq!(updated.doc.as_deref(), Some("No more helper dependency"));
        assert_ne!(updated.revision_id, user.revision_id);
        assert!(!updated
            .deps
            .iter()
            .any(|dep| matches!(dep, DepRef::Def { id, .. } if id.0 == "a.helper")));
        assert!(
            matches!(live.describe_symbol("missing", "x"), Err(InfoError::UnknownModule(name)) if name == "missing")
        );
        assert!(
            matches!(live.describe_symbol("a", "missing"), Err(InfoError::UnknownSymbol { module, name }) if module == "a" && name == "missing")
        );
    }

    #[test]
    fn l9_type_at_lexical_bindings_and_polymorphic_instantiation() {
        let _timer = Timing::start("l9_type_at_lexical_bindings_and_polymorphic_instantiation");
        let source = "(module a)\n; whitespace is not an expression\n(define (id x) x)\n(define (compute n) (let [identity (fn [item] item) count (identity n)] (match (Some count) [(Some found) (+ found 1)] [None 0])))\n(define (lambda n) ((fn [argument] (+ argument 3)) n))\n(define (poly n) (let [same (fn [x] x) flag (same true)] (if flag (same n) 0)))\n(define (recursive n) (define (loop k) (if (int= k 0) k (loop (- k 1)))) (loop n))\n";
        let live = LiveSession::from_sources(BTreeMap::from([("a.gneiss".into(), source.into())]))
            .unwrap();
        for (needle, skip, expected, exact) in [
            ("(+ found 1)", 0, "Int", "(+ found 1)"),
            ("found 1", 0, "Int", "found"),
            ("(identity n)", 1, "Int -> Int", "identity"),
            ("(identity n)", 10, "Int", "n"),
            ("argument 3", 0, "Int", "argument"),
            ("(same true)", 1, "Bool -> Bool", "same"),
            ("(same n)", 1, "Int -> Int", "same"),
            ("(loop (- k 1))", 1, "Int -> Int", "loop"),
        ] {
            let offset = source.find(needle).unwrap() + skip;
            let info = live.type_at("a", offset).unwrap();
            assert_eq!(info.formatted_type, expected, "offset at {needle}");
            assert_eq!(
                &source[info.span.start as usize..info.span.end as usize],
                exact,
                "offset at {needle}"
            );
        }
        for (needle, skip, expected) in [("[argument]", 1, "Int"), ("count (identity", 0, "Int")] {
            let info = live
                .type_at("a", source.find(needle).unwrap() + skip)
                .unwrap();
            assert_eq!(info.formatted_type, expected, "binder {needle}");
        }
        let offset = source.find("whitespace").unwrap();
        assert!(
            matches!(live.type_at("a", offset), Err(InfoError::NoExpressionAtOffset { module, offset: actual }) if module == "a" && actual == offset)
        );
        assert!(
            matches!(live.type_at("a", source.len()), Err(InfoError::NoExpressionAtOffset { module, offset }) if module == "a" && offset == source.len())
        );
        assert!(
            matches!(live.type_at("a", source.len() + 1), Err(InfoError::OffsetOutOfRange { module, offset, len }) if module == "a" && offset == source.len() + 1 && len == source.len())
        );
    }

    #[test]
    fn l9_references_use_exact_spans_across_modules() {
        let _timer = Timing::start("l9_references_use_exact_spans_across_modules");
        let a = "(module a)\n(export helper Flag Mark)\n(define-type Flag (Mark Int))\n(define (helper x) (+ x 1))\n(define (local x) (helper (helper x)))\n(define (make x) (Mark x))\n(define (unwrap value) (match value [(Mark payload) payload]))\n";
        let b = "(module b)\n(import a)\n(define (use x) (a.helper x))\n(define (make x) (a.Mark x))\n(define (unwrap value) (match value [(a.Mark payload) payload]))\n";
        let live = project(a, b);
        let refs = live.find_references(ReferenceTarget::Def(DefId("a.helper".into())));
        let local_start = a.find("(helper (helper x))").unwrap();
        let expected = vec![
            (
                DefId("a.local".into()),
                Span::new(
                    live.active_gen.modules["a"].file_id,
                    local_start + 1,
                    local_start + 7,
                ),
            ),
            (
                DefId("a.local".into()),
                Span::new(
                    live.active_gen.modules["a"].file_id,
                    local_start + 9,
                    local_start + 15,
                ),
            ),
            (DefId("b.use".into()), span(&live, "b", "a.helper")),
        ];
        assert_eq!(
            refs.iter()
                .map(|r| (r.referencing_def.clone(), r.location.span))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(refs[0].location.path.as_deref(), Some("a.gneiss"));
        assert_eq!(refs[2].location.path.as_deref(), Some("b.gneiss"));
        let ty = live
            .describe_symbol("a", "Flag")
            .unwrap()
            .type_decl
            .unwrap()
            .id;
        let refs = live.find_references(ReferenceTarget::Type(ty));
        for (module, canonical, token, suffix) in [
            ("a", "a.make", "Mark", " x"),
            ("b", "b.make", "a.Mark", " x"),
            ("a", "a.unwrap", "Mark", " payload"),
            ("b", "b.unwrap", "a.Mark", " payload"),
        ] {
            let source = &live.active_gen.modules[module].source;
            let start = source.find(&format!("{token}{suffix}")).unwrap();
            let expected = Span::new(
                live.active_gen.modules[module].file_id,
                start,
                start + token.len(),
            );
            assert!(
                refs.iter()
                    .any(|r| r.referencing_def.0 == canonical && r.location.span == expected),
                "missing constructor reference for {canonical}: {refs:?}"
            );
        }
        assert!(refs
            .windows(2)
            .all(|pair| (&pair[0].referencing_def, pair[0].location.span)
                < (&pair[1].referencing_def, pair[1].location.span)));
    }

    #[test]
    fn l9_module_inventory_and_sorted_completions() {
        let _timer = Timing::start("l9_module_inventory_and_sorted_completions");
        let live = project("(module a)\n(export helper Flag Mark)\n(define-type Flag (Mark Int))\n(define (helper x) (+ x 1))\n", "(module b)\n(import a)\n(define (use x) (a.helper x))\n");
        let modules = live.list_modules();
        assert_eq!(
            modules.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        let module = modules.iter().find(|m| m.name == "a").unwrap();
        assert_eq!(module.def_count, 1);
        assert_eq!(module.type_count, 1);
        assert_eq!(module.exports, ["helper", "Flag", "Mark"]);
        let detail = live.list_module("a").unwrap();
        for (canonical, kind) in [
            ("a.helper", SymbolKind::Def),
            ("a.Flag", SymbolKind::Type),
            ("a.Mark", SymbolKind::Ctor),
        ] {
            assert!(detail
                .symbols
                .iter()
                .any(|s| s.canonical_name == canonical && s.kind == kind));
        }
        let qualified = live.completions("b", "a.").unwrap();
        assert_eq!(
            qualified
                .iter()
                .map(|c| c.label.as_str())
                .collect::<Vec<_>>(),
            ["a.Flag", "a.Mark", "a.helper"]
        );
        let locals = live.completions("b", "us").unwrap();
        assert_eq!(locals.len(), 1);
        assert_eq!(locals[0].label, "use");
        assert_eq!(locals[0].kind, SymbolKind::Def);
        assert_eq!(locals[0].detail.as_deref(), Some("Int -> Int"));
        let primitives = live.completions("b", "str-").unwrap();
        assert!(!primitives.is_empty());
        assert!(primitives
            .iter()
            .all(|c| c.kind == SymbolKind::Prim && c.label.starts_with("str-")));
        assert!(primitives
            .windows(2)
            .all(|pair| pair[0].label < pair[1].label));
        assert_eq!(live.completions("b", "Som").unwrap()[0].label, "Some");
        assert!(
            matches!(live.list_module("missing"), Err(InfoError::UnknownModule(name)) if name == "missing")
        );
        assert!(
            matches!(live.completions("missing", ""), Err(InfoError::UnknownModule(name)) if name == "missing")
        );
    }

    #[test]
    fn l9_source_locations_follow_current_text_with_unicode_columns() {
        let _timer = Timing::start("l9_source_locations_follow_current_text_with_unicode_columns");
        let source = "(module a)\n(define banner \"λ\") (define (stable x) (+ x 1))\n(define (caller x) (stable x))\n";
        let mut live =
            LiveSession::from_sources(BTreeMap::from([("a.gneiss".into(), source.into())]))
                .unwrap();
        let before = live.describe_symbol("a", "stable").unwrap();
        let location = before.location.as_ref().unwrap();
        assert_eq!(location.line, 2);
        assert_eq!(location.col, "(define banner \"λ\") ".chars().count() + 1);
        assert!(matches!(
            live.define_form(
                "a",
                "; A longer banner shifts following source spans.\n(define banner \"λλλλ\")"
            ),
            PublishOutcome::Published { .. }
        ));
        let after = live.describe_symbol("a", "stable").unwrap();
        assert_eq!(
            after.revision_id, before.revision_id,
            "unchanged code retains revision identity"
        );
        let location = after.location.unwrap();
        assert_eq!(
            location.span,
            span(&live, "a", "(define (stable x) (+ x 1))")
        );
        assert_ne!(location.span, before.location.unwrap().span);
        let source = &live.active_gen.modules["a"].source;
        let offset = source.find("(+ x 1)").unwrap();
        let info = live.type_at("a", offset).unwrap();
        assert_eq!(info.formatted_type, "Int");
        assert_eq!(info.span, span(&live, "a", "(+ x 1)"));
        let refs = live.find_references(ReferenceTarget::Def(DefId("a.stable".into())));
        let start = source.rfind("stable").unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(
            refs[0].location.span,
            Span::new(
                live.active_gen.modules["a"].file_id,
                start,
                start + "stable".len()
            )
        );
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
    fn reclaimed_closure_handle_stays_unknown_after_slot_reuse() {
        let mut live =
            LiveSession::from_sources(BTreeMap::from([("app".into(), "(module app)".into())]))
                .unwrap();
        live.eval(None, "(fn [x] (+ x 1))", Some("r")).unwrap();
        let old_id = live.inspect_root("r").unwrap().gc_id.unwrap();
        live.eval(None, "(fn [x] (+ x 2))", Some("r")).unwrap();
        let rebound_id = live.inspect_root("r").unwrap().gc_id.unwrap();
        assert_ne!(rebound_id.slot(), old_id.slot());
        assert!(live.gc_revisions().heap_freed > 0);

        let closure = "(fn [x] (* x k))";
        assert!(matches!(
            live.define_form(
                "app",
                &format!("(decl scale : Int -> Int) (define scale (let [k 3] {closure}))")
            ),
            PublishOutcome::Published { .. }
        ));
        live.eval(None, "scale", Some("scale_root")).unwrap();
        let new_id = live.inspect_root("scale_root").unwrap().gc_id.unwrap();
        assert_eq!(new_id.slot(), old_id.slot());
        assert_ne!(new_id, old_id);
        assert_eq!(
            live.inspect_gc_id(old_id).unwrap_err(),
            InspectError::UnknownGcId(old_id)
        );
        let inspected = live.inspect_gc_id(new_id).unwrap();
        assert_eq!(inspected.gc_id, Some(new_id));
        assert!(matches!(
            inspected.details,
            ValueDetails::Closure { source_excerpt, .. } if source_excerpt.as_deref() == Some(closure)
        ));
        assert_eq!(live.inspect_root("r").unwrap().gc_id, Some(rebound_id));
    }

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
        use gneiss::{
            core::ir::DefId,
            live::{Condition, RepairAction, RepairOutcome},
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
        let candidate = match live.define_form("app", "(define (helper x) (int->str x))") {
            PublishOutcome::NeedsRepair {
                candidate,
                conditions,
                ..
            } => {
                assert!(conditions.iter().any(|c| matches!(c, Condition::LiveClosureObstacle { revision, .. } if *revision == output.revision)));
                candidate
            }
            other => panic!("expected incompatible closure: {other:?}"),
        };
        live.release_root("r").unwrap();
        assert!(
            matches!(live.repair(RepairAction::Shelve { candidate, expected_gen: live.active_gen.id }).unwrap(), RepairOutcome::Shelved(id) if id == candidate)
        );
        live.gc_revisions();
        assert!(live.revisions.contains_key(&output.revision));
        assert!(live
            .why_live(output.revision)
            .contains(&RetentionReason::Candidate { candidate }));
        live.repair(RepairAction::Rebase { candidate }).unwrap();
        live.repair(RepairAction::Discard {
            candidate,
            expected_gen: live.active_gen.id,
        })
        .unwrap();
        live.gc_revisions();
        assert!(!live.revisions.contains_key(&output.revision));
        eprintln!(
            "pinned_generation_constants_and_candidate_revisions_are_retained: {:?}",
            started.elapsed()
        );
    }
}

#[test]
fn case_pattern_binder_type_is_distinct_from_match_result() {
    let started = std::time::Instant::now();
    let source = "(module a)\n(define (f n) (match (Some n) [(Some captured) (int= captured 0)] [None false]))\n";
    let live =
        LiveSession::from_sources(BTreeMap::from([("a.gneiss".into(), source.into())])).unwrap();
    let start = source.find("captured").unwrap();
    let info = live.type_at("a", start).unwrap();
    assert_eq!(info.formatted_type, "Int");
    assert_eq!(
        info.span,
        gneiss::span::Span::new(
            live.active_gen.modules["a"].file_id,
            start,
            start + "captured".len()
        )
    );
    eprintln!(
        "case_pattern_binder_type_is_distinct_from_match_result: {:?}",
        started.elapsed()
    );
}

#[test]
fn source_edits_and_docs_do_not_consume_multiline_string_content() {
    let source = "(module app)\n(define sibling \"first\n; not-doc\")\n(define x 1)\n";
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("app".into(), source.into())])).unwrap();
    assert_eq!(live.describe_symbol("app", "x").unwrap().doc, None);
    assert!(matches!(
        live.undefine("app", "x"),
        PublishOutcome::Published { .. }
    ));
    assert_eq!(
        live.active_gen.modules["app"].source,
        source.replace("(define x 1)", "")
    );
    assert_eq!(
        live.eval(Some("app"), "(str= sibling \"first\\n; not-doc\")", None)
            .unwrap()
            .value,
        Value::Bool(true)
    );
    assert!(matches!(
        live.define_form("app", "; x docs\n(define x 2)"),
        PublishOutcome::Published { .. }
    ));
    assert_eq!(
        live.describe_symbol("app", "x").unwrap().doc.as_deref(),
        Some("x docs")
    );
    assert_eq!(
        live.completions("app", "x").unwrap()[0].doc.as_deref(),
        Some("x docs")
    );
    assert!(matches!(
        live.define_form("app", "; fresh docs\n(define x 3)"),
        PublishOutcome::Published { .. }
    ));
    assert_eq!(
        live.describe_symbol("app", "x").unwrap().doc.as_deref(),
        Some("fresh docs")
    );
    assert!(live.active_gen.modules["app"]
        .source
        .contains("(define sibling \"first\n; not-doc\")"));
}
