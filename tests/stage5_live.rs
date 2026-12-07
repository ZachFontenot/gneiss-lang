use gneiss::{
    core::ir::{CoreType, DefId, PrimType},
    diag::Diagnostic,
    live::{Condition, GenId, LiveSession, PublishOutcome},
    span::Span,
    vm::{
        bytecode::CodeId,
        heap::{Object, Value},
    },
};
use std::{collections::BTreeMap, rc::Rc};

fn session(body: &str) -> LiveSession {
    LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        format!("(module app)\n{body}\n"),
    )]))
    .unwrap()
}
fn published(outcome: PublishOutcome, generation: u64) {
    match outcome {
        PublishOutcome::Published { new_gen, .. } => assert_eq!(new_gen, GenId(generation)),
        other => panic!("expected publication: {other:?}"),
    }
}
fn rejected(outcome: PublishOutcome) -> Diagnostic {
    match outcome {
        PublishOutcome::Rejected { diagnostic } => diagnostic,
        PublishOutcome::NeedsRepair { conditions, .. } => conditions
            .into_iter()
            .find_map(|c| match c {
                Condition::CompileError { diagnostic } => Some(diagnostic),
                _ => None,
            })
            .expect("expected compile condition"),
        other => panic!("expected rejection: {other:?}"),
    }
}
fn value(session: &mut LiveSession, expression: &str) -> Value {
    session.eval(Some("app"), expression, None).unwrap().value
}
fn assert_span(diagnostic: &Diagnostic, file: u32, source: &str, offending: &str) {
    let start = source.find(offending).unwrap();
    assert_eq!(
        diagnostic.span,
        Span::new(file, start, start + offending.len())
    );
}

#[test]
fn l1_global_callback_tracks_compatible_publication() {
    let mut live = session("(define (inc x) (+ x 1))");
    live.eval(None, "inc", Some("cb")).unwrap();
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
    published(live.define_form("app", "(define (inc x) (+ x 10))"), 2);
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(11));
    assert_eq!(live.roots["cb"].created_gen, GenId(1));
}

#[test]
fn l2_partial_application_pins_code_and_wrapper_dispatches_live() {
    let mut live = session("(define (add x y) (+ x y))");
    live.eval(None, "(add 5)", Some("add5")).unwrap();
    live.eval(None, "(fn [y] (add 5 y))", Some("wrapper"))
        .unwrap();
    published(
        live.define_form("app", "(define (add x y) (+ x (* y 2)))"),
        2,
    );
    assert_eq!(value(&mut live, "(add5 3)"), Value::Int(8));
    assert_eq!(value(&mut live, "(add 5 3)"), Value::Int(11));
    assert_eq!(value(&mut live, "(wrapper 3)"), Value::Int(11));
}

#[test]
fn l3a_capture_metadata_and_cross_definition_dispatch() {
    let mut live = session("(define (helper x) (+ x 1))");
    let output = live
        .eval(None, "(let [k 10] (fn [y] (helper (+ k y))))", Some("c"))
        .unwrap();
    let Value::Heap(id) = output.value else {
        panic!("expected closure")
    };
    let Object::Closure { code, env, .. } = live.vm.heap.get(id) else {
        panic!("expected closure")
    };
    let meta = &live.vm.code_store.get(CodeId(*code as u32)).meta;
    assert_eq!(meta.captures.len(), env.len());
    assert_eq!(env, &[Value::Int(10)]);
    assert_eq!(meta.captures[0].ty, CoreType::Prim(PrimType::Int));
    assert_eq!(meta.revision, output.revision);
    assert_eq!(meta.def_id, None);
    published(live.define_form("app", "(define (helper x) (* x 2))"), 2);
    assert_eq!(value(&mut live, "(c 1)"), Value::Int(22));
}

#[test]
fn l8_splice_preserves_declarations_siblings_and_revision_code_identity() {
    let mut live = session("; Increment documentation\n(decl inc : Int -> Int)\n(define (inc x) (+ x 1))\n(define (sibling x) (* x 2))");
    let sibling = DefId("app.sibling".into());
    let revision = live.active_gen.revisions[&sibling];
    let code = live.revisions[&revision].entry_code;
    published(live.define_form("app", "(define (inc x) (+ x 100))"), 2);
    assert_eq!(live.active_gen.revisions[&sibling], revision);
    assert_eq!(live.revisions[&revision].entry_code, code);
    assert_eq!(value(&mut live, "(sibling 3)"), Value::Int(6));
    let before = live.active_gen.clone();
    let code_count = live.vm.code_store.live();
    let bad = "(define (inc x) true)";
    let candidate = before.modules["app"]
        .source
        .replace("(define (inc x) (+ x 100))", bad);
    let diagnostic = rejected(live.define_form("app", bad));
    assert!(diagnostic.message.contains("type mismatch"), "{diagnostic}");
    assert_span(&diagnostic, before.modules["app"].file_id, &candidate, bad);
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), code_count);
    assert_eq!(value(&mut live, "(inc 1)"), Value::Int(101));
}

#[test]
fn l8_multiple_decl_define_pairs_publish_signature_and_caller_atomically() {
    let mut live = session(
        "(decl f : Int -> Int)\n(define (f x) (+ x 1))\n(decl g : Int -> Int)\n(define (g x) (+ (f x) 1))",
    );
    assert_eq!(value(&mut live, "(g 1)"), Value::Int(3));
    let before = live.active_gen.clone();
    published(
        live.define_form(
            "app",
            "(decl f : Bool -> Bool)\n(define (f x) (not x))\n(decl g : Bool -> Int)\n(define (g x) (if (f x) 42 0))",
        ),
        2,
    );
    assert_eq!(before.id, GenId(1));
    assert_eq!(live.active_gen.id, GenId(2));
    assert_eq!(value(&mut live, "(g false)"), Value::Int(42));
    assert_eq!(value(&mut live, "(g true)"), Value::Int(0));
    assert!(live.candidates().is_empty());
}

#[test]
fn l8_append_types_records_and_remove_unused_definition() {
    let mut live = session("(define (inc x) (+ x 1))");
    published(live.define_form("app", "(define (twice x) (* x 2))"), 2);
    published(
        live.define_form("app", "; Flag docs\n(define-type Flag Off On)"),
        3,
    );
    published(
        live.define_form("app", "(define-record Point [x : Int])"),
        4,
    );
    let flag = live.active_gen.modules["app"].types["Flag"].0;
    assert_eq!(
        live.active_gen.type_metadata[&flag].doc.as_deref(),
        Some("Flag docs")
    );
    let point = live.active_gen.modules["app"].types["Point"].0;
    assert_eq!(
        live.active_gen.type_metadata[&point].record_fields,
        vec!["x"]
    );
    assert_eq!(
        value(&mut live, "(point-x (Point (twice 3)))"),
        Value::Int(6)
    );
    published(live.undefine("app", "inc"), 5);
    assert!(!live
        .active_gen
        .revisions
        .contains_key(&DefId("app.inc".into())));
    published(live.define_form("app", "(define (caller x) (twice x))"), 6);
    let before = live.active_gen.clone();
    let PublishOutcome::NeedsRepair { conditions, .. } = live.undefine("app", "twice") else {
        panic!("expected repair")
    };
    assert!(conditions.iter().any(|condition| matches!(condition,
        Condition::IncompatibleCaller { def_id, changed_target, actual_scheme: None, .. }
        if def_id.0 == "app.caller" && changed_target.0 == "app.twice")));
    assert!(Rc::ptr_eq(&before, &live.active_gen));
}

#[test]
fn l8_load_module_replaces_buffer_and_constants() {
    let mut live = session("(define answer 10)\n(define (read x) (+ answer x))");
    published(
        live.load_module(
            None,
            "(module app)\n(define answer 40)\n(define (read x) (+ answer x))",
        ),
        2,
    );
    assert_eq!(value(&mut live, "(read 2)"), Value::Int(42));
    assert_eq!(live.active_gen.constants.len(), 1);
}

#[test]
fn l8_cross_module_signature_refactor_is_atomic() {
    let mut live = LiveSession::from_sources(BTreeMap::from([
        (
            "a".into(),
            "(module a) (export convert) (define (convert x) (+ x 1))".into(),
        ),
        (
            "b".into(),
            "(module b) (import a) (define (use x) (a.convert x))".into(),
        ),
    ]))
    .unwrap();
    let generation = live.active_gen.clone();
    published(
        live.apply_edits(BTreeMap::from([
            (
                "a".into(),
                "(module a) (export convert) (define (convert x) (not x))".into(),
            ),
            (
                "b".into(),
                "(module b) (import a) (define (use x) (if (a.convert x) 42 0))".into(),
            ),
        ])),
        2,
    );
    assert_eq!(generation.id, GenId(1));
    assert_eq!(
        live.eval(Some("b"), "(use false)", None).unwrap().value,
        Value::Int(42)
    );
}

#[test]
fn ln2_effectful_initializers_never_execute_or_change_state() {
    for (form, op) in [
        ("(define side (io-println \"hi\"))", "io-println"),
        ("(define boom (: (panic \"no\") Int))", "panic"),
    ] {
        let mut live = session("(define (inc x) (+ x 1))");
        live.eval(None, "inc", Some("cb")).unwrap();
        let before = live.active_gen.clone();
        let root = live.roots["cb"].value;
        let codes = live.vm.code_store.live();
        let candidate = format!("{}{form}\n", before.modules["app"].source);
        let diagnostic = rejected(live.define_form("app", form));
        assert!(diagnostic.message.contains("live purity"), "{diagnostic}");
        assert!(diagnostic.message.contains(if op == "panic" {
            "app.boom"
        } else {
            "app.side"
        }));
        assert_span(&diagnostic, before.modules["app"].file_id, &candidate, op);
        assert!(live.vm.stdout.is_empty());
        assert!(live.vm.stderr.is_empty());
        assert!(Rc::ptr_eq(&before, &live.active_gen));
        assert_eq!(live.vm.code_store.live(), codes);
        assert_eq!(live.roots["cb"].value, root);
        assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
    }
}

#[test]
fn failed_parse_and_type_edits_preserve_roots_and_generation() {
    let mut live = session("(define (inc x) (+ x 1))");
    live.eval(None, "inc", Some("cb")).unwrap();
    let before = live.active_gen.clone();
    let root = live.roots["cb"].value;
    let parse = rejected(live.define_form("app", ")"));
    assert!(parse.message.contains("mismatched closing delimiter"));
    assert_eq!(parse.span, Span::new(before.modules["app"].file_id, 0, 1));
    let form = "(define (inc x) missing)";
    let candidate = before.modules["app"]
        .source
        .replace("(define (inc x) (+ x 1))", form);
    let diagnostic = rejected(live.define_form("app", form));
    assert!(diagnostic.message.contains("unknown value `missing`"));
    assert_span(
        &diagnostic,
        before.modules["app"].file_id,
        &candidate,
        "missing",
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.roots["cb"].value, root);
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
}

#[test]
fn ln1_retained_evaluation_snapshot_dispatches_one_generation() {
    let mut live = session("(define (inc x) (+ x 1))\n(define (twice x) (inc (inc x)))");
    let old_generation = live.active_gen.clone();
    let mut old_evaluation = live.vm.clone();
    let target = DefId("app.twice".into());
    let callable = Value::Global(old_generation.table.definitions[&target]);
    published(live.define_form("app", "(define (inc x) (+ x 10))"), 2);
    assert_eq!(
        old_evaluation.call(callable, Value::Int(0)).unwrap(),
        Value::Int(2)
    );
    assert_eq!(value(&mut live, "(twice 0)"), Value::Int(20));
    assert_eq!(old_generation.id, GenId(1));
    assert_eq!(
        old_generation.table.definitions[&target],
        live.active_gen.table.definitions[&target]
    );
}

#[test]
fn untrusted_frontend_is_verified_before_publication() {
    use gneiss::{
        core::ir::{CoreProgram, TypeScheme},
        live::{CompiledProject, EvalRequest, Frontend, PartialAnalysis, SeedFrontend},
    };
    use std::cell::Cell;
    struct Untrusted(Rc<Cell<bool>>);
    impl Frontend for Untrusted {
        fn compile_project(
            &self,
            sources: &BTreeMap<String, String>,
        ) -> gneiss::diag::Result<CompiledProject> {
            let mut program = SeedFrontend.compile_project(sources)?;
            if self.0.get() {
                let def = program
                    .core
                    .defs
                    .iter_mut()
                    .find(|d| d.id.0 == "app.answer")
                    .unwrap();
                def.scheme = TypeScheme {
                    vars: vec![],
                    body: CoreType::Prim(PrimType::Bool),
                };
            }
            Ok(program)
        }
        fn compile_eval(&self, req: &EvalRequest<'_>) -> gneiss::diag::Result<CoreProgram> {
            SeedFrontend.compile_eval(req)
        }
        fn recover_project(
            &self,
            sources: &BTreeMap<String, String>,
            fallback: &BTreeMap<gneiss::core::ir::DefId, TypeScheme>,
        ) -> PartialAnalysis {
            SeedFrontend.recover_project(sources, fallback)
        }
    }
    let corrupt = Rc::new(Cell::new(false));
    let mut live = LiveSession::with_frontend(
        BTreeMap::from([("app".into(), "(module app)\n(define answer 42)".into())]),
        Box::new(Untrusted(corrupt.clone())),
    )
    .unwrap();
    live.eval(None, "answer", Some("saved")).unwrap();
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    corrupt.set(true);
    let source = "(module app)\n(define answer 43)";
    let diagnostic = rejected(live.load_module(None, source));
    assert!(
        diagnostic.message.contains("Core type mismatch"),
        "{diagnostic}"
    );
    assert_span(
        &diagnostic,
        before.modules["app"].file_id,
        source,
        "(define answer 43)",
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.roots["saved"].value, Value::Int(42));
    assert_eq!(live.vm.code_store.live(), codes);
}

#[test]
fn incompatible_live_callback_and_adt_edits_leave_roots_intact() {
    let mut live = session("(define (inc x) (+ x 1))\n(define-type Item (Item Int))");
    let callback = live.eval(None, "inc", Some("cb")).unwrap();
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let PublishOutcome::NeedsRepair { conditions, .. } =
        live.define_form("app", "(define (inc x) (not x))")
    else {
        panic!("expected repair")
    };
    assert!(conditions.iter().any(|condition| matches!(condition,
        Condition::LiveClosureObstacle { root, .. } if root == "cb")));
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(live.roots["cb"].value, callback.value);
    live.eval(None, "(Item 3)", Some("item")).unwrap();
    let codes = live.vm.code_store.live();
    let PublishOutcome::NeedsRepair { conditions, .. } =
        live.define_form("app", "(define-type Item (Item Bool))")
    else {
        panic!("expected repair")
    };
    assert!(conditions.iter().any(|condition| matches!(condition,
        Condition::LiveValueObstacle { root, .. } if root == "item")));
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(value(&mut live, "(cb 1)"), Value::Int(2));
}

#[test]
fn retained_closure_dependency_blocks_signature_changes() {
    let mut live = session("(define (helper x) (+ x 1))");
    let expression = "(let [k 10] (fn [y] (helper (+ k y))))";
    let closure = live.eval(None, expression, Some("c")).unwrap();
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let PublishOutcome::NeedsRepair { conditions, .. } =
        live.define_form("app", "(define (helper x) (not x))")
    else {
        panic!("expected repair")
    };
    assert!(conditions.iter().any(|condition| matches!(condition,
        Condition::LiveClosureObstacle { root, .. } if root == "c")));
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert_eq!(live.roots["c"].value, closure.value);
    assert_eq!(value(&mut live, "(c 1)"), Value::Int(12));
}

#[test]
fn eval_captures_output_and_preserves_explicit_gc_roots() {
    let mut live = session("(define (identity x) x)");
    let first = live.eval(None, "(io-println \"hello\")", None).unwrap();
    assert_eq!(first.value, Value::Unit);
    assert_eq!(first.stdout, "hello\n");
    assert_eq!(first.stderr, "");
    assert_eq!(first.gen, GenId(1));
    live.eval(None, "(let [k 41] (fn [x] (+ k x)))", Some("kept"))
        .unwrap();
    let roots = live.roots.values().map(|r| r.value).collect::<Vec<_>>();
    live.vm.collect(&roots);
    let next = live.eval(None, "(kept 1)", None).unwrap();
    assert_eq!(next.value, Value::Int(42));
    assert!(next.stdout.is_empty());
    assert!(next.stderr.is_empty());
}

#[test]
fn eval_trap_rolls_back_code_snapshots_and_root_rebinding() {
    let mut live = session("(define (inc x) (+ x 1))");
    live.eval(None, "inc", Some("saved")).unwrap();
    let before = live.active_gen.clone();
    let root = live.roots["saved"].value;
    let code_count = live.vm.code_store.live();
    let snapshots = live.snapshots.len();
    let revisions = live.revisions.len();
    let expression = "(let [_ (io-println \"before trap\")] (/ 1 0))";
    let diagnostic = live.eval(None, expression, Some("saved")).unwrap_err();
    assert!(
        diagnostic.message.contains("division by zero"),
        "{diagnostic}"
    );
    assert_span(
        &diagnostic,
        before.modules.len() as u32,
        expression,
        "(/ 1 0)",
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.roots["saved"].value, root);
    assert_eq!(live.vm.code_store.live(), code_count);
    assert_eq!(live.snapshots.len(), snapshots);
    assert_eq!(live.revisions.len(), revisions);
    assert!(live.vm.stdout.is_empty());
    assert_eq!(value(&mut live, "(saved 1)"), Value::Int(2));
}

#[test]
fn ln2_transitive_effectful_initializer_is_rejected_before_execution() {
    let mut live = session("(define (emit x) (io-println x))\n(define (forward x) (emit x))");
    let before = live.active_gen.clone();
    let codes = live.vm.code_store.live();
    let form = "(define side (forward \"hi\"))";
    let candidate = format!("{}{form}\n", before.modules["app"].source);
    let diagnostic = rejected(live.define_form("app", form));
    assert!(
        diagnostic.message.contains("live purity: app.side"),
        "{diagnostic}"
    );
    assert!(
        diagnostic
            .message
            .contains("effectful dependency app.forward"),
        "{diagnostic}"
    );
    let start = candidate.rfind("forward").unwrap();
    assert_eq!(
        diagnostic.span,
        Span::new(
            before.modules["app"].file_id,
            start,
            start + "forward".len()
        )
    );
    assert!(Rc::ptr_eq(&before, &live.active_gen));
    assert_eq!(live.vm.code_store.live(), codes);
    assert!(live.vm.stdout.is_empty());
}

#[test]
fn polymorphic_roots_instantiate_independently_and_capture_values() {
    let mut live = session("(define (inc x) (+ x 1))");
    live.eval(None, "(fn [x] x)", Some("identity")).unwrap();
    assert_eq!(value(&mut live, "(identity 42)"), Value::Int(42));
    assert_eq!(value(&mut live, "(identity true)"), Value::Bool(true));
    live.eval(None, "(fn [x] (identity (inc x)))", Some("wrapped"))
        .unwrap();
    published(live.define_form("app", "(define (inc x) (+ x 10))"), 2);
    assert_eq!(value(&mut live, "(wrapped 2)"), Value::Int(12));
}

struct ImportDir(std::path::PathBuf);
impl ImportDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-live-import-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for ImportDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn load_module_discovers_transitive_imports_and_preserves_live_sources() {
    let dir = ImportDir::new();
    std::fs::create_dir(dir.0.join("pkg")).unwrap();
    std::fs::write(
        dir.0.join("pkg/base.gneiss"),
        "(module pkg.base) (export n) (define n 40)",
    )
    .unwrap();
    std::fs::write(
        dir.0.join("pkg/helper.gneiss"),
        "(module pkg.helper) (import pkg.base [n]) (export answer) (define answer (+ n 2))",
    )
    .unwrap();
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("user".into(), "(module user)".into())]))
            .unwrap()
            .with_search_roots(vec![dir.0.clone()]);
    published(
        live.load_module(
            None,
            "(module app) (import pkg.helper [answer]) (define result answer)",
        ),
        2,
    );
    assert_eq!(value(&mut live, "result"), Value::Int(42));
    assert_eq!(live.active_gen.modules.len(), 4);
    published(live.define_form("pkg.base", "(define n 50)"), 3);
    // Disk still has 40: importing from a new buffer must retain the live edit.
    published(
        live.load_module(
            None,
            "(module other) (import pkg.base [n]) (define result n)",
        ),
        4,
    );
    assert_eq!(
        live.eval(Some("other"), "result", None).unwrap().value,
        Value::Int(50)
    );
    assert!(live.active_gen.modules["pkg.base"]
        .source
        .contains("(define n 50)"));
}

#[test]
fn load_module_searches_path_parent_before_roots() {
    let local = ImportDir::new();
    let root = ImportDir::new();
    for (dir, n) in [(&local, 42), (&root, 99)] {
        std::fs::write(
            dir.0.join("helper.gneiss"),
            format!("(module helper) (export n) (define n {n})"),
        )
        .unwrap();
    }
    let mut live = session("").with_search_roots(vec![root.0.clone()]);
    published(
        live.load_module(
            local.0.join("app.gneiss").to_str(),
            "(module app) (import helper [n]) (define answer n)",
        ),
        2,
    );
    assert_eq!(value(&mut live, "answer"), Value::Int(42));
}

#[test]
fn load_module_missing_and_cyclic_imports_keep_precise_diagnostics() {
    let dir = ImportDir::new();
    let mut live = session("").with_search_roots(vec![dir.0.clone()]);
    let source = "(module app) (import missing [n])";
    let diagnostic = rejected(live.load_module(None, source));
    assert!(
        diagnostic.message.contains("module not found: missing"),
        "{diagnostic}"
    );
    assert_span(&diagnostic, 0, source, "(import missing [n])");
    let helper = "(module helper) (import app [n]) (export answer) (define answer 1)";
    std::fs::write(dir.0.join("helper.gneiss"), helper).unwrap();
    let source = "(module app) (import helper [answer]) (export n) (define n 1)";
    let diagnostic = rejected(live.load_module(None, source));
    assert!(
        diagnostic.message.contains("module import cycle"),
        "{diagnostic}"
    );
    // File IDs follow source paths; cycle traversal begins at module app.
    assert_eq!(
        diagnostic.span,
        gneiss::syntax::parser::parse(1, source).unwrap().span
    );
    assert_eq!(live.active_gen.id, GenId(1));
    assert_eq!(live.active_gen.modules.len(), 1);
}

#[test]
fn removed_globals_reuse_slots_with_cached_and_collected_revisions() {
    for collect in [false, true] {
        let source = "(module app) (define (f x) (+ x 1)) (define (g x) (f x))";
        let mut live =
            LiveSession::from_sources(BTreeMap::from([("app".into(), source.into())])).unwrap();
        let slots = live.active_gen.table.definitions.clone();
        let revisions = live.active_gen.revisions.clone();
        assert_eq!(value(&mut live, "(g 2)"), Value::Int(3));
        published(
            live.load_project(BTreeMap::from([("app".into(), "(module app)".into())])),
            2,
        );
        assert!(live.active_gen.table.definitions.is_empty());
        if collect {
            live.gc_revisions();
            assert!(revisions
                .values()
                .all(|revision| !live.revisions.contains_key(revision)));
        }
        published(
            live.load_project(BTreeMap::from([("app".into(), source.into())])),
            3,
        );
        assert_eq!(live.active_gen.table.definitions, slots);
        assert_eq!(live.active_gen.revisions, revisions);
        assert_eq!(value(&mut live, "(g 2)"), Value::Int(3));
    }
}

#[test]
fn default_eval_module_is_entry_and_survives_unrelated_loads() {
    let mut live = LiveSession::from_sources(BTreeMap::from([
        ("dep".into(), "(module aaa) (export n) (define n 1)".into()),
        (
            "entry".into(),
            "(module app) (import aaa) (define answer (+ aaa.n 41))".into(),
        ),
    ]))
    .unwrap();
    assert_eq!(
        live.eval(None, "answer", None).unwrap().value,
        Value::Int(42)
    );
    published(live.load_module(None, "(module aab) (define answer 0)"), 2);
    assert_eq!(
        live.eval(None, "answer", None).unwrap().value,
        Value::Int(42)
    );
    live.set_entry_module("aab").unwrap();
    assert_eq!(
        live.eval(None, "answer", None).unwrap().value,
        Value::Int(0)
    );
}

#[test]
fn ln2_deferred_callbacks_publish_without_running_effects() {
    let source = r#"(module app)
(define-record Handler [run : String -> Unit])
(define-type Bomb (Bomb (Unit -> Int)))
(define (emit msg) (io-println msg))
(define (explode _) (: (panic "deferred boom") Int))
(define handler (Handler (fn [msg] (emit msg))))
(define bomb (Bomb (fn [x] (explode x))))
(define (make-handler prefix) (Handler (fn [msg] (emit (str-concat prefix msg)))))
(define prefixed (make-handler "later: "))
(define local (let [callback (fn [msg] (emit msg))] (Handler callback)))
(define recursive
  (let [] (define (callback msg) (emit msg)) (Handler callback)))
"#;
    let mut live =
        LiveSession::from_sources(BTreeMap::from([("app".into(), source.into())])).unwrap();
    assert!(live.vm.stdout.is_empty());
    assert!(live.vm.stderr.is_empty());
    for (expression, expected) in [
        (r#"(handler-run handler "hello")"#, "hello\n"),
        (r#"(handler-run prefixed "hello")"#, "later: hello\n"),
        (r#"(handler-run local "local")"#, "local\n"),
        (r#"(handler-run recursive "recursive")"#, "recursive\n"),
    ] {
        let output = live.eval(Some("app"), expression, None).unwrap();
        assert_eq!(output.value, Value::Unit);
        assert_eq!(output.stdout, expected);
        assert!(output.stderr.is_empty());
    }
    let diagnostic = live
        .eval(Some("app"), "(match bomb [(Bomb f) (f ())])", None)
        .unwrap_err();
    assert!(diagnostic.message.contains("deferred boom"), "{diagnostic}");
    assert_span(
        &diagnostic,
        live.active_gen.modules["app"].file_id,
        source,
        r#"(panic "deferred boom")"#,
    );
}

#[test]
fn ln2_immediate_lambda_and_primitive_alias_remain_rejected() {
    for (form, offending) in [
        ("(define bad io-println)", "io-println"),
        (
            r#"(define bad ((fn [x] (io-println x)) "hi"))"#,
            "io-println",
        ),
        (r#"(define bad ((fn [x] (: (panic x) Int)) "no"))"#, "panic"),
    ] {
        let mut live = session("");
        let before = live.active_gen.clone();
        let candidate = format!("{}{form}\n", before.modules["app"].source);
        let diagnostic = rejected(live.define_form("app", form));
        assert!(
            diagnostic.message.contains("live purity: app.bad"),
            "{diagnostic}"
        );
        assert_span(
            &diagnostic,
            before.modules["app"].file_id,
            &candidate,
            offending,
        );
        assert!(Rc::ptr_eq(&before, &live.active_gen));
    }
}

#[test]
fn ln2_indirect_initializer_io_traps_without_output_or_publication() {
    let dir = ImportDir::new();
    let path = dir.0.join("untouched.txt");
    std::fs::write(&path, "original").unwrap();
    let path = path.to_str().unwrap();
    for effect in [
        r#"(io-print "hi")"#.to_owned(),
        r#"(io-println "hi")"#.to_owned(),
        r#"(io-eprintln "hi")"#.to_owned(),
        "(io-read-line ())".to_owned(),
        format!("(io-read-file {path:?})"),
        format!("(io-read-bytes {path:?})"),
        format!("(io-write-file {path:?} \"changed\")"),
        format!("(io-write-bytes {path:?} (bytes-from-str \"changed\"))"),
        format!("(io-is-file? {path:?})"),
    ] {
        for initializer in [
            format!("(let [f (fn [_] {effect})] (f ()))"),
            format!("(let [] (define (f _) {effect}) (f ()))"),
        ] {
            let mut live = session("(define n 42)");
            live.eval(Some("app"), "n", Some("saved")).unwrap();
            let before = live.active_gen.clone();
            let codes = live.vm.code_store.live();
            let revisions = live.revisions.len();
            let snapshots = live.snapshots.len();
            let form = format!("(define sneaky {initializer})");
            let candidate = format!("{}{form}\n", before.modules["app"].source);
            let diagnostic = rejected(live.define_form("app", &form));
            assert_eq!(
                diagnostic.message,
                "live purity: host I/O is forbidden in top-level initializers"
            );
            assert_span(
                &diagnostic,
                before.modules["app"].file_id,
                &candidate,
                &effect,
            );
            assert!(Rc::ptr_eq(&before, &live.active_gen));
            assert_eq!(live.vm.code_store.live(), codes);
            assert_eq!(live.revisions.len(), revisions);
            assert_eq!(live.snapshots.len(), snapshots);
            assert_eq!(live.roots["saved"].value, Value::Int(42));
            assert!(live.vm.stdout.is_empty());
            assert!(live.vm.stderr.is_empty());
            assert_eq!(std::fs::read_to_string(path).unwrap(), "original");
            assert_eq!(value(&mut live, "n"), Value::Int(42));
            let output = live
                .eval(Some("app"), r#"(io-println "still live")"#, None)
                .unwrap();
            assert_eq!(output.stdout, "still live\n");
        }
    }
    // A successful publication also restores file I/O for later eval.
    let mut live = session("(define n 42)");
    live.eval(
        Some("app"),
        &format!("(io-write-file {path:?} \"explicit eval\")"),
        None,
    )
    .unwrap();
    assert_eq!(std::fs::read_to_string(path).unwrap(), "explicit eval");
}

#[test]
fn ln2_self_hosted_parse_callbacks_and_combinators_load_live() {
    use gneiss::{live::SelfHostedFrontend, project::Sysroot};
    let start = std::time::Instant::now();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let frontend = SelfHostedFrontend::new(
        &Sysroot {
            stdlib: root.join("stdlib"),
            tools: Some(root.join("tools")),
            compiler: Some(root.join("compiler")),
        },
        true,
    )
    .unwrap();
    let mut live = LiveSession::from_sources_with_frontend(
        BTreeMap::from([("app".into(), "(module app)".into())]),
        Rc::new(frontend),
    )
    .unwrap()
    .with_search_roots(vec![root.join("stdlib")]);
    let source = r#"(module app)
(import gneiss.parse as p)
(define lparen (p.char #\())
(define cmd (p.between (p.char #\[) (p.char #\]) p.uint))
(define sum (p.let-parse [x p.int _ (p.char #\,) y p.int] (+ x y)))
(define peek (p.keep-right p.peek-char p.any-char))
(define (parsed-int parser input)
  (match (p.parse-string parser input) [(Ok x) x] [(Err _) -999]))
"#;
    published(live.load_module(None, source), 2);
    assert!(live.vm.stdout.is_empty());
    assert!(live.vm.stderr.is_empty());
    assert_eq!(
        value(&mut live, r#"(parsed-int cmd "[42]")"#),
        Value::Int(42)
    );
    assert_eq!(
        value(&mut live, r#"(parsed-int sum "-2,5")"#),
        Value::Int(3)
    );
    assert_eq!(
        value(
            &mut live,
            r#"(match (p.parse-string lparen "(") [(Ok c) (char= c #\()] [(Err _) false])"#
        ),
        Value::Bool(true)
    );
    assert_eq!(
        value(
            &mut live,
            r#"(match (p.parse-string peek "λ") [(Ok c) (char= c #\λ)] [(Err _) false])"#
        ),
        Value::Bool(true)
    );
    eprintln!(
        "self-hosted live parse load and eval: {:?}",
        start.elapsed()
    );
}
