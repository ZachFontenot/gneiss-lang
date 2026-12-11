//! Phase 1b Wave 2A: Boundary-1 declaration derivers `(derive D T)` and
//! `:derive [...]` drive real Gneiss source through the self-hosted frontend,
//! unchanged `core::verify`, and the bytecode VM.
use gneiss::{
    core::{
        ir::{CoreProgram, DefId, DepRef},
        verify,
    },
    live::{CompiledProject, Condition, Frontend, LiveSession, PublishOutcome, SelfHostedFrontend},
    project::Sysroot,
    span::Span,
    vm::{compile, vm::Vm},
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::{mpsc, OnceLock},
    time::Instant,
};

// Keep the non-Send compiler VM on one thread, including for live edits.
type Request = Box<dyn FnOnce(Rc<SelfHostedFrontend>) + Send>;
fn sysroot() -> Sysroot {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Sysroot {
        stdlib: root.join("stdlib"),
        tools: Some(root.join("tools")),
        compiler: Some(root.join("compiler")),
    }
}
fn service() -> &'static mpsc::Sender<Request> {
    static SERVICE: OnceLock<mpsc::Sender<Request>> = OnceLock::new();
    SERVICE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("phase1b-derive".into())
            .spawn(move || {
                let start = Instant::now();
                let frontend = Rc::new(SelfHostedFrontend::new(&sysroot(), false).unwrap());
                eprintln!("phase1b derive shared frontend init: {:?}", start.elapsed());
                for request in rx {
                    let start = Instant::now();
                    request(Rc::clone(&frontend));
                    eprintln!("phase1b derive request: {:?}", start.elapsed());
                }
            })
            .unwrap();
        tx
    })
}
fn with_frontend<T: Send + 'static>(
    run: impl FnOnce(Rc<SelfHostedFrontend>) -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    service()
        .send(Box::new(move |frontend| {
            tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || run(frontend),
            )))
            .unwrap();
        }))
        .unwrap();
    rx.recv()
        .unwrap()
        .unwrap_or_else(|error| std::panic::resume_unwind(error))
}
fn project(sources: BTreeMap<String, String>) -> Result<CompiledProject, gneiss::diag::Diagnostic> {
    with_frontend(move |frontend| frontend.compile_entry(&sources, ""))
}
fn sources(source: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::from([("a.gneiss".into(), source.into())]);
    for (name, text) in [
        ("ord", include_str!("../stdlib/gneiss/ord.gneiss")),
        ("vec", include_str!("../stdlib/gneiss/vec.gneiss")),
        ("str", include_str!("../stdlib/gneiss/str.gneiss")),
        ("list", include_str!("../stdlib/gneiss/list.gneiss")),
        ("span", include_str!("../tools/gneiss/span.gneiss")),
    ] {
        map.insert(format!("{name}.gneiss"), text.into());
    }
    map
}
fn checked(source: &str) -> CoreProgram {
    let result = project(sources(source)).unwrap_or_else(|e| panic!("{e}\n{source}"));
    verify::verify(&result.core).unwrap();
    result.core
}
fn stdout(core: &CoreProgram, entry: &str) -> String {
    let mut vm = Vm::new(compile::compile(core).unwrap());
    vm.run(&DefId(entry.into()), &[]).unwrap();
    vm.stdout.clone()
}
fn reject(source: &str, reason: &str, offending: &str) -> gneiss::diag::Diagnostic {
    let error = project(sources(source)).expect_err("invalid derive program was accepted");
    assert!(
        error.message.contains(reason),
        "expected {reason:?}, got {:?}\n{source}",
        error.message
    );
    let start = source.rfind(offending).expect("offending source exists");
    assert_eq!(
        error.span,
        Span::new(0, start, start + offending.len()),
        "{:?}\n{source}",
        error.message
    );
    error
}

// ---------------------------------------------------------------------------
// EL-P1: monomorphic records and multi-constructor ADTs.
// ---------------------------------------------------------------------------
#[test]
fn el_p1_monomorphic_record_and_adt_derive_execute() {
    let core = checked(
        r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])
(define-type Color :derive [Eq Ord Show] Red Green Blue)
(define-record Text :derive [Eq Ord Show] [s : String] [chars : [Char]])
(define (main args)
  (io-println (if (CoordEq.eq? (Coord 1 2) (Coord 1 2)) "eq-true" "eq-false"))
  (io-println (if (CoordEq.eq? (Coord 1 2) (Coord 1 3)) "bad" "eq-false"))
  (io-println (match (CoordOrd.compare (Coord 1 2) (Coord 2 0)) [ord.Lt "lt"] [ord.Eq "eq"] [ord.Gt "gt"]))
  (io-println (CoordShow.show (Coord 1 2)))
  (io-println (if (ColorEq.eq? Red Blue) "bad" "color-ne"))
  (io-println (match (ColorOrd.compare Red Green) [ord.Lt "lt"] [ord.Eq "eq"] [ord.Gt "gt"]))
  (io-println (match (ColorOrd.compare Blue Red) [ord.Lt "lt"] [ord.Eq "eq"] [ord.Gt "gt"]))
  (io-println (ColorShow.show Green))
  (io-println (TextShow.show (Text "a\"b\nc" [#\newline #\a])))
  (io-println (if (TextEq.eq? (Text "" []) (Text "" [#\a])) "bad" "ne"))
  (io-println (if (ord.is-lt? (TextOrd.compare (Text "" [#\a]) (Text "" [#\a #\b]))) "lt" "bad"))
  0)"#,
    );
    assert_eq!(
        stdout(&core, "test.main"),
        "eq-true\neq-false\nlt\n(Coord 1 2)\ncolor-ne\nlt\ngt\nGreen\n(Text \"a\\\"b\\nc\" [#\\newline #\\a])\nne\nlt\n"
    );
    for (member, globals, types) in [
        ("CoordEq.eq?", vec![], vec!["test.Coord"]),
        (
            "CoordOrd.compare",
            vec!["gneiss.ord.compare-int"],
            vec!["test.Coord", "gneiss.ord.Ordering"],
        ),
        (
            "CoordShow.show",
            vec!["gneiss.str.concat", "gneiss.str.join"],
            vec!["test.Coord"],
        ),
    ] {
        let def = core
            .defs
            .iter()
            .find(|d| d.id.0 == format!("test.{member}"))
            .unwrap();
        let mut expected: Vec<_> = globals
            .into_iter()
            .map(|name| {
                let d = core.defs.iter().find(|d| d.id.0 == name).unwrap();
                DepRef::Def {
                    id: d.id.clone(),
                    expected_scheme: d.scheme.clone(),
                }
            })
            .chain(types.into_iter().map(|name| DepRef::Type {
                id: core.types.iter().find(|d| d.name == name).unwrap().id,
            }))
            .collect();
        expected.sort();
        let mut actual = def.deps.clone();
        actual.sort();
        assert_eq!(actual, expected, "{member}");
    }
}

// ---------------------------------------------------------------------------
// EL-P2: parameterized recursive ADT derivation and functor instantiation.
// ---------------------------------------------------------------------------
#[test]
fn el_p2_parameterized_recursive_tree_derives_and_instantiates() {
    let core = checked(
        r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-type (Tree a) :derive [Eq Ord Show] Leaf (Branch a (Tree a) (Tree a)))
(define-type (Rose a) :derive [Eq Ord Show] (Node a [(Rose a)]))
(define-struct RoseShowInt (RoseShow IntShow))
(define-struct RoseEqInt (RoseEq IntEq))
(define-struct RoseOrdInt (RoseOrd IntOrd))
(define-struct IntTreeOrd (TreeOrd IntOrd))
(define-struct IntTreeEq (TreeEq IntEq))
(define-struct IntTreeShow (TreeShow IntShow))
(define (main args)
  (io-println (if (IntTreeEq.eq? (Branch 1 Leaf Leaf) (Branch 1 Leaf Leaf)) "tree-eq" "bad"))
  (io-println (if (IntTreeEq.eq? (Branch 1 Leaf Leaf) (Branch 2 Leaf Leaf)) "bad" "tree-ne"))
  (io-println (match (IntTreeOrd.compare (Branch 1 Leaf Leaf) (Branch 1 Leaf (Branch 2 Leaf Leaf)))
    [ord.Lt "tree-lt"] [ord.Eq "eq"] [ord.Gt "gt"]))
  (io-println (IntTreeShow.show (Branch 1 Leaf (Branch 2 Leaf Leaf))))
  (io-println (RoseShowInt.show (Node 1 [(Node 2 [])])))
  (io-println (if (and (RoseEqInt.eq? (Node 1 [(Node 2 [])]) (Node 1 [(Node 2 [])]))
    (ord.is-lt? (RoseOrdInt.compare (Node 1 [(Node 2 [])]) (Node 1 [(Node 3 [])])))) "rose" "bad"))
  0)"#,
    );
    assert_eq!(
        stdout(&core, "test.main"),
        "tree-eq\ntree-ne\ntree-lt\n(Branch 1 Leaf (Branch 2 Leaf Leaf))\n(Node 1 [(Node 2 [])])\nrose\n"
    );
}

// ---------------------------------------------------------------------------
// EL-P3: deriving on an imported nominal type.
// ---------------------------------------------------------------------------
#[test]
fn el_p3_imported_record_derives() {
    let modules = sources(
        r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(import gneiss.span as span)
(define-struct SpanShow (derive Show span.Span))
(define-struct SpanEq (derive Eq span.Span))
(define-struct SpanOrd (derive Ord span.Span))
(define-struct OrderingEq (derive Eq ord.Ordering))
(define-struct OrderingOrd (derive Ord ord.Ordering))
(define-struct OrderingShow (derive Show ord.Ordering))
(define (main args)
  (io-println (if (OrderingEq.eq? ord.Lt ord.Gt) "bad" (OrderingShow.show (OrderingOrd.compare ord.Gt ord.Eq))))
  (io-println (SpanShow.show (span.Span 1 5 9)))
  (io-println (if (SpanEq.eq? (span.Span 1 2 3) (span.Span 1 2 3)) "eq-true" "bad"))
  (io-println (match (SpanOrd.compare (span.Span 1 2 3) (span.Span 1 3 0))
    [ord.Lt "lt"] [ord.Eq "eq"] [ord.Gt "gt"]))
  0)"#,
    );
    let result = project(modules).unwrap_or_else(|e| panic!("{e}"));
    verify::verify(&result.core).unwrap();
    assert_eq!(
        stdout(&result.core, "test.main"),
        "Gt\n(Span 1 5 9)\neq-true\nlt\n"
    );
}

#[test]
fn el_p4_nested_applications_share_one_instance() {
    let mut input = sources(
        r#"(module test)
(import gneiss.ord as ord)
(define-type (Tree a) :derive [Ord] Leaf (Branch a))
(define-struct Direct (TreeOrd (PairOrd IntOrd StrOrd)))
(define-struct Args (PairOrd IntOrd StrOrd))
(define-struct Alias (TreeOrd Args))
(define (main args)
  (let [a (Branch (Pair 1 "a")) b (Branch (Pair 1 "b"))]
    (io-println (if (and (ord.is-lt? (Direct.compare a b)) (ord.is-gt? (Alias.compare b a))) "ok" "bad")))
  0)"#,
    );
    input.insert(
        "z/client.gneiss".into(),
        "(module client)\n(import test as t)\n(define-struct Again (t.TreeOrd (PairOrd IntOrd StrOrd)))".into(),
    );
    let core = project(input).unwrap().core;
    verify::verify(&core).unwrap();
    assert_eq!(stdout(&core, "test.main"), "ok\n");
    let instances: Vec<_> = core
        .defs
        .iter()
        .filter(|d| d.id.0.starts_with("@static-module/") && d.id.0.ends_with(".compare"))
        .collect();
    // One each for Int, String, Pair and Tree across both requesters.
    assert_eq!(instances.len(), 4, "{instances:?}");
}

#[test]
fn el_p11_live_type_splice_rederives_atomically() {
    with_frontend(live_type_splice);
}

fn live_type_splice(frontend: Rc<SelfHostedFrontend>) {
    let old = "(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])";
    let new = old.replace("y : Int", "y : String");
    let source =
        format!("(module test)\n(import gneiss.ord as ord)\n(import gneiss.str as str)\n{old}\n");
    let mut live = LiveSession::from_sources_with_frontend(sources(&source), frontend).unwrap();
    let generation = live.active_gen.id;
    live.eval(Some("test"), "(Coord 1 2)", Some("saved"))
        .unwrap();
    match live.define_form("test", &new) {
        PublishOutcome::NeedsRepair { conditions, .. } => assert!(
            conditions
                .iter()
                .any(|c| matches!(c,Condition::LiveValueObstacle{root,..} if root=="saved")),
            "{conditions:?}"
        ),
        other => panic!("{other:?}"),
    }
    assert_eq!(live.active_gen.id, generation);
    assert_eq!(live.active_gen.modules["test"].source, source);
    live.release_root("saved").unwrap();
    let outcome = live.define_form("test", &new);
    assert!(
        matches!(outcome, PublishOutcome::Published { .. }),
        "{outcome:?}"
    );
    assert_eq!(live.active_gen.id.0, generation.0 + 1);
    assert_eq!(
        live.active_gen.modules["test"].source,
        source.replace(old, &new)
    );
    let expression = r#"(let [a (Coord 1 "a") b (Coord 1 "b")]
      (io-println (if (and (not (CoordEq.eq? a b)) (ord.is-lt? (CoordOrd.compare a b)))
        (CoordShow.show a) "bad")))"#;
    let out = live.eval(Some("test"), expression, None).unwrap();
    assert_eq!(out.stdout, "(Coord 1 \"a\")\n");
}

#[test]
fn lexical_instances_shadow_ambient_and_include_handwritten_members() {
    let core = checked(
        r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-type Widget (Widget Int))
(define-struct WidgetShow (type T = Widget) (decl show : T -> String) (define (show x) ""))
(define-struct IntOrd (type T = Int) (decl compare : T -> T -> ord.Ordering)
  (define (compare a b) (ord.compare-int b a)))
(define-record Item :derive [Show] [widgets : [Widget]])
(define-record Key :derive [Ord] [value : Int])
(define-type (Cell a) :derive [Ord] (Cell a))
(define-struct Reverse (CellOrd IntOrd))
(define (main args)
  (io-println (ItemShow.show (Item [(Widget 1) (Widget 2)])))
  (io-println (if (and (ord.is-gt? (KeyOrd.compare (Key 1) (Key 2)))
    (ord.is-gt? (Reverse.compare (Cell 1) (Cell 2)))) "reverse" "bad"))
  0)"#,
    );
    assert_eq!(stdout(&core, "test.main"), "(Item [ ])\nreverse\n");
}

#[test]
fn direct_ambient_members_need_no_imports_or_static_declarations() {
    let core = checked(
        r#"(module test)
(define (main args)
  (io-println (if (IntEq.eq? 2 2) (CharShow.show #\newline) "bad"))
  (io-println (StrShow.show "hi"))
  0)"#,
    );
    assert_eq!(stdout(&core, "test.main"), "#\\newline\n\"hi\"\n");
}

#[test]
fn imported_instances_and_inferred_functor_arguments() {
    let mut input = sources(
        r#"(module test)
(import models as m)
(define-record Wrapped :derive [Eq Show] [item : m.Widget] [value : m.Box (Pair Int String)])
(define (main args)
  (let [x (Wrapped m.W (m.Box (Pair 2 "hi")))]
    (io-println (if (WrappedEq.eq? x x) (WrappedShow.show x) "bad")))
  0)"#,
    );
    input.insert(
        // Append after stdlib paths so the shared frontend can reuse their file IDs.
        "z/models.gneiss".into(),
        r#"(module models)
(define-type Widget W)
(define-struct Custom (type T = Widget)
  (decl show : T -> String) (define (show x) "widget")
  (decl eq? : T -> T -> Bool) (define (eq? a b) true))
(define-type (Box a) :derive [Eq] (Box a))
(define-functor (BoxShow [A : Show])
  (type T = Box A.T)
  (decl show : T -> String)
  (define (show x) (match x [(Box v) (A.show v)])))"#
            .into(),
    );
    let project = project(input).unwrap();
    verify::verify(&project.core).unwrap();
    assert_eq!(
        stdout(&project.core, "test.main"),
        "(Wrapped widget (Pair 2 \"hi\"))\n"
    );
}

// ---------------------------------------------------------------------------
// Negatives: exact diagnostic substrings and byte spans.
// ---------------------------------------------------------------------------
#[test]
fn el_n1_opaque_sealed_type_rejected() {
    for target in ["Opaque.T", "Alias.T"] {
        let source = format!(
            "(module test)
(define-sig Abstract (type T))
(define-struct Opaque :seal Abstract (type T = Int))
(define-struct Alias (type T = Opaque.T))
(define-struct Bad (derive Show {target}))"
        );
        reject(&source, "cannot derive for opaque type", target);
    }
}

#[test]
fn el_n2_unknown_deriver_reports_exact_span() {
    reject(
        "(module test)\n(define-record Coord :derive [Eq Ord Show Foo] [x : Int])",
        "unknown deriver",
        "Foo",
    );
    reject(
        "(module test)\n(define-struct Bad (derive Nope Int))",
        "unknown deriver",
        "Nope",
    );
}

#[test]
fn el_n3_deriver_arity_mismatch_reports_exact_spans() {
    reject(
        "(module test)\n(define-type (Tree a) (Tree a))\n(define-struct Bad (derive Ord Tree))",
        "deriver arity mismatch",
        "Tree",
    );
    reject(
        "(module test)\n(define-record Coord [x : Int])\n(define-functor Bad (derive Ord Coord))",
        "deriver arity mismatch",
        "Coord",
    );
}

#[test]
fn el_n4_duplicate_derived_name_reports_exact_span() {
    reject(
        "(module test)\n(define-struct CoordOrd)\n(define-record Coord :derive [Ord] [x : Int])",
        "duplicate derived name",
        "Ord",
    );
    reject(
        "(module test)\n(define-record Coord :derive [Ord Ord] [x : Int])",
        "duplicate derived name",
        "Ord",
    );
}

#[test]
fn el_n6_ambiguous_field_instances() {
    let source = "(module test)
(define-type Widget Mk)
(define-struct One (type T = Widget) (decl eq? : T -> T -> Bool) (define (eq? a b) true))
(define-struct Two (type T = Widget) (decl eq? : T -> T -> Bool) (define (eq? a b) false))
(define-record Item :derive [Eq] [w : Widget])";
    let error = reject(
        source,
        "ambiguous structure matching Eq for Widget",
        "Widget",
    );
    assert_eq!(error.notes.len(), 2);
    for (note, name) in error.notes.iter().zip(["One", "Two"]) {
        let start = source.find(name).unwrap();
        assert_eq!(note.span, Span::new(0, start, start + name.len()));
    }
}

#[test]
fn el_n5_missing_field_instance_reports_exact_span() {
    reject(
        "(module test)\n(define-type Widget W)\n(define-struct Hidden :seal Eq (type T = Widget) (decl eq? : T -> T -> Bool) (define (eq? a b) true))\n(define-record Item :derive [Eq] [x : Widget])",
        "no in-scope structure matching Eq for Widget",
        "Widget",
    );
    reject(
        "(module test)\n(define-type Widget (Widget Int))\n(define-record Coord :derive [Eq] [w : Widget])",
        "no in-scope structure matching Eq for Widget",
        "Widget",
    );
}

#[test]
fn sealed_field_requires_public_capability() {
    for kind in ["Eq", "Ord", "Show"] {
        let source = format!("(module test)\n(define-sig Abstract (type T))\n(define-struct Sealed :seal Abstract (type T = Int))\n(define-record Wrap :derive [{kind}] [value : Sealed.T])");
        reject(
            &source,
            &format!("no in-scope structure matching {kind} for Sealed.T"),
            "Sealed.T",
        );
    }
}

#[test]
fn sealed_field_uses_public_instances() {
    let core = checked(
        r#"(module test)
(define-sig Abstract (type T) (decl make : Int -> T))
(define-struct Sealed :seal Abstract (type T = Int) (decl make : Int -> T) (define (make x) x))
(define-struct Public (type T = Sealed.T)
  (decl eq? : T -> T -> Bool) (define (eq? a b) false)
  (decl show : T -> String) (define (show a) "opaque"))
(define-record Wrap :derive [Eq Show] [value : Sealed.T])
(define (main args)
  (let [x (Wrap (Sealed.make 42))]
    (io-println (if (WrapEq.eq? x x) "bad" (WrapShow.show x))))
  0)"#,
    );
    assert_eq!(stdout(&core, "test.main"), "(Wrap opaque)\n");
}

#[test]
fn nested_chain_and_multiple_parameter_record() {
    let core = checked(
        r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-type (Chain a) :derive [Eq Ord Show] End (Step a (Option (Chain a))))
(define-struct CE (ChainEq IntEq))
(define-struct CO (ChainOrd IntOrd))
(define-struct CS (ChainShow IntShow))
(define-record (Boxed k v) :derive [Eq Ord Show] [key : k] [val : v] [tags : [String]])
(define-struct BO (BoxedOrd StrOrd IntOrd))
(define-struct BS (BoxedShow IntShow (OptionShow StrShow)))
(define (main args)
 (let [a (Step 1 (Some (Step 2 None))) b (Step 1 (Some (Step 3 None)))]
  (io-println (if (and (CE.eq? a a) (and (not (CE.eq? a b)) (ord.is-lt? (CO.compare a b)))) (CS.show a) "bad")))
 (io-println (if (ord.is-lt? (BO.compare (Boxed "k" 1 ["z"]) (Boxed "k" 2 []))) "lt" "bad"))
 (io-println (BS.show (Boxed 3 (Some "x") ["a"])))
 0)"#,
    );
    assert_eq!(
        stdout(&core, "test.main"),
        "(Step 1 (Some (Step 2 None)))\nlt\n(Boxed 3 (Some \"x\") [\"a\"])\n"
    );
}

#[test]
fn canonical_escape_and_nested_containers() {
    let core = checked(
        r#"(module test)
(import gneiss.str as str)
(define-record Text :derive [Show] [s : String] [cs : [Char]] [ss : [String]])
(define-struct Nested (PairShow (ResultShow StrShow IntShow) (OptionShow (VecShow IntShow))))
(define (main args)
 (io-println (TextShow.show (Text "a\"b\\c\n\t" [#\newline #\tab #\\ #\" #\space] ["" "" "x"])))
 (io-println (TextShow.show (Text "" [] [])))
 (io-println (Nested.show (Pair (Err "a\"b") (Some [1 2]))))
 0)"#,
    );
    assert_eq!(stdout(&core, "test.main"), "(Text \"a\\\"b\\\\c\\n\\t\" [#\\newline #\\tab #\\\\ #\\u{22} #\\space] [\"\" \"\" \"x\"])\n(Text \"\" [] [])\n(Pair (Err \"a\\\"b\") (Some [1 2]))\n");
}

#[test]
fn live_add_field_and_change_derive_set() {
    with_frontend(|frontend| {
        let old = "(define-record Coord :derive [Eq] [x : Int] [y : Int])";
        let expanded = "(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])";
        let added = "(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int] [z : String])";
        let source = format!(
            "(module test)\n(import gneiss.ord as ord)\n(import gneiss.str as str)\n{old}\n"
        );
        let mut live =
            LiveSession::from_sources_with_frontend(sources(&source), frontend.clone()).unwrap();
        let result = live.define_form("test", expanded);
        assert!(
            matches!(result, PublishOutcome::Published { .. }),
            "{result:?}"
        );
        assert_eq!(
            live.eval(
                Some("test"),
                "(io-println (CoordShow.show (Coord 1 2)))",
                None
            )
            .unwrap()
            .stdout,
            "(Coord 1 2)\n"
        );
        live.eval(Some("test"), "(Coord 1 2)", Some("saved"))
            .unwrap();
        let result = live.define_form("test", added);
        assert!(
            matches!(&result, PublishOutcome::NeedsRepair { conditions, .. } if conditions.iter().any(|c| matches!(c, Condition::LiveValueObstacle { root, .. } if root == "saved"))),
            "{result:?}"
        );
        live.release_root("saved").unwrap();
        let result = live.define_form("test", added);
        assert!(
            matches!(result, PublishOutcome::Published { .. }),
            "{result:?}"
        );
        assert_eq!(live.eval(Some("test"), r#"(let [a (Coord 1 2 "a") b (Coord 1 2 "b")] (io-println (if (and (not (CoordEq.eq? a b)) (ord.is-lt? (CoordOrd.compare a b))) (CoordShow.show a) "bad")))"#, None).unwrap().stdout, "(Coord 1 2 \"a\")\n");
        let shrunk = "(define-record Coord :derive [Eq] [x : Int] [y : Int] [z : String])";
        let result = live.define_form("test", shrunk);
        assert!(
            matches!(result, PublishOutcome::Published { .. }),
            "{result:?}"
        );
        assert!(!live.active_gen.modules["test"]
            .source
            .contains(":derive [Eq Ord Show]"));
        let check = frontend.compile_entry(&sources(&live.active_gen.modules["test"].source), "");
        let core = check.unwrap().core;
        assert!(!core
            .defs
            .iter()
            .any(|d| d.id.0 == "test.CoordShow.show" || d.id.0 == "test.CoordOrd.compare"));
    });
}

#[test]
fn imported_adt_tag_and_field_order() {
    let mut input = sources(
        r#"(module test)
(import model as m)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-struct E (derive Eq m.Event))
(define-struct O (derive Ord m.Event))
(define-struct S (derive Show m.Event))
(define (main args)
 (io-println (if (and (ord.is-lt? (O.compare m.Empty (m.Entry 0 "z"))) (ord.is-lt? (O.compare (m.Entry 1 "a") (m.Entry 1 "b")))) "ordered" "bad"))
 (io-println (if (E.eq? (m.Entry 1 "a") (m.Entry 1 "b")) "bad" (S.show (m.Entry 1 "b"))))
 0)"#,
    );
    input.insert(
        "z/model.gneiss".into(),
        "(module model)\n(define-type Event Empty (Entry Int String) Last)".into(),
    );
    let result = project(input).unwrap();
    verify::verify(&result.core).unwrap();
    assert_eq!(
        stdout(&result.core, "test.main"),
        "ordered\n(Entry 1 \"b\")\n"
    );
}

#[test]
fn downstream_derived_members_body_edit_uses_delta() {
    with_frontend(|frontend| {
        let source = r#"(module test)
(import gneiss.ord as ord)
(import gneiss.str as str)
(define-record Coord :derive [Ord Show] [x : Int])
(decl describe : Coord -> String)
(define (describe x) (CoordShow.show x))"#;
        let mut live = LiveSession::from_sources_with_frontend(sources(source), frontend).unwrap();
        let edit = r#"(define (describe x) (if (ord.is-lt? (CoordOrd.compare x (Coord 0))) "negative" (CoordShow.show x)))"#;
        let result = live.define_form("test", edit);
        assert!(
            matches!(result, PublishOutcome::Published { .. }),
            "{result:?}"
        );
        assert!(live.last_publish_used_delta());
        assert_eq!(
            live.eval(Some("test"), "(io-println (describe (Coord -1)))", None)
                .unwrap()
                .stdout,
            "negative\n"
        );
    });
}

#[test]
fn duplicate_show_reports_second_token() {
    reject(
        "(module test)\n(define-record Coord :derive [Show Eq Show] [x : Int])",
        "duplicate derived name",
        "Show",
    );
}

#[test]
fn mutually_recursive_adt_derivation_is_safe() {
    let source = r#"(module test)
(define-type A :derive [Eq] AEnd (ANext B))
(define-type B :derive [Eq] BEnd (BNext A))
(define (main args) (io-println (if (AEq.eq? (ANext (BNext AEnd)) (ANext (BNext AEnd))) "equal" "bad")) 0)"#;
    match project(sources(source)) {
        Ok(result) => {
            verify::verify(&result.core).unwrap();
            assert_eq!(stdout(&result.core, "test.main"), "equal\n");
        }
        Err(error) => {
            assert!(
                error.message.contains("cyclic module dependency"),
                "{error:?}"
            );
            let offending = ":derive [Eq]";
            let start = source.rfind(offending).unwrap();
            assert_eq!(error.span, Span::new(0, start, start + offending.len()));
        }
    }
}
