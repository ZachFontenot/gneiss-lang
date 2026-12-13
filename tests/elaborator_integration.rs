//! Boundary 2 through the self-hosted frontend, Core verifier and VM.
use gneiss::{
    core::{
        ir::{CoreProgram, DefId},
        verify,
    },
    live::{Frontend, LiveSession, PublishOutcome, SelfHostedFrontend},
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

type Request = Box<dyn FnOnce(Rc<SelfHostedFrontend>) + Send>;
fn with_frontend<T: Send + 'static>(
    run: impl FnOnce(Rc<SelfHostedFrontend>) -> T + Send + 'static,
) -> T {
    static SERVICE: OnceLock<mpsc::Sender<Request>> = OnceLock::new();
    let service = SERVICE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::spawn(move || {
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
            for request in rx {
                request(frontend.clone());
            }
        });
        tx
    });
    let (tx, rx) = mpsc::channel();
    service
        .send(Box::new(move |frontend| {
            let start = Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(frontend)));
            eprintln!("frontend request: {:?}", start.elapsed());
            tx.send(result).unwrap();
        }))
        .unwrap();
    rx.recv()
        .unwrap()
        .unwrap_or_else(|error| std::panic::resume_unwind(error))
}

fn sources(source: &str) -> BTreeMap<String, String> {
    let mut files = BTreeMap::from([("a.gneiss".into(), source.into())]);
    for name in ["ord", "list", "vec", "str", "char", "parse"] {
        if !source.contains("gneiss.parse") && matches!(name, "char" | "parse") {
            continue;
        }
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("stdlib/gneiss/{name}.gneiss"));
        files.insert(
            format!("{name}.gneiss"),
            std::fs::read_to_string(path).unwrap(),
        );
    }
    files
}

fn checked(source: &str, expected: &str) -> CoreProgram {
    run(sources(source), expected)
}

fn run(files: BTreeMap<String, String>, expected: &str) -> CoreProgram {
    let source = files["a.gneiss"].clone();
    let core = with_frontend(move |f| f.compile_entry(&files, ""))
        .unwrap_or_else(|e| panic!("{e}\n{source}"))
        .core;
    verify::verify(&core).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
    assert_eq!(vm.stdout, expected);
    core
}

fn reject(source: &str, reason: &str, offending: &str) -> gneiss::diag::Diagnostic {
    let files = if source.contains("(import ") {
        sources(source)
    } else {
        BTreeMap::from([("a.gneiss".to_owned(), source.to_owned())])
    };
    let error =
        with_frontend(move |f| f.compile_entry(&files, "")).expect_err("accepted invalid call");
    assert!(
        error.message.contains(reason),
        "expected {reason}, got {error}\n{source}"
    );
    let start = source.rfind(offending).unwrap();
    assert_eq!(
        error.span,
        Span::new(0, start, start + offending.len()),
        "{error}\n{source}"
    );
    error
}

#[test]
fn local_and_parameter_shadowing() {
    checked(r#"(module test)
(define (call show eq? compare sort)
  (io-println (show 1))
  (io-println (eq? 1 2))
  (io-println (compare 1 2))
  (io-println (sort 1)))
(define (main args)
  (call (fn [x] "param-show") (fn [a b] "param-eq")
        (fn [a b] "param-compare") (fn [x] "param-sort"))
  (let [show (fn [x] "let-show") eq? (fn [a b] "let-eq")
        compare (fn [a b] "let-compare") sort (fn [x] "let-sort")]
    (io-println (show 1)) (io-println (eq? 1 2))
    (io-println (compare 1 2)) (io-println (sort 1)))
  0)"#, "param-show\nparam-eq\nparam-compare\nparam-sort\nlet-show\nlet-eq\nlet-compare\nlet-sort\n");
}

#[test]
fn global_shadowing_and_explicit_with() {
    checked(r#"(module test)
(import gneiss.vec as vec)
(define (show x) "global-show")
(define (eq? x y) "global-eq")
(define (compare x y) "global-compare")
(define (sort x) "global-sort")
(define (main args)
 (io-println (show 1)) (io-println (eq? 1 2))
 (io-println (compare 1 2)) (io-println (sort 1))
 (io-println (show :with IntShow 42))
 (io-println (show :with IntShow (vec.get 0 (sort :with IntOrd [2 1]))))
 0)"#, "global-show\nglobal-eq\nglobal-compare\nglobal-sort\n42\n1\n");
}

#[test]
fn bare_and_arity_diagnostics() {
    for name in ["show", "eq?", "compare", "sort"] {
        let source = format!("(module test) (define bad {name})");
        reject(&source, &format!("{name} must be fully applied"), name);
    }
    for (call, reason) in [
        ("(show)", "zero-argument application"),
        ("(show 1 2)", "wrong number of arguments to show"),
        ("(eq? 1)", "wrong number of arguments to eq?"),
        ("(compare 1 2 3)", "wrong number of arguments to compare"),
        ("(sort)", "zero-argument application"),
        ("(sort [1] [2])", "wrong number of arguments to sort"),
    ] {
        reject(&format!("(module test) (define bad {call})"), reason, call);
    }
}

#[test]
fn invalid_with_paths() {
    for (call, reason, span) in [
        ("(show :with NonExistent 1)", ":with structure does not match Show", "NonExistent"),
        ("(do :with IntOrd [x (Some 1)] (Some x))", ":with structure does not match Bind", "IntOrd"),
        ("(sort :with OptionOrd [1 2])", "structure", "OptionOrd"),
    ] {
        reject(&format!("(module test) (define bad {call})"), reason, span);
    }
}

#[test]
fn explicit_with_operand_mismatch() {
    for (call, operand) in [
        ("(show :with IntShow \"not-an-int\")", "\"not-an-int\""),
        ("(sort :with StrOrd [1 2 3])", "[1 2 3]"),
        ("(eq? :with IntEq true false)", "true"),
        ("(eq? :with IntEq 1 false)", "false"),
        ("(compare :with IntOrd true 2)", "true"),
    ] {
        reject(&format!("(module test) (define bad {call})"), "type mismatch", operand);
    }
}

#[test]
fn nested_ambiguity_reports_candidates() {
    let source = r#"(module test)
(import gneiss.ord as ord)
(define-struct RevIntOrd (type T = Int) (decl compare : T -> T -> ord.Ordering)
  (define (compare a b) (ord.compare-int b a)))
(define x (sort [(Pair 1 "a") (Pair 2 "b")]))"#;
    let e = reject(source, "ambiguous structure matching Ord for Int", "[(Pair 1 \"a\") (Pair 2 \"b\")]");
    assert!(e.notes.iter().any(|n| n.label.contains("IntOrd")));
    assert!(e.notes.iter().any(|n| n.label.contains("RevIntOrd")));
}

#[test]
fn same_name_ambient_shadowing() {
    checked(r#"(module test)
(import gneiss.ord as ord)
(define-struct IntOrd (type T = Int) (decl compare : T -> T -> ord.Ordering)
  (define (compare a b) (ord.compare-int b a)))
(define (main args) (io-println (show (sort [1 2 3]))) 0)"#, "[3 2 1]\n");
}

#[test]
fn do_refutable_pattern_rejected_with_exact_span() {
    let source = "(module test) (define bad (do [(Some c) (Some (Some 5))] (Some c)))";
    let files = BTreeMap::from([("a.gneiss".into(), source.into())]);
    let error = with_frontend(move |f| f.compile_entry(&files, "")).unwrap_err();
    assert!(error.message.contains("refutable pattern in parameter"), "{error}");
    let start = source.find("(Some c)").unwrap();
    assert_eq!(error.span, Span::new(0, start, start + "(Some c)".len()));
}

#[test]
fn do_short_circuit_and_expected() {
    checked(r#"(module test)
(decl f : Int -> Option Int)
(define (f x) (do [y None] (Some (+ x y))))
(define (main args)
 (io-println (show (do [(Pair a b) (Some (Pair 10 20)) _ (Some 99)] (Some (+ a b)))))
 (io-println (show (do [_ None x (Some (: (panic "unreachable") Int))] (Some x))))
 (io-println (show (: (do [_ (Err "stop") x (Ok (: (panic "unreachable") Int))] (Ok x)) Result String Int)))
 (io-println (show (do [] (define k 7) () (+ k 1))))
 (io-println (show (f 1))) 0)"#, "(Some 30)\nNone\n(Err \"stop\")\n8\nNone\n");
}

#[test]
fn live_eval_elaborators() {
    with_frontend(|frontend| {
        let mut files = sources(
            "(module test) (import models as m) (define-record Coord :derive [Show Eq] [x : Int] [y : Int])",
        );
        files.insert(
            "models.gneiss".into(),
            "(module models) (define-type (Box a) :derive [Show] (Box a))".into(),
        );
        let mut live = LiveSession::from_sources_with_frontend(files, frontend).unwrap();
        for (expression, expected) in [
            ("(show (Coord 1 2))", "\"(Coord 1 2)\""),
            ("(eq? (Coord 1 2) (Coord 1 2))", "true"),
            ("(compare 1 2)", "Lt"),
            ("(do [x (Some 4)] (Some (+ x 1)))", "(Some 5)"),
        ] {
            live.eval(Some("test"), expression, Some("value"))
                .unwrap_or_else(|e| panic!("{expression}: {e}"));
            assert_eq!(
                live.inspect_root("value").unwrap().summary,
                expected,
                "{expression}"
            );
        }
        live.eval(Some("test"), "(fn [x] (show (m.Box (+ x 1))))", Some("render"))
            .unwrap();
        live.eval(Some("test"), "(render 4)", Some("value")).unwrap();
        assert_eq!(live.inspect_root("value").unwrap().summary, "\"(Box 5)\"");
    });
}

#[test]
fn live_eval_ambient_sort() {
    with_frontend(|frontend| {
        let files = sources("(module test) (define placeholder 0)");
        let mut live = LiveSession::from_sources_with_frontend(files, frontend).unwrap();
        live.eval(Some("test"), "(sort [3 1 2])", Some("sorted")).unwrap();
        assert_eq!(live.inspect_root("sorted").unwrap().summary, "[1 2 3]");
        live.eval(Some("test"), "(show sorted)", Some("text")).unwrap();
        assert_eq!(live.inspect_root("text").unwrap().summary, "\"[1 2 3]\"");
    });
}

#[test]
fn live_eval_do() {
    with_frontend(|frontend| {
        let files = sources("(module test) (define placeholder 0)");
        let mut live = LiveSession::from_sources_with_frontend(files, frontend).unwrap();
        live.eval(Some("test"), "(do [x (Some 4)] (Some (+ x 1)))", None).unwrap();
    });
}

#[test]
fn nested_different_monads() {
    checked(r#"(module test)
(import gneiss.parse as parse)
(decl f : Result String Int)
(define f (do [x (Ok 4)] (Ok (match (do [y (Some x)] (Some (+ y 1))) [(Some n) n] [None 0]))))
(define (main args)
 (io-println (show f))
 (io-println (match (parse.parse-string (do [n parse.int] (parse.pure (match (: (do [x (Ok n)] (Ok (+ x 1))) Result Int Int) [(Ok x) x] [(Err _) 0]))) "2") [(Ok x) (show x)] [(Err _) "bad"]))
 0)"#, "(Ok 5)\n3\n");
}

#[test]
fn do_mixed_error_types_and_heads() {
    for (source, operand) in [
        ("(module test) (define x (do [x (: (Ok 1) Result String Int) y (: (Ok 2) Result Int Int)] (Ok x)))", "(: (Ok 2) Result Int Int)"),
        ("(module test) (define x (do [x (Some 1) y (Ok 2)] (Some x)))", "(Ok 2)"),
        ("(module test) (import gneiss.parse as parse) (define x (do [x (Ok 1) y parse.int] (Ok x)))", "parse.int"),
    ] {
        reject(source, "type mismatch", operand);
    }
}

#[test]
fn nested_containers_and_derived_tree() {
    checked(r#"(module test)
(define-type (Tree a) :derive [Eq Ord Show] Leaf (Branch a (Tree a) (Tree a)))
(define (main args)
 (io-println (show (sort [(Branch (Pair 2 (Some "b")) Leaf Leaf) (Branch (Pair 1 None) Leaf Leaf)]))) 0)"#,
 "[(Branch (Pair 1 None) Leaf Leaf) (Branch (Pair 2 (Some \"b\")) Leaf Leaf)]\n");
}

#[test]
fn deep_checked_expr_and_many_bindings() {
    let mut value = "\"[1]\"".to_owned();
    for _ in 0..25 {
        value = format!(r#"(show (sort (match (do [x (Some {value})] (Some [(if (str= x "[1]") 1 0)])) [(Some xs) xs] [None []])))"#);
    }
    let bindings = (0..25).map(|i| format!(" x{i} (Some {i})")).collect::<String>();
    checked(&format!(r#"(module test)
(define (main args) (io-println {value}) (io-println (show (do [{bindings}] (Some x24)))) 0)"#), "[1]\n(Some 24)\n");
}

#[test]
fn live_delta_and_test_cache() {
    with_frontend(|frontend| {
        let files = sources(r#"(module test)
(define (f n) (show (do [xs (Some [n 2])] (Some (sort xs)))))
(define-test sorted (str= (f 1) "(Some [1 2])"))"#);
        let mut live = LiveSession::from_sources_with_frontend(files, frontend).unwrap();
        assert_eq!(live.run_tests(None, true, false).unwrap().passed, 1);
        let outcome = live.define_form("test", "(define (f n) (show (do [xs (Some [2 n])] (Some (sort xs)))))");
        assert!(matches!(outcome, PublishOutcome::Published { .. }), "{outcome:?}");
        assert!(live.last_publish_used_delta());
        assert_eq!(live.run_tests(None, true, false).unwrap().passed, 1);
    });
}
