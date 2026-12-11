//! Boundary 2 through the self-hosted frontend, Core verifier and VM.
use gneiss::{
    core::{
        ir::{CoreExpr, CoreProgram, DefId},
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
    timed_run(files, expected).0
}

fn timed_run(files: BTreeMap<String, String>, expected: &str) -> (CoreProgram, std::time::Duration) {
    let source = files["a.gneiss"].clone();
    // Exclude other tests' queue time on the shared worker.
    let (result, elapsed) = with_frontend(move |f| {
        let start = Instant::now();
        let result = f.compile_entry(&files, "");
        (result, start.elapsed())
    });
    let core = result.unwrap_or_else(|e| panic!("{e}\n{source}")).core;
    verify::verify(&core).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
    assert_eq!(vm.stdout, expected);
    (core, elapsed)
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
fn standalone_shadowing_and_prelude_do() {
    let source = r#"(module test)
(define (compare a b) (+ a b))
(define (show x) (int->str (+ x 1)))
(decl fallback : Bool -> Option Int)
(define (fallback b) (do [x (panic "unknown until annotated")] (Some 1)))
(define (main args)
  (io-println (show (compare 1 2)))
  (io-println (show :with IntShow 7))
  (io-println (let [sort (fn [a] a)] (sort "ordinary")))
  (io-println (match (do [x (Some 1)] (Some (+ x 1))) [(Some n) (int->str n)] [None "bad"]))
  (io-println (match (do [x (Ok 1)] (Err "error")) [(Ok _) "bad"] [(Err text) text]))
  0)"#;
    run(
        BTreeMap::from([("a.gneiss".into(), source.into())]),
        "4\n7\nordinary\n2\nerror\n",
    );
}

#[test]
fn missing_sealed_instance_and_malformed_calls() {
    reject("(module test) (define-type Widget W) (define-struct Hidden :seal Show (type T = Widget) (decl show : T -> String) (define (show x) \"x\")) (define bad (show W))",
      "no in-scope structure matching Show for test.Widget", "(show W)");
    reject(
        "(module test) (define bad show)",
        "show must be fully applied",
        "show",
    );
    reject(
        "(module test) (define bad (show))",
        "zero-argument application",
        "(show)",
    );
    reject(
        "(module test) (define bad (show 1 2))",
        "wrong number of arguments to show",
        "(show 1 2)",
    );
    reject(
        "(module test) (define bad (show :with IntShow false))",
        "type mismatch",
        "false",
    );
}

#[test]
fn canonical_instances_survive_changes_of_requester() {
    with_frontend(|f| {
        let mut files = sources(
            r#"(module test)
(import models as m)
(define (main args) (io-println (show (m.Box (Pair 1 "ok")))) 0)"#,
        );
        files.insert(
            "models.gneiss".into(),
            "(module models) (define-type (Box a) :derive [Show] (Box a))".into(),
        );
        for extra in [
            "(define x (show (b.Box (Pair 2 \"two\"))))",
            "",
            "(define y (show (b.Box (Pair 3 \"three\"))))",
        ] {
            files.insert(
                "client.gneiss".into(),
                format!("(module client) (import models as b) {extra}"),
            );
            let core = f.compile_entry(&files, "").unwrap().core;
            verify::verify(&core).unwrap();
            let mut vm = Vm::new(compile::compile(&core).unwrap());
            vm.run(&DefId("test.main".into()), &[]).unwrap();
            assert_eq!(vm.stdout, "(Box (Pair 1 \"ok\"))\n");
            assert_eq!(
                core.defs
                    .iter()
                    .filter(|d| d.id.0.starts_with("@static-module/") && d.id.0.ends_with(".show"))
                    .count(),
                4
            );
        }
    });
}

#[test]
fn el_p5_show_primitives_containers_and_derived() {
    checked(r#"(module test)
(define-record Coord :derive [Show] [x : Int] [y : Int])
(define-type (Tree a) :derive [Show] Leaf (Branch a (Tree a) (Tree a)))
(define-struct CustomShow (type T = Bool) (decl show : T -> String) (define (show x) "custom"))
(decl f : Int -> String)
(define (f x) (show x))
(define (main args)
  (io-println (f 42))
  (io-println (show #\newline))
  (io-println (show "a\n\""))
  (io-println (show ()))
  (io-println (show (Some 1)))
  (io-println (show [1 2 3]))
  (io-println (show (Pair 1 "hi")))
  (io-println (show (: (Ok 7) Result String Int)))
  (io-println (show (: (Err "bad") Result String Int)))
  (io-println (show (Coord 1 2)))
  (io-println (show (Branch (Pair 1 "a") Leaf Leaf)))
  (io-println (show :with CustomShow false))
  0)"#, "42\n#\\newline\n\"a\\n\\\"\"\n()\n(Some 1)\n[1 2 3]\n(Pair 1 \"hi\")\n(Ok 7)\n(Err \"bad\")\n(Coord 1 2)\n(Branch (Pair 1 \"a\") Leaf Leaf)\ncustom\n");
}

#[test]
fn el_p6_eq_primitives_containers_and_derived() {
    checked(
        r#"(module test)
(define-record Coord :derive [Eq] [x : Int] [y : Int])
(define (main args)
  (io-println (show (eq? (Some 1) (Some 1))))
  (io-println (show (eq? [1 2] [1 3])))
  (io-println (show (eq? (Coord 1 2) (Coord 1 2))))
  (io-println (show (let [eq? (fn [a b] false)] (eq? 1 1))))
  0)"#,
        "true\nfalse\ntrue\nfalse\n",
    );
}

const REV: &str = r#"(module test)
(import gneiss.ord as ord)
(define-struct RevIntOrd (type T = Int) (decl compare : T -> T -> ord.Ordering)
  (define (compare a b) (ord.compare-int b a)))
"#;
#[test]
fn el_p7_compare_primitives_containers_and_derived() {
    checked(
        r#"(module test)
(import gneiss.ord as ord)
(define-record Coord :derive [Ord] [x : Int] [y : Int])
(define (main args)
  (if (and (ord.is-lt? (compare 1 2))
       (and (ord.is-lt? (compare "a" "b"))
            (ord.is-lt? (compare (Coord 1 2) (Coord 1 3))))) 0 1))"#,
        "",
    );
    checked(
        &format!("{REV}(define (main args) (if (ord.is-gt? (compare :with RevIntOrd 1 2)) 0 1))"),
        "",
    );
}

#[test]
fn el_p8_sort_primitives_derived_and_nested() {
    checked(
        r#"(module test)
(define-record Coord :derive [Ord Show] [x : Int] [y : Int])
(define (main args)
  (io-println (show (sort (sort [3 1 2]))))
  (io-println (show (sort ["b" "a"])))
  (io-println (show (sort [(Coord 2 0) (Coord 1 5) (Coord 1 2)])))
  0)"#,
        "[1 2 3]\n[\"a\" \"b\"]\n[(Coord 1 2) (Coord 1 5) (Coord 2 0)]\n",
    );
    checked(
        &format!("{REV}(define (main args) (io-println (show (sort :with RevIntOrd [1 3 2]))) 0)"),
        "[3 2 1]\n",
    );
}

#[test]
fn el_p9_unified_do_option_result_parser_and_custom_bind() {
    checked(
        r#"(module test)
(import gneiss.parse as parse)
(define-type (Box a) (Box a))
(define-struct BoxBind (type (M a) = Box a)
  (decl and-then : (a -> M b) -> M a -> M b)
  (define (and-then f m) (match m [(Box x) (f x)])))
(decl strings : Result String Int -> Result String Int)
(define (strings v) (do [x v y (Ok 2)] (Ok (+ x y))))
(decl ints : Result Int Int -> Result Int Int)
(define (ints v) (do [x (Ok 2) y v] (Ok (+ x y))))
(define (main args)
  (io-println (show (do [(Pair a b) (Some (Pair 1 2)) _ (Some 3)]
    (define sum (+ a b)) () (Some sum))))
  (io-println (show (do [_ None] (Some (: (panic "unreachable") Int)))))
  (io-println (show (strings (Ok 1))))
  (io-println (show (strings (Err "bad"))))
  (io-println (show (ints (Err 7))))
  (io-println (show (ints (Ok 1))))
  (io-println (match (parse.parse-string (do [d parse.int] (parse.pure (+ d 1))) "2")
    [(Ok n) (show n)] [(Err _) "bad"]))
  (io-println (match (do [x (Box 4)] (Box (+ x 1))) [(Box n) (show n)]))
  (io-println (match (do :with BoxBind [x (Box 5)] (Box (+ x 1))) [(Box n) (show n)]))
  (io-println (show (do [] 42)))
  0)"#,
        "(Some 3)\nNone\n(Ok 3)\n(Err \"bad\")\n(Err 7)\n(Ok 3)\n3\n5\n6\n42\n",
    );
}

#[test]
fn el_n6_ambiguous_sort_ord_reports_primary_and_candidate_notes() {
    let source = format!("{REV}(define x (sort [1 2]))");
    let e = reject(&source, "ambiguous structure matching Ord for Int", "[1 2]");
    assert_eq!(e.notes.len(), 2);
    for name in ["IntOrd", "RevIntOrd"] {
        let note = e
            .notes
            .iter()
            .find(|n| n.label.contains(&format!("`{name}`")))
            .unwrap();
        if name == "IntOrd" {
            assert_eq!(note.span, Span::new(0, 0, 0));
        } else {
            assert_eq!(
                &source[note.span.start as usize..note.span.end as usize],
                "(type T = Int)"
            );
        }
    }
}
#[test]
fn el_n7_unresolved_meta_show_reports_exact_span() {
    reject(
        "(module test) (define f (fn [x] (show x)))",
        "cannot resolve Show: type is not yet known",
        "(show x)",
    );
}
#[test]
fn el_n8_unsolved_do_monad_reports_exact_span() {
    reject(
        "(module test) (define (f make-m) (do [x (make-m ())] (Some x)))",
        "cannot resolve do: monadic type is not yet known",
        "(do [x (make-m ())] (Some x))",
    );
}
#[test]
fn el_n9_mixed_do_monad_heads_reports_exact_span() {
    reject(
        "(module test) (define x (do [x (Some 1) y (Ok 2)] (Some x)))",
        "type mismatch",
        "(Ok 2)",
    );
}
#[test]
fn el_n10_with_signature_mismatch_reports_exact_span() {
    reject(
        "(module test) (define x (do :with IntOrd [x (Some 1)] (Some x)))",
        ":with structure does not match Bind",
        "IntOrd",
    );
    reject(
        "(module test) (define x (show :with IntOrd 1))",
        ":with structure does not match Show",
        "IntOrd",
    );
}
#[test]
fn el_n11_odd_do_binding_reports_exact_span() {
    reject(
        "(module test) (define bad (do [x] 1))",
        "unmatched do binding",
        "x",
    );
}

#[test]
fn el_p10_checked_expr_linear_scaling() {
    fn work(depth: usize) -> (u32, std::time::Duration) {
        let mut value = "\"[1]\"".to_owned();
        for _ in 0..depth {
            value = format!(
                r#"(show (sort (match (do [x (Some {value})] (Some [(if (str= x "[1]") 1 0)])) [(Some xs) xs] [None []])))"#
            );
        }
        let bindings = (0..depth)
            .map(|i| format!(" x{i} (Some {i})"))
            .collect::<String>();
        let files = sources(&format!(
            r#"(module test)
          (define (nested u) {value})
          (define (many u) (do [{bindings}] (Some 1)))
          (define (main args) (io-println (nested ())) (io-println (show (many ()))) 0)"#
        ));
        let (program, elapsed) = timed_run(files, "[1]\n(Some 1)\n");
        // Fresh local allocation is monotone even for discarded inference.
        // Rechecking an inner operand would allocate its do/match binders again.
        let param = |name: &str| match &program.defs.iter().find(|d| d.id.0 == name).unwrap().body {
            CoreExpr::Lam { param, .. } => param.0,
            _ => panic!("expected lambda"),
        };
        (param("test.main") - param("test.nested"), elapsed)
    }
    let ((small, t5), (medium, _), (large, t20)) = (work(5), work(10), work(20));
    assert!(t20 < t5 * 20, "depth 5: {t5:?}, depth 20: {t20:?}");
    assert!(medium > small);
    assert_eq!(large - medium, 2 * (medium - small));
}

#[test]
fn live_scc_delta_and_define_test() {
    with_frontend(|frontend| {
        let files = sources(
            r#"(module test)
(define (f n) (show (do [xs (Some [n 2])] (Some (sort xs)))))
(define-test sorted (str= (f 1) "(Some [1 2])"))"#,
        );
        let mut live = LiveSession::from_sources_with_frontend(files, frontend).unwrap();
        assert_eq!(live.run_tests(None, true, false).unwrap().passed, 1);
        let outcome = live.define_form(
            "test",
            "(define (f n) (show (do [xs (Some [2 n])] (Some (sort xs)))))",
        );
        assert!(
            matches!(outcome, PublishOutcome::Published { .. }),
            "{outcome:?}"
        );
        assert!(live.last_publish_used_delta());
        let report = live.run_tests(None, true, false).unwrap();
        assert_eq!((report.passed, report.executed), (1, 1));
    });
}
