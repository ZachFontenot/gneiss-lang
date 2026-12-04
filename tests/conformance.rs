use gneiss::{
    core::{ir::DefId, verify},
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};
fn checked(source: &str) -> gneiss::diag::Result<gneiss::core::ir::CoreProgram> {
    let resolved = resolve::resolve_source(source)?;
    let core = infer::infer(&resolved)?;
    verify::verify(&core)?;
    Ok(core)
}
fn run_vm(source: &str) -> (i64, Vm) {
    let resolved = resolve::resolve_source(source).unwrap();
    let core = infer::infer(&resolved).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    let result = vm
        .run(&DefId(format!("{}.main", resolved.entry)), &[])
        .unwrap();
    (result, vm)
}
fn run(source: &str) -> (i64, String) {
    let (result, vm) = run_vm(source);
    (result, vm.stdout)
}
#[test]
fn p4_surface_tail_calls_have_bounded_stacks() {
    let (result, vm) = run_vm(include_str!("fixtures/positive/p4.gneiss"));
    assert_eq!(result, 0);
    assert!(vm.max_frames <= 2, "frames: {}", vm.max_frames);
    assert!(vm.max_stack <= 4, "operands: {}", vm.max_stack);
}
#[test]
fn positive_conformance() {
    for (name, source, expected) in [
        ("P1", include_str!("fixtures/positive/p1.gneiss"), 11),
        ("P2", include_str!("fixtures/positive/p2.gneiss"), 42),
        ("P3", include_str!("fixtures/positive/p3.gneiss"), 31),
        ("P5", include_str!("fixtures/positive/p5.gneiss"), 12),
        ("P6", include_str!("fixtures/positive/p6.gneiss"), 8),
    ] {
        let (actual, out) = run(source);
        assert_eq!(actual, expected, "{name}");
        if name == "P1" {
            assert_eq!(out, "1\n2\n")
        }
    }
}
#[test]
fn negative_conformance_has_precise_reasons_and_spans() {
    for (name, source, reason, offending) in [
        (
            "N1",
            include_str!("fixtures/negative/n1.gneiss"),
            "rigid type variable",
            "(define (bad-id x) (+ x 1))",
        ),
        (
            "N2",
            include_str!("fixtures/negative/n2.gneiss"),
            "non-function definition y",
            "(define y (+ x 1))",
        ),
        (
            "N3",
            include_str!("fixtures/negative/n3.gneiss"),
            "non-exhaustive patterns",
            "(define-fn bad-unwrap\n  [((Some x)) x])",
        ),
        (
            "N4",
            include_str!("fixtures/negative/n4.gneiss"),
            "refutable",
            "(Some x)",
        ),
        (
            "N5",
            include_str!("fixtures/negative/n5.gneiss"),
            "unreachable pattern clause",
            "[1 1]",
        ),
        (
            "N6",
            include_str!("fixtures/negative/n6.gneiss"),
            "Unit",
            "(+ x 1)",
        ),
        (
            "N7",
            include_str!("fixtures/negative/n7.gneiss"),
            "uppercase letter",
            "none",
        ),
        (
            "N8",
            include_str!("fixtures/negative/n8.gneiss"),
            "duplicate pattern variable x",
            "x",
        ),
    ] {
        let err = checked(source).expect_err(name);
        assert!(err.message.contains(reason), "{name}: {err}");
        assert_eq!(err.span.file_id, 0);
        let start = if name == "N8" {
            source.find("(Pair x x)").unwrap() + "(Pair x ".len()
        } else {
            source.find(offending).unwrap()
        };
        assert_eq!(err.span.start as usize, start, "{name}: {err}");
        assert_eq!(
            err.span.end as usize,
            start + offending.len(),
            "{name}: {err}"
        );
        assert_eq!(&source[start..err.span.end as usize], offending);
    }
}
#[test]
fn sequential_polymorphism_and_short_circuit() {
    assert_eq!(run("(module test) (define (main args) (let [id (fn [x] x) x (id true) y (id 42)] (if (and x (or true (panic \"not evaluated\"))) y 0)))").0,42);
}
#[test]
fn nested_patterns_and_multiple_arguments() {
    assert_eq!(run("(module test) (define-fn f [((Some (Some x)) true) x] [((Some (Some x)) false) 2] [((Some None) _) 3] [(None _) 4]) (define (main args) (+ (f (Some (Some 8)) true) (f (Some None) false)))").0,11);
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "gneiss-conformance-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn write(&self, path: &str, text: &str) {
        let p = self.0.join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn modules_qualified_aliased_and_record_bundle() {
    let dir = Temp::new();
    dir.write("a/b.gneiss","(module a.b) (export Span answer) (define-record Span [start : Int] [end : Int]) (define answer 40)");
    for import in [
        "(import a.b)",
        "(import a.b as b)",
        "(import a.b [Span answer])",
    ] {
        let prefix = if import.contains(" as ") {
            "b."
        } else if import.contains('[') {
            ""
        } else {
            "a.b."
        };
        dir.write("entry.gneiss",&format!("(module entry) {import} (define (main args) (+ {prefix}answer ({prefix}span-end ({prefix}span-with-end 2 ({prefix}Span 0 1)))))"));
        let r = resolve::load(&dir.0.join("entry.gneiss")).unwrap();
        let c = infer::infer(&r).unwrap();
        let mut vm = Vm::new(compile::compile(&c).unwrap());
        assert_eq!(vm.run(&DefId("entry.main".into()), &[]).unwrap(), 42);
    }
}
#[test]
fn mutually_recursive_types_and_records() {
    assert_eq!(run("(module test) (define-type Tree Empty (Node Link)) (define-record Link [value : Int] [child : Tree]) (define (main args) (match (Node (Link 42 Empty)) [Empty 0] [(Node (Link n _)) n]))").0,42);
}
#[test]
fn topological_initialization() {
    assert_eq!(
        run("(module test) (define y (+ x 1)) (define x 41) (define (main args) y)").0,
        42
    );
}
#[test]
fn structured_runtime_traps() {
    for (expression, reason) in [
        ("(+ 9223372036854775807 1)", "Int overflow"),
        ("(* 9223372036854775807 2)", "Int overflow"),
        ("(/ -9223372036854775808 -1)", "Int overflow"),
        ("(mod -9223372036854775808 -1)", "Int overflow"),
        ("(/ 1 0)", "division by zero"),
        ("(mod 1 0)", "division by zero"),
        ("(neg -9223372036854775808)", "Int overflow"),
        ("(vec-get 2 [1])", "vector index out of bounds"),
        ("(vec-slice 1 0 [1])", "slice bounds out of range"),
        ("(vec-from-fn -1 (fn [x] x))", "negative vec-from-fn length"),
        ("(str-slice-bytes 0 1 \"é\")", "UTF-8 character boundary"),
        ("(panic \"requested trap\")", "requested trap"),
    ] {
        let source = format!("(module test) (define (main args) (let [_ {expression}] 0))");
        let r = resolve::resolve_source(&source).unwrap();
        let c = infer::infer(&r).unwrap();
        let mut vm = Vm::new(compile::compile(&c).unwrap());
        let trap = vm
            .run(&DefId("test.main".into()), &[])
            .expect_err(expression);
        assert!(trap.message.contains(reason), "{expression}: {trap}");
        assert_eq!(trap.span.file_id, 0);
        let start = source.find(expression).unwrap();
        assert_eq!(trap.span.start as usize, start, "{trap}");
        assert_eq!(trap.span.end as usize, start + expression.len(), "{trap}");
        assert_eq!(
            &source[trap.span.start as usize..trap.span.end as usize],
            expression
        );
    }
}

#[test]
fn pipeline_and_partial_clause_effect_order() {
    let (n, output) = run(r#"(module effects)
      (define-fn choose [(x y) (io-println "body") (+ x y)])
      (define (main args)
        (let [partial (choose 20)
              _ (io-println "partial")]
          (~> (let [_ (io-println "initial")] (partial 20))
              (let [_ (io-println "stage1")] (fn [x] (+ x 1)))
              (let [_ (io-println "stage2")] (fn [x] (+ x 1))))))"#);
    assert_eq!(n, 42);
    assert_eq!(output, "partial\ninitial\nbody\nstage1\nstage2\n");
}

#[test]
fn record_updaters_preserve_type_parameters() {
    let invalid = "(module record) (define-record (Box a) [value : a]) (define bad (box-with-value true (Box 1)))";
    let err = checked(invalid).expect_err("type-changing updater");
    assert!(
        err.message.contains("expected `Box Bool`, got `Box Int`"),
        "{err}"
    );
    assert_eq!(err.span.file_id, 0);
    assert_eq!(
        &invalid[err.span.start as usize..err.span.end as usize],
        "(Box 1)"
    );
}

#[test]
fn literal_match_patterns_select_hit_and_fallback() {
    for (literal, other) in [("7", "8"), (r"#\λ", r"#\a"), ("\"é\"", "\"no\"")] {
        for (value, expected) in [(literal, 11), (other, 22)] {
            let source = format!(
                "(module literals) (define (main args) (match {value} [{literal} 11] [_ 22]))"
            );
            assert_eq!(run(&source).0, expected, "{source}");
        }
    }
    assert_eq!(
        run("(module literals) (define (main args) (match () [() 33]))").0,
        33
    );
}

#[test]
fn literal_define_fn_patterns_select_hit_and_fallback() {
    for (literal, other) in [("7", "8"), (r"#\λ", r"#\a"), ("\"é\"", "\"no\"")] {
        for (value, expected) in [(literal, 11), (other, 22)] {
            let source = format!("(module literals) (define-fn choose [({literal}) 11] [(_) 22]) (define (main args) (choose {value}))");
            assert_eq!(run(&source).0, expected, "{source}");
        }
    }
    assert_eq!(
        run("(module literals) (define-fn choose [(()) 33]) (define (main args) (choose ()))").0,
        33
    );
}

#[test]
fn qualified_operator_import_executes() {
    let dir = Temp::new();
    dir.write("math.gneiss", "(module math) (export /) (define (/ a b) (let [divide (fn [x y] (if (int< x y) 0 (+ 1 (/ (- x y) y))))] (divide a b)))");
    dir.write(
        "entry.gneiss",
        "(module entry) (import math) (define (main args) (math./ 42 6))",
    );
    let r = resolve::load(&dir.0.join("entry.gneiss")).unwrap();
    let core = infer::infer(&r).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("entry.main".into()), &[]).unwrap(), 7);
}

#[test]
fn wrong_typed_main_is_rejected_at_definition() {
    let source = "(module wrong) (define (main args) ())";
    let err = checked(source).expect_err("Unit main");
    assert!(
        err.message.contains("Unit") && err.message.contains("Int"),
        "{err}"
    );
    assert_eq!(err.span.file_id, 0);
    assert_eq!(
        &source[err.span.start as usize..err.span.end as usize],
        "(define (main args) ())"
    );
}

#[test]
fn external_source_roots_preserve_precedence() {
    let dir = Temp::new();
    dir.write(
        "app/pkg/main.gneiss",
        "(module pkg.main) (import shared.value [answer]) (define (main args) answer)",
    );
    for (root, answer) in [("first", 11), ("second", 22)] {
        dir.write(
            &format!("{root}/shared/value.gneiss"),
            &format!("(module shared.value) (export answer) (define answer {answer})"),
        );
    }
    let entry = dir.0.join("app/pkg/main.gneiss");
    let first = dir.0.join("first");
    let second = dir.0.join("second");
    let check = |roots: &[PathBuf], expected| {
        let resolved = resolve::load_with_roots(&entry, roots).unwrap();
        let core = infer::infer(&resolved).unwrap();
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        assert_eq!(
            vm.run(&DefId("pkg.main.main".into()), &[]).unwrap(),
            expected
        );
    };
    check(&[first.clone(), second.clone(), first.clone()], 11);
    check(&[second.clone(), first.clone()], 22);
    // The module-name-derived root beats every extra root.
    dir.write(
        "app/shared/value.gneiss",
        "(module shared.value) (export answer) (define answer 33)",
    );
    check(&[first.clone(), second.clone()], 33);
    // The entry's immediate parent still has the highest priority.
    dir.write(
        "app/pkg/shared/value.gneiss",
        "(module shared.value) (export answer) (define answer 44)",
    );
    check(&[first, second], 44);
    let resolved = resolve::load(&entry).unwrap();
    let core = infer::infer(&resolved).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("pkg.main.main".into()), &[]).unwrap(), 44);
}

#[test]
fn missing_module_with_extra_roots_has_exact_import_span() {
    let dir = Temp::new();
    let source = "(module entry)\n(import absent.library [answer])\n(define (main args) answer)";
    dir.write("app/entry.gneiss", source);
    let external = Temp::new();
    let error = resolve::load_with_roots(
        &dir.0.join("app/entry.gneiss"),
        std::slice::from_ref(&external.0),
    )
    .unwrap_err();
    let import = "(import absent.library [answer])";
    let start = source.find(import).unwrap();
    assert_eq!(
        error.span,
        gneiss::span::Span::new(0, start, start + import.len())
    );
    assert!(
        error
            .message
            .contains("module file not found: absent/library.gneiss"),
        "{error}"
    );
}

#[test]
fn multiline_strings_work_in_bindings_arguments_and_patterns() {
    let source = r#"(module multiline)
(define greeting
  """
  hello
  λ😀
  """)
(define (classify text)
  (match text
    ["""
     hello
     λ😀
     """ 42]
    [_ 0]))
(define (main _)
  (io-println greeting)
  (io-println
    """
    quotes: " "" \"\"\" ; ()
    """)
  (+ (classify greeting)
     (classify
       """
       hello
       λ😀
       """)))"#;
    let (result, stdout) = run(source);
    assert_eq!(result, 84);
    assert_eq!(stdout, "hello\nλ😀\nquotes: \" \"\" \"\"\" ; ()\n");
    // Source syntax lowers to ordinary strings, including string patterns.
    let core = checked(source).unwrap();
    let encoded = gneiss::core::sexp::format_core(&core);
    assert_eq!(gneiss::core::sexp::parse_core(0, &encoded).unwrap(), core);
}

#[test]
fn record_helpers_have_linear_case_count() {
    for fields in [16, 24] {
        let declarations = (0..fields)
            .map(|i| format!("[f{i} : Int]"))
            .collect::<Vec<_>>()
            .join(" ");
        let values = (0..fields)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let source = format!("(module wide) (define-record Wide {declarations}) (define (main _) (wide-f0 (wide-with-f0 42 (Wide {values}))))");
        let core = checked(&source).unwrap();
        assert_eq!(
            gneiss::core::sexp::format_core(&core)
                .matches("(case\n")
                .count(),
            2 * fields
        );
        assert_eq!(run(&source).0, 42);
    }
}

#[test]
fn primitive_type_names_are_reserved_at_the_name_span() {
    for name in [
        "Int", "Bool", "Unit", "Char", "String", "Bytes", "Vec", "IntMap", "StrMap",
    ] {
        for declaration in [
            format!("(define-type {name} C)"),
            format!("(define-record ({name} a) [value : a])"),
        ] {
            let source = format!("(module reserved) {declaration}");
            let diagnostic = checked(&source).unwrap_err();
            assert_eq!(
                diagnostic.message,
                format!("cannot redefine built-in type '{name}'")
            );
            let start = source.find(name).unwrap();
            assert_eq!(
                diagnostic.span,
                gneiss::span::Span::new(0, start, start + name.len())
            );
        }
    }
}

#[test]
fn value_restriction_allows_non_expansive_and_rejects_expansive_polymorphism() {
    // Non-expansive values (vectors, constructors, maps, lambdas, eta-expanded factories)
    // generalize cleanly; monomorphic expansive let/module bindings unify with their sole use.
    let ok = "(module vr_ok)
(define (id x) x)
(define empty-vec [])
(define empty-opt (Some []))
(define weak-top (id []))
(define (make-empty _) (let [xs (id [])] xs))
(define (main _)
  (let [a (vec-concat [1] empty-vec)
        b (vec-concat [true] empty-vec)
        (Pair c d) (Pair None [])
        mono (id [])
        e (vec-concat [2] mono)
        w (vec-concat [4] weak-top)
        f (vec-concat [3] (make-empty ()))
        g (vec-concat [false] (make-empty ()))]
    (+ (vec-len a)
       (+ (vec-len b)
          (+ (vec-len e)
             (+ (vec-len w)
                (+ (vec-len f)
                   (+ (vec-len g)
                      (+ (vec-len (vec-concat [9] d))
                         (match c [None 0] [(Some n) (+ n 1)]))))))))))";
    assert_eq!(run(ok).0, 7);

    // Expansive local let binding cannot be instantiated at two incompatible types.
    let bad_let = "(module vr_bad_let)
(define (id x) x)
(define (main _)
  (let [xs (id [])
        a (vec-concat [1] xs)
        b (vec-concat [true] xs)]
    (+ (vec-len a) (vec-len b))))";
    let err = checked(bad_let).expect_err("expansive let must stay monomorphic");
    assert!(
        err.message.contains("Int") && err.message.contains("Bool"),
        "{err}"
    );
    assert_eq!(
        &bad_let[err.span.start as usize..err.span.end as usize],
        "xs"
    );

    // Expansive top-level define with unquantifiable type variable is rejected at the define span.
    let bad_top = "(module vr_bad_top)\n(define (id x) x)\n(define bad (id []))\n(define (main _) 0)";
    let err = checked(bad_top).expect_err("expansive polymorphic top-level define");
    assert!(
        err.message
            .contains("polymorphic binding requires a non-expansive value"),
        "{err}"
    );
    assert_eq!(
        &bad_top[err.span.start as usize..err.span.end as usize],
        "(define bad (id []))"
    );

    // Explicit polymorphic decl on an expansive local define is also rejected at the define span.
    let bad_local_decl = "(module vr_bad_local)\n(define (id x) x)\n(define (main _)\n  (decl xs : [a])\n  (define xs (id []))\n  0)";
    let err = checked(bad_local_decl).expect_err("expansive polymorphic local decl");
    assert!(
        err.message
            .contains("polymorphic binding requires a non-expansive value"),
        "{err}"
    );
    assert_eq!(
        &bad_local_decl[err.span.start as usize..err.span.end as usize],
        "(define xs (id []))"
    );

    // Weak module globals cannot be polymorphically re-generalized through aliases,
    // wrapper lambdas, or name-shadowed inner bindings.
    let bad_alias = "(module vr_weak_alias)\n(define (id x) x)\n(define weak (id []))\n(define alias weak)\n(define a (vec-concat [1] alias))\n(define b (vec-concat [true] alias))\n(define (main _) 0)";
    let err = checked(bad_alias).expect_err("alias of weak global must stay monomorphic");
    assert!(
        err.message.contains("Int") && err.message.contains("Bool"),
        "{err}"
    );
    assert_eq!(
        &bad_alias[err.span.start as usize..err.span.end as usize],
        "alias"
    );

    let bad_getter = "(module vr_weak_getter)\n(define (id x) x)\n(define weak (id []))\n(define (get _) weak)\n(define a (vec-concat [1] (get ())))\n(define b (vec-concat [true] (get ())))\n(define (main _) 0)";
    let err = checked(bad_getter).expect_err("getter of weak global must stay monomorphic");
    assert!(
        err.message.contains("Int") && err.message.contains("Bool"),
        "{err}"
    );
    assert_eq!(
        &bad_getter[err.span.start as usize..err.span.end as usize],
        "(get ())"
    );

    let bad_shadow = "(module vr_weak_shadow)\n(define (id x) x)\n(define weak (id []))\n(define (main _)\n  (let [y weak\n        weak 1\n        a (vec-concat [1] y)\n        b (vec-concat [true] y)]\n    (+ weak (+ (vec-len a) (vec-len b)))))";
    let err = checked(bad_shadow).expect_err("shadowing weak global name must not generalize it");
    assert!(
        err.message.contains("Int") && err.message.contains("Bool"),
        "{err}"
    );
    assert_eq!(
        &bad_shadow[err.span.start as usize..err.span.end as usize],
        "y"
    );

    let ok_alias = "(module vr_weak_alias_ok)\n(define (id x) x)\n(define weak (id []))\n(define alias weak)\n(define (get _) alias)\n(define (main _) (vec-len (vec-concat [1] (get ()))))";
    assert_eq!(run(ok_alias).0, 1);
}
