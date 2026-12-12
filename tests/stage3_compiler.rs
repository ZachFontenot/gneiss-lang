#[path = "support/library.rs"]
mod library;
#[path = "support/prelude.rs"]
mod prelude;
use gneiss::{
    core::{ir::*, sexp, verify},
    resolve,
    types::infer,
    vm::{
        bytecode::Program,
        compile,
        heap::{Object, Value},
        vm::Vm,
    },
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-stage3-compiler-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
struct Timing(&'static str, Instant);
impl Timing {
    fn new(name: &'static str) -> Self {
        Self(name, Instant::now())
    }
}
impl Drop for Timing {
    fn drop(&mut self) {
        eprintln!("{}: {:?}", self.0, self.1.elapsed());
    }
}
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}
fn harness() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let start = Instant::now();
        let temp = Temp::new();
        let path = temp.write(
            "harness.gneiss",
            r#"
(module harness)
(import gneiss.compiler.cli as cli)
(import gneiss.compiler.service as service)
(import gneiss.compiler.uf as uf)
(import gneiss.compiler.core as core)
(import gneiss.compiler.resolve as resolve)
(import gneiss.compiler.infer as infer)
(import gneiss.compiler.diag as diag)
(import gneiss.span as span)

(define (uf-test _)
 (define (chain index state)
  (if (int= index 2048) state
   (chain (+ index 1) (uf.bind index (core.TyVar (+ index 1)) state))))
 (define (deep count ty)
  (if (int= count 0) ty (deep (- count 1) (core.TyVec ty))))
 (define (depth count ty)
  (match ty [(core.TyVec child) (depth (+ count 1) child)]
   [(core.TyPrim core.PrimInt) count] [_ -1]))
 (let [initial (uf.Uf 2049 int-map-empty)
       linked (chain 0 initial)
       (Pair unresolved (Pair root compressed)) (uf.find 0 linked)
       compressed-all (vec-fold (fn [valid entry]
         (let [(Pair _ ty) entry]
          (and valid (match ty [(core.TyVar id) (int= id 2048)] [_ false]))))
         (int= (vec-len (int-map-entries (uf.uf-links compressed))) 2048)
         (int-map-entries (uf.uf-links compressed)))
       solved (uf.bind root (core.TyPrim core.PrimInt) compressed)
       (Pair found checked) (uf.occurs? root (deep 4096 (core.TyVar 0)) compressed)
       (Pair absent _) (uf.occurs? 3000 (deep 4096 (core.TyVar 0)) checked)
       (Pair result zonked) (uf.apply-type solved (deep 4096 (core.TyVar 0)))
       (Pair next reset) (uf.fresh (uf.reset zonked))]
  (and (match unresolved [None true] [_ false])
   (and (int= root 2048)
    (and compressed-all
     (and found
      (and (not absent)
       (and (int= (depth 0 result) 4096)
        (and (int= next 2049)
         (and (int= (uf.uf-next-ty reset) 2050)
          (match (int-map-get 0 (uf.uf-links reset)) [None true] [_ false])))))))))))

(define (main args) (cli.main args))
(define (diagnostic source)
 (define (encode error)
  (let [(span.Diagnostic (span.Span file start end) message) error]
   (str-concat (int->str file) (str-concat ":" (str-concat (int->str start)
    (str-concat ":" (str-concat (int->str end) (str-concat ":" message))))))))
 (let [(Pair _ result) (resolve.resolve-source source)]
  (match result
   [(Err error) (encode error)]
   [(Ok resolved) (match (infer.infer resolved)
    [(Err error) (encode (span.Diagnostic (diag.rich-diagnostic-span error) (diag.rich-diagnostic-message error)))] [(Ok _) "unexpected success"])])))
(define (rich-diagnostic source)
 (let [(Pair _ result) (resolve.resolve-source source)]
  (match result
   [(Err error) (diag.encode-diagnostic (diag.from-diagnostic error))]
   [(Ok resolved) (match (infer.infer resolved)
    [(Err error) (diag.encode-diagnostic error)] [(Ok _) "unexpected success"])])))
(define (rich-nominal source)
 (let [(Pair _ result) (resolve.resolve-sources
   (str-map-insert "z" source
    (str-map-insert "a" "(module a) (define-type Foo A)"
     (str-map-insert "b" "(module b) (define-type Foo B)" str-map-empty))))]
  (match result
   [(Err error) (diag.encode-diagnostic (diag.from-diagnostic error))]
   [(Ok resolved) (match (infer.infer resolved)
    [(Err error) (diag.encode-diagnostic error)] [(Ok _) "unexpected success"])])))
"#,
        );
        let resolved = resolve::load_with_roots(
            &path,
            &[
                root().join("compiler"),
                root().join("tools"),
                root().join("stdlib"),
            ],
        )
        .unwrap();
        let core = infer::infer(&resolved).unwrap();
        verify::verify(&core).unwrap();
        let program = compile::compile(&core).unwrap();
        eprintln!("compiler harness Rust bootstrap: {:?}", start.elapsed());
        program
    })
}
fn cli(args: &[String]) -> (i64, String, String) {
    let mut vm = Vm::new(harness().clone());
    let exit = vm.run(&DefId("harness.main".into()), args).unwrap();
    (exit, vm.stdout, vm.stderr)
}
fn canonical(scheme: &TypeScheme) -> TypeScheme {
    fn ty(t: &CoreType, vars: &mut BTreeMap<TyVarId, TyVarId>) -> CoreType {
        match t {
            CoreType::Var(id) => {
                let next = TyVarId(vars.len() as u32);
                CoreType::Var(*vars.entry(*id).or_insert(next))
            }
            CoreType::Prim(p) => CoreType::Prim(*p),
            CoreType::Vec(t) => CoreType::Vec(Box::new(ty(t, vars))),
            CoreType::Fiber(t) => CoreType::Fiber(Box::new(ty(t, vars))),
            CoreType::Chan(t) => CoreType::Chan(Box::new(ty(t, vars))),
            CoreType::IntMap(t) => CoreType::IntMap(Box::new(ty(t, vars))),
            CoreType::StrMap(t) => CoreType::StrMap(Box::new(ty(t, vars))),
            CoreType::Adt(id, ts) => CoreType::Adt(*id, ts.iter().map(|t| ty(t, vars)).collect()),
            CoreType::Fun(a, b) => CoreType::Fun(Box::new(ty(a, vars)), Box::new(ty(b, vars))),
        }
    }
    let mut vars = BTreeMap::new();
    let body = ty(&scheme.body, &mut vars);
    assert!(
        vars.keys().all(|id| scheme.vars.contains(id)),
        "scheme has free variables"
    );
    // Mutual SCCs share quantifiers, including ones unused by an individual definition.
    for id in &scheme.vars {
        let next = TyVarId(vars.len() as u32);
        vars.entry(*id).or_insert(next);
    }
    let mut bound: Vec<_> = scheme.vars.iter().map(|id| vars[id]).collect();
    bound.sort();
    TypeScheme { vars: bound, body }
}
fn dependencies(deps: &[DepRef]) -> Vec<DepRef> {
    deps.iter()
        .map(|dep| match dep {
            DepRef::Type { id } => DepRef::Type { id: *id },
            DepRef::Def {
                id,
                expected_scheme,
            } => DepRef::Def {
                id: id.clone(),
                expected_scheme: canonical(expected_scheme),
            },
        })
        .collect()
}
fn differential(path: &Path, roots: &[PathBuf], args: Option<&[String]>) {
    let start = Instant::now();
    let oracle = resolve::load_with_roots(path, roots).unwrap();
    let expected = infer::infer(&oracle).unwrap();
    let mut command = vec!["emit-core".into()];
    for root in roots {
        command.extend(["--root".into(), root.display().to_string()]);
    }
    command.push(path.display().to_string());
    let (exit, text, stderr) = cli(&command);
    assert_eq!(exit, 0, "{}: {stderr}", path.display());
    assert!(stderr.is_empty(), "{stderr}");
    let actual = sexp::parse_core(91, &text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    verify::verify(&actual).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(sexp::format_core(&actual), text);
    // Verification checks internal consistency. Also catch a consistently wrong
    // nominal declaration, including unused types absent from any def's scheme.
    let actual_types: BTreeMap<_, _> = actual.types.iter().map(|ty| (ty.id, ty)).collect();
    let expected_types: BTreeMap<_, _> = expected.types.iter().map(|ty| (ty.id, ty)).collect();
    assert_eq!(actual_types, expected_types, "types in {}", path.display());
    let actual_defs: BTreeMap<_, _> = actual.defs.iter().map(|d| (&d.id, d)).collect();
    assert_eq!(actual_defs.len(), expected.defs.len());
    for def in &expected.defs {
        let found = actual_defs[&def.id];
        assert_eq!(
            canonical(&found.scheme),
            canonical(&def.scheme),
            "{}",
            def.id.0
        );
        assert_eq!(
            dependencies(&found.deps),
            dependencies(&def.deps),
            "deps of {}",
            def.id.0
        );
    }
    if let Some(args) = args {
        let entry = DefId(format!("{}.main", oracle.entry));
        let mut rust_vm = Vm::new(compile::compile(&expected).unwrap());
        let mut gneiss_vm = Vm::new(compile::compile(&actual).unwrap());
        assert_eq!(
            gneiss_vm.run(&entry, args).unwrap(),
            rust_vm.run(&entry, args).unwrap()
        );
        assert_eq!(gneiss_vm.stdout, rust_vm.stdout);
        assert_eq!(gneiss_vm.stderr, rust_vm.stderr);
    }
    eprintln!(
        "compiler differential {}: {:?}",
        path.display(),
        start.elapsed()
    );
}
#[test]
fn s3_p4_stage0_fixtures() {
    let _timing = Timing::new("s3_p4_stage0_fixtures");
    let temp = Temp::new();
    for n in 1..=6 {
        // The unchanged Stage 0 corpus uses raw primitives. Compile a temporary
        // bootstrap-module copy so differential coverage retains that scope.
        let source =
            fs::read_to_string(root().join(format!("tests/fixtures/positive/p{n}.gneiss")))
                .unwrap();
        let source = source.replacen(
            &format!("(module p{n})"),
            &format!("(module gneiss.p{n})"),
            1,
        );
        let path = temp.write(&format!("p{n}.gneiss"), &source);
        differential(&path, &[], Some(&[]));
    }
}
#[test]
fn s3_p4_modules_and_records() {
    let _timing = Timing::new("s3_p4_modules_and_records");
    let temp = Temp::new();
    temp.write(
        "lib/data/box.gneiss",
        "(module data.box) (export Box) (define-record (Box a) [value : a]) (define (main x) x)",
    );
    let path = temp.write("app.gneiss", "(module app) (import data.box [Box]) (define (main args) (box-value (box-with-value 42 (Box 1))))");
    differential(&path, &[temp.0.join("lib")], Some(&[]));
}

macro_rules! stdlib_differentials {
    ($($test:ident => $module:literal => $tier:literal),+ $(,)?) => {
        const STDLIB_MODULES: &[(&str, &str)] = &[$(($tier, $module)),+];
        $(#[test]
        fn $test() {
            differential(
                &root().join(concat!($tier, "/gneiss/", $module, ".gneiss")),
                &[root().join("compiler"), root().join("tools"), root().join("stdlib")],
                None,
            );
        })+
    };
}
stdlib_differentials! {
    s3_p4_stdlib_option => "option" => "stdlib",
    s3_p4_stdlib_result => "result" => "stdlib",
    s3_p4_stdlib_list => "list" => "stdlib",
    s3_p4_stdlib_char => "char" => "stdlib",
    s3_p4_stdlib_int => "int" => "stdlib",
    s3_p4_stdlib_pair => "pair" => "stdlib",
    s3_p4_stdlib_ord => "ord" => "stdlib",
    s3_p4_stdlib_int_map => "int-map" => "stdlib",
    s3_p4_stdlib_str_map => "str-map" => "stdlib",
    s3_p4_stdlib_int_set => "int-set" => "stdlib",
    s3_p4_stdlib_str_set => "str-set" => "stdlib",
    s3_p4_stdlib_queue => "queue" => "stdlib",
    s3_p4_stdlib_map => "map" => "stdlib",
    s3_p4_stdlib_set => "set" => "stdlib",
    s3_p4_stdlib_heap => "heap" => "stdlib",
    s3_p4_stdlib_vec => "vec" => "stdlib",
    s3_p4_stdlib_str => "str" => "stdlib",
    s3_p4_stdlib_bytes => "bytes" => "stdlib",
    s3_p4_stdlib_span => "span" => "tools",
    s3_p4_stdlib_reader => "reader" => "tools",
    s3_p4_stdlib_fmt => "fmt" => "tools",
}

#[test]
fn s3_p4_stdlib_inventory_has_differential_coverage() {
    let actual: std::collections::BTreeSet<_> = ["stdlib", "tools", "compiler"]
        .into_iter()
        .flat_map(|tier| library::sources(&root().join(tier).join("gneiss")))
        .map(|path| path.strip_prefix(root()).unwrap().to_path_buf())
        .collect();
    let mut expected: std::collections::BTreeSet<_> = STDLIB_MODULES
        .iter()
        .map(|(tier, module)| PathBuf::from(format!("{tier}/gneiss/{module}.gneiss")))
        .chain([PathBuf::from("tools/gneiss/fmt-cli.gneiss")])
        .collect();
    // Compiler definitions are checked together by stage3_parser_sexp's seed
    // graph and compiled through three generations by bootstrap. Keep their
    // inventory explicit without duplicating the expensive fixed-point work.
    expected.extend(
        [
            "ast",
            "cli",
            "core",
            "diag",
            "exhaust",
            "expand",
            "hash",
            "infer",
            "parser",
            "prims",
            "resolve",
            "service",
            "sexp",
            "syntax",
            "uf",
            "core_finish",
            "definition_groups",
            "derive",
            "elaborators",
            "prelude_source",
            "records",
            "scc",
            "suggest",
            "type_format",
            "module_identity",
            "module_dependencies",
            "module_alloc",
            "module_rewrite",
            "module_sig",
            "modules",
            "module_capability",
            "module_checks",
            "module_functor",
            "module_instances",
            "module_interfaces",
            "builtin_instances",
            "resolve_struct",
        ]
        .map(|module| PathBuf::from(format!("compiler/gneiss/compiler/{module}.gneiss"))),
    );
    // Post-Stage-0 macro definitions cannot be compiled by the frozen Stage 0
    // seed; they are covered by `tests/box1_macros_unit.rs` (and Wave 1B tests).
    expected.insert(PathBuf::from("stdlib/gneiss/macros.gneiss"));
    // The parser library exports let-parse; stdlib_parse owns self-hosted coverage.
    expected.insert(PathBuf::from("stdlib/gneiss/parse.gneiss"));
    assert_eq!(
        actual, expected,
        "each library module needs differential coverage"
    );
}

#[test]
fn s3_p4_stdlib_formatter_executes() {
    let temp = Temp::new();
    let formatted = temp.write(
        "formatted.gneiss",
        "(module formatted)\n\n(define value 42)\n",
    );
    differential(
        &root().join("tools/gneiss/fmt-cli.gneiss"),
        &[
            root().join("compiler"),
            root().join("tools"),
            root().join("stdlib"),
        ],
        Some(&[formatted.display().to_string()]),
    );
}
#[test]
fn concurrency_abi_matches_seed() {
    let temp = Temp::new();
    let path = temp.write(
        "abi.gneiss",
        r#"(module abi)
        (define-type (Handles a) (Handles (Chan a) (Fiber a)))
        (define (start [s : Switch]) (fiber-fork s (fn [_] 42)))
        (define (wait [h : Fiber Int]) (fiber-await h))
        (define (choose [c : Chan Int]) (select [(Send c 1) (Recv c)]))
        (decl forward : Chan a -> a -> Result ChanError Unit)
        (define (forward c x) (chan-send c x))
        (define (copy [e : Env])
          (Env (env-clock e) (env-fs e) (env-net e) (env-stdin e) (env-stdout e)))
        (define (replace e) (env-with-clock (mock-clock 0) e))
        (define (now _) (with-env (fn [e] (clock-now-ms (env-clock e)))))
        (define (run _) (with-switch start))"#,
    );
    differential(&path, &[], None);
}

#[test]
fn s3_p4_polymorphism_scoped_annotations_and_dependencies() {
    let _timing = Timing::new("s3_p4_polymorphism_scoped_annotations_and_dependencies");
    let temp = Temp::new();
    for (index, source) in [
        "(define (main args) (let [(Pair [id : a -> a] n) (Pair (fn [[x : a]] x) 42)] (if (id true) (id n) 0)))",
        "(define (main args) (let [(Pair id other) (Pair (fn [x] x) (fn [y] y)) a (id true) b (id 42)] (if a (other b) 0)))",
        "(define (main args) (let [(Pair (Pair id n) flag) (Pair (Pair (fn [x] x) 42) true)] (if (id flag) (id n) 0)))",
        "(define (main args) (define first (id true)) (define second (id 42)) (define (id x) x) (if first second 0))",
        "(define [id : a -> a] (fn [[x : a]] x)) (define (main args) (if (id true) (id 42) 0))",
        "(define (main args) (let [[id : a -> a] (fn [[x : a]] x)] (if (id true) (id 42) 0)))",
        "(define (loop x n) (if (int= n 0) x (loop x (- n 1)))) (define (main args) (if (loop true 2) (loop 42 2) 0))",
        "(decl f : a -> Int -> a) (decl g : b -> Int -> b) (define (f x n) (if (int= n 0) x (g x (- n 1)))) (define (g x n) (if (int= n 0) x (f x (- n 1)))) (define (main args) (if (f true 3) (g 42 3) 0))",
        "(decl f : a -> b -> a) (define (f x y) (define (g [z : b]) x) (g y)) (define (main args) (f 42 true))",
        "(define-type Unused (Unused Int)) (define-record (Box a) [value : a]) (define answer 42) (define (id x) x) (define (constant x y) x) (define boxed (Box 7)) (define (unwrap b) (match b [(Box x) x])) (define read-int str->int) (define (discard s) (let [_ (str->int s)] 0)) (define alias boxed) (define combined (Pair (Some 1) (Box 2))) (define (main args) (let [_ (int-map-entries int-map-empty) _ (id [])] (unwrap alias)))",
    ].iter().enumerate() {
        let path = temp.write(&format!("case{index}.gneiss"), &format!("(module gneiss.case{index}) {source}"));
        differential(&path, &[], Some(&[]));
    }
}
fn diagnostic(source: &str) -> String {
    let mut vm = Vm::new(harness().clone());
    vm.initialize().unwrap();
    let f = vm.global(&DefId("harness.diagnostic".into())).unwrap();
    let input = vm.string(source);
    let Value::Heap(id) = vm.call(f, input).unwrap() else {
        panic!("expected diagnostic string")
    };
    let Object::String(text) = vm.heap.get(id) else {
        panic!("expected string")
    };
    text.clone()
}
#[test]
fn s3_n3_n4_diagnostic_reasons_and_exact_spans() {
    let _timing = Timing::new("s3_n3_n4_diagnostic_reasons_and_exact_spans");
    let mut cases: Vec<(String, &str)> = [
        (1, "rigid type variable"),
        (3, "non-exhaustive patterns"),
        (4, "refutable"),
        (5, "unreachable pattern clause"),
        (6, "Unit"),
        (8, "duplicate pattern variable"),
    ]
    .into_iter()
    .map(|(n, reason)| {
        (
            fs::read_to_string(root().join(format!("tests/fixtures/negative/n{n}.gneiss")))
                .unwrap(),
            reason,
        )
    })
    .collect();
    for (source, reason) in [
        (
            "(define (f x) (match x [true 1]))",
            "non-exhaustive patterns",
        ),
        (
            "(define (f x) (let [[y : a] x] y))",
            "annotation type variable escapes",
        ),
        (
            "(define (outer x) (let [[f : a -> a] (fn [y] x)] f))",
            "annotation type variable escapes",
        ),
        (
            "(define (outer x) (let [(Pair [f : a -> a] n) (Pair (fn [y] x) 1)] f))",
            "annotation type variable escapes",
        ),
        (
            "(define (id x) x) (define bad (id []))",
            "polymorphic binding requires a non-expansive value",
        ),
        (
            r#"(define ch (chan-make 0)) (define first (chan-send ch 1)) (define second (chan-send ch "x"))"#,
            "expected `Int`, got `String`",
        ),
        (
            "(decl ch : Chan a) (define ch (chan-make 0))",
            "polymorphic binding requires a non-expansive value",
        ),
        (
            "(define (id x) x) (decl bad : [a]) (define bad (id []))",
            "polymorphic binding requires a non-expansive value",
        ),
        (
            "(define (id x) x) (define (f _) (decl xs : [a]) (define xs (id [])) 0)",
            "polymorphic binding requires a non-expansive value",
        ),
        (
            "(define (id x) x) (define (f _) (let [xs (id []) a (vec-concat [1] xs) b (vec-concat [true] xs)] a))",
            "Bool",
        ),
        (
            "(define (id x) x) (define xs (id [])) (define a (vec-concat [1] xs)) (define b (vec-concat [true] xs))",
            "Bool",
        ),
        (
            "(define (id x) x) (define weak (id [])) (define alias weak) (define a (vec-concat [1] alias)) (define b (vec-concat [true] alias))",
            "Bool",
        ),
        (
            "(define (id x) x) (define weak (id [])) (define (get _) weak) (define a (vec-concat [1] (get ()))) (define b (vec-concat [true] (get ())))",
            "Bool",
        ),
        (
            "(define (id x) x) (define weak (id [])) (define (f _) (let [y weak weak 1 a (vec-concat [1] y) b (vec-concat [true] y)] a))",
            "Bool",
        ),
        (
            "(define (f x) (let [(Pair [id : a -> a] n) (Pair (fn [y] 42) 1)] id))",
            "rigid type variable",
        ),
        (
            "(decl f : a -> a) (decl g : b -> b) (define (f x) (g 1)) (define (g x) (f x))",
            "rigid",
        ),
        ("(define (f [x : a]) x)", "unbound annotation type variable"),
        (
            "(define (f [x : a unknown]) x)",
            "type variables cannot be applied",
        ),
        ("(define (f x x) x)", "duplicate function parameter"),
        ("(define (f x) (f [x]))", "infinite type (occurs check)"),
        ("(define (main args) true)", "cannot unify"),
    ] {
        cases.push((format!("(module gneiss.test) {source}"), reason));
    }
    let mut failures = Vec::new();
    for (source, reason) in cases {
        let expected = resolve::resolve_source(&source)
            .and_then(|p| infer::infer(&p))
            .unwrap_err();
        assert!(
            expected.message.contains(reason),
            "oracle: {expected}; wanted {reason}"
        );
        let actual = diagnostic(&source);
        let mut fields = actual.splitn(4, ':');
        let span = gneiss::span::Span {
            file_id: fields.next().unwrap().parse().unwrap(),
            start: fields.next().unwrap().parse().unwrap(),
            end: fields.next().unwrap().parse().unwrap(),
        };
        let message = fields.next().unwrap();
        if reason == "refutable" {
            assert!(
                message.contains("refutable pattern in let binding"),
                "{message}"
            );
        }
        if span != expected.span || !message.contains(reason) {
            failures.push(format!(
                "{source}: {message} at {span:?}; expected reason {reason:?} at {:?}",
                expected.span
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
#[test]
fn s3_n5_strict_cli_validation() {
    let _timing = Timing::new("s3_n5_strict_cli_validation");
    for (args, reason) in [
        (vec![], "usage:"),
        (vec!["check"], "missing entry file"),
        (vec!["emit-core"], "missing entry file"),
        (vec!["check", "--root"], "missing path argument"),
        (vec!["check", "-I"], "missing path argument"),
        (vec!["check", "--root", "-x"], "missing path argument"),
        (vec!["check", "-I", "-x"], "missing path argument"),
        (
            vec!["check", "file.gneiss", "extra"],
            "program arguments must follow",
        ),
        (
            vec!["emit-core", "file.gneiss", "--"],
            "program arguments must follow",
        ),
        (vec!["run"], "unknown command"),
        (vec!["check", "-x"], "unknown flag"),
    ] {
        let args: Vec<_> = args.iter().map(|s| s.to_string()).collect();
        let (exit, stdout, stderr) = cli(&args);
        assert_eq!(exit, 1, "{args:?}");
        assert!(stdout.is_empty());
        assert!(stderr.contains(reason), "{args:?}: {stderr}");
    }
    let temp = Temp::new();
    let missing = temp.0.join("absent.gneiss");
    let reason = fs::read_to_string(&missing).unwrap_err().to_string();
    for command in ["check", "emit-core"] {
        let (exit, stdout, stderr) = cli(&[command.into(), missing.display().to_string()]);
        assert_eq!(exit, 1);
        assert!(stdout.is_empty());
        assert_eq!(
            stderr,
            format!("file 0:0..0: {}: {reason}\n", missing.display())
        );
    }
}
#[test]
fn cli_reports_source_diagnostics_for_resolution_and_inference() {
    let _timing = Timing::new("cli_reports_source_diagnostics_for_resolution_and_inference");
    let temp = Temp::new();
    for (name, source, reason) in [
        (
            "broken",
            "(module broken) (define (main args) true)",
            "cannot unify",
        ),
        (
            "missing",
            "(module missing) (import absent.library [value]) (define (main args) value)",
            "absent.library",
        ),
    ] {
        let path = temp.write(&format!("{name}.gneiss"), source);
        let expected = resolve::load_with_roots(&path, &[])
            .and_then(|program| infer::infer(&program))
            .unwrap_err();
        let oracle_reason = if name == "missing" {
            "module file not found"
        } else {
            reason
        };
        assert!(expected.message.contains(oracle_reason), "{expected}");
        assert_eq!(expected.span.file_id, 0);
        let column = source[..expected.span.start as usize].chars().count();
        let width = source[expected.span.start as usize..expected.span.end as usize]
            .chars()
            .count()
            .max(1);
        for command in ["check", "emit-core"] {
            let (exit, stdout, stderr) = cli(&[command.into(), path.display().to_string()]);
            assert_eq!(exit, 1);
            assert!(stdout.is_empty());
            assert!(stderr.contains(reason), "{stderr}");
            if name == "broken" {
                let sources = [resolve::SourceFile {
                    path: path.clone(),
                    text: source.into(),
                }];
                assert_eq!(
                    stderr,
                    format!("{}\n", gneiss::diag::render_diagnostic(&expected, &sources))
                );
            } else {
                assert!(
                    stderr.starts_with(&format!("{}:1:{}: ", path.display(), column + 1)),
                    "{stderr}"
                );
                assert_eq!(
                    stderr.split_once('\n').unwrap().1,
                    format!("{source}\n{}{}\n", " ".repeat(column), "^".repeat(width))
                );
            }
        }
    }
}
#[test]
fn compiler_cli_subprocess_and_import_root() {
    let _timing = Timing::new("compiler_cli_subprocess_and_import_root");
    let fixture = root().join("tests/fixtures/positive/p3.gneiss");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_CACHE_DIR")
        .env("GNEISS_NO_CACHE", "1")
        .args(["run", "--frontend", "seed", "--root"])
        .arg(root().join("compiler"))
        .arg("--root")
        .arg(root().join("tools"))
        .arg("--root")
        .arg(root().join("stdlib"))
        .arg(root().join("compiler/gneiss/compiler/cli.gneiss"))
        .args(["--", "emit-core"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let core = sexp::parse_core(0, std::str::from_utf8(&output.stdout).unwrap()).unwrap();
    verify::verify(&core).unwrap();
    let temp = Temp::new();
    temp.write(
        "extra/data.gneiss",
        "(module data) (export main) (define (main value) value)",
    );
    let entry = temp.write(
        "entry.gneiss",
        "(module entry) (import data as data) (define (main args) (data.main 42))",
    );
    // An imported main is an ordinary polymorphic function. Only entry.main
    // receives the [String] -> Int entry-point restriction.
    differential(&entry, &[temp.0.join("extra")], Some(&[]));
    let (exit, stdout, stderr) = cli(&[
        "check".into(),
        "-I".into(),
        temp.0.join("extra").display().to_string(),
        entry.display().to_string(),
    ]);
    assert_eq!(exit, 0, "{stderr}");
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn functional_union_find_compresses_and_bounds_deep_type_frames() {
    let _timing = Timing::new("functional_union_find_compresses_and_bounds_deep_type_frames");
    let mut vm = Vm::new(harness().clone());
    vm.initialize().unwrap();
    let function = vm.global(&DefId("harness.uf-test".into())).unwrap();
    assert_eq!(vm.call(function, Value::Unit).unwrap(), Value::Bool(true));
    assert!(vm.max_frames < 100, "{} VM frames", vm.max_frames);
}

fn normalize_record_core(mut core: CoreProgram) -> CoreProgram {
    fn local(id: &mut LocalId, names: &mut BTreeMap<LocalId, LocalId>) {
        let next = LocalId(names.len() as u32);
        *id = *names.entry(*id).or_insert(next);
    }
    fn expr(value: &mut CoreExpr, names: &mut BTreeMap<LocalId, LocalId>) {
        match value {
            CoreExpr::Local { id, .. } => local(id, names),
            CoreExpr::Lam { param, body, .. } => {
                local(param, names);
                expr(body, names);
            }
            CoreExpr::App { func, arg, .. } => {
                expr(func, names);
                expr(arg, names);
            }
            CoreExpr::Let { id, rhs, body, .. } => {
                expr(rhs, names);
                local(id, names);
                expr(body, names);
            }
            CoreExpr::Case {
                scrutinee,
                arms,
                default,
                ..
            } => {
                expr(scrutinee, names);
                for arm in arms {
                    match arm {
                        CoreCaseArm::Ctor { binders, body, .. } => {
                            for (id, _) in binders {
                                local(id, names);
                            }
                            expr(body, names);
                        }
                        CoreCaseArm::Lit { body, .. } => expr(body, names),
                    }
                }
                if let Some(body) = default {
                    expr(body, names);
                }
            }
            CoreExpr::Lit { .. }
            | CoreExpr::Global { .. }
            | CoreExpr::Ctor { .. }
            | CoreExpr::Prim { .. } => {}
            other => panic!("unexpected expression in monomorphic record regression: {other:?}"),
        }
    }
    for def in &mut core.defs {
        assert!(
            def.scheme.vars.is_empty(),
            "record regression must remain monomorphic"
        );
        expr(&mut def.body, &mut BTreeMap::new());
    }
    core.defs.sort_by(|a, b| a.id.cmp(&b.id));
    core.types.sort_by_key(|ty| ty.id);
    core
}

#[test]
fn wide_record_helpers_keep_single_cases_and_runtime_parity() {
    let temp = Temp::new();
    let count = 16;
    let fields = (0..count)
        .map(|i| format!("[f{i} : Int]"))
        .collect::<Vec<_>>()
        .join(" ");
    let values = (0..count)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let source = format!("(module wide) (define-record Wide {fields}) (define (main _) (+ (wide-f0 (wide-with-f0 42 (Wide {values}))) (wide-f15 (Wide {values}))))");
    let path = temp.write("wide.gneiss", &source);
    let (exit, text, stderr) = cli(&["emit-core".into(), path.display().to_string()]);
    assert_eq!(exit, 0, "{stderr}");
    let actual = sexp::parse_core(0, &text).unwrap();
    verify::verify(&actual).unwrap();
    assert_eq!(text.matches("(case\n").count(), 2 * count);
    let expected = infer::infer(&resolve::load(&path).unwrap()).unwrap();
    assert_eq!(
        sexp::format_core(&expected).matches("(case\n").count(),
        2 * count
    );
    assert_eq!(
        normalize_record_core(actual.clone()),
        normalize_record_core(expected.clone())
    );
    for program in [&expected, &actual] {
        let mut vm = Vm::new(compile::compile(program).unwrap());
        assert_eq!(vm.run(&DefId("wide.main".into()), &[]).unwrap(), 57);
    }
}

// P2-6 compares every rich field, including all primary and secondary offsets.
#[test]
fn p2_diagnostic_fields_match_seed() {
    let _timing = Timing::new("p2_diagnostic_fields_match_seed");
    let mut vm = Vm::new(harness().clone());
    vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
    vm.initialize().unwrap();
    for forms in [
        "(define bad x)",
        "(define bad xs)",
        "(define bad io-prntln)",
        "(decl bad : Opion Int) (define bad None)",
        "(define (bad x) (match x [(Sme y) y]))",
        "(define (bad target) targt)",
        "(decl bad : Strng) (define bad 1)",
        "(define bad (if 23 1 2))",
        r#"(define bad (bytes-len "abc"))"#,
        r#"(define bad (str-byte-len (bytes-from-str "x")))"#,
        "(define bad (io-println 1))",
        "(define bad (+ 2 \"x\"))",
        "(define bad (io-println #\\a))",
        "(define bad (+ #\\a 0))",
        "(define bad (23 0))",
        "(define bad (+ 1 2 33))",
        "(define bad (fn [x] 42 x))",
        "(define bad (if true 123 false))",
        "(define bad [23 true])",
        "(define bad (match true [true 123] [false \"no\"]))",
        "(define bad (match 42 [true 0]))",
        "(decl bad : Bool) (define bad 42)",
        "(decl f : String -> Unit) (define (f x) ()) (define bad (f 23))",
        "(decl f : a -> a) (define (f x) 1)",
        "(define (f x) (x x))",
        "(define-fn incomplete [((Some x)) x])",
        "(define-fn incomplete [(None) 0] [((Some (Some x))) x])",
        "(define-fn incomplete [(true true) 0])",
    ] {
        let source = format!("(module gneiss.app) {forms}");
        let expected = resolve::resolve_source(&source)
            .and_then(|program| infer::infer(&program))
            .unwrap_err();
        let span = |s: gneiss::span::Span| format!("(span {} {} {})", s.file_id, s.start, s.end);
        let optional = |key: &str, value: &Option<String>| {
            value
                .as_ref()
                .map_or_else(String::new, |v| format!(" ({key} {v:?})"))
        };
        let notes = if expected.notes.is_empty() {
            String::new()
        } else {
            format!(
                " (notes ({}))",
                expected
                    .notes
                    .iter()
                    .map(|n| { format!("(note {} (label {:?}))", span(n.span), n.label) })
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
        let encoded = format!(
            "(diagnostic {} (message {:?}){}{}{}{})",
            span(expected.span),
            expected.message,
            optional("title", &expected.title),
            optional("label", &expected.label),
            notes,
            optional("hint", &expected.hint)
        );
        let function = vm.global(&DefId("harness.rich-diagnostic".into())).unwrap();
        let input = vm.string(&source);
        let Value::Heap(id) = vm.call(function, input).unwrap() else {
            panic!("expected string")
        };
        let Object::String(actual) = vm.heap.get(id) else {
            panic!("expected string")
        };
        assert_eq!(actual, &encoded, "{source}");
    }
}

fn service(request: &str) -> String {
    let mut vm = Vm::new(harness().clone());
    vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
    vm.initialize().unwrap();
    let function = vm
        .global(&DefId("gneiss.compiler.service.handle".into()))
        .unwrap();
    let argument = vm.string(request);
    let Value::Heap(id) = vm.call(function, argument).unwrap() else {
        panic!("service returned non-string")
    };
    let Object::String(output) = vm.heap.get(id) else {
        panic!("service returned non-string")
    };
    assert!(vm.stdout.is_empty());
    assert!(vm.stderr.is_empty());
    output.clone()
}

#[test]
fn p2_diagnostic_disambiguates_nominal_types() {
    let source = "(module z) (import a) (import b) (decl consume : a.Foo -> Int) (define (consume _) 0) (define result (consume b.B))";
    let sources = BTreeMap::from([
        ("a".into(), "(module a) (define-type Foo A)".into()),
        ("b".into(), "(module b) (define-type Foo B)".into()),
        ("z".into(), source.into()),
    ]);
    let expected = resolve::resolve_sources(&sources)
        .and_then(|p| infer::infer(&p))
        .unwrap_err();
    let mut vm = Vm::new(harness().clone());
    vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
    vm.initialize().unwrap();
    let function = vm.global(&DefId("harness.rich-nominal".into())).unwrap();
    let input = vm.string(source);
    let Value::Heap(id) = vm.call(function, input).unwrap() else {
        panic!("expected string")
    };
    let Object::String(actual) = vm.heap.get(id) else {
        panic!("expected string")
    };
    assert!(expected.message.contains("expected `a.Foo`, got `b.Foo`"));
    assert!(
        actual.contains(&format!("(message {:?})", expected.message)),
        "{actual}"
    );
    assert!(
        actual.contains(&format!(
            "(span {} {} {})",
            expected.span.file_id, expected.span.start, expected.span.end
        )),
        "{actual}"
    );
    assert!(actual.contains("(title \"TYPE MISMATCH\")"), "{actual}");
    let note = &expected.notes[0];
    assert!(
        actual.contains(&format!(
            "(note (span {} {} {}) (label {:?}))",
            note.span.file_id, note.span.start, note.span.end, note.label
        )),
        "{actual}"
    );
}

fn metadata_parts(node: &gneiss::syntax::lexer::Sexp) -> &[gneiss::syntax::lexer::Sexp] {
    let gneiss::syntax::lexer::SexpKind::List(_, children) = &node.kind else {
        panic!("expected list: {node:?}")
    };
    children
}
fn metadata_field<'a>(
    node: &'a gneiss::syntax::lexer::Sexp,
    name: &str,
) -> &'a gneiss::syntax::lexer::Sexp {
    metadata_parts(node)
        .iter()
        .skip(1)
        .find_map(|field| {
            let children = metadata_parts(field);
            (children[0].atom() == Some(name)).then(|| &children[1])
        })
        .unwrap_or_else(|| panic!("missing {name}: {node:?}"))
}
fn metadata_normalize(node: &gneiss::syntax::lexer::Sexp) -> String {
    use gneiss::syntax::lexer::SexpKind;
    match &node.kind {
        SexpKind::Atom(value) => value.clone(),
        SexpKind::Lit(value) => format!("{value:?}"),
        SexpKind::List(_, children) => format!(
            "({})",
            children
                .iter()
                .map(metadata_normalize)
                .collect::<Vec<_>>()
                .join(" ")
        ),
    }
}
fn metadata_expect(node: &gneiss::syntax::lexer::Sexp, expected: &str) {
    let parsed = gneiss::syntax::lexer::read(0, expected).unwrap();
    assert_eq!(
        metadata_normalize(node),
        metadata_normalize(&parsed[0]),
        "{expected}"
    );
}
fn metadata_span(span: gneiss::span::Span) -> String {
    format!("({} {} {})", span.file_id, span.start, span.end)
}
fn metadata_strings(values: impl IntoIterator<Item = String>) -> String {
    format!(
        "({})",
        values
            .into_iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    )
}
fn metadata_optional(value: Option<&str>) -> String {
    value.map_or_else(|| "(none)".into(), |s| format!("(some {s:?})"))
}

#[test]
fn p2_service_metadata_matches_seed_and_source_spans() {
    use gneiss::syntax::lexer::{self, Sexp, SexpKind};
    let _timing = Timing::new("p2_service_metadata_matches_seed_and_source_spans");
    let sources = BTreeMap::from([
        ("a.gneiss".to_owned(), r#"(module app)
(import model as m)
(export public f)
; declaration docs
(decl public : Int)
; definition wins
(define public 7)
; private docs
(define private 9)
(define literal """
; fake documentation inside a multiline string
""")
(define undocumented 0) ; trailing comment must not attach
(define trailing 1)
; separated docs

(define separated 2)
(define (f [value : m.Box])
  (let [(m.Box x) value]
    (match value [(m.Box _) ((fn [y] (+ x y)) 1)])))
(define-fn choose [((Some (Pair a b)) _) a] [(None z) z])
"#.replace("; definition wins\n", "; definition wins   \n")),
        ("z.gneiss".to_owned(), "(module model)\n(export Box)\n;; Box documentation\n(define-record Box [value : Int])\n".to_owned()),
    ]);
    let request = format!(
        "(compile-project (sources ({})))",
        sources
            .iter()
            .map(|(p, s)| format!("({p:?} {s:?})"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let output = service(&request);
    let response = lexer::read(0, &output).unwrap();
    let response = &response[0];
    assert_eq!(metadata_parts(response)[0].atom(), Some("ok"), "{output}");
    let core_node = metadata_field(response, "core");
    let core = sexp::parse_core(
        0,
        &output[core_node.span.start as usize..core_node.span.end as usize],
    )
    .unwrap();
    verify::verify(&core).unwrap();
    let mut resolved = resolve::resolve_sources(&sources).unwrap();
    prelude::curate(&mut resolved);
    let (modules, types) = gneiss::live::frontend::module_metadata(&resolved).unwrap();
    metadata_expect(metadata_field(response, "entry"), "\"\"");
    let source_items = resolved
        .sources
        .iter()
        .enumerate()
        .map(|(i, s)| format!("({i} {:?} {})", s.path.to_str().unwrap(), s.text.len()))
        .collect::<Vec<_>>()
        .join(" ");
    metadata_expect(
        metadata_field(response, "sources"),
        &format!("({source_items})"),
    );
    let actual_modules = metadata_parts(metadata_field(response, "modules"));
    assert_eq!(actual_modules.len(), modules.len());
    for actual in actual_modules {
        let SexpKind::Lit(Literal::String(name)) = &metadata_field(actual, "name").kind else {
            panic!("name")
        };
        let expected = &modules[name];
        metadata_expect(
            metadata_field(actual, "path"),
            &format!("{:?}", expected.path.as_ref().unwrap()),
        );
        metadata_expect(
            metadata_field(actual, "file-id"),
            &expected.file_id.to_string(),
        );
        metadata_expect(
            metadata_field(actual, "exports"),
            &metadata_strings(expected.exports.clone()),
        );
        let values = expected
            .values
            .iter()
            .map(|(name, value)| {
                let value = match value {
                    resolve::ValueRef::Global(id) => format!("(global {:?})", id.0),
                    resolve::ValueRef::Prim(op) => format!("(prim {:?})", op.0),
                    resolve::ValueRef::Ctor(id) => {
                        format!("(ctor \"{:016x}\" {})", id.ty.0, id.tag)
                    }
                };
                format!("({name:?} {value})")
            })
            .collect::<Vec<_>>()
            .join(" ");
        metadata_expect(metadata_field(actual, "values"), &format!("({values})"));
        let type_entries = expected
            .types
            .iter()
            .map(|(n, (id, arity))| format!("({n:?} (\"{:016x}\" {arity}))", id.0))
            .collect::<Vec<_>>()
            .join(" ");
        metadata_expect(
            metadata_field(actual, "types"),
            &format!("({type_entries})"),
        );
        let docs = expected
            .docs
            .iter()
            .map(|(name, doc)| format!("({name:?} {doc:?})"))
            .collect::<Vec<_>>()
            .join(" ");
        metadata_expect(metadata_field(actual, "docs"), &format!("({docs})"));
        let forms = expected
            .forms
            .iter()
            .map(|f| {
                format!(
                    "(form {:?} {} {})",
                    f.kind,
                    metadata_optional(f.name.as_deref()),
                    metadata_span(f.span)
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        metadata_expect(metadata_field(actual, "forms"), &format!("({forms})"));
    }
    let actual_types = metadata_parts(metadata_field(response, "type-metadata"));
    assert_eq!(actual_types.len(), types.len());
    for actual in actual_types {
        let SexpKind::Lit(Literal::String(id)) = &metadata_field(actual, "id").kind else {
            panic!("id")
        };
        let expected = &types[&TypeId(u64::from_str_radix(id, 16).unwrap())];
        metadata_expect(
            metadata_field(actual, "is-record"),
            if expected.is_record { "true" } else { "false" },
        );
        metadata_expect(
            metadata_field(actual, "doc"),
            &metadata_optional(expected.doc.as_deref()),
        );
        metadata_expect(
            metadata_field(actual, "record-fields"),
            &metadata_strings(expected.record_fields.clone()),
        );
        metadata_expect(
            metadata_field(actual, "module"),
            &format!("{:?}", expected.module),
        );
    }
    fn parameters(form: &Sexp, output: &mut Vec<String>) {
        if let SexpKind::List(_, children) = &form.kind {
            if let Some(head) = children.first().and_then(Sexp::atom) {
                if matches!(head, "fn" | "define" | "define-fn") {
                    if let Some(Sexp {
                        kind: SexpKind::List(_, params),
                        ..
                    }) = children.get(1)
                    {
                        let spans = params
                            .iter()
                            .skip(usize::from(head != "fn"))
                            .map(|p| metadata_span(p.span))
                            .collect::<Vec<_>>()
                            .join(" ");
                        output.push(format!("({} ({spans}))", metadata_span(form.span)));
                    }
                }
            }
            for child in children {
                parameters(child, output);
            }
        }
    }
    let mut params = vec![];
    for (id, source) in resolved.sources.iter().enumerate() {
        for form in lexer::read(id as u32, &source.text).unwrap() {
            parameters(&form, &mut params);
        }
    }
    metadata_expect(
        metadata_field(response, "param-spans"),
        &format!("({})", params.join(" ")),
    );
    metadata_check_patterns(response, &resolved);
}

fn metadata_check_patterns(response: &gneiss::syntax::lexer::Sexp, resolved: &resolve::Program) {
    use gneiss::syntax::ast::*;
    struct Oracle<'a> {
        scope: &'a resolve::ResolvedModule,
        text: &'a str,
        output: Vec<String>,
    }
    impl Oracle<'_> {
        fn pattern(
            &mut self,
            pattern: &Pattern,
            source: gneiss::span::Span,
            argument: Option<usize>,
            path: &[String],
        ) {
            let argument_text = argument.map_or_else(|| "(none)".into(), |i| format!("(some {i})"));
            match &pattern.kind {
                PatternKind::Ctor(name, children) => {
                    let resolve::ValueRef::Ctor(id) = self.scope.values[name] else {
                        panic!("constructor")
                    };
                    let start = pattern.span.start as usize;
                    let token_start = start
                        + self.text[start..pattern.span.end as usize]
                            .find(name)
                            .unwrap();
                    let token = gneiss::span::Span::new(
                        pattern.span.file_id,
                        token_start,
                        token_start + name.len(),
                    );
                    self.output.push(format!(
                        "(constructor {name:?} {} {} {argument_text} ({}) \"{:016x}\" {})",
                        metadata_span(token),
                        metadata_span(source),
                        path.join(" "),
                        id.ty.0,
                        id.tag
                    ));
                    for (index, child) in children.iter().enumerate() {
                        let mut path = path.to_vec();
                        path.push(format!("(ctor \"{:016x}\" {} {index})", id.ty.0, id.tag));
                        self.pattern(child, source, argument, &path);
                    }
                }
                PatternKind::Bind(name, _) => self.output.push(format!(
                    "(binder {name:?} {} {} {argument_text} ({}))",
                    metadata_span(pattern.span),
                    metadata_span(source),
                    path.join(" ")
                )),
                PatternKind::Wild => self.output.push(format!(
                    "(binder \"_\" {} {} {argument_text} ({}))",
                    metadata_span(pattern.span),
                    metadata_span(source),
                    path.join(" ")
                )),
                PatternKind::Lit(_) => {}
            }
        }
        fn body(&mut self, body: &Body) {
            for def in &body.defs {
                self.expr(&def.value);
            }
            for expr in &body.exprs {
                self.expr(expr);
            }
        }
        fn expr(&mut self, expr: &Expr) {
            match &expr.kind {
                ExprKind::Fn(_, body) => self.body(body),
                ExprKind::MatchFn(clauses) => {
                    for clause in clauses {
                        for (i, pattern) in clause.patterns.iter().enumerate() {
                            self.pattern(pattern, expr.span, Some(i), &[]);
                        }
                        self.body(&clause.body);
                    }
                }
                ExprKind::Match(value, clauses) => {
                    self.expr(value);
                    for clause in clauses {
                        self.pattern(&clause.pattern, value.span, None, &[]);
                        self.body(&clause.body);
                    }
                }
                ExprKind::Let(bindings, body) => {
                    for (pattern, value) in bindings {
                        self.pattern(pattern, value.span, None, &[]);
                        self.expr(value);
                    }
                    self.body(body);
                }
                ExprKind::Vec(items) | ExprKind::Pipeline(items) => {
                    for item in items {
                        self.expr(item);
                    }
                }
                ExprKind::App(a, b) => {
                    self.expr(a);
                    self.expr(b);
                }
                ExprKind::If(a, b, c) => {
                    self.expr(a);
                    self.expr(b);
                    self.expr(c);
                }
                ExprKind::Ascribe(value, _) => self.expr(value),
                ExprKind::Lit(_) | ExprKind::Var(_) => {}
            }
        }
    }
    let mut expected = vec![];
    for (id, source) in resolved.sources.iter().enumerate() {
        let ast = gneiss::syntax::parser::parse(id as u32, &source.text).unwrap();
        let scope = resolved
            .modules
            .iter()
            .find(|scope| scope.name == ast.name)
            .unwrap();
        let mut oracle = Oracle {
            scope,
            text: &source.text,
            output: vec![],
        };
        for def in &ast.defs {
            oracle.expr(&def.value);
        }
        expected.extend(oracle.output);
    }
    assert!(!expected.is_empty());
    metadata_expect(
        metadata_field(response, "pattern-binders"),
        &format!("({})", expected.join(" ")),
    );
}

fn service_list(node: &gneiss::syntax::lexer::Sexp) -> &[gneiss::syntax::lexer::Sexp] {
    match &node.kind {
        gneiss::syntax::lexer::SexpKind::List(_, children) => children,
        _ => panic!("expected list: {node:?}"),
    }
}
fn service_field<'a>(
    node: &'a gneiss::syntax::lexer::Sexp,
    name: &str,
) -> &'a gneiss::syntax::lexer::Sexp {
    service_list(node)
        .iter()
        .skip(1)
        .find_map(|field| {
            let children = service_list(field);
            (children[0].atom() == Some(name)).then(|| &children[1])
        })
        .unwrap_or_else(|| panic!("missing {name}: {node:?}"))
}
fn service_core(output: &str) -> CoreProgram {
    let forms = gneiss::syntax::lexer::read(0, output).unwrap();
    assert_eq!(service_list(&forms[0])[0].atom(), Some("ok"), "{output}");
    let span = service_field(&forms[0], "core").span;
    sexp::parse_core(0, &output[span.start as usize..span.end as usize]).unwrap()
}
fn core_parts(program: &CoreProgram) -> (String, BTreeMap<String, String>) {
    let text = sexp::format_core(program);
    let parsed = gneiss::syntax::lexer::read(0, &text).unwrap();
    let types = service_list(&parsed[0])
        .iter()
        .skip(1)
        .find(|p| service_list(p).first().and_then(|p| p.atom()) == Some("types"))
        .unwrap();
    let declarations = service_list(types)
        .iter()
        .skip(1)
        .map(|s| &text[s.span.start as usize..s.span.end as usize])
        .collect::<Vec<_>>()
        .join(" ");
    let defs = service_list(&parsed[0])
        .iter()
        .skip(1)
        .find(|p| service_list(p).first().and_then(|p| p.atom()) == Some("defs"))
        .unwrap();
    let schemes = program
        .defs
        .iter()
        .zip(service_list(defs).iter().skip(1))
        .map(|(def, node)| {
            let scheme = &service_list(node)[2];
            (
                def.id.0.clone(),
                text[scheme.span.start as usize..scheme.span.end as usize].to_owned(),
            )
        })
        .collect();
    (declarations, schemes)
}
#[test]
fn p2_service_eval_private_globals_roots_and_precise_failure() {
    let _timing = Timing::new("p2_service_eval_private_globals_roots_and_precise_failure");
    let project = BTreeMap::from([(
        "app.gneiss".into(),
        "(module app) (export public) (define hidden 40) (define public 0)".into(),
    )]);
    let seed = infer::infer(&resolve::resolve_sources(&project).unwrap()).unwrap();
    let (types, schemes) = core_parts(&seed);
    let globals = schemes
        .iter()
        .map(|(id, scheme)| format!("({id:?} {scheme})"))
        .collect::<Vec<_>>()
        .join(" ");
    let request = |expression: &str| {
        format!("(compile-eval (module \"app\") (expr {expression:?}) (file-id 7) (values ((\"hidden\" (global \"app.hidden\")) (\"+\" (prim \"+\")))) (types ()) (type-decls ({types})) (globals ({globals})) (roots ((\"retained\" (scheme [9001] (prim \"Int\"))))))")
    };
    let emitted = service(&request("(+ hidden retained)"));
    let fragment = service_core(&emitted);
    assert_eq!(fragment.defs.len(), 1);
    assert_eq!(fragment.defs[0].span.file_id, 7);
    let mut linked = seed.clone();
    linked.defs.push(CoreDef {
        id: DefId("$root.retained".into()),
        scheme: TypeScheme {
            vars: vec![TyVarId(9001)],
            body: CoreType::Prim(PrimType::Int),
        },
        body: CoreExpr::Lit {
            val: Literal::Int(2),
            span: Default::default(),
        },
        deps: vec![],
        span: Default::default(),
    });
    linked.defs.extend(fragment.defs);
    verify::verify(&linked).unwrap();
    let mut vm = Vm::new(compile::compile(&linked).unwrap());
    vm.initialize().unwrap();
    assert_eq!(vm.global(&DefId("app.$eval".into())), Some(Value::Int(42)));

    let bad = service(&request("(+ hidden true)"));
    let forms = gneiss::syntax::lexer::read(0, &bad).unwrap();
    assert_eq!(service_list(&forms[0])[0].atom(), Some("err"));
    let diagnostic = &service_list(&forms[0])[1];
    assert!(bad.contains("TYPE MISMATCH"), "{bad}");
    assert!(bad.contains("2nd argument"), "{bad}");
    metadata_expect(
        diagnostic,
        r#"(diagnostic (span 7 10 14) (message "The 2nd argument to `+` has the wrong type: expected `Int`, got `Bool`") (title "TYPE MISMATCH") (label "expected `Int`, got `Bool`"))"#,
    );
    // Diagnostic span is a flat field (span file start end).
    let span_field = service_list(diagnostic)
        .iter()
        .skip(1)
        .find(|n| service_list(n)[0].atom() == Some("span"))
        .unwrap();
    let actual = service_list(span_field)
        .iter()
        .skip(1)
        .map(|n| &bad[n.span.start as usize..n.span.end as usize])
        .collect::<Vec<_>>();
    assert_eq!(actual, ["7", "10", "14"]);
}

#[test]
fn p2_service_recovery_retains_siblings_and_resolution_subsets() {
    let _timing = Timing::new("p2_service_recovery_retains_siblings_and_resolution_subsets");
    let broken = "(module broken) (define good 42) (define bad (if 1 2 3)) (define dependent bad)";
    let sibling = "(module sibling) (define (id x) x)";
    let request = format!("(recover-project (sources ((\"a.gneiss\" {broken:?}) (\"z.gneiss\" {sibling:?}))) (fallback-schemes ((\"broken.bad\" (scheme [] (prim \"Int\"))) (\"broken.removed\" (scheme [] (prim \"Int\"))))))");
    let output = service(&request);
    let nodes = gneiss::syntax::lexer::read(0, &output).unwrap();
    assert_eq!(service_list(&nodes[0])[0].atom(), Some("recovery"));
    let schemes = service_field(&nodes[0], "schemes");
    let names = service_list(schemes)
        .iter()
        .map(|pair| {
            &output
                [service_list(pair)[0].span.start as usize..service_list(pair)[0].span.end as usize]
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["\"broken.bad\"", "\"broken.good\"", "\"sibling.id\""]
    );
    let failed = service_list(service_field(&nodes[0], "failed-defs"));
    assert_eq!(failed.len(), 2, "{output}");
    let error = &service_list(&failed[0])[1];
    let position = broken.find("(if 1").unwrap() + 4;
    let span_field = service_list(error)
        .iter()
        .skip(1)
        .find(|n| service_list(n)[0].atom() == Some("span"))
        .unwrap();
    let actual = service_list(span_field)
        .iter()
        .skip(1)
        .map(|n| &output[n.span.start as usize..n.span.end as usize])
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        [
            "0".to_owned(),
            position.to_string(),
            (position + 1).to_string()
        ]
    );
    assert!(
        output.contains("The condition of `if` must be `Bool`, got `Int`"),
        "{output}"
    );

    let missing = "(module broken) (import absent) (define lost 1)";
    let subset = service(&format!("(recover-project (sources ((\"a.gneiss\" {missing:?}) (\"z.gneiss\" {sibling:?}))) (fallback-schemes ()))"));
    let nodes = gneiss::syntax::lexer::read(0, &subset).unwrap();
    let schemes = service_list(service_field(&nodes[0], "schemes"));
    assert_eq!(schemes.len(), 1, "{subset}");
    let id = &service_list(&schemes[0])[0];
    assert_eq!(
        &subset[id.span.start as usize..id.span.end as usize],
        "\"sibling.id\""
    );
    assert_eq!(
        service_list(service_field(&nodes[0], "failed-defs")).len(),
        1
    );
    assert_eq!(service_list(service_field(&nodes[0], "errors")).len(), 1);
    assert!(subset.contains("module not found: absent"), "{subset}");
}

#[test]
fn p2_service_recovery_preserves_polymorphic_scc_schemes() {
    let _timing = Timing::new("p2_service_recovery_preserves_polymorphic_scc_schemes");
    // Each SCC starts a new infer-with-globals call. Reusing its predecessors'
    // quantified IDs would spuriously specialize these independently polymorphic functions.
    let poly = r#"(module gneiss.poly)
(export Box wrap unwrap carry fold-two use-fold)
(define-type (Box a) (Box a))
(define-type (Chain a) Empty (Link a (Chain a)))
(define (wrap x) (Box x))
(define (unwrap b) (match b [(Box x) x]))
(define (carry n chunk items)
  (match items
    [Empty (Link (Pair n chunk) Empty)]
    [(Link (Pair old-n old) rest)
      (if (int= n old-n)
        (carry (+ n n) (vec-concat old chunk) rest)
        (Link (Pair n chunk) items))]))
(define (fold-two f g init x) (g x (f x init)))
(define (use-fold x)
  (let [built (carry 1 [x] Empty)]
    (fold-two (fn [_ b] b) (fn [a _] (Box a)) built x)))"#;
    let app = "(module app) (import gneiss.poly as p) (define (ok x) (p.unwrap (p.use-fold x))) (decl bad : [p.Box Int] -> Int) (define (bad xs) (p.unwrap xs))";
    let good_app =
        "(module app) (import gneiss.poly as p) (define (ok x) (p.unwrap (p.use-fold x)))";
    let good_sources = BTreeMap::from([
        ("app".into(), good_app.into()),
        ("gneiss/poly.gneiss".into(), poly.into()),
    ]);
    let expected = infer::infer(&resolve::resolve_sources(&good_sources).unwrap()).unwrap();
    let bad_sources = BTreeMap::from([
        ("app".into(), app.into()),
        ("gneiss/poly.gneiss".into(), poly.into()),
    ]);
    let error = infer::infer(&resolve::resolve_sources(&bad_sources).unwrap()).unwrap_err();
    let output = service(&format!(
        "(recover-project (sources ((\"app\" {app:?}) (\"gneiss/poly.gneiss\" {poly:?}))) (fallback-schemes ()))"
    ));
    let nodes = gneiss::syntax::lexer::read(0, &output).unwrap();
    let response = &nodes[0];
    assert_eq!(service_list(response)[0].atom(), Some("recovery"));
    assert!(
        service_list(service_field(response, "errors")).is_empty(),
        "{output}"
    );
    let failed = service_list(service_field(response, "failed-defs"));
    assert_eq!(failed.len(), 1, "{output}");
    metadata_expect(&service_list(&failed[0])[0], "\"app.bad\"");
    let diagnostic = &service_list(&failed[0])[1];
    metadata_expect(
        service_field(diagnostic, "message"),
        &format!("{:?}", error.message),
    );
    metadata_expect(service_field(diagnostic, "title"), "\"TYPE MISMATCH\"");
    let span = service_list(diagnostic)
        .iter()
        .skip(1)
        .find(|field| service_list(field)[0].atom() == Some("span"))
        .unwrap();
    metadata_expect(
        span,
        &format!(
            "(span {} {} {})",
            error.span.file_id, error.span.start, error.span.end
        ),
    );
    let schemes = service_list(service_field(response, "schemes"));
    assert_eq!(schemes.len(), expected.defs.len(), "{output}");
    for pair in schemes {
        let pair = service_list(pair);
        let gneiss::syntax::lexer::SexpKind::Lit(Literal::String(name)) = &pair[0].kind else {
            panic!("definition id")
        };
        let expected = expected.defs.iter().find(|def| def.id.0 == *name).unwrap();
        let scheme = &output[pair[1].span.start as usize..pair[1].span.end as usize];
        // Reuse the canonical Core reader solely as a TypeScheme decoder. This
        // dummy definition is never verified, compiled, or executed.
        let decoded = sexp::parse_core(0, &format!(
            "(core-program (version 1) (types) (defs (def {name:?} {scheme} (deps) [0 0 0] (lit [0 0 0] ()))))"
        )).unwrap();
        let actual = decoded.defs.iter().find(|def| def.id.0 == *name).unwrap();
        assert_eq!(
            canonical(&actual.scheme),
            canonical(&expected.scheme),
            "{name}"
        );
    }
}

#[test]
fn p2_service_fresh_variables_reserve_all_supplied_ids() {
    let _timing = Timing::new("p2_service_fresh_variables_reserve_all_supplied_ids");
    // Each source of reservations is tested independently, including an unused
    // quantifier and a free variable absent from the value scope.
    for (globals, declarations, maximum) in [
        ("((\"unused\" (scheme [9001] (prim \"Int\"))))", "", 9001),
        ("((\"unused\" (scheme [] (var 12001))))", "", 12001),
        ("()", "(type \"8000000000000000\" \"app.Box\" [15001] [0 0 0] (ctor 0 \"Box\" [(var 15001)]))", 15001),
        // Field variables are scanned as well as parameters. An unbound field
        // is malformed external Core, but inference must still reserve its ID;
        // the permanent verifier remains responsible for rejecting the layout.
        ("()", "(type \"8000000000000000\" \"app.Bad\" [] [0 0 0] (ctor 0 \"Bad\" [(var 18001)]))", 18001),
    ] {
        let output = service(&format!("(compile-eval (module \"app\") (expr \"(fn [x] x)\") (file-id 4) (values ()) (types ()) (type-decls ({declarations})) (globals {globals}) (roots ()))"));
        let program = service_core(&output);
        let definition = program.defs.iter().find(|d| d.id.0 == "app.$eval").unwrap();
        assert_eq!(definition.scheme.vars.len(), 1);
        assert!(definition.scheme.vars[0].0 > maximum, "{output}");
        if maximum != 18001 { verify::verify(&program).unwrap(); }
    }
}

#[test]
fn p2_service_malformed_requests_return_precise_diagnostics() {
    let _timing = Timing::new("p2_service_malformed_requests_return_precise_diagnostics");
    for (request, reason, start, end) in [
        ("()", "expected service operation", 0, 2),
        ("(compile-project)", "missing request field: sources", 0, 17),
        ("(compile-project (sources 1))", "expected list", 26, 27),
        (
            "(compile-project (sources ()) (sources ()))",
            "duplicate request field",
            30,
            42,
        ),
    ] {
        let output = service(request);
        let parsed = gneiss::syntax::lexer::read(0, &output).unwrap();
        assert_eq!(service_list(&parsed[0])[0].atom(), Some("err"), "{output}");
        assert!(output.contains(reason), "{output}");
        let diagnostic = &service_list(&parsed[0])[1];
        let span = service_list(diagnostic)
            .iter()
            .skip(1)
            .find(|n| service_list(n)[0].atom() == Some("span"))
            .unwrap();
        let encoded = service_list(span)
            .iter()
            .skip(1)
            .map(|n| &output[n.span.start as usize..n.span.end as usize])
            .collect::<Vec<_>>();
        assert_eq!(
            encoded,
            ["0".to_owned(), start.to_string(), end.to_string()],
            "{request}"
        );
    }
}

#[test]
fn p2_diagnostic_suggestions_use_qualified_suffix_and_lexical_order() {
    let mut vm = Vm::new(harness().clone());
    vm.set_host_io(std::rc::Rc::new(gneiss::vm::host_io::SandboxHostIo));
    vm.initialize().unwrap();
    for expression in ["A", "(fn [x] (match x [AB 0]))"] {
        let source = format!("(module z) (import a) (import b) (define bad {expression})");
        let sources = BTreeMap::from([
            ("a".into(), "(module a) (define-type Foo A)".into()),
            ("b".into(), "(module b) (define-type Foo B)".into()),
            ("z".into(), source.clone()),
        ]);
        let expected = resolve::resolve_sources(&sources)
            .and_then(|p| infer::infer(&p))
            .unwrap_err();
        assert_eq!(expected.hint.as_deref(), Some("Did you mean `a.A`?"));
        let function = vm.global(&DefId("harness.rich-nominal".into())).unwrap();
        let input = vm.string(&source);
        let Value::Heap(id) = vm.call(function, input).unwrap() else {
            panic!("expected string")
        };
        let Object::String(actual) = vm.heap.get(id) else {
            panic!("expected string")
        };
        assert!(
            actual.contains(&format!("(hint {:?})", expected.hint.as_ref().unwrap())),
            "{actual}"
        );
        assert!(
            actual.contains(&format!("(message {:?})", expected.message)),
            "{actual}"
        );
        assert!(
            actual.contains(&format!(
                "(span {} {} {})",
                expected.span.file_id, expected.span.start, expected.span.end
            )),
            "{actual}"
        );
    }
}

// User ambient names must lower to the same raw Core primitives through both
// entry points, while specialized names require explicit module imports.
#[test]
fn curated_user_prelude_is_shared_by_cli_and_service() {
    let temp = Temp::new();
    let source = r#"(module app)
(define (main _)
  (let [xs (push 4 [1 2 3])
        ys (filter-map (fn [x] (if (int< x 3) None (Some x))) xs)]
    (if (and* (int= (len xs) 4)
              (int= (get 0 xs) 1)
              (match (get-opt 3 xs) [(Some x) (int= x 4)] [None false])
              (all? (fn [x] (int> x 0)) xs)
              (any? (int= 3) xs)
              (match (find (int= 2) xs) [(Some x) (int= x 2)] [None false])
              (int= (fold + 0 (map (+ 1) (filter (int< 1) ys))) 9))
      0 1)))"#;
    let path = temp.write("app.gneiss", source);
    let (exit, emitted, stderr) = cli(&["emit-core".into(), path.display().to_string()]);
    assert_eq!(exit, 0, "{stderr}");
    assert!(stderr.is_empty(), "{stderr}");
    let response = service(&format!(
        "(compile-project (sources (({:?} {source:?}))))",
        path.display().to_string()
    ));
    let nodes = gneiss::syntax::lexer::read(0, &response).unwrap();
    let core_node = metadata_field(&nodes[0], "core");
    let service_core = &response[core_node.span.start as usize..core_node.span.end as usize];
    for text in [&emitted, service_core] {
        let core = sexp::parse_core(0, text).unwrap();
        verify::verify(&core).unwrap();
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        assert_eq!(vm.run(&DefId("app.main".into()), &[]).unwrap(), 0);
    }
    for name in [
        "int-map-empty",
        "str-map-empty",
        "bytes-len",
        "bit-and",
        "vec-map",
        "str-byte-len",
        "str-byte-at",
        "str-concat",
        "str->chars",
        "chars->str",
        "str-slice-bytes",
        "str-index-of-byte",
    ] {
        let source = format!("(module app) (define bad {name})");
        let start = source.rfind(name).unwrap();
        let actual = diagnostic(&source);
        assert!(
            actual.starts_with(&format!("0:{start}:{}:", start + name.len())),
            "{actual}"
        );
        assert!(
            actual.contains(&format!("unknown value `{name}`")),
            "{actual}"
        );
    }
}

// One warm service crosses successive successful and broken edits. Every oracle
// owns a fresh VM, so it cannot accidentally consult the warm module cache.
#[test]
fn warm_module_compilation_matches_fresh_service_across_edits() {
    use gneiss::live::frontend::{CompiledProject, Frontend, SelfHostedFrontend};
    use gneiss::project::Sysroot;

    let started = Instant::now();
    let sysroot = Sysroot {
        stdlib: root().join("stdlib"),
        tools: Some(root().join("tools")),
        compiler: Some(root().join("compiler")),
    };
    let warm = SelfHostedFrontend::new(&sysroot, false).unwrap();
    let compare = |sources: &BTreeMap<String, String>, entry: &str| {
        let cold = SelfHostedFrontend::new(&sysroot, false).unwrap();
        let actual = warm.compile_entry(sources, entry);
        let expected = cold.compile_entry(sources, entry);
        match (actual, expected) {
            (Ok(actual), Ok(expected)) => {
                let CompiledProject {
                    core,
                    entry,
                    sources,
                    modules,
                    type_metadata,
                } = actual;
                assert_eq!(core, expected.core);
                assert_eq!(entry, expected.entry);
                // These metadata types intentionally do not expose PartialEq.
                // Debug includes every field, including forms, docs, parameter
                // spans, constructor paths, and the original source text.
                assert_eq!(format!("{sources:?}"), format!("{:?}", expected.sources));
                assert_eq!(format!("{modules:?}"), format!("{:?}", expected.modules));
                assert_eq!(
                    format!("{type_metadata:?}"),
                    format!("{:?}", expected.type_metadata)
                );
                None
            }
            (Err(actual), Err(expected)) => {
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
                let recovered = warm.recover_project(sources, &BTreeMap::new());
                let fresh = cold.recover_project(sources, &BTreeMap::new());
                assert_eq!(recovered.schemes, fresh.schemes);
                assert_eq!(recovered.types, fresh.types);
                assert_eq!(
                    format!("{:?}", recovered.failed_defs),
                    format!("{:?}", fresh.failed_defs)
                );
                assert_eq!(
                    format!("{:?}", recovered.errors),
                    format!("{:?}", fresh.errors)
                );
                Some(actual)
            }
            (actual, expected) => panic!("warm/cold mismatch: {actual:?} versus {expected:?}"),
        }
    };
    let mut sources = BTreeMap::from([
        ("base.gneiss".into(), "(module gneiss.cache.base)\n; A retained cell.\n(define-record Cell [value : Int])\n; Identity documentation.\n(define (id x) x)\n(define (value x) 1)".into()),
        ("leaf.gneiss".into(), "(module gneiss.cache.leaf)\n(import gneiss.cache.base as b)\n(define (read (b.Cell x)) (b.value x))\n(define (main args) 0)".into()),
        ("unrelated.gneiss".into(), "(module gneiss.cache.unrelated)\n(define (twice f x) (f (f x)))".into()),
    ]);
    assert!(compare(&sources, "").is_none());
    assert!(compare(&sources, "").is_none());
    // A body edit changes local/type-variable allocation before an unrelated
    // cached module, which must still retain byte-exact Core numbering.
    sources
        .get_mut("leaf.gneiss")
        .unwrap()
        .push_str("\n(define (extra x) (let [copy (fn [y] y)] (copy x)))");
    assert!(compare(&sources, "").is_none());
    sources
        .get_mut("base.gneiss")
        .unwrap()
        .push_str("\n(define (more f x y) (f x y))");
    assert!(compare(&sources, "").is_none());
    // Incompatible signature followed by caller repair.
    sources
        .get_mut("base.gneiss")
        .unwrap()
        .push_str("\n(decl value : Bool -> Int)");
    let error = compare(&sources, "").unwrap();
    assert!(
        error.message.contains("Bool") && error.message.contains("Int"),
        "{error:?}"
    );
    let leaf = &sources["leaf.gneiss"];
    assert_eq!(
        &leaf[error.span.start as usize..error.span.end as usize],
        "x"
    );
    assert_eq!(error.span.file_id, 1);
    *sources.get_mut("leaf.gneiss").unwrap() = leaf.replace("(b.value x)", "(b.value true)");
    assert!(compare(&sources, "").is_none());
    // Nominal layout change dirties importers even though their text is stable.
    let base = sources.get_mut("base.gneiss").unwrap();
    *base = base.replace("[value : Int]", "[value : Bool]");
    assert!(compare(&sources, "").is_none());
    // Sorted paths shift all FileIds, then removal shifts them back.
    sources.insert(
        "000.gneiss".into(),
        "(module gneiss.cache.first) (define first 0)".into(),
    );
    assert!(compare(&sources, "").is_none());
    sources.remove("000.gneiss");
    assert!(compare(&sources, "").is_none());
    // An unrelated declaration can increase the project's initial type-variable
    // allocator floor even for otherwise reusable modules.
    sources
        .get_mut("unrelated.gneiss")
        .unwrap()
        .push_str("\n(define-type (Extra a b c d) (Extra a b c d))");
    assert!(compare(&sources, "").is_none());
    // Entry status participates even when every source byte is unchanged.
    assert!(compare(&sources, "gneiss.cache.leaf").is_none());
    let leaf = sources.get_mut("leaf.gneiss").unwrap();
    *leaf = leaf.replace("(define (main args) 0)", "(define (main args) true)");
    assert!(compare(&sources, "").is_none());
    let error = compare(&sources, "gneiss.cache.leaf").unwrap();
    assert!(
        error.message.contains("Int") && error.message.contains("Bool"),
        "{error:?}"
    );
    assert_eq!(error.span.file_id, 1);
    let leaf = &sources["leaf.gneiss"];
    assert_eq!(
        &leaf[error.span.start as usize..error.span.end as usize],
        "(define (main args) true)"
    );
    assert!(compare(&sources, "").is_none());
    // A reader failure must leave the previous successful cache usable.
    let good = sources["leaf.gneiss"].clone();
    sources.get_mut("leaf.gneiss").unwrap().push_str("\n(");
    let error = compare(&sources, "").unwrap();
    assert!(error.message.contains("unclosed"), "{error:?}");
    assert_eq!(error.span.file_id, 1);
    let leaf = &sources["leaf.gneiss"];
    assert_eq!(
        error.span,
        gneiss::span::Span::new(1, leaf.len(), leaf.len())
    );
    sources.insert("leaf.gneiss".into(), good);
    assert!(compare(&sources, "").is_none());
    // Macro imports, changed expansion, and call-site diagnostic origins.
    sources.insert("macro.gneiss".into(), "(module gneiss.cache.macros)\n(export choose)\n(define-syntax choose (syntax-rules [] [(choose x) (if x 1 2)]))".into());
    sources.insert("leaf.gneiss".into(), "(module gneiss.cache.leaf)\n(import gneiss.cache.macros as m)\n(define chosen (m.choose true))".into());
    assert!(compare(&sources, "").is_none());
    // Expanded scopes include definition-site aliases from earlier modules.
    // A cached macro user must refresh unrelated nominal aliases as well.
    let base = sources.get_mut("base.gneiss").unwrap();
    *base = base.replace("[value : Bool]", "[value : Int]");
    assert!(compare(&sources, "").is_none());
    let macros = sources.get_mut("macro.gneiss").unwrap();
    *macros = macros.replace("(if x 1 2)", "(if x 3 4)");
    assert!(compare(&sources, "").is_none());
    let macros = sources.get_mut("macro.gneiss").unwrap();
    *macros = macros.replace("(if x 3 4)", "(if 1 x x)");
    let error = compare(&sources, "").unwrap();
    assert!(
        error.message.contains("condition") && error.message.contains("Int"),
        "{error:?}"
    );
    let macros = &sources["macro.gneiss"];
    let condition = macros.find("(if 1 x x)").unwrap() + 4;
    assert_eq!(
        error.span,
        gneiss::span::Span::new(2, condition, condition + 1)
    );
    let leaf = &sources["leaf.gneiss"];
    let call = leaf.find("(m.choose true)").unwrap();
    assert!(
        error
            .notes
            .iter()
            .any(|note| note.span
                == gneiss::span::Span::new(1, call, call + "(m.choose true)".len())),
        "macro call-site origin must survive: {error:?}"
    );
    let macros = sources.get_mut("macro.gneiss").unwrap();
    *macros = macros.replace("(if 1 x x)", "(if x 3 4)");
    assert!(compare(&sources, "").is_none());
    eprintln!(
        "warm module cache exact parity (fresh oracle per revision): {:?}",
        started.elapsed()
    );
}
