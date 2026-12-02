#[path = "support/library.rs"]
mod library;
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
(import gneiss.compiler.uf as uf)
(import gneiss.compiler.core as core)
(import gneiss.compiler.resolve as resolve)
(import gneiss.compiler.infer as infer)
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
    [(Err error) (encode error)] [(Ok _) "unexpected success"])])))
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
    for n in 1..=6 {
        differential(
            &root().join(format!("tests/fixtures/positive/p{n}.gneiss")),
            &[],
            Some(&[]),
        );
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
            "ast", "cli", "core", "exhaust", "hash", "infer", "parser", "prims", "resolve", "sexp",
            "uf",
        ]
        .map(|module| PathBuf::from(format!("compiler/gneiss/compiler/{module}.gneiss"))),
    );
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
        let path = temp.write(&format!("case{index}.gneiss"), &format!("(module case{index}) {source}"));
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
        cases.push((format!("(module test) {source}"), reason));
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
#[test]
fn compiler_cli_subprocess_and_import_root() {
    let _timing = Timing::new("compiler_cli_subprocess_and_import_root");
    let fixture = root().join("tests/fixtures/positive/p3.gneiss");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args(["run", "--root"])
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
