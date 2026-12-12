//! NB-P1..10 and NB-N1..6. `run` is the streaming Vm::run oracle.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gneiss-native-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(cmd: &str) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    c.env_remove("GNEISS_HOME").env_remove("GNEISS_LIB").args([
        cmd,
        "--frontend",
        "seed",
        "--sysroot",
        env!("CARGO_MANIFEST_DIR"),
        "-I",
        "compiler",
        "-I",
        "tools",
        "-I",
        "stdlib",
    ]);
    c
}
fn stderr(o: &Output) -> &str {
    std::str::from_utf8(&o.stderr).unwrap()
}

struct Binary<'a> {
    source: &'a Path,
    exe: PathBuf,
    _dir: Temp,
}
impl<'a> Binary<'a> {
    fn build(source: &'a Path) -> Self {
        let dir = Temp::new();
        let exe = dir.0.join("program");
        let start = Instant::now();
        let build = cli("build")
            .args(["--target", "native", "-o"])
            .arg(&exe)
            .arg(source)
            .output()
            .unwrap();
        eprintln!("{} build {:?}", source.display(), start.elapsed());
        assert!(build.status.success(), "{}", stderr(&build));
        assert!(
            build.stdout.is_empty() && build.stderr.is_empty(),
            "{}",
            stderr(&build)
        );
        Self {
            source,
            exe,
            _dir: dir,
        }
    }
    fn compare(&self, args: &[&str], trap: Option<(&str, &str)>) -> (Output, u64) {
        let start = Instant::now();
        let vm = cli("run")
            .arg(self.source)
            .arg("--")
            .args(args)
            .output()
            .unwrap();
        let vm_time = start.elapsed();
        let start = Instant::now();
        let native = Command::new(&self.exe)
            .env("GNEISS_RT_STATS", "1")
            .args(args)
            .output()
            .unwrap();
        eprintln!(
            "{} VM {vm_time:?} native {:?}",
            self.source.display(),
            start.elapsed()
        );
        assert!(vm.status.code().is_some(), "{}", stderr(&vm));
        assert_eq!(
            native.status.code(),
            vm.status.code(),
            "native: {} VM: {}",
            stderr(&native),
            stderr(&vm)
        );
        assert_eq!(native.stdout, vm.stdout);
        let mut err = stderr(&native)
            .strip_suffix(" live_allocs=0\n")
            .unwrap_or_else(|| panic!("{}", stderr(&native)));
        let (rest, hits) = err.rsplit_once("reuse_hits=").unwrap();
        err = rest;
        if let Some((reason, origin)) = trap {
            assert_eq!(vm.status.code(), Some(1));
            assert!(stderr(&vm).contains(reason), "{}", stderr(&vm));
            let source = fs::read_to_string(self.source).unwrap();
            let offset = source.rfind(origin).unwrap();
            let expected = format!("trap_span=0:{offset}..{}\n", offset + origin.len());
            err = err
                .strip_suffix(&expected)
                .unwrap_or_else(|| panic!("expected {expected} in {err}"));
        } else {
            assert!(!stderr(&vm).contains("RUNTIME TRAP"), "{}", stderr(&vm));
        }
        assert_eq!(err.as_bytes(), vm.stderr, "{err} vs {}", stderr(&vm));
        (vm, hits.parse().unwrap())
    }
}
fn run(source: &str) -> (Output, u64) {
    let dir = Temp::new();
    let path = dir.write("test.gneiss", source);
    Binary::build(&path).compare(&[], None)
}
fn main_source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}
fn trap(body: &str, reason: &str, origin: &str) {
    let dir = Temp::new();
    let path = dir.write("test.gneiss", &main_source(body));
    Binary::build(&path).compare(&[], Some((reason, origin)));
}

#[test]
fn nb_p1_conformance() {
    for (n, code) in [(1, 11), (2, 42), (3, 31), (4, 0), (5, 12), (6, 8)] {
        let path = format!("tests/fixtures/positive/p{n}.gneiss");
        let (vm, _) = Binary::build(Path::new(&path)).compare(&[], None);
        assert_eq!(vm.status.code(), Some(code));
    }
    run(&main_source(
        "(match (Some (Some 9)) [(Some (Some n)) n] [_ 0])",
    ));
}
#[test]
fn nb_p2_mutual_tail_calls() {
    let (vm, _) = run("(module test)
        (decl even? : Int -> Int -> Int)
        (define (even? n a) (if (int= n 0) a (odd? (- n 1) a)))
        (decl odd? : Int -> Int -> Int)
        (define (odd? n a) (if (int= n 0) 0 (even? (- n 1) a)))
        (decl main : [String] -> Int)
        (define (main args) (even? 1000000 42))");
    assert_eq!(vm.status.code(), Some(42));
}
#[test]
fn nb_p3_paps_and_recursive_env() {
    run(r#"(module test)
        (decl make : String -> Int -> String)
        (define (make x)
          (define (a n) (if (int= n 0) x (b (- n 1))))
          (define (b n) (if (int= n 0) "" (a (- n 1))))
          a)
        (decl main : [String] -> Int)
        (define (main args)
          (let [f (str-concat "prefix") g (make "x")]
            (io-println (f (make "y" 4)))
            (str-byte-len (g 6))))"#);
}
#[test]
fn nb_p4_integer_boundaries() {
    run(&main_source(
        "(vec-fold (fn [_ x] (io-println (int->str x))) ()
        [-9223372036854775808 9223372036854775807 2305843009213693952 -2305843009213693952
         4611686018427387904 -4611686018427387904 (bit-shl 63 1) (bit-shr 3 -64)
         (bit-ushr 1 -1) (bit-not 0) (bit-xor 42 (bit-or 1 (bit-and 2 3)))]) 0",
    ));
}
#[test]
fn nb_p5_utf8_and_bytes() {
    run(&main_source(&format!(
        r#"(let [s "é😀" b (bytes-from-str "{}")]
        (io-println (str-slice-bytes 2 6 s))
        (vec-fold (fn [_ n] (let [v (bytes-slice 1 n b)]
          (io-println (int->str (bytes-len (bytes-compact v)))))) () [1 257 258 513 2049])
        (str-byte-at 1 s))"#,
        "x".repeat(8192)
    )));
}
#[test]
fn nb_p6_vec_builder_and_callbacks() {
    run(r#"(module test)
        (import gneiss.vec as v)
        (decl main : [String] -> Int)
        (define (main args)
          (let [xs (v.builder-finish (v.builder-push-all (vec-from-fn 8 (fn [i] i)) v.builder-empty))
                ys (vec-filter (int< 1) (vec-map (+ 1) xs))
                zs (vec-filter-map (fn [x] (if (int< x 6) (Some x) None)) ys)]
            (if (and (vec-all? (int< 0) zs) (vec-any? (int= 5) zs))
              (match (vec-find (int= 3) zs) [(Some n) (vec-fold + n zs)] [None 0]) 0)))"#);
}
#[test]
fn nb_p7_persistent_maps() {
    let (_, hits) = run(&main_source(
        r#"(let [
        a (int-map-insert 2 "old" int-map-empty)
        b (int-map-insert 2 "new" a)
        c (int-map-remove 3 (int-map-insert 3 "x" b))
        s (str-map-insert "a" 1 str-map-empty)
        t (str-map-insert "a" 2 s)
        u (str-map-remove "b" (str-map-insert "b" 3 t))]
        (io-println (match (int-map-get 2 a) [(Some x) x] [None "missing"]))
        (io-println (match (int-map-get 2 c) [(Some x) x] [None "missing"]))
        (+ (match (str-map-get "a" s) [(Some x) x] [None 0])
           (match (str-map-get "a" u) [(Some x) x] [None 0])))"#,
    ));
    assert!(hits > 0);
}
#[test]
fn nb_p8_initializers_io_args_and_exit() {
    let dir = Temp::new();
    dir.write(
        "dep.gneiss",
        r#"(module dep) (export value)
        (decl value : String) (define value (let [_ (io-print "first")] "file"))"#,
    );
    let path = dir.write(
        "test.gneiss",
        r#"(module test) (import dep)
        (decl value : String) (define value (mark dep.value))
        (decl mark : String -> String) (define (mark x) (io-println "second") x)
        (decl main : [String] -> Int)
        (define (main args)
          (let [p (vec-get 0 args) _ (io-write-file p value)]
            (io-eprintln (match (io-read-file p) [(Ok s) s] [(Err e) e]))
            (match (str->int (vec-get 1 args)) [(Some n) n] [None 0])))"#,
    );
    let binary = Binary::build(&path);
    for (n, code) in [("0", 0), ("255", 255), ("256", 1), ("-1", 1)] {
        let (vm, _) = binary.compare(&[dir.0.join("file").to_str().unwrap(), n], None);
        assert_eq!(vm.status.code(), Some(code));
        assert_eq!(vm.stdout, b"firstsecond\n");
        assert_eq!(vm.stderr, b"file\n");
    }
}
#[test]
fn nb_p9_reuse_and_trap_unwind() {
    let dir = Temp::new();
    let path = dir.write(
        "test.gneiss",
        r#"(module test)
        (define-type List Nil (Cons Int List))
        (decl bump : List -> List)
        (define (bump xs)
          (match xs [Nil Nil] [(Cons x rest) (Cons (if (int= x 0) (/ x 0) (+ 1 x)) (bump rest))]))
        (decl main : [String] -> Int)
        (define (main args)
          (let [first (bump (Cons 3 (Cons 4 Nil)))
                second (bump (Cons 9223372036854775806 (Cons (vec-len args) first)))]
            (match second [(Cons _ (Cons x _)) x] [_ 0])))"#,
    );
    let binary = Binary::build(&path);
    assert!(binary.compare(&["ok"], None).1 > 0);
    assert!(binary.compare(&[], Some(("division by zero", "(/ x 0)"))).1 > 0);
    let (_, hits) = run("(module test)
        (define-type Tree (Leaf Int) (Fork Tree Tree))
        (decl mirror : Tree -> Tree)
        (define (mirror t) (match t [(Leaf n) (Leaf n)] [(Fork l r) (Fork (mirror r) (mirror l))]))
        (decl main : [String] -> Int)
        (define (main args)
          (match (mirror (Fork (Leaf 9223372036854775807) (Leaf 42)))
            [(Fork (Leaf x) _) x] [_ 0]))");
    assert!(hits > 0);
}
#[test]
fn nb_p10_native_toolchain() {
    let fmt = "tools/gneiss/fmt-cli.gneiss";
    let (formatted, _) =
        Binary::build(Path::new(fmt)).compare(&["tests/fixtures/positive/p5.gneiss"], None);
    assert!(formatted.status.success() && !formatted.stdout.is_empty());
    let (core, _) = Binary::build(Path::new("compiler/gneiss/compiler/cli.gneiss")).compare(
        &["emit-core", "--root", "tools", "--root", "stdlib", fmt],
        None,
    );
    assert!(core.status.success(), "{}", stderr(&core));
    let program =
        gneiss::core::sexp::parse_core(0, std::str::from_utf8(&core.stdout).unwrap()).unwrap();
    gneiss::core::verify::verify(&program).unwrap();
}

#[test]
fn nb_n1_div_mod_and_saturation() {
    for (body, origin) in [
        ("(define (f x) (/ x 0)) (f 9)", "(/ x 0)"),
        ("(define (f x) (mod x 0)) (f 9)", "(mod x 0)"),
        (
            "(let [v [\"live\"]] (+ (if true (/ 9 0) 3) (vec-len v)))",
            "(/ 9 0)",
        ),
        (
            "(let [v [\"live\"]] (+ (mod 8 0) (vec-len v)))",
            "(mod 8 0)",
        ),
        ("(let [f (/ 9)] (f 0))", "(f 0)"),
    ] {
        trap(body, "division by zero", origin);
    }
    let dir = Temp::new();
    let path = dir.write(
        "test.gneiss",
        r#"(module test)
        (decl text : String) (define text "owned")
        (decl bad : Int) (define bad (/ (str-byte-len text) 0))
        (decl main : [String] -> Int) (define (main args) bad)"#,
    );
    Binary::build(&path).compare(&[], Some(("division by zero", "(/ (str-byte-len text) 0)")));
}
#[test]
fn nb_n2_overflow() {
    let expr = "(+ 9223372036854775807 1)";
    trap(expr, "Int overflow", expr);
}
#[test]
fn nb_n3_bounds_and_shifts() {
    for (expr, reason) in [
        ("(vec-get 1 [3])", "vector index out of bounds"),
        (
            "(bytes-get 1 (bytes-singleton 42))",
            "bytes index out of bounds",
        ),
        ("(bit-shl -1 3)", "shift count out of range"),
        ("(bit-ushr 64 3)", "shift count out of range"),
    ] {
        trap(expr, reason, expr);
    }
}
#[test]
fn nb_n4_unicode() {
    let expr = "(str-slice-bytes 1 2 \"é\")";
    trap(
        &format!("(str-byte-len {expr})"),
        "slice boundary is not a UTF-8 character boundary",
        expr,
    );
    // The primitive reports invalid scalars as None, not a VM trap.
    assert_eq!(
        run(&main_source(
            "(match (int->char 55296) [None 42] [(Some _) 0])"
        ))
        .0
        .status
        .code(),
        Some(42)
    );
}
#[test]
fn nb_n5_callback_traps() {
    trap(
        "(vec-len (vec-map (fn [x] (int->str (/ 8 x))) [2 0 4]))",
        "division by zero",
        "(/ 8 x)",
    );
    trap(
        "(vec-fold (fn [a x] (/ a x)) 9223372036854775807 [2 0 4])",
        "division by zero",
        "(/ a x)",
    );
}
#[test]
fn nb_n6_build_errors() {
    let dir = Temp::new();
    let output = dir.0.join("out");
    let bad = dir.write("test.gneiss", &main_source("(+ true 1)"));
    for (args, reason) in [
        (
            vec!["--target", "wasm"],
            "unknown target \"wasm\"; expected native or js",
        ),
        (vec!["--target", "js"], "JS backend is not yet implemented"),
        (
            vec!["--target", "native", "--target", "native"],
            "duplicate --target option",
        ),
        (vec!["-o", "other"], "duplicate -o option"),
        (vec!["absent.gneiss"], "absent.gneiss"),
        (vec![], "missing entry file"),
    ] {
        let o = cli("build")
            .current_dir(&dir.0)
            .arg("-o")
            .arg(&output)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(1));
        assert!(stderr(&o).contains(reason), "{}", stderr(&o));
        assert!(!output.exists());
    }
    let o = cli("build")
        .arg("-o")
        .arg(&output)
        .arg(&bad)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(
        stderr(&o).contains("Int") && stderr(&o).contains("Bool") && stderr(&o).contains(":3:24"),
        "{}",
        stderr(&o)
    );
    assert!(!output.exists());
    let valid = dir.write("test.gneiss", &main_source("0"));
    fs::create_dir(&output).unwrap();
    let o = cli("build")
        .arg("-o")
        .arg(&output)
        .arg(valid)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains(output.to_str().unwrap()));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn nb_n6_link_failure_preserves_previous_binary() {
    let dir = Temp::new();
    let source = dir.write("test.gneiss", &main_source("0"));
    let output = dir.write("program", "previous");
    std::os::unix::fs::symlink("/usr/bin/false", dir.0.join("cc")).unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let paths = std::iter::once(dir.0.clone()).chain(std::env::split_paths(&path));
    let o = cli("build")
        .env("PATH", std::env::join_paths(paths).unwrap())
        .arg("-o")
        .arg(&output)
        .arg(source)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("native link failed"), "{}", stderr(&o));
    assert_eq!(fs::read_to_string(output).unwrap(), "previous");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 3);
}
