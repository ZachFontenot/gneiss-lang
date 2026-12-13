//! End-to-end ES module parity against the streaming bytecode VM.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Temp(PathBuf, Instant);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "p3b-js-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p, Instant::now())
    }
    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, text).unwrap();
        p
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        eprintln!(
            "{}: {:?}",
            std::thread::current().name().unwrap_or("test"),
            self.1.elapsed()
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cli(action: &str) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    c.env_remove("GNEISS_HOME").env_remove("GNEISS_LIB").args([
        action,
        "--frontend",
        "seed",
        "--sysroot",
        env!("CARGO_MANIFEST_DIR"),
    ]);
    c
}
fn bun() -> Command {
    let p = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".bun/bin/bun");
    Command::new(if p.is_file() { p } else { "bun".into() })
}
fn check(o: &Output) {
    assert!(
        o.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}
fn source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}
struct Program {
    dir: Temp,
    source: PathBuf,
    js: PathBuf,
}
impl Program {
    fn new(text: &str) -> Self {
        let dir = Temp::new();
        let source = dir.write("test.gneiss", text);
        let js = dir.0.join("app.mjs");
        let o = cli("build")
            .args(["--target", "js", "-o"])
            .arg(&js)
            .arg(&source)
            .output()
            .unwrap();
        check(&o);
        Self { dir, source, js }
    }
    fn compare(&self) -> Output {
        let vm = cli("run").arg(&self.source).output().unwrap();
        let js = bun().arg(&self.js).output().unwrap();
        assert_eq!(
            js.status.code(),
            vm.status.code(),
            "JS stderr={} VM stderr={}",
            String::from_utf8_lossy(&js.stderr),
            String::from_utf8_lossy(&vm.stderr)
        );
        assert_eq!(js.stdout, vm.stdout, "stdout");
        assert_eq!(js.stderr, vm.stderr, "stderr");
        vm
    }
    fn trap(&self, reason: &str, origin: &str) {
        let vm = self.compare();
        let err = String::from_utf8_lossy(&vm.stderr);
        assert_eq!(vm.status.code(), Some(1));
        assert!(err.contains(reason), "{err}");
        let src = fs::read_to_string(&self.source).unwrap();
        let start = src.find(origin).unwrap();
        let probe = self.dir.write("probe.mjs", "import {main,GneissTrap} from './app.mjs'; try { main(); throw Error('missing trap'); } catch(e) { if (!(e instanceof GneissTrap)) throw e; console.log(e.span.join(':')); }");
        let o = bun().arg(probe).output().unwrap();
        check(&o);
        assert_eq!(
            String::from_utf8(o.stdout).unwrap(),
            format!("0:{start}:{}\n", start + origin.len())
        );
    }
}
#[test]
fn browser_safe_pure_import() {
    let p = Program::new(&source("(+ (vec-len args) 41)"));
    let text = fs::read_to_string(&p.js).unwrap();
    assert!(!text
        .lines()
        .any(|l| l.trim_start().starts_with("import ") && l.contains("node:")));
    assert!(
        !text.contains("require("),
        "static or dynamic require in pure module"
    );
    let probe = p.dir.write("probe.mjs", "globalThis.process = undefined; const m = await import('./app.mjs'); if (m.main(['x']) !== 42n) throw Error('wrong result');");
    check(&bun().arg(probe).output().unwrap());
}
#[test]
fn million_mutual_tail_calls() {
    let p = Program::new("(module test)\n(decl even? : Int -> Int) (define (even? n) (if (int= n 0) 42 (odd? (- n 1))))\n(decl odd? : Int -> Int) (define (odd? n) (if (int= n 0) 0 (even? (- n 1))))\n(decl main : [String] -> Int) (define (main args) (even? 1000000))");
    assert_eq!(p.compare().status.code(), Some(42));
}
#[test]
fn dynamic_tail_apply_ping_pong() {
    let p = Program::new("(module test)\n(decl step : (Int -> Int) -> Int -> Int) (define (step f n) (f n))\n(decl left : Int -> Int) (define (left n) (if (int= n 0) 42 (step right (- n 1))))\n(decl right : Int -> Int) (define (right n) (if (int= n 0) 42 (step left (- n 1))))\n(decl main : [String] -> Int) (define (main args) (left 150000))");
    assert_eq!(p.compare().status.code(), Some(42));
}
#[test]
fn large_vec_fold() {
    let p = Program::new(&source(
        "(vec-fold (fn [a x] (+ a x)) 0 (vec-from-fn 50000 (fn [_] 0)))",
    ));
    assert_eq!(p.compare().status.code(), Some(0));
}
#[test]
fn nested_cases_and_non_tail_join_results() {
    let p = Program::new(
        r#"(module test)
      (define-type Tree Empty (Leaf Int) (Branch Tree Tree))
      (decl id : Int -> Int) (define (id x) x)
      (decl main : [String] -> Int)
      (define (main args)
        (let [n (match (Branch (Leaf -9223372036854775808) (Leaf 9223372036854775807))
                  [(Branch (Leaf x) (Leaf y)) (+ (match x [-9223372036854775808 (id 20)] [_ 0]) (match y [9223372036854775807 (id 22)] [_ 0]))]
                  [Empty 0] [_ 0])]
          (if (int= (match "é😀" ["é😀" (str-byte-len "é😀")] [_ 0]) 6) n 0)))"#,
    );
    assert_eq!(p.compare().status.code(), Some(42));
}
#[test]
fn traps_in_nested_branches_have_exact_span() {
    for (expr, reason) in [
        ("(/ 9 0)", "division by zero"),
        ("(+ 9223372036854775807 1)", "Int overflow"),
        ("(bit-shl 64 1)", "shift count out of range"),
        ("(vec-get 1 [4])", "vector index out of bounds"),
        ("(str-byte-at 6 \"é😀\")", "string byte index out of bounds"),
        (
            "(bytes-get 1 (bytes-singleton 7))",
            "bytes index out of bounds",
        ),
        ("(panic \"boom\")", "boom"),
    ] {
        let body = format!("(+ 1 (if true (match (Some 1) [(Some 1) {expr}] [_ 0]) 0))");
        Program::new(&source(&body)).trap(reason, expr);
    }
}
#[test]
fn cli_outputs_atomic_and_import_roots() {
    let dir = Temp::new();
    fs::create_dir(dir.0.join("lib")).unwrap();
    dir.write(
        "lib/dep.gneiss",
        "(module dep) (export answer) (decl answer : Int) (define answer 42)",
    );
    let src = dir.write(
        "test.gneiss",
        "(module test) (import dep) (decl main : [String] -> Int) (define (main args) dep.answer)",
    );
    let build = |out: Option<&str>| {
        let mut c = cli("build");
        c.current_dir(&dir.0)
            .args(["--target", "js", "-I"])
            .arg(dir.0.join("lib"));
        if let Some(path) = out {
            c.args(["-o", path]);
        }
        c.arg(&src).output().unwrap()
    };
    check(&build(None));
    let default = dir.0.join("test.mjs");
    let saved = fs::read(&default).unwrap();
    assert_eq!(
        bun().arg(&default).output().unwrap().status.code(),
        Some(42)
    );
    check(&build(Some("custom.mjs")));
    assert_eq!(
        bun()
            .arg(dir.0.join("custom.mjs"))
            .output()
            .unwrap()
            .status
            .code(),
        Some(42)
    );
    dir.write("test.gneiss", &source("(+ true 1)"));
    let bad = build(None);
    assert_eq!(bad.status.code(), Some(1));
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        err.contains("Int") && err.contains("Bool") && err.contains(":3:24"),
        "{err}"
    );
    assert_eq!(fs::read(default).unwrap(), saved);
}
