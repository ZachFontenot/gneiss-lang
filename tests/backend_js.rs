//! Differential oracle: `gneiss run` uses Vm::run with streaming host I/O.
use gneiss::{
    backend::{js, lower::lower_program},
    core::ir::DefId,
    resolve,
    types::infer,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct Temp(PathBuf, Instant);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-js-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path, Instant::now())
    }
    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, text).unwrap();
        path
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
        eprintln!(
            "{} {:?}",
            std::thread::current().name().unwrap(),
            self.1.elapsed()
        );
    }
}
fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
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
fn success(o: Output) -> Output {
    assert!(o.status.success(), "{}", stderr(&o));
    o
}
fn main_source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}
struct Module {
    dir: Temp,
    source: PathBuf,
    script: PathBuf,
}
impl Module {
    fn new(text: &str) -> Self {
        let dir = Temp::new();
        let source = dir.write("test.gneiss", text);
        Self::build(dir, source)
    }
    fn build(dir: Temp, source: PathBuf) -> Self {
        let script = dir.0.join("app.mjs");
        let build = success(
            cli("build")
                .args(["--target", "js", "-o"])
                .arg(&script)
                .arg(&source)
                .output()
                .unwrap(),
        );
        assert!(
            build.stdout.is_empty() && build.stderr.is_empty(),
            "{}",
            stderr(&build)
        );
        Self {
            dir,
            source,
            script,
        }
    }
    fn compare(&self, args: &[&str], trap: Option<(&str, &str)>) -> Output {
        let input = self.dir.write("stdin", "é😀\r\nlast");
        let vm = cli("run")
            .arg(&self.source)
            .arg("--")
            .args(args)
            .stdin(Stdio::from(fs::File::open(&input).unwrap()))
            .output()
            .unwrap();
        let js = bun()
            .arg("run")
            .arg(&self.script)
            .arg("--")
            .args(args)
            .stdin(Stdio::from(fs::File::open(&input).unwrap()))
            .output()
            .unwrap();
        assert!(vm.status.code().is_some(), "{}", stderr(&vm));
        assert_eq!(
            js.status.code(),
            vm.status.code(),
            "JS: {} VM: {}",
            stderr(&js),
            stderr(&vm)
        );
        assert_eq!(stderr(&js), stderr(&vm));
        assert_eq!(js.stdout, vm.stdout);
        if let Some((reason, origin)) = trap {
            assert_eq!(vm.status.code(), Some(1));
            assert!(
                stderr(&vm).contains("RUNTIME TRAP") && stderr(&vm).contains(reason),
                "{}",
                stderr(&vm)
            );
            let src = fs::read_to_string(&self.source).unwrap();
            let start = src.rfind(origin).unwrap();
            let probe = self.dir.write(
                "probe.mjs",
                r#"
                import {main,GneissTrap} from "./app.mjs";
                try { main(); } catch (e) {
                  if (!(e instanceof GneissTrap)) throw e;
                  console.log(e.span.join(":"));
                }"#,
            );
            let span = success(bun().arg(probe).output().unwrap());
            assert_eq!(
                String::from_utf8(span.stdout).unwrap(),
                format!("0:{start}:{}\n", start + origin.len())
            );
        } else {
            assert!(!stderr(&vm).contains("RUNTIME TRAP"), "{}", stderr(&vm));
        }
        vm
    }
}
fn run(body: &str) -> Output {
    Module::new(&main_source(body)).compare(&[], None)
}
fn trap(body: &str, reason: &str, origin: &str) {
    Module::new(&main_source(body)).compare(&[], Some((reason, origin)));
}

#[test]
fn conformance_and_nested_matches() {
    for (n, code) in [(1, 11), (2, 42), (3, 31), (4, 0), (5, 12), (6, 8)] {
        let path = format!("tests/fixtures/positive/p{n}.gneiss");
        let vm = Module::build(Temp::new(), path.into()).compare(&[], None);
        assert_eq!(vm.status.code(), Some(code));
    }
    let o = run(r#"(+ 1 (match (Some (Some "😀")) [(Some (Some "😀")) 41] [_ 0]))"#);
    assert_eq!(o.status.code(), Some(42));
}
#[test]
fn million_direct_and_dynamic_tail_calls() {
    let o = Module::new(
        "(module test)
        (decl even? : Int -> Int -> Int)
        (define (even? n a) (if (int= n 0) a (odd? (- n 1) a)))
        (decl odd? : Int -> Int -> Int)
        (define (odd? n a) (if (int= n 0) 0 (even? (- n 1) a)))
        (decl step : (Int -> Int) -> Int -> Int)
        (define (step f n) (f n))
        (decl loop : Int -> Int)
        (define (loop n) (if (int= n 0) 42 (step loop (- n 1))))
        (decl main : [String] -> Int)
        (define (main args) (even? 1000000 (loop 100000)))",
    )
    .compare(&[], None);
    assert_eq!(o.status.code(), Some(42));
}
#[test]
fn captured_siblings_and_partial_application() {
    let o = Module::new(
        r#"(module test)
        (decl make : String -> Int -> String)
        (define (make x)
          (define (a n) (if (int= n 0) x (b (- n 1))))
          (define (b n) (if (int= n 0) "" (a (- n 1))))
          a)
        (decl main : [String] -> Int)
        (define (main args)
          (let [f (str-concat "prefix") g (make "x")]
            (io-println (f (make "y" 4)))
            (str-byte-len (g 6))))"#,
    )
    .compare(&[], None);
    assert_eq!(o.stdout, b"prefixy\n");
}
#[test]
fn signed_arithmetic() {
    run("(vec-fold (fn [_ x] (io-println (int->str x))) ()
      [-9223372036854775808 9223372036854775807 4611686018427387904 -4611686018427387904
       (bit-shl 63 1) (bit-shr 3 -64) (bit-ushr 1 -1) (bit-ushr 0 -1) (bit-not 0)
       (bit-xor 42 (bit-or 1 (bit-and 2 3))) (/ -7 2) (mod -7 2)]) 0");
}
#[test]
fn bytes_utf8_and_scalars() {
    let o = run(&format!(
        r#"(let [s "é😀" b (bytes-from-str "{}")
         x (bytes-concat-many [(bytes-from-str "é") (bytes-from-str "😀")])]
        (io-println (str-slice-bytes 2 6 s))
        (io-println (chars->str (str->chars s)))
        (io-println (match (bytes-to-str (bytes-singleton 255)) [(Err e) e] [(Ok t) t]))
        (vec-fold (fn [_ n] (let [v (bytes-slice 1 n b)]
          (io-println (int->str (bytes-len (bytes-compact v)))))) () [1 257 258 513 2049])
        (match (int->char 55296)
          [None (+ (str-byte-at 1 s)
            (match (bytes-index-of (bytes-from-str "😀") 1 x) [(Some i) i] [None 0]))]
          [(Some _) 0]))"#,
        "x".repeat(8192)
    ));
    assert_eq!(o.status.code(), Some(171));
}
#[test]
fn byte_search_and_conversions() {
    let o = run(r#"(let [s "é😀é" b (bytes-from-str s)
            x (bytes-concat (bytes-slice 0 2 b) (bytes-slice 2 8 b))]
        (vec-fold (fn [_ opt] (io-println (match opt [(Some i) (int->str i)] [None "none"]))) ()
          [(bytes-index-of-byte 169 2 x) (str-index-of-byte 195 1 s)
           (bytes-index-of (bytes-from-str "") 8 x) (bytes-index-of (bytes-singleton 255) 0 x)
           (str->int "+0042") (str->int "9223372036854775808") (str->int " 2")])
        (if (and (bytes-eq b x) (str< "" "😀"))
          (match (bytes-to-str b)
            [(Ok t) (match (int->char 128512)
              [(Some ch) (if (char= ch (vec-get 1 (str->chars t))) (str-byte-len t) 0)]
              [None 0])]
            [(Err e) (panic e)]) 0))"#);
    assert_eq!(o.status.code(), Some(8));
    assert_eq!(o.stdout, b"7\n6\n8\nnone\n42\nnone\nnone\n");
}
#[test]
fn imported_and_direct_main_read_existing_file() {
    let module = Module::new(&main_source(
        r#"(let [p (vec-get 0 args)]
          (if (io-is-file? p)
            (match (io-read-file p) [(Ok text) (io-print text) 0] [(Err _) 1])
            2))"#,
    ));
    let path = module.dir.write("input", "héllo\n");
    let direct = success(module.compare(&[path.to_str().unwrap()], None));
    assert_eq!(direct.stdout, "héllo\n".as_bytes());
    let probe = module.dir.write(
        "probe.mjs",
        r#"import { main } from "./app.mjs";
        process.exitCode = Number(main([process.argv[2]]));"#,
    );
    let imported = success(bun().arg(probe).arg(path).output().unwrap());
    assert_eq!(imported.stdout, direct.stdout);
    assert_eq!(imported.stderr, direct.stderr);
}
#[test]
fn file_error_results() {
    let module = Module::new(&main_source(
        r#"(let [p (vec-get 0 args)]
        (io-println (match (io-read-file (str-concat p ".missing")) [(Err e) e] [(Ok t) t]))
        (io-println (match (io-read-file p) [(Err e) e] [(Ok t) t])) 0)"#,
    ));
    let path = module.dir.0.join("invalid");
    fs::write(&path, [255]).unwrap();
    let o = module.compare(&[path.to_str().unwrap()], None);
    assert!(o.status.success());
}
#[test]
fn vec_callbacks_and_short_circuit() {
    let o=Module::new(r#"(module test)
        (import gneiss.vec as v)
        (decl main : [String] -> Int)
        (define (main args)
          (let [xs (v.builder-finish (v.builder-push-all (vec-from-fn 8 (fn [i] i)) v.builder-empty))
                ys (vec-filter (int< 1) (vec-map (+ 1) xs))
                zs (vec-filter-map (fn [x] (if (int< x 6) (Some x) None)) ys)
                test (fn [x] (int= 1 (/ 1 x)))]
            (if (and (not (vec-all? test [2 0])) (vec-any? test [1 0]))
              (match (vec-find test [1 0]) [(Some n) (vec-fold + n zs)] [None 0]) 0)))"#).compare(&[],None);
    assert_eq!(o.status.code(), Some(15));
}
#[test]
fn persistent_sorted_maps() {
    run(r#"(let [
        a (vec-fold (fn [m k] (int-map-insert k k m)) int-map-empty [3 1 2 5 4 -1 7 6])
        b (int-map-remove 3 (int-map-insert 2 99 a))
        s (str-map-insert "😀" 1 (str-map-insert "" 2 str-map-empty))
        t (str-map-remove "😀" (str-map-insert "b" 3 s))]
        (vec-fold (fn [_ m] (vec-fold (fn [_ p] (let [(Pair k v) p]
          (io-println (int->str k)) (io-println (int->str v)))) () (int-map-entries m))) () [a b])
        (vec-fold (fn [_ m] (vec-fold (fn [_ p] (let [(Pair k _) p]
          (io-println k))) () (str-map-entries m))) () [s t])
        (+ (match (int-map-get 2 a) [(Some x) x] [None 0])
           (match (str-map-get "😀" s) [(Some x) x] [None 0])))"#);
}
#[test]
fn initializers_io_args_and_exit() {
    let dir = Temp::new();
    dir.write(
        "dep.gneiss",
        r#"(module dep) (export value)
        (decl value : String) (define value (let [_ (io-print "first")] "file"))"#,
    );
    let source=dir.write("test.gneiss",r#"(module test) (import dep)
        (decl value : String) (define value (mark dep.value))
        (decl mark : String -> String) (define (mark x) (io-println "second") x)
        (decl main : [String] -> Int)
        (define (main args)
          (let [p (vec-get 0 args) _ (io-write-file p value)]
            (io-eprintln (match (io-read-file p) [(Ok s) s] [(Err e) e]))
            (match (io-read-bytes p)
              [(Ok b) (match (io-write-bytes p b) [(Ok _) ()] [(Err e) (panic e)])]
              [(Err e) (panic e)])
            (vec-fold (fn [_ i] (io-println (match (io-read-line ()) [(Some x) x] [None "end"]))) () [1 2 3])
            (if (io-is-file? p) (match (str->int (vec-get 1 args)) [(Some n) n] [None 0]) 1)))"#);
    let path = dir.0.join("file");
    let module = Module::build(dir, source);
    for (n, code) in [("0", 0), ("255", 255), ("256", 1), ("-1", 1)] {
        let o = module.compare(&[path.to_str().unwrap(), n], None);
        assert_eq!(o.status.code(), Some(code));
        assert_eq!(o.stdout, "firstsecond\né😀\nlast\nend\n".as_bytes());
        assert_eq!(o.stderr, b"file\n");
    }
}
#[test]
fn self_hosted_formatter() {
    let module = Module::build(
        Temp::new(),
        Path::new("tools/gneiss/fmt-cli.gneiss").to_owned(),
    );
    let o = module.compare(&["tests/fixtures/positive/p5.gneiss"], None);
    assert!(o.status.success() && !o.stdout.is_empty());
}
#[test]
fn arithmetic_traps() {
    for expr in [
        "(+ 9223372036854775807 1)",
        "(- -9223372036854775808 1)",
        "(* 9223372036854775807 2)",
        "(neg -9223372036854775808)",
        "(/ -9223372036854775808 -1)",
        "(mod -9223372036854775808 -1)",
    ] {
        trap(expr, "Int overflow", expr);
    }
    trap("(let [f (/ 9)] (f 0))", "division by zero", "(f 0)");
    trap(
        "(+ (if true (mod 9 0) 2) 4)",
        "division by zero",
        "(mod 9 0)",
    );
}
#[test]
fn bounds_and_callback_traps() {
    for (expr, reason) in [
        ("(bit-shl -1 3)", "shift count out of range"),
        ("(bit-ushr 64 3)", "shift count out of range"),
        ("(vec-get 1 [3])", "vector index out of bounds"),
        (
            "(bytes-get 1 (bytes-singleton 42))",
            "bytes index out of bounds",
        ),
        ("(str-byte-at 6 \"é😀\")", "string byte index out of bounds"),
    ] {
        trap(expr, reason, expr);
    }
    let expr = "(str-slice-bytes 1 1 \"é\")";
    trap(
        &format!("(let [s \"😀\"] (str-byte-len {expr}))"),
        "slice boundary is not a UTF-8 character boundary",
        expr,
    );
    trap(
        "(vec-len (vec-map (fn [x] (/ 8 x)) [2 0 4]))",
        "division by zero",
        "(/ 8 x)",
    );
    trap(
        "(vec-fold (fn [a x] (/ a x)) 12 [2 0 4])",
        "division by zero",
        "(/ a x)",
    );
    trap(
        "(match (bytes-to-str (bytes-singleton 255)) [(Err e) (panic e)] [(Ok _) 0])",
        "invalid UTF-8",
        "(panic e)",
    );
}
#[test]
fn rejects_flow_read_until_at_call_site() {
    let call = r#"(flow-read-until src (bytes-from-str "!") 4)"#;
    let src = format!(
        "(module test)
        (decl read : Source -> Result String Bytes)
        (define (read src) {call})
        (decl main : [String] -> Int)
        (define (main args) (match (read (mock-source (bytes-from-str \"\"))) [(Ok _) 1] [_ 0]))"
    );
    let resolved = resolve::resolve_source(&src).unwrap();
    let lir = lower_program(&infer::infer(&resolved).unwrap()).unwrap();
    let err = js::emit(&lir, &DefId("test.main".into()), &resolved.sources).unwrap_err();
    assert_eq!(err.message, "JS backend does not support flow-read-until");
    let at = src.find(call).unwrap();
    assert_eq!(err.span, gneiss::span::Span::new(0, at, at + call.len()));
}

#[test]
fn initializer_trap() {
    Module::new(
        "(module test)
        (decl bad : Int) (define bad (/ 1 0))
        (decl main : [String] -> Int) (define (main args) bad)",
    )
    .compare(&[], Some(("division by zero", "(/ 1 0)")));
}
#[test]
fn import_without_process_and_deterministic_library_emission() {
    let dir = Temp::new();
    let resolved = resolve::resolve_source(&main_source("(+ (vec-len args) 41)")).unwrap();
    let lir = lower_program(&infer::infer(&resolved).unwrap()).unwrap();
    let id = DefId("test.main".into());
    let text = js::emit(&lir, &id, &resolved.sources).unwrap();
    assert_eq!(
        text,
        js::emit_js(
            &lir,
            &id,
            &resolved
                .sources
                .into_iter()
                .enumerate()
                .map(|(i, s)| (i as u32, s))
                .collect()
        )
        .unwrap()
    );
    assert!(!text
        .lines()
        .any(|line| line.trim_start().starts_with("import ") && line.contains("node:")));
    dir.write("app.mjs", &text);
    let probe = dir.write(
        "probe.mjs",
        r#"
      globalThis.process = undefined;
      const {main} = await import("./app.mjs");
      if (main(["a"]) !== 42n || main() !== 41n) throw Error("bad result");
    "#,
    );
    success(bun().arg(probe).output().unwrap());
}
#[test]
fn default_output_errors_and_atomic_replacement() {
    let dir = Temp::new();
    let src = dir.write("test.gneiss", &main_source("0"));
    let build = |args: &[&str]| {
        cli("build")
            .current_dir(&dir.0)
            .args(args)
            .arg(&src)
            .output()
            .unwrap()
    };
    success(build(&["--target", "js"]));
    let output = dir.0.join("test.mjs");
    let saved = fs::read(&output).unwrap();
    success(bun().arg(&output).output().unwrap());
    let failed = build(&["--target", "js", "-o", "."]);
    assert_eq!(failed.status.code(), Some(1));
    assert!(stderr(&failed).contains(".:"), "{}", stderr(&failed));
    dir.write("test.gneiss", &main_source("(+ true 1)"));
    for (args, reason) in [
        (
            vec!["--target", "wasm"],
            "unknown target \"wasm\"; expected native or js",
        ),
        (
            vec!["--target", "js", "-o", "a", "-o", "b"],
            "duplicate -o option",
        ),
        (vec!["--target", "js"], ":3:24"),
    ] {
        let failed = build(&args);
        assert_eq!(failed.status.code(), Some(1));
        assert!(stderr(&failed).contains(reason), "{}", stderr(&failed));
        if reason == ":3:24" {
            assert!(stderr(&failed).contains("Int") && stderr(&failed).contains("Bool"));
        }
        assert_eq!(fs::read(&output).unwrap(), saved);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    }
}
