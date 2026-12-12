#![forbid(unsafe_code)]
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-battle3a-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(command: &str) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    c.env_remove("GNEISS_HOME").env_remove("GNEISS_LIB").args([
        command,
        "--frontend",
        "seed",
        "--sysroot",
        env!("CARGO_MANIFEST_DIR"),
    ]);
    c
}
fn err(output: &Output) -> &str {
    std::str::from_utf8(&output.stderr).unwrap()
}
fn source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}
fn differential(body: &str, trap: Option<(&str, &str)>) {
    let dir = Temp::new();
    let path = dir.0.join("test.gneiss");
    let exe = dir.0.join("program");
    let text = source(body);
    fs::write(&path, &text).unwrap();
    let build = cli("build")
        .arg("-o")
        .arg(&exe)
        .arg(&path)
        .output()
        .unwrap();
    assert!(build.status.success(), "build: {}", err(&build));
    let vm = cli("run").arg(&path).output().unwrap();
    let native = Command::new(exe)
        .env("GNEISS_RT_STATS", "1")
        .output()
        .unwrap();
    assert_eq!(
        native.status.code(),
        vm.status.code(),
        "native: {} vm: {}",
        err(&native),
        err(&vm)
    );
    assert_eq!(native.stdout, vm.stdout);
    let stderr = err(&native)
        .strip_suffix(" live_allocs=0\n")
        .unwrap_or_else(|| panic!("native stats: {}", err(&native)));
    let (mut stderr, hits) = stderr.rsplit_once("reuse_hits=").unwrap();
    hits.parse::<u64>().unwrap();
    if let Some((reason, origin)) = trap {
        assert_eq!(vm.status.code(), Some(1));
        assert!(err(&vm).contains(reason), "{}", err(&vm));
        let start = text.rfind(origin).unwrap();
        let span = format!("trap_span=0:{start}..{}\n", start + origin.len());
        stderr = stderr
            .strip_suffix(&span)
            .unwrap_or_else(|| panic!("expected {span}, got {stderr}"));
    } else {
        assert_eq!(vm.status.code(), Some(0), "{}", err(&vm));
    }
    assert_eq!(
        stderr.as_bytes(),
        vm.stderr,
        "native: {stderr} vm: {}",
        err(&vm)
    );
}

#[test]
fn integer_extremes_and_bitwise() {
    differential(
        r#"(let [xs [-9223372036854775808 9223372036854775807
      -2305843009213693953 -2305843009213693952 2305843009213693951 2305843009213693952
      -4611686018427387904 4611686018427387903 4611686018427387904
      (+ 2305843009213693951 1) (- -2305843009213693952 1)
      (/ -7 3) (mod -7 3) (/ 7 -3) (mod 7 -3)
      (bit-and -1 42) (bit-or -8 3) (bit-xor -1 42) (bit-not -1)
      (bit-shl 0 -1) (bit-shl 1 -1) (bit-shl 63 1)
      (bit-shr 63 -1) (bit-ushr 63 -1)]]
      (vec-fold (fn [_ x] (io-println (int->str x))) () xs) 0)"#,
        None,
    );
}

#[test]
fn arithmetic_and_bounds_traps() {
    for (expr, reason) in [
        ("(/ -9223372036854775808 -1)", "Int overflow"),
        ("(mod -9223372036854775808 -1)", "Int overflow"),
        ("(bit-shl -1 1)", "shift count out of range"),
        ("(bit-shr 64 1)", "shift count out of range"),
        (
            "(bit-ushr -9223372036854775808 1)",
            "shift count out of range",
        ),
        (
            "(bit-shl 9223372036854775807 1)",
            "shift count out of range",
        ),
        ("(str-byte-at -1 \"é\")", "string byte index out of bounds"),
        ("(str-byte-at 2 \"é\")", "string byte index out of bounds"),
        (
            "(bytes-get -1 (bytes-singleton 1))",
            "bytes index out of bounds",
        ),
        ("(vec-get -1 [1])", "vector index out of bounds"),
        ("(vec-get 1 [1])", "vector index out of bounds"),
    ] {
        differential(expr, Some((reason, expr)));
    }
    let expr = "(str-slice-bytes 1 2 \"é😀\")";
    differential(
        &format!("(str-byte-len {expr})"),
        Some(("slice boundary is not a UTF-8 character boundary", expr)),
    );
}

#[test]
fn utf8_chars_parsing_and_bytes() {
    let big = "x".repeat(4097);
    let other = "y".repeat(4096);
    differential(
        &format!(
            r#"(let [s "é€😀" b (bytes-from-str "{big}")
       a (bytes-slice 0 256 b) c (bytes-slice 1 258 b)
       d (bytes-slice 0 512 b) e (bytes-slice 0 513 b)
       small (bytes-from-str "{other}")
       joined (bytes-concat-many [(bytes-slice 0 0 b) a c d e (bytes-slice 0 257 small) (bytes-slice 0 512 small)])]
      (io-println (chars->str (str->chars s)))
      (io-println (str-slice-bytes 2 9 s))
      (io-println (chars->str (str->chars "")))
      (vec-fold (fn [_ n] (io-println (match (int->char n) [(Some c) (int->str (char->int c))] [None "none"]))) () [-1 0 55296 57343 1114111 1114112])
      (vec-fold (fn [_ s] (io-println (match (str->int s) [(Some n) (int->str n)] [None "none"]))) () ["0" "-0" "-9223372036854775808" "9223372036854775808" "" "12a"])
      (io-println (int->str (bytes-len (bytes-compact joined))))
      (io-println (match (bytes-to-str (bytes-singleton 255)) [(Ok x) x] [(Err x) x]))
      (io-println (match (bytes-to-str (bytes-from-str s)) [(Ok x) x] [(Err x) x]))
      0)"#
        ),
        None,
    );
}

#[test]
fn vec_callbacks_and_short_circuit() {
    differential(
        r#"(let [xs (vec-from-fn 5 (fn [i] i))
       ys (vec-map (+ 1) xs)
       zs (vec-filter (int< 1) ys)
       ws (vec-filter-map (fn [x] (if (int< x 5) (Some x) None)) zs)
       all (vec-concat-all [[] (vec-slice 0 2 ws) ws])]
      (io-println (int->str (vec-fold + 0 all)))
      (io-println (match (vec-get-opt -1 xs) [None "none"] [(Some n) (int->str n)]))
      (io-println (match (vec-get-opt 5 xs) [None "none"] [(Some n) (int->str n)]))
      (if (vec-any? (fn [x] (if (int= x 0) true (int= (/ 1 0) x))) xs) () (panic "any"))
      (if (vec-all? (fn [x] (if (int= x 0) false (int= (/ 1 0) x))) xs) (panic "all") ())
      (io-println (match (vec-find (fn [x] (if (int= x 0) true (int= (/ 1 0) x))) xs) [(Some n) (int->str n)] [None "none"]))
      0)"#,
        None,
    );
}

#[test]
fn callback_trap_unwinds() {
    for (body, origin) in [
        (
            "(vec-len (vec-map (fn [x] (int->str (/ 8 x))) [2 0 4]))",
            "(/ 8 x)",
        ),
        (
            "(vec-fold (fn [a x] (/ a x)) 9223372036854775807 [2 0 4])",
            "(/ a x)",
        ),
    ] {
        differential(body, Some(("division by zero", origin)));
    }
}

#[test]
fn map_snapshots_and_unicode_order() {
    differential(
        r#"(let [a (int-map-insert 2 "two" (int-map-insert -1 "minus" int-map-empty))
       b (int-map-insert 2 "new" (int-map-insert 3 "three" a))
       c (int-map-remove -1 b)
       s (str-map-insert "😀" 3 (str-map-insert "é" 2 (str-map-insert "a" 1 str-map-empty)))
       t (str-map-remove "é" (str-map-insert "a" 9 s))]
      (io-println (match (int-map-get 2 a) [(Some x) x] [None "missing"]))
      (io-println (match (int-map-get 2 c) [(Some x) x] [None "missing"]))
      (io-println (int->str (str-map-len s)))
      (io-println (int->str (str-map-len t)))
      (io-println (match (str-map-get "a" s) [(Some x) (int->str x)] [None "missing"]))
      (io-println (match (str-map-get "a" t) [(Some x) (int->str x)] [None "missing"]))
      (vec-fold (fn [_ entry] (let [(Pair key value) entry] (io-println (str-concat (int->str key) value)))) () (int-map-entries c))
      (vec-fold (fn [_ entry] (let [(Pair key value) entry] (io-println (str-concat key (int->str value))))) () (str-map-entries s))
      (io-println (int->str (vec-len (int-map-entries int-map-empty))))
      (io-println (int->str (vec-len (str-map-entries str-map-empty))))
      0)"#,
        None,
    );
}

#[test]
fn build_errors_preserve_output() {
    let dir = Temp::new();
    let path = dir.0.join("test.gneiss");
    let out = dir.0.join("out");
    fs::write(&path, source("(+ true 1)")).unwrap();
    fs::write(&out, "previous binary").unwrap();
    let bad = cli("build")
        .arg("-o")
        .arg(&out)
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(1));
    assert!(
        err(&bad).contains("Int") && err(&bad).contains("Bool") && err(&bad).contains(":3:24"),
        "{}",
        err(&bad)
    );
    assert_eq!(fs::read(&out).unwrap(), b"previous binary");
    for (args, reason) in [
        (vec!["--target", "wasm"], "unknown target"),
        (vec!["--target", "js"], "JS backend is not yet implemented"),
        (
            vec!["--target", "native", "--target", "native"],
            "duplicate --target option",
        ),
        (vec!["-o", "other", "-o", "out"], "duplicate -o option"),
        (vec![], "missing entry file"),
    ] {
        let result = cli("build")
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1));
        assert!(err(&result).contains(reason), "{}", err(&result));
    }
    let missing = cli("build")
        .arg(dir.0.join("missing.gneiss"))
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert!(
        err(&missing).contains("missing.gneiss"),
        "{}",
        err(&missing)
    );
    fs::write(&path, source("0")).unwrap();
    let destination = dir.0.join("absent").join("program");
    let result = cli("build")
        .arg("-o")
        .arg(&destination)
        .arg(path)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(
        err(&result).contains(destination.to_str().unwrap()),
        "{}",
        err(&result)
    );
    assert!(!destination.exists());
}
