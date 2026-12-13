use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-p3b-luna3-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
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

fn cli(command: &str) -> Command {
    let mut cli = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    cli.env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args([
            command,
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
    cli
}

fn main_source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}

fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
}

struct Program {
    dir: Temp,
    source: PathBuf,
    native: PathBuf,
    js: PathBuf,
}

impl Program {
    fn build(body: &str) -> Self {
        let dir = Temp::new();
        let source = dir.write("test.gneiss", &main_source(body));
        let native = dir.0.join("native");
        let js = dir.0.join("app.mjs");
        for (target, output) in [("native", &native), ("js", &js)] {
            let built = cli("build")
                .args(["--target", target, "-o"])
                .arg(output)
                .arg(&source)
                .output()
                .unwrap();
            assert!(
                built.status.success(),
                "{target} build failed:\n{}",
                String::from_utf8_lossy(&built.stderr)
            );
        }
        Self {
            dir,
            source,
            native,
            js,
        }
    }

    fn compare(&self, origin: Option<(&str, &str)>) {
        let vm = cli("run").arg(&self.source).arg("--").output().unwrap();
        let native = Command::new(&self.native)
            .env("GNEISS_RT_STATS", "1")
            .output()
            .unwrap();
        let js = bun().arg("run").arg(&self.js).output().unwrap();
        assert_eq!(
            native.status.code(),
            vm.status.code(),
            "native stderr: {}",
            String::from_utf8_lossy(&native.stderr)
        );
        assert_eq!(
            js.status.code(),
            vm.status.code(),
            "JS stderr: {}",
            String::from_utf8_lossy(&js.stderr)
        );
        assert_eq!(native.stdout, vm.stdout);
        assert_eq!(js.stdout, vm.stdout);

        let vm_err = String::from_utf8_lossy(&vm.stderr);
        let native_err = String::from_utf8_lossy(&native.stderr);
        let js_err = String::from_utf8_lossy(&js.stderr);
        if let Some((reason, slice)) = origin {
            assert!(
                vm_err.contains(reason),
                "expected {reason:?}; VM status {:?}, stdout {:?}, stderr {:?}; native status {:?}, stdout {:?}, stderr {:?}; JS status {:?}, stdout {:?}, stderr {:?}",
                vm.status,
                vm.stdout,
                vm.stderr,
                native.status,
                native.stdout,
                native.stderr,
                js.status,
                js.stdout,
                js.stderr,
            );
            let text = fs::read_to_string(&self.source).unwrap();
            let start = text.rfind(slice).unwrap();
            let span = format!("trap_span=0:{start}..{}", start + slice.len());
            assert!(
                native_err.contains(reason) && native_err.contains(&span),
                "{native_err}; expected {span}"
            );
            assert!(js_err.contains(reason), "{js_err}");
            let probe = self.dir.write(
                "probe.mjs",
                r#"import {main,GneissTrap} from "./app.mjs";
                   try { main(); } catch (e) {
                     if (!(e instanceof GneissTrap)) throw e;
                     console.log(e.span.join(":"));
                   }"#,
            );
            let span_output = bun().arg(probe).output().unwrap();
            assert!(
                span_output.status.success(),
                "{}",
                String::from_utf8_lossy(&span_output.stderr)
            );
            assert_eq!(
                String::from_utf8(span_output.stdout).unwrap(),
                format!("0:{start}:{}\n", start + slice.len())
            );
        } else {
            assert!(!vm_err.contains("RUNTIME TRAP"), "{vm_err}");
            assert!(native_err.contains("live_allocs=0"), "{native_err}");
            assert!(!native_err.contains("RUNTIME TRAP"), "{native_err}");
            assert_eq!(js_err, vm_err);
        }
        let _keep_dir_alive = &self.dir;
    }
}

#[test]
fn numeric_boundaries_and_bitwise_parity() {
    Program::build(
        r#"(vec-fold (fn [_ n] (io-println (int->str n))) ()
          [-2305843009213693953 -2305843009213693952 2305843009213693951
           2305843009213693952 4611686018427387904 -4611686018427387904
           -9223372036854775808 9223372036854775807
           (/ -7 2) (mod -7 2) (bit-not -9223372036854775808)
           (bit-and -1 9223372036854775807) (bit-or -8 3)
           (bit-xor -1 9223372036854775807) (bit-shl 1 62)
           (bit-shr 1 -9223372036854775808) (bit-ushr 63 -1)]) 0"#,
    )
    .compare(None);
}

#[test]
fn numeric_trap_edges_keep_origin_spans() {
    for (expr, reason) in [
        ("(+ 9223372036854775807 1)", "Int overflow"),
        ("(- -9223372036854775808 1)", "Int overflow"),
        ("(* -9223372036854775808 -1)", "Int overflow"),
        ("(/ -9223372036854775808 -1)", "Int overflow"),
        ("(mod -9223372036854775808 -1)", "Int overflow"),
        ("(/ 1 0)", "division by zero"),
        ("(mod 1 0)", "division by zero"),
        ("(bit-shl -1 1)", "shift count out of range"),
        ("(bit-shl 64 1)", "shift count out of range"),
        (
            "(bit-shr -9223372036854775808 1)",
            "shift count out of range",
        ),
        (
            "(bit-ushr 9223372036854775807 1)",
            "shift count out of range",
        ),
    ] {
        Program::build(&format!("(+ {expr} 0)")).compare(Some((reason, expr)));
    }
}

#[test]
fn utf8_and_bytes_parity() {
    let body = format!(
        r#"(let [s "Aé中😀🚀Z" b (bytes-from-str "Aé中😀🚀Z")
                large (bytes-from-str "{}")]
          (io-println (int->str (str-byte-len s)))
          (io-println (int->str (str-byte-at 4 s)))
          (io-println (str-slice-bytes 1 3 s))
          (io-println (str-slice-bytes 3 6 s))
          (io-println (str-slice-bytes 6 10 s))
          (io-println (chars->str (str->chars s)))
          (vec-fold (fn [_ n] (let [v (bytes-slice 0 n large)]
            (io-println (int->str (bytes-len (bytes-compact v)))))) ()
            [0 1 255 256 257 512])
          (io-println (int->str (bytes-len (bytes-concat-many
            [(bytes-slice 0 256 large) (bytes-slice 256 512 large)]))))
          (io-println (int->str (match (str->int "9223372036854775807")
            [(Some n) n] [None 0])))
          (io-println (int->str (match (str->int "-9223372036854775808")
            [(Some n) n] [None 0])))
          (io-println (int->str (match (str->int "9223372036854775808")
            [(Some _) 1] [None 0])))
          (io-println (int->str (match (int->char 55295)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char 55296)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char 57343)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char 57344)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char 1114111)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char 1114112)
            [None 0] [(Some _) 1])))
          (io-println (int->str (match (int->char -1)
            [None 0] [(Some _) 1])))
          (match (bytes-to-str b) [(Ok text) (str-byte-len text)] [(Err _) 0]))"#,
        "x".repeat(5000)
    );
    Program::build(&body).compare(None);
}

#[test]
fn utf8_invalid_boundaries_and_byte_bounds_trap_at_origin() {
    for (expr, reason) in [
        (
            "(str-slice-bytes 2 3 \"é中\")",
            "slice boundary is not a UTF-8 character boundary",
        ),
        (
            "(bytes-get 1 (bytes-singleton 42))",
            "bytes index out of bounds",
        ),
    ] {
        let body = if expr.starts_with("(str-slice") {
            format!("(+ (str-byte-len {expr}) 0)")
        } else {
            format!("(+ {expr} 0)")
        };
        Program::build(&body).compare(Some((reason, expr)));
    }
    let invalid = "(match (bytes-to-str (bytes-singleton 255)) [(Err e) (panic e)] [(Ok _) 0])";
    Program::build(invalid).compare(Some(("invalid UTF-8", "(panic e)")));
}
