//! P3b collection stress: compare the VM, native AOT, and ES2022 backends.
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
        let dir = std::env::temp_dir().join(format!(
            "gneiss-p3b-luna4-{}-{}",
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

fn cli(command: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    cmd.env_remove("GNEISS_HOME")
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
    cmd
}

fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
}

fn stderr(output: &Output) -> &str {
    std::str::from_utf8(&output.stderr).unwrap()
}

fn source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}

fn differential(program: &str, trap: Option<(&str, &str)>) -> Output {
    let temp = Temp::new();
    let input = temp.write("test.gneiss", program);
    let vm = cli("run").arg(&input).output().unwrap();
    let native_path = temp.0.join("native");
    let build = cli("build")
        .args(["--target", "native", "-o"])
        .arg(&native_path)
        .arg(&input)
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", stderr(&build));
    let native = Command::new(&native_path)
        .env("GNEISS_RT_STATS", "1")
        .output()
        .unwrap();
    let js_path = temp.0.join("app.mjs");
    let build = cli("build")
        .args(["--target", "js", "-o"])
        .arg(&js_path)
        .arg(&input)
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", stderr(&build));
    let js = bun().arg("run").arg(&js_path).output().unwrap();

    assert_eq!(
        native.status.code(),
        vm.status.code(),
        "{}",
        stderr(&native)
    );
    assert_eq!(js.status.code(), vm.status.code(), "{}", stderr(&js));
    assert_eq!(native.stdout, vm.stdout);
    assert_eq!(js.stdout, vm.stdout);

    let stats = stderr(&native);
    assert!(stats.ends_with(" live_allocs=0\n"), "{stats}");
    let native_without_stats = stats
        .strip_suffix(" live_allocs=0\n")
        .unwrap()
        .rsplit_once("reuse_hits=")
        .unwrap()
        .0;
    if let Some((reason, origin)) = trap {
        assert_eq!(vm.status.code(), Some(1));
        assert!(stderr(&vm).contains(reason), "{}", stderr(&vm));
        let start = program.rfind(origin).unwrap();
        let span = format!("trap_span=0:{start}..{}\n", start + origin.len());
        assert!(
            native_without_stats.ends_with(&span),
            "{native_without_stats}"
        );
        assert!(stderr(&js).contains(reason), "{}", stderr(&js));
        let probe = temp.write(
            "probe.mjs",
            r#"
import {main,GneissTrap} from "./app.mjs";
try { main(); } catch (e) {
  if (!(e instanceof GneissTrap)) throw e;
  console.log(e.span.join(":"));
}"#,
        );
        let span_output = bun().arg(&probe).output().unwrap();
        assert!(span_output.status.success(), "{}", stderr(&span_output));
        assert_eq!(
            String::from_utf8(span_output.stdout).unwrap(),
            format!("0:{start}:{}\n", start + origin.len())
        );
    } else {
        assert_eq!(native_without_stats.as_bytes(), vm.stderr);
        assert_eq!(stderr(&js), stderr(&vm));
    }
    vm
}

#[test]
fn nested_callbacks_and_strict_short_circuit() {
    let program = source(
        r#"(let [xs (vec-from-fn 24 (fn [i] i))
                mapped (vec-map (+ 3) xs)
                filtered (vec-filter (fn [x] (int< x 20)) mapped)
                folded (vec-fold (fn [a x] (+ a x)) 0 filtered)
                chosen (vec-filter-map (fn [x] (if (int< x 15) (Some (+ x 1)) None)) (vec-from-fn (vec-len filtered) (fn [i] (vec-get i filtered))))]
            (if (and (vec-any? (fn [x] (if (int= x 3) (int= (/ 1 0) 0) (int= x 2))) [1 2 3])
                     (and (not (vec-all? (fn [x] (if (int= x 3) (int= (/ 1 0) 0) (int< x 2))) [1 2 3]))
                          (and (match (vec-find (fn [x] (if (int= x 3) (int= (/ 1 0) 0) (int= x 2))) [1 2 3]) [(Some 2) true] [_ false])
                               (int= folded (vec-fold + 0 filtered)))))
              (+ (vec-fold + 0 chosen) 42) 0))"#,
    );
    let output = differential(&program, None);
    assert_eq!(output.status.code(), Some(156));
}

#[test]
fn persistent_map_snapshots_and_unicode_order() {
    let program = source(
        r#"(let [base (vec-fold (fn [m i] (int-map-insert i (* i 2) m)) int-map-empty (vec-from-fn 360 (fn [i] i)))
                s1 (int-map-insert 20 900 base)
                s2 (int-map-remove 21 s1)
                s3 (int-map-insert 400 800 s2)
                s4 (int-map-insert 20 901 s3)
                s5 (int-map-remove 22 s4)
                words (str-map-insert "😀" 3 (str-map-insert "é" 2 (str-map-insert "a" 1 str-map-empty)))
                total (vec-fold (fn [a m] (+ a (int-map-len m))) 0 [base s1 s2 s3 s4 s5])]
            (vec-fold (fn [_ entry] (let [(Pair key _) entry] (io-println key))) () (str-map-entries words))
            (if (and (int= total 2158)
                     (and (int= (match (int-map-get 20 base) [(Some x) x] [None 0]) 40)
                          (and (int= (match (int-map-get 20 s1) [(Some x) x] [None 0]) 900)
                               (and (int= (match (int-map-get 21 s2) [None 1] [_ 0]) 1)
                                    (and (int= (match (int-map-get 400 s3) [(Some x) x] [None 0]) 800)
                                         (int= (match (int-map-get 20 s5) [(Some x) x] [None 0]) 901))))))
              42 0))"#,
    );
    let output = differential(&program, None);
    assert_eq!(output.status.code(), Some(42));
    assert_eq!(output.stdout, "a\né\n😀\n".as_bytes());
}

#[test]
fn callback_trap_preserves_origin_and_native_cleanup() {
    let expr = "(vec-map (fn [x] (/ 24 x)) [6 3 0 2])";
    let program = source(&format!("(vec-len {expr})"));
    let output = differential(&program, Some(("division by zero", "(/ 24 x)")));
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn large_vector_slices_and_bounds() {
    let program = source(
        r#"(let [xs (vec-from-fn 512 (fn [i] (* i 2)))
                parts [(vec-slice 0 128 xs) (vec-slice 128 256 xs) (vec-slice 256 512 xs)]
                joined (vec-concat-all parts)
                pushed (vec-fold (fn [v i] (vec-push i v)) joined (vec-from-fn 64 (fn [i] i)))]
            (if (and (int= (vec-len pushed) 576)
                     (and (match (vec-get-opt 576 pushed) [None true] [(Some _) false])
                          (int= (vec-get 575 pushed) 63)))
              42 0))"#,
    );
    let output = differential(&program, None);
    assert_eq!(output.status.code(), Some(42));
}
