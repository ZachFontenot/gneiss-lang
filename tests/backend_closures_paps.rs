//! Phase 3b closure/PAP differential probes across the VM, native, and JS backends.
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
            "gneiss-p3b-luna-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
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
    }
}

fn cli(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args([
            args[0],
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
        ])
        .args(&args[1..]);
    command
}

fn bun() -> Command {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if home.is_file() { home } else { "bun".into() })
}

fn main_source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}

fn compare(source: &str) -> Output {
    let temp = Temp::new();
    let source_path = temp.write("test.gneiss", source);
    let native_path = temp.0.join("native");
    let js_path = temp.0.join("app.mjs");
    let native_build = cli(&["build", "--target", "native", "-o"])
        .arg(&native_path)
        .arg(&source_path)
        .output()
        .unwrap();
    assert!(
        native_build.status.success(),
        "{}",
        String::from_utf8_lossy(&native_build.stderr)
    );
    let js_build = cli(&["build", "--target", "js", "-o"])
        .arg(&js_path)
        .arg(&source_path)
        .output()
        .unwrap();
    assert!(
        js_build.status.success(),
        "{}",
        String::from_utf8_lossy(&js_build.stderr)
    );

    let vm = cli(&["run"]).arg(&source_path).output().unwrap();
    let native = Command::new(native_path)
        .env("GNEISS_RT_STATS", "1")
        .output()
        .unwrap();
    let js = bun().arg("run").arg(js_path).output().unwrap();
    for (name, output) in [("native", &native), ("JS", &js)] {
        assert_eq!(
            output.status.code(),
            vm.status.code(),
            "{name} status; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, vm.stdout, "{name} stdout");
        if name == "native" {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.ends_with(" live_allocs=0\n"),
                "native runtime stats: {stderr}"
            );
            let hits = stderr
                .rsplit_once("reuse_hits=")
                .unwrap()
                .1
                .strip_suffix(" live_allocs=0\n")
                .unwrap();
            assert!(hits.parse::<u64>().is_ok(), "invalid reuse stats: {stderr}");
        } else {
            assert_eq!(output.stderr, vm.stderr, "JS stderr");
        }
    }
    vm
}

#[test]
fn church_scott_cps_and_dynamic_tail_apply() {
    let source = main_source(
        r#"(let [zero (fn [f] (fn [x] x))
                succ (fn [n] (fn [f] (fn [x] (f ((n f) x)))))
                three ((succ (succ (succ zero))) (fn [x] (+ x 1)))
                church-value (three 0)
                xs (vec-map (fn [n] (+ n 1)) [1 2 3 4])
                fold (fn [f] (fn [z] (fn [xs] (vec-fold f z xs))))
                sum (((fold +) church-value) xs)
                apply-twice (fn [f] (fn [x] (f (f x))))]
            (io-println (int->str ((apply-twice (fn [n] (+ n 1))) sum)))
            sum)"#,
    );
    let result = compare(&source);
    assert_eq!(result.status.code(), Some(17));
    assert_eq!(result.stdout, b"19\n");
}

#[test]
fn ten_argument_paps_shared_and_over_application() {
    let source = r#"(module test)
        (decl sum10 : Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int)
        (define (sum10 a b c d e f g h i j) (+ a (+ b (+ c (+ d (+ e (+ f (+ g (+ h (+ i j))))))))))
        (decl make : Int -> Int -> Int -> Int -> Int)
        (define (make a) (fn [b] (fn [c] (fn [d] (+ a (+ b (+ c d)))))))
        (decl main : [String] -> Int)
        (define (main args)
          (let [p1 (sum10 1) p2 (p1 2) p3 (p2 3) p4 (p3 4) p5 (p4 5)
                p6 (p5 6) p7 (p6 7) p8 (p7 8) p9 (p8 9)
                shared (vec-from-fn 5 (fn [_] p9))
                total (vec-fold (fn [n f] (+ n (f 10))) 0 shared)
                over (((make 1) 2) 3 4)]
            (io-println (int->str total))
            (io-println (int->str over))
            (+ total over)))"#;
    let result = compare(source);
    assert_eq!(result.status.code(), Some(1));
    assert_eq!(result.stdout, b"275\n10\n");
}

#[test]
fn captured_mutual_letrec_values_escape_into_collections() {
    let source = r#"(module test)
        (decl main : [String] -> Int)
        (define (main args)
          (let [text (str-concat "capture" "")
                values [1 2 3]
                mapping (int-map-insert 7 "mapped" int-map-empty)
                choice (Some 11)
                huge 9223372036854775807]
            (define (f n) (if (int= n 0) huge (g (- n 1))))
            (define (g n) (if (int= n 0) (+ (str-byte-len text) (int-map-len mapping)) (h (- n 1))))
            (define (h n) (if (int= n 0) (match choice [(Some x) x] [None 0]) (f (- n 1))))
            (let [closures [f g h]
                  table (int-map-insert 1 f (int-map-insert 2 g int-map-empty))]
              (io-println (int->str ((vec-get 2 closures) 2)))
              (io-println (int->str ((match (int-map-get 1 table) [(Some fun) fun] [None f]) 3)))
              42)))"#;
    let result = compare(source);
    assert_eq!(result.status.code(), Some(42));
    assert_eq!(result.stdout, b"8\n9223372036854775807\n");
}

#[test]
fn first_class_primitives_in_higher_order_wrappers() {
    let source = main_source(
        r#"(let [apply2 (fn [f] (fn [a] (fn [b] (f a b))))
                add (((apply2 +) 20) 22)
                divide (((apply2 /) 84) 2)
                get (((apply2 vec-get) 1) [10 32])
                slice (((((fn [f] (fn [a] (fn [b] (fn [s] (f a b s))))) str-slice-bytes) 0) 2) "éx")]
            (io-println (str-concat slice (int->str get)))
            (+ add (+ divide get)))"#,
    );
    let result = compare(&source);
    assert_eq!(result.status.code(), Some(116));
    assert_eq!(result.stdout, "é32\n".as_bytes());
}
