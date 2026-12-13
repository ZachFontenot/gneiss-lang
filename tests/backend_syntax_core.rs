//! Weird-shape three-backend parity probes for shared LIR lowering.
use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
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
    let candidate =
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    Command::new(if candidate.is_file() {
        candidate
    } else {
        PathBuf::from("bun")
    })
}
fn source(body: &str) -> String {
    format!("(module test)\n(decl main : [String] -> Int)\n(define (main args) {body})")
}
fn compare(src: &str) -> Output {
    let temp = Temp::new();
    let input = temp.write("test.gneiss", src);
    let vm_core = infer::infer(&resolve::resolve_source(src).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&vm_core).unwrap());
    let code = vm.run(&DefId("test.main".into()), &[]).unwrap();
    let native_path = temp.0.join("program");
    let build = cli("build")
        .args(["--target", "native", "-o"])
        .arg(&native_path)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let native = Command::new(&native_path)
        .env("GNEISS_RT_STATS", "1")
        .output()
        .unwrap();
    assert_eq!(
        native.status.code(),
        Some(code as i32),
        "{}",
        String::from_utf8_lossy(&native.stderr)
    );
    let stats = String::from_utf8_lossy(&native.stderr);
    assert!(stats.ends_with(" live_allocs=0\n"), "{stats}");
    let js_path = temp.0.join("program.mjs");
    let build = cli("build")
        .args(["--target", "js", "-o"])
        .arg(&js_path)
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let js = bun().arg("run").arg(&js_path).output().unwrap();
    assert_eq!(
        js.status.code(),
        Some(code as i32),
        "{}",
        String::from_utf8_lossy(&js.stderr)
    );
    assert_eq!(native.stdout, vm.stdout.as_bytes());
    assert_eq!(js.stdout, vm.stdout.as_bytes());
    native
}

#[test]
fn nested_shadowed_matches_and_degenerate_heap_shapes() {
    let src = source(
        r#"(let [x (Some (Some 9))
              f (fn [x] (let [acc (match x
                [(Some (Some n)) n] [_ 0])] (fn [x] (+ acc x))))
              acc ((f x) 1)
              x (if true (match (Some acc)
                [(Some n) (let [x (Some n)] (match x [(Some n) n] [_ 0]))]
                [_ 0]) 0)
              empty (: [] [Int]) text "" bytes (bytes-from-str "")]
          (if (int= x 10)
            (if (int= (vec-len empty) 0)
              (if (int= (str-byte-len text) 0)
                (if (int= (bytes-len bytes) 0) 42 0)
                0)
              0)
            0))"#,
    );
    let output = compare(&src);
    assert_eq!(output.status.code(), Some(42));
}
