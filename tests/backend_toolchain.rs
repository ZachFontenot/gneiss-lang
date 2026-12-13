//! End-to-end toolchain parity across the VM, native backend, and Bun.
#![forbid(unsafe_code)]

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
        let path = std::env::temp_dir().join(format!(
            "gneiss-terra4-{}-{}",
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

fn cli(action: &str, frontend: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    cmd.env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args([
            action,
            "--frontend",
            frontend,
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

fn success(label: &str, output: Output) -> Output {
    assert!(
        output.status.success(),
        "{label}: exit {:?}\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn build(source: &str, target: &str, dest: &Path) {
    success(
        &format!("build {source} ({target})"),
        cli("build", "seed")
            .args(["--target", target, "-o"])
            .arg(dest)
            .arg(source)
            .output()
            .unwrap(),
    );
}

fn parity(label: &str, expected: &Output, actual: &Output) {
    assert_eq!(actual.status.code(), expected.status.code(), "{label} exit");
    assert_eq!(actual.stderr, expected.stderr, "{label} stderr");
    assert_eq!(actual.stdout, expected.stdout, "{label} stdout");
}

#[test]
fn formatter_three_way_real_sources() {
    let start = Instant::now();
    let tmp = Temp::new();
    let native = tmp.0.join("fmt");
    let js = tmp.0.join("fmt.mjs");
    let entry = "tools/gneiss/fmt-cli.gneiss";
    build(entry, "native", &native);
    build(entry, "js", &js);
    let home_bun = PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".bun/bin/bun");
    let bun = if home_bun.is_file() {
        home_bun
    } else {
        PathBuf::from("bun")
    };
    for path in [
        "stdlib/gneiss/parse.gneiss",
        "stdlib/gneiss/http.gneiss",
        "stdlib/gneiss/map.gneiss",
        "compiler/gneiss/compiler/ast.gneiss",
        "compiler/gneiss/compiler/derive.gneiss",
        "examples/basic.gneiss",
    ] {
        let vm = success(
            path,
            cli("run", "seed")
                .arg(entry)
                .args(["--", path])
                .output()
                .unwrap(),
        );
        assert!(!vm.stdout.is_empty(), "{path}");
        let n = Command::new(&native).arg(path).output().unwrap();
        let j = Command::new(&bun)
            .arg("run")
            .arg(&js)
            .args(["--", path])
            .output()
            .unwrap();
        parity(&format!("{path} native"), &vm, &n);
        parity(&format!("{path} JS"), &vm, &j);
    }
    eprintln!("formatter dogfood {:?}", start.elapsed());
}

#[test]
fn native_compiler_multimodule_core_parity() {
    let start = Instant::now();
    let tmp = Temp::new();
    let native = tmp.0.join("compiler");
    let entry = "compiler/gneiss/compiler/cli.gneiss";
    build(entry, "native", &native);
    fs::write(
        tmp.0.join("dep.gneiss"),
        "(module dep) (export value) (decl value : Int) (define value 41)",
    )
    .unwrap();
    let programs = [
        "(module one) (import dep) (decl main : [String] -> Int) (define (main args) (+ dep.value 1))",
        "(module two) (import dep) (import gneiss.vec as v) (decl main : [String] -> Int) (define (main args) (v.len [dep.value 2]))",
        r#"(module three) (import dep)
        (define-sig S (type T) (decl bump : T -> T))
        (define-struct M : (S :where [T Int]) (type T = Int)
          (decl bump : T -> T) (define (bump x) (+ x 1)))
        (define-record Score :derive [Eq Show] [points : Int])
        (decl main : [String] -> Int)
        (define (main args)
          (match (do [x (Some (M.bump dep.value))] (Some (Score x)))
            [(Some s) (if (eq? s (Score 42)) 42 0)] [None 0]))"#,
    ];
    for (index, source) in programs.iter().enumerate() {
        let path = tmp.0.join(format!("case{index}.gneiss"));
        fs::write(&path, source).unwrap();
        let mut vm = cli("run", "seed");
        vm.arg(entry)
            .args(["--", "emit-core", "--root"])
            .arg(&tmp.0)
            .args(["--root", "stdlib"])
            .arg(&path);
        let vm = success("VM emit-core", vm.output().unwrap());
        let native_output = Command::new(&native)
            .args(["emit-core", "--root"])
            .arg(&tmp.0)
            .args(["--root", "stdlib"])
            .arg(&path)
            .output()
            .unwrap();
        parity(&format!("case {index}"), &vm, &native_output);
        let core =
            gneiss::core::sexp::parse_core(0, std::str::from_utf8(&vm.stdout).unwrap()).unwrap();
        gneiss::core::verify::verify(&core).unwrap();
    }
    eprintln!("compiler dogfood {:?}", start.elapsed());
}

#[test]
fn build_paths_roots_frontends_and_no_cache() {
    let start = Instant::now();
    let tmp = Temp::new();
    let first = tmp.0.join("first root");
    let second = tmp.0.join("second root");
    let dest = tmp.0.join("dir with spaces");
    for dir in [&first, &second, &dest] {
        fs::create_dir(dir).unwrap();
    }
    fs::write(
        first.join("a.gneiss"),
        "(module a) (export x) (decl x : Int) (define x 20)",
    )
    .unwrap();
    fs::write(
        second.join("b.gneiss"),
        "(module b) (export x) (decl x : Int) (define x 22)",
    )
    .unwrap();
    let entry = tmp.0.join("main.gneiss");
    fs::write(&entry, "(module main) (import a) (import b) (decl main : [String] -> Int) (define (main args) (io-println (int->str (+ a.x b.x))) 0)").unwrap();
    let mut outputs = Vec::new();
    for frontend in ["seed", "self-hosted"] {
        let exe = dest.join(format!("my app {frontend}"));
        success(
            frontend,
            cli("build", frontend)
                .arg("--no-cache")
                .arg("-I")
                .arg(&first)
                .arg("-I")
                .arg(&second)
                .arg("-o")
                .arg(&exe)
                .arg(&entry)
                .output()
                .unwrap(),
        );
        outputs.push(success(frontend, Command::new(exe).output().unwrap()));
    }
    assert_eq!(outputs[0].stdout, b"42\n");
    parity("frontends", &outputs[0], &outputs[1]);
    eprintln!("CLI dogfood {:?}", start.elapsed());
}
