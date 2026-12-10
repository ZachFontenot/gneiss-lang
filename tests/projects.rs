//! External project acceptance: all fixtures live outside the repository.
use gneiss::{
    project::{self, ProjectDep, Sysroot, SysrootPkg},
    span::Span,
};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = Self(std::env::temp_dir().join(format!(
            "gneiss-project-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        fs::create_dir_all(&dir.0).unwrap();
        dir
    }
    fn write(&self, path: &str, text: &str) -> PathBuf {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
// Repeated commands in one test share a hermetic cache with RAII cleanup.
thread_local! {
    static CACHE: TempDir = TempDir::new();
}
fn command(cwd: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .current_dir(cwd)
        .env("GNEISS_NO_CACHE", "0")
        .env("GNEISS_CACHE_DIR", CACHE.with(|cache| cache.0.clone()))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB");
    command
}
fn run(cwd: &Path, args: &[&str]) -> Output {
    command(cwd).args(args).output().unwrap()
}
fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}
fn failure(output: Output, reason: &str) -> String {
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(reason), "{stderr}");
    stderr
}
const SCRIPT: &str = "(module main)\n(import gneiss.str as str)\n(import gneiss.vec as vec)\n(define (main args) (if (str= (str.trim \" x \") \"x\") (vec.len (vec.map (fn [x] x) args)) 1))\n";
#[test]
fn prj_p1_standalone_and_stdlib_flags() {
    let dir = TempDir::new();
    dir.write("main.gneiss", SCRIPT);
    success(run(&dir.0, &["run", "main.gneiss"]));
    let stderr = failure(
        run(&dir.0, &["check", "--no-stdlib", "main.gneiss"]),
        "module file not found",
    );
    assert!(stderr.contains("main.gneiss:2:1"), "{stderr}");
    assert!(
        stderr.contains("  2 | (import gneiss.str as str)\n    | ^^^^^^^^^^^^^^^^^^^^^^^^^^\n"),
        "{stderr}"
    );
    success(run(
        &dir.0,
        &[
            "check",
            "--no-stdlib",
            "--root",
            concat!(env!("CARGO_MANIFEST_DIR"), "/stdlib"),
            "main.gneiss",
        ],
    ));
}
#[test]
fn no_stdlib_preserves_default_frontend_and_explicit_seed() {
    let dir = TempDir::new();
    dir.write(
        "main.gneiss",
        "(module main)\n(define (first (Pair a _)) a)\n(define (main _) (first (Pair 0 1)))\n",
    );
    // Pin a full sysroot so installation discovery cannot hide the regression.
    let sysroot = env!("CARGO_MANIFEST_DIR");
    success(run(
        &dir.0,
        &["run", "--sysroot", sysroot, "--no-stdlib", "main.gneiss"],
    ));
    let stderr = failure(
        run(
            &dir.0,
            &[
                "check",
                "--sysroot",
                sysroot,
                "--no-stdlib",
                "--frontend",
                "seed",
                "main.gneiss",
            ],
        ),
        "expected identifier",
    );
    assert!(stderr.contains("main.gneiss:2:16"), "{stderr}");
    assert!(
        stderr.contains("  2 | (define (first (Pair a _)) a)\n    |                ^^^^^^^^^^\n"),
        "{stderr}"
    );
}
#[test]
fn prj_p2_optional_packages_are_isolated() {
    let dir = TempDir::new();
    for module in ["gneiss.reader", "gneiss.compiler.infer"] {
        dir.write(
            "main.gneiss",
            &format!("(module main)\n(import {module} as dependency)\n(define (main _) 0)\n"),
        );
        let stderr = failure(
            run(&dir.0, &["check", "main.gneiss"]),
            "module file not found",
        );
        assert!(stderr.contains("main.gneiss:2:1"), "{stderr}");
        assert!(
            stderr.contains(&format!("(import {module} as dependency)")),
            "{stderr}"
        );
    }
}
#[test]
fn prj_p3_default_entry_from_root_and_subdirectory() {
    let dir = TempDir::new();
    dir.write(
        "gneiss-project.sexp",
        "(project (name \"app\") (roots [\"src\"]) (entry \"src/main.gneiss\"))",
    );
    dir.write(
        "src/main.gneiss",
        "(module main)\n(import local as local)\n(define (main _) local.answer)\n",
    );
    dir.write(
        "src/local.gneiss",
        "(module local) (export answer) (define answer 0)",
    );
    fs::create_dir_all(dir.0.join("nested/deep")).unwrap();
    for cwd in [&dir.0, &dir.0.join("nested/deep")] {
        for verb in ["check", "run", "emit-core"] {
            success(run(cwd, &[verb]));
        }
    }
    assert_eq!(
        project::find_manifest(&dir.0.join("src/main.gneiss")),
        Some(dir.0.join("gneiss-project.sexp"))
    );
    let no_entry = TempDir::new();
    no_entry.write("gneiss-project.sexp", "(project (name \"empty\"))");
    failure(run(&no_entry.0, &["check"]), "missing entry file");
}
#[test]
fn prj_p4_transitive_paths_and_sysroot_packages() {
    let dir = TempDir::new();
    dir.write("app/gneiss-project.sexp", "(project (name \"app\") (entry \"src/main.gneiss\") (deps [\"shared\" (path \"../shared\")] [\"compiler\" (sysroot \"compiler\")]))");
    dir.write("shared/gneiss-project.sexp", "(project (name \"shared\") (deps [\"leaf\" (path \"../leaf\")] [\"tools\" (sysroot \"tools\")]))");
    dir.write(
        "shared/src/shared.gneiss",
        "(module shared) (import leaf as leaf) (export answer) (define answer leaf.answer)",
    );
    dir.write("leaf/gneiss-project.sexp", "(project (name \"leaf\"))");
    dir.write(
        "leaf/src/leaf.gneiss",
        "(module leaf) (export answer) (define answer 0)",
    );
    dir.write("app/src/main.gneiss", "(module main)\n(import shared as shared)\n(import gneiss.reader as reader)\n(import gneiss.compiler.uf as uf)\n(define (main _) shared.answer)\n");
    success(run(&dir.0.join("app"), &["run"]));
    // A compiler-only opt-in must supply reader even without a tools dependency.
    dir.write(
        "shared/gneiss-project.sexp",
        "(project (name \"shared\") (deps [\"leaf\" (path \"../leaf\")]))",
    );
    success(run(&dir.0.join("app"), &["check"]));
}
#[test]
fn prj_p5_external_formatter() {
    let dir = TempDir::new();
    let path = dir.write("main.gneiss", "(module main) (define (main _) 0)");
    let formatted = success(run(&dir.0, &["fmt", "main.gneiss"]));
    assert_eq!(formatted, "(module main)\n(define (main _) 0)\n");
    failure(
        run(&dir.0, &["fmt", "--check", "main.gneiss"]),
        "unformatted: main.gneiss",
    );
    success(run(&dir.0, &["fmt", "--write", "main.gneiss"]));
    assert_eq!(fs::read_to_string(path).unwrap(), formatted);
    success(run(&dir.0, &["fmt", "--check", "main.gneiss"]));
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
#[test]
fn prj_p6_server_loads_project_and_stdlib() {
    let dir = TempDir::new();
    dir.write(
        "gneiss-project.sexp",
        "(project (name \"app\") (roots [\"src\"]))",
    );
    dir.write(
        "src/local.gneiss",
        "(module local) (export answer) (define answer 42)",
    );
    let mut server = Server(
        command(&dir.0)
            .args(["serve", "--stdio"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    let stdin = server.0.stdin.as_mut().unwrap();
    for (index, (request, expected)) in [
        (
            r#"(req 1 load-module (path "buffer.gneiss") (source "(module buffer) (import local as local) (import gneiss.str as str) (define answer (if (str= (str.trim \" x \") \"x\") local.answer 0))"))"#,
            "(res 1 (ok",
        ),
        (
            r#"(req 2 eval (module "buffer") (expr "answer"))"#,
            "(value \"42\")",
        ),
        ("(req 3 shutdown)", "(shutdown true)"),
    ].into_iter().enumerate() {
        writeln!(stdin, "{request}").unwrap();
        stdin.flush().unwrap();
        let response = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(response.contains(expected), "{response}");
        assert!(response.starts_with(&format!("(res {} (ok ", index + 1)), "{response}");
        gneiss::syntax::lexer::read(0, &response).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = server.0.try_wait().unwrap() {
            assert!(status.success(), "server exited with {status}");
            break;
        }
        // On timeout, Server's Drop guard kills and reaps the child.
        assert!(
            Instant::now() < deadline,
            "server failed to exit after shutdown"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
#[test]
fn prj_n1_n2_n3_schema_errors_have_exact_spans() {
    let dir = TempDir::new();
    for (source, reason, offending) in [
        ("(project (name \"x\")", "unclosed delimiter", ""),
        ("(project (name \"\"))", "non-empty string", "\"\""),
        (
            "(project (name \"x\") (name \"y\"))",
            "duplicate project clause",
            "name",
        ),
        (
            "(project (name \"x\") (unknown 1))",
            "unknown project clause",
            "unknown",
        ),
        (
            "(project (name \"x\") (deps [\"d\" (sysroot \"bogus\")]))",
            "expected \"tools\" or \"compiler\"",
            "\"bogus\"",
        ),
        (
            "(project (name \"x\") (deps [\"d\" (path \"a\")] [\"d\" (path \"b\")]))",
            "duplicate dependency name",
            "\"d\"",
        ),
        (
            "(project (name \"x\") (deps [\"\" (path \"a\")]))",
            "non-empty string",
            "\"\"",
        ),
        (
            "(project (name \"x\") (deps [\"d\"]))",
            "name and a spec",
            "[\"d\"]",
        ),
        (
            "(project (name \"x\") (roots (\"src\")))",
            "bracketed vector",
            "(\"src\")",
        ),
        (
            "(project (name \"x\") (entry \"/absolute\"))",
            "relative path",
            "\"/absolute\"",
        ),
        (
            "(project (name \"x\") (deps [\"d\" (url \"x\")]))",
            "path or sysroot",
            "url",
        ),
        ("(project)", "missing required name", "(project)"),
        (
            "(project (name \"x\")) (project)",
            "single (project",
            "(project)",
        ),
        (
            "[project (name \"x\")]",
            "parenthesized form",
            "[project (name \"x\")]",
        ),
    ] {
        let error = project::parse_manifest(7, &dir.0, source).unwrap_err();
        assert!(error.message.contains(reason), "{source}: {error}");
        assert_eq!(error.title.as_deref(), Some("PROJECT MANIFEST ERROR"));
        let start = source.rfind(offending).unwrap();
        assert_eq!(
            error.span,
            Span::new(7, start, start + offending.len()),
            "{source}"
        );
    }
}
#[test]
fn prj_n4_n5_dependency_failures() {
    let dir = TempDir::new();
    dir.write(
        "a/gneiss-project.sexp",
        "(project (name \"a\") (deps [\"b\" (path \"../b\")]))",
    );
    let error = project::resolve_roots(None, &dir.0.join("a"), &[], None, false).unwrap_err();
    assert!(
        error.contains("path dependency directory does not exist"),
        "{error}"
    );
    assert!(error.contains("../b"), "{error}");
    dir.write(
        "b/gneiss-project.sexp",
        "(project (name \"b\") (deps [\"a\" (path \"../a\")]))",
    );
    let error = project::resolve_roots(None, &dir.0.join("a"), &[], None, false).unwrap_err();
    let a = dir.0.join("a").canonicalize().unwrap();
    let b = dir.0.join("b").canonicalize().unwrap();
    assert!(
        error.contains(&format!(
            "cyclic path dependencies: {} -> {} -> {}",
            a.display(),
            b.display(),
            a.display()
        )),
        "{error}"
    );
}
#[test]
fn root_precedence_deduplication_defaults_and_package_errors() {
    let dir = TempDir::new();
    for path in [
        "app/src",
        "app/other",
        "dep/src",
        "leaf",
        "sys/stdlib/gneiss",
        "sys/tools/gneiss",
        "sys/compiler/gneiss/compiler",
    ] {
        fs::create_dir_all(dir.0.join(path)).unwrap();
    }
    dir.write("app/gneiss-project.sexp", "(project (name \"app\") (roots [\"src\" \"other\"]) (deps [\"dep\" (path \"../dep\")] [\"leaf\" (path \"../leaf\")] [\"compiler\" (sysroot \"compiler\")]))");
    dir.write(
        "dep/gneiss-project.sexp",
        "(project (name \"dep\") (deps [\"leaf\" (path \"../leaf\")]))",
    );
    let sysroot = project::discover_sysroot(Some(&dir.0.join("sys"))).unwrap();
    let resolved = project::resolve_roots(
        Some(Path::new("src/main.gneiss")),
        &dir.0.join("app"),
        &[PathBuf::from("other")],
        Some(&sysroot),
        true,
    )
    .unwrap();
    let actual: Vec<_> = resolved
        .roots
        .iter()
        .map(|p| p.canonicalize().unwrap())
        .collect();
    let expected: Vec<_> = [
        "app/other",
        "app/src",
        "dep/src",
        "leaf",
        "sys/compiler",
        "sys/tools",
        "sys/stdlib",
    ]
    .iter()
    .map(|p| dir.0.join(p).canonicalize().unwrap())
    .collect();
    assert_eq!(actual, expected);
    assert_eq!(resolved.entry, Some(dir.0.join("app/src/main.gneiss")));
    let minimal = Sysroot {
        stdlib: sysroot.stdlib,
        tools: None,
        compiler: None,
    };
    let error =
        project::resolve_roots(None, &dir.0.join("app"), &[], Some(&minimal), false).unwrap_err();
    assert!(
        error.contains("package \"compiler\" is unavailable"),
        "{error}"
    );
    let manifest = project::parse_manifest(
        0,
        &dir.0.join("app"),
        "(project (name \"x\") (deps [\"tools\" (sysroot \"tools\")]))",
    )
    .unwrap();
    assert_eq!(manifest.name, "x");
    assert_eq!(manifest.roots, vec![dir.0.join("app/src")]);
    assert_eq!(
        manifest.deps,
        vec![("tools".into(), ProjectDep::Sysroot(SysrootPkg::Tools))]
    );
    assert_eq!(
        project::parse_manifest(0, &dir.0.join("leaf"), "(project (name \"x\"))")
            .unwrap()
            .roots,
        vec![dir.0.join("leaf/.")]
    );
}
#[test]
fn sysroot_environment_and_explicit_precedence() {
    let dir = TempDir::new();
    // Each possible stdlib exposes a different value so precedence is observable.
    for (root, value) in [("explicit/stdlib", 11), ("home/stdlib", 12), ("legacy", 13)] {
        dir.write(
            &format!("{root}/gneiss/marker.gneiss"),
            &format!("(module gneiss.marker) (export value) (define value {value})"),
        );
    }
    dir.write(
        "main.gneiss",
        "(module main) (import gneiss.marker as marker) (define (main _) marker.value)",
    );
    let mut cmd = command(&dir.0);
    let output = cmd
        .env("GNEISS_HOME", dir.0.join("home"))
        .env("GNEISS_LIB", dir.0.join("legacy"))
        .args(["run", "main.gneiss"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(12),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = command(&dir.0)
        .env("GNEISS_LIB", dir.0.join("legacy"))
        .args(["run", "--frontend", "seed", "main.gneiss"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(13),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Legacy GNEISS_LIB overrides stdlib while compiler/tools still come from
    // development discovery. The default compiler therefore needs the complete
    // stdlib; the marker continues to identify which root was selected.
    for entry in fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("stdlib/gneiss")).unwrap()
    {
        let entry = entry.unwrap();
        if entry
            .path()
            .extension()
            .is_some_and(|extension| extension == "gneiss")
        {
            fs::copy(
                entry.path(),
                dir.0.join("legacy/gneiss").join(entry.file_name()),
            )
            .unwrap();
        }
    }
    let output = command(&dir.0)
        .env("GNEISS_LIB", dir.0.join("legacy"))
        .args(["run", "main.gneiss"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(13),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = command(&dir.0)
        .env("GNEISS_HOME", dir.0.join("home"))
        .env("GNEISS_LIB", dir.0.join("legacy"))
        .args(["run", "--sysroot", "explicit", "main.gneiss"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(11),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    failure(
        run(&dir.0, &["check", "--sysroot", "missing", "main.gneiss"]),
        "missing stdlib/gneiss",
    );
}

#[test]
fn installed_sysroot_precedes_development_fallback() {
    let dir = TempDir::new();
    fs::create_dir_all(dir.0.join("bin")).unwrap();
    let executable = dir.0.join("bin/gneiss");
    fs::copy(env!("CARGO_BIN_EXE_gneiss"), &executable).unwrap();
    dir.write(
        "share/gneiss/stdlib/gneiss/marker.gneiss",
        "(module gneiss.marker) (export value) (define value 14)",
    );
    dir.write(
        "main.gneiss",
        "(module main) (import gneiss.marker as marker) (define (main _) marker.value)",
    );
    let output = Command::new(executable)
        .current_dir(&dir.0)
        .env("GNEISS_NO_CACHE", "1")
        .env_remove("GNEISS_CACHE_DIR")
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .args(["run", "main.gneiss"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(14),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn relative_manifest_discovery_walks_above_the_start() {
    // Both calls use the runner's cwd, without changing process-global state.
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(
        project::find_manifest(Path::new(".")),
        project::find_manifest(&cwd)
    );
    assert_eq!(
        project::find_manifest(Path::new("src/main.rs")),
        project::find_manifest(&cwd.join("src/main.rs"))
    );
}

#[test]
fn p2_4_formatter_cache_hit_corruption_and_disable() {
    let dir = TempDir::new();
    dir.write("input.gneiss", "(module sample)\n(define  answer   42)\n");
    let cache = dir.0.join("cache");
    let fmt = |extra: &[&str]| {
        command(&dir.0)
            .env("GNEISS_NO_CACHE", "0")
            .env("GNEISS_CACHE_DIR", &cache)
            .arg("fmt")
            .args(extra)
            .arg("input.gneiss")
            .output()
            .unwrap()
    };
    let expected = success(fmt(&[]));
    assert_eq!(expected, "(module sample)\n(define answer 42)\n");
    let artifact = fs::read_dir(&cache)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let bytes = fs::read(&artifact).unwrap();
    let modified = fs::metadata(&artifact).unwrap().modified().unwrap();
    assert_eq!(success(fmt(&[])), expected);
    assert_eq!(
        fs::metadata(&artifact).unwrap().modified().unwrap(),
        modified
    );
    fs::write(&artifact, "corrupt Core").unwrap();
    assert_eq!(success(fmt(&[])), expected);
    assert_eq!(fs::read(&artifact).unwrap(), bytes);
    fs::remove_dir_all(&cache).unwrap();
    assert_eq!(success(fmt(&["--no-cache"])), expected);
    assert!(!cache.exists());
    assert_eq!(
        success(
            command(&dir.0)
                .env("GNEISS_NO_CACHE", "1")
                .env("GNEISS_CACHE_DIR", &cache)
                .args(["fmt", "input.gneiss"])
                .output()
                .unwrap()
        ),
        expected
    );
    assert!(!cache.exists());
}

#[test]
fn p2_8_minimal_sysroot_frontend_fallback_and_explicit_error() {
    let dir = TempDir::new();
    fs::create_dir_all(dir.0.join("minimal/stdlib/gneiss")).unwrap();
    dir.write("main.gneiss", "(module main) (define (main _) 0)");
    for operation in ["check", "run", "emit-core"] {
        success(run(
            &dir.0,
            &[operation, "--sysroot", "minimal", "main.gneiss"],
        ));
        failure(
            run(
                &dir.0,
                &[
                    operation,
                    "--sysroot",
                    "minimal",
                    "--frontend",
                    "self-hosted",
                    "main.gneiss",
                ],
            ),
            "self-hosted frontend requires sysroot packages compiler and tools",
        );
    }
    failure(
        run(
            &dir.0,
            &[
                "serve",
                "--stdio",
                "--sysroot",
                "minimal",
                "--frontend",
                "self-hosted",
            ],
        ),
        "self-hosted frontend requires sysroot packages compiler and tools",
    );
}
