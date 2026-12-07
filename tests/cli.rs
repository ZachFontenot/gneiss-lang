use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
// Each test thread owns its compiler cache and removes it on thread teardown.
struct TestCache(std::path::PathBuf);
impl TestCache {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-cli-cache-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TestCache {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
thread_local! {
    static CACHE: TestCache = TestCache::new();
}
fn gneiss_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .env("GNEISS_NO_CACHE", "0")
        .env("GNEISS_CACHE_DIR", CACHE.with(|cache| cache.0.clone()))
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB");
    command
}
struct File(std::path::PathBuf);
impl File {
    fn new(source: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-cli-{}-{}.gneiss",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
#[test]
fn run_propagates_exit_code_arguments_and_output() {
    let file = File::new("(module cli) (define (main args) (io-println (get 0 args)) (len args))");
    let output = gneiss_command()
        .arg("run")
        .arg(&file.0)
        .args(["--", "hello", "world"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(output.stdout, b"hello\n");
    assert!(output.stderr.is_empty());
}
#[test]
fn check_does_not_execute_initializers() {
    let file =
        File::new("(module cli) (define x (panic \"must not execute\")) (define (main args) x)");
    let output = gneiss_command().arg("check").arg(&file.0).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
}
#[test]
fn errors_and_usage_fail_cleanly() {
    let file = File::new("(module cli)\n(decl say : String -> Unit)\n(define (say s) (io-println s))\n(define bad (say 42))");
    let output = gneiss_command().arg("check").arg(&file.0).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.starts_with("-- TYPE MISMATCH ----"), "{error}");
    for part in [
        format!("{}:4:18", file.0.display()).as_str(),
        "4 | (define bad (say 42))",
        "|                  ^^ expected `String`, got `Int`",
        "The 1st argument to `say` has the wrong type",
        "2 | (decl say : String -> Unit)",
        "Hint: Convert an `Int` to a `String` with `int->str`.",
    ] {
        assert!(error.contains(part), "{part:?} missing from {error}");
    }
    let unknown = gneiss_command().arg("unknown").output().unwrap();
    assert_eq!(unknown.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&unknown.stderr).contains(
        "unknown command \"unknown\"; expected check, run, emit-core, verify-core, run-core, serve, repl, or fmt (--sysroot <dir>)"
    ));
}

#[test]
fn exit_codes_never_wrap_into_success() {
    for (value, expected) in [
        (0, 0),
        (1, 1),
        (255, 255),
        (256, 1),
        (-1, 1),
        (i64::MIN, 1),
        (i64::MAX, 1),
    ] {
        let file = File::new(&format!("(module cli) (define (main args) {value})"));
        let output = gneiss_command().arg("run").arg(&file.0).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(expected),
            "main returned {value}"
        );
        assert!(output.stdout.is_empty());
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn missing_main_checks_but_run_fails_cleanly() {
    let file = File::new("(module cli) (define answer 42)");
    let checked = gneiss_command().arg("check").arg(&file.0).output().unwrap();
    assert_eq!(checked.status.code(), Some(0));
    assert!(checked.stdout.is_empty() && checked.stderr.is_empty());
    let run = gneiss_command().arg("run").arg(&file.0).output().unwrap();
    assert_eq!(run.status.code(), Some(1));
    assert!(run.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("unknown global cli.main"),
        "{:?}",
        run
    );
}

#[test]
fn eprintln_uses_process_stderr() {
    let file = File::new("(module cli) (define (main args) (io-eprintln \"diagnostic é\") 0)");
    let output = gneiss_command().arg("run").arg(&file.0).output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty());
    assert_eq!(output.stderr, "diagnostic é\n".as_bytes());
}

#[test]
fn print_writes_exact_stdout_without_trailing_newline() {
    let file = File::new("(module cli) (define (main args) (io-print \"exact é\") 0)");
    let output = gneiss_command().arg("run").arg(&file.0).output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(output.stdout, "exact é".as_bytes());
    assert!(output.stderr.is_empty());
}

#[test]
fn read_line_handles_lf_crlf_and_eof_from_piped_stdin() {
    use std::{io::Write, process::Stdio};
    let file = File::new(
        r#"(module cli) (define (main args)
      (match (io-read-line ()) [(Some line) (io-println line)] [None (io-println "EOF")])
      (match (io-read-line ()) [(Some _) 7] [None 0]))"#,
    );
    for (input, expected) in [
        ("hello é\n", "hello é\n"),
        ("hello é\r\n", "hello é\n"),
        ("", "EOF\n"),
    ] {
        let mut child = gneiss_command()
            .arg("run")
            .arg(&file.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(0));
        assert_eq!(output.stdout, expected.as_bytes());
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn run_loads_multiple_modules_from_disk() {
    struct Dir(std::path::PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Dir(std::env::temp_dir().join(format!(
        "gneiss-cli-modules-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(dir.0.join("lib")).unwrap();
    fs::write(
        dir.0.join("lib/numbers.gneiss"),
        "(module lib.numbers) (export answer) (define answer 40)",
    )
    .unwrap();
    fs::write(dir.0.join("lib/math.gneiss"), "(module lib.math) (import lib.numbers as n) (export answer) (define answer (+ n.answer 2))").unwrap();
    let entry = dir.0.join("entry.gneiss");
    fs::write(&entry, "(module entry) (import lib.math [answer]) (define (main args) (io-println (int->str answer)) 0)").unwrap();
    let output = gneiss_command().arg("run").arg(entry).output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"42\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn check_and_run_accept_repeated_source_root_options() {
    struct Dir(std::path::PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Dir(std::env::temp_dir().join(format!(
        "gneiss-cli-roots-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    for root in ["app", "first/shared", "second/shared"] {
        fs::create_dir_all(dir.0.join(root)).unwrap();
    }
    fs::write(
        dir.0.join("first/shared/value.gneiss"),
        "(module shared.value) (export answer) (define answer 40)",
    )
    .unwrap();
    fs::write(
        dir.0.join("second/shared/value.gneiss"),
        "(module shared.value) (export answer) (define answer 99)",
    )
    .unwrap();
    fs::write(
        dir.0.join("second/shared/extra.gneiss"),
        "(module shared.extra) (export delta) (define delta 2)",
    )
    .unwrap();
    let entry = dir.0.join("app/main.gneiss");
    for option in ["--root", "-I"] {
        for command in ["check", "run"] {
            fs::write(&entry, "(module entry) (import shared.value [answer]) (define (main args) (io-println (int->str answer)) 0)").unwrap();
            let output = gneiss_command()
                .arg(command)
                .arg(option)
                .arg(dir.0.join("first"))
                .arg(&entry)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            assert_eq!(
                output.stdout,
                if command == "run" {
                    b"40\n".as_slice()
                } else {
                    b""
                }
            );
            assert!(output.stderr.is_empty());

            fs::write(&entry, "(module entry) (import shared.value [answer]) (import shared.extra [delta]) (define (main args) (io-println (get 0 args)) (io-println (int->str (+ answer delta))) 0)").unwrap();
            let mut invocation = gneiss_command();
            invocation
                .arg(command)
                .arg(option)
                .arg(dir.0.join("first"))
                .arg("--root")
                .arg(dir.0.join("second"))
                .arg("-I")
                .arg(dir.0.join("first"))
                .arg(&entry);
            if command == "run" {
                invocation.args(["--", "--root"]);
            }
            let output = invocation.output().unwrap();
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            assert_eq!(
                output.stdout,
                if command == "run" {
                    b"--root\n42\n".as_slice()
                } else {
                    b""
                }
            );
            assert!(output.stderr.is_empty());
        }
    }
}

#[test]
fn root_options_require_paths_and_unknown_flags_fail_cleanly() {
    for command in ["check", "run", "emit-core"] {
        for option in ["--root", "-I"] {
            for suffix in [vec![], vec!["--root"], vec!["-I"], vec!["--"]] {
                let output = gneiss_command()
                    .args([command, option])
                    .args(suffix)
                    .output()
                    .unwrap();
                assert_eq!(output.status.code(), Some(1));
                assert!(output.stdout.is_empty());
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr),
                    format!("missing path argument for {option}\n")
                );
            }
        }
        for flag in ["--unknown", "-x"] {
            let output = gneiss_command().args([command, flag]).output().unwrap();
            assert_eq!(output.status.code(), Some(1));
            assert!(output.stdout.is_empty());
            assert_eq!(
                String::from_utf8_lossy(&output.stderr),
                format!("unknown flag {flag:?}\n")
            );
        }
    }
}

fn emit_file(source: &std::path::Path) -> File {
    let emitted = gneiss_command()
        .arg("emit-core")
        .arg(source)
        .output()
        .unwrap();
    assert_eq!(emitted.status.code(), Some(0), "{emitted:?}");
    assert!(emitted.stderr.is_empty());
    let text = String::from_utf8(emitted.stdout).unwrap();
    let core = gneiss::core::sexp::parse_core(0, &text).unwrap();
    assert_eq!(text, gneiss::core::sexp::format_core(&core));
    File::new(&text)
}

#[test]
fn stage_zero_fixtures_execute_identically_through_core_cli() {
    for number in 1..=6 {
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/positive/p{number}.gneiss"));
        // Keep the unchanged Stage 0 corpus in the bootstrap primitive scope
        // while exercising the shipped self-hosted CLI and Core round trip.
        let text = fs::read_to_string(&source).unwrap().replacen(
            &format!("(module p{number})"),
            &format!("(module gneiss.p{number})"),
            1,
        );
        let source = File::new(&text);
        let core = emit_file(&source.0);
        let verified = gneiss_command()
            .arg("verify-core")
            .arg(&core.0)
            .output()
            .unwrap();
        assert_eq!(verified.status.code(), Some(0), "{verified:?}");
        assert!(verified.stdout.is_empty() && verified.stderr.is_empty());
        let source_output = gneiss_command().arg("run").arg(&source.0).output().unwrap();
        let core_output = gneiss_command()
            .arg("run-core")
            .arg(&core.0)
            .output()
            .unwrap();
        assert_eq!(core_output.status.code(), source_output.status.code());
        assert_eq!(core_output.stdout, source_output.stdout);
        assert_eq!(core_output.stderr, source_output.stderr);
    }
}

#[test]
fn emit_core_loads_roots_and_run_core_passes_program_arguments() {
    struct Dir(std::path::PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Dir(std::env::temp_dir().join(format!(
        "gneiss-cli-core-roots-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir_all(dir.0.join("source")).unwrap();
    fs::create_dir_all(dir.0.join("libs/shared")).unwrap();
    fs::write(
        dir.0.join("libs/shared/value.gneiss"),
        "(module shared.value) (export answer) (define answer 40)",
    )
    .unwrap();
    let source = dir.0.join("source/main.gneiss");
    fs::write(&source, "(module app) (import shared.value [answer]) (define (main args) (io-println (get 0 args)) (+ answer (len args)))").unwrap();
    for option in ["--root", "-I"] {
        let emitted = gneiss_command()
            .args(["emit-core", option])
            .arg(dir.0.join("libs"))
            .arg(&source)
            .output()
            .unwrap();
        assert_eq!(emitted.status.code(), Some(0), "{emitted:?}");
        assert!(emitted.stderr.is_empty());
        let text = String::from_utf8(emitted.stdout).unwrap();
        assert_eq!(
            text,
            gneiss::core::sexp::format_core(&gneiss::core::sexp::parse_core(0, &text).unwrap())
        );
        let core = File::new(&text);
        let verified = gneiss_command()
            .arg("verify-core")
            .arg(&core.0)
            .output()
            .unwrap();
        assert_eq!(verified.status.code(), Some(0), "{verified:?}");
        let direct = gneiss_command()
            .args(["run", option])
            .arg(dir.0.join("libs"))
            .arg(&source)
            .args(["--", "--entry", "hello"])
            .output()
            .unwrap();
        let indirect = gneiss_command()
            .arg("run-core")
            .arg(&core.0)
            .args(["--", "--entry", "hello"])
            .output()
            .unwrap();
        assert_eq!(direct.status.code(), Some(42), "{direct:?}");
        assert_eq!(direct.stdout, b"--entry\n");
        assert_eq!(indirect.status.code(), direct.status.code());
        assert_eq!(indirect.stdout, direct.stdout);
        assert_eq!(indirect.stderr, direct.stderr);
    }
}

#[test]
fn hostile_core_is_verified_before_execution() {
    let cases = [
        ("(case [7 10 20] (lit [7 11 12] true) (prim \"Bool\") (prim \"Int\") [(lit-arm true (lit [7 13 14] 1))] (none))", "non-exhaustive Core Case"),
        ("(let-rec [7 10 20] [] [(rec 0 (fun (prim \"Int\") (prim \"Int\")) (lit [7 11 12] 0))] (lit [7 13 14] 1))", "Core LetRec requires a function type and syntactic Lam RHS"),
        ("(global [7 10 20] \"test.value\" [])", "undeclared Core global dependency"),
    ];
    for (body, reason) in cases {
        let text = format!("(core-program (version 1) (types) (defs (def \"test.value\" (scheme [] (prim \"Int\")) (deps) [7 1 2] (lit [7 1 2] 5)) (def \"test.main\" (scheme [] (prim \"Int\")) (deps) [7 3 4] {body})))");
        gneiss::core::sexp::parse_core(0, &text).unwrap();
        let file = File::new(&text);
        for command in ["verify-core", "run-core"] {
            let output = gneiss_command().arg(command).arg(&file.0).output().unwrap();
            assert_eq!(output.status.code(), Some(1));
            assert!(output.stdout.is_empty());
            assert_eq!(
                String::from_utf8_lossy(&output.stderr),
                format!("{reason} (file 7:10..20)\n")
            );
        }
    }
}

#[test]
fn run_core_validates_and_disambiguates_entries() {
    for suffix in [vec![], vec!["--"], vec!["--entry"]] {
        let output = gneiss_command()
            .args(["run-core", "--entry"])
            .args(suffix)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_eq!(output.stderr, b"missing value for --entry\n");
        assert!(output.stdout.is_empty());
    }
    let empty = File::new("(core-program (version 1) (types) (defs))");
    for suffix in [vec![], vec!["--"], vec!["--entry"]] {
        let output = gneiss_command()
            .arg("run-core")
            .arg(&empty.0)
            .arg("--entry")
            .args(suffix)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_eq!(output.stderr, b"missing value for --entry\n");
        assert!(output.stdout.is_empty());
    }
    let output = gneiss_command()
        .arg("run-core")
        .arg(&empty.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        output.stderr,
        b"no *.main definition; specify --entry <def-id>\n"
    );
    assert!(output.stdout.is_empty());

    let first = File::new("(module first) (define (main args) (io-println (get 0 args)) 17)");
    let second = File::new("(module second) (define (main args) 23)");
    let first_core = emit_file(&first.0);
    let second_core = emit_file(&second.0);
    let mut core =
        gneiss::core::sexp::parse_core(0, &fs::read_to_string(&first_core.0).unwrap()).unwrap();
    let other =
        gneiss::core::sexp::parse_core(0, &fs::read_to_string(&second_core.0).unwrap()).unwrap();
    core.defs.extend(other.defs);
    let combined = File::new(&gneiss::core::sexp::format_core(&core));
    let output = gneiss_command()
        .arg("run-core")
        .arg(&combined.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        output.stderr,
        b"multiple *.main definitions; specify --entry <def-id>\n"
    );
    assert!(output.stdout.is_empty());
    for before_file in [false, true] {
        let mut command = gneiss_command();
        command.arg("run-core");
        if before_file {
            command.args(["--entry", "first.main"]);
        }
        command.arg(&combined.0);
        if !before_file {
            command.args(["--entry", "first.main"]);
        }
        let output = command.args(["--", "chosen"]).output().unwrap();
        assert_eq!(output.status.code(), Some(17), "{output:?}");
        assert_eq!(output.stdout, b"chosen\n");
        assert!(output.stderr.is_empty());
    }
    let output = gneiss_command()
        .arg("run-core")
        .arg(&combined.0)
        .args(["--entry", "second.main"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(23), "{output:?}");
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
}

#[test]
fn imported_parse_failures_retain_the_imported_source() {
    let imported = File::new("(module broken)\n(define bad [");
    // File owns a unique filename. Its stem is a legal module identifier.
    let name = imported.0.file_stem().unwrap().to_str().unwrap();
    let entry = File::new(&format!("(module app) (import {name})"));
    for command in ["check", "run", "emit-core"] {
        let output = gneiss_command()
            .arg(command)
            .arg(&entry.0)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let text = String::from_utf8(output.stderr).unwrap();
        for part in [
            format!("{}:2:14", imported.0.display()).as_str(),
            "-- SYNTAX ERROR",
            "2 | (define bad [",
            "unclosed delimiter",
            "|             ^ opened here",
        ] {
            assert!(text.contains(part), "{part:?} missing from {text}");
        }
    }
}

#[test]
fn p2_8_frontend_selection_and_entry_contract() {
    let valid = File::new("(module gneiss.cli) (define (main args) (vec-len args))");
    for frontend in [None, Some("seed")] {
        for operation in ["check", "run", "emit-core"] {
            let mut command = gneiss_command();
            command.arg(operation).arg(&valid.0);
            if let Some(frontend) = frontend {
                command.args(["--frontend", frontend]);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            if operation == "emit-core" {
                let core =
                    gneiss::core::sexp::parse_core(0, std::str::from_utf8(&output.stdout).unwrap())
                        .unwrap();
                gneiss::core::verify::verify(&core).unwrap();
            }
        }
    }
    let invalid = File::new("(module cli)\n(define (main args) true)");
    for frontend in ["self-hosted", "seed"] {
        let output = gneiss_command()
            .args(["check", "--frontend", frontend])
            .arg(&invalid.0)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("TYPE MISMATCH"), "{stderr}");
        assert!(
            stderr.contains("Bool") && stderr.contains("Int"),
            "{stderr}"
        );
        assert!(
            stderr.contains(&format!("{}:2:1", invalid.0.display())),
            "{stderr}"
        );
        assert!(stderr.contains("(define (main args) true)"), "{stderr}");
    }
    let output = gneiss_command()
        .env("GNEISS_FRONTEND", "invalid")
        .arg("check")
        .arg(&valid.0)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("invalid frontend \"invalid\"; expected self-hosted or seed"));
    let output = gneiss_command()
        .env("GNEISS_FRONTEND", "invalid")
        .args(["check", "--frontend", "seed"])
        .arg(&valid.0)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = gneiss_command()
        .args(["check", "--frontend", "invalid"])
        .arg(&valid.0)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("invalid frontend \"invalid\"; expected self-hosted or seed"));
}
