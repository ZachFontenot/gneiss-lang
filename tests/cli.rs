use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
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
    let file =
        File::new("(module cli) (define (main args) (io-println (vec-get 0 args)) (vec-len args))");
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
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
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("check")
        .arg(&file.0)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
}
#[test]
fn errors_and_usage_fail_cleanly() {
    let file = File::new("(module cli) (define (main args) (+ true 1))");
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("check")
        .arg(&file.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("cannot unify")
            && error.contains("Prim(Bool)")
            && error.contains("Prim(Int)"),
        "{error}"
    );
    assert!(error.contains("file 0:"), "{error}");
    let unknown = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("unknown")
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&unknown.stderr)
        .contains("unknown command \"unknown\"; expected check or run"));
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
        let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .arg("run")
            .arg(&file.0)
            .output()
            .unwrap();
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
    let checked = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("check")
        .arg(&file.0)
        .output()
        .unwrap();
    assert_eq!(checked.status.code(), Some(0));
    assert!(checked.stdout.is_empty() && checked.stderr.is_empty());
    let run = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("run")
        .arg(&file.0)
        .output()
        .unwrap();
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
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("run")
        .arg(&file.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty());
    assert_eq!(output.stderr, "diagnostic é\n".as_bytes());
}

#[test]
fn print_writes_exact_stdout_without_trailing_newline() {
    let file = File::new("(module cli) (define (main args) (io-print \"exact é\") 0)");
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("run")
        .arg(&file.0)
        .output()
        .unwrap();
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
        let mut child = Command::new(env!("CARGO_BIN_EXE_gneiss"))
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
    let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .arg("run")
        .arg(entry)
        .output()
        .unwrap();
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
            let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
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

            fs::write(&entry, "(module entry) (import shared.value [answer]) (import shared.extra [delta]) (define (main args) (io-println (vec-get 0 args)) (io-println (int->str (+ answer delta))) 0)").unwrap();
            let mut invocation = Command::new(env!("CARGO_BIN_EXE_gneiss"));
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
    for command in ["check", "run"] {
        for option in ["--root", "-I"] {
            for suffix in [vec![], vec!["--root"], vec!["-I"], vec!["--"]] {
                let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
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
            let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
                .args([command, flag])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(1));
            assert!(output.stdout.is_empty());
            assert_eq!(
                String::from_utf8_lossy(&output.stderr),
                format!("unknown flag {flag:?}\n")
            );
        }
    }
}
