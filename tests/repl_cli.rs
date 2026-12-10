//! R1–R8 / RN1–RN4: terminal clients exercise the authoritative live wire kernel.
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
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
        let path = std::env::temp_dir().join(format!(
            "gneiss-repl-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Process(Child);
impl Process {
    fn finish(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = self.0.try_wait().unwrap() {
                assert!(status.success(), "child failed: {status}");
                return;
            }
            assert!(Instant::now() < deadline, "client/server did not exit");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn command(cwd: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    command
        .current_dir(cwd)
        .env_remove("GNEISS_FRONTEND")
        .env_remove("GNEISS_HOME")
        .env_remove("GNEISS_LIB")
        .env_remove("GNEISS_EVAL_FUEL")
        .env_remove("GNEISS_CACHE_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn repl(cwd: &Path, args: &[&str], input: &str) -> Output {
    let started = Instant::now();
    let mut child = Process(command(cwd).arg("repl").args(args).spawn().unwrap());
    child
        .0
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    // All transcripts are small enough to fit in the OS pipe buffers.
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "REPL did not exit for {input:?}");
        std::thread::sleep(Duration::from_millis(1));
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    child
        .0
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut stdout)
        .unwrap();
    child
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_end(&mut stderr)
        .unwrap();
    eprintln!("REPL transcript elapsed: {:?}", started.elapsed());
    Output {
        status,
        stdout,
        stderr,
    }
}

const LOCAL: &[&str] = &["--frontend", "seed", "--no-stdlib"];

fn transcript(output: Output) -> String {
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        output.status.success(),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    let text = format!("{stdout}{stderr}");
    assert!(
        !text.contains("[g"),
        "piped input must omit prompts: {text}"
    );
    assert!(
        !text.contains('\u{1b}'),
        "piped output contains ANSI: {text}"
    );
    assert!(!text.contains("... "), "piped continuation prompt: {text}");
    text
}

fn contains(text: &str, expected: &str) {
    assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
}

#[test]
fn r1_r2_balanced_forms_evaluation_publication_and_commands() {
    let dir = TempDir::new();
    let text = transcript(repl(
        &dir.0,
        LOCAL,
        r#",help
(+ 20
  22)
(let [_ (io-println "captured output") _ (io-eprintln "captured error")] 7)
; Increment documentation.
(define (increment n) (+ n 1))
(increment 41)
,status
,modules
,module user
,doc increment
,quit
"#,
    ));
    contains(&text, "=> 42 : Int");
    contains(&text, "captured output\n=> 7 : Int");
    contains(&text, "captured error");
    contains(&text, "=> published gen 2 (user.increment)");
    contains(&text, "user.increment [def]");
    contains(&text, "Type: Int -> Int");
    contains(&text, "user  (in-memory)");
    contains(&text, "open candidates: none");
    contains(&text, "user");
    contains(&text, "roots");
    contains(&text, "gen");
    for command in [",bind", ",release", ",load", ",repair", ",shutdown"] {
        contains(&text, command);
    }
}

#[test]
fn r3_roots_closure_inspection_release_and_collection() {
    let dir = TempDir::new();
    let text = transcript(repl(
        &dir.0,
        LOCAL,
        r#",bind spaced "two  spaces"
(str-byte-len spaced)
,bind policy (let [bias 3] (fn [amount] (+ bias amount)))
,roots
,inspect policy
(policy 2)
,release policy
,release spaced
,roots
,status
,gc
,quit
"#,
    ));
    contains(&text, "=> 11 : Int");
    contains(&text, "=> 5 : Int");
    for detail in [
        "policy",
        "code-status: anonymous",
        "calls-globals",
        "captures",
        "bias : Int = 3",
        "(fn [amount] (+ bias amount))",
        "Retaining paths:",
    ] {
        contains(&text, detail);
    }
    contains(&text, "(no live roots)");
    contains(&text, "spaced : String  (gen 1)");
    contains(&text, "released");
    contains(&text, "GC reclaimed: heap=");
    contains(&text, "roots: 0");
}

#[test]
fn r4_load_reads_a_relative_path_in_the_client_directory() {
    let dir = TempDir::new();
    dir.write(
        "loaded.gneiss",
        "(module loaded)\n; Loaded answer documentation.\n(define answer 73)\n",
    );
    let text = transcript(repl(
        &dir.0,
        LOCAL,
        ",load loaded.gneiss\n,modules\n,module loaded\nanswer\n,doc answer\n,quit\n",
    ));
    contains(&text, "loaded");
    contains(&text, "=> 73 : Int");
    contains(&text, "loaded.answer");
    contains(&text, "Loaded answer documentation.");
    contains(&text, "loaded.gneiss");
}

#[test]
fn explicit_entry_selects_its_module_before_imports() {
    let dir = TempDir::new();
    dir.write(
        "aaa.gneiss",
        "(module aaa)\n(export number)\n(define number 40)\n",
    );
    dir.write(
        "app.gneiss",
        "(module app)\n(import aaa)\n(define answer (+ aaa.number 2))\n",
    );
    let text = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "app.gneiss"],
        "answer\n,quit\n",
    ));
    contains(&text, "=> 42 : Int");
}

#[test]
fn r5_incompatible_record_repair_migrates_a_retained_root_atomically() {
    let dir = TempDir::new();
    dir.write(
        "app.gneiss",
        "(module app)\n(define-record Box [n : Int])\n(define (make n) (Box n))\n",
    );
    let text = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "app.gneiss"],
        r#",module app
,bind b (make 42)
(define-record Box [n : Int] [label : String])
,repair
(define (make n) (Box n "new"))
,repair migrate b (box-n b) => (Box old "migrated")
,repair commit
(box-n b)
(box-label b)
,inspect b
,doc Box
,status
,quit
"#,
    ));
    contains(&text, "Candidate #1");
    contains(&text, "[live-value-obstacle] root `b`");
    contains(&text, "app.Box [record]");
    contains(&text, "TypeId:");
    contains(&text, "Fields:");
    contains(&text, "condition(s) remaining");
    contains(&text, "READY TO COMMIT (run ,repair commit)");
    contains(&text, "=> committed gen");
    contains(&text, "=> 42 : Int");
    contains(&text, "=> \"migrated\" : String");
}

#[test]
fn r6_r7_tcp_quit_preserves_remote_generation_and_roots_shutdown_stops_server() {
    let dir = TempDir::new();
    let mut server = Process(
        command(&dir.0)
            .args([
                "serve",
                "--frontend",
                "seed",
                "--no-stdlib",
                "--listen",
                "127.0.0.1:0",
            ])
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut ready = String::new();
        BufReader::new(stdout).read_line(&mut ready).unwrap();
        let _ = sender.send(ready);
    });
    let ready = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    let port = ready
        .trim()
        .strip_prefix("(server-ready (port ")
        .and_then(|s| s.strip_suffix("))"))
        .expect("canonical server-ready announcement");
    let address = format!("127.0.0.1:{port}");
    let first = transcript(repl(
        &dir.0,
        &["--connect", &address],
        "(define answer 42)\n,bind shared (+ answer 1)\n,status\n,quit\n",
    ));
    contains(&first, "=> 43 : Int");
    assert!(
        server.0.try_wait().unwrap().is_none(),
        ",quit killed attached server"
    );
    let second = transcript(repl(
        &dir.0,
        &["--connect", &address],
        ",roots\nshared\nanswer\n,status\n,shutdown\n",
    ));
    contains(&second, "shared");
    contains(&second, "=> 43 : Int");
    contains(&second, "=> 42 : Int");
    // Both publications observe generation 2 after the named definition.
    contains(&first, "gen: 2");
    contains(&second, "gen: 2");
    server.finish();
}

#[test]
fn r8_broken_explicit_entry_starts_user_with_a_repair_checklist() {
    let dir = TempDir::new();
    dir.write("broken.gneiss", "(module broken)\n(define value unknown)\n");
    let text = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "broken.gneiss"],
        ",status\n(+ 1 2)\n,repair\n,quit\n",
    ));
    contains(&text, "Candidate #1");
    contains(&text, "condition(s) remaining");
    contains(&text, "unknown");
    contains(&text, "=> 3 : Int");
    contains(&text, "module: user");
    contains(&text, "gen: 1");
    let checklist = text.find("condition(s) remaining").unwrap();
    let evaluated = text.find("=> 3 : Int").unwrap();
    assert!(
        checklist < evaluated,
        "startup checklist must be immediate: {text}"
    );
}

#[test]
fn rn1_rn2_remote_address_and_startup_conflicts_are_clean_cli_errors() {
    let dir = TempDir::new();
    let output = repl(&dir.0, &["--connect", "192.0.2.1:1234"], "");
    assert!(!output.status.success());
    contains(&String::from_utf8(output.stderr).unwrap(), "loopback");
    for tail in [
        vec!["--root", "."],
        vec!["-I", "."],
        vec!["--sysroot", "."],
        vec!["--no-stdlib"],
        vec!["--no-cache"],
        vec!["--frontend", "seed"],
        vec!["--manifest", "."],
        vec!["entry.gneiss"],
    ] {
        let mut args = vec!["--connect", "127.0.0.1:1"];
        args.extend(tail);
        let output = repl(&dir.0, &args, "");
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr).unwrap();
        contains(&error, "--connect");
        assert!(
            !error.contains("Connection refused"),
            "flags must be checked before connecting: {error}"
        );
    }
}

#[test]
fn rn3_rn4_bad_commands_and_delimiters_recover_without_corrupting_session() {
    let dir = TempDir::new();
    let text = transcript(repl(
        &dir.0,
        LOCAL,
        ",unknown\n,bind\n,bind name\n)\n([)]\n,module absent\n(+ 20 22)\n,quit\n",
    ));
    contains(&text, "unknown");
    contains(&text, "bind");
    contains(&text, "mismatched closing delimiter at 0..1");
    contains(&text, "mismatched closing delimiter at 2..3");
    assert_eq!(
        text.matches("usage: ,bind <name> <expr>").count(),
        2,
        "{text}"
    );
    contains(&text, "absent");
    contains(&text, "=> 42 : Int");
}

#[test]
fn repair_lifecycle_load_release_replace_rebase_and_discard() {
    let dir = TempDir::new();
    dir.write(
        "app.gneiss",
        "(module app)\n(define-record Box [n : Int])\n(define (make n) (Box n))\n",
    );
    dir.write("proposed.gneiss", "(module app)\n(define-record Box [n : Int] [label : String])\n(define (make n) (Box n \"loaded\"))\n");
    let text = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "app.gneiss"],
        r#",bind b (make 42)
,bind snapshot b
,bind scalar 0
(define-record Box [n : Int] [label : String])
,repair shelve
,repair rebase
,load proposed.gneiss
,repair release snapshot
,repair replace scalar 99
,repair migrate b (box-n b) => (Box old "migrated")
,repair commit
scalar
(box-n b)
(define-record Box [n : Int] [label : String] [extra : Int])
,repair discard
(box-label b)
,quit
"#,
    ));
    for expected in [
        "=> shelved candidate #1 (run ,repair rebase to resume)",
        "Candidate #1 (base gen",
        "committed",
        "=> discarded candidate #2",
        "=> 99 : Int",
        "=> 42 : Int",
        "=> \"migrated\" : String",
    ] {
        contains(&text, expected);
    }
    assert!(!text.contains("error:"), "repair commands failed: {text}");
}

#[test]
fn local_manifest_publication_survives_client_restart() {
    let dir = TempDir::new();
    let first = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "--manifest", "image"],
        "(define saved 73)\n,status\n,quit\n",
    ));
    contains(&first, "gen: 2");
    let second = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "--manifest", "image"],
        "saved\n,status\n,quit\n",
    ));
    contains(&second, "=> 73 : Int");
    contains(&second, "gen: 2");
}

#[test]
fn syntactically_broken_entry_can_be_reloaded_and_committed_from_disk() {
    let dir = TempDir::new();
    let broken_source = "(module broken)\n(define value 42\n";
    dir.write("broken.gneiss", broken_source);
    let mut child = Process(
        command(&dir.0)
            .args(["repl", "--frontend", "seed", "--no-stdlib", "broken.gneiss"])
            .spawn()
            .unwrap(),
    );
    let stdout = child.0.stdout.take().unwrap();
    let (sender, receiver) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            match sender.send(line.unwrap()) {
                Ok(()) => (),
                Err(_) => break,
            }
        }
    });
    // Wait for the startup candidate before replacing the file. This proves the
    // malformed source is retained under its original path in that candidate.
    let mut checklist = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    checklist.push_str(&receiver.recv_timeout(Duration::from_secs(5)).unwrap());
    contains(&checklist, "condition(s) remaining");
    contains(&checklist, "broken.gneiss");
    contains(&checklist, "unclosed delimiter");
    contains(
        &checklist,
        &format!("{}..{}", broken_source.len(), broken_source.len()),
    );
    dir.write("broken.gneiss", "(module broken)\n(define value 42)\n");
    child
        .0
        .stdin
        .take()
        .unwrap()
        .write_all(b",load broken.gneiss\n,repair commit\n,module broken\nvalue\n,quit\n")
        .unwrap();
    child.finish();
    reader.join().unwrap();
    let text = receiver.into_iter().collect::<Vec<_>>().join("\n");
    let mut stderr = String::new();
    child
        .0
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(stderr.is_empty(), "{stderr}");
    contains(&text, "READY TO COMMIT (run ,repair commit)");
    contains(&text, "=> committed gen");
    contains(&text, "=> 42 : Int");
    assert!(!text.contains("error:"), "reload repair failed: {text}");
}

#[cfg(unix)]
#[test]
fn tty_editing_history_completion_and_interrupt() {
    let dir = TempDir::new();
    // Python's standard-library PTY support avoids unsafe test code and a
    // platform-specific `script` command. Every read has a deadline; Popen's
    // finally block reaps the REPL even when an assertion fails.
    let script = r#"
import os, pty, select, subprocess, sys, time
history = os.path.join(sys.argv[2], 'history')
def run(recall):
    master, slave = pty.openpty()
    env = dict(os.environ, TERM='xterm', GNEISS_HISTORY_FILE=history, GNEISS_NO_HISTORY='0')
    child = subprocess.Popen([sys.argv[1], 'repl', '--frontend', 'seed', '--no-stdlib'], stdin=slave, stdout=slave, stderr=slave, env=env, cwd=sys.argv[2])
    os.close(slave)
    pending = b''
    def until(marker):
        nonlocal pending
        data = pending
        pending = b''
        deadline = time.monotonic() + 3
        while marker not in data:
            remaining = deadline - time.monotonic()
            assert remaining > 0, (marker, data)
            assert select.select([master], [], [], remaining)[0], (marker, data)
            data += os.read(master, 65536)
            if b'\x1b[6n' in data:
                os.write(master, b'\x1b[1;1R')
                data = data.replace(b'\x1b[6n', b'')
        end = data.index(marker) + len(marker)
        pending = data[end:]
        return data[:end]
    try:
        until(b'user[g1]> ')
        if recall:
            os.write(master, b'\x1b[A\x1b[A\r')
            until(b'=> 42 : Int')
            until(b'user[g1]> ')
        else:
            os.write(master, b'(+ 20 2)\x1b[D\x7f22\r')
            until(b'=> 42 : Int')
            until(b'user[g1]> ')
            os.write(master, b'\x1b[A\r')
            until(b'=> 42 : Int')
            until(b'user[g1]> ')
            os.write(master, b'(broken\x03')
            until(b'user[g1]> ')
            os.write(master, b',bi\t value 42\r')
            until(b'=> 42 : Int')
            until(b'user[g1]> ')
            os.write(master, b',inspect val\t\r')
            until(b'42 : Int')
            until(b'user[g1]> ')
            os.write(master, b'(+ 20 22)\r')
            until(b'=> 42 : Int')
            until(b'user[g1]> ')
        os.write(master, b'\x04' if recall else b',quit\r')
        deadline = time.monotonic() + 3
        while child.poll() is None:
            assert time.monotonic() < deadline, 'REPL did not exit'
            if select.select([master], [], [], 0.001)[0]:
                try: os.read(master, 65536)
                except OSError: pass
        assert child.returncode == 0
    finally:
        if child.poll() is None: child.kill()
        child.wait()
        os.close(master)
run(False)
run(True)
assert os.path.isfile(history)
"#;
    let started = Instant::now();
    let output = Command::new("python3")
        .args(["-c", script, env!("CARGO_BIN_EXE_gneiss")])
        .arg(&dir.0)
        .output()
        .expect("Python 3 is required for the Unix PTY smoke test");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    eprintln!(
        "PTY smoke elapsed: {:?} {}",
        started.elapsed(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn piped_input_never_reads_or_writes_history() {
    let dir = TempDir::new();
    let history = dir.write("history", "untouched\n");
    let mut child = Process(
        command(&dir.0)
            .arg("repl")
            .args(LOCAL)
            .env("GNEISS_HISTORY_FILE", &history)
            .env("GNEISS_NO_HISTORY", "0")
            .spawn()
            .unwrap(),
    );
    child
        .0
        .stdin
        .take()
        .unwrap()
        .write_all(b"42\n,quit\n")
        .unwrap();
    child.finish();
    assert_eq!(fs::read_to_string(history).unwrap(), "untouched\n");
}

#[test]
fn server_errors_show_codes_reasons_and_source_spans_then_recover() {
    let dir = TempDir::new();
    let text = transcript(repl(&dir.0, LOCAL, "(/ 1 0)\nmissing\n(+ 20 22)\n,quit\n"));
    contains(
        &text,
        "error [runtime-trap] (<input>:1:1 (0..7)): division by zero",
    );
    contains(
        &text,
        "error [invalid-request] (<input>:1:1 (0..7)): unknown value `missing`",
    );
    contains(&text, "=> 42 : Int");
}

#[test]
fn incompatible_caller_checklist_names_the_definition_and_types() {
    let dir = TempDir::new();
    dir.write(
        "app.gneiss",
        "(module app)\n(define (f x) (+ x 1))\n(define (g x) (+ (f x) 1))\n",
    );
    let text = transcript(repl(
        &dir.0,
        &["--frontend", "seed", "--no-stdlib", "app.gneiss"],
        "(define (f x) \"changed\")\n,repair\n,quit\n",
    ));
    contains(&text, "[incompatible-caller] app.g");
    contains(&text, "expected");
    contains(&text, "got");
    contains(&text, "app.gneiss:3:1");
}
