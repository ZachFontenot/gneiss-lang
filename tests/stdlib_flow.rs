#[path = "support/temp.rs"]
mod temp;

use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
use temp::Temp;

fn run(body: &str) {
    let dir = Temp::new();
    let source = format!(
        r#"(module test)
(import gneiss.flow as flow)
(import gneiss.str as str)
(decl unwrap : Result String a -> a)
(define (unwrap result) (match result [(Ok x) x] [(Err message) (panic message)]))
(decl check : String -> Bool -> Unit)
(define (check name passed) (if passed () (panic name)))
(decl failure : String -> Result String a -> Unit)
(define (failure expected result)
  (match result [(Ok _) (panic expected)] [(Err message) (check message (str= expected message))]))
(decl main : [String] -> Int)
(define (main args)
  {body}
  0)"#
    );
    let entry = dir.write("test.gneiss", &source);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("stdlib");
    let program = resolve::load_with_roots(&entry, &[root]).unwrap();
    let core = infer::infer(&program).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
}

#[test]
fn framed_reads_preserve_trailing_bytes_and_line_endings() {
    run(r#"
    (let [src (mock-source (bytes-from-str "λ\r\n\nabc!defghij\r"))
          empty (bytes-from-str "") bang (bytes-from-str "!")]
      (failure "nonpositive read limit" (flow.read-line 0 src))
      (failure "nonpositive read limit" (flow.read-until bang -1 src))
      (failure "empty delimiter" (flow.read-until empty 1 src))
      (check "crlf" (match (unwrap (flow.read-line 4 src)) [(Some "λ") true] [_ false]))
      (check "blank" (match (unwrap (flow.read-line 1 src)) [(Some "") true] [_ false]))
      (check "delimiter" (bytes-eq (bytes-from-str "abc!") (unwrap (flow.read-until bang 4 src))))
      (check "raw" (bytes-eq (bytes-from-str "d") (unwrap (flow-read src 1))))
      (check "exact" (bytes-eq (bytes-from-str "ef") (unwrap (flow.read-exact 2 src))))
      (failure "input too large" (flow.read-line 2 src))
      (check "partial" (match (unwrap (flow.read-line 4 src)) [(Some "ij\r") true] [_ false]))
      (check "eof" (match (unwrap (flow.read-line 1 src)) [None true] [_ false]))
      (failure "invalid UTF-8" (flow.read-line 2 (mock-source (bytes-singleton 255))))
      (failure "input too large" (flow.read-line 1 (mock-source bang))))"#);
}

#[test]
fn read_until_traps_at_the_call_for_a_wrong_embedding_handle() {
    let call = "(flow-read-until src (bytes-singleton 10) 1)";
    let src = format!(
        "(module test)
      (decl read : Source -> Result String Bytes)
      (define (read src) {call})"
    );
    let core = infer::infer(&resolve::resolve_source(&src).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.initialize().unwrap();
    let read = vm.global(&DefId("test.read".into())).unwrap();
    let wrong = vm.string("not a source");
    let trap = vm.call(read, wrong).unwrap_err();
    let start = src.find(call).unwrap();
    assert_eq!(trap.message, "expected flow endpoint");
    assert_eq!(
        trap.span,
        gneiss::span::Span::new(0, start, start + call.len())
    );
}

#[test]
fn retained_tcp_source_rechecks_authority_before_returning_cached_bytes() {
    use gneiss::vm::{
        heap::Value,
        host_io::{SandboxHostIo, StdHostIo},
    };
    use std::rc::Rc;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let src = format!(
        r#"(module test)
      (decl open : Unit -> Source)
      (define (open _)
        (with-env (fn [env]
          (match (net-connect (env-net env) "{addr}" 1500)
            [(Ok (Pair input _))
              (match (flow-read-until input (bytes-singleton 33) 1)
                [(Ok _) input] [_ (panic "frame")])]
            [_ (panic "connect")]))))
      (decl probe : Source -> Int)
      (define (probe src)
        (match (Pair (flow-read src 1) (flow-read-until src (bytes-singleton 33) 1))
          [(Pair (Err "network denied") (Err "network denied")) 1]
          [(Pair (Ok b) (Ok end)) (if (bytes-eq (bytes-concat b end) (bytes-from-str "x!")) 2 0)]
          [_ 0]))"#
    );
    let core = infer::infer(&resolve::resolve_source(&src).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.set_host_io(Rc::new(StdHostIo::default()));
    vm.initialize().unwrap();
    let open = vm.global(&DefId("test.open".into())).unwrap();
    let probe = vm.global(&DefId("test.probe".into())).unwrap();
    let writer =
        std::thread::spawn(move || listener.accept().unwrap().0.write_all(b"!x!").unwrap());
    let input = vm.call(open, Value::Unit).unwrap();
    writer.join().unwrap();
    vm.set_host_io(Rc::new(SandboxHostIo));
    assert_eq!(vm.call(probe, input).unwrap(), Value::Int(1));
    vm.set_host_io(Rc::new(StdHostIo::default()));
    assert_eq!(vm.call(probe, input).unwrap(), Value::Int(2));
}

#[test]
fn remote_source_snapshot_keeps_read_ahead_and_unread_mock_tail() {
    use gneiss::vm::{heap::Value, vm::WorkerConfig};
    let source = format!(
        r#"(module test)
      (decl make : Unit -> Source)
      (define (make _)
        (match (with-switch (fn [s]
          (fiber-await (fiber-fork s (fn [_]
            (let [src (mock-source (bytes-from-str "!{}?"))]
              (match (flow-read-until src (bytes-from-str "!") 1)
                [(Ok _) src] [_ (panic "first")])))))))
          [(Ok (Ok src)) src] [_ (panic "fork")]))
      (decl consume : Source -> Int)
      (define (consume src)
        (match (flow-read-until src (bytes-from-str "?") 33001)
          [(Ok bytes) (bytes-len bytes)] [_ 0]))"#,
        "z".repeat(33000)
    );
    let core = infer::infer(&resolve::resolve_source(&source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    vm.set_worker_config(WorkerConfig::Count(4));
    vm.set_force_remote(true);
    vm.initialize().unwrap();
    let make = vm.global(&DefId("test.make".into())).unwrap();
    let consume = vm.global(&DefId("test.consume".into())).unwrap();
    let source = vm.call(make, Value::Unit).unwrap();
    assert!(vm.workers_spawned() > 0);
    assert_eq!(vm.call(consume, source).unwrap(), Value::Int(33001));
}

#[test]
fn binary_copy_and_fold_borrow_endpoints() {
    run(r#"
    (let [payload (bytes-concat (bytes-from-str (str.repeat 17000 "a"))
                                (bytes-concat (bytes-singleton 0) (bytes-singleton 255)))
          source (mock-source payload) sink (mock-sink ())
          count (fn [n chunk]
            (let [size (bytes-len chunk)]
              (if (and (int> size 0) (int<= size 8192)) (Ok (+ n size)) (Err "bad chunk"))))]
      (check "fold" (int= 17003 (unwrap (flow.fold-chunks count 1 (mock-source payload)))))
      (unwrap (flow.copy sink source))
      (check "copy" (bytes-eq payload (mock-contents sink)))
      (check "open source" (int= 0 (bytes-len (unwrap (flow-read source 1)))))
      (unwrap (flow.write-text sink "λ"))
      (unwrap (flow.write-line sink "a\n"))
      (check "open sink" (bytes-eq (bytes-concat payload (bytes-from-str "λa\n\n"))
                                   (mock-contents sink))))"#);
}

#[test]
fn frame_and_limit_boundaries_leave_the_correct_remainder() {
    run(r#"
    (let [frame (bytes-from-str (str.repeat 8193 "a"))
          source (mock-source (bytes-concat frame (bytes-from-str "bcdefg")))
          max 9223372036854775807]
      (failure "negative byte count" (flow.read-exact -1 source))
      (failure "negative byte count" (flow.read-all -1 source))
      (failure "negative byte count" (flow.read-text -1 source))
      (check "zero frame" (int= 0 (bytes-len (unwrap (flow.read-exact 0 source)))))
      (check "frame" (bytes-eq frame (unwrap (flow.read-exact 8193 source))))
      (check "next frame" (bytes-eq (bytes-from-str "b") (unwrap (flow.read-exact 1 source))))
      (failure "input too large" (flow.read-all 0 source))
      (failure "input too large" (flow.read-all 2 source))
      (check "exact limit" (str= "g" (unwrap (flow.read-text 1 source))))
      (check "zero limit" (str= "" (unwrap (flow.read-text 0 source))))
      (failure "unexpected EOF" (flow.read-exact max (mock-source frame)))
      (check "max limit" (bytes-eq frame (unwrap (flow.read-all max (mock-source frame))))))"#);
}

#[test]
fn utf8_decodes_after_byte_framing() {
    run(r#"
    (let [text (str-concat (str.repeat 8191 "a") "λ")]
      (check "split scalar" (str= text (unwrap (flow.read-text 8193 (mock-source (bytes-from-str text))))))
      (failure "input too large" (flow.read-text 1 (mock-source (bytes-from-str "λ"))))
      (failure "invalid UTF-8" (flow.read-text 1 (mock-source (bytes-singleton 255)))))"#);
}

#[test]
fn endpoint_and_callback_errors_stop_before_the_next_read() {
    run(r#"
    (let [input (bytes-from-str (str-concat (str.repeat 8192 "x") "tail"))
          source (mock-source input) other (mock-source input) sink (mock-sink ())]
      (unwrap (flow-close sink))
      (failure "flow closed" (flow.copy sink source))
      (check "write failure" (str= "tail" (unwrap (flow.read-text 4 source))))
      (failure "stop" (flow.fold-chunks (fn [_ chunk] (Err "stop")) () other))
      (check "callback failure" (str= "tail" (unwrap (flow.read-text 4 other))))
      (unwrap (flow-close-source source))
      (check "no read" (int= 0 (bytes-len (unwrap (flow.read-exact 0 source)))))
      (failure "flow closed" (flow.read-all 0 source))
      (failure "flow closed" (flow.read-exact 1 source))
      (failure "flow closed" (flow.read-text 1 source))
      (failure "flow closed" (flow.copy (mock-sink ()) source))
      (failure "flow closed" (flow.write-line sink "x")))"#);
}

#[test]
fn cli_copy_round_trips_binary_pipes() {
    let dir = Temp::new();
    let entry = dir.write(
        "test.gneiss",
        r#"(module test)
(import gneiss.flow as flow)
(decl main : [String] -> Int)
(define (main args)
  (with-env (fn [env]
    (match (flow.copy (env-stdout env) (env-stdin env))
      [(Ok ()) 0] [(Err message) (panic message)]))))"#,
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args([
            "run",
            "--frontend",
            "seed",
            "--sysroot",
            env!("CARGO_MANIFEST_DIR"),
        ])
        .arg(entry)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let input: Vec<_> = (0..=255u8).cycle().take(65537).collect();
    let mut stdin = child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        let bytes = &input;
        let writer = scope.spawn(move || stdin.write_all(bytes));
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        writer.join().unwrap().unwrap();
        assert!(output.stderr.is_empty());
        assert_eq!(output.stdout, input);
    });
}
