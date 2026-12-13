use gneiss::{
    core::ir::DefId,
    live::{LiveSession, SelfHostedFrontend},
    project::Sysroot,
    resolve,
    span::Span,
    types::infer,
    vm::{
        compile,
        heap::Value,
        host_io::{SandboxHostIo, StdHostIo},
        vm::{Vm, WorkerConfig},
    },
};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc};

fn compile_source(source: &str) -> Vm {
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    Vm::new(compile::compile(&core).unwrap())
}

#[test]
fn authorities_require_both_a_granted_env_and_a_current_process_host() {
    let mut vm = compile_source(
        r#"(module cc)
      (define (capture _) (with-env (fn [e] e)))
      (define (mock _) (mock-env (mock-clock 0) (mock-source (bytes-from-str "")) (mock-sink ())))
      (define (probe e)
        (match (Pair (fs-read (env-fs e) "../bad" -1) (net-connect (env-net e) "bad" 0))
          [(Pair (Err "filesystem denied") (Err "network denied")) 1]
          [(Pair (Err "invalid relative path") (Err "invalid socket address")) 2]
          [_ 0]))"#,
    );
    vm.initialize().unwrap();
    let capture = vm.global(&DefId("cc.capture".into())).unwrap();
    let mock = vm.global(&DefId("cc.mock".into())).unwrap();
    let probe = vm.global(&DefId("cc.probe".into())).unwrap();
    let live = vm.call(capture, Value::Unit).unwrap();
    assert_eq!(vm.call(probe, live).unwrap(), Value::Int(1));
    vm.set_host_io(Rc::new(StdHostIo::default()));
    assert_eq!(vm.call(probe, live).unwrap(), Value::Int(1));
    let denied = vm.call(mock, Value::Unit).unwrap();
    assert_eq!(vm.call(probe, denied).unwrap(), Value::Int(1));
    let granted = vm.call(capture, Value::Unit).unwrap();
    assert_eq!(vm.call(probe, granted).unwrap(), Value::Int(2));
    vm.set_host_io(Rc::new(SandboxHostIo));
    assert_eq!(vm.call(probe, granted).unwrap(), Value::Int(1));
    let sandbox = vm.call(capture, Value::Unit).unwrap();
    vm.set_host_io(Rc::new(StdHostIo::default()));
    assert_eq!(vm.call(probe, sandbox).unwrap(), Value::Int(1));
}

fn check_process_workers(source: &str) {
    for workers in [1, 3] {
        let mut vm = compile_source(source);
        vm.set_host_io(Rc::new(StdHostIo::default()));
        vm.set_worker_config(WorkerConfig::Count(workers));
        vm.set_force_remote(workers > 1);
        assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
        vm.collect(&[]);
        assert_eq!(vm.capability_count(), 0);
    }
}

#[test]
fn idle_virtual_timer_precedes_a_shorter_future_live_timer() {
    check_process_workers(
        r#"(module cc)
      (decl main : [String] -> Int)
      (define (main _) (with-env (fn [e]
        (match (with-switch (fn [s]
          (let [live (fiber-fork s (fn [_] (clock-sleep-ms (env-clock e) 500)))
                _ (fiber-yield ())]
            (clock-sleep-ms (mock-clock 0) 5000)
            (fiber-cancel live)
            (fiber-await live))))
          [(Ok (Err Cancelled)) 1] [_ 0]))))"#,
    );
}

#[test]
fn cancelling_parked_accept_revokes_its_wait_before_listener_close() {
    check_process_workers(
        r#"(module cc)
      (define (main _) (with-env (fn [e]
        (match (net-listen (env-net e) "127.0.0.1:0")
          [(Ok listener)
            (match (with-switch (fn [s]
              (let [pending (fiber-fork s (fn [_] (net-accept listener 1500)))]
                (clock-sleep-ms (env-clock e) 5)
                (fiber-cancel pending)
                (Pair (fiber-await pending) (net-close listener)))))
              [(Ok (Pair (Err Cancelled) (Ok ()))) 1] [_ 0])]
          [_ 0]))))"#,
    );
}

#[test]
fn parked_accept_allows_sibling_progress_and_transfers_stream_halves() {
    check_process_workers(
        r#"(module cc)
      (define (main _) (with-env (fn [e]
        (let [net (env-net e)]
          (match (net-listen net "127.0.0.1:0")
            [(Ok listener)
              (match (net-local-addr listener)
                [(Ok addr)
                  (match (with-switch (fn [s]
                    (let [server (fiber-fork s (fn [_] (net-accept listener 1500)))
                          _ (fiber-yield ())
                          client (net-connect net addr 1500)]
                      (match (Pair client (fiber-await server))
                        [(Pair (Ok (Pair input output)) (Ok (Ok (Pair src sink))))
                          (let [closed (Pair (flow-close output) (flow-write output (bytes-from-str "")))
                                eof (flow-read src 1)
                                sent (fiber-fork s (fn [_] (flow-write sink (bytes-from-str "x"))))]
                            (match (Pair closed (Pair eof (Pair (flow-read input 1) (fiber-await sent))))
                              [(Pair (Pair (Ok ()) (Err "flow closed")) (Pair (Ok end) (Pair (Ok b) (Ok (Ok ())))))
                                (and (int= 0 (bytes-len end)) (bytes-eq b (bytes-from-str "x")))]
                              [_ false]))]
                        [_ false]))))
                    [(Ok true) 1] [_ 0])]
                [_ 0])]
            [_ 0])))))"#,
    );
}

#[test]
fn cc_p10_define_test_uses_sandbox_clock_and_mock_streams() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sysroot = Sysroot {
        stdlib: root.join("stdlib"),
        tools: Some(root.join("tools")),
        compiler: Some(root.join("compiler")),
    };
    let source = r#"(module gneiss.cc)
      (define-test streams (with-env (fn [env]
        (let [clk (env-clock env) start (clock-now-ms clk)
              source (mock-source (bytes-from-str "abc")) sink (mock-sink ())
              mock (mock-env clk source sink)
              eof (flow-read (env-stdin env) 1)
              result (with-switch (fn [s]
                (fiber-fork s (fn [_]
                  (clock-sleep-ms clk 5)
                  (match (flow-read (env-stdin mock) 2)
                    [(Ok b) (flow-write (env-stdout mock) b)]
                    [_ (panic "read")])))))
              next (flow-read source 2) last (flow-read source 2)
              _ (flow-close sink) _ (flow-close sink) _ (flow-close-source source)]
          (match (Pair result (Pair eof (Pair next last)))
            [(Pair (Ok h) (Pair (Ok empty) (Pair (Ok c) (Ok end))))
              (match (Pair (fiber-await h) (Pair (flow-read source 1) (flow-write sink c)))
                [(Pair (Ok (Ok ())) (Pair (Err "flow closed") (Err "flow closed")))
                  (and (int= start 0) (and (int= (clock-now-ms clk) 5)
                    (and (bytes-eq (mock-contents sink) (bytes-from-str "ab"))
                      (and (bytes-eq c (bytes-from-str "c"))
                        (int= 0 (+ (bytes-len end) (bytes-len empty)))))))]
                [_ false])]
            [_ false])))))"#;
    let frontend = Rc::new(SelfHostedFrontend::new(&sysroot, true).unwrap());
    let mut live = LiveSession::from_sources_with_frontend(
        BTreeMap::from([("gneiss.cc".into(), source.into())]),
        frontend,
    )
    .unwrap();
    let report = live.run_tests(None, true, false).unwrap();
    assert_eq!((report.passed, report.failed), (1, 0), "{report:?}");
}

#[test]
fn virtual_timer_order_and_cancellation() {
    let mut vm = compile_source(
        r#"(module cc)
      (define (main _)
        (let [clock (mock-clock 10)
              _ (with-switch (fn [s]
                (let [long (fiber-fork s (fn [_] (clock-sleep-ms clock 999) (io-print "x")))
                      _ (fiber-fork s (fn [_] (clock-sleep-ms clock 5) (io-print "a")))
                      _ (fiber-fork s (fn [_] (clock-sleep-ms clock 5) (io-print "b")))]
                  (clock-sleep-ms clock 2) (fiber-cancel long) (io-print "c"))))]
          (clock-now-ms clock)))"#,
    );
    assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 15);
    assert_eq!(vm.stdout, "cab");
}

#[test]
fn cc_n7_to_n10_capability_trap_spans() {
    for (call, message) in [
        ("(flow-read src 0)", "nonpositive read limit"),
        ("(clock-sleep-ms clk -1)", "negative sleep duration"),
        ("(mock-clock -1)", "negative clock start"),
        ("(mock-contents out)", "expected mock sink"),
    ] {
        let source = format!(
            r#"(module cc)
          (define (main _) (with-env (fn [env]
            (let [src (mock-source (bytes-from-str "é")) clk (mock-clock 0)
                  out (env-stdout env) _ {call}] 0))))"#
        );
        let trap = compile_source(&source)
            .run(&DefId("cc.main".into()), &[])
            .unwrap_err();
        assert!(trap.message.contains(message), "{trap}");
        let start = source.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}
