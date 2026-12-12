use gneiss::{
    core::ir::DefId,
    live::{LiveSession, SelfHostedFrontend},
    project::Sysroot,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc};

fn compile_source(source: &str) -> Vm {
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    Vm::new(compile::compile(&core).unwrap())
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
