use gneiss::{
    core::ir::DefId,
    live::{Condition, LiveSession, PublishOutcome, SelfHostedFrontend},
    project::Sysroot,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, heap::Value, vm::Vm},
};
use std::{collections::BTreeMap, path::PathBuf, rc::Rc};

fn vm(source: &str) -> Vm {
    let core = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    Vm::new(compile::compile(&core).unwrap())
}

fn session(source: &str) -> LiveSession {
    LiveSession::from_sources(BTreeMap::from([("app".into(), source.into())])).unwrap()
}

#[test]
fn native_map_callback_parks_while_other_fibers_collect() {
    let source = r#"(module app)
      (define (main _)
        (let [ch (chan-make 0)
              result (with-switch (fn [s]
                (let [h (fiber-fork s (fn [_]
                          (vec-map (fn [n]
                            (fiber-yield ())
                            (match (chan-recv ch)
                              [(Ok x) (+ n x)] [_ 0])) [1 2 3])))
                      _ (fiber-fork s (fn [_]
                          (let [_ (vec-from-fn 20000 (fn [i] (int->str i)))]
                            (let [_ (chan-send ch 10) _ (chan-send ch 20)]
                              (chan-send ch 30)))))]
                  (fiber-await h))))]
          (match result
            [(Ok (Ok values)) (+ (vec-get 0 values) (+ (vec-get 1 values) (vec-get 2 values)))]
            [_ 0])))"#;
    let mut machine = vm(source);
    assert_eq!(machine.run(&DefId("app.main".into()), &[]).unwrap(), 66);
    assert!(machine.heap.collections > 0);
}

#[test]
fn independent_clocks_advance_by_remaining_delay() {
    let source = r#"(module app)
      (define (main _)
        (let [a (mock-clock 0) b (mock-clock 1000)
              _ (with-switch (fn [s]
                (let [_ (fiber-fork s (fn [_] (clock-sleep-ms a 10) (io-print (int->str (clock-now-ms a)))))
                      _ (fiber-fork s (fn [_] (clock-sleep-ms b 5)
                  (io-print (int->str (clock-now-ms a)))
                  (io-print ":")
                  (io-print (int->str (clock-now-ms b)))
                  (io-print ":")))] ())))]
          (clock-now-ms a)))"#;
    let mut machine = vm(source);
    assert_eq!(machine.run(&DefId("app.main".into()), &[]).unwrap(), 10);
    assert_eq!(machine.stdout, "5:1005:10");
}

#[test]
fn zero_sleep_yields_and_cancelled_timer_does_not_advance_clock() {
    let source = r#"(module app)
      (define (main _)
        (let [clk (mock-clock 7)
              _ (with-switch (fn [s]
                (let [long (fiber-fork s (fn [_] (clock-sleep-ms clk 999) (io-print "bad")))
                      _ (fiber-fork s (fn [_] (io-print "sibling")))]
                  (clock-sleep-ms clk 0)
                  (io-print "root")
                  (fiber-cancel long))))]
          (clock-now-ms clk)))"#;
    let mut machine = vm(source);
    assert_eq!(machine.run(&DefId("app.main".into()), &[]).unwrap(), 7);
    assert_eq!(machine.stdout, "siblingroot");
}

#[test]
fn deadline_overflow_reports_call_span() {
    let call = "(clock-sleep-ms clk 100)";
    let source = format!(
        "(module app) (define (main _) (let [clk (mock-clock 9223372036854775800) _ {call}] 0))"
    );
    let trap = vm(&source).run(&DefId("app.main".into()), &[]).unwrap_err();
    assert!(trap.message.contains("integer overflow"), "{trap}");
    let start = source.find(call).unwrap();
    assert_eq!(trap.span, Span::new(0, start, start + call.len()));
}

#[test]
fn schema_change_checks_channel_and_completed_fiber_roots() {
    let mut live = session("(module app) (define-record MyRec [n : Int])");
    live.eval(
        None,
        "(let [c (chan-make 1) _ (chan-send c (MyRec 1))] c)",
        Some("channel"),
    )
    .unwrap();
    live.eval(None, "(match (with-switch (fn [s] (fiber-fork s (fn [_] (MyRec 1))))) [(Ok h) h] [_ (panic \"switch\")])", Some("fiber")).unwrap();
    let outcome = live.define_form("app", "(define-record MyRec [n : Int extra : Int])");
    let PublishOutcome::NeedsRepair { conditions, .. } = outcome else {
        panic!("expected repair, got {outcome:?}");
    };
    for name in ["channel", "fiber"] {
        assert!(
            conditions
                .iter()
                .any(|c| matches!(c, Condition::LiveValueObstacle { root, .. } if root == name)),
            "{name}: {conditions:?}"
        );
    }
}

#[test]
fn cached_concurrent_define_test() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sysroot = Sysroot {
        stdlib: root.join("stdlib"),
        tools: Some(root.join("tools")),
        compiler: Some(root.join("compiler")),
    };
    let source = r#"(module gneiss.cc)
      (define-test concurrent
        (with-env (fn [env]
          (let [clk (env-clock env) source (mock-source (bytes-from-str "abc"))
                sink (mock-sink ()) mock (mock-env clk source sink)
                result (with-switch (fn [s]
                  (let [ch (chan-make 0)
                        _ (fiber-fork s (fn [_] (clock-sleep-ms clk 5) (chan-send ch 42)))]
                    (match (chan-recv ch) [(Ok n) n] [_ 0]))))
                first (flow-read (env-stdin mock) 2)
                _ (match first [(Ok b) (flow-write (env-stdout mock) b)] [_ (Err "read")])
                _ (flow-close sink) _ (flow-close sink)
                _ (flow-close-source source) _ (flow-close-source source)]
            (match (Pair result (Pair (flow-read source 1) (flow-write sink (bytes-from-str "x"))))
              [(Pair (Ok 42) (Pair (Err "flow closed") (Err "flow closed")))
                (and (int= (clock-now-ms clk) 5) (bytes-eq (mock-contents sink) (bytes-from-str "ab")))]
              [_ false])))))"#;
    let frontend = Rc::new(SelfHostedFrontend::new(&sysroot, true).unwrap());
    let mut live = LiveSession::from_sources_with_frontend(
        BTreeMap::from([("gneiss.cc".into(), source.into())]),
        frontend,
    )
    .unwrap();
    let first = live.run_tests(None, false, false).unwrap();
    assert_eq!(
        (first.passed, first.failed, first.cached),
        (1, 0, 0),
        "{first:?}"
    );
    let second = live.run_tests(None, false, false).unwrap();
    assert_eq!(
        (second.passed, second.failed, second.cached),
        (1, 0, 1),
        "{second:?}"
    );
}

#[test]
fn retained_root_survives_compatible_publication() {
    let mut live = session("(module app) (define (inc n) (+ n 1))");
    live.eval(None, "(fn [n] (inc n))", Some("saved")).unwrap();
    assert_eq!(
        live.eval(None, "(saved 40)", None).unwrap().value,
        Value::Int(41)
    );
    assert!(matches!(
        live.define_form("app", "(define (inc n) (+ n 2))"),
        PublishOutcome::Published { .. }
    ));
    live.gc_revisions();
    assert_eq!(
        live.eval(None, "(saved 40)", None).unwrap().value,
        Value::Int(42)
    );
}
