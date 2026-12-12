use gneiss::{
    live::{LiveSession, PublishOutcome},
    span::Span,
    vm::{
        heap::Value,
        host_io::{HostError, HostIo, SandboxHostIo},
    },
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

fn session() -> LiveSession {
    LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app) (define (inc n) (+ n 1))".into(),
    )]))
    .unwrap()
}

// Trigger the actual server flag at an observable bytecode point, without
// wall-clock races. The trace is outside the transactional live VM clone.
#[derive(Default)]
struct Interrupt {
    flag: Arc<AtomicBool>,
    trace: RefCell<String>,
}
impl HostIo for Interrupt {
    fn write_stdout(&self, text: &str) -> Result<(), String> {
        self.trace.borrow_mut().push_str(text);
        if text == "ready" {
            self.flag.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
    fn write_stderr(&self, s: &str) -> Result<(), String> {
        SandboxHostIo.write_stderr(s)
    }
    fn read_file(&self, p: &str) -> Result<String, HostError> {
        SandboxHostIo.read_file(p)
    }
    fn write_file(&self, p: &str, s: &str) -> Result<(), HostError> {
        SandboxHostIo.write_file(p, s)
    }
    fn read_bytes(&self, p: &str) -> Result<Vec<u8>, HostError> {
        SandboxHostIo.read_bytes(p)
    }
    fn write_bytes(&self, p: &str, b: &[u8]) -> Result<(), HostError> {
        SandboxHostIo.write_bytes(p, b)
    }
    fn is_file(&self, p: &str) -> Result<bool, HostError> {
        SandboxHostIo.is_file(p)
    }
    fn read_line(&self) -> Result<Option<String>, String> {
        SandboxHostIo.read_line()
    }
}

#[test]
fn cc_p8_ctrl_c_drains_inside_out_and_retains_repl_roots() {
    let mut live = session();
    live.eval(None, "(fn [n] (+ n 40))", Some("saved")).unwrap();
    let host = Rc::new(Interrupt::default());
    live.vm.set_host_io(host.clone());
    live.vm.cancel = Some(host.flag.clone());
    let expr = r#"(with-switch (fn [outer]
      (switch-on-release outer (fn [_] (io-print "outer")))
      (with-switch (fn [inner]
        (switch-on-release inner (fn [_] (io-print "inner")))
        (let [a (chan-make 0) [b : Chan Int] (chan-make 0)
              sender (fiber-fork inner (fn [_] (chan-send a 42)))
              _ (fiber-fork inner (fn [_] (chan-recv b)))
              _ (fiber-fork inner (fn [_] (fiber-await sender)))]
          (fiber-yield ()) (io-print "ready") (fiber-await sender))))))"#;
    let trap = live.eval(None, expr, None).unwrap_err();
    assert_eq!(trap.message, "execution interrupted");
    let call = "(fiber-await sender)";
    let start = expr.rfind(call).unwrap();
    assert_eq!(trap.span, Span::new(1, start, start + call.len()));
    assert_eq!(&*host.trace.borrow(), "readyinnerouter");
    host.flag.store(false, Ordering::SeqCst);
    live.gc_revisions();
    assert_eq!(
        live.eval(None, "(saved 2)", None).unwrap().value,
        Value::Int(42)
    );
}

#[test]
fn cc_p11_gc_parked_payloads_hook_done_and_publication() {
    let mut live = session();
    let before = live.vm.heap.collections;
    let expr = r#"(let [c (chan-make 0) queue (chan-make 1)
        result (with-switch (fn [s]
          (let [label (str-concat "hook" "!")
                _ (switch-on-release s (fn [_] (io-print label)))
                _ (chan-send queue (fn [n] (inc (+ n 10))))
                h (fiber-fork s (fn [_] (fn [n] (inc (+ n 20)))))
                _ (fiber-fork s (fn [_] (chan-send c (fn [n] (inc (+ n 30))))))]
            (fiber-yield ())
            (let [_ (vec-from-fn 5000 (fn [i] (int->str i)))]
              (match (Pair (chan-recv c) (chan-recv queue))
                [(Pair (Ok f) (Ok g)) (Pair h (+ (f 0) (g 0)))]
                [_ (panic "channels")])))))]
        (match result [(Ok pair) pair] [_ (panic "switch")]))"#;
    let output = live.eval(None, expr, Some("kept")).unwrap();
    assert!(live.vm.heap.collections > before);
    assert_eq!(output.stdout, "hook!");
    let read = "(match kept [(Pair h n) (match (fiber-await h) [(Ok f) (+ n (f 0))] [_ 0])])";
    assert_eq!(live.eval(None, read, None).unwrap().value, Value::Int(63));
    assert!(matches!(
        live.define_form("app", "(define (inc n) (+ n 2))"),
        PublishOutcome::Published { .. }
    ));
    live.gc_revisions();
    assert_eq!(live.eval(None, read, None).unwrap().value, Value::Int(64));
}
