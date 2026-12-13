use gneiss::{
    core::ir::DefId,
    live::{LiveSession, PublishOutcome},
    resolve,
    span::Span,
    types::infer,
    vm::{
        compile,
        heap::Value,
        host_io::{HostError, HostIo, SandboxHostIo},
        vm::{Vm, WorkerConfig},
    },
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    process::Command,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

fn configure(vm: &mut Vm) {
    vm.set_worker_config(WorkerConfig::Count(3));
    vm.set_force_remote(true);
}
fn compile_source(source: &str) -> Vm {
    let program = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&program).unwrap());
    configure(&mut vm);
    vm
}
fn main_id() -> DefId {
    DefId("cc.main".into())
}
fn run(body: &str) -> String {
    let mut vm = compile_source(&format!(
        "(module cc) (define (ignore _) ()) (define (main _) {body})"
    ));
    assert_eq!(
        vm.run(&main_id(), &[]).unwrap(),
        1,
        "{:?}",
        vm.last_fiber_trap()
    );
    assert_eq!(vm.workers_spawned(), 2);
    vm.stdout
}
#[test]
fn cc_p1_repeatable() {
    assert_eq!(
        run(r#"(match (with-switch (fn [s]
        (let [h (fiber-fork s (fn [_] (io-print "x") 42))
              j (fiber-fork s (fn [_] (Pair (fiber-await h) (fiber-await h))))]
          (fiber-await j))))
        [(Ok (Ok (Pair (Ok 42) (Ok 42)))) 1] [_ 0])"#),
        "x"
    );
}
#[test]
fn cc_p2_backpressure() {
    assert_eq!(
        run(r#"(match (with-switch (fn [s]
        (let [c (chan-make 1)]
          (ignore (fiber-fork s (fn [_] (ignore (chan-send c 1)) (ignore (chan-send c 2)) (io-print "sent"))))
          (fiber-yield ()) (io-print "recv")
          (Pair (chan-recv c) (chan-recv c)))))
        [(Ok (Pair (Ok 1) (Ok 2))) 1] [_ 0])"#),
        "recvsent"
    );
}
#[test]
fn cc_p3_rendezvous() {
    run(r#"(match (with-switch (fn [s]
        (let [c (chan-make 0) first (chan-try-send c 7)
              h (fiber-fork s (fn [_] (chan-recv c)))]
          (fiber-yield ())
          (Pair first (Pair (chan-try-send c 7) (fiber-await h))))))
        [(Ok (Pair None (Pair (Some (Ok ())) (Ok (Ok 7))))) 1] [_ 0])"#);
}
#[test]
fn remote_receive_preserves_local_switch_payload_and_backpressure() {
    for (capacity, parked) in [(1, false), (0, false), (0, true)] {
        // The payload pins the sender locally. Only the receiver belongs to
        // the failing inner scope, so we can inspect the channel afterwards.
        let delay = if parked {
            "(clock-sleep-ms (mock-clock 0) 2)"
        } else {
            "()"
        };
        let start = if parked {
            "()"
        } else {
            "(clock-sleep-ms (mock-clock 0) 1)"
        };
        let src = format!(
            r#"(module cc)
          (decl ignore : a -> Unit) (define (ignore _) ())
          (decl main : [String] -> Int)
          (define (main _)
            (match (with-switch (fn [outer]
              (let [c (chan-make {capacity}) ack (chan-make 1)
                    payload (fn [_] (switch-on-release outer (fn [_] ())) 42)
                    sender (fiber-fork outer (fn [_] {delay}
                      (ignore (chan-send c payload)) (chan-send ack 1)))
                    _ {start}
                    failed (with-switch (fn [inner]
                      (ignore (fiber-fork inner (fn [_] (ignore (chan-recv c)))))))
                    early (chan-try-recv ack)
                    item (chan-try-recv c)]
                (chan-close c)
                (match (Pair failed (Pair early item))
                  [(Pair (Err (Trapped "cannot transfer value: LocalSwitchCaptured"))
                         (Pair {expected} (Some (Ok f))))
                    (match (fiber-await sender) [(Ok (Ok ())) (f ())] [_ 0])]
                  [_ 0]))))
              [(Ok 42) 1] [_ 0]))"#,
            expected = if capacity == 0 {
                "None"
            } else {
                "(Some (Ok 1))"
            }
        );
        let mut vm = compile_source(&src);
        assert_eq!(
            vm.run(&main_id(), &[]).unwrap(),
            1,
            "{capacity} {parked}: {:?}",
            vm.last_fiber_trap()
        );
        let trap = vm.last_fiber_trap().unwrap();
        assert_eq!(trap.message, "cannot transfer value: LocalSwitchCaptured");
        let call = "(chan-recv c)";
        let start = src.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}
#[test]
fn remote_receive_skips_losing_switch_send() {
    // The guest parks both arms before the parent resumes. Probe its
    // channel immediately after winning, racing delivery of the Wake.
    run(r#"(match (with-switch (fn [s]
        (let [ready (chan-make 1) winner (chan-make 0)
              h (fiber-fork s (fn [_] (with-switch (fn [inner]
                (let [c (chan-make 0)
                      payload (fn [_] (switch-on-release inner (fn [_] ())))
                      _ (chan-send ready c)]
                  (match (select [(Send c payload) (Recv winner)])
                    [(Received 1 (Ok f)) (f ()) true] [_ false]))))))]
          (match (chan-recv ready)
            [(Ok c) (ignore (chan-send winner (fn [_] ())))
              (match (Pair (chan-try-recv c) (fiber-await h))
                [(Pair None (Ok (Ok true))) 1] [_ 0])]
            [_ 0]))))
        [(Ok n) n] [_ 0])"#);
}
#[test]
fn discarded_remote_channel_does_not_repeat_caught_transfer_trap_at_drain() {
    for pressure in ["()", "(ignore (vec-from-fn 5000 (fn [i] (int->str i))))"] {
        let src = format!(
            r#"(module cc)
            (decl ignore : a -> Unit) (define (ignore _) ())
            (decl main : [String] -> Int)
            (define (main _)
              (let [result (with-switch (fn [outer]
                      (let [h (fiber-fork outer (fn [_] (with-switch (fn [inner]
                              (let [c (chan-make 1)
                                    _ (chan-send c (fn [_] (switch-on-release inner (fn [_] ()))))]
                                c)))))]
                        (match (fiber-await h)
                          [(Ok (Ok c)) (with-switch (fn [_] (ignore (chan-recv c))))]
                          [_ (Ok ())]))))]
                {pressure}
                (match result
                  [(Ok (Err (Trapped "cannot transfer value: LocalSwitchCaptured"))) 1]
                  [_ 0])))"#
        );
        let mut vm = compile_source(&src);
        assert_eq!(vm.run(&main_id(), &[]).unwrap(), 1);
        let trap = vm.last_fiber_trap().unwrap();
        assert_eq!(trap.message, "cannot transfer value: LocalSwitchCaptured");
        let call = "(chan-recv c)";
        let start = src.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}
#[test]
fn parked_owner_collects_imported_channel_leases_during_rpc_stream() {
    let flood = r#"(module cc)
        (decl flood : Chan (Chan Int) -> Int -> Int)
        (define (flood c n)
          (if (int= n 0) 42
            (match (chan-try-send c (chan-make 0))
              [None (flood c (- n 1))] [_ 0])))
        (decl main : [String] -> Int)"#;
    let mut vm = compile_source(&format!(
        r#"{flood}
        (define (main _)
          (let [c (chan-make 0)]
            (match (with-switch (fn [s]
              (fiber-await (fiber-fork s (fn [_] (flood c 3000))))))
              [(Ok (Ok n)) n] [_ 0])))"#,
    ));
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 42);
    assert!(vm.heap.peak_live < 1100, "peak live: {}", vm.heap.peak_live);

    // Reverse the traffic so worker 0 owns the 3000 distinct exported
    // handles. Each remains a GC root until the parked peer releases it.
    let mut vm = compile_source(&format!(
        r#"{flood}
        (define (main _)
          (match (with-switch (fn [s]
            (let [ready (chan-make 1) done (chan-make 1)
                  _ (fiber-fork s (fn [_]
                    (let [_ (chan-send ready (chan-make 0))] (chan-recv done))))
                  result (match (chan-recv ready) [(Ok c) (flood c 3000)] [_ 0])
                  _ (chan-send done ())]
              result)))
            [(Ok n) n] [_ 0]))"#
    ));
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 42);
    assert!(
        vm.heap.peak_live < 2200,
        "exporter peak: {}",
        vm.heap.peak_live
    );
}
#[test]
fn revoked_guest_cannot_commit_before_its_scan_event() {
    // Self-cancellation goes to the handle owner. The guest is still in
    // its current turn when it issues the next RPC, ahead of Event::Scan.
    run(r#"(match (with-switch (fn [s]
        (let [handles (chan-make 1) c (chan-make 1)
              h (fiber-fork s (fn [_]
                (match (chan-recv handles)
                  [(Ok me) (fiber-cancel me) (ignore (chan-send c 9))]
                  [_ ()])))]
          (ignore (chan-send handles h))
          (Pair (fiber-await h) (chan-try-recv c)))))
        [(Ok (Pair (Err Cancelled) None)) 1] [_ 0])"#);
}
#[test]
fn revoked_guest_cannot_commit_local_send_before_scan() {
    run(r#"(match (with-switch (fn [s]
        (let [handles (chan-make 1) ready (chan-make 1)
              h (fiber-fork s (fn [_]
                (let [c (chan-make 1) _ (chan-send ready c)]
                  (match (chan-recv handles)
                    [(Ok me) (fiber-cancel me) (ignore (chan-send c 9))]
                    [_ ()]))))]
          (ignore (chan-send handles h))
          (match (chan-recv ready)
            [(Ok c) (match (Pair (fiber-await h) (chan-try-recv c))
              [(Pair (Err Cancelled) None) 1] [_ 0])]
            [_ 0]))))
        [(Ok n) n] [_ 0])"#);
}
#[test]
fn cc_p4_close() {
    run(r#"(let [c (chan-make 1)]
        (ignore (chan-send c 9))
        (match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_]
          (chan-close c) (chan-close c)
          (Pair (chan-try-recv c) (Pair (chan-try-recv c) (chan-send c 10))))))))
          [(Ok (Ok (Pair (Some (Ok 9)) (Pair (Some (Err ChanClosed)) (Err ChanClosed))))) 1] [_ 0]))"#);
}
#[test]
fn cc_p5_cross_owner_select() {
    run(r#"(let [a (chan-make 1) _ (chan-send a 8)]
      (match (with-switch (fn [outer] (fiber-await (fiber-fork outer (fn [_]
        (let [b (chan-make 1) _ (chan-send b 9)
              first (select [(Recv a) (Recv b)]) other (chan-recv b)]
          (with-switch (fn [s]
            (let [h (fiber-fork s (fn [_] (select [(Recv a) (Recv b)])))]
              (fiber-yield ()) (ignore (chan-send b 2)) (ignore (chan-send a 3))
              (Pair (Pair first other) (Pair (fiber-await h) (chan-try-recv a))))))))))))
        [(Ok (Ok (Ok (Pair (Pair (Received 0 (Ok 8)) (Ok 9))
                 (Pair (Ok (Received 1 (Ok 2))) (Some (Ok 3))))))) 1] [_ 0]))"#);
}
#[test]
fn select_never_matches_itself_and_cancellation_unlinks() {
    run(r#"(match (with-switch (fn [s]
        (let [a (chan-make 0) b (chan-make 0)
              h (fiber-fork s (fn [_] (select [(Send a 1) (Recv a) (Recv b)])))
              k (fiber-fork s (fn [_] (select [(Recv b) (Recv b)])))]
          (fiber-yield ()) (fiber-cancel k) (chan-close a)
          (Pair (fiber-await h) (Pair (fiber-await k) (chan-try-send b 3))))))
        [(Ok (Pair (Ok (Sent 0 (Err ChanClosed))) (Pair (Err Cancelled) None))) 1] [_ 0])"#);
}
#[test]
fn cc_p6_daemons() {
    assert_eq!(
        run(r#"(match (with-switch (fn [s]
        (switch-on-release s (fn [_] (io-print "A")))
        (switch-on-release s (fn [_] (io-print "B")))
        (ignore (fiber-fork s (fn [_] (fiber-yield ()) (io-print "N"))))
        (let [[c : Chan Int] (chan-make 0)] (fiber-fork-daemon s (fn [_] (chan-recv c))))))
        [(Ok h) (io-print "!") (match (fiber-await h) [(Err Cancelled) 1] [_ 0])]
        [_ 0])"#),
        "NBA!"
    );
}
#[test]
fn cc_p7_trap() {
    assert_eq!(
        run(r#"(let [handles (chan-make 2)
            result (with-switch (fn [s]
              (switch-on-release s (fn [_] (io-print "A")))
              (let [[c : Chan Int] (chan-make 0)
                    sibling (fiber-fork s (fn [_] (ignore (chan-recv c)) 1))
                    child (fiber-fork s (fn [_] (panic "boom")))]
                (ignore (chan-send handles sibling)) (ignore (chan-send handles child))
                (chan-recv c))))]
        (match (Pair result (Pair (chan-recv handles) (chan-recv handles)))
          [(Pair (Err (Trapped "boom")) (Pair (Ok sibling) (Ok child)))
            (match (Pair (fiber-await sibling) (fiber-await child))
              [(Pair (Err Cancelled) (Err (Trapped "boom"))) 1] [_ 0])]
          [_ 0]))"#),
        "A"
    );
}
#[test]
fn cc_p9_slices_and_total_fuel() {
    let source = r#"(module cc)
      (define (spin n) (if (int= n 0) () (spin (- n 1))))
      (define (work label) (io-print label) (spin 115) (io-print label))
      (define (main _)
        (let [_ (with-switch (fn [s]
          (switch-on-release s (fn [_] (io-print "!")))
          (let [_ (fiber-fork s (fn [_] (work "a") (fiber-yield ()) (io-print "c")))]
            (fiber-fork s (fn [_] (work "b"))))))]
        1))"#;
    let mut vm = compile_source(source);
    vm.fuel = Some(10000);
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 1);
    assert_eq!(vm.stdout, "ababc!");
    assert!(vm.fuel.unwrap() < 7952);
    vm.stdout.clear();
    vm.fuel = Some(1500);
    let trap = vm.run(&main_id(), &[]).unwrap_err();
    assert_eq!(trap.message, "execution fuel exhausted");
    assert_eq!(vm.fuel, Some(0));
    assert_eq!(vm.stdout, "ab!");
    let call = "(int= n 0)";
    let start = source.find(call).unwrap();
    assert_eq!(trap.span, Span::new(0, start, start + call.len()));
}
#[test]
fn cc_p10_sandbox() {
    let mut vm = compile_source(
        r#"(module cc) (define (main _)
      (with-env (fn [env]
        (let [clk (env-clock env) start (clock-now-ms clk) src (mock-source (bytes-from-str "abc")) out (mock-sink ())
              r (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_]
                (clock-sleep-ms clk 5)
                (match (flow-read src 2) [(Ok b) (flow-write out b)] [_ (panic "read")]))))))
              next (flow-read src 2) last (flow-read src 2)]
          (match (Pair r (Pair next last))
            [(Pair (Ok (Ok (Ok ()))) (Pair (Ok c) (Ok end)))
              (if (and (int= start 0) (and (int= (clock-now-ms clk) 5)
                    (and (bytes-eq (mock-contents out) (bytes-from-str "ab"))
                      (and (bytes-eq c (bytes-from-str "c")) (int= 0 (bytes-len end)))))) 1 0)]
            [_ 0])))))"#,
    );
    vm.set_host_io(Rc::new(SandboxHostIo));
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 1);
}
#[test]
fn lazy_constant_and_recursive_function() {
    let mut vm = compile_source(
        r#"(module cc) (define xs [42 2])
        (define (loop n) (if (int= 0 n) (vec-get 0 xs) (loop (- n 1))))
        (define (main _) (match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_] (+ (loop 4) (vec-get 1 xs)))))))
          [(Ok (Ok n)) n] [_ 0]))"#,
    );
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 44);
    assert_eq!(vm.workers_spawned(), 2);
}
#[test]
fn auto_is_lazy() {
    let mut vm = compile_source("(module cc) (define (main _) 42)");
    vm.set_worker_config(WorkerConfig::Auto);
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 42);
    assert_eq!(vm.workers_spawned(), 0);
}
fn session() -> LiveSession {
    let mut live = LiveSession::from_sources(BTreeMap::from([(
        "app".into(),
        "(module app) (define (inc n) (+ n 1))".into(),
    )]))
    .unwrap();
    configure(&mut live.vm);
    live
}
#[derive(Default)]
struct Interrupt {
    flag: Arc<AtomicBool>,
    trace: RefCell<String>,
}
impl HostIo for Interrupt {
    fn write_stdout(&self, s: &str) -> Result<(), String> {
        self.trace.borrow_mut().push_str(s);
        if s == "ready" {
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
fn cc_p8_live_interrupt() {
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
fn cc_p11_gc_and_publish() {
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
#[test]
fn cc_p12_shared_slice_and_switch_pinning() {
    let bytes = "abc".repeat(100);
    run(&format!(
        r#"(let [b (bytes-slice 1 301 (bytes-from-str "x{bytes}y"))
          c (chan-make 0) part (Pair b c) graph (Pair part part)]
        (match (with-switch (fn [s]
          (let [_ (fiber-fork s (fn [_]
                    (match graph [(Pair (Pair x reply) (Pair y _))
                      (chan-send reply (and (bytes-eq x y) (bytes-eq x (bytes-from-str "{bytes}"))))])))]
            (chan-recv c)))) [(Ok (Ok true)) 1] [_ 0]))"#
    ));
    let mut vm = compile_source(
        r#"(module cc) (define (main _)
        (match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_]
          (switch-on-release s (fn [_] (io-print "pin"))) 42)))))
          [(Ok (Ok n)) n] [_ 0]))"#,
    );
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 42);
    assert_eq!(vm.stdout, "pin");
    assert_eq!(vm.workers_spawned(), 0);
}
#[test]
fn cc_n1_to_n10_remote_origins() {
    for (call, reason, setup) in [
        ("(fiber-fork s f)", "switch is closed", "closed"),
        ("(fiber-fork-daemon s f)", "switch is closed", "closed"),
        ("(fiber-fork s f)", "switch is cancelling", "hook"),
        ("(switch-on-release s h)", "switch is cancelling", "hook"),
        ("(chan-make -1)", "negative channel capacity", "Chan Int"),
        ("(select [])", "empty select", "SelectResult Int"),
        ("(flow-read src 0)", "nonpositive read limit", "cap"),
        ("(clock-sleep-ms clk -1)", "negative sleep duration", "cap"),
        ("(mock-clock -1)", "negative clock start", "cap"),
        ("(mock-contents out)", "expected mock sink", "cap"),
    ] {
        let body=match setup {
            "hook"=>format!("(let [_ (with-switch (fn [s] (switch-on-release s (fn [_] (let [_ {call}] ())))))] 0)"),
            "closed"=>format!("(match (with-switch (fn [s] s)) [(Ok s) (let [_ {call}] 0)] [_ 1])"),
            "cap"=>format!("(let [_ {call}] 0)"),
            ty=>format!("(let [[x : {ty}] {call}] 0)"),
        };
        let source = format!(
            r#"(module cc) (define (f _) 1) (define (h _) ())
          (define (main _) (with-env (fn [env]
            (let [src (mock-source (bytes-from-str "é")) clk (mock-clock 0)
                  out (env-stdout env) _ (with-switch (fn [outer]
                  (fiber-fork outer (fn [_] {body}))))] 0))))"#
        );
        let mut vm = compile_source(&source);
        assert_eq!(vm.run(&main_id(), &[]).unwrap(), 0);
        let trap = vm.last_fiber_trap().unwrap();
        assert!(trap.message.contains(reason), "{trap}");
        let start = source.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}
#[test]
fn parallel_steals_and_reciprocal_channel_traffic() {
    // Exercise the normal, unordered steal queue with and without a budget.
    let mut vm = compile_source(
        r#"(module cc)
      (define (main _)
        (let [c (chan-make 0)
              result (with-switch (fn [s]
                (let [producers (vec-from-fn 24 (fn [i] (fiber-fork s (fn [_]
                        (let [reply (chan-make 0) _ (chan-send c (Pair i reply))]
                          (match (chan-recv reply) [(Ok n) n] [_ 0]))))))
                      consumers (vec-from-fn 24 (fn [_] (fiber-fork s (fn [_]
                        (match (chan-recv c) [(Ok (Pair i reply)) (chan-send reply i)] [_ (panic "recv")])))))]
                  (vec-fold (fn [sum h] (match (fiber-await h) [(Ok n) (+ sum n)] [_ 0])) 0 producers))))]
          (match result [(Ok n) n] [_ 0])))"#,
    );
    vm.set_force_remote(false);
    for fuel in [None, Some(200_000)] {
        vm.fuel = fuel;
        assert_eq!(vm.run(&main_id(), &[]).unwrap(), 276);
        if let Some(left) = vm.fuel {
            assert!(left < 200_000);
        }
    }
}
#[test]
fn competing_senders_commit_one_arm_and_leave_the_other_value() {
    let mut vm = compile_source(
        r#"(module cc)
      (define (main _)
        (let [a (chan-make 1)]
          (match (with-switch (fn [outer] (fiber-await (fiber-fork outer (fn [_]
            (let [b (chan-make 1)]
              (with-switch (fn [inner]
                (let [h (fiber-fork inner (fn [_] (select [(Recv a) (Recv b)])))
                      _ (fiber-fork inner (fn [_] (chan-send a 1)))
                      _ (fiber-fork inner (fn [_] (chan-send b 2)))]
                  (match (fiber-await h)
                    [(Ok (Received 0 (Ok 1))) (chan-recv b)]
                    [(Ok (Received 1 (Ok 2))) (chan-recv a)]
                    [_ (panic "unexpected arm")]))))))))))
            [(Ok (Ok (Ok (Ok 1)))) 1] [(Ok (Ok (Ok (Ok 2)))) 1] [_ 0])))"#,
    );
    for force in [true, false] {
        vm.set_force_remote(force);
        assert_eq!(vm.run(&main_id(), &[]).unwrap(), 1);
    }
}
#[test]
fn virtual_time_advances_by_the_global_minimum() {
    run(r#"(let [slow (mock-clock 10)]
        (match (with-switch (fn [s]
          (let [h (fiber-fork s (fn [_]
                   (let [fast (mock-clock 0)]
                     (clock-sleep-ms fast 3) (clock-now-ms slow))))]
            (clock-sleep-ms slow 9) (Pair (fiber-await h) (clock-now-ms slow)))))
          [(Ok (Pair (Ok 13) 19)) 1] [_ 0]))"#);
}
#[test]
fn remote_cancel_and_joiner_revocation() {
    run(r#"(match (with-switch (fn [s]
      (let [c (chan-make 0) h (fiber-fork s (fn [_] (chan-recv c)))
            waiter (fiber-fork s (fn [_] (fiber-await h)))
            killer (fiber-fork s (fn [_] (fiber-cancel waiter)))
            _ (fiber-await killer) _ (fiber-await waiter) _ (chan-send c 42)]
        (Pair (fiber-await waiter) (fiber-await h)))))
        [(Ok (Pair (Err Cancelled) (Ok (Ok 42)))) 1] [_ 0])"#);
}
#[test]
fn live_retains_peer_channel_and_done_handle_after_shutdown() {
    let mut live = session();
    let expr = r#"(match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_]
       (let [c (chan-make 1) _ (chan-send c 19)]
         (match (with-switch (fn [inner] (fiber-fork inner (fn [_] 23))))
            [(Ok h) (Pair c h)] [_ (panic "inner")])))))))
       [(Ok (Ok pair)) pair] [_ (panic "outer")])"#;
    live.eval(None, expr, Some("kept")).unwrap();
    live.gc_revisions();
    let read = r#"(match kept [(Pair c h)
        (match (Pair (chan-recv c) (fiber-await h)) [(Pair (Ok n) (Ok m)) (+ n m)] [_ 0])])"#;
    assert_eq!(live.eval(None, read, None).unwrap().value, Value::Int(42));
}
#[test]
fn deadlock_drains_remote_waiters() {
    let source = r#"(module cc) (define (main _)
      (let [_ (with-switch (fn [s]
        (switch-on-release s (fn [_] (io-print "drain")))
        (let [[c : Chan Int] (chan-make 0) h (fiber-fork s (fn [_] (chan-recv c)))]
          (fiber-await h))))] 1))"#;
    let mut vm = compile_source(source);
    let trap = vm.run(&main_id(), &[]).unwrap_err();
    let call = "(fiber-await h)";
    let start = source.find(call).unwrap();
    assert_eq!(trap.message, "scheduler deadlock");
    assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    assert_eq!(vm.stdout, "drain");
}
#[test]
fn peer_with_env_uses_root_sandbox() {
    let mut vm = compile_source(
        r#"(module cc) (define (main _)
      (match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_]
        (with-env (fn [env]
          (let [clock (env-clock env) _ (clock-sleep-ms clock 7)
                _ (flow-write (env-stdout env) (bytes-from-str "sandbox"))]
            (clock-now-ms clock)))))))))
        [(Ok (Ok n)) n] [_ 0]))"#,
    );
    vm.set_host_io(Rc::new(SandboxHostIo));
    assert_eq!(vm.run(&main_id(), &[]).unwrap(), 7);
    assert_eq!(vm.stdout, "sandbox");
}
#[test]
fn cli_workers() {
    use std::{fs, path::PathBuf, sync::atomic::AtomicUsize};
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Temp(std::env::temp_dir().join(format!(
        "gneiss-workers-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir(&dir.0).unwrap();
    let source = dir.0.join("cc.gneiss");
    let core = dir.0.join("cc.core");
    fs::write(
        &source,
        r#"(module cc) (define (main _)
      (let [_ (with-switch (fn [s] (fiber-fork s (fn [_] (io-print "ok")))))] 0))"#,
    )
    .unwrap();
    let cmd = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_gneiss"));
        c.env("GNEISS_FRONTEND", "seed");
        c
    };
    let emit = cmd().arg("emit-core").arg(&source).output().unwrap();
    assert!(emit.status.success(), "{:?}", emit);
    fs::write(&core, emit.stdout).unwrap();
    for (command, count, path) in [
        ("run", "2", &source),
        ("run", "auto", &source),
        ("run-core", "2", &core),
    ] {
        let output = cmd()
            .args([command, "--workers", count])
            .arg(path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"ok");
    }
    for (args, message) in [
        (
            vec!["run", "--workers", "0"],
            "--workers requires a positive integer or auto",
        ),
        (
            vec!["run-core", "--workers", "nope"],
            "--workers requires a positive integer or auto",
        ),
        (
            vec!["serve", "--workers", "2", "--workers", "auto"],
            "duplicate --workers option",
        ),
        (vec!["repl", "--workers"], "missing value for --workers"),
    ] {
        let output = cmd().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{output:?}"
        );
    }
}
