//! Native concurrency acceptance. Use the VM as an independent oracle for
//! deterministic observations; force parked registrations via virtual idle.
use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
#[path = "support/native.rs"]
mod native;
#[path = "support/temp.rs"]
mod temp;
use native::Binary;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn source(body: &str) -> String {
    format!(
        r#"(module cc)
    (decl ignore : a -> Unit) (define (ignore _) ())
    (decl main : [String] -> Int) (define (main args) {body})"#
    )
}
impl Binary {
    fn build(src: &str) -> Self {
        Self::compile_seed("cc.gneiss", src)
    }
}
fn stats(o: &Output, code: i32) -> &str {
    let err = std::str::from_utf8(&o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(code), "{err}");
    assert!(err.ends_with(" live_allocs=0\n"), "{err}");
    err
}
fn vm(src: &str) -> Vm {
    let core = infer::infer(&resolve::resolve_source(src).unwrap()).unwrap();
    Vm::new(compile::compile(&core).unwrap())
}
fn compare(body: &str, stdout: &str) {
    let src = source(body);
    let mut oracle = vm(&src);
    let code = oracle.run(&DefId("cc.main".into()), &[]).unwrap();
    assert_eq!(code, 42, "{:?}", oracle.last_fiber_trap());
    assert_eq!(oracle.stdout, stdout);
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let o = bin.command(n).output().unwrap();
        stats(&o, code as i32);
        assert_eq!(o.stdout, oracle.stdout.as_bytes());
    }
}

#[test]
fn malformed_fuel_traps_before_entry() {
    let src = source("42");
    let bin = Binary::build(&src);
    // Startup configuration traps use the first entry in the span table.
    let definition = "(define (ignore _) ())";
    let start = src.find(definition).unwrap();
    for fuel in ["", "oops", "-1", "18446744073709551616"] {
        let output = bin.command(1).env("GNEISS_FUEL", fuel).output().unwrap();
        let err = stats(&output, 1);
        assert!(err.contains("invalid GNEISS_FUEL"), "{err}");
        assert!(
            err.contains(&format!(
                "trap_span=0:{start}..{}\n",
                start + definition.len()
            )),
            "{err}"
        );
    }
}
#[test]
fn p1_repeatable_await() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [h (fiber-fork s (fn [_] (io-print "x") 42))]
        (match (fiber-await h) [(Ok 42) (fiber-await h)] [_ (panic "first")]))))
      [(Ok (Ok 42)) 42] [_ 0])"#,
        "x",
    );
}
#[test]
fn p2_fifo_backpressure() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [c (chan-make 1)
            _ (fiber-fork s (fn [_] (ignore (chan-send c 1)) (ignore (chan-send c 2)) (io-print "sent")))]
        (clock-sleep-ms (mock-clock 0) 1) (io-print "recv")
        (Pair (chan-recv c) (chan-recv c)))))
      [(Ok (Pair (Ok 1) (Ok 2))) 42] [_ 0])"#,
        "recvsent",
    );
}
#[test]
fn p3_rendezvous() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [c (chan-make 0) first (chan-try-send c 7) h (fiber-fork s (fn [_] (chan-recv c)))]
        (clock-sleep-ms (mock-clock 0) 1)
        (Pair first (Pair (chan-try-send c 7) (fiber-await h))))))
      [(Ok (Pair None (Pair (Some (Ok ())) (Ok (Ok 7))))) 42] [_ 0])"#,
        "",
    );
}
#[test]
fn p4_close_drains_then_eof() {
    compare(
        r#"(let [c (chan-make 1)]
      (ignore (chan-send c 9)) (chan-close c) (chan-close c)
      (match (Pair (chan-try-recv c) (Pair (chan-try-recv c) (chan-send c 10)))
        [(Pair (Some (Ok 9)) (Pair (Some (Err ChanClosed)) (Err ChanClosed))) 42] [_ 0]))"#,
        "",
    );
}
#[test]
fn p5_select_atomic_winner() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [a (chan-make 1) b (chan-make 1) c (chan-make 0)
            _ (chan-send a 1) _ (chan-send b 2)
            first (select [(Recv a) (Recv b)]) second (chan-recv b)
            h (fiber-fork s (fn [_] (select [(Recv c) (Recv b) (Send c 4)])))]
        (clock-sleep-ms (mock-clock 0) 1)
        (ignore (chan-send b 3))
        (Pair (Pair first second) (Pair (fiber-await h)
            (Pair (chan-try-send c 5) (chan-try-recv c)))))))
      [(Ok (Pair (Pair (Received 0 (Ok 1)) (Ok 2))
                 (Pair (Ok (Received 1 (Ok 3))) (Pair None None)))) 42] [_ 0])"#,
        "",
    );
}
#[test]
fn select_close_and_cancel_revoke_all_arms() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [a (chan-make 0) b (chan-make 0)
            h (fiber-fork s (fn [_] (select [(Send a 1) (Recv a) (Recv b)])))
            k (fiber-fork s (fn [_] (select [(Recv b) (Recv b)])))]
        (clock-sleep-ms (mock-clock 0) 1)
        (fiber-cancel k) (chan-close a)
        (Pair (fiber-await h) (Pair (fiber-await k) (chan-try-send b 3))))))
      [(Ok (Pair (Ok (Sent 0 (Err ChanClosed))) (Pair (Err Cancelled) None))) 42] [_ 0])"#,
        "",
    );
}
#[test]
fn p6_drains_daemons_and_hooks() {
    compare(
        r#"(match (with-switch (fn [s]
      (switch-on-release s (fn [_] (io-print "A")))
      (switch-on-release s (fn [_] (io-print "B")))
      (ignore (fiber-fork s (fn [_] (fiber-yield ()) (io-print "N"))))
      (let [[c : Chan Int] (chan-make 0)]
        (fiber-fork-daemon s (fn [_] (chan-recv c))))))
      [(Ok h) (io-print "!") (match (fiber-await h) [(Err Cancelled) 42] [_ 0])]
      [_ 0])"#,
        "NBA!",
    );
}
#[test]
fn p7_child_trap_and_cleanup_failure() {
    compare(
        r#"(let [handles (chan-make 2)
          result (with-switch (fn [s]
            (switch-on-release s (fn [_] (io-print "A")))
            (switch-on-release s (fn [_] (panic "later")))
            (let [[c : Chan Int] (chan-make 0) gate (chan-make 0)
                  sibling (fiber-fork s (fn [_] (ignore (chan-recv c)) 1))
                  child (fiber-fork s (fn [_] (ignore (chan-recv gate)) (panic "boom")))]
              (ignore (chan-send handles sibling)) (ignore (chan-send handles child))
              (clock-sleep-ms (mock-clock 0) 1)
              (ignore (chan-send gate ())) (chan-recv c))))]
      (match (Pair result (Pair (chan-recv handles) (chan-recv handles)))
        [(Pair (Err (Trapped "boom")) (Pair (Ok sibling) (Ok child)))
          (fiber-cancel child)
          (match (Pair (fiber-await sibling) (fiber-await child))
            [(Pair (Err Cancelled) (Err (Trapped "boom"))) 42] [_ 0])]
        [_ 0]))"#,
        "A",
    );
}
#[test]
fn p8_cancel_nested_waiters() {
    compare(
        r#"(match (with-switch (fn [s]
      (let [a (chan-make 0) b (chan-make 0)
            h (fiber-fork s (fn [_] (with-switch (fn [outer]
              (switch-on-release outer (fn [_] (io-print "outer")))
              (with-switch (fn [inner]
                (switch-on-release inner (fn [_] (io-print "inner")))
                (let [sender (fiber-fork inner (fn [_] (chan-send a "held")))
                      _ (fiber-fork inner (fn [_] (chan-recv b)))
                      _ (fiber-fork inner (fn [_] (fiber-await sender)))]
                  (fiber-await sender))))))))]
        (clock-sleep-ms (mock-clock 0) 1) (fiber-cancel h)
        (Pair (fiber-await h) (Pair (chan-try-recv a) (chan-try-send b 7))))))
      [(Ok (Pair (Err Cancelled) (Pair None None))) 42] [_ 0])"#,
        "innerouter",
    );
}
#[test]
#[cfg(unix)]
fn p8_sigint_drains_parked_root() {
    let src = source(
        r#"(with-env (fn [env]
      (ignore (with-switch (fn [outer]
        (switch-on-release outer (fn [_] (io-print "outer")))
        (with-switch (fn [inner]
          (switch-on-release inner (fn [_] (io-print "inner")))
          (let [a (chan-make 0) [b : Chan Int] (chan-make 0)
                sender (fiber-fork inner (fn [_] (chan-send a "retained")))
                _ (fiber-fork inner (fn [_] (chan-recv b)))
                _ (fiber-fork inner (fn [_] (fiber-await sender)))]
            (clock-sleep-ms (mock-clock 0) 1)
            (io-print "ready") (clock-sleep-ms (env-clock env) 30000)))))))
      0))"#,
    );
    let call = "(clock-sleep-ms (env-clock env) 30000)";
    let start = src.find(call).unwrap();
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let o = run_bounded(&bin, n, true);
        let err = stats(&o, 1);
        assert!(err.contains("execution interrupted"), "{err}");
        assert!(
            err.contains(&format!("trap_span=0:{start}..{}\n", start + call.len())),
            "{err}"
        );
        assert_eq!(o.stdout, b"innerouter");
    }
}

// Keep stdin open and empty until exit so a live read really parks.
fn run_bounded(bin: &Binary, n: usize, interrupt: bool) -> Output {
    use std::io::Read;
    let mut child = bin
        .command(n)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if interrupt {
        let mut ready = [0; 5];
        child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut ready)
            .unwrap();
        assert_eq!(&ready, b"ready");
        assert!(Command::new("kill")
            .arg("-INT")
            .arg(child.id().to_string())
            .status()
            .unwrap()
            .success());
    }
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(2) {
            child.kill().unwrap();
            panic!(
                "scheduler stalled with {n} workers: {:?}",
                child.wait_with_output().unwrap()
            );
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    child.wait_with_output().unwrap()
}

#[test]
#[cfg(unix)]
fn sigint_bounds_divergent_release() {
    let src = source(
        r#"(define (spin n) (if (int= n 0) () (spin n)))
      (with-env (fn [env]
        (ignore (with-switch (fn [s]
          (switch-on-release s (fn [_] (spin 1)))
          (ignore (fiber-await (fiber-fork s (fn [_] ()))))
          (io-print "ready") (clock-sleep-ms (env-clock env) 30000))))
        0))"#,
    );
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let o = run_bounded(&bin, n, true);
        let err = stats(&o, 1);
        assert!(err.contains("cleanup fuel exhausted"), "{err}");
        let call = "(spin n)";
        let start = src.rfind(call).unwrap();
        assert!(
            err.contains(&format!("trap_span=0:{start}..{}\n", start + call.len())),
            "{err}"
        );
    }
}

#[test]
fn live_timer_cancels_cpu_spinner() {
    let bin = Binary::build(&source(
        r#"(define (spin n) (spin (+ n 1)))
      (with-env (fn [env]
        (match (with-switch (fn [s]
          (let [ready (chan-make 0)
                h (fiber-fork s (fn [_] (ignore (chan-send ready ())) (spin 0)))]
            (ignore (chan-recv ready))
            (clock-sleep-ms (env-clock env) 10)
            (fiber-cancel h) (fiber-await h))))
          [(Ok (Err Cancelled)) 42] [_ 0])))"#,
    ));
    for n in [1, 4] {
        stats(&run_bounded(&bin, n, false), 42);
    }
}

#[test]
fn earlier_live_timers_and_host_writes_drain_across_steal_bursts() {
    // Mock time cannot advance until the long live timer has parked.
    let bin = Binary::build(&source(
        r#"(with-env (fn [env]
      (match (with-switch (fn [s]
        (let [clk (env-clock env)
              long (fiber-fork s (fn [_] (clock-sleep-ms clk 30000)))]
          (clock-sleep-ms (mock-clock 0) 1)
          (let [jobs (vec-from-fn 48 (fn [_] (fiber-fork s (fn [_]
                  (clock-sleep-ms clk 1)
                  (flow-write (env-stdout env) (bytes-from-str "x"))))))
                count (vec-fold (fn [n h] (match (fiber-await h)
                  [(Ok (Ok ())) (+ n 1)] [_ n])) 0 jobs)]
            (fiber-cancel long)
            (Pair count (fiber-await long))))))
        [(Ok (Pair 48 (Err Cancelled))) 42] [_ 0])))"#,
    ));
    for n in [1, 4, 8] {
        let o = run_bounded(&bin, n, false);
        stats(&o, 42);
        assert_eq!(o.stdout, [b'x'; 48]);
    }
}

#[test]
fn last_host_completion_followed_by_deadlock() {
    let src = source(
        r#"(with-env (fn [env]
      (ignore (with-switch (fn [s]
        (let [[c : Chan Int] (chan-make 0)
              _ (fiber-fork s (fn [_] (chan-recv c)))]
          (clock-sleep-ms (mock-clock 0) 1)
          (ignore (flow-write (env-stdout env) (bytes-from-str "done")))
          (chan-recv c)))))
      0))"#,
    );
    let call = "(chan-recv c)";
    let start = src.rfind(call).unwrap();
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let o = run_bounded(&bin, n, false);
        let err = stats(&o, 1);
        assert_eq!(o.stdout, b"done");
        assert!(err.contains("scheduler deadlock"), "{err}");
        assert!(
            err.contains(&format!("trap_span=0:{start}..{}\n", start + call.len())),
            "{err}"
        );
    }
}

#[test]
fn mock_time_advances_with_live_timer_and_blocked_input() {
    let bin = Binary::build(&source(
        r#"(with-env (fn [env]
      (match (with-switch (fn [s]
        (let [clk (mock-clock 7)
              reader (fiber-fork s (fn [_] (flow-read (env-stdin env) 1)))
              timer (fiber-fork s (fn [_] (clock-sleep-ms (env-clock env) 30000)))]
          (clock-sleep-ms clk 35)
          (fiber-cancel reader) (fiber-cancel timer)
          (Pair (clock-now-ms clk) (Pair (fiber-await reader) (fiber-await timer))))))
        [(Ok (Pair 42 (Pair (Err Cancelled) (Err Cancelled)))) 42] [_ 0])))"#,
    ));
    for n in [1, 4] {
        stats(&run_bounded(&bin, n, false), 42);
    }
}

#[test]
fn root_computes_after_join() {
    compare(
        r#"(define (spin n) (if (int= n 0) 42 (spin (- n 1))))
      (match (with-switch (fn [s] (fiber-await (fiber-fork s (fn [_] 10000)))))
        [(Ok (Ok n)) (spin n)] [_ 0])"#,
        "",
    );
}
#[test]
fn p9_cpu_rotation_and_fuel() {
    let src = source(
        r#"(define (spin n) (if (int= n 0) () (spin (- n 1))))
      (define (work label) (io-print label) (spin 2000) (io-print label))
      (let [_ (with-switch (fn [s]
        (switch-on-release s (fn [_] (io-print "!")))
        (ignore (fiber-fork s (fn [_] (work "a") (fiber-yield ()) (io-print "c"))))
        (fiber-fork s (fn [_] (work "b")))))] 42)"#,
    );
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let mut o = bin.command(n).output().unwrap();
        stats(&o, 42);
        if n == 1 {
            assert_eq!(o.stdout, b"ababc!");
        }
        assert_eq!(o.stdout.last(), Some(&b'!'));
        o.stdout.sort();
        assert_eq!(o.stdout, b"!aabbc");
        let failed = bin.command(n).env("GNEISS_FUEL", "1500").output().unwrap();
        let err = stats(&failed, 1);
        assert!(err.contains("execution fuel exhausted"), "{err}");
        let call = "(spin (- n 1))";
        let start = src.find(call).unwrap();
        let origin = format!("trap_span=0:{start}..{}\n", start + call.len());
        let definition = "(define (spin n) (if (int= n 0) () (spin (- n 1))))";
        let def = src.find(definition).unwrap();
        assert!(
            err.contains(&origin)
                || err.contains(&format!("trap_span=0:{def}..{}\n", def + definition.len())),
            "{err}"
        );
        assert!(failed.stdout.ends_with(b"!"));
    }
}
#[test]
fn p10_mock_time_and_flows() {
    compare(
        r#"(let [clk (mock-clock 0) start (clock-now-ms clk)
          src (mock-source (bytes-from-str "abc")) out (mock-sink ())
          mock (mock-env clk src out)
          result (with-switch (fn [s]
            (fiber-fork s (fn [_]
              (clock-sleep-ms (env-clock mock) 5)
              (match (flow-read (env-stdin mock) 2)
                [(Ok b) (flow-write (env-stdout mock) b)]
                [_ (panic "read")])))))
          next (flow-read src 2) last (flow-read src 2)
          _ (flow-close out) _ (flow-close out) _ (flow-close-source src)]
      (match (Pair result (Pair next last))
        [(Pair (Ok h) (Pair (Ok c) (Ok end)))
          (match (Pair (fiber-await h) (Pair (flow-read src 1) (flow-write out c)))
            [(Pair (Ok (Ok ())) (Pair (Err "flow closed") (Err "flow closed")))
              (if (and (int= start 0) (and (int= (clock-now-ms clk) 5)
                (and (bytes-eq (mock-contents out) (bytes-from-str "ab"))
                  (and (bytes-eq c (bytes-from-str "c")) (int= 0 (bytes-len end)))))) 42 0)]
            [_ 0])]
        [_ 0]))"#,
        "",
    );
}
#[test]
fn virtual_clocks_share_minimum_delay_and_cancel_deadlines() {
    compare(
        r#"(let [slow (mock-clock 10)]
      (match (with-switch (fn [s]
        (let [long (fiber-fork s (fn [_] (clock-sleep-ms slow 999) (panic "late")))
              h (fiber-fork s (fn [_]
                (clock-sleep-ms (mock-clock 0) 3)
                (let [now (clock-now-ms slow)] (fiber-cancel long) now)))]
          (clock-sleep-ms slow 9)
          (Pair (fiber-await h) (clock-now-ms slow)))))
        [(Ok (Pair (Ok 13) 19)) 42] [_ 0]))"#,
        "",
    );
}
#[test]
fn p11_retained_callback_roots() {
    compare(
        r#"(let [c (chan-make 0) queue (chan-make 1)
      result (with-switch (fn [s]
        (let [label (str-concat "hook" "!") _ (switch-on-release s (fn [_] (io-print label)))
              _ (chan-send queue (fn [n] (+ n 10)))
              h (fiber-fork s (fn [_] (fn [n] (+ n 20))))
              _ (fiber-fork s (fn [_] (chan-send c (fn [n] (+ n 12)))))]
          (clock-sleep-ms (mock-clock 0) 1)
          (ignore (vec-from-fn 5000 (fn [i] (int->str i))))
          (match (Pair (chan-recv c) (chan-recv queue))
            [(Pair (Ok f) (Ok g)) (Pair h (f (g 0)))]
            [_ (panic "channels")]))))]
      (match result [(Ok (Pair h n)) (match (fiber-await h) [(Ok f) (f n)] [_ 0])] [_ 0]))"#,
        "hook!",
    );
}
#[test]
fn p12_shared_graph_fanout() {
    let text = "abc".repeat(100);
    let src = source(&format!(
        r#"(let [b (bytes-slice 1 301 (bytes-from-str "x{text}y"))
          c (chan-make 0) part (Pair b c) graph (Pair part part)]
      (match (with-switch (fn [s]
        (let [jobs (vec-from-fn 64 (fn [i] (fiber-fork s (fn [_]
            (match graph [(Pair (Pair x reply) (Pair y _))
              (if (and (bytes-eq x y) (bytes-eq x (bytes-from-str "{text}")))
                (chan-send reply i) (panic "slice"))])))))
              replies (vec-map (fn [_] (match (chan-recv c) [(Ok i) i] [_ (panic "recv")])) jobs)]
          (int-map-len (vec-fold (fn [m i] (int-map-insert i i m)) int-map-empty replies)))))
        [(Ok 64) 42] [_ 0]))"#
    ));
    assert_eq!(vm(&src).run(&DefId("cc.main".into()), &[]).unwrap(), 42);
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let o = bin.command(n).output().unwrap();
        let err = stats(&o, 42);
        if n == 4 {
            assert!(err.contains("active_workers=4"), "{err}");
        }
    }
}

#[test]
fn framing_split_prefixes_partial_application_and_exact_overflow() {
    compare(
        &format!(
            r#"(let [src (mock-source (bytes-from-str "{}aaabA!B!xy\r\n"))
          until (flow-read-until src)
          bang (until (bytes-from-str "!"))
          frame (flow-read-until src (bytes-from-str "aab") 16386)
          first (bang 2) second (bang 2)
          overflow (until (bytes-from-str "\r\n") 3)
          raw (flow-read src 1)
          eof (bang 9223372036854775807)]
        (match frame
          [(Ok b)
            (match (Pair first (Pair second (Pair overflow (Pair raw eof))))
              [(Pair (Ok a) (Pair (Ok c) (Pair (Err "input too large") (Pair (Ok r) (Ok end)))))
                (if (and (int= (bytes-len b) 16386)
                      (and (bytes-eq a (bytes-from-str "A!"))
                        (and (bytes-eq c (bytes-from-str "B!"))
                          (and (bytes-eq r (bytes-from-str "\n")) (int= (bytes-len end) 0))))) 42 0)]
              [_ 0])]
          [_ 0]))"#,
            "x".repeat(16382)
        ),
        "",
    );
}

#[test]
fn framing_tcp_wait_busy_cancel_resume_and_close() {
    use gneiss::vm::{host_io::StdHostIo, vm::WorkerConfig};
    let src = source(
        r#"
      (define (unwrap result) (match result [(Ok x) x] [(Err _) (panic "unwrap")]))
      (define (busy result) (match result [(Err "source busy") ()] [_ (panic "busy")]))
      (define (closed result) (match result [(Err "flow closed") ()] [_ (panic "closed")]))
      (with-env (fn [env]
        (let [net (env-net env) listener (unwrap (net-listen net "127.0.0.1:0"))
              addr (unwrap (net-local-addr listener))
              client (unwrap (net-connect net addr 1500))
              server (unwrap (net-accept listener 1500))]
          (match (Pair client server)
            [(Pair (Pair _ out) (Pair src _))
              (unwrap (with-switch (fn [s]
                (define (send text) (unwrap (flow-write out (bytes-from-str text))))
                (define (park _) (clock-sleep-ms (mock-clock 0) 1))
                (let [read (flow-read-until src (bytes-from-str "\r\n"))
                      first (fiber-fork s (fn [_] (read 8)))]
                  (park ())
                  (busy (flow-read src 1))
                  (send "a\r")
                  (park ())
                  (busy (read 4))
                  (send "\n")
                  (if (bytes-eq (unwrap (unwrap (fiber-await first))) (bytes-from-str "a\r\n"))
                    () (panic "split"))
                  (send "abc")
                  (match (read 3) [(Err "input too large") ()] [_ (panic "limit")])
                  (let [pending (fiber-fork s (fn [_] (read 10)))]
                    (park ())
                    (busy (flow-read src 1))
                    (fiber-cancel pending)
                    (match (fiber-await pending) [(Err Cancelled) ()] [_ (panic "cancel")]))
                  (let [raw (fiber-fork s (fn [_] (flow-read src 1)))]
                    (park ())
                    (busy (read 4))
                    (busy (flow-read src 1))
                    (send "b")
                    (if (bytes-eq (unwrap (unwrap (fiber-await raw))) (bytes-from-str "b"))
                      () (panic "resume")))
                  (let [last (fiber-fork s (fn [_] (read 8)))]
                    (park ())
                    (busy (flow-read src 1))
                    (unwrap (flow-close-source src))
                    (closed (unwrap (fiber-await last)))
                    (closed (flow-read src 1))
                    (closed (read 8))
                    42)))))]))))"#,
    );
    let bin = Binary::build(&src);
    for n in [1, 4] {
        let mut oracle = vm(&src);
        oracle.set_host_io(std::rc::Rc::new(StdHostIo::default()));
        oracle.set_worker_config(WorkerConfig::Count(n));
        oracle.set_force_remote(n > 1);
        let code = oracle.run(&DefId("cc.main".into()), &[]);
        assert!(
            matches!(code, Ok(42)),
            "{code:?} {:?}",
            oracle.last_fiber_trap()
        );
        stats(&bin.command(n).output().unwrap(), 42);
    }
}

#[test]
fn n1_to_n11_exact_origins() {
    for (call, reason, setup) in [
        ("(fiber-fork s f)", "switch is closed", "closed"),
        ("(fiber-fork-daemon s f)", "switch is closed", "closed"),
        ("(fiber-fork s f)", "switch is cancelling", "hook"),
        ("(switch-on-release s h)", "switch is cancelling", "hook"),
        ("(chan-make -1)", "negative channel capacity", "Chan Int"),
        ("(select [])", "empty select", "SelectResult Int"),
        ("(flow-read src 0)", "nonpositive read limit", "cap"),
        (
            "(flow-read-until src (bytes-singleton 0) -1)",
            "nonpositive read limit",
            "cap",
        ),
        (
            "(flow-read-until src (bytes-from-str \"\") 1)",
            "empty delimiter",
            "cap",
        ),
        ("(clock-sleep-ms clk -1)", "negative sleep duration", "cap"),
        ("(mock-clock -1)", "negative clock start", "cap"),
        ("(mock-contents out)", "expected mock sink", "cap"),
        (
            "(clock-sleep-ms (mock-clock 9223372036854775807) 1)",
            "Int overflow",
            "cap",
        ),
    ] {
        let body=match setup {
            "hook"=>format!("(let [_ (with-switch (fn [s] (switch-on-release s (fn [_] (let [_ {call}] ())))))] 0)"),
            "closed"=>format!("(match (with-switch (fn [s] s)) [(Ok s) (let [_ {call}] 0)] [_ 1])"),
            "cap"=>format!("(let [_ {call}] 0)"),
            ty=>format!("(let [[x : {ty}] {call}] 0)"),
        };
        let src = source(&format!(
            r#"(define (f _) 1) (define (h _) ())
          (with-env (fn [env]
            (let [src (mock-source (bytes-from-str "é")) clk (mock-clock 0)
                  out (env-stdout env) _ (with-switch (fn [outer]
                  (fiber-fork outer (fn [_] {body}))))] 0)))"#
        ));
        let start = src.find(call).unwrap();
        let end = start + call.len();
        let mut oracle = vm(&src);
        assert_eq!(oracle.run(&DefId("cc.main".into()), &[]).unwrap(), 0);
        let trap = oracle.last_fiber_trap().unwrap();
        assert_eq!(trap.message, reason);
        assert_eq!(trap.span, gneiss::span::Span::new(0, start, end));
        let bin = Binary::build(&src);
        for n in [1, 4] {
            let o = bin.command(n).output().unwrap();
            let err = stats(&o, 0);
            assert!(
                err.lines()
                    .any(|l| l == format!("fiber_trap={reason} trap_span=0:{start}..{end}")),
                "{err}"
            );
        }
    }
}

#[test]
fn framing_stdin_multiple_refills_and_partial_eof() {
    use std::io::Write;
    let src = source(
        r#"(with-env (fn [env]
      (let [src (env-stdin env) frame (flow-read-until src (bytes-from-str "\r\n") 8193)
            tail (flow-read-until src (bytes-from-str "!") 9223372036854775807)]
        (match (Pair frame tail)
          [(Pair (Ok b) (Ok rest))
            (if (and (int= (bytes-len b) 8193) (bytes-eq rest (bytes-from-str "tail"))) 42 0)]
          [_ 0]))))"#,
    );
    let bin = Binary::build(&src);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let input = format!("{}\r\ntail", "a".repeat(8191));
    let mut cli = Command::new(env!("CARGO_BIN_EXE_gneiss"));
    let temp = temp::Temp::new();
    cli.args(["run", "--frontend", "seed", "--sysroot"])
        .arg(dir)
        .arg(temp.write("cc.gneiss", &src))
        .env("GNEISS_WORKERS", "4");
    for (native, mut command) in [(false, cli), (true, bin.command(4))] {
        let mut child = command
            .stdin(Stdio::piped())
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
        if native {
            stats(&output, 42);
        } else {
            assert_eq!(output.status.code(), Some(42), "{output:?}");
        }
    }
}

#[test]
fn live_flow_round_trip() {
    use std::io::Write;
    let bin = Binary::build(&source(
        r#"(with-env (fn [env]
      (match (flow-read (env-stdin env) 8)
        [(Ok data) (match (flow-write (env-stdout env) data) [(Ok ()) 42] [_ 0])]
        [_ 0])))"#,
    ));
    for n in [1, 4] {
        let mut child = bin
            .command(n)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"hello").unwrap();
        let o = child.wait_with_output().unwrap();
        stats(&o, 42);
        assert_eq!(o.stdout, b"hello");
    }
}
