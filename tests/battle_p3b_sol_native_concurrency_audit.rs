//! Native coroutine/RC stress through the language ABI, with the VM as oracle.
#![forbid(unsafe_code)]

use gneiss::{
    core::ir::DefId,
    resolve,
    span::Span,
    types::infer,
    vm::{
        compile,
        vm::{Vm, WorkerConfig},
    },
};
use std::{
    fs::{self, File},
    path::PathBuf,
    process::{Command, ExitStatus, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gneiss-native-audit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    exit: Option<i32>,
    stdout: String,
    stderr: String,
    fiber_traps: Vec<String>,
    live_allocs: Option<i64>,
}

fn run_native(dir: &Temp, workers: usize) -> (ExitStatus, Observation, Option<usize>) {
    let output = dir.0.join("stdout");
    let errors = dir.0.join("stderr");
    let mut child = Command::new(dir.0.join("program"))
        .env("GNEISS_WORKERS", workers.to_string())
        .env("GNEISS_RT_STATS", "1")
        .env_remove("GNEISS_FUEL")
        .stdin(Stdio::null())
        .stdout(File::create(&output).unwrap())
        .stderr(File::create(&errors).unwrap())
        .spawn()
        .unwrap();
    // Spool output to files so even a noisy failure can't stall on a pipe.
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            child.wait().unwrap();
            panic!(
                "native workers={workers} stalled; stdout={:?}, stderr={:?}",
                fs::read_to_string(&output).unwrap(),
                fs::read_to_string(&errors).unwrap()
            );
        }
        thread::sleep(Duration::from_millis(2));
    };
    let stdout = fs::read_to_string(output).unwrap();
    let raw_stderr = fs::read_to_string(errors).unwrap();
    let mut observation = Observation {
        exit: status.code(),
        stdout,
        stderr: String::new(),
        fiber_traps: Vec::new(),
        live_allocs: None,
    };
    let mut active_workers = None;
    for line in raw_stderr.split_inclusive('\n') {
        if let Some(counters) = line.strip_prefix("reuse_hits=") {
            let (reuse, live) = counters.trim_end().split_once(" live_allocs=").unwrap();
            let _: u64 = reuse.parse().unwrap();
            assert!(observation
                .live_allocs
                .replace(live.parse().unwrap())
                .is_none());
        } else if let Some(active) = line.strip_prefix("active_workers=") {
            assert!(active_workers
                .replace(active.trim_end().parse().unwrap())
                .is_none());
        } else if line.starts_with("fiber_trap=") {
            observation
                .fiber_traps
                .push(line.trim_end_matches('\n').into());
        } else {
            observation.stderr.push_str(line);
        }
    }
    (status, observation, active_workers)
}

fn compare(definitions: &str, body: &str, stdout: &str, traps: &[(&str, &str)]) {
    compare_workers(
        definitions,
        body,
        stdout,
        traps,
        &[(1, WorkerConfig::Single), (4, WorkerConfig::Count(4))],
    );
}

fn compare_workers(
    definitions: &str,
    body: &str,
    stdout: &str,
    traps: &[(&str, &str)],
    configs: &[(usize, WorkerConfig)],
) {
    let started = Instant::now();
    let source = format!(
        "(module audit)\n\
         (decl ignore : a -> Unit) (define (ignore _) ())\n\
         {definitions}\n\
         (decl main : [String] -> Int) (define (main _) {body})"
    );
    let expected_traps: Vec<_> = traps
        .iter()
        .map(|&(reason, call)| {
            let mut matches = source.match_indices(call);
            let (start, _) = matches.next().unwrap();
            assert!(matches.next().is_none(), "ambiguous trap origin: {call}");
            (reason, Span::new(0, start, start + call.len()))
        })
        .collect();
    let core = infer::infer(&resolve::resolve_source(&source).unwrap()).unwrap();
    let dir = Temp::new();
    let path = dir.0.join("audit.gneiss");
    fs::write(&path, &source).unwrap();
    let build = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args(["build", "--frontend", "seed", "--no-stdlib", "-o"])
        .arg(dir.0.join("program"))
        .arg(path)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let mut differences = Vec::new();
    for &(workers, config) in configs {
        let mut vm = Vm::new(compile::compile(&core).unwrap());
        vm.set_worker_config(config);
        vm.set_force_remote(true);
        vm.fuel = Some(5_000_000);
        let result = vm.run(&DefId("audit.main".into()), &[]);
        let last_trap = vm.last_fiber_trap().map(|t| (t.message.as_str(), t.span));
        if result.as_ref().ok() != Some(&42)
            || vm.stdout != stdout
            || !vm.stderr.is_empty()
            || last_trap != expected_traps.last().copied()
        {
            differences.push(format!(
                "VM workers={workers}: expected Ok(42), stdout={stdout:?}, stderr=\"\", \
                 last trap={:?}; got {result:?}, stdout={:?}, stderr={:?}, last trap={last_trap:?}",
                expected_traps.last(),
                vm.stdout,
                vm.stderr,
            ));
        }
        if workers == 4 && vm.workers_spawned() < 3 {
            differences.push(format!("VM only spawned {} workers", vm.workers_spawned()));
        }

        let expected = Observation {
            exit: Some(42),
            stdout: stdout.into(),
            stderr: String::new(),
            fiber_traps: expected_traps
                .iter()
                .map(|(reason, span)| {
                    format!(
                        "fiber_trap={reason} trap_span=0:{}..{}",
                        span.start, span.end
                    )
                })
                .collect(),
            live_allocs: Some(0),
        };
        let (status, native, active) = run_native(&dir, workers);
        if native != expected {
            differences.push(format!(
                "native workers={workers} ({status}): expected {expected:?}; got {native:?}"
            ));
        } else if workers == 4 && !matches!(active, Some(2..=4)) {
            differences.push(format!(
                "native workers=4: expected peer activity, got {active:?}"
            ));
        }
    }
    eprintln!("audit elapsed: {:?}", started.elapsed());
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
fn parked_select_conserves_competing_payloads() {
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round _)
          (let [a (chan-make 1) b (chan-make 1) c (chan-make 1)]
            (match (with-switch (fn [s]
              (let [receiver (fiber-fork s (fn [_] (select [(Recv a) (Recv b) (Recv a) (Recv c)])))]
                (clock-sleep-ms (mock-clock 0) 1)
                (let [senders (vec-map (fn [p]
                         (let [(Pair ch payload) p] (fiber-fork s (fn [_] (chan-send ch payload)))))
                         [(Pair a (str-concat "a" "!")) (Pair b (str-concat "b" "!"))
                          (Pair c (str-concat "c" "!"))])
                      chosen (fiber-await receiver)
                      sent (vec-all? (fn [h] (match (fiber-await h) [(Ok (Ok ())) true] [_ false])) senders)
                      remaining (Pair (chan-try-recv a) (Pair (chan-try-recv b) (chan-try-recv c)))]
                  (and sent (match (Pair chosen remaining)
                    [(Pair (Ok (Received 0 (Ok "a!"))) (Pair None (Pair (Some (Ok "b!")) (Some (Ok "c!"))))) true]
                    [(Pair (Ok (Received 1 (Ok "b!"))) (Pair (Some (Ok "a!")) (Pair None (Some (Ok "c!"))))) true]
                    [(Pair (Ok (Received 3 (Ok "c!"))) (Pair (Some (Ok "a!")) (Pair (Some (Ok "b!")) None))) true]
                    [_ false]))))))
              [(Ok true) true] [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 40 (fn [i] i))) (let [_ (io-print \"select\")] 42) 0)",
        "select",
        &[],
    );
}

#[test]
fn cancel_then_close_unlinks_parked_sends_with_heap_payloads() {
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round i)
          (match (with-switch (fn [s]
            (let [left (chan-make 0) right (chan-make 1)
                  payload (str-concat "é:" (int->str i))
                  _ (chan-send right "buffer")
                  cancelled (fiber-fork s (fn [_]
                    (select [(Send left payload) (Send right payload) (Recv left)])))
                  closed (fiber-fork s (fn [_] (chan-send right payload)))]
              (clock-sleep-ms (mock-clock 0) 1)
              (fiber-cancel cancelled) (fiber-cancel cancelled)
              (chan-close right) (chan-close right)
              (Pair (Pair cancelled closed) (Pair left right)))))
            [(Ok (Pair (Pair cancelled closed) (Pair left right)))
             (match (Pair (Pair (fiber-await cancelled) (fiber-await closed))
                          (Pair (chan-try-recv left) (chan-try-send left "should not match")))
               [(Pair (Pair (Err Cancelled) (Ok (Err ChanClosed))) (Pair None None))
                (match (Pair (chan-recv right) (chan-recv right))
                  [(Pair (Ok "buffer") (Err ChanClosed)) true] [_ false])]
               [_ false])]
            [_ false]))
        "#,
        "(if (vec-all? round (vec-from-fn 40 (fn [i] i))) (let [_ (io-print \"closed\")] 42) 0)",
        "closed",
        &[],
    );
}

#[test]
fn escaped_channel_and_fiber_preserve_shared_map_snapshots() {
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round n)
          (let [label (str-concat "é" (int->str n))
                root (vec-fold (fn [m k] (int-map-insert k (Pair label 9223372036854775807) m))
                               int-map-empty [4 2 6 1 3 5 7])]
            (match (with-switch (fn [s]
              (let [results (chan-make 8)
                    jobs (vec-from-fn 8 (fn [i] (fiber-fork s (fn [_]
                      (let [branch (int-map-insert (+ i 8) (Pair label 9223372036854775807)
                                     (int-map-remove 4 root))]
                        (chan-send results (Pair i branch)))))))]
                (Pair results jobs))))
              [(Ok (Pair results jobs))
               (let [seen (vec-fold (fn [seen _]
                        (match (chan-recv results)
                          [(Ok (Pair i branch))
                           (match (Pair (int-map-get 4 branch) (int-map-get (+ i 8) branch))
                             [(Pair None (Some (Pair text 9223372036854775807)))
                              (if (and (str= text label) (int= (int-map-len branch) 7))
                                (bit-or seen (bit-shl i 1)) seen)]
                             [_ seen])]
                          [_ seen])) 0 jobs)]
                 (and (int= seen 255)
                   (and (int= (int-map-len root) 7)
                     (match (int-map-get 4 root)
                       [(Some (Pair text 9223372036854775807))
                        (and (str= text label)
                          (vec-all? (fn [h]
                            (match (Pair (fiber-await h) (fiber-await h))
                              [(Pair (Ok (Ok ())) (Ok (Ok ()))) true] [_ false])) jobs))]
                       [_ false]))))]
              [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 32 (fn [i] i))) (let [_ (io-print \"maps\")] 42) 0)",
        "maps",
        &[],
    );
}

#[test]
fn trap_during_nested_cleanup_preserves_first_failure_and_drains_daemon() {
    let traps = [
        ("body failure", r#"(panic "body failure")"#),
        ("release failure", r#"(panic "release failure")"#),
    ]
    .repeat(32);
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round _)
          (let [clk (mock-clock 10)
                 daemons (chan-make 1)
                 abandoned (chan-make 0)]
          (match (with-switch (fn [outer]
            (switch-on-release outer (fn [_] (io-print "outer")))
            (let [inner-result (with-switch (fn [inner]
                   (switch-on-release inner (fn [_] (io-print "last")))
                   (switch-on-release inner (fn [_] (io-print "first") (panic "release failure")))
                   (let [daemon (fiber-fork-daemon inner (fn [_]
                           (vec-map (fn [i]
                             (if (int= i 1)
                               (let [_ (select [(Send abandoned (str-concat "held" "é"))
                                                (Recv abandoned)])] "unexpected")
                               (int->str i))) [0 1 2])))]
                     (ignore (chan-send daemons daemon))
                     (clock-sleep-ms clk 5)
                     (panic "body failure"))))
                  retained (chan-recv daemons)]
              (match (Pair inner-result retained)
                [(Pair (Err (Trapped "body failure")) (Ok h))
                 (match (Pair (fiber-await h) (chan-try-recv abandoned))
                   [(Pair (Err Cancelled) None) (int= (clock-now-ms clk) 15)] [_ false])]
                [_ false]))))
            [(Ok true) true] [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 32 (fn [i] i))) 42 0)",
        &"firstlastouter".repeat(32),
        &traps,
    );
}

#[test]
fn mock_flow_close_race_accounts_for_every_successful_read_and_write() {
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round _)
          (let [source (mock-source (bytes-from-str "xxxxxxxx"))
                sink (mock-sink ())
                octet (bytes-from-str "x")]
            (match (with-switch (fn [s]
              (let [jobs (vec-from-fn 8 (fn [_] (fiber-fork s (fn [_]
                       (Pair (flow-read source 1) (flow-write sink octet))))))
                    closer (fiber-fork s (fn [_]
                       (Pair (flow-close-source source) (flow-close sink))))
                    written (vec-fold (fn [count h]
                        (match (fiber-await h)
                          [(Ok (Pair (Ok b) (Ok ()))) (if (bytes-eq b octet) (+ count 1) -100)]
                          [(Ok (Pair (Ok b) (Err "flow closed"))) (if (bytes-eq b octet) count -100)]
                          [(Ok (Pair (Err "flow closed") (Ok ()))) (+ count 1)]
                          [(Ok (Pair (Err "flow closed") (Err "flow closed"))) count]
                          [_ -100])) 0 jobs)]
                (match (fiber-await closer) [(Ok (Pair (Ok ()) (Ok ()))) written] [_ -100]))))
              [(Ok n)
               (match (Pair (flow-read source 1) (flow-write sink octet))
                 [(Pair (Err "flow closed") (Err "flow closed"))
                  (let [snapshot (mock-contents sink)]
                    (and (int= n (bytes-len snapshot))
                      (bytes-eq snapshot (bytes-slice 0 n (bytes-from-str "xxxxxxxx")))))]
                 [_ false])]
              [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 40 (fn [i] i))) (let [_ (io-print \"flow\")] 42) 0)",
        "flow",
        &[],
    );
}

#[test]
fn virtual_time_waits_for_new_work_and_discards_cancelled_deadlines() {
    compare(
        r#"
        (decl round : Int -> Bool)
        (define (round _)
          (let [slow (mock-clock 100) fast (mock-clock 20)]
            (match (with-switch (fn [outer]
              (let [long (fiber-fork outer (fn [_] (clock-sleep-ms slow 500)))]
                (clock-sleep-ms slow 3)
                (let [middle (with-switch (fn [inner]
                         (fiber-await (fiber-fork inner (fn [_]
                           (let [before (clock-now-ms slow)]
                             (clock-sleep-ms fast 2)
                             (Pair before (Pair (clock-now-ms slow) (clock-now-ms fast)))))))))
                      _ (fiber-cancel long) cancelled (fiber-await long)]
                  (clock-sleep-ms fast 4)
                  (Pair middle (Pair cancelled (Pair (clock-now-ms slow) (clock-now-ms fast))))))))
              [(Ok (Pair (Ok (Ok (Pair 103 (Pair 105 22))))
                         (Pair (Err Cancelled) (Pair 105 26)))) true]
              [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 40 (fn [i] i))) (let [_ (io-print \"clock\")] 42) 0)",
        "clock",
        &[],
    );
}

#[test]
fn cancellation_at_dynamic_tail_safepoint_releases_callback_accumulator() {
    compare(
        r#"
        (decl recur : (String -> Unit) -> String -> Unit)
        (define (recur next value) (next (str-concat value "")))
        (decl round : Int -> Bool)
        (define (round i)
          (let [ready (chan-make 1)]
            (match (with-switch (fn [s]
              (let [job (fiber-fork s (fn [_]
                      (define (spin value) (recur spin value))
                      (vec-map (fn [j]
                        (let [payload (str-concat (int->str i) (int->str j))]
                          (if (int= j 1)
                            (let [_ (chan-send ready ()) _ (spin payload)] payload)
                            payload))) [0 1 2])))]
                (ignore (chan-recv ready))
                (fiber-cancel job)
                (fiber-await job))))
              [(Ok (Err Cancelled)) true] [_ false])))
        "#,
        "(if (vec-all? round (vec-from-fn 32 (fn [i] i))) (let [_ (io-print \"cancelled\")] 42) 0)",
        "cancelled",
        &[],
    );
}

#[test]
fn finite_non_tail_fiber_recursion_preserves_vm_result() {
    compare(
        r#"
        (decl descend : Int -> String -> Int)
        (define (descend depth payload)
          (if (int= depth 0) 0
            (+ (descend (- depth 1) (str-concat payload "")) (str-byte-len payload))))
        "#,
        r#"(match (with-switch (fn [s]
              (fiber-await (fiber-fork s (fn [_] (descend 40000 "é"))))))
            [(Ok (Ok 80000)) (io-print "stack") 42] [_ 0])"#,
        "stack",
        &[],
    );
}

#[test]
fn single_worker_cpu_rotation_matches_vm_observable_order() {
    // No explicit yield: the second fiber only runs between the markers if
    // the first crosses a scheduler slice during the tail-recursive work.
    compare_workers(
        r#"
        (decl spin : Int -> Unit)
        (define (spin n) (if (int= n 0) () (spin (- n 1))))
        "#,
        r#"(match (with-switch (fn [s]
              (ignore (fiber-fork s (fn [_] (io-print "a") (spin 200) (io-print "A"))))
              (ignore (fiber-fork s (fn [_] (io-print "b"))))))
            [(Ok ()) 42] [_ 0])"#,
        "abA",
        &[],
        &[(1, WorkerConfig::Single)],
    );
}
