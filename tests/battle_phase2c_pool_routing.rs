#![forbid(unsafe_code)]

use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{
        compile,
        vm::{Vm, WorkerConfig},
    },
};
use std::process::Command;

fn vm(source: &str) -> Vm {
    let program = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&program).unwrap());
    vm.set_worker_config(WorkerConfig::Count(4));
    vm.set_force_remote(false);
    vm
}

fn run(vm: &mut Vm) -> i64 {
    vm.run(&DefId("battle.main".into()), &[])
        .unwrap_or_else(|trap| panic!("{trap:?}, fiber: {:?}", vm.last_fiber_trap()))
}

#[test]
fn fanout_conserves_each_reply_at_all_capacities() {
    let source = r#"(module battle)
      (define (main _)
        (let [c (chan-make CAPACITY)]
          (match (with-switch (fn [s]
            (let [senders (vec-from-fn 20 (fn [i] (fiber-fork s (fn [_]
                    (let [reply (chan-make 0)]
                      (match (chan-send c (Pair i reply))
                        [(Ok ()) (chan-recv reply)] [_ (panic "send")]))))))
                  receivers (vec-from-fn 20 (fn [_] (fiber-fork s (fn [_]
                    (match (chan-recv c)
                      [(Ok (Pair i reply)) (chan-send reply i)] [_ (panic "receive")])))))]
              (vec-fold (fn [good i]
                (match (fiber-await (vec-get i senders))
                  [(Ok (Ok n)) (and good (int= n i))] [_ false]))
                true (vec-from-fn 20 (fn [i] i))))))
            [(Ok true) 1] [_ 0])))"#;
    for capacity in [0, 1, 4] {
        let mut vm = vm(&source.replace("CAPACITY", &capacity.to_string()));
        for _ in 0..3 {
            assert_eq!(run(&mut vm), 1, "capacity {capacity}");
        }
        assert!(vm.workers_spawned() >= 3);
    }
}

#[test]
fn competing_three_way_select_preserves_losing_messages() {
    let mut vm = vm(r#"(module battle)
      (define (main _)
        (let [a (chan-make 1) b (chan-make 1) c (chan-make 1)]
          (match (with-switch (fn [s]
            (let [h (fiber-fork s (fn [_] (select [(Recv a) (Recv b) (Recv c)])))
                  x (fiber-fork s (fn [_] (chan-send a 11)))
                  y (fiber-fork s (fn [_] (chan-send b 22)))
                  z (fiber-fork s (fn [_] (chan-send c 33)))
                  chosen (fiber-await h)
                  _ (fiber-await x) _ (fiber-await y) _ (fiber-await z)]
              (match chosen
                [(Ok (Received 0 (Ok 11))) (Pair (chan-recv b) (chan-recv c))]
                [(Ok (Received 1 (Ok 22))) (Pair (chan-recv a) (chan-recv c))]
                [(Ok (Received 2 (Ok 33))) (Pair (chan-recv a) (chan-recv b))]
                [_ (panic "select")]))))
            [(Ok (Pair (Ok 22) (Ok 33))) 1]
            [(Ok (Pair (Ok 11) (Ok 33))) 1]
            [(Ok (Pair (Ok 11) (Ok 22))) 1]
            [_ 0])))"#);
    for _ in 0..8 {
        assert_eq!(run(&mut vm), 1);
    }
}

#[test]
fn nested_remote_scope_drains_daemon_and_hooks_in_order() {
    let mut vm = vm(r#"(module battle)
      (define (main _)
        (match (with-switch (fn [outer]
          (fiber-await (fiber-fork outer (fn [_]
            (let [events (chan-make 3)
                  result (with-switch (fn [inner]
                    (switch-on-release inner (fn [_] (let [_ (chan-send events 1)] ())))
                    (switch-on-release inner (fn [_] (let [_ (chan-send events 2)] ())))
                    (let [[blocked : Chan Int] (chan-make 0)
                          daemon (fiber-fork-daemon inner (fn [_] (chan-recv blocked)))
                          normal (fiber-fork inner (fn [_] (chan-send events 3)))]
                      (let [_ (fiber-await normal)] daemon))))]
              (match result
                [(Ok daemon) (Pair (fiber-await daemon)
                  (Pair (chan-recv events) (Pair (chan-recv events) (chan-recv events))))]
                [_ (panic "nested")])))))))
          [(Ok (Ok (Pair (Err Cancelled) (Pair (Ok 3) (Pair (Ok 2) (Ok 1)))))) 1]
          [_ 0]))"#);
    for _ in 0..4 {
        assert_eq!(run(&mut vm), 1);
    }
}

#[test]
fn concurrent_lazy_global_and_recursive_calls() {
    let mut vm = vm(r#"(module battle)
      (define values (vec-from-fn 128 (fn [i] (+ i 10))))
      (define (even n) (if (int= n 0) true (odd (- n 1))))
      (define (odd n) (if (int= n 0) false (even (- n 1))))
      (define (main _)
        (match (with-switch (fn [s]
          (let [hs (vec-from-fn 20 (fn [i] (fiber-fork s (fn [_]
                     (and (even 8) (int= (vec-get i values) (+ i 10)))))))]
            (vec-fold (fn [ok h]
              (match (fiber-await h) [(Ok true) ok] [_ false])) true hs))))
          [(Ok true) 1] [_ 0]))"#);
    assert_eq!(run(&mut vm), 1);
}

#[test]
fn cancelled_select_does_not_consume_later_sends() {
    let mut vm = vm(r#"(module battle)
      (define (main _)
        (let [a (chan-make 0) b (chan-make 0) c (chan-make 0)
              ready (chan-make 1)]
          (match (with-switch (fn [s]
            (let [h (fiber-fork s (fn [_]
                      (let [_ (chan-send ready ())] (select [(Recv a) (Recv b) (Recv c)]))))
                  _ (chan-recv ready) _ (fiber-cancel h) result (fiber-await h)]
              (Pair result (Pair (chan-try-send a 1)
                (Pair (chan-try-send b 2) (chan-try-send c 3)))))))
            [(Ok (Pair (Err Cancelled) (Pair None (Pair None None)))) 1]
            [_ 0])))"#);
    for _ in 0..8 {
        assert_eq!(run(&mut vm), 1);
    }
}

#[test]
fn shared_mock_source_and_sink_conserve_bytes() {
    let mut vm = vm(r#"(module battle)
      (define (main _)
        (let [source (mock-source (bytes-from-str "abcdefghijklmnop"))
              sink (mock-sink ())]
          (match (with-switch (fn [s]
            (let [hs (vec-from-fn 16 (fn [_] (fiber-fork s (fn [_]
                       (match (flow-read source 1)
                         [(Ok bytes) (flow-write sink bytes)] [_ (panic "read")])))))]
              (vec-fold (fn [ok h]
                (match (fiber-await h) [(Ok (Ok ())) ok] [_ false])) true hs))))
            [(Ok true) (if (int= (bytes-len (mock-contents sink)) 16)
                         (match (flow-read source 1)
                           [(Ok end) (if (int= (bytes-len end) 0) 1 0)] [_ 0])
                         0)]
            [_ 0])))"#);
    for _ in 0..4 {
        assert_eq!(run(&mut vm), 1);
    }
}

#[test]
fn cli_rejects_invalid_and_duplicate_worker_options() {
    for (args, reason) in [
        (
            vec!["repl", "--workers", "0"],
            "--workers requires a positive integer or auto",
        ),
        (
            vec!["serve", "--workers", "-1"],
            "--workers requires a positive integer or auto",
        ),
        (
            vec!["repl", "--workers", "1", "--workers", "4"],
            "duplicate --workers option",
        ),
        (
            vec!["serve", "--workers", "auto", "--workers", "1"],
            "duplicate --workers option",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_gneiss"))
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(reason),
            "{args:?}: {output:?}"
        );
    }
}
