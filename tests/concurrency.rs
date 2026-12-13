use gneiss::{
    core::ir::DefId,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, vm::Vm},
};

fn compile_source(source: &str) -> Vm {
    let program = infer::infer(&resolve::resolve_source(source).unwrap()).unwrap();
    Vm::new(compile::compile(&program).unwrap())
}
fn run(body: &str) -> String {
    let mut vm = compile_source(&format!(
        "(module cc) (define (ignore _) ()) (define (main _) {body})"
    ));
    vm.fuel = Some(100_000);
    assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
    vm.stdout
}

#[test]
fn cc_p1_repeatable_await() {
    assert_eq!(
        run(r#"
      (match (with-switch (fn [s]
        (let [h (fiber-fork s (fn [_] (io-print "x") 42))]
          (match (fiber-await h) [(Ok 42) (fiber-await h)] [_ (panic "first")]))))
        [(Ok (Ok 42)) 1] [_ 0])"#),
        "x"
    );
}

#[test]
fn cc_p2_fifo_and_backpressure() {
    assert_eq!(
        run(r#"
      (match (with-switch (fn [s]
        (let [c (chan-make 1)]
          (ignore (fiber-fork s (fn [_] (ignore (chan-send c 1)) (ignore (chan-send c 2)) (io-print "sent"))))
          (fiber-yield ())
          (io-print "recv")
          (Pair (chan-recv c) (chan-recv c)))))
        [(Ok (Pair (Ok 1) (Ok 2))) 1] [_ 0])"#),
        "recvsent"
    );
}

#[test]
fn cc_p3_rendezvous() {
    run(r#"
      (match (with-switch (fn [s]
        (let [c (chan-make 0) first (chan-try-send c 7)
              h (fiber-fork s (fn [_] (chan-recv c)))]
          (fiber-yield ())
          (Pair first (Pair (chan-try-send c 7) (fiber-await h))))))
        [(Ok (Pair None (Pair (Some (Ok ())) (Ok (Ok 7))))) 1] [_ 0])"#);
}

#[test]
fn cc_p4_close_drains_then_eof() {
    run(r#"
      (let [c (chan-make 1)]
        (ignore (chan-send c 9)) (chan-close c) (chan-close c)
        (match (Pair (chan-try-recv c) (Pair (chan-try-recv c) (chan-send c 10)))
          [(Pair (Some (Ok 9)) (Pair (Some (Err ChanClosed)) (Err ChanClosed))) 1] [_ 0]))"#);
}

#[test]
fn cc_p5_select_ties_and_ticket_revocation() {
    run(r#"
      (match (with-switch (fn [s]
        (let [a (chan-make 1) b (chan-make 1) c (chan-make 0)]
          (ignore (chan-send a 1)) (ignore (chan-send b 2))
          (let [first (select [(Recv a) (Recv b)]) second (chan-recv b)
                h (fiber-fork s (fn [_] (select [(Recv c) (Recv b) (Send c 4)])))]
            (fiber-yield ())
            (ignore (chan-send b 3))
            (Pair (Pair first second) (Pair (fiber-await h)
                (Pair (chan-try-send c 5) (chan-try-recv c))))))))
        [(Ok (Pair (Pair (Received 0 (Ok 1)) (Ok 2))
                   (Pair (Ok (Received 1 (Ok 3))) (Pair None None)))) 1] [_ 0])"#);
}

#[test]
fn cc_p6_join_daemon_and_lifo() {
    assert_eq!(
        run(r#"
      (match (with-switch (fn [s]
        (switch-on-release s (fn [_] (io-print "A")))
        (switch-on-release s (fn [_] (io-print "B")))
        (ignore (fiber-fork s (fn [_] (fiber-yield ()) (io-print "N"))))
        (let [[c : Chan Int] (chan-make 0)]
          (fiber-fork-daemon s (fn [_] (chan-recv c))))))
        [(Ok h) (io-print "!") (match (fiber-await h) [(Err Cancelled) 1] [_ 0])]
        [_ 0])"#),
        "NBA!"
    );
}

#[test]
fn cc_p7_offender_only_and_first_failure() {
    assert_eq!(
        run(r#"
      (let [handles (chan-make 2)
            result (with-switch (fn [s]
              (switch-on-release s (fn [_] (io-print "A")))
              (switch-on-release s (fn [_] (panic "later")))
              (let [[c : Chan Int] (chan-make 0)
                    sibling (fiber-fork s (fn [_] (ignore (chan-recv c)) 1))
                    child (fiber-fork s (fn [_] (panic "boom")))]
                (ignore (chan-send handles sibling)) (ignore (chan-send handles child))
                (chan-recv c))))]
        (match (Pair result (Pair (chan-recv handles) (chan-recv handles)))
          [(Pair (Err (Trapped "boom")) (Pair (Ok sibling) (Ok child)))
            (fiber-cancel child)
            (match (Pair (fiber-await sibling) (fiber-await child))
              [(Pair (Err Cancelled) (Err (Trapped "boom"))) 1] [_ 0])]
          [_ 0]))"#),
        "A"
    );
}

#[test]
fn cancel_nested_await_leaves_target_running() {
    assert_eq!(
        run(r#"
      (match (with-switch (fn [s]
        (let [c (chan-make 0) target (fiber-fork s (fn [_] (chan-recv c)))
              waiter (fiber-fork s (fn [_] (with-switch (fn [nested]
                (switch-on-release nested (fn [_] (io-print "closed")))
                (fiber-await target)))))]
          (fiber-yield ()) (fiber-cancel waiter) (fiber-cancel waiter)
          (ignore (chan-send c 7)) (Pair (fiber-await waiter) (fiber-await target)))))
        [(Ok (Pair (Err Cancelled) (Ok (Ok 7)))) 1] [_ 0])"#),
        "closed"
    );
}

#[test]
fn close_and_cancel_revoke_all_select_alternatives() {
    run(r#"
      (match (with-switch (fn [s]
        (let [a (chan-make 0) b (chan-make 0)
              h (fiber-fork s (fn [_] (select [(Send a 1) (Recv a) (Recv b)])))
              k (fiber-fork s (fn [_] (select [(Recv b) (Recv b)])))]
          (fiber-yield ())
          (fiber-cancel k)
          (chan-close a)
          (Pair (fiber-await h) (Pair (fiber-await k) (chan-try-send b 3))))))
        [(Ok (Pair (Ok (Sent 0 (Err ChanClosed))) (Pair (Err Cancelled) None))) 1]
        [_ 0])"#);
}

#[test]
fn deadlock_revokes_wait_and_cleanup_has_a_finite_budget() {
    for (hook, message, at) in [
        ("(io-print \"done\")", "scheduler deadlock", "(chan-recv c)"),
        ("(spin ())", "cleanup fuel exhausted", "spin"),
    ] {
        let source = format!(
            r#"(module cc)
          (define (spin x) (spin x))
          (define (main _)
            (let [_ (with-switch (fn [s]
              (switch-on-release s (fn [_] {hook}))
              (let [[c : Chan Int] (chan-make 0)] (chan-recv c))))] 1))"#
        );
        let mut vm = compile_source(&source);
        let error = vm.run(&DefId("cc.main".into()), &[]).unwrap_err();
        assert_eq!(error.message, message);
        let start = if at == "spin" {
            source.rfind("(spin x)").unwrap() + 1
        } else {
            source.find(at).unwrap()
        };
        assert_eq!(error.span, Span::new(0, start, start + at.len()));
        if message == "scheduler deadlock" {
            assert_eq!(vm.stdout, "done");
        }
    }
}

#[test]
fn cc_p9_rotates_cpu_slices_and_charges_total_fuel() {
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
    let main = DefId("cc.main".into());
    assert_eq!(vm.run(&main, &[]).unwrap(), 1);
    assert_eq!(vm.stdout, "ababc!");
    assert!(vm.fuel.unwrap() < 7952);
    vm.stdout.clear();
    vm.fuel = Some(1500);
    let trap = vm.run(&main, &[]).unwrap_err();
    assert_eq!(trap.message, "execution fuel exhausted");
    assert_eq!(vm.fuel, Some(0));
    assert_eq!(vm.stdout, "ab!");
    let call = "(int= n 0)";
    let start = source.find(call).unwrap();
    assert_eq!(trap.span, Span::new(0, start, start + call.len()));
}

#[test]
fn cc_n1_to_n6_origin_spans() {
    for (call, reason, hook) in [
        ("(fiber-fork s f)", "switch is closed", false),
        ("(fiber-fork-daemon s f)", "switch is closed", false),
        ("(fiber-fork s f)", "switch is cancelling", true),
        ("(switch-on-release s h)", "switch is cancelling", true),
        ("(chan-make -1)", "negative channel capacity", false),
        ("(select [])", "empty select", false),
    ] {
        let body = if hook {
            format!("(let [_ (with-switch (fn [s] (switch-on-release s (fn [_] (let [_ {call}] ())))))] 0)")
        } else if call.contains("fork") {
            format!("(match (with-switch (fn [s] s)) [(Ok s) (let [_ {call}] 0)] [_ 1])")
        } else {
            let ty = if call.contains("chan") {
                "Chan Int"
            } else {
                "SelectResult Int"
            };
            format!("(let [[x : {ty}] {call}] 0)")
        };
        let source =
            format!("(module cc) (define (f _) 1) (define (h _) ()) (define (main _) {body})");
        let mut vm = compile_source(&source);
        let result = vm.run(&DefId("cc.main".into()), &[]);
        let trap = if hook {
            assert_eq!(result.unwrap(), 0);
            vm.last_fiber_trap().unwrap().clone()
        } else {
            result.unwrap_err()
        };
        assert!(trap.message.contains(reason), "{trap}");
        let start = source.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}

#[test]
fn middle_switch_trap_isolates_outer_and_cancels_inner() {
    assert_eq!(
        run(r#"
      (match (with-switch (fn [outer]
        (let [handles (chan-make 1)
              middle (with-switch (fn [mid]
                (switch-on-release mid (fn [_] (io-print "A")))
                (switch-on-release mid (fn [_] (io-print "B")))
                (ignore (fiber-fork mid (fn [_]
                  (with-switch (fn [inner]
                    (switch-on-release inner (fn [_] (io-print "1")))
                    (switch-on-release inner (fn [_] (io-print "2")))
                    (let [[block : Chan Int] (chan-make 0)
                          h (fiber-fork inner (fn [_] (chan-recv block)))]
                      (ignore (chan-send handles h))
                      (fiber-await h)))))))
                (fiber-yield ())
                (panic "middle")))]
          (match (Pair middle (chan-try-recv handles))
            [(Pair (Err (Trapped "middle")) (Some (Ok h)))
              (match (fiber-await h)
                [(Err Cancelled) (io-print "outer") 1] [_ 0])]
            [_ 0]))))
        [(Ok 1) 1] [_ 0])"#),
        "21BAouter"
    );
}

#[test]
fn five_cpu_bound_fibers_share_slices_fairly() {
    let mut vm = compile_source(
        r#"(module cc)
      (define (spin n) (if (int= n 0) () (spin (- n 1))))
      (define (work label)
        (io-print label) (spin 115) (io-print label) (spin 115) (io-print label))
      (define (main _)
        (match (with-switch (fn [s]
          (let [_ (fiber-fork s (fn [_] (work "a")))
                _ (fiber-fork s (fn [_] (work "b")))
                _ (fiber-fork s (fn [_] (work "c")))
                _ (fiber-fork s (fn [_] (work "d")))
                _ (fiber-fork s (fn [_] (work "e")))] ())))
          [(Ok ()) 1] [_ 0]))"#,
    );
    vm.fuel = Some(50_000);
    assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
    assert_eq!(vm.stdout, "abcdeabcdeabcde");
}

#[test]
fn nested_traps_are_data_and_outer_survives() {
    assert_eq!(run(r#"
      (match (with-switch (fn [outer]
        (let [middle (with-switch (fn [mid]
          (let [inner (with-switch (fn [inside] (panic "inner")))]
            (match inner [(Err (Trapped "inner")) (io-print "m")]
                         [_ (panic "wrong inner")])
            42)))]
          (match middle [(Ok 42) (io-print "o") 1] [_ 0]))))
        [(Ok 1) 1] [_ 0])"#), "mo");
}

#[test]
fn release_hooks_drain_after_trap_and_preserve_first() {
    for (body, expected) in [("1", "hook-boom"), ("(panic \"body-boom\")", "body-boom")] {
        let source = format!(r#"(let [r (with-switch (fn [s]
          (switch-on-release s (fn [_] (io-print "1")))
          (switch-on-release s (fn [_] (io-print "2")))
          (switch-on-release s (fn [_] (io-print "3") (panic "hook-boom")))
          (switch-on-release s (fn [_] (io-print "4")))
          {body}))]
          (match r [(Err (Trapped "{expected}")) 1] [_ 0]))"#);
        assert_eq!(run(&source), "4321");
    }
}

#[test]
fn release_hook_nested_switch_and_cancelling_rejections() {
    for call in ["(fiber-fork s (fn [_] 1))", "(switch-on-release s (fn [_] ()))"] {
        let source = format!(r#"(module cc) (define (main _)
          (match (with-switch (fn [s]
            (switch-on-release s (fn [_] (io-print "1")))
            (switch-on-release s (fn [_] (let [_ {call}] ())))
            (switch-on-release s (fn [_]
              (match (with-switch (fn [inner] (io-print "3")))
                [(Ok ()) ()] [_ (panic "nested")])))))
            [(Err (Trapped "switch is cancelling")) 1] [_ 0]))"#);
        let mut vm = compile_source(&source);
        assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
        assert_eq!(vm.stdout, "31");
        let trap = vm.last_fiber_trap().unwrap();
        assert!(trap.message.contains("switch is cancelling"));
        let start = source.find(call).unwrap();
        assert_eq!(trap.span, Span::new(0, start, start + call.len()));
    }
}

#[test]
fn select_self_pair_duplicates_and_closed_ties() {
    run(r#"
      (match (with-switch (fn [s]
        (let [a (chan-make 0) b (chan-make 1) closed (chan-make 0)
              h (fiber-fork s (fn [_] (select [(Send a 1) (Recv a)])))]
          (fiber-yield ())
          (let [none (chan-try-recv a) one (select [(Send b 1) (Recv b)])
                dup (select [(Recv b) (Recv b)]) after (chan-try-recv b)]
            (chan-close closed)
            (let [tie (select [(Recv closed) (Send closed 2) (Recv a)])]
              (ignore (fiber-await h))
              (match (Pair none (Pair one (Pair dup (Pair after (Pair tie (fiber-await h))))))
                [(Pair (Some (Ok 1)) (Pair (Sent 0 (Ok ())) (Pair (Received 0 (Ok 1))
                  (Pair None (Pair (Received 0 (Err ChanClosed)) (Ok (Sent 0 (Ok ())))))))) 1]
                [_ 0]))))))
        [(Ok 1) 1] [_ 0])"#);
}

#[test]
fn select_winner_revokes_other_channel_ticket() {
    run(r#"
      (match (with-switch (fn [s]
        (let [a (chan-make 0) b (chan-make 0)
              h (fiber-fork s (fn [_] (select [(Recv a) (Recv b)])))]
          (fiber-yield ()) (ignore (chan-send a 11))
          (match (Pair (fiber-await h) (chan-try-send b 12))
            [(Pair (Ok (Received 0 (Ok 11))) None) 1] [_ 0]))))
        [(Ok 1) 1] [_ 0])"#);
}

#[test]
fn done_cancel_is_idempotent() {
    run(r#"
      (match (with-switch (fn [s]
        (let [h (fiber-fork s (fn [_] 42))]
          (ignore (fiber-await h)) (fiber-cancel h) (fiber-cancel h)
          (fiber-await h)))) [(Ok (Ok 42)) 1] [_ 0])"#);
}

#[test]
fn channel_many_producers_consumers() {
    for capacity in [0, 1, 4] {
        let source = format!(r#"(module cc)
          (define (ignore _) ())
          (define (producers s c n) (if (int= n 0) ()
            (let [_ (fiber-fork s (fn [_] (ignore (chan-send c n))))]
              (producers s c (- n 1)))))
          (define (consumers s c results n) (if (int= n 0) ()
            (let [_ (fiber-fork s (fn [_] (ignore (chan-send results (chan-recv c)))))]
              (consumers s c results (- n 1)))))
          (define (collect results n seen) (if (int= n 0) seen
            (match (chan-recv results)
              [(Ok (Ok x))
                (if (and (int< 0 x) (int< x 26))
                  (collect results (- n 1) (bit-or seen (bit-shl (- x 1) 1)))
                  (panic "invalid id"))]
              [_ (panic "bad receive")])))
          (define (main _)
            (match (with-switch (fn [s]
              (let [c (chan-make {capacity}) results (chan-make 25)]
                (producers s c 25) (consumers s c results 25) (collect results 25 0))))
              [(Ok seen) (if (int= seen (- (bit-shl 25 1) 1)) 1 0)] [_ 0]))"#);
        let mut vm = compile_source(&source);
        vm.fuel = Some(100_000);
        assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
    }
}

#[test]
fn close_wakes_five_senders_and_receivers() {
    let source = r#"(module cc)
      (define (ignore _) ())
      (define (senders s c out n) (if (int= n 0) ()
        (let [_ (fiber-fork s (fn [_] (ignore (chan-send out (chan-send c n)))))]
          (senders s c out (- n 1)))))
      (define (receivers s c out n) (if (int= n 0) ()
        (let [_ (fiber-fork s (fn [_] (ignore (chan-send out (chan-recv c)))))]
          (receivers s c out (- n 1)))))
      (define (check-send c n) (if (int= n 0) 1
        (match (chan-recv c) [(Ok (Err ChanClosed)) (check-send c (- n 1))] [_ 0])))
      (define (check-recv c n) (if (int= n 0) 1
        (match (chan-recv c) [(Ok (Err ChanClosed)) (check-recv c (- n 1))] [_ 0])))
      (define (main _)
        (match (with-switch (fn [s]
          (let [a (chan-make 0) b (chan-make 0) sends (chan-make 5) recvs (chan-make 5)]
            (senders s a sends 5) (receivers s b recvs 5) (fiber-yield ())
            (chan-close a) (chan-close a) (chan-close b) (chan-close b)
            (+ (check-send sends 5) (check-recv recvs 5)))))
          [(Ok 2) 1] [_ 0]))"#;
    let mut vm = compile_source(source);
    vm.fuel = Some(100_000);
    assert_eq!(vm.run(&DefId("cc.main".into()), &[]).unwrap(), 1);
}
