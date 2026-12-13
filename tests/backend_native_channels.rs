//! Stress tests for native channel and select behavior across scheduler modes.
#[path = "support/native.rs"]
mod native;
use native::Binary;
use std::process::Output;

fn source(body: &str) -> String {
    format!(
        "(module battle)\n\
         (decl ignore : a -> Unit) (define (ignore _) ())\n\
         (decl main : [String] -> Int) (define (main args) {body})"
    )
}

impl Binary {
    fn build(src: &str) -> Self {
        Self::compile_seed("program.gneiss", src)
    }

    fn run(&self, workers: usize) -> Output {
        self.command(workers).output().unwrap()
    }
}

fn success(output: &Output, code: i32) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(
        stderr.ends_with(" live_allocs=0\n"),
        "expected zero live allocations: {stderr}"
    );
}

fn verify_both(src: &str, code: i32) {
    let binary = Binary::build(src);
    for workers in [1, 4] {
        let output = binary.run(workers);
        success(&output, code);
    }
}

#[test]
fn token_ring_conserves_boxed_payloads_on_both_channel_capacities() {
    for capacity in [0, 1] {
        let src = format!(
            r#"(module battle)
            (define-type Token Stop (Pass Int Bytes))
            (decl drain : Int -> Chan Token -> Int)
            (define (drain n c)
              (if (int= n 0) 0
                (match (chan-recv c)
                  [(Ok (Pass i b))
                    (if (and (bytes-eq b (bytes-from-str "ring"))
                             (and (int< 0 i) (int< i 41)))
                      (bit-or (bit-shl (- i 1) 1) (drain (- n 1) c)) 0)]
                  [_ 0])))
            (decl main : [String] -> Int)
            (define (main args)
              (match (with-switch (fn [s]
              (let [c (chan-make {capacity})
                    _ (vec-fold (fn [_ i]
                      (let [_ (fiber-fork s (fn [_]
                        (chan-send c (Pass (+ i 1) (bytes-from-str "ring")))))] ()))
                      () (vec-from-fn 40 (fn [i] i)))]
                (drain 40 c))))
              [(Ok seen) (if (int= seen (- (bit-shl 40 1) 1)) 42 0)] [_ 0]))"#
        );
        verify_both(&src, 42);
    }
}

#[test]
fn close_drains_buffer_before_reporting_closed() {
    verify_both(
        &source(
            r#"(let [a (chan-make 1)
                    _ (chan-send a 7)
                    _ (chan-close a)
                    _ (chan-close a)]
                (match (Pair (chan-recv a) (chan-try-recv a))
                  [(Pair (Ok 7) (Some (Err ChanClosed))) 42]
                  [_ 0]))"#,
        ),
        42,
    );
}

#[test]
fn try_operations_and_self_select_never_self_match() {
    verify_both(
        &source(
            r#"(match (with-switch (fn [s]
              (let [empty (chan-make 0) full (chan-make 1)
                  _ (chan-send full 3) _ (chan-close full)
                  a (chan-try-send empty 1)
                  b (chan-try-recv empty)
                  c (chan-try-send full 4)
                  d (chan-try-recv full)
                  e (chan-try-recv full)
                  peer (fiber-fork s (fn [_] (chan-recv empty)))
                  selected (select [(Send empty 9) (Recv empty)])]
              (match (Pair (Pair a (Pair b (Pair c (Pair d e))))
                           (Pair selected (fiber-await peer)))
                [(Pair (Pair None (Pair None
                         (Pair (Some (Err ChanClosed))
                           (Pair (Some (Ok 3)) (Some (Err ChanClosed))))))
                       (Pair (Sent 0 (Ok ())) (Ok (Ok 9)))) 42]
                [_ 0]))))
              [(Ok 42) 42] [_ 0])"#,
        ),
        42,
    );
}
