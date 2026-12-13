#![forbid(unsafe_code)]

use gneiss::{
    core::ir::DefId,
    resolve,
    span::Span,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn check(src: &str, trap: Option<(&str, &str)>, reuse: bool) {
    let core = infer::infer(&resolve::resolve_source(src).unwrap()).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("battle.main".into()), &[]).unwrap(), 42);
    if let Some((reason, origin)) = trap {
        let start = src.find(origin).unwrap();
        let actual = vm.last_fiber_trap().expect("missing VM fiber trap");
        assert_eq!(actual.message, reason);
        assert_eq!(actual.span, Span::new(0, start, start + origin.len()));
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = Temp(std::env::temp_dir().join(format!(
        "p3b-terra-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir(&dir.0).unwrap();
    let source = dir.0.join("battle.gneiss");
    let binary = dir.0.join("program");
    fs::write(&source, src).unwrap();
    let build = Command::new(env!("CARGO_BIN_EXE_gneiss"))
        .args(["build", "--frontend", "seed", "--no-stdlib", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build stderr: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    for workers in [1, 4] {
        let out = Command::new(&binary)
            .env("GNEISS_WORKERS", workers.to_string())
            .env("GNEISS_RT_STATS", "1")
            .env_remove("GNEISS_FUEL")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        let diagnostic = format!(
            "workers={workers} exit={:?} stdout={:?} stderr={err:?}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(out.status.code(), Some(42), "{diagnostic}");
        assert_eq!(out.stdout, vm.stdout.as_bytes(), "{diagnostic}");
        assert!(err.ends_with(" live_allocs=0\n"), "{diagnostic}");
        if reuse {
            let hits: u64 = err
                .split("reuse_hits=")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!(hits > 0, "{diagnostic}");
        }
        if let Some((reason, origin)) = trap {
            let start = src.find(origin).unwrap();
            assert!(
                err.lines().any(|line| line
                    == format!(
                        "fiber_trap={reason} trap_span=0:{start}..{}",
                        start + origin.len()
                    )),
                "{diagnostic}"
            );
        }
    }
}

const COMMON: &str = r#"(module battle)
(define-type List Nil (Cons Int List))
(decl bump : List -> List)
(define (bump xs) (match xs [Nil Nil] [(Cons x rest) (Cons (+ x 1) (bump rest))]))
(decl rebuild : List -> List)
(define (rebuild xs) (match xs [Nil Nil] [(Cons x rest) (Cons x (rebuild rest))]))
(decl ignore : a -> Unit) (define (ignore _) ())
"#;

#[test]
fn shared_graph_and_unique_spines() {
    let src = format!(
        r#"{COMMON}
(decl main : [String] -> Int)
(define (main args)
  (let [big 9223372036854775807
        bytes (bytes-slice 1 301 (bytes-from-str "x{}y"))
        im (int-map-insert 7 big int-map-empty)
        sm (str-map-insert "key" big str-map-empty)
        shared (Cons big (Cons 17 Nil))]
    (match (with-switch (fn [s]
      (let [jobs (vec-from-fn 8 (fn [i] (fiber-fork s (fn [_]
        (let [local (bump (Cons i (Cons 2 (Cons 3 Nil)))) rebuilt (rebuild shared)]
          (match (Pair rebuilt local)
            [(Pair (Cons x (Cons y Nil)) (Cons a (Cons b (Cons c Nil))))
              (if (and (int= x big) (and (int= y 17) (and (int= a (+ i 1))
                  (and (int= b 3) (and (int= c 4) (and (int= (bytes-len bytes) 300)
                    (and (bytes-eq bytes (bytes-from-str "{}"))
                      (and (match (int-map-get 7 im) [(Some n) (int= n big)] [_ false])
                           (match (str-map-get "key" sm) [(Some n) (int= n big)] [_ false]))))))))) 1 0)]
            [_ 0]))))))]
        (vec-fold (fn [sum h] (+ sum (match (fiber-await h) [(Ok n) n] [_ 0]))) 0 jobs))))
      [(Ok 8) (match shared [(Cons x (Cons 17 Nil)) (if (int= x big) 42 0)] [_ 0])]
      [_ 0])))"#,
        "a".repeat(300),
        "a".repeat(300)
    );
    check(&src, None, true);
}

#[test]
fn globals_are_not_mutated_by_fibers() {
    let src = format!(
        r#"{COMMON}
(decl global : List) (define global (Cons 10 (Cons 20 Nil)))
(decl main : [String] -> Int)
(define (main args)
 (match (with-switch (fn [s]
   (let [jobs (vec-from-fn 8 (fn [_] (fiber-fork s (fn [_] (bump global)))))]
     (vec-fold (fn [n h] (match (fiber-await h)
       [(Ok (Cons 11 (Cons 21 Nil))) (+ n 1)] [_ n])) 0 jobs))))
   [(Ok 8) (match global [(Cons 10 (Cons 20 Nil)) 42] [_ 0])] [_ 0]))"#
    );
    check(&src, None, false);
}

fn callback_trap(callback: &str, origin: &str) {
    let src = format!(
        r#"{COMMON}
(decl main : [String] -> Int)
(define (main args)
 (let [result (with-switch (fn [s]
   (fiber-fork s (fn [_]
     (let [m (int-map-insert 1 "owned" int-map-empty)
           xs [2 0 4] tree (Cons 5 (Cons 6 Nil))]
       (let [v {callback}]
         (+ (vec-len xs) (+ (int-map-len m) (match tree [(Cons n _) (+ n v)] [_ 0])))))))))]
   (match result [(Err (Trapped "division by zero")) 42] [_ 0])))"#
    );
    check(&src, Some(("division by zero", origin)), false);
}

#[test]
fn map_callback_trap_unwinds() {
    callback_trap(
        "(vec-len (vec-map (fn [x] (int->str (/ 8 x))) xs))",
        "(/ 8 x)",
    );
}
#[test]
fn fold_callback_trap_unwinds() {
    callback_trap("(vec-fold (fn [a x] (/ a x)) 12 xs)", "(/ a x)");
}

#[test]
fn cancelled_nested_case_unwinds_owned_values() {
    let src = format!(
        r#"{COMMON}
(decl main : [String] -> Int)
(define (main args)
 (match (with-switch (fn [s]
   (let [ready (chan-make 0) [gate : Chan Int] (chan-make 0)
         h (fiber-fork s (fn [_]
           (let [tree (bump (Cons 1 (Cons 2 Nil))) m (int-map-insert 1 "owned" int-map-empty)
                 xs ["one" "two"]]
             (match tree [(Cons a rest)
               (match rest [(Cons b Nil)
                 (ignore (chan-send ready ()))
                 (ignore (chan-recv gate))
                 (Cons (+ a (int-map-len m)) (Cons (+ b (vec-len xs)) Nil))]
                 [_ Nil])] [_ Nil]))))]
     (ignore (chan-recv ready)) (fiber-cancel h)
     (fiber-await h))))
   [(Ok (Err Cancelled)) 42] [_ 0]))"#
    );
    check(&src, None, false);
}
