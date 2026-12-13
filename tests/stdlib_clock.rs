#[path = "support/temp.rs"]
mod temp;

use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::path::Path;

fn run(body: &str) {
    let dir = temp::Temp::new();
    let source = format!(
        r#"(module test)
(import gneiss.clock as clock)
(decl check : String -> Bool -> Unit)
(define (check name passed) (if passed () (panic name)))
(decl main : [String] -> Int)
(define (main args)
  {body}
  0)"#
    );
    let entry = dir.write("test.gneiss", &source);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("stdlib");
    let program = resolve::load_with_roots(&entry, &[root]).unwrap();
    let core = infer::infer(&program).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
}

#[test]
fn deadlines_and_sleep_at_integer_bounds() {
    run(r#"
    (let [clk (mock-clock 9223372036854775800)
          limit 9223372036854775807
          past -9223372036854775808]
      (check "negative" (match (clock.after-ms -1 clk)
        [(Err msg) (str= msg "negative delay")] [(Ok _) false]))
      (check "overflow" (match (clock.after-ms 8 clk)
        [(Err msg) (str= msg "Int overflow")] [(Ok _) false]))
      (check "exact limit" (match (clock.after-ms 7 clk)
        [(Ok deadline) (int= deadline limit)] [(Err _) false]))
      (clock-sleep-ms clk 2)
      (check "remaining" (int= (clock.remaining-ms limit clk) 5))
      (clock.sleep-until limit clk)
      (check "woke at limit" (int= (clock-now-ms clk) limit))
      (check "zero" (match (clock.after-ms 0 clk)
        [(Ok deadline) (int= deadline limit)] [(Err _) false]))
      (check "due" (int= (clock.remaining-ms limit clk) 0))
      (check "past" (int= (clock.remaining-ms past clk) 0))
      (clock.sleep-until limit clk)
      (clock.sleep-until past clk)
      (check "no further sleep" (int= (clock-now-ms clk) limit)))"#);
}

#[test]
fn nested_measurements_run_each_thunk_once() {
    run(r#"
    (let [clk (mock-clock 100)
          measured (clock.measure clk (fn [_]
            (clock-sleep-ms clk 3)
            (clock.measure clk (fn [_] (clock-sleep-ms clk 5) "done"))))]
      (match measured
        [(Pair (Pair value inner) outer)
          (check "result" (str= value "done"))
          (check "inner" (int= inner 5))
          (check "outer" (int= outer 8))])
      (check "one call each" (int= (clock-now-ms clk) 108)))"#);
}
