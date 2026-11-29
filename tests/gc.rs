use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};

#[test]
fn source_recursive_closures_are_collected_during_execution() {
    // Each invocation allocates a fresh two-closure cycle. Calling the group
    // ensures its captured sibling handles remain valid across collections.
    // The inner group is a non-tail initializer, exercising Rec and Unbind
    // before the enclosing function returns.
    let resolved = resolve::resolve_source(
        r#"(module gc)
        (define (cycle n)
          (let [result
                 (let []
                   (define (even? k) (if (int= k 0) true (odd? (- k 1))))
                   (define (odd? k) (if (int= k 0) false (even? (- k 1))))
                   (even? n))]
            result))
        (define (repeat n)
          (if (int= n 0)
            42
            (if (cycle 4) (repeat (- n 1)) (panic "broken closure cycle"))))
        (define (main args) (repeat 20000))"#,
    )
    .unwrap();
    let core = infer::infer(&resolved).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("gc.main".into()), &[]).unwrap(), 42);

    // peak_live is recorded by Heap::alloc, before any subsequent collection,
    // so this checks bounded retention throughout the evaluation, not only at
    // its end. Forty thousand cyclic closures were allocated in total.
    assert!(vm.heap.collections > 20);
    assert!(vm.heap.reclaimed >= 38_000);
    assert!(
        vm.heap.peak_live < 2_048,
        "peak objects: {}",
        vm.heap.peak_live
    );
    assert!(vm.max_frames <= 3, "peak frames: {}", vm.max_frames);

    let before = vm.heap.live();
    let freed = vm.collect(&[]);
    assert!(vm.heap.reclaimed >= 40_000);
    // Exactly the 40,000 cyclic closures plus run()'s argument vector.
    assert_eq!(vm.heap.reclaimed, 40_001);
    assert!(freed > 0);
    assert!(vm.heap.live() < before);
    // Only the three installed top-level closures remain as generation roots.
    assert_eq!(vm.heap.live(), 3);
}
