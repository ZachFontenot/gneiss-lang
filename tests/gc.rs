use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, host_io::StdHostIo, vm::Vm},
};

fn compile_vm(source: &str) -> Vm {
    let resolved = resolve::resolve_source(source).unwrap();
    let core = infer::infer(&resolved).unwrap();
    Vm::new(compile::compile(&core).unwrap())
}

#[test]
fn source_recursive_closures_are_collected_during_execution() {
    // Each invocation allocates a fresh two-closure cycle. Calling the group
    // ensures its captured sibling handles remain valid across collections.
    // The inner group is a non-tail initializer, exercising Rec and Unbind
    // before the enclosing function returns.
    let mut vm = compile_vm(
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
    );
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

#[test]
fn byte_pressure_collects_large_strings_below_the_object_threshold() {
    let mut vm = compile_vm(
        r#"(module gc)
        (define (loop n half total)
          (if (int= n 0) total
            (loop (- n 1) half (+ total (str-byte-len (str-concat half half))))))
        (define (main args) (loop 120 (vec-get 0 args) 0))"#,
    );
    let mib = 1024 * 1024;
    let total = vm
        .run(&DefId("gc.main".into()), &["x".repeat(mib / 2)])
        .unwrap();
    assert_eq!(total, (120 * mib) as i64);
    assert!(vm.heap.peak_live < 1024);
    assert!(vm.heap.collections > 0);
    assert!(vm.heap.peak_live_bytes >= mib);
    assert!(
        vm.heap.peak_live_bytes < 16 * mib,
        "peak bytes: {}",
        vm.heap.peak_live_bytes
    );
}

#[test]
fn streaming_output_reaches_process_streams_without_filling_vm_buffers() {
    // Use a child so the test can check both real process streams without
    // printing 20,000 lines to the cargo test runner.
    const CHILD: &str = "GNEISS_TEST_GC_STREAMING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "streaming_output_reaches_process_streams_without_filling_vm_buffers",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert_eq!(
            String::from_utf8(output.stdout)
                .unwrap()
                .matches("streamed line\n")
                .count(),
            20_000
        );
        assert_eq!(output.stderr, b"streamed diagnostic\n");
        return;
    }
    let mut vm = compile_vm(
        r#"(module gc)
        (define (lines n)
          (if (int= n 0) 0
            (let [] (io-println "streamed line") (lines (- n 1)))))
        (define (main args) (io-eprintln "streamed diagnostic") (lines 20000))"#,
    );
    vm.set_host_io(std::rc::Rc::new(StdHostIo::streaming()));
    assert_eq!(vm.run(&DefId("gc.main".into()), &[]).unwrap(), 0);
    assert!(vm.stdout.is_empty() && vm.stderr.is_empty());
}
