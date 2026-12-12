use gneiss::{
    core::ir::DefId,
    live::{LiveSession, PublishOutcome},
    resolve::resolve_source,
    span::Span,
    types::infer::infer,
    vm::{
        bytecode::{
            Code, CodeChunk, CodeId, CodeImage, CodeMeta, CodeStore, GenTable, Program, RevisionId,
            WorkerMetadata,
        },
        compile::compile,
        heap::{GlobalId, Value},
        vm::Vm,
    },
};
use std::{collections::BTreeMap, sync::Arc, thread};

fn assert_send_sync<T: Send + Sync + 'static>() {}

#[test]
fn metadata_types_are_send_sync_and_share_arcs() {
    assert_send_sync::<Code>();
    assert_send_sync::<CodeChunk>();
    assert_send_sync::<CodeStore>();
    assert_send_sync::<GenTable>();
    assert_send_sync::<Program>();
    assert_send_sync::<CodeImage>();
    assert_send_sync::<WorkerMetadata>();
    assert_send_sync::<RevisionId>();
    assert_send_sync::<CodeId>();
    assert_send_sync::<GlobalId>();

    let resolved = resolve_source(
        "(module meta)\n\
         (define (inc x) (+ x 1))\n",
    )
    .unwrap();
    let core = infer(&resolved).unwrap();
    let vm = Vm::new(compile(&core).unwrap());

    let a = vm.worker_metadata();
    let b = vm.worker_metadata();
    assert!(!a.is_live());
    assert!(Arc::ptr_eq(&a.generation, &b.generation));
    match (&a.code, &b.code) {
        (CodeImage::Batch(pa), CodeImage::Batch(pb)) => assert!(Arc::ptr_eq(pa, pb)),
        _ => panic!("expected batch code image"),
    }
}

#[test]
fn batch_metadata_runs_zero_capture_functions_across_os_threads_without_leaking_heap_handles() {
    let source = "(module parallel)\n\
         (define bias [10 20 30])\n\
         (define (sum-to n acc) (if (int= n 0) acc (sum-to (- n 1) (+ acc n))))\n\
         (define (add-pair a b) (+ a b))\n\
         (define (read-bias _) (vec-len bias))\n";
    let resolved = resolve_source(source).unwrap();
    let core = infer(&resolved).unwrap();
    let mut home = Vm::new(compile(&core).unwrap());
    home.initialize().unwrap();
    // Home heap has evaluated globals (`bias`, closures); metadata must carry none of them.
    assert!(home.heap.live() > 0);

    let meta = home.worker_metadata();
    let sum_id = DefId("parallel.sum-to".into());
    let add_id = DefId("parallel.add-pair".into());
    let bias_id = DefId("parallel.bias".into());
    let read_bias_id = DefId("parallel.read-bias".into());

    let sum_gid = meta.generation.definitions[&sum_id];
    let add_gid = meta.generation.definitions[&add_id];
    let bias_gid = meta.generation.definitions[&bias_id];
    let read_bias_gid = meta.generation.definitions[&read_bias_id];

    assert!(meta.zero_capture_function(sum_gid).is_some());
    assert!(meta.zero_capture_function(add_gid).is_some());
    assert!(meta.zero_capture_function(read_bias_gid).is_some());
    assert!(meta.zero_capture_function(bias_gid).is_none());

    let bias_start = source.find("bias)").unwrap();
    let expected_bias_span = Span::new(0, bias_start, bias_start + "bias".len());

    let handles: Vec<_> = (0..4_i64)
        .map(|worker_idx| {
            let meta = meta.clone();
            thread::spawn(move || {
                let mut worker = Vm::from_worker_metadata(meta);
                assert_eq!(worker.heap.live(), 0);
                // Recursive function exercises JumpLoop / direct_self on the worker thread.
                let partial = worker
                    .call(Value::Global(sum_gid), Value::Int(100 + worker_idx))
                    .unwrap();
                let sum = worker.call(partial, Value::Int(0)).unwrap();
                let p = worker
                    .call(Value::Global(add_gid), Value::Int(worker_idx))
                    .unwrap();
                let added = worker.call(p, Value::Int(40)).unwrap();

                // Heap-valued module globals are not pre-copied as raw worker-0 GcIds.
                let err = worker
                    .call(Value::Global(read_bias_gid), Value::Unit)
                    .unwrap_err();
                assert!(
                    err.message.contains("uninitialized global parallel.bias"),
                    "unexpected trap: {}",
                    err.message
                );
                assert_eq!(err.span, expected_bias_span);

                (sum, added)
            })
        })
        .collect();

    for (worker_idx, handle) in handles.into_iter().enumerate() {
        let i = worker_idx as i64;
        let n = 100 + i;
        let expected_sum = n * (n + 1) / 2;
        assert_eq!(
            handle.join().unwrap(),
            (Value::Int(expected_sum), Value::Int(40 + i))
        );
    }
}

#[test]
fn live_metadata_snapshot_isolates_workers_across_publish_and_slot_reuse() {
    let mut sources = BTreeMap::new();
    sources.insert(
        "live.gneiss".into(),
        "(module live)\n(define (step x) (+ x 1))\n".into(),
    );
    let mut session = LiveSession::from_sources(sources).unwrap();
    let step_id = DefId("live.step".into());

    let snap1 = session.vm.worker_metadata();
    assert!(snap1.is_live());
    let version_before = session.vm.code_store.version();
    let step_gid = snap1.generation.definitions[&step_id];
    let old_init = snap1.global_code(step_gid).unwrap();
    let old_code_arc = snap1.code.arc_code(old_init).unwrap();

    // Publish compatible v2 and collect unreferenced v1 code chunks.
    let outcome = session.load_module(
        Some("live.gneiss"),
        "(module live)\n(define (step x) (+ x 100))\n",
    );
    assert!(matches!(outcome, PublishOutcome::Published { .. }));
    let gc = session.gc_revisions();
    assert!(gc.code_chunks_freed > 0);
    assert!(session.vm.code_store.version() > version_before);

    // Publish v3 so freed slots from v1 are overwritten in the mutable CodeStore.
    let outcome = session.load_module(
        Some("live.gneiss"),
        "(module live)\n(define (step x) (+ x 1000))\n",
    );
    assert!(matches!(outcome, PublishOutcome::Published { .. }));
    let snap3 = session.vm.worker_metadata();

    // The Arc<Code> inside snap1 stays intact and shares the original pointer.
    assert!(Arc::ptr_eq(
        &old_code_arc,
        &snap1.code.arc_code(old_init).unwrap()
    ));

    let t1 = thread::spawn(move || {
        let mut w = Vm::from_worker_metadata(snap1);
        w.call(Value::Global(step_gid), Value::Int(7)).unwrap()
    });
    let t3 = thread::spawn(move || {
        let mut w = Vm::from_worker_metadata(snap3);
        w.call(Value::Global(step_gid), Value::Int(7)).unwrap()
    });

    assert_eq!(t1.join().unwrap(), Value::Int(8));
    assert_eq!(t3.join().unwrap(), Value::Int(1007));
}

#[test]
fn code_store_snapshot_preserves_freed_and_reused_slots() {
    let mut store = CodeStore::default();
    assert_eq!(store.version(), 0);
    let make_chunk = |rev: u64| CodeChunk {
        code: Arc::new(Code::default()),
        meta: CodeMeta {
            revision: RevisionId(rev),
            def_id: None,
            span: Span::default(),
            captures: vec![],
        },
    };

    let first = store.alloc(make_chunk(1));
    let kept = store.alloc(make_chunk(2));
    let v_after_alloc = store.version();
    assert_eq!(v_after_alloc, 2);

    let snap = store.snapshot();
    // Taking a snapshot does not mutate the store or advance its version.
    assert_eq!(store.version(), v_after_alloc);
    assert!(Arc::ptr_eq(&store.get(kept).code, &snap.get(kept).code));

    // Free and immediately reuse slot `first` with a new revision.
    assert!(store.free(first).is_some());
    let reused = store.alloc(make_chunk(99));
    assert_eq!(reused, first);
    assert!(store.version() > v_after_alloc);

    // The earlier snapshot still observes revision 1 at slot `first`.
    assert_eq!(snap.get(first).meta.revision, RevisionId(1));
    assert_eq!(store.get(first).meta.revision, RevisionId(99));
    assert!(Arc::ptr_eq(&store.get(kept).code, &snap.get(kept).code));
}
