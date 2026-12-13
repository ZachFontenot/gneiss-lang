#![forbid(unsafe_code)]

use gneiss::{
    core::ir::{CtorId, DefId, TypeId},
    live::{LiveSession, PublishOutcome},
    resolve::resolve_source,
    types::infer::infer,
    vm::{
        compile::compile,
        heap::{GcId, Heap, Object, Value},
        pmap::PersistentMap,
        prims::PrimId,
        vm::Vm,
        workers::*,
    },
};
use std::{collections::BTreeMap, thread};

fn id(value: Value) -> GcId {
    match value {
        Value::Heap(id) => id,
        _ => panic!("expected heap value: {value:?}"),
    }
}

#[test]
fn nested_switch_rolls_back_multiple_acquired_and_existing_leases() {
    let mut heap = Heap::default();
    let switch = heap.alloc(Object::Switch(7));
    let channels: Vec<_> = (0..3)
        .map(|_| heap.alloc(Object::Chan(Box::default())))
        .collect();
    let ctor = CtorId {
        ty: TypeId(9),
        tag: 0,
    };
    let hidden = heap.alloc(Object::Prim {
        op: PrimId::Add,
        args: vec![switch],
    });
    let hidden = heap.alloc(Object::Ctor {
        ctor,
        arity: 2,
        args: vec![hidden],
    });
    let hidden = heap.alloc(Object::StrMap(
        PersistentMap::new().insert("hidden".into(), hidden),
    ));
    let hidden = heap.alloc(Object::IntMap(PersistentMap::new().insert(4, hidden)));
    let hidden = heap.alloc(Object::Closure {
        code: 0,
        multi: None,
        env: vec![hidden],
    });
    let mut leases = LeaseTable::default();
    let existing = leases
        .acquire(id(channels[0]), RemoteHandleKind::Chan)
        .unwrap();
    // Export visits roots in reverse: all three channels are acquired before the switch.
    let mut roots = vec![hidden];
    roots.extend(&channels);
    assert_eq!(
        export_values(&heap, WorkerId(0), &mut leases, &roots).unwrap_err(),
        TransferError::LocalSwitchCaptured
    );
    assert_eq!(leases.len(), 1);
    assert_eq!(leases.refcount(existing), 1);
    assert_eq!(leases.roots().collect::<Vec<_>>(), vec![channels[0]]);
    assert!(leases.release(existing));
    assert!(leases.is_empty());
}

#[test]
fn four_worker_forwarding_gc_and_homecoming_account_for_each_reference() {
    let mut home = Heap::default();
    let channel = home.alloc(Object::Chan(Box::default()));
    let mut leases = LeaseTable::default();
    let first = export_values(&home, WorkerId(0), &mut leases, &[channel, channel]).unwrap();
    let handle = first.acquired_leases()[0];
    assert_eq!(first.acquired_leases().len(), 1);
    let second = export_value(&home, WorkerId(0), &mut leases, channel).unwrap();
    assert_eq!(leases.refcount(handle.lease), 2);
    let mut peers = [Heap::default(), Heap::default(), Heap::default()];
    let proxies = import_values(&mut peers[0], WorkerId(1), &LeaseTable::default(), first).unwrap();
    assert_eq!(proxies[0], proxies[1]);
    let other = import_value(&mut peers[0], WorkerId(1), &LeaseTable::default(), second).unwrap();
    for hop in 0..2 {
        let graph = export_value(
            &peers[hop],
            WorkerId(hop as u32 + 1),
            &mut LeaseTable::default(),
            proxies_for_hop(&peers[hop], handle),
        )
        .unwrap();
        assert_eq!(graph.forwarded_leases(), &[handle]);
        // Model the router's retain before delivery.
        assert_eq!(
            leases.acquire(id(channel), handle.kind).unwrap(),
            handle.lease
        );
        let _ = import_value(
            &mut peers[hop + 1],
            WorkerId(hop as u32 + 2),
            &LeaseTable::default(),
            graph,
        )
        .unwrap();
        peers[hop].collect(if hop == 0 { vec![other] } else { vec![] });
        for dropped in peers[hop].take_dropped_remotes() {
            assert_eq!(dropped, handle);
            assert!(leases.release(dropped.lease));
        }
    }
    let proxy = proxies_for_hop(&peers[2], handle);
    let graph = export_value(&peers[2], WorkerId(3), &mut LeaseTable::default(), proxy).unwrap();
    assert_eq!(
        leases.acquire(id(channel), handle.kind).unwrap(),
        handle.lease
    );
    assert_eq!(
        import_value(&mut home, WorkerId(0), &leases, graph).unwrap(),
        channel
    );
    assert!(leases.release(handle.lease)); // homecoming acknowledgement
    peers[2].collect([]);
    for dropped in peers[2].take_dropped_remotes() {
        assert!(leases.release(dropped.lease));
    }
    assert_eq!(leases.refcount(handle.lease), 1);
    peers[0].collect([]);
    assert_eq!(peers[0].take_dropped_remotes(), vec![handle]);
    assert!(leases.release(handle.lease));
    assert!(leases.is_empty());
    assert_eq!(home.collect(leases.roots()), 1);
}

fn proxies_for_hop(heap: &Heap, handle: RemoteHandle) -> Value {
    let matches: Vec<_> = heap
        .live_ids()
        .into_iter()
        .filter(|&id| matches!(heap.get(id), Object::Remote(h) if *h == handle))
        .collect();
    Value::Heap(matches[0])
}

#[test]
fn stale_homecoming_rejects_before_any_destination_allocation() {
    let mut home = Heap::default();
    let channel = home.alloc(Object::Chan(Box::default()));
    let mut leases = LeaseTable::default();
    let graph = export_value(&home, WorkerId(0), &mut leases, channel).unwrap();
    let handle = graph.acquired_leases()[0];
    let mut peer = Heap::default();
    let proxy = import_value(&mut peer, WorkerId(1), &LeaseTable::default(), graph).unwrap();
    let text = peer.alloc(Object::String("must not be allocated at home".into()));
    let graph = export_values(
        &peer,
        WorkerId(1),
        &mut LeaseTable::default(),
        &[text, proxy],
    )
    .unwrap();
    assert!(leases.release(handle.lease));
    let before = (home.live(), home.slots_len(), home.live_bytes());
    assert_eq!(
        import_values(&mut home, WorkerId(0), &leases, graph),
        Err(TransferError::UnknownLease)
    );
    assert_eq!((home.live(), home.slots_len(), home.live_bytes()), before);
}

#[test]
fn recursive_closures_inside_both_map_kinds_survive_thread_transfer_and_gc() {
    let source = r#"(module battle)
      (decl make : Unit -> Int -> Bool)
      (define (make _)
        (let []
          (define (even? n) (if (int= n 0) true (odd? (- n 1))))
          (define (odd? n) (if (int= n 0) false (even? (- n 1))))
          even?))"#;
    let core = infer(&resolve_source(source).unwrap()).unwrap();
    let mut home = Vm::new(compile(&core).unwrap());
    home.initialize().unwrap();
    let make = home.global(&DefId("battle.make".into())).unwrap();
    let closure = home.call(make, Value::Unit).unwrap();
    let ints = home
        .heap
        .alloc(Object::IntMap(PersistentMap::new().insert(42, closure)));
    let strings = home.heap.alloc(Object::StrMap(
        PersistentMap::new().insert("cycle".into(), closure),
    ));
    let graph = export_values(
        &home.heap,
        WorkerId(0),
        &mut LeaseTable::default(),
        &[ints, strings],
    )
    .unwrap();
    let metadata = home.worker_metadata();
    thread::spawn(move || {
        let mut vm = Vm::from_worker_metadata(metadata);
        let roots =
            import_values(&mut vm.heap, WorkerId(1), &LeaseTable::default(), graph).unwrap();
        vm.heap.collect(roots.iter().copied());
        let Object::IntMap(ints) = vm.heap.get(id(roots[0])) else {
            panic!("int map")
        };
        let closure = *ints.get(&42).unwrap();
        let Object::StrMap(strings) = vm.heap.get(id(roots[1])) else {
            panic!("string map")
        };
        assert_eq!(strings.get("cycle"), Some(&closure));
        assert_eq!(vm.call(closure, Value::Int(52)).unwrap(), Value::Bool(true));
        assert_eq!(
            vm.call(closure, Value::Int(53)).unwrap(),
            Value::Bool(false)
        );
    })
    .join()
    .unwrap();
}

#[test]
fn concurrent_metadata_snapshots_survive_repeated_edits_and_revision_gc() {
    let mut sources = BTreeMap::new();
    sources.insert(
        "battle.gneiss".into(),
        "(module battle)\n(decl step : Int -> Int)\n(define (step x) (+ x 1))\n".into(),
    );
    let mut session = LiveSession::from_sources(sources).unwrap();
    let def = DefId("battle.step".into());
    let mut threads = Vec::new();
    for increment in 1..=8 {
        if increment > 1 {
            let source = format!(
                "(module battle)\n(decl step : Int -> Int)\n(define (step x) (+ x {increment}))\n"
            );
            assert!(matches!(
                session.load_module(Some("battle.gneiss"), &source),
                PublishOutcome::Published { .. }
            ));
            session.gc_revisions();
        }
        let snapshot = session.vm.worker_metadata();
        let global = snapshot.generation.definitions[&def];
        threads.push(thread::spawn(move || {
            let mut vm = Vm::from_worker_metadata(snapshot);
            for _ in 0..50 {
                assert_eq!(
                    vm.call(Value::Global(global), Value::Int(100)).unwrap(),
                    Value::Int(100 + increment)
                );
            }
        }));
    }
    for worker in threads {
        worker.join().unwrap();
    }
}
