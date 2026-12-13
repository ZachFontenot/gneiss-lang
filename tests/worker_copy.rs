use gneiss::{
    core::ir::{CtorId, DefId, TypeId},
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
use std::{sync::Arc, thread};

const HOME: WorkerId = WorkerId(0);
const PEER: WorkerId = WorkerId(1);

fn id(value: Value) -> GcId {
    let Value::Heap(id) = value else {
        panic!("expected heap value: {value:?}")
    };
    id
}

fn evaluate(source: &str) -> (Vm, Value) {
    let core = infer(&resolve_source(source).unwrap()).unwrap();
    let mut vm = Vm::new(compile(&core).unwrap());
    vm.initialize().unwrap();
    let make = vm.global(&DefId("copy.make".into())).unwrap();
    let value = vm.call(make, Value::Unit).unwrap();
    (vm, value)
}

#[test]
fn portable_message_types() {
    fn portable<T: Send + Sync + 'static>() {}
    portable::<WorkerId>();
    portable::<LeaseId>();
    portable::<RemoteHandleKind>();
    portable::<RemoteHandle>();
    portable::<TransferError>();
    portable::<TransferredValue>();
    portable::<TransferGraph>();
}

fn fields(heap: &Heap, value: Value) -> &[Value] {
    let Object::Adt(_, fields) = heap.get(id(value)) else {
        panic!("expected ADT")
    };
    fields
}

fn payload(heap: &Heap, root: Value) -> (&Arc<[u8]>, Value) {
    let pair = fields(heap, root);
    assert_eq!(pair[0], pair[1]);
    let leaf = fields(heap, pair[0]);
    let Object::Bytes { buf, start, len } = heap.get(id(leaf[0])) else {
        panic!("expected bytes")
    };
    assert_eq!((*start, *len, buf.len()), (17, 300, 512));
    (buf, leaf[1])
}

#[test]
fn cc_p12_shared_adt_bytes_and_three_worker_channel_identity() {
    let (mut home, root) = evaluate(&format!(
        r#"(module copy)
        (define-type Leaf (Payload Bytes (Chan Int)))
        (define-type Pair (Both Leaf Leaf))
        (decl make : Unit -> Pair)
        (define (make _)
          (let [data (bytes-from-str "{}")
                leaf (Payload (bytes-slice 17 317 data) (chan-make 1))]
            (Both leaf leaf)))"#,
        "x".repeat(512)
    ));
    let (buf, channel) = payload(&home.heap, root);
    let backing = buf.clone();
    let meta = home.worker_metadata();
    let mut leases = LeaseTable::default();
    let graph = export_value(&home.heap, HOME, &mut leases, root).unwrap();
    let &[handle] = graph.acquired_leases() else {
        panic!("one channel")
    };
    assert_eq!(handle.owner, HOME);
    assert_eq!(handle.kind, RemoteHandleKind::Chan);
    assert_eq!(leases.resolve_local(handle.lease), Some(id(channel)));
    let (back, onward) = thread::spawn(move || {
        let mut peer = Vm::from_worker_metadata(meta);
        let mut local = LeaseTable::default();
        let root = import_value(&mut peer.heap, PEER, &local, graph).unwrap();
        peer.heap.collect([root]);
        let (buf, proxy) = payload(&peer.heap, root);
        assert!(Arc::ptr_eq(buf, &backing));
        let object = peer.heap.get(id(proxy));
        assert_eq!(object.opaque_name(), "Chan");
        assert!(matches!(object, Object::Remote(h) if *h == handle));
        let mut forward = || {
            let msg = export_value(&peer.heap, PEER, &mut local, proxy).unwrap();
            assert_eq!(msg.forwarded_leases(), &[handle]);
            assert!(msg.acquired_leases().is_empty());
            msg
        };
        let messages = (forward(), forward());
        assert!(local.is_empty());
        messages
    })
    .join()
    .unwrap();
    assert_eq!(
        import_value(&mut home.heap, HOME, &leases, back).unwrap(),
        channel
    );
    assert_eq!(
        leases.acquire(id(channel), handle.kind).unwrap(),
        handle.lease
    );
    thread::spawn(move || {
        let mut heap = Heap::default();
        let proxy = import_value(&mut heap, WorkerId(2), &LeaseTable::default(), onward).unwrap();
        assert!(matches!(heap.get(id(proxy)), Object::Remote(h) if *h == handle));
    })
    .join()
    .unwrap();
}

#[test]
fn mutually_recursive_closures_execute_after_destination_gc() {
    let (home, root) = evaluate(
        r#"(module copy)
        (decl make : Unit -> Int -> Bool)
        (define (make _)
          (let []
            (define (even? k) (if (int= k 0) true (odd? (- k 1))))
            (define (odd? k) (if (int= k 0) false (even? (- k 1))))
            even?))"#,
    );
    let meta = home.worker_metadata();
    let graph = export_value(&home.heap, HOME, &mut LeaseTable::default(), root).unwrap();
    thread::spawn(move || {
        let mut vm = Vm::from_worker_metadata(meta);
        let even = import_value(&mut vm.heap, PEER, &LeaseTable::default(), graph).unwrap();
        vm.heap.collect([even]);
        assert_eq!(vm.heap.live(), 2);
        assert_eq!(vm.call(even, Value::Int(52)).unwrap(), Value::Bool(true));
        assert_eq!(vm.call(even, Value::Int(53)).unwrap(), Value::Bool(false));
    })
    .join()
    .unwrap();
}

#[test]
fn deep_shared_graph_uses_one_slot_per_vector_and_one_shared_buffer() {
    let mut source = Heap::default();
    let buf: Arc<[u8]> = vec![42; 1024].into();
    let mut root = source.alloc(Object::Bytes {
        buf: buf.clone(),
        start: 0,
        len: 1024,
    });
    let view = source.alloc(Object::Bytes {
        buf,
        start: 1,
        len: 512,
    });
    for _ in 0..10_000 {
        root = source.alloc(Object::Vector(vec![root, root, view]));
    }
    let mut leases = LeaseTable::default();
    let graph = export_value(&source, HOME, &mut leases, root).unwrap();
    let mut dest = Heap::default();
    let root = import_value(&mut dest, PEER, &leases, graph).unwrap();
    dest.collect([root]);
    assert_eq!(dest.live(), 10_002);
    assert_eq!(dest.slots_len(), dest.live() + 1);
    assert_eq!(dest.live_bytes(), source.live_bytes());
}

#[test]
fn avl_snapshots_share_backing_and_relocate_values_across_roots() {
    let mut heap = Heap::default();
    let text = heap.alloc(Object::String("shared".into()));
    let ints = PersistentMap::new()
        .insert(2, text)
        .insert(1, text)
        .insert(3, text);
    let strings = PersistentMap::new()
        .insert("b".to_owned(), text)
        .insert("a".into(), text)
        .insert("c".into(), text);
    let roots = [
        heap.alloc(Object::IntMap(ints.clone())),
        heap.alloc(Object::IntMap(ints.insert(1, Value::Unit))),
        heap.alloc(Object::StrMap(strings.clone())),
        heap.alloc(Object::StrMap(strings.insert("a".into(), Value::Unit))),
        text,
    ];
    // Each pair of snapshots has two copied nodes and a shared right leaf.
    assert_eq!(heap.slots_len(), 5 + 2 * 5);
    let bytes = heap.live_bytes();
    let mut leases = LeaseTable::default();
    let graph = export_values(&heap, HOME, &mut leases, &roots).unwrap();
    let mut dest = Heap::default();
    dest.alloc(Object::String("shift ids".into()));
    let roots = import_values(&mut dest, PEER, &leases, graph).unwrap();
    assert_ne!(text, roots[4]);
    assert_eq!(dest.collect(roots[..4].iter().copied()), 1);
    assert_eq!(dest.live_bytes(), bytes);
    assert!(matches!(dest.get(id(roots[4])), Object::String(s) if s == "shared"));
    for (i, first) in [roots[4], Value::Unit].into_iter().enumerate() {
        let Object::IntMap(m) = dest.get(id(roots[i])) else {
            panic!()
        };
        assert_eq!(m.get(&1), Some(&first));
        assert_eq!(m.get(&3), Some(&roots[4]));
        let Object::StrMap(m) = dest.get(id(roots[i + 2])) else {
            panic!()
        };
        assert_eq!(m.get("a"), Some(&first));
        assert_eq!(m.get("c"), Some(&roots[4]));
    }
    dest.collect([]);
    assert_eq!(dest.live_bytes(), 0);
}

#[test]
fn switch_anywhere_rolls_back_fresh_and_existing_leases() {
    let mut heap = Heap::default();
    let switch = heap.alloc(Object::Switch(0));
    let chan = heap.alloc(Object::Chan(Box::default()));
    let ctor = CtorId {
        ty: TypeId(99),
        tag: 0,
    };
    let cases = [
        switch,
        heap.alloc(Object::Adt(ctor, vec![switch])),
        heap.alloc(Object::Vector(vec![switch])),
        heap.alloc(Object::IntMap(PersistentMap::new().insert(1, switch))),
        heap.alloc(Object::StrMap(
            PersistentMap::new().insert("s".into(), switch),
        )),
        heap.alloc(Object::Ctor {
            ctor,
            arity: 2,
            args: vec![switch],
        }),
        heap.alloc(Object::Prim {
            op: PrimId::Add,
            args: vec![switch],
        }),
        heap.alloc(Object::Closure {
            code: 0,
            multi: None,
            env: vec![switch, chan],
        }),
    ];
    let mut leases = LeaseTable::default();
    for case in cases {
        assert_eq!(
            export_value(&heap, HOME, &mut leases, case).unwrap_err(),
            TransferError::LocalSwitchCaptured
        );
        assert!(leases.is_empty());
    }
    let key = leases.acquire(id(chan), RemoteHandleKind::Chan).unwrap();
    assert_eq!(
        export_values(&heap, HOME, &mut leases, &[switch, chan]).unwrap_err(),
        TransferError::LocalSwitchCaptured
    );
    assert_eq!(leases.refcount(key), 1);
}

#[test]
fn proxy_sweep_releases_owner_root_and_stale_returns_fail() {
    let mut owner = Heap::default();
    let chan = owner.alloc(Object::Chan(Box::default()));
    let mut leases = LeaseTable::default();
    let graph = export_values(&owner, HOME, &mut leases, &[chan, chan]).unwrap();
    let &[handle] = graph.acquired_leases() else {
        panic!()
    };
    assert_eq!(leases.len(), 1);
    assert_eq!(leases.refcount(handle.lease), 1);
    assert_eq!(owner.collect(leases.roots()), 0);
    let mut peer = Heap::default();
    let mut local = LeaseTable::default();
    let proxies = import_values(&mut peer, PEER, &local, graph).unwrap();
    assert_eq!(proxies[0], proxies[1]);
    let stale = export_value(&peer, PEER, &mut local, proxies[0]).unwrap();
    peer.collect(proxies);
    assert!(peer.take_dropped_remotes().is_empty());
    assert_eq!(peer.collect([]), 1);
    peer.collect([]);
    assert_eq!(peer.take_dropped_remotes(), vec![handle]);
    assert!(peer.take_dropped_remotes().is_empty());
    let extra = leases.acquire(id(chan), handle.kind).unwrap();
    assert_eq!(extra, handle.lease);
    assert_eq!(leases.refcount(extra), 2);
    assert!(leases.release(extra));
    assert_eq!(owner.collect(leases.roots()), 0);
    assert!(leases.release(handle.lease));
    assert!(!leases.release(handle.lease));
    assert_eq!(owner.collect(leases.roots()), 1);
    assert!(owner.get_opt(id(chan)).is_none());
    let fresh = owner.alloc(Object::Chan(Box::default()));
    assert_eq!(id(fresh).slot(), id(chan).slot());
    assert_ne!(fresh, chan);
    assert!(owner.get_opt(id(chan)).is_none());
    assert!(leases.acquire(id(fresh), handle.kind).unwrap() > handle.lease);
    assert_eq!(
        import_value(&mut owner, HOME, &leases, stale),
        Err(TransferError::UnknownLease)
    );
}
