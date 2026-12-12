use super::pmap::{MapKey, PersistentMap};
use super::{
    clock::ClockId,
    flow::{FsId, NetId},
    scheduler::{Channel, Endpoint},
    workers::{RemoteHandle, RemoteHandleKind},
};
use crate::{core::ir::*, vm::prims::PrimId};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, LazyLock},
};
/// Heap handle with a slot index in the low bits and its epoch in the high bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GcId(pub u64);
impl GcId {
    pub fn slot(self) -> usize {
        (self.0 as u32) as usize
    }
    pub fn epoch(self) -> u32 {
        (self.0 >> 32) as u32
    }
    pub(crate) fn from_parts(slot: u32, epoch: u32) -> Self {
        Self((u64::from(epoch) << 32) | u64::from(slot))
    }
}
/// Stable handle into the generation's definition-name registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GlobalId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Unit,
    Char(char),
    Heap(GcId),
    Global(GlobalId),
}
const _: () = assert!(size_of::<Value>() <= 16);

#[derive(Clone, Debug)]
pub enum Object {
    Remote(RemoteHandle),
    Switch(u64),
    Fiber(u32, Option<Value>),
    Chan(Box<Channel>),
    Source(Box<Endpoint>),
    Sink(Box<Endpoint>),
    Clock(ClockId, bool),
    Fs(FsId),
    Net(NetId),
    String(String),
    Bytes {
        buf: Arc<[u8]>,
        start: usize,
        len: usize,
    },
    Vector(Vec<Value>),
    Adt(CtorId, Vec<Value>),
    Closure {
        code: usize,
        multi: Option<(u16, usize)>,
        env: Vec<Value>,
    },
    Ctor {
        ctor: CtorId,
        arity: usize,
        args: Vec<Value>,
    },
    Prim {
        op: PrimId,
        args: Vec<Value>,
    },
    IntMap(PersistentMap<i64, Value>),
    StrMap(PersistentMap<String, Value>),
}
/// Borrowed, well-formed half-open interval, as in GneissCore.BytesView.
#[derive(Clone, Copy)]
pub(super) struct BytesView<'a> {
    buf: &'a Arc<[u8]>,
    start: usize,
    pub(super) len: usize,
}
impl<'a> BytesView<'a> {
    pub(super) fn contents(self) -> &'a [u8] {
        &self.buf[self.start..self.start + self.len]
    }

    pub(super) fn slice(self, range: Range<usize>) -> Object {
        let start = self.start + range.start;
        let len = range.len();
        if len == 0 {
            Object::empty_bytes()
        } else if len <= 256 || (self.buf.len() > 4096 && len.saturating_mul(8) < self.buf.len()) {
            Object::bytes(&self.buf[start..start + len])
        } else {
            Object::Bytes {
                buf: Arc::clone(self.buf),
                start,
                len,
            }
        }
    }

    /// A tight view already is its own compacted result.
    pub(super) fn compact(self) -> Option<Object> {
        (self.start != 0 || self.len != self.buf.len()).then(|| Object::bytes(self.contents()))
    }
}

fn byte_buffer_payload(len: usize) -> usize {
    // Arc stores the strong and weak counters before the slice.
    (2 * size_of::<usize>() + len).next_multiple_of(align_of::<usize>())
}

impl Object {
    pub fn opaque_name(&self) -> &'static str {
        match self {
            Self::Remote(handle) => handle.kind.opaque_name(),
            Self::Switch(_) => "Switch",
            _ => RemoteHandleKind::local(self)
                .expect("opaque handle")
                .opaque_name(),
        }
    }
    pub(super) fn bytes(data: impl AsRef<[u8]> + Into<Arc<[u8]>>) -> Self {
        let len = data.as_ref().len();
        if len == 0 {
            return Self::empty_bytes();
        }
        Self::Bytes {
            buf: data.into(),
            start: 0,
            len,
        }
    }

    pub(super) fn empty_bytes() -> Self {
        static EMPTY: LazyLock<Arc<[u8]>> = LazyLock::new(Arc::default);
        Self::Bytes {
            buf: Arc::clone(&EMPTY),
            start: 0,
            len: 0,
        }
    }

    pub(super) fn bytes_view(&self) -> Option<BytesView<'_>> {
        match self {
            Self::Bytes { buf, start, len } => Some(BytesView {
                buf,
                start: *start,
                len: *len,
            }),
            _ => None,
        }
    }

    /// Standalone footprint including the slab slot, generation and owned
    /// buffers. Maps include their tree backing slots. Bytes include their backing slot.
    /// The heap charges those slots once across all snapshots. References to
    /// other Gneiss values are handles and do not include their targets.
    pub fn approx_bytes(&self) -> usize {
        let payload = match self {
            Self::Chan(c) => c.bytes(),
            Self::Source(e) | Self::Sink(e) => e.bytes(),
            Self::Remote(_)
            | Self::Switch(_)
            | Self::Fiber(..)
            | Self::Clock(..)
            | Self::Fs(_)
            | Self::Net(_) => 0,
            Self::String(s) => s.capacity(),
            Self::Bytes { buf, .. } => SLOT_BYTES + byte_buffer_payload(buf.len()),
            Self::Vector(v)
            | Self::Adt(_, v)
            | Self::Ctor { args: v, .. }
            | Self::Prim { args: v, .. }
            | Self::Closure { env: v, .. } => v.capacity() * size_of::<Value>(),
            Self::IntMap(m) => map_bytes(m),
            Self::StrMap(m) => map_bytes(m),
        };
        SLOT_BYTES + payload
    }

    fn trace(&self, todo: &mut Vec<GcId>, heap: &Heap) {
        let mark = |v: &Value| {
            if let Value::Heap(id) = v {
                todo.push(*id);
            }
        };
        match self {
            Self::Vector(v)
            | Self::Adt(_, v)
            | Self::Ctor { args: v, .. }
            | Self::Prim { args: v, .. }
            | Self::Closure { env: v, .. } => v.iter().for_each(mark),
            Self::IntMap(m) => todo.extend(m.root_id().map(|root| heap.map_nodes[&root])),
            Self::StrMap(m) => todo.extend(m.root_id().map(|root| heap.map_nodes[&root])),
            Self::Bytes { buf, .. } => todo.push(heap.byte_buffers[&(buf.as_ptr() as usize)]),
            Self::Fiber(_, result) => result.iter().for_each(mark),
            Self::Chan(channel) => channel.values().for_each(mark),
            Self::String(_)
            | Self::Remote(_)
            | Self::Switch(_)
            | Self::Clock(..)
            | Self::Source(_)
            | Self::Sink(_)
            | Self::Fs(_)
            | Self::Net(_) => {}
        }
    }
}
// Byte buffers and AVL nodes each occupy one private backing slot. All views
// or snapshots sharing an allocation trace that slot, so it is charged once.
#[derive(Clone, Debug)]
enum Slot {
    Object(Object),
    ByteBuffer {
        address: usize,
        len: usize,
    },
    MapNode {
        address: usize,
        children: [Option<GcId>; 2],
        value: Value,
        payload: usize,
    },
}

const SLOT_BYTES: usize = size_of::<Option<Slot>>() + size_of::<u64>() + size_of::<u32>();

// Used only for standalone object diagnostics. Allocation and collection use
// the interned node slots below, so neither retraverses a shared subtree.
fn map_bytes<K: MapKey>(map: &PersistentMap<K, Value>) -> usize {
    map.root_node().map_or(0, |node| {
        SLOT_BYTES + node.bytes + map_bytes(node.left) + map_bytes(node.right)
    })
}

impl Slot {
    fn bytes(&self) -> usize {
        match self {
            Self::Object(Object::IntMap(_) | Object::StrMap(_) | Object::Bytes { .. }) => {
                SLOT_BYTES
            }
            Self::Object(obj) => obj.approx_bytes(),
            Self::ByteBuffer { len, .. } => SLOT_BYTES + byte_buffer_payload(*len),
            Self::MapNode { payload, .. } => SLOT_BYTES + payload,
        }
    }
}

#[derive(Default, Debug)]
pub struct Heap {
    dropped_remotes: Vec<RemoteHandle>,
    slots: Vec<Option<Slot>>,
    // Addresses are used only for identity lookup. Each backing allocation
    // is owned transitively by at least one unreclaimed object.
    map_nodes: HashMap<usize, GcId>,
    byte_buffers: HashMap<usize, GcId>,
    free: Vec<u32>,
    generations: Vec<u64>,
    // Keep epoch history even for trimmed tail slots, which may be allocated again.
    slot_epochs: Vec<u32>,
    next_generation: u64,
    pub collections: usize,
    pub reclaimed: usize,
    /// Maximum allocated, unreclaimed objects, sampled on every allocation.
    pub peak_live: usize,
    /// Sum of charges for all occupied object and backing slots.
    pub live_bytes: usize,
    pub peak_live_bytes: usize,
}
// Cloning a String or Vec can discard spare capacity. Charge the cloned
// objects themselves when checkpointing a VM.
impl Clone for Heap {
    fn clone(&self) -> Self {
        let slots = self.slots.clone();
        let live_bytes = slots.iter().flatten().map(Slot::bytes).sum();
        Self {
            slots,
            dropped_remotes: self.dropped_remotes.clone(),
            map_nodes: self.map_nodes.clone(),
            byte_buffers: self.byte_buffers.clone(),
            free: self.free.clone(),
            generations: self.generations.clone(),
            slot_epochs: self.slot_epochs.clone(),
            next_generation: self.next_generation,
            collections: self.collections,
            reclaimed: self.reclaimed,
            peak_live: self.peak_live,
            live_bytes,
            peak_live_bytes: self.peak_live_bytes.max(live_bytes),
        }
    }
}

impl Heap {
    // AVL height bounds this recursion. An update only visits its new search
    // path and the roots of shared subtrees; it never scans the whole snapshot.
    fn intern_map<K: MapKey>(&mut self, map: &PersistentMap<K, Value>) -> Option<GcId> {
        let node = map.root_node()?;
        if let Some(&id) = self.map_nodes.get(&node.id) {
            return Some(id);
        }
        let children = [self.intern_map(node.left), self.intern_map(node.right)];
        let id = self.alloc_slot(Slot::MapNode {
            address: node.id,
            children,
            value: *node.value,
            payload: node.bytes,
        });
        self.map_nodes.insert(node.id, id);
        Some(id)
    }

    pub fn alloc(&mut self, obj: Object) -> Value {
        match &obj {
            Object::Bytes { buf, .. } => {
                let address = buf.as_ptr() as usize;
                if !self.byte_buffers.contains_key(&address) {
                    let id = self.alloc_slot(Slot::ByteBuffer {
                        address,
                        len: buf.len(),
                    });
                    self.byte_buffers.insert(address, id);
                }
            }
            Object::IntMap(m) => {
                self.intern_map(m);
            }
            Object::StrMap(m) => {
                self.intern_map(m);
            }
            _ => {}
        }
        let id = self.alloc_slot(Slot::Object(obj));
        self.peak_live = self.peak_live.max(self.live());
        Value::Heap(id)
    }

    fn alloc_slot(&mut self, slot: Slot) -> GcId {
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("heap generation space exhausted");
        let index = self.free.last().copied().unwrap_or_else(|| {
            u32::try_from(self.slots.len()).expect("heap handle space exhausted")
        });
        let epoch = if let Some(epoch) = self.slot_epochs.get_mut(index as usize) {
            *epoch = epoch.checked_add(1).expect("heap slot epoch exhausted");
            *epoch
        } else {
            self.slot_epochs.push(1);
            1
        };
        let bytes = slot.bytes();
        if self.free.pop().is_some() {
            self.slots[index as usize] = Some(slot);
            self.generations[index as usize] = self.next_generation;
        } else {
            self.slots.push(Some(slot));
            self.generations.push(self.next_generation);
        }
        self.live_bytes += bytes;
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
        GcId::from_parts(index, epoch)
    }
    pub fn get_opt(&self, id: GcId) -> Option<&Object> {
        let slot = self.slots.get(id.slot())?.as_ref()?;
        if id.epoch() == 0 || self.slot_epochs[id.slot()] != id.epoch() {
            return None;
        }
        match slot {
            Slot::Object(o) => Some(o),
            Slot::MapNode { .. } | Slot::ByteBuffer { .. } => None,
        }
    }
    pub fn alloc_generation(&self, id: GcId) -> Option<u64> {
        self.get_opt(id)?;
        Some(self.generations[id.slot()])
    }
    pub fn get_with_gen(&self, id: GcId, generation: u64) -> Option<&Object> {
        let object = self.get_opt(id)?;
        (self.generations[id.slot()] == generation).then_some(object)
    }
    pub fn live_ids(&self) -> Vec<GcId> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| matches!(slot, Some(Slot::Object(_))))
            .map(|(i, _)| GcId::from_parts(i as u32, self.slot_epochs[i]))
            .collect()
    }
    pub fn get(&self, id: GcId) -> &Object {
        debug_assert_eq!(self.slot_epochs[id.slot()], id.epoch());
        let Some(Slot::Object(object)) = &self.slots[id.slot()] else {
            panic!("expected a live GC object");
        };
        object
    }
    pub(super) fn update_handle<T>(
        &mut self,
        id: GcId,
        update: impl FnOnce(&mut Object) -> T,
    ) -> T {
        debug_assert_eq!(self.slot_epochs[id.slot()], id.epoch());
        let Some(Slot::Object(object)) = &mut self.slots[id.slot()] else {
            unreachable!()
        };
        let before = object.approx_bytes();
        let result = update(object);
        self.live_bytes = self.live_bytes - before + object.approx_bytes();
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
        result
    }
    /// Recursive closures tie the knot after allocation. Exposing a slice
    /// keeps the charged environment capacity fixed.
    pub(super) fn closure_captures_mut(&mut self, id: GcId) -> &mut [Value] {
        debug_assert_eq!(self.slot_epochs[id.slot()], id.epoch());
        let Some(Slot::Object(Object::Closure { env, .. })) = &mut self.slots[id.slot()] else {
            unreachable!("expected a live recursive closure")
        };
        env
    }
    pub fn live_bytes(&self) -> usize {
        self.live_bytes
    }
    pub fn slots_len(&self) -> usize {
        self.slots.len()
    }
    pub fn slots_capacity(&self) -> usize {
        self.slots.capacity()
    }
    pub fn live(&self) -> usize {
        self.slots.len() - self.free.len() - self.map_nodes.len() - self.byte_buffers.len()
    }
    /// One release notification per swept proxy, including across multiple collections.
    pub fn take_dropped_remotes(&mut self) -> Vec<RemoteHandle> {
        std::mem::take(&mut self.dropped_remotes)
    }
    pub fn collect(&mut self, roots: impl IntoIterator<Item = Value>) -> usize {
        let mut marks = vec![false; self.slots.len()];
        let mut todo: Vec<GcId> = roots
            .into_iter()
            .filter_map(|v| {
                if let Value::Heap(id) = v {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        while let Some(id) = todo.pop() {
            let n = id.slot();
            debug_assert_eq!(self.slot_epochs[n], id.epoch());
            if !marks[n] {
                marks[n] = true;
                match self.slots[n].as_ref().expect("live GC handle") {
                    Slot::Object(o) => o.trace(&mut todo, self),
                    Slot::ByteBuffer { .. } => {}
                    Slot::MapNode {
                        children, value, ..
                    } => {
                        todo.extend(children.iter().flatten().copied());
                        if let Value::Heap(id) = value {
                            todo.push(*id);
                        }
                    }
                }
            }
        }
        let mut freed = 0;
        self.live_bytes = 0;
        for (marked, slot) in marks.into_iter().zip(&mut self.slots) {
            if marked {
                self.live_bytes += slot.as_ref().expect("marked live slot").bytes();
            } else {
                match slot.take() {
                    Some(Slot::Object(object)) => {
                        if let Object::Remote(handle) = object {
                            self.dropped_remotes.push(handle);
                        }
                        freed += 1;
                    }
                    Some(Slot::ByteBuffer { address, .. }) => {
                        self.byte_buffers.remove(&address);
                    }
                    Some(Slot::MapNode { address, .. }) => {
                        self.map_nodes.remove(&address);
                    }
                    None => {}
                }
            }
        }
        self.trim_trailing();
        self.collections += 1;
        self.reclaimed += freed;
        freed
    }
    fn trim_trailing(&mut self) {
        while matches!(self.slots.last(), Some(None)) {
            self.slots.pop();
            self.generations.pop();
        }
        self.free.clear();
        // The next allocation takes the first remaining hole.
        self.free.extend(
            self.slots
                .iter()
                .enumerate()
                .rev()
                .filter_map(|(i, slot)| slot.is_none().then_some(i as u32)),
        );
        let len = self.slots.len();
        if self.byte_buffers.capacity() > self.byte_buffers.len().saturating_mul(4).max(1024) {
            self.byte_buffers.shrink_to_fit();
        }
        if self.map_nodes.capacity() > self.map_nodes.len().saturating_mul(4).max(1024) {
            self.map_nodes.shrink_to_fit();
        }
        if self.slots.capacity() > len.saturating_mul(4).max(1024) {
            self.slots.shrink_to(len);
            self.generations.shrink_to(len);
            self.free.shrink_to(self.free.len());
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bytes_slices_share_or_detach_at_the_retention_boundaries() {
        const MIB: usize = 1024 * 1024;
        let parent = Object::bytes((0..MIB).map(|i| (i % 251) as u8).collect::<Arc<[u8]>>());
        let full = parent.bytes_view().unwrap();
        assert!(full.compact().is_none());
        let half = full.slice(37..37 + MIB / 2);
        let half = half.bytes_view().unwrap();
        assert!(Arc::ptr_eq(full.buf, half.buf));
        assert_eq!(half.start, 37);

        for size in [16, MIB / 8 - 1, MIB / 8] {
            let sub = half.slice(18..18 + size);
            let sub = sub.bytes_view().unwrap();
            assert_eq!(sub.contents(), &full.contents()[55..55 + size]);
            if size == MIB / 8 {
                assert!(Arc::ptr_eq(full.buf, sub.buf));
            } else {
                assert_eq!((sub.start, sub.buf.len()), (0, size));
            }
        }

        let compact = half.compact().unwrap();
        let compact = compact.bytes_view().unwrap();
        assert!(!Arc::ptr_eq(half.buf, compact.buf));
        assert_eq!(compact.contents(), half.contents());
        assert_eq!((compact.start, compact.buf.len()), (0, MIB / 2));

        for (backing, len, shares) in [(4096, 256, false), (4096, 257, true), (4097, 257, false)] {
            let object = Object::bytes(vec![0; backing]);
            let view = object.bytes_view().unwrap();
            let slice = view.slice(1..1 + len);
            assert_eq!(
                Arc::ptr_eq(view.buf, slice.bytes_view().unwrap().buf),
                shares
            );
        }
        let first = full.slice(5..5);
        let last = half.slice(half.len..half.len);
        let empty = first.bytes_view().unwrap();
        assert_eq!((empty.start, empty.len, empty.buf.len()), (0, 0, 0));
        assert!(Arc::ptr_eq(empty.buf, last.bytes_view().unwrap().buf));
    }

    #[test]
    fn bytes_charge_shared_backing_once_until_the_last_view_is_swept() {
        let mut heap = Heap::default();
        let parent = Object::bytes(vec![42; 8192]);
        let view = parent.bytes_view().unwrap().slice(1000..4000);
        let parent_bytes = parent.approx_bytes();
        assert_eq!(parent_bytes, 2 * SLOT_BYTES + byte_buffer_payload(8192));
        let _parent = heap.alloc(parent);
        let child = heap.alloc(view);
        assert_eq!(heap.live(), 2);
        assert_eq!(heap.live_bytes(), parent_bytes + SLOT_BYTES);
        assert_eq!(heap.clone().live_bytes(), heap.live_bytes());
        assert_eq!(heap.collect([child]), 1);
        assert_eq!(heap.live_bytes(), parent_bytes);
        assert_eq!(heap.collect([]), 1);
        assert_eq!(heap.live_bytes(), 0);
        assert!(heap.byte_buffers.is_empty());
        assert_eq!(heap.slots_len(), 0);
    }
    #[test]
    fn map_snapshots_charge_shared_nodes_once_and_trace_their_values() {
        let mut heap = Heap::default();
        let val = heap.alloc(Object::String("shared value".into()));
        let Value::Heap(id) = val else { unreachable!() };
        let generation = heap.alloc_generation(id).unwrap();
        let string_bytes = heap.live_bytes();
        let tree = PersistentMap::new()
            .insert(2_i64, Value::Unit)
            .insert(1, Value::Unit)
            .insert(3, val);
        let node_bytes = SLOT_BYTES + tree.root_node().unwrap().bytes;
        let obj = Object::IntMap(tree.clone());
        assert_eq!(obj.approx_bytes(), SLOT_BYTES + 3 * node_bytes);
        let first = heap.alloc(obj);
        let second = heap.alloc(Object::IntMap(tree.insert(1, Value::Int(4))));
        // Two distinct three-node snapshots share the right leaf.
        assert_eq!(heap.map_nodes.len(), 5);
        assert_eq!(
            heap.live_bytes(),
            string_bytes + 2 * SLOT_BYTES + 5 * node_bytes
        );
        let same = heap.alloc(Object::IntMap(tree));
        assert_eq!(
            heap.live_bytes(),
            string_bytes + 3 * SLOT_BYTES + 5 * node_bytes
        );
        assert_eq!(heap.live_ids().len(), 4);
        assert_ne!(first, same);
        assert_eq!(heap.collect([second]), 2);
        assert_eq!(
            heap.live_bytes(),
            string_bytes + SLOT_BYTES + 3 * node_bytes
        );
        assert!(
            matches!(heap.get_with_gen(id, generation), Some(Object::String(s)) if s == "shared value")
        );
        assert_eq!(heap.collect([]), 2);
        assert_eq!(heap.live_bytes(), 0);
        assert!(heap.map_nodes.is_empty());
    }

    #[test]
    fn burst_trims_slab_and_keeps_live_handles_and_holes() {
        let mut heap = Heap::default();
        let mut text = String::with_capacity(8192);
        text.push_str("root");
        let slot_bytes = size_of::<Option<Slot>>() + size_of::<u64>() + size_of::<u32>();
        let text_bytes = text.capacity();
        let root = heap.alloc(Object::String(text));
        let hole = heap.alloc(Object::Vector(vec![]));
        let fields = vec![root];
        let expected = 2 * slot_bytes + text_bytes + fields.capacity() * size_of::<Value>();
        let parent = heap.alloc(Object::Vector(fields));
        let (Value::Heap(root_id), Value::Heap(parent_id)) = (root, parent) else {
            unreachable!()
        };
        let root_gen = heap.alloc_generation(root_id).unwrap();
        let parent_gen = heap.alloc_generation(parent_id).unwrap();
        let mut last = Value::Unit;
        for _ in 0..150_000 {
            last = heap.alloc(Object::Vector(vec![]));
        }
        let high_water = expected + 150_001 * slot_bytes;
        assert_eq!(heap.live_bytes(), high_water);
        // Keep the tail for one sweep so the interior holes also grow the
        // free list. Releasing it trims the slab, generations, and free list.
        assert_eq!(heap.collect([parent, last]), 150_000);
        assert_eq!(heap.slots_len(), 150_003);
        assert_eq!(heap.live_bytes(), expected + slot_bytes);
        assert_eq!(heap.collect([parent]), 1);
        assert_eq!(heap.slots_len(), 3);
        assert!(heap.slots_capacity() <= 4096);
        assert!(heap.generations.capacity() <= 4096);
        assert!(heap.free.capacity() <= 4096);
        assert_eq!(heap.live_bytes(), expected);
        assert_eq!(heap.peak_live_bytes, high_water);
        assert!(
            matches!(heap.get_with_gen(root_id, root_gen), Some(Object::String(s)) if s == "root")
        );
        assert!(
            matches!(heap.get_with_gen(parent_id, parent_gen), Some(Object::Vector(v)) if v == &[root])
        );
        let (Value::Heap(hole_id), Value::Heap(reused)) =
            (hole, heap.alloc(Object::Vector(vec![])))
        else {
            unreachable!()
        };
        assert_eq!(reused.slot(), hole_id.slot());
        assert_eq!(reused.epoch(), hole_id.epoch() + 1);
        assert!(heap.get_opt(hole_id).is_none());
        let cloned = heap.clone();
        assert_eq!(cloned.live_ids(), vec![root_id, reused, parent_id]);
        assert_eq!(
            cloned.live_bytes(),
            cloned.slots.iter().flatten().map(Slot::bytes).sum()
        );
    }

    #[test]
    fn reused_slots_reject_stale_generations() {
        let mut heap = Heap::default();
        let Value::Heap(id) = heap.alloc(Object::String("old".into())) else {
            unreachable!()
        };
        let generation = heap.alloc_generation(id).unwrap();
        assert!(heap.get_with_gen(id, generation).is_some());
        heap.collect([]);
        assert_eq!(heap.alloc_generation(id), None);
        assert!(heap.get_with_gen(id, generation).is_none());
        let Value::Heap(reused) = heap.alloc(Object::String("new".into())) else {
            unreachable!()
        };
        assert_eq!(reused.slot(), id.slot());
        assert_eq!(reused.epoch(), id.epoch() + 1);
        assert!(heap.get_opt(id).is_none());
        let new_generation = heap.alloc_generation(reused).unwrap();
        assert!(new_generation > generation);
        assert!(heap.get_with_gen(reused, generation).is_none());
        assert!(
            matches!(heap.get_with_gen(reused, new_generation), Some(Object::String(text)) if text == "new")
        );
    }
    #[test]
    fn cyclic_closures_are_reclaimed() {
        let mut h = Heap::default();
        for _ in 0..100 {
            let v = h.alloc(Object::Closure {
                code: 0,
                multi: None,
                env: vec![Value::Unit],
            });
            let Value::Heap(id) = v else { unreachable!() };
            h.closure_captures_mut(id)[0] = v;
            assert_eq!(h.collect([]), 1);
            assert_eq!(h.live(), 0);
        }
    }
}
