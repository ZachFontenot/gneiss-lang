use super::pmap::{MapKey, PersistentMap};
use crate::{core::ir::*, vm::prims::PrimId};
use std::collections::HashMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GcId(pub u32);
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
#[derive(Clone, Debug)]
pub enum Object {
    String(String),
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
impl Object {
    /// Standalone footprint including the slab slot, generation and owned
    /// buffers. For a map this includes the backing slots of the entire tree.
    /// The heap charges those slots once across all snapshots. References to
    /// other Gneiss values are handles and do not include their targets.
    pub fn approx_bytes(&self) -> usize {
        let payload = match self {
            Self::String(s) => s.capacity(),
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

    fn trace(&self, todo: &mut Vec<GcId>, map_nodes: &HashMap<usize, GcId>) {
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
            Self::IntMap(m) => todo.extend(m.root_id().map(|root| map_nodes[&root])),
            Self::StrMap(m) => todo.extend(m.root_id().map(|root| map_nodes[&root])),
            Self::String(_) => {}
        }
    }
}
// Each physical AVL allocation is one backing slot, regardless of how many
// map snapshots reach it. This gives the slab an additive byte measure and
// lets marking skip shared subtrees it has already visited.
#[derive(Clone, Debug)]
enum Slot {
    Object(Object),
    MapNode {
        address: usize,
        children: [Option<GcId>; 2],
        value: Value,
        payload: usize,
    },
}

const SLOT_BYTES: usize = size_of::<Option<Slot>>() + size_of::<u64>();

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
            Self::Object(Object::IntMap(_) | Object::StrMap(_)) => SLOT_BYTES,
            Self::Object(obj) => obj.approx_bytes(),
            Self::MapNode { payload, .. } => SLOT_BYTES + payload,
        }
    }
}

#[derive(Default, Debug)]
pub struct Heap {
    slots: Vec<Option<Slot>>,
    // Used for identity lookup only. No address is dereferenced. Every entry
    // is owned transitively by at least one unreclaimed map object.
    map_nodes: HashMap<usize, GcId>,
    free: Vec<u32>,
    generations: Vec<u64>,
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
            map_nodes: self.map_nodes.clone(),
            free: self.free.clone(),
            generations: self.generations.clone(),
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
        let bytes = slot.bytes();
        let id = if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(slot);
            self.generations[id as usize] = self.next_generation;
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("heap handle space exhausted");
            self.slots.push(Some(slot));
            self.generations.push(self.next_generation);
            id
        };
        self.live_bytes += bytes;
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
        GcId(id)
    }
    pub fn get_opt(&self, id: GcId) -> Option<&Object> {
        match self.slots.get(id.0 as usize)?.as_ref()? {
            Slot::Object(o) => Some(o),
            Slot::MapNode { .. } => None,
        }
    }
    pub fn alloc_generation(&self, id: GcId) -> Option<u64> {
        self.get_opt(id)?;
        Some(self.generations[id.0 as usize])
    }
    pub fn get_with_gen(&self, id: GcId, generation: u64) -> Option<&Object> {
        (self.alloc_generation(id)? == generation).then(|| self.get(id))
    }
    pub fn live_ids(&self) -> Vec<GcId> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| matches!(slot, Some(Slot::Object(_))).then_some(GcId(i as u32)))
            .collect()
    }
    pub fn get(&self, id: GcId) -> &Object {
        self.get_opt(id).expect("live GC handle")
    }
    /// Recursive closures tie the knot after allocation. Exposing a slice
    /// keeps the charged environment capacity fixed.
    pub(super) fn closure_captures_mut(&mut self, id: GcId) -> &mut [Value] {
        let Some(Slot::Object(Object::Closure { env, .. })) = &mut self.slots[id.0 as usize] else {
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
        self.slots.len() - self.free.len() - self.map_nodes.len()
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
            let n = id.0 as usize;
            if !marks[n] {
                marks[n] = true;
                match self.slots[n].as_ref().expect("live GC handle") {
                    Slot::Object(o) => o.trace(&mut todo, &self.map_nodes),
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
                    Some(Slot::Object(_)) => freed += 1,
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
        let slot_bytes = size_of::<Option<Slot>>() + size_of::<u64>();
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
        // free list. Releasing it must trim all three backing arrays.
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
        assert_eq!(heap.alloc(Object::Vector(vec![])), hole);
        let cloned = heap.clone();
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
        assert_eq!(reused, id);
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
