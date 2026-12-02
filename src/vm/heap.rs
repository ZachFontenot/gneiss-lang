use super::pmap::PersistentMap;
use crate::{core::ir::*, vm::prims::PrimId};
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
    fn trace(&self, todo: &mut Vec<GcId>) {
        let mut mark = |v: &Value| {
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
            Self::IntMap(m) => m.for_each_value(&mut mark),
            Self::StrMap(m) => m.for_each_value(&mut mark),
            Self::String(_) => {}
        }
    }
}
#[derive(Clone, Default, Debug)]
pub struct Heap {
    slots: Vec<Option<Object>>,
    free: Vec<u32>,
    generations: Vec<u64>,
    next_generation: u64,
    pub collections: usize,
    pub reclaimed: usize,
    /// Maximum allocated, unreclaimed objects, sampled on every allocation.
    pub peak_live: usize,
}
impl Heap {
    pub fn alloc(&mut self, obj: Object) -> Value {
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("heap generation space exhausted");
        let id = if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(obj);
            self.generations[id as usize] = self.next_generation;
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("heap handle space exhausted");
            self.slots.push(Some(obj));
            self.generations.push(self.next_generation);
            id
        };
        self.peak_live = self.peak_live.max(self.live());
        Value::Heap(GcId(id))
    }
    pub fn get_opt(&self, id: GcId) -> Option<&Object> {
        self.slots.get(id.0 as usize)?.as_ref()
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
            .filter_map(|(i, slot)| slot.as_ref().map(|_| GcId(i as u32)))
            .collect()
    }
    pub fn get(&self, id: GcId) -> &Object {
        self.slots[id.0 as usize].as_ref().expect("live GC handle")
    }
    pub fn get_mut(&mut self, id: GcId) -> &mut Object {
        self.slots[id.0 as usize].as_mut().expect("live GC handle")
    }
    pub fn live(&self) -> usize {
        self.slots.len() - self.free.len()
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
                self.get(id).trace(&mut todo);
            }
        }
        let mut freed = 0;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.is_some() && !marks[i] {
                *slot = None;
                self.free.push(i as u32);
                freed += 1
            }
        }
        self.collections += 1;
        self.reclaimed += freed;
        freed
    }
}
#[cfg(test)]
mod tests {
    use super::*;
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
                env: vec![],
            });
            let Value::Heap(id) = v else { unreachable!() };
            if let Object::Closure { env, .. } = h.get_mut(id) {
                env.push(v);
            }
            assert_eq!(h.collect([]), 1);
            assert_eq!(h.live(), 0);
        }
    }
}
