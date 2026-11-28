use crate::{core::ir::*, vm::prims::PrimOp};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GcId(pub u32);
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Unit,
    Char(char),
    Heap(GcId),
    Global(DefId),
}
#[derive(Clone, Debug)]
pub enum Object {
    String(String),
    Vector(Vec<Value>),
    Adt(CtorId, Vec<Value>),
    Closure {
        code: usize,
        param: LocalId,
        env: BTreeMap<LocalId, Value>,
    },
    Ctor {
        ctor: CtorId,
        arity: usize,
        args: Vec<Value>,
    },
    Prim {
        op: PrimOp,
        args: Vec<Value>,
    },
    IntMap(BTreeMap<i64, Value>),
    StrMap(BTreeMap<String, Value>),
}
impl Object {
    fn children(&self) -> Vec<Value> {
        match self {
            Self::Vector(v)
            | Self::Adt(_, v)
            | Self::Ctor { args: v, .. }
            | Self::Prim { args: v, .. } => v.clone(),
            Self::Closure { env, .. } => env.values().cloned().collect(),
            Self::IntMap(m) => m.values().cloned().collect(),
            Self::StrMap(m) => m.values().cloned().collect(),
            Self::String(_) => vec![],
        }
    }
}
#[derive(Default, Debug)]
pub struct Heap {
    slots: Vec<Option<Object>>,
    free: Vec<u32>,
    pub collections: usize,
    pub reclaimed: usize,
    /// Maximum allocated, unreclaimed objects, sampled on every allocation.
    pub peak_live: usize,
}
impl Heap {
    pub fn alloc(&mut self, obj: Object) -> Value {
        let id = if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(obj);
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("heap handle space exhausted");
            self.slots.push(Some(obj));
            id
        };
        self.peak_live = self.peak_live.max(self.live());
        Value::Heap(GcId(id))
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
        let mut todo: Vec<Value> = roots.into_iter().collect();
        while let Some(v) = todo.pop() {
            if let Value::Heap(id) = v {
                let n = id.0 as usize;
                if !marks[n] {
                    marks[n] = true;
                    todo.extend(self.get(id).children())
                }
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
    fn cyclic_closures_are_reclaimed() {
        let mut h = Heap::default();
        for _ in 0..100 {
            let v = h.alloc(Object::Closure {
                code: 0,
                param: LocalId(0),
                env: BTreeMap::new(),
            });
            let Value::Heap(id) = v.clone() else {
                unreachable!()
            };
            if let Object::Closure { env, .. } = h.get_mut(id) {
                env.insert(LocalId(1), v);
            }
            assert_eq!(h.collect([]), 1);
            assert_eq!(h.live(), 0);
        }
    }
}
