//! A message owns one lease reference per exported local handle. The router
//! must retain forwarded references at their original owners before delivery,
//! and release acquired references on failed delivery. Successful delivery
//! transfers responsibility to the proxy (or acknowledges a return home).
use crate::{
    core::ir::CtorId,
    vm::{
        heap::{GcId, GlobalId, Heap, Object, Value},
        pmap::{MapKey, PersistentMap},
        prims::PrimId,
    },
};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoteHandleKind {
    Fiber,
    Chan,
    Source,
    Sink,
    Clock,
    Fs,
    Net,
}

impl RemoteHandleKind {
    pub fn opaque_name(self) -> &'static str {
        match self {
            Self::Fiber => "Fiber",
            Self::Chan => "Chan",
            Self::Source => "Source",
            Self::Sink => "Sink",
            Self::Clock => "Clock",
            Self::Fs => "Fs",
            Self::Net => "Net",
        }
    }

    pub(in crate::vm) fn local(object: &Object) -> Option<Self> {
        Some(match object {
            Object::Fiber(..) => Self::Fiber,
            Object::Chan(_) => Self::Chan,
            Object::Source(_) => Self::Source,
            Object::Sink(_) => Self::Sink,
            Object::Clock(..) => Self::Clock,
            Object::Fs(_) => Self::Fs,
            Object::Net(_) => Self::Net,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteHandle {
    pub owner: WorkerId,
    pub lease: LeaseId,
    pub kind: RemoteHandleKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferError {
    LocalSwitchCaptured,
    UnknownLease,
    LeaseOverflow,
    InvalidRootCount,
    DeadObject,
}

#[derive(Debug)]
struct Lease {
    id: GcId,
    kind: RemoteHandleKind,
    refs: usize,
}

/// Worker-local. Include `roots()` in every owner collection.
#[derive(Default, Debug)]
pub struct LeaseTable {
    next_lease: u64,
    by_id: BTreeMap<GcId, LeaseId>,
    active: BTreeMap<LeaseId, Lease>,
}

impl LeaseTable {
    pub fn acquire(&mut self, id: GcId, kind: RemoteHandleKind) -> Result<LeaseId, TransferError> {
        if let Some(&key) = self.by_id.get(&id) {
            let lease = self.active.get_mut(&key).unwrap();
            if lease.kind != kind {
                return Err(TransferError::UnknownLease);
            }
            lease.refs = lease
                .refs
                .checked_add(1)
                .ok_or(TransferError::LeaseOverflow)?;
            return Ok(key);
        }
        self.next_lease = self
            .next_lease
            .checked_add(1)
            .ok_or(TransferError::LeaseOverflow)?;
        let key = LeaseId(self.next_lease);
        self.by_id.insert(id, key);
        self.active.insert(key, Lease { id, kind, refs: 1 });
        Ok(key)
    }

    /// False only for an unknown or already released lease.
    pub fn release(&mut self, key: LeaseId) -> bool {
        let Some(lease) = self.active.get_mut(&key) else {
            return false;
        };
        lease.refs -= 1;
        if lease.refs == 0 {
            self.by_id.remove(&lease.id);
            self.active.remove(&key);
        }
        true
    }

    pub fn resolve_local(&self, key: LeaseId) -> Option<GcId> {
        self.active.get(&key).map(|lease| lease.id)
    }

    pub fn roots(&self) -> impl Iterator<Item = Value> + '_ {
        self.by_id.keys().copied().map(Value::Heap)
    }

    pub fn len(&self) -> usize {
        self.active.len()
    }
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }
    pub fn refcount(&self, key: LeaseId) -> usize {
        self.active.get(&key).map_or(0, |lease| lease.refs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferredValue {
    Int(i64),
    Bool(bool),
    Char(char),
    Unit,
    Global(GlobalId),
    Node(usize),
}

#[derive(Debug)]
enum Node {
    String(String),
    Bytes(Arc<[u8]>, usize, usize),
    Vector(Vec<TransferredValue>),
    Adt(CtorId, Vec<TransferredValue>),
    Closure(usize, Option<(u16, usize)>, Vec<TransferredValue>),
    Ctor(CtorId, usize, Vec<TransferredValue>),
    Prim(PrimId, Vec<TransferredValue>),
    IntMap(Option<usize>),
    StrMap(Option<usize>),
    IntBranch(Branch<i64>),
    StrBranch(Branch<String>),
    Handle(RemoteHandle),
}

#[derive(Debug)]
struct Branch<K> {
    key: K,
    value: TransferredValue,
    children: [Option<usize>; 2],
}

/// Private nodes keep all indices valid. Consume once: cloning a message
/// would require another lease reference for each proxy.
#[derive(Default, Debug)]
pub struct TransferGraph {
    roots: Vec<TransferredValue>,
    nodes: Vec<Node>,
    acquired: Vec<RemoteHandle>,
    forwarded: Vec<RemoteHandle>,
}

impl TransferGraph {
    pub fn acquired_leases(&self) -> &[RemoteHandle] {
        &self.acquired
    }
    pub fn forwarded_leases(&self) -> &[RemoteHandle] {
        &self.forwarded
    }
}

#[derive(Default)]
struct Export {
    objects: BTreeMap<GcId, usize>,
    trees: BTreeMap<usize, usize>,
    pending: Vec<(usize, GcId)>,
    nodes: Vec<Option<Node>>,
}

impl Export {
    fn value(&mut self, value: Value) -> TransferredValue {
        match value {
            Value::Unit => TransferredValue::Unit,
            Value::Int(n) => TransferredValue::Int(n),
            Value::Bool(b) => TransferredValue::Bool(b),
            Value::Char(c) => TransferredValue::Char(c),
            Value::Global(g) => TransferredValue::Global(g),
            Value::Heap(id) => {
                let index = self.objects.entry(id).or_insert_with(|| {
                    let i = self.nodes.len();
                    self.nodes.push(None);
                    self.pending.push((i, id));
                    i
                });
                TransferredValue::Node(*index)
            }
        }
    }

    fn fields(&mut self, fields: &[Value]) -> Vec<TransferredValue> {
        fields.iter().map(|&v| self.value(v)).collect()
    }

    // Only AVL edges recurse. Values always go through the object worklist.
    fn tree<K: MapKey + Clone>(
        &mut self,
        map: &PersistentMap<K, Value>,
        wrap: fn(Branch<K>) -> Node,
    ) -> Option<usize> {
        let node = map.root_node()?;
        if let Some(&i) = self.trees.get(&node.id) {
            return Some(i);
        }
        let i = self.nodes.len();
        self.trees.insert(node.id, i);
        self.nodes.push(None);
        let branch = Branch {
            key: node.key.clone(),
            value: self.value(*node.value),
            children: [self.tree(node.left, wrap), self.tree(node.right, wrap)],
        };
        self.nodes[i] = Some(wrap(branch));
        Some(i)
    }

    fn finish(
        mut self,
        heap: &Heap,
        owner: WorkerId,
        leases: &mut LeaseTable,
        graph: &mut TransferGraph,
    ) -> Result<(), TransferError> {
        while let Some((i, id)) = self.pending.pop() {
            let node = match heap.get_opt(id).ok_or(TransferError::DeadObject)? {
                Object::Switch(_) => return Err(TransferError::LocalSwitchCaptured),
                Object::String(s) => Node::String(s.clone()),
                Object::Bytes { buf, start, len } => Node::Bytes(buf.clone(), *start, *len),
                Object::Vector(v) => Node::Vector(self.fields(v)),
                Object::Adt(c, v) => Node::Adt(*c, self.fields(v)),
                Object::Closure { code, multi, env } => {
                    Node::Closure(*code, *multi, self.fields(env))
                }
                Object::Ctor { ctor, arity, args } => Node::Ctor(*ctor, *arity, self.fields(args)),
                Object::Prim { op, args } => Node::Prim(*op, self.fields(args)),
                Object::IntMap(m) => Node::IntMap(self.tree(m, Node::IntBranch)),
                Object::StrMap(m) => Node::StrMap(self.tree(m, Node::StrBranch)),
                Object::Remote(h) => {
                    graph.forwarded.push(*h);
                    Node::Handle(*h)
                }
                object => {
                    let kind = RemoteHandleKind::local(object).expect("local handle");
                    let handle = RemoteHandle {
                        owner,
                        lease: leases.acquire(id, kind)?,
                        kind,
                    };
                    graph.acquired.push(handle);
                    Node::Handle(handle)
                }
            };
            self.nodes[i] = Some(node);
        }
        graph.nodes = self.nodes.into_iter().map(Option::unwrap).collect();
        Ok(())
    }
}

pub fn export_value(
    heap: &Heap,
    owner: WorkerId,
    leases: &mut LeaseTable,
    value: Value,
) -> Result<TransferGraph, TransferError> {
    export_values(heap, owner, leases, &[value])
}

pub fn export_values(
    heap: &Heap,
    owner: WorkerId,
    leases: &mut LeaseTable,
    values: &[Value],
) -> Result<TransferGraph, TransferError> {
    let mut export = Export::default();
    let mut graph = TransferGraph {
        roots: export.fields(values),
        ..Default::default()
    };
    if let Err(error) = export.finish(heap, owner, leases, &mut graph) {
        for handle in graph.acquired {
            leases.release(handle.lease);
        }
        return Err(error);
    }
    Ok(graph)
}

impl TransferredValue {
    fn local(self, ids: &[Option<GcId>]) -> Value {
        match self {
            Self::Unit => Value::Unit,
            Self::Int(n) => Value::Int(n),
            Self::Bool(b) => Value::Bool(b),
            Self::Char(c) => Value::Char(c),
            Self::Global(g) => Value::Global(g),
            Self::Node(i) => Value::Heap(ids[i].expect("relocated object")),
        }
    }
}

impl<K> Branch<K> {
    fn build(
        self,
        ids: &[Option<GcId>],
        trees: &mut BTreeMap<usize, PersistentMap<K, Value>>,
        i: usize,
    ) {
        let [left, right] = self
            .children
            .map(|child| child.map(|j| trees[&j].clone()).unwrap_or_default());
        trees.insert(
            i,
            PersistentMap::node(self.key, self.value.local(ids), left, right),
        );
    }
}

impl Node {
    // Removing closure capture edges leaves a DAG. Visit dependencies before
    // constructing immutable nodes, including map values that are themselves maps.
    fn dependencies(&self, stack: &mut Vec<usize>) {
        let values = match self {
            Self::Vector(v) | Self::Adt(_, v) | Self::Ctor(_, _, v) | Self::Prim(_, v) => {
                v.as_slice()
            }
            Self::IntMap(root) | Self::StrMap(root) => {
                stack.extend(root);
                return;
            }
            Self::IntBranch(Branch {
                value, children, ..
            })
            | Self::StrBranch(Branch {
                value, children, ..
            }) => {
                stack.extend(children.iter().flatten());
                std::slice::from_ref(value)
            }
            Self::Closure(..) | Self::Handle(_) | Self::Bytes(..) | Self::String(_) => return,
        };
        for value in values {
            if let TransferredValue::Node(i) = value {
                stack.push(*i);
            }
        }
    }
}

fn allocate(heap: &mut Heap, object: Object) -> GcId {
    let Value::Heap(id) = heap.alloc(object) else {
        unreachable!()
    };
    id
}

pub fn import_value(
    heap: &mut Heap,
    worker: WorkerId,
    leases: &LeaseTable,
    graph: TransferGraph,
) -> Result<Value, TransferError> {
    if graph.roots.len() != 1 {
        return Err(TransferError::InvalidRootCount);
    }
    Ok(import_values(heap, worker, leases, graph)?[0])
}

pub fn import_values(
    heap: &mut Heap,
    worker: WorkerId,
    leases: &LeaseTable,
    graph: TransferGraph,
) -> Result<Vec<Value>, TransferError> {
    let mut ids = vec![None; graph.nodes.len()];
    // Validate all homecoming leases before allocating even one proxy.
    for (i, node) in graph.nodes.iter().enumerate() {
        if let Node::Handle(h) = node {
            if h.owner != worker {
                continue;
            }
            let id = leases
                .resolve_local(h.lease)
                .ok_or(TransferError::UnknownLease)?;
            if heap.get_opt(id).and_then(RemoteHandleKind::local) != Some(h.kind) {
                return Err(TransferError::UnknownLease);
            }
            ids[i] = Some(id);
        }
    }
    let mut ints = BTreeMap::new();
    let mut strings = BTreeMap::new();
    let mut captures = Vec::new();
    let mut stack: Vec<_> = (0..ids.len()).rev().collect();
    let mut nodes: Vec<_> = graph.nodes.into_iter().map(Some).collect();
    let mut visited = vec![false; ids.len()];
    while let Some(&i) = stack.last() {
        if !visited[i] {
            visited[i] = true;
            nodes[i].as_ref().unwrap().dependencies(&mut stack);
            continue;
        }
        stack.pop();
        let Some(node) = nodes[i].take() else {
            continue;
        };
        if ids[i].is_some() {
            continue;
        }
        let fields =
            |values: Vec<TransferredValue>| values.into_iter().map(|v| v.local(&ids)).collect();
        let object = match node {
            Node::Handle(h) => Object::Remote(h),
            Node::String(s) => Object::String(s),
            Node::Bytes(buf, start, len) => Object::Bytes { buf, start, len },
            Node::Vector(v) => Object::Vector(fields(v)),
            Node::Adt(c, v) => Object::Adt(c, fields(v)),
            Node::Ctor(ctor, arity, v) => Object::Ctor {
                ctor,
                arity,
                args: fields(v),
            },
            Node::Prim(op, v) => Object::Prim {
                op,
                args: fields(v),
            },
            Node::Closure(code, multi, v) => {
                let env = vec![Value::Unit; v.len()];
                captures.push((i, v));
                Object::Closure { code, multi, env }
            }
            Node::IntBranch(b) => {
                b.build(&ids, &mut ints, i);
                continue;
            }
            Node::StrBranch(b) => {
                b.build(&ids, &mut strings, i);
                continue;
            }
            Node::IntMap(root) => {
                Object::IntMap(root.map(|j| ints[&j].clone()).unwrap_or_default())
            }
            Node::StrMap(root) => {
                Object::StrMap(root.map(|j| strings[&j].clone()).unwrap_or_default())
            }
        };
        ids[i] = Some(allocate(heap, object));
    }
    for (i, values) in captures {
        for (slot, value) in heap
            .closure_captures_mut(ids[i].unwrap())
            .iter_mut()
            .zip(values)
        {
            *slot = value.local(&ids);
        }
    }
    Ok(graph.roots.into_iter().map(|v| v.local(&ids)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustion_mid_export_rolls_back_without_recycling_the_last_id() {
        let mut leases = LeaseTable {
            next_lease: u64::MAX - 1,
            ..LeaseTable::default()
        };
        let mut heap = Heap::default();
        let channels = [
            heap.alloc(Object::Chan(Box::default())),
            heap.alloc(Object::Chan(Box::default())),
        ];
        for roots in [&channels[..], &channels[..1]] {
            assert_eq!(
                export_values(&heap, WorkerId(0), &mut leases, roots).unwrap_err(),
                TransferError::LeaseOverflow
            );
            assert!(leases.is_empty());
            assert_eq!(leases.roots().count(), 0);
        }
    }
}
