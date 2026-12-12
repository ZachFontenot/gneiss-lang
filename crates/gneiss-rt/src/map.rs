//! Each physical AVL node owns one value reference. Path copying duplicates
//! just that reference and the two subtree roots. Rotations move links.
use super::*;
use std::{cmp::Ordering, sync::Arc};

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Key<S = String> {
    Int(i64),
    Str(S),
}
impl Key {
    fn borrowed(&self) -> Key<&str> {
        match self {
            Self::Int(i) => Key::Int(*i),
            Self::Str(s) => Key::Str(s),
        }
    }
}
impl Key<&str> {
    fn owned(self) -> Key {
        match self {
            Self::Int(i) => Key::Int(i),
            Self::Str(s) => Key::Str(s.to_owned()),
        }
    }
}
type Link = Option<Arc<Node>>;
struct Node {
    key: Key,
    value: RtVal,
    children: [Link; 2],
    height: usize,
    len: usize,
}
impl Clone for Node {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            value: dup(self.value),
            children: self.children.clone(),
            height: self.height,
            len: self.len,
        }
    }
}
fn height(link: &Link) -> usize {
    link.as_ref().map_or(0, |n| n.height)
}
fn len(link: &Link) -> usize {
    link.as_ref().map_or(0, |n| n.len)
}
fn edit(link: &mut Link) -> &mut Node {
    let node = link.as_mut().unwrap();
    if Arc::get_mut(node).is_some() {
        hit();
    } else {
        // Another worker can release its copy while we clone. Always
        // participate in into_inner so exactly one owner drains the value.
        let copy = Arc::new((**node).clone());
        if let Some(old) = Arc::into_inner(std::mem::replace(node, copy)) {
            dec(old.value);
            // Both children are still held by the unpublished copy.
        }
    }
    Arc::get_mut(node).unwrap()
}
impl Node {
    fn refresh(&mut self) {
        self.height = 1 + height(&self.children[0]).max(height(&self.children[1]));
        self.len = 1 + len(&self.children[0]) + len(&self.children[1]);
    }
    fn heavy(&self) -> usize {
        usize::from(height(&self.children[1]) > height(&self.children[0]))
    }
}
fn rotate(root: &mut Link, side: usize) {
    let node = edit(root);
    let mut pivot = node.children[side].take();
    let top = edit(&mut pivot);
    node.children[side] = top.children[1 - side].take();
    node.refresh();
    top.children[1 - side] = root.take();
    top.refresh();
    *root = pivot;
}
fn balance(root: &mut Link) {
    let node = Arc::get_mut(root.as_mut().unwrap()).unwrap();
    node.refresh();
    let side = node.heavy();
    if height(&node.children[side]) > height(&node.children[1 - side]) + 1 {
        let child = node.children[side].as_ref().unwrap();
        if height(&child.children[1 - side]) > height(&child.children[side]) {
            rotate(&mut node.children[side], 1 - side)
        }
        rotate(root, side)
    }
}
fn remove_min(root: &mut Link) -> (Key, RtVal) {
    let node = edit(root);
    if node.children[0].is_some() {
        let pair = remove_min(&mut node.children[0]);
        balance(root);
        pair
    } else {
        let mut node = Arc::into_inner(root.take().unwrap()).unwrap();
        *root = node.children[1].take();
        (node.key, node.value)
    }
}
fn update(root: &mut Link, key: Key<&str>, value: Option<RtVal>) {
    if root.is_none() {
        *root = value.map(|value| {
            Arc::new(Node {
                key: key.owned(),
                value,
                children: [None, None],
                height: 1,
                len: 1,
            })
        });
        return;
    }
    let node = edit(root);
    match key.cmp(&node.key.borrowed()) {
        Ordering::Less => update(&mut node.children[0], key, value),
        Ordering::Greater => update(&mut node.children[1], key, value),
        Ordering::Equal => {
            dec(node.value);
            if let Some(v) = value {
                node.value = v;
                return;
            }
            if node.children.iter().any(Option::is_none) {
                *root = node.children[0].take().or_else(|| node.children[1].take());
                return;
            }
            (node.key, node.value) = remove_min(&mut node.children[1]);
        }
    }
    balance(root)
}
#[derive(Clone)]
pub(super) struct Tree {
    tag: u8,
    root: Link,
}
impl Tree {
    pub fn empty(tag: u8) -> RtVal {
        alloc(Body::Map(Self { tag, root: None }))
    }
    pub fn tag(&self) -> u8 {
        self.tag
    }
    pub fn len(&self) -> usize {
        len(&self.root)
    }
    pub fn get(&self, key: &Key<&str>) -> Option<RtVal> {
        let mut link = &self.root;
        while let Some(node) = link {
            link = match key.cmp(&node.key.borrowed()) {
                Ordering::Equal => return Some(node.value),
                Ordering::Less => &node.children[0],
                Ordering::Greater => &node.children[1],
            }
        }
        None
    }
    pub fn entries(&self) -> RtVal {
        fn visit(link: &Link, out: &mut Vec<RtVal>) {
            if let Some(node) = link {
                visit(&node.children[0], out);
                let k = match &node.key {
                    Key::Int(i) => encode_int(*i),
                    Key::Str(s) => encode_string(s.clone()),
                };
                out.push(adt(0, vec![k, dup(node.value)]));
                visit(&node.children[1], out);
            }
        }
        let mut out = Vec::with_capacity(self.len());
        visit(&self.root, &mut out);
        alloc(Body::Vector(out))
    }
    pub fn release(self, work: &mut Vec<RtVal>) {
        // Only AVL depth recurses. Arbitrarily nested map *values* go
        // through the same iterative release queue as ADTs and vectors.
        fn drain(link: Link, work: &mut Vec<RtVal>) {
            if let Some(n) = link.and_then(Arc::into_inner) {
                work.push(n.value);
                for child in n.children {
                    drain(child, work)
                }
            }
        }
        drain(self.root, work)
    }
}
pub(super) fn tree(v: &RtVal) -> &Tree {
    let Body::Map(m) = body(v) else {
        unreachable!()
    };
    m
}
pub(super) fn change(v: RtVal, key: Key<&str>, value: Option<RtVal>) -> RtVal {
    if value.is_none() && tree(&v).get(&key).is_none() {
        return v;
    }
    let dest = if unique(v) {
        v
    } else {
        let copy = tree(&v).clone();
        dec(v);
        alloc(Body::Map(copy))
    };
    // SAFETY: dest is a unique map wrapper; child nodes use copy-on-write.
    let Body::Map(m) = (unsafe { &mut (*ptr(dest).cast::<Object>()).body }) else {
        unreachable!()
    };
    update(&mut m.root, key, value.map(dup));
    dest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(root: &Link) -> (usize, usize) {
        let Some(node) = root else { return (0, 0) };
        let (lh, ll) = check(&node.children[0]);
        let (rh, rl) = check(&node.children[1]);
        assert!(lh.abs_diff(rh) <= 1);
        assert_eq!(node.height, 1 + lh.max(rh));
        assert_eq!(node.len, 1 + ll + rl);
        (node.height, node.len)
    }

    #[test]
    fn rotations_preserve_avl_metadata_across_shared_deletions() {
        let _guard = STATS_LOCK.lock().unwrap();
        let mut m = Tree::empty(TAG_INT_MAP);
        for n in 0..128 {
            m = change(m, Key::Int(n), Some(encode_int(n)));
            check(&tree(&m).root);
        }
        let saved = dup(m);
        for n in 0..128 {
            m = change(m, Key::Int(n * 37 % 128), None);
            check(&tree(&m).root);
        }
        assert_eq!(tree(&m).len(), 0);
        assert_eq!(check(&tree(&saved).root).1, 128);
        dec(m);
        dec(saved);
        assert_eq!(gneiss_rt_live_allocs(), 0);
    }
}
