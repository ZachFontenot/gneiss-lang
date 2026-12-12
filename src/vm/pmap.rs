//! Immutable AVL trees. Updates copy only the search path; snapshots share subtrees.
use std::{borrow::Borrow, cmp::Ordering, rc::Rc};

/// A borrowed physical node for GC tracing. Its identity is valid while a map
/// snapshot owns the node. Child references allow traversal to skip shared trees.
pub(super) struct MapNode<'a, K, V> {
    pub(super) key: &'a K,
    pub(super) id: usize,
    pub(super) left: &'a PersistentMap<K, V>,
    pub(super) right: &'a PersistentMap<K, V>,
    pub(super) value: &'a V,
    pub(super) bytes: usize,
}

pub(super) trait MapKey {
    fn buffer_bytes(&self) -> usize;
}

impl MapKey for i64 {
    fn buffer_bytes(&self) -> usize {
        0
    }
}

impl MapKey for String {
    fn buffer_bytes(&self) -> usize {
        self.capacity()
    }
}

#[derive(Debug)]
pub struct PersistentMap<K, V>(Option<Rc<Node<K, V>>>);

#[derive(Debug)]
struct Node<K, V> {
    key: K,
    value: V,
    left: PersistentMap<K, V>,
    right: PersistentMap<K, V>,
    height: usize,
    len: usize,
}

impl<K, V> Clone for PersistentMap<K, V> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<K, V> Default for PersistentMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
impl<K, V> PersistentMap<K, V> {
    pub fn new() -> Self {
        Self(None)
    }
    pub(super) fn root_id(&self) -> Option<usize> {
        self.0.as_ref().map(|n| Rc::as_ptr(n) as usize)
    }
    pub(super) fn root_node(&self) -> Option<MapNode<'_, K, V>>
    where
        K: MapKey,
    {
        let node = self.0.as_ref()?;
        Some(MapNode {
            key: &node.key,
            id: Rc::as_ptr(node) as usize,
            left: &node.left,
            right: &node.right,
            value: &node.value,
            // Rc allocates its strong and weak counters together with the node.
            bytes: size_of::<(usize, usize, Node<K, V>)>() + node.key.buffer_bytes(),
        })
    }
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |n| n.len)
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
    fn height(&self) -> usize {
        self.0.as_ref().map_or(0, |n| n.height)
    }
    pub(super) fn node(key: K, value: V, left: Self, right: Self) -> Self {
        let height = 1 + left.height().max(right.height());
        let len = 1 + left.len() + right.len();
        Self(Some(Rc::new(Node {
            key,
            value,
            left,
            right,
            height,
            len,
        })))
    }
    pub fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let mut tree = self;
        while let Some(n) = &tree.0 {
            tree = match key.cmp(n.key.borrow()) {
                Ordering::Less => &n.left,
                Ordering::Greater => &n.right,
                Ordering::Equal => return Some(&n.value),
            };
        }
        None
    }
    pub fn for_each(&self, f: &mut impl FnMut(&K, &V)) {
        if let Some(n) = &self.0 {
            n.left.for_each(f);
            f(&n.key, &n.value);
            n.right.for_each(f);
        }
    }
    pub fn for_each_value(&self, f: &mut impl FnMut(&V)) {
        self.for_each(&mut |_, v| f(v));
    }
}
impl<K: Clone + Ord, V: Clone> PersistentMap<K, V> {
    // The children are AVL trees whose heights differ by at most two.
    fn balanced(key: K, value: V, left: Self, right: Self) -> Self {
        if left.height() > right.height() + 1 {
            let l = left.0.as_ref().unwrap();
            if l.left.height() >= l.right.height() {
                return Self::node(
                    l.key.clone(),
                    l.value.clone(),
                    l.left.clone(),
                    Self::node(key, value, l.right.clone(), right),
                );
            }
            let pivot = l.right.0.as_ref().unwrap();
            return Self::node(
                pivot.key.clone(),
                pivot.value.clone(),
                Self::node(
                    l.key.clone(),
                    l.value.clone(),
                    l.left.clone(),
                    pivot.left.clone(),
                ),
                Self::node(key, value, pivot.right.clone(), right),
            );
        }
        if right.height() > left.height() + 1 {
            let r = right.0.as_ref().unwrap();
            if r.right.height() >= r.left.height() {
                return Self::node(
                    r.key.clone(),
                    r.value.clone(),
                    Self::node(key, value, left, r.left.clone()),
                    r.right.clone(),
                );
            }
            let pivot = r.left.0.as_ref().unwrap();
            return Self::node(
                pivot.key.clone(),
                pivot.value.clone(),
                Self::node(key, value, left, pivot.left.clone()),
                Self::node(
                    r.key.clone(),
                    r.value.clone(),
                    pivot.right.clone(),
                    r.right.clone(),
                ),
            );
        }
        Self::node(key, value, left, right)
    }
    pub fn insert(&self, key: K, value: V) -> Self {
        let Some(n) = &self.0 else {
            return Self::node(key, value, Self::new(), Self::new());
        };
        match key.cmp(&n.key) {
            Ordering::Less => Self::balanced(
                n.key.clone(),
                n.value.clone(),
                n.left.insert(key, value),
                n.right.clone(),
            ),
            Ordering::Greater => Self::balanced(
                n.key.clone(),
                n.value.clone(),
                n.left.clone(),
                n.right.insert(key, value),
            ),
            Ordering::Equal => Self::node(key, value, n.left.clone(), n.right.clone()),
        }
    }
    pub fn remove<Q: Ord + ?Sized>(&self, key: &Q) -> Self
    where
        K: Borrow<Q>,
    {
        // Avoid even path-copy allocations for an absent key.
        if self.get(key).is_none() {
            return self.clone();
        }
        self.remove_present(key)
    }
    fn remove_present<Q: Ord + ?Sized>(&self, key: &Q) -> Self
    where
        K: Borrow<Q>,
    {
        let n = self.0.as_ref().expect("key exists");
        match key.cmp(n.key.borrow()) {
            Ordering::Less => Self::balanced(
                n.key.clone(),
                n.value.clone(),
                n.left.remove_present(key),
                n.right.clone(),
            ),
            Ordering::Greater => Self::balanced(
                n.key.clone(),
                n.value.clone(),
                n.left.clone(),
                n.right.remove_present(key),
            ),
            Ordering::Equal => {
                if n.left.is_empty() {
                    return n.right.clone();
                }
                if n.right.is_empty() {
                    return n.left.clone();
                }
                let mut successor = n.right.0.as_ref().unwrap();
                while let Some(left) = &successor.left.0 {
                    successor = left;
                }
                Self::balanced(
                    successor.key.clone(),
                    successor.value.clone(),
                    n.left.clone(),
                    n.right.remove_present::<K>(&successor.key),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn check(map: &PersistentMap<i32, i32>, oracle: &BTreeMap<i32, i32>) {
        fn invariant(tree: &PersistentMap<i32, i32>) -> (usize, usize) {
            let Some(n) = &tree.0 else {
                return (0, 0);
            };
            let (lh, ll) = invariant(&n.left);
            let (rh, rl) = invariant(&n.right);
            assert!(lh.abs_diff(rh) <= 1);
            assert_eq!(n.height, 1 + lh.max(rh));
            assert_eq!(n.len, 1 + ll + rl);
            (n.height, n.len)
        }
        invariant(map);
        assert_eq!(map.len(), oracle.len());
        let mut entries = Vec::new();
        map.for_each(&mut |k, v| entries.push((*k, *v)));
        assert_eq!(
            entries,
            oracle.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>()
        );
        let mut values = Vec::new();
        map.for_each_value(&mut |v| values.push(*v));
        assert_eq!(values, oracle.values().copied().collect::<Vec<_>>());
        for key in -1..513 {
            assert_eq!(map.get(&key), oracle.get(&key));
        }
    }

    #[test]
    fn ordered_and_shuffled_updates_preserve_avl_invariants() {
        let ascending: Vec<i32> = (0..512).collect();
        let mut shuffled = ascending.clone();
        let mut seed = 7u32;
        for i in (1..shuffled.len()).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            shuffled.swap(i, seed as usize % (i + 1));
        }
        for keys in [
            ascending.clone(),
            ascending.into_iter().rev().collect(),
            shuffled,
        ] {
            let mut map = PersistentMap::new();
            let mut oracle = BTreeMap::new();
            for value in [1, 2] {
                for &key in &keys {
                    map = map.insert(key, value);
                    oracle.insert(key, value);
                    check(&map, &oracle);
                }
            }
            let snapshot = map.clone();
            let expected = oracle.clone();
            for key in keys {
                map = map.remove(&key);
                oracle.remove(&key);
                check(&map, &oracle);
            }
            check(&snapshot, &expected);
        }
    }

    #[test]
    fn differential_branching_snapshots() {
        let mut snapshots = vec![(PersistentMap::new(), BTreeMap::new())];
        let mut seed = 42u32;
        for step in 0..1000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let index = if step % 11 == 0 {
                seed as usize % snapshots.len()
            } else {
                snapshots.len() - 1
            };
            let (mut map, mut oracle) = snapshots[index].clone();
            let key = ((seed >> 16) % 128) as i32;
            match step % 4 {
                0 | 1 => {
                    map = map.insert(key, step);
                    oracle.insert(key, step);
                }
                2 => {
                    map = map.remove(&key);
                    oracle.remove(&key);
                }
                _ => {
                    assert_eq!(map.get(&key), oracle.get(&key));
                }
            }
            check(&map, &oracle);
            snapshots.push((map, oracle));
        }
        for (map, oracle) in &snapshots {
            check(map, oracle);
        }
    }

    #[test]
    fn borrowed_keys_and_structural_sharing() {
        let map = PersistentMap::new()
            .insert("b".to_owned(), 2)
            .insert("a".to_owned(), 1)
            .insert("c".to_owned(), 3);
        assert_eq!(map.get("a"), Some(&1));
        let clone = map.clone();
        let absent = map.remove("missing");
        assert!(Rc::ptr_eq(
            map.0.as_ref().unwrap(),
            clone.0.as_ref().unwrap()
        ));
        assert!(Rc::ptr_eq(
            map.0.as_ref().unwrap(),
            absent.0.as_ref().unwrap()
        ));
        let changed = map.insert("a".to_owned(), 9);
        assert!(Rc::ptr_eq(
            map.0.as_ref().unwrap().right.0.as_ref().unwrap(),
            changed.0.as_ref().unwrap().right.0.as_ref().unwrap()
        ));
        assert_eq!(map.get("a"), Some(&1));
        assert_eq!(changed.get("a"), Some(&9));
        assert_eq!(changed.remove("a").get("a"), None);

        let mut key = String::with_capacity(128);
        key.push('b');
        let capacity = key.capacity();
        let replaced = map.insert(key, 4);
        let before = map.root_node().unwrap();
        let after = replaced.root_node().unwrap();
        assert_eq!(
            after.bytes,
            size_of::<Node<String, i32>>() + 2 * size_of::<usize>() + capacity
        );
        assert_eq!(*after.value, 4);
        assert_ne!(before.id, after.id);
        assert_eq!(Some(before.id), clone.root_id());
        assert_eq!(before.left.root_id(), after.left.root_id());
        assert_eq!(before.right.root_id(), after.right.root_id());
        assert_eq!(after.left.root_node().unwrap().left.root_id(), None);
    }
}
