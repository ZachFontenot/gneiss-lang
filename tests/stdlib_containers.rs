use gneiss::{
    core::ir::DefId,
    resolve,
    types::infer,
    vm::{compile, vm::Vm},
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

struct TestFile(PathBuf);

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run(name: &str, imports: &str, definitions: &str, body: &str) -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let start = Instant::now();
    let source = format!(
        "(module test)\n(import gneiss.option as opt)\n(import gneiss.vec as vec)\n{imports}\n
        (define (check label value) (if value () (panic label)))
        (define (same-vec? equal xs ys)
          (if (int= (vec-len xs) (vec-len ys))
            (vec.fold-indexed (fn [ok i x] (if ok (equal x (vec-get i ys)) false)) true xs)
            false))
        {definitions}\n(define (main args)\n{body}\n0)"
    );
    let input = TestFile(std::env::temp_dir().join(format!(
        "gneiss-containers-{}-{}.gneiss",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    fs::write(&input.0, &source).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib");
    let program = resolve::load_with_roots(&input.0, &[root]).unwrap();
    let core = infer::infer(&program).unwrap();
    let mut vm = Vm::new(compile::compile(&core).unwrap());
    assert_eq!(vm.run(&DefId("test.main".into()), &[]).unwrap(), 0);
    eprintln!("{name} took {:?}", start.elapsed());
    vm.max_frames
}

// Run identical observable contracts against both native key types and the
// comparator-based implementation. Only the constructors and key operations vary.
fn map_and_set_contract(module: &str, factories: &str) {
    let prefix = if module == "generic" {
        String::new()
    } else {
        format!("{module}-")
    };
    run(
        module,
        &format!("(import gneiss.{prefix}map as m) (import gneiss.{prefix}set as s) (import gneiss.ord as ord)"),
        &format!("{factories}\n{}", r#"
(define a (key 1))
(define b (key 2))
(define c (key 3))
(define d (key 4))
(define counts (vec.fold (fn [acc k] (m.insert-with + k 1 acc)) empty-map [c a b a b a]))
(define duplicates (from-entries [(Pair c 5) (Pair a 6) (Pair a 7)]))
(define updated (m.update b (opt.map (+ 10)) counts))
(define joined (m.union-with - duplicates updated))
(define selected (m.filter (fn [k v] (if (equal k a) true (int= v 12))) updated))
(define small (from-vec [c a a]))
(define other (from-vec [c b]))
(define both (s.union small other))
(define (members xs collection) (same-vec? equal xs (s.to-vec collection)))
"#),
        r#"
(check "empty maps" (m.is-empty? empty-map))
(check "entry absence" (opt.is-none? (m.get a empty-map)))
(check "singleton" (int= 42 (m.get-or -1 d (single-map d 42))))
(check "frequency keys" (same-vec? equal [a b c] (m.keys counts)))
(check "frequency values" (same-vec? int= [3 2 1] (m.values counts)))
(check "last entry wins" (int= 7 (m.get-or -1 a duplicates)))
(check "entry count" (int= 2 (vec-len (m.entries duplicates))))
(check "first entry" (let [(Pair k v) (vec-get 0 (m.entries duplicates))]
    (if (equal a k) (int= 7 v) false)))
(check "missing delete" (int= 3 (m.len (m.remove d counts))))
(check "overwrite" (int= 3 (m.len (m.insert a 4 counts))))
(check "default" (int= 91 (m.get-or 91 d counts)))
(check "delete via update" (not (m.contains? b (m.update b (fn [_] None) counts))))
(check "create via update" (int= 9 (m.get-or 0 d (m.update d (fn [_] (Some 9)) counts))))
(check "insert-with argument order" (int= 6 (m.get-or 0 a (m.insert-with - a 9 counts))))
(check "union argument order" (same-vec? int= [4 12 4] (m.values joined)))
(check "filter and map-values" (same-vec? str= ["3" "12"] (m.values (m.map-values int->str selected))))
(check "ascending fold" (int= 321 (m.fold (fn [n _ v] (+ (* 10 n) v)) 0 counts)))
(check "empty sets" (s.is-empty? empty-set))
(check "singleton set" (members [a] (single-set a)))
(check "duplicate insert" (int= 2 (s.len (s.insert c small))))
(check "missing set delete" (members [a c] (s.remove b small)))
(check "set delete" (members [a] (s.remove c small)))
(check "contains" (s.contains? a small))
(check "union" (members [a b c] both))
(check "intersection" (members [c] (s.intersection small other)))
(check "difference" (members [b] (s.difference small other)))
(check "subset" (s.is-subset? both small))
(check "not subset" (not (s.is-subset? small both)))
(check "empty subset" (s.is-subset? small empty-set))
(check "both empty subsets" (s.is-subset? empty-set empty-set))
(check "equal subsets" (s.is-subset? small (from-vec [a c])))
(check "nonempty against empty" (not (s.is-subset? empty-set small)))
(check "disjoint subsets" (not (s.is-subset? (from-vec [b d]) small)))
(check "first member missing" (not (s.is-subset? (from-vec [b c]) small)))
(check "last member missing" (not (s.is-subset? (from-vec [a b]) small)))
(check "set filter" (members [a c] (s.filter (fn [k] (not (equal k b))) both)))
(check "set fold order" (same-vec? equal [a b c]
    (vec.builder-finish (s.fold (fn [acc k] (vec.builder-push k acc)) vec.builder-empty both))))
"#,
    );
}

const NATIVE_FACTORIES: &str = "
(define empty-map m.empty) (define single-map m.singleton) (define from-entries m.from-entries)
(define empty-set s.empty) (define single-set s.singleton) (define from-vec s.from-vec)";

#[test]
fn native_int_containers() {
    map_and_set_contract(
        "int",
        &format!("{NATIVE_FACTORIES} (define (key i) i) (define equal int=)"),
    );
}

#[test]
fn native_str_containers() {
    map_and_set_contract(
        "str",
        &format!("{NATIVE_FACTORIES} (define key int->str) (define equal str=)"),
    );
}

#[test]
fn generic_container_combinators() {
    map_and_set_contract(
        "generic",
        r#"
(define (key i) i) (define equal int=)
(define empty-map (m.empty ord.compare-int))
(define single-map (m.singleton ord.compare-int))
(define from-entries (m.from-entries ord.compare-int))
(define empty-set (s.empty ord.compare-int))
(define single-set (s.singleton ord.compare-int))
(define from-vec (s.from-vec ord.compare-int))"#,
    );
}

#[test]
fn queue_preserves_fifo_across_reversals() {
    let frames = run(
        "queue",
        "(import gneiss.queue as q)",
        r#"
(define (drain i queue)
  (match (q.pop queue)
    [None (if (int= i 5000) (q.is-empty? queue) false)]
    [(Some (Pair x rest))
      (check "popped value" (int= i x))
      (check "cached size" (int= (q.len rest) (- 4999 i)))
      (drain (+ i 1) rest)]))
(define first (q.push-all [2 3] (q.singleton 1)))
(define ids (vec.range 0 5000))
(define queued (q.from-vec ids))
"#,
        r#"
(check "empty peek" (opt.is-none? (q.peek q.empty)))
(check "empty pop" (opt.is-none? (q.pop q.empty)))
(check "persistent peek" (int= 1 (opt.unwrap-or -1 (q.peek first))))
(check "mixed front and rear"
  (match (q.pop first)
    [(Some (Pair _ rest)) (same-vec? int= [2 3 4] (q.to-vec (q.push 4 rest)))]
    [None false]))
(check "from vector" (same-vec? int= [4 3 1] (q.to-vec (q.from-vec [4 3 1]))))
(check "bulk FIFO" (drain 0 (vec.fold (fn [queue i] (q.push i queue)) q.empty (vec.range 0 5000))))
"#,
    );
    assert!(frames < 64, "queue traversal used {frames} frames");
}

const POSITIONS: &str = r#"
(define-record Pos [r : Int] [c : Int])
(define compare-pos (ord.then (ord.by pos-r ord.compare-int) (ord.by pos-c ord.compare-int)))
(define (pos i) (Pos (/ i 32) (mod i 32)))
(define (index p) (+ (* (pos-r p) 32) (pos-c p)))
"#;

#[test]
fn avl_rotations_after_insert_and_delete() {
    run(
        "AVL rotations",
        "(import gneiss.map as m) (import gneiss.ord as ord)",
        r#"
; The unique balanced three-key tree has its median at the root. A probe
; observes that its lookup terminates after exactly one comparator call.
(define-type Key (Stored Int) (Probe Int))
(define (probe a b) (if (int= a b) ord.Eq (panic "expected median at root")))
(define (compare-key x y)
  (match (Pair x y)
    [(Pair (Stored a) (Stored b)) (ord.compare-int a b)]
    [(Pair (Probe a) (Stored b)) (probe a b)]
    [(Pair (Stored a) (Probe b)) (probe a b)]
    [_ (panic "probe stored in tree")]))
(define (fixture keys)
  (vec.fold (fn [acc k] (m.insert (Stored k) k acc)) (m.empty compare-key) keys))
(define (median tree) (int= 2 (m.get-or -1 (Probe 2) tree)))
"#,
        r#"
(check "LL" (median (fixture [3 2 1])))
(check "RR" (median (fixture [1 2 3])))
(check "LR" (median (fixture [3 1 2])))
(check "RL" (median (fixture [1 3 2])))
(check "delete LL" (median (m.remove (Stored 4) (fixture [3 2 4 1]))))
(check "delete RR" (median (m.remove (Stored 0) (fixture [1 0 2 3]))))
(check "delete LR" (median (m.remove (Stored 4) (fixture [3 1 4 2]))))
(check "delete RL" (median (m.remove (Stored 0) (fixture [1 0 3 2]))))
"#,
    );
}

#[test]
fn avl_map_record_keys_and_bounded_depth() {
    let frames = run(
        "avl record map",
        "(import gneiss.map as m) (import gneiss.ord as ord)",
        &format!(
            "{POSITIONS}\n{}",
            r#"
(define empty (m.empty compare-pos))
(define ids (vec.range 0 1088))
(define original (vec.fold (fn [tree i] (m.insert (pos i) i tree)) empty ids))
(define overwritten (vec.fold (fn [tree i] (m.insert (pos i) (+ 1 i) tree)) original ids))
(define removed (vec.filter (fn [i] (not (int= (mod i 17) 0))) ids))
(define remaining (vec.fold (fn [tree i] (m.remove (pos i) tree)) overwritten removed))
(define ordered (m.entries remaining))
(define (key-index entry) (match entry [(Some (Pair k _)) (index k)] [None -1]))
"#
        ),
        r#"
(check "empty extrema" (int= -1 (key-index (m.min-entry empty))))
(check "empty maximum" (int= -1 (key-index (m.max-entry empty))))
(check "overwrite size" (int= 1088 (m.len overwritten)))
(check "sorted keys across partial chunks" (same-vec? int= ids (vec.map index (m.keys original))))
(check "snapshot retained" (int= 512 (m.get-or -1 (pos 512) original)))
(check "delete size" (int= 64 (m.len (m.remove (pos 1) remaining))))
(check "minimum" (int= 0 (key-index (m.min-entry remaining))))
(check "maximum" (int= 1071 (key-index (m.max-entry remaining))))
(check "entry count" (int= 64 (vec-len ordered)))
(check "in-order record entries" (vec.fold-indexed (fn [ok i entry]
    (let [(Pair k v) entry expected (* 17 i)]
      (if (int= (index k) expected) (if (int= v (+ 1 expected)) ok false) false))) true ordered))
(check "lookup for every key" (vec.all? (fn [i]
    (int= (m.get-or -1 (pos i) remaining) (if (int= (mod i 17) 0) (+ i 1) -1))) ids))
"#,
    );
    // Sorted insertions expose a degenerate tree through its recursive update depth.
    assert!(frames < 64, "AVL operations used {frames} frames");
}

#[test]
fn ordered_set_record_keys_and_duplicate_sizes() {
    let frames = run(
        "ordered record set",
        "(import gneiss.set as s) (import gneiss.ord as ord)",
        &format!(
            "{POSITIONS}\n{}",
            r#"
(define empty (s.empty compare-pos))
(define ids (vec.range 0 1088))
(define (insert tree i) (s.insert (pos (- 1087 i)) tree))
(define original (vec.fold insert empty ids))
(define duplicated (vec.fold insert original ids))
(define removed (vec.filter (fn [i] (not (int= (mod i 17) 0))) ids))
(define remaining (vec.fold (fn [tree i] (s.remove (pos i) tree)) duplicated removed))
"#
        ),
        r#"
(check "empty min" (opt.is-none? (s.min empty)))
(check "empty max" (opt.is-none? (s.max empty)))
(check "deduplicated size" (int= 1088 (s.len duplicated)))
(check "missing delete" (int= 64 (s.len (s.remove (pos 1) remaining))))
(check "min" (int= 0 (opt.unwrap-or -1 (opt.map index (s.min remaining)))))
(check "max" (int= 1071 (opt.unwrap-or -1 (opt.map index (s.max remaining)))))
(check "sorted set" (same-vec? int= (vec.map (* 17) (vec.range 0 64)) (vec.map index (s.to-vec remaining))))
(check "all set lookups" (vec.all? (fn [i] (bool= (int= (mod i 17) 0) (s.contains? (pos i) remaining))) ids))
"#,
    );
    assert!(frames < 64, "ordered set used {frames} frames");
}

#[test]
fn heap_sort_and_merge() {
    let frames = run(
        "heap sort",
        "(import gneiss.heap as h) (import gneiss.ord as ord)",
        r#"
(define empty (h.empty ord.compare-int))
(define (scramble i) (mod (* 853 i) 2000))
(define (half start end) (h.from-vec ord.compare-int (vec.map scramble (vec.range start end))))
(define combined (h.merge (half 0 1000) (half 1000 2000)))
(define with-duplicate (h.push 0 combined))
"#,
        r#"
(check "empty heap" (h.is-empty? empty))
(check "empty pop" (opt.is-none? (h.pop empty)))
(check "empty peek" (opt.is-none? (h.peek empty)))
(check "merge size" (int= 2000 (h.len combined)))
(check "pop duplicate" (match (h.pop with-duplicate)
    [(Some (Pair v rest)) (if (int= v 0) (int= 0 (opt.unwrap-or -1 (h.peek rest))) false)]
    [None false]))
(check "heap sort" (same-vec? int= (vec.range 0 2000) (h.to-sorted-vec combined)))
(check "singleton pop" (match (h.pop (h.singleton ord.compare-int 7))
    [(Some (Pair v rest)) (if (int= v 7) (int= 0 (h.len rest)) false)]
    [None false]))
"#,
    );
    assert!(frames < 64, "heap sort used {frames} frames");
}

#[test]
fn dijkstra_relaxes_weighted_edges_and_skips_stale_routes() {
    run(
        "Dijkstra",
        "(import gneiss.map as m) (import gneiss.set as s)
        (import gneiss.heap as h) (import gneiss.ord as ord)",
        &format!(
            "{POSITIONS}\n{}",
            r#"
(define-record Route [cost : Int] [destination : Pos])
(define compare-route
  (ord.then (ord.by route-cost ord.compare-int) (ord.by route-destination compare-pos)))
(define a (Pos 0 0))
(define b (Pos 0 1))
(define c (Pos 1 0))
(define d (Pos 1 1))
(define e (Pos 2 0))
(define graph (m.from-entries compare-pos
  [(Pair a [(Route 9 b) (Route 2 c) (Route 2 d)])
   (Pair c [(Route 1 b) (Route 8 e)])
   (Pair d [(Route 0 c) (Route 6 e)])
   (Pair b [(Route 1 e) (Route 9 a)])]))
(define (relax cost state edge)
  (let [(Pair distances pending) state
        dest (route-destination edge)
        candidate (+ cost (route-cost edge))]
    (if (opt.unwrap-or true (opt.map (int< candidate) (m.get dest distances)))
      (Pair (m.insert dest candidate distances) (h.push (Route candidate dest) pending))
      state)))
(define (visit distances settled pending)
  (match (h.pop pending)
    [None distances]
    [(Some (Pair route rest))
      (let [vertex (route-destination route)]
        (if (s.contains? vertex settled)
          (visit distances settled rest)
          (let [(Pair next-distances next-pending)
                (vec.fold (relax (route-cost route)) (Pair distances rest) (m.get-or [] vertex graph))]
            (visit next-distances (s.insert vertex settled) next-pending))))]))
(define distances (visit (m.singleton compare-pos a 0) (s.empty compare-pos)
                         (h.singleton compare-route (Route 0 a))))
"#
        ),
        r#"
(check "priority tie breaks by destination" (let [queue (h.from-vec compare-route [(Route 2 d) (Route 2 c)])]
   (match (h.peek queue)
     [(Some first) (ord.is-eq? (compare-pos (route-destination first) c))]
     [None false])))
(check "distances from source" (same-vec? int= [0 3 2 2 4]
    (vec.map (fn [k] (m.get-or -1 k distances)) [a b c d e])))
(check "unreachable" (not (m.contains? (Pos 9 9) distances)))
"#,
    );
}

#[test]
fn collection_contents_and_updaters_are_private() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    for (module, item) in [
        ("queue", "Contents"),
        ("queue", "queue-with-size"),
        ("queue", "queue-with-front"),
        ("heap", "Contents"),
        ("heap", "heap-with-cmp"),
        ("heap", "heap-with-size"),
        ("map", "Members"),
        ("vec", "Buckets"),
        ("str", "Chunks"),
        ("str", "NoChunks"),
    ] {
        let source =
            format!("(module test)\n(import gneiss.{module} [{item}])\n(define main (fn [_] 0))");
        let input = TestFile(std::env::temp_dir().join(format!(
            "gneiss-private-containers-{}-{}.gneiss",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        fs::write(&input.0, &source).unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib");
        let diagnostic = resolve::load_with_roots(&input.0, &[root]).unwrap_err();
        assert!(
            diagnostic
                .message
                .contains(&format!("item {item} is not exported")),
            "{module}.{item}: {diagnostic}"
        );
        let start = source.find("(import").unwrap();
        let end = source[start..].find(')').unwrap() + start + 1;
        assert_eq!(diagnostic.span, gneiss::span::Span::new(0, start, end));
    }
}

#[test]
fn collection_wrappers_reject_forged_payloads() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    for (module, expression, argument) in [
        ("queue", "(c.Queue list.Nil list.Nil 7)", "list.Nil"),
        ("heap", "(c.Heap ord.compare-int)", "ord.compare-int"),
        ("map", "(c.Map ord.compare-int)", "ord.compare-int"),
        ("vec", "(c.VecBuilder list.Nil)", "list.Nil"),
        ("str", "(c.StrBuilder 7)", "7"),
    ] {
        let source = format!("(module test)\n(import gneiss.{module} as c)\n(import gneiss.list as list)\n(import gneiss.ord as ord)\n(define forged {expression})");
        let input = TestFile(std::env::temp_dir().join(format!(
            "gneiss-forged-containers-{}-{}.gneiss",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        fs::write(&input.0, &source).unwrap();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib");
        let resolved = resolve::load_with_roots(&input.0, &[root]).unwrap();
        let diagnostic = infer::infer(&resolved).unwrap_err();
        assert!(
            diagnostic
                .message
                .contains("has the wrong type: expected `Contents"),
            "{module}: {diagnostic}"
        );
        let start = source.find(expression).unwrap() + expression.find(argument).unwrap();
        assert_eq!(
            diagnostic.span,
            gneiss::span::Span::new(0, start, start + argument.len()),
            "{module}: {diagnostic}"
        );
    }
}

#[test]
fn generic_subset_stops_before_later_comparisons() {
    run(
        "subset short circuit",
        "(import gneiss.set as s) (import gneiss.ord as ord)",
        r#"
(define (compare a b)
  (if (int= a 9) (panic "comparison after missing member") (ord.compare-int a b)))
(define superset (s.from-vec compare [2 3]))
(define candidate (s.from-vec ord.compare-int [1 9]))
"#,
        r#"(check "stop at missing first key" (not (s.is-subset? superset candidate)))"#,
    );
}
