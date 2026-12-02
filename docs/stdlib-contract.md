# Gneiss Standard Library Extension Contract

This contract specifies the general-purpose standard library extensions under `stdlib/gneiss/` designed for real-world algorithmic problem solving (e.g. Advent of Code) without adding VM primitives or language features.

All modules MUST obey:
- **Gneiss conventions:** curried, **data-last**, explicit `(export ...)`, explicit `(decl ...)` on every exported binding, formatted canonically (`gneiss.fmt-cli --check`).
- **VM cost model (`AGENTS.md` §2):** zero hidden $O(N^2)$ `vec-slice`/`vec-concat`/`str-slice-bytes` loops, zero per-call constant allocations, tail-recursive loops (bounded call stack), $O(\log N)$ map/set/heap operations, and $O(N \log N)$ builders/sorting.
- **Corpus completeness:** every new `stdlib/gneiss/<mod>.gneiss` MUST be registered in `tests/stage3_compiler.rs` (`stdlib_differentials!`) and `tests/stage3_resolve.rs` (`entries!`).

**Explicit non-goals:** No `gneiss.grid` module (left to users), no new VM primitives, no typeclasses or macros.

---

## 1. Module Dependency Graph (Strictly Acyclic)

```text
Layer 0 (primitives only):
  gneiss.option, gneiss.result, gneiss.list, gneiss.char, gneiss.ord, gneiss.int, gneiss.pair

Layer 1 (depends on Layer 0):
  gneiss.vec       (option, list, ord)
  gneiss.queue     (option, list)
  gneiss.int-map   (option, vec)
  gneiss.str-map   (option, vec)
  gneiss.int-set   (option, vec, int-map)
  gneiss.str-set   (option, vec, str-map)
  gneiss.map       (ord, option, vec)
  gneiss.set       (ord, option, vec, map)
  gneiss.heap      (ord, option, vec)

Layer 2 (depends on Layer 0–1):
  gneiss.str       (option, char, vec)
  gneiss.span      (option, vec, str)
  gneiss.reader, gneiss.fmt, gneiss.fmt-cli
```

---

## 2. Core Foundations (`stdlib-core` slice)

### 2.1 `gneiss.ord` (`stdlib/gneiss/ord.gneiss`) — *pre-landed on `main`*
- `(define-type Ordering Lt Eq Gt)`
- `compare-int : Int -> Int -> Ordering`
- `compare-str : String -> String -> Ordering`
- `compare-char : Char -> Char -> Ordering`
- `compare-bool : Bool -> Bool -> Ordering`
- `reverse : (a -> a -> Ordering) -> a -> a -> Ordering`
- `by : (a -> b) -> (b -> b -> Ordering) -> a -> a -> Ordering`
- `then : (a -> a -> Ordering) -> (a -> a -> Ordering) -> a -> a -> Ordering`
- `is-lt?`, `is-eq?`, `is-gt? : Ordering -> Bool`

### 2.2 `gneiss.int` (`stdlib/gneiss/int.gneiss`)
- `abs : Int -> Int` (traps on `i64::MIN` overflow)
- `min : Int -> Int -> Int`
- `max : Int -> Int -> Int`
- `clamp : Int -> Int -> Int -> Int` (`clamp lo hi x`)
- `signum : Int -> Int` (`-1`, `0`, `1`)
- `even? : Int -> Bool`
- `odd? : Int -> Bool`
- `div-euclid : Int -> Int -> Int` and `mod-euclid : Int -> Int -> Int` (data-last `(div-euclid d x)` and `(mod-euclid d x)` forming a true Euclidean pair matching Rust `i64::div_euclid`/`rem_euclid`: `d * q + r == x` with `0 <= r < |d|` for all non-zero `d`, including negative `d`; traps on `d = 0` or `i64::MIN / -1`)
- `gcd : Int -> Int -> Int` (non-negative; handles negatives and `0`, trapping on unrepresentable `i64::MIN` magnitude such as `gcd MIN 0` or `gcd MIN MIN`)
- `lcm : Int -> Int -> Int` (non-negative; returns `0` if either arg is `0`)
- `pow : Int -> Int -> Int` (`(pow exp base)` -> `base^exp` for `exp >= 0` in $O(\log \text{exp})$ binary exponentiation; traps cleanly on negative `exp`)
- `parse : String -> Option Int` (wrapper over `str->int`)
- `to-string : Int -> String` (wrapper over `int->str`)

### 2.3 `gneiss.pair` (`stdlib/gneiss/pair.gneiss`)
- `make : a -> b -> Pair a b`
- `first : Pair a b -> a`
- `second : Pair a b -> b`
- `swap : Pair a b -> Pair b a`
- `map-first : (a -> c) -> Pair a b -> Pair c b`
- `map-second : (b -> c) -> Pair a b -> Pair a c`
- `both : (a -> c) -> (b -> d) -> Pair a b -> Pair c d`

### 2.4 `gneiss.str` Extensions (`stdlib/gneiss/str.gneiss`)
Preserve all existing exports; add:
- `chars : String -> [Char]`
- `from-chars : [Char] -> String`
- `trim-start : String -> String`
- `trim-end : String -> String`
- `strip-prefix : String -> String -> Option String`
- `strip-suffix : String -> String -> Option String`
- `index-of : String -> String -> Option Int` (byte offset of first occurrence of `needle` in `haystack`)
- `contains? : String -> String -> Bool`
- `split : String -> String -> [String]` (empty separator returns per-char strings or single-element; non-empty splits on exact substring occurrences, e.g. `","` or `"\n\n"`)
- `split-char : Char -> String -> [String]`
- `split-once : String -> String -> Option (Pair String String)`
- `split-whitespace : String -> [String]` (splits on ASCII whitespace runs, omitting empty tokens)
- `replace : String -> String -> String -> String` (`replace from to s` — single-pass with `StrBuilder`)
- `parse-ints : String -> [Int]` (extracts all signed base-10 integers from arbitrary text, e.g. `"x=2, y=-18"` -> `[2 -18]`; ignores lone `-` not followed by a digit; skips out-of-range integers safely or returns all valid `i64`s)

### 2.5 `gneiss.vec` Extensions (`stdlib/gneiss/vec.gneiss`)
Preserve all existing exports; add:
- `sort-by : (a -> a -> ord.Ordering) -> [a] -> [a]` (stable $O(N \log N)$ bottom-up or top-down merge sort using index bounds + `VecBuilder`, never quadratic)
- `sort-ints : [Int] -> [Int]`
- `sort-strs : [String] -> [String]`
- `binary-search-by : (a -> ord.Ordering) -> [a] -> Option Int` ($O(\log N)$; comparator returns `Lt` when elem < target, `Eq` on match, `Gt` when elem > target)
- `find-index : (a -> Bool) -> [a] -> Option Int`
- `contains-by? : (a -> a -> Bool) -> a -> [a] -> Bool`
- `take : Int -> [a] -> [a]`
- `drop : Int -> [a] -> [a]`
- `take-while : (a -> Bool) -> [a] -> [a]`
- `drop-while : (a -> Bool) -> [a] -> [a]`
- `chunks : Int -> [a] -> [[a]]` (non-empty chunks of size `n > 0`; `n <= 0` returns `[]`)
- `windows : Int -> [a] -> [[a]]` (sliding windows of size `n > 0`; returns `[]` if `n <= 0` or `n > len`)
- `zip-with : (a -> b -> c) -> [a] -> [b] -> [c]`
- `enumerate : [a] -> [Pair Int a]`
- `count : (a -> Bool) -> [a] -> Int`
- `partition : (a -> Bool) -> [a] -> Pair [a] [a]`
- `min-by : (a -> a -> ord.Ordering) -> [a] -> Option a`
- `max-by : (a -> a -> ord.Ordering) -> [a] -> Option a`
- `sum : [Int] -> Int`
- `product : [Int] -> Int`
- `scan : (b -> a -> b) -> b -> [a] -> [b]` (returns intermediate accumulator values including initial `b`, length `len + 1`)
- `transpose : [[a]] -> [[a]]` (rectangular matrix transpose; handles empty cleanly)
- `unique-ints : [Int] -> [Int]` (preserves first-seen order in $O(N \log N)$ using `IntMap`)
- `unique-strs : [String] -> [String]` (preserves first-seen order in $O(N \log N)$ using `StrMap`)
- `set : Int -> a -> [a] -> [a]` (returns updated copy if in bounds; traps cleanly or matches `vec-get` bounds)
- `update : Int -> (a -> a) -> [a] -> [a]`

---

## 3. Containers & Algorithms (`stdlib-containers` slice)

### 3.1 Native-Backed Maps: `gneiss.int-map` & `gneiss.str-map`
Thin ergonomic modules over the native persistent AVL primitives (`IntMap v` / `StrMap v`):
- `empty`, `singleton`, `from-entries`, `entries`, `keys`, `values`, `len` ($O(1)$ via `int-map-len`/`str-map-len`), `is-empty?` ($O(1)$)
- `contains?`, `get`, `get-or`, `insert`, `remove`
- `update : Key -> (Option v -> Option v) -> Map v -> Map v`
- `insert-with : (v -> v -> v) -> Key -> v -> Map v -> Map v`
- `map-values : (v -> w) -> Map v -> Map w`
- `filter : (Key -> v -> Bool) -> Map v -> Map v`
- `fold : (b -> Key -> v -> b) -> b -> Map v -> b`
- `union-with : (v -> v -> v) -> Map v -> Map v -> Map v`

### 3.2 Native-Backed Sets: `gneiss.int-set` & `gneiss.str-set`
Opaque record wrappers (`IntSet` / `StrSet`, sealing internal state in a private `Contents` record) over `IntMap Unit` / `StrMap Unit`:
- `empty`, `singleton`, `from-vec`, `to-vec`, `len`, `is-empty?`
- `contains?`, `insert`, `remove`
- `union`, `intersection`, `difference`, `is-subset?`
- `fold`, `filter`

### 3.3 Generic FIFO Queue: `gneiss.queue` (`Queue a`)
Sealed wrapper (private `Contents` record) around an Okasaki two-list queue (`List a` front + `List a` reversed back + cached `size : Int`), amortized $O(1)$ along linear single-threaded consumption (persistent branching on a single retained pre-reversal queue repeats the $O(N)$ reversal per branch):
- `empty : Queue a`
- `singleton : a -> Queue a`
- `is-empty? : Queue a -> Bool`
- `len : Queue a -> Int` ($O(1)$)
- `push : a -> Queue a -> Queue a` ($O(1)$)
- `push-all : [a] -> Queue a -> Queue a`
- `pop : Queue a -> Option (Pair a (Queue a))` (amortized $O(1)$ for linear use)
- `peek : Queue a -> Option a`
- `from-vec : [a] -> Queue a`
- `to-vec : Queue a -> [a]`

### 3.4 Generic Ordered Map: `gneiss.map` (`Map k v`)
Sealed wrapper (private `Contents` record pairing comparator and tree) around a purely functional height-balanced AVL tree carrying its comparator `cmp : k -> k -> ord.Ordering` and cached `size : Int` (likewise `gneiss.heap.Heap`, `gneiss.vec.VecBuilder`, and `gneiss.str.StrBuilder` seal their internal invariants in private `Contents` types so external callers cannot forge inconsistent states):
- `empty : (k -> k -> ord.Ordering) -> Map k v`
- `singleton : (k -> k -> ord.Ordering) -> k -> v -> Map k v`
- `from-entries : (k -> k -> ord.Ordering) -> [Pair k v] -> Map k v`
- `len : Map k v -> Int` ($O(1)$)
- `is-empty? : Map k v -> Bool`
- `contains? : k -> Map k v -> Bool` ($O(\log N)$)
- `get : k -> Map k v -> Option v` ($O(\log N)$)
- `get-or : v -> k -> Map k v -> v`
- `insert : k -> v -> Map k v -> Map k v` ($O(\log N)$)
- `remove : k -> Map k v -> Map k v` ($O(\log N)$)
- `update : k -> (Option v -> Option v) -> Map k v -> Map k v`
- `insert-with : (v -> v -> v) -> k -> v -> Map k v -> Map k v`
- `entries : Map k v -> [Pair k v]` (sorted ascending in $O(N)$)
- `keys : Map k v -> [k]`
- `values : Map k v -> [v]`
- `min-entry : Map k v -> Option (Pair k v)` ($O(\log N)$)
- `max-entry : Map k v -> Option (Pair k v)` ($O(\log N)$)
- `map-values : (v -> w) -> Map k v -> Map k w`
- `filter : (k -> v -> Bool) -> Map k v -> Map k v`
- `fold : (b -> k -> v -> b) -> b -> Map k v -> b`
- `union-with : (v -> v -> v) -> Map k v -> Map k v -> Map k v`

### 3.5 Generic Ordered Set: `gneiss.set` (`Set a`)
Opaque wrapper over `gneiss.map.Map a Unit`:
- `empty : (a -> a -> ord.Ordering) -> Set a`
- `singleton : (a -> a -> ord.Ordering) -> a -> Set a`
- `from-vec : (a -> a -> ord.Ordering) -> [a] -> Set a`
- `to-vec : Set a -> [a]` (sorted ascending)
- `len : Set a -> Int` ($O(1)$)
- `is-empty? : Set a -> Bool`
- `contains? : a -> Set a -> Bool`
- `insert : a -> Set a -> Set a`
- `remove : a -> Set a -> Set a`
- `min : Set a -> Option a`
- `max : Set a -> Option a`
- `union : Set a -> Set a -> Set a`
- `intersection : Set a -> Set a -> Set a`
- `difference : Set a -> Set a -> Set a`
- `is-subset? : Set a -> Set a -> Bool`
- `fold : (b -> a -> b) -> b -> Set a -> b`
- `filter : (a -> Bool) -> Set a -> Set a`

### 3.6 Generic Priority Queue / Min-Heap: `gneiss.heap` (`Heap a`)
Purely functional leftist or pairing min-heap carrying `cmp : a -> a -> ord.Ordering` and cached `size : Int`:
- `empty : (a -> a -> ord.Ordering) -> Heap a`
- `singleton : (a -> a -> ord.Ordering) -> a -> Heap a`
- `from-vec : (a -> a -> ord.Ordering) -> [a] -> Heap a`
- `is-empty? : Heap a -> Bool`
- `len : Heap a -> Int` ($O(1)$)
- `peek : Heap a -> Option a` ($O(1)$)
- `push : a -> Heap a -> Heap a` ($O(\log N)$ or $O(1)$ amortized)
- `pop : Heap a -> Option (Pair a (Heap a))` ($O(\log N)$)
- `merge : Heap a -> Heap a -> Heap a` ($O(\log N)$)
- `to-sorted-vec : Heap a -> [a]` ($O(N \log N)$)

---

## 4. Acceptance & Scale Criteria

- **All new/modified `stdlib/gneiss/*.gneiss` files** pass `gneiss.fmt-cli --check`, `s3_p4_stdlib_*` differential compiler tests, and `stage3_resolve` library entry tests.
- **Core tests (`tests/stdlib_core.rs`):** unit & edge-case coverage for `ord`, `int` (including negative `mod-euclid`/`div-euclid`, `gcd`/`lcm` with 0 & negatives, `pow`), `pair`, `str` (`split`, `split-whitespace`, `split-once`, `replace`, `parse-ints` on messy AoC lines), and `vec` (stability & scale of `sort-by` on 2,000+ elements, `binary-search-by`, `windows`/`chunks`, `transpose`, `scan`, `unique-ints`).
- **Container tests (`tests/stdlib_containers.rs`):** unit, invariant, and scale tests for `int-map`, `str-map`, `int-set`, `str-set`, `queue` (5,000 push/pop FIFO), `map`/`set` (1,000+ inserts/deletes with custom record keys verifying sorted order & balance), `heap` (2,000 elements heap-sort + Dijkstra shortest-path end-to-end test on a weighted graph using custom record keys with `gneiss.map` + `gneiss.heap`!).
- Every single test MUST complete well under the 2s debug / 0.25s release budget.
