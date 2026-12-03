# Phase A Contract: Memory Hardening, VM Optimization, Cleanup & Immutable `Bytes`

This contract specifies **Phase A** — hardening the Gneiss runtime for long-running servers, tuning bytecode VM performance, cleaning up Stage 7 rough edges, and adding formally verified, sub-binary-leak-safe **`Bytes`** + native byte-scanning primitives via Lean 4 VDD.

---

## 0. Non-Negotiable Constraints

1. **`#![forbid(unsafe_code)]`** across the entire Rust crate.
2. **Formal Verification Discipline (`formal/`):**
   - Slice A1 adds a standalone Lean 4 heap-accounting & slab-shrinking model (`formal/GneissCore/HeapSpec.lean`) verified with **0 `sorry`** and **0 custom axioms** before implementing the exact algorithm in `src/vm/heap.rs`.
   - Slice A2 (`src/vm/` bytecode optimization) makes **zero** changes to `src/core/`, `src/vm/prims.rs`, `src/syntax/`, `src/resolve.rs`, `src/types/`, or `formal/`.
   - Slice A3 formalizes `PrimType.bytes`, `Val.bytes`, all 15 new primitives, and the `BytesView` anti-leak invariant in `formal/GneissCore/` **first** (`A3-Lean`, 0 `sorry`, 0 custom axioms), then implements Rust + compiler + `stdlib/gneiss/bytes.gneiss` + `tests/formal_parity.rs` (`A3-Impl`).
3. **Stage 0 Bootstrap Compatibility:** `compiler/gneiss/compiler/*.gneiss`, `tools/gneiss/*.gneiss`, and Stage 0 `stdlib/gneiss/*.gneiss` (including `stdlib/gneiss/bytes.gneiss`) remain strictly Stage 0 Gneiss so `tests/bootstrap.rs` stays byte-identical.
4. **Baseline files untouched:** Leave `examples/basic.gneiss`, `README.md`, and `examples/day01.gneiss` untouched.

---

## 1. Slice A1 — Long-Running Memory Hardening, `HeapSpec.lean` & Stage 7 Cleanup

### 1.1 Lean 4 Heap Model (`formal/GneissCore/HeapSpec.lean`)
Before editing `src/vm/heap.rs`, model the handle-indexed slab heap (`slots : Array (Option Obj)`, `free : List Nat`, `generations : Array Nat`, `liveBytes : Nat`) in Lean 4 and prove (0 `sorry`, 0 custom axioms, registered in `formal/GneissCore/Audit.lean`):
1. **Free-list well-formedness:** Across `alloc`, `collect`, and `trimTrailing`, every index `i ∈ free` satisfies `i < slots.size`, `slots[i]? = some none`, and `free.Nodup` (zero stale trimmed indices in `free`!).
2. **Exact byte accounting:** `liveBytes` ALWAYS equals the exact sum of `objBytes` over all `some obj` slots in `slots` after `alloc`, `collect`, and `trimTrailing`.
3. **Reachable preservation:** Every reachable live handle `(id, gen, obj)` retains its exact index, generation, and object across `collect` + `trimTrailing`.

### 1.2 Rust Memory Hardening (`src/vm/heap.rs`, `src/vm/vm.rs`, `src/vm/host_io.rs`, `src/main.rs`)
1. **Exact `live_bytes` accounting & dual GC trigger:**
   - Implement `Object::approx_bytes(&self) -> usize` (exact heap payload + wrapper size for `String`, `Vector`, `Adt`, `Closure`, `Ctor`, `Prim`, `IntMap`, `StrMap`, and slot overhead) and track `live_bytes` + `peak_live_bytes` on `Heap` following `HeapSpec.lean`.
   - A persistent map wrapper points to a tree of shared AVL allocations. The slab represents each distinct node as a private backing slot and charges its node, reference counters, and owned string-key capacity once. A path copy adds slots only for new nodes. Backing slots participate in byte accounting and tracing. User-visible handles and live-object counts continue to describe Gneiss values. The byte measure excludes allocator and lookup-table bookkeeping, unused slab capacity and transient collector buffers.
   - In `Vm::execute`, trigger GC when **either**:
     - `self.heap.live() > self.gc_threshold` (`(live * 2).max(1024)`), **or**
     - `self.heap.live_bytes() > self.gc_byte_threshold` (`(live_bytes * 2).max(2 * 1024 * 1024)` — 2 MiB floor).
2. **Heap slab high-water trimming (`Heap::trim_trailing`):**
   - After sweeping in `Heap::collect`, pop trailing `None` entries from `slots` and `generations`, rebuild/filter `free` so every free index `< slots.len()`, and shrink `slots`/`generations`/`free` capacity when `slots.capacity() > (slots.len() * 4).max(1024)`.
3. **Zero unbounded `Vm.stdout` / `Vm.stderr` buffering in production CLI runs:**
   - Add `StdHostIo::streaming()` (or `StreamingStdHostIo`) with `capture_in_vm_buffer() -> false` and use it in `src/main.rs` (`gneiss run` / `gneiss run-core`), so long-running Gneiss programs/servers printing millions of lines never accumulate gigabytes inside `Vm.stdout`/`Vm.stderr`.
   - Keep `StdHostIo::default()` (`capture_in_vm_buffer() == true`) for unit/integration tests that inspect `vm.stdout`, alongside `LiveHostIo` and `SandboxHostIo`.

### 1.3 Stage 7 Rough-Edge Cleanup (`harness/`, `src/live/`)
1. **Self-describing tool params & `Result`-typed invocation (`harness/gneiss/harness/tools.gneiss`):**
   - Upgrade `tools.gneiss` hooks:
     - `tool-descriptions : Unit -> [Pair String (Pair String [Pair String (Pair String String)])]` (or a clean exported `ToolMeta` / `registry.ToolParam` spec so custom live tools declare `(name, doc, [params])` cleanly in `list-tools`!).
     - `invoke : String -> [String] -> Result String String` so invalid tool arguments return structured wire `(err tool-error "...")` instead of `(ok "error...")` or panicking.
   - Update `harness/gneiss/harness/session.gneiss`, `harness/gneiss/harness/main.gneiss`, and `tests/stage7_self_mod.rs` accordingly.
2. **Fast single-module harness recompilation with added stdlib imports & private helpers (`src/live/harness_module.rs`, `harness/gneiss/harness/session.gneiss`):**
   - Allow the fast single-module compilation path whenever a harness module's **exported** surface (`export` list + exported `decl` signatures + exported types/macros) is unchanged — even if the edit adds new `(import ...)`s of already-loaded sysroot/harness modules or private helper `define`s!
   - Fall back to full-harness recompilation only when exports, macros, or nominal types change.

### 1.4 Slice A1 Acceptance Tests
- `cd formal && lake build`: `HeapSpec.lean` compiles with 0 `sorry` and 0 custom axioms in `Audit.lean`.
- Memory tests (`tests/gc.rs` or `src/vm/heap.rs`):
  1. Allocating 120 × 1 MiB strings in a Gneiss loop triggers byte-threshold GC and keeps `peak_live_bytes` strictly bounded (< 16 MiB).
  2. Allocating a 150,000-object burst, dropping it, and collecting shrinks `slots.len()` and `slots.capacity()` back near baseline.
  3. Printing 20,000 lines under `StreamingStdHostIo` keeps `vm.stdout` empty (`len == 0`).
- Stage 7 cleanup test (`tests/stage7_self_mod.rs`):
  1. Live-editing `gneiss.harness.tools` with a **new `(import gneiss.str as str)`**, private helper `define`, typed `ToolParam`s, and `Result` error return compiles on the **fast single-module path** (no full-harness recompile!), exposes the param schema in `list-tools`, returns `(ok ...)` on valid input, and returns `(err tool-error ...)` on invalid input!

---

## 2. Slice A2 — Bytecode VM Performance Sprint (`src/vm/` Only)

Zero changes to `src/core/`, `src/vm/prims.rs`, `src/syntax/`, `src/resolve.rs`, `src/types/`, or `formal/`.

1. **Direct Self-Tail-Call → `JumpLoop` Lowering (`src/vm/compile.rs`, `src/vm/bytecode.rs`, `src/vm/vm.rs`):**
   - Saturated tail calls to the currently compiling function (both top-level recursive `DefId` and single-function `LetRec` loops) compile to `JumpLoop { arity, target }` which updates parameter locals in place, clears temporaries, decrements `fuel`, checks `cancel` and GC thresholds, and jumps to `target` without `GenTable` lookup or `CallFrame` pop/push.
   - Preserves exact live-mode semantics (`evaluation_generation` is immutable within a single `Vm::call`).
2. **Inline Fast-Path Opcodes:**
   - Specialize hot saturated primitives directly in `execute()` (bypassing `CallPrim` + `mem::take(&mut self.stack)` + `PrimId` dispatch) while preserving **exact** overflow/div-by-zero/OOB trap messages and spans:
     - `AddInt`, `SubInt`, `MulInt`, `DivInt`, `ModInt`
     - `EqInt`, `LtInt`, `LeInt`, `GtInt`, `GeInt`, `NotBool`
     - `VecGet`, `VecLen`, `StrByteAt`, `StrByteLen`
3. **Tight `execute()` Inner Loop:**
   - Cache active chunk's `&[Instruction]` slice and local `ip: usize` across straight-line ops; sync `ip` back to `CallFrame` on calls, traps, GC, and returns.
   - Check `fuel`/`cancel` on calls and backward jumps (loop headers) rather than every `Push`/`LoadLocal` (preserving strict fuel termination and `cancel` responsiveness on all loops and recursions!).
4. **Release Benchmark Verification (`docs/testing.md`):**
   - Measure before vs. after on our 10-workload release benchmark suite and record the speedups in `docs/testing.md` (target: ≥ 2.5× speedup on tight loops & Collatz with zero regressions in RSS or any test!).

---

## 3. Slice A3 — Immutable `Bytes` Foundation via Lean 4 VDD (`A3-Lean` → `A3-Impl`)

### 3.1 Runtime Representation & Anti-Leak Sub-Binary Policy
- `Object::Bytes { buf: Arc<[u8]>, start: usize, len: usize }`
- **Sub-binary retention protection on `bytes-slice start end b`:**
  - Validate `0 <= start <= end <= len` (otherwise trap `"bytes index out of bounds"` with call span).
  - Let `slice_len = end - start`.
  - If `slice_len == 0`: return canonical shared empty `Bytes`.
  - If `slice_len <= 256` **or** (`buf.len() > 4096 && slice_len * 8 < buf.len()`): copy `buf[start..end]` into a fresh tight `Arc<[u8]>` so small slices of large buffers **never** pin the parent buffer!
  - Otherwise: return an $O(1)$ zero-copy `Arc::clone(&buf)` view with `(start + slice_start, slice_len)`.
- `bytes-compact : Bytes -> Bytes`: if `buf.len() == len && start == 0`, return `b` unchanged; otherwise copy into a tight `Arc<[u8]>`.

### 3.2 Primitive Signatures (Formalized First in `formal/GneissCore/`)
Zero surface syntax changes (`Bytes` is a built-in `PrimType`, just like `String`):

| Primitive | Type Signature | Behavior / Traps |
| --- | --- | --- |
| `bytes-singleton` | `Int -> Bytes` | Produces one octet for integers 0 through 255 inclusive. Other integers trap with `byte out of range` at the call span. |
| `bytes-from-str` | `String -> Bytes` | UTF-8 bytes of string |
| `bytes-to-str` | `Bytes -> Result String String` | Strict UTF-8 decode (`Ok s` or `Err msg`) |
| `bytes-len` | `Bytes -> Int` | Byte length `>= 0` |
| `bytes-get` | `Int -> Bytes -> Int` | Unsigned byte `0..=255`; traps OOB |
| `bytes-slice` | `Int -> Int -> Bytes -> Bytes` | `[start, end)` view with anti-leak compaction; traps invalid bounds |
| `bytes-concat` | `Bytes -> Bytes -> Bytes` | Concatenates two byte buffers |
| `bytes-concat-many` | `[Bytes] -> Bytes` | Single-allocation concatenation of vector of `Bytes` |
| `bytes-eq` | `Bytes -> Bytes -> Bool` | Byte-for-byte equality |
| `bytes-index-of-byte` | `Int -> Int -> Bytes -> Option Int` | `(byte, start, b)`: `byte` in `0..=255` (traps outside `0..=255`), `start` in `0..=len` (traps OOB); returns absolute index or `None` |
| `bytes-index-of` | `Bytes -> Int -> Bytes -> Option Int` | `(needle, start, haystack)`: `start` in `0..=len` (traps OOB); empty needle matches `Some start` |
| `bytes-compact` | `Bytes -> Bytes` | Detaches view into tight backing buffer (`backing_len == len`) |
| `str-index-of-byte` | `Int -> Int -> String -> Option Int` | `(byte, start, s)`: `byte` in `0..=255` (traps outside), `start` in `0..=byte_len` (traps OOB); returns byte offset or `None` |
| `io-read-bytes` | `String -> Result String Bytes` | Binary file read (`SandboxHostIo` traps) |
| `io-write-bytes` | `String -> Bytes -> Result String Unit` | Binary file write (`SandboxHostIo` traps) |

### 3.3 Lean 4 Proof Obligations (`A3-Lean`)
- Extend `formal/GneissCore/{Syntax,Primitives,Verifier,Semantics,Soundness,LiveUpdate,Audit}.lean` with `PrimType.bytes`, `Val.bytes`, and all 15 primitives.
- Add `formal/GneissCore/BytesView.lean` proving:
  1. `viewBytes (slice b start end) == (viewBytes b).extract start end`
  2. Small-slice / `compact` post-condition: `backing.size == len` (anti-leak guarantee!)
- Prove `primStep_preservation`, `primStep_progress`, `verifyExpr_sound`, `type_safety`, `live_update_preservation` with **0 `sorry`** and **0 custom axioms**.

### 3.4 Pure Gneiss `stdlib/gneiss/bytes.gneiss` & `str.gneiss` Upgrade (`A3-Impl`)
- `stdlib/gneiss/bytes.gneiss` (Stage 0 Gneiss, exported cleanly):
  - Core ops: `empty`, `is-empty?`, `len`, `get`, `get-opt`, `slice`, `compact`, `eq?`, `from-str`, `to-str`, `starts-with?`, `ends-with?`, `index-of-byte`, `index-of`, `split-byte`, `split-once`
  - `BytesBuilder`: `builder-empty`, `builder-push`, `builder-push-str`, `builder-push-byte`, `builder-finish` (uses `bytes-concat-many` for single-pass $O(N)$ assembly!)
  - Encodings & binary codecs: `hex-encode`, `hex-decode`, `base64-encode`, `base64-decode`, `u16-be`, `u32-be`, `u64-be`, `u16-le`, `u32-le`, `u64-le` (read/write helpers)
- Upgrade `stdlib/gneiss/str.gneiss` (`index-of-byte`, `split-lines`, `split-char`) to use `str-index-of-byte` and re-benchmark `5d. File read + str.split-lines (200k)`.
- Update `tests/formal_parity.rs` to verify Rust ↔ Lean agreement on all 15 new primitives + `Bytes` Core IR serialization!

### 3.5 Pure byte construction

The pure constructor `bytes-singleton` makes every octet available in sandboxed
evaluation. For example, `hex-decode "ff"` produces the same one-byte buffer as
`bytes-singleton 255`. Both `bytes-singleton -1` and `bytes-singleton 256` trap.

`builder-push-byte` accepts the same range. Hex decoding accepts either letter
case. Base64 uses the standard RFC 4648 alphabet, requires padding in the last
quartet when applicable, and rejects nonzero unused bits. Both decoders return
`Err` for malformed input. The `from-u16-*` and `from-u32-*` writers encode the
low 16 or 32 bits. The `from-u64-*` writers preserve all 64 bits, including
the sign bit.
