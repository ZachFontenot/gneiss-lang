# Phase 3 — Native AOT Backend, Perceus RC & Shared LIR Contract

This is the normative design for **Phase 3a** (sequential AOT native executables via Cranelift + Perceus RC/reuse + `crates/gneiss-rt`) and **Phase 3b** (parallel tracks: native M:N concurrency via stackful coroutines + JS ES-module backend). The [Core contract](core-contract.md), [concurrency contract](concurrency-contract.md), and [live contract](stage5-contract.md) remain authoritative: every compiled binary must match the bytecode VM bit-for-bit on observable output, exit codes, trap messages, and origin `Span`s.

No changes to the frozen Stage 0 seed (`src/syntax/`, `src/resolve.rs`, `src/types/`), Core IR (`src/core/ir.rs`), `core::verify`, or the live REPL/repair bytecode VM (`src/live/`, `src/vm/`).

---

## 1. Workspace & Trust Boundary

- **Main `gneiss` crate (`src/backend/`):** Keeps `[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`. All lowering (`Core -> LIR`), Perceus RC/reuse analysis, Cranelift `ObjectModule` emission, linker invocation, and JS emission are 100% safe Rust.
- **Native runtime crate (`crates/gneiss-rt/`):** Separate workspace member (`crate-type = ["staticlib", "rlib"]`) containing the thin `extern "C"` runtime ABI, RC allocator + reuse fast path, sequential/concurrent data structures, and (in Phase 3b) stackful coroutine context switching (`corosensei`). Every `unsafe` block in `crates/gneiss-rt` is isolated, documented, and verified under `cargo miri test -p gneiss-rt` (sequential) and ASan/LSan/TSan.
- **Differential oracle:** The bytecode VM (`src/vm/`) remains the semantic reference for differential testing of both native and JS backends.

---

## 2. CLI Surface & Phased Rollout

```text
gneiss build [--target native | js] [-o <output-path>]
             [--root <dir> | -I <dir>]... [--sysroot <dir>]
             [--no-stdlib] [--no-cache] [--frontend <seed|self-hosted>]
             <entry.gneiss>
```

- `--target` defaults to `native`. `-o` defaults to the entry module stem (or `<stem>.mjs` for `--target js`).
- **Phase 3a (Sequential Native AOT):** All **84 sequential primitives** (arithmetic/overflow, bitwise/shifts, UTF-8 `String`, `Bytes` with `BytesView` retention policy, `Vec` including all 8 higher-order `vec-*` callbacks, AVL `IntMap`/`StrMap`, legacy `io-*`), two-pass eager initialization, exact `Span` traps, and compiling/running the self-hosted Gneiss compiler and formatter natively.
- **Phase 3b (Parallel Tracks — startable once Slice 1 locks `LIR`):**
  - **Track 3b-Native:** All **34 concurrency/capability primitives** (`Switch`, `Fiber`, `Chan`, `select`, `Clock`, `Flow`, `Env`, `Fs`, `Net`, mocks) via `AtomicI32` RC + stackful coroutines (`corosensei`) + M:1/M:N scheduler (`--workers`), passing `CC-P1..P12`, `CC-N1..N11` and `CAP-1..4`.
  - **Track 3b-JS:** ES2022 module codegen directly from pre-Perceus `LirProgram` (host GC, checked 64-bit `BigInt` `Int` parity, tail-call trampoline).
    In Node/Bun, imported `main` has the same host I/O as direct execution
    (JS-P-IO: probe an existing file from both entry points). Only direct
    execution invokes `main` automatically. Import without `process` remains
    supported for programs that do not use host I/O.

---

## 3. Shared Lowered IR (`LIR`) — Slice 1

Pipeline:

```text
Verified CoreProgram (src/core/verify.rs)
   │
   ▼  Slice 1: Shared LIR Lowering (alpha-renamed ANF, uncurrying,
   │           cycle-free LetRec SharedEnv, PAP closure conversion,
   │           flat Case, tail markers, static SpanTable)
LirProgram (backend-neutral, NO RC ops yet)
   │
   ├──▶ [Track 3b-JS: ES2022 emitter — skips Perceus]
   │
   └──▶ Slice 2b: Perceus Pass (SCC borrow inference, backwards Inc/Dec,
                  trap-landing drops, safe Reset/Reuse, drop specialization)
           │
           ▼  Slice 4: Cranelift AOT (ObjectModule) + Linker → Binary + crates/gneiss-rt
```

Normative `LIR` invariants (enforced by `src/backend/verify.rs::verify_lir`):

1. **Globally unique binders per function (`LirVar(u32)`):** Lowering alpha-renames every `CoreExpr` binder (`Lam`, `Let`, `LetRec`, `Case` arm) so sibling `LocalId` reuse in Core IR never aliases in Perceus liveness or JS emission.
2. **Arity analysis & uncurrying:** Multi-argument `CoreExpr::Lam` chains lower to direct $n$-ary `LirFn` entries. Saturated known calls emit `CallDirect` / `TailCallDirect` with zero intermediate closure allocation. Partial application and over-application lower to explicit `MakePap` / `Apply` / `TailApply`.
3. **Cycle-free `LetRec` via `SharedEnv`:** Mutually recursive local `LetRec` groups lambda-lift to top-level `LirFn`s taking an implicit borrowed `env: LirVar` pointing to one `SharedEnv` holding **only external free variables $FV_{\text{ext}}$** — never sibling closure pointers. Recursive sibling calls pass `env` directly. Zero-capture functions use static immortal `PAP`s (`rc = 0`). The pure user heap is therefore a **strict DAG (zero RC cycles)**.
4. **Two-pass initialization manifest:** Mirrors `Vm::initialize` (`src/vm/vm.rs`): Pass 1 installs all top-level function slots; Pass 2 eagerly runs non-function initializers in DFS dependency post-order under the full runtime (preserving observable side effects and traps).
5. **Static `SpanTable`:** Deduplicated table mapping `SpanId(u32)` → `Span { file_id, start, end }` (plus source file paths for trap rendering). Fallible operations carry only a `u32` `SpanId`.
6. **Higher-order `vec-*` primitives:** Lowered cleanly in LIR or executed through a `gneiss_rt_apply` callback helper that propagates `TRAP_SENTINEL` and drops partial output collections on trap.

---

## 4. Perceus RC & In-Place Reuse — Slices 2a & 2b

### Slice 2a: Lean 4 Proof Gate (`formal/GneissCore/Perceus.lean`)

Before implementing `src/backend/perceus.rs`, model core `LIR` + Perceus RC/reuse in ~250–350 lines of zero-Mathlib Lean 4 (audited in `formal/GneissCore/Audit.lean`) and prove:

| Property | Audited theorem |
| --- | --- |
| Exact RC conservation (`cell.rc = live references`: no UAF, double-free, or leaks) | `storeWF_preserved` |
| Borrowed-param non-escape (including simultaneous `(Borrowed, Owned)` calls and closure captures) and `ReuseToken` linearity across `Case` arms | `borrowCheck_sound` |
| `Reset`/`Reuse` fires iff `rc == 1` (protecting `rc == 0` immortals) and preserves exact value/trap semantics | `reuse_unique_sound`, `rc_erasure_equivalence` |
| Zero leaked heap cells on **both normal and trap** termination (validating `trap_landing` drops) | `eval_no_leaks` |
| `SharedEnv` `LetRec` lifting is acyclic and semantically equivalent to `Semantics.recursiveEnv` | `letRec_acyclic`, `letRec_preserves_semantics` |

Do **not** formalize Cranelift CLIF lowering, Mach-O/ELF linking, or Rust C-ABI shims in Lean; those are gated by the Cranelift IR verifier, bytecode VM differential suite, Miri, and ASan/LSan/TSan.

### Slice 2b: Rust Perceus Pass (`src/backend/perceus.rs`)

1. **SCC borrow inference:** Fixed-point analysis marking each `LirFn` parameter `Owned` or `Borrowed` (primitives, constructors, selectors, and non-escaping projections default to `Borrowed`). Simultaneous `(Borrowed, Owned)` arguments at a call site (`f(x, x)`) `Inc` the owned copy before the call.
2. **Backwards `Inc` / `Dec` insertion:** Single backwards liveness pass inserting `Inc` before non-last uses and `Dec` immediately after last uses (including dropping unused pattern-bound fields on `Case` arm entry so uniqueness is restored immediately).
3. **Safe `Reset` / `Reuse` in-place allocation:**
   - Inside a `Case` arm on an owned scrutinee `s`, if a same-size-class constructor allocation occurs on that arm, emit `tok = Reset(s)` and `Reuse(tok, ctor, fields)` (with drop specialization when fields are overwritten).
   - **Trap-safety rule:** Sink `Reset(s)` below the last potentially-trapping operation preceding `Reuse(tok, ...)` so **no `ReuseToken` is ever live across a trap point**.
4. **Trap-landing drops:** Every non-tail potentially-trapping call/primitive links to a `trap_landing` block that emits exact `Dec` operations for every currently-live owned `LirVar` and returns `TRAP_SENTINEL`.

---

## 5. Native Value Representation, `crates/gneiss-rt` & Cranelift AOT — Slices 3 & 4

### 64-bit `RtVal` & 8-byte `RtHeader`

- **`RtVal` (`u64`):**
  - `0x0`: **`TRAP_SENTINEL`** (never a valid heap pointer or tagged scalar).
  - `v & 1 == 1`: **Immediate scalar (zero RC traffic)** — 62-bit signed `Int` (`-2^61..=2^61 - 1`, low bits `01`), and `Bool`, `Char`, `Unit`, and nullary ADT constructors (`None`, `Cancelled`, `ChanClosed`, etc., low bits `11`).
  - `v & 1 == 0` (non-null): 8-byte-aligned `*mut RtHeader` heap pointer. Integers outside `[-2^61, 2^61 - 1]` box transparently into `RtInt64 { hdr, val: i64 }` so full 64-bit `i64` checked overflow and bitwise semantics match the VM bit-for-bit; monomorphic arithmetic unboxes to raw `i64` inside basic blocks.
- **`RtHeader` (8 bytes, `#[repr(C)]`):**
  - `rc: i32` (Phase 3a sequential / `--workers=1`) or `AtomicI32` (Phase 3b M:N; `fetch_add(1, Relaxed)`, `fetch_sub(1, Release)` + `fence(Acquire)` on `1 -> 0`, `is_unique := load(Acquire) == 1`). `rc == 0` marks immortal static constants (`is_unique` ALWAYS checks `rc == 1`, never `<= 1`).
  - `size_class: u16`, `obj_fields: u8`, `tag: u8`.
- **Exact runtime parity:**
  - `Int` overflow (`"Int overflow"`), div/mod by zero (`"division by zero"`), shift count `0..64` (`"shift count out of range"`), vector/string/bytes bounds and UTF-8 boundary traps match `src/vm/runtime_prims.rs` verbatim.
  - `Bytes` enforces the exact `BytesView` slice retention thresholds (`len == 0`, `len <= 256`, `buf.len() > 4096 && len * 8 < buf.len()`) and `bytes-compact` identity return.
  - `IntMap`/`StrMap` AVL trees support Perceus in-place node reuse when `rc == 1`.

### Cranelift AOT (`src/backend/{cranelift,link}.rs`)

- **Required `ObjectModule` settings:**
  - `builder.unwind_info(!triple.binary_format_is_macho())` (Cranelift does not implement Mach-O compact unwind and panics if enabled on macOS).
  - `is_pic = "true"`, `use_colocated_libcalls = "false"`, `preserve_frame_pointers = "true"`, `per_function_section(true)`.
- **Calling conventions:**
  - All Gneiss functions use `CallConv::Tail` with register-only return (`RtVal`, no `sret`) and emit hardware `return_call` / `return_call_indirect` for tail calls (guaranteed $O(1)$ stack space on `aarch64` and `x86_64`).
  - All `extern "C"` `gneiss_rt_*` runtime calls use normal `call` under `isa.default_call_conv()` (never `return_call` across calling conventions).
  - Entry from C `main` goes through a thin C-ABI trampoline that initializes `RtCtx`, runs Pass 1 & Pass 2 module initializers, invokes `entry.main(args)`, maps returned `i64` identically to `src/main.rs` (`0` → 0, `1..=255` → code, else 1), or renders `ctx.pending_trap` with exact `Span` to stderr and exits non-zero.
- **Trap propagation:** Tail calls propagate `TRAP_SENTINEL = 0` with zero extra instructions; non-tail fallible calls emit a single zero-check (`cbz` / `test; jz`) branching to Perceus's `trap_landing`.
- **Linking:** Pass `program.o` before `libgneiss_rt.a` to the system linker (`cc`), querying platform static libs via `cargo rustc -p gneiss-rt --crate-type=staticlib -- --print=native-static-libs`.

### Phase 3b Native Concurrency (`crates/gneiss-rt` Stackful Coroutines)

- Each fiber runs on a demand-paged guard-paged stackful coroutine (`corosensei`), suspending cleanly across `chan-recv`, `chan-send`, `select`, `clock-sleep-ms`, `flow-read`, and higher-order `vec-*` callbacks with zero compiler CPS transform and zero GC stack maps.
- Cooperative slice countdown in `ctx.slice_remaining` preserves deterministic M:1 rotation (`SLICE = 1024`, `CC-P9`) and virtual-clock idle advancement (`CC-P10`).
- Cancelling a parked fiber resumes its coroutine with `TRAP_SENTINEL`, unwinding every frame through Perceus `trap_landing` drops cleanly into `with-switch` LIFO cleanup hooks.

---

## 6. Differential Acceptance Matrix (Phase 3a Gates)

Every positive case compares native binary exit code, stdout, and stderr **bit-for-bit** against the bytecode VM (`Vm::run`). Every negative case asserts **both** the exact trap message substring and exact origin `Span` (`file_id`, `start..end`).

| ID | Program / scenario | Required observation |
| --- | --- | --- |
| NB-P1 | Full Stage 0 conformance fixtures (`P1`–`P6`), ADTs, records, nested `match`, pipelines | Bit-identical stdout & exit code vs. VM |
| NB-P2 | Mutual tail recursion (`even?`/`odd?` at depth 1,000,000) & multi-arg direct calls | $O(1)$ stack, exact result, zero overflow |
| NB-P3 | Partial application, over-application, higher-order closures, cycle-free `LetRec` closures | Exact parity; zero leaks under RC counters |
| NB-P4 | Extremal 64-bit `Int` (`i64::MIN`, `i64::MAX`, boundary `±2^62`), bitwise & data-last shifts | Exact 64-bit parity across immediate/boxed boundary |
| NB-P5 | `String` UTF-8 slicing/indexing, `Bytes` slice threshold copy vs. share, `bytes-compact` | Exact bytes & backing-retention parity vs. VM |
| NB-P6 | `Vec` builders + all 8 higher-order `vec-*` callbacks (including trapping callback mid-map) | Exact results; zero leaks on mid-callback trap |
| NB-P7 | Persistent `IntMap` / `StrMap` branching snapshots + unique in-place updates | Exact lookups & persistence; reuse fires on unique root |
| NB-P8 | Two-pass module initialization order & legacy `io-*` file/stdio operations + CLI `args` | Identical observable init order, I/O, and exit mapping |
| NB-P9 | Perceus reuse & leak check on recursive list/tree map + trap-unwinding workload | `rt_reuse_hits > 0` and `rt_live_allocs == 0` at exit (plus ASan/LSan clean) |
| NB-P10 | **Self-hosted dogfood gate:** compile `tools/gneiss/fmt.gneiss` and `compiler/gneiss/compiler/` natively | Bit-identical formatted output & canonical Core IR vs. bytecode VM |
| NB-N1 | Division/modulo by zero (`(/ x 0)`) inside non-tail and tail chains | `"division by zero"` + exact origin `Span`, zero leaked locals |
| NB-N2 | Signed 64-bit overflow (`(+ 9223372036854775807 1)`) | `"Int overflow"` + exact origin `Span` |
| NB-N3 | Out-of-bounds vector/bytes index & invalid shift count (`-1`, `64`) | Exact VM trap substring + exact origin `Span` |
| NB-N4 | Invalid UTF-8 interior slice (`str-slice-bytes`) & invalid Unicode scalar | Exact VM trap substring + exact origin `Span` |
| NB-N5 | Trap inside higher-order `vec-map` / `vec-fold` callback | Exact callback trap substring + callback `Span`, partial output freed |
| NB-N6 | `gneiss build` CLI errors (missing file, unknown `--target`, duplicate `-o`, type error) | Exact diagnostic substring, non-zero exit, no partial output binary left behind |

Phase 3b adds `CC-P1..CC-P12` and `CC-N1..CC-N10` on native binaries (M:1 and M:N + TSan) and sequential differential parity on `--target js`.

---

## 7. File Ownership & Sequencing

Each slice has exclusive write ownership. Land shared interfaces (`docs/` + Slice 1) first so downstream slices can fan out cleanly in parallel.

| Slice | Exclusive files | Gate |
| --- | --- | --- |
| **3a-0 Workspace** | `Cargo.toml` (workspace), `crates/gneiss-rt/{Cargo.toml,src/lib.rs}` (skeleton), `src/lib.rs` (`pub mod backend;`) | Clean workspace build, `#![forbid(unsafe_code)]` intact on `gneiss` |
| **3a-1 Shared LIR** | `src/backend/{mod,lir,lower,verify}.rs`, `tests/backend_lir.rs` | Alpha-renamed ANF, uncurrying, cycle-free `LetRec` `SharedEnv`, `verify_lir` green |
| **3a-2a Lean Perceus** | `formal/GneissCore/Perceus.lean`, `formal/GneissCore.lean`, `formal/GneissCore/Audit.lean` | All 5 audited theorems green under `lake build` with zero `sorry` *(parallel with 3a-1 / 3a-3)* |
| **3a-2b Perceus Pass** | `src/backend/perceus.rs`, `tests/backend_perceus.rs` | Borrow inference, `Inc`/`Dec`, trap-landing drops, safe `Reset`/`Reuse`, drop specialization |
| **3a-3 Sequential RT** | `crates/gneiss-rt/src/**`, `crates/gneiss-rt/tests/**` | All 84 sequential primitives, RC + reuse allocator, `BytesView`, AVL maps, `cargo miri test -p gneiss-rt` *(parallel with 3a-2)* |
| **3a-4 Cranelift & CLI** | `src/backend/{cranelift,link}.rs`, `src/main.rs`, `tests/backend_native.rs` | `gneiss build`, `NB-P1..P10`, `NB-N1..N6`, native self-hosted compiler & formatter parity |
| **3b-JS (Parallel)** | `src/backend/js.rs`, `tests/backend_js.rs` | ES2022 codegen from pre-Perceus `LIR`, `gneiss build --target js`, Node/Bun parity *(can start right after 3a-1)* |
| **3b-Native Conc.** | `crates/gneiss-rt/src/concurrent/**`, `src/backend/cranelift.rs` (safepoints), `tests/backend_native_concurrency.rs` | `AtomicI32` RC, `corosensei` coroutines, 34 concurrency prims, `CC-P1..P12`, `CC-N1..N11`, `CAP-1..4`, TSan |
