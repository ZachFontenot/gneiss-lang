# Architecture Decisions & Ownership Boundaries

This document captures Gneiss's settled architectural boundaries, where subsystems live, and what remains intentionally out of scope. For detailed per-subsystem specifications, start from [docs/README.md](README.md).

## 1. Core Architectural Pillars

### Frozen Stage 0 Seed vs. Self-Hosted Compiler
- **Frozen Rust seed (`src/syntax/`, `src/resolve.rs`, `src/types/`):** Retained strictly to bootstrap the self-hosted Gneiss toolchain and provide explicit recovery. **Do not add new language features in Rust** — no macros, derivers, elaborators, static ML modules, optimizers, or LSP features in the seed.
- **Self-hosted front end (`compiler/gneiss/compiler/*`):** Owns all new surface syntax, module system, macros/elaboration, resolution, and type inference. Compiler source stays valid Stage 0 Gneiss so the Stage 0 → 1 → 2 → 3 bootstrap fixed point remains bit-identical.

### Permanent Rust Trust Boundary (`src/core/`, `src/vm/`)
- **`src/core/ir.rs`:** System F-style explicitly typed Core IR (`TypeId`, `CtorId`, `DefId`, explicit `ty_args`, function-only `LetRec`, flat single-level `Case`).
- **`src/core/verify.rs`:** Independent, syntax-directed Core verifier with **zero unification, zero generalization, and zero pattern-matrix compilation**. Every `CoreProgram` and incremental SCC delta must pass `core::verify` before bytecode compilation or live publication.
- **`src/vm/`:** Stack bytecode VM with explicit operand and call-frame stacks (proper tail calls in $O(1)$ stack space), immutable `GenTable` global dispatch, non-moving slab heap indexed by `GcId(u32)` with safe mark-and-sweep GC, and `#![forbid(unsafe_code)]` across the entire crate.

### Live Environment & Exact Dependency Tracking (`src/live/`)
- **Exact `CoreDef.deps`:** Every definition declares the exact minimal set of `TypeId`s and `DefId`s it depends on. Live impact analysis, SCC incremental deltas, revision GC, and repair obstacles all rely on this invariant.
- **Transactional publication:** Live edits never silently change the type of retained heap values or closures. Compatible updates swap immutable `GenTable` snapshots atomically between evaluations; incompatible updates open a repair candidate with exact closure/caller obstacles.
- **Fast rechecks:** Interface-hash early cutoff, single-SCC delta compilation verified via `core::verify::verify_delta`, and content-addressed pure live test caching are pure optimizations that must match full compilation bit-for-bit.

### Formal Verification Boundary (`formal/GneissCore/`)
- Lean 4 proofs formalize Core typing, bytes view retention, live-update preservation, static module identity, and structured concurrency safety (`GneissCore.Concurrency`).
- Rust parity tests (`tests/formal_parity.rs`) keep the executable Lean model and Rust verifier/primitives aligned across changes to Core or primitives.

### Structured Concurrency & M:N Runtime (`src/vm/scheduler/`, `src/vm/workers/`)
- User data is deeply immutable (no general mutable refs), so fibers coordinate via structured `Switch` scopes, typed `Chan a`, `select`, and explicit capability records (`Env`) rather than locks or async coloring.
- **Phase 2c settled M:N design** (normative details in [concurrency-contract.md](concurrency-contract.md)):
  - **Activation:** Lazy worker pool startup on the first transferable fork; CLI `run`/`run-core` default to available parallelism, tests and live `repl`/`serve` default to 1 worker, with `--workers <N|auto>` override.
  - **Sharing:** Share immutable `Arc<CodeStore>` / `Arc<Program>` and `Arc<GenTable>` snapshots free of local `GcId` handles, plus `Arc<[u8]>` backing for sliced `Bytes`. Workers materialize zero-capture top-level functions directly from shared code and lazily copy heap-valued module globals from worker 0 on first read. `PersistentMap` stays on local `Rc` and copies through the forwarding table.
  - **Topology:** Symmetric peer workers owning the switches, fibers, and channels they create (worker 0 owns root eval and `HostIo`), with owner-routed remote handles, local `Switch` pinning, and atomic single-winner claims for cross-owner `select`.

### Native AOT & JS Backends (`src/backend/`, `crates/gneiss-rt/`)
- **Normative contract:** [native-backend-contract.md](native-backend-contract.md).
- **Shared LIR boundary:** Verified `CoreProgram` lowers once to a backend-neutral, alpha-renamed, uncurried ANF `LIR` with cycle-free `LetRec` (`SharedEnv`) closure conversion.
- **Native AOT (Phase 3a/3b):** Pure Perceus RC + in-place `Reset`/`Reuse` pass on `LIR` (backed by `formal/GneissCore/Perceus.lean`), Cranelift AOT (`cranelift-object` with `CallConv::Tail` / `return_call`, `TRAP_SENTINEL = 0`, and Perceus `trap_landing` drops), and a dedicated `crates/gneiss-rt/` staticlib workspace member isolating the thin C-ABI runtime + Phase 3b `corosensei` stackful coroutines. The main `gneiss` crate keeps `#![forbid(unsafe_code)]`.
- **JS Backend (Phase 3b parallel track):** ES2022 module emitter tapping pre-Perceus `LIR` directly (host GC, checked 64-bit `Int` parity).

### Pure Resolver vs. Launcher Discovery (`src/project.rs`)
- Manifest parsing, dependency root discovery, and three-tier sysroot resolution live strictly in `src/project.rs` and `src/main.rs`. Core resolver and compiler APIs remain pure over explicit source maps and search roots.

## 2. Current Repository Map

| Path | Ownership & Role |
| --- | --- |
| `docs/` | Living specifications ([docs/README.md](README.md)), architecture/code guides, and historical archive |
| `src/core/` | Core IR (`ir.rs`), S-expr interchange (`sexp.rs`), and syntax-directed verifier (`verify.rs`) |
| `src/vm/` | Bytecode (`bytecode.rs`), compiler (`compile.rs`), GC heap (`heap.rs`), `PersistentMap` (`pmap.rs`), primitives (`prims.rs`, `runtime_prims.rs`), VM loop (`vm.rs`), capabilities (`host_io.rs`, `flow.rs`, `clock.rs`), M:1 scheduler (`scheduler/`), and M:N workers (`workers/`) |
| `src/backend/` | Shared `LIR` lowering/verification, Perceus RC/reuse pass, Cranelift AOT emitter/linker, and JS ES-module emitter (all 100% safe Rust) |
| `crates/gneiss-rt/` | Native AOT C-ABI staticlib runtime (`RtHeader` RC/reuse allocator, sequential primitives, Phase 3b `corosensei` M:N fibers; Miri/ASan/TSan verified) |
| `crates/gneiss-host/` | Shared safe Rust directory and TCP operations. VM and native schedulers own handle lifetimes, parking, cancellation and result delivery. |
| `src/live/` | Transactional live session, `CodeStore` revision GC, closure inspection, repair protocol, SCC deltas, cached pure tests, wire protocol, and server |
| `src/syntax/`, `src/resolve.rs`, `src/types/` | Frozen Stage 0 bootstrap/recovery seed (no new language features) |
| `src/project.rs`, `src/main.rs`, `src/repl.rs` | Project/sysroot discovery, CLI (`check`, `run`, `build`, `emit-core`, `verify-core`, `run-core`, `fmt`, `repl`, `serve`), and interactive REPL client |
| `compiler/gneiss/compiler/` | Self-hosted Gneiss compiler (reader, parser, static ML modules, derivers/elaborators, resolver, HM inference, Core lowering, warm service) |
| `stdlib/gneiss/` | Standard library modules (`vec`, `str`, `bytes`, `map`, `set`, `parse`, `macros`, etc.) |
| `tools/gneiss/` | Self-hosted tooling (deterministic formatter `fmt.gneiss`) |
| `formal/GneissCore/` | Lean 4 formalizations and audited theorems |
| `emacs/` | Emacs major mode (`gneiss-mode.el`), live REPL/repair client (`gneiss-repl.el`), and ERT tests |
| `tests/` | End-to-end conformance, trust-boundary verifier, live/repair, concurrency, native/JS differential, formal parity, bootstrap, and subsystem regressions |

## 3. Explicit Non-Goals / Deferred Features

Do not add any of the following without a ratified spec update first:
- General mutable references or mutable arrays/fields
- Type classes (use static ML modules + Phase 1b derivers/elaborators)
- Structural/row-polymorphic records, built-in n-ary tuples, pattern guards, or-patterns, or pattern synonyms
- First-class continuations, `try`/`catch` over VM traps, or `unsafe` Rust inside the main `gneiss` crate (`unsafe` is strictly isolated to audited, Miri-verified runtime internals in `crates/gneiss-rt/`)
