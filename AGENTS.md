# AGENTS.md — Gneiss Project Guide & Workflow

## 1. Project Outline & Goals

**Gneiss** is a Scheme-shaped, eagerly evaluated, curried, data-last language with Hindley–Milner static type inference, algebraic data types, nominal records, and a live development environment. The runtime enables inspecting live values, repairing incompatible edits, and publishing coherent generations without silently changing the types of retained values.

### Authoritative Specs
Read these before making architectural or language changes:
- [docs/language-and-bootstrap.md](docs/language-and-bootstrap.md) — design philosophy, ownership boundaries, live-environment architecture, and bootstrap stages.
- [docs/core-contract.md](docs/core-contract.md) — Stage 0 specification: lexical rules, grammar, static/dynamic semantics, implicit prelude (`Option`, `Result e a`, `Pair`), primitives, explicitly-typed Core IR schema, Rust verifier rules, live-state acceptance scenarios, and `P1`–`P6` / `N1`–`N9` conformance cases.
- [docs/stage2-contract.md](docs/stage2-contract.md) — Stage 2 specification: canonical S-expr Core IR interchange (`emit-core`/`verify-core`/`run-core`), `stdlib/gneiss/*` stdlib contracts, Gneiss reader/CST, and deterministic formatter.
- [docs/stage3-contract.md](docs/stage3-contract.md) — Stage 3–4 specification: self-hosted `compiler/gneiss/compiler/*` front end, bit-exact `TypeId` hashing, purely functional Union-Find, differential parity, and Stage 1 → 2 → 3 fixed-point bootstrap.
- [docs/stage5-contract.md](docs/stage5-contract.md) — Stage 5–6 specification: Slynk/nREPL-style live server, reclaimable `CodeStore`, multi-granularity updates (`eval`, `define-form`, `load-module`, `load-project`), incompatible-change repair protocol, editor/agent info layer, closure inspection, revision GC, and S-expr wire protocol.

- [docs/stage7-contract.md](docs/stage7-contract.md) — programmable harness, two-VM kernel boundary, graph layers, snapshots, and wire acceptance cases.
- [docs/projects-contract.md](docs/projects-contract.md) — external project manifests, four-tier sysroots, launcher discovery, formatter command, and Emacs project UX.

### Bootstrap Roadmap
| Stage | Deliverable | Status |
| --- | --- | --- |
| **Stage 0** | Core Contract (`docs/core-contract.md`) | Done |
| **Stage 1** | Rust seed: reader, minimal HM front end, Core verifier, handle-indexed GC heap, tail-call bytecode VM, CLI | Done |
| **Stage 2** | Early Gneiss tooling: stdlib, Gneiss reader/formatter running on the seed, canonical S-expr Core IR interchange | Done |
| **Stage 3–4** | Self-hosted front end in Gneiss (Stage 1 builds Stage 2 identically; differential tests against Stage 0) | Done |
| **Stage 5–6** | Live environment: compatible `GenTable` updates, incompatible-change repair protocol, closure inspection, revision GC | Done |
| **Stage 7** | Programmable harness: REPL/inspection/update policy in Gneiss with Rust interrupt/rollback escape hatch | Done |

---

## 2. Architecture & Non-Negotiable Invariants

### Ownership Boundary
- **Frozen Stage 0 Bootstrap/Recovery Seed (`src/syntax/`, `src/resolve.rs`, `src/types/`):** Retained only to bootstrap Gneiss tooling and provide explicit recovery. No new language features in Rust; all new language features are implemented in `compiler/gneiss/compiler/*`. Do not build macros, type classes, optimizers, or LSP features in the seed.
- **Permanent Rust trust boundary (`src/core/`, `src/vm/`):**
  - `src/core/ir.rs`: System F-style explicitly-typed Core IR (`TypeId`, `CtorId`, `DefId`, explicit `ty_args`, function-only `LetRec`, flat single-level `Case`).
  - `src/core/verify.rs`: Independent syntax-directed Core verifier (**zero unification, zero generalization, zero pattern-matrix compilation**). Every `CoreProgram` must pass `core::verify` before bytecode compilation or live publication.
  - `src/vm/`: Stack bytecode VM with explicit operand and call-frame stacks (proper tail calls in O(1) stack space), immutable `GenTable` global dispatch, and a non-moving slab heap indexed by `GcId(u32)` with safe mark-and-sweep GC.

### Code Invariants
- **`#![forbid(unsafe_code)]`** across the crate.
- **Deterministic builds:** Use ordered collections (`BTreeMap`, `BTreeSet`) in compiler/resolver passes so artifacts and hashes are reproducible.
- **Accurate `CoreDef.deps`:** Every definition must declare the exact minimal `TypeId`s and `DefId`s it depends on (load-bearing for live-update impact analysis).
- **No silent spec drift:** Do not add deferred features (macros, type classes, structural/row-polymorphic records, built-in n-ary tuples, guards, or-patterns, mutable refs, concurrency) or alter surface/primitive semantics without updating `docs/core-contract.md`.
- **Baseline file:** Leave `examples/basic.gneiss` untouched unless explicitly requested.

### Gneiss Implementation Standards (`stdlib/`, `tools/`, `compiler/`)
Gneiss runs on an unoptimized bytecode VM with no constant hoisting, allocation elision, or slice fusion. Every Gneiss module in `stdlib/`, `tools/`, and `compiler/` must respect the VM cost model:
- **No hidden $O(N^2)$ sequence or tree traps:**
  - Never call `vec-slice`, `vec-concat`, or `str-slice-bytes` inside a loop or recursion to shrink/grow a sequence — pass `(vec, start, end)` indices or accumulate with `vec.VecBuilder` / `str.StrBuilder` / `list.List`.
  - Never run a whole-subtree validation or traversal pass (`check-linear`, `free-vars`, `zonk`, `deps`) inside every recursive AST/IR node — run it once at the boundary or thread an accumulator single-pass.
  - Never recompute derived prefixes/indents (`str.repeat depth ...`) inside per-node loops — carry the accumulated value down.
- **No hot-path constant allocations:**
  - Never construct constant lookup vectors/maps inside a called function (e.g. `["module" "import" ...]`) — use a flat `match` or top-level `define`.
  - On hot identifier/token checks, prefer ASCII byte scanning (`str-byte-at`) or direct indexing over `str->chars` + `vec-slice`.
- **Use $O(\log N)$ maps, not linear scans:** Symbol, type, definition, and SCC tables must use `StrMap` / `IntMap` rather than linear vector scans inside loops.
- **Readable, maintainable code:** Use descriptive binding names in compiler passes, extract shared helpers instead of duplicating >15-line branches, and prefer explicit work stacks or threaded accumulators over deeply nested CPS where clearer.

### Repository Map
- `docs/` — design doc and Stage 0 Core Contract.
- `src/span.rs`, `src/diag.rs` — byte-offset spans and span-bearing diagnostics.
- `src/syntax/` — delimiter-preserving S-expr lexer (`lexer.rs`), surface parser (`parser.rs`), AST (`ast.rs`).
- `src/resolve.rs` — acyclic module loader (`a.b.c` -> `a/b/c.gneiss`), SCC-aware `TypeId` hashing, `define-record` desugaring, function-only cycle checks.
- `src/types/` — rank-1 HM inference with rigid skolem scoped type variables (`infer.rs`), pattern-matrix exhaustiveness and flat decision-tree compilation (`exhaust.rs`), Core lowering helpers (`lower.rs`).
- `src/core/` — Core IR (`ir.rs`) and independent verifier (`verify.rs`).
- `src/vm/` — bytecode (`bytecode.rs`), compiler (`compile.rs`), GC heap (`heap.rs`), primitive signatures (`prims.rs`), primitive execution (`runtime_prims.rs`), VM loop (`vm.rs`).
- `src/project.rs` — launcher-only manifest parsing, dependency roots, and sysroot discovery; resolver APIs remain pure.
- `src/main.rs` — CLI (`gneiss check <file>`, `gneiss run <file> [-- args...]`); runs Gneiss's `main : [String] -> Int` and maps the returned `i64` cleanly to OS `ExitCode`.
- `tests/` — end-to-end conformance (`conformance.rs`, `fixtures/`), trust-boundary verification (`core_verify.rs`), primitives (`primitives.rs`), GC (`gc.rs`), CLI (`cli.rs`).

---

## 3. Testing & Behavior-Checking Standards

Follow [docs/testing.md](docs/testing.md) for coverage ownership, corpus completeness,
and performance measurement. Every expensive test must protect a distinct behavior
or invariant; identify its remaining coverage owner before removing duplicate work.

### Right Layer of Granularity
- **End-to-end Gneiss tests (`tests/conformance.rs`, `tests/primitives.rs`, `tests/gc.rs`, `tests/cli.rs`):** Test language semantics, primitive behavior, runtime traps, file/stdio I/O, module loading, and end-to-end cyclic-closure GC through real Gneiss source. Do not duplicate these with hand-built Core IR or direct `Vm::primitive()` calls.
- **Trust-boundary tests (`tests/core_verify.rs`):** Construct hostile or malformed Core IR directly and verify `core::verify` catches every soundness, scoping, exhaustiveness, layout, and dependency violation.
- **Internal unit tests (`src/`):** Reserve for invariants that cannot be isolated cleanly from surface syntax (e.g., closure capture minimality, external-Core `LocalId` reuse, lexer byte spans, exact parsed AST trees, SCC `TypeId` hashing, `CoreDef.deps` minimality).

### Strict Behavior Assertions
- **No bare `.is_err()` checks:** Every negative compile test and runtime trap test must assert **both** the expected diagnostic/trap reason substring **and** the exact offending `Span` (or source slice).
- **No brittle internal indices:** Look up types/defs by `TypeId` or `DefId`, not hardcoded vector positions.
- **Clean temp resources:** Any filesystem test must use an RAII `Drop` guard with a unique `pid + atomic counter` path.
- **Required verification before finishing any change:**
  ```sh
  cargo test
  cargo clippy --all-targets -- -D warnings
  ```

---

## 4. Multi-Agent & Rex Development Workflow

This repository is developed with a **spec-first, coordinator/implementer workflow** using Rex panes:

1. **Spec before code:** Before starting a new stage or feature slice, write or update a concise contract in `docs/` covering exact syntax/schemas, invariants, and concrete positive/negative acceptance cases.
2. **Commit clean checkpoints:** Commit at the end of each verified milestone so every implementation run begins from a clean `git status` and produces a focused, reviewable diff.
3. **Sized, single-goal worker runs:** Keep each dispatched implementation run scoped to one clear deliverable with explicit non-goals and acceptance tests. Start a fresh worker session for a new stage once context grows large.
4. **Dispatching interactive Codex/Astra runs via Rex:**
   - Identify panes with `rex whoami --json` and `rex session inspect --json`; never send input to your own pane.
   - Write the full worker prompt to a scratch file (avoiding shell-quoting and TUI paste glitches).
   - **Single sequential worker (reuse existing worker pane, preserving layout):**
     - If Codex is currently open in the worker shell pane, quit it cleanly to return to the shell prompt, then launch a fresh 0%-context interactive session in one command:
       ```sh
       rex send -b <WORKER_BLOCK_ID> 'codex "$(cat /path/to/prompt.txt)"' && \
         rex send-key -b <WORKER_BLOCK_ID> enter
       ```
     - *(If reusing an already-running Codex TUI directly instead of restarting, check `bracketed_paste` via `rex block call -b <target> modes` and wrap multi-line text in `\033[200~...\033[201~`.)*
   - **Parallel workers (avoid cluttering the tiled layout):** Launch background interactive tabs with isolated worktrees so the main split layout stays calm:
     ```sh
     rex run --interactive -c "$PWD" --label "<slice>" --focus=false --json -- \
       codex --worktree "$(cat /path/to/prompt.txt)"
     ```
     Pass `--interactive` to Rex whenever `rex run` launches `codex` or `codex exec`. On this machine, the interactive zsh startup files add the Codex CLI directory to `PATH`. A command sent to an existing interactive shell already inherits that setup.
5. **Completion callback ping:** Include the coordinator pane's full block ID in worker prompts so the worker pings back once checks pass:
   ```sh
   rex send -b <COORDINATOR_BLOCK_ID> "Done: <1-line summary>. Ready for review." && \
     rex send-key -b <COORDINATOR_BLOCK_ID> enter
   ```
   *(Include a fallback instruction to skip the ping and finish normally if the worker's sandbox blocks the Rex socket.)*
6. **Pre-Done self-audit & review loop:**
   - Before pinging "Done", the worker must inspect per-test elapsed times (**any single test taking >2s in debug or >0.25s in release is a red flag** to profile and fix, or explicitly justify) and audit the diff for: (a) `vec-slice`/`vec-concat` inside loops/recursion, (b) repeated subtree traversals, (c) per-call constant allocations, and (d) duplicated branches.
   - After a worker finishes, the reviewer inspects the diff, runs `cargo test` and `cargo clippy --all-targets -- -D warnings`, checks test granularity, timings, and behavior assertions, and either commits or sends a targeted follow-up pass.
