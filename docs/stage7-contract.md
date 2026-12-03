# Stage 7 Contract: Programmable Gneiss Harness over Narrow Rust Kernel

This contract specifies **Box 2 (Stage 7)** — moving live-environment policy (`splice`, `project`, `info`, `protocol`, `analysis`, `repair`) out of Rust into a **live-modifiable, moldable, knowledge-graph-backed Gneiss harness** (`harness/gneiss/harness/*`) running over a narrow trusted Rust kernel (`src/live/kernel.rs`).

---

## 0. Architectural Invariants & Ownership Boundary

1. **Zero Core / VM Semantics / Lean / Seed Churn:**
   - `src/core/`, `src/vm/prims.rs`, `src/vm/vm.rs` evaluation semantics, `src/syntax/`, `src/resolve.rs`, `src/types/`, and `formal/` remain **100% untouched**.
   - Only a single host-side opt-out method (`HostIo::capture_in_vm_buffer(&self) -> bool`, defaulting to `true`) is added to `src/vm/host_io.rs` (checked in `src/vm/runtime_prims.rs` so `KernelHostIo` RPC payloads do not accumulate unboundedly inside `Vm.stdout`).
   - Every code publication into **either** VM passes independently through `src/core/verify.rs` before bytecode compilation and atomic `GenTable` swap.
2. **Two-VM Isolation (`Harness VM` + `User Session VM`):**
   - **Harness VM:** runs `harness/gneiss/harness/*` + `compiler/gneiss/compiler/*` + `tools/gneiss/fmt.gneiss` in one Gneiss heap. Harness code calls the compiler and formatter directly as typed Gneiss ADTs (eliminating `src/live/frontend.rs`'s S-expr marshaling bridge).
   - **User Session VM:** holds the user project's live `GenTable`, `CodeStore`, `Heap`, sources, and retained roots.
   - Fault isolation: infinite loops, traps, or allocations in the User VM cannot corrupt the Harness VM; conversely, rolling back or switching a Harness snapshot restores **only** the Harness VM without disturbing live user roots or user generations.
3. **Box-1 Gneiss Inside `harness/`:**
   - `harness/gneiss/harness/*.gneiss` is compiled by the self-hosted compiler (not the frozen Stage 0 seed) and may freely use Box 1 features (`:keyword` delimiters, `:when` guards, `or`-patterns, parameter destructuring, re-exports, `define-syntax`/`syntax-rules`, prelude macros).
   - `compiler/gneiss/compiler/*.gneiss`, `tools/gneiss/*.gneiss`, and Stage 0 `stdlib/gneiss/*.gneiss` remain strictly Stage 0 Gneiss so `tests/bootstrap.rs` stays byte-identical.

---

## 1. Request Lifetime, Transport Concurrency & Out-of-Band Recovery

### 1.1 Rust-Owned Per-Request Dispatch (One Evaluation Per Request)
Because `Vm::call` pins `self.evaluation_generation = Rc::clone(&self.generation)` for the entire duration of a call (`src/vm/vm.rs:256`), **the outer request loop MUST live in Rust**, never inside a single long-running Gneiss call:

- Rust invokes **one bounded Gneiss handler evaluation per incoming request**:
  ```gneiss
  (decl handle-request : HarnessState -> ChannelId -> String -> Pair HarnessState [ChannelOut])
  ```
- At the entry of every request, Rust calls the active Harness VM's `DefId("gneiss.harness.main.handle-request")` with the current pinned `HarnessState` value handle, channel ID, and raw wire request string.
- Because each request is a fresh `Vm::call`:
  1. Any Harness self-edit published during request $k$ is **guaranteed** to serve request $k+1$ immediately via the newly swapped `GenTable`.
  2. Between requests, the Harness VM's operand stack and call-frame stack are **empty** — making $O(1)$ pinned-root checkpoints sound and trivial.
  3. On return `(Pair next-state outputs)`, Rust updates the active `state_root = next-state` and flushes `outputs` to the requesting channel.

### 1.2 Separate Transport Reader Thread & Explicit Wire Rollback
Rust runs a dedicated **transport reader thread** concurrently with the **kernel/VM worker thread**:

1. The reader thread reads newline-delimited canonical S-expr frames from external transports (stdio / loopback TCP) and inspects only the top-level request header `(req <id> <op> ...)`:
   - Normal requests are pushed to the worker queue.
   - **Out-of-band `(req <rollback-id> host-rollback)`** (or `SIGINT` / Ctrl-C):
     - Immediately sets the Harness VM's shared `cancel: Arc<AtomicBool>` flag to `true` and posts a high-priority rollback command to the worker.
     - Note: User VM evaluations use a separate cancel token so interrupting a stuck Harness handler does not corrupt idle User VM state.
2. **Unwinding & Ordered Replies:**
   - **If a request `<in-flight-id>` is currently executing in the Harness VM:**
     1. The Harness VM observes `cancel == true` at the next bytecode cancel check, unwinds the evaluation cleanly (`clear_after_error`), and returns control to the Rust worker.
     2. Rust clears `cancel`, atomically restores the Harness VM to `last_known_good` (see §2.2), refreshes the Harness's User-VM view, and emits **two replies in deterministic order**:
        - `(res <in-flight-id> (err harness-rolled-back "harness request interrupted by host-rollback"))`
        - `(res <rollback-id> (ok (rolled-back (gen <restored-gen>) (snapshot <snap-id>))))`
   - **If the Harness VM is idle when `(req <rollback-id> host-rollback)` arrives:**
     - If a `last_known_good` checkpoint exists, Rust restores it and replies `(res <rollback-id> (ok (rolled-back (gen <restored-gen>) (snapshot <snap-id>))))`.
     - If no prior checkpoint exists, Rust replies `(res <rollback-id> (err no-rollback-target "no known-good harness checkpoint available"))`.
   - **Fuel Watchdog Rollback (Independent of Wire Rollback):**
     - Every Harness request runs with a configurable `harness_fuel` limit (and a separate Probation fuel limit after a self-edit).
     - If a Harness request traps or exhausts `harness_fuel` while in `Probation`, Rust automatically rolls back to `last_known_good` and replies:
       `(res <id> (err harness-rolled-back "harness revision failed or exhausted fuel; rolled back to last known-good generation"))`
     - All wire errors follow the exact `docs/stage5-contract.md:245` grammar: `(res <id:Int> (err <code:Atom> <message:String> <details>...))`.

---

## 2. Checkpoints, GC Tracing, Known-Good Promotion & Snapshot Semantics

### 2.1 True $O(1)$ Harness Checkpoints & GC Tracing Rules
`Vm::clone()` clones the entire heap slab ($O(\text{heap size})$) and is **NOT** used for Harness checkpoints. Instead, because checkpoints are captured only at completed request boundaries (empty operand & call stacks), a `HarnessCheckpoint` is an $O(1)$ pinned descriptor:

```rust
pub struct HarnessCheckpoint {
    pub id: SnapshotId,
    pub label: String,
    pub generation: Rc<Generation>,     // O(1) Rc clone of immutable GenTable + revision map
    pub state_root: Value,              // O(1) GcId handle to immutable HarnessState value
    pub globals: Vec<Option<Value>>,    // O(#top-level-defs) slot table
    pub functions: Vec<bool>,
}
```

- **Heap GC Rule (`HarnessVm::collect`):** Every `checkpoint.state_root` and every `Some(v)` in `checkpoint.globals` across the entire snapshot stack (plus `last_known_good` and active `state_root`) MUST be included in `Vm::collect`'s root set so pinned immutable Harness states and closures are never collected while their checkpoint exists.
- **Revision GC Rule (`HarnessVm::gc_revisions`):** Every `checkpoint.generation` (all `RevisionId`s and `CodeId`s referenced by its `GenTable`, plus any closures transitively reachable from `checkpoint.state_root` and `checkpoint.globals`) MUST be marked live during `gc-revisions`.
  - Consequently: `push A` → self-edit to B → `gc-revisions` → `switch A` → invoke A's handler **MUST succeed**; and subsequently `pop A` → `gc-revisions` **MUST reclaim** A's now-unreachable code chunks and revisions!

### 2.2 Known-Good Promotion (`Probation` vs. `Confirmed`)
- At startup, the initial booted Harness generation is marked `Confirmed` and recorded as `last_known_good`.
- When `stage-and-commit "harness"` succeeds:
  - The newly installed Harness generation enters **`Probation`** status.
  - **`last_known_good` is NOT overwritten.**
  - Therefore, two successive bad self-edits (`G1 [Confirmed]` → `G2 [Probation]` → `G3 [Probation]`) can **never** overwrite `last_known_good = G1`!
- A `Probation` generation is promoted to `Confirmed` (updating `last_known_good`) **only when**:
  1. It completes at least one subsequent non-self-edit request cleanly (returning `Ok` without trapping, exhausting fuel, or being canceled), **or**
  2. The caller explicitly issues `harness-confirm` / `snapshot-push` after verifying the new revision.

### 2.3 What a Harness Snapshot Restores vs. User Session & Durable Journal
To prevent split-brain between a rewound Harness and the live User Session or on-disk journal, ownership is partitioned strictly into three tiers:

| State Tier | Owned By | On Harness `snapshot-switch` / `pop` / `rollback` | On Server Restart |
| --- | --- | --- | --- |
| **Harness code (`GenTable`), `ToolRegistry`, molded UI/printer settings, and Harness scratch facts** | Harness Snapshot (`state_root` + `generation`) | **Restored** to the selected snapshot | Rebuilt from source / manifest |
| **User Session (`active_gen`, user `roots`, user `sources`, user `revisions`, user repair candidates)** | User Session VM (Rust kernel) | **NEVER rolled back.** Immediately after any Harness switch/pop/rollback, the Harness queries `user-snapshot-summary` from the kernel and **rebuilds Layer 1 (ephemeral graph) + user root/candidate view** to match the live User VM generation! | Restored from User `ManifestStore` |
| **Layer 2 Durable Knowledge Facts (`.gneiss/knowledge.sexp`)** | Append-only project journal on disk | **NOT rolled back** by Harness code rewinds (the Harness reloads/keeps the current durable graph synced with `.gneiss/knowledge.sexp`). Tentative/experimental facts belong in the Harness's **scratch layer** (which *does* rewind with snapshots) and only move to `.gneiss/knowledge.sexp` on explicit `graph-promote` / `graph-assert :durable`! | Replayed identically from `.gneiss/knowledge.sexp` |

This guarantees that `snapshot-switch` followed by a server restart **always** produces identical durable knowledge answers, and a rewound Harness **never** displays stale User generation 1 metadata when the User VM is at generation 2.

---

## 3. Narrow Rust Kernel & `KernelHostIo` (`src/live/kernel.rs`)

During a single `handle-request` evaluation, the Harness VM invokes trusted Rust kernel operations synchronously via `KernelHostIo` (`io-print` writes a canonical S-expr `(kreq ...)`; `KernelHostIo::write_stdout` executes the op in Rust and pushes the reply `(kok ...)` / `(kerr ...)` to an in-memory `VecDeque<String>` read by `io-read-line`). Because `KernelHostIo::capture_in_vm_buffer()` returns `false`, kernel RPC payloads are **never** appended to `Vm.stdout`.

### 3.1 Kernel Operations (Canonical S-expr Protocol)

Every mutating User/Harness kernel op requires an explicit `expected-gen` guard and returns `(kerr stale-generation ...)` if the target VM's active generation differs.

1. **User Session Summary (Post-Switch Refresh):**
   - `(kreq user-summary)` → returns `(kok (gen <u64>) (modules ...) (roots ((<name> <ty-sexp> <gc-id> <rev-id>) ...)) (sources ((<path> <text>) ...)))`.
2. **Verified Code Publication (`stage-and-commit`):**
   - `(kreq stage-and-commit <target:"user"|"harness"> <expected-gen:Int> <core-sexp:String> <metadata-sexp:String> <root-plan-sexp:String>)`
   - Rust parses `<core-sexp>`, runs `core::verify::verify`, verifies purity and compatibility, checks `expected-gen`, compiles to target `CodeStore`, stages, atomically swaps `GenTable` (entering `Probation` for `"harness"`; persisting `ManifestStore` for `"user"`), and returns `(kok (gen <new-gen>) ...)`.
3. **Full Stage 6 User Root & Evaluation Semantics:**
   - `(kreq eval-live <expected-user-gen:Int> <core-sexp:String> <entry-def:String> <root-inputs-sexp> <bind-root:String|nil> <fuel:Int>)`
     - `<root-inputs-sexp>`: list of `(<root-name> <synthetic-def-id>)` pairs specifying which live User VM roots from `UserSession.roots` are supplied as typed inputs (matching `src/live/mod.rs:556-590`).
     - `<bind-root>`: if non-`nil`, binds the evaluated value and its inferred `CoreType` into `UserSession.roots` under that name!
     - Runs under `LiveHostIo` + `fuel` + user cancel token, returning `(kok (value <printed>) (ty <ty>) (stdout <text>) (stderr <text>) (root <name|nil>))`.
   - `(kreq call-root <expected-user-gen:Int> <root-name:String> <arg-core-sexp:String> <arg-entry:String> <bind-root:String|nil> <fuel:Int>)`
     - Evaluates the verified argument expression (if any), invokes the retained closure root in `UserSession.roots`, optionally binds the result as a named root, and returns value + captured stdout/stderr.
   - `(kreq list-roots)` → returns current `(user-gen, roots)`.
   - `(kreq release-root <expected-user-gen:Int> <root-name:String>)` → removes the named root from `UserSession.roots` independently of publication so subsequent `gc-revisions` can reclaim its closure revision.
4. **Sandboxed Evaluation (`eval-sandbox`):**
   - `(kreq eval-sandbox <core-sexp:String> <entry-def:String> <args-sexp> <fuel:Int>)`
   - Verifies `<core-sexp>` via `core::verify::verify` and executes in a fresh isolated VM under existing `SandboxHostIo` (`tests/primitives.rs:372`):
     - File I/O (`io-read-file`, `io-write-file`, `io-is-file?`) and `io-read-line` **trap cleanly** (`sandboxed host forbids ...`).
     - `io-print`, `io-println`, and `io-eprintln` are **captured** in bounded stdout/stderr buffers and returned in `(kok (value ...) (stdout ...) (stderr ...))` without touching real stdio or either live VM!
5. **Bounded Heap Inspection & Revision GC:**
   - `(kreq inspect-root <target> <name> <depth> <items>)`
   - `(kreq inspect-gc <target> <gc-id> <depth> <items>)`
   - `(kreq scan-obstacles <target> <changed-types-sexp> <changed-defs-sexp>)` returns a list of structured heap observations. A retained value is `(value root gc-id path old-type-id type-name)`. A retained closure is `(closure root gc-id path revision def-id target reason)`, where target is `(def name)` or `(type-id id)`. Optional IDs use `nil`; type and revision IDs are decimal strings. Each path begins at a named root and records the shortest retaining sequence of typed steps. The harness uses these observations to render Stage 6 repair conditions.
   - `(kreq why-live <target> <rev-id>)`
   - `(kreq gc-revisions <target>)`
6. **Rewindable Harness Snapshot Stack:**
   - `(kreq snapshot-push <label:String>)` → captures an $O(1)$ `HarnessCheckpoint` of the current Harness generation & `state_root` (also promoting `Probation` → `Confirmed` if requested).
   - `(kreq snapshot-list)` → lists stack entries `(id, gen, label, status)`.
   - `(kreq snapshot-switch <snapshot-id:Int>)` / `(kreq snapshot-pop)` → atomically swaps active Harness `(generation, state_root, globals, functions)` to the chosen checkpoint (and removes popped checkpoint so `gc-revisions` can reclaim it).
   - `(kreq harness-confirm)` → explicitly promotes current `Probation` generation to `last_known_good`.
7. **Crash-Safe Durable Knowledge Journal I/O:**
   - `(kreq journal-read <path:String>)`
   - `(kreq journal-append <path:String> <entry-sexp:String>)` (append + `sync_all`)
   - `(kreq journal-compact <path:String> <entries-sexp:String>)` (write temp + `sync_all` + atomic rename + dir sync)

---

## 4. Two-Layer Datalog-Queryable Persistent Graph (`harness/gneiss/harness/graph.gneiss`)

### 4.1 Typed Value Domain & Unified Entity Identity
```gneiss
(define-type FactVal
  (VStr String)   ; plain string literal — NEVER unifies with VRef!
  (VInt Int)
  (VBool Bool)
  (VRef String)   ; typed entity ID (e.g. (VRef "def:app.main"), (VRef "note:1"))
  (VSexp String)) ; canonical serialized payload

(define-record Fact
  [entity : String]   ; always represents entity (VRef entity) in Datalog joins!
  [pred : String]     ; predicate name (e.g. "def/depends-on", "note/about")
  [val : FactVal])
```

- **Exact Entity/Ref Unification Rule:**
  - The `entity` slot of every `Fact` is **canonically typed as `(VRef entity)`** during Datalog pattern matching and variable binding!
  - A plain `(VStr "def:app.main")` and an entity reference `(VRef "def:app.main")` are **distinct `FactVal` constructors** and **never** unify!
  - Therefore, a shared variable `?x` bound by `(Fact "note:1" "note/about" (VRef "def:app.main"))` holds `(VRef "def:app.main")`, which unifies cleanly with the entity position of `(Fact "def:app.main" "def/depends-on" (VRef "type:User"))` — whereas `(Fact "note:2" "note/summary" (VStr "def:app.main"))` binds `?x = (VStr "def:app.main")`, which does **NOT** match any entity position!

### 4.2 Worked Flagship Join Example
Given these 4 facts across Layer 1 (ephemeral) and Layer 2 (durable):
```gneiss
; Layer 2 (durable knowledge in .gneiss/knowledge.sexp):
(Fact "note:1" "note/about"   (VRef "def:app.main"))
(Fact "note:1" "note/text"    (VStr "must remain O(1) stack"))
(Fact "note:2" "note/summary" (VStr "def:app.main")) ; plain string, NOT a VRef!

; Layer 1 (ephemeral derived from User VM active_gen):
(Fact "def:app.main" "def/depends-on" (VRef "type:app.User#a1b2"))
```
Query: *"Find every note `?n`, its text `?t`, and every target `?d` that the referenced entity `?target` depends on":*
```gneiss
[ (Clause (Var "n")      (Const (VStr "note/about"))     (Var "target"))
  (Clause (Var "n")      (Const (VStr "note/text"))      (Var "t"))
  (Clause (Var "target") (Const (VStr "def/depends-on")) (Var "d")) ]
```
- Clause 1 binds `n -> (VRef "note:1")`, `target -> (VRef "def:app.main")`. (Does **not** match `note:2` because predicate differs; even if queried with `note/summary`, `target -> (VStr "def:app.main")` would fail to match any entity in Clause 3 because entity positions require `VRef`!)
- Clause 2 binds `t -> (VStr "must remain O(1) stack")`.
- Clause 3 looks up entity `"def:app.main"` (extracting the `String` inside `(VRef "def:app.main")`) under predicate `"def/depends-on"` via the `SPO` index and binds `d -> (VRef "type:app.User#a1b2")`.
- **Exact expected result (1 binding map):**
  ```
  { "n"      => (VRef "note:1"),
    "target" => (VRef "def:app.main"),
    "t"      => (VStr "must remain O(1) stack"),
    "d"      => (VRef "type:app.User#a1b2") }
  ```

### 4.3 Indexes, Layers & Operations
- Persistent `StrMap` indexes: `SPO`, `POS`, `OSP` ($O(\log N)$ lookup, $O(1)$ immutable snapshots).
- Three cleanly separated views inside `GraphStore`:
  1. `ephemeral`: derived from User VM `active_gen` (rebuilt on user publication and on Harness switch/rollback).
  2. `scratch`: tentative/molded facts pinned inside `HarnessState` (rewinds $O(1)$ with Harness snapshots; never written to disk unless explicitly promoted).
  3. `durable`: persistent facts backed by `.gneiss/knowledge.sexp` (append-only `(assert ...)` / `(retract ...)` canonical S-expr records; never silently diverged from disk on Harness rewind).
- Operations: `query` (conjunctive join), `reachable` / `reachable-rev` (bounded cycle-safe BFS over `VRef` edges with shortest paths), and a Box-1 `syntax-rules` `graph-query` macro.

---

## 5. First-Class Channels, Live Tool Registry & Policy Modules

- **`harness/gneiss/harness/channel.gneiss`:** Typed `ChannelId`, `ChannelKind` (`EmacsWire | StdioRepl | TcpClient | RexBridge | AgentRpc`), `ChannelOut`. Harness acts as the programmable memory + tool + channel router for external editors/agents (leaving a future `TuiChannel` and internal LLM head cleanly pluggable).
- **`harness/gneiss/harness/registry.gneiss`:** Live-modifiable `ToolRegistry` (`StrMap ToolDef`) mapping command/tool names to typed Gneiss handlers + descriptions + parameter schemas.
- **`harness/gneiss/harness/{splice,project,info,protocol,repair,main}.gneiss`:** Full Stage 6 live-server policy in Box-1 Gneiss calling `compiler/gneiss/compiler/service.gneiss` and `tools/gneiss/fmt.gneiss` directly as typed Gneiss ADTs, plus new Stage 7 RPCs:
  - `expand-form`, `graph-assert`, `graph-retract`, `graph-promote`, `graph-query`, `graph-reachable`, `snapshot-push`, `snapshot-list`, `snapshot-switch`, `snapshot-pop`, `harness-confirm`, `list-tools`, `invoke-tool`.

---

### Live source edits and tool registration

The source form of `harness-edit` takes a complete module and an expected
Harness generation. For example, `(req 8 harness-edit (expected-gen 1)
(module "gneiss.harness.tools") (source "..."))` compiles the new source inside
the running Harness. The Core form accepts `core`, `metadata`, and `root-plan`
string fields in place of `module` and `source`. Both forms cross the same
verified publication boundary and enter probation. For edits that preserve a
module's exported interface, the Harness resolves the edited module's import
closure and infers its definitions against the active schemes of its imports. The kernel maps fragment spans into
the source snapshot and verifies the linked program, including every existing
caller. Private helpers and imports of already-loaded modules use this path.
Changes to exports, public signatures, macros, or nominal types require
recompiling the project, as do dependencies outside the active image.
When a raw Core edit supplies source metadata, the kernel compares its Core
with a compilation of those sources before installing the new generation.

The independently compilable `gneiss.harness.tools` module exports three hooks.
`before-request : String -> Unit` receives the decoded operation name.
`tool-descriptions : Unit -> [ToolMeta]` returns each tool's name, documentation,
and ordered `ToolParam` records (name, type, documentation). Both records live
in `gneiss.harness.tool-schema`. The hook
`invoke : String -> [String] -> Result String String` returns a value or a
message encoded as `(err tool-error "message")`.
After a successful edit, the next request registers these functions in the live
registry. A snapshot retains the registry and the generation that implements
its tools. An ill-typed source edit returns a `compile-error` with the
compiler diagnostic and byte span, and leaves the previous generation active.

In the ephemeral graph the entity `user` has a `user/generation` integer.
Every live definition has a `def:<qualified-name>` entity with a `def/name`
string and a `def/depends-on` reference for each direct Core dependency.
Definition references use the same entity name. Type references use
`type:<qualified-name>#<hex-type-id>`. Graph mutation defaults to scratch.
A durable assertion or retraction is acknowledged after its journal record
is synced. Promoting one scratch triple moves it to the durable layer.

## 6. Staged Milestones & Cutover Plan

### Milestone 1 — Wave 2A: Narrow Rust Kernel + Defining Stage 7 Vertical Slice (`2A-rust-kernel-vertical-slice`)
Before building the full graph, registry, or deleting Rust policy code, prove the **defining Stage 7 guarantee end-to-end**:
- Implement `src/live/kernel.rs` (Two-VM host, Rust-owned per-request dispatch, concurrent transport reader + `cancel` + explicit wire `host-rollback`, $O(1)$ pinned-root `HarnessCheckpoint` with full Heap GC & Revision GC tracing, `Probation` vs `Confirmed` `last_known_good` promotion, `KernelHostIo` with `capture_in_vm_buffer() = false`, full root-aware `eval-live`/`call-root`/`list-roots`/`release-root`/`stage-and-commit` with `expected-gen` guards, `eval-sandbox`, and crash-safe journal I/O) + a minimal working `harness/gneiss/harness/main.gneiss` handler.
- **Required Vertical-Slice Acceptance Suite (`tests/stage7_vertical_slice.rs`):**
  1. **User closure + global callee update + release/reclaim:** Retain a User VM closure capturing a local variable, compatibly edit its global callee, call the retained root (observing updated callee + original capture), then `release-root` + `gc-revisions` and verify its old closure revision is reclaimed.
  2. **Live harness self-edit across requests:** Install a modified `handle-request` revision in the Harness VM, observe the new handler behavior on the very next request, while the retained User VM closure remains intact.
  3. **Explicit wire rollback (independent of fuel watchdog):** Install a type-valid infinite-looping Harness handler with a **large fuel budget** so fuel does NOT trigger first, send a request that enters the loop, send explicit `(req <id> host-rollback)` concurrently on the wire, verify the interrupted request gets `(err harness-rolled-back ...)`, the rollback request gets `(ok (rolled-back ...))`, and calling the retained User VM closure afterward still succeeds!
  4. **Fuel watchdog rollback & Probation protection:** Separately test fuel-exhaustion rollback on a `Probation` revision, AND test two successive self-edits (`G1 [Confirmed]` → `G2 [Probation]` → `G3 [Probation, looping]`) verifying rollback restores `G1`, never `G2`!
  5. **True $O(1)$ checkpoint GC & revision-GC safety:** `snapshot-push A` → edit Harness to B → `gc-revisions` → `snapshot-switch A` → invoke A's old handler (succeeds!) → `snapshot-pop` → `gc-revisions` (verifies A's unreachable chunks/revisions are reclaimed!).
  6. **Stale `expected-gen` guard & `eval-sandbox`:** Verify stale `expected-gen` returns `stale-generation`, and `eval-sandbox` captures stdout/stderr while trapping on file I/O and `io-read-line`.

### Milestone 2 — Wave 2B: Parallel Pure-Gneiss Harness Modules
Three 100% file-disjoint Codex worktree tabs building `harness/gneiss/harness/*` in Box-1 Gneiss:
- `2B-1-harness-graph-project-splice`: `graph.gneiss` (including the worked flagship join + `VStr` vs `VRef` test + switch-and-restart journal consistency), `splice.gneiss`, `project.gneiss`.
- `2B-2-harness-info-channel-registry`: `info.gneiss`, `channel.gneiss`, `registry.gneiss`.
- `2B-3-harness-protocol-repair`: `protocol.gneiss`, `repair.gneiss`.

### Milestone 3 — Wave 2C: Full `gneiss serve` Cutover & Rust Policy Deletion
- Wire the full `harness/gneiss/harness/main.gneiss` into `gneiss serve` (cached via `src/cache.rs` + always verified via `core::verify::verify`; add `"harness"` sysroot tier in `gneiss-project.sexp` / `src/project.rs`).
- **Parity & Cutover Rules:**
  - All subprocess stdio/TCP wire tests in `tests/stage6_server.rs` and all 30 ERT tests in `emacs/gneiss-repl-test.el` pass unmodified against the Gneiss harness.
  - `p2_8_self_hosted_in_process_and_stdio_workflow` in `tests/stage6_server.rs:1001` (which directly imports internal Rust `live::protocol::handle`) is updated to call the new `HarnessKernel::handle_wire_request` boundary, and `--frontend seed` recovery retains an explicit dedicated acceptance test.
  - Add the **switch-and-restart consistency test** (snapshot A at user gen 1 → publish user gen 2 & retain closure + append durable fact → switch harness to A → verify harness observes user gen 2 & durable fact → restart server → verify identical durable fact and user gen 2!).
- Delete obsolete Rust policy & marshaling modules (`src/live/info.rs`, `src/live/splice.rs`, `src/live/protocol.rs`, `src/live/protocol_encode.rs`, `src/live/repair.rs`, `src/live/analysis.rs`, and the compiler-metadata S-expr marshaling glue in `src/live/frontend.rs`).
