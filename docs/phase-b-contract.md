# Phase B Contract: Isolated-Heap Concurrency, Typed Channels & Live-Update Safety

This contract specifies **Phase B** — adding multi-core, isolated-heap lightweight tasks, typed bounded/rendezvous channels, first-class `select`, structured fail-fast scopes, BEAM-style live-generation upgrades, and repair-mode integration to Gneiss via **Lean 4 Verification-Driven Development (VDD)**.

---

## 0. Non-Negotiable Constraints

1. **`#![forbid(unsafe_code)]`** across the entire Rust crate; **zero** new crate dependencies in Phase B (`std` only for the M:N scheduler, synchronization, and timer thread).
2. **Formal Verification Discipline (`formal/`):**
   - **Slice B1 (`B1-Lean`)** lands and passes `lake build` (**0 warnings, 0 `sorry`, standard axioms only**) before any Rust concurrency implementation begins.
   - `formal/GneissCore/Audit.lean` remains clean with zero custom axioms; `GNEISS_REQUIRE_FORMAL=1 cargo test --test formal_parity` passes after every slice.
3. **Zero new `CoreExpr` forms & Value Restriction:** Every concurrency operation is a typed `PrimOp`. Only `CoreType` (`Chan`, `Task`, `SelectArm`), `PrimType` (`Scope`), and `prelude_types` (`TaskError`) are extended at the Core IR trust boundary. Wright's Value Restriction (`is_non_expansive`) is enforced at both the Core trust boundary (Lean 4 & Rust verifiers) and both HM front ends (`src/types/infer.rs` & `compiler/gneiss/compiler/infer.gneiss`) so allocated channels (`chan-new`) cannot be polymorphically generalized.
4. **Stage 0 Bootstrap & Harness Isolation:**
   - `compiler/gneiss/compiler/*.gneiss`, `tools/gneiss/*.gneiss`, and `stdlib/gneiss/*.gneiss` (except macro-using Box-1 stdlib files where permitted) stay cleanly verifiable and byte-identical in `tests/bootstrap.rs`.
   - The **Harness VM** and **`eval-sandbox`** remain single-task (concurrency primitives trap with `"concurrency disabled in sandbox/harness"`), preserving $O(1)$ `HarnessCheckpoint` rollback and deterministic sandbox fuel.
   - **User sessions** (`gneiss run`, REPL `eval`, `call-root`, and user module initializers) have full concurrency enabled; if a staged module publication traps during initialization, any tasks spawned during staging are cancelled and torn down on rollback.
5. **Baseline files untouched:** Leave `examples/basic.gneiss`, `README.md`, and `examples/day01.gneiss` untouched.

---

## 1. Core IR Trust Boundary & Surface Types

### 1.1 Prelude ADT (`TypeId(4)`)
Added to `prelude_types` alongside `Option` (`1`), `Result` (`2`), and `Pair` (`3`):

| TypeId | Name | Params | Constructors |
| --- | --- | --- | --- |
| `TypeId(4)` (`TASK_ERROR`) | `TaskError` | `[]` | `TaskTrapped String` (`tag 0`), `TaskCancelled` (`tag 1`) |

- `core::verify` and `formal/GneissCore/Program.lean` enforce canonical layout whenever `TypeId(4)` is declared in a `CoreProgram`, preserving compatibility with Core programs that omit `TypeId(4)`.

### 1.2 Core Types & Canonical S-Expr Encoding
| Surface Type | Rust `CoreType` / `PrimType` | Lean `GneissCore` | Canonical Core S-Expr |
| --- | --- | --- | --- |
| `Scope` | `CoreType::Prim(PrimType::Scope)` | `.prim .scope` | `(prim "Scope")` |
| `Chan a` | `CoreType::Chan(Box<CoreType>)` | `.chan a` | `(chan <ty>)` |
| `Task a` | `CoreType::Task(Box<CoreType>)` | `.task a` | `(task <ty>)` |
| `SelectArm r` | `CoreType::SelectArm(Box<CoreType>)` | `.selectArm r` | `(select-arm <ty>)` |

- Surface resolution (`src/resolve.rs` and `compiler/gneiss/compiler/resolve.gneiss`) binds built-in type names `Scope` (arity 0), `Chan` (arity 1), `Task` (arity 1), `SelectArm` (arity 1), and prelude ADT `TaskError` + constructors `TaskTrapped` / `TaskCancelled`.
- `typeDepth`, `checkTy`, `substTy`, `compatible_schemes`, `format_type`, `obstacles::removed_types`, and `sexp` parser/formatter handle all four new type forms deterministically.

### 1.3 Concurrency Primitives (18 Orthogonal `PrimOp`s)

All channel operations are data-last on `Chan a`; `scope-spawn scope` partially applies to `(Unit -> a) -> Task a` (matching `task-spawn`); `select-after` keeps the callback last for clean multi-line lambdas.

| Primitive | Type Scheme | Semantics & Exact Traps |
| --- | --- | --- |
| `task-spawn` | `∀a. (Unit -> a) -> Task a` | Spawns a detached task on the M:N scheduler running `(thunk ())` on a fresh isolated heap. Transfers `thunk` via cycle-preserving graph copy. |
| `task-await` | `∀a. Task a -> Result TaskError a` | Suspends caller until task finishes. Returns `(Ok val)` (transferred to caller's heap), `(Err (TaskTrapped msg))`, or `(Err TaskCancelled)`. Idempotent on finished tasks. |
| `task-cancel` | `∀a. Task a -> Unit` | Idempotently marks task cancelled and wakes it if parked on any channel, `select`, `task-await`, or `sleep`. |
| `task-done` | `∀a. Task a -> Chan (Result TaskError a)` | Returns a capacity-1 channel that receives the task's terminal `Result TaskError a` once on completion (or immediately if already finished) and then closes. |
| `with-scope` | `∀a. (Scope -> a) -> Result TaskError a` | Creates a lexical scope (`NativeFrame`), invokes `(body scope)`, and before returning: waits for all scoped children; if `body` or any child traps/is cancelled, cancels remaining siblings, awaits teardown, and returns `(Err first-error)`; otherwise returns `(Ok v)`. Marks `scope` closed on exit. |
| `scope-spawn` | `∀a. Scope -> (Unit -> a) -> Task a` | Spawns a task owned by `scope`. Traps `"task scope is closed"` if `scope` has exited or been cancelled. |
| `sleep` | `Int -> Unit` | Suspends current task for `ms` milliseconds via the timer thread without blocking a worker OS thread. `ms < 0` traps `"sleep duration must be non-negative"`. `ms == 0` yields once. |
| `chan-new` | `∀a. Int -> Chan a` | Creates a typed channel with capacity `cap` (`0` = rendezvous, `> 0` = bounded FIFO). `cap < 0` traps `"channel capacity must be non-negative"`. |
| `chan-send` | `∀a. a -> Chan a -> Bool` | Sends `val` into `ch`, suspending when full (or until a receiver arrives for `cap == 0`). Returns `true` if sent, `false` if `ch` is closed (or closes while blocked). |
| `chan-recv` | `∀a. Chan a -> Option a` | Suspends until an item is available or `ch` is closed & empty. Returns `(Some val)` or `None` once closed and drained. |
| `chan-try-send` | `∀a. a -> Chan a -> Option Bool` | Non-blocking send: `(Some true)` = sent, `(Some false)` = closed, `None` = would block. |
| `chan-try-recv` | `∀a. Chan a -> Option (Option a)` | Non-blocking recv: `(Some (Some v))` = received, `(Some None)` = closed & drained, `None` = empty/would block. |
| `chan-close` | `∀a. Chan a -> Unit` | Idempotently closes `ch`, waking all blocked senders (`false`) and receivers (`None` once buffer drains). |
| `select-recv` | `∀a r. (Option a -> r) -> Chan a -> SelectArm r` | Constructs a receive arm. |
| `select-send` | `∀a r. a -> (Bool -> r) -> Chan a -> SelectArm r` | Constructs a send arm. |
| `select-after` | `∀r. Int -> (Unit -> r) -> SelectArm r` | Constructs a timeout arm (`ms < 0` traps `"sleep duration must be non-negative"`). |
| `select` | `∀r. [SelectArm r] -> r` | Blocks until at least one arm is ready (`[]` traps `"select requires at least one arm"`), atomically commits **exactly one** ready arm (fair tie-breaking), cancels unarmed timers, and invokes the chosen handler. |
| `try-select` | `∀r. [SelectArm r] -> Option r` | Non-blocking poll: commits one immediately-ready arm and returns `(Some (handler res))`, or `None` if no arm is ready (`[]` returns `None`). |

---

## 2. Execution Engine & Memory Model

### 2.1 Multi-Core M:N Preemptive Scheduler
- A `Runtime` owns:
  - A pool of `N` worker OS threads (`available_parallelism`, configurable for deterministic tests).
  - A runnable task queue (`Mutex<VecDeque<TaskId>>` + `Condvar`) and a generic `ParkToken` / `Waker` mechanism so parked tasks can be woken from channels, `select`, `task-await`, timers, cancellation, or (in Phase C) an I/O reactor without scheduler changes.
  - A dedicated `std`-only **timer thread** (`Mutex<BTreeMap<Instant, Vec<TimerEntry>>>` + `Condvar::wait_timeout`) driving `sleep` and `select-after` with $O(\log T)$ cancellation.
  - Shared immutable code & generation state (`Arc<RwLock<CodeStore>>` / atomic active `Arc<GenTable>`).
- **Preemption & Fuel Slices:**
  - Each runnable task executes a slice (e.g. `4_096` VM loop/call ticks) on a worker thread, then yields back to the runnable queue if still active — preventing CPU-bound tasks from starving others.
  - Cooperative/preemptive cancellation checks run at every safepoint (calls, backward `JumpLoop` jumps, and wakeup from any park). Cancelled tasks unwind cleanly through `with-scope` `NativeFrame`s and terminate with `TaskCancelled`.

### 2.2 Isolated Per-Task Heaps & Cross-Task Transfer
- Every task owns a private `Heap`, `stack`, `locals`, and `frames` — GC is strictly per-task with **zero stop-the-world GC pauses** across cores.
- **Value transfer (`transfer_value`)** across `task-spawn`, `scope-spawn`, `task-await`, `chan-send`, and `select-send`:
  - Uses a cycle-preserving memo table (`HashMap<GcId, GcId>`) so cyclic `LetRec` closures transfer faithfully without infinite recursion and with **zero cross-heap `GcId` sharing**.
  - Unboxed primitives (`Int`, `Bool`, `Unit`, `Char`, `Global(GlobalId)`) copy trivially.
  - `Chan(ChanId)` and `Task(TaskId)` transfer as lightweight thread-safe capability handles (`Arc`-backed runtime IDs).
  - `Bytes` obeys the Phase A3 anti-leak rule: tight views (`start == 0 && len == buf.len()`) transfer **zero-copy** via `Arc::clone(&buf)`; sparse sub-slices compact via `BytesView::compact()` before crossing the boundary so a receiver never retains a sender's giant backing buffer.
  - Channel buffers store transferred values in a channel-owned portable/detached representation (or private transfer slab) so neither sender nor receiver heap ever pins the other!
  - `Scope` handles are **task-local** (bound to their `with-scope` dynamic extent); transferring a `Scope` into a `Chan` or returning it across a task boundary marks/keeps it bound to its lexical scope (and once the scope exits, `scope-spawn` traps `"task scope is closed"`).

---

## 3. Live Updates, Repair Mode & Revision GC

### 3.1 Compatible Live Edits (BEAM-Style Hot Swap)
- `LiveSession` publishes compatible generations by atomically updating the `Runtime`'s active `Arc<GenTable>`.
- Every running task refreshes its `GenTable` handle at its next safepoint (slice boundary / global dispatch), so tail-recursive background loops (e.g. HTTP servers, workers) automatically run the new handler on the next top-level call without restarting.

### 3.2 Incompatible Live Edits & Quiescent Safepoint Scan
- When analyzing or committing a potentially incompatible edit:
  1. `LiveSession` requests a **quiescent safepoint pause** on the user `Runtime` (active workers pause at their next fuel slice / park boundary; parked tasks are already quiescent).
  2. `obstacles::scan` inspects **user roots + paused live tasks (heaps, operand stacks, locals, active call frames) + live channel buffers**.
  3. Any task or channel retaining an old `TypeId` or incompatible `DefId` signature/closure surfaces as a structured condition in `*gneiss-repair*` with deterministic paths (`Task(TaskId)` / `ChanBuffer(ChanId, usize)`).
  4. Unrelated tasks and channels produce **zero** obstacles and resume undisturbed once the scan or atomic commit finishes.
- **Repair actions:**
  - Add `repair-cancel-task` (`(req id repair-cancel-task (candidate N) (expected-gen G) (task T))`) to cancel an affected background task atomically at commit time (alongside existing `repair-release-root` and `repair-replace-root`).
  - Emacs `*gneiss-repair*` displays live task/channel obstacles cleanly and binds `x` on a task obstacle to stage `repair-cancel-task`.
- **Revision GC (`gc-revisions`):**
  - Traces `CodeId` / `RevisionId` reachability across user roots, paused live task stacks/heaps, and live channel buffers so bytecode in use by any running task or queued closure is never reclaimed.

---

## 4. Delivery Slices & Acceptance Cases

### Slice B1 — Lean 4 VDD (`formal/GneissCore/`)
1. Extend `Syntax.lean`, `Program.lean`, `Verify.lean`, `Sexp.lean`, `Runtime.lean`, `Primitives.lean`, `PrimitiveTyping.lean`, `PrimitiveSoundness.lean`, `ValueTyping.lean`, `SemanticTyping.lean`, `StateTyping.lean`, `Soundness.lean`, and `Audit.lean` with `TASK_ERROR` (`TypeId(4)`), `PrimType.scope`, `CoreType.{chan, task, selectArm}`, and all 18 concurrency primitive signatures (keeping `verifyExpr_sound`, `type_safety`, and `live_update_preservation` proved with **0 `sorry`** and **0 custom axioms**).
2. Add **`formal/GneissCore/ConcurrencySpec.lean`** (registered in `Audit.lean`, 0 `sorry`, 0 custom axioms) modeling and proving:
   - **Transfer soundness:** Cycle-preserving graph transfer between isolated `HeapSpec.Heap`s preserves `HeapWF`, exact `Accounted` byte totals, `BytesView` retention bounds (`compact` tight backing), and strict heap disjointness (no foreign `GcId` references).
   - **Channel & `select` state-machine safety:** Bounded capacity (`buf.length ≤ cap`), FIFO delivery, idempotent close (buffered items drain before `None`, sends on closed channels return `false`), and `select` commits **at most one** ready arm atomically.
   - **Concurrent live-update preservation:** In a multi-task + channel configuration, if no live root, task frame/heap value, or buffered channel message references any removed `TypeId` or incompatible `DefId`, atomically upgrading the shared `GenTable` preserves typing of every task and buffered message.
3. **B1 Verification Gate:**
   - `cd formal && lake build` (0 warnings, 0 `sorry`, standard axioms only).
   - `GNEISS_REQUIRE_FORMAL=1 cargo test --test formal_parity` passes (existing 16/16 parity preserved with zero regressions).

### Slice B2 — Core IR, Compilers & Multi-Core M:N Runtime
- Implement `TASK_ERROR`, `PrimType::Scope`, `CoreType::{Chan, Task, SelectArm}`, and all 18 `PrimOp`s in Rust (`src/core/`, `src/resolve.rs`, `src/types/`, `src/vm/`) and self-hosted compiler (`compiler/gneiss/compiler/*`).
- Upgrade `CodeStore` / `GenTable` sharing for multi-threaded execution (`Arc`), implement the `std`-only M:N preemptive scheduler + timer thread + `Chan`/`Task`/`SelectArm`/`Scope` runtime + cycle-preserving cross-heap `transfer_value` with `BytesView::compact`.
- Enforce concurrency disabled in `eval-sandbox` and Harness VM.
- **B2 Acceptance Tests (`tests/concurrency.rs` & `tests/formal_parity.rs`):**
  - `B1` Formal parity: Lean & Rust verifiers agree on positive and hostile negative Core programs using `Chan`, `Task`, `SelectArm`, `Scope`, `TaskError`.
  - `B2` True multi-core parallelism & preemption: CPU-bound worker tasks make concurrent progress without starving a peer task; fuel-slice preemption prevents infinite loops from blocking sibling tasks.
  - `B3` Channels & backpressure: rendezvous (`cap == 0`) handoff, bounded FIFO (`cap > 0`) backpressure, idempotent `chan-close` draining buffered values before `None`, `chan-try-send`/`chan-try-recv` all 3 states.
  - `B4` `select` & `try-select`: multiplexing `select-recv`, `select-send`, and `select-after` dynamically over `[SelectArm r]`; fairness across ready arms; timer cleanup on early win.
  - `B5` `with-scope` & cancellation: normal wait for all children; child trap cancels siblings, tears down cleanly, and returns `(Err (TaskTrapped ...))`; escaped `Scope` traps `"task scope is closed"`; `task-done` signals completion/failure in `select`.
  - `B6` Cross-heap transfer & anti-leak `Bytes`: cyclic `LetRec` closures survive transfer & per-task GC independently; sending a small slice of a 2 MiB `Bytes` compacts it before crossing the channel so the receiver's `peak_live_bytes` stays tiny.
  - `B7` Sandbox & Harness boundary: `eval-sandbox` and Harness VM reject concurrency primitives cleanly.

### Slice B3 — Live Updates, Repair Mode & Stdlib (`stdlib/gneiss/{task,chan}.gneiss`)
- BEAM-style atomic `GenTable` upgrade for running user tasks.
- Quiescent safepoint pause for `obstacles::scan` & `gc-revisions` over live tasks + channel buffers; `repair-cancel-task` protocol + Emacs `*gneiss-repair*` support.
- Staged-publication rollback cancelling tasks spawned by a failed module initializer.
- Stdlib modules:
  - `stdlib/gneiss/task.gneiss`: `par-map`, `race`, `timeout`, `supervise` (OTP-style bounded restart loop).
  - `stdlib/gneiss/chan.gneiss`: `fan-in`, `pipeline`, and Box-1 `syntax-rules` `select` macro.
- **B3 Acceptance Tests:**
  - `B8` Live BEAM hot-swap: a running background worker loop spawned from the REPL picks up a compatible edit to its handler on the next message without restarting.
  - `B9` Incompatible live edit with running task & buffered channel: `obstacles::scan` flags the affected task/channel while leaving an unrelated background task undisturbed; `repair-cancel-task` resolves the obstacle and commits cleanly.
  - `B10` Revision GC safety: `gc-revisions` retains bytecode referenced by a running task or buffered closure and reclaims it once the task finishes/drains.
  - `B11` Failed initializer rollback: a module initializer that spawns a task and then traps cancels the staged task on rollback.
  - `B12` Stdlib integration: `task.par-map`, `task.race`, `task.timeout`, `task.supervise`, `chan.fan-in`, `chan.pipeline`, and `chan.select` macro end-to-end tests + Emacs ERT tests for task obstacle repair.
