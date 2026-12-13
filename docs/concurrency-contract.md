# Phase 2 — structured concurrency

This is the normative design for 2b (M:1) and 2c (M:N). Phase 2a specifies
and proves the scheduler safety model before implementation. The [Core
contract](core-contract.md) continues to govern sequential code. No Stage 0
seed changes or changes to legacy `io-*`, bootstrap programs or their tests.

## Language and ABI

Immutable user data (no refs, mutable arrays or fields) needs no user locks.
Use direct calls, one API, no Domain, DomainMgr, DomainChan, async coloring,
shift/reset, first-class resumptions or unsafe Rust. Recoverable failure is
`Result e a` with ordinary unified `do`. No try/catch: panic, division by zero,
bounds failures and invalid switch use unwind as uncatchable VM `Trap`s to
Fiber, Switch or REPL eval boundaries only.

Below is ABI notation (right-associative arrows, lowercase variables universally
quantified per line, `[a]` vector). Opaque primitive type constructors of arity
zero are `Switch Source Sink Clock Fs Net`; unary, invariant constructors are
`Fiber a` and `Chan a`. Flow denotes the Source/Sink interface. Remaining
types are ordinary reserved nominal declarations, fields and constructor tags
in listed order, starting at zero:

```
FiberError     = Trapped String | Cancelled
ChanError      = ChanClosed
SelectCase a   = Send (Chan a) a | Recv (Chan a)
SelectResult a = Sent Int (Result ChanError Unit) | Received Int (Result ChanError a)
Env            = { clock: Clock, fs: Fs, net: Net, stdin: Source, stdout: Sink }

with-switch       : (Switch -> a) -> Result FiberError a
switch-on-release : Switch -> (Unit -> Unit) -> Unit
fiber-fork        : Switch -> (Unit -> a) -> Fiber a
fiber-fork-daemon : Switch -> (Unit -> a) -> Fiber a
fiber-await       : Fiber a -> Result FiberError a
fiber-cancel      : Fiber a -> Unit
fiber-yield       : Unit -> Unit
chan-make         : Int -> Chan a
chan-send         : Chan a -> a -> Result ChanError Unit
chan-recv         : Chan a -> Result ChanError a
chan-try-send     : Chan a -> a -> Option (Result ChanError Unit)
chan-try-recv     : Chan a -> Option (Result ChanError a)
chan-close        : Chan a -> Unit
select            : [SelectCase a] -> SelectResult a
flow-read         : Source -> Int -> Result String Bytes
flow-read-until   : Source -> Bytes -> Int -> Result String Bytes
flow-write        : Sink -> Bytes -> Result String Unit
flow-close        : Sink -> Result String Unit
flow-close-source : Source -> Result String Unit
clock-now-ms      : Clock -> Int
clock-sleep-ms    : Clock -> Int -> Unit
with-env          : (Env -> a) -> a
mock-clock        : Int -> Clock
mock-source       : Bytes -> Source
mock-sink         : Unit -> Sink
mock-contents     : Sink -> Bytes
mock-env          : Clock -> Source -> Sink -> Env
fs-subdir         : Fs -> String -> Result String Fs
fs-read           : Fs -> String -> Int -> Result String Bytes
fs-write          : Fs -> String -> Bytes -> Result String Unit
net-connect       : Net -> String -> Int -> Result String (Pair Source Sink)
net-listen        : Net -> String -> Result String Net
net-local-addr    : Net -> Result String String
net-accept        : Net -> Int -> Result String (Pair Source Sink)
net-close         : Net -> Result String Unit
```

Core adds only primitive type heads (canonical `(prim "Switch")` etc. for
nullary heads, `(fiber T)` and `(chan T)` for unary), schemes and protected
prelude layouts. Verify exact arities, recurse through arguments for depth,
scope, substitution, footprint and exact dependency collection. Reject forged
layouts. No new expression, unification or inference in `core::verify`.
Treat allocation/effectful calls as expansive; never generalize a channel
allocation across element types. Keep handles abstract and non-serializable.

## Operational rules

* Each evaluation starts a fresh root. `with-switch` creates an Open child of
  the current scope and runs its body there. Fork registers before enqueue,
  returning a repeatably awaitable handle. Only Open accepts forks or hooks.
  A normal body return joins normal children, then cancels remaining daemons;
  exit moves Open → Cancelling → Closed. No reopening or ID reuse. Successful
  exit returns Ok body value. A child trap records Done (Err (Trapped msg))
  first, then cancels the owning subtree including the body. Preserve the
  first trap in scheduler order for the switch result (ahead of cancellation);
  siblings get Cancelled, never the child's trap. A nested switch's returned
  Err is ordinary data. Outside live roots survive. Explicit fiber cancellation
  is idempotent, targets that fiber and its dynamic nested scopes, leaves
  terminal outcomes intact. Await parks until Done; cancellation of the caller
  terminates the caller, not the target. No implicit deadlock recovery.
* Cancellation atomically marks all still-open descendants Cancelling, revokes
  outstanding wait tickets (including timers and I/O), wakes blocked fibers
  to terminate with Err Cancelled, and stops runnable ones at safe points.
  Drain inside out after all owned fibers terminate and children close. Pop
  release closures LIFO exactly once, masked against cancellation; a cleanup
  trap records failure and continues draining. Close only with no pending or
  executing cleanup. No guarantee of termination for divergent hooks.
* Channels are FIFO, capacity ≥ 0; zero requires synchronous handoff.
  Match oldest opposite waiter first on send, otherwise append if space,
  else park. Receive oldest buffered item and admit oldest blocked sender
  into freed space, else take oldest sender directly, else park. Success
  returns Ok. Idempotent close rejects sends, delivers remaining queue before
  EOF and wakes unmatched waiters with Err ChanClosed. Try returns None
  exactly when it would park, Some otherwise. Select commits one ready
  operation (including closed errors), returning zero-based index and result;
  lowest ready index wins ties. If none ready, register one ticket across
  cases; a winning match removes all alternatives atomically, never pairing
  a ticket with itself.
* GC retains capability state only for surviving handles and clocks with
  pending timers. Dropping a mock environment frees its unreferenced endpoints;
  a sleeping fiber still wakes even after dropping its last clock handle.
  IDs are monotone; exhaustion traps rather than aliasing an earlier handle.
  Timer queues are ordered by deadline per virtual clock and globally for
  live time. Cancellation removes the queued deadline; simultaneous wakes
  follow ticket order.
* `with-env` passes the host's explicit capability record. See
  [host authorities](#host-authorities) for Fs and Net. Read at most the positive
  limit, empty Bytes only on EOF; write all bytes in order. Close either
  endpoint idempotently using its typed close operation. Closed access returns
  Err "flow closed"; other host failures return Err with host message.
  Clock is monotonic milliseconds; sleep until now + nonnegative delay
  (checked addition, zero yields). SandboxHostIo in `define-test` supplies
  virtual time starting at 0, empty input, capturing output and denied
  real filesystem/network. Mock constructors create independent virtual
  clocks starting at the supplied nonnegative time, finite Bytes inputs,
  empty accumulating sinks and a denied Fs/Net Env using the supplied
  endpoints and clock. Contents snapshots even after close; live sinks trap.
  Advance idle virtual time by minimum remaining delay; ties by ticket ID.
  A pending host operation prevents a deadlock diagnosis but does not stop
  idle virtual time. CAP-5: a mock-clock sleeper can cancel a pending accept
  before its real timeout on one or multiple workers.
* 2b: scheduler exclusively owns each suspended `stack`, `locals` and
  byte/native `frames` Vec. FIFO runnable queue, one entry per ready fiber;
  yield or 1024 bytecode steps requeues at tail. Poll nonblocking completions
  each turn, enqueue simultaneous wakes in ticket order. Bound native work
  between polls; no blocking host call on worker. With finite turns each
  queued fiber runs eventually. Separate total evaluation fuel from slice
  replenishment. Ctrl-C (`Arc<AtomicBool>`) or exhausted evaluation budget
  cancels the root at next poll; use independent cleanup fuel and report
  exhaustion as a cleanup trap. Pin immutable GenTable snapshot through
  evaluation and drain; publish compatible generations between evaluations,
  retain referenced code revisions and apply existing live repair rules.
* Mark all runnable, running and parked stacks, locals, native frame
  accumulators/captures, retained Done results, hooks, channel buffers,
  wait payloads, select cases, pending host completions, globals and live
  roots before sweeping the handle-indexed slab; follow object edges to
  closure. Retain terminal entries while referenced. Done is never resumed.
* 2c: N symmetric peer OS workers, local ready queues and stealing of
  transferable work, isolated slabs. Never send a raw GcId, Rc, or suspended
  local stack. Each worker owns the Switch, Fiber and Chan objects it creates
  (worker 0 owns the root evaluation and HostIo). Pin local Switch capabilities
  and work capturing one; remote fork/control uses owner-routed IDs, never
  copies the local object. Route Fiber, Chan, Flow and capability operations by
  stable owner/ID with owner-serialized commits and atomic single-winner ticket
  claims (including cross-owner select). Transfer immutable graphs with a
  forwarding table (reserve before traversing cycles), remap every edge; keep
  `PersistentMap` on local `Rc` and copy map subtrees through the forwarding
  table; share only immutable `Arc<[u8]>` backing with unchanged interval,
  `Arc<CodeStore>` / `Arc<Program>` snapshots and `Arc<GenTable>` metadata free
  of local handles. Workers materialize zero-capture top-level functions
  directly from shared code metadata and lazily copy heap-valued module globals
  from worker 0 on first read, caching them per generation. Root messages
  through acknowledgement and track remote handle leases. Fall back to owner
  execution/proxy routing for nontransferable work. Spin up worker threads
  lazily on the first transferable fork; CLI `run` / `run-core` default to
  available parallelism, tests and live `repl` / `serve` default to 1 worker,
  and `--workers <N|auto>` overrides the worker count without adding surface
  language API.

## Acceptance matrix (implementation gates)

Run in deterministic M:1 and with forced remote placement where transferable
in M:N. Test the following observations, not timing thresholds.

| ID | Program / schedule | Required observation |
|---|---|---|
| CC-P1 | Fork `42`, await twice in a switch, return the second result | `Ok (Ok 42)`; one execution |
| CC-P2 | Capacity 1, send 1 then 2 before consumer starts | second parks; receives 1 then 2 |
| CC-P3 | Capacity 0, try send 7, park receiver, retry send | None then Some (Ok ()); receiver gets Ok 7 |
| CC-P4 | Enqueue 9, close twice, try receive twice then send | Some (Ok 9), Some (Err ChanClosed), Err ChanClosed |
| CC-P5 | Select two ready receives, then park a two-channel select and send to second | index 0 then 1; no losing consumption or stale ticket |
| CC-P6 | Fork a yielding normal child and a blocked daemon, register hooks A then B | normal finishes, daemon Cancelled, B then A before return |
| CC-P7 | Child panics `"boom"` after sibling parks; retain both handles outside | trapped child and switch report Trapped `"boom"`, sibling Cancelled, cleanup once |
| CC-P8 | Ctrl-C root with nested blocked send, receive and await on independent objects | all tickets removed, descendants closed, retained REPL value still readable |
| CC-P9 | Two CPU loops record first two slices each, one also explicitly yields | FIFO tail rotation; independent total fuel remains charged |
| CC-P10 | Sandbox clock 0, sleep 5, read mock `abc` with limit 2, write to mock sink | time 5, snapshot `ab`, next reads `c` then empty |
| CC-P11 | Force GC with a parked sender, queued closure, captured hook and retained Ok; publish compatible edit after drain | all values callable/readable, pinned run sees old code, next evaluation sees new |
| CC-P12 | Transfer shared ADT graph containing sliced Bytes and channel ID, steal pure task | destination-local edges with sharing, same backing and interval, routed reply; local Switch capture pins |

Negative spans are **exact source slices**: assert file ID and half-open UTF-8
byte range from opening through matching closing parenthesis of the unique
shown occurrence, including the closing byte. In a standalone probe this is
`[0, byteLength(slice))`. Bind `s` to the specified switch, `f` to a
`Unit -> Int` thunk, `h` to `Unit -> Unit`, `clk` to a mock clock, `src`
to a mock input and `out` to live stdout. Give polymorphic results concrete
context (`Chan Int`, `SelectResult Int`). Check the Trap at origin before
boundary conversion; no language catch is required.

| ID | Exact slice | Setup | Exact required substring |
|---|---|---|---|
| CC-N1 | `(fiber-fork s f)` | escaped Closed | `switch is closed` |
| CC-N2 | `(fiber-fork-daemon s f)` | escaped Closed | `switch is closed` |
| CC-N3 | `(fiber-fork s f)` | Cancelling, from hook | `switch is cancelling` |
| CC-N4 | `(switch-on-release s h)` | Cancelling, from hook | `switch is cancelling` |
| CC-N5 | `(chan-make -1)` | negative capacity | `negative channel capacity` |
| CC-N6 | `(select [])` | no alternatives | `empty select` |
| CC-N7 | `(flow-read src 0)` | zero request | `nonpositive read limit` |
| CC-N8 | `(clock-sleep-ms clk -1)` | negative delay | `negative sleep duration` |
| CC-N9 | `(mock-clock -1)` | negative start | `negative clock start` |
| CC-N10 | `(mock-contents out)` | live sink | `expected mock sink` |

Use the same state-specific messages for either fork kind and hook
registration. Deadline overflow uses the existing `Int overflow` trap at
the sleep call (CC-N11: sleep 1 ms on a mock clock starting at `i64::MAX`).
Separately require hostile Core rejection of wrong head arities, payload
substitutions, forged constructors and non-exact dependencies at the existing
verifier gate.

## Proof map and limits

The [model](../formal/GneissCore/Concurrency.lean) and [executions](../formal/GneissCore/ConcurrencyExamples.lean)
extend the [formal contract](formal-contract.md). Names below have prefix
`GneissCore.Concurrency.`; all are in the [kernel audit](../formal/GneissCore/Audit.lean).

| Safety property | Audited theorems |
|---|---|
| Injective scope paths, no proper ancestry cycles | `forest_acyclic` |
| Typed scheduler state, forest phase order, bounded queues, wait targets, hook validity and closed-scope drain across every transition | `step_preserves_wf`, `steps_preserves_wf` |
| Fresh, monotone allocation and terminal result stability | `allocation_monotone`, `done_fiber_irreversible` |
| Both fork kinds start at a fresh slot when Open and are denied without allocation after Open | `open_switch_fork_step`, `closed_switch_cannot_fork` |
| No nonterminal descendants, unclosed children or pending releases | `close_switch_no_orphans` |
| Irreversible phase order, cancellation down the tree and blocked ticket termination | `cancel_monotone`, `cancel_propagates_to_subtree`, `root_cancel_terminates_blocked_waiters` |
| Trap recorded only on offender, siblings stopped, outside fibers and retained roots unchanged | `trap_isolated_to_switch` |
| Stack/local/frame, send waiter, Ok result, buffer and hook mark seeds | `live_fiber_values_reachable`, `channel_values_reachable`, `hook_values_reachable` |
| Exact Core typing and Bytes view retained, offsets address the copied nodes, all relocated edges local and in bounds, local switch rejected | `relocated_slot`, `copy_pure_value_preserves_typing_and_disjoint_heap`, `copy_rejects_local_switch` |
| Kernel-reduced concrete witnesses | `Examples.producer_consumer`, `Examples.trap_cleanup`, `Examples.escaped_fork_rejected`, `Examples.bytes_copy` |

`World` fixes a finite topology, channel layouts and a trace's allocation
schedule. Parent is the longest present strict path prefix. Switch, channel
and fiber IDs inhabit separate tables; only indices below `next` denote
allocated fibers. A successful fork uses the next site's owner, daemon flag
and result type. `MachineWF` combines intrinsic invariants of `Machine`
(dependent slot types using `HasTypeVal`, bounded queues including zero,
typed send payloads, typed Unit hooks) with dynamic `ordered`, `valid` and
`drained` predicates. Root enumeration is derived, never an assumed cache
invariant. A ticket is the fiber's blocked state, so terminalization also
unlinks it. `Step.instruction` lifts `Local` operations; `Step.transfer` and
`Step.selectReady` lift committed `Transfer`s. Closure execution is abstract:
one release transition consumes one head through completion or trap. A
cancellation step summarizes the safe-point rendezvous through wake and
termination. The no-orphan result holds in **any** well-formed closed state.

This is a safety abstraction, not a proof of eventual scheduling, FIFO choice,
deadlock freedom, cleanup termination, host behavior or a Rust refinement.
It projects away bytecode control, error-tag delivery, ticket arbitration and
I/O. Existing Core typing covers sequential payloads; concurrent handles are
scheduler indices, not new `RuntimeValue` cases. The copy model takes an
already classified closed region with typed erased payload, separate physical
edges and consistent Bytes views. It proves relocation, not graph discovery,
Arc identity or thread synchronization. The collector must actually trace
the enumerated roots. The matrix owns those implementation obligations;
the proofs do not claim the future primitive ABI already passes parity.

## File ownership and sequencing

Each row has exclusive write ownership. Land shared interfaces first; feature
workers use those interfaces, with wiring changes returned to their owner.

| Slice | Files | Gate |
|---|---|---|
| 2b ABI | `src/core/**`, `src/vm/prims.rs`, `compiler/gneiss/compiler/**`, `formal/GneissCore/{Syntax,Verify,Runtime,Primitives,PrimitiveTyping,ValueTyping}.lean`, `tests/{core_verify,formal_parity}.rs` | exact schemes, verifier parity and sequential proof updates before publication |
| 2b VM integration | `src/vm/{mod,vm,heap,runtime_prims}.rs`, `src/live/**`, `tests/concurrency_live.rs` | root marking, generation pinning, cancellation and pluggable worker backend; P8, P11 |
| 2b scheduler | `src/vm/scheduler/**`, `tests/concurrency.rs` | FIFO, scopes, channels, select; P1–P7, P9, N1–N6 |
| 2b capabilities | `src/vm/{host_io,flow,clock}.rs`, `tests/concurrency_io.rs` | deterministic mocks and nonblocking host adapters; P10, N7–N10 |
| 2c immutable metadata | `src/vm/{bytecode,compile}.rs`, `tests/worker_metadata.rs` | shareable code/generation snapshots without local heap references |
| 2c transfer | `src/vm/workers/transfer.rs`, `tests/worker_copy.rs` | closed graph relocation, leases, Bytes and local-handle checks; P12 |
| 2c dispatch | `src/vm/workers/{mod,pool,router}.rs`, `tests/worker_scheduler.rs` | stealing and owner serialization, replay P1–P12/N1–N10 |

All slices retain `#![forbid(unsafe_code)]`, the existing sequential suite
and the independent verification boundary. No implementation slice starts
as part of 2a.

## Host authorities

* CAP-1: Only a process host opting in to host authorities supplies live
  `Fs` and `Net`. Mock, sandbox, noninteractive live evaluation and default
  custom VM hosts deny them. Return `Err "filesystem denied"` or
  `Err "network denied"` before examining paths or addresses. No fallback
  to ambient seed I/O. These grants do not restrict legacy primitives.
* CAP-2: `Fs` is a directory capability, initially rooted at the process
  working directory. `fs-subdir` opens an existing directory relative to
  that handle. Absolute paths, parent traversal, and symlink escapes are
  forbidden. Use directory-relative operations, never a check followed by
  an ambient path open. `fs-read` reads through EOF with the `flow.read-all`
  byte limit/errors. `fs-write` creates or truncates a file, writing all
  bytes. It does not create directories or promise atomic replacement.
* CAP-3: `Net` is either a network grant or a restricted listener. Only a
  grant may connect or listen. Addresses are numeric `IP:port` or
  `[IPv6]:port`, with port zero allowed for bind. `net-local-addr` reports
  the listener's bound address. Only listeners support address lookup,
  accept, and idempotent close. Wrong mode returns `Err "expected listener"`
  or `Err "network denied"`; closed listener access returns `Err "listener closed"`.
  Connect and accept take a positive timeout in milliseconds (`Err "invalid timeout"`
  otherwise; `Err "timed out"` on expiry). Invalid addresses give
  `Err "invalid socket address"`. No implicit DNS or TLS.
* CAP-4: A connection returns a byte `Source` and `Sink`. Closing one
  shuts down just that direction. Preserve the usual flow EOF, error and
  close rules. Blocking work parks the requesting fiber without holding
  scheduler locks. Cancellation discards late results, releases resources
  and does not undo committed I/O. Handles follow owner routing and GC;
  transfer never upgrades denied authority. VM and native agree; JS reports
  unsupported operations as for other concurrency primitives.
* CAP-6: `flow-read-until : Source -> Bytes -> Int -> Result String Bytes`
  adds lazy per-source read buffering across all source kinds (mock, stdin,
  and TCP). Raw `flow-read` leaves the buffer unallocated until `flow-read-until`
  is used, and drains buffered bytes before issuing host reads. Trap with
  `"expected flow endpoint"` on wrong handle type, `"nonpositive read limit"`
  when limit ≤ 0, and `"empty delimiter"` when the delimiter is empty. Recheck
  closed state and host authority before returning cached bytes. Serialize
  overlapping logical reads (`flow-read` / `flow-read-until`) on the same
  `Source`: a concurrent read while another is parked returns
  `Ok (Err "source busy")`. Match delimiters incrementally in linear time across
  bounded refills (never allocate from an arbitrary `Int` limit): return
  `Ok bytes` ending with `delim` if matched within `limit`, leaving trailing
  bytes buffered; return `Ok (Err "input too large")` immediately once `limit`
  bytes are examined without a match (no extra EOF probe); return empty `Bytes`
  on clean EOF or `Ok partial` on EOF with fewer than `limit` bytes and no
  match. Closing clears the buffer and discards parked refills; cancellation
  clears the busy flag, discards late replies, and leaves no leaked native
  allocations (`live_allocs = 0`). Worker migration snapshots drain buffered
  plus remaining mock bytes completely. VM and native share framing semantics;
  JS rejects `flow-read-until` as an unsupported concurrency primitive.
