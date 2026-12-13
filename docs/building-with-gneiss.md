# Building with Gneiss

**Working roadmap · December 2026 · First milestone: a depot CLI**

Spend the next stretch building and maintaining applications in Gneiss. Use
the experience to make the standard library reliable, pleasant to call, and
fast on ordinary code. Follow awkward or expensive operations through the
implementation and simplify the paths behind them.

The compiler is already a substantial Gneiss program. It exercises symbolic
processing especially well. We need comparable experience with programs that
consume untrusted data, hold resources, serve requests, survive failures, and
change while people use them.

This is a plan, not a language contract or a list of promised features. Update
the [owning specification](README.md) before changing behavior. Keep this page
current by checking off runnable outcomes and linking the evidence.

## How we work

Use the [standard library and tooling review backlog](stdlib-review.md) to
turn application findings into design decisions across subsystems.

1. **Write the application first.** Use a normal project, public imports, the
   documented CLI, and ordinary editor tooling. Keep going past the happy path:
   change a requirement, diagnose a failure, upgrade old data.
2. **Save the awkward call site.** Record what the author wanted to express,
   what they had to write, and what surprised them. Include the input or command
   that reproduces it. Keep one-off domain logic local.
3. **Trace one operation end to end.** Find where time, copies, state, or
   complexity accumulate. Decide whether the fix belongs in documentation, the
   application, a library, the compiler, or the runtime.
4. **Improve the smallest responsible layer.** First try deleting work or
   composing existing operations. For a new public abstraction, show a second
   use or explain the correctness hazard it prevents.
5. **Return to the application.** Replace the workaround, compare the two
   call sites, rerun the workload, and remove obsolete internals. If the change
   did not help, record why and reconsider it.

Keep one application milestone active. A library or tooling detour ends when
the blocked program works well enough to continue. Revisit completed programs
as downstream users of later changes.

## First application: Clockwork depot

Build on the [existing simulation](../examples/live-sim/README.md). It already
has a scenario parser, recurring events, persistent inventory, and policies
held as closures. A CLI, an HTTP service, and a live session can share the same
domain model. That gives us three ways to discover whether an API composes.

### 1. Run and inspect a scenario from the terminal

- [ ] From outside the compiler checkout, load the sample scenario, advance
  by a requested number of ticks, and print a deterministic inventory report.
  Document the exact commands, required grants, expected output, and exit codes.
- [ ] Exercise a missing file, malformed input, an invalid tick count, and an
  oversized file. Give the caller useful context without losing the parser's
  line and column. Verify failures leave no partial success report.
- [ ] Add a second report, such as low-stock depots sorted by stock then ID.
  Review argument parsing, `Result` propagation, ordering, collection traversal,
  string construction, and output together.
- [ ] Save small and large reproducible scenarios. Measure check, startup,
  simulation, and reporting separately on the VM and native build. Compare
  results before comparing speed.
- [ ] Publish the first before/after call site and implementation trace below.
  Turn the finished command into a reproducible cookbook example.

**First task:** run the existing sample, capture its state after a fixed number
of ticks, and use that as the CLI's reference result. Write the command with
today's APIs before designing an argument parser or a new error abstraction.

### 2. Save, restart, and recover

- [ ] Save a versioned snapshot and resume in a fresh process. Compare the next
  events and inventory with an uninterrupted run, including tied event times.
- [ ] Represent policies by explicit application data and reconstruct them on
  load. Document what cannot be reconstructed from a snapshot.
- [ ] Handle corrupt, truncated, oversized, and unknown-version files. Exercise
  a failed save and show whether the last good snapshot survives.
- [ ] Change the model once and load an older fixture. Use the experience to
  decide what belongs in filesystem APIs, JSON or other codecs, error context,
  and application-specific migration.

### 3. Serve the same model over HTTP

- [ ] Read inventory and submit commands over loopback using `gneiss.net`,
  `gneiss.flow`, and `gneiss.http`. Start with the implemented framing subset;
  check the [stdlib contract](stdlib-contract.md) against actual exports as
  HTTP support lands.
- [ ] Give state transitions a single owner. Specify what a successful response
  promises about durability and what a client can infer after a disconnect.
- [ ] Exercise concurrent clients, slow readers, invalid bodies, cancellation,
  and shutdown. Verify bounded work, resource release, and continued service
  after a bad request.
- [ ] Compare the common handler with a streaming one. Can an author tell who
  owns the connection, when the body is consumed, and whether reuse is legal?
  Measure throughput, tail latency, and memory under a repeatable load.

### 4. Change the rules with state in hand

- [ ] Replay a recorded request sequence through the same handlers in a live
  session. Retain a populated depot and a policy closure. Change a rule, then
  make an incompatible edit and inspect the affected callers and roots.
- [ ] Demonstrate that the old generation remains usable during repair. Stage
  the changes, publish together, and verify the next result and retained state.
- [ ] Compare explicit snapshot migration with live repair. Record exactly
  which values had to be rebuilt, released, or manually inspected.
- [ ] Identify the smallest missing facility for doing this with real clients.
  An [active evaluation](stage5-contract.md) sees one generation throughout;
  a long-running accept loop does not automatically pick up edits. Specify and
  test a publication boundary before claiming live service updates.

The eventual demonstration: change a running service's rules and data model,
explain what prevents an unsafe update, and preserve meaningful application
state through the repair. Record any interruption visible to clients.

## The standard library quality bar

Review whole tasks, including imports and error handling. A short function name
does little for a caller who must manually coordinate five other operations.

| Question | Evidence to bring to review |
| --- | --- |
| Is the common case easy to express? | A real call site with qualified imports, predictable argument order, useful partial application, and few adapters. Show the failure path too. |
| Can the caller predict behavior? | Specify empty inputs, limits, ordering, duplicates, overflow, byte versus character offsets, and error context where relevant. |
| Is resource ownership obvious? | Identify who acquires, borrows, consumes, and releases. Exercise success, early return, error, cancellation, and partial I/O as applicable. |
| Does the obvious implementation scale? | State expected complexity, copies, retained storage, and buffering. Compare increasing input sizes and a straightforward alternative. |
| Can another author find and use it? | A runnable example, a concise contract, and a second caller that can use the public API without copying internal helpers. |

Start with the modules the depot exercises: text and bytes, parsing, collections
and ordering, `Option` and `Result`, then files, streams, networking, and HTTP.
For each family, look for inconsistent conventions, missing compositions,
overlapping helpers, and cases where the fastest idiom is the least obvious.
Keep a bounded or streaming path available for large inputs.

## Clean up the paths behind the APIs

Use this table as a coverage map. Each review follows a concrete operation
across boundaries. Record why distinct paths exist before merging or removing
them. Mark an area reviewed only with a linked trace and a regression check.

| Area | Starting trace | Look for |
| --- | --- | --- |
| Project and CLI | Same project through check, run, build, and REPL | Repeated discovery, inconsistent defaults, divergent errors |
| Compiler and tools | Import one helper; edit one function | Repeated parsing, whole-tree passes, import cost, mismatched source spans |
| Standard library | Read a scenario and render a report | Repeated scans, intermediate vectors, growing concatenations, retained byte views |
| Core and backends | Follow a collection operation into VM, native, and supported JS output | Redundant lowering, avoidable closure allocation, inconsistent edge behavior |
| Host I/O and scheduling | Cancel a partially read request | Duplicate buffering, split ownership, missed wakeups, competing cleanup paths |
| Live development | Edit, reject, repair, publish, release | Full rebuilds on small edits, stale caches, retained revisions, differences from a clean compile |
| Tests and documentation | Reproduce an application failure from the public entry point | Duplicate fixtures, private-only coverage, stale instructions, missing failure assertions |

Prefer one owner for each decision and one place to enforce each invariant.
Keep independent checks where independence matters: the frozen bootstrap seed,
the Core verifier, backend parity checks, and clean compilation as a reference
for incremental work. Preserve exact dependencies, eager initialization, and
observable failures. Follow the [architecture boundaries](architecture-decisions.md)
and [code design guide](code-design.md).

### Measurement and completion

Record the revision, machine, build mode, backend, worker count, input sizes,
cache state, command, and number of runs. Separate cold compilation, warm
rechecks, startup, and steady-state work. Report medians and spread; use tail
latency for requests. Include allocations, peak memory, or retained state when
they explain the cost. Mark unavailable measurements explicitly.

Use small, typical, and stress inputs. Vary one dimension at a time: event count
with fixed depot count, then depot count with fixed events. Check output equality
and error behavior first. Establish a baseline before setting budgets. Keep
timing experiments separate from deterministic regression tests under the
[testing policy](testing.md).

A cleanup is complete when the application uses the improved path, the original
failure or cost is covered, and the review can name the work or complexity
removed. Record any tradeoff, including slower compilation or higher retention.
For public API changes, provide a migration example and account for existing
callers before retiring the old path.

## What to build after the depot

Choose the next program by the most important unanswered question.

| Program | Question |
| --- | --- |
| Recursive text search CLI | Can we traverse files, scan bytes, report matches, and pipeline output with bounded memory? |
| SQLite-backed service | Can we integrate an external library with clear lifetimes, transactions, cancellation, and deployment? |
| Interactive simulation | What numeric types, clocks, profiling, and state inspection does a responsive program actually need? |
| Language server in Gneiss | Can editors reuse compiler diagnostics, incremental queries, and live inspection over JSON without a second frontend? |
| Long-running multiplayer server | What happens to latency, memory, fault isolation, and update safety over hours of concurrent use? |

### Backlog to draw from

These are candidates to validate against applications. Pull work forward when
it blocks a milestone or a recurring workaround has a clear owner.

- **Getting started:** accurate backend documentation, installable toolchain
  and sysroot, project creation, application test discovery, generated API docs.
- **Everyday libraries:** JSON and typed codecs, numeric support, dates and
  calendars, regex, processes, DNS and TLS, database access.
- **Sharing and integration:** versioned dependencies, lockfiles, reproducible
  installation, and a bounded foreign-library interface informed by a real binding.
- **Diagnostics and performance:** contextual errors, source stack traces,
  logging, benchmark tooling, allocation and CPU profiles, fiber inspection,
  compile-time and import-cost reports.
- **Live development:** editor integration, affected-test feedback, value and
  closure exploration, typed migration, session persistence, history and rollback.
- **Language experiments:** error propagation, record updates, interpolation,
  generic traversal and derivation, numeric abstraction, typed holes. Try the
  library or elaboration approach first and keep the motivating program.

## Working notes

Add one entry per finding. Link larger traces or benchmark data rather than
copying them here. Keep unresolved findings visible when moving to a new phase.

| Status | Workload and question | Next action / evidence |
| --- | --- | --- |
| Next | Depot CLI: how much glue surrounds the simulation? | Capture the fixed-tick reference result and write the first terminal report. |
| Open | Import cost: what does one qualified vector helper cost today? | Repeat the [historical comparison](archive/design-review-2026-12.md#the-cost-of-one-import) on the current revision; keep eager initialization observable. |
| Open | External project: can a new user install, test, and build it? | Follow the published instructions from a clean directory and record every undocumented step. |

For each completed entry capture **before → after**, the responsible layer,
the regression check, measured cost where relevant, and the decision to keep,
revise, or remove the change.
