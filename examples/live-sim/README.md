# Clockwork depot: keep the image, change the rules

Live startup requires the deferred-closure purity fix from `367c956` (or later).
That fix permits parser callback construction while guarding initializer I/O.

Two depots replenish stock and ship parcels on independent recurring schedules.
A persistent `IntMap Agent` holds inventories; a leftist `Heap Event` orders work
by due tick, then depot ID (equal keys need no additional ordering). Each shipment
adds the following score and the stored policy score. Restocks earn no score.
`scenario.txt` starts four recurring events, one per tick. Its grammar is:

```text
depot <unsigned-id> stock <unsigned-stock>\n
... one or more depots, then one or more events ...
at <positive-tick> depot <id> restock|ship <unsigned-amount> every <positive-period>\n
```

Use literal newlines, including the final newline. Duplicate depot IDs, unknown
depots and zero due/period are rejected. Syntax errors include line and column.
`sim.parser` uses `gneiss.parse`'s `let-parse` and applicative `~>`/`keep`/`skip`;
`sim.model` owns the nominal types; `sim.engine` owns transitions and policies.
`step` processes one event, even if it is in the future. `run-ticks n` processes
all events due through current tick + max(0,n), then sets that exact tick.
Exhausted queues still advance time. Processing E events costs
O(E log Q + E log D), for Q queued events and D depots. The four-event sample
has bounded queue size. Retaining checkpoints shares persistent structure;
continuing either branch never mutates the checkpoint.

## 1. Boot and accumulate

Build the repository's `gneiss` executable and put it on PATH. From the
repository root, start a terminal session:

```sh
cd examples/live-sim
gneiss repl --frontend self-hosted
```

The discovered **`gneiss-project.sexp`** supplies the entry and roots. The
self-hosted frontend is required because `gneiss.parse` exports a macro. Set
`--sysroot` if your executable needs a separate sysroot.

Alternatively load `emacs/gneiss-mode.el` and `emacs/gneiss-repl.el`, enable
`gneiss-mode` and `gneiss-live-mode`, open `sim/engine.gneiss`, and run
`M-x gneiss-jack-in`. Set `gneiss-executable` or the configured sysroot if needed.
All REPL commands below work in either the terminal or Emacs `*gneiss-repl*`.
Paths are relative to the terminal working directory or Emacs session root.

```scheme
,module sim.engine
,bind world (match (io-read-file "scenario.txt") [(Ok text) (match (load-scenario text) [(Ok value) value] [(Err message) (panic message)])] [(Err message) (panic message)])
,bind world (run-ticks 1000 world)
```

In the Gneiss REPL, `(summarize world)` returns:

```text
tick=1000 events=1000 score=4000 depots=1:260,2:270
```

These are retained heap values, not source expressions replayed on demand.

## 2. Checkpoint and branch

Enter:

```scheme
,bind world-snap world
,bind branch-a (run-ticks 100 world-snap)
,bind policy (m.world-policy world)
,bind following (m.world-follow world)
,bind named routing-cost
```

`world-snap` and `world` initially reference the exact same immutable value: an
O(1) data checkpoint (the frontend request still has compilation overhead).
The checkpoint freezes data, including callback references; it does **not** freeze
the global dispatch table. Following callbacks in either branch use the active rules.

## 3. Compatible edit without a restart

In `sim/engine.gneiss`, change just the body of `routing-cost`. In Emacs publish
the form with `C-c C-c`; in the terminal enter this named declaration/definition
pair directly in the active `sim.engine` module:

```scheme
(decl routing-cost : Int -> Int -> Int)
(define (routing-cost bias amount) (+ 10 (+ bias amount)))
```

No root needs rebuilding. Enter:

```scheme
,bind branch-b (run-ticks 100 world-snap)
,bind world (run-ticks 100 world)
```

REPL `(summarize branch-a)` has tick 1100, score 4400; `branch-b` and `world`
have tick 1100, score 4900. Both started from exactly tick 1000 and process 50
shipments. Only the following callback gains 10 per shipment. `world-snap` still
has tick 1000, score 4000 and its original inventories.

## 4. Understand retained behavior

Run `,inspect world`, `,inspect policy`, `,inspect following`, and `,inspect named`.
For a `current` closure to compare, enter
`,bind current-policy (routing-cost 3)`, then `,inspect current-policy`.
These issue `inspect-root`; `C-c C-i` also opens inspection. The world preview
includes inventories, pending heap and callbacks; use their heap IDs to inspect
children with the protocol's `inspect-gc` operation when needed.

* `policy` is `(routing-cost 3)` created before the edit. It captures `bias = 3`,
  has `code-status pinned-older`, original source/revision provenance, and empty
  `calls-globals`. `(policy 2)` remains 5.
* `following` is a wrapper created inside `load-scenario`; its creation code is
  `pinned-older` too: revision hashing includes changed dependencies. Its
  `calls-globals` includes `sim.engine.routing-cost`, so it follows the edit.
  `(following 2)` is now 12. A wrapper made directly by eval instead reports
  `anonymous`; that label does not mean it cannot follow globals.
* `named` is a global reference to `sim.engine.routing-cost`. It follows the
  active generation directly, without a captured policy parameter.

Retaining paths include both the standalone callback roots and paths through
`world`/`world-snap`. A pinned closure may still call other globals; inspect both
its code status and its global calls to understand what an edit will change.

Before changing schema, release the comparison and inspection-only roots:

```scheme
,release branch-a
,release branch-b
,release policy
,release following
,release named
,release current-policy
```

Keep `world` and `world-snap` for the repair demonstration.

## 5. Evolve the schema and migrate the live world

In `sim/model.gneiss` append `[region : String]` to `World`, after `policy`, and
publish that record with `C-c C-c` in Emacs. In the terminal, save the changed
file and enter `,load sim/model.gneiss`. This proposes a candidate; it does not
change the active generation. Enter `,repair` to see the checklist (in Emacs this
opens `*gneiss-repair*`). It lists `IncompatibleCaller` conditions
for affected constructor callers and `LiveValueObstacle` conditions naming
**both `world` and `world-snap`**, with paths to the old nominal `World`.
The checklist also includes `LiveClosureObstacle` for the following wrapper:
its owning `load-scenario` revision depends on the changed `World` type, even
though the wrapper body only calls the scoring helper. Rebuilding the callback
in the migration below resolves this too. While the candidate is open,
`(summarize world)` still returns the intact old tick-1100 world.

Fix all four constructor sites, adding `"north"` as the final argument to
`m.World`, preserving all existing arguments:

* `sim.engine`: `step`, `run-ticks`, and `restore`.
* `sim.parser`: `parse-scenario` (its constructor ends `0 0 3 follow policy`).

In the terminal, save the corrected files and load them into the open candidate:

```scheme
,load sim/engine.gneiss
,load sim/parser.gneiss
,repair
```

In Emacs, publish each changed function with `C-c C-c`. To reduce repeated compilation,
publish all three engine changes together: select from `(decl step ...)` through
the end of `restore`, then `C-c C-c`. This region contains only named declarations
and definitions, including unchanged intermediate helpers. With a candidate open
this sends `repair-define-form`, rather than creating another publication. No declarations
change. The `world-region` accessor need not be exported for this exercise:
inspect it in its owning `sim.model` module after commit.

In the terminal, stage the snapshot release and deliberately try a trapping
migration:

```scheme
,repair release world-snap
,repair migrate world (export-state world) => (let [_ (/ 1 0)] (restore old))
,repair commit
```

In Emacs, move to `world-snap` in the repair buffer with `n`/`p` and press `x` to
stage its release. Move to `world` and press **`m`**. In the guided migration buffer use:

```scheme
; --- extract (active generation) ---
(export-state world)
; --- construct (new generation; bound as: old) ---
(let [_ (/ 1 0)] (restore old))
```

Choose `sim.engine` as the migration module if prompted. `C-c C-p` previews the
old-generation extraction. It exports portable `Pair`/vector/Int data: all four
counters (tick, event count, score, bias), every depot inventory and **every pending
event** (due, depot, kind, amount, period). It exports no simulator nominal values
or callbacks. `C-c C-c` stages `repair-replace-root`; in repair press `c` to attempt
`RetryCommit`. The construction traps with **division by zero** at `(/ 1 0)`.
The generation, roots, inventories and queued events remain unchanged; even the
staged snapshot release has not happened. The candidate stays open.

For the valid terminal migration, enter:

```scheme
,repair migrate world (export-state world) => (restore old)
,repair
,repair commit
```

In Emacs, press `m` on `world` again and stage the valid two-step migration:

```scheme
; --- extract (active generation) ---
(export-state world)
; --- construct (new generation; bound as: old) ---
(restore old)
```

The old accessors run in the old generation. `restore` runs in the candidate
and supplies the added region plus fresh callbacks. This deliberately upgrades
the pinned policy too: it is now pinned to the new scoring implementation.
Extracting `world` itself would be non-portable because its nominal type changed;
extracting a function would also be rejected. Single-step replacement cannot
read old record layouts through new accessors.

When the checklist shows READY, commit with `,repair commit` in the terminal or
press `c` in the Emacs repair buffer. Publication and replacement happen
atomically in **base generation + 1**. No intermediate generation becomes visible.
`world-snap` disappears; `world` is still tick 1100, events 1100, score 4900,
inventories 285/295 and the same pending schedule. In the REPL:

```scheme
,module sim.model
(world-region world)
; => "north"
,module sim.engine
(summarize world)
```

Then enter `,bind world (run-ticks 100 world)`.
`(summarize world)` now reports tick 1200, events 1200, score **6300** and depots
1:310,2:320. Both reconstructed callbacks include the new +10, so the next 50
shipments earn 1400 in total.

Finally run `,gc` (`gc-revisions`). With the comparison roots released and the
candidate committed, the old pinned policy revision, unreachable code chunks,
and old snapshots can be reclaimed. Holding extra inspection or eval roots can
keep them alive; inspect retaining paths before expecting collection.

Finish with `,quit`. A local terminal session or Emacs `gneiss-jack-in` shuts down
its owned server. To share a standalone kernel instead, start `gneiss serve
--listen 127.0.0.1:4000 --frontend self-hosted` from this directory and attach with
`gneiss repl --connect 127.0.0.1:4000` or Emacs `M-x gneiss-connect`. In attached
sessions, `,quit` disconnects while preserving the server and live roots;
`,shutdown` explicitly stops that server.

## Verification and timing

From the repository root:

```sh
cargo run -- fmt --check examples/live-sim/sim/*.gneiss
cargo test --test live_sim_example -- --nocapture
cargo test
cargo clippy --all-targets -- -D warnings
```

`tests/live_sim_example.rs` reads these actual modules and scenario, boots one
`SelfHostedFrontend` image, and drives the publication/repair API used by Emacs.
It owns the integrated scenario, branching, closure inspection, nominal obstacles,
failed-commit rollback, full-state migration and revision reclamation behavior.
Compilation and workflow durations are reported separately from event execution;
cold compilation is expected to exceed the two-second debug review signal because
it loads the real compiler service and macro-bearing parser. Timing limits are
reported rather than asserted against noisy CI wall clocks.

On this worktree's optimized debug profile, the integrated run took **50.01 s**:
cold self-hosted image compilation/initialization **4.71 s**, **12.34 ms** for
1,000 VM-only ticks, and **248 ms** for the same advancement including eval
compilation. The incompatible candidate appeared at 14.41 s; the grouped engine
repair completed at 18.95 s and parser repair at 22.21 s. The rest includes
replacement checking, a failed commit with rollback, the successful two-step
commit, and verification queries. The >2 s test duration protects this distinct
cross-module self-hosted live workflow; it does not represent simulation cost.
The test uses one image and groups the engine repairs to avoid redundant startup
and intermediate invalid-candidate compilations. It reports fresh timings on
subsequent runs. No wall-clock threshold is used as a correctness assertion.

Final verification passed all **532 Rust tests**, canonical Gneiss formatting,
and `cargo clippy --all-targets -- -D warnings`. The full-suite timing report
measured this integration test at **50.46 s**. Its other 65 tests over two seconds
retain established bootstrap, compiler, CLI, project, live-server and parser
coverage; their coverage owners and timing rationale are documented in
[`docs/testing.md`](../../docs/testing.md). This example adds one integrated
workflow test and removes no existing coverage.
