# Code Design & Implementation Standards

Read this before writing Rust (`src/`), Gneiss (`compiler/`, `stdlib/`, `tools/`), or tests (`tests/`). For coverage ownership and benchmark policy, also consult [testing.md](testing.md).

## The standard we are aiming for

Gneiss should be a pleasure to write programs in and a pleasure to read the
implementation of. Apply the same care to a diagnostic, a scheduler transition,
a library call, and a proof. A reader should be able to find the rule, see why
it holds, and understand what it costs to change.

**Treat the first implementation as evidence, not a commitment.** Keep the
examples, counterexamples, and measurements it gives us. Be willing to replace
its abstractions. Honor published behavior; change it deliberately through the
owning specification and a migration plan.

For decisions that will be hard to reverse, ask:

- **What does the programmer need?** Show a real use, a failure, and a likely
  change in requirements. For internal work, trace the operation that motivates
  it and name the invariant that must survive.
- **What is the simplest design that handles all three?** Compare it with the
  strongest alternative. Try removing a concept or a pass before adding one.
  Give each decision one owner and keep independent checks where they establish
  trust.
- **What would prove us wrong?** Test the riskiest assumption first. Use a
  counterexample for a semantic claim, a representative workload for a cost
  claim, and a second caller for a claim of generality.
- **Can the next contributor follow it?** Read the finished path from entry to
  result, including failure and cleanup. Remove abandoned paths, explain the
  tradeoff that remains, and leave a small example that makes the rule clear.

Spend the most time where a mistake would spread: public semantics, data
representations, ownership boundaries, and abstractions other code will adopt.
Keep small, reversible experiments cheap enough that we can afford to discard
them.

## 1. Rust Implementation Standards (`src/`)

- **`#![forbid(unsafe_code)]`** everywhere in the crate.
- **Deterministic artifacts & hashes:** Use ordered collections (`BTreeMap`, `BTreeSet`) in compiler, resolver, linker, and serializer passes so Core IR, `TypeId`s, `RevisionId`s, and snapshots are bit-for-bit reproducible.
- **Exact `CoreDef.deps`:** Never over- or under-approximate dependencies; live impact analysis, delta verification, and revision GC depend on exact minimal sets.
- **No silent spec drift:** Keep surface, Core, verifier, VM, and live semantics aligned with the owning contract in [docs/README.md](README.md).
- **Keep hot paths lean:** Avoid unnecessary cloning of large bytecode/metadata structures (`Arc` snapshots for shared immutable code/generations; `Rc` for worker-local `PersistentMap` trees so sequential map workloads pay zero atomic refcount overhead).

## 2. Gneiss VM Cost Model (`compiler/`, `stdlib/`, `tools/`)

Gneiss runs on an unoptimized bytecode VM with **no constant hoisting, allocation elision, or slice fusion**. Every Gneiss module in the toolchain and standard library must respect this cost model:

- **No hidden $O(N^2)$ sequence or tree traps:**
  - Never call `vec-slice`, `vec-concat`, or `str-slice-bytes` inside a loop or recursion to shrink or grow a sequence — pass `(vec, start, end)` index bounds or accumulate with `vec.VecBuilder`, `str.StrBuilder`, or `list.List`.
  - Never run a whole-subtree validation or traversal pass (`check-linear`, `free-vars`, `zonk`, `deps`) inside every recursive AST/IR node — run it once at the boundary or thread an accumulator in a single pass.
  - Never recompute derived prefixes/indents (`str.repeat depth ...`) inside per-node loops — carry the accumulated string down.
- **No hot-path constant allocations:**
  - Never construct constant lookup vectors or maps inside a called function (e.g., `["module" "import" ...]`) — use a flat `match` or a top-level `define`.
  - On hot identifier/token checks, prefer ASCII byte scanning (`str-byte-at`) or direct indexing over `str->chars` + `vec-slice`.
- **Use $O(\log N)$ maps, not linear scans:** Symbol, type, definition, and SCC tables must use `StrMap` / `IntMap` rather than linear vector scans inside loops.
- **Readable, maintainable code:** Use descriptive binding names in compiler passes, extract shared helpers instead of duplicating >15-line branches, and prefer explicit work stacks or threaded accumulators over deeply nested CPS where clearer.
- **User-facing Gneiss examples:** Always include an explicit `decl` for every top-level `define` or `define-fn` (including constants and helper functions).

## 3. Testing & Behavior-Checking Standards

### Right Layer of Granularity
- **End-to-end Gneiss tests (`tests/conformance.rs`, `tests/primitives.rs`, `tests/gc.rs`, `tests/cli.rs`, `tests/concurrency*.rs`, `tests/stage*_*.rs`):** Test language semantics, primitive behavior, runtime traps, I/O, module loading, live updates, and GC through real Gneiss source. Do not duplicate these with hand-built Core IR or direct `Vm::primitive()` calls.
- **Trust-boundary tests (`tests/core_verify.rs`, `tests/formal_parity.rs`):** Construct hostile or malformed Core IR directly and verify `core::verify` catches every soundness, scoping, exhaustiveness, layout, and dependency violation.
- **Internal unit tests (`src/`):** Reserve for invariants that cannot be isolated cleanly from surface syntax (e.g., closure capture minimality, external-Core `LocalId` reuse, lexer byte spans, exact parsed AST trees, SCC `TypeId` hashing, `CoreDef.deps` minimality, `CodeStore` slot reuse).

### Strict Behavior Assertions
- **No bare `.is_err()` checks:** Every negative compile test and runtime trap test must assert **both** the expected diagnostic/trap reason substring **and** the exact offending `Span` (or source slice).
- **No brittle internal indices:** Look up types and definitions by `TypeId` or `DefId`, not hardcoded vector positions.
- **Clean temp resources:** Any filesystem test must use an RAII `Drop` guard with a unique `pid + atomic counter` path.

## 4. Pre-Done Self-Audit Checklist

Before finishing any implementation slice, inspect your diff and test run for:
1. **Test timings:** Any single test taking **>2s in debug** or **>0.25s in release** is a red flag — profile and fix it, or explicitly justify it.
2. **Hot-path traps:**
   - (a) `vec-slice` / `vec-concat` / `str-slice-bytes` inside loops or recursion
   - (b) Repeated whole-subtree traversals inside recursive AST/IR walkers
   - (c) Per-call constant allocations (`["a" "b" ...]`)
   - (d) Duplicated >15-line branches that should share a helper
3. **Assertions & hygiene:** No bare `.is_err()`, exact spans checked on every negative test, zero Clippy warnings under `--all-targets -- -D warnings`, and clean `fmt --check` on touched `.gneiss` files.
