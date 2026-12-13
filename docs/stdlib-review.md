# Gneiss standard library and tooling review

Working backlog, December 2026. The [application roadmap](building-with-gneiss.md)
supplies the programs. This page tracks the decisions those programs force us
to make. Check a box when we have evidence and a recorded decision, including
when the answer is **keep what we have**. Proposed APIs are not contracts.

## Where to start

| Order | Review | First deliverable | Why now |
| --- | --- | --- | --- |
| 1 | Collections | Trace a low-stock report from map to terminal | Find the cost of ordinary collection code before building more on it. |
| 1 | Codecs and streaming | Read and write a typed depot batch, then read an older version | Establish real requirements for traversal, builders, numbers and errors. |
| 1 | CLI and projects | Install and use the depot and its library outside this checkout | Make every subsequent experiment an ordinary user's project. |
| 2 | Numbers and equality | Compare spellings and semantics on the same programs | Settle key equality and numeric conversions before generalizing either. |
| 2 | Macros | Explain the expansion, type error and cost of a real parser | Identify which conveniences deserve language support. |
| 3 | Concurrency and I/O | Cancel a streaming import under load | Check the existing model against an application before expanding it. |

The three first tasks can proceed independently in example projects. Share
fixtures and findings. Coordinate changes to the prelude, language contracts,
compiler, host and runtime once the examples establish a need.

## 1. Collections: how should ordinary data processing read and scale?

**Review:** `vec`, `list`, `queue`, `heap`, `map`, `set`, `int-map`, `str-map`,
`int-set`, `str-set`, `ord`, `pair`, builders and the vector-oriented prelude.

- [ ] **C1 · Trace real pipelines.** Produce a full inventory, a low-stock
  report sorted by stock then numeric ID, and just the lowest five entries.
  Vary input size and fraction selected independently. Count traversals,
  intermediate collections, comparator calls and retained storage. Include an
  empty result. Today [`int-map.fold`](../stdlib/gneiss/int-map.gneiss#L129)
  calls `entries` first. Measure that cost before recommending a fold rewrite.
- [ ] **C2 · Choose traversal semantics.** Compare eager combinators, a direct
  fold with early termination, and a pull iterator or fused traversal on C1
  and a parser collecting the first error. Specify callback order, effects,
  stopping, reuse and error propagation. Show which intermediate values each
  design eliminates. Keep simple eager code as the reference.
- [ ] **C3 · Review representations.** Compare vector append, build-once,
  slicing, random update, prepend and concatenation. Exercise a queue both
  linearly and by repeatedly branching from a checkpoint. Compare heap and
  sort for top-k. Record worst-case and amortized costs, including what old
  versions keep alive. Require a workload before adding another structure.
- [ ] **C4 · Reconcile general and specialized collections.** Implement the
  same index with `Map`, `IntMap` and `StrMap` where applicable. Compare API
  shape, lookup, update, bulk construction and ordered traversal. Specify
  duplicate resolution, merge argument order, comparator compatibility and
  set identity. Preserve deterministic compiler output.
- [ ] **C5 · Make the common case predictable.** Compare `get`/`get-opt`,
  empty reductions, invalid ranges, zip length mismatches, stable ties,
  grouping, partitioning, searching and deduplication. Decide which names
  belong in the prelude and which should stay qualified. Measure import cost.

**Exit evidence:** a collection selection guide with time, allocation and
sharing costs; the three runnable reports; and a decision on the smallest
shared traversal interface, including whether one is needed.

## 2. Codecs: parsing, serialization, deserialization and streaming

**Review:** `parse`, `str`, `char`, `bytes`, `flow`, `option`, `result`, text
and byte builders. Start with the depot, snapshot and JSON experiments on
`app-depot-integration` (design note `8e7acae`, `docs/parsing-and-codecs.md`).

- [ ] **D1 · Input and position.** Trace one scenario through `parse-string`,
  repeated `parse-prefix`, and a single cursor. Compare suffix copying,
  backtracking, commitment and error locations. Define byte versus scalar
  offsets, UTF-8 boundaries, binary input, lookahead and progress on empty
  matches. Split `λ` between bytes; distinguish incomplete input from EOF.
- [ ] **D2 · Typed reading and writing.** Build a record with two `Int`
  fields, a tagged event, a nested batch and a validated period. Use separate
  readers and writers, pairing them when useful. Test shuffled keys, a tag
  arriving last, duplicates, unknowns, absent vs null vs invalid, and exact
  number spelling. Independent wire fixtures must catch swapped getters.
- [ ] **D3 · Compatibility.** Read two snapshot versions, write only the
  current version, and resume in a fresh process. Decide how to handle events
  tied on both tick and depot. Separate data validation from rebuilding
  behavior. Verify errors before output and document what a partial write
  means. Test a second format before extracting format-independent machinery.
- [ ] **D4 · Representation cost.** Compare tree-based decoding, direct typed
  reading and, if needed, indexed spans. Compare tree rendering with one
  builder. Double array length and object width separately. Include escaped
  text, ignored fields and malformed tails. Require equivalent results and
  error paths before comparing throughput or memory.
- [ ] **D5 · Bounded streaming.** Fold a large batch to a fixed-size summary,
  then write records to a slow sink. Vary chunk boundaries, including every
  split of small fixtures. Bound token size, nesting, output and retained
  chunks. Verify early stop, cancellation and no repeated prefix rescans.

**Exit evidence:** working one-way and paired APIs, migration fixtures,
structured errors with paths and available spans, and a measured account of
what can stream with bounded memory. Keep storage durability separate.

## 3. Numbers, math, equality and ordering

**Review:** `int`, `ord`, primitive operators, conversions, `Eq`, `Ord`,
`Show`, collection keys, literal syntax and backend agreement.

- [ ] **N1 · Integer contract.** Exercise minimum and maximum `Int`, negative
  division and remainder, overflow, shifts, powers, `abs`, `gcd`, `lcm`,
  parsing and printing. Decide when to trap or return a checked result.
  Use a byte-count parser and a simulation counter as callers.
- [ ] **N2 · Equality at the call site.** Write the same comparison using
  `int=`, `(eq? a b)`, `(eq? :with DepotEq a b)`, an explicit module member
  and proposed `(= a b)`. Try a direct call, partial application, a predicate
  passed to a collection, a polymorphic function and two competing notions
  of depot identity. Include shadowing and missing/ambiguous instances.
- [ ] **N3 · Decide what `=` means before choosing syntax.** Compare keeping
  `eq?`, a hygienic rewrite to that existing elaborator, and a first-class
  operation with explicit evidence. A rewrite can forward a saturated call;
  it cannot by itself choose equality for an unconstrained type variable.
  Check diagnostics, evaluation count, generated Core, dependencies and live
  behavior. Avoid two independent instance-resolution mechanisms.
- [ ] **N4 · Floating point.** Use a moving average and a simulation step to
  specify a candidate binary64 `Float`. Decide literals, inference, mixed
  arithmetic, conversions, rounding, signed zero, infinities, NaN, parsing,
  printing and JSON policy. Separate IEEE comparison, approximate comparison
  and total key ordering. Test how each interacts with `Eq`/`Ord` laws.
- [ ] **N5 · Math surface.** Exercise rounding, roots, powers, logs,
  trigonometry, constants and accurate summation. Classify each operation as
  language primitive, Gneiss library function or platform facility. Specify
  exact results versus tolerance, supported targets and reproducibility.
  Require a separate use case for decimal, rational or arbitrary precision.

**Exit evidence:** a table of expressions, inferred types, results and
diagnostics; numeric edge fixtures on supported backends; an equality
decision shared with C4 and M2. New primitive semantics require the Core,
runtime, bootstrap and formal contracts to be addressed before implementation.

## 4. Macros and type-directed conveniences

**Review:** `macros`, `syntax-rules`, pipelines, `let-parse`, `do`, derivation,
type-directed elaboration, formatter and live tooling.

- [ ] **M1 · Inventory by purpose.** Compare `cond`, `when`, `unless`,
  `and*`, `or*`, `let-ok`, `let-some`, `do`, `~>` and `let-parse` against
  functions or explicit `match`. Show the shortest *readable* call site,
  expanded code, binding scope, evaluation order and short-circuit behavior.
- [ ] **M2 · Draw the boundary.** For `=`, record codecs and derived
  `Eq`/`Ord`/`Show`, identify what can be expressed by ordinary functions,
  what needs syntax, and what needs resolved declarations or inferred types.
  Prototype explicit equivalents first. Keep expansion and type resolution
  separately explainable.
- [ ] **M3 · Inspect the authoring experience.** Break a nested macro under
  renamed imports, local shadowing and live edits. Trace the diagnostic to
  the user's form. Check hygiene, expansion limits, formatting, cache
  invalidation and generated code growth as nesting increases.

**Exit evidence:** a guide for choosing a function, macro, deriver or
elaborator; one readable expansion and one actionable error for each family.

## 5. Concurrency, time and resource ownership

**Review:** `clock`, `flow`, `fs`, `net`, `http`, `Env`, switches, fibers,
channels, `select`, virtual time and worker scheduling. Start with the public
experience; the runtime already has substantial machinery.

- [ ] **A1 · Build a bounded importer.** Read requests, decode records, update
  a single state owner and return a response. Explain who owns every stream,
  what bounds queued work, and when an acknowledgement means durable success.
- [ ] **A2 · Interrupt each wait.** Cancel during accept, read, channel send,
  selection and write. Try a slow consumer, malformed body, disconnect,
  timeout and shutdown. Observe cleanup, error precedence, blocked peers,
  partial output, connection reuse and progress of unrelated requests.
- [ ] **A3 · Compare execution modes.** Reproduce failures with virtual time
  where possible. Compare one and multiple workers, VM and native, measuring
  throughput, tail latency, retained memory and shutdown time. Separate
  guarantees from scheduler accidents. Document the live publication boundary.

**Exit evidence:** one idiomatic service and a failure matrix showing no
stranded work, leaked resources or lost acknowledged updates under the stated
contract. Feed demonstrated runtime issues to the concurrency owners.

## 6. CLI, projects, builds and packages

**Review:** user-facing CLI libraries and the Gneiss toolchain as separate
products. Today `gneiss-project.sexp` supports roots, an entry and path/sysroot
dependencies. The launcher already checks, runs, formats and builds programs.
Use the [project contract](projects-contract.md) as the starting point.

- [ ] **P1 · First hour.** From a clean directory, install a toolchain, create
  a library and a dependent executable, check, format, test, run, debug in the
  REPL and produce a distributable artifact. Record every manual step,
  environment variable and implicit dependency on the compiler checkout.
- [ ] **P2 · Application CLI library.** Use the depot and a text-search tool
  to exercise flags, positionals, `--`, negative values, defaults, repeated
  options, help, stderr and exit status. Decide how a single declaration can
  drive parsing and help. Verify invalid arguments fail before file I/O.
- [ ] **P3 · Project model.** Sketch `new`/`init`, library and executable
  targets, test discovery, examples, benchmarks, docs and workspaces. Decide
  how commands select targets from subdirectories and how editors obtain the
  identical graph. Keep filesystem discovery out of the pure resolver.
- [ ] **P4 · Build model.** Define inputs, artifacts, target/profile selection,
  cache keys, invalidation, linking and installation. Change source, interface,
  compiler, stdlib, runtime and flags independently. Compare clean and warm
  builds; a cache hit must agree with a clean build.
- [ ] **P5 · Dependency management.** Start with two local packages and a
  diamond dependency. Decide package identity vs module names, versions,
  incompatible requirements, cycles and duplicate modules. Then design
  add/update/remove, lockfiles, immutable source checks, offline builds and
  vendoring. Prove a locked build on a second machine before designing a
  registry and publishing workflow.

**Exit evidence:** a copyable clean-machine transcript, a reproducible example
workspace, and an actionable error for each broken graph. Treat application
tests as part of the ordinary user workflow.

## Across all six: reduce the Rust burden deliberately

1. **For users:** try a relocatable distribution with compiler, sysroot,
   target-matched runtime archive and link metadata. The native
   [linker](../src/backend/link.rs#L16) currently asks Cargo to build the
   archive and report platform libraries. Test on a machine with no Cargo,
   Rust source tree or warm cache. Report remaining system linker requirements.
2. **For maintainers:** inventory direct and transitive dependencies by owner,
   purpose, build time, artifact size and upgrade cost. Separate compiler
   backend, host integration, runtime and development tooling. Compare removing,
   isolating or replacing one dependency at a time against behavior and cost.
3. **For language design:** implement portable policy and algorithms in Gneiss
   where feasible. Keep the [trust and bootstrap boundaries](architecture-decisions.md)
   explicit. Track how much host-specific behavior leaks into a normal program.
   A smaller dependency count alone does not justify a larger maintenance burden.

## How to close a review

For each ID, append a short decision below: **caller and input → alternatives
tried → evidence → keep/change/remove → remaining cost**. Link the runnable
fixture, owning contract and regression check. Include a migration example
for changed public APIs. Use the [design standard](code-design.md) and
[measurement policy](testing.md); distinguish startup, compilation and steady
state. Mark unmeasured claims as hypotheses.

### Decision log

No decisions yet. Start with **C1**, **D2** and **P1**. Bring the same depot
data through all three so each review can challenge the others' assumptions.
