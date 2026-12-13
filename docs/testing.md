# Compiler test coverage and performance

## Tear model-based testing and cadence

`tools/tear-models/` is a standalone workspace: Tear is not run on every edit
and root `cargo test --workspace` does not compile `tear-host` or require its
network dependency. Run `cargo test` in the fast loop and pin a minimal
regression in `tests/` for every bug found by Tear.

The `gneiss-live-session` model covers live publication, repair, roots and GC;
`gneiss-vm-pmap` checks persistent map snapshots against `BTreeMap`.
When changing `src/live/`, `src/vm/pmap.rs`, `src/vm/scheduler/`, `src/vm/workers/`, or
`crates/gneiss-rt/`, and before the corresponding milestone, run
`tear test tools/tear-models --runs 200 --max-steps 30`. Before releases or
under `/goal`, run
`tear test tools/tear-models --runs 2000 --max-steps 40 --keep-going`.
Replay a failure using
`tear test tools/tear-models --replay <tpbt1_...> --twice`. Install the CLI
with `cargo install --locked --git https://github.com/anomalyco/tear tear-cli`
or use `@anomaly/tear`. See the suite README for current model coverage.

The default suite must retain semantic conformance, independent Core verification,
and compiler differential coverage. Reducing elapsed time must not silently reduce
the corpus, weaken assertions, or move existing acceptance cases behind `ignore`.
Language contracts remain authoritative.

## Coverage ownership

Keep regressions with the behavior they exercise. For example, a new
scheduler scenario belongs in `concurrency` when it uses the same VM setup;
running it with a worker pool is distinct coverage. Name new permanent suites
after the subsystem and observable behavior. Share fixtures in `tests/support`
instead of copying an existing test target.

For hot edits, choose inputs that distinguish old and new results. For
concurrent delivery, check each payload exactly once and relate unselected
messages to the winning arm. A checksum alone cannot detect all substitutions.

| Evidence | Owner | Cost policy |
| --- | --- | --- |
| Surface behavior and runtime traps | `conformance`, `primitives`, `gc`, `cli` | Small programs with observable results and precise failures |
| Live evaluation, compatible publication and purity (`L1`, `L2`, `L3a`, `L8`, `LN1`, `LN2`) | `stage5_live` | Small real-source sessions; verify retained-root behavior and precise diagnostics |
| Candidate repair, stale guards and atomic root commits (`L3b`–`L6`, `LN3`–`LN5`) | `stage6_repair` | Canonical wire edits through HarnessKernel isolate transactional invariants |
| Impact analysis, dependency changes and obstacle classification | `stage6_analysis` | Focused source graphs exercise Gneiss repair decisions through HarnessKernel |
| Information queries, retained provenance, revision GC and manifest recovery (`L7`, `L9`, `LN6`) | `stage6_inspect_gc` | HarnessKernel information queries, direct kernel heap/GC checks and RAII manifest directories |
| Canonical wire framing, dispatch, stdio/TCP lifecycle and CLI startup (`L10`, `LN7`) | `stage6_server` | Real subprocess pipes and localhost sockets; parse every response; retain sessions across invalid requests and reconnects |
| Byte strings, scans and codecs | `stdlib_bytes`, `vm::heap` | Exercise observable results and trap spans through Gneiss source. Check backing identity and retained heap bytes inside the heap. |
| Stream framing, time and HTTP | `stdlib_flow`, `stdlib_clock`, `stdlib_http` | Mock handles for deterministic edge cases, CLI pipes for real binary input/output. |
| Filesystem and network grants | `gneiss-host` and VM/native integration tests | Check confinement and cancellation in the host library; use temporary directories and ephemeral loopback ports for end-to-end parity. |
| Hostile Core rejection | `core_verify` | Direct malformed IR; independent of either front end |
| Rust/Lean Core acceptance parity | `formal_parity` | Canonical interchange for P1–P6, four representative stdlib entries, every primitive signature, and focused hostile typing/dependency/layout/depth cases; no VM execution or bootstrap duplication |
| Formal Core verifier/runtime soundness and nominal/global live-update preservation | `formal/` | Dependency-free Lean 4 build and theorem dependency audit; differential tests supplement rather than establish the proofs |
| Reader/CST and formatter behavior, Stage 2 module formatting | `stage2_tools` | Keep formatting behavior separate from compiler correctness |
| Full AST/span parser parity and compiler module compile/format checks | `stage3_parser_sexp` | Parse every library file once; exercise `parse-forms` separately on focused cases; own compiler module formatting checks |
| TypeId, module loading, exports, SCC and source-context parity | `stage3_resolve` | Keep every library entry context, including dependency reloads; expose each entry as a separately named test |
| Pattern-matrix decisions, reachability, bounded frames | `stage3_exhaust` | Retain focused differential cases; do not repeat compiler module compile/format checks |
| Stage 0 → 1 → 2 → 3 fixed point and S3-N6 self-hosted artifact tamper rejection | `bootstrap` (sole owner) | Share all three verified artifacts through `OnceLock`; retain real CLI checks and exact rejection spans; source formatting stays with `stage2_tools` and `stage3_parser_sexp` |
| HM behavior, diagnostics, schemes/dependencies, emitted Core, compiler service and CLI | `stage3_compiler` | Keep every Stage 2 entry, Core verification and execution comparisons; expose library entries separately |
| Emacs mode, live REPL client, wire decoding, project attachment and formatting | `emacs/gneiss-mode-test.el`, `emacs/gneiss-repl-test.el` | Strict byte-compile (`byte-compile-error-on-warn t`) + batch ERT runs whenever `emacs/` or the wire protocol changes; keep scenarios focused and independently diagnosable |

`parse` delegates to `reader.read` then `parse-forms`. Running that same pipeline
through a second harness wrapper over the entire corpus adds no distinct grammar
coverage. Focused tests retain both public entry points and their spans.

Resolver reloads are intentionally retained: selecting a different entry changes
source IDs, source ordering, and entry-derived import roots. Named cases improve
scheduling and diagnosis, not total algorithmic work. Static case lists must be
checked against the on-disk module inventory so new modules cannot escape coverage.

Compiler formatting and seed compilation have one owner. CLI subprocess tests
still exercise actual entry loading and output, and `compile::compile` itself
invokes the independent Core verifier. Every self-hosted artifact remains verified.
Seed compilation imports every compiler module into one graph, asserts that every
source was loaded, and checks the entire graph once. Re-inferring each overlapping
dependency closure adds no seed typing coverage; entry-context resolver behavior
and the compiler CLI's actual `main` remain separately tested.
If another compiler module introduces `main`, add actual-entry coverage for it;
imported `main` functions intentionally do not receive the entry restriction.
CLI failures assert offending source locations as well as reasons; root-option
success tests must import a module that actually requires the supplied root.

Stage 4 bootstrap evidence is owned by `bootstrap`: it compiles the compiler
through three generations, compares Stage 2/3 bytes, round-trips Stage 2 Core,
and runs Stage 2 self-check. S3-N6 removes a real Case arm and a scheme type
dependency independently, checks both CLI verification and execution rejection,
and re-verifies the untouched Stage 2 bytes. Stage 3 corpus checks remain
separate evidence. Source formatting checks are not repeated in `bootstrap`.

## Measurement and acceptance

Build the formal verifier with `cd formal && lake build`, then run
`GNEISS_REQUIRE_FORMAL=1 cargo test --test formal_parity -- --nocapture` and
`GNEISS_REQUIRE_FORMAL=1 cargo test`. Without a built verifier, parity tests skip
only when `GNEISS_REQUIRE_FORMAL` is not `1`; a present but broken executable
always fails. Each subprocess reports elapsed time, and corpus cases also report
compilation/round-trip time. Temporary Core files use PID/counter names and RAII
cleanup. The excessive-depth case checks Rust's direct verifier and parser
rejections before comparing Lean, since the canonical parser rejects that input
before a decoded program can reach the verifier.

The formal development completes the runtime soundness requirements in
`docs/formal-contract.md`. `PrimitiveSoundness.lean` proves exhaustive primitive
preservation and progress, including concrete pure results, defined traps, host
I/O outcomes, and native vector callback dispatch. `StateTyping.lean` types
every CEK state and frame; `Soundness.lean` proves `preservation`, `progress`,
`init_state_typed`, and finite-execution `type_safety`. Executable closed-expression
acceptance connects directly through `verifyExpr_sound` and
`verified_expression_type_safety`, under the stated `WellTypedGeneration` premise.
These are general theorems, not conclusions inferred from reduction examples or
Rust/Lean acceptance parity.

`TypeRenaming.lean` and `OpenSubstitution.lean` prove source alpha-renaming,
erasure invariance, and unrestricted well-formed type substitution for retained
values and environments. Fresh source witnesses avoid capture even when local
schemes reuse type-variable identities. `HasTypeVal_subst` accepts arbitrary
source/destination scopes and well-formed substitution images; `HasTypeEnv_subst`
uses freshly renamed local scheme binders. The earlier identity-or-closed helpers
remain explicitly named `HasTypeVal_subst_closed` and `HasTypeEnv_subst_closed`.

Closure typing requires well-scoped source locals and generic captured values.
This closes a formerly vacuous capture premise: an out-of-scope monotype could
otherwise conceal a Bool capture in a closure typed as returning Int. Separately,
the case-entry and selected-arm machine rules now explicitly bind their optional
fallback; the previous unbound name `default` resolved to Lean's `none`. Exact
runtime tag and arity checks are unchanged. Focused proofs cover these regressions,
a single erased identity at Int and Bool, and open substitution across a colliding
nested type binder.

`RuntimeFootprint.lean` proves `live_update_preservation` across both nominal
layout and global-scheme changes. `CompatibleUpdate` includes a selected old
source/capture typing certificate because runtime erasure discards annotations.
Transport checks that certificate's source annotations, generic captures, the
retained result type, raw reachable constructor tags, and referenced global
schemes, closed transitively through nominal fields. It assumes no destination
typing and does not require equality of entire environments. A host that needs
the original source's dependency provenance must retain the selected certificate;
the theorem does not reconstruct that provenance from erased code. Positive
witnesses change an unrelated layout and global signature together. Negative
witnesses reject referenced constructor-field and global-scheme changes, and
layout changes beneath empty retained vectors and maps.

`GneissCore/Audit.lean` imports the proof and regression modules and prints every
exported theorem's logical dependencies; private helpers are audited transitively.
Only Lean's standard logical foundations may appear. The final verification
commands are `lake build`, `GNEISS_REQUIRE_FORMAL=1 cargo test --test formal_parity`,
`GNEISS_REQUIRE_FORMAL=1 cargo test`, and
`cargo clippy --all-targets -- -D warnings`. No Rust/Gneiss source, parity fixture,
test assertion, or corpus was changed by this proof milestone. The final Lean build passed without warnings; all 332 exported-theorem audits
listed only `propext`, `Classical.choice`, and `Quot.sound`. Source scans found no
admissions or custom logical declarations. All 16 required parity tests and all
424 Rust tests passed unchanged, and Clippy passed with warnings denied. The serial full-suite run took 165.67 seconds
including compilation; a pipe observer timed every individual test. Lean proof
checks overlapped that run, so these are acceptance observations rather than
isolated performance benchmarks.

The unchanged two-second threshold flagged only retained workloads:

- Shared bootstrap/tampering: 30.62 s; fixed-point self-check: 6.64 s.
- CLI repeated roots: 3.10 s; exit boundaries: 2.73 s; Core CLI corpus: 4.45 s.
- Project stdlib flags: 2.28 s; directory discovery: 2.50 s; transitive packages:
  8.11 s; project/stdlib server: 2.43 s.
- Self-hosted formatter and formatter CLI: 2.09 / 2.13 s.
- Server broken-entry repair: 3.39 s; manifest restart: 2.26 s;
  in-process/stdio workflow: 2.48 s.
- External stdlib CLI execution: 2.14 s.

These tests retain the distinct bootstrap, compiler, and real-process coverage
assigned above. No expensive test was added, duplicated, removed, or weakened.
The formal changes do not introduce Gneiss allocation or traversal workloads.
Pure primitive proofs exhaustively cover the ABI; their Lean module builds in
approximately seven seconds, while the other new proof modules build in under
two seconds each. This cost protects general primitive soundness rather than
repeating operational examples.

The earlier Milestone 1 checkpoint passed `lake build`, all 16 required parity tests,
and the complete 424-test Rust suite (144.62 seconds summed suite execution,
serial). Corpus cases took 5–38 ms including Rust compilation and interchange;
Lean subprocesses took 4–26 ms in the full-suite run. No new case crossed the
two-second review threshold. Existing bootstrap emissions (14.006 / 14.001 s)
and the whole-compiler self-check (6.531 s) retain their distinct workloads and
previously documented cost justification. No Rust implementation or Gneiss source
changed, and the formal dependency scan threads its accumulator without
re-inferring subtrees. Generated Lake artifacts remain ignored.

Run `cargo test` and `cargo clippy --all-targets -- -D warnings` after changes.
Use `cargo test --release -- --nocapture` for optimized timing and
`cargo test --release -- --test-threads=1 --nocapture` to distinguish reduced work
from scheduling improvements. Run measurements sequentially, with no concurrent
build or test process; report compilation time separately from test execution.

Inspect per-case timing output. The project review thresholds remain 2 seconds
debug / 0.25 seconds release per test. Exceeding one requires investigation or an
explicit workload justification, not raising the limit or deleting assertions.
Shared harness bootstrap is reported separately; concurrent cases may include
time waiting for its `OnceLock` and are not independent CPU measurements.

Wall-clock limits are review signals, not flaky assertions. Deep/wide input tests
also assert bounded VM frames; union-find tests assert actual compression, not
just a correct result. When investigating scaling, use multiple input sizes and
preserve output assertions. Passing a timing check alone never proves correctness.

For a test removal, identify its remaining coverage owner. For a scheduling change,
retain all inputs and assertions. For a compiler optimization, require semantic
parity plus before/after measurements of the affected workload.

## Live server coverage

`stage6_server` exercises subprocess stdio and TCP sessions, P2-8 direct
`protocol::handle` requests, and REPL fuel configuration. `stage6_repair` and
`stage6_analysis` exercise candidate state, atomic edits, dependency changes,
purity, and retaining paths directly against `LiveSession`. `stage6_inspect_gc`
checks editor/agent info queries, heap reachability, revision reclamation, and
manifest recovery. `stage5_live` continues to exercise compatible publication
directly.

## Phase A1 heap checks

`HeapSpec.lean` models one occupied slot per allocation, including shared AVL
backing nodes. The audit covers free-list completeness, exact additive charges,
and preservation of a marked object's handle, value and generation. Heap unit
tests cover slot reuse, interior holes, shared map nodes and contraction after
a 150,000-object burst. The map test retains only one of two path-copied trees
and checks a Gneiss value reached through their shared leaf.

The `gc` suite runs the real VM on a 120 MiB string-allocation loop and on a
20,000-line streaming program. On arm64 the string loop triggered 60 automatic
collections and peaked at 3,670,848 charged bytes with 12 live objects. The
streaming test checks both process streams as well as the empty VM buffers.

A profile of self-hosted harness resolution found that charging full persistent
trees to each snapshot triggered 5,589 byte-only collections and took 167.53 s.
Interning physical AVL nodes reduced that to 33 byte-only collections and
21.38 s. The object-threshold-only comparison took 15.35 s. These measurements
cover resolution, excluding inference and native compilation.

In a release server, adding a loaded stdlib import, a private helper and typed
tool metadata took 0.91 s from the edit request through publication. The server
used the wire regression's one-billion-instruction allowance. The wire suite
also verifies the listing, both invocation results and a subsequent rejected
edit while preserving a user closure.

The formal-required Cargo run passed all 504 tests in 227.17 s summed across test
binaries. Of the 76 debug cases over two seconds, the largest was the shared
bootstrap and self-check (69.64 s). The historical protocol and registry tests waited
on one self-hosted fixture compilation per binary. The new macro-interface case
took 34.61 s including that wait and under 0.1 s after fixture initialization
in a focused run. The wire workflow took 9.45 s including startup, multiple
publications, root calls, expansion and rollback. Other flagged cases retain
the compiler, formatter, project and process-level coverage described above.
The new heap and streaming tests each finished in under 0.03 s.

## Stage 3 audit checkpoint

On the audit machine, the final sequentially run commands reported these sums of
test-binary elapsed times (compilation excluded):

| Suite | Default scheduling | One test thread |
| --- | ---: | ---: |
| Debug | 49.4 s | Not measured |
| Release | 5.8 s | 17.5 s |

The initial audit observed roughly 127 s debug / 14 s release. Those earlier runs
partly overlapped, so treat them as historical observations, not a controlled CPU
benchmark. The final serial result exposes the remaining work hidden by parallel
scheduling. No optimization profiles, ignored tests, or runtime semantics changed.

Work removed: duplicate compiler formatting/compilation in slice-specific suites,
the second full parser corpus traversal, and repeated seed inference of compiler
dependencies. Scheduling improved independently by exposing every resolver and
stdlib compiler entry as a named test. Corpus inventories prevent silent omissions.
New assertions cover nominal declarations (including unused types), exact CLI
source locations, nonexistent input files, effective import roots, and nonempty
union-find compression results.

The review thresholds are still exceeded by these retained workloads, measured
with one release test thread:

- Full compiler seed graph and shared compiler harness startup: about 0.76–0.77 s.
  They build all compiler definitions; reducing this requires seed/compiler work,
  not removing module verification.
- Compiler source formatting: about 0.70 s. This is the sole full compiler
  formatting owner and must still inspect every source.
- Self-hosted compilation of reader, formatter, and formatter CLI: about
  0.71 / 0.89 / 0.95 s. S3-P4 requires each entry; formatter CLI also executes
  the emitted artifact.
- Resolver entry checks for compiler CLI and inferencer: about 0.81 / 0.77 s.
  They preserve the two largest entry-specific source/dependency contexts.

These are explicit retained costs and future profiling targets, not increased
budgets or claims that the performance goals are finished. The initial CPU sample
of self-hosted standard-library compilation primarily showed VM execution, with
about 8% in GC; it does not establish the absence of algorithmic problems in any
individual compiler pass.

## Stage 4 bootstrap checkpoint

Sequential command runs on the audit machine (release first, then debug; no
concurrent Cargo processes), using `cargo test --release --test bootstrap --
--nocapture` and `cargo test --test bootstrap -- --nocapture`:

| Measurement | Release | Debug |
| --- | ---: | ---: |
| Cargo build time (incremental, separate from execution) | 0.41 s | 0.27 s |
| Test-binary execution | 19.17 s | 180.95 s |
| Stage 0 → stage1.core | 0.927 s | 3.532 s |
| Stage 1 → stage2.core | 7.160 s | 70.017 s |
| Stage 2 → stage3.core | 7.318 s | 69.758 s |
| verify-core stage1 / stage2 / stage3 | 0.069 / 0.068 / 0.068 s | 0.699 / 0.691 / 0.693 s |
| Stage 2 self-check | 3.436 s | 34.756 s |
| S3-P5/P6 after shared bootstrap (includes self-check) | 3.552 s | 35.551 s |
| S3-N6 after shared bootstrap | 0.528 s | 4.830 s |

The three emission/verification stages run sequentially once per test process;
`OnceLock` retains only verified bytes, and RAII guards remove all directories.
After initialization, the two tests use default test scheduling, so their final
checks may overlap; per-command times are wall-clock observations, not isolated
CPU benchmarks. Both tests' harness elapsed times include the shared bootstrap.

These costs exceed the unchanged review thresholds. The retained workload is
three whole-compiler compilations, an additional self-hosted whole-compiler
check, Core round-trip comparison, and five real CLI verification/rejection
processes for S3-N6. The two self-hosted emission stages dominate and have similar
costs in each profile. They are required fixed-point evidence, shared rather than
repeated by the negative test. The negative checks parse/verify the entire real
compiler artifact to test the CLI trust boundary. No source formatting pass is
added, no tests are ignored or weakened, and no compiler bug or nondeterminism
was exposed by this checkpoint. These remain future profiling targets, not
increased performance budgets.

### Dev profile optimization (`[profile.dev] opt-level = 2`)

Because `cargo test` runs the Gneiss bytecode VM both in-process and via
`CARGO_BIN_EXE_gneiss` (built under `[profile.dev]`), `Cargo.toml` sets
`[profile.dev] opt-level = 2` (inherited by `[profile.test]`) while retaining
`debug = true`, `debug-assertions = true`, and `overflow-checks = true`. The
earlier Stage 3 / Stage 4 Debug figures above reflect `opt-level = 0` before
this change. With `[profile.dev] opt-level = 2`, a sequential `cargo test`
across all 200 tests (compilation excluded; full clean test build `12.01 s`)
runs in about **32 s** (`bootstrap` `25.34 s`, `stage3_compiler` `2.31 s`,
`stage3_resolve` `1.62 s`, `stage3_parser_sexp` `1.09 s`, `stage2_tools`
`0.84 s`, `stage3_exhaust` `0.30 s`, `stdlib` `0.25 s`, lib unit tests `0.08 s`).

## Stage 5–6 server test resources

Server subprocess tests own children through RAII guards that kill and reap them
on failure, and explicitly verify successful shutdown on the normal path. Temp
directories use unique process-ID plus atomic-counter names and `Drop` cleanup.
TCP tests bind port zero and consume the flushed `server-ready` response before
connecting; they never guess a free port or use startup sleeps. Wire tests own
transport framing and operation routing while the in-process suites above remain
the detailed owners of kernel semantics. Inspect individual server/CLI test times;
these small cases should remain below 0.5 seconds without timing assertions.

## External projects and three-tier sysroot checkpoint

`tests/projects.rs` owns PRJ-P1–P6 / PRJ-N1–N5: external scripts and projects,
manifest diagnostics with exact spans, path dependency graphs, package isolation,
root precedence, installed/environment/development sysroot discovery, formatter
commands, and stdio import discovery. Fixtures live outside the repository with
RAII cleanup; environment overrides are confined to subprocesses. Existing
resolver and compiler inventory guards cover all 32 modules across the three
roots. The span utility behavior tests remain in `tests/stdlib.rs` with an explicit
tools root; their assertions are unchanged.

The verification run used `cargo test -- --test-threads=1 --nocapture` with no
concurrent build/test process: 345 tests passed, with 67.60 seconds summed test
binary execution time (build time excluded). A serial-output observer measured
per-case wall time, including any shared harness initialization. The only cases
above the 2-second debug review threshold were:

- S3-N6: 23.73 seconds, including the shared three-generation compiler bootstrap.
- S3-P5/P6: 5.98 seconds, including the full Stage 2 compiler self-check.
- Self-hosted formatter CLI compilation and artifact execution: 2.0003 seconds.

These retain the existing fixed-point/trust-boundary and actual-entry execution
coverage described above; no tests were removed or assertions weakened. The new
project acceptance cases took at most 0.52 seconds. All 32 Gneiss source files
are byte-identical moves, so the migration introduces no sequence-copy loops,
repeated subtree passes, hot constant allocations, or duplicated Gneiss branches.
Manifest traversal uses canonical directory identities and visits each completed
dependency once; ordered sets preserve deterministic root precedence. Rust and
Gneiss language resolver implementations remain unchanged.

## Phase 2 milestone 2.1 checkpoint

P2-1 and P2-3 are covered by real-source primitive tests plus VM unit tests for
private frame cleanup and native continuation budgets. P2-2 and the wire half of
P2-5 live in `stage6_server`; Emacs ERT owns unsaved-buffer replacement, diagnostic
preservation, and disconnected CLI fallback. The formatter unit test checks shared
VM ownership, request garbage collection, and missing tools. Cache unit tests prove
hits bypass inference and that parseable hostile Core is rejected by verification;
`projects` owns P2-4 CLI hit, corruption recovery, and cache disabling.

A serial `cargo test -- --test-threads=1 --nocapture` passed 386 tests, with 64.49
seconds summed test-binary execution (2.31 seconds incremental build separately).
Observed per-case times above two seconds were the shared bootstrap/tampering test
(22.53 s), fixed-point self-check (4.89 s), self-hosted formatter CLI compilation and
execution (2.11 s), and self-hosted formatter compilation (2.09 s). These retain the
whole-compiler fixed-point and S3-P4 actual-entry workloads described above. The
formatter compilation crosses the review threshold slightly; it compiles the full
formatter dependency graph through the self-hosted compiler, which is unchanged
and outside this milestone. No duplicate workload or new slow acceptance test was
introduced. New focused VM, cache, formatter and server cases remain below 2 s;
the CLI cache recovery case measured 0.56 s in its focused run.

Strict Emacs byte-compilation and all 18 mode / 29 REPL ERT tests passed; the new
live formatting integration case took 0.10 s. All 32 Gneiss source files passed
`fmt --check` and remain unchanged. The seed front end remains unchanged. The new
Rust code adds no unsafe code or dependencies, and test temporary resources use
RAII cleanup. There are no new Gneiss sequence-copy loops, repeated subtree
traversals, or hot constant allocations to audit.

## Phase 2 milestone 2.2 checkpoint

P2-6 lives in `stage3_compiler`: sandboxed project/eval/recovery requests,
verified project Core, eval fragments verified after linking the supplied globals,
exact rich diagnostic fields (24 focused cases plus nominal-name/suggestion cases),
and differential scopes, docs, record metadata, parameter and pattern spans.
Recovery covers independent SCC failures, import-closure subset recovery and the
polymorphic fresh-variable collision regression. Direct eval cases independently
reserve unused quantifiers, free scheme variables, declaration parameters and
constructor-field variables. Invalid request schemas retain exact error offsets.
`diagnostics` owns renderer/encoding parity, including Unicode, CRLF, tabs and
missing/invalid locations. `stage3_parser_sexp` owns the shared Core codecs,
invalid schema offsets, parser expression entry point, AST `decl-span` parity and
all compiler formatting/seed checks. `stage3_resolve` adds both new module entries
and in-memory resolver/source-ID parity under `SandboxHostIo`.

The CLI imports the service so the existing sole-owner `bootstrap` fixed-point
run compiles the complete service graph through all three generations. No
bootstrap work is duplicated in the service tests. No cases were ignored or
removed, and no prohibited Rust/frontend/editor or Stage 2 tool files changed.

The final serial `cargo test -- --test-threads=1 --nocapture` passed **402 tests**,
with **80.41 s** summed test-binary execution; the incremental Cargo build took
0.02 s separately. No concurrent builds or tests ran during that measurement.
The subsequent stronger exact eval-diagnostic assertion passed in its focused
run. Clippy with warnings denied, `cargo build`, and all 34 Gneiss source formatter
checks pass.

| Workload | Debug/dev profile time |
| --- | ---: |
| Stage 0 -> stage1.core | 1.223 s |
| Stage 1 -> stage2.core | 14.277 s |
| Stage 2 -> stage3.core | 13.953 s |
| Stage 2 whole-compiler self-check | 6.474 s |
| S3-N6 checks after shared bootstrap | 1.296 s |
| Shared compiler harness initialization | 1.017 s |
| New service cases after initialization | 11–42 ms each |
| Complete compiler source formatting | 1.492 s |
| Complete compiler seed graph verification | 1.003 s |
| Self-hosted formatter / formatter CLI differential | 2.095 / 2.153 s |

The unchanged two-second threshold is exceeded by the mandatory three-generation
bootstrap/self-check and the formatter differentials. Bootstrap now includes two
new modules, service codecs/metadata/recovery and rich inference diagnostics; the
two self-hosted emission stages remain similarly costly and byte-identical at the
fixed point. The formatter differential still compiles the complete tooling graph
and the CLI case executes it. These are retained distinct acceptance workloads,
not relaxed timing limits. New service work is small relative to shared startup.

The Core decoder's size-100/size-2000 deep/wide probes stay at **11 VM frames**
(roughly 3/4 ms versus 60/83 ms in the earlier serial run); pattern compilation at
depth 200 stays at **10 frames**. Source metadata uses one CST/AST traversal per
source with explicit work stacks, indexed token spans and persistent maps.
Recovery builds only a selected SCC's definition vector; fallbacks never enter
its inference environment. Missing witnesses are trees built during specialization
and rendered once. There are no new shrinking/growing sequence-copy loops,
repeated per-node subtree passes, or hot constant lookup-table allocations.

## Phase 2 milestone 2.3 checkpoint

The language-neutral boundary is covered by `stage6_analysis` P2-7: verified
Core with hostile global/type/constructor references, sparse constructor tags,
module/form/parameter/pattern file IDs, and type metadata must fail before
publication with the exact diagnostic span. `stage6_server` P2-8 runs one
project/edit/query/root-eval/partial-recovery/repair workflow through an in-process
self-hosted session, default stdio, and explicit seed stdio. Existing transport
and Emacs workflows now exercise the self-hosted default. Frontend unit tests
check shared VM ownership, stable post-request live heap size, and every rich
diagnostic field. CLI/project cases own frontend flags, environment precedence,
entry signatures, minimal sysroot fallback, and explicit unavailable errors.

Ordinary CLI/project tests use per-test-thread temporary caches with PID/counter
names and RAII cleanup. The first serial cutover run spent 53.30 s in the CLI
suite because its helper disabled caching for every subprocess (including seven
exit-code cases); that repeated compiler bootstrap did not protect seven distinct
cache behaviors. P2-4 retains explicit hit/corruption/disable control. Stage 2/3
tooling subprocess tests explicitly select seed, preserving their original role
of executing a Gneiss tool on the seed; compiler differential tests and the sole
three-generation `bootstrap` owner retain self-hosting coverage. The first
bootstrap emission explicitly selects seed so Stage 0 remains Stage 0 after the
CLI default changes. No corpus inputs or behavioral assertions were removed.

### Release timing comparison

Measured sequentially on macOS arm64 with rustc 1.91.0-nightly
(`07d246fc6`, 2025-08-31), after `cargo build --release` (13.70 s build time,
excluded below). No builds or tests ran concurrently. Each workload used a fresh
`TemporaryDirectory` cache, with `GNEISS_FRONTEND`, `GNEISS_HOME`, `GNEISS_LIB`,
and `GNEISS_NO_CACHE` cleared and `GNEISS_CACHE_DIR` pointing inside that directory.
Cold means an empty artifact cache, not a flushed operating-system file cache.
Warm CLI values are the median of three subsequent fresh processes; all times
are wall-clock seconds measured with Python `time.perf_counter()`.

| `target/release/gneiss` workload | Seed | Self-hosted cold cache | Self-hosted warm cache |
| --- | ---: | ---: | ---: |
| `check --root tools tools/gneiss/fmt-cli.gneiss` | 0.221464 | 3.327346 | 2.522380 |
| `check` stdlib-importing script below | 0.032629 | 1.843001 | 1.043049 |

The script imports `gneiss.str` and compiles its dependency closure:

```scheme
(module app)
(import gneiss.str as str)
(define (main args)
  (if (int= (str-byte-len (str.join "," args)) 0) 0 0))
```

`serve --stdio --frontend seed|self-hosted` timings use synchronous request/response
round trips. After a `status` handshake and an initial definition, five successive
edits change the integer literal in `(define (f x) (+ x N))` in module `user`.
The table reports medians, excluding startup. `load-module` replaces the complete
same one-definition module. This measures warm compiler reuse, not incremental
inference: each edit still compiles the supplied project.

| Warm `serve` request | Seed | Self-hosted |
| --- | ---: | ---: |
| `define-form` | 0.000165 | 0.006782 |
| `load-module` | 0.000185 | 0.006754 |

Startup through the first status response was 0.003299 s (seed) and 0.973370 s
(self-hosted, cold compiler-service cache). For
`fmt --check tools/gneiss/fmt-cli.gneiss`, cold cache took **0.103825 s** and the
median of three warm-cache runs took **0.039816 s**. Formatter and compiler
artifacts use separate namespaces. Warm artifact caches skip seed inference,
but still read sources, parse/verify Core, compile bytecode, and initialize the VM;
self-hosted checks then compile the user's project. These measurements show a
substantial remaining CLI cost despite fast reuse within a live session.

### Verification and timing audit

The serial `cargo test -- --test-threads=1 --nocapture` run passed **408 tests**,
with **143.49 s** summed test-binary execution and **3.39 s** incremental build
reported separately. Clippy passed with warnings denied. Its single suggested
metadata-iterator improvement (`next_back` instead of `last`) was followed by all
12 inspection tests and the direct/stdio P2-8 workflow passing again. Debug and
release builds and Rust formatting checks passed.

The unchanged two-second debug review threshold still flags these distinct
workloads (wall times rounded):

- Bootstrap: the two self-hosted whole-compiler emissions took 13.464 / 13.435 s;
  Stage 2 self-check took 6.364 s. Fixed-point and hostile-artifact checks remain
  shared, with no duplicate bootstrap added.
- CLI: repeated root options 3.11 s, seven exit-code boundary cases 2.73 s, and
  the complete positive Stage 0 corpus through Core CLI 4.39 s. They retain real
  processes and distinct input/argument/exit behavior; cached service startup
  and verification remain per process. The complete CLI suite fell from 53.30 s
  to 25.43 s after removing redundant cold-cache setup.
- Projects: stdlib/root flags 2.23 s, default entry from multiple working
  directories 2.50 s, transitive dependency/sysroot package cases 7.94 s, and
  stdio project/stdlib loading 2.44 s. These cover separate root contexts;
  package opt-in cases compile larger tooling graphs. The external stdlib CLI
  execution case took 2.13 s, including actual self-hosted compilation.
- Existing formatter and formatter-CLI differentials took 2.022 / 2.099 s,
  retaining complete graph compilation and actual-entry execution.
- Server: three broken-entry startup/repair cases took 3.364 s, manifest restart
  2.239 s, and P2-8 direct/default-stdio/seed-stdio 2.462 s. Their multiple cold
  compiler initializations demonstrate startup fallback, restored frontend
  selection, and direct/transport parity. The warmed requests themselves are
  small, as the release measurements above show.

These are explicit retained costs, not increased performance budgets. The source
change in Gneiss adds only the optional entry field and passes it to inference;
no shrinking sequence loops, repeated subtree passes, constant lookup allocations,
or duplicated large branches were introduced. Info queries consume stored
parameter/pattern metadata, and candidate responses reuse recovered type maps.
Ordered maps preserve determinism; metadata is checked before publication. The
frozen seed has no semantic edits (only Rust module-order formatting), and
`examples/basic.gneiss` is unchanged.

All 34 Gneiss files passed `fmt --check`. Strict Emacs byte-compilation and all
18 mode / 29 REPL ERT tests passed. The mode inventory count was updated from 32
to 34 to include the prior milestone's diagnostic and service modules; every
file still undergoes font-lock and parenthesis checks. REPL ERT ran against the
default self-hosted server with an isolated temporary cache (7.045 s total;
slowest individual case 1.544 s), without changing timeouts. Generated `.elc`
files were removed. The six specified live modules contain none of `parser::`,
`infer::`, `resolve_sources`, or `resolve::groups`; `info.rs` also contains no
reader/parser calls.

## Phase A2 release VM benchmarks

Both columns were measured on macOS arm64 with rustc 1.91.0-nightly
(`07d246fc6`). The baseline executable was built from `53b9988` with
`cargo build --release`. The seven VM inputs below reconstruct the workloads
from the slice description. Each input was emitted once with the baseline
`emit-core --frontend seed`, then passed to both executables with `run-core`.
The timed interval includes process launch, Core parsing and verification,
bytecode compilation, initialization and execution. Each invocation checked
its result and exited successfully.

| Workload | Before (ms) | After (ms) | Speedup | Before RSS (MiB) | After RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tight tail loop, 5M iterations | 540.25 | 160.59 | 3.36× | 3.22 | 3.21 |
| Collatz, 1 through 100,000 | 1,602.62 | 548.20 | 2.92× | 3.30 | 3.30 |
| Binary tree, 20 × depth 15 | 360.47 | 253.46 | 1.42× | 10.48 | 10.52 |
| IntMap, 50k inserts + 50k lookups | 138.52 | 130.18 | 1.06× | 18.79 | 18.80 |
| StrMap, 50k inserts + 50k lookups | 198.22 | 187.52 | 1.06× | 20.92 | 20.92 |
| VecBuilder + sort, 50k integers | 603.78 | 338.83 | 1.78× | 21.60 | 21.61 |
| StrBuilder, 100k lines | 240.00 | 163.39 | 1.47× | 11.08 | 11.06 |
| Warm `serve define-form` | 8.79 | 7.36 | 1.19× | 289.88 | 289.28 |
| Warm `serve load-module` | 9.05 | 7.35 | 1.23× | 289.88 | 289.28 |
| Warm `fmt --check`, all 52 source files | 3,328.06 | 2,280.52 | 1.46× | 45.38 | 45.39 |

The time and RSS columns report independent medians. Each Core input used six
pairs of fresh processes, alternating which binary ran first. The formatter
used three pairs after one invocation per build warmed its own artifact cache
for the same 52 files. RSS is the macOS `wait4` process high-water mark in MiB.

Each build started three self-hosted `serve --stdio` processes, each with a
fresh artifact cache. After a `status` request and an initial definition in
module `user`, each process handled seven synchronous edits of each kind.
The edits changed the integer literal in `(define (f x) (+ x N))`.
Every response returned `ok`. The table gives the median of 21 round trips
per method and the median peak RSS of the three server processes.

Both numerical loops exceeded the 2.5× target. Before and after peak RSS
ranges overlapped on every workload. The largest median increase among the
seven Core inputs was 0.03 MiB for the binary tree. A separate
in-process run measured the VM heap directly. Sort peak heap payload fell
from 10,879,056 to 10,667,808 bytes and collections fell from 907 to 726.
Tree and StrMap retained identical peak heap sizes and collection counts
across builds (5,252,400 bytes and 139 collections for tree, 9,159,670 bytes
and 196 collections for StrMap). An additional untimed sort check verified
all 50,000 output positions on both binaries.

<details>
<summary>VM input sources and reproduction commands</summary>

Save each module below as a separate file named for its module. From the
repository root, set `baseline` and `optimized` to the paths of the two
release executables and `inputs` to the directory containing these files.
A mismatched checksum makes `run-core` exit with status 1.

```sh
for input in "$inputs"/*.gneiss; do
  core="${input%.gneiss}.core"
  "$baseline" emit-core --frontend seed --sysroot "$PWD" "$input" > "$core" || exit 1
  for binary in "$baseline" "$optimized"; do
    "$binary" run-core "$core" || exit 1
  done
done
```

```scheme
(module loop)

(define (work ignored)
  (define (loop i acc)
    (if (int= i 0) acc (loop (- i 1) (+ acc (mod i 97)))))
  (loop 5000000 0))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 239998917) 0 1))

(module collatz)

(define (work ignored)
  (define (steps n count)
    (if (int= n 1) count
      (steps (if (int= (mod n 2) 0) (/ n 2) (+ (* 3 n) 1)) (+ count 1))))
  (define (loop i total)
    (if (int= i 0) total (loop (- i 1) (+ total (steps i 0)))))
  (loop 100000 0))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 10753840) 0 1))

(module tree)
(define-type Tree Leaf (Node Tree Tree))
(define (tree depth)
  (if (int= depth 0) Leaf (Node (tree (- depth 1)) (tree (- depth 1)))))
(define (count tree)
  (match tree [Leaf 1] [(Node left right) (+ 1 (+ (count left) (count right)))]))

(define (work ignored)
  (define (loop i total)
    (if (int= i 0) total (loop (- i 1) (+ total (count (tree 15))))))
  (loop 20 0))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 1310700) 0 1))

(module intmap)

(define (work ignored)
  (define (build i m)
    (if (int= i 0) m (build (- i 1) (int-map-insert i i m))))
  (define (lookup i m total)
    (if (int= i 0) total
      (match (int-map-get i m)
        [None (panic "missing")] [(Some v) (lookup (- i 1) m (+ total v))])))
  (lookup 50000 (build 50000 int-map-empty) 0))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 1250025000) 0 1))

(module strmap)

(define (work ignored)
  (define (build i m)
    (if (int= i 0) m (build (- i 1) (str-map-insert (int->str i) i m))))
  (define (lookup i m total)
    (if (int= i 0) total
      (match (str-map-get (int->str i) m)
        [None (panic "missing")] [(Some v) (lookup (- i 1) m (+ total v))])))
  (lookup 50000 (build 50000 str-map-empty) 0))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 1250025000) 0 1))

(module vec)
(import gneiss.vec as vec)
(define (work ignored)
  (define (build i acc)
    (if (int= i 0) (vec.builder-finish acc)
      (build (- i 1) (vec.builder-push i acc))))
  (let [sorted (vec.sort-ints (build 50000 vec.builder-empty))]
    (+ (vec-get 0 sorted) (vec-get 49999 sorted))))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 50001) 0 1))

(module str)
(import gneiss.str as str)
(define (work ignored)
  (define (build i acc)
    (if (int= i 0) (str-byte-len (str.builder-finish acc))
      (build (- i 1) (str.builder-push-line "hello" acc))))
  (build 100000 str.builder-empty))
(decl main : [String] -> Int)
(define (main args) (if (int= (work args) 600000) 0 1))

```

</details>

### A2 verification and timing audit

The formal-required suite passed 512 tests. The eight new VM tests took
at most 7 ms each in the debug test profile. They compare exact trap spans,
fuel and cancellation boundaries, and cover retained partials, parameter
layout, dead temporary roots and both collection thresholds.

With default test parallelism, 69 existing tests exceeded two seconds.
The two bootstrap tests share the three-generation build and self-check
(49.72 s maximum). Graph/project, info/registry and protocol/repair tests
include waits for shared harness initialization (6.39, 25.67 and 29.47 s
maxima). The remaining flagged tests exercise Box 1 compilation, real CLI
and project startup, compiler/stdlib entry graphs, or server edits and
restart. These cases retain their distinct end-to-end coverage. No timing
threshold or existing behavior assertion was relaxed.

## Phase A3 native string scan

Reading a 5,688,890-byte file and splitting its 200,000 lines took **251.46 ms**
with the native scan, down from **538.58 ms** at `973ba69` (**2.14× faster**).
Both times are medians of six measurements on macOS arm64 with rustc
1.91.0-nightly (`07d246fc6`). Each build used its own release executable and
its own `gneiss.str`. Two warm-up pairs preceded the six measured pairs. The
order alternated, with no concurrent tests or builds during measurement.

The input was generated with the following Python snippet.

```python
with open("lines.txt", "wb") as output:
    for i in range(200_000):
        output.write(f"line {i} sample benchmark\n".encode("ascii"))
```

For each revision, compile this module once with
`gneiss emit-core --frontend seed --sysroot "$PWD" scan.gneiss > scan.core`.
Time `gneiss run-core scan.core -- lines.txt` in a fresh process. The interval
includes Core verification, file I/O, splitting and validation.

```scheme
(module scan)
(import gneiss.str as str)
(decl main : [String] -> Int)
(define (main args)
  (match (io-read-file (vec-get 0 args))
    [(Err message) (panic message)]
    [(Ok text)
      (let [lines (str.split-lines text)]
        (if (and (int= 200000 (vec-len lines))
                 (str= "line 199999 sample benchmark" (vec-get 199999 lines)))
          0 1))]))
```

The formal-required debug run passed 525 tests. The eight end-to-end byte tests
took 3–83 ms each, and the two heap tests took at most 1 ms. Compiling and
resolving the new stdlib entry through the differential harness took 1.17 s
and 1.25 s respectively. Seventy existing tests exceeded the two-second review
threshold. They retain distinct CLI, project, server, and compiler-entry
coverage, including shared fixture startup. The longest were the three-stage
bootstrap and self-check (53.25 s), the former live-tool protocol and repair suite (30.11 s), and
information and registry tests (26.73 s).

## Priority 3 native vector combinators

The comparison below uses the same VM for both columns. The baseline loads
`gneiss.vec` from `d14c167`. The native version loads the new stdlib aliases.
Counts cover a single call after module initialization and input construction.

| Stdlib operation | Result | VM steps, baseline → native | VM heap allocations, baseline → native |
| --- | ---: | ---: | ---: |
| `filter` | 5,000 kept | 624,847 → 60,007 | 55,025 → 3 |
| `filter-map` | 5,000 kept | 704,847 → 100,007 | 65,025 → 10,003 |
| `concat-all` | 20,000 elements | 2,179,807 → 4 | 230,025 → 1 |
| `any?` | true | 160,015 → 10,012 | 4 → 3 |
| `all?` | false | 200,022 → 10,011 | 6 → 3 |
| `find` | Some 9999 | 180,024 → 10,019 | 5 → 4 |

The input was the ascending integers 0 through 9,999. Both filters kept even
integers, with the filter-map callback explicitly returning `Some x` or `None`.
Concatenation used 10,000 two-element chunks `[x x]`. The result of each
vector-producing operation was passed to `vec-len`. Both `any?` and `find`
searched for 9,999, and `all?` checked that every value was smaller than
9,999. The query results were converted to integers in Gneiss.

VM steps are measured by fuel consumed. Heap allocations are the change in
`heap.live() + heap.reclaimed` across the call. Native Rust work inside a
primitive does not consume additional VM steps. In particular, concatenation
still copies every element once. These counts do not measure wall-clock time
or Rust allocator calls.

The formal-required debug suite passed all 508 tests. Each new test took at
most 13 ms. The 57 existing tests above two seconds cover the three-generation
bootstrap and self-check (53.8 s maximum), Box 1 compilation, real CLI and
project startup, compiler entry resolution and execution, or live server
sessions. These tests retain their existing coverage and timing thresholds.

## Stdlib/prelude/parser cleanup coverage

The curated user prelude is checked through both the compiler CLI and service.
Stage 0 fixtures stay unchanged; their self-hosted differential and Core CLI
round trips use temporary `gneiss.*` copies to retain the raw bootstrap prelude.
Resolver metadata comparisons adapt only the intentional ambient primitive map;
ASTs, nominal types, imports, ordering and spans remain exact. `gneiss.parse`,
like `gneiss.macros`, is outside seed syntax inventories and receives real
self-hosted compilation/execution plus full formatter coverage.

Removed fold API tests have no surviving API to protect. Ordinary vector
fold/fold-indexed/reverse behavior remains in `stdlib`, windows in `stdlib_core`,
byte scans in `stdlib_bytes`, and short-circuit traversals in `stdlib_core`.
Lexer-specific predicates moved out of public `gneiss.char`: general character
classification stays exhaustive in `stdlib`; accepted ASCII identifier classes
and precise rejection spans are exercised through the `stage2_tools` reader.

The serial debug timing audit still flags retained compiler and process-level
workloads: shared bootstrap/tampering (~43s) and fixed-point self-check (~11s),
Box 1 CLI diagnostic/macro/formatter cases (~2–9s), CLI fixture/argument/exit and
Core round-trip cases (~2–5s), project discovery/dependency/server cases (~3–9s),
self-hosted formatter entries (~2.3s), compiler resolver entries (~2.7–4.7s), and
real server startup/repair/root discovery (~2.3–5.4s). These preserve the distinct
coverage owners above; they remain profiling targets rather than raised limits.

The new parser acceptance binary reports shared cold self-hosted compilation
separately (~4.4–4.7s debug). Its first named test owns that one-time initialization;
other cases reuse verified bytecode. This exceeds the per-test review signal
because the real macro-bearing library and acceptance grammar are compiled once,
not because parsing is slow. Execution measurements at 2,500/5,000 tokens were
~34/65ms debug (~1.9x for twice the input), with exact counts/sums and bounded VM
frames. Runtime measurements exclude shared compilation. Wall-clock durations
are reported, not asserted as flaky test limits.

Final verification passed all 527 Rust tests, Clippy with warnings denied, strict
Emacs byte compilation, and all 57 ERT tests. The release parser acceptance
binary passed all seven cases: 2,500/5,000 tokens took 25.6/49.3ms (~1.93x).
Its shared cold compiler initialization accounts for the ~3.9s suite duration,
above the 0.25s review signal for the same distinct compilation workload described
above; parser execution stays below that signal. The final tree preserves the
starting contents of the protected examples/README and leaves Core, VM, formal,
conformance tests and fixtures unchanged.

## Static module Slice 2 coverage

`modules_slice2` owns source-level signature, structure, projection, sealing,
import/export, initialization-order and warm-cache behavior. It shares one real
self-hosted frontend on a dedicated owner thread; individual requests report
execution time separately from that shared initialization. One fresh frontend
comparison deliberately owns the cold/warm equivalence check. These cold compiler
builds exceed the two-second debug review signal; ordinary module requests remain
small and do not repeat compiler construction per fixture.

`modules_identity` owns exact canonical path/key bytes, SCC ordering, layout
propagation, legacy allocation registration and the injected collision seam.
Its helper-level scaling checks count VM instructions for alias normalization,
sharing refinements, nested matching and dependency collection: quadrupling input
size must avoid the
quadratic growth that repeated subtree scans would introduce. Surface admission
and execution remain covered through the compiler service, Core verifier and VM
in `modules_slice2`; the internal seam does not replace that coverage.

The existing bootstrap test owns byte-identical Stage 1 → 2 → 3 output, and the
Stage 2 tool test owns canonical formatting of every added compiler module.
Resolver differentials retain Stage 0's empty signature-obligation list while
checking the unchanged legacy nominal identities and ordinary source behavior.

The serial debug timing audit found 70 cases above two seconds. The new surface
suite's two owners were shared frontend initialization (2.41 s) and the deliberate
fresh-service comparison (2.44 s); measured module requests were 1–109 ms. The
remaining flagged cases retain their compiler graph, bootstrap, CLI, project,
and live-server coverage. No timing limits or existing assertions were relaxed.
At 32 versus 128 inputs, the new deterministic counters grew about 4× for alias
chains, refinements, nested matching, dependency collection, and empty nested
structure elaboration. The latter used 113,296 versus 453,328 VM instructions.

Final verification passed all 619 tests with default test parallelism, including
both bootstrap gates and canonical self-formatting, plus
`cargo clippy --all-targets -- -D warnings`. The 26 source-level Slice 2 tests
share the frontend; parallel test durations include queue and startup waits, so
the serial audit above separates those costs from individual module requests.

## Static module Slice 4

`modules_slice4` owns the self-hosted live acceptance cases M-P10, M-P11,
M-P13 and M-N23. One frontend and session share qualified eval, public metadata,
compatible comparator edits, documented batch replacement and atomic two-step
layout migration/GC. The roughly three-second debug cold frontend initialization
is justified by this distinct live acceptance path; candidate edits reuse its
compiler cache. The separate terminal process owns actual `,doc`, `,inspect`
and `,repair` command routing and rendering. The dogfood CLI case owns production
launcher compilation/Core verification, execution and canonical formatting of
`examples/modules/`; its two cold compiler processes take roughly seven seconds
combined. These cases do not duplicate bootstrap fixed-point checks.

The focused Emacs static-module integration case takes roughly three seconds,
including a real server startup. It owns qualified CAPF/xref and C-c C-c layout
publication into `*gneiss-repair*`, replacement, commit and heap inspection.
The separate mock ERT case isolates exact UpperCase token bounds, immediate
namespace filtering and eldoc requests without another compiler startup.

The Slice 4 acceptance run passed all 643 tests with
`GNEISS_REQUIRE_FORMAL=1 cargo test -- -Z unstable-options --report-time --nocapture`.
The nightly test runner's timing flag changes reporting only. New-case timings
were 2.95 s shared frontend initialization plus 1.22 s live workflow, 3.46 s for
the terminal transcript, and 6.77 s for dogfood CLI checks. Default scheduling
includes shared-service queue waits; 135 reported tests exceeded two seconds,
including the existing bootstrap, repeated fresh-cache comparisons and compiler
corpus owners documented above. No existing test was removed or weakened.
Clippy passed with warnings denied; all 51 live-client ERT tests passed in
35.82 s, including the new real static-module repair case. Strict byte compilation
of the changed Emacs client also passed. After Clippy's formatting-only cleanup,
the three Slice 4 acceptance tests were rerun and passed.
