# Compiler test coverage and performance

The default suite must retain semantic conformance, independent Core verification,
and compiler differential coverage. Reducing elapsed time must not silently reduce
the corpus, weaken assertions, or move existing acceptance cases behind `ignore`.
Language contracts remain authoritative.

## Coverage ownership

| Evidence | Owner | Cost policy |
| --- | --- | --- |
| Surface behavior and runtime traps | `conformance`, `primitives`, `gc`, `cli` | Small programs with observable results and precise failures |
| Live evaluation, compatible publication and purity (`L1`, `L2`, `L3a`, `L8`, `LN1`, `LN2`) | `stage5_live` | Small real-source sessions; verify retained-root behavior and precise diagnostics |
| Candidate repair, stale guards and atomic root commits (`L3b`–`L6`, `LN3`–`LN5`) | `stage6_repair` | In-process source edits isolate transactional invariants |
| Impact analysis, dependency changes and obstacle classification | `stage6_analysis` | Focused source graphs isolate analysis decisions |
| Information queries, retained provenance, revision GC and manifest recovery (`L7`, `L9`, `LN6`) | `stage6_inspect_gc` | In-process metadata assertions and RAII manifest directories |
| Canonical wire framing, dispatch, stdio/TCP lifecycle and CLI startup (`L10`, `LN7`) | `stage6_server` | Real subprocess pipes and localhost sockets; parse every response; retain sessions across invalid requests and reconnects |
| Hostile Core rejection | `core_verify` | Direct malformed IR; independent of either front end |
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
