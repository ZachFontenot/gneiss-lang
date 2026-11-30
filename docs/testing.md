# Compiler test coverage and performance

The default suite must retain semantic conformance, independent Core verification,
and compiler differential coverage. Reducing elapsed time must not silently reduce
the corpus, weaken assertions, or move existing acceptance cases behind `ignore`.
Language contracts remain authoritative.

## Coverage ownership

| Evidence | Owner | Cost policy |
| --- | --- | --- |
| Surface behavior and runtime traps | `conformance`, `primitives`, `gc`, `cli` | Small programs with observable results and precise failures |
| Hostile Core rejection | `core_verify` | Direct malformed IR; independent of either front end |
| Reader/CST and formatter behavior, Stage 2 module formatting | `stage2_tools` | Keep formatting behavior separate from compiler correctness |
| Full AST/span parser parity and compiler module compile/format checks | `stage3_parser_sexp` | Parse every library file once; exercise `parse-forms` separately on focused cases; own compiler module formatting checks |
| TypeId, module loading, exports, SCC and source-context parity | `stage3_resolve` | Keep every library entry context, including dependency reloads; expose each entry as a separately named test |
| Pattern-matrix decisions, reachability, bounded frames | `stage3_exhaust` | Retain focused differential cases; do not repeat compiler module compile/format checks |
| HM behavior, diagnostics, schemes/dependencies, emitted Core and CLI | `stage3_compiler` | Keep every Stage 2 entry, Core verification and execution comparisons; expose library entries separately |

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

Stage 4 bootstrap fixed-point evidence remains separate future work; Stage 3
corpus checks are not a substitute for compiling the compiler with itself.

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
