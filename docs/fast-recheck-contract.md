# Gneiss Phase 1a Contract (Millisecond Rechecks + Cached Pure Live Tests)

This is the authoritative **V1 implementation contract** for **Phase 1a**, which
makes live rechecks fast without weakening any trust-boundary or compatibility
guarantee. It builds directly on the [Stage 5–6 live contract](stage5-contract.md),
the [static ML module contract](modules-contract.md), the
[REPL client contract](repl-client-contract.md), and the [Core contract](core-contract.md).
The [bootstrap design](language-and-bootstrap.md) and [testing policy](testing.md)
remain applicable.

Phase 1a delivers **three mutually reinforcing pillars**, each an independent
observable speedup that composes with the others:

1. **Interface-hash early cutoff** in the self-hosted module compile cache: a
   body-only edit to module `A` no longer re-resolves/re-infers downstream
   module `B` when `A`'s exported interface is unchanged.
2. **Single-SCC incremental `define-form`**: `C-c C-c` rechecks and republishes
   only the edited definition group, verified through a new focused
   `core::verify::verify_delta` trust-boundary helper, with automatic fallback.
3. **Cached pure live tests**: `(define-test …)`, a `,test` command, and a
   content-addressed transitive `RevisionId` verdict cache make affected tests
   rerun in milliseconds while unrelated tests are exact 0 ms cache hits.

All three pillars preserve the frozen Stage 0 seed, the Rust trust boundary, and
the existing surface/Core semantics; every new fast path must be provably
equivalent to the existing full path.

---

## 1. Scope and trust boundary

Phase 1a makes **no changes** to `src/core/ir.rs`, `src/vm/` semantics, the
Stage 0 seed (`src/syntax/`, `src/resolve.rs`, `src/types/`), or the
`#![forbid(unsafe_code)]` invariant. The only new Rust trust-boundary code is one
focused verifier helper (`src/core/verify.rs::verify_delta`, §3.3) and one new
live-side module (`src/live/test_cache.rs`, §4). Everything else is either
self-hosted Gneiss compiler work (`compiler/gneiss/compiler/*`,
`tools/gneiss/fmt.gneiss`), thin live/REPL/Emacs plumbing, or test coverage.

| Concern | Location | New / extended |
| --- | --- | --- |
| Interface fingerprint & early cutoff | `compiler/gneiss/compiler/resolve.gneiss`, `compiler/gneiss/compiler/service.gneiss` | `InterfaceHash`, per-artifact hash + reuse predicate |
| SCC delta request | `compiler/gneiss/compiler/service.gneiss` | `compile-scc-delta` + `CoreDelta` |
| Delta trust-boundary check | `src/core/verify.rs` | `verify_delta(base, &[CoreDef])` |
| Delta publication | `src/live/mod.rs`, `src/live/store.rs` | swap-only publication path |
| `define-test` recognition | self-hosted parser/resolver, `src/live/splice.rs`, `tools/gneiss/fmt.gneiss` | `Kind::Test` |
| Verdict cache | `src/live/test_cache.rs` | `TestKey` → `TestVerdict`, LRU cap 4096 |
| Wire op + commands | `src/live/protocol.rs`, `src/live/server.rs`, `src/repl.rs` | `run-tests`, `,test` |
| Emacs command | `emacs/gneiss-repl.el` | `gneiss-repl-run-tests` (`C-c C-t`) |

**Soundness framing.** Every fast path is *optimization only*: it must produce
bit-identical Core, `TypeId`s, `DefId`s, `TypeScheme`s, `CoreDef.deps`, and
`RevisionId`s as the corresponding full path, and it must never publish a
generation that the full path would reject. Where a fast path cannot be proven
eligible it must **fall back** to the existing full path; a fallback is always
semantically safe.

---

## 2. Pillar 1 — Interface-Hash Early Cutoff

### 2.1 Problem

The self-hosted `ResolvedCache`/`ModuleCache` reuse rule (`resolve-sources-cached-rich`
in `resolve.gneiss`, `compile-project-entry-cached` in `service.gneiss`) reuses a
module's resolved scope, inferred artifacts, and metadata only when that module's
source is byte-identical (`module-cache-matches`) *and* every imported module is
itself a hit. Editing a function **body** inside module `A` therefore invalidates
the cached compilation of every downstream module `B` that imports `A` — even when
`A`'s exported interface (exported types, `TypeId`s, record fields, exported value
`TypeScheme`s, exported macros, and exported static-module signatures/structures/
functors and canonical instance demands) is completely unchanged.

### 2.2 `InterfaceHash`

Define a deterministic **public interface fingerprint** per compiled module, a
16-lowercase-hex-digit string `InterfaceHash`, computed from the module's
*cached export surface* (its `Exports`, `modules.Environment`, and canonical
instance demands), never from implementation bodies, private non-exported
definitions, comments, whitespace, or source spans.

**Covered (anything a downstream consumer can observe at compile time):**

1. The module name.
2. Exported **value names** and their **alpha-normalized `TypeScheme`s**. Alpha
   normalization is exactly `src/live/store.rs::canonical_scheme` semantics:
   canonicalize `TyVarId`s to `0, 1, …` by order of first appearance in
   `scheme.body`, matching `vars`, `body`, `TypeId`s, and calling convention.
3. Exported **nominal `TypeId`s**, constructor **layouts** (constructor name,
   ordered field types), and **record field names/order** — the same identity
   inputs as the §5.2 nominal allocation key in `modules-contract.md`.
4. Exported **syntax macros**: normalized bindings/bodies (the `expand.MacroDef`
   S-expr) **plus their defining lexical dependencies** (the set of
   `DefId`s/`TypeId`s the macro expansion closes over).
5. Exported **static-module** surface: signature bodies, structure trees and
   public capability views, canonical aliases, typed functor templates and their
   defining lexical environments, and canonical instance demands — using the
   canonical identity encoding of `modules-contract.md` §5.1
   (`E(Root/…)`, `QualifiedType`, `HEX16`) so aliases/views normalize to their
   targets before hashing.

**Explicitly EXCLUDED:** function implementation bodies; private non-exported
definitions **unless referenced by an exported macro or exported functor
template** (in which case the referenced private helper's normalized
body/environment participates); comments; whitespace; source spans. Excluding a
private helper that is *not* referenced by an exported macro/functor template is
sound because no downstream consumer can name it.

**Encoding.** Serialize the covered components in deterministic order (module
name first; then sorted-by-name value entries, sorted-by-`TypeId` nominal entries,
sorted-by-name macro entries, and the normalized static-module surface) using the
length-prefixed `N(n)` / `S(s)` / `L(xs)` byte encoding from
`modules-contract.md` §5.1, with **no** whitespace or newlines between bytes.
Each `TypeScheme` is rendered by the existing canonical Core S-expr scheme
formatter after alpha-normalization; each nominal layout by the existing
`D`-encoding; each macro by its canonical `MacroDef` S-expr plus its sorted
defining-dependency `DefId` strings. Hash the resulting bytes with the existing
64-bit FNV-1a arithmetic (`initial = 0xcbf29ce484222325`, xor each byte then
multiply by `0x100000001b3` modulo `2^64`), and render as 16 lowercase hex
digits. Do **not** set the high bit: `InterfaceHash` is compared only against
other `InterfaceHash` values and must remain a distinct domain from `TypeId` /
`RevisionId`.

### 2.3 Early-cutoff rule

When module `A` is recompiled (its source changed) and its freshly computed
`InterfaceHash` is byte-identical to its previous cached `InterfaceHash`, then
every downstream module `B` whose own source is unchanged **MUST** reuse its
cached resolved scope, inferred `CoreDef`s, and metadata without re-parsing,
re-resolving, or re-inferring `B` — even though `A` was recompiled.

Concretely, in `resolve-sources-cached-rich` the reuse predicate for module `B`
becomes: `B` is a full hit when `B`'s source is byte-identical **and** every
imported module is either (a) itself a full hit, or (b) interface-stable (its new
`InterfaceHash` equals its previous cached `InterfaceHash`). Module `A` itself
always recompiles and refreshes its own spans/docs/metadata; only *unchanged*
downstream modules skip work. The edited module's exact source spans and doc
comments are always refreshed (they are not part of the fingerprint but are
always rebuilt for the module actually edited).

### 2.4 Soundness invariants

- **Warm == cold Core.** A warm compile that uses the early cutoff MUST produce
  semantically/structurally identical Core IR — the same `TypeId`s, `DefId`s,
  `TypeScheme`s, `CoreDef.deps`, and (by content-addressed `RevisionId`)
  `RevisionId`s — as a cold compile of the same sources, while preserving exact
  source spans and docs for every module. This is the same equivalence demanded
  of the existing warm cache in `modules-contract.md` §6.3.
- **Interface changes bust the hash.** Changing **any** exported `TypeScheme`,
  nominal layout, record field name/order, macro, signature, capability view,
  canonical alias, functor template, defining lexical environment, canonical
  instance demand — or any private helper captured by an exported macro or
  exported functor template — MUST change `InterfaceHash` and invalidate
  downstream consumers. A body-only edit that preserves all of the above MUST
  leave `InterfaceHash` unchanged.
- **Failed candidates never overwrite last-good state.** A candidate compilation
  that fails parse/resolve/infer/verify MUST NOT overwrite the last-good cached
  `InterfaceHash`, `ResolvedCache`, or module summaries. Cache roots are replaced
  only after all resolution, inference, and metadata work succeeds (the existing
  transaction boundary in `compile-project-entry-cached`).

---

## 3. Pillar 2 — Single-SCC Incremental `define-form` (`C-c C-c`)

### 3.1 Problem

Today `define-form` (`C-c C-c`) re-parses, re-resolves, re-infers, serializes,
parses, and re-verifies the **entire** edited file plus the whole linked program,
taking ~1.2 s even for a one-line body edit. The pipeline in `LiveSession::publish`
→ `analysis::analyze` → `frontend.compile_project` always produces a full
`CoreProgram`.

### 3.2 Fast-path eligibility predicate

A `define-form` edit to a single existing value definition (or a single
mutual-recursion SCC of value definitions) in module `M` is **eligible** for the
SCC delta fast path iff **all** of the following hold, checked against the warm
`ResolvedCache` and the active generation:

1. The incoming batch changes **only** `define`/`define-fn`/`decl` forms for value
   definitions. No change to `module`/`import`/`export` headers, `define-type`,
   `define-record`, `define-syntax`, `define-sig`, `define-struct`,
   `define-functor`, or macro definitions.
2. Every edited definition **already exists** in the active generation under the
   same `DefId` (same module + binding name), and each edited definition's
   explicit or inferred `TypeScheme` is **unchanged modulo alpha-equivalence**
   (`compatible_schemes`). Definitions may be `decl` + body pairs; the paired
   `decl` rule of §3.1 of the live contract still applies.
3. The edited definitions live in **one SCC** (they may be mutually recursive
   with each other; they may reference, but not be referenced by, other
   definitions).
4. **No change to any `TypeId` or any exported/local `TypeScheme` seen by sibling
   definitions in `M`.** If the re-inferred `TypeScheme` *does* change (or any
   edited def is new, or deleted, or a type/macro/module form changes), the
   compiler signals `fallback` and the session runs the full `compile_project`
   path (which in turn opens the normal incompatible-change repair if needed).

The seed frontend is always ineligible (it has no warm `ResolvedCache`); the fast
path is self-hosted only.

### 3.3 `compile-scc-delta` and `verify_delta`

**Compiler service.** `service.gneiss` gains a `compile-scc-delta` operation
carrying the edited form(s) plus the module name against the warm
`ResolvedCache`. It expands/parses/infers **only the edited SCC** against the
cached module scope (the same partial-SCC machinery already used by
`infer-recovery` / `recover-project-cached`) and returns a small `CoreDelta`:

```text
CoreDelta := (delta (defs [CoreDef]) (fallback <Bool>) [(diagnostic …)])
```

`defs` is the ordered `[CoreDef]` for the edited SCC with refreshed spans/docs.
`fallback` is `true` when the edit is ineligible or the inferred scheme changed
(or any other fast-path precondition fails); in that case the session falls back
to `compile_project`. A compile error needing sibling recovery also yields
`fallback true` (or the existing `NeedsRepair` candidate path).

**Trust boundary.** `src/core/verify.rs` gains:

```rust
pub fn verify_delta(base: &CoreProgram, delta: &[CoreDef]) -> Result<()>;
```

`base` is the **already-verified** active program (`LiveSession.core`, which has
passed `verify`). `delta` is the untrusted replacement/insertion SCC. `verify_delta`
is **purely syntax-directed — zero unification, zero generalization, zero
pattern-matrix compilation** — and must reject any `CoreDef` that is not exactly
equivalent to what a full `verify(base ∪ delta)` would admit. For each delta def:

1. Depth-check (`check_def_depth`).
2. `DefId` discipline: a delta def either replaces an existing `base` def with the
   same `DefId`, or is a fresh `DefId` not present in `base`; duplicates are
   `"duplicate Core DefId"`.
3. **Exact scheme equality with `active_gen`:** `canonical_scheme(delta.scheme)`
   must equal `canonical_scheme(base.defs[id].scheme)` for a replacement, or the
   def's own scheme must be consistent for a fresh def. Any divergence is a
   `"delta definition scheme mismatch"` at the def span — never a silent scheme
   change.
4. **Exact minimal deps:** the delta def's `deps` must reference only `base`
   types/defs or other delta defs in the same SCC; each `DepRef::Def`'s
   `expected_scheme` must equal the target's scheme (alpha-normalized); and
   `used_defs == def_deps` / `used_types == type_deps` (reusing the existing
   `"unused Core global dependency"` / `"unused Core type dependency"` /
   `"undeclared Core global dependency"` / `"undeclared Core type dependency"`
   checks).
5. **Function-only cycles & value restriction:** delta-local cycles must be
   function-only (`"cyclic Core top-level definition must be a Lam"` /
   `"Core recursive cycle requires a syntactic Lam body"`); `LetRec` bindings must
   be `Fun` + syntactic `Lam` (`"Core LetRec requires a function type and
   syntactic Lam RHS"`); escaping/duplicate type binders are rejected
   (`"Core Let type parameter escapes its scope"` / `"unbound Core type variable"`).

`verify_delta` reuses the existing `Checker` internals; it does **not** run the
whole-program `check_top_level_cycles` over `base` again (the `base` is already
verified and acyclic, and delta replacements cannot introduce a cycle through
`base` without an eligible SCC that the delta-local cycle check covers).

### 3.4 Fast-path publication pipeline

When the delta is verified:

1. `LiveSession` checks live purity for the delta defs (`src/live/store.rs::check_purity`
   semantics; `PureInitHostIo` if a delta def is a pure constant).
2. Compile **only** the delta `CoreDef`s into new `CodeStore` chunks
   (`compile::compile_live_verified`), reusing the existing `RevisionId`
   machinery (`revision_id_for_def` / SCC hashing) so the delta defs' `RevisionId`s
   bit-match the full program's.
3. Clone the active `GenTable`, swap **only** the delta `DefId` slots (and any
   changed constant slots), and publish `GenId(active + 1)`. Retained roots and
   all other slots are preserved with zero obstacles; the unchanged definitions
   keep their `RevisionId`/`CodeId` (the content-addressed rule of §3.1 of the
   live contract).
4. If the delta is ineligible, fails verification, changes a scheme, or needs
   sibling recovery, the session runs the existing full `compile_project` →
   `stage_publication` path (and the existing `NeedsRepair` candidate protocol if
   incompatible callers or live obstacles appear).

### 3.5 Equivalence invariant

Publishing via `compile-scc-delta` MUST produce the **exact same** `GenTable`
schemes, `RevisionId`s, `CoreDef.deps`, runtime behavior, and metadata/spans as
publishing the same source edit via the full `compile_project` path — just in
**milliseconds** instead of seconds. A differential test drives the same edits
through both paths and asserts bit-identical `core`, `revisions`, `constants`,
and dispatch.

---

## 4. Pillar 3 — Cached Pure Live Tests

### 4.1 Surface syntax and canonical return type

```text
TestDecl ::= "(define-test" LIdent Expr+ ")"
```

`(define-test name expr …)` is a **top-level named test form** using a lowercase
test identifier `LIdent`. No `decl` accompanies it: its signature is fixed.

**Canonical return type: `Bool`.** `true` = pass, `false` = fail. Rationale:
boolean assertions are one-liners with zero boilerplate
(`(define-test parse-empty (int= 0 (vec-len [])))`), and it composes trivially
with `and`/`or`. Detailed failures are expressed two ways that both retain exact
messages and spans:

- **`panic "…"`** — the existing `panic : String -> a` primitive. A test that
  traps records a `Fail { reason = <trap message>, span }` verdict.
- **A helper** `assert-eq` in stdlib (or user code) that `panic`s a formatted
  `"expected <e>, got <a>"` message; this is ordinary surface code, not a new
  primitive or Core construct. For example:

  ```scheme
  (decl assert-eq : Int -> Int -> Unit)
  (define (assert-eq expected actual)
    (if (int= expected actual)
      ()
      (panic (str.join "" ["expected " (int->str expected) ", got " (int->str actual)]))))
  ```

The earlier alternative `Result String Unit` was rejected because it forces every
trivial assertion into `Ok ()` / `Err "…"` plumbing; `Bool` keeps the zero-
boilerplate V1 goal while `panic`/`assert-eq` still give exact failure messages
and spans. Runtime traps (overflow, `panic`, out-of-bounds) are captured as
explicit `Fail(trap message, span)` verdicts, never as server crashes.

### 4.2 Elaboration to unchanged Core IR

`(define-test foo body …)` lowers to a **private/tagged zero-argument function**
`CoreDef` with **no Core IR schema changes**:

- `id` = `"<module>.$test.foo"` (the `$test` segment is an unavailable surface
  prefix, like `@static-module/`), a plain `DefId` string.
- `scheme` = `Unit -> Bool`.
- `body` = `Lam { param, param_ty = Unit, body }` where `body` is exactly the
  lowered `define`-style body: earlier expressions must be `Unit` (strict `Unit`
  checking), the final expression has type `Bool`.
- `deps` = **exact minimal** `CoreDef.deps` collected once from the final
  schemes/terms (referenced nominal `TypeId`s and global `DefId`s with expected
  schemes), per `modules-contract.md` §6.1.

`define-test` lives entirely in the self-hosted parser/resolver/formatter and
`src/live/splice.rs`; the Stage 0 seed is **untouched** and there are **zero
bootstrap-seed changes**. The resulting `CoreDef`s pass the existing
`core::verify` unchanged.

### 4.3 Purity enforcement (soundness of caching)

A `define-test` MUST be **transitively pure**:

- **Static check:** the test body's transitive `CoreDef.deps` closure must not
  reach any `io-*` primitive. If it does, reject with diagnostic substring
  `"pure test cannot perform host I/O"` at the exact offending primitive
  reference span (or the test's span when the reference is indirect). `panic` is
  **allowed** (it becomes a `Fail` verdict, §4.1).
- **Runtime enforcement:** every test executes inside `SandboxHostIo`
  (`src/vm/host_io.rs`), which traps any host capability with
  `"host I/O is disabled in sandboxed evaluation"`, so even indirect host I/O
  smuggled through a higher-order closure is **mechanically impossible** at
  runtime. Tests also run under the existing cooperative fuel budget and the
  `interrupt` cancellation signal (`execution fuel exhausted` /
  `execution interrupted`), so a non-terminating test cannot lock the server.

### 4.4 Transitive `RevisionId` cache (`src/live/test_cache.rs`)

- **`TestKey(T)`** = deterministic 64-bit hash of `RevisionId(T)` concatenated
  with the **transitive `RevisionId`s of every `DefId` and `TypeId` in `T`'s
  transitive `CoreDef.deps` closure**, ordered deterministically. `RevisionId`
  already hashes canonical Core S-exprs ignoring comments/whitespace/spans
  (`src/live/store.rs`), so `TestKey` changes exactly when the test's *observable
  behavior* changes.
- **Cache map** `TestKey -> TestVerdict`, where
  `TestVerdict = Pass { elapsed_us } | Fail { reason, span, elapsed_us }`,
  bounded by an **LRU capacity cap of 4096 entries** so memory never grows
  unboundedly. Eviction is least-recently-used with a deterministic tie-break
  (insertion order), so repeated runs are reproducible.

**Exact incremental execution:**

- Edit `parse` → only tests whose `TestKey` changed (e.g. `query`, `export`, and
  `parse` itself) re-run; `auth` tests are **0 ms cache hits**.
- Edit comments, formatting, or an unrelated module → `TestKey`s unchanged →
  **0 tests re-run**.
- Rollback / revert an edit back to a prior body → the old `TestKey` is still in
  the cache → **0 ms cache hit**.

The cache is content-addressed and therefore survives generation advances;
`revision GC` may additionally drop verdict entries whose `RevisionId` was
reclaimed, but the LRU cap alone is sufficient for the memory bound.

### 4.5 Wire protocol, terminal REPL, and Emacs

**Wire op:**

```text
(req <id> run-tests [(module "<m>")] [(only-affected <Bool>)] [(fresh <Bool>)])
```

Returning a structured verdict payload:

```text
(ok (tests (passed <N>) (failed <N>) (cached <N>) (executed <N>) (elapsed-ms <N>)
           [(test "<name>" (module "<m>") (status pass|fail)
                  (cached true|false) (elapsed-us <N>)
                  [(reason "<…>")] [(span (file-id …) …)]) …]))
```

`module` restricts to one module (default: all loaded modules). `only-affected
true` (default) runs only cache-miss (changed) tests and reports the rest as
`cached true`. `only-affected false` reports the full suite while still using the
cache. `fresh true` bypasses the cache and re-executes every test. `cached`
reflects whether a verdict came from the cache; `executed`/`cached` are the
disjoint counts of newly-run vs cache-hit tests.

**Terminal REPL (`src/repl.rs`):**

| Input | Behavior |
| --- | --- |
| `,test` | `run-tests` `(only-affected true)` over the active module. |
| `,test <module>` | `run-tests` restricted to `<module>`. |
| `,test --all` | `run-tests` `(only-affected false)` over all modules. |
| `,test --fresh` | `run-tests` `(fresh true)` over all modules. |

Output is plain text, one line per executed test
(`PASS app.parse (1.2ms)`, `FAIL app.query: expected 3, got 4 (file:l:c)`), a
`cached: N` summary for cache hits, and a final
`passed: P  failed: F  cached: C  executed: E  elapsed: Tms` line. Failures never
masquerade as successes and never end the session.

**Emacs (`emacs/gneiss-repl.el`):** new command `gneiss-repl-run-tests` bound to
`C-c C-t` in `gneiss-mode`/`gneiss-live-mode`, sending `run-tests` with the
current module (prefix argument = `--all`). Failures populate the existing
`*gneiss-errors*`-style clickable diagnostics with the exact span.

**Optional auto-run summary.** When the session has tests, `published`,
`committed`, and `updated` publication payloads gain an optional
`(affected-tests <N>)` count (number of tests whose `TestKey` changed by this
publication). Clients may render it or auto-run; auto-running is opt-in and off
by default (no server-side auto-execution).

### 4.6 Splicing and formatting

`src/live/splice.rs` recognizes `define-test` as a new `Kind::Test` so `C-c C-c`
splices tests cleanly alongside functions (same `(name, kind)` key rules;
`define-test` and `define` are distinct kinds). `tools/gneiss/fmt.gneiss` formats
`(define-test name body …)` identically to `(define name …)`: head + name on the
header line, body broken/indented per the existing CST layout rules.

---

## 5. Conformance and adversarial battle-test matrix

All cases use the self-hosted compiler and the unchanged Core verifier. Negative
cases assert the stated diagnostic/trap reason substring **and** the exact
half-open byte `Span` `(file, start, end)`; a quoted source slice identifies the
exact occurrence, with offsets computed from it, not a hardcoded token index
(per `modules-contract.md` §9 and `testing.md`). Live-obstacle assertions use
root/retaining-path/old-`TypeId` because obstacles are not syntax diagnostics.

### 5.1 Positive cases

| ID | Concrete case and required result |
| --- | --- |
| **FR-P1** | In a two-module project, edit only a function **body** in `A` (same `decl`). Recompile: `A` recompiles (its spans/docs refresh), `A.InterfaceHash` is unchanged, downstream `B` reuses its cached scope/`CoreDef`s/metadata without re-resolve/re-infer. |
| **FR-P2** | Warm-with-early-cutoff output is byte-identical to a cold compile of the same sources: same `TypeId`s, `DefId`s, `TypeScheme`s, `CoreDef.deps`, and `RevisionId`s; spans/docs accurate for every module. |
| **FR-P3** | In `examples/modules/ordered.gneiss`-style fixture, edit only `IntOrd.compare`'s body (preserving its scheme and nominal layout). Its `InterfaceHash` is unchanged, `MakeMap(IntOrd)` consumers are early-cutoff cache hits, and `Map` `TypeId`s are unchanged (`functor_argument_body_edit_preservation`). |
| **FR-P4** | `C-c C-c` a one-line body edit to a single `define` in `examples/live-sim/sim/engine.gneiss`: the SCC delta fast path fires, `verify_delta` passes, and publication swaps only that `DefId` slot into `GenId + 1`; siblings and retained roots are preserved. |
| **FR-P5** | Differential parity: the same edit via `compile-scc-delta` and via full `compile_project` yields identical `GenTable` schemes, `RevisionId`s, `CoreDef.deps`, runtime behavior, and metadata. |
| **FR-P6** | Measurable speedup: a one-line body edit in a multi-module fixture publishes in milliseconds (≤ a small fraction of the ~1.2 s full path) with no loss of correctness; a type/scheme/macro edit cleanly falls back to the full path. |
| **FR-P7** | `define-test` parses, formats (idempotent, `define`-style), and splices via `C-c C-c` (`Kind::Test`); elaborated Core is `<mod>.$test.name : Unit -> Bool` with exact minimal deps and passes `core::verify`. |
| **FR-P8** | Transitive `RevisionId` caching: editing `parse` re-runs only `query`/`export` (whose `TestKey` changed); `auth` tests are cached hits (0 ms). |
| **FR-P9** | Comment/format-only edits and unrelated-module edits leave all `TestKey`s unchanged → 0 re-runs; reverting a body back to a prior revision is a cache hit. |
| **FR-P10** | `,test` (affected), `,test --all`, `,test --fresh`, and Emacs `C-c C-t` all produce structured verdicts with correct `passed`/`failed`/`cached`/`executed`/`elapsed-ms` counts and per-test status/reason/span. |

### 5.2 Negative / adversarial cases

| ID | Input/edit | Required assertion |
| --- | --- | --- |
| **FR-N1** | Change an exported `TypeScheme` / `TypeId` / exported macro / sealed capability view / private helper captured by an exported macro or functor template. | The edited module's `InterfaceHash` differs from the previous value (never stale downstream reuse). |
| **FR-N2** | A candidate edit that fails parse/resolve/infer/verify. | Last-good `InterfaceHash` and `ResolvedCache` are unchanged (cache roots not replaced on failure). |
| **FR-N3** | Hostile `CoreDelta` fed directly to `verify_delta`: (a) wrong scheme vs `active_gen`, (b) missing/extra `deps`, (c) escaping type var, (d) non-`Lam` `LetRec`, (e) non-function cycle. | Rejected with the exact substring and def span: `"delta definition scheme mismatch"`; `"unused Core global dependency"` / `"unused Core type dependency"` / `"undeclared Core global dependency"`; `"Core Let type parameter escapes its scope"` / `"unbound Core type variable"`; `"Core LetRec requires a function type and syntactic Lam RHS"`; `"cyclic Core top-level definition must be a Lam"`. |
| **FR-N4** | `(define-test bad 42)` (non-`Bool` body). | `"define-test body must have type Bool"` at the exact body span `42`. |
| **FR-N5** | `(define-test t (io-read-file "x"))` or `(io-println "x")`; plus an indirect `io-*` smuggled through a higher-order closure. | Direct: `"pure test cannot perform host I/O"` at the `io-…` reference span. Indirect: rejected statically where the reach is statically visible, otherwise trapped at runtime by `SandboxHostIo` with `"host I/O is disabled in sandboxed evaluation"`. |
| **FR-N6** | `(define-test t (loop))` (non-terminating). | Bounded cleanly by cooperative fuel/interrupt as a `Fail` verdict (`"execution fuel exhausted"` or `"execution interrupted"`), server never locked; subsequent requests succeed. |
| **FR-N7** | `(define-test t (panic "boom"))`. | `Fail` verdict with reason `"boom"` and the `panic` span, cached deterministically until a transitive dep changes (revert → cached hit). |

---

## 6. Implementation swarm plan (disjoint slices)

| Slice | Files (primary) | Deliverable & acceptance gate | Non-goals |
| --- | --- | --- | --- |
| **A1** `recheck-early-cutoff` | `compiler/gneiss/compiler/resolve.gneiss`, `compiler/gneiss/compiler/service.gneiss` + warm/cold differential tests | `InterfaceHash` encoding + per-artifact storage; early-cutoff reuse predicate; FR-P1–P3, FR-N1, FR-N2. Warm == cold Core. | No Rust changes; no delta path; no tests. |
| **A2** `recheck-scc-delta` | `src/core/verify.rs` (`verify_delta`), `compiler/gneiss/compiler/service.gneiss` (`compile-scc-delta`), `src/live/{mod,store}.rs` delta publication + parity/benchmark tests | FR-P4–P6, FR-N3. Bit-identical parity with full `compile_project`; automatic fallback on scheme/type/macro edits and the seed frontend. | No interface-hash changes beyond what A1 provides. |
| **B** `live-test-cache` | self-hosted parser/resolver, `tools/gneiss/fmt.gneiss`, `src/live/splice.rs`, `src/live/test_cache.rs`, `src/live/{protocol,server}.rs`, `src/repl.rs`, `emacs/gneiss-repl.el` + ERT | `define-test` parse/format/splice/elaborate; `TestKey` cache; `run-tests` + `,test` + `C-c C-t`; FR-P7–P10, FR-N4–N7. | No Core IR or seed changes; no early-cutoff or delta work. |

**File-disjointness notes.** A1 and B touch completely disjoint files. A2 shares
`compiler/gneiss/compiler/service.gneiss` with A1, so **A2 follows A1** for that
one file (A2's `compile-scc-delta` composes with A1's interface-stable scope
reuse). A2's `src/core/verify.rs` and `src/live/{mod,store}.rs` are disjoint from
A1 and B. A2 and B both touch `src/live/mod.rs` (A2 for the delta publication
entry point, B for wiring the verdict cache into `LiveSession`); coordinate on
that single integration point. B's `src/live/splice.rs` (`Kind::Test`) is
disjoint from A2's `src/live/store.rs`.

---

## 7. Verification requirements

Before any slice is considered complete:

1. `cargo test` and `cargo clippy --all-targets -- -D warnings` pass.
2. Every negative case asserts the exact diagnostic/trap substring **and** the
   exact offending `Span` (or source slice), never a bare `.is_err()`.
3. Per-test elapsed times are inspected; any single test >2 s debug / >0.25 s
   release must be profiled or explicitly justified (per `testing.md`). The fast
   paths are measured with before/after timings, and the equivalence
   (warm == cold, delta == full) is asserted structurally, not just by timing.
4. No `vec-slice`/`vec-concat`/`str-slice-bytes` in loops or recursion, no
   repeated subtree traversals, no per-call constant allocations, no duplicated
   large branches — the VM cost model of `AGENTS.md` applies to all new Gneiss.
5. `InterfaceHash`/`TestKey` hashing reuses ordered maps and length-prefixed
   encodings; deterministic on every platform (no traversal-order salt).
