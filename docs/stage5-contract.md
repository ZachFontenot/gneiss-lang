# Gneiss Stage 5–6 Contract (Live Server, Multi-Granularity Updates, Info Layer, Repair & Revision GC)

This document specifies **Stages 5–6** of the Gneiss bootstrap roadmap (see [language-and-bootstrap.md](language-and-bootstrap.md), [core-contract.md](core-contract.md), and [stage3-contract.md](stage3-contract.md)).

Rather than building an internal-only live evaluator and bolting editor/agent tooling on later, Stages 5–6 define a **multipurpose Slynk/Swank/nREPL-style live server** (`LiveSession` + canonical S-expr wire protocol) that serves two first-class clients over the same verified backend:

1. **Interactive editor integration (Emacs `gneiss-mode` / REPL):** send a single expression, a single definition (`C-c C-c`), a whole module/buffer (`C-c C-k`), or a multi-module project update; query inferred types at point (`eldoc`), symbol docs/definitions (`xref`), completions, reverse references, and live closure/heap inspection.
2. **Agentic & programmatic harnesses:** submit structured edits and multi-module refactors, inspect structured repair conditions and live heap obstacles, apply generation-guarded repair actions, and query live program metadata over stdio or localhost TCP.

**Explicit Stage 5–6 non-goals:** No weakening or bypass of `src/core/verify.rs` (every candidate and eval still passes independent Core verification before bytecode compilation or installation), no Stage 0 surface grammar or primitive additions, no multi-generation coexistence for incompatible ADT layouts (initially reject until live obstacles are replaced or released), no general mutable references or concurrent multi-threaded VM evaluation, and no Stage 7 self-hosted Gneiss REPL / Ctrl-C rollback harness or Emacs minor-mode UI implementation yet (Stage 7 builds directly on the protocol and server specified here).

---

## 1. Architecture & Ownership Boundary

The live runtime kernel and protocol dispatcher live inside the permanent Rust trust boundary (`#![forbid(unsafe_code)]`) so live publication, type/symbol queries, heap inspection, obstacle scanning, and revision reclamation are directly backed by `core::verify` and the handle-indexed `Heap` slab.

| Component | Location | Responsibility |
| --- | --- | --- |
| `CodeStore` & `CodeMeta` | `src/vm/bytecode.rs`, `src/vm/compile.rs`, `src/vm/vm.rs` | Slab-allocated `Option<CodeChunk>` arena indexed by `CodeId(u32)` with per-chunk `RevisionId`, `DefId`, creation `Span`, and capture metadata (`name`, `CoreType`) for closure inspection and reclamation |
| Live kernel (`LiveSession`) | `src/live/mod.rs`, `src/live/store.rs`, `src/live/splice.rs` | Immutable `Generation`s, content-addressed `RevisionStore` (SCC-aware revision hashing), `SourceSnapshot` store, typed `LiveRoot` registry, coherent evaluation, multi-granularity updates (`eval`, `define-form`, `undefine`, `load-module`, `load-project`), compatible publication |
| Repair & obstacle engine | `src/live/repair.rs` | `Candidate`, structured `Condition`s, generation-guarded `RepairAction`s, BFS heap obstacle scanner (live closures + live ADT values), atomic multi-def + root commit, shelve/discard/rebase |
| Information layer, inspection, GC & manifest | `src/live/info.rs`, `src/live/inspect.rs`, `src/live/gc.rs`, `src/live/manifest.rs` | Editor/agent queries (`describe-symbol`, `type-at`, `completions`, `find-references`, `list-modules`), closure/value inspection with BFS retaining paths, `why-live`, heap+revision+code+snapshot GC, crash-safe temp+rename manifest recovery |
| S-expr wire protocol & server | `src/live/protocol.rs`, `src/live/server.rs`, `src/main.rs` | Versioned canonical S-expr request/response codec and `gneiss serve [--stdio \| --listen 127.0.0.1:<port>] [--root <dir>]... [<entry.gneiss>]` |

**Frontend independence:** `LiveSession` compiles source modules via a pluggable `Frontend` trait (defaulting to the Rust seed for fast in-process Stage 5–6 testing, with the self-hosted Gneiss compiler pluggable in Stage 7) — **always** feeding the resulting `CoreProgram` through `core::verify::verify` before bytecode compilation or installation.

---

## 2. Core Data Model

### 2.1 Reclaimable `CodeStore` & Capture Metadata

Existing batch execution (`Program` + `Vm::new`) stays backward-compatible. For live execution, compiled chunks live in a non-moving slab `CodeStore` indexed by `CodeId(u32)` (mirroring `Heap`'s `GcId(u32)` design):

```rust
pub struct CodeId(pub u32);

pub struct CaptureMeta {
    pub name: String,     // Source/local binder name (or synthetic "$capN" if unnamed)
    pub ty: CoreType,     // Exact CoreType of the captured slot
}

pub struct CodeMeta {
    pub revision: RevisionId,
    pub def_id: Option<DefId>,      // None for anonymous eval / root expressions
    pub span: Span,                 // Creation span in the revision's SourceSnapshot
    pub captures: Vec<CaptureMeta>, // Parallel to Object::Closure.env
}

pub struct CodeChunk {
    pub code: Code,
    pub meta: CodeMeta,
}
```

- `CodeStore` reuses freed `None` slots before appending, allowing unreachable `CodeChunk`s to be reclaimed without invalidating live `CodeId`s held by `Object::Closure` or active `CallFrame`s.

### 2.2 Content-Addressed Revisions & Source Snapshots

```rust
pub struct RevisionId(pub u64);
pub struct SnapshotId(pub u64);
pub struct GenId(pub u64);
```

- **`SourceSnapshot`** (`SnapshotId`): immutable `BTreeMap<FileId, SourceFile>` (path + UTF-8 source text) retained only while at least one reachable `Revision` references it.
- **`Revision`** (`RevisionId`): immutable record for one checked top-level definition or anonymous eval expression:
  - `id: RevisionId` — deterministic 64-bit FNV-1a hash computed per SCC in canonical order over the canonical `CoreDef` S-expr, resolved `TypeId`s, and external dependency `RevisionId`s (SCC members reference each other as `scc:<DefId>`).
  - `def_id: Option<DefId>` (`Some(id)` for module definitions; `None` for anonymous evals).
  - `core_def: CoreDef` (retained for `type-at`, inspection, and dependency queries).
  - `scheme: TypeScheme` (closed, verified).
  - `deps: Vec<DepRef>` (exact minimal verified dependencies).
  - `code_ids: Vec<CodeId>` (entry chunk + inner closure chunks) and `entry_code: CodeId`.
  - `is_function: bool` (`matches!(core_def.body, CoreExpr::Lam { .. })`).
  - `snapshot: SnapshotId`, `span: Span`, `doc: Option<String>` (leading `;` comment block immediately preceding the definition or its paired `decl`).

### 2.3 Immutable `Generation` & Typed `LiveRoot`s

- **`Generation`** (`GenId`, starting at `GenId(1)` on initial load and monotonically incrementing by `+1` on every committed publication):
  - `id: GenId`
  - `table: Rc<GenTable>` — immutable `DefId -> GlobalId` registry and `GlobalId -> CodeId` dispatch table. Compatible updates **and remove-then-reintroduce cycles preserve every `DefId`'s session-lifetime `GlobalId`** (separate from active definition membership), so cached content-addressed revision bytecode never references stale global slots; newly seen definitions append fresh `GlobalId`s and never renumber existing ones.
  - `modules: BTreeMap<String, LoadedModule>` — current authoritative source text, optional disk path, `FileId`, exports, resolved value/type scope, and top-level form index for each loaded module.
  - `types: BTreeMap<TypeId, CoreTypeDecl>` — active nominal type declarations (plus per-type `doc`, `record_fields`, and originating module).
  - `revisions: BTreeMap<DefId, RevisionId>` — installed revision per definition.
  - `constants: BTreeMap<GlobalId, Value>` — evaluated values of installed pure non-function constants.
  - Reverse dependency index (`type_dependents: BTreeMap<TypeId, BTreeSet<DefId>>`, `def_dependents: BTreeMap<DefId, BTreeSet<DefId>>`) derived directly from verified `CoreDef.deps`.
  - External heap handles (`GcId`) exposed through inspection carry an allocation generation/epoch so reclaimed and reused slab slots never alias stale client handles (`UnknownGcId`).
  - Leading doc-comment scanning in `splice` and `store` is lexically aware (constrained to trivia after the preceding top-level form, never splicing through multiline string literals).
  - Manifest persistence treats atomic `rename` as the durable commit point (post-rename directory `fsync` errors do not roll back an already-renamed generation in memory).
- **`LiveRoot`**:
  - Named session root: `roots: BTreeMap<String, LiveRoot>` with `LiveRoot { value: Value, ty: CoreType, created_gen: GenId, origin_revision: Option<RevisionId> }`.
  - All `LiveRoot.value`s and `Generation.constants` values are GC roots for `Vm::collect`.

---

## 3. Multi-Granularity Updates, Evaluation Coherence & Purity

All four update granularities flow through the **exact same** resolve → infer → `core::verify` → purity → compatibility/obstacle pipeline, so safety guarantees never depend on how an edit was submitted.

### 3.1 Four Update & Evaluation Granularities

1. **Expression / Root Evaluation (`eval`):**
   - Inputs: `module: Option<String>` (defaults to entry module), `expr: String`, `bind_root: Option<String>`.
   - Parses, type-checks, and verifies `expr` in the target module's full scope (including module-private definitions and, when `module` matches the session scope, optionally referencing named roots via explicit `call-root` or root bindings).
   - Compiles under its own anonymous `Revision` (capturing its `deps` and `SourceSnapshot`), executes coherently against a snapshot `Rc<GenTable>` of `active_gen`, and returns `{ value_summary, ty, stdout, stderr, gen_id, revision_id }`.
   - If `bind_root` is `Some(name)`, binds `roots[name]` to the resulting `LiveRoot` (which becomes visible to obstacle detection, inspection, and GC).
2. **Named Top-Level Forms (`define-form` / `undefine` — Emacs `C-c C-c`):**
   - Inputs for `define-form`: `module: String`, `source: String` (one or more named top-level forms: `define`, `define-fn`, `decl`, `define-type`, or `define-record`, in any valid order), optional `origin: Option<SourceOrigin>` (file path + line/byte offset for editor diagnostics).
   - **Deterministic splice semantics** against the module's current source text:
     - Parses the entire incoming batch before splicing. Empty input is rejected at byte span `0..0`; expressions, `module`, `import`, and other unnamed forms are rejected at the exact offending form span. Duplicate `(name, kind)` keys are rejected at the duplicate form span, where declaration, value (`define`/`define-fn`), and type (`define-type`/`define-record`) are distinct kinds.
     - Replaces existing forms with matching `(name, kind)` in place, preserving sibling order, imports, exports, and unrelated definitions. New forms are appended in incoming source order. Incoming leading doc comments replace the old attached doc block; without incoming docs the old comments remain.
     - The complete batch is checked and published as one atomic update with one generation bump. Multiple declaration/body pairs, mutually recursive functions, or a type and its helpers may be sent together; changing `f`'s signature and repairing caller `g` in the same batch never exposes an intermediate generation.
     - **Paired `decl` rule:** Sending `(define (f x) ...)` alone preserves an existing `(decl f : ...)` for `f` in that module (so editing a function body checks against its existing `decl`); sending `(decl f : ...)` + `(define (f x) ...)` replaces both; sending `(decl f : ...)` alone updates `f`'s `decl` (rechecking `f`'s existing body against the new signature!).
     - Sending `(define-type T ...)` or `(define-record R ...)` replaces the existing type/record declaration of `T`/`R` (generating a new `TypeId` if its definition changed).
   - Inputs for `undefine`: `module: String`, `name: String` — removes the named top-level definition (and any paired `decl`) or type declaration from `module` and runs the full impact/obstacle check.
   - Because `RevisionId` is content-addressed per SCC, unchanged definitions in `module` reuse their existing `RevisionId` and `CodeId` without recompilation!
3. **Whole Module / Buffer (`load-module` — Emacs `C-c C-k`):**
   - Inputs: `path: Option<String>`, `source: String` (complete module file beginning with `(module ...)`).
   - Replaces that module's source in the session (or adds a new module if not yet loaded) and re-checks the module plus all transitive dependent modules in `active_gen`.
4. **Package / Multi-Module Project (`load-project` / `apply-edits`):**
   - Inputs: either a set of module source overlays (`edits: BTreeMap<String, String>` keyed by module path or file path) or a project entry + `--root` directories to load/reload from disk.
   - Evaluates all module edits together as **one atomic candidate** — enabling cross-module signature or ADT refactors (editing module `A` and its callers in module `B` together) to commit coherently in a single `GenId` bump.

### 3.2 Evaluation Coherence, Callable Dispatch & Live Purity
- **Single-generation coherence:** Every evaluation captures `Rc<GenTable>` (and `active_gen`) at entry and observes that immutable generation from start to finish. Publications occur only at evaluation boundaries.
- **Callable dispatch (Stage 0 rule):**
  - `Value::Global(GlobalId)` dispatches via active `GenTable` (Scenarios 1 & 3a).
  - `Object::Closure { code, multi, env }` (including partial applications) pins its `CodeId` and captured `env` (Scenario 2).
  - Cross-definition calls stay uniform unary curried (`Apply`); `ApplyN` stays intra-revision.
- **Live installation purity (Stage 5 initial rule):**
  - Candidate checking never executes arbitrary user initializers.
  - Top-level definitions in live updates must be syntactic functions (`CoreExpr::Lam`) or **pure constants** (verified statically on `CoreDef.body`: no `io-*` primitives, no `panic`, and acyclic per `resolve::groups`). Effectful top-level non-function definitions are rejected cleanly with a `CompileError` naming the offending `DefId` and `Span`.

---

## 4. Compatibility Checking & Incompatible-Change Repair Protocol

### 4.1 Compatibility Rules
- Two `TypeScheme`s are **compatible** iff they are exact alpha-equivalents (canonicalizing `TyVarId`s sequentially `0, 1, ...` by order of first appearance in `scheme.body`, matching `vars`, `body`, `TypeId`s, and calling convention).
- Any change to a `define-type` or `define-record` yields a distinct `TypeId` (SCC-aware FNV-1a) and is treated as **incompatible** if any unaffected definition or retained live root references the old `TypeId`.

### 4.2 Fast-Path Compatible Publication
When any update (`define-form`, `undefine`, `load-module`, `load-project`/`apply-edits`) passes parse → resolve → infer → `core::verify` → purity AND introduces zero incompatible callers, zero live closure obstacles, and zero live value obstacles:
- Compile only new/changed revisions into `CodeStore` (unchanged revisions keep their existing `RevisionId`/`CodeId`).
- Evaluate any new/changed pure constants against the candidate `GenTable`.
- Atomically publish `GenId(active + 1)` and return `PublishOutcome::Published { new_gen, updated_defs, unchanged_defs }`.

### 4.3 Incompatible Candidate, Conditions & Generation-Guarded Repair Actions
If an update has compile/verify errors, incompatible callers, or live heap obstacles, `active_gen` stays **completely unchanged** and the kernel opens a `Candidate` (`CandidateId`, `base_gen: GenId`), returning `PublishOutcome::NeedsRepair { candidate, base_gen, conditions }`:

```rust
pub struct CandidateId(pub u64);

pub enum Condition {
    CompileError {
        diagnostic: Diagnostic,
    },
    IncompatibleCaller {
        def_id: DefId,
        changed_target: DefId,
        expected_scheme: TypeScheme,
        actual_scheme: Option<TypeScheme>,
        span: Span,
    },
    LiveClosureObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        revision: RevisionId,
        def_id: Option<DefId>,
        changed_target: ObstacleTarget, // Def(DefId) | Type(TypeId)
        reason: String,
    },
    LiveValueObstacle {
        root: String,
        path: RetainingPath,
        gc_id: Option<GcId>,
        old_type_id: TypeId,
        type_name: String,
    },
}
```

**Deterministic BFS heap obstacle scan:**
Starting from sorted `roots` (excluding any root already staged for replacement/release in the candidate), traverse `Vector`, `Adt`, `Closure.env`, `Ctor.args`, `Prim.args`, and `IntMap`/`StrMap` values:
- `Object::Adt(ctor_id, _)` or `Object::Ctor { ctor, .. }` whose `ctor.ty` is removed/replaced → `LiveValueObstacle`.
- `Object::Closure { code, .. }` whose `Revision.deps` contains a `DepRef::Def` with missing/incompatible candidate scheme or a `DepRef::Type` in removed/replaced types → `LiveClosureObstacle`.
- `Value::Global(gid)` referring to a removed or incompatibly changed `DefId` → `LiveClosureObstacle` naming the root and path.

**Generation-guarded `RepairAction`s (each mutating action carries `expected_gen: GenId`):**
- `DefineForm { candidate, expected_gen, module, source }` — splice a single-def fix into the candidate and recheck!
- `EditSources { candidate, expected_gen, edits: BTreeMap<String, String> }` — update one or more full modules in the candidate and recheck.
- `ReplaceRoot { candidate, expected_gen, root, module: Option<String>, expr }` — stage a replacement expression (verified against the candidate; evaluated and installed atomically on commit).
- `ReleaseRoot { candidate, expected_gen, root }` — stage removal of `root` on commit.
- `RetryCommit { candidate, expected_gen }` — re-verify; if zero conditions remain, evaluate staged replacement roots against the new generation and commit `GenId(active + 1)` + root updates **atomically**.
- `Shelve { candidate, expected_gen }` / `Discard { candidate, expected_gen }`
- `Rebase { candidate }` — rebase a stale candidate's edits & staged root plan onto the current `active_gen`, returning freshly checked conditions guarded by the new `active_gen`.

**Stale-action invariant (Scenario 6):** Any mutating action with `expected_gen != active_gen` is rejected immediately with `RepairError::StaleGeneration { expected, active }` without modifying session or candidate state.

---

## 5. Information Layer, Inspection, Revision GC & Manifest

### 5.1 Editor & Agent Information Layer (`src/live/info.rs`)
Designed to power both Emacs (`eldoc`, `xref`, `completion-at-point`, doc buffers) and agentic introspection from the single verified `Generation` truth:

- **`describe-symbol(module, name)`:** Resolves `name` in `module`'s scope (including qualified names like `str.join` and prelude/primitives) and returns:
  - `kind`: `def` | `ctor` | `type` | `record` | `prim`
  - `canonical_name`: e.g. `gneiss.str.join`
  - `scheme` (formatted + structured `TypeScheme`) or `type_decl` (params, constructors, record fields, `TypeId`)
  - `location`: `Option<(file_path, Span, line, col)>`
  - `doc`: `Option<String>` (leading `;` comment block above the definition/decl/type)
  - `revision_id`: `Option<RevisionId>`
  - `deps`: direct `DefId` and `TypeId` dependencies
  - `dependents`: reverse dependents in the active generation
- **`type-at(module, byte_offset)`:** Walks the module's verified `CoreDef`s whose `Span` contains `byte_offset`, descends to the innermost `CoreExpr` / binder covering `byte_offset`, and computes its exact `CoreType` using syntax-directed Core typing (zero re-inference!), returning `{ span, ty, symbol: Option<DefId> }`.
- **`find-references(target)`:** Given a `DefId` or `TypeId`, returns every dependent `DefId` in `active_gen` (from the verified reverse dependency index) along with exact reference `Span`s and file paths.
- **`list-modules()` / `list-module(module)` / `completions(module, prefix)`:** Lists loaded modules, all exported/local symbols in a module (with kind + `TypeScheme`), and prefix-filtered completion candidates in `module`'s lexical/import scope (including qualified prefixes like `vec.`).

### 5.2 Value & Closure Inspection (`src/live/inspect.rs`)
- **`inspect-root(name)` / `inspect-gc-id(gc_id)`:**
  - For closures: `{ gc_id, code_id, revision, def_id, span, source_excerpt, captures: [{ name, ty, value }], retaining_paths }`.
  - For ADTs/collections/primitives: `{ kind, ty, type_id, ctor_name, fields/elements, retaining_paths }`.
  - `retaining_paths`: deterministic shortest BFS paths from every named root over the `Heap` slab (e.g. `Root("r") -> Vec[0] -> Closure#42`).

### 5.3 Revision, Code & Snapshot GC (`src/live/gc.rs`)
- **`why-live(revision)`:** Reports every retention reason (`ActiveGeneration`, `PinnedGeneration`, `ActiveFrame`, `LiveClosure { root, path, gc_id }`, `LiveRootOrigin { root }`, `Candidate`).
- **`gc-revisions()`:** Runs `Vm::collect` over all live roots, marks reachable `RevisionId`s / `CodeId`s / `SnapshotId`s, reclaims unmarked `CodeChunk`s, `Revision`s, and `SourceSnapshot`s, and returns `ReclaimReport { heap_freed, revisions_freed, code_chunks_freed, snapshots_freed, live_revisions, live_code_chunks, live_snapshots }`.

### 5.4 Crash-Safe Publication Manifest (`src/live/manifest.rs`)
- Optional directory-backed `ManifestStore` persists committed generations to `manifest.gneiss-gen` via write-to-`manifest.gneiss-gen.tmp.<pid>.<seq>` → `File::sync_all()` → atomic `fs::rename`.
- On reload, any leftover `.tmp.*` file is ignored and cleaned up, recovering the last complete committed generation accurately.

---

## 6. Slynk/nREPL-Style S-Expression Protocol (`src/live/protocol.rs`, `src/live/server.rs`)

### 6.1 Wire Framing & Format
Canonical S-expressions (one complete S-expr per message, newline-delimited, using our existing Stage 0 S-expr lexer so Emacs `(read)` and Gneiss `gneiss.reader` parse responses natively with zero external dependencies):

- **Request:** `(req <id:Int> <op:Atom> (<key> <val>)...)`
- **Success response:** `(res <id:Int> (ok <payload>))`
- **Error response:** `(res <id:Int> (err <code:Atom> <message:String> <details>...))`
  - Well-known error codes: `parse-error`, `stale-generation`, `unknown-module`, `unknown-symbol`, `unknown-root`, `unknown-candidate`, `runtime-trap`, `invalid-request`.

### 6.2 Core Operations
- **Session & eval:** `status`, `eval`, `call-root`, `list-roots`, `release-root`, `interrupt`, `shutdown`
- **Multi-granularity updates:** `define-form`, `undefine`, `load-module`, `load-project`, `apply-edits`
- **Repair protocol:** `candidate-status`, `repair-define-form`, `repair-edit`, `repair-replace-root`, `repair-release-root`, `repair-retry`, `repair-rebase`, `repair-shelve`, `repair-discard`
- **Editor / agent info layer:** `describe-symbol`, `type-at`, `find-references`, `list-modules`, `list-module`, `completions`
- **Introspection & GC:** `inspect-root`, `inspect-gc`, `why-live`, `gc-revisions`

Repair `compile-error` and `incompatible-caller` conditions retain their existing
`span` and scheme fields and additionally carry `location`: a record of `path`,
`file-id`, `span`, one-based `line`, and one-based `col`, or `nil` when unresolved.
Candidate diagnostics use candidate source keys in sorted order for file IDs
(`0, 1, ...`), matching resolution, rather than assuming active file IDs are
unchanged. If no candidate source matches, active module metadata is the fallback.
`incompatible-caller` also carries human-readable `expected-ty` and `actual-ty`
strings; `actual-ty` is `nil` for a removed target. These fields appear consistently
in initial repair responses, candidate status, updated/rebased outcomes, and
`conditions-remain` errors. All responses remain canonical readable S-expressions.

### 6.3 CLI Entrypoint (`gneiss serve`)
- Sessions retain ordered search roots (`set_search_roots` / `with_search_roots`, empty by default). `load-module` discovers missing imports transitively using `a.b.c` → `a/b/c.gneiss`, searching the submitted path's parent before configured roots. The incoming buffer and discovered sources publish atomically; disk sources never replace loaded live modules. Cycles and missing imports retain normal resolver diagnostics and spans.
- Every startup mode retains `--root` / `-I` for subsequent loads. An unreadable explicit entry is a CLI error; a readable but broken entry starts on `(module user)` at generation 1 and opens Candidate #1 with its source locations. Repairing that candidate publishes generation 2.
- `status` preserves `gen`, `modules`, `roots`, and `candidates`, appending `(open-candidates (<id>...))` in ascending order (or `(open-candidates ())`).
- Emacs `gneiss-jack-in` passes no explicit entry; project discovery uses a manifest default entry when present, otherwise starts `user[g1]>`, even from a broken buffer. A prefix argument or explicit programmatic file opts into entry loading; startup candidates immediately display the repair buffer. True startup failures display fresh server stderr. `C-c C-k` loads buffers and missing imports; `C-c C-c` only splices definitions and reports `unknown-module` for unloaded buffers.
- `gneiss serve --stdio [--root <dir>]... [<entry.gneiss>]` — reads S-expr requests from stdin, writes S-expr responses to stdout (flushed per response; program `io-println` output is captured into the `eval` response's `stdout` field rather than corrupting the protocol stream!).
- `gneiss serve --listen 127.0.0.1:<port> [--root <dir>]... [<entry.gneiss>]` — binds localhost TCP (port `0` prints the bound `(server-ready (port <N>))` line to stdout for zero-race Emacs/harness startup!) and handles sequential session requests on a connection.

---

## 7. Implementation Slices & Acceptance Cases

### 7.1 Implementation Slices

| Slice | Modules & Tests | Goal |
| --- | --- | --- |
| **5.1** | `src/vm/{bytecode,compile,vm}.rs` (`CodeStore`, `CodeMeta`), `src/live/{mod,store,splice}.rs` + `tests/stage5_live.rs` | Reclaimable `CodeStore` with capture metadata, SCC-aware `RevisionId`, `SourceSnapshot`, immutable `Generation`, typed `LiveRoot`s, pure-constant check, coherent `eval`, all 4 update granularities (`eval`, `define-form`/`undefine`, `load-module`, `load-project`), compatible `GenTable` publication (`L1`, `L2`, `L3a`, `L8`, `LN1`, `LN2`) |
| **5.2** | `src/live/repair.rs` + `tests/stage6_repair.rs` | Incompatible-change `Candidate`, `Condition`s, BFS heap obstacle scanner, generation-guarded `RepairAction`s (including `DefineForm` inside a candidate), stale-action rejection, shelve/discard/rebase, atomic multi-def + root commit (`L3b`, `L4`, `L5`, `L6`, `LN3`–`LN5`) |
| **5.3** | `src/live/{info,inspect,gc,manifest}.rs` + `tests/stage6_inspect_gc.rs` | Editor/agent info layer (`describe-symbol`, `type-at`, `find-references`, `completions`, `list-module`), closure/value inspection with source excerpts & BFS retaining paths, `why-live`, heap+revision+code+snapshot GC, atomic manifest recovery (`L7`, `L9`, `LN6`) |
| **5.4** | `src/live/{protocol,server}.rs`, `src/main.rs` (`gneiss serve`) + `tests/stage6_server.rs` | Versioned S-expr protocol codec, `--stdio` and `--listen 127.0.0.1:<port>` server, stdout capture isolation, end-to-end wire tests covering eval, `define-form`, info queries, incompatible repair, and inspection/GC (`L10`, `LN7`) |

### 7.2 Positive Acceptance Cases (`L1`–`L10`)
- **L1 (Stored named function — Scenario 1):** Live root `cb = inc` (`(cb 1) == 2`). Compatible single-def `define-form` edit to `inc` (now adds 10) publishes `gen + 1`; `(cb 1)` returns `11`.
- **L2 (Partial application pinned — Scenario 2):** Live root `add5 = (add 5)`. Compatible edit to `add` (`(+ x (* y 2))`) publishes `gen + 1`; `(add5 3)` stays pinned (`8`), `(add 5 3)` returns `11`, and wrapper `(fn [y] (add 5 y))` returns `11`.
- **L3a (Closure capturing local data + compatible callee edit — Scenario 3a):** Live root `c = (let [k 10] (fn [y] (helper (+ k y))))`. Compatible edit to `helper : Int -> Int` publishes `gen + 1`; `(c 1)` calls new `helper` with `k = 10`.
- **L3b (Closure capturing local data + incompatible callee edit — Scenario 3b):** Incompatible edit to `helper : Int -> String` opens a candidate with `LiveClosureObstacle` naming root `c` (path + revision) and incompatible callers; `active_gen` stays untouched and `(c 1)` still succeeds.
- **L4 (Changed function return type + multi-def atomic repair — Scenario 4):** `f : Int -> Int`, caller `g` uses `(+ (f 1) 1)`. Single-def edit changing `f` to return `String` opens candidate listing `IncompatibleCaller(g)`. Applying `RepairAction::DefineForm` updating `g` + `RetryCommit` publishes both atomically into `gen + 1`.
- **L5 (Changed ADT layout + live-value obstacle repair — Scenario 5):** `(define-type Box (Box Int))`, live root `b = (Box 42)`. Editing `Box` to `(Box Int String)` assigns a distinct `TypeId` and reports `LiveValueObstacle(b, old_type_id)`. Staging `ReplaceRoot("b", "(Box 42 \"ok\")")` (or `ReleaseRoot("b")`) + caller updates + `RetryCommit` commits atomically into `gen + 1`.
- **L6 (Stale repair action + rebase — Scenario 6):** Candidate `C1` opens at `gen 5`; another compatible edit publishes `gen 6`. Submitting any `C1` action guarded by `gen 5` fails with `StaleGeneration { expected: 5, active: 6 }` without mutating state; `Rebase(C1)` rechecks against `gen 6` and allows commit with `expected_gen: 6`.
- **L7 (Retained old revision inspection & GC reclamation — Scenario 7):** Live root `r` holds an anonymous closure from `gen 1`; compatible updates advance to `gen 4`. `inspect-root("r")` reports creation `Span`, `gen 1` `RevisionId`, original `SourceSnapshot` excerpt, captured binding name/type/value, and retaining path `Root("r")`. `why-live` cites `LiveClosure("r")` and `gc-revisions` cannot reclaim it. After `release-root("r")` + `gc-revisions`, the closure, `CodeChunk`, `Revision`, and `SourceSnapshot` are reclaimed.
- **L8 (Multi-granularity update parity):** Updating a single definition via `define-form` preserves sibling definitions, existing `decl`s, and unchanged `RevisionId`s; `load-module` replaces a full buffer; `load-project` / `apply-edits` commits a cross-module signature refactor atomically across two modules in a single generation bump.
- **L9 (Editor & agent information layer):** `describe-symbol` returns accurate `TypeScheme`, doc-comment, span, deps, and reverse dependents (updating immediately after live edits); `type-at` returns exact innermost `CoreType` + `Span` at subexpression offsets; `completions` lists in-scope & qualified symbols; `find-references` reports all cross-module callers.
- **L10 (S-expr server over stdio & localhost TCP):** `gneiss serve --stdio` and `--listen 127.0.0.1:0` handle valid S-expr requests cleanly (with `io-println` isolated into `eval`'s `stdout` payload), executing live `define-form`, `eval`, `describe-symbol`, `type-at`, incompatible repair, and `inspect-root` + `gc-revisions` end-to-end.

### 7.3 Negative & Edge Cases (`LN1`–`LN7`)
- **LN1 (Active-evaluation coherence):** An active evaluation observes a single immutable `GenTable` from entry to return.
- **LN2 (Effectful top-level live constant rejected):** Proposing `(define side (io-println "hi"))` or `(define boom (panic "no"))` fails purity with exact `DefId` and `Span` without executing the initializer or changing `active_gen`.
- **LN3 (Failed candidate leaves installed generation intact):** Syntax, resolve, infer, or `core::verify` failure leaves `active_gen`, all `LiveRoot`s, and behavior unchanged.
- **LN4 (Commit rejected while obstacles remain):** `RetryCommit` with unresolved `IncompatibleCaller`, `LiveClosureObstacle`, or `LiveValueObstacle` fails without advancing `active_gen` or applying staged root plans.
- **LN5 (Invalid replacement root rejected):** Staging `ReplaceRoot` with an ill-typed or trapping expression fails cleanly without corrupting the existing root or advancing `active_gen`.
- **LN6 (Interrupted manifest recovery):** A truncated/corrupt `.tmp.*` manifest alongside a valid committed `manifest.gneiss-gen` is ignored/cleaned up on reload, recovering the last complete committed generation.
- **LN7 (Malformed / invalid protocol requests):** Malformed S-exprs, unknown ops, missing fields, or stale `expected-gen` over `gneiss serve` return structured `(res <id> (err <code> <msg> ...))` without crashing or corrupting the live server session.

### Slice 5.1 kernel API checkpoint

The in-process entry point is `LiveSession::from_sources(BTreeMap<String,
String>)`; keys are module/file labels and each value is a complete module.
`load_project` replaces that source set, while `apply_edits` overlays module
names or existing file labels. `load_module`, `define_form`, and `undefine`
share the same verified transaction path. Pre-splice rejections return a diagnostic;
compile failures and live obstacles return `NeedsRepair` with candidate identity
and structured conditions (see the Slice 5.2 checkpoint). No rejected proposal changes the active
generation, code slab, snapshots, revisions, heap, or named roots.

`Frontend::compile` and `Frontend::eval` return untrusted Core. The kernel checks
it independently before compilation. Eval root references elaborate into typed
lexical parameters carrying the retained values (including distinct instantiations
of polymorphic roots); they never re-run root source expressions. An eval owns an
anonymous revision and source snapshot, and captures its output independently.
Revision identity excludes source positions and generated binder numbers, so
moving an unchanged sibling preserves its original code and source provenance.

Live purity distinguishes immediate evaluation from deferred closure bodies.
For function definitions, static analysis peels the leading lambda chain and
records immediate `io-*`, `panic`, and global dependencies in the applied body.
For constants it starts at the initializer. Nested lambdas and local recursive
bindings are deferred; immediately applied lambdas are traversed. Effects propagate
through immediate global references, rejecting effectful constants (including
primitive aliases) while permitting constructors/records containing callbacks
and parser combinators returning closures.

During constant staging, `PureInitHostIo` denies every host I/O capability with
`live purity: host I/O is forbidden in top-level initializers`, including indirect
higher-order and local recursive calls that static analysis cannot follow. It
also disables VM output capture. The session's original host is restored before
publication or replacement-root evaluation. Any initializer trap, including
`panic`, rolls back staged state and leaves the active generation unchanged.
Callbacks may perform effects only when invoked later, such as by eval. More
precise higher-order effect analysis is outside this slice.

### Slice 5.2 kernel API checkpoint

`LiveSession::candidate`, `candidates`, and `repair` expose retained candidates and
structured, generation-guarded repair outcomes. Obstacle `gc_id` fields use
`Option<GcId>`: globals and non-heap typed roots have no heap identity. Paths are
structured `PathStep`s, scanned breadth-first in sorted root and map-key order.
Candidate source operations are replayed on rebase; form splices preserve newer
sibling edits, while explicit full-module edits replace that module. Shelved
candidates can be reopened by rebase; committed/discarded candidates are terminal.
Replacement expressions see candidate definitions and retained roots, excluding
roots staged for release or replacement. Replacements are independent and do not
refer to one another. Checking never executes them; commit evaluates them on a
private session snapshot and installs all state only after every evaluation succeeds.

### Slice 5.3 kernel API checkpoint

`LiveSession` exposes structured information queries, `inspect_root` /
`inspect_gc_id`, `release_root`, `why_live`, and `gc_revisions`. Information queries
read verified Core and current module scopes without inference; source positions
and documentation describe the current buffer, while closure excerpts always
come from the creation revision's immutable snapshot. Inspection and repair use
the same deterministic breadth-first retaining paths, with one shortest path per
named root. Invalid or reclaimed heap handles return `UnknownGcId`.

Collection first traces the heap, then retains revision/code owners from active
and explicitly pinned generations, root origins, live closures, VM frames and
function entries, and open/shelved candidate references. Remaining revisions own
their original snapshots; the current publication also keeps its source snapshot.
Releasing the last root permits anonymous eval code and its snapshot to be freed.
`pin_generation` / `unpin_generation` explicitly control historical generation
retention; they do not change active dispatch.

`ManifestStore::new(directory)` persists committed sources and revision identities,
not transient roots or candidate state. The canonical schema is
`(gneiss-generation (version 1) (generation "<u64>") (modules ("key" "source")...)
(revisions ("def" "<u64>")...))`. Unsigned identities use decimal strings to
preserve the full u64 range with the existing signed-integer lexer. Saves sync a
unique temporary file, rename it atomically, and sync the directory. Loads delete
leftover temporary files, recompile and independently verify committed sources,
check the complete revision map, and restore the recorded generation identity.
Malformed schemas or revision mismatches are `CorruptManifest`; source restoration
failures carry `RestoreFailed(Diagnostic)`. L7, L9, and LN6 are owned by
`tests/stage6_inspect_gc.rs`; transport coverage belongs to Slice 5.4.

### Slice 5.4 wire protocol & CLI checkpoint

Stages 5–6 are complete with `LiveServer`, the canonical protocol dispatcher and
`gneiss serve`. Requests are one newline-delimited `(req id op (key value)...)`
form; every response is one parseable `(res id (ok payload))` or structured
`(res id (err code message details...))` line. Embedded string newlines are escaped.
`RevisionId` and `TypeId` always use quoted decimal strings, preserving all 64 bits
through the signed-integer readers. Nonnegative numeric input fields accept
integers or decimal strings; counters exceeding the signed range use strings.
Metadata, conditions and retaining paths use structured fields, including source
spans, rather than debug output. Records are lists of named fields; absent optional
values are `nil`. Invalid requests leave the connection usable. Unreadable request
IDs use `0` in error responses. Framing and submitted source nesting are limited
to 128 levels before invoking recursive readers; excessive nesting returns an
error. Invalid UTF-8 lines return `parse-error` without ending the session.

`call-root` accepts a root name and optional `(args ("expression" ...))` evaluated
in the selected module scope, with `(arg "expression")` / `(expr "expression")`
as single-argument alternatives. `apply-edits` overlays source pairs;
`load-project` replaces the project source set. `shutdown` flushes its successful
response before terminating the server.

`(req <id> interrupt)` takes no fields and returns
`(res <id> (ok (interrupted true|false)))`. On stdio and TCP, the reader signals
cooperative VM cancellation out of band while a request is in flight, including
when requests are pipelined before execution begins. The interrupted evaluation
returns `runtime-trap` with message `"execution interrupted"`; active generation
and existing live roots remain intact, including an interrupted `bind-root`.
Responses remain in FIFO wire order: the evaluation trap precedes the interrupt
acknowledgment. The acknowledgment consumes the interruption status and clears
cancellation; an idle or repeated interrupt returns `false`. Later definitions
and evaluations run normally without inheriting cancellation.

Stream EOF, disconnect, or read failure also signals cancellation immediately,
so an in-flight computation cannot survive as a CPU-burning zombie. Queued VM
work on that closed connection is also cancelled when dispatched. TCP closes
and joins its connection reader, resets cancellation, and accepts the next client
with the same live session. Stdio shutdown flushes its response and returns even
when the parent keeps stdin open. The synchronous `serve_stream` adapter retains
its existing API; out-of-band reads belong to the stdio/TCP transports.

Acceptance: pipeline an infinite eval, interrupt, definition and eval; assert the
trap, `interrupted true`, subsequent success, an idle `false`, and unchanged saved
root and generation across interruption. Disconnect TCP during an infinite eval,
then reconnect and inspect/evaluate retained state promptly; repeat with explicit
interrupt. Neither cancellation path publishes a partial root replacement.

The CLI requires exactly one of `--stdio` or `--listen <loopback-address:port>`.
Repeated `--root` / `-I` directories resolve an optional entry's complete module
graph. Without an explicit/project-default entry or committed manifest, `(module user)` provides an
immediately usable session. `--manifest <dir>` restores committed sources when
present; otherwise startup loads the entry or default module. Successful live
publications and repair commits persist through atomic manifest saves. Transient
roots and candidates remain session-local.

Stdio evaluation captures program output in response fields. TCP accepts only
loopback addresses, announces and flushes `(server-ready (port N))` after binding,
and retains one session across sequential client connections. EOF closes a
connection; `shutdown` ends the listener. `tests/stage6_server.rs` owns `L10` and
`LN7` through real subprocesses, canonical response parsing, malformed-request
recovery, repair, inspection, persistence and both transports. Stage 7's harness
and the Emacs client remain outside this checkpoint.

### Emacs live client checkpoint

`emacs/gneiss-repl.el` consumes the existing protocol without extending the Rust
trust boundary. One active project session owns request IDs, partial-line input,
callbacks, module scope, generation and candidate/base-generation guards. Stdio
sessions own their server and request shutdown; TCP disconnect only closes the
client stream. Synchronous editor queries have a configurable bounded timeout.
Source offsets are zero-based UTF-8 bytes in the published module; unsent buffer
edits must be published before querying their positions.

The REPL supports evaluation and comma commands; `gneiss-live-mode` adds form and
module publication, inspection, documentation, completion, ElDoc and xref. Form
publication includes a matching adjacent declaration/body pair in either direction
and leading doc comments, or the entire active multi-form region. An open repair
candidate routes form publication and module loading directly into staged edits,
without confirmation prompts; ordinary expressions still evaluate in the active
generation. Repair actions retain the original base-generation guard until an
explicit rebase. Failed commits refresh conditions without silently committing.

`*gneiss-repair*` is a human-readable checklist of callers/compile errors and live
roots, with formatted types, file locations and retaining paths. `n`/`p` move among
items; `RET` or a click visits a real source file and pulses its offending span.
`C-c C-p n` steps through source conditions from source buffers. Edit normally and
stage with `C-c C-c` (or stage the module with `C-c C-k`); zero remaining items shows
`READY TO COMMIT`. `c` / `C-c C-p c` atomically commits and buries the checklist.
The live-mode lighter displays the open candidate ID and remaining count or READY.

For a fresh source publication with only compile errors, the editor discards the
temporary candidate and opens clickable diagnostics in `*gneiss-errors*`. The next
successful publication buries those diagnostics. An explicitly loaded broken entry
still opens its startup candidate. Within a repair, `g` rechecks and `c` attempts a
commit after staging edited buffers for affected or loaded modules in the session
root. Unchanged buffers preserve directly staged edits. `R` explicitly reloads
all matching buffers. If conditions remain, an interactive commit displays their
count in the checklist. `q` buries the checklist and preserves the open candidate.

Root action `x` releases the root at point; `r` opens a Gneiss replacement-expression
buffer containing comments with inspected value/type and staging/cancel keys.
Replacement expressions are never entered in a minibuffer. Shelving with `s`
clears the active candidate and buries the checklist, restoring normal publication;
shelved IDs are tracked separately. `b` / `C-c C-p b` resumes the most recently
shelved candidate when none is open. Discard with `k` clears active repair state.
`C-c C-p C-p` displays repair and `C-c C-p d` explicitly stages a form.

Acceptance covers multi-pair atomic region publication; readable repair types and
exact real-file navigation; prompt-free staging, READY and commit; shelving followed
by independent publication and rebase; and root-at-point release. No repair action
creates an empty scratch editing buffer.

`emacs/gneiss-repl-test.el` owns native-client acceptance: canonical escaping,
chunked framing, timeout cleanup, Unicode offsets and declaration extraction;
real stdio live edits, metadata/IDE navigation, incompatible atomic repair,
inspection/GC and graceful shutdown; and port-zero TCP connect/eval/disconnect.
Existing major-mode tests remain the owner of editing syntax and indentation.

---

### Slice 6.4: Live State & Closure Intelligibility

Two extensions make live dispatch semantics and nominal-type state migration transparent without changing Core IR or the Rust verifier:

#### 1. Pinned vs. Following Closure Visibility (`inspect-root` / `inspect-gc`)
`ValueDetails::Closure` retains all existing fields and adds three deterministic dispatch fields:
- `code-status`: one of the atoms `current` (`def_id` is `Some(d)` and `active_gen.revisions[d] == revision`), `pinned-older` (`def_id` is `Some(d)` and `active_gen.revisions[d]` exists with a different `RevisionId`), `pinned-removed` (`def_id` is `Some(d)` and `d` is absent from `active_gen`), or `anonymous` (`def_id` is `None`).
- `active-revision`: quoted decimal string of `active_gen.revisions[d]` when `def_id` is `Some(d)` and present in `active_gen`, otherwise `nil`.
- `calls-globals`: sorted list of canonical `DefId` strings referenced via `Global` or `SelfGlobal` instructions anywhere in the closure's bytecode chunk or transitively reachable child `Closure`/`Rec` chunks in `CodeStore`. These are the live definitions whose compatible updates this closure dynamically follows via `GenTable`.

Wire encoding appends `(code-status <atom>)`, `(active-revision <str|nil>)`, and `(calls-globals (<def>...))` to `Closure` inspection responses. `ValueDetails::Global` already represents direct active-generation dispatch.

In Emacs `*gneiss-inspect*`, `global` values clearly note that they follow the active generation, and `closure` values display both their code status (e.g., pinned to an older revision vs. current vs. anonymous) and the live globals they follow (or explicitly note that the closure body calls no live globals / is self-contained).

#### 2. Guided Two-Step Old-State Migration (`repair-replace-root`)
When a live root holds a value of a changed or removed nominal `TypeId`, replacing it in a single candidate-generation expression cannot directly read the old root because old and new nominal layouts do not coexist in one typing scope. `RepairAction::ReplaceRoot` and wire `repair-replace-root` therefore support an optional two-step migration alongside the existing one-step form:
- Existing fields: `root`, `expr`, optional `module` (all existing callers continue to work unchanged).
- Optional migration fields:
  - `extract`: expression evaluated in the **active (old) generation** (where the old root and old record/ADT accessors are in scope) to project portable intermediate data.
  - `extract-module`: module scope for `extract` (defaults to `module`, then session entry module).
  - `bind`: identifier bound to the extracted intermediate value when checking and evaluating `expr` in the **candidate (new) generation** (defaults to `"old"` when `extract` is present; must be a valid simple identifier).

Static & commit invariants:
1. **Portability check (before commit and at commit):** `extract` is type-checked against `active_gen` to obtain `mid_ty`. `mid_ty` must be **portable data**: it must contain no function type (`CoreType::Fun`) and every `CoreType::Adt(id, _)` in `mid_ty` must exist with identical `TypeId` in the candidate's `CoreProgram.types`. Otherwise `ReplaceRoot` / `check_replacements` rejects with `InvalidReplacement` citing the non-portable type.
2. **Candidate construction check (before commit):** `replacement_scope` temporarily binds `bind : mid_ty` into the candidate scope (shadowing any existing root of that name for that check) and type-checks `expr` without executing it.
3. **Atomic commit (`RetryCommit`):** On a private staged clone, every staged `extract` runs in `active_gen` first (rejecting cleanly on trap or if the resulting heap value retains any live obstacle against the candidate). Extracted values are held in `transient_roots` across `stage_publication` into `G_new`. Then each `ReplaceRoot` evaluates `expr` in `G_new` with `bind` bound to its extracted value, removes the temporary binding, and installs all new roots atomically. Any trap or error rolls back everything, leaving `active_gen` and all roots untouched.

In Emacs `*gneiss-repair*`:
- `r` (`gneiss-repair-replace-root`) remains backward compatible and displays inspected fields/summary of the old root in buffer comments.
- `m` (`gneiss-repair-migrate-root`) opens a guided two-step `*gneiss-migrate-root: <root>*` buffer pre-populated with comments showing the old root's inspected summary, type, and ADT/record fields, separated into `; --- extract (active generation) ---` and `; --- construct (new generation; bound as: old) ---` sections, with `C-c C-p` to preview the `extract` expression in the active generation, `C-c C-c` to stage the two-step `repair-replace-root`, and `C-c C-k` to cancel.

Acceptance cases:
- **L11 (Pinned vs. following closure inspection):** Inspecting `pinned = (correct 102)`, `wrapper = (fn [x] (correct 102 x))`, and `fn_ref = correct` before and after a compatible edit to `correct` reports exact `code-status`, `active-revision`, and `calls-globals` via Rust API, wire protocol, and Emacs `*gneiss-inspect*`.
- **L12 (Two-step old-state migration):** Changing `(define-record Box [n : Int])` to `(define-record Box [n : Int] [label : String])` with live root `b = (Box 42)` migrates `b` via `(extract "(box-n b)")` + `(expr "(Box old \"migrated\")")` into `(Box 42 "migrated")` atomically; non-portable `extract` (returning `b` itself or a closure) is rejected with `InvalidReplacement` before commit; trapping `extract` or `expr` rolls back completely.
