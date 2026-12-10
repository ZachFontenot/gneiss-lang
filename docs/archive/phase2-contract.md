# Gneiss Phase 2 Contract (VM Capabilities, Core Cache & Self-Hosted Compiler Service)

This document specifies **Phase 2** of the post-bootstrap roadmap: closing the VM execution/capability boundary and moving CLI and live-session compilation onto the self-hosted Gneiss compiler (`compiler/gneiss/compiler/*`) so the Rust front end (`src/syntax/`, `src/resolve.rs`, `src/types/`) can be frozen as the Stage 0 bootstrap/recovery seed.

---

## 1. VM Host I/O Capabilities & Cooperative Execution Control (Milestone 2.1)

### 1.1 `HostIo` Capability Boundary (`src/vm/host_io.rs`)
Every host-facing VM primitive (`io-read-file`, `io-write-file`, `io-is-file?`, `io-print`, `io-println`, `io-eprintln`, `io-read-line`) executes through an explicit `HostIo` capability object (`Rc<dyn HostIo>`) stored on `Vm` rather than calling `std::fs` or `std::io` directly:

- **`HostError::Io(String)`** — returned to Gneiss as `Err msg` for `Result`-returning primitives (`io-read-file`, `io-write-file`).
- **`HostError::Trap(String)`** — immediately aborts evaluation with a structured VM `Trap` at the call span (e.g., capability denied or unavailable host channel).
- Each `Vm` appends output to its own `stdout` and `stderr` buffers when `HostIo::capture_in_vm_buffer()` is true. Cloned staging VMs keep separate buffers.

The standard, live, and sandbox hosts provide the following policies.

| Policy | Filesystem (`read`/`write`/`is-file?`) | Stdout / Stderr | `io-read-line` | Intended Callers |
| --- | --- | --- | --- | --- |
| `StdHostIo::default()` | Allowed (`std::fs`) | Streams to host stdout/stderr and captures in the VM | Reads host stdin | `gneiss fmt`, callers requesting capture |
| `StdHostIo::streaming()` | Allowed (`std::fs`) | Streams directly to host stdout/stderr | Reads host stdin | `gneiss run`, `gneiss run-core` |
| `LiveHostIo` | Allowed (`std::fs`) | Captures in `vm.stdout`/`vm.stderr` only | Traps cleanly (`io-read-line is unavailable in non-interactive live eval`) | `LiveSession` (`gneiss serve --stdio` / `--listen`) |
| `SandboxHostIo` | Denied (`HostError::Trap`) | Captures in `vm.stdout`/`vm.stderr` only | Denied (`HostError::Trap`) | Compiler service VM, warm formatter VM, future compile-time macro VMs |

### 1.2 Cooperative Execution Budgets & Cancellation (`src/vm/vm.rs`)
`Vm` exposes two cooperative execution-control mechanisms checked inside `Vm::execute`:

- **`fuel: Option<u64>`** — decremented on every bytecode instruction and native higher-order step (`vec-map`/`vec-fold`/`vec-from-fn`). Reaching `0` aborts with trap reason `"execution fuel exhausted"`.
- **`cancel: Option<Arc<AtomicBool>>`** — checked periodically (at least every `1024` steps with `Ordering::Relaxed`). When `true`, aborts with trap reason `"execution interrupted"`.
- Both aborts flow through `clear_after_error`, clearing `frames`, `stack`, and `locals` so the VM remains valid for subsequent `install_live` or recovery.

### 1.3 Untrusted Local Core Artifact Cache (`src/cache.rs`)
CLI commands that run self-hosted Gneiss tools or the self-hosted compiler (`gneiss fmt`, and in Milestone 2.3 `check`/`run`/`emit-core`/`serve`) may cache verified canonical Core S-exprs locally:

- **Cache directory precedence:** disabled when `--no-cache` is passed or `GNEISS_NO_CACHE` is non-empty (`!= "0"`); otherwise `GNEISS_CACHE_DIR` → `$XDG_CACHE_HOME/gneiss` → `~/Library/Caches/gneiss` (macOS) / `~/.cache/gneiss` (other Unix).
- **Cache key:** deterministic 128-bit content hash over `(CACHE_SCHEMA_VERSION, CORE_IR_VERSION, namespace, ordered (relative_path, source_bytes))`.
- **Trust invariant:** cached files are **strictly untrusted**. Loading a cache entry MUST parse via `core::sexp::parse_core` AND pass `core::verify::verify` before bytecode compilation. Any missing, corrupt, or invalid cache file silently falls back to fresh compilation.
- **Persistence:** atomic temp-file + rename in the cache directory; write errors never fail a user command.

### 1.4 Live `format-source` RPC & Emacs Integration
- Wire request: `(req <id> format-source (source "<utf8-source>"))`
- Wire responses:
  - Success: `(ok <id> (formatted (source "<formatted-utf8-source>")))`
  - Syntax/read error: `(err <id> (code invalid-request) (message "...") (location ...))`
  - Unavailable tools sysroot: `(err <id> (code invalid-request) (message "sysroot package tools is unavailable"))`
- `LiveSession` initializes the warm formatter `Vm` lazily on first `format-source` request using `tools/gneiss/fmt.gneiss` + `stdlib` (loaded through `src/cache.rs` + `core::verify::verify`) under `SandboxHostIo` and a generous fuel budget.
- Emacs `gneiss-format-buffer` uses `format-source` + `replace-buffer-contents` when connected to a live session (preserving point and never force-saving malformed buffers), falling back to `gneiss fmt --write` when disconnected.

---

## 2. Self-Hosted Structured Diagnostics & Compiler Service (Milestone 2.2)

### 2.1 Structured Diagnostics (`compiler/gneiss/compiler/diag.gneiss`)
- Preserve existing `tools/gneiss/span.gneiss` (`span.Diagnostic`, `span.format-diagnostic`) for Stage 2 tools backward compatibility.
- Add `compiler/gneiss/compiler/diag.gneiss` defining `SecondarySpan` and `RichDiagnostic` (`span`, `message`, `title`, `label`, `notes`, `hint`) with Elm-style rendering matching `src/diag.rs` and canonical S-expr encoding.
- Upgrade `compiler/gneiss/compiler/{ast,parser,resolve,exhaust,infer}.gneiss` to record `decl-span` on `ast.Definition`, exact `if`-condition and call-argument spans, concrete missing-pattern witnesses in `exhaust.gneiss`, and `infer-with-globals` (initializing fresh `TyVarId`s strictly above supplied globals/types).

### 2.2 Compiler Service Entry Point (`compiler/gneiss/compiler/service.gneiss`)
Exposes a pure canonical S-expr request/response handler callable in-memory via `Vm::call` under `SandboxHostIo`:
- **`compile-project`**: in-memory `sources` → `(ok ...)` containing canonical `CoreProgram`, entry module name, per-module `LoadedModule` metadata (`values`, `types`, `exports`, `forms`, lexically-aware `docs`), `TypeMetadata` (`is-record`, `doc`, `record-fields`, `module`), lambda `param-spans`, and `pattern-binders`; or `(err <RichDiagnostic>)`.
- **`compile-eval`**: expression + target module scope + types + globals + roots → canonical `CoreProgram` or `(err <RichDiagnostic>)`.
- **`recover-project`**: in-memory `sources` + fallback global schemes → `PartialAnalysis` (`schemes`, `types`, `failed-defs`, `errors`) using SCC-level partial inference without cloning whole modules per SCC.

---

## 3. Language-Neutral `Frontend` Cutover & Rust Seed Freeze (Milestone 2.3)

- Replace the Rust-coupled `Frontend` trait in `src/live/` with a language-neutral `Frontend` trait (`compile_project`, `compile_eval`, `recover_project`, optional `format_source`).
- **Trust check:** `validate_compiled_project` runs in Rust after `Frontend::compile_project`: it runs `core::verify::verify(&core)` and verifies that every `DefId`, `TypeId`, and `FileId` referenced in `LoadedModule`/`TypeMetadata` exists in the verified `CoreProgram` / `sources`.
- `SelfHostedFrontend` runs `service.gneiss` (and `fmt.gneiss`) in a warm in-memory `Vm` under `SandboxHostIo` + fuel guard, loaded via `src/cache.rs` + `core::verify::verify`, running GC between requests to bound memory.
- `gneiss check`, `gneiss run`, `gneiss emit-core`, and `gneiss serve` accept `--frontend self-hosted|seed` (`GNEISS_FRONTEND`) and `--no-cache`, defaulting to `self-hosted` whenever the discovered sysroot includes both `compiler/` and `tools/`, with stdlib enabled (falling back to `seed` only when `--no-stdlib` / minimal sysroot omits `compiler/` or when `--frontend seed` is requested).
- **Rust front-end freeze:** After Milestone 2.3, `src/syntax/`, `src/resolve.rs`, and `src/types/` are frozen as the Stage 0 bootstrap/recovery seed; all subsequent language features are implemented solely in `compiler/gneiss/compiler/*`.

---

## 4. Acceptance Cases

- **P2-1 (`HostIo` isolation):** `SandboxHostIo` traps on `io-read-file`, `io-write-file`, `io-is-file?`, and `io-read-line` with exact spans; `LiveHostIo` allows file I/O, captures stdout/stderr, and traps cleanly on `io-read-line`.
- **P2-2 (`serve --stdio` non-deadlock):** Sending `(req 1 eval (expr "(io-read-line ())"))` followed by `(req 2 status)` over `serve --stdio` returns `(err 1 (code runtime-trap) ...)` immediately and keeps the session responsive.
- **P2-3 (Fuel & cancellation):** An infinite tail-recursive loop traps with `"execution fuel exhausted"` when given finite fuel and `"execution interrupted"` when its `Arc<AtomicBool>` cancel token is flipped; VM stacks are cleaned up so `install_live` succeeds afterward.
- **P2-4 (Core cache trust):** Second `gneiss fmt` / `SelfHostedFrontend` load hits the cache; corrupting the cached `.core` file fails `verify::verify` silently and recovers cleanly by recompiling from source.
- **P2-5 (Live Emacs formatting):** Connected `gneiss-format-buffer` formats via `format-source` without saving; malformed syntax leaves the buffer unmodified and reports the diagnostic; disconnected `gneiss-format-buffer` uses `gneiss fmt --write`.
- **P2-6 (Diagnostic & service parity):** `service.gneiss` matches `SeedFrontend` on positive projects, rich diagnostics (title, notes, witnesses, exact spans), `eval` with roots, and partial SCC recovery.
- **P2-7 (Metadata trust boundary):** A hostile `Frontend` returning verified `CoreProgram` whose `LoadedModule` references a nonexistent `DefId` or `TypeId` is rejected cleanly by `validate_compiled_project` (never panicking in `info.rs`).
- **P2-8 (End-to-end self-hosted CLI & live):** `gneiss check`/`run`/`emit-core`/`serve` default to `SelfHostedFrontend`, pass all live/repair/Emacs workflows, and record release-mode Rust vs. Gneiss timing measurements in `docs/testing.md`.

### 2.3 Compiler service wire schema

The service accepts exactly one reader S-expression and returns one S-expression.
Maps are ordered lists of `(key value)` pairs; keys are strings. All source spans
use byte offsets. Core types, schemes and declarations use the existing canonical
Core schema and `sexp.gneiss` codecs. No host I/O is performed.

- `(compile-project (sources (("path" "source") ...)) (entry "module-name")?)`
  resolves every module and assigns file IDs in sorted path order. The optional
  `entry` defaults to `""` (matching Rust `resolve_sources`, so a live module's
  `main` is unrestricted). CLI source commands supply the entry module to enforce
  `main : [String] -> Int` in the Gneiss inferencer.
- Success is `(ok (entry ENTRY) (core CORE) (sources ((file path byte-length) ...))
  (modules (...)) (type-metadata (...)) (param-spans (...)) (pattern-binders (...)))`.
- Each module is `(module (name NAME) (path PATH) (file-id ID) (values MAP)
  (types MAP) (exports (NAME ...)) (forms (FORM ...)) (docs MAP))`.
  Value references are `(global ID)`, `(prim NAME)` or `(ctor TYPE-ID TAG)`;
  type scope entries are `(TYPE-ID ARITY)`. Forms are
  `(form KIND OPTIONAL-NAME (FILE START END))` in source order.
- Each type metadata record is `(type-meta (id ID) (is-record BOOL)
  (doc OPTIONAL-STRING) (record-fields (NAME ...)) (module NAME))`.
  Optional values are `(none)` / `(some VALUE)`. Documentation uses only adjacent
  top-level CST comments; blank lines and trailing comments end a block. A value's
  own docs override signature docs. String contents never contribute comments.
- Parameter entries are `((FILE START END) ((FILE START END) ...))`, keyed by
  the entire lambda/definition form span. Pattern entries are
  `(binder NAME SPAN SOURCE-SPAN OPTIONAL-ARGUMENT (STEP ...))` and
  `(constructor NAME TOKEN-SPAN SOURCE-SPAN OPTIONAL-ARGUMENT (STEP ...) TYPE-ID TAG)`.
  A step `(ctor TYPE-ID TAG FIELD-INDEX)` selects a constructor field; the path
  starts at the scrutinee/RHS type, or the indexed argument of a match-function.
  This retains the source evidence needed by `type-at` and nominal references.
- `(compile-eval (module NAME) (expr TEXT) (file-id ID) (values MAP) (types MAP)
  (type-decls (CORE-TYPE-DECL ...)) (globals SCHEME-MAP) (roots SCHEME-MAP))`
  returns `(ok (core CORE))`. Roots shadow scope values, become `$root.NAME`
  globals, and the generated definition is `NAME.$eval`. The returned Core is a
  fragment; verification must link the supplied global/root definitions, just as
  Rust's live eval does before execution. Global variables and type-declaration
  variables reserve fresh inference IDs, including unused scheme quantifiers.
- `(recover-project (sources MAP) (fallback-schemes SCHEME-MAP))` returns
  `(recovery (schemes SCHEME-MAP) (types (CORE-TYPE-DECL ...))
  (failed-defs DIAGNOSTIC-MAP) (errors (DIAGNOSTIC ...)))`. Each successful SCC
  contributes schemes to subsequent inference; fallback schemes are retained only
  as recovery evidence, never used to mask failures. Resolution failure triggers
  independent import-closure recovery with file-ID-preserving placeholders.
- Errors are `(err (diagnostic (span FILE START END) (message TEXT)
  (title TEXT)? (label TEXT)? (notes ((note (span FILE START END) (label TEXT)) ...))?
  (hint TEXT)?))`. The optional fields preserve the rich diagnostic model.

P2-6 covers sandboxed invocation, Core verification, private scope and retained
roots, sibling SCC recovery, exact condition/argument/decl spans and witnesses,
and docs/record/parameter/pattern metadata parity. Stage 2 span utilities remain
unchanged. The service is an additional compiler module; bootstrap must explicitly
include its graph when demonstrating the three-generation fixed point.
