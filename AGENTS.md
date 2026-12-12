# AGENTS.md — Gneiss Agent Guide & Context Router

**Gneiss** is a Scheme-shaped, eagerly evaluated, curried, data-last language with Hindley–Milner static type inference, algebraic data types, nominal records, static ML modules, structured concurrency, and a transactional live development environment.

---

## 1. Role Gate (Read First)

Determine your role before editing any file:

- **Dispatched Worker** (your prompt assigns a scoped slice inside a worktree/branch, or names you a worker):
  - Edit **only** the files owned by your assigned slice.
  - Never dispatch sub-workers or touch unrelated files.
  - Run **synchronous targeted verification only** (never background `cargo test` with `sleep` polling) and complete the self-audit in [docs/code-design.md](docs/code-design.md#4-pre-done-self-audit-checklist) before finishing.
- **Coordinator** (top-level interactive session on `main`):
  - Own decisions, specs (`docs/`), clean git checkpoints, worker dispatch, diff review, and milestone merge gates.
  - **Do not implement feature slices or multi-file code changes directly on `main`** unless the user explicitly asks you to edit directly.
  - Read [docs/workflow.md](docs/workflow.md) before dispatching worktree workers, and use the `swarm` skill for multi-angle research, architecture reviews, or post-review verification swarms.

---

## 2. Always-On Hard Invariants

- **`#![forbid(unsafe_code)]`** across the entire crate.
- **Frozen Stage 0 seed (`src/syntax/`, `src/resolve.rs`, `src/types/`):** Bootstrap/recovery only. Never add new language features in Rust; implement them in `compiler/gneiss/compiler/*`.
- **Rust trust boundary (`src/core/`, `src/vm/`):** `core::verify` stays syntax-directed (zero unification, generalization, or pattern-matrix compilation); every `CoreProgram` and SCC delta must pass `core::verify`; `CoreDef.deps` must stay exact and minimal.
- **Deterministic builds:** Use ordered collections (`BTreeMap`, `BTreeSet`) instead of `HashMap`/`HashSet` wherever iteration order affects emitted Core IR, `TypeId`/`RevisionId` hashes, or diagnostics.
- **Spec-first:** Never drift surface, Core, VM, live, or formal semantics without updating the owning contract in [docs/README.md](docs/README.md).
- **Examples:** Include an explicit `decl` for every top-level `define` or `define-fn` in user-facing Gneiss code examples.

---

## 3. Verification Gates

| Role | Required checks before finishing |
| --- | --- |
| **Worker (slice worktree)** | Synchronous `cargo test --test <slice> ...` (slice + direct regressions), `cargo clippy --all-targets -- -D warnings`, `fmt --check` on touched `.gneiss` files, and `cargo test --release --test bootstrap` (~15s) if compiler/bootstrap changed |
| **Coordinator (milestone gate on `main`)** | `GNEISS_REQUIRE_FORMAL=1 cargo test`, `cargo clippy --all-targets -- -D warnings`, Emacs ERT (if `emacs/` changed), and clean checkpoint commit |

Universal test rules: never write bare `.is_err()` checks (always assert reason substring + exact `Span`/source slice), look up types/defs by `TypeId`/`DefId`, clean temp paths via RAII `Drop`, and flag any single test taking `>2s` debug or `>0.25s` release.

---

## 4. Context Router — Read When Relevant

Load only the guide(s) relevant to your current task:

| When your task touches… | Read |
| --- | --- |
| Dispatching workers, battle-test waves, or merging slices | [docs/workflow.md](docs/workflow.md) (and the `swarm` skill for parallel research/review swarms) |
| Subsystem ownership, repo layout, settled design calls, or non-goals | [docs/architecture-decisions.md](docs/architecture-decisions.md) |
| Writing Rust, Gneiss (`compiler/`, `stdlib/`, `tools/`), or tests | [docs/code-design.md](docs/code-design.md) |
| Test coverage ownership, corpus completeness, or perf policy | [docs/testing.md](docs/testing.md) |
| Language, Core, VM, modules, macros, live, concurrency, or proofs | [docs/README.md](docs/README.md) (living spec index) |
