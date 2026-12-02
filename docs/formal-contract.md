# Gneiss Formal Core Verification Contract (`formal/`)

This document specifies the Lean 4 formalization of Gneiss's **trusted Core IR boundary** (`src/core/ir.rs`, `src/core/verify.rs`, and live `GenTable` preservation).

## 1. Purpose & Scope

All surface language features (HM inference, pattern-matrix compilation, type classes, macros, and future HKTs/effects) lower to the small, explicitly typed System F-style Core IR checked independently by `src/core/verify.rs`. Formalizing Core IR in Lean 4 establishes a machine-checked soundness baseline and a design laboratory for future Core extensions (HKTs + kinds, polymorphic dictionary fields, algebraic effects / delimited continuations, mutable state, and multi-generation coexistence).

**Non-goals for the baseline:**
- Do NOT formalize HM unification, constraint solving, or the surface parser/resolver.
- Do NOT depend on Mathlib (pure Lean 4 stdlib only, keeping `lake build` fast and self-contained).
- **Zero `sorry` and zero custom `axiom`s** in any theorem file (verified via `#print axioms`).

---

## 2. Package Layout (`formal/`)

| File | Responsibility |
| --- | --- |
| `formal/lean-toolchain` | Pinned Lean 4 toolchain (`leanprover/lean4:v4.36.0`) |
| `formal/lakefile.toml` | `GneissCore` library + `gneiss-verify` executable |
| `formal/GneissCore/Syntax.lean` | Core IR AST (`CoreType`, `TypeScheme`, `CoreExpr`, `CoreDef`, `CoreProgram`, `CoreTypeDecl`, `DepRef`), type substitution, free type variable helpers, and substitution lemmas |
| `formal/GneissCore/Verify.lean` | Inductive typing judgment (`HasType`, `WellTypedProgram`), executable syntax-directed checker (`verifyProgram`) mirroring `src/core/verify.rs` (including depth guard, prelude layout protection, exact minimal `CoreDef.deps`, and top-level non-function cycle rejection), and **`verifyExpr_sound`** proving executable acceptance implies the inductive typing judgment |
| `formal/GneissCore/Semantics.lean` | Small-step operational semantics over immutable `GenTable`s, values (primitives, ADTs, vectors, maps, update-following `GlobalVal`s, and revision-pinned `ClosureVal`s), and explicit defined runtime traps (`Outcome.trap`) |
| `formal/GneissCore/Soundness.lean` | Machine-checked theorems with zero `sorry`: **`preservation`**, **`progress`**, and **`live_update_preservation`** |
| `formal/GneissCore/Sexp.lean` & `formal/Main.lean` | Canonical Core S-expr parser (`(core-program (version 1) ...)`) and CLI `lake exe gneiss-verify <core-file>` for differential testing against Rust `src/core/verify.rs` |

---

## 3. Core Theorems Required (Zero `sorry`)

1. **Executable Verifier Soundness (`verifyExpr_sound`):**
   If `inferExpr` / `verifyExpr` succeeds on `(env, tyVars, e)` yielding `τ`, then the inductive judgment `HasType ... e τ` holds.
2. **Type Preservation (`preservation`):**
   Under a well-typed `GenTable` `G` and type environment `T`, if `HasType T G ∅ e τ` and `Step T G e e'`, then `HasType T G ∅ e' τ`.
3. **Progress (`progress`):**
   Under a well-typed `GenTable` `G` and type environment `T`, if `HasType T G ∅ e τ`, then either `IsValue e`, `∃ e', Step T G e e'`, or `Traps e` (defined runtime traps only: arithmetic overflow/div-by-zero, invalid shift, OOB index, `panic` — never stuck on tag mismatch, arity mismatch, non-function call, or unbound variable).
4. **Live Generation-Swap Preservation (`live_update_preservation`):**
   If `G₁` and `G₂` are well-typed generations, retained value `v` (including nested ADTs, vectors, update-following `GlobalVal`s, and revision-pinned `ClosureVal`s) satisfies `HasTypeVal T₁ G₁ v τ`, and `G₂` is a compatible update preserving every `TypeId` layout and active `DefId` `TypeScheme` referenced by `v` and `τ`, then `HasTypeVal T₂ G₂ v τ` holds under `G₂`.

---

## 4. Differential Parity Gate (`tests/formal_parity.rs`)

- Build the executable via `lake build` in `formal/`.
- `tests/formal_parity.rs` feeds real canonical Core S-exprs into **both** Rust `core::verify::verify` and `formal/.lake/build/bin/gneiss-verify` and asserts 100% accept/reject agreement on:
  - Positive conformance fixtures (`p1`–`p6`) and representative stdlib/compiler Core programs.
  - Hostile Core programs covering: type mismatch, bad `ty_args` arity, escaping `Let` type variable, non-lambda `LetRec`, missing `Case` arm, wrong `Case` binder type, missing/unused `CoreDef.deps`, top-level non-function cycle, tampered prelude ADT layout, and excessive nesting depth.
- When `formal/.lake/build/bin/gneiss-verify` is absent (e.g., an environment without Lean installed), `tests/formal_parity.rs` may check `GNEISS_REQUIRE_FORMAL=1` (failing if required, skipping gracefully otherwise) while normal verification runs build `formal/` and run with `GNEISS_REQUIRE_FORMAL=1`.

---

## 5. Future Core Evolution Workflow

Before extending `src/core/ir.rs` or `src/core/verify.rs` for any new type-system feature (HKTs + kinds, polymorphic dictionary fields, algebraic effects / delimited continuations, mutable refs, multi-generation coexistence):
1. Prototype the Core IR extension in `formal/GneissCore/`.
2. Re-prove `verifyExpr_sound`, `preservation`, `progress`, and `live_update_preservation` with zero `sorry`.
3. Mirror the verified rules into `src/core/ir.rs` and `src/core/verify.rs` and expand `tests/formal_parity.rs`.
