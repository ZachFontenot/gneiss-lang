# Gneiss Stage 3–4 Contract (Self-Hosted Front End & Bootstrap Fixed Point)

This document specifies **Stages 3–4** of the Gneiss bootstrap roadmap (see [language-and-bootstrap.md](../language-and-bootstrap.md), [core-contract.md](../core-contract.md), and [stage2-contract.md](stage2-contract.md)):

1. Architecture & module layout (`compiler/gneiss/compiler/*.gneiss`)
2. Bit-exact `TypeId` hashing, purely functional Union-Find & Core dependency invariants
3. Compiler pass contracts (parser, Core IR + S-expr emitter, resolver, pattern matrix, HM inference, CLI)
4. Implementation slices (`3.1`–`3.4`, `4.0`)
5. Differential & self-hosting fixed-point acceptance cases (`S3-P1`–`S3-P6`, `S3-N1`–`S3-N6`)

**Explicit Stage 3–4 non-goals:** No new runtime primitives beyond [core-contract.md §3.3](../core-contract.md), no modifications to the Rust Core verifier trust boundary (`src/core/verify.rs`), no live `GenTable` mutation or repair protocol (Stages 5–6), no macros, type classes, mutable references, or optimizers beyond the Stage 0 semantics.

---

## 1. Architecture & Module Layout

All self-hosted compiler modules live under `compiler/gneiss/compiler/` with the `gneiss.compiler.*` module prefix, reusing Stage 2's stdlib (`gneiss.{option,result,list,char,vec,str}`) and tools (`gneiss.span`, `gneiss.reader`).

| Module | File | Responsibility |
| --- | --- | --- |
| `gneiss.compiler.core` | `compiler/gneiss/compiler/core.gneiss` | Shared 5-variant `Literal` (including `LitUnit`), Core IR ADTs (`TypeId` as 16-char hex `String`, `CoreType`, `CoreExpr`, `CoreDef`, `CoreProgram`) + `substitute` / `free` / `map-expr` helpers |
| `gneiss.compiler.ast` | `compiler/gneiss/compiler/ast.gneiss` | Surface AST types mirroring `src/syntax/ast.rs` (sharing `core.Literal` and `span.Span`) |
| `gneiss.compiler.parser` | `compiler/gneiss/compiler/parser.gneiss` | S-expr → AST surface parser over `gneiss.reader`, including pattern linearity (`N8`) and syntactic `let`-pattern checks |
| `gneiss.compiler.prims` | `compiler/gneiss/compiler/prims.gneiss` | Canonical prelude `CoreTypeDecl`s (`Option`, `Result`, `Pair`) and primitive `TypeScheme` table matching `src/vm/prims.rs` |
| `gneiss.compiler.sexp` | `compiler/gneiss/compiler/sexp.gneiss` | Canonical Core S-expr emitter (`format-core`) matching `src/core/sexp.rs` byte-for-byte |
| `gneiss.compiler.hash` | `compiler/gneiss/compiler/hash.gneiss` | Bit-exact 4-limb unsigned 64-bit FNV-1a (`hash->hex16`, `hash->u64-dec`, `hex16->dec`) matching `src/resolve.rs` |
| `gneiss.compiler.resolve` | `compiler/gneiss/compiler/resolve.gneiss` | Acyclic multi-file loader (`io-is-file?` + `io-read-file`), exports/record bundles, SCC-aware `TypeId` hashing, `define-record` desugaring, function-only value-cycle checks |
| `gneiss.compiler.exhaust` | `compiler/gneiss/compiler/exhaust.gneiss` | Ordered pattern-matrix specialization, exhaustiveness (`N3`), reachability (`N5`), and flat Core `Case` decision trees |
| `gneiss.compiler.uf` | `compiler/gneiss/compiler/uf.gneiss` | Purely functional Union-Find / substitution store over persistent $O(\log N)$ `IntMap` with path compression |
| `gneiss.compiler.infer` | `compiler/gneiss/compiler/infer.gneiss` | Rank-1 HM inference, rigid scoped skolem type variables, SCC generalization, minimal `CoreDef.deps`, Core lowering |
| `gneiss.compiler.diag` | `compiler/gneiss/compiler/diag.gneiss` | Structured diagnostics, Elm-style rendering and canonical diagnostic wire encoding (Phase 2) |
| `gneiss.compiler.service` | `compiler/gneiss/compiler/service.gneiss` | Pure project/eval/recovery service and compile-time source metadata (Phase 2) |
| `gneiss.compiler.cli` | `compiler/gneiss/compiler/cli.gneiss` | Self-hosted CLI entrypoint (`check` and `emit-core` with `--root` / `-I` and rich diagnostic rendering) |

Module dependencies must remain strictly acyclic. Phase 2 adds `diag` above the
span utilities, `service` above parser/resolver/inference/sexp, and a CLI import of
`service` so fixed-point bootstrap includes the complete service graph:

```
gneiss.compiler.core (imports span, vec)
  -> gneiss.compiler.ast (imports core, span)
       -> gneiss.compiler.parser (imports reader, ast, core, span, vec, str, char)
  -> gneiss.compiler.prims (imports core, str, vec)
  -> gneiss.compiler.sexp (imports core, span, str, vec, list)
  -> gneiss.compiler.exhaust (imports core, span, vec, list, option, result)
  -> gneiss.compiler.uf (imports core, option, list)
gneiss.compiler.hash (imports str)
  -> gneiss.compiler.resolve (imports reader, parser, ast, core, prims, hash, span, str, vec, list, option, result)
  -> gneiss.compiler.infer (imports ast, core, prims, resolve, exhaust, uf, span, str, vec, list, option, result)
  -> gneiss.compiler.cli (imports resolve, infer, sexp, span, str, vec)
```

All `compiler/gneiss/compiler/*.gneiss` files must also stay canonically formatted under `tools/gneiss/fmt-cli.gneiss --check`.

---

## 2. Core Invariants & Representation Details

### 2.1 `TypeId` Representation & Bit-Exact 64-bit FNV-1a (`gneiss.compiler.hash`)

- In `gneiss.compiler.core`, `TypeId` is represented as its canonical 16-character lowercase hexadecimal `String` (matching [stage2-contract.md §3.1](stage2-contract.md)):
  - `Option` = `"0000000000000001"`
  - `Result` = `"0000000000000002"`
  - `Pair` = `"0000000000000003"`
- User-defined ADT `TypeId`s use the exact same SCC-aware canonical hash as `src/resolve.rs`:
  - 64-bit FNV-1a offset basis `0xcbf29ce484222325`, prime `0x100000001b3` (`435 + 2^40`), final bit `| (1 << 63)` so user `TypeId`s never collide with canonical prelude IDs (`1`, `2`, `3`).
  - Computed in pure Gneiss using four 16-bit limbs `(U64 h3 h2 h1 h0)` (`0 <= limb < 65536`) so intermediate products never overflow Gneiss's trapping signed 64-bit `Int`. Because Gneiss has no bitwise XOR primitive, 8-bit byte XOR on the low byte of `h0` is computed in pure arithmetic (or a small lookup table).
  - Exports `hash->hex16 : String -> String`, `hash->u64-dec : String -> String`, and `hex16->dec : String -> String` (converting any stored 16-char hex `TypeId`—including prelude IDs—to unsigned decimal for `src/resolve.rs`'s `id:<u64>` canonical reference encoding). Keep the 4-limb `U64` representation internal to `gneiss.compiler.hash`.
  - Canonical SCC type descriptor string matches `src/resolve.rs` exactly:
    - SCC members are sorted alphabetically by `t.name`.
    - Each member appends `"{mod}.{name}<{arity}>{fields}"`, where `{fields}` is `"None"` for `define-type` or `"Some([\"f1\", \"f2\"])"` (double-quoted field names joined by `", "`) for `define-record`, followed for each constructor by `"|{ctor}"` and `"[<canonical_type>]"` for each constructor field.
    - `<canonical_type>` encodes: `v{i}` for the `i`-th type parameter of `t`, `rec:{name}` for a type in the same SCC, `id:{u64_dec}` for an already-resolved prelude/imported/earlier-SCC type, `{name}` otherwise (primitives/collections), `({a} {b})` for `TypeApp`, and `({a}->{b})` for `TypeFun`.
    - Each member's `TypeId` hashes `"{canonical}#{t.name}"`.

### 2.2 Purely Functional Union-Find & Inference State (`gneiss.compiler.uf`)

- Backed by Stage 2's persistent $O(\log N)$ AVL `IntMap` (`src/vm/pmap.rs`), keeping inference 100% pure with zero mutable-ref or value-restriction changes.
- Tracks unification variables (`MetaId = Int`) as links to either another `MetaId` or a solved `CoreType`, supporting:
  - `empty : Uf`, `fresh : Uf -> Pair Int Uf`
  - `find : Int -> Uf -> Pair (Option CoreType) (Pair Int Uf)` (or `resolve` with path compression updating intermediate links to the root)
  - `bind : Int -> CoreType -> Uf -> Uf`
  - `apply-type : Uf -> CoreType -> Pair CoreType Uf` (deeply substitutes solved meta variables with path compression)
  - `occurs? : Int -> CoreType -> Uf -> Pair Bool Uf` (occurs check preventing infinite types)
- **Per-SCC finalization before resetting `Uf`:** Top-level SCC inference resets `Uf` to `empty` between independent top-level SCCs to keep the substitution store compact and bounded. **Before** resetting `Uf`, `infer` MUST finalize every `CoreDef` in the completed SCC:
  1. rewrite recursive `CoreExpr::Global` `ty_args` within the SCC to instantiate the SCC's generalized `vars`,
  2. zonk `CoreDef.scheme.body` and every type inside `CoreDef.body`, and
  3. default any remaining unconstrained free meta variables in `CoreDef.body` (not bound by `scheme.vars` or an enclosing `Let`/`LetRec` `ty_params`) to `PrimType::Unit` (matching `src/types/infer.rs`).
- Within a single top-level SCC, `next_ty` and `next_local` remain strictly monotonic so `TyVarId`s and `LocalId`s never collide or shadow inside a `CoreDef` (as required by `src/core/verify.rs`).
- **Split `Env` for self-hosting performance:** `infer` should separate `globals : StrMap Binding` (top-level `Global`s, `Ctor`s, and `Prim`s, whose schemes are always closed) from `locals : StrMap Binding` (`Local` bindings) so `env-free` scans only `locals` during `let` generalization rather than walking hundreds of closed top-level/primitive bindings on every `let`.

### 2.3 Determinism, Complexity Budgets & Minimal `CoreDef.deps`

- All `compiler/gneiss/compiler/*.gneiss` passes must follow the **Gneiss Implementation Standards** in `AGENTS.md` (no `vec-slice`/`vec-concat` in recursive loops, no repeated per-node subtree traversals, no per-call constant lookup allocations, `StrMap`/`IntMap` instead of linear scans, carried indents/accumulators). Expected pass budgets:
  - `parser`: $O(N \log N)$ single-pass AST construction (index-sliced `parse-type` without `vec-slice`, single-boundary `check-linear` rather than per-node, `match` for reserved words, zero-slice identifier casing).
  - `sexp`: $O(N \log N)$ formatting via explicit work stack, carried `indent : String`, and `str.StrBuilder`.
  - `resolve`: $O((V + E) \log V)$ symbol resolution, free-name collection, and Tarjan SCCs over `StrMap`/`IntMap` tables.
  - `exhaust`: linear row specialization per column without quadratic matrix copying.
  - `infer`: single-pass `Uf` unification over persistent `IntMap`, single per-SCC zonk + `Uf` reset, split `globals`/`locals` `Env`, and $O(|E| \log |E|)$ `deps` collection.
- All ordered maps (`IntMap`, `StrMap`), SCC sorting, `TyVarId`/`LocalId` allocation, and dependency lists must be 100% deterministic so Stage 2 and Stage 3 emit **byte-for-byte identical** Core S-exprs.
- `CoreDef.deps` is ordered canonically: all `DepRef::Type` entries first, sorted ascending by 16-char lowercase hex `TypeId` (which matches unsigned `u64` numeric order), followed by all `DepRef::Def` entries sorted lexicographically by `DefId` (deduplicated).
- Every `CoreDef.deps` must contain the exact minimal set of `TypeId`s and `DefId`s required by `src/core/verify.rs`, including:
  - all `Adt`s in `CoreDef.scheme.body` and `CoreDef.body`,
  - implicit prelude `Adt`s introduced by instantiated `Prim` signatures (e.g., `Option` from `str->int`, `Result` from `io-read-file`, `Pair` from `int-map-entries`),
  - `Adt`s appearing in the substituted field types of every `CoreExpr::Ctor` reference, and
  - `Adt`s appearing in the `expected_scheme` of every referenced `DepRef::Def`.

---

## 3. Pass & CLI Contracts

### 3.1 Surface Parser (`gneiss.compiler.parser`)
- `parse : Int -> String -> Result span.Diagnostic ast.Module`
- `parse-forms : Int -> [reader.Sexp] -> Result span.Diagnostic ast.Module`
- `parse-expr : Int -> String -> Result span.Diagnostic ast.Expr` (exactly one expression)
- Definitions retain `decl-span : Option span.Span` separately from their value span.
- Must accept the complete Stage 0 surface grammar ([core-contract.md §1.2–1.4](../core-contract.md)), desugaring `(and e1 e2)`, `(or e1 e2)`, `[T]` → `Vec T`, `(define (f x y) ...)` → `Fn`, `(define-fn ...)` → `MatchFn`, `decl` matching/orphans, and rejecting every malformed form (odd `let` bindings, reserved module segments, invalid import/export items, invalid casing `N7`, missing body expressions, duplicate `decl`s, mismatched `define-fn` clause arities, duplicate pattern variables `N8`, and literal/nullary-constructor patterns in `let` `N4`) with exact offending `Span`s matching `src/syntax/parser.rs`.

### 3.2 Core S-Expr Emitter (`gneiss.compiler.sexp`)
- `format-core : core.CoreProgram -> String`
- Emits the exact version-1 canonical S-expression format specified in [stage2-contract.md §3](stage2-contract.md) (2-space indent, single trailing `\n`, native literals with `str.escape-char` / `str.escape-string`, 16-char lowercase hex `TypeId`s, preserving `types`, `defs`, and `deps` order).
- **Exact multiline rule (matching `src/core/sexp.rs`):** A parenthesized `(...)` or bracketed `[...]` list breaks across lines (with `depth + 1` × 2-space indentation before each item after the first) **if and only if** at least one direct child is a **non-empty** list (whether `(...)` or `[...]`); otherwise items are separated by single spaces on one line.
- Uses an explicit work stack + `str.StrBuilder` so formatting large Core programs (including the compiler itself) runs in bounded VM stack frames and $O(N \log N)$ time.

### 3.3 Resolver & Module Loader (`gneiss.compiler.resolve`)
- `resolve-sources : StrMap String -> Pair (IntMap span.SourceFile) (Result span.Diagnostic ResolvedProgram)` (pure, path-sorted file IDs, all modules, empty entry)
- `resolve-source : String -> Pair (IntMap span.SourceFile) (Result span.Diagnostic ResolvedProgram)`
- `load-with-roots : String -> [String] -> Pair (IntMap span.SourceFile) (Result span.Diagnostic ResolvedProgram)`
  - Preserves the accumulated `IntMap span.SourceFile` even when loading, parsing, or resolution returns `Err`, so callers (`cli`) can always render multi-file diagnostics via `span.format-diagnostic-in`. `ResolvedProgram` also retains `sources : IntMap span.SourceFile` for `infer` diagnostics.
  - Uses `io-is-file?` and `io-read-file` to search entry-derived roots first, then `extra_roots` in CLI order (deduplicated), matching `src/resolve.rs` 1-for-1. Pure-string POSIX path helpers must handle bare filenames (`path-parent "foo.gneiss"` → `""`, `path-join "" "a/b.gneiss"` → `"a/b.gneiss"`) and normalize trailing `/` when joining/deduplicating roots.
  - Detects module import cycles (reporting the offending `import` `Span`), module-name/path mismatches, duplicate types/ctors/definitions, unknown exports/imports, and selective/qualified import collisions.
  - Desugars `define-record` into a single-constructor ADT plus `<kebab-prefix>-<field>` accessors and `<kebab-prefix>-with-<field>` updaters (with full record bundles on export/import).
  - Partitions definitions into dependency-first SCCs and enforces the function-only cycle rule (`N2`).

### 3.4 Pattern Matrix & Exhaustiveness (`gneiss.compiler.exhaust`)
- Operates on lowered, typed patterns (`Pat` with resolved `LocalId`, `CtorId`, and zonked `CoreType`, matching `src/types/exhaust.rs`).
- Compiles nested patterns in `match` and `define-fn` into flat single-level Core `Case` decision trees.
- Enforces exhaustiveness (`N3`) and tracks reached row indices for clause reachability (`N5`) with exact offending `Span`s. (Pattern linearity `N8` and `let` irrefutability `N4` are enforced in `parser` and `infer`.)

### 3.5 HM Inference & Lowering (`gneiss.compiler.infer`)
- `infer : resolve.ResolvedProgram -> Result diag.RichDiagnostic core.CoreProgram`
- `infer-with-globals : resolve.ResolvedProgram -> StrMap core.TypeScheme -> Result diag.RichDiagnostic core.CoreProgram`; fresh variables exceed every variable in supplied schemes and nominal declarations.
- Implements rank-1 HM inference matching `src/types/infer.rs`:
  - Sequential `let` polymorphism and shadowing (`P3`), including polymorphic irrefutable `let` destructuring (`N4` on multi-constructor ADTs) with nested `[name : Type]` annotations and independent per-projection fresh `ty_params`,
  - Mutually recursive local & top-level `define` SCCs (monomorphic inside SCC, generalized after; singleton non-`Lam` local `define` lowers to `CoreExpr::Let`, while `Lam`/multi-def local SCCs lower to `CoreExpr::LetRec`),
  - Rigid skolem scoped type variables from `decl` and `[name : Type]` annotations (`P2`, `N1`, rejecting escaping skolems and unbound bare parameter type vars), including mutual-SCC `decl` handling (relaxing rigidity while solving shared monotypes across sibling definitions in an SCC of size `> 1`, then verifying each introduced annotation variable resolves to a distinct, unescaped `Var`),
  - Duplicate non-`_` function parameter rejection and pattern linearity (`N8`),
  - Strict `Unit` checking on non-final body expressions (`N6`),
  - Entry-module-only `main : [String] -> Int` enforcement,
  - Left-to-right pipeline lowering (`~>`, `P5`) and curried multi-clause `define-fn` lowering (`P1`, `P5`),
  - Explicit `ty_args` instantiation on every `Local`, `Global`, `Ctor`, `Prim` (rewriting recursive top-level `Global` `ty_args` post-SCC while keeping sibling `LetRec` calls monomorphic), per-SCC zonking + defaulting unconstrained intermediate metas to `Unit`, and exact minimal `CoreDef.deps`.
- Every `CoreProgram` emitted by `gneiss.compiler.infer` MUST pass Rust's independent `core::verify::verify`.

### 3.6 Self-Hosted Compiler CLI (`gneiss.compiler.cli`)
- Invoked on the Rust seed VM via `gneiss run --root compiler --root tools --root stdlib compiler/gneiss/compiler/cli.gneiss -- <subcommand> ...` (or via `gneiss run-core stage1.core -- <subcommand> ...`):
  - `check [--root <dir> | -I <dir>]... <file>` — resolves, infers, exits `0` on success; on inference error prints `diag.render-rich-diagnostic` to stderr and exits `1`; parser/resolver errors retain `span.format-diagnostic-in`.
  - `emit-core [--root <dir> | -I <dir>]... <file>` — resolves, infers, writes `sexp.format-core` to stdout via `io-print`, exits `0`; on inference error prints `diag.render-rich-diagnostic` to stderr and exits `1`; parser/resolver errors retain `span.format-diagnostic-in`.
- Rejects 0-argument invocations, unknown commands, unknown flags, missing or flag-like (`-*`) path arguments for `--root`/`-I`, missing entry file, and extra trailing arguments after `<file>` cleanly on stderr with exit code `1` (matching `src/main.rs`).

---

## 4. Implementation Slices

| Slice | Modules & Tests | Goal |
| --- | --- | --- |
| **3.1** | `core`, `ast`, `parser`, `prims`, `sexp` + `tests/stage3_parser_sexp.rs` | Complete surface parser & canonical Core S-expr emitter with differential parity against Rust `parser.rs` & `core/sexp.rs` |
| **3.2** | `hash`, `resolve` + `tests/stage3_resolve.rs` | Bit-exact 4-limb FNV-1a `TypeId` hashing, multi-file loader, record desugaring, SCCs, and function-only cycle checks matching `src/resolve.rs` |
| **3.3** | `exhaust` + `tests/stage3_exhaust.rs` | Ordered pattern-matrix exhaustiveness, reachability, and flat Core `Case` compilation matching `src/types/exhaust.rs` |
| **3.4** | `uf`, `infer`, `cli` + `tests/stage3_compiler.rs` | Full HM inferencer, scoped skolems, Core lowering, CLI `check`/`emit-core`, and full differential corpus against Rust Stage 0 |
| **4.0** | `tests/bootstrap.rs` | Stage 0 → Stage 1 → Stage 2 → Stage 3 fixed-point bootstrap (`stage2.core == stage3.core` byte-for-byte) + self-formatting check across all `stdlib/gneiss/*.gneiss`, `tools/gneiss/*.gneiss`, and `compiler/gneiss/compiler/*.gneiss` |

---

## 5. Acceptance Cases (`S3-P1`–`S3-P6`, `S3-N1`–`S3-N6`)

### 5.1 Positive Cases
- **S3-P1 (Parser differential parity):** `gneiss.compiler.parser` parses all Stage 0 positive fixtures (`P1`–`P6`) and every file in `stdlib/gneiss/*.gneiss`, `tools/gneiss/*.gneiss`, and `compiler/gneiss/compiler/*.gneiss`, matching Rust `src/syntax/parser.rs` on module headers, imports, exports, type/record declarations, expressions, patterns, types, and spans.
- **S3-P2 (Core S-expr byte parity):** `gneiss.compiler.sexp.format-core` emits canonical Core S-expr identical to Rust's `src/core/sexp.rs` (including high-bit `TypeId`s, `i64::MIN`, tricky `Char`/`String` escapes, multiline vs. single-line breaking, and all `CoreExpr`/`CoreType`/`CoreCaseArm` variants) and passes Rust `parse_core` + `verify-core`.
- **S3-P3 (Bit-exact `TypeId` & resolver parity):** `gneiss.compiler.resolve` produces the **exact same 16-char hex `TypeId`s**, record desugarings, export/import bundles, and SCC groupings as Rust `src/resolve.rs` across single-module, mutually-recursive-type, and multi-module `--root` programs.
- **S3-P4 (Full Stage 0 differential conformance):** On every positive fixture (`P1`–`P6`), multi-module programs, and all Stage 2 `stdlib/gneiss/*.gneiss` and `tools/gneiss/*.gneiss` modules, `gneiss.compiler.cli emit-core` emits Core that:
  1. passes Rust `gneiss verify-core`,
  2. executes via Rust `gneiss run-core` with identical stdout and exit code to Rust Stage 0 `gneiss run`, and
  3. matches Rust Stage 0's inferred top-level `TypeScheme`s up to canonical alpha-renaming of `TyVarId`s by order of first appearance in `scheme.body`.
- **S3-P5 (Self-hosting Stage 1 builds Stage 2):**
  1. Stage 0 (Rust `gneiss emit-core --root compiler --root tools --root stdlib compiler/gneiss/compiler/cli.gneiss`) produces `stage1.core` (verified by Rust `verify-core`).
  2. Stage 1 (`gneiss run-core stage1.core -- emit-core --root compiler --root tools --root stdlib compiler/gneiss/compiler/cli.gneiss`) compiles the entire compiler and emits `stage2.core`, which passes Rust `verify-core`.
- **S3-P6 (Bootstrap fixed point — Stage 2 builds Stage 3 identically):**
  - Stage 2 (`gneiss run-core stage2.core -- emit-core --root compiler --root tools --root stdlib compiler/gneiss/compiler/cli.gneiss`) emits `stage3.core`, and **`stage2.core == stage3.core` byte-for-byte** (reproducible from a fresh checkout with no private cache). *(Because Stage 1 is emitted by the Rust front end with different `TyVarId`/`LocalId` numbering, `stage2.core == stage3.core` is the true self-hosting fixed point.)* All `stdlib/gneiss/*.gneiss`, `tools/gneiss/*.gneiss`, and `compiler/gneiss/compiler/*.gneiss` files pass `fmt-cli --check`.

### 5.2 Negative Cases
- **S3-N1 (Parser error parity):** Malformed syntax (odd `let` bindings, reserved module segments, invalid import/export items, missing body expr, duplicate `decl`, mismatched `define-fn` clause arities, invalid casing `N7`) is rejected by `gneiss.compiler.parser` with both expected diagnostic reason substring and exact offending `Span` matching `src/syntax/parser.rs`.
- **S3-N2 (Resolver error parity):** Module import cycles, missing modules under `--root`, duplicate type/ctor/def names, record accessor/updater name collisions, unknown exports/imports, and non-function value cycles (`N2`) are rejected with both expected diagnostic reason substring and exact offending `Span`s (and rendered with source context via `span.format-diagnostic-in`).
- **S3-N3 (Pattern-checking error parity):** Non-exhaustive `match`/`define-fn` (`N3`), refutable `let` destructuring (`N4`), unreachable clauses (`N5`), and non-linear duplicate pattern variables (`N8`) are rejected with both expected diagnostic reason substring and exact offending `Span`s.
- **S3-N4 (Type-inference error parity):** Rigid scoped skolem unification (`N1`), escaping skolems, unbound bare parameter type variables, duplicate function parameters, occurs-check infinite types, non-`Unit` discarded body expressions (`N6`), and wrong-typed entry `main` are rejected with both expected diagnostic reason substring and exact offending `Span`s.
- **S3-N5 (CLI validation):** `gneiss.compiler.cli` rejects 0-arg invocations, missing files, missing or flag-like `--root`/`-I` path arguments, extra trailing arguments, unknown subcommands, and unknown flags with exit code `1` and clear stderr diagnostics.
- **S3-N6 (Trust-boundary enforcement on self-hosted artifacts):** Tampering with a Stage 2 `.core` artifact (e.g., dropping a `Case` arm or removing a declared `type-dep`) is rejected by Rust `gneiss verify-core` and `gneiss run-core` with exit code `1`, expected verifier error substring, and exact offending `Span`—proving the Gneiss compiler is never trusted without Rust verification.
