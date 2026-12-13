# Macros & type-directed elaboration contract (Phase 1b)

This is the authoritative **V1 implementation contract** for **Phase 1b**, which
adds **Boundary-1 declaration derivers** (`:derive [Eq Ord Show]`, `(derive D T)`)
and **Boundary-2 type-directed expression elaborators** (`show`, `eq?`, `compare`,
`sort`, and unified `do`) on top of the Static ML module system
([modules-contract.md](modules-contract.md)) and the Phase 1a fast-recheck
architecture ([fast-recheck-contract.md](fast-recheck-contract.md)). The
[Core contract](core-contract.md), [bootstrap design](language-and-bootstrap.md),
[live contract](stage5-contract.md), and [testing policy](testing.md) remain
applicable.

> **Status note.** This document is a *contract*, not a claim that the surface is
> implemented. The semantic target of both boundaries is ordinary, explicitly
> typed Core IR that still passes `core::verify` unchanged. There are **no** Core
> IR, VM, seed, or trust-boundary changes.

---

## 1. Scope and trust boundary

### 1.1 What changes and what does not

Phase 1b makes **zero changes** to:

- `src/core/ir.rs`, `src/core/verify.rs`, `src/vm/` — the Core IR schema, the
  independent verifier, and the bytecode VM are untouched. Every derived
  structure/functor and every elaborated expression lowers to ordinary
  explicitly typed Core and passes `core::verify` before bytecode compilation or
  live publication.
- `formal/` and the frozen Stage 0 bootstrap/recovery seed (`src/syntax/`,
  `src/resolve.rs`, `src/types/`). Derivers and elaborators are **not** new
  language features in the Rust seed; they live entirely in
  `compiler/gneiss/compiler/*` and stay valid Stage 0 Gneiss so the
  Stage 0 → 1 → 2 → 3 bootstrap fixed point remains byte-identical.
- The `#![forbid(unsafe_code)]` invariant.

All new semantic machinery is self-hosted Gneiss in `compiler/gneiss/compiler/`,
plus thin parser/formatter/splicer adapter changes:

| Concern | Location | New / extended |
| --- | --- | --- |
| `:derive [...]` / `(derive …)` / `(do …)` recognition | `compiler/gneiss/compiler/parser.gneiss`, `compiler/gneiss/compiler/ast.gneiss` | reserved heads, new AST variants |
| Ambient standard signatures & instances | `compiler/gneiss/compiler/modules.gneiss` (ambient environment) | `Eq`/`Ord`/`Show`/`Bind` + primitive/functor instances |
| Boundary-1 deriver elaboration | `compiler/gneiss/compiler/modules.gneiss`, new `compiler/gneiss/compiler/derive.gneiss` | `(derive …)` and `:derive […]` desugaring/elaboration |
| Recursive lexical `resolve-struct` engine | new `compiler/gneiss/compiler/resolve_struct.gneiss` | structure/functor resolution + diagnostics |
| Boundary-2 elaborators | `compiler/gneiss/compiler/infer.gneiss`, new `compiler/gneiss/compiler/elaborators.gneiss` | `CheckedExpr`, `show`/`eq?`/`compare`/`sort`/`do` |
| Formatter | `tools/gneiss/fmt.gneiss` | deterministic layout for new forms |
| Live splicing | `src/live/splice.rs` | no new `Kind`; `:derive […]` is part of the existing `Kind::Type` form |

### 1.2 Explicit non-goals for Phase 1b V1

- **No `(derive Migrate …)`.** Live migration is strictly the province of
  `*gneiss-repair*` / `,repair`; it is never expressible in source syntax.
- **No general user-defined procedural macros** executing arbitrary compile-time
  bytecode inside the compiler in V1. V1 ships only the built-in derivers
  (`Eq`, `Ord`, `Show`) and elaborators (`show`, `eq?`, `compare`, `sort`, `do`).
  A clean extension hook (`define-deriver` / `define-elaborator` running inside
  `SandboxHostIo` with a fuel budget) is **specified** in §8 but **not
  implemented** in this slice.
- **No V2 bounded-SCC metavariable deferral.** V1 elaboration is strictly
  bidirectional: `infer-arg` + `expected-type`, with a crisp diagnostic on
  `UnresolvedMeta` asking for an annotation or an explicit `:with` structure.
  V2 deferral is documented as follow-up only.
- **No higher-kinded type variables.** `Result e a` works in unified `do` via
  **head-`TypeId` dispatch**, not via HKTs.
- **No global type-class coherence table.** Resolution is strictly **lexical**
  over in-scope structures and functors (OCaml Modular Implicits style). Two
  distinct in-scope structures that both match report an exact `Ambiguous`
  diagnostic with both candidate spans.

---

## 2. Standard signatures and ambient (compiler-known) instances

### 2.1 The bootstrap constraint and its solution

`stdlib/` files compiled by the frozen Stage 0 Rust seed **cannot** contain
`define-sig` / `define-struct` / `define-functor` surface syntax (the seed reader
does not know those forms). The standard signatures and their primitive
instances therefore **cannot be authored in stdlib source**. They are instead
**compiler-known ambient bindings** installed by the self-hosted compiler into
every module's `modules.Environment` before elaboration — exactly as the ambient
prelude constructors `Option`/`Result`/`Pair` are installed in the value/type
environment. This makes `:derive [Eq Ord Show]`, `(show x)`, and `(sort xs)`
usable with **zero bootstrap breakage**.

### 2.2 Standard signatures

The following ambient signatures are always in the module namespace. They use
the UpperCase `(type T)` / `(type (M a))` component grammar of
`modules-contract.md` §3:

```scheme
(define-sig Eq
  (type T)
  (decl eq? : T -> T -> Bool))

(define-sig Ord
  (type T)
  (decl compare : T -> T -> ord.Ordering))

(define-sig Show
  (type T)
  (decl show : T -> String))

(define-sig Bind
  (type (M a))
  (decl pure : a -> M a)
  (decl and-then : (a -> M b) -> M a -> M b))
```

`ord.Ordering` is the existing `gneiss.ord.Ordering` ADT (`Lt | Eq | Gt`) from
`stdlib/gneiss/ord.gneiss`. `do` requires only the `and-then` component
(`(type (M a))` + `(decl and-then : (a -> M b) -> M a -> M b)`); the ambient
`Bind` adds `pure` as a superset and matching is by width restriction, so a
structure that lacks `pure` still satisfies `do`'s narrower requirement.

### 2.3 Ambient primitive and container instances

The following are compiler-known structures (arity-0) and functors (arity ≥ 1),
installed into the module namespace. They are the *default* candidates that
`resolve-struct` (§5) sees lexically, and are shadowable by user definitions of
the same name (consistent with existing prelude-shadowing rules; the
`modules-contract.md` §3.2 fixture itself redefines `Ord`, `IntOrd`, `Bind`,
`RevIntOrd`).

**Primitive structures (arity-0, manifest `T`):**

| Structure | Realizes | `Eq.eq?` / `Ord.compare` / `Show.show` backing |
| --- | --- | --- |
| `IntEq`, `IntOrd`, `IntShow` | `T = Int` | `int=`, `ord.compare-int`, `int->str` |
| `BoolEq`, `BoolOrd`, `BoolShow` | `T = Bool` | `bool=`, `ord.compare-bool`, `true`/`false` |
| `CharEq`, `CharOrd`, `CharShow` | `T = Char` | `char=`, `ord.compare-char`, `str.escape-char` |
| `StrEq`, `StrOrd`, `StrShow` | `T = String` | `str=`, `ord.compare-str`, `str.escape-string` |
| `UnitEq`, `UnitOrd`, `UnitShow` | `T = Unit` | `true`, `ord.Eq`, `"()"` |

**Functor instances (arity = number of type parameters):**

| Functor | Realizes | Notes |
| --- | --- | --- |
| `OptionEq`, `OptionOrd`, `OptionShow` | `[A : …]` → `… (Option A.T)` | `None`/`(Some x)` |
| `ResultEq`, `ResultOrd`, `ResultShow` | `[E : …] [A : …]` → `… (Result E.T A.T)` | `(Ok x)`/`(Err e)` |
| `PairEq`, `PairOrd`, `PairShow` | `[A : …] [B : …]` → `… (Pair A.T B.T)` | |
| `VecEq`, `VecOrd`, `VecShow` | `[A : …]` → `… [A.T]` | `Vec` is the `TyVec` head |

Each functor's body is the canonical structural derivation of §4 applied to the
container's constructors, with field comparisons delegated to the parameter
structures (`A.compare`, `E.show`, …). The canonical member names are the
standard ones: `eq?` for `Eq`, `compare` for `Ord`, `show` for `Show`.

### 2.4 Canonical references and dependencies

Generated deriver code and elaborated expressions reference ambient members by
their **canonical identities** (resolved structure owners and member `DefId`s),
never by a source `import` the user must write. For `Ord`, the generated
comparisons additionally reference `gneiss.ord` members (`Ordering`, `then`,
`Lt`, `Eq`, `Gt`, and the primitive comparators) through the canonical
`gneiss.ord` module identity; the compiler records `gneiss.ord` as a dependency
of any `Ord`-derived structure or `compare`/`sort` elaboration. `Show` reuses the
existing `int->str`, `str.escape-char`, `str.escape-string`, and `str.join`
primitives. None of this changes the Stage 0 seed or requires new stdlib source.

---

## 3. Boundary 1 — Post-resolution declaration derivers

### 3.1 Placement in the pipeline

Boundary-1 derivers run **after** type/signature/structure header resolution and
**before** expression-body HM inference. Deriving needs **zero** HM unification:
field types are concrete (monomorphic) or rigid abstract parameters (inside a
synthesized functor), and every per-field structure is resolved by the
`resolve-struct` engine (§5) at a concrete or rigid-abstract head.

### 3.2 Core form: `(derive Deriver TypePath)`

The `derive` form is a new **structure RHS** alternative, uniform with functor
application, usable on **both** local and imported nominal types:

```ebnf
DeriveExpr ::= "(" "derive" UIdent TypePath ")"
StructRhs   ::= StructItem* | ModExpr | DeriveExpr
```

```scheme
;; Monomorphic record or ADT (local or imported):
(define-struct CoordOrd (derive Ord Coord))
(define-struct SpanShow (derive Show span.Span))

;; Parameterized ADT or record (arity >= 1) -> emits a functor:
(define-functor TreeOrd (derive Ord Tree))
```

- `(define-struct Name (derive Deriver TypePath))` requires `TypePath` to be a
  **monomorphic** (arity-0) nominal `define-record` or `define-type` whose
  constructors/fields are accessible. Deriving on an **opaque sealed type**
  (a `:seal` view that hides the representation) fails cleanly with
  `"cannot derive for opaque type"` at the exact `TypePath` span.
- `(define-functor Name (derive Deriver TypePath))` requires `TypePath` to be a
  **parameterized** (arity ≥ 1) nominal type. It synthesizes one functor
  parameter per type parameter, each with the deriver's signature, and a result
  signature refined to the instantiated type. For
  `(define-type (Tree a) …)` and `Ord`:
  `(define-functor (TreeOrd [A : Ord]) : (Ord :where [T (Tree A.T)]) …)`.
- The optional transparent `: SigExpr` or opaque `:seal SigExpr` ascription on
  the `define-struct` / `define-functor` works identically to normal module forms.
- The generated body is the canonical derivation of §4; `(derive D T)` is sugar
  for a structure/functor body the user could have written by hand, and it
  elaborates through the **same** module pipeline as an explicit body.

### 3.3 Everyday sugar: `:derive [...]` on `define-record` / `define-type`

```scheme
(define-record Coord
  :derive [Eq Ord Show]
  [x : Int]
  [y : Int])

(define-type (Tree a)
  :derive [Eq Ord Show]
  Leaf
  (Branch a (Tree a) (Tree a)))
```

**Pure deterministic desugaring** (two levels):

1. `:derive [D₁ D₂ …]` on a `define-record`/`define-type` desugars to the bare
   type form **plus** one generated `(derive …)` structure/functor form per
   deriver, in list order.
   - Monomorphic `Coord` + `:derive [Eq Ord Show]` →
     `(define-record Coord …)`, `(define-struct CoordEq (derive Eq Coord))`,
     `(define-struct CoordOrd (derive Ord Coord))`,
     `(define-struct CoordShow (derive Show Coord))`.
   - Parameterized `(Tree a)` + `:derive [Eq Ord Show]` →
     `(define-type (Tree a) …)`, `(define-functor TreeEq (derive Eq Tree))`,
     `(define-functor TreeOrd (derive Ord Tree))`,
     `(define-functor TreeShow (derive Show Tree))`.
2. Each generated `(derive …)` form then elaborates as §3.2.

**Name convention:** `<TypeName><DeriverName>` (`Coord` + `Ord` → `CoordOrd`,
`Tree` + `Show` → `TreeShow`). A duplicate or colliding generated name (two
derivers yielding the same name, or a generated name colliding with any existing
top-level form) fails with `"duplicate derived name"` at the exact offending
deriver token inside the `:derive […]` vector. A generated form that collides
with a *later* or *earlier* existing top-level module form reports the existing
`"duplicate module name"` at the generated form's header location.

**Generated forms are synthesized, not written to source.** The compiler emits
them as top-level module forms keyed by their generated names; they occupy the
module namespace, participate in export, and are re-synthesized from scratch on
each elaboration. There is no stale source text to reconcile on splice.

**Export rule.** Derived structures/functors are exported **explicitly by name**:
`(export Coord CoordOrd)`. A type's export entry does *not* implicitly export its
derived forms (matching Gneiss's explicitness). An omitted `(export …)` exports
all top-level forms, including the synthesized derived structures/functors.

**Live-coding bonus.** Because `:derive […]` lives *inside* the
`define-record`/`define-type` form, `C-c C-c` (`src/live/splice.rs`) splices the
whole form as one existing `Kind::Type` form; the compiler re-desugars and
re-synthesizes all derived structures/functors atomically in the same splice
(§7.3).

### 3.4 Exact derived behavior

For a nominal type `N` with parameters `a₁…aₖ` (k ≥ 0) and constructors
`C₁…Cₙ` in declaration order (each with ordered field types), the deriver
generates the member function with the following semantics. Field types may be
(a) a recursive occurrence of `N` itself, (b) a bare parameter `aᵢ`, or (c) any
other type. For a field of category (c), the deriver resolves the per-field
structure via `resolve-struct` (§5) at that concrete/rigid-abstract field type
and emits a member reference; failure to resolve a field type reports the
`NotFound` diagnostic (§5.3) at the field-type span.

**`Eq`** — structural constructor-tag + left-to-right field equality,
short-circuiting via `and`. For an ADT with two constructors `C1(x:τ₁, y:τ₂)`
and `C2(z:τ₃)`:

```scheme
(decl eq? : T -> T -> Bool)
(define (eq? a b)
  (match a
    [(C1 x y) (match b
                [(C1 u v) (and (eq₁ x u) (and (eq₂ y v) true))]
                [_ false])]
    [(C2 z) (match b
              [(C2 w) (eq₃ z w)]
              [_ false])]))
```

where `eqᵢ` is the field comparison: a recursive occurrence compares via the
locally defined `eq?`; a bare parameter `aᵢ` via `Aᵢ.eq?`; otherwise via the
`resolve-struct`-resolved `Eq` member. Nullary constructors compare `true`.

**`Ord`** — constructor declaration order (tag order) then lexicographic
left-to-right field comparison returning `ord.Ordering`. `Cᵢ < Cⱼ` for `i < j`.
For the same `C1`/`C2` shape:

```scheme
(decl compare : T -> T -> ord.Ordering)
(define (compare a b)
  (match a
    [(C1 x y) (match b
                [(C1 u v) (ord.then (cmp₁ x u) (cmp₂ y v))]
                [_ ord.Lt])]
    [(C2 z) (match b
              [(C2 w) (cmp₃ z w)]
              [_ ord.Gt])]))
```

where `cmpᵢ` is the resolved `Ord` field comparison (recursive occurrence → the
local `compare`; parameter → `Aᵢ.compare`; otherwise the resolved member).

**`Show`** — canonical Gneiss surface representation:

| Value | Rendering |
| --- | --- |
| nullary constructor `C` | `"C"` |
| unary constructor `C x` | `"(C " show(x) ")"` |
| n-ary constructor `C x₁ … xₙ` | `"(C " show(x₁) " " … " " show(xₙ) ")"` |
| record `(Coord 1 2)` | `"(Coord 1 2)"` (records desugar to a single same-named constructor) |
| `Int`, `Bool`, `Char`, `String` | `"42"`, `"true"`, `#\a`, `"\"hi\""` |
| `Unit` | `"()"` |
| vector `[1 2 3]` | `"[1 2 3]"` |

For a record/ADT, `show` renders the constructor name followed by each field's
`show` in declaration order. Char and String literals reuse `str.escape-char` /
`str.escape-string` (the same canonical rendering `tools/gneiss/fmt.gneiss`
uses for `LitChar` / `LitString`).

**Recursive ADT derivation.** For `(define-type (Tree a) :derive [Eq Ord Show]
Leaf (Branch a (Tree a) (Tree a)))`, the generated `TreeOrd` functor body defines
`compare` with ordinary **function recursion** (a `define` self-reference,
function-only cycle), never by re-entering `resolve-struct` on the recursive
field. The recursive `Tree A.T` fields compare via the locally defined `compare`
(because the result signature refines `T = Tree A.T`). The bare-`a` field
compares via `A.compare`. The same applies to `Eq`/`Show`.

---

## 4. Derivation algorithm (shared by §3)

This is the precise generation rule, stated once for all three built-in derivers.
The three derivers differ only in the leaf/combining operations and the shape of
the match/`and`/`then`/`join` scaffolding; the field-type classification and the
recursion discipline are identical.

**Inputs:** nominal type `N`, parameters `a₁…aₖ`, constructors `C₁…Cₙ` with
ordered field types; a deriver `D ∈ {Eq, Ord, Show}` with signature
`(type T)` and member `m` (`eq?` / `compare` / `show`).

**Classification of a field type `τ` (with head constructor `H`):**

1. `H = N` (recursive occurrence) → emit a call to the locally defined `m`
   (recursion).
2. `τ = aᵢ` (bare parameter) → emit `(Aᵢ.m …)`.
3. otherwise → `resolve-struct(D, τ)` returns a canonical structure `S` or a
   functor application `(F P₁ … Pₙ)`; emit `(S.m …)` or `((F P₁ … Pₙ).m …)`.

**Monomorphic (k = 0):** emit a `define-struct` with `(type T = N)` (manifest
alias), a `decl` for `m`, and the scaffolding `define`. All field types are
category 3 (a monomorphic nominal type cannot contain itself by value; the
existing nominal-recursion rules already reject such layouts).

**Parameterized (k ≥ 1):** emit a `define-functor` with parameters
`[A₁ : D] … [Aₖ : D]`, result ascription
`: (D :where [T (N A₁.T … Aₖ.T)])`, body `(type T = (N A₁.T … Aₖ.T))`, the
`decl`, and the scaffolding `define`. Inside the body each parameter `aᵢ` is
read as `Aᵢ.T`.

**Combining operations:**

- `Eq`: fields combined left-to-right with `and`, tail `true`; nullary `true`.
- `Ord`: fields combined left-to-right with `ord.then`; tag order by constructor
  declaration order (`Lt` for the earlier tag, `Gt` for the later); nullary
  constructor compares `ord.Eq`.
- `Show`: constructor name then fields joined with single spaces inside `( )`;
  nullary renders the bare name.

The generated body uses only existing surface forms (`match`, `and`, `ord.then`,
constructor patterns, record field accessors), so it elaborates through the
existing `modules.gneiss` pipeline and lowers to ordinary Core.

---

## 5. Recursive lexical `resolve-struct` engine (shared by both boundaries)

### 5.1 Interface

```
resolve-struct(Sig, τ, scope, depth) -> Resolved
Resolved ::= Concrete S            ; a structure (arity-0) matching Sig with T ≈ τ
          |  Applied  F [Resolved] ; a functor instantiation (F P₁ … Pₙ)
Diagnostic ::= NotFound | Ambiguous [ref, ref] | UnresolvedMeta | DepthExceeded
```

`Sig` is a signature expression (usually a bare `Eq`/`Ord`/`Show`/`Bind` path);
`τ` is a normalized Core type; `scope` is the lexical structure/functor
environment at the use site; `depth` is the recursion budget (initial `0`,
**maximum 16**).

### 5.2 Algorithm

1. **Collect direct structures.** Find every lexically in-scope structure `S`
   matching `Sig` (component names/arities, manifest equations) whose `T`
   equation unifies/matches `τ`. These are arity-0 candidates.
2. **Collect functors.** Find every lexically in-scope functor `F` whose result
   signature matches `Sig`, whose first parameter type matches `τ`'s **head
   constructor** `H(τ)` (see below), and whose parameter arity matches `τ`'s head
   arity. A functor candidate is `(F P₁ … Pₙ)` where each `Pᵢ` is the recursive
   `resolve-struct` obligation for `F`'s i-th parameter signature and `τ`'s i-th
   head argument, at `depth + 1`. Example: for `Ord` and
   `τ = Tree (Pair Int String)`, head `H = Tree` matches functor `TreeOrd` with
   one obligation `resolve-struct(Ord, Pair Int String, depth+1)`, which recurses
   on head `Pair` → `(PairOrd IntOrd StrOrd)`, yielding
   `(TreeOrd (PairOrd IntOrd StrOrd))`.
3. **Recurse with a strict depth bound.** Each functor-parameter recursion
   increments `depth`; if `depth > 16`, or a candidate's obligation cycles back
   to an already-active head at the same depth (a resolution cycle), reject with
   `DepthExceeded` → `"structure resolution depth exceeded"` at the offending
   type reference span.
4. **Head constructor `H(τ)`.** For a normalized Core type:
   - `TyAdt id args` → `id` (the nominal `TypeId`), arity `len(args)`.
   - `TyVec _` → the well-known `Vec` `TypeId` (arity 1); `TyIntMap _` /
     `TyStrMap _` likewise.
   - `TyPrim p` → the primitive head (`Int`, `Bool`, `Char`, `String`, `Unit`,
     `Bytes`), arity 0.
   - `TyVar _` → **not resolvable**: if the metavariable is unsolved (still a
     `TyVar` in the inferred type, i.e. not a rigid skolem and no `expected-type`
     fallback applies), return `UnresolvedMeta`. Rigid skolems from a signature
     parameter are *not* unresolved metas; they resolve structurally like
     concrete abstract symbols.
   - `TyFun _ _` → not a nominal head (only relevant in error reporting).

### 5.3 Disambiguation and diagnostics

| Case | Result | Diagnostic substring and span |
| --- | --- | --- |
| **0 matches** | `NotFound` | `"no in-scope structure matching <Sig> for <Type>"` at the exact offending type/field span. |
| **>1 distinct matches at the same scope level** (e.g. both `IntOrd` and `RevIntOrd` in scope for `Ord Int`) | `Ambiguous [ref₁, ref₂]` | `"ambiguous structure matching <Sig> for <Type>"` at the call/field span, with **secondary notes** pointing at each competing candidate's definition. |
| **Unresolved metavariable** | `UnresolvedMeta` | `"cannot resolve <Sig>: type is not yet known"` at the call span, suggesting a type annotation or an explicit `:with`. |
| **Depth/cycle exceeded** | `DepthExceeded` | `"structure resolution depth exceeded"` at the offending type reference span. |
| **1 unique match** | the canonical structure / applicative functor instantiation | — |

Inner lexical shadowing resolves cleanly: when candidates exist at multiple
scope levels, the **innermost** (most recently introduced) scope level wins; the
`Ambiguous` case arises only when ≥ 2 distinct candidates share the *same* scope
level. An explicit `:with Struct` always resolves immediately and never consults
scope.

### 5.4 Soundness invariants

- **Applicative canonical owner.** A resolved functor instantiation reuses the
  Static ML Modules canonical owner (`Apply(F, [P₁…Pₙ])`) of
  `modules-contract.md` §5, so `(TreeOrd (PairOrd IntOrd StrOrd))` is a single
  canonical instance shared by all requesters, with one fragment, one set of
  `TypeId`s/`DefId`s, and one initialization.
- **Never leaks sealed opacity.** `resolve-struct` inspects only **public**
  signature views. A `:seal` view whose `T` is abstract is not matchable as a
  concrete instance; the engine must not recover hidden equations from a public
  alias or from canonical-instance dedup (the same `Exposes` discipline as
  `modules-contract.md` §4.2).
- **Determinism.** Candidate collection uses ordered maps; the canonical result
  is independent of traversal order, requester file, and alias spelling.

---

## 6. Boundary 2 — Type-directed expression elaborators

### 6.1 Anti-Hackett-Slowdown architecture: `CheckedExpr` placeholders

Boundary-2 elaborators run during expression inference in `infer.gneiss` at **one
explicit hook**: when `application`'s resolved head is a recognized elaborator,
inference dispatches to the elaborator routine instead of ordinary application
checking.

- **`infer-arg`** infers an argument expression `e` **exactly once**, producing
  `(Pair CoreType CheckedExpr)`. `CheckedExpr` is a new opaque AST variant:

  ```text
  ExprKind ::= … | (ExprChecked CoreType core.CoreExpr)
  ```

  It references the already-checked Core expression and its type; ordinary
  lowering of `ExprChecked` is the identity (embed the Core expression, claim the
  embedded type) — its contents are **never re-inferred**.
- **The elaborator returns `(Pair CoreType core.CoreExpr)` directly.** It splices
  each operand's `CheckedExpr` placeholder into the expanded Core term. Nested
  elaborators therefore compose in **strictly O(N)**: `(show (sort (do …)))`
  infers the inner `(do …)`, then `(sort …)`, then `(show …)` each exactly once,
  with zero exponential re-checking. A 20-deep nesting is O(20) inference work,
  not O(2²⁰).

The elaborator's emitted Core term references only: (a) the operand placeholders,
(b) the resolved structure member's `DefId` (with its expected scheme as a
`DepDef`), and (c) ordinary literals/primitives. The result therefore carries
exact minimal `CoreDef.deps` and passes `core::verify` unchanged.

### 6.2 Built-in elaborators

Each elaborator accepts an optional `:with Struct` (a module path naming a
structure matching the required signature); when present it uses that structure
directly and skips `resolve-struct`. A missing or nonmatching structure is
diagnosed at its path. For a matching structure, check operands in order against
`S.T` (`[S.T]` for `sort`), blaming the first mismatched operand. A `do`
binding requires an irrefutable pattern, just like a function parameter.

Live `eval` uses the target module's lexical instance scope and private support
aliases from the loaded standard library. Helpers demanded only by the expression
are local bindings in its single Core definition, including when captured by a
returned function.

1. **`(show expr)`** / **`(show :with ShowStruct expr)`**
   - `infer-arg expr` once → `(τ, checked)`. Resolve
     `S = resolve-struct(Show, τ)` (or use `ShowStruct`).
   - Result: `(S.show checked) : String`.

2. **`(eq? a b)`** / **`(compare a b)`** (each with optional `:with Struct`)
   - `infer-arg a` and `infer-arg b` once each; unify their types (using
     `expected-type` as a fallback if helpful). Let the unified type be `τ`.
   - Resolve `S = resolve-struct(Eq, τ)` (or `Ord`), or use the `:with` struct.
   - Result: `(S.eq? checked-a checked-b) : Bool` /
     `(S.compare checked-a checked-b) : ord.Ordering`.

3. **`(sort xs)`** / **`(sort :with OrdStruct xs)`**
   - `infer-arg xs` once as `[τ]` (the `TyVec` head fixes `τ`). Resolve
     `S = resolve-struct(Ord, τ)` (or use `OrdStruct`).
   - Result: `(vec.sort-by S.compare checked-xs) : [τ]`.

4. **Unified `(do [pat₁ rhs₁ pat₂ rhs₂ …] body …)`** /
   **`(do :with BindStruct [pat₁ rhs₁ …] body …)`**
   - Works seamlessly across `Option`, `Result e` (for **any** error type `e`),
     `gneiss.parse.Parser`, and any lexically in-scope `Bind` structure.
   - **Head-`TypeId` dispatch** (no HKTs):
     1. If `:with Struct` is given, use `Struct.and-then` directly.
     2. Otherwise `infer-arg rhs₁` once (`CheckedExpr`); inspect the head
        `TypeId` `H(rhs₁)` (§5.2). If `rhs₁`'s type is still an unsolved
        metavariable, fall back to the enclosing `decl`/annotation
        `expected-type`.
     3. Match the head `TypeId`:
        - `Option`'s `TypeId` → `option.and-then`;
        - `Result`'s `TypeId` → `result.and-then` (the error type `e` stays a
          fresh metavariable, unified across **all** steps so it is preserved
          polymorphically);
        - `gneiss.parse.Parser`'s `TypeId` (when `gneiss.parse` is in scope or
          via the registered head `TypeId`) → `parse.and-then`;
        - any other head → `resolve-struct(Bind, <rhs₁ type>)` to find a custom
          structure whose arity-1 `M` matches that head constructor.
     4. **Expansion** is left-to-right nesting of `and-then`
        (`and-then : (a -> M b) -> M a -> M b`):
        ```scheme
        (and-then (fn [pat₁] (and-then (fn [pat₂] (let [] body …)) rhs₂)) checked-rhs₁)
        ```
        `patᵢ` may be a constructor pattern (destructuring) or `_` (discard).
        A zero-binding form `(do [] body …)` expands to `(let [] body …)`.
     5. **Rejections.** Mismatched monad heads across steps (e.g. `Option` then
        `Result`) report the standard clear type mismatch at the offending RHS
        span; an unsolved head reports
        `"cannot resolve do: monadic type is not yet known"` at the exact `do`
        span.

### 6.3 Reserved heads and shadowing

`do` is a syntactic head, as is `derive` in a structure or functor RHS.
`show`, `eq?`, `compare`, and `sort` elaborate when unshadowed or when called
with `:with`. Otherwise ordinary lexical lookup applies, preserving existing
user and standard-library definitions such as `eq?` and `compare`. An
unshadowed elaborator must be fully applied; it is not a first-class value.

---

## 7. Formatting, splicing, live cache, and `InterfaceHash`

### 7.1 Formatting (`tools/gneiss/fmt.gneiss`)

Extend the existing CST layout rules; formatting twice must equal once. The
following deterministic rules apply (opening column `c`):

- **`:derive […]`** on a `define-record`/`define-type` is a header keyword
  operand. It fits on the header line when the whole header fits; otherwise
  `:derive` and its bracket vector start at `c+2`. The vector is formatted like a
  `let`/sharing vector: first item after `[`, subsequent items on their own
  `c+4` line when a flat form does not fit.
- **`(define-struct Name (derive D T))`** and
  **`(define-functor Name (derive D T))`** follow the existing alias/application
  RHS rules of `modules-contract.md` §8: flat if the whole form fits, otherwise
  the `(derive …)` RHS breaks at `c+2`.
- **`(do [pat rhs …] body …)`** is laid out exactly like `let`: the binding
  vector is a pair-aligned block (`pat` and `rhs` pairs, `rhs` on its own line
  after its `pat` when breaking), and the body forms break at `c+2`. A
  zero-binding `(do [] body …)` formats like `(let [] body …)`.

Golden tests must cover `:derive` on monomorphic and parameterized types, long
headers, standalone `(derive …)` forms, and `do` binding vectors with mixed
pattern/`_` bindings; all are idempotent.

### 7.2 Splicing and live editing (`src/live/splice.rs`)

`:derive […]` is **inside** the `define-record`/`define-type` form, so it needs
**no new `Kind`**: the existing `Kind::Type` splice key `(name, Type)` already
covers it. `C-c C-c` on
`(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])` replaces the
single type form; the compiler re-desugars and re-synthesizes `CoordEq` /
`CoordOrd` / `CoordShow` as part of the same atomic elaboration. The synthesized
forms are not themselves file-top-level splice keys (they are not in source), so
no free-standing `CoordOrd` is ever appended. Standalone
`(define-struct CoordOrd (derive Ord Coord))` forms are ordinary `Kind::Struct`
splice keys the user edits directly.

### 7.3 Cache and `InterfaceHash` (`fast-recheck-contract.md`)

- **`InterfaceHash`** already covers the module namespace via its static-module
  surface component (component #5). Derived structures/functors are top-level
  module forms in that surface, so their normalized signatures, canonical
  aliases, and functor templates participate in the fingerprint. Editing a
  field of `Coord` changes the nominal layout (a `TypeId` input, component #3),
  which busts `InterfaceHash` and re-derives `CoordEq`/`CoordOrd`/`CoordShow`
  transitively.
- **Single-SCC delta.** A `define-record`/`define-type` `:derive` edit changes a
  **type** form, which is outside the SCC-delta eligibility predicate (§3.2 of
  `fast-recheck-contract.md`); the compiler therefore **falls back** cleanly to
  full `compile_project`. Conversely, a function-body edit that *uses*
  `(show …)`/`(sort …)`/`(do …)` remains a plain value-body edit: the elaborator
  expands to ordinary Core with an unchanged scheme and exact minimal deps, so
  `compile-scc-delta` + `verify_delta` handle it exactly like any other body edit
  with **no** new delta-eligibility condition.

---

## 8. Extension hook specification (follow-up only, not implemented in V1)

For a later slice, and **only** when cleanly isolated from the frozen seed, the
compiler may admit `define-deriver` and `define-elaborator` forms. Their contract
is sketched here to fix the boundary, not to claim implementation:

- A `define-deriver` / `define-elaborator` body is a pure, total function from a
  normalized input record (the type declaration / the operand `(CoreType,
  CheckedExpr)` and lexical environment) to a normalized output (an AST fragment
  or Core fragment). It runs in **`SandboxHostIo`** (`src/vm/host_io.rs`), which
  traps all host capabilities with `"host I/O is disabled in sandboxed
  evaluation"`, under a cooperative **fuel budget** and the `interrupt` signal.
- It must not observe non-deterministic state; output identity is content-
  addressed, so caching and `InterfaceHash` remain sound.
- It may never alter `src/core/ir.rs`, `src/core/verify.rs`, `src/vm/`, or the
  seed. This hook is out of scope for Phase 1b V1.

---

## 9. Conformance matrix

All cases use the self-hosted compiler, then unchanged Core verification.
Negative cases assert the stated diagnostic substring **and** the exact half-open
byte `Span` `(file, start, end)`; a quoted source slice identifies the exact
occurrence, with offsets computed from it, not a hardcoded token index (per
`modules-contract.md` §9 and `testing.md`). Related locations do not replace the
primary span.

### 9.1 Positive cases

| ID | Concrete case and required result |
| --- | --- |
| **EL-P1** | `(define-record Coord :derive [Eq Ord Show] [x : Int] [y : Int])`. `CoordEq.eq? (Coord 1 2) (Coord 1 2)` → `true`, `(Coord 1 2)` vs `(Coord 1 3)` → `false`; `CoordOrd.compare (Coord 1 2) (Coord 2 0)` → `ord.Lt`; `CoordShow.show (Coord 1 2)` → `"(Coord 1 2)"`. Emitted Core verifies; structures have exact minimal deps. |
| **EL-P2** | `(define-type (Tree a) :derive [Eq Ord Show] Leaf (Branch a (Tree a) (Tree a)))`. `TreeEq`/`TreeOrd`/`TreeShow` are functors; `(TreeOrd IntOrd).compare (Branch 1 Leaf Leaf) (Branch 1 Leaf (Branch 2 Leaf Leaf))` → `ord.Lt`; `(TreeShow IntShow).show (Branch 1 Leaf Leaf)` → `"(Branch 1 Leaf Leaf)"`; recursion terminates (no infinite `resolve-struct`). |
| **EL-P3** | Import `span.Span`; `(define-struct SpanShow (derive Show span.Span))` derives on an **imported** type; `SpanShow.show` renders a span. `Eq`/`Ord` work on imported nominal types identically. |
| **EL-P4** | `resolve-struct(Ord, Tree (Pair Int String))` yields the canonical applicative `(TreeOrd (PairOrd IntOrd StrOrd))`; one shared fragment, stable across aliases and requester order (per `modules-contract.md` §5/§6.2). |
| **EL-P5** | `(decl f : Int -> String)` `(define (f x) (show x))` → `"42"`; `(show (Some 1))` → `"(Some 1)"`; `(show [1 2 3])` → `"[1 2 3]"` via `OptionShow IntShow`/`VecShow IntShow`. |
| **EL-P6** | `(eq? (Some 1) (Some 1))` → `true`; `(eq? [1 2] [1 3])` → `false`; `(eq? (Coord 1 2) (Coord 1 2))` → `true` via `CoordEq`. |
| **EL-P7** | `(compare 1 2)` → `ord.Lt`; `(compare "a" "b")` → `ord.Lt`; `(compare (Coord 1 2) (Coord 1 3))` → `ord.Lt`. |
| **EL-P8** | `(sort [3 1 2])` → `[1 2 3]`; `(sort ["b" "a"])` → `["a" "b"]`; `(sort (sort [3 1 2]))` nested, still `[1 2 3]`. |
| **EL-P9** | Unified `do` across `Option` (`(do [x (Some 1)] (Some (+ x 1)))` → `(Some 2)`), `Result String Int` (`(do [x (Ok 1)] (Ok (+ x 1)))` → `(Ok 2)`, error type `String` preserved across steps), `parse.Parser` (`(do [d parse.int] (parse.pure (+ d 1)))` parses `"2"` → `Ok 3`), and a custom `Bind` structure for a user `define-type` via `resolve-struct`. |
| **EL-P10** | `CheckedExpr` single-inference linear scaling: a 20-deep `(show (sort (do … (show (sort (do …))))))` (and a 20-binding `do`) compiles with inference work linear in nesting depth (no exponential re-check); a timing guard asserts the elaborator does not re-infer any operand subtree. |
| **EL-P11** | Live `C-c C-c` edits a field of `Coord` (`[y : Int]` → `[y : String]`): one atomic `Kind::Type` splice; `CoordEq`/`CoordOrd`/`CoordShow` re-derive; retained roots that become incompatible yield the existing `NeedsRepair`/`LiveValueObstacle` protocol; `CoordShow.show` renders the new field type. |
| **EL-P12** | `fmt --check` is idempotent on all §7.1 forms; the Stage 0 → 1 → 2 → 3 bootstrap fixed point is **byte-identical** (derivers/elaborators never appear in seed/bootstrap sources); legacy non-module `TypeId`s unchanged. |

### 9.2 Negative cases

| ID | Input/edit | Required diagnostic substring; primary source slice |
| --- | --- | --- |
| **EL-N1** | `(define-struct Bad (derive Show OpaqueIntMap))` where `OpaqueIntMap` is a `:seal` view hiding the ADT. | `"cannot derive for opaque type"`; the `TypePath` `OpaqueIntMap`. |
| **EL-N2** | `:derive [Eq Ord Show Foo]` (unknown deriver). | `"unknown deriver"`; the `Foo` token inside `:derive […]`. |
| **EL-N3** | `(define-struct Bad (derive Ord Tree))` (parameterized type under `define-struct`) and `(define-functor Bad (derive Ord Coord))` (monomorphic under `define-functor`). | `"deriver arity mismatch"`; the `TypePath` in each offending `(derive …)` form. |
| **EL-N4** | `(define-record Coord :derive [Ord Ord] …)` or a generated name colliding with an existing top-level form. | `"duplicate derived name"` at the second `Ord` token; colliding generated names additionally report `"duplicate module name"` at the generated header. |
| **EL-N5** | A field type with no in-scope instance, e.g. a user `define-type` with no derived/defined `Eq` and `:derive [Eq]`. | `"no in-scope structure matching Eq for <Type>"`; the field-type span. |
| **EL-N6** | `(sort xs)` with both `IntOrd` and a user `RevIntOrd` in scope at the same level. | `"ambiguous structure matching Ord for Int"` at the `sort` operand span; two secondary notes pointing at `IntOrd` and `RevIntOrd`. |
| **EL-N7** | `(fn [x] (show x))` with no annotation on `x`. | `"cannot resolve Show: type is not yet known"` at the `show` call span, suggesting an annotation or `:with`. |
| **EL-N8** | `(do [x (make-m)] …)` where `make-m`'s result type is an unsolved metavariable and no `expected-type` is available. | `"cannot resolve do: monadic type is not yet known"`; the `do` span. |
| **EL-N9** | `(do [x (Some 1) y (Ok 2)] …)` mixing `Option` and `Result`. | `type mismatch`; the offending RHS `(Ok 2)` span (mixed monad heads). |
| **EL-N10** | `(do :with IntOrd [x (Some 1)] …)` (`:with` structure not matching `Bind`). | `":with structure does not match Bind"` (or the existing match-signature detail); the `:with` structure path `IntOrd`. |
| **EL-N11** | `(do [x] body …)` (odd binding vector). | `"unmatched do binding"`; the trailing `x` binding element. |
| **EL-N12** | A mutually-recursive type/functor setup whose `resolve-struct` obligation exceeds depth 16 (or cycles). | `"structure resolution depth exceeded"`; the offending type reference span. |
| **EL-N13** | Two mutually recursive ADTs each request `:derive [Eq]` and their generated structures depend on each other. | `"cyclic module dependency"` at the second `:derive [Eq]`. Direct recursion within one derived structure still uses its local method. |

---

## 10. Implementation swarm plan (file-disjoint slices)

| Slice | Files (primary) | Deliverable & acceptance gate | Non-goals |
| --- | --- | --- | --- |
| **1A** `phase1b-syntax-fmt` | `compiler/gneiss/compiler/ast.gneiss`, `parser.gneiss`, `tools/gneiss/fmt.gneiss` + parse/format tests | Reserve `derive`/`show`/`eq?`/`compare`/`sort`/`do`; parse `:derive […]`, `(derive …)`, `(do …)`; `ExprChecked` AST variant; formatter goldens; EL-P12 format portion. | No elaboration, no `resolve-struct`, no Core changes. |
| **1B** `phase1b-builtin-instances` | `compiler/gneiss/compiler/modules.gneiss` (ambient environment), new `resolve_struct.gneiss` + unit/scaling tests | Ambient `Eq`/`Ord`/`Show`/`Bind` signatures and primitive/functor instances; recursive lexical `resolve-struct` with depth bound and full diagnostics; EL-P4, EL-N5/N6/N12. | No source-level deriver/elaborator surface; no `infer.gneiss` changes. |
| **2A** `phase1b-boundary1-derive` | `modules.gneiss`, new `derive.gneiss` + `InterfaceHash`/live tests | `(derive …)` and `:derive […]` elaboration (monomorphic/parameterized/recursive/imported), canonical derivation, `InterfaceHash` + `C-c C-c` re-derivation; EL-P1–P3, EL-P11, EL-N1–N4. | No Boundary-2 elaborators. |
| **2B** `phase1b-boundary2-elaborators` | `infer.gneiss`, new `elaborators.gneiss` + linear-scaling tests | `CheckedExpr` placeholders; `show`/`eq?`/`compare`/`sort`/unified `do` across `Option`/`Result`/`Parser`/custom `Bind`; EL-P5–P10, EL-N7–N11. | No Boundary-1 changes. |

**File-disjointness notes.** 1A and 1B are disjoint. 2A shares
`modules.gneiss` with 1B (1B's ambient environment must precede 2A for that
file). 2B touches only `infer.gneiss` plus its own module; it composes with 1B's
`resolve-struct` and with 2A's derived structures (a derived `CoordOrd` is an
ordinary structure that `(sort …)`/`(compare …)` resolve lexically). All four
slices leave `src/core/`, `src/vm/`, `formal/`, and the seed untouched.

---

## 11. Verification requirements

Before any slice is considered complete:

1. `cargo test` and `cargo clippy --all-targets -- -D warnings` pass.
2. Every negative case asserts the exact diagnostic substring **and** the exact
   offending `Span` (or source slice), never a bare `.is_err()`.
3. Per-test elapsed times are inspected; any single test >2 s debug / >0.25 s
   release must be profiled or explicitly justified. EL-P10's linear-scaling
   guard is asserted structurally (operand inference count), not only by timing.
4. No `vec-slice`/`vec-concat`/`str-slice-bytes` in loops or recursion, no
   repeated subtree traversals, no per-call constant allocations, no duplicated
   large branches — the VM cost model of `AGENTS.md` applies to all new Gneiss.
   `resolve-struct` uses ordered maps and a single work stack; derivers emit
   field comparisons once per field, never re-scanning the constructor list.
5. The Stage 0 → 1 → 2 → 3 bootstrap fixed point remains byte-identical; the
   ambient instances and derivers/elaborators never appear in seed/bootstrap
   sources, and legacy non-module `TypeId`s are unchanged.
