# Gneiss Core Contract (Stage 0 Specification)

This document pins down the Stage 0 contract required before writing the Rust seed:

1. Lexical rules and surface grammar
2. Static semantics (scoping, inference, scoped type variables, recursion, exhaustiveness, nominal records)
3. Dynamic evaluation rules and primitive semantics
4. Module and import rules
5. Explicitly-typed Core IR schema and Rust verifier trust boundary
6. Live-state acceptance scenarios
7. Positive and negative conformance examples

Anything outside this contract (macros, type classes, structural/row-polymorphic records, built-in n-ary tuples, guards, or-patterns, mutable references, concurrency, multi-generation coexistence) is explicitly out of scope for the seed.

---

## 1. Lexical Structure & Surface Grammar

### 1.1 Lexical conventions

- **Whitespace:** spaces, tabs, `\r`, `\n`. Commas are *not* whitespace (reserved/disallowed in seed).
- **Comments:** `;` to end of line. (Block comments `#| ... |#` are optional; not required for Stage 0.)
- **Delimiters:** `(...)` and `[...]`. The reader preserves delimiter kind and attaches byte-offset source spans `(file_id, start, end)` to every syntax node. `{...}` is reserved.
- **Literals:**
  - `Int`: optional leading `-` followed immediately by ASCII digits (`0`, `42`, `-17`), must fit in signed 64-bit two's-complement (`-9223372036854775808` to `9223372036854775807`). Underscore separators (`1_000`) allowed between digits. A `-` not followed immediately by a digit lexes as an operator/identifier.
  - `Bool`: `true`, `false`.
  - `Unit`: `()`.
  - `Char`: `#\a`, `#\space`, `#\newline`, `#\tab`, `#\return`, `#\\`, `#\u{HEX}` (any valid Unicode scalar value). Using `#\...` keeps `'` free for future syntax quotation.
  - `String`:
    - **Single-line / double-quoted:** `"..."` UTF-8 string supporting escapes `\\`, `\"`, `\n`, `\r`, `\t`, `\0`, `\u{HEX}` (raw newlines inside `"..."` remain permitted for backward compatibility).
    - **Multiline / triple-quoted:** `"""..."""` UTF-8 string with closing-delimiter dedent:
      1. Opening `"""` must be followed by optional horizontal whitespace (`' '`, `'\t'`) and a newline (`\n` or `\r\n`), which is discarded (otherwise syntax error `"multiline string opening delimiter must be followed by a newline"` at the opening `"""`).
      2. Raw lines are scanned with `\r\n` normalized to `\n` until a closing line whose leading prefix before `"""` consists solely of `' '` and `'\t'`. The token ends immediately after that closing `"""` so trailing delimiters (`)`, `]`), whitespace, or comments remain in the outer token stream. Unescaped `"""` appearing after non-whitespace on a content line is a syntax error (`"closing \"\"\" must appear on its own line"`). Reaching EOF before a closing line is a syntax error (`"unterminated multiline string"`).
      3. Let `indent` be the exact byte prefix of `' '`/`'\t'` before the closing `"""`. For each content line between the opening newline and closing line: if it starts with `indent`, strip `indent`; otherwise if it contains only `' '` and `'\t'` (including empty lines), normalize it to `""`; otherwise report `"multiline string line has insufficient indentation"` spanning the offending content line.
      4. After stripping `indent`, process standard Gneiss escapes (`\\`, `\"`, `\n`, `\r`, `\t`, `\0`, `\u{HEX}`) on each line; unescaped `"` and `""` are literal. Escape errors span from the offending `\` to the end of the escape. Join decoded content lines with `"\n"` (0 content lines decodes to `""`; the newline immediately preceding the closing delimiter is not part of the value). Both `"..."` and `"""..."""` produce the same `Literal::String` value in `Sexp`, AST, patterns, and Core IR.
- **Identifiers & Casing Rule:**
  - **Uppercase identifier (`UIdent`):** starts with `A`–`Z`, followed by ASCII alphanumerics, `-`, `_`, `?`, `!`. Names **type constructors** and **data constructors** exclusively.
  - **Lowercase identifier (`LIdent`):** starts with `a`–`z` or operator symbols (`+`, `-`, `*`, `/`, `<`, `>`, `=`, `~`, `$`, `&`, `|`, `^`, `%`), followed by ASCII alphanumerics or operator/identifier chars (`-`, `_`, `?`, `!`, `'`, `/`, `<`, `>`, `=`, `+`, `*`). `.` is **not** allowed inside unqualified identifiers. Names **value bindings**, **functions**, **type variables**, and **module segments**.
  - **Module path & qualified identifier:** `.` separates lowercase module path segments (`std.vec`) and qualifies references (`vec.map`, `std.vec.map`, `opt.Some`, `math./`).
  - **Wildcard:** `_` (pattern/parameter position only).
  - **Reserved keywords / punctuation:** `module`, `import`, `as`, `export`, `define-type`, `define-record`, `decl`, `define`, `define-fn`, `fn`, `let`, `if`, `match`, `and`, `or`, `~>`, `:`, `->`, `_`, `true`, `false`.

### 1.2 Module & Top-Level Grammar

```ebnf
Module       ::= "(module" ModPath ")" Import* Export? TopDecl*
ModPath      ::= LIdent ("." LIdent)*

Import       ::= "(import" ModPath ")"
               | "(import" ModPath "as" LIdent ")"
               | "(import" ModPath "[" ImportItem+ "]" ")"
ImportItem   ::= LIdent | UIdent

Export       ::= "(export" ExportItem* ")"
ExportItem   ::= LIdent | UIdent

TopDecl      ::= TypeDecl
               | RecordDecl
               | ValDecl
               | ValDef
               | FnMatchDef

TypeDecl     ::= "(define-type" UIdent CtorDecl+ ")"
               | "(define-type" "(" UIdent LIdent+ ")" CtorDecl+ ")"
CtorDecl     ::= UIdent
               | "(" UIdent TypeAtom+ ")"

RecordDecl   ::= "(define-record" UIdent FieldDecl+ ")"
               | "(define-record" "(" UIdent LIdent+ ")" FieldDecl+ ")"
FieldDecl    ::= "[" LIdent ":" Type "]"

ValDecl      ::= "(decl" LIdent ":" Type ")"

ValDef       ::= "(define" LIdent Expr ")"
               | "(define" "[" LIdent ":" Type "]" Expr ")"
               | "(define" "(" LIdent Param+ ")" Body ")"

FnMatchDef   ::= "(define-fn" LIdent FnClause+ ")"
FnClause     ::= "[" "(" Pat+ ")" Body "]"

Param        ::= LIdent | "_" | "[" LIdent ":" Type "]"
Body         ::= LocalDef* Expr+
LocalDef     ::= ValDecl | ValDef | FnMatchDef
```

### 1.3 Expression Grammar

```ebnf
Expr         ::= Literal
               | QualLIdent
               | QualUIdent                     ; nullary constructor value or curried ctor fn
               | "[" Expr* "]"                  ; vector literal
               | "(" "fn" "[" Param+ "]" Body ")"
               | "(" "let" "[" (LetPat Expr)* "]" Body ")"
               | "(" "if" Expr Expr Expr ")"
               | "(" "and" Expr Expr ")"        ; short-circuiting sugar
               | "(" "or" Expr Expr ")"         ; short-circuiting sugar
               | "(" "match" Expr MatchClause+ ")"
               | "(" "~>" Expr Expr+ ")"        ; left-to-right pipeline
               | "(" ":" Expr Type ")"          ; explicit type ascription
               | "(" Expr Expr+ ")"             ; curried application: (f a b) == ((f a) b)

MatchClause  ::= "[" Pat Body "]"

LetPat       ::= LIdent
               | "_"
               | "[" LIdent ":" Type "]"
               | "(" QualUIdent LetPat+ ")"     ; irrefutable single-constructor destructuring

Pat          ::= "_"
               | LIdent                         ; binds value
               | Literal                        ; Int, Bool, Unit, Char, String
               | QualUIdent                     ; nullary constructor pattern
               | "(" QualUIdent Pat+ ")"        ; applied constructor pattern
```

Notes on syntactic disambiguation:
- `()` is always the `Unit` literal; 0-argument application does not exist in a curried language.
- `(define v [(f x) y])` is unambiguously a value definition initialized to a vector literal; multi-clause patterned functions always use `define-fn`.
- `(define [x : T] expr)` uses brackets for annotated value bindings and never collides with `(define (f x y) ...)`.
- An odd number of forms inside `let [...]` is a parse error pointing at the unmatched binding form.

### 1.4 Type Grammar

```ebnf
Type         ::= TypeApp ("->" Type)?           ; right-associative arrow
TypeApp      ::= TypeAtom+                      ; left-associative application
TypeAtom     ::= LIdent                         ; type variable (e.g. a, b)
               | QualUIdent                     ; type constructor (e.g. Int, Option, Vec)
               | "[" Type "]"                   ; shorthand for (Vec Type)
               | "(" Type ")"                   ; grouping
```

Examples:
- `a -> b -> c` parses as `a -> (b -> c)`.
- `Result Error a -> [b]` parses as `((Result Error) a) -> (Vec b)`.
- `(a -> b) -> [a] -> [b]` parses as `(a -> b) -> ((Vec a) -> (Vec b))`.
- `Option (Vec Int)` parses as `Option (Vec Int)`.

---

## 2. Static Semantics

### 2.1 Scoping & Binding Rules

1. **`let` is sequential (`let*`):**
   - Each binding `[p1 e1 p2 e2 ...]` checks `e1` in the outer environment, checks/generalizes `p1`, and extends the environment for `e2`, and so on.
   - Shadowing an outer or earlier `let` binding is permitted.
   - A `LetPat` constructor pattern `(Ctor p1 ... pn)` is valid **only** if `Ctor`'s ADT has exactly one constructor (irrefutable). Using a multi-constructor ADT in `let` is a static error directing the user to `match`.
2. **Local `define`/`define-fn` groups and top-level module definitions are mutually recursive:**
   - Duplicate names in the same `define` group (or duplicate `decl` for the same name) are static errors.
   - Every `decl` must match a `define` or `define-fn` in the same binding group; an orphaned `decl` is a static error.
   - Dependencies are partitioned into strongly connected components (SCCs) in topological order.
   - Within an SCC of size > 1 or a self-recursive binding:
     - **Function-only cycle rule:** Every definition participating in a cycle must be syntactically a function (`(define (f ...) ...)`, `(define-fn ...)`, or `(define f (fn ...))`). Any non-function value participating in a dependency cycle is a **static compile error** (eliminating runtime uninitialized-read traps).
     - Recursive uses inside the SCC are checked monomorphically (no polymorphic recursion in Stage 0); generalization happens after solving the SCC.
   - Acyclic definitions in the group are processed in topological order and generalized individually.
3. **Mutually recursive type declarations:**
   - Top-level `define-type` and `define-record` declarations within the same module may reference each other mutually (resolved in two passes: collect all type names/arities first, then resolve constructor and field types).
   - Type declarations are top-level only in Stage 0 (no local `define-type` inside function bodies).
4. **Bodies:**
   - A `Body` consists of zero or more local definitions followed by one or more expressions.
   - All expressions before the last must have type `Unit` (or if ignored, must be explicitly discarded via `(let [_ expr] ...)`—strict `Unit` checking catches accidentally dropped pure results).
   - The last expression supplies the body's type and result.

### 2.2 HM Inference & Scoped Type Variables

- Standard rank-1 Hindley–Milner type inference with let-generalization on `let` bindings and after each `define` SCC.
- **Rigid (skolem) scoped type variables:**
  - Any free type variable in a `decl` or `[name : Type]` binding annotation that is *not* already bound in an enclosing scope is implicitly universally quantified for that definition, introduced as a rigid skolem variable over the definition's body (including all local annotations inside it).
  - A rigid variable unifies only with itself (never with a concrete type or another rigid variable), preventing annotated polymorphic functions from silently specializing.
  - Parameter annotations `[x : T]` and expression ascriptions `(: e T)` may reference in-scope rigid type variables; unbound type variables in bare parameter annotations without an enclosing `decl` are rejected (forcing explicit `decl` or binding annotation rather than silent unification).
- **Value restriction (Wright 1995):** Generalization on `let` and `define` bindings requires a **non-expansive** (syntactic value) RHS: `Lit`, `Local`, `Global`, `Ctor`, `Prim`, `Lam`, `VecLit` of non-expansive elements, constructor-spine `App` whose arguments are all non-expansive, `Let` with non-expansive RHS and body, `LetRec` with non-expansive body (every `LetRec` binding is already a `Lam`), `If` with non-expansive condition and branches, or `Case` with non-expansive scrutinee and arm/default bodies. Any other application (such as calling a user function or primitive) is **expansive** and binds monomorphically:
  - In local `let` / local `define` bindings, expansive RHS expressions bind with empty `ty_params`, so their unification variables unify with subsequent uses (or generalize if they escape into an enclosing `Lam`, i.e., eta-expansion).
  - In top-level `define` bindings, expansive RHS expressions bind with empty `ty_params` as module-scoped weak monomorphic types that may unify with later definitions in the same module. Any explicit polymorphic `decl` on an expansive binding, or any top-level expansive definition whose type still contains unquantifiable free type variables at the end of its module, is rejected with `"polymorphic binding requires a non-expansive value"`. (Interactive one-shot REPL `eval` expressions default unresolved monomorphic metavars to `Unit` while still binding with empty `ty_params`.)
  - Both the Rust Core verifier and Lean 4 Core verifier enforce this rule independently on `CoreExpr::Let` and `CoreDef`.

### 2.3 Exhaustiveness, Linearity & Reachability

- **Linear patterns:** Every variable binder in a pattern (`match`, `define-fn`, or `let`) must be distinct; duplicate pattern variables such as `(Pair x x)` are static errors.
- Every `match` and `define-fn` must be exhaustive across the scrutinee types' constructors/domains.
- Literal domains (`Int`, `Char`, `String`) are infinite and require a wildcard or variable catchall. `Bool` is covered by `true` and `false`. `Unit` is covered by `()`.
- Every clause must be reachable; unreachable/redundant clauses are diagnosed as errors (or warnings promoted to errors in strict mode—defaulting to error in Stage 0 keeps tests crisp).
- All clauses in a `define-fn` must have identical arity (>= 1). Type annotations for `define-fn` are written via a separate `decl` rather than inline inside patterns.
- The front end compiles nested patterns into a **flat single-level decision tree** of Core `Case` nodes before emitting Core IR.

### 2.4 Nominal Record Desugaring (`define-record`)

A `RecordDecl` is pure front-end sugar over a single-constructor ADT plus generated accessor and functional-updater functions—introducing **zero** new Core IR or VM constructs:

```scheme
(define-record (Located a)
  [span  : Span]
  [value : a])
```

Desugars to:
1. Single-constructor ADT: `(define-type (Located a) (Located Span a))` (usable with positional construction, `match`, and irrefutable `let` destructuring).
2. Deterministic kebab-case prefix derived from `UIdent`: lowercase the name, inserting `-` before each uppercase letter after index 0 (e.g., `Span` -> `span`, `Located` -> `located`, `TypeEnv` -> `type-env`).
3. For each field `[f : Ti]`:
   - Accessor `<prefix>-<f> : TypeName a ... -> Ti`
   - Data-last functional updater `<prefix>-with-<f> : Ti -> TypeName a ... -> TypeName a ...`
4. Duplicate field names in a `define-record` (or collisions between generated names and explicit definitions in the same module) are static errors.
5. In live updates, modifying a record's fields produces a new incompatible `TypeId`, following the exact same rules as modifying a `define-type`.

---

## 3. Dynamic Semantics & Primitives

### 3.1 Evaluation Order

- **Eager, strict left-to-right:**
  - Application `(f a b)` desugars to `((f a) b)`: evaluate `f`, evaluate `a`, apply `f` to `a` yielding `g`, evaluate `b`, apply `g` to `b`.
  - Vector literal `[e1 e2 ... en]`: evaluate `e1`, then `e2`, ..., then `en`.
  - Pipeline `(~> e0 s1 s2 ... sn)` desugars to:
    ```scheme
    (let [$0 e0
          $f1 s1
          $1 ($f1 $0)
          $f2 s2
          $2 ($f2 $1)]
      ...)
    ```
    preserving strict left-to-right evaluation of initial value and each stage expression before applying it.
  - `(and e1 e2)` desugars to `(if e1 e2 false)`; `(or e1 e2)` desugars to `(if e1 true e2)`.
  - `define-fn`: lowers to nested unary `fn`s collecting all declared arguments without executing any clause body until the final argument is supplied; once saturated, clauses are tested in source order.
- **Proper tail calls:** Tail positions (last expression of a `Body`, `then`/`else` branches of `if`, `match`/`define-fn` clause bodies) must execute in constant stack space.

### 3.2 Program Entrypoint & Initialization Order

- **Entrypoint:** An executable program's entry module defines `main : [String] -> Int`, receiving command-line arguments and returning the process exit code. (Post-bootstrap effect systems may evolve this to `IO Int` / `IO Unit`.)
- **Top-level initialization:** Top-level non-function `define`s evaluate eagerly once before `main` runs, ordered by acyclic module imports first and topological dependency order within each module.

### 3.3 Implicit Stage 0 Prelude & Built-in Primitives

Every module starts with the Stage 0 prelude automatically in scope (value bindings and prelude ADTs `Option`/`Result`/`Pair` are shadowable by explicit imports or local bindings). Built-in primitive type names (`Int`, `Bool`, `Unit`, `Char`, `String`, `Bytes`, `Vec`, `IntMap`, `StrMap`) are reserved and may not be shadowed by local `define-type` or `define-record` declarations. The prelude contains all primitives below plus three canonical stdlib ADTs:

```scheme
(define-type (Option a) None (Some a))
(define-type (Result e a) (Err e) (Ok a))
(define-type (Pair a b) (Pair a b))
```

The [Phase 2 ABI](concurrency-contract.md#language-and-abi) extends this prelude
with reserved opaque type heads, five protected nominal layouts (IDs 4–8 in
declaration order), and 34 primitive schemes including the eight
[host authority operations](concurrency-contract.md#host-authorities).
`Env` helpers use the ordinary `env-<field>` and `env-with-<field>` conventions.
These operations reuse the existing `Fs`, `Net`, `Source`, `Sink`, `Pair`
and `Result` types; no new Core forms or layouts are required.

All arithmetic, bitwise, and equality primitives are **monomorphic**. Overflow on `Int` (including `i64::MIN / -1`), division/modulo by zero, negative or `>= 64` bit shift counts, out-of-bounds indexing or slicing, non-UTF-8 byte slice boundaries, and `panic` abort the current evaluation with a structured runtime trap (never UB).

- **Signed division & modulo:** `/` and `mod` truncate toward zero (matching Rust `/` and `%`).
- **Bitwise operations (two's-complement 64-bit `i64`):** `bit-and`, `bit-or`, `bit-xor : Int -> Int -> Int`; `bit-not : Int -> Int`; `bit-shl`, `bit-shr` (arithmetic sign-extending right shift), `bit-ushr` (logical zero-filling right shift) : `Int -> Int -> Int` in data-last order `(bit-shl count value)`, trapping when `count < 0` or `count >= 64`.
- **Slice bounds:** `vec-slice start end xs` and `str-slice-bytes start end s` take half-open indices (`start` inclusive, `end` exclusive, requiring `0 <= start <= end <= len`), matching `Span` offsets directly. `str-slice-bytes` additionally requires `start` and `end` to fall on UTF-8 character boundaries.

| Category | Primitives & Types |
| --- | --- |
| **Int** (`i64`, trapping overflow) | `+`, `-`, `*`, `/`, `mod` : `Int -> Int -> Int`; `neg` : `Int -> Int`; `bit-and`, `bit-or`, `bit-xor`, `bit-shl`, `bit-shr`, `bit-ushr` : `Int -> Int -> Int`; `bit-not` : `Int -> Int`; `int=`, `int<`, `int<=`, `int>`, `int>=` : `Int -> Int -> Bool`; `int->str` : `Int -> String`; `str->int` : `String -> Option Int` |
| **Bool** | `not` : `Bool -> Bool`; `bool=` : `Bool -> Bool -> Bool` |
| **Char** (Unicode scalar) | `char=` : `Char -> Char -> Bool`; `char<` : `Char -> Char -> Bool`; `char->int` : `Char -> Int`; `int->char` : `Int -> Option Char` |
| **String** (immutable UTF-8) | `str=` : `String -> String -> Bool`; `str<` : `String -> String -> Bool`; `str-concat` : `String -> String -> String`; `str-byte-len` : `String -> Int`; `str-byte-at` : `Int -> String -> Int`; `str-slice-bytes` : `Int -> Int -> String -> String`; `str->chars` : `String -> [Char]`; `chars->str` : `[Char] -> String` |
| **Vec** (`[a]`, data-last) | `vec-len` : `[a] -> Int`; `vec-get` : `Int -> [a] -> a`; `vec-get-opt` : `Int -> [a] -> Option a`; `vec-push` : `a -> [a] -> [a]` (appends to end); `vec-concat` : `[a] -> [a] -> [a]`; `vec-concat-all` : `[[a]] -> [a]` (single-pass concatenation in left-to-right order); `vec-slice` : `Int -> Int -> [a] -> [a]`; `vec-map` : `(a -> b) -> [a] -> [b]`; `vec-filter` : `(a -> Bool) -> [a] -> [a]`; `vec-filter-map` : `(a -> Option b) -> [a] -> [b]`; `vec-any?` : `(a -> Bool) -> [a] -> Bool` (left-to-right, short-circuits on first `true`); `vec-all?` : `(a -> Bool) -> [a] -> Bool` (left-to-right, short-circuits on first `false`); `vec-find` : `(a -> Bool) -> [a] -> Option a` (left-to-right, short-circuits on first match); `vec-fold` : `(b -> a -> b) -> b -> [a] -> b`; `vec-from-fn` : `Int -> (Int -> a) -> [a]` |
| **Bytes** (immutable) | [Phase A §3.1–3.2](archive/phase-a-contract.md#32-primitive-signatures-formalized-first-in-formalgneisscore) specifies the byte primitives, native string scan, binary host I/O, and slice retention policy. `Bytes` has no literal syntax or Core case arms. |
| **Deterministic Maps** | `int-map-empty` : `IntMap v`; `int-map-len` : `IntMap v -> Int` ($O(1)$); `int-map-get` : `Int -> IntMap v -> Option v`; `int-map-insert` : `Int -> v -> IntMap v -> IntMap v`; `int-map-remove` : `Int -> IntMap v -> IntMap v`; `int-map-entries` : `IntMap v -> [Pair Int v]` (sorted ascending by key). Identical set for `StrMap v` (`str-map-*`, sorted lexicographically). |
| **Errors & Debug** | `panic` : `String -> a` |
| **Host I/O (seed)** | `io-read-file` : `String -> Result String String`; `io-write-file` : `String -> String -> Result String Unit`; `io-is-file?` : `String -> Bool`; `io-print` : `String -> Unit`; `io-println` : `String -> Unit`; `io-eprintln` : `String -> Unit`; `io-read-line` : `Unit -> Option String` |

---

## 4. Module & Import Rules

- **File mapping:** One source file per module. Module `(module a.b.c)` maps to `a/b/c.gneiss` relative to configured source roots.
- **Relative module paths:** Paths in `module` and `import` forms must not start with `/`. Absolute module paths are rejected during parsing with `invalid module path` at the path token. For example, `(import std.vec)` is valid; `(import /tmp/example)` is invalid. Entry-file and source-root CLI arguments may still be absolute filesystem paths.
- **Acyclic graph:** Module import cycles are a static compile error in Stage 0.
- **Exports:**
  - If `(export ...)` is present, only listed definitions and types are visible to importers. Exporting an ADT `UIdent` exports the type and all its constructors; exporting a record `UIdent` exports the type, its constructor, and all generated field accessors and updaters.
  - If `(export ...)` is omitted, all top-level definitions and types in the module are exported (convenient for small tests/scripts).
- **Imports:**
  - `(import foo.bar)` binds qualified access `foo.bar.name` (and `foo.bar.Type`).
  - `(import foo.bar as bar)` binds qualified access `bar.name` (and `bar.Type`).
  - `(import foo.bar [baz Span])` brings the listed items into unqualified scope (name collisions are a static error). Naming an ADT or record `UIdent` in an import list imports the same bundle as exporting it: the type, its constructors, and (for records) its generated accessors and updaters.
- **Stable Definition ID:** Canonical `"module.path.name"` (e.g., `std.vec.map`).

---

## 5. Explicitly-Typed Core IR & Rust Trust Boundary

The Core IR is the permanent handoff interface between any front end (Stage 0 Rust seed or Stage 1+ Gneiss compiler) and the Rust execution kernel. It is an explicitly typed, System F-style IR so that the Rust verifier requires **no unification, no constraint solving, no generalization, and no pattern-matrix compilation**.

### 5.1 Core Schema

```rust
// Stable & revision-level identities
struct TypeId(u64);    // SCC-aware content-addressed / revision-distinct ADT identity
struct CtorId { ty: TypeId, tag: u16 }
struct DefId(String);  // Canonical "module.path.name"
struct LocalId(u32);
struct TyVarId(u32);
struct Span { file_id: u32, start: u32, end: u32 }

// Explicit Core Types (prenex rank-1 in Stage 0)
enum CoreType {
    Var(TyVarId),
    Prim(PrimType),                       // Int, Bool, Unit, Char, String, Bytes
    Vec(Box<CoreType>),
    IntMap(Box<CoreType>),
    StrMap(Box<CoreType>),
    Adt(TypeId, Vec<CoreType>),           // Fully applied type constructor
    Fun(Box<CoreType>, Box<CoreType>),    // Unary function A -> B
}

struct TypeScheme {
    vars: Vec<TyVarId>,                   // Universally quantified type params
    body: CoreType,
}

// Core Declarations
struct CoreTypeDecl {
    id: TypeId,
    name: String,
    params: Vec<TyVarId>,
    ctors: Vec<CoreCtorDecl>,
    span: Span,
}

struct CoreCtorDecl {
    id: CtorId,
    name: String,
    fields: Vec<CoreType>,                // May reference enclosing `params`
}

struct CoreDef {
    id: DefId,
    scheme: TypeScheme,                   // `scheme.vars` are scoped over `body`
    body: CoreExpr,                       // Typed against `scheme.body`
    deps: Vec<DepRef>,                    // Declared global & type dependencies
    span: Span,
}

enum DepRef {
    Def { id: DefId, expected_scheme: TypeScheme },
    Type { id: TypeId },
}

// Explicitly-Typed Core Expressions
enum CoreExpr {
    Lit { val: Literal, span: Span },
    Local { id: LocalId, ty_args: Vec<CoreType>, span: Span },
    Global { id: DefId, ty_args: Vec<CoreType>, span: Span },
    Ctor { id: CtorId, ty_args: Vec<CoreType>, span: Span },
    Prim { op: PrimOp, ty_args: Vec<CoreType>, span: Span },

    Lam { param: LocalId, param_ty: CoreType, body: Box<CoreExpr>, span: Span },
    App { func: Box<CoreExpr>, arg: Box<CoreExpr>, span: Span },

    // Polymorphic or monomorphic local binding:
    // binds `id : forall ty_params. val_ty`
    Let {
        id: LocalId,
        ty_params: Vec<TyVarId>,
        val_ty: CoreType,
        rhs: Box<CoreExpr>,
        body: Box<CoreExpr>,
        span: Span,
    },

    // Mutually recursive group: every rhs MUST be a syntactic Lam.
    // `ty_params` are shared across the SCC: monomorphic within RHS bodies,
    // universally quantified for all bindings in `body`.
    LetRec {
        ty_params: Vec<TyVarId>,
        bindings: Vec<CoreRecBinding>,
        body: Box<CoreExpr>,
        span: Span,
    },

    If { cond: Box<CoreExpr>, then_br: Box<CoreExpr>, else_br: Box<CoreExpr>, span: Span },

    // Flat single-level case (decision trees compiled by front end)
    Case {
        scrutinee: Box<CoreExpr>,
        scrutinee_ty: CoreType,
        result_ty: CoreType,
        arms: Vec<CoreCaseArm>,
        default: Option<Box<CoreExpr>>,
        span: Span,
    },

    VecLit { elem_ty: CoreType, elems: Vec<CoreExpr>, span: Span },
}

struct CoreRecBinding {
    id: LocalId,
    ty: CoreType,                         // Must be CoreType::Fun(_, _)
    rhs: CoreExpr,                        // Must be CoreExpr::Lam { .. }
}

enum CoreCaseArm {
    Ctor {
        ctor: CtorId,
        binders: Vec<(LocalId, CoreType)>, // Exact field types after ty_arg substitution
        body: CoreExpr,
    },
    Lit {
        lit: Literal,
        body: CoreExpr,
    },
}
```

### 5.2 Rust Verifier Rules & Guarantees

Before any revision is compiled to bytecode or installed into a generation, the Rust Core Verifier checks:
1. **Well-scopedness & exact minimal dependencies:** Every `LocalId`, `TyVarId`, `DefId`, `TypeId`, and `CtorId` is bound; `CoreDef.deps` contains the **exact minimal set** of referenced `DefId`s (with matching `TypeScheme`) and `TypeId`s (neither missing nor surplus unused dependencies).
2. **Top-level function-only cycles:** Every top-level `CoreDef` belonging to a recursive `DefId` SCC (including self-recursion) must have a syntactic `CoreExpr::Lam` body; cyclic non-function top-level initializers are rejected statically at verification time.
3. **Bounded ingestion & verification depth:** Core S-expr parsing and verification enforce an explicit nesting depth limit (returning a structured diagnostic rather than overflowing the host call stack on deeply nested hostile Core).
4. **Exact type checking (syntax-directed):**
   - `Local`/`Global`/`Ctor`/`Prim` `ty_args` match the arity of the target's `TypeScheme` (empty for monomorphic locals) and substitute cleanly. For a `Ctor` with fields `[F1, ..., Fn]`, its instantiated type is `F1' -> ... -> Fn' -> Adt(ty, ty_args)` (or just `Adt(ty, ty_args)` when nullary).
   - `App(f, a)` requires `f : Fun(A, B)` and `a : A`, yielding `B`.
   - `If(c, t, e)` requires `c : Bool` and `t`, `e` have identical `CoreType`.
   - `Let` checks `rhs` under `ty_params` against `val_ty` (ensuring no `ty_params` escape into the outer environment), requires `rhs` to be non-expansive whenever `ty_params` is non-empty (`"polymorphic binding requires a non-expansive value"`), and checks `body` with `id : forall ty_params. val_ty`. Top-level `CoreDef` enforces the same non-expansiveness rule whenever `scheme.vars` is non-empty.
   - `LetRec` requires every binding's `rhs` to be a syntactic `CoreExpr::Lam` with `CoreType::Fun`, checks all RHS bodies under `ty_params` with every sibling bound monomorphically (taking no `ty_args`), then checks `body` with each binding generalized to `forall ty_params. ty`.
5. **Flat `Case` exhaustiveness & soundness:**
   - For `CoreType::Adt(ty_id, ty_args)`: every `CoreCaseArm::Ctor` belongs to `ty_id`, has no duplicate `CtorId`, and its `binders` match the constructor's substituted field types in count and type. Either every constructor of `ty_id` appears in `arms`, or `default` is `Some(_)`.
   - For `Bool`: either both `true` and `false` appear in `arms`, or `default` is `Some(_)`.
   - For `Unit`: either `()` appears or `default` is `Some(_)`.
   - For `Int`, `Char`, `String`: `default` MUST be `Some(_)`.
   - Every arm body and `default` has type equal to `result_ty`.
6. **Trust boundary scope:**
   - **Guaranteed:** Type safety, constructor tag/field layout safety, closure arity safety, exact minimal dependency metadata, function-only recursive initialization, and generation linkage consistency.
   - **Not guaranteed:** Termination, memory exhaustion bounds, or absence of defined runtime traps (`Int` overflow, division by zero, invalid shift count, `vec-get` out of bounds, `panic`).

### 5.3 Execution, GC & Interchange Architecture (Seed VM)

- **Bytecode VM:** Explicit `Vec<Value>` operand stack + `Vec<CallFrame>` call stack + active `GenRef` (pointer to the current immutable generation table). Tail calls overwrite the current call frame and jump without growing the Rust stack.
- **Heap:** Non-moving arena/slab indexed by `GcId(u32)` with a safe mark-and-sweep collector. Roots are the operand stack, call frames, installed generation tables, pending/shelved candidates, and explicit pins. No `unsafe` pointer provenance is needed, recursive closure cycles collect cleanly, and retaining-path inspection is a direct graph search over the slab.
- **Self-hosting interchange format (Stage 3–4):** Core modules serialize to a canonical S-expression text representation so both the Rust seed and the Gneiss compiler can emit/read Core via the same reader, and Stage 1 vs. Stage 2 artifacts are directly diffable.

---

## 6. Live-State Acceptance Scenarios

These 7 scenarios define the required behavior for Stages 5–6.

| # | Scenario | Setup | Edit / Action | Required Outcome |
| --- | --- | --- | --- | --- |
| 1 | **Stored named function** | `(define [cb : Int -> Int] inc)` stored in a live root; `(cb 1)` returns `2`. | Compatible edit to `inc` (same type `Int -> Int`, now adds 10). | Publication succeeds at next boundary. Evaluating `(cb 1)` in the new generation dispatches through the generation table and returns `11`. |
| 2 | **Partial application** | `(define (add x y) (+ x y))`; live root holds `add5 = (add 5)`. | Compatible edit to `add` (`(+ x (* y 2))`). | Publication succeeds. Existing `add5` remains pinned to the old closure revision (`(add5 3)` still returns `8`); new calls `(add 5 3)` return `11`. (To track updates, user writes `(fn [y] (add 5 y))`.) |
| 3 | **Closure capturing local data** | Live root holds `c = (let [k 10] (fn [y] (helper (+ k y))))`. | (a) Compatible edit to `helper` (`Int -> Int`).<br>(b) Incompatible edit to `helper` (`Int -> String`). | (a) Publication succeeds; `(c 1)` calls new `helper` with captured `k = 10`.<br>(b) Candidate fails check and opens a repair condition naming `c` (and any source callers) as incompatible dependents; installed generation stays untouched. |
| 4 | **Changed function return type** | `f : Int -> Int`, caller `g` uses `(+ (f 1) 1)`, no live closures pin old `f`. | Edit `f` to return `String`. | Candidate fails with structured condition listing `g`. Editing `g` in the same candidate to expect `String` and retrying commits both atomically into `gen + 1`. |
| 5 | **Changed ADT layout** | `(define-type Box (Box Int))`; live root holds `b = (Box 42)`. | Edit `Box` to `(Box Int String)`. | New `Box` gets a distinct `TypeId`. Candidate reports live-state obstacle `b` (retaining old `TypeId`) and any incompatible functions. Initial implementation rejects commit until `b` is replaced/released and affected definitions updated. |
| 6 | **Stale repair action** | Candidate `C1` opens against `gen 5` and returns action token guarded by `gen 5`. Another compatible edit publishes `gen 6`. | User/agent submits repair action from `C1` guarded by `gen 5`. | Kernel rejects action as stale (`expected gen 5, active gen 6`) without mutating state; requires rebase/recheck against `gen 6`. |
| 7 | **Retained old revision** | Live root `r` holds an anonymous closure from `gen 1`. Several updates advance to `gen 4`. | Inspect `r`, then replace/clear `r` and run GC + revision compaction. | Inspection reports `r`'s source span, revision ID, captured values/types, and retaining path from root `r`. Before release, `gen 1`'s code/source snapshot cannot be collected. After release and GC, the old revision and snapshot are reclaimed. |

---

## 7. Conformance Examples (Positive & Negative)

### 7.1 Positive Examples

**P1. Curried evaluation order (left-to-right):**
```scheme
(define (make-adder x)
  (let [_ (io-println (int->str x))]
    (fn [y] (+ x y))))

; Evaluates (make-adder 1) and prints "1" BEFORE evaluating arg2:
((make-adder 1) (let [_ (io-println "2")] 10))
; Output: "1", then "2"; result: 11
```

**P2. Scoped type variables in `decl` + local annotation:**
```scheme
(decl pair-with : a -> [b] -> [Pair a b])
(define (pair-with x ys)
  (define (wrap [y : b]) (Pair x y))
  (vec-map wrap ys))
```

**P3. Sequential `let` with shadowing and irrefutable destructuring:**
```scheme
(define-type (Pair a b) (Pair a b))

(define (swap-and-inc p)
  (let [(Pair a b) p
        a          (+ a 1)]
    (Pair b a)))
```

**P4. Mutually recursive local `define` with tail recursion:**
```scheme
(define (is-even n)
  (define (even? k) (if (int= k 0) true (odd? (- k 1))))
  (define (odd? k)  (if (int= k 0) false (even? (- k 1))))
  (even? n))
; (is-even 1000000) returns true without stack overflow
```

**P5. Exhaustive `define-fn` + pipeline:**
```scheme
(define-fn unwrap-or
  [(fallback None) fallback]
  [(_ (Some v)) v])

(~> [1 2 3]
    (vec-map (fn [x] (* x 2)))
    (vec-fold + 0))
; Result: 12
```

**P6. Nominal `define-record` with accessors, pipeline updaters, and `let` destructuring:**
```scheme
(define-record Span
  [start : Int]
  [end   : Int])

(define (extend-span delta s)
  (~> s
      (span-with-end (+ (span-end s) delta))))

(define (span-len s)
  (let [(Span start end) s]
    (- end start)))
```

### 7.2 Negative Examples (Must Be Rejected Statically)

**N1. Rigid scoped type variable unified with concrete type:**
```scheme
(decl bad-id : a -> a)
(define (bad-id x) (+ x 1))
; Error: cannot unify rigid type variable `a` with `Int`
```

**N2. Non-function recursive value cycle:**
```scheme
(define (bad-cycle _)
  (define x (+ y 1))
  (define y (+ x 1))
  x)
; Error: recursive cycle contains non-function definition `x`
```

**N3. Non-exhaustive `match` / `define-fn`:**
```scheme
(define-fn bad-unwrap
  [((Some x)) x])
; Error: non-exhaustive patterns; missing `None`
```

**N4. Refutable constructor pattern in `let`:**
```scheme
(define (bad-let opt)
  (let [(Some x) opt] x))
; Error: pattern `(Some x)` is refutable; use `match`
```

**N5. Unreachable clause:**
```scheme
(define (bad-order x)
  (match x
    [_ 0]
    [1 1]))
; Error: unreachable match clause `[1 1]`
```

**N6. Discarded non-`Unit` expression in body:**
```scheme
(define (bad-body x)
  (+ x 1)
  x)
; Error: non-final body expression has type `Int`, expected `Unit`
```

**N7. Lowercase constructor / malformed casing:**
```scheme
(define-type (Option a)
  none
  (Some a))
; Error: constructor name `none` must start with an uppercase letter
```

**N8. Non-linear (duplicate) pattern variable:**
```scheme
(define (same-pair? p)
  (match p
    [(Pair x x) true]
    [_ false]))
; Error: duplicate pattern variable `x`
```

**N9. Direct Core Verifier rejection (even if emitted by a buggy compiler):**
- A `CoreExpr::Case` over `Option Int` containing only the `Some` arm and `default: None` must be rejected by the Rust Core Verifier.
- A `CoreExpr::LetRec` whose binding RHS is `CoreExpr::App` instead of `CoreExpr::Lam` must be rejected by the Rust Core Verifier.
