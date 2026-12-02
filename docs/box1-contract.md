# Box 1 Contract: Syntactic Keywords, Ergonomics, and Hygienic `syntax-rules` Macros

This contract specifies **Box 1** — the first post-Stage-0 language & stdlib milestone implemented **entirely in the self-hosted Gneiss toolchain** (`stdlib/`, `tools/`, `compiler/gneiss/compiler/`), with **zero changes** to the frozen Stage 0 Rust front end (`src/syntax/`, `src/resolve.rs`, `src/types/`), Core IR (`src/core/`), bytecode VM (`src/vm/`), or Lean 4 formalization (`formal/`).

---

## 0. Non-Negotiable Constraints

1. **Frozen Stage 0 Rust Seed:** Do **not** add new language features to `src/syntax/`, `src/resolve.rs`, or `src/types/`.
2. **Bootstrap Compatibility (`tests/bootstrap.rs`):** Every module in `compiler/gneiss/compiler/*.gneiss`, `tools/gneiss/*.gneiss`, and core `stdlib/gneiss/*.gneiss` imported by the compiler **must remain written in the Stage 0 Gneiss subset** so Stage 0 (Rust seed) → Stage 1 → Stage 2 → Stage 3 remains byte-identical.
   - `stdlib/gneiss/macros.gneiss`, user modules, and future Stage 7 `harness/` modules are compiled by the self-hosted compiler and may freely use all Box 1 features.
3. **Zero Core IR / VM / Lean Churn:** Every Box 1 surface feature (`:keyword` delimiters, guards, `or`-patterns, parameter destructuring, module re-exports, `define-syntax`/`syntax-rules`) compiles down to unchanged Stage 0 `CoreProgram` IR verified by `src/core/verify.rs`.
4. **Syntax-Extension-Proof Rust Header/Splice Scanning:** CLI file discovery (`src/main.rs`), live header scanning (`src/live/mod.rs`), form splicing (`src/live/splice.rs`), and recovery analysis (`src/live/analysis.rs`) must **not** reject Box 1 tokens (`:keyword`, `...`) or `define-syntax` forms; they use a small generic balanced S-expr form scanner rather than the Stage 0 semantic lexer.

---

## 1. Lexical Extensions (`tools/gneiss/reader.gneiss`)

### 1.1 Syntactic Keyword Tokens (`:name`)
- **Syntax:** `:` followed immediately by a lowercase keyword body:
  - First char after `:` must be ASCII lowercase `a`–`z`.
  - Subsequent chars must be ASCII lowercase `a`–`z`, uppercase `A`–`Z`, digits `0`–`9`, `-`, `_`, `?`, `!`.
  - No dots (`.`), no operators, no empty body (`:` alone remains `CstAtom ":"` / `SexpAtom ":"` for type annotations).
  - Invalid colon-prefixed tokens (`:Foo`, `:123`, `::`, `:a.b`, `:a+b`) are lex errors with reason `"invalid keyword"` spanning the full token.
- **CST / Sexp Representation (`tools/gneiss/reader.gneiss`):**
  - Add `(CstKeyword String)` to `CstKind` and `(SexpKeyword String)` to `SexpKind`, storing the name **without** the leading `:` (e.g., `:when` → `CstKeyword "when"` / `SexpKeyword "when"`).
  - `tools/gneiss/fmt.gneiss` prints `(CstKeyword name)` as `":"` concatenated with `name`.
- **Static Semantics:** `:keyword` is strictly a **compile-time / macro-time syntactic delimiter**, never a runtime value. Appearing in an expression, pattern binder, or type position outside a construct/macro that explicitly matches it is a compile error (`"unexpected keyword"`) spanning the keyword token.

### 1.2 Ellipsis Token (`...`)
- `...` is accepted by `tools/gneiss/reader.gneiss` as `CstAtom "..."` / `SexpAtom "..."` (reserved alongside `_`, `:`, `->`).
- Outside `syntax-rules` patterns and templates, `...` is rejected by `compiler/gneiss/compiler/parser.gneiss` (`"unexpected ellipsis"` or `"invalid identifier"` at its exact span).

---

## 2. Stdlib Short-Circuit & Error-Aware Traversals (`1A-stdlib-traversals`)

All additions stay strictly within Stage 0 Gneiss and follow the VM cost model (no $O(N^2)$ slicing/concatenation in loops, no per-call constant allocations).

### 2.1 `stdlib/gneiss/vec.gneiss`
- Export `FoldStep` ADT:
  ```gneiss
  (define-type (FoldStep a)
    (Continue a)
    (Done a))
  ```
- Export and implement:
  - `fold-until : (b -> a -> FoldStep b) -> b -> [a] -> b` — left-to-right index loop; returns `acc` immediately on `(Done acc)`, or final `acc` after last element.
  - `fold-result : (b -> a -> Result e b) -> b -> [a] -> Result e b` — left-to-right error-aware fold; short-circuits on first `Err`.
  - `traverse-result : (a -> Result e b) -> [a] -> Result e [b]` — maps left-to-right into a `VecBuilder`, short-circuiting on first `Err`.
  - `traverse-option : (a -> Option b) -> [a] -> Option [b]` — maps left-to-right into a `VecBuilder`, short-circuiting on first `None`.
  - `fold-windows : Int -> (b -> [a] -> Int -> Int -> b) -> b -> [a] -> b` — zero-copy sliding-window fold invoking `(f acc xs start (+ start size))` for `start = 0 ..= (len - size)`; returns `initial` unchanged when `size <= 0` or `size > len`.
  - `fold-rev-indexed : (b -> Int -> a -> b) -> b -> [a] -> b` — right-to-left fold passing `(acc index elem)` for `index = (len - 1)` down to `0` without allocating a reversed copy.

### 2.2 `stdlib/gneiss/str.gneiss`
- Export and implement:
  - `fold-bytes-until : (b -> Int -> Int -> vec.FoldStep b) -> b -> String -> b` — left-to-right raw byte fold passing `(acc byte-index byte-val)`, stopping immediately on `(vec.Done acc)`.

### 2.3 `stdlib/gneiss/int-set.gneiss`, `stdlib/gneiss/str-set.gneiss`, `stdlib/gneiss/set.gneiss`
- `is-subset?` must short-circuit on the first element of `candidate` absent from `superset`:
  - `int-set` and `str-set`: use `vec.fold-until` over `(map.keys members)` (after the `len` guard).
  - `set`: short-circuit directly over the underlying `map.Map` (or `vec.fold-until` over keys) without evaluating remaining elements once a mismatch is found.

---

## 3. Hygienic `Syntax` Objects & `syntax-rules` Expander (`1B-syntax-expander`)

### 3.1 `compiler/gneiss/compiler/syntax.gneiss` (Stage 0 Gneiss)
Racket-style set-of-scopes syntax representation:
- `ScopeSet`: `IntMap Bool` (or `int-set.IntSet` — deterministic, $O(\log k)$ membership/union/toggle/subset).
- `Origin`:
  ```gneiss
  (define-record Origin
    [call-span : span.Span]
    [macro-name : String]
    [template-span : span.Span])
  ```
- `SyntaxKind` & `Syntax`:
  ```gneiss
  (define-type SyntaxKind
    (SynAtom String ScopeSet)
    (SynKeyword String)
    (SynLit reader.Literal)
    (SynList reader.Delimiter [Syntax]))

  (define-record Syntax
    [kind : SyntaxKind]
    [span : span.Span]
    [origin : [Origin]])
  ```
- Required operations:
  - `empty-scopes : ScopeSet`
  - `scopes-add : Int -> ScopeSet -> ScopeSet`
  - `scopes-flip : Int -> ScopeSet -> ScopeSet`
  - `scopes-subset? : ScopeSet -> ScopeSet -> Bool`
  - `scopes-eq? : ScopeSet -> ScopeSet -> Bool`
  - `from-sexp : reader.Sexp -> Syntax`
  - `to-sexp : Syntax -> reader.Sexp` (strips scopes/origins cleanly for diagnostics & tests)
  - `add-scope : Int -> Syntax -> Syntax`
  - `flip-scope : Int -> Syntax -> Syntax`
  - `stamp-origin : Origin -> Syntax -> Syntax` (prepends innermost `Origin` to node and its newly transcribed children)
  - `resolve-binding : ScopeSet -> [Pair ScopeSet a] -> Option a` (maximal-subset resolution: selects the unique candidate whose scope set is a subset of `use-scopes` with strictly maximal cardinality; returns `None` if no subset matches or if two maximal candidates tie).

### 3.2 `compiler/gneiss/compiler/expand.gneiss` (Stage 0 Gneiss)
Step-wise declarative hygienic `syntax-rules` expander designed so future procedural/typed macros can call `expand-head` incrementally.

#### Surface Syntax of `define-syntax`
```ebnf
SyntaxDef  ::= "(" "define-syntax" LIdent SyntaxRules ")"
SyntaxRules ::= "(" "syntax-rules" "[" LitItem* "]" SyntaxClause+ ")"
LitItem    ::= LIdent | UIdent | Keyword
SyntaxClause ::= "[" "(" Pattern* ")" Template "]"
```
- `define-syntax` is top-level only in Box 1 (same scope tier as `define-type`).
- The first element of each clause pattern must be `_` or the macro's name (Scheme R7RS convention; ignored during matching of arguments).
- **Pattern rules:**
  - `_`: matches any single `Syntax` node without binding.
  - `Keyword` (`:foo`): **always** matches that exact `SynKeyword` literally (whether or not listed in `[LitItem*]`).
  - Atom listed in `[LitItem*]`: matches only a `SynAtom` with the same name (and compatible hygiene scopes — unbound or bound identically to definition site).
  - Any other `SynAtom`: pattern variable at current ellipsis depth. Duplicate pattern variable in the same clause pattern is a static error (`"duplicate pattern variable in syntax-rules"`).
  - `SynLit`: matches equal literal.
  - `SynList delim pats`: matches a `SynList` with the **same** delimiter (`Paren` vs `Bracket`).
  - Ellipsis `...`: `(prefix ... rep ... suffix ...)` matches zero or more occurrences of `rep` followed by `suffix` (at most one `...` per list level; `...` without a preceding element or multiple `...` in the same list level is a static error `"invalid ellipsis in syntax-rules pattern"`).
  - Nested ellipses (`([test body ...] ...)`) are supported to arbitrary depth.
- **Template rules:**
  - Pattern variables substitute matched syntax at their exact depth; using a depth-$k$ pattern variable at template depth $\neq k$ is a static error (`"pattern variable ellipsis depth mismatch"`).
  - `tmpl ...` repeats `tmpl` over all pattern variables of depth $\ge$ current depth appearing inside `tmpl`:
    - Must contain at least one pattern variable of the active ellipsis depth (otherwise `"ellipsis template contains no repeated pattern variables"`).
    - If multiple repeated pattern variables appear in the same `tmpl ...`, their repetition lengths must match (otherwise expansion error `"mismatched ellipsis repetition lengths"` at the call span).
  - Delimiter kinds (`Paren` vs `Bracket`) are preserved verbatim.
- **Hygiene (Racket Intro-Scope Flip):**
  - Each macro invocation allocates a fresh `intro-scope : Int`.
  - Flip `intro-scope` onto the call syntax before pattern matching.
  - Transcribe the matched template (recording `Origin (call-span, macro-name, template-span)` on introduced nodes and preserving caller spans/origins on substituted pattern arguments).
  - Flip `intro-scope` onto the entire transcribed result (canceling `intro-scope` on caller-supplied subforms while leaving `intro-scope` on every macro-introduced identifier!).
  - Every `MacroDef` records its `def-module` (and `def-scope`) so free identifiers introduced by a macro resolve in the macro's **definition-site** module environment, never accidentally captured by bindings at the call site.
- **Budgets & Diagnostics:**
  - `MAX_EXPANSION_DEPTH = 256`
  - `MAX_EXPANSION_STEPS = 100000`
  - Exceeding either returns a diagnostic (`"macro expansion depth limit exceeded"` / `"macro expansion step limit exceeded"`) spanning the outermost call site with the macro expansion origin chain.
- **Prelude Macros:**
  - `expand.gneiss` exposes `prelude-macros : MacroEnv` containing the compiled `MacroDef`s for `cond`, `when`, `unless`, `let-ok`, `let-some`, `and*`, `or*` (matching `stdlib/gneiss/macros.gneiss`), so they work out of the box even in single-file in-memory compilations without filesystem access. Any local binder, local `define`, explicit import, or module `define-syntax` shadows prelude macros cleanly.

### 3.3 `stdlib/gneiss/macros.gneiss`
Defines and exports:
- `cond` (with `:else` clause: `[(cond [:else body ...]) (let [] body ...)]`, `[(cond [test body ...] rest ...) (if test (let [] body ...) (cond rest ...))]`)
- `when` (`[(when test body ...) (if test (let [] body ...) ())]`)
- `unless` (`[(unless test body ...) (if test () (let [] body ...))]`)
- `let-ok` (`[(let-ok [] body ...) (let [] body ...)]`, `[(let-ok [pat expr rest ...] body ...) (match expr [(Ok pat) (let-ok [rest ...] body ...)] [(Err err) (Err err)])]`)
- `let-some` (`[(let-some [] body ...) (let [] body ...)]`, `[(let-some [pat expr rest ...] body ...) (match expr [(Some pat) (let-some [rest ...] body ...)] [None None])]`)
- `and*` (`[(and*) true]`, `[(and* a) a]`, `[(and* a b rest ...) (and a (and* b rest ...))]`)
- `or*` (`[(or*) false]`, `[(or* a) a]`, `[(or* a b rest ...) (or a (or* b rest ...))]`)

---

## 4. Front-End Ergonomics & Macro Integration (`1C-compiler-ergonomics-and-macros`)

All implemented in `compiler/gneiss/compiler/*` (and formatted/highlighted in `tools/gneiss/fmt.gneiss` + `emacs/gneiss-mode.el`).

### 4.1 Irrefutable Parameter Destructuring (`fn` and `define`)
- `Param` accepts any `LetPat` (including nested single-constructor ADTs/records and optional type annotations):
  ```ebnf
  Param  ::= LetPat | "[" LetPat ":" Type "]"
  LetPat ::= LIdent | "_" | "[" LIdent ":" Type "]" | "(" QualUIdent LetPat+ ")"
  ```
- Examples:
  - `(fn [(Pair a b)] (+ a b))`
  - `(define (dist (Point x1 y1) (Point x2 y2)) ...)`
  - `(fn [[(Pair a b) : Pair Int Int]] (+ a b))`
- **Semantics:**
  - Only single-constructor (irrefutable) ADTs/records are permitted; multi-constructor ADTs report `"refutable pattern in parameter"` (directing user to `match` or `define-fn`) spanning the constructor pattern.
  - Lowered via single-`Match` / linear destructuring per parameter (no nested cubic blowup).
  - Parameter spans & names continue to work cleanly in `service.gneiss` metadata (Eldoc / `type-at`).

### 4.2 Module Re-Exports
- Extend `(export ...)` grammar:
  ```ebnf
  Export     ::= "(" "export" ExportSpec* ")"
  ExportSpec ::= LIdent | UIdent | "[" ":from" ModPath ExportItem+ "]"
  ExportItem ::= LIdent | UIdent
  ```
- `(export item ...)` exports **both** locally defined items AND items imported unqualified via `(import mod [item ...])` (values, types, records with constructor+accessors, and macros).
- `(export [:from mod item ...])` re-exports named items directly from an imported module `mod` (using `mod`'s module path or alias) without requiring them to be imported unqualified into the module's local scope.
- **Invariants:**
  - Re-exporting preserves the **exact original `DefId` / `TypeId` / record bundle / `MacroDef`** — no wrapper functions, no duplicated `TypeId`s!
  - Re-exporting an unknown item, unimported module, or duplicate/conflicting export name is a static compile error spanning the offending export item.

### 4.3 Pattern Guards (`:when`)
- Extend `MatchClause` and `FnClause`:
  ```ebnf
  MatchClause ::= "[" Pat (":when" Expr)? Body "]"
  FnClause    ::= "[" "(" Pat+ ")" (":when" Expr)? Body "]"
  ```
- **Static Semantics:**
  - Guard `Expr` is type-checked in the environment extended with all binders introduced by `Pat` / `Pat+`, and must unify with `Bool` (type error spans the guard `Expr`).
  - **Exhaustiveness:** A guarded clause does **not** cover any cases in the remaining pattern matrix (since the guard may evaluate to `false` at runtime). A `match` or `define-fn` whose only covering clauses are guarded is **non-exhaustive** and reports the missing witness!
  - **Reachability:** A clause (guarded or unguarded) appearing after earlier **unguarded** clauses that already cover its pattern is **unreachable** and reported as an error spanning the clause.
- **Dynamic Semantics & Core Lowering:**
  - The scrutinee is evaluated **once**.
  - When a guarded clause's pattern matches, its guard expression is evaluated. If `true`, the clause body executes; if `false`, evaluation falls through to the remaining clauses in source order.
  - Core IR lowering must keep output size **linear** (never exponentially duplicating subsequent clauses across guard failures — bind shared fallthrough continuations `(fn [_] ...)` when a guard branches over multiple remaining clauses).

### 4.4 `or`-Patterns
- Extend `Pat` (in `match` and `define-fn` only — **not** in `LetPat` / `Param`):
  ```ebnf
  Pat ::= ... | "(" "or" Pat Pat+ ")"
  ```
- **Static Semantics:**
  - Requires at least two sub-patterns (0 or 1 sub-pattern is a parse error `"or-pattern requires at least two alternatives"`).
  - Every alternative in an `or`-pattern must bind the **exact same set of local variable names** (duplicate binder within a single alternative remains an error; missing/extra binder between alternatives is a static error `"or-pattern alternatives must bind the same variables"` spanning the mismatching alternative).
  - Corresponding binders across alternatives must unify to the same type.
  - Nested `or`-patterns (e.g., `(Pair (or 0 1) (or (Some x) (Some x)))` or `(or (Left x) (Right x))`) are fully supported.
- **Dynamic Semantics & Core Lowering:**
  - Alternatives are tried left-to-right; the first matching alternative binds the pattern variables and runs the optional `:when` guard and clause body.
  - Lowering binds the clause's (guard +) body once as a shared join function over its bound variables so the body is **never duplicated** in Core IR, keeping Core size linear.
  - Exhaustiveness and reachability treat all alternatives as contributing to coverage (and detect redundant alternatives/clauses cleanly).

### 4.5 Cross-Module Macros, Hygiene & Error Provenance
- `define-syntax` definitions may be exported and imported (unqualified `(import m [my-mac])`, qualified `(import m as m)` + `(m.my-mac ...)`, and re-exported).
- Hygiene in `resolve.gneiss`:
  - Identifiers originating from macro expansions carry their `ScopeSet` into resolution so macro-introduced binders (`let`, `fn`, `define`, `match`, `define-fn`) never capture caller variables and never get captured by caller bindings.
  - Free identifiers introduced by a macro template resolve in the macro's **definition-site** module scope (including private helpers or imports from that module; in Core IR every top-level `DefId` is globally addressable in `GenTable` once resolved).
  - Local bindings shadow macros of the same name (`(fn [cond] cond)` compiles cleanly without invoking the `cond` macro).
- Error provenance:
  - When a parse/resolve/type diagnostic occurs on a syntax node with non-empty `origin`, attach concise secondary notes (`"in expansion of macro \`<name>\`"`) pointing to the macro call span(s) in `RichDiagnostic`.

---

## 5. Acceptance Cases (Positive & Negative)

### Positive
1. **Stdlib (`1A`):** `vec.fold-until` stops immediately (verified via short-circuit test), `vec.fold-result` / `traverse-result` / `traverse-option` stop on first error/`None`, `vec.fold-windows` visits exact `(start, end)` bounds without copying, `vec.fold-rev-indexed` visits descending indices, `str.fold-bytes-until` stops early, `int-set`/`str-set`/`set` `is-subset?` short-circuits.
2. **Macro Engine (`1B`):** `syntax-rules` with `:keyword` literals, nested `...` ellipses, fixed tail patterns, hygiene (macro `let` binder does not capture caller variable; caller `let` does not capture macro's free reference), and all 7 macros in `stdlib/gneiss/macros.gneiss`.
3. **End-to-End Ergonomics & Macros (`1C`):**
   - Prelude `cond` (`:else`), `when`, `unless`, `let-ok`, `let-some`, `and*`, `or*` work without explicit import AND can be shadowed by local variables (`(fn [cond] cond)`).
   - User-defined cross-module macro (qualified + unqualified + re-exported) with full hygiene and definition-site resolution.
   - Irrefutable destructuring in `fn` and `define` (nested records + `Pair` + annotated params).
   - Module re-exports (both `(export x T)` and `(export [:from m x T])`) preserving nominal `TypeId` equality across modules.
   - Pattern guards (`:when`) in `match` and `define-fn` with fallthrough, scrutinee evaluated once, and guard referencing bound pattern vars.
   - `or`-patterns (top-level and nested, with shared binders, combined with `:when` guard).
   - Live server (`gneiss serve`) `load-module`, `define-form`, and `eval` working on files containing `:when`, `:else`, `define-syntax`, `or`-patterns, and param destructuring.
   - `gneiss fmt --check` idempotently formatting Box 1 syntax.
   - `tests/bootstrap.rs` Stage 0 → 1 → 2 → 3 byte-identical fixed point remains green!

### Negative (Every test asserts diagnostic substring AND exact offending `Span`)
1. Invalid keyword tokens (`:Foo`, `:123`, `::`, `:a.b`) → `"invalid keyword"` at token span.
2. Bare `:foo` in expression/pattern/type position → `"unexpected keyword"` at keyword span.
3. Bare `...` outside `syntax-rules` → parse error at `...` span.
4. Infinite macro recursion → `"macro expansion depth limit exceeded"` or `"macro expansion step limit exceeded"` with call-site span.
5. `syntax-rules` errors: duplicate pattern variable, ellipsis depth mismatch, mismatched repetition lengths, no matching clause.
6. Refutable multi-constructor ADT in `fn`/`define` parameter → `"refutable pattern"` at constructor pattern span.
7. Non-`Bool` `:when` guard expression → type mismatch at guard expression span.
8. Non-exhaustive `match`/`define-fn` where only guarded clauses cover a constructor → non-exhaustive error with missing witness.
9. Unreachable clause after unguarded covering clause (including unreachable guarded clause) → unreachable error at clause span.
10. `or`-pattern with mismatched binder sets or conflicting binder types → static error at offending alternative span.
11. Re-exporting undefined or conflicting symbol → static error at export item span.
