# Gneiss Diagnostics & Interactive UX Contract

This contract defines the structured Elm-style diagnostic model and cohesive interactive developer experience shared across CLI (`gneiss check` / `gneiss run`), the live server wire protocol, and Emacs (`*gneiss-repl*`, `*gneiss-errors*`, `*gneiss-repair*`).

---

## 1. Structured `Diagnostic` Model (`src/diag.rs`)

Every compiler, resolver, parser, lexer, verifier, and runtime diagnostic produces a `Diagnostic`:

```rust
pub struct SecondarySpan {
    pub span: Span,
    pub label: String,
}

pub struct Diagnostic {
    pub span: Span,
    pub title: Option<String>,          // e.g. "TYPE MISMATCH", "UNKNOWN VALUE", "NON-EXHAUSTIVE MATCH"
    pub label: Option<String>,          // short inline caret label, e.g. "expected String, got Int"
    pub message: String,                // crisp 1-line summary (used by REPL, echo area, compact lists)
    pub notes: Vec<SecondarySpan>,      // related source locations (decl, `then` branch, opening `(`)
    pub hint: Option<String>,           // actionable fix ("Did you mean `io-println`?", "Convert with `int->str`")
}
```

### Invariants
- `Diagnostic::new(span, msg)` remains valid and produces a diagnostic with `title: None`, `label: None`, `notes: vec![]`, `hint: None` so existing callers remain ergonomic.
- Builder helpers (`with_title`, `with_label`, `with_note`, `with_hint`) construct rich diagnostics cleanly.
- `message` MUST NEVER contain raw Rust `Debug` type formatting (`Prim(...)`, `Fun(...)`, `Adt(TypeId(...))`, `Var(TyVarId(...))`, `Vec(...)`).
- `Display` keeps backward-compatible one-line rendering when no source table is available, while `render_diagnostic(diag, sources)` renders the full Elm-style block when source files are known:

```text
-- TYPE MISMATCH -------------------------------------- examples/basic.gneiss:28:14

  28 |   (funfunfun x)
     |              ^ expected String, got Int

The 1st argument to `funfunfun` has the wrong type: expected `String`, got `Int`.

  22 | (decl funfunfun : String -> Unit)
     |                   ^^^^^^ `funfunfun` expects `String` here

Hint: Convert an `Int` to a `String` with `int->str`.
```

- Single-file / multi-file source lookup maps `FileId` -> `(path, source)` cleanly (falling back gracefully to `file <id>:<start>..<end>` when a `FileId` is not in the table).

---

## 2. Human-Readable Gneiss Type Formatting

Add one shared Gneiss type printer (`format_core_type(ty, types)` or `src/types/fmt.rs`, reused by `src/types/infer.rs` and `src/live/info.rs`):
- Primitives: `Int`, `Bool`, `Unit`, `Char`, `String`
- Collections: `[T]`, `IntMap T`, `StrMap T`
- Functions: right-associative `a -> b -> c`, parenthesizing arrows on the left: `(a -> b) -> c`
- ADTs: `Option Int`, `Result String Int`, `Pair Int Bool`, parenthesizing applied ADT args when nested (`Option (Option Int)`)
- Type variables: deterministic readable names (`a`, `b`, `c`, ..., `t1`, ...) per formatted diagnostic; rigid type variables preserve their user-written annotation name where available (or `a` with rigid explanation).
- Update `compiler/gneiss/compiler/infer.gneiss` to also render readable Gneiss primitive/type names (`Int`, `Bool`, `Unit`, `Char`, `String`, `[...]`, `... -> ...`) instead of `Prim(...)` so Stage 1 and Stage 3 stay aligned.

---

## 3. Five Targeted Compiler Diagnostic Improvements

### 3.1 Context-Aware Type Mismatches (`src/types/infer.rs`)
Pass an `Expectation` context into `unify`:
- **Function argument (`Arg { callee: Option<String>, index: usize, callee_span: Option<Span> }`):**
  - Title: `"TYPE MISMATCH"`
  - Message: `"The 1st argument to `funfunfun` has the wrong type: expected `String`, got `Int`"` (or `"The 2nd argument to this function..."` for anonymous callees).
  - Label: `"expected `String`, got `Int`"`
  - Smart conversion hints for common scalar pairs:
    - expected `String`, got `Int` -> `"Convert an `Int` to a `String` with `int->str`."`
    - expected `Int`, got `String` -> `"Parse a `String` as an `Int` with `str->int` (returns `Option Int`)."`
    - expected `String`, got `Char` -> `"Convert a `Char` to a `String` with `(chars->str [c])`."`
    - expected `Int`, got `Char` -> `"Convert a `Char` to its scalar value with `char->int`."`
- **Calling a non-function / too many arguments:**
  - Title: `"TOO MANY ARGUMENTS"` (when callee is a function whose arity is exhausted) or `"NOT A FUNCTION"` (when callee is not a function type at all).
  - Message clearly states the callee type or expected argument count vs given count.
- **`if` condition & branches:**
  - Condition: `"The condition of `if` must be `Bool`, got `<actual>`"`.
  - Branches: `"The branches of `if` disagree: `then` has type `<expected>`, `else` has type `<actual>`"` with secondary note on the `then` branch span.
- **`match` scrutinee / patterns / branches:**
  - Branch mismatch: `"Branch <n> of `match` has type `<actual>`, expected `<expected>`"` with secondary note on branch 1.
  - Pattern mismatch: `"Pattern has type `<pat>`, which does not match scrutinee type `<scrut>`"`.
- **`decl` vs `define` mismatch:**
  - `"Definition `<name>` does not match its `decl`: declared `<expected>`, inferred `<actual>`"` with secondary note on the `decl` span.
- **Vector literal element mismatch:**
  - `"Element <n> of vector has type `<actual>`, expected `<expected>`"` with secondary note on element 1.
- **Body sequencing (non-final expression):**
  - `"Non-final expression in body must have type `Unit`, got `<actual>`"` with hint `"Bind its value with `let`, or remove it if unused."`
- **Rigid type variable & occurs check:**
  - Rigid: `"cannot unify rigid type variable `<v>` with `<other>`"` + hint explaining it comes from a polymorphic `decl`.
  - Occurs: `"infinite type: `<v>` occurs inside `<ty>`"`.

### 3.2 Missing Pattern Witnesses in `match` (`src/types/exhaust.rs`)
- Title: `"NON-EXHAUSTIVE MATCH"`
- Thread witness patterns through pattern-matrix specialization so missing cases are reported concisely:
  - e.g. `"non-exhaustive patterns: missing `None`"`
  - e.g. `"non-exhaustive patterns: missing `false`"`
  - e.g. `"non-exhaustive patterns: missing `(Some None)`"` (capped at up to 4 witnesses with `, ...` if more)
  - Hint: `"Add a matching clause or a wildcard `_` fallback."`

### 3.3 Did-You-Mean Suggestions (`src/resolve.rs`)
- Compute bounded Levenshtein edit distance (<= 2) against in-scope names for:
  - unknown value (`UNKNOWN VALUE`)
  - unknown type (`UNKNOWN TYPE`)
  - unknown constructor (`UNKNOWN CONSTRUCTOR`)
  - unknown module / import item (`UNKNOWN MODULE` / `UNKNOWN EXPORT`)
- When a close match exists, populate `hint: Some("Did you mean `<best>`?")` (also checking imported qualified names like `vec.map` when the user typed an unqualified `map` if an imported module exports it!).

### 3.4 Secondary Opening-Delimiter Spans (`src/syntax/lexer.rs`, `src/syntax/parser.rs`)
- Unclosed `(` or `[` or mismatched delimiter (`( ...]`) attaches `title: "SYNTAX ERROR"` and a secondary note pointing to the opening delimiter's span (`"opened here"`).

### 3.5 CLI Integration (`src/main.rs`)
- `resolve::load_with_roots` / `infer` / `verify` / `compile` / `vm.run` errors in `gneiss check`, `gneiss run`, and `gneiss emit-core` render via `diag::render_diagnostic` using the loaded source map (or entry file source on parse/resolve errors) so CLI output is Elm-style out of the box!

---

## 4. Wire Protocol & REPL Value Previews (`src/live/`)

### 4.1 Enriched Diagnostic Wire Fields (`src/live/protocol.rs`, `src/live/protocol_encode.rs`)
- Keep all existing wire error codes and fields backward-compatible (`(err <code> <message> ...)` and `(compile-error ...)`).
- Add optional fields whenever present on a `Diagnostic`:
  - `(title "TYPE MISMATCH")`
  - `(label "expected `String`, got `Int`")`
  - `(hint "Convert an `Int` to a `String` with `int->str`.")`
  - `(notes ((note (location ...) (label "...")) ...))` (resolving each secondary span's file/line/col cleanly!)

### 4.2 Readable Value Previews (`src/live/inspect.rs`)
Fix REPL & inspection value formatting (`summary`):
- Nullary ADT constructors: `None`, `Nil`, `Lt` (NO parens or trailing space — NOT `(None )`!).
- Constructors with args: `(Some 42)`, `(Pair 1 "a")`.
- `Value::Char`: Gneiss char literal syntax (`#\a`, `#\space`, `#\newline`, `#\tab`, `#\return`, `#\\`, `#\u{...}`), NOT Rust `'a'`.
- `Object::IntMap` / `Object::StrMap`: concise preview showing up to 8 entries, e.g. `{}` for empty, `{1 => "a", 2 => "b"}` / `{"x" => 1, ... (12 total)}` instead of opaque `<IntMap>` / `<StrMap>`.

---

## 5. Cohesive Emacs UX (`emacs/gneiss-repl.el`, `emacs/gneiss-mode.el`)

1. **Never dump raw `gneiss-repl-error` Lisp tuples:**
   - Add `(gneiss-repl--format-error err)` returning a crisp human message (and optional hint) from `(code message ...)`.
   - In `*gneiss-repl*` (`gneiss-repl--input-sender`): print `Error: <message>` (or `Error [<TITLE>]: <message>`) with `error` face, plus `Hint: <hint>` on the next line if present — never `Gneiss server error: invalid-request, ..., (span ...)`.
   - In interactive buffer commands (`C-c C-r`, `C-c C-e`, `C-c C-d d`, `C-c C-d t`, `C-c C-i`): catch `gneiss-repl-error` cleanly, echo a concise single-line error (+ hint if short), and do NOT throw raw signal tuples into the echo area.
2. **Render `title`, `hint`, and clickable `notes` in `*gneiss-errors*` & `*gneiss-repair*`:**
   - Show `[TYPE MISMATCH]` badge, primary message, clickable secondary note locations (`path:line:col — label`), and `Hint: ...` in `shadow`/`italic` face.
3. **Multi-line stdout handling on `C-c C-r` / `C-c C-e`:**
   - If `eval` from a buffer produces multi-line `stdout` (or `stderr`), write the output cleanly into `*gneiss-repl*` (or display it cleanly) and echo the compact `=> <value> : <ty>` in the minibuffer instead of cramming 20 lines into the echo area.
4. **Exploratory workflow niceties:**
   - Bind `C-c C-z` in `gneiss-live-mode-map` (`gneiss-live-switch-to-repl`): switches to `*gneiss-repl*` and (with prefix arg, or automatically if the buffer's module is loaded) syncs the REPL module to the current buffer's module.
   - Guard `gneiss-disconnect` against stale `cl-defstruct` instances (safe reload when fields are appended at the end of `gneiss-repl--session`).
   - Support an optional `gneiss-stdlib-dir` defcustom / `GNEISS_LIB` env var fallback in `gneiss-jack-in` so projects outside `gneiss-lang/` can import `gneiss.*` effortlessly.

---

## 6. Acceptance Criteria

- **D1 (Argument type mismatch + hint):** Calling `(funfunfun 1)` where `(decl funfunfun : String -> Unit)` produces `TYPE MISMATCH`, names `funfunfun` and `1st argument`, formats `String` and `Int` (no `Prim(...)`), and suggests `int->str`.
- **D2 (`if` / `match` / `decl` secondary spans):** Branch and `decl` mismatches include accurate secondary spans pointing to the `then` branch / first arm / `decl`.
- **D3 (Non-exhaustive match witnesses):** Missing `None`, `false`, and nested `(Some None)` report the exact missing witness pattern(s).
- **D4 (Did-you-mean):** Misspelling `io-prntln` or a local binding suggests the close match in `hint`.
- **D5 (Opening delimiter note):** Unclosed `(` reports both EOF and the opening `(` span in `notes`.
- **D6 (CLI Elm-style output):** `gneiss check` on a type-error file prints the Elm-style header, source line with `^` caret + label, secondary snippet, and hint.
- **D7 (REPL & value previews):** Evaluating `None`, `#\a`, `(int-map-insert 1 "a" int-map-empty)` prints `None`, `#\a`, `{1 => "a"}`; evaluating `(+ "x" 1)` in `*gneiss-repl*` prints clean `Error [TYPE MISMATCH]: ...` with zero raw `invalid-request` / `(span ...)` noise.
- **D8 (Emacs ERT):** ERT tests verify clean REPL error output, `*gneiss-errors*` hint/notes rendering, `C-c C-z`, and non-throwing interactive `C-c C-r` error reporting.
