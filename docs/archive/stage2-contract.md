# Gneiss Stage 2 Contract (Early Tooling, Stdlib & Core Interchange)

This document specifies **Stage 2** of the Gneiss bootstrap roadmap (see [language-and-bootstrap.md](../language-and-bootstrap.md) and [core-contract.md](../core-contract.md)):

1. Stage 1 foundation hardening (pre-flight fixes before building Stage 2)
2. Repository layout, source roots, and `gneiss.*` module naming
3. Canonical S-expression Core IR interchange format and CLI commands
4. Gneiss standard library (`stdlib/gneiss/*.gneiss`) and complexity invariants
5. Gneiss reader (`gneiss.reader`) and deterministic formatter (`gneiss.fmt`, `gneiss.fmt-cli`)
6. Concrete positive and negative acceptance cases (`S2-P1`–`S2-P6`, `S2-N1`–`S2-N5`)

**Explicit Stage 2 non-goals:** No new runtime primitives beyond the table in [core-contract.md §3.3](../core-contract.md), no self-hosted resolver/type-checker/Core emitter (Stage 3–4), no live `GenTable` publication or repair protocol (Stage 5–6), and no macros, type classes, or mutable references.

---

## 1. Stage 1 Foundation Hardening (Pre-Flight)

Before building Stage 2 modules on top of the Rust seed, fix the following foundational issues in the Stage 1 seed:

1. **Zero-copy read-only heap access (`src/vm/runtime_prims.rs`):**
   - Add `str_ref(&self, v: &Value) -> RuntimeResult<&str>` and use it in `str=`, `str<`, `str-byte-len`, `str-byte-at`, `str-slice-bytes`, `str->chars`, `str->int`, and `str-concat` so read-only operations never clone the whole `String`. (`str-byte-at` and `str-byte-len` must be $O(1)$.)
   - Add `int_map_ref` and `str_map_ref` borrowing `&BTreeMap<...>` and use them in `int-map-get`, `str-map-get`, `int-map-entries`, and `str-map-entries` so map lookups are $O(\log N)$ instead of $O(N)$.
   - Use `vec_ref` in `vec-slice`, `vec-concat`, `vec-push`, and `chars->str` to eliminate redundant full-vector clones.
2. **Configurable source roots (`src/resolve.rs`, `src/main.rs`):**
   - Expose `resolve::load_with_roots(path: &Path, extra_roots: &[PathBuf]) -> Result<Program>`; keep `resolve::load(path)` delegating to `load_with_roots(path, &[])`.
   - Search order for module `a.b.c` (`a/b/c.gneiss`): entry-derived roots first (preserving Stage 1 behavior), then `extra_roots` in CLI order (deduplicated).
   - Add repeatable `--root <dir>` / `-I <dir>` options to `gneiss check` and `gneiss run` (and `emit-core` in §3). Missing directory arguments or unknown flags fail cleanly with exit code 1 and a clear diagnostic.
3. **Structural equality on `CoreProgram` (`src/core/ir.rs`):**
   - Derive `PartialEq, Eq` on `CoreProgram` so Core interchange round-trip tests can assert exact structural equality.
4. **Host I/O niceties (`src/vm/prims.rs`, `src/vm/runtime_prims.rs`, [core-contract.md §3.3](../core-contract.md)):**
   - `io-print : String -> Unit` — writes exact UTF-8 text to stdout without appending a trailing newline (for `gneiss.fmt-cli` and Stage 3 Core emission).
   - `io-is-file? : String -> Bool` — returns `true` iff the path refers to an existing regular file (for probing source roots without conflating missing files with I/O or UTF-8 errors).

---

## 2. Repository Layout & Module Naming

Stage 2 Gneiss modules live under the `stdlib/` and opt-in `tools/` source roots with the `gneiss.` module prefix:

| Module | File | Role |
| --- | --- | --- |
| `gneiss.option` | `stdlib/gneiss/option.gneiss` | Option combinators |
| `gneiss.result` | `stdlib/gneiss/result.gneiss` | Result combinators |
| `gneiss.list` | `stdlib/gneiss/list.gneiss` | Immutable singly-linked `List a` |
| `gneiss.char` | `stdlib/gneiss/char.gneiss` | ASCII/lexical character classification & hex parsing |
| `gneiss.vec` | `stdlib/gneiss/vec.gneiss` | Vector utilities & $O(N \log N)$ `VecBuilder` |
| `gneiss.str` | `stdlib/gneiss/str.gneiss` | UTF-8 string utilities, escaping & $O(N \log N)$ `StrBuilder` |
| `gneiss.span` | `tools/gneiss/span.gneiss` | `Span`, `Pos`, $O(\log L)$ `LineIndex`, span-rendered `Diagnostic` |
| `gneiss.reader` | `tools/gneiss/reader.gneiss` | Delimiter-preserving S-expr & comment-preserving CST reader |
| `gneiss.fmt` | `tools/gneiss/fmt.gneiss` | Deterministic comment-preserving source formatter |
| `gneiss.fmt-cli` | `tools/gneiss/fmt-cli.gneiss` | CLI entrypoint (`main : [String] -> Int`) for formatting files |

Module dependencies must remain strictly acyclic (matching [core-contract.md §4](../core-contract.md)):

```
gneiss.option, gneiss.result, gneiss.list, gneiss.char
  -> gneiss.vec (may import option, list)
  -> gneiss.str (may import option, char, vec)
  -> gneiss.span (may import option, vec, str)
  -> gneiss.reader (may import option, result, char, vec, str, span)
  -> gneiss.fmt (may import option, result, char, vec, str, span, reader)
  -> gneiss.fmt-cli (imports fmt, vec, str, span)
```

---

## 3. Canonical S-Expression Core IR Interchange

The Core IR interchange format serializes `CoreProgram` (`src/core/sexp.rs`) into canonical S-expressions that are **strictly valid Gneiss lexical syntax**—parseable by both Rust's `syntax::lexer::read` and Stage 2's `gneiss.reader`.

### 3.1 Encoding Rules & Type Safety

- **`TypeId(u64)`:** Encoded as a **16-character lowercase hexadecimal string** (e.g. `"0000000000000001"` for `Option`, `"a3f019c8e4b2017d"` for hashed ADTs). Using hex strings guarantees lossless representation of all `u64` values without overflowing Gneiss's signed 64-bit `Int` literals (`i64::MAX`). Parsing rejects any string whose length is not 16 or that contains uppercase or non-hex characters.
- **`DefId(String)`, `PrimOp(String)`, type/ctor names:** Encoded as `String` literals so arbitrary module paths, operators (`+`, `int->str`, `math./`), and constructor names never collide with keywords or lexical rules.
- **`LocalId(u32)`, `TyVarId(u32)`, `CtorId.tag(u16)`:** Encoded as non-negative `Int` literals checked against their target integer range on parse.
- **`Span { file_id, start, end }`:** Encoded as `[<u32> <u32> <u32>]`.
- **`Literal`:** Uses native Gneiss literal forms (all 5 are mutually disjoint in `SexpKind`):
  - `Int(n)` → `42`, `-17`, `-9223372036854775808`
  - `Bool(b)` → `true` | `false`
  - `Unit` → `()`
  - `Char(c)` → `#\a`, `#\space`, `#\newline`, `#\tab`, `#\return`, `#\\`, `#\u{HEX}`
  - `String(s)` → `"..."` with canonical escapes (`\\`, `\"`, `\n`, `\r`, `\t`, `\0`, printable UTF-8 chars as-is, other control chars as `\u{hex}`).
- **Ordering:**
  - `types` preserves the `CoreProgram.types` sequence (which is already deterministic from `resolve`/`infer`).
  - `defs` **preserves `CoreProgram.defs` order** because `vm::compile` derives top-level initializer execution order from it.
  - `deps` preserves exact order.

### 3.2 Core S-Expression Grammar

```ebnf
CoreProgram  ::= "(core-program"
                   "(version" "1" ")"
                   "(types" CoreTypeDecl* ")"
                   "(defs" CoreDef* ")"
                 ")"

CoreTypeDecl ::= "(type" TypeIdHex String "[" TyVarId* "]" Span CoreCtorDecl+ ")"
CoreCtorDecl ::= "(ctor" TagU16 String "[" CoreType* "]" ")"

CoreDef      ::= "(def" DefIdStr TypeScheme "(deps" DepRef* ")" Span CoreExpr ")"
DepRef       ::= "(type-dep" TypeIdHex ")"
               | "(def-dep" DefIdStr TypeScheme ")"

TypeScheme   ::= "(scheme" "[" TyVarId* "]" CoreType ")"

CoreType     ::= "(var" TyVarId ")"
               | "(prim" ("\"Int\"" | "\"Bool\"" | "\"Unit\"" | "\"Char\"" | "\"String\"" | "\"Bytes\"") ")"
               | "(vec" CoreType ")"
               | "(int-map" CoreType ")"
               | "(str-map" CoreType ")"
               | "(adt" TypeIdHex "[" CoreType* "]" ")"
               | "(fun" CoreType CoreType ")"

CoreExpr     ::= "(lit" Span Literal ")"
               | "(local" Span LocalId "[" CoreType* "]" ")"
               | "(global" Span DefIdStr "[" CoreType* "]" ")"
               | "(ctor" Span TypeIdHex TagU16 "[" CoreType* "]" ")"
               | "(prim" Span PrimOpStr "[" CoreType* "]" ")"
               | "(lam" Span LocalId CoreType CoreExpr ")"
               | "(app" Span CoreExpr CoreExpr ")"
               | "(let" Span LocalId "[" TyVarId* "]" CoreType CoreExpr CoreExpr ")"
               | "(let-rec" Span "[" TyVarId* "]" "[" CoreRecBind* "]" CoreExpr ")"
               | "(if" Span CoreExpr CoreExpr CoreExpr ")"
               | "(case" Span CoreExpr CoreType CoreType "[" CoreCaseArm* "]" CoreDefault ")"
               | "(vec-lit" Span CoreType "[" CoreExpr* "]" ")"

CoreRecBind  ::= "(rec" LocalId CoreType CoreExpr ")"
CoreCaseArm  ::= "(ctor-arm" TypeIdHex TagU16 "[" ("[" LocalId CoreType "]")* "]" CoreExpr ")"
               | "(lit-arm" Literal CoreExpr ")"
CoreDefault  ::= "(none)" | "(some" CoreExpr ")"
```

### 3.3 Rust API & CLI Commands

- **Rust API (`src/core/sexp.rs`):**
  - `pub fn format_core(program: &CoreProgram) -> String` — deterministic canonical pretty-printer (2-space indent, trailing `\n`).
  - `pub fn parse_core(file_id: FileId, source: &str) -> diag::Result<CoreProgram>` — strict parser producing span-bearing `Diagnostic`s on malformed forms, unknown tags, unsupported version, out-of-range IDs, invalid hex `TypeId`, or trailing forms.
  - **Round-trip invariants:**
    - For any valid `CoreProgram` `p`, `parse_core(0, &format_core(&p)) == Ok(p)`.
    - For any canonical text `t = format_core(&p)`, `format_core(&parse_core(0, &t)?) == t`.
- **Trust boundary:** `parse_core` parses structure only; every parsed `CoreProgram` MUST still pass `core::verify::verify` before bytecode compilation or execution.
- **CLI subcommands (`src/main.rs`):**
  - `gneiss check [--root <dir> | -I <dir>]... <file>`
  - `gneiss run [--root <dir> | -I <dir>]... <file> [-- args...]`
  - `gneiss emit-core [--root <dir> | -I <dir>]... <file>` — resolves, infers, runs `core::verify`, and writes `format_core(&core)` to stdout.
  - `gneiss verify-core <core-file>` — reads `<core-file>`, parses Core S-expr, runs `core::verify`, exits 0 on success or prints span-bearing diagnostic to stderr and exits 1.
  - `gneiss run-core <core-file> [--entry <def-id>] [-- args...]` — parses Core S-expr, runs `core::verify`, compiles to bytecode, and executes `--entry <def-id>` (or, if `--entry` is omitted, the sole `<mod>.main` definition in the program; if zero or multiple `*.main` definitions exist without `--entry`, fails cleanly with an error).

---

## 4. Gneiss Standard Library (`stdlib/gneiss/*.gneiss`)

All stdlib APIs follow Gneiss conventions: **curried**, **data-last**, explicit `export` lists, and explicit `decl` signatures on exported functions.

### 4.1 Complexity Invariants

1. **No quadratic builders:** `gneiss.vec` and `gneiss.str` MUST provide incremental builders (`VecBuilder`, `StrBuilder`) backed by a power-of-two merge-bucket stack over `vec-concat` / `str-concat` so accumulating $N$ elements or chunks runs in $O(N \log N)$ time (never $O(N^2)$ repeated `vec-push` / `str-concat`).
2. **Tail-recursive loops:** All recursive traversals over vectors, strings, and lists must be tail-recursive (constant stack frames on the seed VM) or use `vec-fold` / `vec-map` / `vec-from-fn`.
3. **Logarithmic line/column lookup:** `gneiss.span`'s `LineIndex` builds a sorted `[Int]` of line-start byte offsets in a single byte scan ($O(N + L \log L)$ with immutable `VecBuilder`) and resolves any byte offset to 1-based `(Pos line col)` via binary search in $O(\log L)$ plus scalar counting along the target line.

### 4.2 Module Contracts

- **`gneiss.option`:** `map`, `and-then`, `unwrap-or`, `unwrap-or-else`, `is-some?`, `is-none?`, `filter`, `or-else`, `ok-or`.
- **`gneiss.result`:** `map`, `map-err`, `and-then`, `unwrap-or`, `unwrap-or-else`, `is-ok?`, `is-err?`, `ok`, `err`.
- **`gneiss.list`:** `(define-type (List a) Nil (Cons a (List a)))`, `empty`, `is-empty?`, `len`, `rev`, `append`, `map`, `filter`, `foldl`, `foldr`.
- **`gneiss.char`:** `is-ascii-digit?`, `is-ascii-hex?`, `hex-digit-value` (`Char -> Option Int`), `is-ascii-upper?`, `is-ascii-lower?`, `is-ascii-alpha?`, `is-ascii-alnum?`, `is-whitespace?`, `is-ident-start-lower?`, `is-ident-cont-lower?`, `is-ident-cont-upper?`, `is-delimiter?`.
- **`gneiss.vec`:** `empty`, `is-empty?`, `singleton`, `len`, `get`, `get-opt`, `first`, `last`, `map`, `map-indexed`, `fold`, `fold-indexed`, `filter`, `filter-map`, `flat-map`, `any?`, `all?`, `find`, `rev`, `slice`, `concat`, `concat-all`, `range`, `zip`, `from-list`, `to-list`, plus `VecBuilder` (`builder-empty`, `builder-push`, `builder-push-all`, `builder-finish`).
- **`gneiss.str`:** `empty`, `is-empty?`, `byte-len`, `byte-at`, `slice-bytes`, `starts-with?`, `ends-with?`, `contains-char?`, `index-of-byte`, `split-lines`, `join`, `repeat`, `trim`, `escape-string`, `escape-char`, plus `StrBuilder` (`builder-empty`, `builder-push`, `builder-push-char`, `builder-push-line`, `builder-finish`).
- **`gneiss.span`:**
  - `(define-record Span [file-id : Int] [start : Int] [end : Int])`
  - `(define-record Pos [line : Int] [col : Int])` (1-based line and UTF-8 scalar column)
  - `(define-record Diagnostic [span : Span] [message : String])`
  - `(define-record SourceFile [id : Int] [path : String] [text : String] [lines : LineIndex])`
  - `build-line-index : String -> LineIndex`
  - `source-file : Int -> String -> String -> SourceFile` (builds `LineIndex` once for the file)
  - `offset->pos : LineIndex -> Int -> Pos`
  - `format-diagnostic : SourceFile -> Diagnostic -> String` (pure; outputs `path:line:col: message` plus the offending source line and caret underline `^` spanning the diagnostic range on that line)
  - `format-diagnostic-in : IntMap SourceFile -> Diagnostic -> String` (pure multi-file lookup by `(span-file-id (diagnostic-span diag))`, falling back cleanly to `file <id>:<start>..<end>: <message>` if the file ID is absent from the map).

---

## 5. Gneiss Reader & Deterministic Formatter

### 5.1 Reader (`gneiss.reader`)

One shared lexer/reader implementation serves both the Stage 2 formatter and the Stage 3 self-hosted parser:

- **Exact Stage 0 lexical compliance:** Matches [core-contract.md §1.1](../core-contract.md) and `src/syntax/lexer.rs` 1-for-1 on:
  - whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) and `;` line comments,
  - delimiters `(...)` (`Paren`) and `[...]` (`Bracket`), rejecting reserved `,`, `{`, `}` and mismatched/unclosed delimiters with exact byte spans,
  - `Int` (including underscores `1_000` and `i64::MIN` `-9223372036854775808`, rejecting leading/trailing/double underscores and out-of-range integers),
  - `Bool` (`true`, `false`),
  - `Char` (`#\a`, `#\space`, `#\newline`, `#\tab`, `#\return`, `#\\`, `#\u{HEX}`, rejecting surrogates and invalid scalars),
  - `String` escapes (`\\`, `\"`, `\n`, `\r`, `\t`, `\0`, `\u{HEX}`) and triple-quoted multiline strings `"""..."""` (closing-delimiter dedent, `\r\n` normalization, unescaped `"`/`""`, exact error spans matching `src/syntax/lexer.rs`),
  - identifiers (`UIdent`, `LIdent`, qualified `a.b.c`, and `_`, `:`, `->`), rejecting invalid qualified forms such as `a..x`.
- **Two-layer representation:**
  - `read-cst : Int -> String -> Result Diagnostic CstFile` preserves all `;` comments (leading, inline trailing, standalone/trailing-file comments), blank-line separators, and multiline string literal style (`CstMultilineString String`) alongside every syntax node's `Span` and decoded value.
  - `cst->sexps : CstFile -> [Sexp]` and `read : Int -> String -> Result Diagnostic [Sexp]` project cleanly to semantic `Sexp` nodes (`SexpAtom`, `SexpLit`, `SexpList`) matching Rust's `syntax::lexer::Sexp` (projecting `CstMultilineString s` to `SexpLit (LitString s)`).
- **Exact span invariant:** Every `Sexp` node and every lexer `Diagnostic` carries the exact UTF-8 byte-offset `(Span file-id start end)` matching Rust's `src/syntax/lexer.rs`.

### 5.2 Deterministic Formatter (`gneiss.fmt` & `gneiss.fmt-cli`)

- **Library API (`gneiss.fmt`):**
  - `format-cst : CstFile -> String`
  - `format-source : Int -> String -> Result Diagnostic String`
- **Formatting rules:**
  - 2-space indentation; 80-column soft line-width target for single-line vs. multi-line breaking.
  - Preserve all `;` comments (leading, standalone, and inline trailing comments) in order without dropping or duplicating comment text.
  - Collapse consecutive blank lines to at most 1 blank line; preserve intentional single blank-line breaks between top-level forms and clauses.
  - Structural forms use these mandatory breaks (counts exclude comments and blank lines); bodies/items indent 2 spaces from the opening `(`:
    1. `let` always breaks its body. With more than two semantic binding-vector children, place one `pat expr` pair per line, subsequent pairs at `col([) + 1`. A single pair stays on the header when flat and within 80 columns; otherwise its initializer breaks naturally after the pattern.
    2. `define` / `fn` break with more than three semantic children (multiple body forms/local definitions), or a single body headed by any structural form listed here. Additionally, for function definitions `(define (f ...) body)`, if `body` already starts on a new line in the source, preserve the break rather than collapsing it onto the header line. Tiny single-expression definitions/lambdas written on one line may stay flat within 80 columns.
    3. `match` / `define-fn` always put clauses on separate lines when there are at least three semantic children.
    4. `~>` always puts stages on separate lines when there are at least three semantic children: at `start + 4` if the initial value fits flat there within 80 columns, otherwise `start + 2`.
    5. `if` stays flat only when its entire flat width is at most 50 columns, fits the remaining 80-column line budget, and neither branch is headed by `let`, `match`, `if`, `~>`, or `define-fn`. Otherwise branches occupy separate lines at `start + 2`.
    6. `define-type` / `define-record` break constructors/fields onto separate lines when there are more than three semantic children. Marker and single-item declarations may stay flat within 80 columns.
  - Mandatory child breaks propagate to parents inside the single-pass explicit `FlatWork` fitting loop; an `if` width continuation checks its local 50-column limit without recursively fitting its subtree. Fitting and rendering use bounded VM call frames.
  - **Multiline strings (`CstMultilineString`):** Never fit flat (`flat` returns `None`), so enclosing forms break cleanly. Render with opening `"""\n`, each non-empty content line indented to the literal's starting column `start` (empty lines emitted without trailing spaces; `""` emits zero content lines), canonical escaping (`\\`, `\r`, `\t`, `\0`, control chars as `\u{hex}`, keeping `"`/`""` unescaped while escaping every 3rd consecutive `"` as `\"` so `"""` never appears unescaped), and closing `<start spaces>"""` leaving `column = start + 3` so closing delimiters attach as `""")` / `"""]`.
  - Non-empty files end with a single trailing `\n`.
- **Non-negotiable formatter invariants:**
  1. **Idempotence:** `format-source 0 (format-source 0 src) == format-source 0 src`.
  2. **Semantic equivalence:** `read 0 (format-source 0 src)` produces the exact same `Sexp` structure (delimiters, atoms, literals) as `read 0 src` modulo spans.
  3. **Comment preservation:** Every `;` comment in `src` is preserved in order in the formatted output.
- **CLI (`tools/gneiss/fmt-cli.gneiss`):**
  - `gneiss fmt <file>` — prints formatted source to stdout (exit 0), or prints rendered span diagnostic to stderr (exit 1).
  - `gneiss fmt --check <file>...` — exits 0 if all files are already canonically formatted; exits 1 and reports unformatted paths on stderr otherwise.
  - `gneiss fmt --write <file>...` — formats each file in place if changed; on parse error, does not overwrite the file and exits 1.

---

## 6. Stage 2 Acceptance Cases

### 6.1 Positive Cases (`S2-P1`–`S2-P6`)

- **S2-P1 (Core S-expr exact round-trip & execution):** For every Stage 0 positive conformance fixture (`P1`–`P6`) and multi-module program, `emit-core` → `parse_core` equals the in-memory `CoreProgram`, `format_core` is idempotent, `verify-core` exits 0, and `run-core` produces the identical stdout and exit code as `run`.
- **S2-P2 (High-bit `TypeId(u64)` interchange):** A `CoreProgram` containing an ADT with `TypeId(0xfedc_ba98_7654_3210)` (top bit set, exceeding `i64::MAX`) round-trips losslessly through `format_core` / `parse_core` and passes `core::verify`.
- **S2-P3 (Source-root loading):** A Gneiss file located outside `stdlib/` imports `(import gneiss.vec as vec)` and `(import gneiss.str as str)` and runs cleanly via `gneiss run --root stdlib <file>` (or automatic stdlib discovery).
- **S2-P4 (Non-quadratic scale tests):** Running on the seed VM completes well within test budgets without stack overflow:
  - Building a 10,000-element vector via `gneiss.vec.builder-*`
  - Building a 10,000-chunk string via `gneiss.str.builder-*`
  - Scanning a 50,000-byte string via `str-byte-at`
  - Performing 5,000 lookups in a 2,000-entry `IntMap` / `StrMap`
- **S2-P5 (Differential reader parity):** `gneiss.reader.read` produces the exact same tokens, delimiters, literals (including `i64::MIN`, `#\u{1f600}`, UTF-8 strings, operator identifiers), and UTF-8 byte spans as Rust's `src/syntax/lexer.rs` on all Stage 0 fixtures, all `stdlib/gneiss/*.gneiss` and `tools/gneiss/*.gneiss` files, and `emit-core` outputs.
- **S2-P6 (Formatter self-hosting dogfood):** `gneiss.fmt-cli --check` passes on every file in `stdlib/gneiss/*.gneiss` and `tools/gneiss/*.gneiss` (formatting its own source!), preserves all comments, satisfies `fmt(fmt(x)) == fmt(x)`, and preserves exact `read` semantics.

### 6.2 Negative Cases (`S2-N1`–`S2-N5`)

- **S2-N1 (Malformed Core S-expr rejected with exact span):** `parse_core` rejects unsupported `(version 2)`, malformed `TypeId` hex (`"123"`, `"ABCDEF0123456789"`, `"zzzzzzzzzzzzzzzz"`), out-of-range `LocalId`/`Span` (`-1`, `4294967296`), unknown expression tags, and trailing forms—asserting both the error reason substring and exact offending `Span`.
- **S2-N2 (Hostile Core S-expr caught by `verify-core`):** Syntactically valid Core S-expr encoding non-exhaustive `Case`, non-`Lam` `LetRec`, or undeclared `DepRef` is rejected by `gneiss verify-core` and `gneiss run-core` with exit code 1 and exact error message + span.
- **S2-N3 (Reader error parity with exact spans):** On malformed inputs (`[)`, `9223372036854775808`, `1__2`, `,`, `#\u{d800}`, `"\q"`, `a..x`, unterminated string, unclosed delimiter), `gneiss.reader.read` returns `Err (Diagnostic span msg)` whose byte `Span` matches Rust's `src/syntax/lexer.rs` identically, and `gneiss.span.format-diagnostic` renders accurate 1-based `line:col` + source caret.
- **S2-N4 (Formatter error safety):** `gneiss.fmt-cli --write` on a syntactically invalid `.gneiss` file exits 1 with a span-rendered diagnostic on stderr and leaves the file completely unmodified.
- **S2-N5 (CLI root/entry validation):** `gneiss check --root` (missing path), `gneiss run-core` with missing/ambiguous entry definition, and missing imported module under configured `--root` fail cleanly with exit code 1 and clear diagnostics.
