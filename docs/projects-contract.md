# External projects and sysroots

Project discovery is launcher policy. Neither Rust nor Gneiss module resolvers read
manifests or environment variables; both retain their existing explicit-root API.
Module names remain unchanged through the directory migration.

## Sysroot

A full sysroot contains `stdlib/gneiss` (17 standard modules), `tools/gneiss`
(span, reader, fmt, fmt-cli), and `compiler/gneiss/compiler` (11 compiler modules).
Only stdlib is available implicitly. Tools depend on stdlib; compiler includes tools.
Discovery precedence is explicit `--sysroot DIR`, `GNEISS_HOME`, installed
`<exe-dir>/../share/gneiss` (using `current_exe()` to locate the executable), then `env!("CARGO_MANIFEST_DIR")` when its
`stdlib/gneiss` exists. Explicit/environment full roots must contain stdlib/gneiss.
When GNEISS_HOME is unset, legacy GNEISS_LIB overrides the direct stdlib directory;
optional packages still come from installed/dev discovery. Explicit --sysroot wins
over both environment variables. Missing optional packages fail only when requested.

## Manifest grammar

Exactly one parenthesized project form is accepted:

```scheme
(project
  (name "aoc-2026")
  (roots ["src"])
  (entry "src/day01.gneiss")
  (deps
    ["aoc-utils" (path "../aoc-utils")]
    ["tools" (sysroot "tools")]
    ["compiler" (sysroot "compiler")]))
```

Name is required and nonempty. Each clause occurs at most once; unknown clauses,
wrong delimiters, arities or value kinds are errors. Roots, entry and path deps
are nonempty relative paths resolved against the manifest directory (parent
components are allowed). Roots defaults to ["src"] if that directory exists,
otherwise ["."]. Entry and deps are optional. Dependency names must be nonempty
and unique; specs are exactly `(path "relative-directory")` or
`(sysroot "tools")` / `(sysroot "compiler")`. Schema and lexer errors carry the
exact offending span and title `PROJECT MANIFEST ERROR`.

The nearest gneiss-project.sexp is discovered upward from an explicit entry's
parent, otherwise cwd. An omitted entry for check/run/emit-core uses the manifest
entry; without one the error is `missing entry file`. Serve also uses a manifest
entry when present and otherwise starts the usual user module.

## Ordered search roots

1. Existing resolver entry-derived roots.
2. CLI --root / -I directories in argument order.
3. Project roots in manifest order.
4. Path dependency roots in depth-first declaration order.
5. Opted-in sysroot packages (compiler followed by tools for compiler requests).
6. Sysroot stdlib, unless --no-stdlib.

Deduplication preserves first occurrence. Path dependencies with manifests use
those roots and recursively visit deps; directories without manifests are direct
roots. Missing dependency directories fail. Canonical directory identities detect
cycles with an error showing the cycle path. Completed shared dependencies are
visited once. Sysroot requests from transitive dependencies are collected after
all project roots. --no-stdlib suppresses automatic stdlib only, not explicit roots.

## Formatter and CLI

check, run, emit-core and serve accept --sysroot DIR, --no-stdlib, --no-cache
and --frontend self-hosted|seed. The flag overrides GNEISS_FRONTEND; otherwise
self-hosted is selected when both compiler and tools are available in the
validated sysroot (which always includes stdlib). Explicit self-hosted selection
requires both optional packages; minimal sysroots default to seed.
`--no-stdlib` only suppresses the automatic stdlib root for user imports. It
does not select a frontend or remove the compiler's own stdlib root. Thus a
no-import program with `(define (first (Pair a _)) a)` works with plain
`--no-stdlib` on a full sysroot; importing `gneiss.str` still fails with
`module file not found` at the import form. Adding `--frontend seed` rejects
the pattern parameter at `(Pair a _)`.

`gneiss fmt [--sysroot DIR] [--no-cache] [FILE | --check FILE... | --write FILE...]` loads
`tools/gneiss/fmt-cli.gneiss` with tools and stdlib roots, infers and verifies Core,
and executes its main with live I/O. Verified Core artifacts use the untrusted
content cache specified in [Phase 2 cache contract](archive/phase2-contract.md); cache hits skip seed inference
but always parse and verify Core. Arguments and exit status follow fmt-cli:
stdout by default, --write in place, --check reports noncanonical files for CI.
Formatter lookup is independent of the project's module roots.

## Acceptance

- PRJ-P1: external standalone imports str/vec with bare run.
- PRJ-P2: standalone reader/compiler imports fail with `module file not found`.
- PRJ-P3: project roots/default entry work from root and nested cwd.
- PRJ-P4: transitive path deps and tools/compiler opt-ins resolve; compiler implies tools.
- PRJ-P5: external formatter stdout/check/write work.
- PRJ-P6: external stdio serve loads local and stdlib imports without --root.
- PRJ-N1: malformed form/name/path schema rejects with exact diagnostic span.
- PRJ-N2: duplicate/unknown clauses and duplicate dependency names reject precisely.
- PRJ-N3: unknown sysroot package lists tools and compiler at its source span.
- PRJ-N4: missing path dependency reports its directory.
- PRJ-N5: cyclic path dependencies report the canonical cycle path.

Emacs discovers manifests before Cargo/lib/Git markers, formats unsaved buffers
through `format-source` when connected (preserving contents on diagnostics),
and falls back to `gneiss fmt --write` when disconnected. It
passes an explicit configured sysroot to serve. Legacy stdlib roots remain
supported. C-c C-k outside the active live project offers jack-in, then loads the
originating buffer; declining does nothing. Active live buffers load directly.
