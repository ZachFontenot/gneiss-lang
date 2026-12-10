# Standalone REPL client and shared command contract

This contract extends [Stage 5–6](stage5-contract.md) and
[project discovery](projects-contract.md). `gneiss serve` and its canonical
newline-framed S-expression protocol are the authoritative standalone live kernel.
The terminal `gneiss repl` and editor `emacs/gneiss-repl.el` are thin clients;
future script and agent clients use the same protocol. Clients do not infer types,
publish generations, migrate values, or bypass verification themselves.

## Startup and transport

```text
gneiss repl [--sysroot <dir>] [--no-stdlib] [--no-cache] [--frontend self-hosted|seed] [--root <dir> | -I <dir>]... [--manifest <dir>] [<entry.gneiss>]
gneiss repl --connect <loopback-addr:port>
```

Local startup uses exactly the server's project/sysroot/frontend discovery,
entry loading, optional live-manifest restoration and persistence. It owns a
`LiveServer` and dispatches canonical requests through `handle_line` using
`LocalTransport`, without a subprocess. A readable broken explicit entry starts
on `user` at generation 1 with Candidate #1 open and immediately prints its repair
checklist. An unreadable explicit entry is a startup error.

Remote attach uses `TcpTransport` (`BufReader<TcpStream>` plus a write stream).
The address must be a numeric loopback socket address, including IPv6 loopback.
Remote startup rejects every startup-only option: `--root`, `-I`, `--sysroot`,
`--no-stdlib`, `--no-cache`, `--frontend`, `--manifest`, and an entry filename.
Validation occurs before connection. Requests and responses retain the exact
`(req <id> <op> ...)`, `(res <id> (ok ...))`, and `(res <id> (err ...))`
protocol; response fields are parsed as S-expressions, never substring guesses.
The terminal uses `rustyline` 19 for TTY editing and forbids unsafe code.

## Interactive input and output

The active module initially follows the loaded session (or `user`). Named top-level
forms `define`, `define-fn`, `decl`, `define-type`, and `define-record` publish with
`define-form`; while a repair candidate is open they use `repair-define-form`.
Ordinary expressions use `eval` in the active module. Captured stdout and stderr
are printed, followed by `=> <value> : <ty>` on successful evaluation. Errors leave
the session usable and do not masquerade as successful values.

Terminal input validates balanced S-expressions using `sexp_scan`, respecting
strings, multiline strings, character literals, and comments. Expression remainders
in `,bind`, `,repair replace`, and `,repair migrate` retain exact source text.
Other comma commands submit without expression validation.

TTY input uses a rustyline editor with arrow keys, Home/End, word navigation,
Emacs Ctrl-A/E/K/U/W, Ctrl-R history search, and Ctrl-L clear. Unclosed delimiters
and unfinished strings continue the same editable multiline entry; arrows can
move within that draft. Extra/mismatched closing delimiters display an inline
error and preserve the draft for correction. Ctrl-C cancels the draft and returns
to a fresh prompt. Ctrl-D performs the same ownership-sensitive cleanup as
`,quit`: shut down an owned local server, or disconnect from a remote server.
Prompts are `<module>[g<N>]> ` or `<module>[g<N> c#<id>]> `.

Completed entries, including multiline forms, are retained as whole history
entries. Persistence is disabled when `GNEISS_NO_HISTORY` is nonempty and not
`0`. Otherwise a nonempty `GNEISS_HISTORY_FILE` takes precedence over
`$XDG_STATE_HOME/gneiss/repl_history`; the default is
`~/Library/Application Support/gneiss/repl_history` on macOS and
`~/.local/state/gneiss/repl_history` on other Unix systems. Missing/unreadable
history and save errors are ignored; parent directories are created when saving.

Tab completes comma commands, repair actions, loaded modules after `,module`,
and live roots after `,inspect`, `,release`, and repair release/replace/migrate.
Code completion includes active-module symbols, roots, and special forms, also
inside bind/replacement/migration expressions. Qualified tokens match their exact
prefix (`str.` excludes `str=` and `other.str.len`). Completion uses a local cache
refreshed at startup and after submitted commands, never network I/O on Tab.

Non-TTY stdin stays on the deterministic `BufRead` path: no prompts, startup
banner, ANSI sequences, or history file I/O. Invalid delimiters report their
source span and reset the piped buffer. EOF with unfinished piped input reports
incomplete input, then performs the same ownership-sensitive cleanup as `,quit`.

## Human-readable terminal responses

Terminal responses use plain text with no added ANSI styling in either piped or
TTY sessions. The canonical wire protocol remains unchanged.

- `,status` prints one line: `module: user  gen: 3  modules: 2  roots: 1  open candidates: none`;
  candidate IDs instead appear as `#1, #2`.
- `,modules` prints one line per module, such as `sim.engine  (path/to/engine.gneiss)`
  or `user  (in-memory)`.
- `,roots` prints `world : sim.model.World  (gen 1)` per root, or `(no live roots)`.
- `,doc` prints the canonical name and kind, then indented Type, Defined at, Doc,
  dependencies and dependents. Multiline docs preserve their line breaks.
  Types and records show parameters, constructors or fields, and TypeId.
- `,inspect` prints the value summary, type, heap gc-id when present, and kind.
  Closures show code-status (current, pinned-older, pinned-removed or anonymous),
  active-revision when available, calls-globals (or `(none)`), captures as
  `name : ty = value`, and source location/span and excerpt. ADTs, records and
  collections show constructors, fields or elements. Retaining paths appear
  individually beneath `Retaining paths:`.
- `,gc` prints `GC reclaimed: heap=20, revisions=5, code-chunks=12, snapshots=3 (live: revisions=8, code-chunks=14, snapshots=2)`.

Publication prints `=> published gen 4 (app.inc, app.use)`, using `(unchanged)`
when the changed-definition list is empty. Candidate creation, updates, rebase,
and `,repair` print a numbered checklist:

```text
Candidate #1 (base gen 3) — 2 condition(s) remaining:
  1. [incompatible-caller] app.g (app.gneiss:4:1): expected Int -> Int, got Int -> String
  2. [live-value-obstacle] root `b` (old type Box): Root("b")
```

A candidate with no remaining conditions prints
`Candidate #1 (base gen 3) — READY TO COMMIT (run ,repair commit)`.
Commit prints `=> committed gen 4`; shelving prints
`=> shelved candidate #1 (run ,repair rebase to resume)`; discard prints
`=> discarded candidate #1`.

Errors print their code and message, plus source location/span when supplied:
`error [runtime-trap]: division by zero` or
`error [compile-error] (app.gneiss:3:10): unknown value ...`.
Error details and repair conditions remain readable without wire-list syntax.

## Interruption

The canonical zero-argument operation `(req <id> interrupt)` returns
`(res <id> (ok (interrupted true|false)))`. Stdio/TCP signal cancellation out of
band before completing an in-flight request; its VM evaluation traps with
`runtime-trap` / `"execution interrupted"`, preserving the active generation and
live roots. The interrupt acknowledgment follows in FIFO response order and
resets cancellation, so the next request runs normally. Idle interrupts return
`false`. EOF/disconnect also cancels in-flight work; a TCP server remains usable
by the next connection with its retained session intact.

In Emacs, `C-g` or a synchronous request timeout automatically sends an asynchronous
interrupt while the process is live. `C-c C-c` in `gneiss-repl-mode` invokes
`gneiss-repl-interrupt` explicitly. Quitting an eval restores a usable prompt;
subsequent `define-form` and `eval` requests work immediately. Interrupt requests
do not recursively interrupt themselves if their wait is abandoned.

## Shared comma grammar

Command names and fixed arguments are separated by whitespace. A required argument
must be nonempty; unknown commands, missing arguments and unexpected fixed arguments
produce clear errors. `<expr>`, `<extract>`, and `<construct>` below are source text,
not shell arguments. `<path>` is the remaining path text (so spaces are preserved).

| Input | Protocol and behavior |
| --- | --- |
| `,help` | Print a concise command summary. |
| `,status` | `status`: show active generation, active module, roots count, and open candidates. |
| `,module <name>` | Validate against `list-modules`, then switch evaluation module; unknown modules leave it unchanged. |
| `,modules` | `list-modules`: list loaded modules. |
| `,load <path>` | Read disk contents and send `load-module` with path/source; use `repair-edit` with edits while a candidate is open. Relative paths resolve against terminal cwd or Emacs session root. |
| `,bind <name> <expr>` | `eval` with active module, exact expression source and `(bind-root "<name>")`. |
| `,release <name>` | `release-root` with root name. |
| `,roots` | `list-roots`: list names and types. |
| `,inspect <root>` | `inspect-root`: show value/type, closure code-status, active-revision, calls-globals, captures, source excerpt, and retaining paths when present. |
| `,doc <symbol>` | `describe-symbol`: show canonical name, kind, type, doc comment and location. |
| `,gc` | `gc-revisions`: print reclaimed heap/revision/code/snapshot counts. |
| `,repair` | `candidate-status`: show the current candidate checklist. In Emacs, open or refresh `*gneiss-repair*`. |
| `,quit` | Local terminal / Emacs `gneiss-jack-in`: send `shutdown` then exit/disconnect. Remote terminal / Emacs `gneiss-connect`: disconnect without shutting down the server. |
| `,shutdown` | Explicitly send `shutdown`, including over TCP, then exit/disconnect. |

Emacs completes commands, module names after `,module`, and root names after
`,inspect` and `,release`. Quitting or shutting down emits no new prompt into a
closed/disconnected process.

The terminal also exposes repair actions directly; Emacs exposes the equivalent
actions through `*gneiss-repair*` and its guided replacement/migration buffers:

| Terminal input | Protocol |
| --- | --- |
| `,repair commit` | `repair-retry` |
| `,repair release <root>` | `repair-release-root` |
| `,repair replace <root> <expr>` | One-step `repair-replace-root` in active module. |
| `,repair migrate <root> <extract> => <construct>` | Two-step `repair-replace-root` with extract, expr, active module and `(bind "old")`. The separator is a top-level `=>`, outside strings/comments/delimiters. |
| `,repair shelve` | `repair-shelve`, clear active candidate and remember its ID. |
| `,repair discard` | `repair-discard`, clear active candidate. |
| `,repair rebase [<id>]` | `repair-rebase`; default to active candidate, otherwise most recently shelved candidate. |

Repair mutations carry candidate ID and the current expected generation as
required by the wire protocol. Refresh state after publication and repair; failed
commits preserve the candidate, active generation and roots atomically. Inspection
and ordinary evaluation continue against the active generation during repair.

## Acceptance

- **R1:** A local piped session accumulates multiline forms, evaluates expressions,
  prints captured output and values/types, and omits all prompts.
- **R2:** Named definitions publish; status, modules, validated module switching,
  docs and help work. A TTY session displays normal and candidate prompts and edits multiline drafts.
- **R3:** Bind preserves multi-space strings, roots retain state, closure inspection
  exposes dispatch/captures/excerpt/retaining paths, release removes roots, and GC reports counts.
- **R4:** Load reads an actual module from disk; candidate-open loads stage repair edits.
- **R5:** An incompatible record edit opens a checklist; fixing its caller and
  migrating a retained root with old-generation extraction commits coherently.
  Shelve, rebase, one-step replace, release and discard use the same repair protocol.
- **R6:** Client 1 attaches to a port-zero loopback server, binds a root and quits;
  the server survives.
- **R7:** Client 2 attaches to that same server and sees the retained root and
  generation; explicit shutdown stops the server.
- **R8:** Broken explicit entry startup exposes user/generation 1/Candidate #1
  immediately. Local persistence remains server-owned. Emacs shared commands preserve
  expressions and distinguish owned shutdown from remote disconnect.
- **RN1:** Non-loopback attach addresses fail before opening a connection.
- **RN2:** Every startup-only flag or filename combined with `--connect` fails cleanly.
- **RN3:** Unknown comma commands and missing bind arguments report their reason;
  subsequent valid expressions still succeed.
- **RN4:** In piped input, extra/mismatched closing delimiters reset the buffer and report
  their offending source; subsequent valid forms still succeed.
- **R9:** TTY arrow editing and history recall preserve whole entries across sessions;
  Ctrl-C resets a draft and Ctrl-D exits cleanly. Cached completion follows module,
  generation and root changes.
- **RN5:** TTY invalid closers preserve the draft; unclosed forms/strings and
  multiline bind/migration expressions remain incomplete. Disabled history and
  piped sessions never access a history file.

The Unix PTY smoke test uses Python 3 standard-library PTY support, bounded reads,
and guaranteed child reaping; history tests use isolated temporary directories.
